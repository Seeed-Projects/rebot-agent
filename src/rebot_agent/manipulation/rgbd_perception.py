"""Shared RGB-D 3D object localization, mask unprojection, SE(3) transform, and grasp/place pose estimation.

Supports two complementary Agent-vision collaboration modes:
1. Natural-language `target_query` (routed through `UnifiedObjectDetector` [VLM / YOLO / YuNet]
   with optional FastSAM pixel-mask refinement, plus deterministic color/shape fallback in
   offline simulation when no VLM API key is configured).
2. Explicit visual prompts (`bbox_norm` / `point_norm` / `fg_points_norm`) supplied directly
   by a multimodal Agent after inspecting `camera_capture` or `vision_segment`.

Works identically for wrist-mounted depth cameras (`eye_in_hand`, e.g., RealSense D405)
and global fixed depth cameras (`eye_to_hand`, e.g., RealSense D435i/D455, Orbbec).
"""

from __future__ import annotations

import asyncio
import math
import re
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from rebot_agent.hardware.cameras.base import RgbdFramePacket, colorize_depth_m
from rebot_agent.manipulation.models import GraspTarget
from rebot_agent.manipulation.scene_3d import (
    compute_top_down_fingertip_grasp_z,
    estimate_tabletop_desk_z_bias,
    recover_resting_bottom_z,
)
from rebot_agent.vision.detectors import match_coco_classes
from rebot_agent.world.models import ArmState, CalibrationTransform, Pose3D


class LocalizedObject3D(BaseModel):
    """Metric 3D object geometry & grasp/place poses in `base_link` (meters / radians)."""

    label: str = ""
    bbox_norm: list[float] | None = None
    point_norm: list[float] | None = None
    centroid_base_m: list[float]
    grasp_pose_base: dict[str, Any]
    place_top_pose_base: dict[str, Any]
    dimensions_m: list[float]
    top_surface_z_m: float
    bottom_z_m: float
    height_m: float
    length_m: float = 0.0
    yaw_rad: float
    width_along_jaw_m: float
    grasp_offset_from_bottom_m: float
    upright_lower_overhang_m: float = 0.0
    directed_axis: bool = False
    is_cavity: bool = False
    cavity_bottom_z_m: float | None = None
    object_frame_base_4x4: list[list[float]] | None = None
    surface_frame_3d: dict[str, Any] | None = None
    grasp_candidates_6d: list[dict[str, Any]] = Field(default_factory=list)
    symmetry: str = "axial_180"
    depth_stats: dict[str, Any] = Field(default_factory=dict)
    camera_frame: str = "camera_color_optical_frame"
    calibration_version: str = ""
    calibration_source: str = "config"
    hand_eye_mode: str = ""
    method: str = "bbox_interior"


def _normalize_jaw_yaw(yaw_rad: float) -> float:
    """Fold parallel-jaw yaw modulo pi into [-pi/2, pi/2] to minimize wrist J6 rotation."""
    y = ((yaw_rad + 0.5 * math.pi) % math.pi) - 0.5 * math.pi
    return float(y)


def _match_rendered_object_bbox(frame: RgbdFramePacket, query: str) -> tuple[list[float], str] | None:
    rendered = frame.meta.get("rendered_objects")
    if not isinstance(rendered, list) or not rendered:
        return None
    q = (query or "").strip().lower()
    if not q:
        return None
    best: tuple[int, list[float], str] | None = None
    for item in rendered:
        if not isinstance(item, dict) or not item.get("bbox_norm"):
            continue
        oid = str(item.get("object_id") or "").lower()
        lbl = str(item.get("label") or "").lower()
        cat = str(item.get("category") or "").lower()
        score = 0
        if q == oid or q == lbl:
            score = 100
        elif lbl and (lbl in q or q in lbl):
            score = 80
        elif oid and (oid in q or q in oid):
            score = 70
        else:
            # Token overlap for Chinese/English compound phrases like "红色木块" vs "红色方块" or "白色盒子"
            tokens = [
                ("红", "red"), ("蓝", "blue"), ("绿", "green"), ("黄", "yellow"),
                ("白", "white"), ("黑", "black"), ("木块", "积木", "方块", "block", "cube"),
                ("盒", "箱", "box", "tray"), ("杯", "cup"), ("笔", "pen"),
            ]
            hay = f"{oid} {lbl} {cat}"
            matched_groups = 0
            requested_groups = 0
            for grp in tokens:
                if any(tok in q for tok in grp):
                    requested_groups += 1
                    if any(tok in hay for tok in grp):
                        matched_groups += 1
            if requested_groups > 0 and matched_groups == requested_groups:
                score = 60 + matched_groups * 10
        if score > 0 and (best is None or score > best[0]):
            best = (score, [float(v) for v in item["bbox_norm"]], str(item.get("label") or query))
    if best is None:
        return None
    return best[1], best[2]


_PAREN_NEGATION_RE = re.compile(
    r"[（(][^）)]*(?:避开|不要|不是|除了|除外|远离|勿|排除|不含|avoid|without|except|excluding|\bnot\b)[^）)]*[）)]",
    flags=re.IGNORECASE,
)
_INLINE_NEGATION_RE = re.compile(
    r"(?:避开|不要|不是|除了|远离|勿碰|勿选|排除|不含)[^,，;；。.）)\n]*"
    r"|\b(?:avoid|avoiding|without|except|excluding|not)\b[^,;.)\n]*",
    flags=re.IGNORECASE,
)
_SPATIAL_LANDMARK_PREFIX_RE = re.compile(
    r"[^,，;；。.]*?(?:旁边|附近|周围|边上|对面)的?",
)


def _sanitize_color_query(query: str) -> str:
    """Strip negation/avoidance and spatial-landmark clauses before matching HSV color keywords."""
    q = (query or "").strip().lower()
    if not q:
        return ""
    q = _PAREN_NEGATION_RE.sub(" ", q)
    q = _INLINE_NEGATION_RE.sub(" ", q)
    q = _SPATIAL_LANDMARK_PREFIX_RE.sub(" ", q)
    return q.strip()


def _color_hsv_mask(rgb_bgr: np.ndarray, query: str) -> np.ndarray | None:
    """Deterministic HSV color-region cue for clean tabletop blocks/boxes when no VLM is configured."""
    q = _sanitize_color_query(query)
    if not q:
        return None
    hsv = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2HSV)
    mask: np.ndarray | None = None
    if any(k in q for k in ("红", "red")):
        m1 = cv2.inRange(hsv, np.array([0, 90, 60]), np.array([12, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([168, 90, 60]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
    elif any(k in q for k in ("蓝", "blue")):
        mask = cv2.inRange(hsv, np.array([95, 85, 55]), np.array([135, 255, 255]))
    elif any(k in q for k in ("绿", "green")):
        mask = cv2.inRange(hsv, np.array([38, 70, 50]), np.array([88, 255, 255]))
    elif any(k in q for k in ("黄", "yellow")):
        mask = cv2.inRange(hsv, np.array([18, 90, 80]), np.array([36, 255, 255]))
    elif any(k in q for k in ("白", "white")):
        mask = cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 48, 255]))
    if mask is None:
        return None
    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _find_best_color_bbox(
    frame: RgbdFramePacket,
    query: str,
    *,
    min_depth_m: float,
    max_depth_m: float,
) -> tuple[list[float], np.ndarray] | None:
    h, w = frame.rgb_bgr.shape[:2]
    cmask = _color_hsv_mask(frame.rgb_bgr, query)
    if cmask is None:
        return None
    # Intersect with valid finite depth so background walls/sky are ignored
    valid_d = np.isfinite(frame.depth_m) & (frame.depth_m >= min_depth_m) & (frame.depth_m <= max_depth_m)
    cmask = np.where(valid_d, cmask, 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cmask, connectivity=8)
    min_area = max(35, int(0.0005 * h * w))
    max_area = int(0.45 * h * w)
    best_idx = -1
    best_area = 0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area and area > best_area:
            best_area = area
            best_idx = idx
    if best_idx < 0:
        return None
    comp_mask = labels == best_idx
    x = int(stats[best_idx, cv2.CC_STAT_LEFT])
    y = int(stats[best_idx, cv2.CC_STAT_TOP])
    bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
    bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
    bbox_norm = [
        max(0.0, x / float(w)),
        max(0.0, y / float(h)),
        min(1.0, (x + bw) / float(w)),
        min(1.0, (y + bh) / float(h)),
    ]
    return bbox_norm, comp_mask


def _resolve_2d_prompt_sync(
    frame: RgbdFramePacket,
    target: GraspTarget,
    *,
    detector: Any = None,
    min_depth_m: float = 0.05,
    max_depth_m: float = 2.0,
) -> tuple[list[float] | None, list[float] | None, np.ndarray | None, str, str]:
    """Resolve `(bbox_norm, point_norm, precomputed_mask, label, method_hint)`."""
    label = (target.label or target.object_id or "").strip()
    if target.bbox_norm is not None:
        return [float(v) for v in target.bbox_norm], target.point_norm, None, label, "explicit_bbox"
    if target.point_norm is not None:
        return None, [float(v) for v in target.point_norm], None, label, "explicit_point"
    if target.fg_points_norm:
        pt = [float(v) for v in target.fg_points_norm[0]]
        return None, pt, None, label, "explicit_fg_point"

    if not label:
        raise ValueError("RGB-D 3D 定位需要提供 target_query、bbox_norm 或 point_norm。")

    # 1. Try UnifiedObjectDetector (VLM open-vocabulary / YOLO / YuNet) when available
    if detector is not None:
        try:
            det_res = None
            if hasattr(detector, "detect_async"):
                try:
                    asyncio.get_running_loop()
                    # Already inside an event loop; caller should use async path. Skip nested run().
                except RuntimeError:
                    det_res = asyncio.run(detector.detect_async(frame.rgb_bgr, query=label))
            elif hasattr(detector, "detect"):
                det_res = detector.detect(frame.rgb_bgr, query=label)
            if det_res is not None and getattr(det_res, "best_match", None) is not None:
                match = det_res.best_match
                det_used = str(getattr(det_res, "detector_used", ""))
                if det_used == "yolo":
                    classes = match_coco_classes(label)
                    matches = [item for item in det_res.detections if item.label in classes]
                    if len(matches) == 1:
                        match = matches[0]
                    else:
                        match = None
                if match is not None:
                    return [float(v) for v in match.bbox_norm], None, None, label, f"detector_{det_used or 'auto'}"
        except Exception:
            pass

    # 2. Synthetic mock rendered metadata fallback (deterministic unit/integration tests)
    rendered = _match_rendered_object_bbox(frame, label)
    if rendered is not None:
        return rendered[0], None, None, rendered[1], "rendered_bbox"

    # 3. Color + valid-depth blob segmentation fallback (enables zero-API-key MuJoCo / tabletop color blocks)
    color_hit = _find_best_color_bbox(frame, label, min_depth_m=min_depth_m, max_depth_m=max_depth_m)
    if color_hit is not None:
        return color_hit[0], None, color_hit[1], label, "hsv_color_depth"

    raise LookupError(
        f"未能在 RGB-D 画面中定位目标「{label}」。"
        "请确认目标在相机视野内，已配置多模态 VLM 检测器，或直接传入归一化 bbox_norm / point_norm。"
    )


async def _resolve_2d_prompt_async(
    frame: RgbdFramePacket,
    target: GraspTarget,
    *,
    detector: Any = None,
    min_depth_m: float = 0.05,
    max_depth_m: float = 2.0,
) -> tuple[list[float] | None, list[float] | None, np.ndarray | None, str, str]:
    label = (target.label or target.object_id or "").strip()
    if target.bbox_norm is not None:
        return [float(v) for v in target.bbox_norm], target.point_norm, None, label, "explicit_bbox"
    if target.point_norm is not None:
        return None, [float(v) for v in target.point_norm], None, label, "explicit_point"
    if target.fg_points_norm:
        pt = [float(v) for v in target.fg_points_norm[0]]
        return None, pt, None, label, "explicit_fg_point"

    if not label:
        raise ValueError("RGB-D 3D 定位需要提供 target_query、bbox_norm 或 point_norm。")

    if detector is not None and hasattr(detector, "detect_async"):
        try:
            det_res = await detector.detect_async(frame.rgb_bgr, query=label)
            if det_res is not None and getattr(det_res, "best_match", None) is not None:
                match = det_res.best_match
                det_used = str(getattr(det_res, "detector_used", ""))
                if det_used == "yolo":
                    classes = match_coco_classes(label)
                    matches = [item for item in det_res.detections if item.label in classes]
                    match = matches[0] if len(matches) == 1 else None
                if match is not None:
                    return [float(v) for v in match.bbox_norm], None, None, label, f"detector_{det_used or 'auto'}"
        except Exception:
            pass

    rendered = _match_rendered_object_bbox(frame, label)
    if rendered is not None:
        return rendered[0], None, None, rendered[1], "rendered_bbox"

    color_hit = _find_best_color_bbox(frame, label, min_depth_m=min_depth_m, max_depth_m=max_depth_m)
    if color_hit is not None:
        return color_hit[0], None, color_hit[1], label, "hsv_color_depth"

    raise LookupError(
        f"未能在 RGB-D 画面中定位目标「{label}」。"
        "请确认目标在相机视野内，已配置多模态 VLM 检测器，或直接传入归一化 bbox_norm / point_norm。"
    )


def _extract_pixel_mask(
    frame: RgbdFramePacket,
    *,
    bbox_norm: list[float] | None,
    point_norm: list[float] | None,
    precomputed_mask: np.ndarray | None,
    segmenter: Any = None,
) -> tuple[np.ndarray, str]:
    h, w = frame.depth_m.shape[:2]
    if precomputed_mask is not None and precomputed_mask.shape == (h, w) and np.any(precomputed_mask):
        return precomputed_mask.astype(bool), "color_mask"

    # Try FastSAM pixel-level instance mask refinement when available
    if segmenter is not None and hasattr(segmenter, "segment"):
        try:
            if bbox_norm is not None:
                seg_res, masks = segmenter.segment(
                    frame.rgb_bgr,
                    prompt_mode="box",
                    bbox=tuple(float(v) for v in bbox_norm[:4]),
                    max_masks=3,
                    include_polygon=False,
                )
            elif point_norm is not None:
                seg_res, masks = segmenter.segment(
                    frame.rgb_bgr,
                    prompt_mode="point",
                    points=[(float(point_norm[0]), float(point_norm[1]))],
                    point_labels=[1],
                    max_masks=3,
                    include_polygon=False,
                )
            else:
                seg_res, masks = None, []
            if seg_res is not None and getattr(seg_res, "ok", False) and masks:
                m0 = np.asarray(masks[0], dtype=bool)
                if m0.shape != (h, w):
                    m0 = cv2.resize(m0.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                if int(np.count_nonzero(m0)) >= 12:
                    return m0, "fastsam_mask"
        except Exception:
            pass

    mask = np.zeros((h, w), dtype=bool)
    if bbox_norm is not None:
        x1, y1, x2, y2 = [float(v) for v in bbox_norm[:4]]
        px1 = max(0, min(w - 1, int(round(x1 * w))))
        py1 = max(0, min(h - 1, int(round(y1 * h))))
        px2 = max(px1 + 1, min(w, int(round(x2 * w))))
        py2 = max(py1 + 1, min(h, int(round(y2 * h))))
        # Use central 70% interior to exclude background desk edges around bounding box corners
        bw, bh = px2 - px1, py2 - py1
        mx = int(round(bw * 0.15)) if bw >= 12 else 0
        my = int(round(bh * 0.15)) if bh >= 12 else 0
        mask[py1 + my : max(py1 + my + 1, py2 - my), px1 + mx : max(px1 + mx + 1, px2 - mx)] = True
        return mask, "bbox_interior"

    assert point_norm is not None
    cx = max(0, min(w - 1, int(round(float(point_norm[0]) * w))))
    cy = max(0, min(h - 1, int(round(float(point_norm[1]) * h))))
    rad = max(4, min(14, int(round(min(w, h) * 0.015))))
    mask[max(0, cy - rad) : min(h, cy + rad + 1), max(0, cx - rad) : min(w, cx + rad + 1)] = True
    return mask, "point_neighborhood"


def _wrap_angle_pi(yaw_rad: float) -> float:
    return float(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad)))


def _compute_localized_object_from_mask(
    frame: RgbdFramePacket,
    mask: np.ndarray,
    *,
    arm_state: ArmState,
    calibration: CalibrationTransform,
    label: str,
    bbox_norm: list[float] | None,
    point_norm: list[float] | None,
    top_end_point_norm: list[float] | None = None,
    grasp_along_axis_ratio: float = 0.0,
    method: str,
    min_depth_m: float = 0.05,
    max_depth_m: float = 2.00,
    floor_z_m: float = 0.005,
) -> LocalizedObject3D:
    depth = np.asarray(frame.depth_m, dtype=np.float32)
    h, w = depth.shape[:2]
    k_mat = np.asarray(frame.intrinsics_k, dtype=np.float64).reshape(3, 3)
    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
    if fx <= 1.0 or fy <= 1.0:
        raise ValueError("无效的相机内参矩阵 intrinsics_k。")

    valid = mask & np.isfinite(depth) & (depth >= float(min_depth_m)) & (depth <= float(max_depth_m))
    total_mask_px = max(1, int(np.count_nonzero(mask)))
    valid_px = int(np.count_nonzero(valid))
    if valid_px < 5:
        raise ValueError(
            f"目标区域有效深度点不足（仅 {valid_px} 点，有效测距范围 {min_depth_m:.2f}–{max_depth_m:.2f}m）。"
            "请检查目标是否在深度相机有效量程内（如 D405 为 7–50cm）。"
        )

    ys, xs = np.where(valid)
    ds = depth[ys, xs].astype(np.float64)

    # Subsample deterministically if huge mask to keep latency < 5ms
    if ds.size > 4000:
        stride = max(1, ds.size // 4000)
        ys, xs, ds = ys[::stride], xs[::stride], ds[::stride]

    # Unproject pixels into camera optical frame (X right, Y down, Z forward)
    x_c = (xs.astype(np.float64) - cx) * ds / fx
    y_c = (ys.astype(np.float64) - cy) * ds / fy
    pts_cam = np.stack([x_c, y_c, ds], axis=-1)

    # Transform to base_link via full 6-DoF SE(3) (dynamic T_base_ee @ T_ee_cam for eye_in_hand)
    pts_base = calibration.camera_points_to_base(pts_cam, ee_pose=arm_state.ee_pose)

    # Separate elevated object pixels from desk plane (z ~= 0) if sufficient elevated points exist
    elevated = pts_base[:, 2] > 0.004
    if int(np.count_nonzero(elevated)) >= max(8, int(pts_base.shape[0] * 0.20)):
        pts_obj = pts_base[elevated]
    else:
        pts_obj = pts_base

    # Robust MAD outlier rejection on XYZ
    med = np.median(pts_obj, axis=0)
    abs_dev = np.abs(pts_obj - med)
    mad = np.maximum(np.median(abs_dev, axis=0), 0.004)
    inliers = np.all(abs_dev <= 3.5 * mad, axis=1)
    if int(np.count_nonzero(inliers)) >= 5:
        pts_obj = pts_obj[inliers]

    # Estimate object height & top surface in base_link
    top_z = float(np.percentile(pts_obj[:, 2], 90))
    # Focus XY centroid & footprint on upper surface points so angled side-walls don't bias top center
    upper_sel = pts_obj[:, 2] >= (top_z - max(0.010, 0.25 * max(top_z, 0.01)))
    pts_top = pts_obj[upper_sel] if int(np.count_nonzero(upper_sel)) >= 5 else pts_obj

    center_x = float(np.median(pts_top[:, 0]))
    center_y = float(np.median(pts_top[:, 1]))
    raw_bottom_z = max(0.0, float(np.percentile(pts_obj[:, 2], 5)))
    bottom_z = raw_bottom_z

    # Detect recessed cavities / rack holes (e.g. FastSAM masking ONLY the dark pit inside a tube-rack
    # socket at z~2cm while the surrounding rack rim sits at z~8cm!) and sample the surrounding
    # support surface height `support_z_m` so cylinders/tubes resting on a desk or shelf recover
    # their full diameter instead of only their visible upper half-arc!
    is_cavity = False
    cavity_bottom_z_m: float | None = None
    support_z_m: float | None = None
    inner_u8: np.ndarray | None = None
    place_top_z = top_z
    mask_u8 = mask.astype(np.uint8)
    mask_ys, mask_xs = np.where(mask)
    if mask_ys.size >= 16:
        span_px = min(
            int(mask_xs.max() - mask_xs.min() + 1),
            int(mask_ys.max() - mask_ys.min() + 1),
        )
        collar_r = max(5, min(14, int(round(0.22 * span_px))))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * collar_r + 1, 2 * collar_r + 1))
        dilated = cv2.dilate(mask_u8, kernel) > 0
        collar_valid = (
            dilated
            & (~mask)
            & np.isfinite(depth)
            & (depth >= float(min_depth_m))
            & (depth <= float(max_depth_m))
        )
        if int(np.count_nonzero(collar_valid)) >= 20:
            c_ys, c_xs = np.where(collar_valid)
            c_ds = depth[c_ys, c_xs].astype(np.float64)
            if c_ds.size > 1500:
                c_stride = max(1, c_ds.size // 1500)
                c_ys, c_xs, c_ds = c_ys[::c_stride], c_xs[::c_stride], c_ds[::c_stride]
            c_pts_cam = np.stack(
                [
                    (c_xs.astype(np.float64) - cx) * c_ds / fx,
                    (c_ys.astype(np.float64) - cy) * c_ds / fy,
                    c_ds,
                ],
                axis=-1,
            )
            c_pts_base = calibration.camera_points_to_base(c_pts_cam, ee_pose=arm_state.ee_pose)
            rim_med_z = float(np.percentile(c_pts_base[:, 2], 50))
            rim_p80_z = float(np.percentile(c_pts_base[:, 2], 80))
            if rim_med_z > top_z + 0.015 and rim_p80_z > top_z + 0.015:
                is_cavity = True
                cavity_bottom_z_m = round(max(0.0, float(np.percentile(pts_obj[:, 2], 15))), 4)
                place_top_z = rim_p80_z
        # Sample an outer support-surface ring strictly outside the full object footprint
        # (for bbox_interior, exclude the entire bbox_norm so we never sample the tube's own sides!)
        if not is_cavity:
            if bbox_norm is not None and "bbox_interior" in method:
                inner_u8 = np.zeros((h, w), dtype=np.uint8)
                bx1 = max(0, min(w - 1, int(round(float(bbox_norm[0]) * w))))
                by1 = max(0, min(h - 1, int(round(float(bbox_norm[1]) * h))))
                bx2 = max(bx1 + 1, min(w, int(round(float(bbox_norm[2]) * w))))
                by2 = max(by1 + 1, min(h, int(round(float(bbox_norm[3]) * h))))
                inner_u8[by1:by2, bx1:bx2] = 1
            else:
                inner_r = max(3, min(10, int(round(0.18 * span_px))))
                inner_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inner_r + 1, 2 * inner_r + 1))
                inner_u8 = (cv2.dilate(mask_u8, inner_k) > 0).astype(np.uint8)
            outer_r = max(10, min(28, int(round(0.45 * span_px)) + 6))
            outer_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * outer_r + 1, 2 * outer_r + 1))
            outer_ring = (
                (cv2.dilate(inner_u8, outer_k) > 0)
                & (inner_u8 == 0)
                & np.isfinite(depth)
                & (depth >= float(min_depth_m))
                & (depth <= float(max_depth_m))
            )
            if int(np.count_nonzero(outer_ring)) >= 16:
                s_ys, s_xs = np.where(outer_ring)
                s_ds = depth[s_ys, s_xs].astype(np.float64)
                if s_ds.size > 1500:
                    s_stride = max(1, s_ds.size // 1500)
                    s_ys, s_xs, s_ds = s_ys[::s_stride], s_xs[::s_stride], s_ds[::s_stride]
                s_pts_cam = np.stack(
                    [
                        (s_xs.astype(np.float64) - cx) * s_ds / fx,
                        (s_ys.astype(np.float64) - cy) * s_ds / fy,
                        s_ds,
                    ],
                    axis=-1,
                )
                s_pts_base = calibration.camera_points_to_base(s_pts_cam, ee_pose=arm_state.ee_pose)
                support_z_m = max(0.0, float(np.percentile(s_pts_base[:, 2], 15)))

    # Detect minor uniform positive tabletop depth zero-bias (e.g. D405 reading +5..15 mm on dark desk)
    # by cross-checking the object's outer support ring against the broader visible tabletop plane.
    desk_z_bias_m = 0.0
    if not is_cavity and support_z_m is not None and inner_u8 is not None and 0.002 < support_z_m <= 0.016:
        bg_stride = max(2, min(4, min(h, w) // 80))
        d_sub = depth[::bg_stride, ::bg_stride]
        exc_sub = inner_u8[::bg_stride, ::bg_stride] > 0
        bg_valid = (~exc_sub) & np.isfinite(d_sub) & (d_sub >= float(min_depth_m)) & (d_sub <= float(max_depth_m))
        if int(np.count_nonzero(bg_valid)) >= 40:
            by_s, bx_s = np.where(bg_valid)
            bg_ys = (by_s * bg_stride).astype(np.float64)
            bg_xs = (bx_s * bg_stride).astype(np.float64)
            bg_ds = d_sub[by_s, bx_s].astype(np.float64)
            if bg_ds.size > 2500:
                step_bg = max(1, bg_ds.size // 2500)
                bg_ys, bg_xs, bg_ds = bg_ys[::step_bg], bg_xs[::step_bg], bg_ds[::step_bg]
            bg_pts_cam = np.stack(
                [(bg_xs - cx) * bg_ds / fx, (bg_ys - cy) * bg_ds / fy, bg_ds],
                axis=-1,
            )
            bg_pts_base = calibration.camera_points_to_base(bg_pts_cam, ee_pose=arm_state.ee_pose)
            desk_z_bias_m = estimate_tabletop_desk_z_bias(
                bg_pts_base[:, 2],
                support_z_m=support_z_m,
                is_cavity=is_cavity,
            )

    # Compute minimal oriented bounding rectangle in base_link XY plane (mm precision via cv2.minAreaRect)
    xy_mm = (pts_top[:, :2] * 1000.0).astype(np.float32)
    yaw_rad = 0.0
    if xy_mm.shape[0] >= 5:
        rect = cv2.minAreaRect(xy_mm)
        (rcx_mm, rcy_mm), (rw_mm, rh_mm), angle_deg = rect
        center_x = float(rcx_mm) / 1000.0
        center_y = float(rcy_mm) / 1000.0
        dim_a = max(0.012, float(rw_mm) / 1000.0)
        dim_b = max(0.012, float(rh_mm) / 1000.0)
        theta = math.radians(float(angle_deg))
        # OpenCV minAreaRect angle_deg is the direction of the `width` edge (`rw_mm`).
        # We want the gripper jaw opening axis (+Y_end, rotated by `yaw` from +Y_base)
        # to align with the SHORTER side of the block so the parallel jaws straddle it cleanly!
        # At yaw, +Y_end points along (-sin(yaw), cos(yaw)), i.e. angle = yaw + pi/2.
        # Therefore setting jaw_axis_angle = shorter_edge_angle => yaw = shorter_edge_angle - pi/2.
        if dim_a <= dim_b:
            width_along_jaw = dim_a
            length_m = dim_b
            shorter_axis_angle = theta
        else:
            width_along_jaw = dim_b
            length_m = dim_a
            shorter_axis_angle = theta + 0.5 * math.pi
        yaw_rad = _normalize_jaw_yaw(shorter_axis_angle - 0.5 * math.pi)
    else:
        span_xy = np.ptp(pts_top[:, :2], axis=0)
        dim_x = max(0.015, float(span_xy[0]))
        dim_y = max(0.015, float(span_xy[1]))
        width_along_jaw = min(dim_x, dim_y)
        length_m = max(dim_x, dim_y)

    # Recover full resting height for self-occluded blocks & cylinders without pulling slender
    # bridging objects (e.g. a pen resting across a 4 cm open box rim) down to the floor below.
    # Note: `bbox_interior` intentionally crops to the central 60% of `bbox_norm`, so un-scale
    # its minor footprint width before testing the slender-object aspect/thickness ceiling.
    eff_footprint_w = (width_along_jaw / 0.60) if "bbox_interior" in method else width_along_jaw
    eff_footprint_l = (length_m / 0.60) if "bbox_interior" in method else length_m
    bottom_z = recover_resting_bottom_z(
        top_z_m=top_z,
        raw_bottom_z_m=raw_bottom_z,
        support_z_m=support_z_m,
        length_m=eff_footprint_l,
        width_m=eff_footprint_w,
        is_cavity=is_cavity,
        flat_span_thresh_m=0.012,
    )
    height_m = max(0.012, top_z - bottom_z)

    # Orient the object's principal long axis (+Z_end under top-down pitch=+pi/2) toward
    # `top_end_point_norm` when provided (e.g. centrifuge tube blue cap -> faces UP when stood vertical!).
    directed_axis = False
    if top_end_point_norm is not None and len(top_end_point_norm) == 2:
        tu = max(0, min(w - 1, int(round(float(top_end_point_norm[0]) * w))))
        tv = max(0, min(h - 1, int(round(float(top_end_point_norm[1]) * h))))
        r_px = max(3, min(10, int(round(min(w, h) * 0.012))))
        patch = depth[max(0, tv - r_px) : min(h, tv + r_px + 1), max(0, tu - r_px) : min(w, tu + r_px + 1)]
        p_valid = patch[np.isfinite(patch) & (patch >= float(min_depth_m)) & (patch <= float(max_depth_m))]
        top_d = float(np.median(p_valid)) if p_valid.size >= 3 else float(np.median(ds))
        top_cam = np.array([[(tu - cx) * top_d / fx, (tv - cy) * top_d / fy, top_d]], dtype=np.float64)
        top_base = calibration.camera_points_to_base(top_cam, ee_pose=arm_state.ee_pose)[0]
        v_top_xy = np.array([float(top_base[0]) - center_x, float(top_base[1]) - center_y], dtype=np.float64)
        if float(np.linalg.norm(v_top_xy)) > 0.005:
            # At top-down pitch=+pi/2, +Z_end in base_link is (cos(yaw), sin(yaw), 0).
            axis_xy = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=np.float64)
            if float(np.dot(v_top_xy, axis_xy)) < 0.0:
                yaw_rad = _wrap_angle_pi(yaw_rad + math.pi)
            else:
                yaw_rad = _wrap_angle_pi(yaw_rad)
            directed_axis = True

    # Optional shift along +Z_end (e.g. +0.25 -> grasp nearer the blue cap so tube inserts deeper cleanly)
    axis_ratio = max(-0.42, min(0.42, float(grasp_along_axis_ratio)))
    shift_m = axis_ratio * length_m
    grasp_x = center_x + shift_m * math.cos(yaw_rad)
    grasp_y = center_y + shift_m * math.sin(yaw_rad)
    upright_lower_overhang_m = max(0.010, (0.5 + axis_ratio) * length_m)

    # Compute safe top-down fingertip grasp Z (`end_link` is the distal fingertip in ReBot_Arm_DM.urdf;
    # gripping pad spans 6.5 cm upward, so wrap close to bottom_z while clearing desk floor & tall tops).
    z_grasp = compute_top_down_fingertip_grasp_z(
        top_z_m=top_z,
        bottom_z_m=bottom_z,
        floor_z_m=floor_z_m,
        desk_z_bias_m=desk_z_bias_m,
    )
    eff_bottom_z = max(0.0, bottom_z - desk_z_bias_m)
    eff_place_top_z = max(eff_bottom_z + 0.005, place_top_z - desk_z_bias_m) if not is_cavity else place_top_z
    grasp_offset_from_bottom = max(0.005, z_grasp - eff_bottom_z)

    # B601 end_link top-down convention: pitch = +pi/2 (+X_end straight down along -Z_base)
    top_down_pitch = math.pi / 2.0
    grasp_pose = Pose3D(
        x=round(grasp_x, 5),
        y=round(grasp_y, 5),
        z=round(z_grasp, 5),
        roll=0.0,
        pitch=round(top_down_pitch, 6),
        yaw=round(yaw_rad, 6),
        frame_id="base_link",
        unit="m",
        source="rgbd_camera",
        calibration_version=calibration.version,
    )
    place_top_pose = Pose3D(
        x=round(center_x, 5),
        y=round(center_y, 5),
        z=round(eff_place_top_z, 5),
        roll=0.0,
        pitch=round(top_down_pitch, 6),
        yaw=round(yaw_rad, 6),
        frame_id="base_link",
        unit="m",
        source="rgbd_camera",
        calibration_version=calibration.version,
    )

    if bbox_norm is None:
        bbox_norm = [
            round(float(xs.min()) / w, 4),
            round(float(ys.min()) / h, 4),
            round(float(xs.max() + 1) / w, 4),
            round(float(ys.max() + 1) / h, 4),
        ]

    grasp_pose_dict = grasp_pose.model_dump()
    grasp_pose_dict["directed_axis"] = directed_axis
    grasp_pose_dict["object_length_m"] = round(length_m, 4)
    grasp_pose_dict["upright_lower_overhang_m"] = round(upright_lower_overhang_m, 4)

    place_top_dict = place_top_pose.model_dump()
    aspect_ratio = length_m / max(width_along_jaw, 1e-4)
    # Nearly-square / circular footprints (cubes, square boxes, cups) have 90-deg rotational symmetry
    # so downstream placement can pick the shortest wrist rotation without altering alignment;
    # elongated rectangles preserve exact 180-deg long-axis alignment.
    place_top_dict["yaw_symmetry_deg"] = 90 if aspect_ratio <= 1.25 else 180
    if is_cavity:
        place_top_dict["is_cavity"] = True
        place_top_dict["cavity_bottom_z_m"] = cavity_bottom_z_m

    return LocalizedObject3D(
        label=label,
        bbox_norm=[round(float(v), 4) for v in bbox_norm],
        point_norm=[round(float(v), 4) for v in point_norm] if point_norm is not None else [
            round(0.5 * (bbox_norm[0] + bbox_norm[2]), 4),
            round(0.5 * (bbox_norm[1] + bbox_norm[3]), 4),
        ],
        centroid_base_m=[round(center_x, 4), round(center_y, 4), round(eff_bottom_z + 0.5 * height_m, 4)],
        grasp_pose_base=grasp_pose_dict,
        place_top_pose_base=place_top_dict,
        dimensions_m=[round(length_m, 4), round(width_along_jaw, 4), round(height_m, 4)],
        top_surface_z_m=round(eff_place_top_z, 4),
        bottom_z_m=round(eff_bottom_z, 4),
        height_m=round(height_m, 4),
        length_m=round(length_m, 4),
        yaw_rad=round(yaw_rad, 4),
        width_along_jaw_m=round(width_along_jaw, 4),
        grasp_offset_from_bottom_m=round(grasp_offset_from_bottom, 4),
        upright_lower_overhang_m=round(upright_lower_overhang_m, 4),
        directed_axis=directed_axis,
        is_cavity=is_cavity,
        cavity_bottom_z_m=cavity_bottom_z_m,
        depth_stats={
            "median_m": round(float(np.median(ds)), 4),
            "min_m": round(float(np.min(ds)), 4),
            "max_m": round(float(np.max(ds)), 4),
            "valid_points": valid_px,
            "valid_ratio": round(valid_px / float(total_mask_px), 3),
            "desk_z_bias_m": round(desk_z_bias_m, 4),
        },
        camera_frame=frame.camera_frame,
        calibration_version=calibration.version,
        calibration_source=calibration.calibration_source,
        hand_eye_mode=calibration.hand_eye_mode,
        method=method,
    )


def localize_target_in_rgbd(
    frame: RgbdFramePacket,
    target: GraspTarget,
    *,
    arm_state: ArmState,
    calibration: CalibrationTransform,
    detector: Any = None,
    segmenter: Any = None,
    min_depth_m: float = 0.05,
    max_depth_m: float = 2.00,
    floor_z_m: float = 0.005,
) -> tuple[LocalizedObject3D, np.ndarray]:
    """Synchronous 3D RGB-D object localization returning `(LocalizedObject3D, pixel_mask)`."""
    bbox_norm, point_norm, pre_mask, label, det_method = _resolve_2d_prompt_sync(
        frame, target, detector=detector, min_depth_m=min_depth_m, max_depth_m=max_depth_m
    )
    mask, mask_method = _extract_pixel_mask(
        frame, bbox_norm=bbox_norm, point_norm=point_norm, precomputed_mask=pre_mask, segmenter=segmenter
    )
    loc = _compute_localized_object_from_mask(
        frame,
        mask,
        arm_state=arm_state,
        calibration=calibration,
        label=label,
        bbox_norm=bbox_norm,
        point_norm=point_norm,
        top_end_point_norm=target.top_end_point_norm,
        grasp_along_axis_ratio=target.grasp_along_axis_ratio,
        method=f"{det_method}+{mask_method}",
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        floor_z_m=floor_z_m,
    )
    return loc, mask


async def localize_target_in_rgbd_async(
    frame: RgbdFramePacket,
    target: GraspTarget,
    *,
    arm_state: ArmState,
    calibration: CalibrationTransform,
    detector: Any = None,
    segmenter: Any = None,
    min_depth_m: float = 0.05,
    max_depth_m: float = 2.00,
    floor_z_m: float = 0.005,
) -> tuple[LocalizedObject3D, np.ndarray]:
    """Async 3D RGB-D object localization (awaits VLM detector cleanly without blocking event loop)."""
    bbox_norm, point_norm, pre_mask, label, det_method = await _resolve_2d_prompt_async(
        frame, target, detector=detector, min_depth_m=min_depth_m, max_depth_m=max_depth_m
    )

    def _finish() -> tuple[LocalizedObject3D, np.ndarray]:
        mask, mask_method = _extract_pixel_mask(
            frame, bbox_norm=bbox_norm, point_norm=point_norm, precomputed_mask=pre_mask, segmenter=segmenter
        )
        loc = _compute_localized_object_from_mask(
            frame,
            mask,
            arm_state=arm_state,
            calibration=calibration,
            label=label,
            bbox_norm=bbox_norm,
            point_norm=point_norm,
            top_end_point_norm=target.top_end_point_norm,
            grasp_along_axis_ratio=target.grasp_along_axis_ratio,
            method=f"{det_method}+{mask_method}",
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            floor_z_m=floor_z_m,
        )
        return loc, mask

    return await asyncio.to_thread(_finish)


def project_base_point_to_camera_uv(
    point_base_m: list[float] | tuple[float, float, float] | np.ndarray,
    *,
    arm_state: ArmState,
    calibration: CalibrationTransform,
    intrinsics_k: np.ndarray,
    width: int,
    height: int,
    dist_coeffs: np.ndarray | None = None,
    margin_norm: float = 0.04,
) -> tuple[float, float] | None:
    """Project a 3D `base_link` point into a camera's normalized image coordinates `[u_norm, v_norm]`.

    Used by Dual RGB-D coarse-to-fine handoff to associate a global-camera 3D target unambiguously
    inside the close-range wrist D405 image at approach hover without extra LLM calls.
    Returns `None` if the point lies behind the camera or outside the safe inner FOV margin.
    """
    if width <= 0 or height <= 0 or not calibration.valid:
        return None
    try:
        t_bc = calibration.camera_to_base_matrix(ee_pose=arm_state.ee_pose)
    except Exception:
        return None
    r_bc = t_bc[:3, :3]
    p_bc = t_bc[:3, 3]
    pt_b = np.asarray(point_base_m, dtype=np.float64).reshape(3)
    pt_c = r_bc.T @ (pt_b - p_bc)
    if not np.isfinite(pt_c).all() or float(pt_c[2]) <= 0.03:
        return None

    k = np.asarray(intrinsics_k, dtype=np.float64).reshape(3, 3)
    if dist_coeffs is not None and np.any(np.abs(np.asarray(dist_coeffs, dtype=np.float64)) > 1e-9):
        img_pts, _ = cv2.projectPoints(
            pt_c.reshape(1, 1, 3),
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
            k,
            np.asarray(dist_coeffs, dtype=np.float64),
        )
        u_px, v_px = float(img_pts[0, 0, 0]), float(img_pts[0, 0, 1])
    else:
        fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
        if fx <= 1e-6 or fy <= 1e-6:
            return None
        u_px = fx * (float(pt_c[0]) / float(pt_c[2])) + cx
        v_px = fy * (float(pt_c[1]) / float(pt_c[2])) + cy

    u_norm = u_px / float(width)
    v_norm = v_px / float(height)
    lo = max(0.0, float(margin_norm))
    hi = min(1.0, 1.0 - lo)
    if not (lo <= u_norm <= hi and lo <= v_norm <= hi):
        return None
    return (round(u_norm, 5), round(v_norm, 5))


def localize_foreground_near_point_in_rgbd(
    frame: RgbdFramePacket,
    point_norm: list[float] | tuple[float, float],
    *,
    arm_state: ArmState,
    calibration: CalibrationTransform,
    segmenter: Any = None,
    label: str = "",
    min_depth_m: float = 0.05,
    max_depth_m: float = 2.00,
    floor_z_m: float = 0.005,
    height_above_floor_m: float = 0.008,
    max_search_dist_norm: float = 0.22,
) -> tuple[LocalizedObject3D, np.ndarray]:
    """Segment & localize the foreground object nearest a reprojected normalized point.

    Designed for Dual RGB-D wrist hover refinement:
    1. If a FastSAM segmenter is available, tries point-prompted segmentation first.
    2. Otherwise computes exact `z_base` above the tabletop from metric depth + extrinsics
       and picks the elevated connected component containing (or closest to) `point_norm`.
       This recovers the true object centroid even when the global coarse estimate is
       biased by 1-2cm and reprojects off-center on the object (or just beside its edge).
    3. Falls back cleanly to standard `localize_target_in_rgbd(..., point_norm=...)` for
       ultra-thin flat items (< `height_above_floor_m` above desk).
    """
    h, w = frame.depth_m.shape[:2]
    pt = [float(point_norm[0]), float(point_norm[1])]
    cx = max(0, min(w - 1, int(round(pt[0] * w))))
    cy = max(0, min(h - 1, int(round(pt[1] * h))))
    max_area = int(0.45 * h * w)

    # 1. Optional FastSAM point-prompted mask
    if segmenter is not None and hasattr(segmenter, "segment"):
        try:
            seg_res, masks = segmenter.segment(
                frame.rgb_bgr,
                prompt_mode="point",
                points=[(pt[0], pt[1])],
                point_labels=[1],
                max_masks=3,
                include_polygon=False,
            )
            if seg_res is not None and getattr(seg_res, "ok", False) and masks:
                m0 = np.asarray(masks[0], dtype=bool)
                if m0.shape != (h, w):
                    m0 = cv2.resize(m0.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                area = int(np.count_nonzero(m0))
                if 16 <= area <= max_area:
                    ys, xs = np.nonzero(m0)
                    bbox = [
                        float(xs.min()) / float(w),
                        float(ys.min()) / float(h),
                        float(xs.max() + 1) / float(w),
                        float(ys.max() + 1) / float(h),
                    ]
                    loc = _compute_localized_object_from_mask(
                        frame,
                        m0,
                        arm_state=arm_state,
                        calibration=calibration,
                        label=label,
                        bbox_norm=bbox,
                        point_norm=pt,
                        method="wrist_refine_fastsam",
                        min_depth_m=min_depth_m,
                        max_depth_m=max_depth_m,
                        floor_z_m=floor_z_m,
                    )
                    return loc, m0
        except Exception:
            pass

    # 2. Metric depth height-above-table connected component around reprojected point
    depth = np.asarray(frame.depth_m, dtype=np.float64)
    k = np.asarray(frame.intrinsics_k, dtype=np.float64).reshape(3, 3)
    fx, fy, kcx, kcy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
    if fx > 1e-6 and fy > 1e-6 and calibration.valid:
        t_bc = calibration.camera_to_base_matrix(ee_pose=arm_state.ee_pose)
        valid = np.isfinite(depth) & (depth >= min_depth_m) & (depth <= max_depth_m)
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        x_cam = (uu - kcx) / fx * depth
        y_cam = (vv - kcy) / fy * depth
        z_base = t_bc[2, 0] * x_cam + t_bc[2, 1] * y_cam + t_bc[2, 2] * depth + t_bc[2, 3]
        fg = valid & (z_base >= (float(floor_z_m) + float(height_above_floor_m)))
        num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(
            fg.astype(np.uint8), connectivity=8
        )
        chosen_lbl = 0
        seed_lbl = int(labels[cy, cx])
        if seed_lbl > 0:
            area = int(stats[seed_lbl, cv2.CC_STAT_AREA])
            if 16 <= area <= max_area:
                chosen_lbl = seed_lbl
        if chosen_lbl == 0 and num_labels > 1:
            max_dist_px = float(max_search_dist_norm) * float(min(w, h))
            best_d2 = max_dist_px * max_dist_px
            for lbl in range(1, num_labels):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if not (16 <= area <= max_area):
                    continue
                ys, xs = np.nonzero(labels == lbl)
                d2 = float(np.min((xs - cx) ** 2 + (ys - cy) ** 2))
                if d2 <= best_d2:
                    best_d2 = d2
                    chosen_lbl = lbl
        if chosen_lbl > 0:
            comp_mask = labels == chosen_lbl
            ys, xs = np.nonzero(comp_mask)
            bbox = [
                float(xs.min()) / float(w),
                float(ys.min()) / float(h),
                float(xs.max() + 1) / float(w),
                float(ys.max() + 1) / float(h),
            ]
            loc = _compute_localized_object_from_mask(
                frame,
                comp_mask,
                arm_state=arm_state,
                calibration=calibration,
                label=label,
                bbox_norm=bbox,
                point_norm=pt,
                method="wrist_refine_depth_cc",
                min_depth_m=min_depth_m,
                max_depth_m=max_depth_m,
                floor_z_m=floor_z_m,
            )
            return loc, comp_mask

    # 3. Fallback for ultra-thin flat objects (< height_above_floor_m)
    return localize_target_in_rgbd(
        frame,
        GraspTarget(point_norm=pt, label=label),
        arm_state=arm_state,
        calibration=calibration,
        detector=None,
        segmenter=None,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        floor_z_m=floor_z_m,
    )


def draw_localized_rgbd_preview(
    frame: RgbdFramePacket,
    localized: LocalizedObject3D,
    mask: np.ndarray | None = None,
    *,
    min_depth_m: float = 0.06,
    max_depth_m: float = 1.50,
    arm_state: ArmState | None = None,
    calibration: CalibrationTransform | None = None,
) -> np.ndarray:
    """Render side-by-side annotated RGB + Turbo depth diagnostic visualization (with optional 6-DoF axes)."""
    rgb = frame.rgb_bgr.copy()
    h, w = rgb.shape[:2]
    if mask is not None and mask.shape[:2] == (h, w):
        overlay = rgb.copy()
        overlay[mask] = (40, 220, 120)
        cv2.addWeighted(overlay, 0.35, rgb, 0.65, 0.0, rgb)
    if localized.bbox_norm:
        x1, y1, x2, y2 = localized.bbox_norm
        p1 = (int(round(x1 * w)), int(round(y1 * h)))
        p2 = (int(round(x2 * w)), int(round(y2 * h)))
        cv2.rectangle(rgb, p1, p2, (56, 220, 120), 2)
        cx, cy, cz = localized.centroid_base_m
        tilt_tag = ""
        if localized.surface_frame_3d and localized.surface_frame_3d.get("is_tilted"):
            tilt_tag = f" tilt={localized.surface_frame_3d.get('tilt_deg', 0):.0f}deg"
        txt = f"{localized.label or 'target'} ({cx*100:.1f}, {cy*100:.1f}, {cz*100:.1f})cm{tilt_tag}"
        cv2.putText(rgb, txt, (p1[0], max(18, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (56, 220, 120), 1, cv2.LINE_AA)

    # Optional 6-DoF grasp triad & surface-normal projection overlay when calibration is available
    if arm_state is not None and calibration is not None and calibration.valid:
        def _proj(pt_b: list[float] | np.ndarray) -> tuple[int, int] | None:
            uv = project_base_point_to_camera_uv(
                pt_b,
                arm_state=arm_state,
                calibration=calibration,
                intrinsics_k=frame.intrinsics_k,
                width=w,
                height=h,
                dist_coeffs=frame.dist_coeffs,
                margin_norm=0.0,
            )
            if uv is None:
                return None
            return (int(round(uv[0] * w)), int(round(uv[1] * h)))

        # Draw top 6-DoF grasp candidate triad (+X approach=red, +Y jaw=green, +Z camera=blue)
        if localized.grasp_candidates_6d:
            from rebot_agent.world.models import _rpy_to_rotmat

            c0 = localized.grasp_candidates_6d[0]
            pb = c0.get("pose_base") or {}
            if all(k in pb for k in ("x", "y", "z")):
                origin_b = np.array([float(pb["x"]), float(pb["y"]), float(pb["z"])], dtype=np.float64)
                rot_b = _rpy_to_rotmat(float(pb.get("roll", 0.0)), float(pb.get("pitch", 0.0)), float(pb.get("yaw", 0.0)))
                o_px = _proj(origin_b)
                if o_px is not None:
                    for col_idx, bgr in ((0, (40, 40, 240)), (1, (40, 230, 80)), (2, (240, 140, 40))):
                        tip_px = _proj(origin_b + 0.045 * rot_b[:, col_idx])
                        if tip_px is not None:
                            cv2.arrowedLine(rgb, o_px, tip_px, bgr, 2, tipLength=0.25)
                    p_deg = float(c0.get("pitch_deg", 90.0))
                    strat = str(c0.get("strategy", ""))
                    cv2.putText(
                        rgb,
                        f"6D:{strat} p={p_deg:.0f}deg",
                        (max(6, o_px[0] - 40), min(h - 8, o_px[1] + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (255, 220, 40),
                        1,
                        cv2.LINE_AA,
                    )
        elif localized.surface_frame_3d and localized.surface_frame_3d.get("normal_base"):
            sf = localized.surface_frame_3d
            sc = np.asarray(sf.get("center_base_m", localized.centroid_base_m), dtype=np.float64)
            sn = np.asarray(sf["normal_base"], dtype=np.float64)
            o_px = _proj(sc)
            t_px = _proj(sc + 0.055 * sn)
            if o_px is not None and t_px is not None:
                cv2.arrowedLine(rgb, o_px, t_px, (255, 210, 40), 2, tipLength=0.25)

    depth_vis = colorize_depth_m(frame.depth_m, min_depth_m=min_depth_m, max_depth_m=max_depth_m, annotate_center=True)
    if depth_vis.shape[:2] != (h, w):
        depth_vis = cv2.resize(depth_vis, (w, h), interpolation=cv2.INTER_NEAREST)
    if localized.bbox_norm:
        x1, y1, x2, y2 = localized.bbox_norm
        cv2.rectangle(
            depth_vis,
            (int(round(x1 * w)), int(round(y1 * h))),
            (int(round(x2 * w)), int(round(y2 * h))),
            (255, 255, 255),
            2,
        )
    return np.hstack([rgb, depth_vis])

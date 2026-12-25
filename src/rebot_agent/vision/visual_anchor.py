"""L2 Foreground-Isolated Visual Anchor Matching, Eye-in-Hand IBVS Alignment,
SE(3) Local Trajectory Warping, and Post-Action Visual Verification.

Design invariants:
- Foreground-First anti-background-hijacking: restricts reference features to a compact
  foreground mask (YOLO/VLM bbox + optional FastSAM contour + bottom 12% gripper exclusion)
  with HSV appearance gating so stationary desk background pixels NEVER hijack RANSAC.
- Calibration-optional (default nominal URDF fallback) with seamless upgrade when a verified
  ChArUco eye-in-hand calibration bundle is active (Hard Invariant #4).
- Guarded motion only: every IBVS alignment step executes via
  `SafetySupervisor.execute_guarded_motion()` (Hard Invariant #2).
- Offline full-segment pre-check: `warp_local_trajectory()` validates IK accuracy, joint soft
  limits, anti-branch-flip continuity, safe workspace bounds, and keep-out zones BEFORE any
  motor command is dispatched.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from rebot_agent.hardware.base import MotionCommand, MotionCommandType
from rebot_agent.robot_runtime.teaching.models import AnchorAlignmentReport, VisualAnchorSpec
from rebot_agent.vision.kinematics import (
    URDFKinematicChain,
    effective_joint_limits_from_config,
    resolve_camera_geometry,
    solve_camera_translation_step,
    solve_ee_se3_ik,
)

if TYPE_CHECKING:
    from rebot_agent.calibration.service import CalibrationService
    from rebot_agent.core.config import BoundingBox3D, KeepOutZone
    from rebot_agent.skills.sdk import SkillContext
    from rebot_agent.vision.detectors import UnifiedObjectDetector
    from rebot_agent.vision.fastsam import FastSamSegmenter

logger = logging.getLogger("rebot_agent.vision.visual_anchor")

GRIPPER_BOTTOM_EXCLUDE_RATIO = 0.12
_WORK_MAX_WIDTH = 640
_H_BINS = 12
_S_BINS = 6


# ---------------------------------------------------------------------------
# Transform & Image Foreground Helpers
# ---------------------------------------------------------------------------


def invert_se3(T: np.ndarray) -> np.ndarray:
    """Invert a 4x4 SE(3) rigid transformation matrix."""
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -(R.T @ t)
    return inv


def compute_image_sharpness(img_bgr: np.ndarray) -> float:
    """Return Laplacian variance sharpness metric (higher = crisper, less motion blur)."""
    if img_bgr is None or img_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def build_foreground_mask(
    shape_hw: tuple[int, int],
    *,
    bbox_norm: Sequence[float] | None = None,
    polygon_norm: Sequence[Sequence[float]] | None = None,
    exclude_bottom_ratio: float = GRIPPER_BOTTOM_EXCLUDE_RATIO,
    bbox_margin_ratio: float = 0.0,
    fallback_center_ratio: float = 0.56,
) -> np.ndarray:
    """Build a uint8 (0/255) foreground ROI mask excluding wrist gripper fingers at the bottom edge.

    Priority:
      1. `polygon_norm` (compact FastSAM object contour, zero background leakage)
      2. `bbox_norm` (adjusted by `bbox_margin_ratio`; negative shrinks inward, positive expands)
      3. Centered fallback ROI (`fallback_center_ratio` of frame)
    """
    h, w = int(shape_hw[0]), int(shape_hw[1])
    mask = np.zeros((h, w), dtype=np.uint8)

    if polygon_norm and len(polygon_norm) >= 3:
        pts = np.array(
            [
                [
                    int(round(float(np.clip(p[0], 0.0, 1.0)) * (w - 1))),
                    int(round(float(np.clip(p[1], 0.0, 1.0)) * (h - 1))),
                ]
                for p in polygon_norm
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255)
    elif bbox_norm is not None and len(bbox_norm) == 4:
        x1, y1, x2, y2 = [float(v) for v in bbox_norm]
        bw = max(x2 - x1, 0.02)
        bh = max(y2 - y1, 0.02)
        dx = bw * float(bbox_margin_ratio)
        dy = bh * float(bbox_margin_ratio)
        px1 = int(round(float(np.clip(x1 - dx, 0.0, 1.0)) * w))
        py1 = int(round(float(np.clip(y1 - dy, 0.0, 1.0)) * h))
        px2 = int(round(float(np.clip(x2 + dx, 0.0, 1.0)) * w))
        py2 = int(round(float(np.clip(y2 + dy, 0.0, 1.0)) * h))
        if px2 <= px1 + 2:
            px1, px2 = max(0, px1 - 4), min(w, px2 + 4)
        if py2 <= py1 + 2:
            py1, py2 = max(0, py1 - 4), min(h, py2 + 4)
        mask[py1:py2, px1:px2] = 255
    else:
        frac = float(np.clip(fallback_center_ratio, 0.2, 0.95))
        mx = int(round(w * (1.0 - frac) * 0.5))
        my = int(round(h * (1.0 - frac) * 0.5))
        mask[my : h - my, mx : w - mx] = 255

    if exclude_bottom_ratio > 0.0:
        cut_y = int(round(h * (1.0 - float(np.clip(exclude_bottom_ratio, 0.0, 0.35)))))
        mask[cut_y:, :] = 0

    return mask


def compute_hsv_histogram(img_bgr: np.ndarray, mask_u8: np.ndarray | None = None) -> list[float]:
    """Compute a compact 72-bin (12H x 6S) normalized HSV appearance fingerprint of the foreground."""
    if img_bgr is None or img_bgr.size == 0 or img_bgr.ndim != 3:
        return []
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Exclude dark uninformative shadows (V < 25) when possible
    val_mask = (hsv[:, :, 2] >= 25).astype(np.uint8) * 255
    eff_mask = cv2.bitwise_and(mask_u8, val_mask) if mask_u8 is not None else val_mask
    if int(np.count_nonzero(eff_mask)) < 20:
        eff_mask = mask_u8
    hist = cv2.calcHist([hsv], [0, 1], eff_mask, [_H_BINS, _S_BINS], [0, 180, 0, 256])
    total = float(hist.sum())
    if total <= 1e-9:
        return []
    hist = (hist / total).reshape(-1)
    return [round(float(v), 5) for v in hist]


def _core_foreground_mask(mask_u8: np.ndarray, *, shrink_frac: float = 0.18) -> np.ndarray:
    """Erode foreground mask inward to strip rectangular bbox background corners for cleaner HSV fingerprinting."""
    box = _mask_bbox_px(mask_u8)
    if box is None:
        return mask_u8
    x1, y1, x2, y2 = box
    kx = max(3, int(round((x2 - x1) * shrink_frac))) | 1
    ky = max(3, int(round((y2 - y1) * shrink_frac))) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx, ky))
    core = cv2.erode(mask_u8, kernel, iterations=1)
    return core if int(np.count_nonzero(core)) >= 32 else mask_u8


def compare_hsv_hist(hist_a: Sequence[float], hist_b: Sequence[float]) -> float:
    """Compare two HSV appearance histograms; returns similarity in [0.0, 1.0]."""
    if not hist_a or not hist_b or len(hist_a) != len(hist_b):
        return 0.5
    a = np.asarray(hist_a, dtype=np.float32)
    b = np.asarray(hist_b, dtype=np.float32)
    if float(a.sum()) <= 1e-6 or float(b.sum()) <= 1e-6:
        return 0.5
    # Bhattacharyya distance -> similarity = 1 - d (bounded [0, 1], robust to lighting scaling)
    dist = float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))
    return float(np.clip(1.0 - dist, 0.0, 1.0))


def _create_feature_extractor() -> tuple[Any, int, str]:
    """Create CPU SIFT extractor (preferred: scale & rotation invariant), falling back to ORB."""
    if hasattr(cv2, "SIFT_create"):
        try:
            return cv2.SIFT_create(nfeatures=1200), cv2.NORM_L2, "sift"
        except Exception:
            pass
    return cv2.ORB_create(nfeatures=1800), cv2.NORM_HAMMING, "orb"


def _mask_bbox_px(mask_u8: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask_u8 > 0)
    if xs.size < 16:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _mask_center_px(mask_u8: np.ndarray) -> tuple[float, float]:
    ys, xs = np.where(mask_u8 > 0)
    if xs.size == 0:
        h, w = mask_u8.shape[:2]
        return w * 0.5, h * 0.5
    return float(xs.mean()), float(ys.mean())


def extract_foreground_anchor_signature(
    img_bgr: np.ndarray,
    *,
    target_query: str = "",
    bbox_norm: tuple[float, float, float, float] | None = None,
    detector: UnifiedObjectDetector | None = None,
    segmenter: FastSamSegmenter | None = None,
) -> dict[str, Any]:
    """Extract compact foreground ROI, optional FastSAM polygon, HSV fingerprint, and feature density
    from a reference anchor frame during skill compilation (zero network download / fast CPU).
    """
    h, w = img_bgr.shape[:2]
    work = img_bgr
    if w > _WORK_MAX_WIDTH:
        scale = _WORK_MAX_WIDTH / float(w)
        work = cv2.resize(img_bgr, (_WORK_MAX_WIDTH, max(60, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    wh, ww = work.shape[:2]

    ref_bbox_norm: tuple[float, float, float, float] | None = bbox_norm
    target_label = ""
    detector_hit = False

    if ref_bbox_norm is None and detector is not None:
        try:
            det_res = detector.detect_sync(work, query=target_query or "", detector="auto", max_results=5)
            best = det_res.best_match
            if best is not None and best.confidence >= 0.25:
                # Ignore detections completely sitting in the gripper bottom margin
                cx, cy = best.center_norm
                if cy < (1.0 - GRIPPER_BOTTOM_EXCLUDE_RATIO * 0.6):
                    ref_bbox_norm = tuple(float(v) for v in best.bbox_norm)  # type: ignore[assignment]
                    target_label = best.label_zh or best.label
                    detector_hit = True
        except Exception as exc:
            logger.debug("Anchor compile-time detector extraction skipped: %s", exc)

    # Optional FastSAM foreground polygon ONLY if local ONNX weights are already present (never block compile!)
    ref_fg_polygon_norm: list[tuple[float, float]] = []
    if segmenter is not None and bool(getattr(segmenter, "model_exists", False)):
        try:
            if ref_bbox_norm is not None:
                seg_res = segmenter.segment_sync(work, prompt_mode="box", box_norm=ref_bbox_norm)
            else:
                seg_res = segmenter.segment_sync(work, prompt_mode="point", points_norm=[(0.5, 0.45, 1)])
            if seg_res.best_match is not None and len(seg_res.best_match.polygon_norm) >= 3:
                poly = seg_res.best_match.polygon_norm
                if len(poly) > 24:
                    step = max(1, len(poly) // 24)
                    poly = poly[::step]
                ref_fg_polygon_norm = [(round(float(p[0]), 4), round(float(p[1]), 4)) for p in poly]
                if ref_bbox_norm is None:
                    ref_bbox_norm = tuple(float(v) for v in seg_res.best_match.bbox_norm)  # type: ignore[assignment]
        except Exception as exc:
            logger.debug("Anchor compile-time FastSAM polygon skipped: %s", exc)

    fg_mask = build_foreground_mask(
        (wh, ww),
        bbox_norm=ref_bbox_norm,
        polygon_norm=ref_fg_polygon_norm or None,
        bbox_margin_ratio=-0.04 if ref_bbox_norm is not None else 0.0,
    )
    hsv_hist = compute_hsv_histogram(work, _core_foreground_mask(fg_mask))

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    feat, _norm, feat_name = _create_feature_extractor()
    kps, _des = feat.detectAndCompute(gray, fg_mask)
    feat_count = len(kps) if kps is not None else 0
    sharpness = compute_image_sharpness(work)

    if detector_hit or feat_count >= 45:
        quality = "high"
    elif feat_count >= 16 or sharpness >= 35.0:
        quality = "medium"
    else:
        quality = "low"

    return {
        "ref_bbox_norm": ref_bbox_norm,
        "ref_fg_polygon_norm": ref_fg_polygon_norm,
        "ref_hsv_hist": hsv_hist,
        "target_label": target_label,
        "feature_count": int(feat_count),
        "feature_extractor": feat_name,
        "sharpness": round(sharpness, 2),
        "anchor_quality": quality,
    }


# ---------------------------------------------------------------------------
# Tiered Foreground-Isolated Visual Anchor Matcher
# ---------------------------------------------------------------------------


@dataclass
class AnchorMatchResult:
    ok: bool
    method: str  # detector_sift_fused | detector_bbox | masked_sift | masked_orb | fg_template | none
    confidence: float = 0.0
    du_px: float = 0.0  # In live_bgr pixel coordinates (+right)
    dv_px: float = 0.0  # In live_bgr pixel coordinates (+down)
    scale_ratio: float = 1.0  # >1.0 means object appears larger (closer) in live than ref
    d_theta_rad: float = 0.0  # In-plane CW image rotation from ref to live
    inliers: int = 0
    hsv_similarity: float = 0.5
    live_bbox_norm: tuple[float, float, float, float] | None = None
    reason: str = ""


class VisualAnchorMatcher:
    """3-Tier foreground-isolated matcher resistant to background replacement & gripper reflections.

    Tier 1: Semantic object detection (`UnifiedObjectDetector`) for large shifts & radical background changes.
    Tier 2: Foreground-masked SIFT/ORB + Lowe ratio + RANSAC similarity (`estimateAffinePartial2D`) with
            HSV appearance gating so stationary background pixels cannot hijack RANSAC.
    Tier 3: Compact foreground ROI template matching (`TM_CCOEFF_NORMED`) + HSV appearance gate for
            low-texture objects.
    """

    def __init__(
        self,
        *,
        detector: UnifiedObjectDetector | None = None,
        min_inliers: int = 8,
        lowe_ratio: float = 0.75,
        template_corr_thresh: float = 0.72,
        hsv_gate_thresh: float = 0.35,
        template_hsv_gate_thresh: float = 0.55,
    ) -> None:
        self._detector = detector
        self._min_inliers = max(4, int(min_inliers))
        self._lowe_ratio = float(lowe_ratio)
        self._template_corr_thresh = float(template_corr_thresh)
        self._hsv_gate_thresh = float(hsv_gate_thresh)
        self._template_hsv_gate_thresh = float(template_hsv_gate_thresh)

    def match(
        self,
        live_bgr: np.ndarray,
        ref_bgr: np.ndarray,
        anchor: VisualAnchorSpec,
    ) -> AnchorMatchResult:
        if live_bgr is None or live_bgr.size == 0 or ref_bgr is None or ref_bgr.size == 0:
            return AnchorMatchResult(ok=False, method="none", reason="缺少实时画面或锚点参考图。")

        live_h, live_w = live_bgr.shape[:2]
        ref_h, ref_w = ref_bgr.shape[:2]

        # Normalize working resolution to ref dimensions (capped at 640px wide) so descriptors
        # share consistent scale, then map pixel residuals cleanly back to live_bgr dimensions!
        work_w = min(ref_w, _WORK_MAX_WIDTH)
        work_h = max(60, int(round(ref_h * (work_w / float(ref_w)))))
        ref_work = (
            cv2.resize(ref_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
            if (ref_w != work_w or ref_h != work_h)
            else ref_bgr
        )
        live_work = (
            cv2.resize(live_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
            if (live_w != work_w or live_h != work_h)
            else live_bgr
        )
        sx_to_live = live_w / float(work_w)
        sy_to_live = live_h / float(work_h)

        # Build strict reference foreground mask (background excluded!)
        ref_fg_mask = build_foreground_mask(
            (work_h, work_w),
            bbox_norm=anchor.ref_bbox_norm,
            polygon_norm=anchor.ref_fg_polygon_norm or None,
            bbox_margin_ratio=-0.03 if anchor.ref_bbox_norm is not None else 0.0,
        )
        ref_hist = anchor.ref_hsv_hist or compute_hsv_histogram(ref_work, _core_foreground_mask(ref_fg_mask))
        strategy = anchor.alignment_strategy

        # Fast-path zero-shift check on core foreground ROI (prevents periodic textures like checkerboards
        # from hopping to an adjacent identical tile when live view is ALREADY pixel-aligned to ref!)
        core_box = _mask_bbox_px(_core_foreground_mask(ref_fg_mask))
        if core_box is not None:
            cx1, cy1, cx2, cy2 = core_box
            if (cx2 - cx1) >= 24 and (cy2 - cy1) >= 24:
                r_patch = ref_work[cy1:cy2, cx1:cx2]
                l_patch = live_work[cy1:cy2, cx1:cx2]
                corr = float(cv2.matchTemplate(l_patch, r_patch, cv2.TM_CCOEFF_NORMED)[0, 0])
                mad = float(np.mean(np.abs(l_patch.astype(np.float32) - r_patch.astype(np.float32))))
                if corr >= 0.96 and mad <= 8.0:
                    return AnchorMatchResult(
                        ok=True,
                        method="direct_zero_shift",
                        confidence=round(min(1.0, corr), 3),
                        du_px=0.0,
                        dv_px=0.0,
                        scale_ratio=1.0,
                        d_theta_rad=0.0,
                        inliers=0,
                        hsv_similarity=1.0,
                        live_bbox_norm=anchor.ref_bbox_norm,
                    )

        # --- Tier 1: Detector-guided semantic matching (immune to background swaps & large shifts) ---
        det_match: AnchorMatchResult | None = None
        live_search_bbox: tuple[float, float, float, float] | None = None
        if (
            strategy in ("auto", "detector_masked_ibvs")
            and self._detector is not None
            and (anchor.target_query or anchor.target_label)
            and anchor.ref_bbox_norm is not None
        ):
            det_match = self._match_detector(
                live_work,
                anchor=anchor,
                ref_hist=ref_hist,
                sx=sx_to_live,
                sy=sy_to_live,
            )
            if det_match is not None and det_match.ok:
                live_search_bbox = det_match.live_bbox_norm

        # --- Tier 2: Foreground-masked SIFT/ORB + RANSAC similarity ---
        if strategy in ("auto", "detector_masked_ibvs", "feature_ibvs"):
            feat_match = self._match_foreground_features(
                live_work,
                ref_work,
                ref_fg_mask=ref_fg_mask,
                ref_hist=ref_hist,
                live_search_bbox=live_search_bbox,
                sx=sx_to_live,
                sy=sy_to_live,
                max_yaw_deg=max(anchor.max_correction_yaw_deg + 15.0, 45.0),
            )
            if feat_match.ok:
                if det_match is not None and det_match.ok:
                    # Cross-check SIFT fusion agrees loosely with detector (guards against mismatched texture)
                    diag = math.hypot(live_w, live_h)
                    diff = math.hypot(feat_match.du_px - det_match.du_px, feat_match.dv_px - det_match.dv_px)
                    if diff <= 0.18 * diag:
                        feat_match.method = "detector_sift_fused"
                        feat_match.live_bbox_norm = det_match.live_bbox_norm
                        feat_match.confidence = min(1.0, max(feat_match.confidence, det_match.confidence))
                        return feat_match
                    return det_match
                return feat_match

        if det_match is not None and det_match.ok:
            return det_match

        # --- Tier 3: Compact foreground ROI template matching + HSV appearance gate ---
        if strategy in ("auto", "template_ibvs", "feature_ibvs"):
            tmpl_match = self._match_foreground_template(
                live_work,
                ref_work,
                ref_fg_mask=ref_fg_mask,
                ref_hist=ref_hist,
                sx=sx_to_live,
                sy=sy_to_live,
            )
            if tmpl_match.ok:
                return tmpl_match

        return AnchorMatchResult(
            ok=False,
            method="none",
            reason=f"未能可靠匹配前景视觉锚点（{anchor.target_label or anchor.target_query or anchor.anchor_id}），可能目标已移走、被遮挡或背景变化过大。",
        )

    def _match_detector(
        self,
        live_work: np.ndarray,
        *,
        anchor: VisualAnchorSpec,
        ref_hist: Sequence[float],
        sx: float,
        sy: float,
    ) -> AnchorMatchResult | None:
        assert self._detector is not None and anchor.ref_bbox_norm is not None
        wh, ww = live_work.shape[:2]
        query = anchor.target_query or anchor.target_label
        try:
            resp = self._detector.detect_sync(live_work, query=query, detector="auto", max_results=6)
        except Exception:
            return None
        if not resp.detections:
            return None

        rx1, ry1, rx2, ry2 = anchor.ref_bbox_norm
        rcx, rcy = 0.5 * (rx1 + rx2), 0.5 * (ry1 + ry2)
        r_area = max((rx2 - rx1) * (ry2 - ry1), 1e-4)

        best_score = -1.0
        best_item = None
        best_hsv = 0.5
        for item in resp.detections:
            if item.confidence < 0.25:
                continue
            bx1, by1, bx2, by2 = item.bbox_norm
            bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
            if bcy >= (1.0 - GRIPPER_BOTTOM_EXCLUDE_RATIO * 0.5):
                continue
            cand_mask = build_foreground_mask((wh, ww), bbox_norm=item.bbox_norm, bbox_margin_ratio=-0.05)
            cand_hist = compute_hsv_histogram(live_work, cand_mask)
            hsv_sim = compare_hsv_hist(ref_hist, cand_hist) if ref_hist else 0.6
            if ref_hist and hsv_sim < 0.28:
                continue
            dist = math.hypot(bcx - rcx, bcy - rcy)
            score = 0.50 * item.confidence + 0.35 * hsv_sim + 0.15 * max(0.0, 1.0 - dist)
            if score > best_score:
                best_score = score
                best_item = item
                best_hsv = hsv_sim

        if best_item is None:
            return None

        lx1, ly1, lx2, ly2 = best_item.bbox_norm
        lcx, lcy = 0.5 * (lx1 + lx2), 0.5 * (ly1 + ly2)
        l_area = max((lx2 - lx1) * (ly2 - ly1), 1e-4)
        scale_ratio = float(np.clip(math.sqrt(l_area / r_area), 0.45, 2.2))

        du_px = (lcx - rcx) * ww * sx
        dv_px = (lcy - rcy) * wh * sy
        return AnchorMatchResult(
            ok=True,
            method="detector_bbox",
            confidence=round(min(1.0, best_score), 3),
            du_px=float(du_px),
            dv_px=float(dv_px),
            scale_ratio=scale_ratio,
            d_theta_rad=0.0,
            inliers=0,
            hsv_similarity=round(best_hsv, 3),
            live_bbox_norm=tuple(float(v) for v in best_item.bbox_norm),  # type: ignore[arg-type]
        )

    def _match_foreground_features(
        self,
        live_work: np.ndarray,
        ref_work: np.ndarray,
        *,
        ref_fg_mask: np.ndarray,
        ref_hist: Sequence[float],
        live_search_bbox: tuple[float, float, float, float] | None,
        sx: float,
        sy: float,
        max_yaw_deg: float,
    ) -> AnchorMatchResult:
        wh, ww = ref_work.shape[:2]
        gray_ref = cv2.cvtColor(ref_work, cv2.COLOR_BGR2GRAY)
        gray_live = cv2.cvtColor(live_work, cv2.COLOR_BGR2GRAY)

        if live_search_bbox is not None:
            live_mask = build_foreground_mask(
                (wh, ww),
                bbox_norm=live_search_bbox,
                bbox_margin_ratio=0.25,
            )
        else:
            live_mask = np.full((wh, ww), 255, dtype=np.uint8)
            cut_y = int(round(wh * (1.0 - GRIPPER_BOTTOM_EXCLUDE_RATIO)))
            live_mask[cut_y:, :] = 0

        feat, norm, feat_name = _create_feature_extractor()
        kp_r, des_r = feat.detectAndCompute(gray_ref, ref_fg_mask)
        kp_l, des_l = feat.detectAndCompute(gray_live, live_mask)
        if des_r is None or des_l is None or len(kp_r) < self._min_inliers or len(kp_l) < self._min_inliers:
            return AnchorMatchResult(ok=False, method="none", reason="前景特征点不足。")

        matcher = cv2.BFMatcher(norm)
        knn = matcher.knnMatch(des_r, des_l, k=2)
        good = [
            pair[0]
            for pair in knn
            if len(pair) == 2 and pair[0].distance < self._lowe_ratio * pair[1].distance
        ]
        if len(good) < self._min_inliers:
            return AnchorMatchResult(ok=False, method="none", reason="前景有效特征匹配不足。")

        pts_r = np.float32([kp_r[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts_l = np.float32([kp_l[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        M, inlier_mask = cv2.estimateAffinePartial2D(
            pts_r,
            pts_l,
            method=cv2.RANSAC,
            ransacReprojThreshold=4.0,
            maxIters=2000,
            confidence=0.99,
        )
        if M is None or inlier_mask is None:
            return AnchorMatchResult(ok=False, method="none", reason="RANSAC 几何求解失败。")

        inliers = int(np.count_nonzero(inlier_mask))
        if inliers < self._min_inliers:
            return AnchorMatchResult(ok=False, method="none", reason=f"RANSAC 内点过少 ({inliers})。")

        scale = float(math.hypot(float(M[0, 0]), float(M[1, 0])))
        d_theta = float(math.atan2(float(M[1, 0]), float(M[0, 0])))
        if not (0.45 <= scale <= 2.2) or abs(math.degrees(d_theta)) > max_yaw_deg:
            return AnchorMatchResult(
                ok=False,
                method="none",
                reason=f"前景几何变形超限 (scale={scale:.2f}, yaw={math.degrees(d_theta):.1f}°)。",
            )

        # Warp reference core foreground mask into live image and verify foreground HSV consistency!
        warped_mask = cv2.warpAffine(ref_fg_mask, M, (ww, wh), flags=cv2.INTER_NEAREST)
        if int(np.count_nonzero(warped_mask)) < 25:
            return AnchorMatchResult(ok=False, method="none", reason="匹配目标超出当前画面边界。")

        warped_core = cv2.warpAffine(_core_foreground_mask(ref_fg_mask), M, (ww, wh), flags=cv2.INTER_NEAREST)
        live_hist = compute_hsv_histogram(live_work, warped_core if int(np.count_nonzero(warped_core)) >= 25 else warped_mask)
        hsv_sim = compare_hsv_hist(ref_hist, live_hist) if ref_hist else 0.7
        if ref_hist and hsv_sim < self._hsv_gate_thresh:
            return AnchorMatchResult(
                ok=False,
                method="none",
                hsv_similarity=round(hsv_sim, 3),
                reason=f"前景外观一致性过低 ({hsv_sim:.2f} < {self._hsv_gate_thresh:.2f})，拒绝误锁背景。",
            )

        rcx, rcy = _mask_center_px(ref_fg_mask)
        lcx = float(M[0, 0] * rcx + M[0, 1] * rcy + M[0, 2])
        lcy = float(M[1, 0] * rcx + M[1, 1] * rcy + M[1, 2])

        du_px = (lcx - rcx) * sx
        dv_px = (lcy - rcy) * sy
        inlier_ratio = inliers / max(len(good), 1)
        conf = float(np.clip(0.45 * min(inliers / 25.0, 1.0) + 0.30 * inlier_ratio + 0.25 * hsv_sim, 0.0, 1.0))

        wb = _mask_bbox_px(warped_mask)
        live_box_norm = (
            (round(wb[0] / ww, 4), round(wb[1] / wh, 4), round(wb[2] / ww, 4), round(wb[3] / wh, 4))
            if wb is not None
            else None
        )
        return AnchorMatchResult(
            ok=True,
            method=f"masked_{feat_name}",
            confidence=round(conf, 3),
            du_px=float(du_px),
            dv_px=float(dv_px),
            scale_ratio=scale,
            d_theta_rad=d_theta,
            inliers=inliers,
            hsv_similarity=round(hsv_sim, 3),
            live_bbox_norm=live_box_norm,
        )

    def _match_foreground_template(
        self,
        live_work: np.ndarray,
        ref_work: np.ndarray,
        *,
        ref_fg_mask: np.ndarray,
        ref_hist: Sequence[float],
        sx: float,
        sy: float,
    ) -> AnchorMatchResult:
        wh, ww = ref_work.shape[:2]
        box = _mask_bbox_px(ref_fg_mask)
        if box is None:
            return AnchorMatchResult(ok=False, method="none", reason="无有效前景模板区域。")
        x1, y1, x2, y2 = box
        tw, th = x2 - x1, y2 - y1
        if tw < 20 or th < 20 or tw > int(ww * 0.85) or th > int(wh * 0.78):
            return AnchorMatchResult(ok=False, method="none", reason="前景模板尺寸超出安全匹配范围。")

        cut_y = int(round(wh * (1.0 - GRIPPER_BOTTOM_EXCLUDE_RATIO)))
        if cut_y <= th + 2:
            return AnchorMatchResult(ok=False, method="none", reason="实时搜索窗口高度不足。")

        tmpl = ref_work[y1:y2, x1:x2]
        search = live_work[:cut_y, :]
        res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
        _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(res)
        if float(max_val) < self._template_corr_thresh:
            return AnchorMatchResult(
                ok=False,
                method="none",
                confidence=round(max(0.0, float(max_val)), 3),
                reason=f"前景模板相关性不足 ({max_val:.2f} < {self._template_corr_thresh:.2f})。",
            )

        mx, my = int(max_loc[0]), int(max_loc[1])
        cand_mask = np.zeros((wh, ww), dtype=np.uint8)
        cand_mask[my : my + th, mx : mx + tw] = 255
        live_hist = compute_hsv_histogram(live_work, cand_mask)
        hsv_sim = compare_hsv_hist(ref_hist, live_hist) if ref_hist else 0.7
        if ref_hist and hsv_sim < self._template_hsv_gate_thresh:
            return AnchorMatchResult(
                ok=False,
                method="none",
                hsv_similarity=round(hsv_sim, 3),
                reason=f"模板候选区外观与前景不符 ({hsv_sim:.2f})，拒绝误锁背景。",
            )

        du_px = ((mx + tw * 0.5) - (x1 + tw * 0.5)) * sx
        dv_px = ((my + th * 0.5) - (y1 + th * 0.5)) * sy
        conf = float(np.clip(0.6 * float(max_val) + 0.4 * hsv_sim, 0.0, 1.0))
        return AnchorMatchResult(
            ok=True,
            method="fg_template",
            confidence=round(conf, 3),
            du_px=float(du_px),
            dv_px=float(dv_px),
            scale_ratio=1.0,
            d_theta_rad=0.0,
            inliers=0,
            hsv_similarity=round(hsv_sim, 3),
            live_bbox_norm=(
                round(mx / ww, 4),
                round(my / wh, 4),
                round((mx + tw) / ww, 4),
                round((my + th) / wh, 4),
            ),
        )


# ---------------------------------------------------------------------------
# Guarded Eye-in-Hand Closed-Loop Visual Anchor Aligner
# ---------------------------------------------------------------------------


class VisualAnchorAligner:
    """Closed-loop guarded eye-in-hand aligner driving live camera view to match a reference anchor."""

    def __init__(
        self,
        *,
        calibration: CalibrationService | None,
        model_name: str,
        detector: UnifiedObjectDetector | None = None,
        default_hfov_deg: float = 78.0,
        allow_nominal_urdf_fallback: bool = True,
    ) -> None:
        self._calibration = calibration
        self._model_name = model_name
        self._matcher = VisualAnchorMatcher(detector=detector)
        self._default_hfov_deg = float(default_hfov_deg)
        self._allow_nominal = bool(allow_nominal_urdf_fallback)

    def align(
        self,
        ctx: SkillContext,
        *,
        anchor: VisualAnchorSpec,
        ref_bgr: np.ndarray,
        segment_id: str = "",
        speed_scale: float = 0.45,
        max_iters: int = 18,
        timeout_sec: float = 8.0,
        frame_provider: Callable[[], tuple[np.ndarray, dict[str, Any]]] | None = None,
    ) -> tuple[AnchorAlignmentReport, list[float], np.ndarray | None, np.ndarray | None, URDFKinematicChain | None]:
        """Iteratively align wrist camera to `ref_bgr` via SafetySupervisor-guarded joint steps.

        Returns `(report, q_aligned, T_ee_teach, T_ee_aligned, chain)`.
        """
        t0 = time.monotonic()

        def _capture() -> tuple[np.ndarray | None, dict[str, Any]]:
            if frame_provider is not None:
                return frame_provider()
            if self._calibration is None:
                return None, {"live": False, "error": "未配置相机服务"}
            cameras_hub = getattr(self._calibration, "_cameras", None)
            if (
                cameras_hub is not None
                and not getattr(self._calibration.camera, "_capture_frames_is_overridden", lambda: False)()
            ):
                wrist_src = cameras_hub.resolve_camera("wrist", purpose="teach_anchor")
                if wrist_src is not None and wrist_src.driver_name not in ("mock_rgb",):
                    pkt = wrist_src.read_rgb(timeout_s=0.35)
                    if pkt is not None and pkt.rgb_bgr is not None:
                        return pkt.rgb_bgr, {**pkt.meta, "live": True, "camera_id": wrist_src.camera_id}
            left, _right, meta = self._calibration.camera.capture_frames()
            return left, meta

        frame0, meta0 = _capture()
        source = str(meta0.get("source", ""))
        if (
            frame0 is None
            or frame0.size == 0
            or not meta0.get("live", False)
            or (source.startswith("mock_") and not ctx.robot.is_simulation and frame_provider is None)
        ):
            msg = str(meta0.get("error") or "无法读取实时摄像头画面，无法执行 L2 视觉对准。")
            return (
                AnchorAlignmentReport(
                    anchor_id=anchor.anchor_id,
                    segment_id=segment_id,
                    ok=False,
                    duration_sec=round(time.monotonic() - t0, 3),
                    message=msg,
                ),
                list(anchor.ref_joints_rad),
                None,
                None,
                None,
            )

        h, w = frame0.shape[:2]
        cfg_ref = getattr(ctx.world, "_config", None)
        try:
            chain, profile, intrinsics, geom_info = resolve_camera_geometry(
                calibration=self._calibration,
                robot=ctx.robot,
                model_name=self._model_name,
                width=w,
                height=h,
                source=source,
                world_calibration_version=ctx.world.calibration.version,
                default_hfov_deg=self._default_hfov_deg,
                allow_nominal_urdf_fallback=self._allow_nominal,
            )
        except Exception as exc:
            return (
                AnchorAlignmentReport(
                    anchor_id=anchor.anchor_id,
                    segment_id=segment_id,
                    ok=False,
                    duration_sec=round(time.monotonic() - t0, 3),
                    message=f"相机/运动学几何解析失败：{exc}",
                ),
                list(anchor.ref_joints_rad),
                None,
                None,
                None,
            )

        q_min, q_max = effective_joint_limits_from_config(
            chain, profile, cfg_ref, is_simulation=ctx.robot.is_simulation
        )
        arm0 = ctx.observation.observe_arm()
        q_cur = np.asarray(arm0.joint_positions_rad[: chain.num_joints], dtype=np.float64)
        q_teach = (
            np.asarray(anchor.ref_joints_rad[: chain.num_joints], dtype=np.float64)
            if len(anchor.ref_joints_rad) >= chain.num_joints
            else q_cur.copy()
        )
        T_ee_teach = chain.ee_pose(q_teach)
        p_teach = T_ee_teach[:3, 3]
        R_teach = T_ee_teach[:3, :3]

        # Estimate working depth (honest nominal depth; refined from calibrated EE height above desk when calibrated)
        z_est = float(anchor.nominal_depth_m)
        if geom_info.geometry_source == "calibrated" and float(p_teach[2]) > 0.08:
            z_est = float(np.clip(float(p_teach[2]) - 0.04, 0.10, 0.60))

        ws_bounds = getattr(getattr(cfg_ref, "workspace", None), "safe_workspace_bounds", None)
        ws_z_min = float(ws_bounds.z_min) if ws_bounds is not None else 0.03

        conv_px = float(anchor.convergence_px)
        max_xy = float(anchor.max_correction_xy_m)
        max_z = float(anchor.max_correction_z_m)
        max_yaw = float(anchor.max_correction_yaw_deg)

        lost_streak = 0
        converged_streak = 0
        last_err_px = 0.0
        last_conf = 0.0
        last_method = ""
        iters_done = 0

        for it in range(1, max(1, int(max_iters)) + 1):
            if ctx.cancel_event.is_set():
                return (
                    AnchorAlignmentReport(
                        anchor_id=anchor.anchor_id,
                        segment_id=segment_id,
                        ok=False,
                        method=last_method,
                        geometry_source=geom_info.geometry_source,
                        iterations=iters_done,
                        final_error_px=round(last_err_px, 2),
                        confidence=round(last_conf, 3),
                        duration_sec=round(time.monotonic() - t0, 3),
                        message="视觉对准已取消。",
                    ),
                    [float(v) for v in q_cur],
                    T_ee_teach,
                    chain.ee_pose(q_cur),
                    chain,
                )
            if (time.monotonic() - t0) > timeout_sec:
                break

            frame_cur = frame0 if it == 1 else _capture()[0]
            if frame_cur is None or frame_cur.size == 0:
                lost_streak += 1
                if lost_streak >= 3:
                    return self._fail_report(
                        anchor, segment_id, geom_info.geometry_source, iters_done, last_err_px, last_conf, last_method,
                        t0, q_cur, T_ee_teach, chain, "摄像头连续丢帧，视觉对准已安全中止。",
                    )
                continue

            match = self._matcher.match(frame_cur, ref_bgr, anchor)
            if not match.ok:
                lost_streak += 1
                if lost_streak >= 3:
                    return self._fail_report(
                        anchor, segment_id, geom_info.geometry_source, iters_done, last_err_px, last_conf, last_method,
                        t0, q_cur, T_ee_teach, chain,
                        match.reason or f"目标「{anchor.target_label or anchor.target_query or anchor.anchor_id}」未在视野内找到，已安全中止。",
                    )
                if not ctx.robot.is_simulation and ctx.cancel_event.wait(0.08):
                    break
                continue

            lost_streak = 0
            iters_done = it
            last_method = match.method
            last_conf = match.confidence
            err_px = float(math.hypot(match.du_px, match.dv_px))
            last_err_px = err_px
            scale_err = abs(math.log(max(match.scale_ratio, 1e-3)))
            rot_err_deg = abs(math.degrees(match.d_theta_rad))

            is_close = (
                err_px <= conv_px
                and scale_err <= 0.10
                and (max_yaw <= 0.0 or match.method == "detector_bbox" or rot_err_deg <= 5.0)
            )
            if is_close:
                converged_streak += 1
                if converged_streak >= 2 or err_px <= max(2.5, conv_px * 0.5):
                    T_al = chain.ee_pose(q_cur)
                    delta_p = T_al[:3, 3] - p_teach
                    delta_yaw = _yaw_delta_deg(T_al[:3, :3], R_teach)
                    return (
                        AnchorAlignmentReport(
                            anchor_id=anchor.anchor_id,
                            segment_id=segment_id,
                            ok=True,
                            method=last_method,
                            geometry_source=geom_info.geometry_source,
                            iterations=iters_done,
                            final_error_px=round(err_px, 2),
                            confidence=round(last_conf, 3),
                            ee_delta_xyz_m=[round(float(v), 4) for v in delta_p],
                            ee_delta_yaw_deg=round(delta_yaw, 2),
                            duration_sec=round(time.monotonic() - t0, 3),
                            message=(
                                f"视觉锚点已对准（{last_method}，{iters_done} 轮收敛，残差 {err_px:.1f}px，"
                                f"补偿 Δxyz=[{delta_p[0] * 100:+.1f}, {delta_p[1] * 100:+.1f}, {delta_p[2] * 100:+.1f}]cm）。"
                            ),
                        ),
                        [float(v) for v in q_cur],
                        T_ee_teach,
                        T_al,
                        chain,
                    )
                continue
            converged_streak = 0

            # Compute conservative proportional optical-frame translation step
            dx_cam = float(np.clip(0.55 * z_est * (match.du_px / max(intrinsics.fx, 1.0)), -0.028, 0.028))
            dy_cam = float(np.clip(0.55 * z_est * (match.dv_px / max(intrinsics.fy, 1.0)), -0.028, 0.028))
            dz_cam = (
                float(np.clip(-0.35 * z_est * math.log(max(match.scale_ratio, 1e-3)), -0.015, 0.015))
                if scale_err > 0.08
                else 0.0
            )
            droll_cam = (
                float(np.clip(0.45 * match.d_theta_rad, -0.10, 0.10))
                if (max_yaw > 0.0 and match.method not in ("detector_bbox", "fg_template") and rot_err_deg > 4.0)
                else 0.0
            )

            ik_step = solve_camera_translation_step(
                chain,
                q_cur,
                dx_cam_m=dx_cam,
                dy_cam_m=dy_cam,
                dz_cam_m=dz_cam,
                droll_cam_rad=droll_cam,
                q_min=q_min,
                q_max=q_max,
                workspace_radius_m=(0.10, 0.68),
                workspace_z_min_m=ws_z_min,
                enforce_workspace=not ctx.robot.is_simulation,
            )
            q_next = np.asarray(ik_step.q_target, dtype=np.float64)

            # Enforce cumulative safety drift envelope relative to taught anchor pose
            T_next = chain.ee_pose(q_next)
            d_tot = T_next[:3, 3] - p_teach
            d_xy = math.hypot(float(d_tot[0]), float(d_tot[1]))
            d_z = abs(float(d_tot[2]))
            d_yaw = abs(_yaw_delta_deg(T_next[:3, :3], R_teach))
            if d_xy > max_xy + 1e-4 or d_z > max_z + 1e-4 or (max_yaw > 0.0 and d_yaw > max_yaw + 1.0):
                return self._fail_report(
                    anchor, segment_id, geom_info.geometry_source, iters_done, err_px, last_conf, last_method,
                    t0, q_cur, T_ee_teach, chain,
                    f"目标偏移超出安全补偿范围（Δxy={d_xy * 100:.1f}cm/{max_xy * 100:.0f}cm，Δz={d_z * 100:.1f}cm/{max_z * 100:.0f}cm），已安全中止。",
                )

            # Hard Invariant #2: EVERY alignment move goes through SafetySupervisor!
            q_list = [float(v) for v in q_next]
            cmd = MotionCommand(
                command_type=MotionCommandType.MOVE_JOINTS,
                target_joints_rad=q_list,
                speed_scale=min(0.45, max(0.20, float(speed_scale))),
                metadata={
                    "phase": "l2_visual_align",
                    "anchor_id": anchor.anchor_id,
                    "segment_id": segment_id,
                    "iteration": it,
                },
            )
            verdict, mres = ctx.safety.execute_guarded_motion(
                cmd,
                lambda spd, j=q_list: ctx.robot.move_joints(j, speed_scale=spd, cancel_event=ctx.cancel_event),
            )
            if not verdict.allowed:
                return self._fail_report(
                    anchor, segment_id, geom_info.geometry_source, iters_done, err_px, last_conf, last_method,
                    t0, q_cur, T_ee_teach, chain, f"视觉对准被安全门禁拦截：{verdict.reason}",
                )
            if mres is None or not mres.ok:
                return self._fail_report(
                    anchor, segment_id, geom_info.geometry_source, iters_done, err_px, last_conf, last_method,
                    t0, q_cur, T_ee_teach, chain, mres.message if mres else "视觉对准步进执行失败。",
                )

            arm_now = ctx.observation.observe_arm()
            q_cur = np.asarray(arm_now.joint_positions_rad[: chain.num_joints], dtype=np.float64)
            if not ctx.robot.is_simulation and ctx.cancel_event.wait(0.08):
                break

        # Final check after loop exit (e.g., max_iters reached near convergence)
        T_al = chain.ee_pose(q_cur)
        delta_p = T_al[:3, 3] - p_teach
        delta_yaw = _yaw_delta_deg(T_al[:3, :3], R_teach)
        if iters_done > 0 and last_err_px <= conv_px * 1.5:
            return (
                AnchorAlignmentReport(
                    anchor_id=anchor.anchor_id,
                    segment_id=segment_id,
                    ok=True,
                    method=last_method,
                    geometry_source=geom_info.geometry_source,
                    iterations=iters_done,
                    final_error_px=round(last_err_px, 2),
                    confidence=round(last_conf, 3),
                    ee_delta_xyz_m=[round(float(v), 4) for v in delta_p],
                    ee_delta_yaw_deg=round(delta_yaw, 2),
                    duration_sec=round(time.monotonic() - t0, 3),
                    message=f"视觉锚点已基本对准（残差 {last_err_px:.1f}px，{iters_done} 轮）。",
                ),
                [float(v) for v in q_cur],
                T_ee_teach,
                T_al,
                chain,
            )

        return self._fail_report(
            anchor, segment_id, geom_info.geometry_source, iters_done, last_err_px, last_conf, last_method,
            t0, q_cur, T_ee_teach, chain,
            f"视觉对准未在限次内收敛（残差 {last_err_px:.1f}px > {conv_px:.0f}px），已安全中止。",
        )

    @staticmethod
    def _fail_report(
        anchor: VisualAnchorSpec,
        segment_id: str,
        geometry_source: str,
        iterations: int,
        err_px: float,
        conf: float,
        method: str,
        t0: float,
        q_cur: np.ndarray,
        T_ee_teach: np.ndarray,
        chain: URDFKinematicChain,
        message: str,
    ) -> tuple[AnchorAlignmentReport, list[float], np.ndarray, np.ndarray, URDFKinematicChain]:
        T_al = chain.ee_pose(q_cur)
        delta_p = T_al[:3, 3] - T_ee_teach[:3, 3]
        delta_yaw = _yaw_delta_deg(T_al[:3, :3], T_ee_teach[:3, :3])
        return (
            AnchorAlignmentReport(
                anchor_id=anchor.anchor_id,
                segment_id=segment_id,
                ok=False,
                method=method,
                geometry_source=geometry_source,
                iterations=iterations,
                final_error_px=round(err_px, 2),
                confidence=round(conf, 3),
                ee_delta_xyz_m=[round(float(v), 4) for v in delta_p],
                ee_delta_yaw_deg=round(delta_yaw, 2),
                duration_sec=round(time.monotonic() - t0, 3),
                message=message,
            ),
            [float(v) for v in q_cur],
            T_ee_teach,
            T_al,
            chain,
        )


def _yaw_delta_deg(R_new: np.ndarray, R_ref: np.ndarray) -> float:
    R_d = R_new @ R_ref.T
    return math.degrees(math.atan2(float(R_d[1, 0]), float(R_d[0, 0])))


# ---------------------------------------------------------------------------
# SE(3) Local Trajectory Warping + Offline Full-Segment Safety Pre-Check
# ---------------------------------------------------------------------------


@dataclass
class TrajectoryWarpResult:
    ok: bool
    warped_frames: np.ndarray
    max_pos_err_m: float = 0.0
    max_rot_err_deg: float = 0.0
    reason: str = ""
    warnings: list[str] = field(default_factory=list)


def warp_local_trajectory(
    seg_frames: np.ndarray,
    *,
    chain: URDFKinematicChain,
    T_anchor_teach: np.ndarray,
    T_anchor_aligned: np.ndarray,
    q_seed_start: Sequence[float] | None = None,
    cartesian_bias_m: Sequence[float] = (0.0, 0.0, 0.0),
    yaw_bias_deg: float = 0.0,
    q_min: Sequence[float] | None = None,
    q_max: Sequence[float] | None = None,
    workspace_bounds: BoundingBox3D | None = None,
    keep_out_zones: Sequence[KeepOutZone] = (),
    enforce_workspace: bool = True,
    max_pos_err_m: float = 0.005,
    max_rot_err_deg: float = 6.0,
    max_frame_jump_rad: float = 0.35,
) -> TrajectoryWarpResult:
    """Warp a local joint trajectory segment by rigid SE(3) anchor delta + verbal Cartesian bias,
    solving warm-started 6-DoF IK and pre-validating EVERY frame before motion starts.
    """
    arr = np.asarray(seg_frames, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return TrajectoryWarpResult(ok=True, warped_frames=arr.copy())

    dof = chain.num_joints
    bias_xyz = np.array(
        [
            float(cartesian_bias_m[0]) if len(cartesian_bias_m) > 0 else 0.0,
            float(cartesian_bias_m[1]) if len(cartesian_bias_m) > 1 else 0.0,
            float(cartesian_bias_m[2]) if len(cartesian_bias_m) > 2 else 0.0,
        ],
        dtype=np.float64,
    )
    yaw_rad = math.radians(float(yaw_bias_deg))
    c_y, s_y = math.cos(yaw_rad), math.sin(yaw_rad)
    R_yaw = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Fast identity check: skip IK entirely when zero alignment shift and zero bias
    T_delta_check = T_anchor_aligned @ invert_se3(T_anchor_teach)
    if (
        np.allclose(T_delta_check, np.eye(4), atol=1e-4)
        and float(np.linalg.norm(bias_xyz)) < 1e-5
        and abs(yaw_rad) < 1e-4
    ):
        return TrajectoryWarpResult(ok=True, warped_frames=arr.copy())

    T_teach_inv = invert_se3(T_anchor_teach)
    p_pivot = T_anchor_aligned[:3, 3]
    out = arr.copy()
    q_seed = (
        np.asarray(q_seed_start, dtype=np.float64).reshape(dof)
        if q_seed_start is not None
        else arr[0, :dof].copy()
    )

    peak_pos_err = 0.0
    peak_rot_err_deg = 0.0
    warnings: list[str] = []

    for idx in range(arr.shape[0]):
        q_orig = arr[idx, :dof]
        T_k = chain.ee_pose(q_orig)
        T_rel = T_teach_inv @ T_k
        T_w = T_anchor_aligned @ T_rel

        # Apply optional verbal yaw rotation about aligned anchor pivot + base_link Cartesian bias
        if abs(yaw_rad) > 1e-5:
            T_w[:3, 3] = p_pivot + R_yaw @ (T_w[:3, 3] - p_pivot)
            T_w[:3, :3] = R_yaw @ T_w[:3, :3]
        T_w[:3, 3] = T_w[:3, 3] + bias_xyz

        # Workspace & keep-out pre-check on desired EE pose
        if enforce_workspace:
            px, py, pz = float(T_w[0, 3]), float(T_w[1, 3]), float(T_w[2, 3])
            if workspace_bounds is not None and not workspace_bounds.contains(px, py, pz):
                return TrajectoryWarpResult(
                    ok=False,
                    warped_frames=arr,
                    reason=(
                        f"迁移后的局部轨迹第 {idx + 1} 帧末端位姿 ({px:.3f}, {py:.3f}, {pz:.3f})m "
                        "超出安全工作空间范围，已拒绝执行。"
                    ),
                )
            for kz in keep_out_zones:
                if kz.contains(px, py, pz):
                    return TrajectoryWarpResult(
                        ok=False,
                        warped_frames=arr,
                        reason=f"迁移后的局部轨迹侵入禁区「{kz.label}」，已拒绝执行。",
                    )

        sol = solve_ee_se3_ik(
            chain,
            T_w,
            q_seed,
            q_min=q_min,
            q_max=q_max,
            max_iter=45,
            pos_tol_m=1.2e-3,
            rot_tol_rad=0.025,
        )
        rot_deg = math.degrees(sol.rot_err_rad)
        peak_pos_err = max(peak_pos_err, sol.pos_err_m)
        peak_rot_err_deg = max(peak_rot_err_deg, rot_deg)

        if not sol.ok or sol.pos_err_m > max_pos_err_m or rot_deg > max_rot_err_deg:
            return TrajectoryWarpResult(
                ok=False,
                warped_frames=arr,
                max_pos_err_m=round(peak_pos_err, 5),
                max_rot_err_deg=round(peak_rot_err_deg, 2),
                reason=(
                    f"目标偏移导致第 {idx + 1}/{arr.shape[0]} 帧逆运动学不可达"
                    f"（位置误差 {sol.pos_err_m * 1000:.1f}mm，姿态误差 {rot_deg:.1f}°），已安全中止。"
                ),
            )

        q_sol = np.asarray(sol.q_target, dtype=np.float64)
        if idx > 0:
            jump = float(np.max(np.abs(q_sol - q_seed)))
            if jump > max_frame_jump_rad:
                return TrajectoryWarpResult(
                    ok=False,
                    warped_frames=arr,
                    max_pos_err_m=round(peak_pos_err, 5),
                    max_rot_err_deg=round(peak_rot_err_deg, 2),
                    reason=f"迁移轨迹第 {idx + 1} 帧出现关节支路跳变 ({jump:.2f} rad)，已拒绝执行。",
                )

        if sol.clamped_by_joint_limits and "迁移轨迹贴近关节软限位" not in warnings:
            warnings.append("迁移轨迹贴近关节软限位")

        out[idx, :dof] = q_sol
        q_seed = q_sol

    return TrajectoryWarpResult(
        ok=True,
        warped_frames=out,
        max_pos_err_m=round(peak_pos_err, 5),
        max_rot_err_deg=round(peak_rot_err_deg, 2),
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Lightweight Post-Action CPU OpenCV Visual Verification
# ---------------------------------------------------------------------------


def verify_post_action_visual(
    live_bgr: np.ndarray,
    *,
    ref_post_bgr: np.ndarray | None = None,
    pre_action_bgr: np.ndarray | None = None,
    min_scene_change: float = 0.015,
) -> tuple[bool, float, str]:
    """Lightweight CPU OpenCV verification comparing live post-action frame against reference/pre-action."""
    if live_bgr is None or live_bgr.size == 0:
        return True, 0.5, "无实时图像，跳过 OpenCV 视觉比对。"

    h, w = live_bgr.shape[:2]
    cut_y = int(round(h * (1.0 - GRIPPER_BOTTOM_EXCLUDE_RATIO)))
    live_roi = cv2.resize(live_bgr[:cut_y, :], (160, 120), interpolation=cv2.INTER_AREA)

    if ref_post_bgr is not None and ref_post_bgr.size > 0:
        rh = ref_post_bgr.shape[0]
        r_cut = int(round(rh * (1.0 - GRIPPER_BOTTOM_EXCLUDE_RATIO)))
        ref_roi = cv2.resize(ref_post_bgr[:r_cut, :], (160, 120), interpolation=cv2.INTER_AREA)
        sim = compare_hsv_hist(compute_hsv_histogram(live_roi), compute_hsv_histogram(ref_roi))
        return True, round(sim, 3), f"动作后画面与参考完成帧外观相似度 {sim:.2f}。"

    if pre_action_bgr is not None and pre_action_bgr.size > 0:
        ph = pre_action_bgr.shape[0]
        p_cut = int(round(ph * (1.0 - GRIPPER_BOTTOM_EXCLUDE_RATIO)))
        pre_roi = cv2.resize(pre_action_bgr[:p_cut, :], (160, 120), interpolation=cv2.INTER_AREA)
        diff = float(np.mean(np.abs(live_roi.astype(np.float32) - pre_roi.astype(np.float32))) / 255.0)
        changed = diff >= min_scene_change
        return changed, round(min(1.0, diff * 4.0), 3), f"动作前后画面均值变化 {diff:.3f}。"

    return True, 0.5, "无参考对比帧，跳过 OpenCV 视觉比对。"

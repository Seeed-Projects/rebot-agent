"""Calibrated Dual-RGB / Active Wrist-Stereo 3D Grasp Backend (`calibrated_rgb`).

Provides a general-purpose, non-Student6D geometric grasping backend for calibrated RGB
camera setups (calibrated `eye_in_hand` wrist RGB + optional calibrated `eye_to_hand`
global RGB, with zero depth sensor required):

1. Segmentation-Driven Geometric Center Selection (`_mask_to_observation`):
   - Extracts the largest connected component from FastSAM / detector / fallback masks.
   - Uses 2D OBB (`cv2.minAreaRect`) + moments fusion for convex/compact/straight shapes
     (blocks, boxes, bottles, cups, pens, screwdrivers, phones, mice) and falls back to
     a distance-transform interior core (`cv2.distanceTransform`) for concave/curved/L-shaped
     objects (scissors, pliers, handles) so the tracked & grasped point always lies solidly
     on the object.
2. Global + Wrist Macro-to-Micro Aiming & 3D Height Prior:
   - Uses calibrated global RGB (`eye_to_hand`) when the arm is clear (e.g. at `home`) to
     locate the target and fly straight to an optimal hover pose computed from exact
     calibrated `T_ee_cam` extrinsics.
   - Immediately triangulates Global + Wrist OBB/core rays when both are available to obtain
     an early coarse 3D height prior (detecting objects stacked on elevated surfaces before
     lateral stereo scanning).
3. Smart-Direction, Adaptive-Baseline Masked Epipolar Stereo:
   - Selects lateral View-2 direction by projecting the full height span of Ray 1 into every
     candidate Pose 2 and picking the direction that moves the target INWARD toward the image
     center (never pushing off-center or elevated objects out of frame!).
   - Adapts baseline magnitude (`4-5 cm` for close/elevated/large objects vs `6.5-7 cm` for
     normal tabletop items) and runs foreground+silhouette-halo masked 1D epipolar NCC
     (rejecting multi-depth background clutter such as printed books/boxes beneath stacked
     targets), with partial-border support and automatic opposite-direction retry.
4. Fail-Closed 3D Safety & Guarded Execution:
   - Refuses to blindly fall back to desk height (`z ~= 1.5 cm`) when stereo/triangulation
     depth confidence is insufficient — preventing collisions with elevated stacks/boxes.
   - Routes every motion strictly through `GuardedRgbdGraspIO -> SafetySupervisor` with full
     calibration version checks and independent post-action gripper telemetry verification.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rebot_agent.core.config import GraspConfig
from rebot_agent.manipulation.models import GraspOutcome, GraspPhase, GraspRequest, GraspTarget
from rebot_agent.manipulation.rgbd_grasp import (
    _clamp_pose_to_workspace,
    _ee_top_down_heading_yaw,
    _nearest_equivalent_yaw,
)
from rebot_agent.manipulation.rgbd_perception import (
    _color_hsv_mask,
    _normalize_jaw_yaw,
    project_base_point_to_camera_uv,
)
from rebot_agent.vision.detectors import match_coco_classes
from rebot_agent.world.models import ArmState, CalibrationTransform, Pose3D, _rpy_to_rotmat

logger = logging.getLogger("rebot_agent.manipulation.calibrated_rgb_grasp")

DetectFn = Callable[[np.ndarray, str], Any]


@dataclass
class MaskObservation:
    """Segmented 2D target observation in a calibrated RGB frame."""

    mask: np.ndarray
    centroid_uv_px: tuple[float, float]
    bottom_uv_px: tuple[float, float]
    bbox_px: tuple[int, int, int, int]
    bbox_norm: list[float]
    area_px: int
    method: str
    center_kind: str = "obb"
    obb_rect: tuple[tuple[float, float], tuple[float, float], float] | None = None


@dataclass
class EpipolarMatchResult:
    """Result of 1D calibrated epipolar template stereo matching between two wrist views."""

    ok: bool
    score: float
    uv2_peak_px: tuple[float, float]
    z_ncc_m: float
    point_3d_m: np.ndarray
    skew_m: float
    cross_angle_deg: float
    epipolar_pts_px: list[tuple[float, float]]


def pixel_to_base_ray(
    u_px: float,
    v_px: float,
    *,
    intrinsics_k: np.ndarray,
    dist_coeffs: np.ndarray | None,
    t_base_cam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject an image pixel `(u_px, v_px)` into a unit 3D ray `(origin_base, dir_unit_base)`."""
    k = np.asarray(intrinsics_k, dtype=np.float64).reshape(3, 3)
    if float(k[0, 0]) <= 1e-6 or float(k[1, 1]) <= 1e-6:
        raise ValueError("Invalid camera intrinsics K.")
    dc = (
        np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
        if dist_coeffs is not None and len(dist_coeffs) > 0
        else np.zeros(5, dtype=np.float64)
    )
    if np.any(np.abs(dc) > 1e-9):
        undist = cv2.undistortPoints(
            np.array([[[float(u_px), float(v_px)]]], dtype=np.float64), k, dc
        )
        xn, yn = float(undist[0, 0, 0]), float(undist[0, 0, 1])
    else:
        xn = (float(u_px) - float(k[0, 2])) / float(k[0, 0])
        yn = (float(v_px) - float(k[1, 2])) / float(k[1, 1])

    d_cam = np.array([xn, yn, 1.0], dtype=np.float64)
    o_base = np.asarray(t_base_cam[:3, 3], dtype=np.float64).copy()
    r_base = np.asarray(t_base_cam[:3, :3], dtype=np.float64) @ d_cam
    norm = float(np.linalg.norm(r_base))
    if norm < 1e-9 or not np.isfinite(r_base).all():
        raise ValueError("Degenerate camera ray.")
    return o_base, r_base / norm


def intersect_ray_with_plane(
    origin: np.ndarray,
    direction: np.ndarray,
    plane_z_m: float,
    *,
    min_incidence_deg: float = 8.0,
    max_distance_m: float = 3.0,
) -> np.ndarray | None:
    """Intersect a unit ray `(origin, direction)` with horizontal plane `z = plane_z_m`."""
    dz = float(direction[2])
    sin_inc = abs(dz)
    if math.degrees(math.asin(max(0.0, min(1.0, sin_inc)))) < float(min_incidence_deg):
        return None
    t = (float(plane_z_m) - float(origin[2])) / dz
    if not (0.04 <= t <= float(max_distance_m)):
        return None
    pt = origin + t * direction
    return np.array([float(pt[0]), float(pt[1]), float(plane_z_m)], dtype=np.float64)


def triangulate_two_rays(
    o1: np.ndarray,
    d1: np.ndarray,
    o2: np.ndarray,
    d2: np.ndarray,
    *,
    min_cross_angle_deg: float = 6.0,
    max_distance_m: float = 3.0,
) -> tuple[np.ndarray, float, float] | None:
    """Closed-form midpoint triangulation of two 3D unit rays.

    Returns `(point_mid_3d, skew_distance_m, cross_angle_deg)` or `None` if degenerate.
    """
    u = np.asarray(d1, dtype=np.float64).reshape(3)
    v = np.asarray(d2, dtype=np.float64).reshape(3)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    b = float(np.dot(u, v))
    cross_angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, abs(b)))))
    if cross_angle_deg < float(min_cross_angle_deg):
        return None
    denom = 1.0 - b * b
    if denom < 1e-8:
        return None
    w0 = np.asarray(o1, dtype=np.float64).reshape(3) - np.asarray(o2, dtype=np.float64).reshape(3)
    d_val = float(np.dot(u, w0))
    e_val = float(np.dot(v, w0))
    t1 = (b * e_val - d_val) / denom
    t2 = (e_val - b * d_val) / denom
    if not (0.04 <= t1 <= max_distance_m and 0.04 <= t2 <= max_distance_m):
        return None
    p1 = o1 + t1 * u
    p2 = o2 + t2 * v
    p_mid = 0.5 * (p1 + p2)
    skew_m = float(np.linalg.norm(p1 - p2))
    if not np.isfinite(p_mid).all():
        return None
    return p_mid, skew_m, cross_angle_deg


def compute_optimal_wrist_hover_pose(
    target_xy: tuple[float, float],
    *,
    z_est_m: float = 0.015,
    hover_z_m: float = 0.20,
    wrist_calib: CalibrationTransform,
    intrinsics_k: np.ndarray,
    width: int,
    height: int,
    target_v_norm: float = 0.40,
    bounds: Any | None = None,
) -> Pose3D:
    """Compute a top-down wrist hover pose using exact `T_ee_cam` so the target lands cleanly
    in the upper-middle of the wrist image (`u ~= 0.50, v ~= target_v_norm`), clear of gripper jaws.
    """
    px, py = float(target_xy[0]), float(target_xy[1])
    yaw = math.atan2(py, px) if math.hypot(px, py) > 0.05 else 0.0
    hz = max(0.14, min(0.32, float(hover_z_m)))
    r_be = _rpy_to_rotmat(0.0, math.pi / 2.0, yaw)
    t_he = wrist_calib.hand_eye_matrix()
    p_off = r_be @ t_he[:3, 3]

    k = np.asarray(intrinsics_k, dtype=np.float64).reshape(3, 3)
    fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
    if fx > 1e-6 and fy > 1e-6:
        xn = (0.5 * float(width) - cx) / fx
        yn = (float(target_v_norm) * float(height) - cy) / fy
    else:
        xn, yn = 0.0, -0.15
    d_cam = np.array([xn, yn, 1.0], dtype=np.float64)
    d_base = r_be @ (t_he[:3, :3] @ d_cam)

    if float(d_base[2]) < -0.20:
        t = (float(z_est_m) - (hz + float(p_off[2]))) / float(d_base[2])
        if 0.06 <= t <= 0.85:
            hx = px - float(p_off[0]) - t * float(d_base[0])
            hy = py - float(p_off[1]) - t * float(d_base[1])
        else:
            hx, hy = px, py
    else:
        hx, hy = px, py

    pose = Pose3D(
        x=round(hx, 5),
        y=round(hy, 5),
        z=round(hz, 5),
        roll=0.0,
        pitch=round(math.pi / 2.0, 6),
        yaw=round(yaw, 6),
        frame_id="base_link",
        unit="m",
        source="calibrated_rgb_hover",
        calibration_version=wrist_calib.version,
    )
    if bounds is not None:
        pose = pose.model_copy(
            update={
                "x": round(max(float(bounds.x_min) + 0.01, min(float(bounds.x_max) - 0.01, pose.x)), 5),
                "y": round(max(float(bounds.y_min) + 0.01, min(float(bounds.y_max) - 0.01, pose.y)), 5),
                "z": round(max(float(bounds.z_min) + 0.06, min(float(bounds.z_max) - 0.02, pose.z)), 5),
            }
        )
    return pose


def compute_lateral_stereo_candidates(
    hover_pose: Pose3D,
    *,
    primary_shift_m: float = 0.070,
    fallback_shift_m: float = 0.050,
    shifts_m: tuple[float, ...] | None = None,
    bounds: Any | None = None,
) -> list[Pose3D]:
    """Generate pure-translation lateral stereo Pose 2 candidates perpendicular to wrist heading."""
    yaw = _ee_top_down_heading_yaw(hover_pose)
    # `+Y_end` in base_link XY is perpendicular to `+Z_end` (aligned with wrist image horizontal axis)
    lat_x, lat_y = -math.sin(yaw), math.cos(yaw)
    pref_sign = -1.0 if (hover_pose.y * lat_y > 0.0) else 1.0
    mags = shifts_m if shifts_m is not None else (float(primary_shift_m), float(fallback_shift_m))
    candidates: list[Pose3D] = []
    for mag in mags:
        for sign in (pref_sign, -pref_sign):
            nx = hover_pose.x + sign * float(mag) * lat_x
            ny = hover_pose.y + sign * float(mag) * lat_y
            if bounds is not None:
                if not (
                    float(bounds.x_min) + 0.01 <= nx <= float(bounds.x_max) - 0.01
                    and float(bounds.y_min) + 0.01 <= ny <= float(bounds.y_max) - 0.01
                ):
                    continue
            candidates.append(
                hover_pose.model_copy(
                    update={
                        "x": round(nx, 5),
                        "y": round(ny, 5),
                        "roll": 0.0,
                        "pitch": round(math.pi / 2.0, 6),
                        "yaw": round(yaw, 6),
                        "source": "calibrated_rgb_stereo_view2",
                    }
                )
            )
    return candidates


def rank_stereo_pose2_candidates(
    hover_pose: Pose3D,
    *,
    o1: np.ndarray,
    d1: np.ndarray,
    obs1: MaskObservation,
    wrist_calib: CalibrationTransform,
    intrinsics_k: np.ndarray,
    dist_coeffs: np.ndarray | None,
    width: int,
    height: int,
    z_max_m: float,
    z_prior_m: float | None = None,
    bounds: Any | None = None,
    reachability_fn: Callable[[Pose3D], bool] | None = None,
) -> list[tuple[Pose3D, float, int]]:
    """Rank lateral stereo Pose 2 candidates by exact projected FOV safety across all heights.

    Always prefers the lateral direction that moves the target INWARD toward the image center
    instead of pushing off-center or elevated objects out of the frame. Adapts baseline for
    close/large/elevated targets and returns `(pose2, min_edge_margin_norm, direction_sign)`
    sorted best-first.
    """
    bw = max(1, obs1.bbox_px[2] - obs1.bbox_px[0])
    bh = max(1, obs1.bbox_px[3] - obs1.bbox_px[1])
    max_dim_ratio = max(bw / float(max(width, 1)), bh / float(max(height, 1)))
    is_close_or_large = (
        max_dim_ratio >= 0.20
        or (z_prior_m is not None and (float(o1[2]) - float(z_prior_m)) < 0.21)
    )
    shifts = (0.050, 0.040, 0.065) if is_close_or_large else (0.070, 0.055, 0.045)

    # Sample heights along Ray 1 to verify the entire feasible epipolar curve stays well inside View 2
    z_hi = max(0.04, min(float(z_max_m), float(o1[2]) - 0.07))
    if z_prior_m is not None:
        z_checks = sorted(
            {
                max(0.005, min(z_hi, float(z_prior_m) - 0.045)),
                max(0.005, min(z_hi, float(z_prior_m))),
                max(0.005, min(z_hi, float(z_prior_m) + 0.045)),
            }
        )
    else:
        z_checks = [z for z in (0.005, 0.045, 0.095, z_hi) if z <= z_hi + 1e-6]
        if not z_checks:
            z_checks = [0.015]

    pts_ray: list[np.ndarray] = []
    for zc in z_checks:
        pt = intersect_ray_with_plane(o1, d1, zc)
        if pt is not None:
            pts_ray.append(pt)
    if not pts_ray:
        return []

    yaw = _ee_top_down_heading_yaw(hover_pose)
    lat_vec = np.array([-math.sin(yaw), math.cos(yaw)], dtype=np.float64)
    raw_cands = compute_lateral_stereo_candidates(hover_pose, shifts_m=shifts, bounds=bounds)

    scored: list[tuple[tuple[int, float, float], Pose3D, float, int]] = []
    for cand in raw_cands:
        cand = cand.model_copy(update={"calibration_version": wrist_calib.version})
        if reachability_fn is not None and not reachability_fn(cand):
            continue
        arm_cand = ArmState(ee_pose=cand)
        margins: list[float] = []
        valid_all = True
        for pt in pts_ray:
            uv = project_base_point_to_camera_uv(
                pt,
                arm_state=arm_cand,
                calibration=wrist_calib,
                intrinsics_k=intrinsics_k,
                width=width,
                height=height,
                dist_coeffs=dist_coeffs,
                margin_norm=0.0,
            )
            if uv is None:
                valid_all = False
                margins.append(-1.0)
            else:
                margins.append(min(uv[0], 1.0 - uv[0], uv[1], 1.0 - uv[1]))
        valid_count = sum(1 for m in margins if m >= 0.0)
        if valid_count == 0:
            continue
        min_margin = min(margins) if margins else -1.0
        pos_margins = [m for m in margins if m >= 0.0]
        eff_margin = min_margin if valid_all else (min(pos_margins) if pos_margins else -1.0)

        delta_xy = np.array([cand.x - hover_pose.x, cand.y - hover_pose.y], dtype=np.float64)
        proj_lat = float(np.dot(delta_xy, lat_vec))
        dir_sign = 1 if proj_lat >= 0.0 else -1
        baseline_m = float(np.linalg.norm(delta_xy))

        # Prefer: (1) all sampled heights in-bounds, (2) high edge margin >=14%,
        # (3) mild baseline preference once comfortably framed >= 14% margin
        safe_tier = 2 if (valid_all and min_margin >= 0.14) else (1 if (valid_all and min_margin >= 0.07) else 0)
        framing_score = min(eff_margin, 0.24) + (0.25 * baseline_m if safe_tier == 2 else 0.0)
        scored.append(((valid_count, safe_tier, framing_score, eff_margin), cand, eff_margin, dir_sign))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [(cand, margin, dsign) for _, cand, margin, dsign in scored]


def _masked_ncc_overlap(
    tmpl: np.ndarray,
    tmpl_mask_bool: np.ndarray,
    img2: np.ndarray,
    x0: int,
    y0: int,
    min_mask_ratio: float = 0.55,
) -> float:
    """Compute exact masked normalized cross-correlation for near-border candidate placements."""
    th, tw = tmpl.shape[:2]
    h2, w2 = img2.shape[:2]
    ox1, oy1 = max(0, x0), max(0, y0)
    ox2, oy2 = min(w2, x0 + tw), min(h2, y0 + th)
    if ox2 <= ox1 or oy2 <= oy1:
        return -1.0
    tx1, ty1 = ox1 - x0, oy1 - y0
    tx2, ty2 = tx1 + (ox2 - ox1), ty1 + (oy2 - oy1)
    sub_m = tmpl_mask_bool[ty1:ty2, tx1:tx2]
    total_m = int(np.count_nonzero(tmpl_mask_bool))
    valid_m = int(np.count_nonzero(sub_m))
    if total_m < 16 or valid_m < max(16, int(min_mask_ratio * total_m)):
        return -1.0
    p1 = tmpl[ty1:ty2, tx1:tx2][sub_m].astype(np.float32)
    p2 = img2[oy1:oy2, ox1:ox2][sub_m].astype(np.float32)
    p1 = p1 - p1.mean(axis=0, keepdims=True)
    p2 = p2 - p2.mean(axis=0, keepdims=True)
    denom = float(np.linalg.norm(p1) * np.linalg.norm(p2))
    if denom <= 1e-6 or not math.isfinite(denom):
        return -1.0
    val = float(np.sum(p1 * p2) / denom)
    return val if math.isfinite(val) else -1.0


def match_epipolar_template_stereo(
    img1_bgr: np.ndarray,
    mask1: np.ndarray,
    uv1_px: tuple[float, float],
    bbox1_px: tuple[int, int, int, int],
    t_bc1: np.ndarray,
    img2_bgr: np.ndarray,
    t_bc2: np.ndarray,
    *,
    intrinsics_k: np.ndarray,
    dist_coeffs: np.ndarray | None = None,
    z_min_m: float = -0.005,
    z_max_m: float = 0.20,
    step_m: float = 0.001,
    perp_tol_px: int = 6,
    min_score: float = 0.55,
) -> EpipolarMatchResult | None:
    """Sweep `z` along the calibrated View-1 ray and match the foreground-masked View-1
    target patch along the exact 1D epipolar curve in View 2.

    Uses a tight foreground + silhouette-edge mask (`dilate(mask1, halo)`) so multi-depth
    background clutter (such as printed text on a box/notebook beneath an elevated object)
    does not corrupt correlation, and seamlessly evaluates in-bounds overlap near image edges
    so the epipolar search is never prematurely truncated.
    """
    h1, w1 = img1_bgr.shape[:2]
    h2, w2 = img2_bgr.shape[:2]
    u1, v1 = float(uv1_px[0]), float(uv1_px[1])
    k = np.asarray(intrinsics_k, dtype=np.float64).reshape(3, 3)
    dc = (
        np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
        if dist_coeffs is not None and len(dist_coeffs) > 0
        else np.zeros(5, dtype=np.float64)
    )

    o1, d1 = pixel_to_base_ray(u1, v1, intrinsics_k=k, dist_coeffs=dc, t_base_cam=t_bc1)
    if float(d1[2]) >= -0.15:
        return None

    # Tight template framing the object + small silhouette halo (no distant background)
    bx1, by1, bx2, by2 = bbox1_px
    bw = max(12, bx2 - bx1)
    bh = max(12, by2 - by1)
    pad = max(8, min(14, int(round(0.14 * min(bw, bh)))))
    max_half = 105
    tx1 = max(0, min(int(round(u1)) - 16, bx1 - pad))
    ty1 = max(0, min(int(round(v1)) - 16, by1 - pad))
    tx2 = min(w1, max(int(round(u1)) + 17, bx2 + pad))
    ty2 = min(h1, max(int(round(v1)) + 17, by2 + pad))
    # Cap overly huge templates symmetrically around (u1, v1)
    if (tx2 - tx1) > 2 * max_half:
        cx_i = int(round(u1))
        tx1 = max(0, cx_i - max_half)
        tx2 = min(w1, cx_i + max_half)
    if (ty2 - ty1) > 2 * max_half:
        cy_i = int(round(v1))
        ty1 = max(0, cy_i - max_half)
        ty2 = min(h1, cy_i + max_half)

    tw, th = tx2 - tx1, ty2 - ty1
    if tw < 16 or th < 16:
        return None

    tmpl = img1_bgr[ty1:ty2, tx1:tx2]
    cu_in_tmpl = u1 - float(tx1)
    cv_in_tmpl = v1 - float(ty1)

    # Build tight foreground + silhouette-edge mask so different-depth background clutter is excluded
    m1_u8 = (np.asarray(mask1) > 0).astype(np.uint8)
    if m1_u8.shape[:2] == (h1, w1):
        sub_m = m1_u8[ty1:ty2, tx1:tx2]
        halo_r = max(5, min(9, int(round(0.12 * min(bw, bh)))))
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo_r + 1, 2 * halo_r + 1))
        tmpl_mask_u8 = cv2.dilate(sub_m * 255, kern)
        # Ensure at least some non-zero pixels exist
        if int(np.count_nonzero(tmpl_mask_u8)) < 24:
            tmpl_mask_u8 = np.full((th, tw), 255, dtype=np.uint8)
    else:
        tmpl_mask_u8 = np.full((th, tw), 255, dtype=np.uint8)
    tmpl_mask_bool = tmpl_mask_u8 > 0

    # Sample 3D points along Ray 1 for z in [z_min_m, z_hi]
    z_hi = min(float(z_max_m), float(o1[2]) - 0.06)
    if z_hi <= float(z_min_m) + 0.005:
        return None
    z_samples = np.arange(float(z_min_m), z_hi + 0.5 * float(step_m), float(step_m), dtype=np.float64)
    t_samples = (z_samples - float(o1[2])) / float(d1[2])
    valid_t = (t_samples >= 0.04) & (t_samples <= 2.5)
    if int(np.count_nonzero(valid_t)) < 5:
        return None
    z_samples = z_samples[valid_t]
    t_samples = t_samples[valid_t]
    pts_base = o1[None, :] + t_samples[:, None] * d1[None, :]

    # Project all candidate 3D points into View 2
    r_bc2 = np.asarray(t_bc2[:3, :3], dtype=np.float64)
    p_bc2 = np.asarray(t_bc2[:3, 3], dtype=np.float64)
    pts_cam2 = (pts_base - p_bc2[None, :]) @ r_bc2
    in_front = pts_cam2[:, 2] > 0.04
    if int(np.count_nonzero(in_front)) < 5:
        return None
    z_samples = z_samples[in_front]
    pts_cam2 = pts_cam2[in_front]

    proj_2d, _ = cv2.projectPoints(
        pts_cam2.reshape(-1, 1, 3),
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        k,
        dc,
    )
    uv2_all = proj_2d.reshape(-1, 2)

    # Keep EVERY epipolar point whose target center stays inside img2 (never prematurely truncate!)
    in_center = (
        (uv2_all[:, 0] >= 12.0)
        & (uv2_all[:, 0] <= float(w2) - 12.0)
        & (uv2_all[:, 1] >= 12.0)
        & (uv2_all[:, 1] <= float(h2) - 12.0)
    )
    if int(np.count_nonzero(in_center)) < 5:
        return None
    z_valid = z_samples[in_center]
    uv2_valid = uv2_all[in_center]

    # Compute epipolar tangent & normal direction in View 2
    ptol = max(1, int(perp_tol_px))
    epi_vec = uv2_valid[-1] - uv2_valid[0]
    epi_len = float(np.linalg.norm(epi_vec))
    if epi_len > 1e-3:
        t_epi = epi_vec / epi_len
        n_epi = np.array([-t_epi[1], t_epi[0]], dtype=np.float64)
    else:
        n_epi = np.array([0.0, 1.0], dtype=np.float64)

    # Fast OpenCV masked matchTemplate over all interior points where full template fits in img2
    margin_l = cu_in_tmpl
    margin_r = float(tw) - cu_in_tmpl
    margin_t = cv_in_tmpl
    margin_b = float(th) - cv_in_tmpl
    full_fit = (
        (uv2_valid[:, 0] >= margin_l)
        & (uv2_valid[:, 0] <= float(w2) - margin_r)
        & (uv2_valid[:, 1] >= margin_t)
        & (uv2_valid[:, 1] <= float(h2) - margin_b)
    )

    best_score = -2.0
    best_idx = -1
    best_x0 = 0.0
    best_y0 = 0.0
    best_from_map = False
    best_mx = 0
    best_my = 0
    res_map: np.ndarray | None = None
    roi_x0 = 0
    roi_y0 = 0

    perp_offsets = np.arange(-ptol, ptol + 1, dtype=np.float64)

    if np.any(full_fit):
        uv_fit = uv2_valid[full_fit]
        u2_min = float(np.min(uv_fit[:, 0]))
        u2_max = float(np.max(uv_fit[:, 0]))
        v2_min = float(np.min(uv_fit[:, 1]))
        v2_max = float(np.max(uv_fit[:, 1]))

        roi_x0 = max(0, int(math.floor(u2_min - cu_in_tmpl)) - ptol - 2)
        roi_y0 = max(0, int(math.floor(v2_min - cv_in_tmpl)) - ptol - 2)
        roi_x1 = min(w2, int(math.ceil(u2_max + (tw - cu_in_tmpl))) + ptol + 2)
        roi_y1 = min(h2, int(math.ceil(v2_max + (th - cv_in_tmpl))) + ptol + 2)
        if (roi_x1 - roi_x0) >= tw and (roi_y1 - roi_y0) >= th:
            roi_2 = img2_bgr[roi_y0:roi_y1, roi_x0:roi_x1]
            # Use 3-channel mask matching BGR template for OpenCV masked TM_CCOEFF_NORMED
            mask_3ch = cv2.merge([tmpl_mask_u8, tmpl_mask_u8, tmpl_mask_u8])
            raw_map = cv2.matchTemplate(roi_2, tmpl, cv2.TM_CCOEFF_NORMED, mask=mask_3ch)
            res_map = np.nan_to_num(raw_map, nan=-1.0, posinf=-1.0, neginf=-1.0)
            mh, mw = res_map.shape[:2]

            for idx in np.where(full_fit)[0]:
                u2_i, v2_i = float(uv2_valid[idx, 0]), float(uv2_valid[idx, 1])
                base_mx = u2_i - cu_in_tmpl - float(roi_x0)
                base_my = v2_i - cv_in_tmpl - float(roi_y0)
                for p_off in perp_offsets:
                    mx = int(round(base_mx + p_off * float(n_epi[0])))
                    my = int(round(base_my + p_off * float(n_epi[1])))
                    if 0 <= mx < mw and 0 <= my < mh:
                        sc = float(res_map[my, mx])
                        if sc > best_score:
                            best_score = sc
                            best_idx = int(idx)
                            best_mx = mx
                            best_my = my
                            best_x0 = float(roi_x0 + mx)
                            best_y0 = float(roi_y0 + my)
                            best_from_map = True

    # Evaluate partial-border epipolar points (when an elevated/close object nears an image edge)
    border_indices = np.where(~full_fit)[0]
    if border_indices.size > 0:
        checked_coords: set[tuple[int, int]] = set()
        # Sample border points at ~2px spacing along the epipolar line, then refine around peak
        border_perp = np.arange(-ptol, ptol + 1, 2, dtype=np.float64)
        for idx in border_indices[::2]:
            u2_i, v2_i = float(uv2_valid[idx, 0]), float(uv2_valid[idx, 1])
            base_x0 = u2_i - cu_in_tmpl
            base_y0 = v2_i - cv_in_tmpl
            for p_off in border_perp:
                x0_i = int(round(base_x0 + p_off * float(n_epi[0])))
                y0_i = int(round(base_y0 + p_off * float(n_epi[1])))
                if (x0_i, y0_i) in checked_coords:
                    continue
                checked_coords.add((x0_i, y0_i))
                sc = _masked_ncc_overlap(tmpl, tmpl_mask_bool, img2_bgr, x0_i, y0_i)
                if sc > best_score:
                    best_score = sc
                    best_idx = int(idx)
                    best_x0 = float(x0_i)
                    best_y0 = float(y0_i)
                    best_from_map = False
        # Local 1-px refinement if peak came from partial-border region
        if best_idx >= 0 and not best_from_map:
            cx0, cy0 = int(round(best_x0)), int(round(best_y0))
            for dx in (-2, -1, 0, 1, 2):
                for dy in (-2, -1, 0, 1, 2):
                    if (cx0 + dx, cy0 + dy) in checked_coords:
                        continue
                    sc = _masked_ncc_overlap(tmpl, tmpl_mask_bool, img2_bgr, cx0 + dx, cy0 + dy)
                    if sc > best_score:
                        best_score = sc
                        best_x0 = float(cx0 + dx)
                        best_y0 = float(cy0 + dy)

    if best_idx < 0 or not math.isfinite(best_score):
        return None

    # Sub-pixel parabolic refinement when peak lies cleanly inside res_map
    if best_from_map and res_map is not None:
        mh, mw = res_map.shape[:2]
        sub_x, sub_y = float(best_mx), float(best_my)
        if 1 <= best_mx < mw - 1:
            l_v, c_v, r_v = (
                float(res_map[best_my, best_mx - 1]),
                float(res_map[best_my, best_mx]),
                float(res_map[best_my, best_mx + 1]),
            )
            denom_x = l_v - 2.0 * c_v + r_v
            if abs(denom_x) > 1e-6:
                sub_x += max(-0.5, min(0.5, 0.5 * (l_v - r_v) / denom_x))
        if 1 <= best_my < mh - 1:
            t_v, c_v, b_v = (
                float(res_map[best_my - 1, best_mx]),
                float(res_map[best_my, best_mx]),
                float(res_map[best_my + 1, best_mx]),
            )
            denom_y = t_v - 2.0 * c_v + b_v
            if abs(denom_y) > 1e-6:
                sub_y += max(-0.5, min(0.5, 0.5 * (t_v - b_v) / denom_y))
        u2_peak = float(roi_x0) + sub_x + cu_in_tmpl
        v2_peak = float(roi_y0) + sub_y + cv_in_tmpl
    else:
        u2_peak = best_x0 + cu_in_tmpl
        v2_peak = best_y0 + cv_in_tmpl

    o2, d2 = pixel_to_base_ray(u2_peak, v2_peak, intrinsics_k=k, dist_coeffs=dc, t_base_cam=t_bc2)
    tri = triangulate_two_rays(o1, d1, o2, d2, min_cross_angle_deg=5.0)
    if tri is None:
        return None
    p3d, skew_m, cross_ang = tri

    epi_pts = [
        (float(uv2_valid[i, 0]), float(uv2_valid[i, 1]))
        for i in range(0, len(uv2_valid), max(1, len(uv2_valid) // 25))
    ]
    return EpipolarMatchResult(
        ok=best_score >= float(min_score) and skew_m <= 0.025,
        score=round(best_score, 4),
        uv2_peak_px=(round(u2_peak, 2), round(v2_peak, 2)),
        z_ncc_m=round(float(z_valid[best_idx]), 5),
        point_3d_m=p3d,
        skew_m=round(skew_m, 5),
        cross_angle_deg=round(cross_ang, 2),
        epipolar_pts_px=epi_pts,
    )


def estimate_grasp_footprint_from_mask(
    mask: np.ndarray,
    *,
    t_base_cam: np.ndarray,
    intrinsics_k: np.ndarray,
    dist_coeffs: np.ndarray | None,
    plane_z_m: float,
) -> tuple[tuple[float, float], float, float, float]:
    """Project a segmented 2D mask contour onto horizontal plane `z = plane_z_m` in `base_link`
    and fit `cv2.minAreaRect` to obtain `(center_xy, width_along_jaw_m, length_m, yaw_rad)`.
    """
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        pts_uv = largest.reshape(-1, 2).astype(np.float64)
    else:
        ys, xs = np.nonzero(mask_u8)
        if xs.size == 0:
            raise ValueError("Empty mask for footprint estimation.")
        pts_uv = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=-1)

    if pts_uv.shape[0] > 600:
        stride = max(1, pts_uv.shape[0] // 600)
        pts_uv = pts_uv[::stride]

    k = np.asarray(intrinsics_k, dtype=np.float64).reshape(3, 3)
    dc = (
        np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
        if dist_coeffs is not None and len(dist_coeffs) > 0
        else np.zeros(5, dtype=np.float64)
    )
    if np.any(np.abs(dc) > 1e-9):
        undist = cv2.undistortPoints(pts_uv.reshape(-1, 1, 2), k, dc).reshape(-1, 2)
    else:
        undist = np.stack(
            [(pts_uv[:, 0] - float(k[0, 2])) / float(k[0, 0]), (pts_uv[:, 1] - float(k[1, 2])) / float(k[1, 1])],
            axis=-1,
        )

    d_cam = np.concatenate([undist, np.ones((undist.shape[0], 1), dtype=np.float64)], axis=1)
    r_bc = np.asarray(t_base_cam[:3, :3], dtype=np.float64)
    o_base = np.asarray(t_base_cam[:3, 3], dtype=np.float64)
    r_base = d_cam @ r_bc.T
    valid = r_base[:, 2] < -0.15
    if int(np.count_nonzero(valid)) < 4:
        raise ValueError("Insufficient valid downward rays for footprint projection.")
    r_base = r_base[valid]
    t_vals = (float(plane_z_m) - float(o_base[2])) / r_base[:, 2]
    valid_t = (t_vals >= 0.04) & (t_vals <= 2.5)
    if int(np.count_nonzero(valid_t)) < 4:
        raise ValueError("Footprint ray intersections out of range.")
    pts_xy = o_base[:2][None, :] + t_vals[valid_t, None] * r_base[valid_t, :2]

    xy_mm = (pts_xy * 1000.0).astype(np.float32)
    rect = cv2.minAreaRect(xy_mm)
    (rcx_mm, rcy_mm), (rw_mm, rh_mm), angle_deg = rect
    dim_a = max(0.012, float(rw_mm) / 1000.0)
    dim_b = max(0.012, float(rh_mm) / 1000.0)
    theta = math.radians(float(angle_deg))
    if dim_a <= dim_b:
        width_along_jaw = dim_a
        length_m = dim_b
        shorter_axis_angle = theta
    else:
        width_along_jaw = dim_b
        length_m = dim_a
        shorter_axis_angle = theta + 0.5 * math.pi
    yaw_rad = _normalize_jaw_yaw(shorter_axis_angle - 0.5 * math.pi)
    return (float(rcx_mm) / 1000.0, float(rcy_mm) / 1000.0), width_along_jaw, length_m, yaw_rad


def _find_color_component_mask(
    img_bgr: np.ndarray,
    query: str,
    *,
    hint_uv_norm: tuple[float, float] | None = None,
    bbox_norm: list[float] | None = None,
) -> np.ndarray | None:
    h, w = img_bgr.shape[:2]
    cmask = _color_hsv_mask(img_bgr, query)
    if cmask is None:
        return None
    if bbox_norm is not None:
        x1, y1, x2, y2 = [float(v) for v in bbox_norm[:4]]
        px1 = max(0, int(math.floor(x1 * w)))
        py1 = max(0, int(math.floor(y1 * h)))
        px2 = min(w, int(math.ceil(x2 * w)))
        py2 = min(h, int(math.ceil(y2 * h)))
        roi = np.zeros_like(cmask)
        roi[py1:py2, px1:px2] = 255
        cmask = cv2.bitwise_and(cmask, roi)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cmask, connectivity=8)
    min_area = max(35, int(0.0004 * h * w))
    max_area = int(0.42 * h * w)
    valid_ids = [
        idx for idx in range(1, num_labels) if min_area <= int(stats[idx, cv2.CC_STAT_AREA]) <= max_area
    ]
    if not valid_ids:
        return None
    if hint_uv_norm is not None:
        hx, hy = float(hint_uv_norm[0]) * w, float(hint_uv_norm[1]) * h
        best_idx = min(
            valid_ids,
            key=lambda i: (float(centroids[i][0]) - hx) ** 2 + (float(centroids[i][1]) - hy) ** 2,
        )
    else:
        best_idx = max(valid_ids, key=lambda i: int(stats[i, cv2.CC_STAT_AREA]))
    return labels == best_idx


def _mask_to_observation(mask: np.ndarray, *, method: str) -> MaskObservation:
    """Compute a general-purpose geometric target center from a segmented 2D mask.

    - Retains the largest connected component to reject stray mask noise.
    - Uses 2D OBB (`cv2.minAreaRect`) + moments fusion for convex/compact/straight shapes
      (cubes, boxes, cups, bottles, pens, screwdrivers, phones, mice).
    - Uses a distance-transform interior core (`cv2.distanceTransform`) when the OBB center
      lies outside a concave/curved/L-shaped silhouette (scissors, pliers, curved handles)
      so the tracked & grasped point always lands on solid object material.
    """
    h, w = mask.shape[:2]
    m_raw = (np.asarray(mask) > 0).astype(np.uint8)
    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(m_raw, connectivity=8)
    if num_lbl > 2:
        best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m_u8 = (lbls == best_lbl).astype(np.uint8)
    else:
        m_u8 = m_raw

    m_bool = m_u8 > 0
    ys, xs = np.nonzero(m_bool)
    if xs.size == 0:
        raise ValueError("Empty mask.")

    m_u = float(np.mean(xs))
    m_v = float(np.mean(ys))
    v_bot = float(np.percentile(ys, 88))
    x1, y1 = int(xs.min()), int(ys.min())
    x2, y2 = int(xs.max()) + 1, int(ys.max()) + 1
    bbox_norm = [
        round(x1 / float(w), 4),
        round(y1 / float(h), 4),
        round(x2 / float(w), 4),
        round(y2 / float(h), 4),
    ]

    center_u, center_v = m_u, m_v
    center_kind = "mask_centroid"
    obb_rect: tuple[tuple[float, float], tuple[float, float], float] | None = None

    contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area_c = float(cv2.contourArea(largest))
        if area_c >= 16.0 and largest.shape[0] >= 5:
            rect = cv2.minAreaRect(largest)
            (obb_u, obb_v), (rw, rh), ang = rect
            obb_rect = ((float(obb_u), float(obb_v)), (float(rw), float(rh)), float(ang))
            hull = cv2.convexHull(largest)
            hull_area = max(1.0, float(cv2.contourArea(hull)))
            hull_solidity = area_c / hull_area
            rect_fill = area_c / max(1.0, float(rw) * float(rh))

            ou_i = max(0, min(w - 1, int(round(obb_u))))
            ov_i = max(0, min(h - 1, int(round(obb_v))))
            # Check small 3x3 neighborhood around OBB center for mask membership
            obb_inside = bool(np.any(m_bool[max(0, ov_i - 1) : min(h, ov_i + 2), max(0, ou_i - 1) : min(w, ou_i + 2)]))

            if obb_inside and hull_solidity >= 0.70 and rect_fill >= 0.45:
                center_u = 0.75 * float(obb_u) + 0.25 * m_u
                center_v = 0.75 * float(obb_v) + 0.25 * m_v
                center_kind = "obb"
            else:
                mu_i = max(0, min(w - 1, int(round(m_u))))
                mv_i = max(0, min(h - 1, int(round(m_v))))
                centroid_inside = bool(m_bool[mv_i, mu_i])
                if not obb_inside and not centroid_inside:
                    # Concave / L-shaped / curved tool: pick interior solid core closest to centroid
                    dt = cv2.distanceTransform(m_u8, cv2.DIST_L2, 5)
                    fg_dt = dt[ys, xs]
                    d_to_cent = np.hypot(xs.astype(np.float64) - m_u, ys.astype(np.float64) - m_v)
                    span = max(10.0, math.hypot(x2 - x1, y2 - y1))
                    score = fg_dt.astype(np.float64) / (1.0 + 1.2 * (d_to_cent / span))
                    best_k = int(np.argmax(score))
                    center_u = float(xs[best_k])
                    center_v = float(ys[best_k])
                    center_kind = "dt_core"
                elif obb_inside and hull_solidity >= 0.55:
                    center_u = 0.5 * float(obb_u) + 0.5 * m_u
                    center_v = 0.5 * float(obb_v) + 0.5 * m_v
                    center_kind = "obb_blend"

    return MaskObservation(
        mask=m_bool,
        centroid_uv_px=(round(center_u, 2), round(center_v, 2)),
        bottom_uv_px=(round(center_u, 2), round(v_bot, 2)),
        bbox_px=(x1, y1, x2, y2),
        bbox_norm=bbox_norm,
        area_px=int(xs.size),
        method=method,
        center_kind=center_kind,
        obb_rect=obb_rect,
    )


def _match_rendered_bbox(meta: dict[str, Any] | None, query: str) -> list[float] | None:
    if not isinstance(meta, dict):
        return None
    rendered = meta.get("rendered_objects")
    if not isinstance(rendered, list) or not rendered:
        return None
    q = (query or "").strip().lower()
    if not q:
        return None
    for item in rendered:
        if not isinstance(item, dict) or not item.get("bbox_norm"):
            continue
        oid = str(item.get("object_id") or "").lower()
        lbl = str(item.get("label") or "").lower()
        if q == oid or q == lbl or (lbl and (lbl in q or q in lbl)) or (oid and oid in q):
            return [float(v) for v in item["bbox_norm"]]
    return None


def _draw_stereo_debug_preview(
    img1: np.ndarray,
    obs1: MaskObservation,
    img2: np.ndarray | None,
    epipolar: EpipolarMatchResult | None,
    *,
    label: str,
    grasp_pose: Pose3D | None,
    z_surface_m: float | None,
    width_m: float,
    method: str,
) -> np.ndarray:
    left = img1.copy()
    h, w = left.shape[:2]
    overlay = left.copy()
    overlay[obs1.mask] = (40, 225, 110)
    cv2.addWeighted(overlay, 0.32, left, 0.68, 0.0, left)
    if obs1.obb_rect is not None:
        box_pts = np.rint(cv2.boxPoints(obs1.obb_rect)).astype(np.int32)
        cv2.polylines(left, [box_pts], True, (56, 220, 120), 2, cv2.LINE_AA)
    else:
        cv2.rectangle(left, (obs1.bbox_px[0], obs1.bbox_px[1]), (obs1.bbox_px[2], obs1.bbox_px[3]), (56, 220, 120), 2)
    c1 = (int(round(obs1.centroid_uv_px[0])), int(round(obs1.centroid_uv_px[1])))
    cv2.drawMarker(left, c1, (0, 255, 255), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
    if grasp_pose is not None:
        hud1 = (
            f"V1 [{method}|{obs1.center_kind}] {label or 'target'} -> "
            f"({grasp_pose.x*100:.1f},{grasp_pose.y*100:.1f},{grasp_pose.z*100:.1f})cm"
        )
    else:
        hud1 = f"V1 [{method}|{obs1.center_kind}] {label or 'target'} (ABORTED: uncertain depth)"
    cv2.rectangle(left, (6, 6), (min(w - 6, 620), 32), (16, 20, 28), -1)
    cv2.putText(left, hud1, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (125, 235, 180), 1, cv2.LINE_AA)

    if img2 is None:
        return left

    right = img2.copy()
    if right.shape[:2] != (h, w):
        right = cv2.resize(right, (w, h), interpolation=cv2.INTER_AREA)
    if epipolar is not None:
        if len(epipolar.epipolar_pts_px) >= 2:
            pts_i = np.array([[int(round(x)), int(round(y))] for x, y in epipolar.epipolar_pts_px], dtype=np.int32)
            cv2.polylines(right, [pts_i], False, (255, 180, 50), 2, cv2.LINE_AA)
        p2 = (int(round(epipolar.uv2_peak_px[0])), int(round(epipolar.uv2_peak_px[1])))
        cv2.drawMarker(right, p2, (40, 80, 255), cv2.MARKER_TILTED_CROSS, 20, 2, cv2.LINE_AA)
        z_str = f"{z_surface_m*100:.1f}cm" if z_surface_m is not None else "?"
        yaw_str = f"{math.degrees(grasp_pose.yaw):.0f}deg" if grasp_pose is not None else "?"
        hud2 = (
            f"V2 NCC={epipolar.score:.3f} skew={epipolar.skew_m*1000:.1f}mm "
            f"z_top={z_str} w={width_m*1000:.0f}mm yaw={yaw_str}"
        )
    else:
        z_str = f"{z_surface_m*100:.1f}cm" if z_surface_m is not None else "?"
        hud2 = f"V2 z_top={z_str} w={width_m*1000:.0f}mm"
    cv2.rectangle(right, (6, 6), (min(w - 6, 620), 32), (16, 20, 28), -1)
    cv2.putText(right, hud2, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 210, 255), 1, cv2.LINE_AA)
    return np.hstack([left, right])


class CalibratedRgbGraspBackend:
    """Metric 3D grasping backend for calibrated dual-RGB / wrist-RGB setups (no Student6D)."""

    name = "calibrated_rgb"
    uses_calibrated_pose_io = True

    def __init__(
        self,
        config: GraspConfig,
        *,
        detector: Any = None,
        segmenter: Any = None,
        cameras: Any | None = None,
        calibration_service: Any | None = None,
    ) -> None:
        self.config = config
        self.detector = detector
        self.segmenter = segmenter
        self.cameras = cameras
        self.calibration_service = calibration_service
        self._floor_z_m = max(0.005, float(config.rgbd.floor_z_m))
        self._approach_offset_z_m = float(config.rgbd.approach_offset_z_m)
        self._max_jaw_opening_mm = float(config.max_jaw_opening_mm)

    def _fail(
        self,
        phase: GraspPhase,
        error_code: str,
        reason: str,
        message: str,
        *,
        steps: int = 0,
        first_motion_at: float | None = None,
        trace_dir: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> GraspOutcome:
        return GraspOutcome(
            ok=False,
            phase=phase,
            error_code=error_code,
            termination_reason=reason,
            message=message,
            backend_used=self.name,
            steps_executed=steps,
            reported_held=False,
            first_motion_at=first_motion_at,
            trace_dir=trace_dir,
            metadata=dict(metadata or {}),
        )

    def _resolve_intrinsics(
        self,
        cam_src: Any,
        calib: CalibrationTransform,
        pkt: Any | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray]:
        k_mat: np.ndarray | None = None
        dist: np.ndarray | None = None

        bundles = getattr(self.calibration_service, "_active_bundles", None)
        bundle = bundles.get(cam_src.camera_id) if isinstance(bundles, dict) else None
        if bundle is not None and getattr(bundle, "mono_left", None) is not None:
            ml = bundle.mono_left
            if getattr(ml, "camera_matrix", None):
                k_mat = np.asarray(ml.camera_matrix, dtype=np.float64).reshape(3, 3)
            if getattr(ml, "dist_coeffs", None):
                dist = np.asarray(ml.dist_coeffs, dtype=np.float64).reshape(-1)

        if k_mat is None and calib.intrinsics_k is not None:
            k_mat = np.asarray(calib.intrinsics_k, dtype=np.float64).reshape(3, 3)
        if k_mat is None and pkt is not None and getattr(pkt, "intrinsics_k", None) is not None:
            k_mat = np.asarray(pkt.intrinsics_k, dtype=np.float64).reshape(3, 3)
        if dist is None and pkt is not None and getattr(pkt, "dist_coeffs", None) is not None:
            dc = np.asarray(pkt.dist_coeffs, dtype=np.float64).reshape(-1)
            if dc.size > 0:
                dist = dc

        if k_mat is None or dist is None:
            intr = cam_src.get_intrinsics() if hasattr(cam_src, "get_intrinsics") else None
            if intr is not None:
                if k_mat is None:
                    k_mat = intr.to_matrix_3x3()
                if dist is None and getattr(intr, "dist_coeffs", None):
                    dist = np.asarray(intr.dist_coeffs, dtype=np.float64).reshape(-1)

        if dist is None:
            dist = np.zeros(5, dtype=np.float64)
        return k_mat, dist

    @staticmethod
    def _read_fresh_rgb(
        cam_src: Any,
        *,
        after_monotonic: float | None = None,
        timeout_s: float = 0.60,
        cancel_event: threading.Event | None = None,
    ) -> Any | None:
        deadline = time.monotonic() + max(0.15, float(timeout_s))
        last_pkt = None
        last_seq = -1
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return None
            wait_fn = getattr(cam_src, "wait_latest_rgb", None)
            if callable(wait_fn) and last_seq >= 0:
                pkt = wait_fn(last_seq=last_seq, timeout_s=min(0.15, max(0.02, deadline - time.monotonic())))
            else:
                pkt = cam_src.read_rgb(timeout_s=min(0.25, max(0.05, deadline - time.monotonic())))
            if pkt is not None and getattr(pkt, "rgb_bgr", None) is not None and pkt.rgb_bgr.size > 0:
                last_pkt = pkt
                last_seq = int(getattr(pkt, "seq", last_seq + 1))
                ts = float(getattr(pkt, "timestamp_monotonic", 0.0))
                if after_monotonic is None or ts >= float(after_monotonic):
                    return pkt
            if time.monotonic() >= deadline:
                return last_pkt
            time.sleep(0.02)

    def _run_detector(
        self,
        img_bgr: np.ndarray,
        query: str,
        *,
        detect_fn: DetectFn | None = None,
        hint_uv_norm: tuple[float, float] | None = None,
    ) -> tuple[list[float] | None, str]:
        det_res = None
        try:
            if detect_fn is not None:
                det_res = detect_fn(img_bgr, query)
            elif self.detector is not None:
                if hasattr(self.detector, "detect_async"):
                    try:
                        asyncio.get_running_loop()
                    except RuntimeError:
                        det_res = asyncio.run(self.detector.detect_async(img_bgr, query=query))
                elif hasattr(self.detector, "detect"):
                    det_res = self.detector.detect(img_bgr, query=query)
        except Exception as exc:
            logger.debug("Calibrated RGB detector call failed: %s", exc)
            return None, ""

        if det_res is None:
            return None, ""
        det_used = str(getattr(det_res, "detector_used", "") or "auto")
        match = getattr(det_res, "best_match", None)
        if det_used == "yolo":
            classes = match_coco_classes(query)
            matches = [item for item in (getattr(det_res, "detections", None) or []) if item.label in classes]
            if not matches:
                return None, ""
            if len(matches) == 1:
                match = matches[0]
            elif hint_uv_norm is not None:
                hx, hy = float(hint_uv_norm[0]), float(hint_uv_norm[1])
                match = min(
                    matches,
                    key=lambda it: (
                        (0.5 * (it.bbox_norm[0] + it.bbox_norm[2]) - hx) ** 2
                        + (0.5 * (it.bbox_norm[1] + it.bbox_norm[3]) - hy) ** 2
                    ),
                )
            else:
                return None, ""
        if match is None:
            return None, ""
        return [float(v) for v in match.bbox_norm[:4]], f"detector_{det_used}"

    def _extract_mask(
        self,
        img_bgr: np.ndarray,
        *,
        bbox_norm: list[float] | None,
        point_norm: list[float] | None,
        label: str,
        pre_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, str]:
        h, w = img_bgr.shape[:2]
        max_area = int(0.42 * h * w)

        if pre_mask is not None and pre_mask.shape == (h, w) and 20 <= int(np.count_nonzero(pre_mask)) <= max_area:
            return pre_mask.astype(bool), "color_mask"

        # 1. FastSAM pixel-accurate mask refinement with strict geometric sanity checks
        if self.segmenter is not None and hasattr(self.segmenter, "segment"):
            try:
                if bbox_norm is not None:
                    seg_res, masks = self.segmenter.segment(
                        img_bgr,
                        prompt_mode="box",
                        bbox=tuple(float(v) for v in bbox_norm[:4]),
                        max_masks=3,
                        include_polygon=False,
                    )
                elif point_norm is not None:
                    seg_res, masks = self.segmenter.segment(
                        img_bgr,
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
                    area = int(np.count_nonzero(m0))
                    if 20 <= area <= max_area:
                        sane = True
                        if bbox_norm is not None:
                            bx1, by1, bx2, by2 = [float(v) for v in bbox_norm[:4]]
                            b_area = max(1.0, (bx2 - bx1) * w * (by2 - by1) * h)
                            if area > 2.2 * b_area or area < 0.06 * b_area:
                                sane = False
                            else:
                                pad_x = 0.15 * (bx2 - bx1)
                                pad_y = 0.15 * (by2 - by1)
                                px1 = max(0, int(math.floor((bx1 - pad_x) * w)))
                                py1 = max(0, int(math.floor((by1 - pad_y) * h)))
                                px2 = min(w, int(math.ceil((bx2 + pad_x) * w)))
                                py2 = min(h, int(math.ceil((by2 + pad_y) * h)))
                                inside = int(np.count_nonzero(m0[py1:py2, px1:px2]))
                                if inside < 0.45 * area:
                                    sane = False
                        elif point_norm is not None:
                            pu = max(0, min(w - 1, int(round(float(point_norm[0]) * w))))
                            pv = max(0, min(h - 1, int(round(float(point_norm[1]) * h))))
                            ys, xs = np.nonzero(m0)
                            d_min = float(np.min(np.hypot(xs - pu, ys - pv)))
                            if d_min > max(18.0, 0.05 * min(w, h)):
                                sane = False
                        if sane:
                            return m0, "fastsam_mask"
            except Exception as exc:
                logger.debug("FastSAM refinement skipped: %s", exc)

        # 2. Color mask restricted inside bbox (or seeded near point) for colored tabletop items
        if label:
            cm = _find_color_component_mask(
                img_bgr,
                label,
                hint_uv_norm=(float(point_norm[0]), float(point_norm[1])) if point_norm is not None else None,
                bbox_norm=bbox_norm,
            )
            if cm is not None:
                return cm.astype(bool), "hsv_color_mask"

        # 3. Clean geometric interior fallback
        mask = np.zeros((h, w), dtype=bool)
        if bbox_norm is not None:
            x1, y1, x2, y2 = [float(v) for v in bbox_norm[:4]]
            px1 = max(0, min(w - 1, int(round(x1 * w))))
            py1 = max(0, min(h - 1, int(round(y1 * h))))
            px2 = max(px1 + 1, min(w, int(round(x2 * w))))
            py2 = max(py1 + 1, min(h, int(round(y2 * h))))
            bw, bh = px2 - px1, py2 - py1
            mx = int(round(bw * 0.14)) if bw >= 12 else 0
            my = int(round(bh * 0.14)) if bh >= 12 else 0
            mask[py1 + my : max(py1 + my + 1, py2 - my), px1 + mx : max(px1 + mx + 1, px2 - mx)] = True
            return mask, "bbox_interior"

        assert point_norm is not None
        cx = max(0, min(w - 1, int(round(float(point_norm[0]) * w))))
        cy = max(0, min(h - 1, int(round(float(point_norm[1]) * h))))
        rad = max(8, min(20, int(round(min(w, h) * 0.025))))
        mask[max(0, cy - rad) : min(h, cy + rad + 1), max(0, cx - rad) : min(w, cx + rad + 1)] = True
        return mask, "point_patch"

    def _detect_and_segment(
        self,
        pkt: Any,
        target: GraspTarget,
        *,
        use_explicit_prompt: bool,
        detect_fn: DetectFn | None = None,
        hint_uv_norm: tuple[float, float] | None = None,
    ) -> MaskObservation | None:
        img = pkt.rgb_bgr
        label = (target.label or target.object_id or "").strip()
        bbox_norm: list[float] | None = None
        point_norm: list[float] | None = None
        pre_mask: np.ndarray | None = None
        det_method = ""

        if use_explicit_prompt:
            if target.bbox_norm is not None:
                bbox_norm = [float(v) for v in target.bbox_norm[:4]]
                det_method = "explicit_bbox"
            elif target.point_norm is not None:
                point_norm = [float(v) for v in target.point_norm[:2]]
                det_method = "explicit_point"
            elif target.fg_points_norm:
                point_norm = [float(v) for v in target.fg_points_norm[0][:2]]
                det_method = "explicit_fg_point"

        if bbox_norm is None and point_norm is None and label:
            bbox_det, det_m = self._run_detector(img, label, detect_fn=detect_fn, hint_uv_norm=hint_uv_norm)
            if bbox_det is not None:
                bbox_norm = bbox_det
                det_method = det_m
            else:
                rendered = _match_rendered_bbox(getattr(pkt, "meta", None), label)
                if rendered is not None:
                    bbox_norm = rendered
                    det_method = "rendered_bbox"
                else:
                    cm = _find_color_component_mask(img, label, hint_uv_norm=hint_uv_norm)
                    if cm is not None:
                        pre_mask = cm
                        det_method = "hsv_color"

        if bbox_norm is None and point_norm is None and pre_mask is None:
            if hint_uv_norm is not None:
                point_norm = [float(hint_uv_norm[0]), float(hint_uv_norm[1])]
                det_method = "reprojected_hint"
            else:
                return None

        mask, mask_m = self._extract_mask(
            img,
            bbox_norm=bbox_norm,
            point_norm=point_norm,
            label=label,
            pre_mask=pre_mask,
        )
        if int(np.count_nonzero(mask)) < 16:
            return None
        return _mask_to_observation(mask, method=f"{det_method}+{mask_m}")

    def _save_preview_if_possible(
        self,
        io: Any,
        vis_bgr: np.ndarray,
    ) -> str | None:
        try:
            cfg = getattr(io.ctx.world, "_config", None)
            data_dir = Path(getattr(getattr(cfg, "system", None), "data_dir", "") or "")
            if not str(data_dir):
                return None
            cap_dir = data_dir / "captures"
            cap_dir.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            out_path = cap_dir / f"calibrated_rgb_grasp_{ts}.jpg"
            cv2.imwrite(str(out_path), vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            return str(out_path)
        except Exception:
            return None

    def _run_single_stereo_attempt(
        self,
        *,
        pose2: Pose3D,
        req: GraspRequest,
        io: Any,
        wrist_src: Any,
        wrist_cal: CalibrationTransform,
        k_w: np.ndarray,
        d_w: np.ndarray,
        pkt1: Any,
        obs1: MaskObservation,
        t_bc1: np.ndarray,
        o1: np.ndarray,
        d1: np.ndarray,
        z_max_m: float,
        cancel_event: threading.Event,
    ) -> tuple[
        bool,
        str,
        str,
        float | None,
        Any | None,
        EpipolarMatchResult | None,
        np.ndarray | None,
        str,
        dict[str, Any],
    ]:
        """Move to a single Pose 2 candidate and run masked epipolar stereo + View-2 mask fusion."""
        ok2, code2, msg2, f_ts2 = io.move_to_pose(
            pose2,
            speed_scale=min(float(req.speed_scale), 0.45),
            requires_calibration_check=True,
        )
        if not ok2:
            return False, code2, msg2, f_ts2, None, None, None, "", {}

        if cancel_event.wait(0.14):
            return False, "CANCELLED", "抓取已取消。", f_ts2, None, None, None, "", {}

        settled2 = time.monotonic()
        arm2 = io.read_arm_state()
        pkt2 = self._read_fresh_rgb(wrist_src, after_monotonic=settled2, timeout_s=0.6, cancel_event=cancel_event)
        if pkt2 is None:
            return True, "OK", "", f_ts2, None, None, None, "", {}

        t_bc2 = wrist_cal.camera_to_base_matrix(ee_pose=arm2.ee_pose)
        epi = match_epipolar_template_stereo(
            pkt1.rgb_bgr,
            obs1.mask,
            obs1.centroid_uv_px,
            obs1.bbox_px,
            t_bc1,
            pkt2.rgb_bgr,
            t_bc2,
            intrinsics_k=k_w,
            dist_coeffs=d_w,
            z_min_m=-0.005,
            z_max_m=z_max_m,
        )
        meta: dict[str, Any] = {}
        if epi is not None:
            meta["epipolar_ncc_score"] = epi.score
            meta["epipolar_skew_mm"] = round(epi.skew_m * 1000.0, 2)
            meta["epipolar_cross_angle_deg"] = epi.cross_angle_deg
            meta["epipolar_z_m"] = round(float(epi.point_3d_m[2]), 4)

        p_3d: np.ndarray | None = None
        loc_method = ""
        if epi is not None and epi.ok and -0.01 <= float(epi.point_3d_m[2]) <= z_max_m + 0.02:
            p_3d = epi.point_3d_m.copy()
            loc_method = "wrist_stereo_ncc"

            # Cross-check with segmented View-2 mask OBB/core center seeded at NCC peak
            h2, w2 = pkt2.rgb_bgr.shape[:2]
            pt2_norm = [
                max(0.0, min(1.0, epi.uv2_peak_px[0] / float(w2))),
                max(0.0, min(1.0, epi.uv2_peak_px[1] / float(h2))),
            ]
            try:
                mask2, m2_kind = self._extract_mask(
                    pkt2.rgb_bgr,
                    bbox_norm=None,
                    point_norm=pt2_norm,
                    label=req.target.label or "",
                )
                area2 = int(np.count_nonzero(mask2))
                area_ratio = area2 / float(max(1, obs1.area_px))
                if m2_kind in ("fastsam_mask", "hsv_color_mask") and 0.45 <= area_ratio <= 2.2:
                    obs2 = _mask_to_observation(mask2, method=m2_kind)
                    px_dist = math.hypot(
                        obs2.centroid_uv_px[0] - epi.uv2_peak_px[0],
                        obs2.centroid_uv_px[1] - epi.uv2_peak_px[1],
                    )
                    bw1 = max(16, obs1.bbox_px[2] - obs1.bbox_px[0])
                    bh1 = max(16, obs1.bbox_px[3] - obs1.bbox_px[1])
                    if px_dist <= max(20.0, 0.45 * max(bw1, bh1)):
                        o2_m, d2_m = pixel_to_base_ray(
                            obs2.centroid_uv_px[0],
                            obs2.centroid_uv_px[1],
                            intrinsics_k=k_w,
                            dist_coeffs=d_w,
                            t_base_cam=t_bc2,
                        )
                        tri_m = triangulate_two_rays(o1, d1, o2_m, d2_m, min_cross_angle_deg=5.0)
                        if tri_m is not None:
                            p_m, skew_m, _ = tri_m
                            if (
                                skew_m <= 0.018
                                and -0.01 <= float(p_m[2]) <= z_max_m + 0.02
                                and float(np.linalg.norm(p_m - p_3d)) <= 0.022
                            ):
                                p_3d = 0.65 * p_3d + 0.35 * p_m
                                loc_method = "wrist_stereo_ncc_mask"
                                meta["mask2_area_ratio"] = round(area_ratio, 3)
                                meta["mask2_center_kind"] = obs2.center_kind
            except Exception:
                pass

        return True, "OK", "", f_ts2, pkt2, epi, p_3d, loc_method, meta

    def execute(
        self,
        req: GraspRequest,
        io: Any,
        cancel_event: threading.Event,
        *,
        detect_fn: DetectFn | None = None,
    ) -> GraspOutcome:
        steps = 0
        first_motion_at: float | None = None

        if cancel_event.is_set():
            return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已在开始前取消。")

        world = io.ctx.world
        bounds = io.workspace_bounds() if hasattr(io, "workspace_bounds") else None
        cameras = self.cameras

        # 1. Resolve calibrated wrist RGB camera (required for calibrated_rgb grasp)
        wrist_src = (
            cameras.resolve_camera("wrist", purpose="grasp_wrist_rgb")
            if cameras is not None
            else None
        )
        if wrist_src is None:
            return self._fail(
                GraspPhase.FAILED,
                "HARDWARE_UNAVAILABLE",
                "wrist_camera_unavailable",
                "未找到在线的腕部 RGB 摄像头，无法执行标定 RGB 抓取。",
            )
        wrist_cal: CalibrationTransform = world.get_calibration(
            camera_id=wrist_src.camera_id, mount_mode="eye_in_hand"
        )
        if not wrist_cal.valid or (wrist_cal.hand_eye_mode and wrist_cal.hand_eye_mode != "eye_in_hand"):
            return self._fail(
                GraspPhase.FAILED,
                "CALIBRATION_INVALID",
                "wrist_calibration_invalid",
                f"腕部 RGB 摄像头 '{wrist_src.camera_id}' 尚未完成有效 eye_in_hand 手眼标定，无法执行标定 RGB 抓取。",
            )

        # Resolve optional calibrated global RGB camera for zero-blind-move aiming & 3D prior
        global_src = (
            cameras.resolve_camera(
                "global",
                purpose="localize_plane",
                require_depth=False,
                require_calibrated=True,
                world=world,
            )
            if cameras is not None
            else None
        )
        global_cal: CalibrationTransform | None = None
        if global_src is not None and global_src.camera_id != wrist_src.camera_id:
            gcal = world.get_calibration(camera_id=global_src.camera_id, mount_mode="eye_to_hand")
            if gcal.valid and gcal.hand_eye_mode in ("", "eye_to_hand"):
                global_cal = gcal
            else:
                global_src = None
        else:
            global_src = None

        has_explicit_wrist_prompt = any(
            (
                req.target.bbox_norm is not None,
                req.target.point_norm is not None,
                bool(req.target.fg_points_norm),
            )
        )

        # 2. Acquire View 1 (Wrist RGB hover view) — using Global RGB macro-to-micro aiming when needed
        global_ray_center: tuple[np.ndarray, np.ndarray] | None = None
        coarse_xy: tuple[float, float] | None = None
        pkt1: Any | None = None
        arm1: ArmState | None = None
        obs1: MaskObservation | None = None
        k_w: np.ndarray | None = None
        d_w: np.ndarray = np.zeros(5, dtype=np.float64)

        arm_now = io.read_arm_state()
        already_looking_down = (
            not req.move_to_obs_first
            and float(arm_now.ee_pose.pitch) >= 0.85
            and 0.10 <= float(arm_now.ee_pose.z) <= 0.36
        )

        # Case A: Explicit wrist prompt OR arm already pitched down over desk -> try current wrist view first
        if has_explicit_wrist_prompt or already_looking_down:
            pkt_try = self._read_fresh_rgb(wrist_src, timeout_s=0.5, cancel_event=cancel_event)
            if pkt_try is not None:
                k_w, d_w = self._resolve_intrinsics(wrist_src, wrist_cal, pkt_try)
                if k_w is None:
                    return self._fail(
                        GraspPhase.FAILED,
                        "CALIBRATION_INVALID",
                        "wrist_intrinsics_missing",
                        f"腕部摄像头 '{wrist_src.camera_id}' 缺少有效内参矩阵 K。",
                    )
                obs_try = self._detect_and_segment(
                    pkt_try,
                    req.target,
                    use_explicit_prompt=has_explicit_wrist_prompt,
                    detect_fn=detect_fn,
                )
                if obs_try is not None:
                    h_w, w_w = pkt_try.rgb_bgr.shape[:2]
                    t_bc_try = wrist_cal.camera_to_base_matrix(ee_pose=arm_now.ee_pose)
                    o_try, dir_try = pixel_to_base_ray(
                        obs_try.centroid_uv_px[0],
                        obs_try.centroid_uv_px[1],
                        intrinsics_k=k_w,
                        dist_coeffs=d_w,
                        t_base_cam=t_bc_try,
                    )
                    hit_try = intersect_ray_with_plane(o_try, dir_try, 0.015)
                    if hit_try is not None:
                        coarse_xy = (float(hit_try[0]), float(hit_try[1]))
                    u_n = obs_try.centroid_uv_px[0] / float(w_w)
                    v_n = obs_try.centroid_uv_px[1] / float(h_w)
                    well_framed = (
                        0.16 <= u_n <= 0.84
                        and 0.16 <= v_n <= 0.72
                        and 0.11 <= float(arm_now.ee_pose.z) <= 0.28
                    )
                    # Only re-center before View 1 when we have a label to re-detect reliably
                    can_redetect = bool((req.target.label or req.target.object_id or "").strip())
                    if well_framed or req.dry_run or coarse_xy is None or (has_explicit_wrist_prompt and not can_redetect):
                        pkt1, arm1, obs1 = pkt_try, arm_now, obs_try
                    else:
                        hover1 = compute_optimal_wrist_hover_pose(
                            coarse_xy,
                            z_est_m=0.015,
                            hover_z_m=0.20,
                            wrist_calib=wrist_cal,
                            intrinsics_k=k_w,
                            width=w_w,
                            height=h_w,
                            bounds=bounds,
                        )
                        ok, code, msg, f_ts = io.move_to_pose(
                            hover1,
                            speed_scale=req.speed_scale,
                            requires_calibration_check=True,
                        )
                        first_motion_at = first_motion_at or f_ts
                        steps += 1
                        if ok:
                            if cancel_event.wait(0.14):
                                return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已取消。", steps=steps, first_motion_at=first_motion_at)
                            settled_at = time.monotonic()
                            arm_h = io.read_arm_state()
                            pkt_h = self._read_fresh_rgb(wrist_src, after_monotonic=settled_at, timeout_s=0.6, cancel_event=cancel_event)
                            if pkt_h is not None:
                                proj_h = project_base_point_to_camera_uv(
                                    [coarse_xy[0], coarse_xy[1], 0.015],
                                    arm_state=arm_h,
                                    calibration=wrist_cal,
                                    intrinsics_k=k_w,
                                    width=pkt_h.rgb_bgr.shape[1],
                                    height=pkt_h.rgb_bgr.shape[0],
                                    dist_coeffs=d_w,
                                    margin_norm=0.04,
                                )
                                obs_h = self._detect_and_segment(
                                    pkt_h,
                                    req.target,
                                    use_explicit_prompt=False,
                                    detect_fn=detect_fn,
                                    hint_uv_norm=proj_h,
                                )
                                if obs_h is not None:
                                    pkt1, arm1, obs1 = pkt_h, arm_h, obs_h
                        if obs1 is None:
                            pkt1, arm1, obs1 = pkt_try, arm_now, obs_try

        # Case B: Target not yet seen in wrist -> use calibrated Global RGB to aim directly, else look_desk
        if obs1 is None:
            if global_src is not None and global_cal is not None:
                pkt_g = self._read_fresh_rgb(global_src, timeout_s=0.5, cancel_event=cancel_event)
                if pkt_g is not None:
                    k_g, d_g = self._resolve_intrinsics(global_src, global_cal, pkt_g)
                    if k_g is not None:
                        obs_g = self._detect_and_segment(
                            pkt_g,
                            req.target,
                            use_explicit_prompt=False,
                            detect_fn=detect_fn,
                        )
                        if obs_g is not None:
                            t_bc_g = global_cal.camera_to_base_matrix(ee_pose=arm_now.ee_pose)
                            o_g_c, d_g_c = pixel_to_base_ray(
                                obs_g.centroid_uv_px[0],
                                obs_g.centroid_uv_px[1],
                                intrinsics_k=k_g,
                                dist_coeffs=d_g,
                                t_base_cam=t_bc_g,
                            )
                            global_ray_center = (o_g_c, d_g_c)
                            o_g_b, d_g_b = pixel_to_base_ray(
                                obs_g.bottom_uv_px[0],
                                obs_g.bottom_uv_px[1],
                                intrinsics_k=k_g,
                                dist_coeffs=d_g,
                                t_base_cam=t_bc_g,
                            )
                            hit_g = intersect_ray_with_plane(o_g_b, d_g_b, 0.010)
                            if hit_g is None:
                                hit_g = intersect_ray_with_plane(o_g_c, d_g_c, 0.015)
                            if hit_g is not None:
                                coarse_xy = (float(hit_g[0]), float(hit_g[1]))

            if req.dry_run:
                if coarse_xy is not None:
                    dry_pose = _clamp_pose_to_workspace(
                        Pose3D(
                            x=round(coarse_xy[0], 5),
                            y=round(coarse_xy[1], 5),
                            z=round(max(self._floor_z_m, 0.018), 5),
                            roll=0.0,
                            pitch=round(math.pi / 2.0, 6),
                            yaw=0.0,
                            frame_id="base_link",
                            unit="m",
                            source="calibrated_rgb_global_dry_run",
                            calibration_version=global_cal.version if global_cal else wrist_cal.version,
                        ),
                        bounds,
                        floor_z_m=self._floor_z_m,
                    )
                    return GraspOutcome(
                        ok=True,
                        phase=GraspPhase.SUCCEEDED,
                        error_code="OK",
                        termination_reason="dry_run_completed",
                        message=(
                            f"标定 RGB 抓取试运行完成（全局 RGB 粗定位 base_link="
                            f"({dry_pose.x:.3f}, {dry_pose.y:.3f}, {dry_pose.z:.3f})m，未下发物理运动）。"
                        ),
                        backend_used=self.name,
                        steps_executed=0,
                        reported_held=False,
                        metadata={
                            "dry_run": True,
                            "localization_method": "global_rgb_plane_dry_run",
                            "grasp_pose_base": dry_pose.model_dump(),
                        },
                    )
                return self._fail(
                    GraspPhase.FAILED,
                    "OBJECT_NOT_FOUND",
                    "object_not_found",
                    f"未能在腕部或全局标定 RGB 画面中定位目标「{req.target.label or '目标'}」。",
                )

            pkt_probe = self._read_fresh_rgb(wrist_src, timeout_s=0.4, cancel_event=cancel_event)
            if pkt_probe is None:
                return self._fail(
                    GraspPhase.FAILED,
                    "HARDWARE_ERROR",
                    "wrist_frame_unavailable",
                    "无法读取腕部 RGB 实时画面。",
                )
            k_w, d_w = self._resolve_intrinsics(wrist_src, wrist_cal, pkt_probe)
            if k_w is None:
                return self._fail(
                    GraspPhase.FAILED,
                    "CALIBRATION_INVALID",
                    "wrist_intrinsics_missing",
                    f"腕部摄像头 '{wrist_src.camera_id}' 缺少有效内参矩阵 K。",
                )
            w_h, w_w = pkt_probe.rgb_bgr.shape[:2]

            if coarse_xy is not None:
                hover1 = compute_optimal_wrist_hover_pose(
                    coarse_xy,
                    z_est_m=0.015,
                    hover_z_m=0.20,
                    wrist_calib=wrist_cal,
                    intrinsics_k=k_w,
                    width=w_w,
                    height=w_h,
                    bounds=bounds,
                )
                ok, code, msg, f_ts = io.move_to_pose(
                    hover1,
                    speed_scale=req.speed_scale,
                    requires_calibration_check=True,
                )
                first_motion_at = first_motion_at or f_ts
                steps += 1
                if not ok:
                    phase = GraspPhase.CANCELLED if code == "CANCELLED" else (
                        GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED
                    )
                    return self._fail(phase, code, "hover_move_failed", f"移动至目标上方悬停位失败：{msg}", steps=steps, first_motion_at=first_motion_at)
            else:
                ok, code, msg, f_ts = io.move_to_preset("look_desk", speed_scale=req.speed_scale)
                first_motion_at = first_motion_at or f_ts
                steps += 1
                if not ok:
                    phase = GraspPhase.CANCELLED if code == "CANCELLED" else (
                        GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED
                    )
                    return self._fail(phase, code, "look_desk_failed", f"移动至俯视桌面位失败：{msg}", steps=steps, first_motion_at=first_motion_at)

            if cancel_event.wait(0.15):
                return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已取消。", steps=steps, first_motion_at=first_motion_at)

            settled_at = time.monotonic()
            arm1 = io.read_arm_state()
            pkt1 = self._read_fresh_rgb(wrist_src, after_monotonic=settled_at, timeout_s=0.6, cancel_event=cancel_event)
            if pkt1 is None:
                return self._fail(GraspPhase.FAILED, "HARDWARE_ERROR", "wrist_frame_unavailable", "悬停位无法获取新鲜腕部画面。", steps=steps, first_motion_at=first_motion_at)

            hint_uv: tuple[float, float] | None = None
            if coarse_xy is not None:
                hint_uv = project_base_point_to_camera_uv(
                    [coarse_xy[0], coarse_xy[1], 0.015],
                    arm_state=arm1,
                    calibration=wrist_cal,
                    intrinsics_k=k_w,
                    width=pkt1.rgb_bgr.shape[1],
                    height=pkt1.rgb_bgr.shape[0],
                    dist_coeffs=d_w,
                    margin_norm=0.03,
                )
            obs1 = self._detect_and_segment(
                pkt1,
                req.target,
                use_explicit_prompt=False,
                detect_fn=detect_fn,
                hint_uv_norm=hint_uv,
            )
            if obs1 is None:
                return self._fail(
                    GraspPhase.FAILED,
                    "OBJECT_NOT_FOUND",
                    "object_not_found",
                    f"腕部悬停画面中未能定位目标「{req.target.label or '目标'}」。",
                    steps=steps,
                    first_motion_at=first_motion_at,
                )

        assert pkt1 is not None and arm1 is not None and obs1 is not None and k_w is not None
        t_bc1 = wrist_cal.camera_to_base_matrix(ee_pose=arm1.ee_pose)
        o1, d1 = pixel_to_base_ray(
            obs1.centroid_uv_px[0],
            obs1.centroid_uv_px[1],
            intrinsics_k=k_w,
            dist_coeffs=d_w,
            t_base_cam=t_bc1,
        )
        hit1_est = intersect_ray_with_plane(o1, d1, 0.015)
        if hit1_est is None:
            return self._fail(
                GraspPhase.FAILED,
                "OBJECT_NOT_FOUND",
                "degenerate_wrist_ray",
                "腕部相机当前视角射线与桌面夹角过小，无法定位目标。",
                steps=steps,
                first_motion_at=first_motion_at,
            )

        # Early Global + Wrist coarse 3D height prior (when global ray was captured cleanly)
        stereo_meta: dict[str, Any] = {"view1_center_kind": obs1.center_kind}
        z_gw_prior: float | None = None
        gw_tri_result: tuple[np.ndarray, float, float] | None = None
        if global_ray_center is not None:
            tri_gw = triangulate_two_rays(
                global_ray_center[0], global_ray_center[1], o1, d1, min_cross_angle_deg=10.0
            )
            if tri_gw is not None:
                p_gw, skew_gw, ang_gw = tri_gw
                if skew_gw <= 0.035 and -0.01 <= float(p_gw[2]) <= 0.24:
                    gw_tri_result = tri_gw
                    z_gw_prior = max(0.0, float(p_gw[2]))
                    stereo_meta["global_wrist_prior_z_m"] = round(z_gw_prior, 4)
                    stereo_meta["global_wrist_skew_mm"] = round(skew_gw * 1000.0, 2)
                    stereo_meta["global_wrist_cross_angle_deg"] = round(ang_gw, 2)

        # Camera sits ~10.5cm above fingertips (`o1[2]`), so safe searchable height can reach `arm1.z - 0.015`
        z_max_search_m = min(0.22, max(0.14, float(arm1.ee_pose.z) - 0.015))
        if z_gw_prior is not None:
            z_max_search_m = min(0.24, max(z_max_search_m, z_gw_prior + 0.06))

        # 3. Active Two-View Wrist Lateral Stereo (smart inward direction + opposite-direction retry)
        p_3d: np.ndarray | None = None
        loc_method = ""
        epipolar_res: EpipolarMatchResult | None = None
        pkt2: Any | None = None

        if not req.dry_run:
            h_img, w_img = pkt1.rgb_bgr.shape[:2]
            ranked_cands = rank_stereo_pose2_candidates(
                arm1.ee_pose,
                o1=o1,
                d1=d1,
                obs1=obs1,
                wrist_calib=wrist_cal,
                intrinsics_k=k_w,
                dist_coeffs=d_w,
                width=w_img,
                height=h_img,
                z_max_m=z_max_search_m,
                z_prior_m=z_gw_prior,
                bounds=bounds,
                reachability_fn=io.check_pose_reachable,
            )

            # Pick best primary candidate + best opposite-direction backup candidate
            attempt_poses: list[tuple[Pose3D, float, int]] = []
            if ranked_cands:
                attempt_poses.append(ranked_cands[0])
                primary_dir = ranked_cands[0][2]
                opp = next((item for item in ranked_cands[1:] if item[2] != primary_dir), None)
                if opp is not None:
                    attempt_poses.append(opp)

            for attempt_idx, (pose2_cand, margin_est, _dir_sign) in enumerate(attempt_poses):
                if cancel_event.is_set():
                    return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已取消。", steps=steps, first_motion_at=first_motion_at)
                ok_mv, code_mv, msg_mv, f_ts_mv, p2_pkt, epi_cand, p3d_cand, meth_cand, meta_cand = (
                    self._run_single_stereo_attempt(
                        pose2=pose2_cand,
                        req=req,
                        io=io,
                        wrist_src=wrist_src,
                        wrist_cal=wrist_cal,
                        k_w=k_w,
                        d_w=d_w,
                        pkt1=pkt1,
                        obs1=obs1,
                        t_bc1=t_bc1,
                        o1=o1,
                        d1=d1,
                        z_max_m=z_max_search_m,
                        cancel_event=cancel_event,
                    )
                )
                first_motion_at = first_motion_at or f_ts_mv
                steps += 1
                if not ok_mv:
                    if code_mv in ("CANCELLED", "SAFETY_BLOCKED"):
                        phase = GraspPhase.CANCELLED if code_mv == "CANCELLED" else GraspPhase.SAFETY_BLOCKED
                        return self._fail(phase, code_mv, "stereo_shift_blocked", f"双视角测距平移失败：{msg_mv}", steps=steps, first_motion_at=first_motion_at)
                    logger.warning("Stereo shift attempt %d failed (%s); trying next candidate.", attempt_idx + 1, msg_mv)
                    continue

                pkt2 = p2_pkt
                epipolar_res = epi_cand
                stereo_meta.update(meta_cand)
                stereo_meta["stereo_attempt"] = attempt_idx + 1
                stereo_meta["stereo_pose2_edge_margin"] = round(margin_est, 3)

                if p3d_cand is not None:
                    p_3d = p3d_cand
                    loc_method = meth_cand
                    break
                logger.info(
                    "Stereo attempt %d uncertain (score=%s), retrying opposite lateral direction if available.",
                    attempt_idx + 1,
                    epi_cand.score if epi_cand is not None else None,
                )

        # Fallback 1: Global + Wrist two-camera triangulation (valid 3D height when cross-angle >= 12 deg)
        if p_3d is None and gw_tri_result is not None:
            p_gw, skew_gw, ang_gw = gw_tri_result
            if ang_gw >= 12.0 and skew_gw <= 0.025 and -0.01 <= float(p_gw[2]) <= 0.22:
                p_3d = p_gw
                loc_method = "global_wrist_triangulation"

        # Fail-closed safety guard: NEVER blindly descend to assumed desk z=1.5cm when 3D height failed!
        if p_3d is None:
            if req.dry_run:
                p_3d = hit1_est
                loc_method = "wrist_calibrated_plane_dry_run"
            else:
                preview_fail: str | None = None
                try:
                    vis_fail = _draw_stereo_debug_preview(
                        pkt1.rgb_bgr,
                        obs1,
                        pkt2.rgb_bgr if pkt2 is not None else None,
                        epipolar_res,
                        label=req.target.label or "",
                        grasp_pose=None,
                        z_surface_m=None,
                        width_m=0.0,
                        method="stereo_uncertain",
                    )
                    preview_fail = self._save_preview_if_possible(io, vis_fail)
                except Exception:
                    preview_fail = None
                score_desc = (
                    f"NCC={epipolar_res.score:.3f}, skew={epipolar_res.skew_m*1000:.1f}mm"
                    if epipolar_res is not None
                    else "未获得有效极线匹配"
                )
                return self._fail(
                    GraspPhase.FAILED,
                    "OBJECT_NOT_FOUND",
                    "stereo_depth_uncertain",
                    (
                        f"双视角 3D 测高置信度不足（{score_desc}），为防止误判物体高度碰撞垫高台面或桌面，"
                        "已安全中止且未执行下探抓取。请调整观测高度或重新确认目标后重试。"
                    ),
                    steps=steps,
                    first_motion_at=first_motion_at,
                    trace_dir=preview_fail,
                    metadata={**stereo_meta, "preview_path": preview_fail},
                )

        # 4. Estimate oriented grasp footprint (jaw yaw & width) from View 1 mask at z_surface
        z_surface_m = max(0.008, min(0.24, float(p_3d[2])))
        width_along_jaw_m = 0.035
        length_m = 0.035
        yaw_rad = 0.0
        try:
            _fp_xy, width_along_jaw_m, length_m, yaw_rad = estimate_grasp_footprint_from_mask(
                obs1.mask,
                t_base_cam=t_bc1,
                intrinsics_k=k_w,
                dist_coeffs=d_w,
                plane_z_m=z_surface_m,
            )
        except Exception as exc:
            logger.debug("Footprint minAreaRect fallback to default yaw: %s", exc)

        max_jaw_m = self._max_jaw_opening_mm / 1000.0
        if width_along_jaw_m > max_jaw_m + 0.008:
            return self._fail(
                GraspPhase.FAILED,
                "PRECONDITION_FAILED",
                "object_too_wide",
                f"目标估计宽度 {width_along_jaw_m * 1000:.1f} mm 超出夹爪最大张开行程 {self._max_jaw_opening_mm:.0f} mm。",
                steps=steps,
                first_motion_at=first_motion_at,
            )

        cur_ee = io.read_arm_state().ee_pose
        cur_heading_yaw = _ee_top_down_heading_yaw(cur_ee)
        opt_yaw = _nearest_equivalent_yaw(yaw_rad, cur_heading_yaw, symmetry_step_rad=math.pi)

        # Stereo `z_surface_m` already lies on the visible mid-upper surface (~0.55..0.90 of object height
        # above its support). Bounding the descent offset by `min(8mm, 0.25*min(z_surface, width))`
        # works cleanly for both tabletop items AND thin/small objects stacked on elevated boxes/books.
        grasp_depth_from_top = min(0.008, 0.25 * min(z_surface_m, max(0.012, width_along_jaw_m)))
        z_grasp = max(self._floor_z_m, z_surface_m - grasp_depth_from_top)

        grasp_pose = _clamp_pose_to_workspace(
            Pose3D(
                x=round(float(p_3d[0]), 5),
                y=round(float(p_3d[1]), 5),
                z=round(z_grasp, 5),
                roll=0.0,
                pitch=round(math.pi / 2.0, 6),
                yaw=round(opt_yaw, 6),
                frame_id="base_link",
                unit="m",
                source="calibrated_rgb_grasp",
                calibration_version=wrist_cal.version,
            ),
            bounds,
            floor_z_m=self._floor_z_m,
        )
        approach_pose = _clamp_pose_to_workspace(
            grasp_pose.model_copy(update={"z": grasp_pose.z + self._approach_offset_z_m}),
            bounds,
            floor_z_m=self._floor_z_m,
        )
        lift_pose = _clamp_pose_to_workspace(
            grasp_pose.model_copy(update={"z": grasp_pose.z + float(req.lift_height_m)}),
            bounds,
            floor_z_m=self._floor_z_m,
        )

        # Save annotated diagnostic preview image
        preview_path: str | None = None
        try:
            vis = _draw_stereo_debug_preview(
                pkt1.rgb_bgr,
                obs1,
                pkt2.rgb_bgr if pkt2 is not None else None,
                epipolar_res,
                label=req.target.label or "",
                grasp_pose=grasp_pose,
                z_surface_m=z_surface_m,
                width_m=width_along_jaw_m,
                method=loc_method,
            )
            preview_path = self._save_preview_if_possible(io, vis)
        except Exception:
            preview_path = None

        plan_meta: dict[str, Any] = {
            "localization_method": loc_method,
            "view1_mask_method": obs1.method,
            "view1_center_kind": obs1.center_kind,
            "grasp_pose_base": grasp_pose.model_dump(),
            "approach_pose_base": approach_pose.model_dump(),
            "lift_pose_base": lift_pose.model_dump(),
            "estimated_surface_z_m": round(z_surface_m, 4),
            "width_along_jaw_m": round(width_along_jaw_m, 4),
            "length_m": round(length_m, 4),
            "wrist_camera_id": wrist_src.camera_id,
            "wrist_calibration_version": wrist_cal.version,
            "global_camera_id": global_src.camera_id if global_src is not None else None,
            "preview_path": preview_path,
            **stereo_meta,
        }

        # Dry run stops before any physical grasp motion
        if req.dry_run:
            plan_meta["dry_run"] = True
            return GraspOutcome(
                ok=True,
                phase=GraspPhase.SUCCEEDED,
                error_code="OK",
                termination_reason="dry_run_completed",
                message=(
                    f"标定 RGB 抓取试运行完成（{loc_method}，规划抓取位 "
                    f"({grasp_pose.x:.3f}, {grasp_pose.y:.3f}, {grasp_pose.z:.3f})m，"
                    f"估高 {z_surface_m*100:.1f}cm，宽 {width_along_jaw_m*1000:.0f}mm，未下发物理运动）。"
                ),
                backend_used=self.name,
                steps_executed=0,
                reported_held=False,
                trace_dir=preview_path,
                metadata=plan_meta,
            )

        if cancel_event.is_set():
            return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已取消。", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        # 5. Guarded Pick Execution: pre-open -> approach -> slow vertical descent -> close -> lift
        pre_open = min(1.0, max(0.55, (width_along_jaw_m + 0.028) / max(0.03, max_jaw_m)))
        ok, code, msg, f_ts = io.set_gripper(pre_open)
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            return self._fail(
                GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED,
                code,
                "pre_open_failed",
                f"抓取前预张开夹爪失败：{msg}",
                steps=steps,
                first_motion_at=first_motion_at,
                metadata=plan_meta,
            )

        if cancel_event.is_set():
            return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已取消。", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        ok, code, msg, f_ts = io.move_to_pose(
            approach_pose,
            speed_scale=req.speed_scale,
            requires_calibration_check=True,
        )
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            phase = GraspPhase.CANCELLED if code == "CANCELLED" else (
                GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED
            )
            return self._fail(phase, code, "approach_failed", f"移动至预抓取上方失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        if cancel_event.is_set():
            return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已取消。", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        descend_speed = min(float(req.speed_scale), 0.35)
        ok, code, msg, f_ts = io.move_to_pose(
            grasp_pose,
            speed_scale=descend_speed,
            requires_calibration_check=True,
        )
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            phase = GraspPhase.CANCELLED if code == "CANCELLED" else (
                GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED
            )
            return self._fail(phase, code, "descent_failed", f"下探至抓取位失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        ok, code, msg, f_ts = io.set_gripper(
            0.0,
            max_torque_nm=req.max_torque_nm,
            target_object_id=req.target.object_id,
        )
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            return self._fail(
                GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED,
                code,
                "gripper_close_failed",
                f"闭合夹爪失败：{msg}",
                steps=steps,
                first_motion_at=first_motion_at,
                metadata=plan_meta,
            )

        if cancel_event.wait(0.08):
            return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已取消。", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        z_before_lift = io.read_arm_state().ee_pose.z
        ok, code, msg, f_ts = io.move_to_pose(
            lift_pose,
            speed_scale=req.speed_scale,
            requires_calibration_check=True,
        )
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            phase = GraspPhase.CANCELLED if code == "CANCELLED" else (
                GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED
            )
            return self._fail(phase, code, "lift_failed", f"抬升目标失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        z_after_lift = io.read_arm_state().ee_pose.z
        lift_delta_m = round(float(z_after_lift - z_before_lift), 4)

        if req.post_action == "home":
            io.move_to_preset("home", speed_scale=req.speed_scale)
            steps += 1
        elif req.post_action == "obs":
            io.move_to_preset("look_desk", speed_scale=req.speed_scale)
            steps += 1

        time.sleep(0.03)
        tel = io.read_telemetry()
        held = bool(tel.is_holding_detected)
        jaw_mm = round(float(tel.opening_m) * 1000.0, 2)
        tau7 = round(float(tel.torques_nm[6]), 3) if tel.torques_nm.size >= 7 else None

        if not held:
            return GraspOutcome(
                ok=False,
                phase=GraspPhase.FAILED,
                error_code="GRASP_EMPTY",
                termination_reason="empty_grasp",
                message=(
                    f"标定 RGB 抓取（{loc_method}，落点 ({grasp_pose.x:.3f}, {grasp_pose.y:.3f}, {grasp_pose.z:.3f})m，"
                    f"估高 {z_surface_m*100:.1f}cm）抬升后夹爪传感器未检测到夹持物体（空抓），已中止且禁止自动重试。"
                ),
                backend_used=self.name,
                steps_executed=steps,
                reported_held=False,
                final_jaw_mm=jaw_mm,
                final_tau7_nm=tau7,
                lift_delta_m=lift_delta_m,
                first_motion_at=first_motion_at,
                trace_dir=preview_path,
                metadata=plan_meta,
            )

        return GraspOutcome(
            ok=True,
            phase=GraspPhase.SUCCEEDED,
            error_code="OK",
            termination_reason="lifted_and_held",
            message=(
                f"已通过标定 RGB 双视角几何抓取「{req.target.label or '目标物体'}」（{loc_method}，"
                f"抓取位 ({grasp_pose.x:.3f}, {grasp_pose.y:.3f}, {grasp_pose.z:.3f})m，"
                f"估高 {z_surface_m*100:.1f}cm，宽 {width_along_jaw_m*1000:.0f}mm）"
                f"并抬升 {lift_delta_m * 100:.1f} cm（夹爪开度 {jaw_mm:.1f} mm）。"
            ),
            backend_used=self.name,
            steps_executed=steps,
            reported_held=True,
            final_jaw_mm=jaw_mm,
            final_tau7_nm=tau7,
            lift_delta_m=lift_delta_m,
            first_motion_at=first_motion_at,
            trace_dir=preview_path,
            metadata=plan_meta,
        )

    def close(self) -> None:
        return

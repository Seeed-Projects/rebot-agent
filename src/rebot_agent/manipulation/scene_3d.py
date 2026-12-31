"""Lightweight zero-GPU 3D scene reconstruction, ordered depth normals, multi-view point-cloud
fusion, canonical object frame (`T_base_obj`), and tilted surface/cavity fitting in `base_link`.

Pure NumPy + OpenCV implementation (< 20 ms on CPU, zero Open3D/PyTorch dependency) shared
across all calibrated RGB-D camera topologies (T1/T2/T5/T6/T7).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from rebot_agent.hardware.cameras.base import RgbdFramePacket
from rebot_agent.manipulation.models import SurfaceFrame3D
from rebot_agent.world.models import ArmState, CalibrationTransform, _rpy_to_rotmat


@dataclass
class Scene3DModel:
    """Metric 3D target & surrounding environment geometry in `base_link` (meters)."""

    pts_obj: np.ndarray  # (N, 3) target foreground surface points
    normals_obj: np.ndarray  # (N, 3) outward unit surface normals oriented toward camera
    pts_env: np.ndarray  # (M, 3) surrounding elevated obstacle points (excluding target & desk floor)
    t_base_obj: np.ndarray  # (4, 4) canonical object SE(3) frame (origin at resting bottom-center, +Z_obj upward)
    centroid_base_m: np.ndarray  # (3,) 3D object center
    dimensions_m: list[float]  # [length_x, width_y, height_z] along object canonical axes
    symmetry: Literal["none", "axial_continuous", "axial_180", "axial_90"]
    surface_frame: SurfaceFrame3D
    bottom_z_m: float
    top_z_m: float
    num_views: int = 1
    desk_z_bias_m: float = 0.0


def estimate_tabletop_desk_z_bias(
    bg_z_base: np.ndarray,
    *,
    support_z_m: float | None,
    is_cavity: bool = False,
    min_bias_m: float = 0.002,
    max_bias_m: float = 0.016,
) -> float:
    """Detect minor uniform positive tabletop depth bias (e.g. D405 reading +5..15 mm on dark desks).

    Only activates when BOTH the local support ring around the object (`support_z_m`) AND the
    broader flat tabletop visible in the frame agree within 5 mm in `(min_bias_m, max_bias_m]`.
    Never fires on real elevated trays/coasters resting on a zero-bias desk (where the broader
    tabletop stays near `z = 0.0`), nor on blocks/shelves above `max_bias_m`.
    """
    if is_cavity or support_z_m is None:
        return 0.0
    sup = float(support_z_m)
    if not (float(min_bias_m) < sup <= float(max_bias_m)):
        return 0.0
    zs = np.asarray(bg_z_base, dtype=np.float64).reshape(-1)
    if zs.size == 0:
        return 0.0
    # Isolate candidate tabletop surface pixels (exclude under-desk floor & elevated obstacles)
    desk_zs = zs[(zs >= -0.008) & (zs <= 0.025)]
    if desk_zs.size < 40:
        return 0.0
    p15 = float(np.percentile(desk_zs, 15))
    p50 = float(np.percentile(desk_zs, 50))
    if (p50 - p15) > 0.008:
        return 0.0
    if not (float(min_bias_m) < p15 <= float(max_bias_m)):
        return 0.0
    if abs(sup - p15) > 0.005:
        return 0.0
    return round(min(sup, p15), 5)


def recover_resting_bottom_z(
    *,
    top_z_m: float,
    raw_bottom_z_m: float,
    support_z_m: float | None,
    length_m: float,
    width_m: float,
    is_cavity: bool = False,
    flat_span_thresh_m: float = 0.012,
) -> float:
    """Recover resting `bottom_z` for self-occluded tabletop blocks & cylinders without
    falsely pulling slender bridging objects (e.g. a pen lying across a 4 cm hollow box rim)
    down to the floor underneath.
    """
    top_z = float(top_z_m)
    raw_bot = max(0.0, float(raw_bottom_z_m))
    if is_cavity:
        return raw_bot
    minor_w = max(0.010, min(float(length_m), float(width_m)))
    major_l = max(float(length_m), float(width_m))
    is_slender = (minor_w <= 0.032) and (major_l >= 2.2 * minor_w)
    max_plausible_h = max(0.016, 1.45 * minor_w) if is_slender else 0.085

    if support_z_m is not None and float(support_z_m) < raw_bot - 0.003:
        sup = max(0.0, float(support_z_m))
        span_to_sup = top_z - sup
        if is_slender and span_to_sup > max_plausible_h:
            # Slender pen/rod bridging across a hollow box or elevated rim: keep bottom near its
            # own cylindrical underside rather than plunging fingers through the support below.
            est_bot = max(sup, top_z - min(minor_w, 0.016))
            return min(raw_bot, est_bot) if raw_bot > est_bot else raw_bot
        if (top_z - raw_bot) < float(flat_span_thresh_m) and span_to_sup <= min(0.075, max_plausible_h):
            return sup
        if (raw_bot - sup) <= 0.025 and span_to_sup <= max_plausible_h:
            return sup
    elif raw_bot > 0.008 and (top_z - raw_bot) < float(flat_span_thresh_m):
        if is_slender and top_z > max_plausible_h:
            return max(0.0, top_z - min(minor_w, 0.016))
        return 0.0
    return raw_bot


def compute_top_down_fingertip_grasp_z(
    *,
    top_z_m: float,
    bottom_z_m: float,
    floor_z_m: float = 0.005,
    support_clearance_m: float = 0.003,
    max_finger_bite_m: float = 0.045,
    desk_z_bias_m: float = 0.0,
) -> float:
    """Compute safe B601 top-down `end_link` (distal fingertip) grasp Z in `base_link`.

    In `ReBot_Arm_DM.urdf`, `end_link` (`x = 0`) is already the very distal fingertip while the
    gripping pad extends 6.5 cm upward (`x ∈ [-0.065, 0]`) and the palm begins at 6.8 cm.
    Descending `end_link` close to `bottom_z + 3 mm` (floored at `floor_z_m`, capped at
    `max_finger_bite_m = 4.5 cm` below `top_z`) lets the finger pad wrap solidly around small
    blocks, thin pens, and below the equator of horizontal round tubes while keeping the palm
    safely clear of tall objects.
    """
    bias = max(0.0, float(desk_z_bias_m))
    eff_bottom = max(0.0, float(bottom_z_m) - bias)
    eff_top = max(eff_bottom + 0.010, float(top_z_m) - bias)
    height = max(0.012, eff_top - eff_bottom)
    floor_z = float(floor_z_m)
    z_wrap = max(floor_z, eff_bottom + float(support_clearance_m), eff_top - float(max_finger_bite_m))
    z_upper_cap = max(floor_z, eff_top - min(0.008, 0.50 * height))
    return float(min(z_wrap, z_upper_cap))


def _normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-9 or not np.isfinite(arr).all():
        return np.asarray(fallback, dtype=np.float64).copy()
    return arr / norm


def _orthonormal_frame_from_z(z_axis: np.ndarray, x_hint: np.ndarray | None = None) -> np.ndarray:
    """Build a right-handed 3x3 rotation matrix whose 3rd column is `z_axis`."""
    z_u = _normalize(z_axis, np.array([0.0, 0.0, 1.0]))
    if x_hint is None:
        ref = np.array([1.0, 0.0, 0.0]) if abs(float(z_u[0])) < 0.85 else np.array([0.0, 1.0, 0.0])
    else:
        ref = np.asarray(x_hint, dtype=np.float64).reshape(3)
    x_proj = ref - float(np.dot(ref, z_u)) * z_u
    if float(np.linalg.norm(x_proj)) < 1e-6:
        alt = np.array([1.0, 0.0, 0.0]) if abs(float(z_u[0])) < 0.85 else np.array([0.0, 1.0, 0.0])
        x_proj = alt - float(np.dot(alt, z_u)) * z_u
    x_u = x_proj / float(np.linalg.norm(x_proj))
    y_u = np.cross(z_u, x_u)
    y_u = y_u / max(float(np.linalg.norm(y_u)), 1e-9)
    return np.column_stack([x_u, y_u, z_u])


def voxel_downsample_points(
    pts: np.ndarray,
    normals: np.ndarray | None = None,
    *,
    voxel_size_m: float = 0.004,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Deterministic pure-NumPy voxel grid downsampling averaging points and unit normals."""
    pts_arr = np.asarray(pts, dtype=np.float64)
    if pts_arr.ndim != 2 or pts_arr.shape[0] == 0:
        empty_n = np.zeros((0, 3), dtype=np.float64) if normals is not None else None
        return np.zeros((0, 3), dtype=np.float64), empty_n
    vs = max(0.001, float(voxel_size_m))
    keys = np.floor(pts_arr / vs).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    n_vox = int(counts.shape[0])
    out_pts = np.zeros((n_vox, 3), dtype=np.float64)
    for ax in range(3):
        out_pts[:, ax] = np.bincount(inv, weights=pts_arr[:, ax], minlength=n_vox) / counts
    if normals is None:
        return out_pts, None
    n_arr = np.asarray(normals, dtype=np.float64)
    out_n = np.zeros((n_vox, 3), dtype=np.float64)
    for ax in range(3):
        out_n[:, ax] = np.bincount(inv, weights=n_arr[:, ax], minlength=n_vox)
    norms = np.linalg.norm(out_n, axis=1, keepdims=True)
    valid_n = norms[:, 0] > 1e-8
    out_n[valid_n] /= norms[valid_n]
    out_n[~valid_n] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return out_pts, out_n


def compute_ordered_depth_normals(
    frame: RgbdFramePacket,
    *,
    arm_state: ArmState,
    calibration: CalibrationTransform,
    min_depth_m: float = 0.05,
    max_depth_m: float = 2.00,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute base_link 3D points & camera-facing unit surface normals from an ordered depth map.

    Vectorized finite-difference cross product `(dP/dv) x (dP/du)` runs in < 4 ms on CPU.
    Returns `(pts_base_hw3, normals_base_hw3, valid_hw)` at resolution `(H//stride, W//stride)`.
    """
    depth_raw = np.asarray(frame.depth_m, dtype=np.float32)
    h_full, w_full = depth_raw.shape[:2]
    st = max(1, int(stride))
    depth = depth_raw[::st, ::st]
    h, w = depth.shape[:2]
    valid = np.isfinite(depth) & (depth >= float(min_depth_m)) & (depth <= float(max_depth_m))

    # Mild edge-preserving depth smoothing on valid pixels to stabilize surface normals
    # without blurring across sharp depth discontinuities (prevents mid-air flying halo pixels!).
    d_fill = np.where(valid, depth, 0.0).astype(np.float32)
    w_fill = valid.astype(np.float32)
    if h >= 5 and w >= 5:
        d_blur = cv2.GaussianBlur(d_fill, (3, 3), 0.8)
        w_blur = cv2.GaussianBlur(w_fill, (3, 3), 0.8)
        d_cand = np.where(valid & (w_blur > 0.25), d_blur / np.maximum(w_blur, 1e-6), d_fill)
        d_smooth = np.where(valid & (np.abs(d_cand - depth) <= 0.010), d_cand, d_fill)
    else:
        d_smooth = d_fill

    k_mat = np.asarray(frame.intrinsics_k, dtype=np.float64).reshape(3, 3)
    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
    if fx <= 1.0 or fy <= 1.0:
        raise ValueError("Invalid camera intrinsics K for 3D normal estimation.")

    us = (np.arange(w, dtype=np.float64) * float(st))[None, :]
    vs = (np.arange(h, dtype=np.float64) * float(st))[:, None]
    z_c = d_smooth.astype(np.float64)
    x_c = (us - cx) * z_c / fx
    y_c = (vs - cy) * z_c / fy
    pts_cam = np.stack([x_c, y_c, z_c], axis=-1)  # (h, w, 3)

    # Central finite differences in camera frame (reject step jumps > 2.5 cm across object edges)
    du = np.zeros_like(pts_cam)
    dv = np.zeros_like(pts_cam)
    du[:, 1:-1, :] = pts_cam[:, 2:, :] - pts_cam[:, :-2, :]
    du[:, 0, :] = pts_cam[:, 1, :] - pts_cam[:, 0, :] if w > 1 else 0.0
    du[:, -1, :] = pts_cam[:, -1, :] - pts_cam[:, -2, :] if w > 1 else 0.0

    dv[1:-1, :, :] = pts_cam[2:, :, :] - pts_cam[:-2, :, :]
    dv[0, :, :] = pts_cam[1, :, :] - pts_cam[0, :, :] if h > 1 else 0.0
    dv[-1, :, :] = pts_cam[-1, :, :] - pts_cam[-2, :, :] if h > 1 else 0.0

    # Cross product (dv x du) points toward -Z_cam (facing camera in optical frame: X right, Y down, Z forward)
    n_cam = np.cross(dv, du)
    n_norm = np.linalg.norm(n_cam, axis=-1, keepdims=True)
    good_n = valid & (n_norm[..., 0] > 1e-10)
    # Reject depth-discontinuity halo gradients (> 4cm jump across 2 pixels)
    edge_jump = (np.abs(du[..., 2]) > 0.04) | (np.abs(dv[..., 2]) > 0.04)
    good_n = good_n & (~edge_jump)

    n_unit_cam = np.zeros_like(n_cam)
    n_unit_cam[good_n] = n_cam[good_n] / n_norm[good_n]
    # Ensure normals always face toward the camera optical origin (dot(n_cam, -p_cam) > 0)
    flip_mask = good_n & (np.sum(n_unit_cam * pts_cam, axis=-1) > 0.0)
    n_unit_cam[flip_mask] *= -1.0
    # Fallback for boundary pixels: point back along viewing ray
    fallback_mask = valid & (~good_n)
    if np.any(fallback_mask):
        ray_back = -pts_cam[fallback_mask]
        rn = np.linalg.norm(ray_back, axis=-1, keepdims=True)
        n_unit_cam[fallback_mask] = ray_back / np.maximum(rn, 1e-9)

    t_bc = calibration.camera_to_base_matrix(ee_pose=arm_state.ee_pose)
    r_bc = t_bc[:3, :3]
    p_bc = t_bc[:3, 3]
    pts_base = np.einsum("ij,hwj->hwi", r_bc, pts_cam) + p_bc[None, None, :]
    normals_base = np.einsum("ij,hwj->hwi", r_bc, n_unit_cam)
    nb_norm = np.linalg.norm(normals_base, axis=-1, keepdims=True)
    normals_base = np.where(nb_norm > 1e-9, normals_base / np.maximum(nb_norm, 1e-9), np.array([0.0, 0.0, 1.0]))
    return pts_base, normals_base, valid


def fit_plane_ransac(
    pts: np.ndarray,
    *,
    dist_thresh_m: float = 0.005,
    n_iters: int = 60,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Deterministic RANSAC + SVD least-squares 3D plane fit returning `(center, normal_up, rmse_m)`."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if p.shape[0] < 3:
        center = np.mean(p, axis=0) if p.shape[0] > 0 else np.zeros(3, dtype=np.float64)
        return center, np.array([0.0, 0.0, 1.0], dtype=np.float64), 0.0

    # Subsample for fast RANSAC scoring if dense
    p_sub = p[:: max(1, p.shape[0] // 800)] if p.shape[0] > 800 else p
    n_pts = p_sub.shape[0]
    rng = np.random.default_rng(seed)
    best_inliers = np.ones(n_pts, dtype=bool)
    best_count = 0
    best_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for _ in range(max(10, int(n_iters))):
        idx = rng.choice(n_pts, size=3, replace=False)
        v1 = p_sub[idx[1]] - p_sub[idx[0]]
        v2 = p_sub[idx[2]] - p_sub[idx[0]]
        n = np.cross(v1, v2)
        ln = float(np.linalg.norm(n))
        if ln < 1e-8:
            continue
        n /= ln
        dists = np.abs((p_sub - p_sub[idx[0]]) @ n)
        inl = dists <= float(dist_thresh_m)
        cnt = int(np.count_nonzero(inl))
        if cnt > best_count:
            best_count = cnt
            best_inliers = inl
            best_normal = n
            if cnt >= int(0.92 * n_pts):
                break

    inlier_pts = p_sub[best_inliers] if best_count >= 3 else p_sub
    center = np.mean(inlier_pts, axis=0)
    centered = inlier_pts - center
    try:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        normal = vt[-1]
    except Exception:
        normal = best_normal
    normal = _normalize(normal, np.array([0.0, 0.0, 1.0]))
    if float(normal[2]) < 0.0:
        normal = -normal
    residuals = (inlier_pts - center) @ normal
    rmse = float(math.sqrt(float(np.mean(residuals**2)))) if residuals.size > 0 else 0.0
    return center, normal, rmse


def fit_surface_or_slot_frame(
    pts_target: np.ndarray,
    pts_collar: np.ndarray | None = None,
    *,
    normals_target: np.ndarray | None = None,
    is_cavity: bool = False,
    cavity_bottom_z_m: float | None = None,
) -> SurfaceFrame3D:
    """Estimate local 3D surface plane normal (tilted ramps/boxes) or tilted cavity/slot axis."""
    p_tgt = np.asarray(pts_target, dtype=np.float64).reshape(-1, 3)
    if p_tgt.shape[0] < 3:
        c = np.mean(p_tgt, axis=0) if p_tgt.shape[0] > 0 else np.zeros(3, dtype=np.float64)
        return SurfaceFrame3D(center_base_m=[round(float(v), 5) for v in c])

    n_tgt: np.ndarray | None = None
    if normals_target is not None:
        n_arr = np.asarray(normals_target, dtype=np.float64).reshape(-1, 3)
        if n_arr.shape[0] == p_tgt.shape[0]:
            n_tgt = n_arr

    if is_cavity and pts_collar is not None and len(pts_collar) >= 12:
        # Rim collar plane normal defines the opening's insertion axis (works for tilted holders/slots!)
        c_rim, n_rim, rmse = fit_plane_ransac(pts_collar, dist_thresh_m=0.006, n_iters=60)
        # Center XY on cavity interior projected onto the rim plane
        p_mid = np.median(p_tgt, axis=0)
        t_proj = float(np.dot(c_rim - p_mid, n_rim))
        center = p_mid + t_proj * n_rim
        rot = _orthonormal_frame_from_z(n_rim)
        tilt_deg = math.degrees(math.acos(float(np.clip(n_rim[2], -1.0, 1.0))))
        depth_m = (
            max(0.01, float(center[2]) - float(cavity_bottom_z_m))
            if cavity_bottom_z_m is not None
            else None
        )
        return SurfaceFrame3D(
            center_base_m=[round(float(v), 5) for v in center],
            normal_base=[round(float(v), 5) for v in n_rim],
            tangent_x_base=[round(float(v), 5) for v in rot[:, 0]],
            axis_base=[round(float(-v), 5) for v in n_rim],  # insertion points inward along -n_rim
            tilt_deg=round(tilt_deg, 2),
            plane_rmse_m=round(rmse, 5),
            is_tilted=tilt_deg >= 8.0,
            is_cavity=True,
            cavity_bottom_z_m=round(float(cavity_bottom_z_m), 4) if cavity_bottom_z_m is not None else None,
            cavity_depth_m=round(depth_m, 4) if depth_m is not None else None,
        )

    # Fit dominant top/visible surface plane.
    # Reject vertical side walls (n_z < 0.50, i.e. > 60 deg slope) when ordered depth normals are
    # available so an obliquely viewed cube (horizontal top + vertical side L-corner) is NEVER
    # cross-fitted into a spurious ~45 deg diagonal plane!
    surf_pts = p_tgt
    surf_normals = n_tgt
    if n_tgt is not None:
        up_mask = n_tgt[:, 2] >= 0.50
        if int(np.count_nonzero(up_mask)) >= max(8, int(0.20 * p_tgt.shape[0])):
            surf_pts = p_tgt[up_mask]
            surf_normals = n_tgt[up_mask]

    z_p75 = float(np.percentile(surf_pts[:, 2], 75))
    z_p95 = float(np.percentile(surf_pts[:, 2], 95))
    z_span = max(0.005, z_p95 - float(np.percentile(surf_pts[:, 2], 10)))
    # For flat or moderately tilted surfaces, use full upward patch so slanted ramps aren't truncated
    if z_span > 0.12:
        hi_mask = surf_pts[:, 2] >= (z_p75 - 0.03)
        if int(np.count_nonzero(hi_mask)) >= 6:
            surf_pts = surf_pts[hi_mask]
            if surf_normals is not None:
                surf_normals = surf_normals[hi_mask]

    xy_span = (
        max(float(np.ptp(surf_pts[:, 0])), float(np.ptp(surf_pts[:, 1])))
        if surf_pts.shape[0] >= 3
        else 0.05
    )
    ransac_thresh = 0.0025 if xy_span < 0.065 else 0.005
    center, normal, rmse = fit_plane_ransac(surf_pts, dist_thresh_m=ransac_thresh, n_iters=60)
    tilt_deg = math.degrees(math.acos(float(np.clip(normal[2], -1.0, 1.0))))

    # Cross-face / L-corner guard: verify a tilted plane actually agrees with local depth normals
    # and is not spanning a horizontal top cap plus beveled/vertical side wall on a small block.
    if tilt_deg >= 8.0 and surf_pts.shape[0] >= 8:
        refit_pts: np.ndarray | None = None
        if surf_normals is not None:
            inl_mask = np.abs((surf_pts - center) @ normal) <= max(ransac_thresh, 0.004)
            aligned_ratio = (
                float(np.mean(np.abs(surf_normals[inl_mask] @ normal) >= 0.88))
                if int(np.count_nonzero(inl_mask)) >= 5
                else 1.0
            )
            horiz_mask = surf_normals[:, 2] >= 0.94
            horiz_ratio = float(np.mean(horiz_mask))
            if aligned_ratio < 0.50 or (horiz_ratio >= 0.35 and tilt_deg >= 15.0):
                if int(np.count_nonzero(horiz_mask)) >= 6:
                    refit_pts = surf_pts[horiz_mask]
                else:
                    cap_mask = surf_pts[:, 2] >= (float(np.percentile(surf_pts[:, 2], 95)) - 0.005)
                    if int(np.count_nonzero(cap_mask)) >= 6:
                        refit_pts = surf_pts[cap_mask]
        elif tilt_deg >= 15.0 and surf_pts.shape[0] >= 12:
            # Pure point-cloud fallback when normals are absent: if >= 42% of points form a crisp
            # horizontal top cap (tilt < 8 deg, rmse <= 2.5 mm), prefer the true top face over an L-cut.
            cap_mask = surf_pts[:, 2] >= (float(np.percentile(surf_pts[:, 2], 95)) - 0.004)
            if int(np.count_nonzero(cap_mask)) >= max(8, int(0.42 * surf_pts.shape[0])):
                c_cap, n_cap, rmse_cap = fit_plane_ransac(surf_pts[cap_mask], dist_thresh_m=0.002, n_iters=40)
                tilt_cap = math.degrees(math.acos(float(np.clip(n_cap[2], -1.0, 1.0))))
                if tilt_cap < 8.0 and rmse_cap <= 0.0025:
                    surf_pts = surf_pts[cap_mask]
                    center, normal, rmse, tilt_deg = c_cap, n_cap, rmse_cap, tilt_cap

        if refit_pts is not None and refit_pts.shape[0] >= 5:
            c_ref, n_ref, rmse_ref = fit_plane_ransac(refit_pts, dist_thresh_m=0.0025, n_iters=50)
            surf_pts = refit_pts
            center, normal, rmse = c_ref, n_ref, rmse_ref
            tilt_deg = math.degrees(math.acos(float(np.clip(normal[2], -1.0, 1.0))))

    # Use PCA principal tangent along the fitted plane
    centered = surf_pts - center
    proj = centered - np.outer(centered @ normal, normal)
    x_hint: np.ndarray | None = None
    if proj.shape[0] >= 5:
        try:
            _, _, vt = np.linalg.svd(proj, full_matrices=False)
            x_hint = vt[0]
        except Exception:
            x_hint = None
    rot = _orthonormal_frame_from_z(normal, x_hint=x_hint)
    # Re-center using median on the plane for robustness against sparse corners
    med_pt = np.median(surf_pts, axis=0)
    center_med = med_pt + float(np.dot(center - med_pt, normal)) * normal
    return SurfaceFrame3D(
        center_base_m=[round(float(v), 5) for v in center_med],
        normal_base=[round(float(v), 5) for v in normal],
        tangent_x_base=[round(float(v), 5) for v in rot[:, 0]],
        axis_base=[round(float(-v), 5) for v in normal],
        tilt_deg=round(tilt_deg, 2),
        plane_rmse_m=round(rmse, 5),
        is_tilted=(tilt_deg >= 8.0 and rmse <= 0.012),
        is_cavity=False,
    )


def estimate_canonical_object_frame(
    pts_obj: np.ndarray,
    *,
    surface_frame: SurfaceFrame3D | None = None,
    floor_z_m: float = 0.0,
    support_z_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[float], Literal["none", "axial_continuous", "axial_180", "axial_90"], float, float]:
    """Estimate canonical object SE(3) frame `T_base_obj` (origin at resting bottom-center, `+Z_obj` upward).

    Returns `(t_base_obj, centroid_base_m, dimensions_m, symmetry, bottom_z_m, top_z_m)`.
    """
    p = np.asarray(pts_obj, dtype=np.float64).reshape(-1, 3)
    if p.shape[0] < 4:
        c = np.mean(p, axis=0) if p.shape[0] > 0 else np.array([0.3, 0.0, 0.02])
        t = np.eye(4, dtype=np.float64)
        t[:3, 3] = [c[0], c[1], max(floor_z_m, c[2] - 0.02)]
        return t, c, [0.04, 0.04, 0.04], "axial_180", max(0.0, float(c[2] - 0.02)), float(c[2] + 0.02)

    top_z = float(np.percentile(p[:, 2], 95))
    raw_bot_z = max(0.0, float(np.percentile(p[:, 2], 5)))
    is_cav = bool(surface_frame is not None and surface_frame.is_cavity)
    # Estimate horizontal footprint before bottom_z recovery so slender bridging objects
    # (e.g. a 1.8 cm pen spanning across a 4 cm open box) are not stretched down to floor level.
    xy_mm_init = (p[:, :2] * 1000.0).astype(np.float32)
    if xy_mm_init.shape[0] >= 5:
        _, (rw0, rh0), _ = cv2.minAreaRect(xy_mm_init)
        fp_len = max(0.012, float(max(rw0, rh0)) / 1000.0)
        fp_wid = max(0.012, float(min(rw0, rh0)) / 1000.0)
    else:
        span_xy0 = np.ptp(p[:, :2], axis=0)
        fp_len = max(0.015, float(max(span_xy0[0], span_xy0[1])))
        fp_wid = max(0.015, float(min(span_xy0[0], span_xy0[1])))
    bottom_z = recover_resting_bottom_z(
        top_z_m=top_z,
        raw_bottom_z_m=raw_bot_z,
        support_z_m=support_z_m,
        length_m=fp_len,
        width_m=fp_wid,
        is_cavity=is_cav,
        flat_span_thresh_m=0.014,
    )
    height_z = max(0.012, top_z - bottom_z)

    # Choose canonical +Z_obj: tilted surface normal if object is clearly planar & tilted, else world +Z
    use_tilted_normal = (
        surface_frame is not None
        and surface_frame.is_tilted
        and surface_frame.plane_rmse_m <= 0.008
        and height_z <= 0.08
    )
    z_obj = (
        _normalize(np.asarray(surface_frame.normal_base, dtype=np.float64), np.array([0.0, 0.0, 1.0]))
        if use_tilted_normal and surface_frame is not None
        else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    )

    # Project points onto the plane perpendicular to z_obj and fit minimal oriented bounding box
    rot_init = _orthonormal_frame_from_z(z_obj)
    p_local = p @ rot_init  # columns: u, v, w_along_z
    uv_mm = (p_local[:, :2] * 1000.0).astype(np.float32)
    if uv_mm.shape[0] >= 5:
        rect = cv2.minAreaRect(uv_mm)
        (cu_mm, cv_mm), (rw_mm, rh_mm), angle_deg = rect
        dim_a = max(0.012, float(rw_mm) / 1000.0)
        dim_b = max(0.012, float(rh_mm) / 1000.0)
        theta = math.radians(float(angle_deg))
        if dim_a >= dim_b:
            length_x, width_y = dim_a, dim_b
            major_ang = theta
        else:
            length_x, width_y = dim_b, dim_a
            major_ang = theta + 0.5 * math.pi
        x_in_uv = np.array([math.cos(major_ang), math.sin(major_ang), 0.0], dtype=np.float64)
        x_world = rot_init @ x_in_uv
        rot_obj = _orthonormal_frame_from_z(z_obj, x_hint=x_world)
        w_min = float(np.percentile(p_local[:, 2], 5))
        w_max = float(np.percentile(p_local[:, 2], 95))
        if not use_tilted_normal:
            w_min = bottom_z
            w_max = top_z
        dim_z = max(0.012, w_max - w_min)
        center_local = np.array([float(cu_mm) / 1000.0, float(cv_mm) / 1000.0, 0.5 * (w_min + w_max)])
        bottom_local = np.array([float(cu_mm) / 1000.0, float(cv_mm) / 1000.0, w_min])
        centroid_world = rot_init @ center_local
        bottom_world = rot_init @ bottom_local
    else:
        rot_obj = rot_init
        span = np.ptp(p_local, axis=0)
        length_x = max(0.015, float(max(span[0], span[1])))
        width_y = max(0.015, float(min(span[0], span[1])))
        dim_z = height_z
        centroid_world = np.median(p, axis=0)
        bottom_world = np.array([centroid_world[0], centroid_world[1], bottom_z], dtype=np.float64)

    t_base_obj = np.eye(4, dtype=np.float64)
    t_base_obj[:3, :3] = rot_obj
    t_base_obj[:3, 3] = bottom_world

    aspect = length_x / max(width_y, 1e-4)
    if aspect <= 1.15:
        # Check circularity vs square footprint using radial spread
        p_xy = (p - centroid_world) @ rot_obj[:, :2]
        radii = np.linalg.norm(p_xy, axis=1)
        r_p90 = float(np.percentile(radii, 90)) if radii.size > 5 else 0.02
        # Circle inscribed in square of side `a` has max radius a/2 vs corner a/sqrt(2);
        # ratio r_p90 / (0.5 * length_x) ~= 1.0 for cylinders/cups, > 1.12 for squares.
        circ_ratio = r_p90 / max(0.5 * length_x, 1e-4)
        symmetry: Literal["none", "axial_continuous", "axial_180", "axial_90"] = (
            "axial_continuous" if circ_ratio <= 1.12 else "axial_90"
        )
    else:
        symmetry = "axial_180"

    return (
        t_base_obj,
        centroid_world,
        [round(length_x, 4), round(width_y, 4), round(dim_z, 4)],
        symmetry,
        round(bottom_z, 4),
        round(top_z, 4),
    )


def _extract_view_obj_and_env(
    frame: RgbdFramePacket,
    mask: np.ndarray,
    *,
    arm_state: ArmState,
    calibration: CalibrationTransform,
    min_depth_m: float = 0.05,
    max_depth_m: float = 2.00,
    floor_z_m: float = 0.005,
    env_radius_m: float = 0.28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, bool, float | None, float | None]:
    """Extract `(pts_obj, normals_obj, pts_env, pts_collar, is_cavity, cavity_bottom_z, support_z_m)` from one RGB-D view."""
    h, w = frame.depth_m.shape[:2]
    stride = 2 if (h * w) >= 240_000 else 1
    pts_hw3, n_hw3, valid_hw = compute_ordered_depth_normals(
        frame,
        arm_state=arm_state,
        calibration=calibration,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        stride=stride,
    )
    mask_ds = np.asarray(mask, dtype=bool)[::stride, ::stride]
    obj_valid = mask_ds & valid_hw
    if int(np.count_nonzero(obj_valid)) < 5 and stride > 1:
        # Retry at full resolution for small targets
        pts_hw3, n_hw3, valid_hw = compute_ordered_depth_normals(
            frame,
            arm_state=arm_state,
            calibration=calibration,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            stride=1,
        )
        mask_ds = np.asarray(mask, dtype=bool)
        obj_valid = mask_ds & valid_hw
        stride = 1

    if int(np.count_nonzero(obj_valid)) < 5:
        raise ValueError("目标区域有效深度点不足，无法构建 3D 场景模型。")

    pts_raw = pts_hw3[obj_valid]
    n_raw = n_hw3[obj_valid]

    # Prefer elevated target points above table surface when available
    elevated = pts_raw[:, 2] > max(0.004, float(floor_z_m) - 0.002)
    if int(np.count_nonzero(elevated)) >= max(8, int(pts_raw.shape[0] * 0.20)):
        pts_obj = pts_raw[elevated]
        normals_obj = n_raw[elevated]
    else:
        pts_obj = pts_raw
        normals_obj = n_raw

    # Robust MAD outlier filtering
    med = np.median(pts_obj, axis=0)
    abs_dev = np.abs(pts_obj - med)
    mad = np.maximum(np.median(abs_dev, axis=0), 0.005)
    inliers = np.all(abs_dev <= 3.5 * mad, axis=1)
    if int(np.count_nonzero(inliers)) >= 5:
        pts_obj = pts_obj[inliers]
        normals_obj = normals_obj[inliers]

    # Check enclosing rim collar for recessed cavities / tilted holders, and local support surface Z
    is_cavity = False
    cavity_bottom_z: float | None = None
    support_z_m: float | None = None
    pts_collar: np.ndarray | None = None
    ys, xs = np.nonzero(mask_ds)
    if ys.size >= 12:
        span_px = min(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        collar_r = max(3, min(12, int(round(0.24 * span_px))))
        kern_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * collar_r + 1, 2 * collar_r + 1))
        dil_c = cv2.dilate(mask_ds.astype(np.uint8), kern_c) > 0
        collar_valid = dil_c & (~mask_ds) & valid_hw
        if int(np.count_nonzero(collar_valid)) >= 12:
            c_pts = pts_hw3[collar_valid]
            top_obj_z = float(np.percentile(pts_obj[:, 2], 90))
            rim_med = float(np.percentile(c_pts[:, 2], 50))
            rim_p80 = float(np.percentile(c_pts[:, 2], 80))
            if rim_med > top_obj_z + 0.015 and rim_p80 > top_obj_z + 0.015:
                is_cavity = True
                cavity_bottom_z = max(0.0, float(np.percentile(pts_obj[:, 2], 15)))
                pts_collar = c_pts
        if not is_cavity:
            # Outer support ring well clear of the object's own sloped perimeter (e.g. bbox_interior tube sides)
            inner_r = max(3, min(10, int(round(0.22 * span_px))))
            outer_r = max(8, min(24, int(round(0.55 * span_px)) + 4))
            kern_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inner_r + 1, 2 * inner_r + 1))
            kern_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * outer_r + 1, 2 * outer_r + 1))
            in_dil = cv2.dilate(mask_ds.astype(np.uint8), kern_in) > 0
            out_ring = (cv2.dilate(mask_ds.astype(np.uint8), kern_out) > 0) & (~in_dil) & valid_hw
            if int(np.count_nonzero(out_ring)) >= 12:
                support_z_m = max(0.0, float(np.percentile(pts_hw3[out_ring][:, 2], 15)))

    # Surrounding obstacle point cloud: exclude dilated target mask + capture-time self-EE gripper/wrist
    # silhouette (dilated in 2D image space to also strip D405 stereo flying-pixel skirts around fingers)
    exc_r = max(2, int(round(4 / stride)))
    kern_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * exc_r + 1, 2 * exc_r + 1))
    mask_exc = cv2.dilate(mask_ds.astype(np.uint8), kern_e) > 0
    ee = arm_state.ee_pose
    p_ee_cap = np.array([float(ee.x), float(ee.y), float(ee.z)], dtype=np.float64)
    if float(np.linalg.norm(p_ee_cap)) > 0.05:
        r_ee_cap = _rpy_to_rotmat(float(ee.roll), float(ee.pitch), float(ee.yaw))
        p_in_ee_hw = np.einsum("hwj,jk->hwk", pts_hw3 - p_ee_cap[None, None, :], r_ee_cap)
        self_ee_hw = (
            valid_hw
            & (p_in_ee_hw[..., 0] >= -0.24)
            & (p_in_ee_hw[..., 0] <= 0.025)
            & (np.abs(p_in_ee_hw[..., 1]) <= 0.105)
            & (p_in_ee_hw[..., 2] >= -0.050)
            & (p_in_ee_hw[..., 2] <= 0.135)
        )
        if np.any(self_ee_hw):
            self_r = max(2, int(round(3 / stride)))
            kern_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self_r + 1, 2 * self_r + 1))
            self_ee_hw = cv2.dilate(self_ee_hw.astype(np.uint8), kern_s) > 0
            mask_exc = mask_exc | self_ee_hw

    env_mask = (~mask_exc) & valid_hw
    env_raw = pts_hw3[env_mask]
    desk_z_bias_m = estimate_tabletop_desk_z_bias(
        env_raw[:, 2] if env_raw.shape[0] > 0 else np.empty((0,), dtype=np.float64),
        support_z_m=support_z_m,
        is_cavity=is_cavity,
    )
    if env_raw.shape[0] > 0:
        obj_center = np.median(pts_obj, axis=0)
        d_xy = np.linalg.norm(env_raw[:, :2] - obj_center[:2][None, :], axis=1)
        # Keep elevated obstacles (neighbors, container walls, overhead shelves) within env_radius_m.
        # Account for minor tabletop Z drift (<= 3.5 cm) so flat desk surface is never misclassified as obstacles.
        eff_floor_z = (
            max(float(floor_z_m), float(support_z_m))
            if (support_z_m is not None and support_z_m <= 0.035)
            else float(floor_z_m)
        )
        env_keep = (d_xy <= float(env_radius_m)) & (env_raw[:, 2] >= (eff_floor_z + 0.008))
        pts_env = env_raw[env_keep]
    else:
        pts_env = np.zeros((0, 3), dtype=np.float64)

    # Apply confirmed uniform tabletop depth zero-bias consistently to scene points & support height
    # so canonical frame, antipodal candidates, and collision checks all share bias-free physical Z.
    if desk_z_bias_m > 0.0:
        pts_obj = pts_obj.copy()
        pts_obj[:, 2] = np.maximum(0.0, pts_obj[:, 2] - desk_z_bias_m)
        if pts_env.shape[0] > 0:
            pts_env = pts_env.copy()
            pts_env[:, 2] = np.maximum(0.0, pts_env[:, 2] - desk_z_bias_m)
        if support_z_m is not None:
            support_z_m = max(0.0, float(support_z_m) - desk_z_bias_m)

    return pts_obj, normals_obj, pts_env, pts_collar, is_cavity, cavity_bottom_z, support_z_m, desk_z_bias_m


def build_scene_3d_from_rgbd(
    frame: RgbdFramePacket,
    mask: np.ndarray,
    *,
    arm_state: ArmState,
    calibration: CalibrationTransform,
    min_depth_m: float = 0.05,
    max_depth_m: float = 2.00,
    floor_z_m: float = 0.005,
    env_radius_m: float = 0.28,
    voxel_size_m: float = 0.004,
) -> Scene3DModel:
    """Build a single-view metric `Scene3DModel` from an aligned RGB-D frame and target mask."""
    pts_obj, normals_obj, pts_env, pts_collar, is_cavity, cavity_bottom_z, support_z_m, desk_z_bias_m = (
        _extract_view_obj_and_env(
            frame,
            mask,
            arm_state=arm_state,
            calibration=calibration,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            floor_z_m=floor_z_m,
            env_radius_m=env_radius_m,
        )
    )
    pts_obj_ds, n_obj_ds = voxel_downsample_points(pts_obj, normals_obj, voxel_size_m=voxel_size_m)
    assert n_obj_ds is not None
    pts_env_ds, _ = voxel_downsample_points(pts_env, None, voxel_size_m=max(voxel_size_m, 0.006))

    surface_frame = fit_surface_or_slot_frame(
        pts_obj_ds,
        pts_collar,
        normals_target=n_obj_ds,
        is_cavity=is_cavity,
        cavity_bottom_z_m=cavity_bottom_z,
    )
    t_base_obj, centroid, dims, sym, bot_z, top_z = estimate_canonical_object_frame(
        pts_obj_ds,
        surface_frame=surface_frame,
        floor_z_m=floor_z_m,
        support_z_m=support_z_m,
    )
    return Scene3DModel(
        pts_obj=pts_obj_ds,
        normals_obj=n_obj_ds,
        pts_env=pts_env_ds,
        t_base_obj=t_base_obj,
        centroid_base_m=centroid,
        dimensions_m=dims,
        symmetry=sym,
        surface_frame=surface_frame,
        bottom_z_m=bot_z,
        top_z_m=top_z,
        num_views=1,
        desk_z_bias_m=desk_z_bias_m,
    )


def fuse_multiview_scene_3d(
    views: list[tuple[RgbdFramePacket, np.ndarray, ArmState, CalibrationTransform]],
    *,
    min_depth_m: float = 0.05,
    max_depth_m: float = 2.00,
    floor_z_m: float = 0.005,
    env_radius_m: float = 0.28,
    voxel_size_m: float = 0.004,
) -> Scene3DModel:
    """Fuse 2+ calibrated RGB-D views (Dual RGB-D or Active Multi-View Wrist RGB-D) in `base_link`.

    Recovers side faces, handles, and environment obstacles occluded in any single viewpoint.
    """
    if not views:
        raise ValueError("fuse_multiview_scene_3d requires at least one RGB-D view.")
    if len(views) == 1:
        f, m, a, c = views[0]
        return build_scene_3d_from_rgbd(
            f,
            m,
            arm_state=a,
            calibration=c,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            floor_z_m=floor_z_m,
            env_radius_m=env_radius_m,
            voxel_size_m=voxel_size_m,
        )

    all_obj: list[np.ndarray] = []
    all_n: list[np.ndarray] = []
    all_env: list[np.ndarray] = []
    all_collar: list[np.ndarray] = []
    any_cavity = False
    cavity_bottoms: list[float] = []
    support_zs: list[float] = []
    desk_biases: list[float] = []

    for frame, mask, arm_state, calib in views:
        try:
            po, no, pe, pc, is_cav, cav_bot, sup_z, d_bias = _extract_view_obj_and_env(
                frame,
                mask,
                arm_state=arm_state,
                calibration=calib,
                min_depth_m=min_depth_m,
                max_depth_m=max_depth_m,
                floor_z_m=floor_z_m,
                env_radius_m=env_radius_m,
            )
            all_obj.append(po)
            all_n.append(no)
            if pe.shape[0] > 0:
                all_env.append(pe)
            if pc is not None and pc.shape[0] > 0:
                all_collar.append(pc)
            if is_cav:
                any_cavity = True
                if cav_bot is not None:
                    cavity_bottoms.append(cav_bot)
            else:
                if sup_z is not None:
                    support_zs.append(sup_z)
                desk_biases.append(d_bias)
        except Exception:
            continue

    if not all_obj:
        raise ValueError("多视角 RGB-D 点云融合失败：没有任何视角包含足够的有效目标深度点。")

    pts_obj_cat = np.vstack(all_obj)
    n_obj_cat = np.vstack(all_n)
    pts_obj_ds, n_obj_ds = voxel_downsample_points(pts_obj_cat, n_obj_cat, voxel_size_m=voxel_size_m)
    assert n_obj_ds is not None

    if all_env:
        pts_env_cat = np.vstack(all_env)
        # Filter out any environment points that overlap the fused target bounding hull (from another view's mask edge)
        obj_lo = np.min(pts_obj_ds, axis=0) - 0.008
        obj_hi = np.max(pts_obj_ds, axis=0) + 0.008
        in_obj_box = np.all((pts_env_cat >= obj_lo) & (pts_env_cat <= obj_hi), axis=1)
        pts_env_clean = pts_env_cat[~in_obj_box]
        pts_env_ds, _ = voxel_downsample_points(pts_env_clean, None, voxel_size_m=max(voxel_size_m, 0.006))
    else:
        pts_env_ds = np.zeros((0, 3), dtype=np.float64)

    pts_collar = np.vstack(all_collar) if all_collar else None
    cav_bot_m = float(np.median(cavity_bottoms)) if cavity_bottoms else None
    fused_sup_z = float(np.median(support_zs)) if support_zs else None
    surface_frame = fit_surface_or_slot_frame(
        pts_obj_ds,
        pts_collar,
        normals_target=n_obj_ds,
        is_cavity=any_cavity,
        cavity_bottom_z_m=cav_bot_m,
    )
    t_base_obj, centroid, dims, sym, bot_z, top_z = estimate_canonical_object_frame(
        pts_obj_ds,
        surface_frame=surface_frame,
        floor_z_m=floor_z_m,
        support_z_m=fused_sup_z,
    )
    fused_desk_bias = float(np.median(desk_biases)) if (desk_biases and not any_cavity) else 0.0
    return Scene3DModel(
        pts_obj=pts_obj_ds,
        normals_obj=n_obj_ds,
        pts_env=pts_env_ds,
        t_base_obj=t_base_obj,
        centroid_base_m=centroid,
        dimensions_m=dims,
        symmetry=sym,
        surface_frame=surface_frame,
        bottom_z_m=bot_z,
        top_z_m=top_z,
        num_views=len(all_obj),
        desk_z_bias_m=fused_desk_bias,
    )


__all__ = [
    "Scene3DModel",
    "build_scene_3d_from_rgbd",
    "compute_ordered_depth_normals",
    "compute_top_down_fingertip_grasp_z",
    "estimate_canonical_object_frame",
    "estimate_tabletop_desk_z_bias",
    "fit_plane_ransac",
    "fit_surface_or_slot_frame",
    "fuse_multiview_scene_3d",
    "recover_resting_bottom_z",
    "voxel_downsample_points",
]

"""Multi-view pinhole ray-ray 3D triangulation & preview helpers for `vision_triangulate_rgb`.

Self-contained geometry module co-located inside the `vision_triangulate_rgb` tool directory:
- Supports BOTH:
  1. Dual-camera triangulation: calibrated fixed global RGB (`eye_to_hand`) + calibrated wrist RGB (`eye_in_hand`).
  2. Single-wrist multi-pose active triangulation (2 or more distinct calibrated `eye_in_hand` poses)
     as well as hybrid N-view combinations (e.g. global + 2 wrist poses).
- Solves closed-form N-view least-squares ray intersection (`sum(I - d_i d_i^T) P = sum(I - d_i d_i^T) O_i`),
  which is analytically identical to the skew-ray midpoint for N=2 and globally optimal for N>=3.
- Enforces strict calibration validity, minimum baseline (>= 3 cm), minimum convergence angle,
  maximum ray gap, positive ray depths, and plausible Z relative to desk (fail-closed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel

from rebot_agent.world.models import ArmState, CalibrationTransform


@dataclass(frozen=True)
class CalibratedViewObservation:
    """Single calibrated camera view observation ready for N-view 3D ray triangulation."""

    camera_id: str
    mount_mode: str
    u_norm: float
    v_norm: float
    width: int
    height: int
    intrinsics_k: np.ndarray
    dist_coeffs: np.ndarray | None
    calibration: CalibrationTransform
    arm_state: ArmState
    bbox_norm: list[float] | None = None
    frame_bgr: np.ndarray | None = None
    source_tag: str = "explicit_point"


class TriangulatedRgbPoint(BaseModel):
    """Metric `base_link` 3D point triangulated from 2+ calibrated RGB views."""

    label: str = ""
    triangulation_mode: Literal["dual_camera", "wrist_multiview", "hybrid_multiview"] = "dual_camera"
    num_views: int = 2
    camera_ids: list[str] = []
    global_camera_id: str | None = None
    wrist_camera_id: str | None = None
    global_pixel_uv: list[float] | None = None
    global_pixel_uv_norm: list[float] | None = None
    wrist_pixel_uv: list[float] | None = None
    wrist_pixel_uv_norm: list[float] | None = None
    global_bbox_norm: list[float] | None = None
    wrist_bbox_norm: list[float] | None = None
    views_summary: list[dict[str, Any]] = []
    point_base_m: list[float]
    surface_z_m: float
    height_above_desk_m: float
    desk_z_m: float = 0.0
    place_top_pose_base: dict[str, Any]
    target_pose_base: dict[str, Any]
    depth_source: Literal["dual_rgb_triangulation", "wrist_multiview_triangulation"] = "dual_rgb_triangulation"
    z_assumed: bool = False
    ray_gap_m: float
    convergence_deg: float
    baseline_m: float
    depth_global_m: float | None = None
    depth_wrist_m: float | None = None
    reproj_err_global_px: float | None = None
    reproj_err_wrist_px: float | None = None
    max_reproj_err_px: float = 0.0
    estimated_xyz_uncertainty_m: float
    quality: Literal["high", "medium", "low"]
    estimated_size_xy_m: list[float] | None = None
    in_workspace_bounds: bool = True
    global_calibration_version: str = ""
    wrist_calibration_version: str = ""
    calibration_versions: list[str] = []
    method: str = "dual_rgb_ray_triangulation"


def resolve_view_uv_norm(
    *,
    point_norm: list[float] | None = None,
    bbox_norm: list[float] | None = None,
) -> tuple[float, float, str]:
    """Resolve normalized `[u, v]` image coordinate from an explicit point or bounding box."""
    if point_norm is not None and len(point_norm) >= 2:
        u = max(0.0, min(1.0, float(point_norm[0])))
        v = max(0.0, min(1.0, float(point_norm[1])))
        return u, v, "explicit_point"
    if bbox_norm is not None and len(bbox_norm) >= 4:
        x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in bbox_norm[:4]]
        return 0.5 * (x1 + x2), 0.5 * (y1 + y2), "bbox_center"
    raise ValueError("缺少有效的视角像素提示（point_norm 或 bbox_norm）。")


def unproject_pixel_to_base_ray(
    u_px: float,
    v_px: float,
    *,
    intrinsics_k: np.ndarray,
    dist_coeffs: np.ndarray | None,
    t_base_cam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject pixel `(u_px, v_px)` into a unit 3D ray `(origin_base, dir_unit_base)`."""
    k = np.asarray(intrinsics_k, dtype=np.float64).reshape(3, 3)
    if float(k[0, 0]) <= 1e-6 or float(k[1, 1]) <= 1e-6:
        raise ValueError("相机内参矩阵 K 无效。")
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
        raise ValueError("相机反投影射线退化。")
    return o_base, r_base / norm


def project_base_point_to_pixel(
    point_base: np.ndarray,
    *,
    intrinsics_k: np.ndarray,
    dist_coeffs: np.ndarray | None,
    t_base_cam: np.ndarray,
) -> tuple[float, float] | None:
    """Project a 3D `base_link` point into distorted pixel coordinates `(u_px, v_px)`."""
    t_cam_base = np.linalg.inv(np.asarray(t_base_cam, dtype=np.float64))
    p_cam = t_cam_base[:3, :3] @ np.asarray(point_base, dtype=np.float64).reshape(3) + t_cam_base[:3, 3]
    if float(p_cam[2]) <= 1e-4 or not np.isfinite(p_cam).all():
        return None
    k = np.asarray(intrinsics_k, dtype=np.float64).reshape(3, 3)
    dc = (
        np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
        if dist_coeffs is not None and len(dist_coeffs) > 0
        else np.zeros(5, dtype=np.float64)
    )
    img_pts, _ = cv2.projectPoints(
        p_cam.reshape(1, 1, 3),
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        k,
        dc,
    )
    u, v = float(img_pts[0, 0, 0]), float(img_pts[0, 0, 1])
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return u, v


def triangulate_multiview_rgb_point(
    views: list[CalibratedViewObservation],
    *,
    label: str = "",
    desk_z_m: float = 0.0,
    max_ray_gap_m: float = 0.035,
    min_convergence_deg: float = 6.0,
    min_baseline_m: float = 0.03,
    workspace_bounds: Any | None = None,
    yaw_override_rad: float | None = None,
    method: str | None = None,
) -> tuple[TriangulatedRgbPoint, list[np.ndarray]]:
    """Triangulate a 3D `base_link` point from N >= 2 calibrated RGB views.

    Returns `(result, t_base_cams)` where `t_base_cams[i]` is the 4x4 camera-to-base matrix of view `i`.
    Raises `ValueError` on uncalibrated views, insufficient baseline/convergence, or inconsistent rays.
    """
    if len(views) < 2:
        raise ValueError("多视角三角测高至少需要 2 个不同视角的已标定画面。")

    t_list: list[np.ndarray] = []
    origins: list[np.ndarray] = []
    dirs: list[np.ndarray] = []
    uv_px_list: list[tuple[float, float]] = []

    for idx, vw in enumerate(views):
        if not vw.calibration.valid:
            raise ValueError(f"视角 #{idx + 1} 相机 '{vw.camera_id}' ({vw.mount_mode}) 手眼标定无效。")
        if vw.calibration.hand_eye_mode and vw.calibration.hand_eye_mode != vw.mount_mode:
            raise ValueError(
                f"视角 #{idx + 1} 相机 '{vw.camera_id}' 标定模式 ({vw.calibration.hand_eye_mode}) "
                f"与安装位 ({vw.mount_mode}) 不匹配。"
            )
        if vw.width <= 0 or vw.height <= 0:
            raise ValueError(f"视角 #{idx + 1} 图像尺寸无效。")
        t_bc = vw.calibration.camera_to_base_matrix(ee_pose=vw.arm_state.ee_pose)
        u_px = float(vw.u_norm) * float(vw.width)
        v_px = float(vw.v_norm) * float(vw.height)
        o_i, d_i = unproject_pixel_to_base_ray(
            u_px, v_px, intrinsics_k=vw.intrinsics_k, dist_coeffs=vw.dist_coeffs, t_base_cam=t_bc
        )
        t_list.append(t_bc)
        origins.append(o_i)
        dirs.append(d_i)
        uv_px_list.append((u_px, v_px))

    # Pairwise baseline & convergence angle checks (reject duplicate poses or pure in-place rotation)
    max_baseline = 0.0
    max_conv_deg = 0.0
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            bl = float(np.linalg.norm(origins[i] - origins[j]))
            dot_ij = abs(float(np.dot(dirs[i], dirs[j])))
            ang = math.degrees(math.acos(max(-1.0, min(1.0, dot_ij))))
            if bl > max_baseline:
                max_baseline = bl
            if ang > max_conv_deg:
                max_conv_deg = ang

    if max_baseline < float(min_baseline_m):
        raise ValueError(
            f"TRIANGULATION_DEGENERATE: 相机视角基线过短（{max_baseline * 100:.1f}cm < {min_baseline_m * 100:.1f}cm），"
            "请将机械臂平移或环绕至少 8–15cm 后再拍第二张（原地纯旋转无法测高）。"
        )
    if max_conv_deg < float(min_convergence_deg):
        raise ValueError(
            f"TRIANGULATION_DEGENERATE: 多视角射线最大交角过小（{max_conv_deg:.1f}° < {min_convergence_deg:.1f}°），"
            "无法可靠求解深度，请增大机械臂拍摄位姿间距后再测。"
        )

    # Closed-form N-view least-squares ray intersection: sum(I - d d^T) P = sum(I - d d^T) O
    eye3 = np.eye(3, dtype=np.float64)
    a_mat = np.zeros((3, 3), dtype=np.float64)
    b_vec = np.zeros(3, dtype=np.float64)
    for o_i, d_i in zip(origins, dirs, strict=True):
        m_i = eye3 - np.outer(d_i, d_i)
        a_mat += m_i
        b_vec += m_i @ o_i

    svals = np.linalg.svd(a_mat, compute_uv=False)
    if svals[-1] < 1e-6 or (svals[0] / max(svals[-1], 1e-12)) > 1e5:
        raise ValueError("TRIANGULATION_DEGENERATE: 多视角射线近乎平行，法方程病态，无法三角测量。")

    p_est = np.linalg.solve(a_mat, b_vec)
    if not np.isfinite(p_est).all():
        raise ValueError("TRIANGULATION_DEGENERATE: 三角测量结果包含非法数值。")

    depths: list[float] = []
    perp_dists: list[float] = []
    reproj_errs: list[float] = []
    for idx, (vw, t_bc, o_i, d_i, (u_px, v_px)) in enumerate(
        zip(views, t_list, origins, dirs, uv_px_list, strict=True)
    ):
        t_i = float(np.dot(p_est - o_i, d_i))
        if not (0.04 <= t_i <= 3.0):
            raise ValueError(
                f"TRIANGULATION_DEGENERATE: 视角 #{idx + 1}（{vw.camera_id}）射线交点深度异常（{t_i:.3f}m），"
                "请确认各视角中点选的是同一目标物体。"
            )
        closest_i = o_i + t_i * d_i
        perp_i = float(np.linalg.norm(p_est - closest_i))
        reproj = project_base_point_to_pixel(
            p_est, intrinsics_k=vw.intrinsics_k, dist_coeffs=vw.dist_coeffs, t_base_cam=t_bc
        )
        err_px = math.hypot(reproj[0] - u_px, reproj[1] - v_px) if reproj is not None else 999.0
        depths.append(t_i)
        perp_dists.append(perp_i)
        reproj_errs.append(err_px)

    # For N=2, 2*perp_i == exact skew distance ||p1 - p2||; for N>=3, 2*max_perp bounds worst-case ray spread
    ray_gap_m = 2.0 * max(perp_dists)
    if ray_gap_m > float(max_ray_gap_m):
        raise ValueError(
            f"TRIANGULATION_MISMATCH: 多视角射线空间偏差过大（{ray_gap_m * 1000:.1f}mm > {max_ray_gap_m * 1000:.1f}mm），"
            "各画面中的点位可能未对准同一目标表面（或拍照后机械臂姿态不匹配），已拒绝输出 3D 坐标。"
        )

    px, py, pz = float(p_est[0]), float(p_est[1]), float(p_est[2])
    if pz < float(desk_z_m) - 0.035 or pz > float(desk_z_m) + 0.45:
        raise ValueError(
            f"TRIANGULATION_OUT_OF_RANGE: 测得高度 z={pz * 100:.1f}cm 超出合理桌面范围"
            f"（[{(desk_z_m - 0.035) * 100:.1f}, {(desk_z_m + 0.45) * 100:.1f}]cm），请重新确认各视角对应点。"
        )

    # Classify triangulation mode
    mounts = [vw.mount_mode for vw in views]
    has_global = any(m == "eye_to_hand" for m in mounts)
    has_wrist = any(m == "eye_in_hand" for m in mounts)
    if has_global and has_wrist and len(views) == 2:
        tri_mode: Literal["dual_camera", "wrist_multiview", "hybrid_multiview"] = "dual_camera"
        depth_src: Literal["dual_rgb_triangulation", "wrist_multiview_triangulation"] = "dual_rgb_triangulation"
    elif has_wrist and not has_global:
        tri_mode = "wrist_multiview"
        depth_src = "wrist_multiview_triangulation"
    else:
        tri_mode = "hybrid_multiview"
        depth_src = "dual_rgb_triangulation"

    # Conservative 3D uncertainty combining half ray-gap + ~2.5px triangulation noise
    sin_conv = max(math.sin(math.radians(max_conv_deg)), 0.1)
    max_ang_scale = max(
        t_i / max(0.5 * (float(vw.intrinsics_k[0, 0]) + float(vw.intrinsics_k[1, 1])), 100.0)
        for vw, t_i in zip(views, depths, strict=True)
    )
    px_unc = (2.5 * max_ang_scale) / sin_conv
    est_unc_m = round(math.hypot(0.5 * ray_gap_m, px_unc), 4)

    if ray_gap_m <= 0.012 and max_conv_deg >= 15.0:
        quality: Literal["high", "medium", "low"] = "high"
    elif ray_gap_m <= 0.024 and max_conv_deg >= 10.0:
        quality = "medium"
    else:
        quality = "low"

    # Estimate planar XY footprint from the first wrist view that has a bbox_norm
    est_size_xy: list[float] | None = None
    for vw, t_i in zip(views, depths, strict=True):
        if vw.mount_mode == "eye_in_hand" and vw.bbox_norm is not None and len(vw.bbox_norm) >= 4:
            wx1, wy1, wx2, wy2 = [max(0.0, min(1.0, float(v))) for v in vw.bbox_norm[:4]]
            bw_px = abs(wx2 - wx1) * float(vw.width)
            bh_px = abs(wy2 - wy1) * float(vw.height)
            if bw_px > 2.0 and bh_px > 2.0:
                est_size_xy = [
                    round(bw_px * t_i / max(float(vw.intrinsics_k[0, 0]), 100.0), 4),
                    round(bh_px * t_i / max(float(vw.intrinsics_k[1, 1]), 100.0), 4),
                ]
                break

    in_bounds = True
    if workspace_bounds is not None:
        in_bounds = (
            float(workspace_bounds.x_min) <= px <= float(workspace_bounds.x_max)
            and float(workspace_bounds.y_min) <= py <= float(workspace_bounds.y_max)
            and float(workspace_bounds.z_min) - 0.025 <= pz <= float(workspace_bounds.z_max)
        )

    global_idx = next((i for i, vw in enumerate(views) if vw.mount_mode == "eye_to_hand"), None)
    wrist_idx = next((i for i, vw in enumerate(views) if vw.mount_mode == "eye_in_hand"), None)

    cal_versions = list(dict.fromkeys(vw.calibration.version for vw in views if vw.calibration.version))
    active_cal_ver = (
        views[global_idx].calibration.version
        if global_idx is not None and views[global_idx].calibration.version
        else (cal_versions[0] if cal_versions else "")
    )
    yaw_val = float(yaw_override_rad) if yaw_override_rad is not None else math.atan2(py, px)
    place_top_pose = {
        "x": round(px, 5),
        "y": round(py, 5),
        "z": round(pz, 5),
        "roll": 0.0,
        "pitch": round(math.pi / 2.0, 5),
        "yaw": round(yaw_val, 5),
        "frame_id": "base_link",
        "unit": "m",
        "source": depth_src,
        "calibration_version": active_cal_ver,
        "z_assumed": False,
    }

    views_summary = [
        {
            "index": i,
            "camera_id": vw.camera_id,
            "mount_mode": vw.mount_mode,
            "pixel_uv": [round(uv_px_list[i][0], 1), round(uv_px_list[i][1], 1)],
            "pixel_uv_norm": [round(float(vw.u_norm), 4), round(float(vw.v_norm), 4)],
            "depth_m": round(depths[i], 4),
            "reproj_err_px": round(reproj_errs[i], 2),
            "calibration_version": vw.calibration.version,
        }
        for i, vw in enumerate(views)
    ]

    result = TriangulatedRgbPoint(
        label=label,
        triangulation_mode=tri_mode,
        num_views=len(views),
        camera_ids=list(dict.fromkeys(vw.camera_id for vw in views)),
        global_camera_id=views[global_idx].camera_id if global_idx is not None else None,
        wrist_camera_id=views[wrist_idx].camera_id if wrist_idx is not None else None,
        global_pixel_uv=views_summary[global_idx]["pixel_uv"] if global_idx is not None else None,
        global_pixel_uv_norm=views_summary[global_idx]["pixel_uv_norm"] if global_idx is not None else None,
        wrist_pixel_uv=views_summary[wrist_idx]["pixel_uv"] if wrist_idx is not None else None,
        wrist_pixel_uv_norm=views_summary[wrist_idx]["pixel_uv_norm"] if wrist_idx is not None else None,
        global_bbox_norm=(
            [round(float(v), 4) for v in views[global_idx].bbox_norm[:4]]
            if global_idx is not None and views[global_idx].bbox_norm
            else None
        ),
        wrist_bbox_norm=(
            [round(float(v), 4) for v in views[wrist_idx].bbox_norm[:4]]
            if wrist_idx is not None and views[wrist_idx].bbox_norm
            else None
        ),
        views_summary=views_summary,
        point_base_m=[round(px, 5), round(py, 5), round(pz, 5)],
        surface_z_m=round(pz, 5),
        height_above_desk_m=round(max(0.0, pz - float(desk_z_m)), 5),
        desk_z_m=round(float(desk_z_m), 5),
        place_top_pose_base=place_top_pose,
        target_pose_base=dict(place_top_pose),
        depth_source=depth_src,
        ray_gap_m=round(ray_gap_m, 5),
        convergence_deg=round(max_conv_deg, 2),
        baseline_m=round(max_baseline, 4),
        depth_global_m=round(depths[global_idx], 4) if global_idx is not None else None,
        depth_wrist_m=round(depths[wrist_idx], 4) if wrist_idx is not None else None,
        reproj_err_global_px=round(reproj_errs[global_idx], 2) if global_idx is not None else None,
        reproj_err_wrist_px=round(reproj_errs[wrist_idx], 2) if wrist_idx is not None else None,
        max_reproj_err_px=round(max(reproj_errs), 2),
        estimated_xyz_uncertainty_m=est_unc_m,
        quality=quality,
        estimated_size_xy_m=est_size_xy,
        in_workspace_bounds=in_bounds,
        global_calibration_version=views[global_idx].calibration.version if global_idx is not None else "",
        wrist_calibration_version=views[wrist_idx].calibration.version if wrist_idx is not None else "",
        calibration_versions=cal_versions,
        method=method or f"{tri_mode}_" + "_".join(vw.source_tag for vw in views[:2]),
    )
    return result, t_list


def triangulate_dual_rgb_point(
    *,
    global_u_norm: float,
    global_v_norm: float,
    global_width: int,
    global_height: int,
    global_k: np.ndarray,
    global_dist: np.ndarray | None,
    global_calib: CalibrationTransform,
    global_camera_id: str,
    wrist_u_norm: float,
    wrist_v_norm: float,
    wrist_width: int,
    wrist_height: int,
    wrist_k: np.ndarray,
    wrist_dist: np.ndarray | None,
    wrist_calib: CalibrationTransform,
    wrist_camera_id: str,
    arm_state: ArmState,
    label: str = "",
    global_bbox_norm: list[float] | None = None,
    wrist_bbox_norm: list[float] | None = None,
    desk_z_m: float = 0.0,
    max_ray_gap_m: float = 0.035,
    min_convergence_deg: float = 6.0,
    workspace_bounds: Any | None = None,
    yaw_override_rad: float | None = None,
    method: str = "dual_rgb_ray_triangulation",
) -> tuple[TriangulatedRgbPoint, np.ndarray, np.ndarray]:
    """Convenience 2-view Global + Wrist wrapper around `triangulate_multiview_rgb_point`."""
    views = [
        CalibratedViewObservation(
            camera_id=global_camera_id,
            mount_mode="eye_to_hand",
            u_norm=global_u_norm,
            v_norm=global_v_norm,
            width=global_width,
            height=global_height,
            intrinsics_k=global_k,
            dist_coeffs=global_dist,
            calibration=global_calib,
            arm_state=arm_state,
            bbox_norm=global_bbox_norm,
        ),
        CalibratedViewObservation(
            camera_id=wrist_camera_id,
            mount_mode="eye_in_hand",
            u_norm=wrist_u_norm,
            v_norm=wrist_v_norm,
            width=wrist_width,
            height=wrist_height,
            intrinsics_k=wrist_k,
            dist_coeffs=wrist_dist,
            calibration=wrist_calib,
            arm_state=arm_state,
            bbox_norm=wrist_bbox_norm,
        ),
    ]
    res, t_list = triangulate_multiview_rgb_point(
        views,
        label=label,
        desk_z_m=desk_z_m,
        max_ray_gap_m=max_ray_gap_m,
        min_convergence_deg=min_convergence_deg,
        workspace_bounds=workspace_bounds,
        yaw_override_rad=yaw_override_rad,
        method=method,
    )
    return res, t_list[0], t_list[1]


def _sample_epipolar_polyline(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    *,
    t_center: float,
    intrinsics_k: np.ndarray,
    dist_coeffs: np.ndarray | None,
    t_base_cam: np.ndarray,
    width: int,
    height: int,
) -> list[tuple[int, int]]:
    pts: list[tuple[int, int]] = []
    t_lo = max(0.05, t_center - 0.18)
    t_hi = min(2.0, t_center + 0.18)
    for t in np.linspace(t_lo, t_hi, 17):
        p3 = ray_origin + float(t) * ray_dir
        uv = project_base_point_to_pixel(
            p3, intrinsics_k=intrinsics_k, dist_coeffs=dist_coeffs, t_base_cam=t_base_cam
        )
        if uv is not None and -40 <= uv[0] <= width + 40 and -40 <= uv[1] <= height + 40:
            pts.append((int(round(uv[0])), int(round(uv[1]))))
    return pts


def draw_multiview_triangulation_preview(
    views: list[CalibratedViewObservation],
    t_base_cams: list[np.ndarray],
    result: TriangulatedRgbPoint,
) -> np.ndarray:
    """Render a side-by-side diagnostic preview for the two widest-baseline views."""
    p3 = np.asarray(result.point_base_m, dtype=np.float64)

    # Pick the pair with largest baseline for clearest visual diagnostic
    best_pair = (0, 1)
    best_bl = -1.0
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            bl = float(np.linalg.norm(t_base_cams[i][:3, 3] - t_base_cams[j][:3, 3]))
            if bl > best_bl:
                best_bl = bl
                best_pair = (i, j)
    idx_a, idx_b = best_pair
    va, vb = views[idx_a], views[idx_b]
    ta, tb = t_base_cams[idx_a], t_base_cams[idx_b]
    sa, sb = result.views_summary[idx_a], result.views_summary[idx_b]

    def _annotate_panel(
        own: CalibratedViewObservation,
        own_t: np.ndarray,
        own_s: dict[str, Any],
        other: CalibratedViewObservation,
        other_t: np.ndarray,
        other_s: dict[str, Any],
        tag: str,
    ) -> np.ndarray:
        if own.frame_bgr is None or own.frame_bgr.size == 0:
            canvas = np.zeros((max(1, own.height), max(1, own.width), 3), dtype=np.uint8)
        else:
            canvas = own.frame_bgr.copy()
        h, w = canvas.shape[:2]

        try:
            oo, od = unproject_pixel_to_base_ray(
                other_s["pixel_uv"][0],
                other_s["pixel_uv"][1],
                intrinsics_k=other.intrinsics_k,
                dist_coeffs=other.dist_coeffs,
                t_base_cam=other_t,
            )
            epi = _sample_epipolar_polyline(
                oo,
                od,
                t_center=float(other_s["depth_m"]),
                intrinsics_k=own.intrinsics_k,
                dist_coeffs=own.dist_coeffs,
                t_base_cam=own_t,
                width=w,
                height=h,
            )
            if len(epi) >= 2:
                cv2.polylines(canvas, [np.array(epi, dtype=np.int32)], False, (255, 220, 60), 1, cv2.LINE_AA)
        except Exception:
            pass

        if own.bbox_norm and len(own.bbox_norm) >= 4:
            x1, y1 = int(round(own.bbox_norm[0] * w)), int(round(own.bbox_norm[1] * h))
            x2, y2 = int(round(own.bbox_norm[2] * w)), int(round(own.bbox_norm[3] * h))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 210, 255), 2)

        cu, cv_i = int(round(own_s["pixel_uv"][0])), int(round(own_s["pixel_uv"][1]))
        cv2.drawMarker(canvas, (cu, cv_i), (0, 255, 0), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)

        reproj = project_base_point_to_pixel(
            p3, intrinsics_k=own.intrinsics_k, dist_coeffs=own.dist_coeffs, t_base_cam=own_t
        )
        if reproj is not None:
            ru, rv = int(round(reproj[0])), int(round(reproj[1]))
            cv2.circle(canvas, (ru, rv), 6, (0, 120, 255), 2, cv2.LINE_AA)

        cv2.rectangle(canvas, (0, 0), (w, 30), (20, 20, 20), -1)
        title = f"{tag} [{own.camera_id}/{own.mount_mode}] err={own_s['reproj_err_px']:.1f}px"
        cv2.putText(canvas, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
        return canvas

    left = _annotate_panel(va, ta, sa, vb, tb, sb, f"V{idx_a + 1}")
    right = _annotate_panel(vb, tb, sb, va, ta, sa, f"V{idx_b + 1}")
    if left.shape[0] != right.shape[0]:
        target_h = min(left.shape[0], right.shape[0])
        left = cv2.resize(left, (int(round(left.shape[1] * target_h / left.shape[0])), target_h))
        right = cv2.resize(right, (int(round(right.shape[1] * target_h / right.shape[0])), target_h))

    combined = np.hstack([left, right])
    ch, cw = combined.shape[:2]
    cv2.rectangle(combined, (0, ch - 34), (cw, ch), (15, 15, 15), -1)
    px, py, pz = result.point_base_m
    hud = (
        f"[{result.triangulation_mode} N={result.num_views}] 3D=({px:.3f}, {py:.3f}, {pz:.3f})m "
        f"| h={result.height_above_desk_m * 100:.1f}cm | gap={result.ray_gap_m * 1000:.1f}mm "
        f"| bl={result.baseline_m * 100:.0f}cm | conv={result.convergence_deg:.1f}deg | q={result.quality}"
    )
    cv2.putText(combined, hud, (10, ch - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 255, 160), 1, cv2.LINE_AA)
    return combined

"""Monocular pinhole ray-plane intersection localization (`vision/plane_projection.py`).

Projects a 2D image pixel or bounding-box ground anchor from any calibrated camera
(`eye_to_hand` global RGB or `eye_in_hand` wrist RGB) onto a known horizontal plane
`z = plane_z_m` in `base_link` coordinates.

Honesty invariant (Hard Invariant #8):
- ALWAYS tags results with `depth_source="plane_assumption"` and `z_assumed=True`.
- NEVER claims to measure unknown object heights or 3D top surfaces.
- Fails closed on shallow grazing angles or backward rays.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel

from rebot_agent.world.models import ArmState, CalibrationTransform


class LocalizedPlanePoint(BaseModel):
    """Metric `base_link` 2D-on-known-plane estimate produced by monocular ray-plane intersection."""

    label: str = ""
    camera_id: str = "camera"
    mount_mode: str = "eye_to_hand"
    pixel_uv: list[float]
    pixel_uv_norm: list[float]
    bbox_norm: list[float] | None = None
    point_base_m: list[float]
    target_pose_base: dict[str, Any]
    plane_z_m: float = 0.0
    depth_source: Literal["plane_assumption"] = "plane_assumption"
    z_assumed: bool = True
    ray_incidence_deg: float
    estimated_xy_uncertainty_m: float
    recommended_wrist_inspect_pose: dict[str, Any] | None = None
    calibration_version: str = ""
    calibration_source: str = "config"
    method: str = "ray_plane"


def resolve_anchor_uv_norm(
    *,
    point_norm: list[float] | None = None,
    bbox_norm: list[float] | None = None,
    anchor_mode: Literal["auto", "bottom_center", "center"] = "auto",
) -> tuple[float, float]:
    """Select normalized `[u, v]` image anchor for ray-plane projection."""
    if point_norm is not None and len(point_norm) >= 2:
        return (
            max(0.0, min(1.0, float(point_norm[0]))),
            max(0.0, min(1.0, float(point_norm[1]))),
        )
    if bbox_norm is not None and len(bbox_norm) >= 4:
        x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in bbox_norm[:4]]
        cx = 0.5 * (x1 + x2)
        if anchor_mode == "center":
            cy = 0.5 * (y1 + y2)
        else:
            # Lower band of bbox lies much closer to desk plane z=plane_z_m than bbox midpoint
            cy = y1 + 0.88 * (y2 - y1)
        return (cx, cy)
    raise ValueError("单目桌面平面定位需要提供 point_norm、bbox_norm 或 target_query。")


def compute_recommended_wrist_inspect_pose(
    point_base_m: list[float],
    *,
    wrist_inspect_height_m: float = 0.24,
    workspace_bounds: Any | None = None,
) -> dict[str, Any]:
    """Compute a safe top-down wrist-camera pose hovering over `(x, y, z)` for Macro-to-Micro handoff."""
    px, py, pz = float(point_base_m[0]), float(point_base_m[1]), float(point_base_m[2])
    # Slightly retract radially ~3cm to frame the target cleanly inside B601's tilted wrist camera FOV
    r_xy = math.hypot(px, py)
    if r_xy > 0.08:
        ux, uy = px / r_xy, py / r_xy
        hx = px - 0.03 * ux
        hy = py - 0.03 * uy
        yaw = math.atan2(py, px)
    else:
        hx, hy, yaw = px, py, 0.0
    hz = pz + max(0.14, min(0.38, float(wrist_inspect_height_m)))

    if workspace_bounds is not None:
        hx = max(float(workspace_bounds.x_min) + 0.02, min(float(workspace_bounds.x_max) - 0.02, hx))
        hy = max(float(workspace_bounds.y_min) + 0.02, min(float(workspace_bounds.y_max) - 0.02, hy))
        hz = max(float(workspace_bounds.z_min) + 0.08, min(float(workspace_bounds.z_max) - 0.02, hz))

    return {
        "x": round(hx, 4),
        "y": round(hy, 4),
        "z": round(hz, 4),
        "roll": 0.0,
        "pitch": round(math.pi / 2.0, 5),
        "yaw": round(yaw, 5),
        "frame_id": "base_link",
        "unit": "m",
        "source": "mono_plane_guidance",
    }


def project_pixel_to_plane(
    *,
    u_norm: float,
    v_norm: float,
    width: int,
    height: int,
    intrinsics_k: np.ndarray,
    calibration: CalibrationTransform,
    arm_state: ArmState,
    plane_z_m: float = 0.0,
    dist_coeffs: np.ndarray | None = None,
    camera_id: str = "camera",
    mount_mode: str = "eye_to_hand",
    label: str = "",
    bbox_norm: list[float] | None = None,
    method: str = "ray_plane",
    wrist_inspect_height_m: float = 0.24,
    workspace_bounds: Any | None = None,
    min_incidence_deg: float = 8.6,
    max_ray_distance_m: float = 3.5,
) -> LocalizedPlanePoint:
    """Intersect an undistorted camera ray at `(u_norm, v_norm)` with horizontal plane `z = plane_z_m`."""
    if not calibration.valid:
        raise ValueError(f"相机 '{camera_id}' 标定无效，禁止执行平面投影定位。")
    if width <= 0 or height <= 0:
        raise ValueError("无效图像尺寸。")

    k = np.asarray(intrinsics_k, dtype=np.float64).reshape(3, 3)
    if float(k[0, 0]) <= 1e-6 or float(k[1, 1]) <= 1e-6:
        raise ValueError(f"相机 '{camera_id}' 缺少有效内参矩阵 K。")

    u_px = float(u_norm) * float(width)
    v_px = float(v_norm) * float(height)

    dc = (
        np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
        if dist_coeffs is not None and len(dist_coeffs) > 0
        else np.zeros(5, dtype=np.float64)
    )
    if np.any(np.abs(dc) > 1e-9):
        undist = cv2.undistortPoints(
            np.array([[[u_px, v_px]]], dtype=np.float64), k, dc
        )
        xn, yn = float(undist[0, 0, 0]), float(undist[0, 0, 1])
    else:
        xn = (u_px - float(k[0, 2])) / float(k[0, 0])
        yn = (v_px - float(k[1, 2])) / float(k[1, 1])

    d_cam = np.array([xn, yn, 1.0], dtype=np.float64)
    t_bc = calibration.camera_to_base_matrix(ee_pose=arm_state.ee_pose)
    o_base = t_bc[:3, 3]
    r_base = t_bc[:3, :3] @ d_cam
    r_norm = float(np.linalg.norm(r_base))
    if r_norm < 1e-9 or not np.isfinite(r_base).all():
        raise ValueError("相机反投影射线无效。")

    sin_inc = abs(float(r_base[2])) / r_norm
    incidence_deg = math.degrees(math.asin(max(0.0, min(1.0, sin_inc))))
    if incidence_deg < float(min_incidence_deg):
        raise ValueError(
            f"PLANE_INTERSECTION_DEGENERATE: 相机视线与目标平面夹角过小（{incidence_deg:.1f}° < {min_incidence_deg:.1f}°），"
            "平面投影误差不可控，已拒绝输出坐标。"
        )

    t_hit = (float(plane_z_m) - float(o_base[2])) / float(r_base[2])
    if t_hit <= 0.05 or t_hit > float(max_ray_distance_m):
        raise ValueError(
            f"PLANE_INTERSECTION_DEGENERATE: 射线交点距离异常（t={t_hit:.3f}m），未向前有效相交于 z={plane_z_m:.3f}m 平面。"
        )

    p_base = o_base + t_hit * r_base
    px, py, pz = float(p_base[0]), float(p_base[1]), float(plane_z_m)

    # Conservative planar XY uncertainty combining ~2px angular error + 1.5cm unknown-height parallax
    focal = 0.5 * (float(k[0, 0]) + float(k[1, 1]))
    px_err_m = (2.0 / max(focal, 100.0)) * (t_hit / max(sin_inc, 0.15))
    cot_inc = math.cos(math.radians(incidence_deg)) / max(sin_inc, 0.15)
    height_parallax_m = 0.015 * cot_inc
    est_unc_m = round(math.hypot(px_err_m, height_parallax_m), 4)

    point_list = [round(px, 5), round(py, 5), round(pz, 5)]
    target_pose = {
        "x": round(px, 5),
        "y": round(py, 5),
        "z": round(pz, 5),
        "roll": 0.0,
        "pitch": round(math.pi / 2.0, 5),
        "yaw": 0.0,
        "frame_id": "base_link",
        "unit": "m",
        "source": "mono_plane_projection",
        "calibration_version": calibration.version,
        "z_assumed": True,
    }
    wrist_pose = compute_recommended_wrist_inspect_pose(
        point_list,
        wrist_inspect_height_m=wrist_inspect_height_m,
        workspace_bounds=workspace_bounds,
    )

    return LocalizedPlanePoint(
        label=label,
        camera_id=camera_id,
        mount_mode=mount_mode,
        pixel_uv=[round(u_px, 1), round(v_px, 1)],
        pixel_uv_norm=[round(float(u_norm), 5), round(float(v_norm), 5)],
        bbox_norm=[round(float(v), 4) for v in bbox_norm] if bbox_norm is not None else None,
        point_base_m=point_list,
        target_pose_base=target_pose,
        plane_z_m=round(float(plane_z_m), 4),
        depth_source="plane_assumption",
        z_assumed=True,
        ray_incidence_deg=round(incidence_deg, 1),
        estimated_xy_uncertainty_m=est_unc_m,
        recommended_wrist_inspect_pose=wrist_pose,
        calibration_version=calibration.version,
        calibration_source=calibration.calibration_source,
        method=method,
    )


def draw_plane_projection_preview(
    rgb_bgr: np.ndarray,
    localized: LocalizedPlanePoint,
) -> np.ndarray:
    """Render annotated preview marking the projected pixel anchor & `z_assumed` base_link estimate."""
    vis = rgb_bgr.copy()
    h, w = vis.shape[:2]
    if localized.bbox_norm:
        x1, y1, x2, y2 = localized.bbox_norm
        cv2.rectangle(
            vis,
            (int(round(x1 * w)), int(round(y1 * h))),
            (int(round(x2 * w)), int(round(y2 * h))),
            (56, 189, 248),
            2,
        )
    cx, cy = int(round(localized.pixel_uv[0])), int(round(localized.pixel_uv[1]))
    cv2.drawMarker(vis, (cx, cy), (40, 230, 120), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
    px, py, pz = localized.point_base_m
    lbl = (
        f"[PLANE z={pz*100:.1f}cm ASSUMED] {localized.label or 'pt'} -> "
        f"({px*100:.1f}, {py*100:.1f})cm ±{localized.estimated_xy_uncertainty_m*100:.1f}cm"
    )
    cv2.rectangle(vis, (8, 8), (min(w - 8, 560), 34), (15, 20, 28), -1)
    cv2.putText(vis, lbl, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (125, 211, 252), 1, cv2.LINE_AA)
    return vis

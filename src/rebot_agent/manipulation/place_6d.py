"""6-DoF placement pose planner and grasp-to-place SE(3) coupling (`T_ee_obj`).

Supports complex non-vertical placement tasks on B601:
- `align_surface`: Align held object base flush onto a tilted surface/ramp (`normal_base != +Z`).
- `insert_along_axis`: Coaxial insertion of slender objects along an arbitrary tilted slot/holder axis.
- `side_place`: Lateral / oblique obstacle-avoidance placement (e.g. under a shelf) with `-X_end` backoff.
- `pose_6dof`: Explicit 6-DoF target placement pose with custom approach & retreat vectors.
- Coupled `on_top` / `inside` upgrade: Automatically applies `T_ee_obj` when an object was grasped
  obliquely or from the side so it lands cleanly upright/level on the destination surface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from rebot_agent.hardware.kinematics import interpolate_cartesian_se3, rotmat_to_rpy
from rebot_agent.manipulation.grasp_6d import (
    B601GripperCollisionModel,
    CoupledPlaceCheckFn,
    SolveIkFn,
    build_end_link_rotmat,
    pose_pitch_deg_from_rotmat,
)
from rebot_agent.manipulation.models import GraspCandidate6D, HeldObjectFrame, SurfaceFrame3D
from rebot_agent.world.models import Pose3D, _rpy_to_rotmat


@dataclass
class PlacePlan6D:
    """Validated 6-DoF placement trajectory plan in `base_link`."""

    place_pose: Pose3D
    approach_pose: Pose3D
    approach_waypoints: list[Pose3D]
    retreat_backoff_pose: Pose3D | None
    retract_pose: Pose3D
    approach_axis_base: list[float]
    retreat_axis_base: list[float]
    surface_normal_base: list[float]
    require_orientation: bool
    used_t_ee_obj: bool
    score: float
    diagnostics: dict[str, Any]


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(arr))
    if n < 1e-9 or not np.isfinite(arr).all():
        return np.asarray(fallback, dtype=np.float64).copy()
    return arr / n


def _frame_from_z_and_yaw(z_axis: np.ndarray, yaw_rad: float) -> np.ndarray:
    z_u = _unit(z_axis, np.array([0.0, 0.0, 1.0]))
    ref = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0], dtype=np.float64)
    x_proj = ref - float(np.dot(ref, z_u)) * z_u
    if float(np.linalg.norm(x_proj)) < 1e-5:
        alt = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_proj = alt - float(np.dot(alt, z_u)) * z_u
    x_u = x_proj / float(np.linalg.norm(x_proj))
    y_u = _unit(np.cross(z_u, x_u), np.array([0.0, 1.0, 0.0]))
    return np.column_stack([x_u, y_u, z_u])


def _invert_se3(t: np.ndarray) -> np.ndarray:
    r = t[:3, :3]
    p = t[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = r.T
    inv[:3, 3] = -(r.T @ p)
    return inv


def _pose_from_se3(
    t: np.ndarray,
    *,
    calibration_version: str | None,
    source: str = "rgbd_place_6d",
) -> Pose3D:
    rpy = rotmat_to_rpy(t[:3, :3])
    return Pose3D(
        x=round(float(t[0, 3]), 5),
        y=round(float(t[1, 3]), 5),
        z=round(float(t[2, 3]), 5),
        roll=round(float(rpy[0]), 6),
        pitch=round(float(rpy[1]), 6),
        yaw=round(float(rpy[2]), 6),
        frame_id="base_link",
        unit="m",
        source=source,
        calibration_version=calibration_version,
    )


def _clamp_pose(pose: Pose3D, bounds: Any | None, *, floor_z_m: float) -> Pose3D:
    z = max(float(floor_z_m), float(pose.z))
    if bounds is None:
        return pose.model_copy(update={"z": round(z, 5)})
    eff_z = min(float(bounds.z_min), float(floor_z_m))
    return pose.model_copy(
        update={
            "x": round(max(float(bounds.x_min), min(float(bounds.x_max), float(pose.x))), 5),
            "y": round(max(float(bounds.y_min), min(float(bounds.y_max), float(pose.y))), 5),
            "z": round(max(eff_z, min(float(bounds.z_max), z)), 5),
        }
    )


def _build_cartesian_waypoints(
    start_pose: Pose3D,
    end_pose: Pose3D,
    *,
    max_step_m: float = 0.018,
) -> list[Pose3D]:
    raw_wps = interpolate_cartesian_se3(
        [start_pose.x, start_pose.y, start_pose.z],
        [start_pose.roll, start_pose.pitch, start_pose.yaw],
        [end_pose.x, end_pose.y, end_pose.z],
        [end_pose.roll, end_pose.pitch, end_pose.yaw],
        max_step_m=max_step_m,
        include_start=False,
    )
    return [
        end_pose.model_copy(
            update={
                "x": round(xyz[0], 5),
                "y": round(xyz[1], 5),
                "z": round(xyz[2], 5),
                "roll": round(rpy[0], 6),
                "pitch": round(rpy[1], 6),
                "yaw": round(rpy[2], 6),
            }
        )
        for xyz, rpy in raw_wps
    ]


def _yaw_candidates_for_symmetry(
    base_yaw: float,
    symmetry: str,
    *,
    has_explicit_yaw: bool,
) -> list[float]:
    if symmetry == "axial_continuous":
        return [base_yaw + math.radians(deg) for deg in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180)]
    if symmetry == "axial_90":
        return [base_yaw + math.radians(deg) for deg in (0, 90, -90, 180)]
    if symmetry == "axial_180":
        if has_explicit_yaw:
            return [base_yaw, base_yaw + math.pi]
        return [base_yaw + math.radians(deg) for deg in (0, 180, 45, -45, 90, -90, 135, -135)]
    return [base_yaw]


def compute_coupled_ee_place_se3(
    target_surface_xyz: np.ndarray,
    surface_normal: np.ndarray,
    yaw_rad: float,
    t_ee_obj: np.ndarray,
    *,
    release_clearance_m: float = 0.008,
) -> np.ndarray:
    """Compute exact 6-DoF end-effector placement matrix `T_base_ee^place = T_base_obj^place @ inv(T_ee_obj)`.

    Places the held object's resting bottom-center at `target_surface_xyz + release_clearance * surface_normal`
    with its canonical `+Z_obj` aligned to `surface_normal`.
    """
    n_u = _unit(surface_normal, np.array([0.0, 0.0, 1.0]))
    r_bo_place = _frame_from_z_and_yaw(n_u, yaw_rad)
    p_bo_place = np.asarray(target_surface_xyz, dtype=np.float64).reshape(3) + float(release_clearance_m) * n_u
    t_bo_place = np.eye(4, dtype=np.float64)
    t_bo_place[:3, :3] = r_bo_place
    t_bo_place[:3, 3] = p_bo_place
    return t_bo_place @ _invert_se3(np.asarray(t_ee_obj, dtype=np.float64).reshape(4, 4))


def plan_6dof_placement(
    *,
    placement_mode: str,
    surface_pose: Pose3D,
    surface_frame: SurfaceFrame3D | None = None,
    held_object: HeldObjectFrame | None = None,
    surface_normal_override: list[float] | None = None,
    insertion_axis_override: list[float] | None = None,
    approach_axis_override: list[float] | None = None,
    retreat_axis_override: list[float] | None = None,
    object_height_m: float = 0.04,
    object_length_m: float | None = None,
    grasp_offset_from_bottom_m: float | None = None,
    upright_lower_overhang_m: float | None = None,
    insert_depth_m: float = 0.025,
    flip_vertical_end: bool = False,
    approach_distance_m: float = 0.08,
    release_clearance_m: float = 0.008,
    retreat_backoff_m: float = 0.07,
    retract_height_m: float = 0.10,
    cartesian_step_m: float = 0.018,
    floor_z_m: float = 0.005,
    pts_env: np.ndarray | None = None,
    bounds: Any | None = None,
    keep_out_zones: list[Any] | None = None,
    wrist_camera_mounted: bool = True,
    calibration_version: str | None = None,
    solve_ik_fn: SolveIkFn | None = None,
    has_explicit_target_yaw: bool = False,
) -> tuple[PlacePlan6D | None, str]:
    """Plan a collision-checked, B601 6-DoF IK-validated placement trajectory in `base_link`."""
    col = B601GripperCollisionModel()
    surf_xyz = np.array([surface_pose.x, surface_pose.y, surface_pose.z], dtype=np.float64)
    radial_yaw = math.atan2(float(surf_xyz[1]), float(surf_xyz[0])) if math.hypot(surf_xyz[0], surf_xyz[1]) > 1e-4 else 0.0

    # Resolve target surface normal
    if surface_normal_override is not None and len(surface_normal_override) == 3:
        n_surf = _unit(np.asarray(surface_normal_override, dtype=np.float64), np.array([0.0, 0.0, 1.0]))
    elif surface_frame is not None:
        n_surf = _unit(np.asarray(surface_frame.normal_base, dtype=np.float64), np.array([0.0, 0.0, 1.0]))
    else:
        n_surf = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if float(n_surf[2]) < 0.0:
        n_surf = -n_surf

    def _validate_candidate(
        t_ee: np.ndarray,
        app_axis: np.ndarray,
        ret_backoff_axis: np.ndarray | None,
        *,
        jaw_w: float,
        used_t_ee_obj: bool,
        min_ee_z: float,
    ) -> tuple[PlacePlan6D | None, str]:
        p_raw = _pose_from_se3(t_ee, calibration_version=calibration_version)
        p_place = _clamp_pose(p_raw, bounds, floor_z_m=min_ee_z)
        pos_p = np.array([p_place.x, p_place.y, p_place.z], dtype=np.float64)
        rot_p = _rpy_to_rotmat(p_place.roll, p_place.pitch, p_place.yaw)
        a_u = _unit(app_axis, rot_p[:, 0])

        ok_col, clear_s, col_reason = col.check_candidate(
            pos_p,
            rot_p,
            jaw_width_m=jaw_w,
            approach_distance_m=approach_distance_m,
            pts_env=pts_env,
            floor_z_m=floor_z_m,
            keep_out_zones=keep_out_zones,
            wrist_camera_mounted=wrist_camera_mounted,
        )
        if not ok_col:
            return None, col_reason

        app_d = max(0.03, float(approach_distance_m))
        p_app = _clamp_pose(
            p_place.model_copy(
                update={
                    "x": round(p_place.x - app_d * float(a_u[0]), 5),
                    "y": round(p_place.y - app_d * float(a_u[1]), 5),
                    "z": round(p_place.z - app_d * float(a_u[2]), 5),
                }
            ),
            bounds,
            floor_z_m=floor_z_m,
        )
        wps = _build_cartesian_waypoints(p_app, p_place, max_step_m=cartesian_step_m)

        ik_q = 0.85
        if solve_ik_fn is not None:
            ok_a, _qa, q_a = solve_ik_fn(p_app)
            if not ok_a:
                return None, "approach_ik_unreachable"
            ok_p, _qp, q_p = solve_ik_fn(p_place)
            if not ok_p:
                return None, "place_ik_unreachable"
            # Verify midpoint of insertion/approach corridor to prevent wrist flips
            if len(wps) >= 2:
                ok_m, _qm, _ = solve_ik_fn(wps[len(wps) // 2])
                if not ok_m:
                    return None, "corridor_midpoint_ik_unreachable"
            ik_q = 0.55 * float(q_p) + 0.45 * float(q_a)

        backoff_pose: Pose3D | None = None
        if ret_backoff_axis is not None:
            r_u = _unit(ret_backoff_axis, -rot_p[:, 0])
            bo_d = max(0.03, float(retreat_backoff_m))
            backoff_pose = _clamp_pose(
                p_place.model_copy(
                    update={
                        "x": round(p_place.x + bo_d * float(r_u[0]), 5),
                        "y": round(p_place.y + bo_d * float(r_u[1]), 5),
                        "z": round(p_place.z + bo_d * float(r_u[2]), 5),
                    }
                ),
                bounds,
                floor_z_m=floor_z_m,
            )
            retract_base = backoff_pose
            ret_axis_out = [round(float(v), 5) for v in r_u]
        else:
            retract_base = p_place
            ret_axis_out = [round(float(v), 5) for v in (-a_u)]

        retract_pose = _clamp_pose(
            retract_base.model_copy(
                update={
                    "x": round(retract_base.x + (0.0 if ret_backoff_axis is not None else float(retract_height_m) * float(-a_u[0])), 5),
                    "y": round(retract_base.y + (0.0 if ret_backoff_axis is not None else float(retract_height_m) * float(-a_u[1])), 5),
                    "z": round(retract_base.z + (min(float(retract_height_m), 0.08) if ret_backoff_axis is not None else max(0.04, float(retract_height_m) * float(-a_u[2]))), 5),
                }
            ),
            bounds,
            floor_z_m=floor_z_m,
        )
        cam_up_bonus = 0.08 if float(rot_p[2, 2]) >= -0.05 else -0.10
        score = round(0.48 * clear_s + 0.44 * ik_q + cam_up_bonus, 4)
        return (
            PlacePlan6D(
                place_pose=p_place,
                approach_pose=p_app,
                approach_waypoints=wps,
                retreat_backoff_pose=backoff_pose,
                retract_pose=retract_pose,
                approach_axis_base=[round(float(v), 5) for v in a_u],
                retreat_axis_base=ret_axis_out,
                surface_normal_base=[round(float(v), 5) for v in n_surf],
                require_orientation=True,
                used_t_ee_obj=used_t_ee_obj,
                score=score,
                diagnostics={
                    "clearance": round(clear_s, 4),
                    "ik_quality": round(ik_q, 4),
                    "pitch_deg": round(pose_pitch_deg_from_rotmat(rot_p), 2),
                    "wrist_camera_up": bool(float(rot_p[2, 2]) >= -0.05),
                },
            ),
            "OK",
        )

    # Mode 1: Explicit 6-DoF placement pose (`pose_6dof`)
    if placement_mode == "pose_6dof":
        r_exp = _rpy_to_rotmat(surface_pose.roll, surface_pose.pitch, surface_pose.yaw)
        t_exp = np.eye(4, dtype=np.float64)
        t_exp[:3, :3] = r_exp
        t_exp[:3, 3] = surf_xyz
        app_a = (
            _unit(np.asarray(approach_axis_override, dtype=np.float64), r_exp[:, 0])
            if approach_axis_override is not None and len(approach_axis_override) == 3
            else r_exp[:, 0]
        )
        ret_a = (
            _unit(np.asarray(retreat_axis_override, dtype=np.float64), -r_exp[:, 0])
            if retreat_axis_override is not None and len(retreat_axis_override) == 3
            else (-r_exp[:, 0] if pose_pitch_deg_from_rotmat(r_exp) < 60.0 else None)
        )
        plan, reason = _validate_candidate(
            t_exp,
            app_a,
            ret_a,
            jaw_w=float(held_object.object_dimensions_m[1] if held_object and len(held_object.object_dimensions_m) >= 2 else 0.04),
            used_t_ee_obj=False,
            min_ee_z=floor_z_m,
        )
        if plan is None:
            return None, f"显式 6-DoF 放置位姿不可行：{reason}"
        return plan, "OK"

    # Mode 2: Arbitrary tilted coaxial insertion (`insert_along_axis`)
    if placement_mode == "insert_along_axis":
        if insertion_axis_override is not None and len(insertion_axis_override) == 3:
            a_in = _unit(np.asarray(insertion_axis_override, dtype=np.float64), np.array([0.0, 0.0, -1.0]))
        elif surface_frame is not None and surface_frame.axis_base is not None:
            a_in = _unit(np.asarray(surface_frame.axis_base, dtype=np.float64), -n_surf)
        else:
            a_in = -n_surf
        # Ensure insertion goes downward/inward (not upward out of the desk)
        if float(a_in[2]) > 0.15:
            a_in = -a_in

        if upright_lower_overhang_m is not None:
            overhang = float(upright_lower_overhang_m)
        elif object_length_m is not None:
            overhang = 0.5 * float(object_length_m)
        elif held_object is not None and len(held_object.object_dimensions_m) >= 1:
            overhang = 0.5 * float(max(held_object.object_dimensions_m))
        else:
            overhang = max(0.045, 0.5 * float(object_height_m))

        # Object axis aligned with `a_in`; `+Z_end` points outward (-a_in) unless flipped
        z_end_des = a_in if flip_vertical_end else (-a_in)
        # Keep gripper fingers >= 2.5cm outside rim along `-a_in` AND tip above cavity bottom
        dist_out_from_rim = max(0.025, overhang - float(insert_depth_m))
        if surface_frame is not None and surface_frame.cavity_bottom_z_m is not None:
            cav_floor = max(0.015, float(surface_frame.cavity_bottom_z_m) + 0.012)
            # Ensure tcp_z + overhang * a_in[2] >= cav_floor
            if float(a_in[2]) < -0.2:
                min_out_for_floor = (cav_floor - float(surf_xyz[2]) - overhang * float(a_in[2])) / max(0.2, -float(a_in[2]))
                dist_out_from_rim = max(dist_out_from_rim, min_out_for_floor)

        best_plan: PlacePlan6D | None = None
        last_reason = "no_candidate"
        for extra_out in (0.0, 0.010, 0.020):
            tcp_pos = surf_xyz - (dist_out_from_rim + extra_out) * a_in
            for az_off_deg in (0.0, 25.0, -25.0, 50.0, -50.0, 75.0, -75.0):
                az = radial_yaw + math.radians(az_off_deg)
                x_hint = np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64)
                x_proj = x_hint - float(np.dot(x_hint, z_end_des)) * z_end_des
                if float(np.linalg.norm(x_proj)) < 1e-4:
                    continue
                x_u = x_proj / float(np.linalg.norm(x_proj))
                y_u = _unit(np.cross(z_end_des, x_u), np.array([0.0, 1.0, 0.0]))
                r_ins = np.column_stack([x_u, y_u, z_end_des])
                t_ins = np.eye(4, dtype=np.float64)
                t_ins[:3, :3] = r_ins
                t_ins[:3, 3] = tcp_pos
                plan, reason = _validate_candidate(
                    t_ins,
                    a_in,  # approach strictly along insertion axis!
                    -x_u,  # back off perpendicular to tube along -X_end after opening jaws!
                    jaw_w=0.035,
                    used_t_ee_obj=False,
                    min_ee_z=max(floor_z_m, 0.018),
                )
                if plan is not None and (best_plan is None or plan.score > best_plan.score):
                    best_plan = plan
                elif plan is None:
                    last_reason = reason
            if best_plan is not None:
                break
        if best_plan is None:
            return None, f"斜向同轴插孔（insert_along_axis）未找到可达无碰撞位姿：{last_reason}"
        return best_plan, "OK"

    # Mode 3: Coupled SE(3) Placement (`align_surface`, `side_place`, or coupled `on_top`/`inside`)
    jaw_w = (
        float(held_object.object_dimensions_m[1])
        if held_object is not None and len(held_object.object_dimensions_m) >= 2
        else 0.04
    )
    grasp_to_bot = (
        float(grasp_offset_from_bottom_m)
        if grasp_offset_from_bottom_m is not None
        else (
            float(held_object.grasp_offset_from_bottom_m)
            if held_object is not None
            else 0.5 * float(object_height_m)
        )
    )

    best_plan = None
    last_reason = "no_candidate"

    if held_object is not None and held_object.t_ee_obj_4x4 is not None:
        t_ee_obj = np.asarray(held_object.t_ee_obj_4x4, dtype=np.float64).reshape(4, 4)
        base_yaw = float(surface_pose.yaw) if has_explicit_target_yaw else radial_yaw
        yaws = _yaw_candidates_for_symmetry(
            base_yaw, held_object.symmetry, has_explicit_yaw=has_explicit_target_yaw
        )
        for cand_yaw in yaws:
            t_ee = compute_coupled_ee_place_se3(
                surf_xyz,
                n_surf,
                cand_yaw,
                t_ee_obj,
                release_clearance_m=release_clearance_m,
            )
            r_ee = t_ee[:3, :3]
            pitch_deg = pose_pitch_deg_from_rotmat(r_ee)
            # Determine natural collision-free approach & retreat axis:
            # - `side_place` or shallow side-held grip (`pitch < 45°`): approach along +X_end (or tilted slightly down), back out along -X_end!
            # - `align_surface` / steep grip: approach along -n_surf (straight onto the tilted plane!), retreat along +n_surf (or -X_end if oblique).
            if approach_axis_override is not None and len(approach_axis_override) == 3:
                app_a = _unit(np.asarray(approach_axis_override, dtype=np.float64), -n_surf)
            elif placement_mode == "side_place" or pitch_deg < 45.0:
                app_a = _unit(0.85 * r_ee[:, 0] + 0.30 * (-n_surf), r_ee[:, 0])
            else:
                app_a = -n_surf

            if retreat_axis_override is not None and len(retreat_axis_override) == 3:
                ret_a: np.ndarray | None = _unit(np.asarray(retreat_axis_override, dtype=np.float64), -r_ee[:, 0])
            elif placement_mode == "side_place" or pitch_deg < 55.0:
                ret_a = -r_ee[:, 0]
            else:
                ret_a = None

            plan, reason = _validate_candidate(
                t_ee,
                app_a,
                ret_a,
                jaw_w=jaw_w,
                used_t_ee_obj=True,
                min_ee_z=max(floor_z_m, float(surf_xyz[2]) + 0.005),
            )
            if plan is not None and (best_plan is None or plan.score > best_plan.score):
                best_plan = plan
            elif plan is None:
                last_reason = reason
    else:
        # Uncoupled fallback when `held_object_frame` was not passed:
        # - `align_surface`: align top-down gripper `-X_end` with `n_surf`
        # - `side_place`: horizontal / low-oblique lateral placement searching azimuth cone
        if placement_mode == "side_place":
            z_rel = float(surf_xyz[2]) + grasp_to_bot + float(release_clearance_m)
            for p_deg in (0.0, 15.0, 30.0):
                pr = math.radians(p_deg)
                for az_off in (0.0, 25.0, -25.0, 50.0, -50.0, 75.0, -75.0):
                    az = radial_yaw + math.radians(az_off)
                    x_app = np.array([math.cos(pr) * math.cos(az), math.cos(pr) * math.sin(az), -math.sin(pr)])
                    y_h = np.array([-math.sin(az), math.cos(az), 0.0])
                    r_sp = build_end_link_rotmat(x_app, y_h)
                    t_sp = np.eye(4, dtype=np.float64)
                    t_sp[:3, :3] = r_sp
                    t_sp[:3, 3] = [surf_xyz[0], surf_xyz[1], z_rel]
                    plan, reason = _validate_candidate(
                        t_sp,
                        _unit(0.90 * x_app + 0.20 * (-n_surf), x_app),
                        -x_app,
                        jaw_w=jaw_w,
                        used_t_ee_obj=False,
                        min_ee_z=max(floor_z_m, float(surf_xyz[2]) + 0.012),
                    )
                    if plan is not None and (best_plan is None or plan.score > best_plan.score):
                        best_plan = plan
                    elif plan is None:
                        last_reason = reason
                if best_plan is not None:
                    break
        else:
            # `align_surface` assuming standard top-down grasp: align `+X_end` with `-n_surf`
            tcp_pos = surf_xyz + (grasp_to_bot + float(release_clearance_m)) * n_surf
            base_yaw = float(surface_pose.yaw) if has_explicit_target_yaw else radial_yaw
            for yaw_off_deg in (0.0, 180.0, 45.0, -45.0, 90.0, -90.0):
                az = base_yaw + math.radians(yaw_off_deg)
                y_hint = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64)
                r_as = build_end_link_rotmat(-n_surf, y_hint)
                t_as = np.eye(4, dtype=np.float64)
                t_as[:3, :3] = r_as
                t_as[:3, 3] = tcp_pos
                plan, reason = _validate_candidate(
                    t_as,
                    -n_surf,
                    None,
                    jaw_w=jaw_w,
                    used_t_ee_obj=False,
                    min_ee_z=max(floor_z_m, float(surf_xyz[2]) + 0.008),
                )
                if plan is not None and (best_plan is None or plan.score > best_plan.score):
                    best_plan = plan
                elif plan is None:
                    last_reason = reason

    if best_plan is None:
        return None, f"6-DoF 放置（{placement_mode}）未找到可达无碰撞方案：{last_reason}"
    return best_plan, "OK"


def make_coupled_place_checker(
    place_target_hint: dict[str, Any],
    *,
    object_dimensions_m: list[float],
    symmetry: str,
    solve_ik_fn: SolveIkFn | None,
    bounds: Any | None = None,
    keep_out_zones: list[Any] | None = None,
    wrist_camera_mounted: bool = True,
    floor_z_m: float = 0.005,
    calibration_version: str | None = None,
) -> CoupledPlaceCheckFn:
    """Build a callback for `rank_and_filter_6d_grasps` that rejects grasps whose induced placement pose is unreachable."""
    surf_pose = Pose3D(
        x=float(place_target_hint["x"]),
        y=float(place_target_hint["y"]),
        z=float(place_target_hint["z"]),
        roll=float(place_target_hint.get("roll", 0.0)),
        pitch=float(place_target_hint.get("pitch", 0.0)),
        yaw=float(place_target_hint.get("yaw", 0.0)),
        frame_id="base_link",
        unit="m",
        calibration_version=calibration_version,
    )
    pmode = str(place_target_hint.get("placement_mode") or "align_surface")
    n_override = place_target_hint.get("surface_normal_base")
    ins_override = place_target_hint.get("insertion_axis_base")

    def _check(cand: GraspCandidate6D, t_ee_obj: np.ndarray) -> tuple[bool, float]:
        held = HeldObjectFrame(
            t_ee_obj_4x4=t_ee_obj.tolist(),
            object_dimensions_m=list(object_dimensions_m),
            symmetry=symmetry,  # type: ignore[arg-type]
            grasp_offset_from_bottom_m=max(0.01, float(abs(t_ee_obj[2, 3]))),
        )
        plan, _reason = plan_6dof_placement(
            placement_mode=pmode,
            surface_pose=surf_pose,
            held_object=held,
            surface_normal_override=n_override,
            insertion_axis_override=ins_override,
            floor_z_m=floor_z_m,
            bounds=bounds,
            keep_out_zones=keep_out_zones,
            wrist_camera_mounted=wrist_camera_mounted,
            calibration_version=calibration_version,
            solve_ik_fn=solve_ik_fn,
            has_explicit_target_yaw=place_target_hint.get("yaw") is not None,
        )
        if plan is None:
            return False, 0.0
        return True, float(plan.score)

    return _check


__all__ = [
    "PlacePlan6D",
    "compute_coupled_ee_place_se3",
    "make_coupled_place_checker",
    "plan_6dof_placement",
]

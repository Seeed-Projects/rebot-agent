"""Concrete RGB-D 3D placement backend (`rgbd_place_3d`) for placing a held object onto
or inside a specified box/container/zone.

Routes every arm and gripper motion strictly through `GuardedRgbdGraspIO` ->
`SafetySupervisor.execute_guarded_motion()` (Hard Invariant #2).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any

from rebot_agent.core.config import RgbdGraspConfig
from rebot_agent.manipulation.models import PlaceOutcome, RgbdPlaceRequest
from rebot_agent.manipulation.rgbd_perception import LocalizedObject3D, localize_target_in_rgbd
from rebot_agent.world.models import Pose3D

logger = logging.getLogger("rebot_agent.manipulation.rgbd_place")

IDLE_HOME_GRIPPER_OPEN_RATIO = 0.20
IDLE_HOME_GRIPPER_TORQUE_NM = 0.40


def _ee_top_down_heading_yaw(pose: Pose3D) -> float:
    """Return gimbal-lock-free horizontal heading (rad) of `+Z_end` in base_link XY."""
    cr, sr = math.cos(float(pose.roll)), math.sin(float(pose.roll))
    sp = math.sin(float(pose.pitch))
    cy, sy = math.cos(float(pose.yaw)), math.sin(float(pose.yaw))
    zx = cy * sp * cr + sy * sr
    zy = sy * sp * cr - cy * sr
    if math.hypot(zx, zy) >= 0.20:
        return float(math.atan2(zy, zx))
    return float(pose.yaw)


def _nearest_equivalent_yaw(
    target_yaw: float,
    reference_yaw: float,
    *,
    symmetry_step_rad: float = math.pi,
) -> float:
    """Wrap `target_yaw` by multiples of `symmetry_step_rad` to the equivalent angle closest to `reference_yaw`."""
    step = max(0.1, float(symmetry_step_rad))
    k = round((reference_yaw - target_yaw) / step)
    cand = target_yaw + k * step
    while cand > math.pi:
        cand -= 2.0 * math.pi
    while cand < -math.pi:
        cand += 2.0 * math.pi
    return float(cand)


def _clamp_pose_to_workspace(pose: Pose3D, bounds: Any | None, *, floor_z_m: float) -> Pose3D:
    z = max(float(floor_z_m), float(pose.z))
    if bounds is None:
        return pose.model_copy(update={"z": round(z, 5)})
    eff_z_min = min(float(bounds.z_min), float(floor_z_m))
    return pose.model_copy(
        update={
            "x": round(max(float(bounds.x_min), min(float(bounds.x_max), float(pose.x))), 5),
            "y": round(max(float(bounds.y_min), min(float(bounds.y_max), float(pose.y))), 5),
            "z": round(max(eff_z_min, min(float(bounds.z_max), z)), 5),
        }
    )


class Rgbd3DPlaceBackend:
    """Collision-safe top-down 3D placement engine (`on_top` of a box or `inside` a container)."""

    name = "rgbd_place_3d"

    def __init__(
        self,
        config: RgbdGraspConfig,
        *,
        detector: Any = None,
        segmenter: Any = None,
    ) -> None:
        self.config = config
        self.detector = detector
        self.segmenter = segmenter

    def _fail(
        self,
        error_code: str,
        reason: str,
        message: str,
        *,
        steps: int = 0,
        first_motion_at: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> PlaceOutcome:
        return PlaceOutcome(
            ok=False,
            error_code=error_code,
            termination_reason=reason,
            message=message,
            backend_used=self.name,
            steps_executed=steps,
            released=False,
            first_motion_at=first_motion_at,
            metadata=dict(metadata or {}),
        )

    def execute(
        self,
        req: RgbdPlaceRequest,
        io: Any,
        cancel_event: threading.Event,
    ) -> PlaceOutcome:
        steps = 0
        first_motion_at: float | None = None
        calib = io.calibration_transform()
        bounds = io.workspace_bounds() if hasattr(io, "workspace_bounds") else None
        active_mount_mode = str(
            getattr(io, "mount_mode", None) or calib.hand_eye_mode or self.config.mount_mode or "eye_to_hand"
        )
        if active_mount_mode == "auto":
            active_mount_mode = calib.hand_eye_mode or "eye_to_hand"
        is_eye_in_hand = active_mount_mode == "eye_in_hand"

        if cancel_event.is_set():
            return self._fail("CANCELLED", "cancelled", "放置已在开始前取消。")

        # 1. Verify gripper actually holds an object before physical placement
        if not req.dry_run:
            tel = io.read_telemetry()
            if not tel.is_holding_detected:
                return self._fail(
                    "PRECONDITION_FAILED",
                    "gripper_not_holding",
                    "夹爪当前未检测到已夹持物体，无法执行放置动作。",
                )

        # 2. Resolve destination top-surface 3D pose in base_link
        localized: LocalizedObject3D | None = None
        surface_pose: Pose3D | None = None
        dest_label = ""

        if req.target_pose_base is not None:
            raw = req.target_pose_base
            surface_pose = Pose3D(
                x=float(raw["x"]),
                y=float(raw["y"]),
                z=float(raw["z"]),
                roll=float(raw.get("roll", 0.0)),
                pitch=float(raw.get("pitch", math.pi / 2.0)),
                yaw=float(raw.get("yaw", 0.0)),
                frame_id=str(raw.get("frame_id") or "base_link"),
                unit=str(raw.get("unit") or "m"),
                source=str(raw.get("source") or "rgbd_camera"),
                calibration_version=raw.get("calibration_version") or calib.version,
            )
            dest_label = (req.target.label if req.target and req.target.label else "") or "目标位置"
        elif req.target_zone:
            zc = io.resolve_zone_center(req.target_zone)
            if zc is None:
                return self._fail(
                    "INVALID_PARAMS",
                    "unknown_zone",
                    f"未找到桌面区域 '{req.target_zone}'。",
                )
            surface_pose = zc.model_copy(update={"roll": 0.0, "pitch": math.pi / 2.0, "yaw": 0.0})
            dest_label = req.target_zone
        elif req.target is not None:
            if req.move_to_obs_first and not req.dry_run:
                preset = (
                    self.config.obs_preset_eye_in_hand
                    if is_eye_in_hand
                    else self.config.obs_preset_eye_to_hand
                )
                ok, code, msg, f_ts = io.move_to_preset(preset, speed_scale=req.speed_scale)
                first_motion_at = first_motion_at or f_ts
                steps += 1
                if not ok:
                    return self._fail(code, "obs_move_failed", f"移动至观察位 '{preset}' 失败：{msg}", steps=steps, first_motion_at=first_motion_at)
                if cancel_event.wait(0.15):
                    return self._fail("CANCELLED", "cancelled", "放置已取消。", steps=steps, first_motion_at=first_motion_at)

            frame = io.read_rgbd(timeout_s=0.6)
            if frame is None:
                return self._fail(
                    "HARDWARE_ERROR",
                    "no_rgbd_frame",
                    "未能从深度相机获取到有效 RGB-D 帧，无法定位放置目标。",
                    steps=steps,
                    first_motion_at=first_motion_at,
                )
            arm_state = io.read_arm_state()
            try:
                localized, _mask = localize_target_in_rgbd(
                    frame,
                    req.target,
                    arm_state=arm_state,
                    calibration=calib,
                    detector=self.detector,
                    segmenter=self.segmenter,
                    min_depth_m=self.config.min_depth_m,
                    max_depth_m=self.config.max_depth_m,
                    floor_z_m=self.config.floor_z_m,
                )
            except Exception as exc:
                return self._fail(
                    "OBJECT_NOT_FOUND",
                    "destination_not_found",
                    f"未能定位放置目标：{exc}",
                    steps=steps,
                    first_motion_at=first_motion_at,
                )
            raw_top = localized.place_top_pose_base
            surface_pose = Pose3D(
                x=float(raw_top["x"]),
                y=float(raw_top["y"]),
                z=float(raw_top["z"]),
                roll=0.0,
                pitch=math.pi / 2.0,
                yaw=float(raw_top.get("yaw", 0.0)),
                frame_id="base_link",
                unit="m",
                source="rgbd_camera",
                calibration_version=calib.version,
            )
            dest_label = localized.label or (req.target.label or "目标盒子")
        else:
            return self._fail(
                "INVALID_PARAMS",
                "missing_destination",
                "放置需要提供 target_query、bbox_norm/point_norm、target_pose_base 或 target_zone。",
            )

        # 3. Compute safe release pose height and orientation (top-down OR vertical reorientation)
        is_vertical_mode = req.placement_mode in ("insert_vertical", "stand_upright")
        grasp_to_bottom = (
            float(req.grasp_offset_from_bottom_m)
            if req.grasp_offset_from_bottom_m is not None
            else 0.5 * float(req.object_height_m)
        )
        cur_ee = io.read_arm_state().ee_pose
        require_orientation = False
        retreat_backoff_pose: Pose3D | None = None
        lower_overhang_m = grasp_to_bottom

        if is_vertical_mode:
            # Horizontal side-hold (`pitch = 0`) rotates `+Z_end` (the held object's long axis from
            # top-down grasp) strictly vertical: `+Z_end = [0, 0, +1]` (roll=0) or `[0, 0, -1]` (roll=3.10).
            if req.upright_lower_overhang_m is not None:
                lower_overhang_m = float(req.upright_lower_overhang_m)
            elif req.object_length_m is not None:
                lower_overhang_m = 0.5 * float(req.object_length_m)
            elif req.grasp_offset_from_bottom_m is not None and float(req.grasp_offset_from_bottom_m) >= 0.025:
                lower_overhang_m = float(req.grasp_offset_from_bottom_m)
            else:
                lower_overhang_m = max(0.5 * float(req.object_height_m), 0.045)

            grasp_to_bottom = lower_overhang_m
            target_roll = 3.10 if req.flip_vertical_end else 0.0
            target_pitch = 0.0
            radial_yaw = (
                math.atan2(float(surface_pose.y), float(surface_pose.x))
                if (abs(float(surface_pose.x)) + abs(float(surface_pose.y))) > 1e-4
                else 0.0
            )
            yaw_offsets_deg = (0.0, 25.0, -25.0, 45.0, -45.0, 60.0, -60.0, 75.0, -75.0)

            if req.placement_mode == "insert_vertical":
                # Horizontal B601 jaws extend ~1.8-2.0cm below end_link; keep >= 2.5cm above rim
                # AND keep the hanging tube bottom >= 1.5cm above cavity bottom / desk floor!
                min_finger_above_rim_m = 0.025
                raw_cavity_bottom = (
                    (req.target_pose_base or {}).get("cavity_bottom_z_m")
                    if req.target_pose_base is not None
                    else (localized.cavity_bottom_z_m if localized is not None else None)
                )
                cavity_floor_z = (
                    max(0.015, float(raw_cavity_bottom) + 0.012)
                    if raw_cavity_bottom is not None
                    else 0.018
                )
                min_tip_safe_ee_z = cavity_floor_z + lower_overhang_m
                base_z_release = max(
                    float(surface_pose.z) + min_finger_above_rim_m,
                    min_tip_safe_ee_z,
                    float(surface_pose.z) + lower_overhang_m - float(req.insert_depth_m),
                )
                max_z_release = max(base_z_release, float(surface_pose.z) + lower_overhang_m + 0.005)
                z_candidates = [base_z_release]
                z_step = base_z_release + 0.010
                while z_step <= max_z_release + 1e-6:
                    z_candidates.append(round(z_step, 5))
                    z_step += 0.010
                approach_clear = max(0.030, min(float(req.approach_offset_z_m), 0.065))
                z_approach_floor = float(surface_pose.z) + lower_overhang_m + approach_clear
            else:
                # stand_upright: set bottom end gently onto desk / box top surface
                base_z_release = float(surface_pose.z) + lower_overhang_m + float(req.release_clearance_m)
                z_candidates = [base_z_release]
                z_approach_floor = base_z_release + max(0.055, float(req.approach_offset_z_m))

            check_reachable = getattr(io, "check_pose_reachable", None)
            chosen_plan: tuple[Pose3D, Pose3D, list[Pose3D], float] | None = None
            for z_rel_cand in z_candidates:
                z_app_cand = max(z_rel_cand + 0.045, z_approach_floor)
                for y_off_deg in yaw_offsets_deg:
                    cand_yaw = float(
                        math.atan2(
                            math.sin(radial_yaw + math.radians(y_off_deg)),
                            math.cos(radial_yaw + math.radians(y_off_deg)),
                        )
                    )
                    p_place_cand = _clamp_pose_to_workspace(
                        surface_pose.model_copy(
                            update={
                                "z": z_rel_cand,
                                "roll": target_roll,
                                "pitch": target_pitch,
                                "yaw": round(cand_yaw, 6),
                            }
                        ),
                        bounds,
                        floor_z_m=max(self.config.floor_z_m, float(surface_pose.z) + 0.010),
                    )
                    p_app_cand = _clamp_pose_to_workspace(
                        p_place_cand.model_copy(update={"z": z_app_cand}),
                        bounds,
                        floor_z_m=self.config.floor_z_m,
                    )
                    # Subdivide vertical descent into <= 2.0 cm Cartesian waypoints so joint-space
                    # interpolation never bows laterally (+7..9 mm bulge) and scrapes the hole rim!
                    dz_desc = max(0.0, float(p_app_cand.z) - float(p_place_cand.z))
                    n_seg = max(1, int(math.ceil(dz_desc / 0.020)))
                    desc_waypoints = [
                        p_place_cand.model_copy(
                            update={
                                "z": round(
                                    float(p_app_cand.z) - (dz_desc * float(i) / float(n_seg)),
                                    5,
                                )
                            }
                        )
                        for i in range(1, n_seg + 1)
                    ]
                    if callable(check_reachable):
                        if not check_reachable(p_app_cand, require_orientation=True):
                            continue
                        if not all(
                            check_reachable(wp, require_orientation=True) for wp in desc_waypoints
                        ):
                            continue
                    chosen_plan = (p_app_cand, p_place_cand, desc_waypoints, cand_yaw)
                    break
                if chosen_plan is not None:
                    break

            if chosen_plan is None:
                return self._fail(
                    "IK_UNREACHABLE",
                    "vertical_pose_unreachable",
                    (
                        f"目标「{dest_label}」({surface_pose.x:.3f}, {surface_pose.y:.3f}, {surface_pose.z:.3f})m "
                        f"在水平侧握垂直放置姿态（pitch=0°，悬垂 {lower_overhang_m * 100:.1f}cm）下超出 6-DoF 可达范围；"
                        "请将管架/放置位移至距基座 0.32–0.48m，或抓取时传入 grasp_along_axis_ratio=+0.25 靠上端抓握。"
                    ),
                    steps=steps,
                    first_motion_at=first_motion_at,
                )

            approach_pose, place_pose, descent_waypoints, chosen_yaw = chosen_plan
            surface_pose = surface_pose.model_copy(
                update={"roll": target_roll, "pitch": target_pitch, "yaw": round(chosen_yaw, 6)}
            )
            require_orientation = True

            # Horizontal backoff along `-X_end` after release so open jaws pull cleanly off the side
            # of a standing tube / bottle cap instead of dragging it upward!
            backoff_m = float(req.retreat_backoff_m)
            bx = float(place_pose.x) - backoff_m * math.cos(chosen_yaw)
            by = float(place_pose.y) - backoff_m * math.sin(chosen_yaw)
            retreat_backoff_pose = _clamp_pose_to_workspace(
                place_pose.model_copy(update={"x": round(bx, 5), "y": round(by, 5)}),
                bounds,
                floor_z_m=self.config.floor_z_m,
            )
            retract_pose = _clamp_pose_to_workspace(
                retreat_backoff_pose.model_copy(
                    update={"z": float(retreat_backoff_pose.z) + min(float(req.retract_height_m), 0.08)}
                ),
                bounds,
                floor_z_m=self.config.floor_z_m,
            )
        else:
            if req.placement_mode == "on_top":
                z_release = float(surface_pose.z) + grasp_to_bottom + float(req.release_clearance_m)
            else:
                # Inside an open container: release gently above interior bottom / rim clearance
                z_release = float(surface_pose.z) + float(req.release_clearance_m)

            # Determine safe rotational symmetry:
            # - 180 deg ALWAYS preserves exact alignment for rectangular / asymmetric objects.
            # - 90 deg ONLY when placing `on_top` of a nearly-square / circular footprint (`aspect <= 1.25`).
            sym_deg = 180
            if req.placement_mode == "on_top":
                raw_sym = (req.target_pose_base or {}).get("yaw_symmetry_deg")
                if raw_sym is not None:
                    sym_deg = 90 if float(raw_sym) <= 95.0 else 180
                elif localized is not None and len(localized.dimensions_m) >= 2:
                    d_max = max(float(localized.dimensions_m[0]), float(localized.dimensions_m[1]))
                    d_min = max(min(float(localized.dimensions_m[0]), float(localized.dimensions_m[1])), 1e-4)
                    if (d_max / d_min) <= 1.25:
                        sym_deg = 90

            opt_yaw = _nearest_equivalent_yaw(
                surface_pose.yaw,
                _ee_top_down_heading_yaw(cur_ee),
                symmetry_step_rad=math.radians(sym_deg),
            )
            surface_pose = surface_pose.model_copy(update={"yaw": round(opt_yaw, 6)})

            place_pose = _clamp_pose_to_workspace(
                surface_pose.model_copy(update={"z": z_release}),
                bounds,
                floor_z_m=max(self.config.floor_z_m, float(surface_pose.z) + 0.005),
            )
            approach_pose = _clamp_pose_to_workspace(
                place_pose.model_copy(update={"z": place_pose.z + float(req.approach_offset_z_m)}),
                bounds,
                floor_z_m=self.config.floor_z_m,
            )
            retract_pose = _clamp_pose_to_workspace(
                place_pose.model_copy(update={"z": place_pose.z + float(req.retract_height_m)}),
                bounds,
                floor_z_m=self.config.floor_z_m,
            )
            descent_waypoints = [place_pose]

        plan_meta: dict[str, Any] = {
            "destination_label": dest_label,
            "placement_mode": req.placement_mode,
            "vertical_reorientation": is_vertical_mode,
            "surface_pose_base": surface_pose.model_dump(),
            "place_pose_base": place_pose.model_dump(),
            "approach_pose_base": approach_pose.model_dump(),
            "retract_pose_base": retract_pose.model_dump(),
            "object_height_m": float(req.object_height_m),
            "object_length_m": float(req.object_length_m) if req.object_length_m is not None else None,
            "grasp_offset_from_bottom_m": round(grasp_to_bottom, 4),
            "upright_lower_overhang_m": round(lower_overhang_m, 4) if is_vertical_mode else None,
            "mount_mode": self.config.mount_mode,
            "calibration_version": calib.version,
            "calibration_source": calib.calibration_source,
        }
        if retreat_backoff_pose is not None:
            plan_meta["retreat_backoff_pose_base"] = retreat_backoff_pose.model_dump()
        if localized is not None:
            plan_meta["depth_stats"] = localized.depth_stats

        if req.dry_run:
            return PlaceOutcome(
                ok=True,
                error_code="OK",
                termination_reason="dry_run_completed",
                message=(
                    f"RGB-D 3D 放置试运行完成（目标「{dest_label}」释放位 "
                    f"({place_pose.x:.3f}, {place_pose.y:.3f}, {place_pose.z:.3f})m，未下发物理运动）。"
                ),
                backend_used=self.name,
                steps_executed=0,
                released=False,
                placed_pose=place_pose.model_dump(),
                metadata=plan_meta,
            )

        # 4. Lift vertically first ONLY if held object bottom lacks safe clearance above target surface
        #    or current EE is significantly below approach height; for vertical reorientation we ensure
        #    high-altitude clearance before rotating pitch 90 -> 0 so the hanging tip never sweeps the rack!
        cur_ee = io.read_arm_state().ee_pose
        if is_vertical_mode:
            z_flip_safe = max(
                float(approach_pose.z),
                float(surface_pose.z) + lower_overhang_m + 0.04,
                lower_overhang_m + 0.05,
            )
            needs_transit_lift = float(cur_ee.z) < z_flip_safe - 0.025
            transit_z = z_flip_safe
        else:
            held_bottom_clearance_m = (float(cur_ee.z) - grasp_to_bottom) - float(surface_pose.z)
            needs_transit_lift = (held_bottom_clearance_m < 0.045) or (float(cur_ee.z) < float(approach_pose.z) - 0.040)
            transit_z = float(approach_pose.z)
        if needs_transit_lift:
            # Preserve horizontal side-hold orientation if already holding upright; otherwise lift in top-down posture.
            lift_already_horizontal = is_vertical_mode and abs(float(cur_ee.pitch)) < 0.75
            transit_lift = _clamp_pose_to_workspace(
                cur_ee.model_copy(
                    update={
                        "z": transit_z,
                        "roll": float(cur_ee.roll) if lift_already_horizontal else 0.0,
                        "pitch": float(cur_ee.pitch) if lift_already_horizontal else math.pi / 2.0,
                        "calibration_version": calib.version,
                    }
                ),
                bounds,
                floor_z_m=self.config.floor_z_m,
            )
            ok, code, msg, f_ts = io.move_to_pose(
                transit_lift,
                speed_scale=req.speed_scale,
                requires_calibration_check=self.config.require_calibration,
            )
            first_motion_at = first_motion_at or f_ts
            steps += 1
            if not ok:
                return self._fail(code, "transit_lift_failed", f"放置前安全抬升失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        if cancel_event.is_set():
            return self._fail("CANCELLED", "cancelled", "放置已取消。", steps=steps, first_motion_at=first_motion_at)

        # 5. Move to approach pose above destination (strict 6-DoF when vertical reorientation is active)
        app_kwargs: dict[str, Any] = {
            "speed_scale": min(float(req.speed_scale), 0.45) if is_vertical_mode else req.speed_scale,
            "requires_calibration_check": self.config.require_calibration,
        }
        if require_orientation:
            app_kwargs["require_orientation"] = True
        ok, code, msg, f_ts = io.move_to_pose(approach_pose, **app_kwargs)
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            return self._fail(code, "approach_failed", f"移动至「{dest_label}」上方失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        if cancel_event.is_set():
            return self._fail("CANCELLED", "cancelled", "放置已取消。", steps=steps, first_motion_at=first_motion_at)

        # 6. Gentle pure vertical descent to safe release / insertion height
        #    For vertical modes, steps through Cartesian <=2.0 cm waypoints to eliminate joint-space lateral bulge!
        descend_speed = min(float(req.speed_scale), 0.30 if is_vertical_mode else 0.35)
        desc_kwargs: dict[str, Any] = {
            "speed_scale": descend_speed,
            "requires_calibration_check": self.config.require_calibration,
        }
        if require_orientation:
            desc_kwargs["require_orientation"] = True
        for wp in descent_waypoints:
            if cancel_event.is_set():
                return self._fail("CANCELLED", "cancelled", "放置已取消。", steps=steps, first_motion_at=first_motion_at)
            ok, code, msg, f_ts = io.move_to_pose(wp, **desc_kwargs)
            first_motion_at = first_motion_at or f_ts
            steps += 1
            if not ok:
                return self._fail(code, "descent_failed", f"垂直下放至「{dest_label}」失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        # 7. Open gripper cleanly to release the object
        ok, code, msg, f_ts = io.set_gripper(1.0)
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            return self._fail(code, "release_failed", f"松开夹爪失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        if cancel_event.wait(0.08):
            return self._fail("CANCELLED", "cancelled", "放置已取消。", steps=steps, first_motion_at=first_motion_at)

        # 8. Safe retreat:
        # - Vertical modes (`insert_vertical` / `stand_upright`): back out horizontally along `-X_end`
        #   first so open fingers clear the upright tube/cap cleanly, then lift up.
        # - Top-down modes (`on_top` / `inside`): retract straight upward.
        if is_vertical_mode and retreat_backoff_pose is not None:
            check_reachable = getattr(io, "check_pose_reachable", None)
            backoff_req_orient = bool(
                callable(check_reachable)
                and check_reachable(retreat_backoff_pose, require_orientation=True)
            )
            ok, code, msg, f_ts = io.move_to_pose(
                retreat_backoff_pose,
                speed_scale=min(float(req.speed_scale), 0.40),
                requires_calibration_check=self.config.require_calibration,
                require_orientation=backoff_req_orient,
            )
            first_motion_at = first_motion_at or f_ts
            steps += 1
            if not ok:
                return self._fail(code, "retract_failed", f"释放后水平后撤失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        ok, code, msg, f_ts = io.move_to_pose(
            retract_pose,
            speed_scale=req.speed_scale,
            requires_calibration_check=self.config.require_calibration,
        )
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            return self._fail(code, "retract_failed", f"释放后垂直撤退失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        # 9. Verify object actually released BEFORE moving away or gently closing idle jaws
        time.sleep(0.03)
        tel = io.read_telemetry()
        if tel.is_holding_detected:
            return self._fail(
                "POSTCONDITION_FAILED",
                "still_holding_after_release",
                "松爪撤退后传感器仍检测到物体残留于夹爪中。",
                steps=steps,
                first_motion_at=first_motion_at,
                metadata=plan_meta,
            )

        # 10. Optional post_action (default via MCP tool is `home`: return home & gently close empty gripper)
        homed_with_rest_gripper = False
        if req.post_action == "look_desk":
            io.move_to_preset("look_desk", speed_scale=req.speed_scale)
            steps += 1
        elif req.post_action == "home":
            ok_home, _code_h, _msg_h, _ = io.move_to_preset("home", speed_scale=req.speed_scale)
            steps += 1
            if ok_home and not cancel_event.is_set():
                try:
                    ok_g, _, _, _ = io.set_gripper(
                        IDLE_HOME_GRIPPER_OPEN_RATIO,
                        max_torque_nm=IDLE_HOME_GRIPPER_TORQUE_NM,
                    )
                except TypeError:
                    ok_g, _, _, _ = io.set_gripper(IDLE_HOME_GRIPPER_OPEN_RATIO)
                steps += 1
                homed_with_rest_gripper = bool(ok_g)

        mode_cn = {
            "on_top": f"放置在「{dest_label}」上",
            "inside": f"放置在「{dest_label}」内",
            "insert_vertical": f"垂直插入「{dest_label}」中",
            "stand_upright": f"竖直立放在「{dest_label}」上",
        }.get(req.placement_mode, f"放置在「{dest_label}」")
        tail_cn = (
            "，已回到 home 待机位并轻闭夹爪。"
            if req.post_action == "home" and homed_with_rest_gripper
            else ("并已回到 home 待机位。" if req.post_action == "home" else "并安全撤退。")
        )
        return PlaceOutcome(
            ok=True,
            error_code="OK",
            termination_reason="placed_and_homed" if req.post_action == "home" else "placed_and_retracted",
            message=(
                f"已将物体稳妥{mode_cn} "
                f"({place_pose.x:.3f}, {place_pose.y:.3f}, {place_pose.z:.3f})m{tail_cn}"
            ),
            backend_used=self.name,
            steps_executed=steps,
            released=True,
            placed_pose=place_pose.model_dump(),
            first_motion_at=first_motion_at,
            metadata=plan_meta,
        )

    def close(self) -> None:
        return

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
    return pose.model_copy(
        update={
            "x": round(max(float(bounds.x_min), min(float(bounds.x_max), float(pose.x))), 5),
            "y": round(max(float(bounds.y_min), min(float(bounds.y_max), float(pose.y))), 5),
            "z": round(max(float(bounds.z_min), min(float(bounds.z_max), z)), 5),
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
        is_eye_in_hand = self.config.mount_mode == "eye_in_hand"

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

        # 3. Compute safe release pose height and shortest geometrically-equivalent yaw
        grasp_to_bottom = (
            float(req.grasp_offset_from_bottom_m)
            if req.grasp_offset_from_bottom_m is not None
            else 0.5 * float(req.object_height_m)
        )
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

        cur_ee = io.read_arm_state().ee_pose
        opt_yaw = _nearest_equivalent_yaw(
            surface_pose.yaw,
            cur_ee.yaw,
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

        plan_meta: dict[str, Any] = {
            "destination_label": dest_label,
            "placement_mode": req.placement_mode,
            "surface_pose_base": surface_pose.model_dump(),
            "place_pose_base": place_pose.model_dump(),
            "approach_pose_base": approach_pose.model_dump(),
            "retract_pose_base": retract_pose.model_dump(),
            "object_height_m": float(req.object_height_m),
            "grasp_offset_from_bottom_m": round(grasp_to_bottom, 4),
            "mount_mode": self.config.mount_mode,
            "calibration_version": calib.version,
            "calibration_source": calib.calibration_source,
        }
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

        # 4. Lift vertically first ONLY if held object bottom lacks >= 4.5cm clearance above target surface
        #    or current EE is significantly below approach height (> 4cm); otherwise glide smoothly upward into approach_pose.
        cur_ee = io.read_arm_state().ee_pose
        held_bottom_clearance_m = (float(cur_ee.z) - grasp_to_bottom) - float(surface_pose.z)
        needs_transit_lift = (held_bottom_clearance_m < 0.045) or (float(cur_ee.z) < float(approach_pose.z) - 0.040)
        if needs_transit_lift:
            transit_lift = _clamp_pose_to_workspace(
                cur_ee.model_copy(
                    update={
                        "z": approach_pose.z,
                        "roll": 0.0,
                        "pitch": math.pi / 2.0,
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

        # 5. Move horizontally to approach pose above destination box
        ok, code, msg, f_ts = io.move_to_pose(
            approach_pose,
            speed_scale=req.speed_scale,
            requires_calibration_check=self.config.require_calibration,
        )
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            return self._fail(code, "approach_failed", f"移动至「{dest_label}」上方失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        if cancel_event.is_set():
            return self._fail("CANCELLED", "cancelled", "放置已取消。", steps=steps, first_motion_at=first_motion_at)

        # 6. Gentle vertical descent to safe release height (conservative speed to avoid tipping stacked objects)
        descend_speed = min(float(req.speed_scale), 0.35)
        ok, code, msg, f_ts = io.move_to_pose(
            place_pose,
            speed_scale=descend_speed,
            requires_calibration_check=self.config.require_calibration,
        )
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

        # 8. Retract straight upward to avoid knocking the placed block over
        ok, code, msg, f_ts = io.move_to_pose(
            retract_pose,
            speed_scale=req.speed_scale,
            requires_calibration_check=self.config.require_calibration,
        )
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            return self._fail(code, "retract_failed", f"释放后垂直撤退失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        # 9. Optional post_action
        if req.post_action == "look_desk":
            io.move_to_preset("look_desk", speed_scale=req.speed_scale)
            steps += 1
        elif req.post_action == "home":
            io.move_to_preset("home", speed_scale=req.speed_scale)
            steps += 1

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

        return PlaceOutcome(
            ok=True,
            error_code="OK",
            termination_reason="placed_and_retracted",
            message=(
                f"已将物体稳妥放置在「{dest_label}」{'上' if req.placement_mode == 'on_top' else '内'} "
                f"({place_pose.x:.3f}, {place_pose.y:.3f}, {place_pose.z:.3f})m 并安全撤退。"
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

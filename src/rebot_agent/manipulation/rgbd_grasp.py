"""Concrete RGB-D 3D grasping backend (`rgbd_3d`) for wrist (`eye_in_hand`, e.g. RealSense D405)
and global fixed (`eye_to_hand`, e.g. RealSense D435i/D455, Orbbec) depth cameras.

Every physical arm/gripper motion passes strictly through `GuardedRgbdGraspIO` ->
`SafetySupervisor.execute_guarded_motion()` (Hard Invariant #2).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any

from rebot_agent.core.config import RgbdGraspConfig
from rebot_agent.manipulation.models import GraspOutcome, GraspPhase, RgbdGraspRequest
from rebot_agent.manipulation.rgbd_perception import LocalizedObject3D, localize_target_in_rgbd
from rebot_agent.world.models import Pose3D

logger = logging.getLogger("rebot_agent.manipulation.rgbd_grasp")


def _pose_from_dict(raw: dict[str, Any], *, calibration_version: str | None) -> Pose3D:
    return Pose3D(
        x=float(raw["x"]),
        y=float(raw["y"]),
        z=float(raw["z"]),
        roll=float(raw.get("roll", 0.0)),
        pitch=float(raw.get("pitch", math.pi / 2.0)),
        yaw=float(raw.get("yaw", 0.0)),
        frame_id=str(raw.get("frame_id") or "base_link"),
        unit=str(raw.get("unit") or "m"),
        source=str(raw.get("source") or "rgbd_camera"),
        calibration_version=raw.get("calibration_version") or calibration_version,
    )


def _ee_top_down_heading_yaw(pose: Pose3D) -> float:
    """Return gimbal-lock-free horizontal heading (rad) of `+Z_end` in base_link XY.

    Near top-down `pitch ~= +pi/2` (e.g. B601 `look_desk`), `matrixToRpy` flips `(roll, yaw)`
    by `±pi` when pitch crosses 90 deg (`roll=-3.12, yaw=-3.12` while physical `+Z_end` still
    points along `+X_base` at `0 rad`). Computing `R[:, 2]` directly eliminates 180-deg flips.
    """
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
    return pose.model_copy(
        update={
            "x": round(max(float(bounds.x_min), min(float(bounds.x_max), float(pose.x))), 5),
            "y": round(max(float(bounds.y_min), min(float(bounds.y_max), float(pose.y))), 5),
            "z": round(max(float(bounds.z_min), min(float(bounds.z_max), z)), 5),
        }
    )


class Rgbd3DGraspBackend:
    """Metric 3D RGB-D grasp execution engine supporting both eye-in-hand and eye-to-hand setups."""

    name = "rgbd_3d"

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
        phase: GraspPhase,
        error_code: str,
        reason: str,
        message: str,
        *,
        steps: int = 0,
        first_motion_at: float | None = None,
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
            metadata=dict(metadata or {}),
        )

    def _localize_live(
        self,
        req: RgbdGraspRequest,
        io: Any,
        *,
        timeout_s: float = 0.5,
    ) -> tuple[LocalizedObject3D | None, str]:
        frame = io.read_rgbd(timeout_s=timeout_s)
        if frame is None:
            return None, "未能从深度相机获取到有效 RGB-D 帧，请检查深度相机连接与供电。"
        arm_state = io.read_arm_state()
        calib = io.calibration_transform()
        try:
            loc, _mask = localize_target_in_rgbd(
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
            return loc, ""
        except Exception as exc:
            return None, str(exc)

    def execute(
        self,
        req: RgbdGraspRequest,
        io: Any,
        cancel_event: threading.Event,
    ) -> GraspOutcome:
        steps = 0
        first_motion_at: float | None = None
        calib = io.calibration_transform()
        bounds = io.workspace_bounds() if hasattr(io, "workspace_bounds") else None
        is_eye_in_hand = self.config.mount_mode == "eye_in_hand"

        if cancel_event.is_set():
            return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已在开始前取消。")

        # 1. Optional mount-aware move to observation posture before perceiving
        if req.move_to_obs_first and not req.dry_run and req.target_pose_base is None:
            preset = (
                self.config.obs_preset_eye_in_hand
                if is_eye_in_hand
                else self.config.obs_preset_eye_to_hand
            )
            ok, code, msg, f_ts = io.move_to_preset(preset, speed_scale=req.speed_scale)
            first_motion_at = first_motion_at or f_ts
            steps += 1
            if not ok:
                phase = GraspPhase.CANCELLED if code == "CANCELLED" else (
                    GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED
                )
                return self._fail(phase, code, code.lower(), f"移动至观察姿态 '{preset}' 失败：{msg}", steps=steps, first_motion_at=first_motion_at)
            if cancel_event.wait(0.15):
                return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已取消。", steps=steps, first_motion_at=first_motion_at)

        # 2. Resolve 3D grasp pose (either pre-localized target_pose_base OR live RGB-D localization)
        localized: LocalizedObject3D | None = None
        pre_locked_pose = req.target_pose_base is not None
        directed_axis = False
        obj_length_m: float | None = None
        upright_lower_overhang_m: float | None = None
        if req.target_pose_base is not None:
            grasp_pose = _pose_from_dict(req.target_pose_base, calibration_version=calib.version)
            obj_dims = [0.04, 0.04, 0.04]
            obj_height_m = 0.04
            width_along_jaw_m = 0.04
            grasp_offset_from_bottom_m = max(0.01, grasp_pose.z)
            # Treat yaw as directed whenever explicitly flagged OR caller supplied top-end / axis-offset cues
            # (prevents 180-deg flip when an LLM manually copies xyz/rpy without copying `directed_axis`).
            directed_axis = bool(
                req.target_pose_base.get("directed_axis", False)
                or req.target.top_end_point_norm is not None
                or abs(float(req.target.grasp_along_axis_ratio)) > 1e-4
            )
            if req.target_pose_base.get("object_length_m") is not None:
                obj_length_m = max(0.012, float(req.target_pose_base["object_length_m"]))
                obj_dims[0] = obj_length_m
            if req.target_pose_base.get("upright_lower_overhang_m") is not None:
                upright_lower_overhang_m = max(0.01, float(req.target_pose_base["upright_lower_overhang_m"]))
            elif obj_length_m is not None:
                ratio = max(-0.42, min(0.42, float(req.target.grasp_along_axis_ratio)))
                upright_lower_overhang_m = max(0.01, (0.5 + ratio) * obj_length_m)
        else:
            localized, loc_err = self._localize_live(req, io, timeout_s=0.6)
            if localized is None:
                return self._fail(
                    GraspPhase.FAILED,
                    "OBJECT_NOT_FOUND",
                    "object_not_found",
                    loc_err or "RGB-D 目标 3D 定位失败。",
                    steps=steps,
                    first_motion_at=first_motion_at,
                )
            grasp_pose = _pose_from_dict(localized.grasp_pose_base, calibration_version=calib.version)
            obj_dims = list(localized.dimensions_m)
            obj_height_m = float(localized.height_m)
            obj_length_m = float(localized.length_m or (obj_dims[0] if obj_dims else 0.04))
            width_along_jaw_m = float(localized.width_along_jaw_m)
            grasp_offset_from_bottom_m = float(localized.grasp_offset_from_bottom_m)
            upright_lower_overhang_m = float(localized.upright_lower_overhang_m or 0.5 * obj_length_m)
            directed_axis = bool(localized.directed_axis)

        max_jaw_m = float(self.config.max_jaw_opening_mm) / 1000.0
        if width_along_jaw_m > max_jaw_m + 0.008:
            return self._fail(
                GraspPhase.FAILED,
                "PRECONDITION_FAILED",
                "object_too_wide",
                f"目标宽度 {width_along_jaw_m * 1000:.1f} mm 超出夹爪最大张开行程 {self.config.max_jaw_opening_mm:.0f} mm。",
                steps=steps,
                first_motion_at=first_motion_at,
            )

        # Parallel gripper jaws are 180-deg symmetric around vertical Z ONLY for undirected live-localized
        # grasps. Whenever caller supplied an explicit `target_pose_base` with `yaw` OR locked a directed
        # long-axis (`directed_axis=True`), strictly preserve the caller's exact yaw modulo 2*pi so an
        # LLM stripping `directed_axis` from `target_pose_base` NEVER flips a tube upside-down by 180 deg!
        cur_ee_grasp = io.read_arm_state().ee_pose
        cur_heading_yaw = _ee_top_down_heading_yaw(cur_ee_grasp)
        explicit_yaw_provided = (
            req.target_pose_base is not None and req.target_pose_base.get("yaw") is not None
        )
        yaw_step = 2.0 * math.pi if (directed_axis or explicit_yaw_provided) else math.pi
        opt_grasp_yaw = _nearest_equivalent_yaw(grasp_pose.yaw, cur_heading_yaw, symmetry_step_rad=yaw_step)
        grasp_pose = _clamp_pose_to_workspace(
            grasp_pose.model_copy(update={"yaw": round(opt_grasp_yaw, 6)}),
            bounds,
            floor_z_m=self.config.floor_z_m,
        )
        approach_pose = _clamp_pose_to_workspace(
            grasp_pose.model_copy(update={"z": grasp_pose.z + float(req.approach_offset_z_m)}),
            bounds,
            floor_z_m=self.config.floor_z_m,
        )
        lift_pose = _clamp_pose_to_workspace(
            grasp_pose.model_copy(update={"z": grasp_pose.z + float(req.lift_height_m)}),
            bounds,
            floor_z_m=self.config.floor_z_m,
        )

        grasp_pose_meta = grasp_pose.model_dump()
        grasp_pose_meta["directed_axis"] = directed_axis
        if obj_length_m is not None:
            grasp_pose_meta["object_length_m"] = round(obj_length_m, 4)
        if upright_lower_overhang_m is not None:
            grasp_pose_meta["upright_lower_overhang_m"] = round(upright_lower_overhang_m, 4)

        plan_meta: dict[str, Any] = {
            "grasp_pose_base": grasp_pose_meta,
            "approach_pose_base": approach_pose.model_dump(),
            "lift_pose_base": lift_pose.model_dump(),
            "object_dimensions_m": obj_dims,
            "object_height_m": round(obj_height_m, 4),
            "object_length_m": round(obj_length_m, 4) if obj_length_m is not None else None,
            "width_along_jaw_m": round(width_along_jaw_m, 4),
            "grasp_offset_from_bottom_m": round(grasp_offset_from_bottom_m, 4),
            "upright_lower_overhang_m": round(upright_lower_overhang_m, 4) if upright_lower_overhang_m is not None else None,
            "directed_axis": directed_axis,
            "mount_mode": self.config.mount_mode,
            "calibration_version": calib.version,
            "calibration_source": calib.calibration_source,
        }
        if localized is not None:
            plan_meta["depth_stats"] = localized.depth_stats
            plan_meta["localization_method"] = localized.method

        # 3. Dry-run returns planned 3D grasp geometry with ZERO physical motion
        if req.dry_run:
            return GraspOutcome(
                ok=True,
                phase=GraspPhase.SUCCEEDED,
                error_code="OK",
                termination_reason="dry_run_completed",
                message=(
                    f"RGB-D 3D 抓取试运行完成（目标位姿 base_link=({grasp_pose.x:.3f}, {grasp_pose.y:.3f}, {grasp_pose.z:.3f})m，"
                    f"未下发机械臂物理运动）。"
                ),
                backend_used=self.name,
                steps_executed=0,
                reported_held=False,
                metadata=plan_meta,
            )

        # 4. Pre-open gripper slightly wider than target block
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
            return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已取消。", steps=steps, first_motion_at=first_motion_at)

        # 5. Move to pre-grasp approach hover pose
        ok, code, msg, f_ts = io.move_to_pose(
            approach_pose,
            speed_scale=req.speed_scale,
            requires_calibration_check=self.config.require_calibration,
        )
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            phase = GraspPhase.CANCELLED if code == "CANCELLED" else (
                GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED
            )
            return self._fail(phase, code, "approach_failed", f"移动至预抓取上方失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        # 6. Optional Eye-in-Hand close-range D405 refinement at approach hover (~10-15cm above object)
        # Automatically skipped for eye_to_hand (global fixed camera) because the hovering arm occludes top view!
        should_refine = (
            is_eye_in_hand
            and not pre_locked_pose
            and (self.config.refine_at_approach if req.refine_at_approach is None else bool(req.refine_at_approach))
        )
        if should_refine and not cancel_event.is_set():
            cancel_event.wait(0.08)
            refined, _ = self._localize_live(req, io, timeout_s=0.30)
            if refined is not None:
                cand = _pose_from_dict(refined.grasp_pose_base, calibration_version=calib.version)
                d_xy = math.hypot(cand.x - grasp_pose.x, cand.y - grasp_pose.y)
                d_z = abs(cand.z - grasp_pose.z)
                if d_xy <= self.config.refine_max_xy_m and d_z <= self.config.refine_max_z_m:
                    grasp_pose = _clamp_pose_to_workspace(cand, bounds, floor_z_m=self.config.floor_z_m)
                    lift_pose = _clamp_pose_to_workspace(
                        grasp_pose.model_copy(update={"z": grasp_pose.z + float(req.lift_height_m)}),
                        bounds,
                        floor_z_m=self.config.floor_z_m,
                    )
                    plan_meta["refined_at_approach"] = True
                    plan_meta["grasp_pose_base"] = grasp_pose.model_dump()
                    plan_meta["refine_delta_m"] = [round(cand.x - approach_pose.x, 4), round(cand.y - approach_pose.y, 4)]

        if cancel_event.is_set():
            return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已取消。", steps=steps, first_motion_at=first_motion_at)

        # 7. Conservative vertical descent to grasp pose
        descend_speed = min(float(req.speed_scale), 0.40)
        ok, code, msg, f_ts = io.move_to_pose(
            grasp_pose,
            speed_scale=descend_speed,
            requires_calibration_check=self.config.require_calibration,
        )
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            phase = GraspPhase.CANCELLED if code == "CANCELLED" else (
                GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED
            )
            return self._fail(phase, code, "descent_failed", f"下探至抓取位失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        # 8. Close parallel gripper with configured safe torque limit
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
            return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已取消。", steps=steps, first_motion_at=first_motion_at)

        # 9. Vertical lift to safe clearance height
        z_before_lift = io.read_arm_state().ee_pose.z
        ok, code, msg, f_ts = io.move_to_pose(
            lift_pose,
            speed_scale=req.speed_scale,
            requires_calibration_check=self.config.require_calibration,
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

        # 10. Optional post_action
        if req.post_action == "home":
            io.move_to_preset("home", speed_scale=req.speed_scale)
            steps += 1
        elif req.post_action == "obs":
            preset = (
                self.config.obs_preset_eye_in_hand
                if is_eye_in_hand
                else self.config.obs_preset_eye_to_hand
            )
            io.move_to_preset(preset, speed_scale=req.speed_scale)
            steps += 1

        # 11. Read fresh proprioceptive telemetry (PostConditionVerifier will independently re-verify!)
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
                message="抬升后夹爪传感器未检测到夹持物体（空抓），已中止且禁止自动重试。",
                backend_used=self.name,
                steps_executed=steps,
                reported_held=False,
                final_jaw_mm=jaw_mm,
                final_tau7_nm=tau7,
                lift_delta_m=lift_delta_m,
                first_motion_at=first_motion_at,
                metadata=plan_meta,
            )

        return GraspOutcome(
            ok=True,
            phase=GraspPhase.SUCCEEDED,
            error_code="OK",
            termination_reason="lifted_and_held",
            message=(
                f"已通过 RGB-D 3D 抓取「{req.target.label or '目标物体'}」并抬升 {lift_delta_m * 100:.1f} cm "
                f"（夹爪开度 {jaw_mm:.1f} mm）。"
            ),
            backend_used=self.name,
            steps_executed=steps,
            reported_held=True,
            final_jaw_mm=jaw_mm,
            final_tau7_nm=tau7,
            lift_delta_m=lift_delta_m,
            first_motion_at=first_motion_at,
            metadata=plan_meta,
        )

    def close(self) -> None:
        return

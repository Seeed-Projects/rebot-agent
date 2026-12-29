"""Safety-guarded synchronous IO adapter for RGB-D 3D grasping backends."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from rebot_agent.hardware.base import MotionCommand, MotionCommandType, MotionResult
from rebot_agent.manipulation.base import MotionReply, RgbdCameraSource
from rebot_agent.manipulation.models import ArmTelemetrySnapshot, RgbdFramePacket
from rebot_agent.skills.sdk import SkillContext
from rebot_agent.world.models import ArmState, CalibrationTransform, Pose3D


class GuardedRgbdGraspIO:
    """Routes every RGB-D grasp/place motion strictly through SafetySupervisor.execute_guarded_motion()."""

    def __init__(
        self,
        ctx: SkillContext,
        *,
        camera_source: RgbdCameraSource | None = None,
        camera_source_resolver: Callable[[], RgbdCameraSource | None] | None = None,
        camera_id: str | None = None,
        mount_mode: str | None = None,
        refine_camera_source: RgbdCameraSource | None = None,
        refine_camera_source_resolver: Callable[[], RgbdCameraSource | None] | None = None,
        refine_camera_id: str | None = None,
        refine_mount_mode: str | None = None,
        max_torque_nm: float | None = None,
        dry_run: bool = False,
        source_tag: str = "rgbd_grasp",
    ) -> None:
        self.ctx = ctx
        self.camera_source = camera_source
        self._camera_source_resolver = camera_source_resolver
        self.camera_id = camera_id
        self.mount_mode = mount_mode
        self.refine_camera_source = refine_camera_source
        self._refine_camera_source_resolver = refine_camera_source_resolver
        self.refine_camera_id = refine_camera_id
        self.refine_mount_mode = refine_mount_mode or ("eye_in_hand" if (refine_camera_source or refine_camera_source_resolver or refine_camera_id) else None)
        self.max_torque_nm = max_torque_nm
        self.dry_run = dry_run
        self.source_tag = source_tag
        transport = ctx.robot.transport_config()
        self.closed = float(transport.get("gripper_closed_rad", 0.0))
        self.span = float(transport.get("gripper_open_rad", 1.0)) - self.closed

    def _active_camera_source(self) -> RgbdCameraSource | None:
        if self.camera_source is not None:
            return self.camera_source
        if self._camera_source_resolver is not None:
            return self._camera_source_resolver()
        return None

    def _active_refine_source(self) -> RgbdCameraSource | None:
        if self.refine_camera_source is not None:
            return self.refine_camera_source
        if self._refine_camera_source_resolver is not None:
            return self._refine_camera_source_resolver()
        return None

    def has_refine_camera(self) -> bool:
        src = self._active_refine_source()
        if src is None:
            return False
        if hasattr(src, "is_online") and not src.is_online():
            return False
        cal = self.refine_calibration_transform()
        return bool(cal is not None and cal.valid)

    def read_rgbd(self, timeout_s: float = 0.10) -> RgbdFramePacket | None:
        src = self._active_camera_source()
        if src is None:
            return None
        return src.read_rgbd(timeout_s=timeout_s)

    def read_refine_rgbd(self, timeout_s: float = 0.10) -> RgbdFramePacket | None:
        src = self._active_refine_source()
        if src is None:
            return None
        return src.read_rgbd(timeout_s=timeout_s)

    def read_arm_state(self) -> ArmState:
        return self.ctx.robot.read_arm_state()

    def calibration_transform(self) -> CalibrationTransform:
        get_cal = getattr(self.ctx.world, "get_calibration", None)
        if callable(get_cal):
            return get_cal(camera_id=self.camera_id, mount_mode=self.mount_mode)
        return self.ctx.world.calibration

    def refine_calibration_transform(self) -> CalibrationTransform | None:
        if not (self.refine_camera_id or self.refine_mount_mode):
            return None
        get_cal = getattr(self.ctx.world, "get_calibration", None)
        if callable(get_cal):
            return get_cal(camera_id=self.refine_camera_id, mount_mode=self.refine_mount_mode)
        return self.ctx.world.calibration

    def resolve_zone_center(self, zone_id: str) -> Pose3D | None:
        return self.ctx.world.get_zone_center(zone_id)

    def workspace_bounds(self) -> Any | None:
        cfg = getattr(self.ctx.world, "_config", None)
        if cfg is None:
            return None
        return getattr(getattr(cfg, "workspace", None), "safe_workspace_bounds", None)

    def read_telemetry(self) -> ArmTelemetrySnapshot:
        arm = self.ctx.robot.read_arm_state()
        grip = self.ctx.robot.read_gripper_feedback()
        now = time.monotonic()
        j7 = grip.position_rad
        if j7 is None:
            j7 = self.closed + self.span * grip.open_ratio
        return ArmTelemetrySnapshot(
            positions_hw=np.asarray([*arm.joint_positions_rad, j7], dtype=np.float64),
            velocities_hw=np.asarray([*arm.joint_velocities_rad_s, 0.0], dtype=np.float64),
            torques_nm=np.asarray([*arm.joint_torques_nm, grip.torque_nm or 0.0], dtype=np.float64),
            opening_m=grip.open_ratio * 0.08,
            open_ratio=grip.open_ratio,
            max_age_ms=max(now - arm.sampled_at, now - grip.sampled_at) * 1000.0,
            sampled_at=min(arm.sampled_at, grip.sampled_at),
            is_holding_detected=grip.is_holding_detected,
        )

    def _dispatch(self, cmd: MotionCommand, send: Callable[[float], MotionResult]) -> MotionReply:
        if self.dry_run:
            return False, "SAFETY_BLOCKED", "Motion disabled during dry run", None
        if self.ctx.cancel_event.is_set():
            return False, "CANCELLED", "Cancelled", None

        def dispatch(speed: float) -> MotionResult:
            if self.ctx.cancel_event.is_set():
                return MotionResult(ok=False, message="Cancelled", details={"cancelled": True})
            return send(speed)

        verdict, result = self.ctx.safety.execute_guarded_motion(cmd, dispatch)
        if not verdict.allowed:
            return False, "SAFETY_BLOCKED", verdict.reason, None
        if result is None:
            return False, "HARDWARE_ERROR", "Missing motion result", None
        if result.details.get("cancelled") or self.ctx.cancel_event.is_set():
            return False, "CANCELLED", result.message, result.first_motion_at
        return result.ok, "OK" if result.ok else "HARDWARE_ERROR", result.message, result.first_motion_at

    def check_pose_reachable(
        self,
        target_pose: Pose3D,
        *,
        require_orientation: bool = False,
    ) -> bool:
        fn = getattr(self.ctx.robot, "check_pose_reachable", None)
        if not callable(fn):
            return True
        return bool(fn(target_pose, require_orientation=require_orientation))

    def move_to_pose(
        self,
        target_pose: Pose3D,
        *,
        speed_scale: float,
        estimated_payload_kg: float = 0.0,
        requires_calibration_check: bool = True,
        require_orientation: bool = False,
    ) -> MotionReply:
        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_POSE,
            target_pose=target_pose,
            speed_scale=speed_scale,
            estimated_payload_kg=estimated_payload_kg,
            requires_calibration_check=requires_calibration_check,
            metadata={
                "source": self.source_tag,
                "require_orientation": require_orientation,
                "allow_grasp_floor_z": self.source_tag in ("rgbd_grasp", "rgbd_place", "calibrated_rgb_grasp"),
            },
        )

        def _send(speed: float) -> MotionResult:
            if require_orientation:
                try:
                    return self.ctx.robot.move_pose(
                        target_pose,
                        speed_scale=speed,
                        cancel_event=self.ctx.cancel_event,
                        require_orientation=True,
                    )
                except TypeError:
                    pass
            return self.ctx.robot.move_pose(
                target_pose, speed_scale=speed, cancel_event=self.ctx.cancel_event
            )

        return self._dispatch(cmd, _send)

    def move_to_joints(
        self,
        joints_hw6: list[float],
        *,
        speed_scale: float,
        gripper_open_ratio: float | None = None,
    ) -> MotionReply:
        joints = [float(v) for v in joints_hw6]
        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_JOINTS,
            target_joints_rad=joints,
            speed_scale=speed_scale,
            gripper_max_torque_nm=self.max_torque_nm,
            metadata={"source": self.source_tag},
        )
        reply = self._dispatch(
            cmd,
            lambda speed: self.ctx.robot.move_joints(
                joints, speed_scale=speed, cancel_event=self.ctx.cancel_event
            ),
        )
        if not reply[0] or gripper_open_ratio is None:
            return reply
        g_reply = self.set_gripper(gripper_open_ratio, max_torque_nm=self.max_torque_nm)
        return g_reply[0], g_reply[1], g_reply[2], reply[3] or g_reply[3]

    def set_gripper(
        self,
        open_ratio: float,
        *,
        max_torque_nm: float | None = None,
        estimated_payload_kg: float = 0.0,
        target_object_id: str | None = None,
    ) -> MotionReply:
        torque = self.max_torque_nm if max_torque_nm is None else max_torque_nm
        cmd = MotionCommand(
            command_type=MotionCommandType.SET_GRIPPER,
            gripper_open_ratio=float(open_ratio),
            gripper_max_torque_nm=torque,
            estimated_payload_kg=estimated_payload_kg,
            metadata={"source": self.source_tag},
        )
        return self._dispatch(
            cmd,
            lambda _spd: self.ctx.robot.set_gripper(
                float(open_ratio),
                target_object_id=target_object_id,
                max_torque_nm=torque,
            ),
        )

    def move_to_preset(self, preset: str, *, speed_scale: float) -> MotionReply:
        name = (preset or "home").strip().lower()
        if name == "home":
            cmd = MotionCommand(
                command_type=MotionCommandType.HOME,
                speed_scale=speed_scale,
                metadata={"source": self.source_tag, "preset": "home"},
            )
            return self._dispatch(
                cmd,
                lambda spd: self.ctx.robot.home(speed_scale=spd, cancel_event=self.ctx.cancel_event),
            )
        if name == "look_desk":
            q = self.ctx.robot.get_preset_joints("look_desk")
            cmd = MotionCommand(
                command_type=MotionCommandType.MOVE_JOINTS,
                target_joints_rad=q,
                speed_scale=speed_scale,
                metadata={"source": self.source_tag, "preset": "look_desk"},
            )
            return self._dispatch(
                cmd,
                lambda spd: self.ctx.robot.look_desk(speed_scale=spd, cancel_event=self.ctx.cancel_event),
            )
        if name == "look_forward":
            q = self.ctx.robot.get_preset_joints("look_forward")
            cmd = MotionCommand(
                command_type=MotionCommandType.MOVE_JOINTS,
                target_joints_rad=q,
                speed_scale=speed_scale,
                metadata={"source": self.source_tag, "preset": "look_forward"},
            )
            return self._dispatch(
                cmd,
                lambda spd: self.ctx.robot.look_forward(speed_scale=spd, cancel_event=self.ctx.cancel_event),
            )
        q = self.ctx.robot.get_preset_joints(name)
        if q is None:
            return False, "INVALID_PARAMS", f"Unknown preset posture '{preset}'.", None
        return self.move_to_joints(q, speed_scale=speed_scale)

    def home_joints(self) -> list[float] | None:
        joints = self.ctx.robot.transport_config().get("home_joints_rad")
        return [float(v) for v in joints] if joints is not None else None

    def close(self) -> None:
        # Shared DepthCameraManager adapters are owned by RobotRuntime; only close standalone test sources.
        return

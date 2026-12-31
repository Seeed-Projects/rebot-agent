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

    def keep_out_zones(self) -> list[Any]:
        cfg = getattr(self.ctx.world, "_config", None)
        if cfg is None:
            return []
        return list(getattr(getattr(cfg, "workspace", None), "keep_out_zones", None) or [])

    def has_wrist_camera_mounted(self) -> bool:
        try:
            hp = self.ctx.world.snapshot().hardware_profile
            if hp is not None:
                return "wrist_camera" in (hp.installed_capabilities or [])
        except Exception:
            pass
        cfg = getattr(self.ctx.world, "_config", None)
        if cfg is not None:
            for p in getattr(getattr(cfg, "hardware", None), "peripherals", None) or []:
                if getattr(p, "installed", False) and getattr(p, "kind", "") == "camera":
                    caps = set(getattr(p, "capabilities", None) or [])
                    mount = str((getattr(p, "metadata", None) or {}).get("mount") or "").lower()
                    if "wrist_camera" in caps or mount in ("wrist", "eye_in_hand", "hand"):
                        return True
        return self.mount_mode == "eye_in_hand"

    def read_held_object_frame(self) -> dict[str, Any] | None:
        fn = getattr(self.ctx.world, "get_held_object_frame", None)
        if callable(fn):
            return fn()
        return None

    def record_held_object_frame(self, frame_dict: dict[str, Any] | None) -> None:
        fn = getattr(self.ctx.world, "set_held_object_frame", None)
        if callable(fn):
            fn(frame_dict)

    def clear_held_object_frame(self) -> None:
        fn = getattr(self.ctx.world, "clear_held_object_frame", None)
        if callable(fn):
            fn()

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

    def solve_pose_ik(
        self,
        target_pose: Pose3D,
        *,
        q_seed: list[float] | None = None,
        require_orientation: bool = False,
    ) -> tuple[bool, list[float], float]:
        fn = getattr(self.ctx.robot, "solve_pose_ik", None)
        if callable(fn):
            return fn(target_pose, q_seed=q_seed, require_orientation=require_orientation)
        ok = self.check_pose_reachable(target_pose, require_orientation=require_orientation)
        q = list(q_seed) if q_seed is not None else list(self.read_arm_state().joint_positions_rad)
        return ok, q, (0.8 if ok else 0.0)

    def move_cartesian_corridor(
        self,
        waypoints: list[Pose3D],
        *,
        speed_scale: float,
        estimated_payload_kg: float = 0.0,
        requires_calibration_check: bool = True,
        require_orientation: bool = True,
        max_joint_jump_rad: float = 0.70,
    ) -> MotionReply:
        """Execute a Cartesian SE(3) corridor smoothly via continuous streamed joints when supported.

        Pre-solves sequential warm-started 6-DoF IK along the corridor to reject discontinuities
        before moving, streams intermediate waypoints without stop-and-go pauses, and finishes
        at the exact target pose through `SafetySupervisor.execute_guarded_motion()`.
        """
        if not waypoints:
            return True, "OK", "Empty corridor", None
        if len(waypoints) == 1:
            return self.move_to_pose(
                waypoints[0],
                speed_scale=speed_scale,
                estimated_payload_kg=estimated_payload_kg,
                requires_calibration_check=requires_calibration_check,
                require_orientation=require_orientation,
            )

        # Try smooth continuous joint streaming when adapter provides real kinematics & streaming
        has_kin = getattr(self.ctx.robot, "_kin", None) is not None
        has_stream = callable(getattr(self.ctx.robot, "stream_joint_target", None))
        if has_kin and has_stream and not self.dry_run:
            q_cur = list(self.read_arm_state().joint_positions_rad)
            q_path: list[list[float]] = []
            valid_stream = True
            for wp in waypoints:
                ok_ik, q_next, _qual = self.solve_pose_ik(
                    wp, q_seed=q_cur, require_orientation=require_orientation
                )
                if not ok_ik or len(q_next) != len(q_cur):
                    valid_stream = False
                    break
                jump = max(abs(a - b) for a, b in zip(q_next, q_cur, strict=False))
                if jump > float(max_joint_jump_rad):
                    valid_stream = False
                    break
                q_path.append(q_next)
                q_cur = q_next

            if valid_stream and len(q_path) >= 2:
                first_ts: float | None = None
                # Stream intermediate points smoothly through SafetySupervisor with light pacing
                for idx, (wp, q_tgt) in enumerate(zip(waypoints[:-1], q_path[:-1], strict=False)):
                    if self.ctx.cancel_event.is_set():
                        return False, "CANCELLED", "Cancelled", first_ts
                    cmd = MotionCommand(
                        command_type=MotionCommandType.MOVE_JOINTS,
                        target_pose=wp,
                        target_joints_rad=[float(v) for v in q_tgt],
                        speed_scale=speed_scale,
                        estimated_payload_kg=estimated_payload_kg,
                        requires_calibration_check=requires_calibration_check,
                        metadata={
                            "source": self.source_tag,
                            "require_orientation": require_orientation,
                            "allow_grasp_floor_z": self.source_tag in ("rgbd_grasp", "rgbd_place", "calibrated_rgb_grasp"),
                            "corridor_step": idx + 1,
                        },
                    )
                    ok_s, code_s, msg_s, f_ts = self._dispatch(
                        cmd,
                        lambda spd, q=q_tgt: self.ctx.robot.stream_joint_target(
                            q, speed_scale=spd, cancel_event=self.ctx.cancel_event
                        ),
                    )
                    first_ts = first_ts or f_ts
                    if not ok_s:
                        return False, code_s, msg_s, first_ts
                    # Brief dwell proportional to joint delta so physical motion stays smooth without stopping
                    q_prev = self.read_arm_state().joint_positions_rad
                    d_max = max(abs(a - b) for a, b in zip(q_tgt, q_prev, strict=False))
                    dwell = min(0.18, max(0.03, d_max / max(0.4, 1.4 * float(speed_scale))))
                    if self.ctx.cancel_event.wait(dwell):
                        return False, "CANCELLED", "Cancelled", first_ts

                # Finish with exact final pose move to settle cleanly at target
                ok_f, code_f, msg_f, f_ts = self.move_to_pose(
                    waypoints[-1],
                    speed_scale=speed_scale,
                    estimated_payload_kg=estimated_payload_kg,
                    requires_calibration_check=requires_calibration_check,
                    require_orientation=require_orientation,
                )
                return ok_f, code_f, msg_f, first_ts or f_ts

        # Standard sequential waypoint fallback (MockRobotAdapter / test stubs)
        first_ts = None
        for wp in waypoints:
            ok, code, msg, f_ts = self.move_to_pose(
                wp,
                speed_scale=speed_scale,
                estimated_payload_kg=estimated_payload_kg,
                requires_calibration_check=requires_calibration_check,
                require_orientation=require_orientation,
            )
            first_ts = first_ts or f_ts
            if not ok:
                return False, code, msg, first_ts
        return True, "OK", "Corridor completed", first_ts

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
        # Empty-gripper opening (pre_open / release) needs enough torque to overcome B601 linkage
        # friction (~0.35-0.45 Nm) even when caller requested gentle `soft` (0.40 Nm) closing force.
        if float(open_ratio) >= 0.45 and max_torque_nm is None and torque is not None and float(torque) < 1.0:
            cfg_ref = getattr(self.ctx.world, "_config", None)
            safe_cap = float(
                getattr(
                    getattr(getattr(cfg_ref, "hardware", None), "arm_limits", None),
                    "gripper_max_torque_nm",
                    2.0,
                )
            )
            torque = min(safe_cap, max(float(torque), 1.0))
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

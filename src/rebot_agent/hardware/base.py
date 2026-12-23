"""Abstract RobotAdapter interface and motion command / result models."""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.world.models import (
    ArmState,
    GripperFeedback,
    HumanState,
    ObstacleInfo,
    PerceivedObject,
    Pose3D,
    SensorHealth,
)

DEFAULT_HOME_JOINTS_RAD: list[float] = [0.0, -0.45, -0.55, 0.20, 0.0, 0.0]
DEFAULT_PARK_JOINTS_RAD: list[float] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
DEFAULT_LOOK_DESK_JOINTS_RAD: list[float] = [0.0, -1.55, -1.45, 1.47, 0.0, 0.0]
DEFAULT_LOOK_FORWARD_JOINTS_RAD: list[float] = [0.0, -0.70, -1.00, 0.30, 0.0, 0.0]

GripperForceLevel = Literal["soft", "normal", "firm"]
DEFAULT_GRIPPER_FORCE_PRESETS_NM: dict[str, float] = {
    "soft": 0.40,
    "normal": 0.90,
    "firm": 1.80,
}
DEFAULT_GRIPPER_MIN_TORQUE_NM: float = 0.15
DEFAULT_GRIPPER_DEFAULT_TORQUE_NM: float = 0.90
DEFAULT_GRIPPER_MAX_SAFE_TORQUE_NM: float = 2.20


def resolve_gripper_torque_limit_nm(
    transport: dict[str, Any] | None = None,
    *,
    grip_force: str | None = None,
    max_torque_nm: float | None = None,
    clamp_to_safe: bool = True,
) -> tuple[float, float]:
    """Resolve effective gripper torque limit (Nm) and configured hard ceiling from transport config."""
    t = transport if isinstance(transport, dict) else {}
    raw_ceiling = t.get("gripper_max_safe_torque_nm", DEFAULT_GRIPPER_MAX_SAFE_TORQUE_NM)
    max_safe = max(DEFAULT_GRIPPER_MIN_TORQUE_NM, float(raw_ceiling))

    presets = dict(DEFAULT_GRIPPER_FORCE_PRESETS_NM)
    raw_presets = t.get("gripper_force_presets_nm")
    if isinstance(raw_presets, dict):
        for k, v in raw_presets.items():
            try:
                presets[str(k).strip().lower()] = float(v)
            except (TypeError, ValueError):
                continue

    if max_torque_nm is not None:
        target = float(max_torque_nm)
    elif grip_force is not None and str(grip_force).strip().lower() in presets:
        target = float(presets[str(grip_force).strip().lower()])
    else:
        target = float(t.get("gripper_default_torque_nm", presets.get("normal", DEFAULT_GRIPPER_DEFAULT_TORQUE_NM)))

    if clamp_to_safe:
        target = max(DEFAULT_GRIPPER_MIN_TORQUE_NM, min(max_safe, target))
    return round(target, 3), round(max_safe, 3)


class MotionCommandType(StrEnum):
    MOVE_POSE = "move_pose"
    MOVE_JOINTS = "move_joints"
    SET_GRIPPER = "set_gripper"
    HOME = "home"
    PARK = "park"
    EMOTION = "emotion"
    TRACK_STEP = "track_step"
    REPLAY_TRAJECTORY = "replay_trajectory"


class MotionCommand(BaseModel):
    command_type: MotionCommandType
    target_pose: Pose3D | None = None
    target_joints_rad: list[float] | None = None
    gripper_open_ratio: float | None = None
    gripper_max_torque_nm: float | None = None
    speed_scale: float = 1.0
    estimated_payload_kg: float = 0.0
    requires_calibration_check: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class MotionResult(BaseModel):
    ok: bool
    message: str = ""
    sdk_returned_at: float = Field(default_factory=time.monotonic)
    first_motion_at: float | None = None
    stopping_distance_mm: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


class RobotAdapter(ABC):
    """Unified hardware abstraction separating Agent logic from B601 / ROS 2 / Mock."""

    @property
    @abstractmethod
    def adapter_name(self) -> str:
        ...

    @property
    @abstractmethod
    def is_simulation(self) -> bool:
        ...

    @property
    def uses_realtime_dynamics(self) -> bool:
        """True for real hardware and physics simulators (e.g. MuJoCo) that run real-time pacing & workspace checks."""
        return not self.is_simulation

    def render_camera_frame(
        self,
        camera_name: str,
        width: int,
        height: int,
        *,
        include_depth: bool = False,
    ) -> tuple[Any | None, Any | None, dict[str, Any]]:
        """Optional simulator camera rendering hook returning `(bgr_frame, depth_m_or_none, meta)`."""
        _ = (camera_name, width, height, include_depth)
        return None, None, {
            "live": False,
            "error": f"Adapter '{self.adapter_name}' does not provide rendered simulator cameras.",
        }

    @property
    @abstractmethod
    def motion_dispatch_count(self) -> int:
        ...

    def transport_config(self) -> dict[str, Any]:
        """Read-only hardware transport configuration mapping (e.g. gripper torque presets/limits)."""
        return {}

    @abstractmethod
    def connect(self) -> None:
        ...

    @abstractmethod
    def disconnect(self) -> None:
        ...

    @abstractmethod
    def is_online(self) -> bool:
        ...

    @abstractmethod
    def read_arm_state(self) -> ArmState:
        ...

    @abstractmethod
    def read_gripper_feedback(self) -> GripperFeedback:
        ...

    @abstractmethod
    def read_obstacles(self) -> list[ObstacleInfo]:
        ...

    @abstractmethod
    def read_human_state(self) -> HumanState:
        ...

    @abstractmethod
    def read_sensor_health(self) -> dict[str, SensorHealth]:
        ...

    @abstractmethod
    def capture_camera_objects(self) -> list[PerceivedObject]:
        ...

    @abstractmethod
    def move_pose(
        self,
        pose: Pose3D,
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        ...

    @abstractmethod
    def move_joints(
        self,
        joints_rad: list[float],
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        ...

    def stream_joint_target(
        self,
        joints_rad: list[float],
        *,
        speed_scale: float = 1.0,
        joint_velocities_rad_s: list[float] | None = None,
        gripper_open_ratio: float | None = None,
        gripper_max_torque_nm: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        """Non-blocking continuous joint-target update for high-rate servoing & baked emotion playback.

        Must ALWAYS be invoked through `SafetySupervisor.execute_guarded_motion()`.
        `joint_velocities_rad_s` optionally supplies per-joint velocity feedforward (MIT mode)
        or synchronized per-joint velocity limits (POS_VEL mode).
        Adapters without a dedicated streaming control loop fall back safely to `move_joints()`.
        """
        _ = (joint_velocities_rad_s, gripper_open_ratio)
        return self.move_joints(joints_rad, speed_scale=speed_scale, cancel_event=cancel_event)

    @abstractmethod
    def set_gripper(
        self,
        open_ratio: float,
        *,
        target_object_id: str | None = None,
        max_torque_nm: float | None = None,
    ) -> MotionResult:
        ...

    @abstractmethod
    def home(
        self,
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        ...

    def park(
        self,
        *,
        speed_scale: float = 0.5,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        """Move smoothly to a safe folded/resting park pose prior to disabling torque."""
        return self.home(speed_scale=speed_scale, cancel_event=cancel_event)

    def get_preset_joints(self, preset: str) -> list[float] | None:
        """Return configured (or default B601-DM) 6-DOF joint angles in radians for a named preset."""
        defaults: dict[str, list[float]] = {
            "home": list(DEFAULT_HOME_JOINTS_RAD),
            "park": list(DEFAULT_PARK_JOINTS_RAD),
            "look_desk": list(DEFAULT_LOOK_DESK_JOINTS_RAD),
            "look_forward": list(DEFAULT_LOOK_FORWARD_JOINTS_RAD),
        }
        if preset not in defaults:
            return None
        cfg = getattr(self, "_config", None)
        dof = int(getattr(getattr(getattr(cfg, "hardware", None), "arm_limits", None), "dof", 6))
        transport = dict(getattr(getattr(cfg, "hardware", None), "transport", None) or {})
        raw = transport.get(f"{preset}_joints_rad")
        if isinstance(raw, list) and len(raw) == dof:
            return [float(v) for v in raw]
        return defaults[preset][:dof]

    def look_desk(
        self,
        *,
        speed_scale: float = 0.5,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        """Move smoothly to elevated desk-inspection posture (gripper pointing straight down)."""
        q = self.get_preset_joints("look_desk") or list(DEFAULT_LOOK_DESK_JOINTS_RAD)
        return self.move_joints(q, speed_scale=speed_scale, cancel_event=cancel_event)

    def look_forward(
        self,
        *,
        speed_scale: float = 0.5,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        """Move smoothly to elevated horizontal forward-looking posture."""
        q = self.get_preset_joints("look_forward") or list(DEFAULT_LOOK_FORWARD_JOINTS_RAD)
        return self.move_joints(q, speed_scale=speed_scale, cancel_event=cancel_event)

    @abstractmethod
    def soft_stop(self) -> float:
        """Issue non-blocking soft stop request; returns monotonic timestamp of stop request."""
        ...

    @abstractmethod
    def emergency_stop(self, reason: str) -> tuple[float, float]:
        """Direct bypass stop called from SafetySupervisor thread.
        Returns (stop_cmd_issued_monotonic, stopping_distance_mm).
        """
        ...

    @abstractmethod
    def is_hardware_estop_active(self) -> bool:
        ...

    @abstractmethod
    def clear_estop_latch(self) -> None:
        ...

    # --- Optional Per-Motor Diagnostics, Free-Drive & Zero Calibration Hooks ---

    def read_motor_diagnostics(self) -> dict[str, Any]:
        """Return per-joint/gripper motor position, torque, limits & connection diagnostics."""
        arm = self.read_arm_state()
        grip = self.read_gripper_feedback()
        motors: list[dict[str, Any]] = []
        for idx, pos in enumerate(arm.joint_positions_rad):
            vel = arm.joint_velocities_rad_s[idx] if idx < len(arm.joint_velocities_rad_s) else 0.0
            tau = arm.joint_torques_nm[idx] if idx < len(arm.joint_torques_nm) else 0.0
            motors.append(
                {
                    "name": f"joint{idx + 1}",
                    "label": f"J{idx + 1}",
                    "motor_id": f"0x{idx + 1:02X}",
                    "model": "sim",
                    "online": self.is_online(),
                    "status_code": 1 if self.is_online() else 0,
                    "status_label": "ENABLED" if self.is_online() else "OFFLINE",
                    "pos_rad": round(float(pos), 5),
                    "pos_deg": round(float(pos) * 180.0 / 3.141592653589793, 2),
                    "vel_rad_s": round(float(vel), 4),
                    "torque_nm": round(float(tau), 3),
                    "t_mos_c": None,
                    "t_rotor_c": None,
                    "min_rad": -3.14,
                    "max_rad": 3.14,
                    "within_limits": True,
                }
            )
        return {
            "adapter": self.adapter_name,
            "is_simulation": self.is_simulation,
            "connected": self.is_online(),
            "torque_enabled": self.is_online(),
            "zero_mode": False,
            "gravity_comp_active": self.is_gravity_comp_active,
            "connect_error": None,
            "serial_port": None,
            "available_ports": [],
            "gripper_closed_rad": 0.0,
            "gripper_open_rad": 1.0,
            "gripper_open_ratio": grip.open_ratio,
            "speed_config": self.get_motion_speed_config(),
            "ee_pose": arm.ee_pose.model_dump(),
            "motors": motors,
        }

    def get_motion_speed_config(self) -> dict[str, Any]:
        """Return active default/min/max safe joint velocity bounds for UI & servo alignment."""
        default_v = 0.45
        max_v = 1.80
        return {
            "default_joint_velocity_rad_s": default_v,
            "default_joint_velocity_deg_s": round(default_v * 180.0 / 3.141592653589793, 1),
            "min_joint_velocity_rad_s": 0.10,
            "max_safe_joint_velocity_rad_s": max_v,
            "hard_limit_joint_velocity_rad_s": 2.00,
            "speed_percent": int(round(default_v / max(max_v, 0.01) * 100)),
        }

    def set_motion_speed_config(
        self,
        *,
        default_joint_velocity_rad_s: float,
    ) -> dict[str, Any]:
        """Adjust runtime baseline joint velocity within configured hard safety bounds."""
        return {
            "ok": False,
            "message": f"Adapter '{self.adapter_name}' does not support runtime speed adjustment.",
            "speed_config": self.get_motion_speed_config(),
        }

    def probe_read_only(self, *, serial_port: str | None = None) -> dict[str, Any]:
        """Zero-torque read-only bus telemetry refresh."""
        return self.read_motor_diagnostics()

    def set_torque_enabled(self, enabled: bool) -> dict[str, Any]:
        """Enable or disable motor torque (disabled = free-drive for safe manual zeroing)."""
        return {"ok": False, "message": f"Adapter '{self.adapter_name}' does not support torque toggling."}

    def zero_joints(
        self,
        joint_names: list[str] | None = None,
        *,
        serial_port: str | None = None,
    ) -> dict[str, Any]:
        """Set current physical joint position(s) as motor software zero."""
        return {"ok": False, "message": f"Adapter '{self.adapter_name}' does not support joint zeroing."}

    def calibrate_gripper_endpoint(
        self,
        endpoint: str,
        *,
        rad: float | None = None,
    ) -> dict[str, Any]:
        """Record current (or provided) gripper motor angle as 'closed' or 'open' endpoint."""
        return {"ok": False, "message": f"Adapter '{self.adapter_name}' does not support gripper calibration."}

    # --- Optional Kinesthetic Teaching (Gravity Compensation) Hooks ---

    @property
    def is_gravity_comp_active(self) -> bool:
        """Whether the arm is currently in compliant gravity-compensation teaching mode."""
        return False

    @property
    def arm_control_mode(self) -> str:
        """Active arm control mode ('mit' | 'posvel' | 'simulation')."""
        return "simulation" if self.is_simulation else "posvel"

    @property
    def is_gripper_compliant(self) -> bool:
        """Whether the gripper is currently in compliant hand-draggable state during teaching."""
        return False

    @property
    def gravity_comp_payload_kg(self) -> float:
        """Current effective end-effector payload mass (kg) compensated during gravity-comp drag."""
        return 0.0

    def enter_gravity_compensation(
        self,
        *,
        kp: float | None = None,
        kd: float | None = None,
        tau_scale: list[float] | None = None,
        transition_duration: float | None = None,
        park_first: bool = True,
        payload_kg: float = 0.0,
        keep_gripper_locked: bool = False,
    ) -> dict[str, Any]:
        """Enter compliant gravity-compensation mode for human kinesthetic drag-teaching.

        Must ONLY be called through `SafetySupervisor.enter_teach_mode()`.
        """
        _ = (kp, kd, tau_scale, transition_duration, park_first, payload_kg, keep_gripper_locked)
        return {
            "ok": False,
            "gravity_comp_active": False,
            "message": f"Adapter '{self.adapter_name}' does not support gravity-compensation teaching.",
        }

    def set_gravity_comp_payload(
        self,
        payload_kg: float,
        *,
        ramp_duration: float = 0.40,
        apply_safety_scale: bool = True,
    ) -> dict[str, Any]:
        """Set or clear end-effector payload gravity compensation (kg) with smooth ramping."""
        _ = (payload_kg, ramp_duration, apply_safety_scale)
        return {
            "ok": False,
            "payload_kg": 0.0,
            "message": f"Adapter '{self.adapter_name}' does not support payload gravity compensation.",
        }

    def estimate_payload_kg(
        self,
        *,
        sample_duration_sec: float = 0.45,
        apply_compensation: bool = True,
        resume_after: bool = True,
    ) -> dict[str, Any]:
        """Estimate held end-effector payload mass (kg) from stationary joint torque telemetry."""
        _ = (sample_duration_sec, apply_compensation, resume_after)
        return {
            "ok": False,
            "estimated_payload_kg": 0.0,
            "applied_payload_kg": 0.0,
            "message": f"Adapter '{self.adapter_name}' does not support stationary payload weighing.",
        }

    def pause_gravity_compensation(self) -> dict[str, Any]:
        """Stiffly lock current posture in place without switching out of MIT teaching mode."""
        return self.exit_gravity_compensation()

    def resume_gravity_compensation(self) -> dict[str, Any]:
        """Smoothly fade back from paused stiff hold into compliant gravity-compensation drag."""
        return self.enter_gravity_compensation()

    def release_gripper_compliant(self) -> dict[str, Any]:
        """Release active gripper holding torque into compliant hand-draggable mode during teaching."""
        return {
            "ok": True,
            "gripper_compliant": True,
            "message": "夹爪已释放为可手掰柔顺状态。",
        }

    def exit_gravity_compensation(self) -> dict[str, Any]:
        """Lock current posture cleanly and return from gravity compensation to standard position hold."""
        return {
            "ok": True,
            "gravity_comp_active": False,
            "message": "Gravity compensation is not active.",
        }

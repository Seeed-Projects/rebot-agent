"""Seeed Studio reBot Arm B601 (DM / RS) hardware adapter skeleton with Layer-1 safety gate.

Wraps `reBotArm_control_py` (Pinocchio + MotorBridge). Physical motion is strictly blocked
unless `hardware.layer1_safety_record.verified` is true and the SDK is installed.
"""

from __future__ import annotations

import threading
import time

from rebot_agent.core.config import AppConfig
from rebot_agent.hardware.base import MotionResult, RobotAdapter
from rebot_agent.world.models import (
    ArmState,
    GripperFeedback,
    HumanState,
    ObstacleInfo,
    PerceivedObject,
    Pose3D,
    SensorHealth,
)


class ReBotB601Adapter(RobotAdapter):
    """Real hardware adapter for Seeed reBot Arm B601-DM (24V Damiao) & B601-RS (48V RobStride)."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._online = False
        self._dispatch_count = 0
        self._estop_latched = False

    @property
    def adapter_name(self) -> str:
        return self._config.hardware.adapter

    @property
    def is_simulation(self) -> bool:
        return False

    @property
    def motion_dispatch_count(self) -> int:
        return self._dispatch_count

    def _assert_layer1_verified(self) -> None:
        hw = self._config.hardware
        if hw.simulation_only_unless_layer1_verified and not hw.layer1_safety_record.verified:
            raise RuntimeError(
                "Layer-1 hardware safety verification is incomplete for "
                f"{hw.model_name}. Physical motion is blocked; only simulation mode is permitted."
            )

    def connect(self) -> None:
        self._assert_layer1_verified()
        try:
            import reBotArm_control_py  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Seeed `reBotArm_control_py` SDK is not installed in this environment. "
                "See docs/real_hardware_integration.md for installation instructions."
            ) from exc
        self._online = True

    def disconnect(self) -> None:
        self._online = False

    def is_online(self) -> bool:
        return self._online

    def read_arm_state(self) -> ArmState:
        return ArmState(mode="hardware", controller_stopped=True, sampled_at=time.monotonic())

    def read_gripper_feedback(self) -> GripperFeedback:
        return GripperFeedback(sampled_at=time.monotonic(), source="b601_gripper_motor")

    def read_obstacles(self) -> list[ObstacleInfo]:
        return []

    def read_human_state(self) -> HumanState:
        return HumanState(sampled_at=time.monotonic(), source="rgbd_camera")

    def read_sensor_health(self) -> dict[str, SensorHealth]:
        status = "online" if self._online else "offline"
        sensors: dict[str, SensorHealth] = {
            "arm_controller": SensorHealth(
                sensor_id="arm_controller",
                status=status,
                safety_critical=True,
                fps=100.0 if self._online else 0.0,
            )
        }
        for p in self._config.hardware.peripherals:
            if not p.sensor_id or p.sensor_id == "arm_controller":
                continue
            if not p.installed:
                sensors[p.sensor_id] = SensorHealth(
                    sensor_id=p.sensor_id,
                    status="not_installed",
                    safety_critical=False,
                    fps=0.0,
                    error_message=f"{p.label or p.peripheral_id} is not installed",
                )
            else:
                sensors[p.sensor_id] = SensorHealth(
                    sensor_id=p.sensor_id,
                    status=status,
                    safety_critical=p.safety_critical,
                    fps=30.0 if self._online else 0.0,
                )
        return sensors

    def capture_camera_objects(self) -> list[PerceivedObject]:
        raise NotImplementedError("Bind depth camera perception pipeline in real hardware deployment.")

    def move_pose(
        self,
        pose: Pose3D,
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        self._assert_layer1_verified()
        raise NotImplementedError("Connect to Pinocchio IK + MotorBridge controller on target host.")

    def move_joints(
        self,
        joints_rad: list[float],
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        self._assert_layer1_verified()
        raise NotImplementedError("Connect to MotorBridge joint controller on target host.")

    def set_gripper(
        self,
        open_ratio: float,
        *,
        target_object_id: str | None = None,
    ) -> MotionResult:
        self._assert_layer1_verified()
        raise NotImplementedError("Connect to B601 gripper actuator on target host.")

    def home(
        self,
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        self._assert_layer1_verified()
        raise NotImplementedError("Connect to B601 homing routine on target host.")

    def soft_stop(self) -> float:
        return time.monotonic()

    def emergency_stop(self, reason: str) -> tuple[float, float]:
        self._estop_latched = True
        return time.monotonic(), 0.0

    def is_hardware_estop_active(self) -> bool:
        return self._estop_latched

    def clear_estop_latch(self) -> None:
        self._estop_latched = False

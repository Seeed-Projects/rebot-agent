"""Optional ROS 2 adapter skeleton for `reBotArmController_ROS2` integration.

Maps standard interfaces (`/joint_states`, `FollowJointTrajectory`, `GripperCommand`, `MoveToPose`)
without making ROS 2 a core framework dependency.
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


class Ros2RobotAdapter(RobotAdapter):
    """Optional bridge to `Seeed-Projects/reBotArmController_ROS2`."""

    TOPICS = {
        "joint_states": "/joint_states",
        "arm_status": "/rebotarm/arm_status",
    }
    ACTIONS = {
        "trajectory": "/follow_joint_trajectory",
        "gripper": "/gripper_command",
    }
    SERVICES = {
        "move_to_pose": "/move_to_pose",
    }

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._online = False
        self._dispatch_count = 0

    @property
    def adapter_name(self) -> str:
        return "ros2_rebotarm_bridge"

    @property
    def is_simulation(self) -> bool:
        return self._config.system.mode == "simulation"

    @property
    def motion_dispatch_count(self) -> int:
        return self._dispatch_count

    def connect(self) -> None:
        try:
            import rclpy  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "ROS 2 (`rclpy`) is not installed. Core framework runs without ROS 2; "
                "install ROS 2 Humble/Jazzy only when using the optional Ros2RobotAdapter."
            ) from exc
        self._online = True

    def disconnect(self) -> None:
        self._online = False

    def is_online(self) -> bool:
        return self._online

    def read_arm_state(self) -> ArmState:
        return ArmState(mode="ros2", controller_stopped=True, sampled_at=time.monotonic())

    def read_gripper_feedback(self) -> GripperFeedback:
        return GripperFeedback(sampled_at=time.monotonic(), source="ros2_gripper_state")

    def read_obstacles(self) -> list[ObstacleInfo]:
        return []

    def read_human_state(self) -> HumanState:
        return HumanState(sampled_at=time.monotonic(), source="ros2_perception")

    def read_sensor_health(self) -> dict[str, SensorHealth]:
        return {
            "ros2_bridge": SensorHealth(
                sensor_id="ros2_bridge", status="online" if self._online else "offline"
            )
        }

    def capture_camera_objects(self) -> list[PerceivedObject]:
        raise NotImplementedError("Subscribe to ROS 2 detection topic in ROS 2 deployment.")

    def move_pose(
        self,
        pose: Pose3D,
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
        require_orientation: bool = False,
    ) -> MotionResult:
        _ = require_orientation
        raise NotImplementedError("Invoke ROS 2 MoveToPose service / MoveIt 2 action.")

    def move_joints(
        self,
        joints_rad: list[float],
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        raise NotImplementedError("Invoke ROS 2 FollowJointTrajectory action.")

    def set_gripper(
        self,
        open_ratio: float,
        *,
        target_object_id: str | None = None,
        max_torque_nm: float | None = None,
    ) -> MotionResult:
        _ = (open_ratio, target_object_id, max_torque_nm)
        raise NotImplementedError("Invoke ROS 2 GripperCommand action.")

    def home(
        self,
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        raise NotImplementedError("Invoke ROS 2 homing trajectory.")

    def soft_stop(self) -> float:
        return time.monotonic()

    def emergency_stop(self, reason: str) -> tuple[float, float]:
        return time.monotonic(), 0.0

    def is_hardware_estop_active(self) -> bool:
        return False

    def clear_estop_latch(self) -> None:
        return None

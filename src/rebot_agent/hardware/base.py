"""Abstract RobotAdapter interface and motion command / result models."""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any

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


class MotionCommandType(StrEnum):
    MOVE_POSE = "move_pose"
    MOVE_JOINTS = "move_joints"
    SET_GRIPPER = "set_gripper"
    HOME = "home"
    PARK = "park"
    EMOTION = "emotion"
    TRACK_STEP = "track_step"


class MotionCommand(BaseModel):
    command_type: MotionCommandType
    target_pose: Pose3D | None = None
    target_joints_rad: list[float] | None = None
    gripper_open_ratio: float | None = None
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
    @abstractmethod
    def motion_dispatch_count(self) -> int:
        ...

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

    @abstractmethod
    def set_gripper(
        self,
        open_ratio: float,
        *,
        target_object_id: str | None = None,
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

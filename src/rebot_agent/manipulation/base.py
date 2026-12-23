"""Synchronous IO contract for headless grasping backends."""

import logging
import threading
from typing import Any, Protocol

import numpy as np

from rebot_agent.world.models import CalibrationTransform, Pose3D

from .models import (
    ArmTelemetrySnapshot,
    GraspOutcome,
    GraspRequest,
    RgbdFramePacket,
    RgbdGraspRequest,
)

MotionReply = tuple[bool, str, str, float | None]


class RobotGraspIO(Protocol):
    def read_frame_rgb(self, timeout_s: float = 0.05) -> tuple[np.ndarray, float, int] | None: ...

    def read_telemetry(self) -> ArmTelemetrySnapshot: ...

    def move_to_joints(
        self, joints_hw6: list[float], *, speed_scale: float, gripper_open_ratio: float | None = None
    ) -> MotionReply: ...

    def stream_target(
        self, goal_hw7: np.ndarray, *, speed_scale: float, joint_velocities_rad_s: list[float] | None = None,
        max_torque_nm: float | None = None,
    ) -> MotionReply: ...

    def hold_current(
        self, hold_hw7: np.ndarray, *, max_torque_nm: float | None = None
    ) -> tuple[bool, str, str]: ...

    def home_joints(self) -> list[float] | None: ...


class RgbdCameraSource(Protocol):
    """Phase 2 extension contract for aligned RGB-D camera drivers (RealSense, Orbbec, ROS 2, etc.)."""

    def read_rgbd(self, timeout_s: float = 0.10) -> RgbdFramePacket | None: ...

    def close(self) -> None: ...


class RgbdGraspIO(Protocol):
    """Safety-guarded synchronous IO contract for RGB-D 3D grasping backends."""

    def read_rgbd(self, timeout_s: float = 0.10) -> RgbdFramePacket | None: ...

    def read_telemetry(self) -> ArmTelemetrySnapshot: ...

    def calibration_transform(self) -> CalibrationTransform: ...

    def move_to_pose(
        self,
        target_pose: Pose3D,
        *,
        speed_scale: float,
        estimated_payload_kg: float = 0.0,
        requires_calibration_check: bool = True,
    ) -> MotionReply: ...

    def move_to_joints(
        self, joints_hw6: list[float], *, speed_scale: float, gripper_open_ratio: float | None = None
    ) -> MotionReply: ...

    def set_gripper(
        self,
        open_ratio: float,
        *,
        max_torque_nm: float | None = None,
        estimated_payload_kg: float = 0.0,
        target_object_id: str | None = None,
    ) -> MotionReply: ...

    def home_joints(self) -> list[float] | None: ...


class GraspBackend(Protocol):
    name: str

    def execute(self, req: GraspRequest, io: RobotGraspIO, cancel_event: threading.Event) -> GraspOutcome: ...

    def close(self) -> None: ...


class RgbdGraspBackend(Protocol):
    name: str

    def execute(self, req: RgbdGraspRequest, io: RgbdGraspIO, cancel_event: threading.Event) -> GraspOutcome: ...

    def close(self) -> None: ...


class GraspBackendRegistry:
    def __init__(self) -> None:
        self._backends: dict[str, Any] = {}

    def register(self, backend: GraspBackend | RgbdGraspBackend | Any, *, overwrite: bool = True) -> None:
        current = self.get(backend.name)
        if current is not None:
            if not overwrite:
                raise ValueError(f"Duplicate grasp backend {backend.name}")
            if current is not backend:
                current.close()
        self._backends[backend.name] = backend

    def get(self, name: str) -> Any | None:
        return self._backends.get(name)

    def list_names(self) -> list[str]:
        return sorted(self._backends)

    def close_all(self) -> None:
        for backend in self._backends.values():
            try:
                backend.close()
            except Exception:
                logging.getLogger(__name__).exception("Could not close grasp backend %s", backend.name)

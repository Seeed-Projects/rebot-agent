"""Synchronous IO contract for headless grasping backends."""

import logging
import threading
from typing import Protocol

import numpy as np

from .models import ArmTelemetrySnapshot, GraspOutcome, GraspRequest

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


class GraspBackend(Protocol):
    name: str

    def execute(self, req: GraspRequest, io: RobotGraspIO, cancel_event: threading.Event) -> GraspOutcome: ...

    def close(self) -> None: ...


class GraspBackendRegistry:
    def __init__(self) -> None:
        self._backends: dict[str, GraspBackend] = {}

    def register(self, backend: GraspBackend, *, overwrite: bool = True) -> None:
        current = self.get(backend.name)
        if current is not None:
            if not overwrite:
                raise ValueError(f"Duplicate grasp backend {backend.name}")
            if current is not backend:
                current.close()
        self._backends[backend.name] = backend

    def get(self, name: str) -> GraspBackend | None:
        return self._backends.get(name)

    def list_names(self) -> list[str]:
        return sorted(self._backends)

    def close_all(self) -> None:
        for backend in self._backends.values():
            try:
                backend.close()
            except Exception:
                logging.getLogger(__name__).exception("Could not close grasp backend %s", backend.name)

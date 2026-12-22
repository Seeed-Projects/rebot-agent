"""Shared manipulation backend contracts."""

from .base import (
    GraspBackend,
    GraspBackendRegistry,
    RgbdCameraSource,
    RgbdGraspBackend,
    RgbdGraspIO,
    RobotGraspIO,
)
from .models import (
    ArmTelemetrySnapshot,
    GraspOutcome,
    GraspPhase,
    GraspRequest,
    GraspTarget,
    RgbdFramePacket,
    RgbdGraspRequest,
)
from .rgbd_io import GuardedRgbdGraspIO

__all__ = [
    "ArmTelemetrySnapshot",
    "GraspBackend",
    "GraspBackendRegistry",
    "GraspOutcome",
    "GraspPhase",
    "GraspRequest",
    "GraspTarget",
    "GuardedRgbdGraspIO",
    "RgbdCameraSource",
    "RgbdFramePacket",
    "RgbdGraspBackend",
    "RgbdGraspIO",
    "RgbdGraspRequest",
    "RobotGraspIO",
]

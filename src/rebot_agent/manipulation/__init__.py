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
    PlaceOutcome,
    RgbdFramePacket,
    RgbdGraspRequest,
    RgbdPlaceRequest,
)
from .rgbd_grasp import Rgbd3DGraspBackend
from .rgbd_io import GuardedRgbdGraspIO
from .rgbd_perception import (
    LocalizedObject3D,
    draw_localized_rgbd_preview,
    localize_target_in_rgbd,
    localize_target_in_rgbd_async,
)
from .rgbd_place import Rgbd3DPlaceBackend

__all__ = [
    "ArmTelemetrySnapshot",
    "GraspBackend",
    "GraspBackendRegistry",
    "GraspOutcome",
    "GraspPhase",
    "GraspRequest",
    "GraspTarget",
    "GuardedRgbdGraspIO",
    "LocalizedObject3D",
    "PlaceOutcome",
    "Rgbd3DGraspBackend",
    "Rgbd3DPlaceBackend",
    "RgbdCameraSource",
    "RgbdFramePacket",
    "RgbdGraspBackend",
    "RgbdGraspIO",
    "RgbdGraspRequest",
    "RgbdPlaceRequest",
    "RobotGraspIO",
    "draw_localized_rgbd_preview",
    "localize_target_in_rgbd",
    "localize_target_in_rgbd_async",
]

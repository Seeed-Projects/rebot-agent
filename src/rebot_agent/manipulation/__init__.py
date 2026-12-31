"""Shared manipulation backend contracts."""

from .base import (
    GraspBackend,
    GraspBackendRegistry,
    RgbdCameraSource,
    RgbdGraspBackend,
    RgbdGraspIO,
)
from .calibrated_rgb_grasp import CalibratedRgbGraspBackend
from .grasp_6d import (
    B601GripperCollisionModel,
    Geometric6DGraspGenerator,
    Grasp6DPoseGenerator,
    rank_and_filter_6d_grasps,
)
from .models import (
    ArmTelemetrySnapshot,
    GraspCandidate6D,
    GraspOutcome,
    GraspPhase,
    GraspRequest,
    GraspTarget,
    HeldObjectFrame,
    PlaceOutcome,
    RgbdFramePacket,
    RgbdGraspRequest,
    RgbdPlaceRequest,
    SurfaceFrame3D,
)
from .place_6d import (
    PlacePlan6D,
    compute_coupled_ee_place_se3,
    make_coupled_place_checker,
    plan_6dof_placement,
)
from .rgbd_grasp import Rgbd3DGraspBackend
from .rgbd_io import GuardedRgbdGraspIO
from .rgbd_perception import (
    LocalizedObject3D,
    draw_localized_rgbd_preview,
    localize_foreground_near_point_in_rgbd,
    localize_target_in_rgbd,
    localize_target_in_rgbd_async,
    project_base_point_to_camera_uv,
)
from .rgbd_place import Rgbd3DPlaceBackend
from .scene_3d import (
    Scene3DModel,
    build_scene_3d_from_rgbd,
    compute_ordered_depth_normals,
    fuse_multiview_scene_3d,
)

__all__ = [
    "ArmTelemetrySnapshot",
    "B601GripperCollisionModel",
    "CalibratedRgbGraspBackend",
    "Geometric6DGraspGenerator",
    "Grasp6DPoseGenerator",
    "GraspBackend",
    "GraspBackendRegistry",
    "GraspCandidate6D",
    "GraspOutcome",
    "GraspPhase",
    "GraspRequest",
    "GraspTarget",
    "GuardedRgbdGraspIO",
    "HeldObjectFrame",
    "LocalizedObject3D",
    "PlaceOutcome",
    "PlacePlan6D",
    "Rgbd3DGraspBackend",
    "Rgbd3DPlaceBackend",
    "RgbdCameraSource",
    "RgbdFramePacket",
    "RgbdGraspBackend",
    "RgbdGraspIO",
    "RgbdGraspRequest",
    "RgbdPlaceRequest",
    "Scene3DModel",
    "SurfaceFrame3D",
    "build_scene_3d_from_rgbd",
    "compute_coupled_ee_place_se3",
    "compute_ordered_depth_normals",
    "draw_localized_rgbd_preview",
    "fuse_multiview_scene_3d",
    "localize_foreground_near_point_in_rgbd",
    "localize_target_in_rgbd",
    "localize_target_in_rgbd_async",
    "make_coupled_place_checker",
    "plan_6dof_placement",
    "project_base_point_to_camera_uv",
    "rank_and_filter_6d_grasps",
]

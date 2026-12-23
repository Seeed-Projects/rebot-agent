"""Extensible multi-vendor depth / RGB-D camera hardware abstraction layer."""

from .base import (
    CameraIntrinsicsModel,
    DepthCameraAdapter,
    DepthCameraConfig,
    DepthCameraDeviceInfo,
    RgbdFramePacket,
    colorize_depth_m,
    intrinsics_from_fovy,
)
from .manager import DepthCameraManager, is_depth_camera_peripheral
from .mock_rgbd import MockDepthCameraAdapter
from .mujoco_rgbd import MujocoDepthCameraAdapter
from .orbbec import OrbbecDepthCameraAdapter, discover_orbbec_devices
from .realsense import RealSenseDepthCameraAdapter, discover_realsense_devices
from .registry import DEFAULT_DEPTH_CAMERA_REGISTRY, DepthCameraDriverSpec, DepthCameraRegistry
from .ros2_rgbd import Ros2DepthCameraAdapter, discover_ros2_rgbd_devices

__all__ = [
    "CameraIntrinsicsModel",
    "DEFAULT_DEPTH_CAMERA_REGISTRY",
    "DepthCameraAdapter",
    "DepthCameraConfig",
    "DepthCameraDeviceInfo",
    "DepthCameraDriverSpec",
    "DepthCameraManager",
    "DepthCameraRegistry",
    "MockDepthCameraAdapter",
    "MujocoDepthCameraAdapter",
    "OrbbecDepthCameraAdapter",
    "RealSenseDepthCameraAdapter",
    "RgbdFramePacket",
    "Ros2DepthCameraAdapter",
    "colorize_depth_m",
    "discover_orbbec_devices",
    "discover_realsense_devices",
    "discover_ros2_rgbd_devices",
    "intrinsics_from_fovy",
    "is_depth_camera_peripheral",
]

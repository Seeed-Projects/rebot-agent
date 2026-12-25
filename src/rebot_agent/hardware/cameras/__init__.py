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
from .hub import (
    CameraHub,
    CameraPurpose,
    MultiCameraManager,
    infer_camera_modality,
    infer_camera_mount_mode,
)
from .manager import DepthCameraManager, is_depth_camera_peripheral
from .mock_rgbd import MockDepthCameraAdapter
from .mujoco_rgbd import MujocoDepthCameraAdapter
from .orbbec import OrbbecDepthCameraAdapter, discover_orbbec_devices
from .realsense import RealSenseDepthCameraAdapter, discover_realsense_devices
from .registry import DEFAULT_DEPTH_CAMERA_REGISTRY, DepthCameraDriverSpec, DepthCameraRegistry
from .ros2_rgbd import Ros2DepthCameraAdapter, discover_ros2_rgbd_devices
from .sources import (
    CameraDescriptor,
    CameraModality,
    CameraSource,
    DepthCameraSourceAdapter,
    MockRgbCameraSource,
    MountMode,
    MujocoRgbCameraSource,
    RgbFramePacket,
    UsbCameraSource,
    is_depth_camera_v4l2_node,
    is_v4l2_metadata_node,
    list_usb_video_devices,
    open_usb_capture,
    pick_default_usb_camera_device,
)

__all__ = [
    "CameraDescriptor",
    "CameraHub",
    "CameraIntrinsicsModel",
    "CameraModality",
    "CameraPurpose",
    "CameraSource",
    "DEFAULT_DEPTH_CAMERA_REGISTRY",
    "DepthCameraAdapter",
    "DepthCameraConfig",
    "DepthCameraDeviceInfo",
    "DepthCameraDriverSpec",
    "DepthCameraManager",
    "DepthCameraRegistry",
    "DepthCameraSourceAdapter",
    "MockDepthCameraAdapter",
    "MockRgbCameraSource",
    "MountMode",
    "MujocoDepthCameraAdapter",
    "MujocoRgbCameraSource",
    "MultiCameraManager",
    "OrbbecDepthCameraAdapter",
    "RealSenseDepthCameraAdapter",
    "RgbFramePacket",
    "RgbdFramePacket",
    "Ros2DepthCameraAdapter",
    "UsbCameraSource",
    "colorize_depth_m",
    "discover_orbbec_devices",
    "discover_realsense_devices",
    "discover_ros2_rgbd_devices",
    "infer_camera_modality",
    "infer_camera_mount_mode",
    "intrinsics_from_fovy",
    "is_depth_camera_peripheral",
    "is_depth_camera_v4l2_node",
    "is_v4l2_metadata_node",
    "list_usb_video_devices",
    "open_usb_capture",
    "pick_default_usb_camera_device",
]

"""Generic ROS 2 RGB-D camera adapter extension (`rclpy` + `sensor_msgs/Image` + `CameraInfo`).

Allows integrating any ROS 2-compatible depth sensor (Stereolabs ZED, Azure Kinect, OAK-D,
RealSense ROS 2 wrapper, Orbbec ROS 2 wrapper, or custom SLAM camera) into `DepthCameraManager`.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from rebot_agent.hardware.cameras.base import (
    CameraIntrinsicsModel,
    DepthCameraAdapter,
    DepthCameraConfig,
    DepthCameraDeviceInfo,
    RgbdFramePacket,
)
from rebot_agent.world.models import SensorHealth


def _import_ros2_rgbd() -> tuple[Any, Any, Any]:
    try:
        import rclpy  # type: ignore[import-not-found]
        from sensor_msgs.msg import CameraInfo, Image  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "未检测到 ROS 2 Python 环境 (`rclpy` / `sensor_msgs`)。"
            "请在 source ROS 2 环境后启用 `driver: ros2_rgbd`。"
        ) from exc
    return rclpy, Image, CameraInfo


def discover_ros2_rgbd_devices() -> list[DepthCameraDeviceInfo]:
    """Non-intrusive discovery check for ROS 2 RGB-D bridge availability."""
    return []


class Ros2DepthCameraAdapter(DepthCameraAdapter):
    """Subscribes to ROS 2 aligned color, depth, and camera_info topics in a background spin thread."""

    def __init__(self, config: DepthCameraConfig) -> None:
        super().__init__(config)
        extra = config.extra or {}
        self._color_topic = str(extra.get("color_topic") or "/camera/color/image_raw")
        self._depth_topic = str(extra.get("depth_topic") or "/camera/aligned_depth_to_color/image_raw")
        self._info_topic = str(extra.get("camera_info_topic") or "/camera/color/camera_info")

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._spin_thread: threading.Thread | None = None
        self._node: Any = None
        self._online = False
        self._last_error = ""
        self._latest_rgb: np.ndarray | None = None
        self._latest_depth: np.ndarray | None = None
        self._intrinsics: CameraIntrinsicsModel | None = None
        self._seq = 0
        self._last_frame_mono = 0.0
        self._device_info = DepthCameraDeviceInfo(
            driver="ros2_rgbd",
            model="ROS 2 RGB-D Topic Camera",
            name=f"ROS2 ({self._color_topic})",
            min_depth_m=config.min_depth_m,
            max_depth_m=config.max_depth_m,
            sdk_available=True,
            metadata={
                "color_topic": self._color_topic,
                "depth_topic": self._depth_topic,
                "camera_info_topic": self._info_topic,
            },
        )

    @property
    def driver_name(self) -> str:
        return "ros2_rgbd"

    @property
    def is_simulation(self) -> bool:
        return False

    def _on_info(self, msg: Any) -> None:
        k = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
        intr = CameraIntrinsicsModel.from_matrix(
            k,
            int(msg.width),
            int(msg.height),
            dist_coeffs=list(getattr(msg, "d", []) or []),
            distortion_model=str(getattr(msg, "distortion_model", "plumb_bob")),
        )
        with self._lock:
            self._intrinsics = intr

    def _on_color(self, msg: Any) -> None:
        h, w = int(msg.height), int(msg.width)
        enc = str(getattr(msg, "encoding", "bgr8")).lower()
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        if enc in ("rgb8", "bgr8") and arr.size >= h * w * 3:
            img = arr[: h * w * 3].reshape((h, w, 3))
            bgr = img[:, :, ::-1].copy() if enc == "rgb8" else img.copy()
            with self._lock:
                self._latest_rgb = bgr
                self._last_frame_mono = time.monotonic()

    def _on_depth(self, msg: Any) -> None:
        h, w = int(msg.height), int(msg.width)
        enc = str(getattr(msg, "encoding", "16uc1")).lower()
        raw = bytes(msg.data)
        if enc == "32fc1":
            depth_m = np.frombuffer(raw, dtype=np.float32)[: h * w].reshape((h, w)).copy()
        else:
            depth_m = np.frombuffer(raw, dtype=np.uint16)[: h * w].reshape((h, w)).astype(np.float32) * np.float32(0.001)
        with self._lock:
            self._latest_depth = depth_m
            self._seq += 1
            self._last_frame_mono = time.monotonic()

    def connect(self) -> None:
        with self._lock:
            if self._online and self._node is not None:
                return
            try:
                rclpy, img_msg, info_msg = _import_ros2_rgbd()
            except RuntimeError as exc:
                self._online = False
                self._last_error = str(exc)
                self._device_info = self._device_info.model_copy(update={"sdk_available": False})
                raise

            if not rclpy.ok():
                rclpy.init(args=None)
            node = rclpy.create_node(f"rebot_rgbd_{self.camera_id}")
            node.create_subscription(img_msg, self._color_topic, self._on_color, 5)
            node.create_subscription(img_msg, self._depth_topic, self._on_depth, 5)
            node.create_subscription(info_msg, self._info_topic, self._on_info, 5)
            self._node = node
            self._stop_event.clear()
            self._online = True
            self._last_error = ""

            def _spin() -> None:
                while not self._stop_event.is_set() and rclpy.ok():
                    rclpy.spin_once(node, timeout_sec=0.05)

            self._spin_thread = threading.Thread(target=_spin, name=f"rebot-ros2-rgbd-{self.camera_id}", daemon=True)
            self._spin_thread.start()

    def disconnect(self) -> None:
        self._stop_event.set()
        with self._lock:
            th = self._spin_thread
            self._spin_thread = None
            node, self._node = self._node, None
            self._online = False
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.5)
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass

    def is_online(self) -> bool:
        with self._lock:
            return self._online

    def read_rgbd(self, timeout_s: float = 0.10) -> RgbdFramePacket | None:
        deadline = time.monotonic() + max(0.01, float(timeout_s))
        while time.monotonic() <= deadline:
            with self._lock:
                if self._latest_rgb is not None and self._latest_depth is not None:
                    rgb = self._latest_rgb.copy()
                    depth = self._latest_depth.copy()
                    h, w = rgb.shape[:2]
                    k_mat = (
                        self._intrinsics.to_matrix_3x3()
                        if self._intrinsics is not None
                        else np.array([[600.0, 0.0, w * 0.5], [0.0, 600.0, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
                    )
                    return RgbdFramePacket(
                        rgb_bgr=rgb,
                        depth_m=depth,
                        intrinsics_k=k_mat,
                        camera_frame=self._config.camera_frame,
                        timestamp_monotonic=self._last_frame_mono or time.monotonic(),
                        seq=self._seq,
                        meta={
                            "source": "depth_camera",
                            "driver": "ros2_rgbd",
                            "mount_mode": self._config.mount_mode,
                            "hand_eye_mode": self._config.mount_mode,
                            "camera_id": self.camera_id,
                            "live": True,
                            "actual_width": w,
                            "actual_height": h,
                            "seq": self._seq,
                        },
                    )
            time.sleep(0.01)
        return None

    def get_intrinsics(self) -> CameraIntrinsicsModel | None:
        with self._lock:
            return self._intrinsics.model_copy(deep=True) if self._intrinsics is not None else None

    def get_device_info(self) -> DepthCameraDeviceInfo:
        with self._lock:
            return self._device_info.model_copy(deep=True)

    def read_sensor_health(self) -> SensorHealth:
        with self._lock:
            online = self._online
            err = self._last_error
            last_ts = self._last_frame_mono
        return SensorHealth(
            sensor_id=self._config.sensor_id or self.camera_id,
            status="online" if online else "offline",
            safety_critical=False,
            fps=float(self._config.fps) if online else 0.0,
            last_heartbeat=last_ts,
            error_message=err if not online else "",
        )

"""Unified multi-camera hardware sources supporting RGB, RGB-D, stereo USB, MuJoCo, and Mock cameras.

Static import invariant: `hardware/` MUST NEVER import `safety/`, `skills/`, `planner/`,
`executor/`, `api/`, `agent/`, `mcp_server/`, `calibration/`, or `manipulation/`.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from rebot_agent.hardware.base import RobotAdapter
from rebot_agent.hardware.cameras.base import (
    CameraIntrinsicsModel,
    DepthCameraAdapter,
    RgbdFramePacket,
    colorize_depth_m,
    intrinsics_from_fovy,
)
from rebot_agent.world.models import SensorHealth

logger = logging.getLogger("rebot_agent.hardware.cameras.sources")

MountMode = Literal["eye_in_hand", "eye_to_hand", "observer"]
CameraModality = Literal["rgb", "rgbd", "stereo"]


@dataclass
class RgbFramePacket:
    """Normalized RGB (and optional stereo right) frame packet from any `CameraSource`."""

    rgb_bgr: np.ndarray
    camera_id: str
    mount_mode: MountMode
    timestamp_monotonic: float
    seq: int = 0
    right_bgr: np.ndarray | None = None
    intrinsics_k: np.ndarray | None = None
    dist_coeffs: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class CameraDescriptor(BaseModel):
    """Static + configured identity and mounting metadata for a registered camera source."""

    camera_id: str
    label: str = ""
    mount_mode: MountMode = "eye_in_hand"
    modality: CameraModality = "rgb"
    driver: str = "usb_mono"
    sensor_id: str = "rgbd_camera"
    camera_frame: str = "camera_color_optical_frame"
    device_index: int | None = None
    right_device_index: int | None = None
    serial_number: str = ""
    camera_name: str = ""
    width: int = Field(default=640, ge=160, le=3840)
    height: int = Field(default=480, ge=120, le=2160)
    fps: int = Field(default=30, ge=1, le=90)
    is_simulation: bool = False
    has_depth: bool = False
    is_stereo: bool = False
    capabilities: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def mount_role(self) -> Literal["wrist", "global", "observer"]:
        if self.mount_mode == "eye_in_hand":
            return "wrist"
        if self.mount_mode == "eye_to_hand":
            return "global"
        return "observer"


_DEPTH_V4L2_NAME_KEYWORDS: tuple[str, ...] = (
    "realsense",
    "orbbec",
    "femto",
    "astra",
    "kinect",
    "oak-d",
    "zed",
)


def is_v4l2_metadata_node(device: int) -> bool:
    """Return True if Linux sysfs marks `/dev/video<device>` as a non-capture V4L2 metadata node."""
    sys_idx_file = Path(f"/sys/class/video4linux/video{int(device)}/index")
    if not sys_idx_file.exists():
        return False
    try:
        return int(sys_idx_file.read_text(encoding="utf-8").strip()) > 0
    except (OSError, ValueError):
        return False


def is_depth_camera_v4l2_node(device: int) -> tuple[bool, str]:
    """Return `(True, name)` if `/dev/video<device>` belongs to a dedicated RGB-D depth camera."""
    sys_name_file = Path(f"/sys/class/video4linux/video{int(device)}/name")
    if not sys_name_file.exists():
        return False, ""
    try:
        raw_name = sys_name_file.read_text(encoding="utf-8").strip()
    except OSError:
        return False, ""
    low = raw_name.lower()
    if any(kw in low for kw in _DEPTH_V4L2_NAME_KEYWORDS):
        return True, raw_name
    return False, raw_name


def pick_default_usb_camera_device(
    *,
    exclude: set[int] | None = None,
    fallback: int = 0,
) -> int:
    """Pick a safe Linux `/dev/videoN` index for a pure USB RGB camera, skipping metadata & RealSense nodes."""
    excluded = set(exclude or ())
    devices = list_usb_video_devices()
    candidates = [
        d
        for d in devices
        if d.get("is_capture", True)
        and not d.get("is_depth_camera", False)
        and int(d["index"]) not in excluded
    ]
    if not candidates:
        return fallback
    # Prefer external USB cameras over built-in laptop webcams ("Integrated Camera")
    external = [
        d
        for d in candidates
        if not any(
            tok in str(d.get("name") or "").lower()
            for tok in ("integrated", "built-in", "facetime", "laptop")
        )
    ]
    chosen = external[0] if external else candidates[0]
    return int(chosen["index"])


def open_usb_capture(
    device: int,
    width: int,
    height: int,
    fps: int,
    *,
    use_mjpg: bool = True,
) -> cv2.VideoCapture | None:
    """Open a USB V4L2 camera with MJPG FourCC and single-frame buffer to avoid select() stalls."""
    backend = getattr(cv2, "CAP_V4L2", cv2.CAP_ANY)
    cap = cv2.VideoCapture(int(device), backend)
    if not cap.isOpened() and backend != cv2.CAP_ANY:
        cap.release()
        cap = cv2.VideoCapture(int(device))
    if not cap.isOpened():
        cap.release()
        return None

    if use_mjpg:
        with_mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        cap.set(cv2.CAP_PROP_FOURCC, float(with_mjpg))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    cap.set(cv2.CAP_PROP_FPS, int(fps))
    return cap


def _drain_stale_usb_frames(cap: Any, *, max_grabs: int = 4) -> None:
    """Drain queued V4L2 kernel ring-buffer frames without blocking past one fresh hardware vsync."""
    if cap is None or not hasattr(cap, "grab"):
        return
    for _ in range(max(1, int(max_grabs))):
        t0 = time.monotonic()
        ok = cap.grab()
        dt = time.monotonic() - t0
        if not ok:
            break
        # Once grab() waits >= 12 ms for V4L2 vsync, the stale kernel queue is empty
        if dt >= 0.012:
            break


def list_usb_video_devices() -> list[dict[str, Any]]:
    """Enumerate available Linux `/dev/video*` devices without opening active streams."""
    devices: list[dict[str, Any]] = []
    dev_root = Path("/dev")
    if dev_root.exists():
        for p in sorted(
            dev_root.glob("video*"),
            key=lambda item: int(item.name.removeprefix("video"))
            if item.name.removeprefix("video").isdigit()
            else 9999,
        ):
            suffix = p.name.removeprefix("video")
            if not suffix.isdigit():
                continue
            idx = int(suffix)
            sys_dir = Path(f"/sys/class/video4linux/{p.name}")
            sys_name_file = sys_dir / "name"
            sys_idx_file = sys_dir / "index"
            try:
                raw_name = (
                    sys_name_file.read_text(encoding="utf-8").strip()
                    if sys_name_file.exists()
                    else p.name
                )
            except OSError:
                # Transient USB hot-unplug / RealSense re-enumeration (e.g. ENODEV / ENOENT)
                continue
            is_capture = True
            if sys_idx_file.exists():
                try:
                    is_capture = int(sys_idx_file.read_text(encoding="utf-8").strip()) == 0
                except OSError:
                    continue
                except ValueError:
                    is_capture = True
            is_depth_node = any(kw in raw_name.lower() for kw in _DEPTH_V4L2_NAME_KEYWORDS)
            if not is_capture:
                tag = " [metadata]"
            elif is_depth_node:
                tag = " [深度相机专用]"
            else:
                tag = ""
            devices.append(
                {
                    "index": idx,
                    "path": str(p),
                    "name": raw_name,
                    "is_capture": is_capture,
                    "is_depth_camera": is_depth_node,
                    "label": f"{p} ({raw_name}){tag}",
                }
            )
    return devices


def _decode_fourcc(code: float) -> str:
    val = int(round(code))
    if val <= 0:
        return ""
    chars = [chr((val >> (8 * i)) & 0xFF) for i in range(4)]
    return "".join(c for c in chars if 32 <= ord(c) < 127).strip()


def _euler_rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _make_t4(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = np.asarray(trans, dtype=np.float64).reshape(3)
    return mat


def _invert_t4(mat: np.ndarray) -> np.ndarray:
    rot = mat[:3, :3]
    trans = mat[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot.T
    inv[:3, 3] = -(rot.T @ trans)
    return inv


def _color_for_object(label: str, category: str) -> tuple[int, int, int]:
    low = f"{label} {category}".lower()
    if any(k in low for k in ("红", "red")):
        return (40, 50, 225)
    if any(k in low for k in ("蓝", "blue")):
        return (225, 120, 35)
    if any(k in low for k in ("绿", "green")):
        return (65, 195, 70)
    if any(k in low for k in ("黄", "yellow", "金")):
        return (45, 210, 235)
    if any(k in low for k in ("白", "white", "盒", "box")):
        return (230, 235, 240)
    if any(k in low for k in ("木", "wood", "棕", "brown")):
        return (75, 130, 185)
    return (160, 145, 125)


class CameraSource(ABC):
    """Unified multi-camera hardware interface for RGB, stereo, and RGB-D camera streams."""

    def __init__(self, descriptor: CameraDescriptor) -> None:
        self._descriptor = descriptor.model_copy(deep=True)

    @property
    def descriptor(self) -> CameraDescriptor:
        return self._descriptor.model_copy(deep=True)

    @property
    def camera_id(self) -> str:
        return self._descriptor.camera_id

    @property
    def mount_mode(self) -> MountMode:
        return self._descriptor.mount_mode

    @property
    def modality(self) -> CameraModality:
        return self._descriptor.modality

    @property
    def driver_name(self) -> str:
        return self._descriptor.driver

    @property
    def has_depth(self) -> bool:
        return self._descriptor.has_depth

    @property
    def is_simulation(self) -> bool:
        return self._descriptor.is_simulation

    @property
    def depth_adapter(self) -> DepthCameraAdapter | None:
        return None

    def connect(self) -> None:
        return

    def close(self) -> None:
        return

    @abstractmethod
    def is_online(self) -> bool:
        ...

    @abstractmethod
    def read_rgb(self, *, timeout_s: float = 0.25) -> RgbFramePacket | None:
        ...

    def wait_latest_rgb(
        self,
        *,
        last_seq: int = -1,
        timeout_s: float = 0.05,
    ) -> RgbFramePacket | None:
        pkt = self.read_rgb(timeout_s=timeout_s)
        if pkt is not None and pkt.seq != last_seq:
            return pkt
        return pkt

    def read_rgbd(self, *, timeout_s: float = 0.25) -> RgbdFramePacket | None:
        _ = timeout_s
        return None

    def get_intrinsics(self) -> CameraIntrinsicsModel | None:
        return None

    def get_live_stream_stats(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "driver": self.driver_name,
            "mount_mode": self.mount_mode,
            "modality": self.modality,
            "online": self.is_online(),
            "configured_width": int(self._descriptor.width),
            "configured_height": int(self._descriptor.height),
            "configured_fps": int(self._descriptor.fps),
            "actual_width": int(self._descriptor.width),
            "actual_height": int(self._descriptor.height),
            "reported_fps": float(self._descriptor.fps),
            "measured_fps": 0.0,
            "stream_active": self.is_online(),
        }

    @abstractmethod
    def read_sensor_health(self) -> SensorHealth:
        ...

    def capture_jpeg(
        self,
        *,
        view: str = "primary",
        max_width: int = 640,
        jpeg_quality: int = 80,
        timeout_s: float = 0.35,
    ) -> tuple[bytes, int, int, dict[str, Any]]:
        """Capture and JPEG-encode an RGB frame from this camera source."""
        pkt = self.read_rgb(timeout_s=timeout_s)
        if pkt is None or pkt.rgb_bgr is None or pkt.rgb_bgr.size == 0:
            health = self.read_sensor_health()
            return (
                b"",
                0,
                0,
                {
                    "live": False,
                    "camera_id": self.camera_id,
                    "mount_mode": self.mount_mode,
                    "modality": self.modality,
                    "source": self.driver_name,
                    "error": health.error_message or f"摄像头 '{self.camera_id}' 当前离线或读取超时。",
                },
            )
        selected_view = (view or "primary").strip().lower()
        if selected_view == "right":
            if pkt.right_bgr is None:
                return (
                    b"",
                    0,
                    0,
                    {
                        **pkt.meta,
                        "live": False,
                        "camera_id": self.camera_id,
                        "error": f"摄像头 '{self.camera_id}' 为单目模式，无右目画面。",
                    },
                )
            img = pkt.right_bgr.copy()
        elif selected_view == "stereo" and pkt.right_bgr is not None:
            img = np.hstack([pkt.rgb_bgr, pkt.right_bgr])
        else:
            img = pkt.rgb_bgr.copy()

        if max_width > 0 and img.shape[1] > max_width:
            scale = max_width / float(img.shape[1])
            img = cv2.resize(
                img,
                (max_width, max(1, int(round(img.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        h, w = int(img.shape[0]), int(img.shape[1])
        ok, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            return b"", 0, 0, {**pkt.meta, "live": False, "error": "JPEG 编码失败"}
        return (
            encoded.tobytes(),
            w,
            h,
            {
                **pkt.meta,
                "live": True,
                "camera_id": self.camera_id,
                "mount_mode": self.mount_mode,
                "modality": self.modality,
                "view": selected_view,
            },
        )

    def render_depth_preview_jpeg(
        self,
        *,
        max_width: int = 640,
        jpeg_quality: int = 82,
        timeout_s: float = 0.35,
    ) -> tuple[bytes, dict[str, Any]]:
        """Render a Turbo-colorized metric depth preview JPEG if this camera provides depth."""
        if not self.has_depth:
            return b"", {"live": False, "error": f"摄像头 '{self.camera_id}' 不具备深度传感能力。"}
        pkt = self.read_rgbd(timeout_s=timeout_s)
        if pkt is None or pkt.depth_m is None or pkt.depth_m.size == 0:
            return b"", {"live": False, "error": f"深度相机 '{self.camera_id}' 未获取到有效深度图。"}
        d_min = float(pkt.meta.get("min_depth_m", 0.06))
        d_max = float(pkt.meta.get("max_depth_m", 1.50))
        vis = colorize_depth_m(pkt.depth_m, min_depth_m=d_min, max_depth_m=d_max, annotate_center=True)
        if max_width > 0 and vis.shape[1] > max_width:
            scale = max_width / float(vis.shape[1])
            vis = cv2.resize(
                vis,
                (max_width, max(1, int(round(vis.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            return b"", {"live": False, "error": "深度伪彩 JPEG 编码失败"}
        return buf.tobytes(), {**pkt.meta, "live": True, "camera_id": self.camera_id, "view": "depth"}


class DepthCameraSourceAdapter(CameraSource):
    """Zero-copy wrapper exposing any `DepthCameraAdapter` as a unified `CameraSource`."""

    def __init__(self, adapter: DepthCameraAdapter, descriptor: CameraDescriptor) -> None:
        desc = descriptor.model_copy(
            update={
                "has_depth": True,
                "modality": "rgbd",
                "is_simulation": adapter.is_simulation,
                "mount_mode": adapter.mount_mode,
                "driver": adapter.driver_name,
            }
        )
        super().__init__(desc)
        self._adapter = adapter

    @property
    def depth_adapter(self) -> DepthCameraAdapter:
        return self._adapter

    def connect(self) -> None:
        self._adapter.connect()

    def close(self) -> None:
        # Lifecycle owned by DepthCameraManager; do not double-close here unless standalone.
        return

    def is_online(self) -> bool:
        return self._adapter.is_online()

    def read_rgbd(self, *, timeout_s: float = 0.25) -> RgbdFramePacket | None:
        return self._adapter.read_rgbd(timeout_s=timeout_s)

    def read_rgb(self, *, timeout_s: float = 0.25) -> RgbFramePacket | None:
        pkt = self._adapter.read_rgbd(timeout_s=timeout_s)
        if pkt is None or pkt.rgb_bgr is None or pkt.rgb_bgr.size == 0:
            return None
        meta = {
            **pkt.meta,
            "camera_id": self.camera_id,
            "mount_mode": self.mount_mode,
            "modality": "rgbd",
            "has_depth": bool(pkt.depth_m is not None and pkt.depth_m.size > 0),
            "depth_scale": float(pkt.depth_scale),
            "live": True,
        }
        return RgbFramePacket(
            rgb_bgr=pkt.rgb_bgr.copy(),
            camera_id=self.camera_id,
            mount_mode=self.mount_mode,
            timestamp_monotonic=float(pkt.timestamp_monotonic or time.monotonic()),
            seq=int(pkt.seq),
            intrinsics_k=pkt.intrinsics_k.copy() if pkt.intrinsics_k is not None else None,
            dist_coeffs=pkt.dist_coeffs.copy() if pkt.dist_coeffs is not None else None,
            meta=meta,
        )

    def wait_latest_rgb(
        self,
        *,
        last_seq: int = -1,
        timeout_s: float = 0.05,
    ) -> RgbFramePacket | None:
        pkt = self._adapter.wait_latest_rgbd(last_seq=last_seq, timeout_s=timeout_s)
        if pkt is None or pkt.rgb_bgr is None or pkt.rgb_bgr.size == 0:
            return None
        return RgbFramePacket(
            rgb_bgr=pkt.rgb_bgr.copy(),
            camera_id=self.camera_id,
            mount_mode=self.mount_mode,
            timestamp_monotonic=float(pkt.timestamp_monotonic or time.monotonic()),
            seq=int(pkt.seq),
            intrinsics_k=pkt.intrinsics_k.copy() if pkt.intrinsics_k is not None else None,
            dist_coeffs=pkt.dist_coeffs.copy() if pkt.dist_coeffs is not None else None,
            meta={
                **pkt.meta,
                "camera_id": self.camera_id,
                "mount_mode": self.mount_mode,
                "modality": "rgbd",
                "has_depth": True,
                "live": True,
            },
        )

    def get_intrinsics(self) -> CameraIntrinsicsModel | None:
        return self._adapter.get_intrinsics()

    def get_live_stream_stats(self) -> dict[str, Any]:
        stats = dict(self._adapter.get_live_stream_stats())
        cfg = self._adapter.config
        online = bool(stats.get("online", self.is_online()))
        stats.update(
            {
                "camera_id": self.camera_id,
                "driver": self.driver_name,
                "mount_mode": self.mount_mode,
                "modality": "rgbd",
                "online": online,
                "configured_width": int(cfg.width),
                "configured_height": int(cfg.height),
                "configured_fps": int(cfg.fps),
                "actual_width": int(stats.get("actual_width") or cfg.width),
                "actual_height": int(stats.get("actual_height") or cfg.height),
                "reported_fps": float(stats.get("reported_fps") or cfg.fps),
                "measured_fps": float(stats.get("measured_fps") or 0.0),
                "has_live_frame": bool(stats.get("has_live_frame", online)),
                "serial_number": str(cfg.serial_number or self._descriptor.serial_number or ""),
                "min_depth_m": float(cfg.min_depth_m),
                "max_depth_m": float(cfg.max_depth_m),
                "stream_active": online,
            }
        )
        return stats

    def read_sensor_health(self) -> SensorHealth:
        return self._adapter.read_sensor_health()


class UsbCameraSource(CameraSource):
    """Per-device thread-safe V4L2 USB RGB / stereo camera source with dedicated background grabber."""

    def __init__(self, descriptor: CameraDescriptor) -> None:
        super().__init__(descriptor)
        self._lock = threading.RLock()
        self._cap_lock = threading.Lock()
        self._cap_left: cv2.VideoCapture | None = None
        self._cap_right: cv2.VideoCapture | None = None
        self._frame_lock = threading.Lock()
        self._frame_cond = threading.Condition(self._frame_lock)
        self._latest_packet: RgbFramePacket | None = None
        self._seq = 0
        self._stop_evt = threading.Event()
        self._grab_thread: threading.Thread | None = None
        self._last_consumer_at = 0.0
        self._idle_timeout_sec = 8.0
        self._fail_cooldown_until = 0.0
        self._last_error = ""
        self._frame_timestamps: deque[float] = deque(maxlen=30)
        self._actual_width = 0
        self._actual_height = 0
        self._reported_fps = 0.0
        self._actual_fourcc = ""
        self._last_frame_mono = 0.0

    def _left_device(self) -> int:
        if self._descriptor.device_index is not None:
            return int(self._descriptor.device_index)
        return int(self._descriptor.metadata.get("device", self._descriptor.metadata.get("left_device", 0)))

    def _right_device(self) -> int:
        if self._descriptor.right_device_index is not None:
            return int(self._descriptor.right_device_index)
        return int(self._descriptor.metadata.get("right_device", self._left_device() + 1))

    def _usb_mode(self) -> Literal["usb_mono", "usb_sbs", "usb_dual"]:
        drv = (self._descriptor.driver or "").strip().lower()
        if drv in ("usb_sbs", "stereo_sbs"):
            return "usb_sbs"
        if drv in ("usb_dual", "stereo_dual"):
            return "usb_dual"
        return "usb_mono"

    def _release_cap_locked(self) -> None:
        if self._cap_left is not None:
            try:
                self._cap_left.release()
            except Exception:
                pass
            self._cap_left = None
        if self._cap_right is not None:
            try:
                self._cap_right.release()
            except Exception:
                pass
            self._cap_right = None

    def close(self) -> None:
        with self._lock:
            self._stop_evt.set()
            th = self._grab_thread
            self._grab_thread = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.5)
        with self._cap_lock:
            self._release_cap_locked()
        with self._frame_cond:
            self._latest_packet = None
            self._frame_cond.notify_all()

    def is_online(self) -> bool:
        dev = self._left_device()
        is_depth_node, _ = is_depth_camera_v4l2_node(dev)
        if is_depth_node or is_v4l2_metadata_node(dev):
            return False
        with self._lock:
            if self._last_frame_mono > 0 and (time.monotonic() - self._last_frame_mono) <= 5.0:
                return True
            if self._fail_cooldown_until > time.monotonic():
                return False
        dev_path = Path(f"/dev/video{dev}")
        return dev_path.exists()

    def _record_stats_locked(self, w: int, h: int, cap: cv2.VideoCapture | None, now: float) -> dict[str, Any]:
        self._actual_width = int(w)
        self._actual_height = int(h)
        self._last_frame_mono = now
        self._frame_timestamps.append(now)
        if cap is not None:
            rep = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if 0.5 <= rep <= 240.0:
                self._reported_fps = rep
            fourcc = _decode_fourcc(float(cap.get(cv2.CAP_PROP_FOURCC) or 0.0))
            if fourcc:
                self._actual_fourcc = fourcc
        recent = [ts for ts in self._frame_timestamps if (now - ts) <= 2.5]
        measured = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) >= 2 and recent[-1] > recent[0] else 0.0
        return {
            "actual_width": self._actual_width,
            "actual_height": self._actual_height,
            "reported_fps": round(self._reported_fps, 1) if self._reported_fps > 0 else float(self._descriptor.fps),
            "measured_fps": round(measured, 1),
            "fourcc": self._actual_fourcc,
        }

    def _ensure_open_cap_locked(
        self,
        *,
        width_override: int | None = None,
        height_override: int | None = None,
    ) -> tuple[bool, str]:
        mode = self._usb_mode()
        w = width_override or int(self._descriptor.width)
        h = height_override or int(self._descriptor.height)
        fps = int(self._descriptor.fps)
        ldev = self._left_device()
        if not Path(f"/dev/video{ldev}").exists():
            return False, f"未找到 USB 摄像头设备 /dev/video{ldev}，请检查接线或改选设备号。"
        if is_v4l2_metadata_node(ldev):
            return False, f"/dev/video{ldev} 是 V4L2 元数据节点（非图像流），请改选视频流设备号。"
        is_depth_node, depth_name = is_depth_camera_v4l2_node(ldev)
        if is_depth_node:
            return (
                False,
                f"/dev/video{ldev} ({depth_name}) 是深度相机专用节点，不能作为普通 USB RGB 打开（会与深度相机冲突）；请在设备硬件页改选普通 USB 摄像头设备号。",
            )
        if mode == "usb_mono":
            if self._cap_left is None or not self._cap_left.isOpened():
                cap = open_usb_capture(ldev, w, h, fps)
                if cap is None:
                    return False, f"无法打开 USB 摄像头 /dev/video{ldev}（可能被占用或设备号不对）。"
                self._cap_left = cap
            return True, ""
        if mode == "usb_sbs":
            if self._cap_left is None or not self._cap_left.isOpened():
                cap = open_usb_capture(ldev, w * 2, h, fps)
                if cap is None:
                    return False, f"无法打开 USB 双目设备 /dev/video{ldev}。"
                self._cap_left = cap
            return True, ""
        rdev = self._right_device()
        if not Path(f"/dev/video{rdev}").exists():
            return False, f"未找到右目 USB 设备 /dev/video{rdev}。"
        if is_v4l2_metadata_node(rdev):
            return False, f"右目 /dev/video{rdev} 是 V4L2 元数据节点（非图像流）。"
        is_rdepth, rdepth_name = is_depth_camera_v4l2_node(rdev)
        if is_rdepth:
            return False, f"右目 /dev/video{rdev} ({rdepth_name}) 是深度相机专用节点，不能作为普通 USB 打开。"
        if self._cap_left is None or not self._cap_left.isOpened():
            cap_l = open_usb_capture(ldev, w, h, fps)
            if cap_l is None:
                return False, f"无法打开左目 /dev/video{ldev}。"
            self._cap_left = cap_l
        if self._cap_right is None or not self._cap_right.isOpened():
            cap_r = open_usb_capture(rdev, w, h, fps)
            if cap_r is None:
                self._release_cap_locked()
                return False, f"无法打开右目 /dev/video{rdev}。"
            self._cap_right = cap_r
        return True, ""

    def _read_once_cap_locked(
        self,
        *,
        allow_fallback: bool,
        flush_stale: bool = False,
    ) -> tuple[bool, np.ndarray | None, np.ndarray | None, dict[str, Any], str]:
        mode = self._usb_mode()
        ldev = self._left_device()
        was_left_open = self._cap_left is not None and self._cap_left.isOpened()
        was_right_open = self._cap_right is not None and self._cap_right.isOpened()
        opened, err = self._ensure_open_cap_locked()
        if not opened:
            return False, None, None, {}, err
        if flush_stale:
            if self._cap_left is not None:
                if was_left_open:
                    _drain_stale_usb_frames(self._cap_left, max_grabs=4)
                elif isinstance(self._cap_left, cv2.VideoCapture):
                    _drain_stale_usb_frames(self._cap_left, max_grabs=2)
            if self._cap_right is not None:
                if was_right_open:
                    _drain_stale_usb_frames(self._cap_right, max_grabs=4)
                elif isinstance(self._cap_right, cv2.VideoCapture):
                    _drain_stale_usb_frames(self._cap_right, max_grabs=2)
        if mode == "usb_mono" and self._cap_left is not None:
            ok, frame = self._cap_left.read()
            if ok and frame is not None and frame.size > 0:
                ts = time.monotonic()
                with self._lock:
                    self._last_error = ""
                    stats = self._record_stats_locked(frame.shape[1], frame.shape[0], self._cap_left, ts)
                return (
                    True,
                    frame.copy(),
                    None,
                    {
                        "source": "usb_mono",
                        "camera_mode": "monocular",
                        "camera_id": self.camera_id,
                        "mount_mode": self.mount_mode,
                        "modality": "rgb",
                        "device": ldev,
                        "live": True,
                        **stats,
                    },
                    "",
                )
            if allow_fallback and self._descriptor.width > 640:
                self._release_cap_locked()
                fb_ok, _ = self._ensure_open_cap_locked(width_override=640, height_override=480)
                if fb_ok and self._cap_left is not None:
                    ok_fb, frame_fb = self._cap_left.read()
                    if ok_fb and frame_fb is not None and frame_fb.size > 0:
                        ts = time.monotonic()
                        with self._lock:
                            self._last_error = ""
                            stats = self._record_stats_locked(frame_fb.shape[1], frame_fb.shape[0], self._cap_left, ts)
                        return (
                            True,
                            frame_fb.copy(),
                            None,
                            {
                                "source": "usb_mono",
                                "camera_mode": "monocular",
                                "camera_id": self.camera_id,
                                "mount_mode": self.mount_mode,
                                "modality": "rgb",
                                "device": ldev,
                                "resolution_fallback": "640x480",
                                "live": True,
                                **stats,
                            },
                            "",
                        )
            return False, None, None, {}, f"USB 摄像头 /dev/video{ldev} 读取超时。"

        if mode == "usb_sbs" and self._cap_left is not None:
            ok, frame = self._cap_left.read()
            if ok and frame is not None and frame.shape[1] >= 4:
                mid = frame.shape[1] // 2
                left, right = frame[:, :mid].copy(), frame[:, mid : mid * 2].copy()
                ts = time.monotonic()
                with self._lock:
                    self._last_error = ""
                    stats = self._record_stats_locked(left.shape[1], left.shape[0], self._cap_left, ts)
                return (
                    True,
                    left,
                    right,
                    {
                        "source": "usb_sbs",
                        "camera_mode": "stereo",
                        "camera_id": self.camera_id,
                        "mount_mode": self.mount_mode,
                        "modality": "stereo",
                        "device": ldev,
                        "live": True,
                        **stats,
                    },
                    "",
                )
            return False, None, None, {}, f"USB 双目 /dev/video{ldev} 读取超时。"

        if mode == "usb_dual" and self._cap_left is not None and self._cap_right is not None:
            ok_l, left = self._cap_left.read()
            ok_r, right = self._cap_right.read()
            if ok_l and ok_r and left is not None and right is not None:
                ts = time.monotonic()
                with self._lock:
                    self._last_error = ""
                    stats = self._record_stats_locked(left.shape[1], left.shape[0], self._cap_left, ts)
                return (
                    True,
                    left.copy(),
                    right.copy(),
                    {
                        "source": "usb_dual",
                        "camera_mode": "stereo",
                        "camera_id": self.camera_id,
                        "mount_mode": self.mount_mode,
                        "modality": "stereo",
                        "devices": [ldev, self._right_device()],
                        "live": True,
                        **stats,
                    },
                    "",
                )
            return False, None, None, {}, "双 USB 摄像头读取超时。"

        return False, None, None, {}, f"摄像头 '{self.camera_id}' 未知 USB 模式。"

    def _publish_packet(self, left: np.ndarray, right: np.ndarray | None, meta: dict[str, Any], ts: float) -> RgbFramePacket:
        with self._frame_cond:
            self._seq += 1
            pkt = RgbFramePacket(
                rgb_bgr=left,
                right_bgr=right,
                camera_id=self.camera_id,
                mount_mode=self.mount_mode,
                timestamp_monotonic=ts,
                seq=self._seq,
                meta={**meta, "seq": self._seq, "timestamp_monotonic": ts},
            )
            self._latest_packet = pkt
            self._frame_cond.notify_all()
            return pkt

    def _start_grabber(self) -> None:
        with self._lock:
            if self._grab_thread is not None and self._grab_thread.is_alive():
                return
            self._stop_evt.clear()
            th = threading.Thread(
                target=self._grab_loop,
                name=f"rebot-usb-cam-{self.camera_id}",
                daemon=True,
            )
            self._grab_thread = th
            th.start()

    def _grab_loop(self) -> None:
        fails = 0
        while not self._stop_evt.is_set():
            now = time.monotonic()
            with self._lock:
                is_idle = (now - self._last_consumer_at) > self._idle_timeout_sec
            if is_idle:
                # Release V4L2 device cleanly on idle exit so stale frames never linger in kernel buffers
                exited_idle = False
                with self._cap_lock:
                    with self._lock:
                        if (time.monotonic() - self._last_consumer_at) > self._idle_timeout_sec:
                            self._release_cap_locked()
                            self._grab_thread = None
                            exited_idle = True
                if exited_idle:
                    with self._frame_cond:
                        self._latest_packet = None
                        self._frame_cond.notify_all()
                    return
            t0 = time.monotonic()
            with self._cap_lock:
                ok, left, right, meta, err = self._read_once_cap_locked(allow_fallback=False)
            dt = time.monotonic() - t0
            if ok and left is not None:
                fails = 0
                self._publish_packet(left, right, meta, time.monotonic())
                if dt < 0.002:
                    self._stop_evt.wait(0.005)
                continue
            fails += 1
            if fails < 8:
                self._stop_evt.wait(0.015)
                continue
            with self._cap_lock:
                self._release_cap_locked()
            with self._lock:
                self._last_error = err or f"USB 摄像头 '{self.camera_id}' 连续采帧失败"
                self._fail_cooldown_until = time.monotonic() + 2.0
                self._grab_thread = None
            with self._frame_cond:
                self._latest_packet = None
                self._frame_cond.notify_all()
            return

    def read_rgb(self, *, timeout_s: float = 0.25) -> RgbFramePacket | None:
        _ = timeout_s
        now = time.monotonic()
        with self._lock:
            self._last_consumer_at = now
            alive = self._grab_thread is not None and self._grab_thread.is_alive()
        if alive:
            with self._frame_lock:
                pkt = self._latest_packet
                if pkt is not None and (now - pkt.timestamp_monotonic) <= 0.5:
                    return RgbFramePacket(
                        rgb_bgr=pkt.rgb_bgr.copy(),
                        right_bgr=pkt.right_bgr.copy() if pkt.right_bgr is not None else None,
                        camera_id=pkt.camera_id,
                        mount_mode=pkt.mount_mode,
                        timestamp_monotonic=pkt.timestamp_monotonic,
                        seq=pkt.seq,
                        meta=dict(pkt.meta),
                    )
        with self._cap_lock:
            with self._lock:
                now = time.monotonic()
                self._last_consumer_at = now
                if now < self._fail_cooldown_until:
                    return None
            ok, left, right, meta, err = self._read_once_cap_locked(
                allow_fallback=True,
                flush_stale=True,
            )
            if ok and left is not None:
                pkt = self._publish_packet(left, right, meta, time.monotonic())
                self._start_grabber()
                return RgbFramePacket(
                    rgb_bgr=pkt.rgb_bgr.copy(),
                    right_bgr=pkt.right_bgr.copy() if pkt.right_bgr is not None else None,
                    camera_id=pkt.camera_id,
                    mount_mode=pkt.mount_mode,
                    timestamp_monotonic=pkt.timestamp_monotonic,
                    seq=pkt.seq,
                    meta=dict(pkt.meta),
                )
            self._release_cap_locked()
            with self._lock:
                self._last_error = err
                cooldown = 6.0 if ("专用节点" in err or "元数据节点" in err or "未找到" in err) else 2.5
                self._fail_cooldown_until = time.monotonic() + cooldown
            return None

    def capture_jpeg(
        self,
        *,
        view: str = "primary",
        max_width: int = 640,
        jpeg_quality: int = 80,
        timeout_s: float = 0.35,
    ) -> tuple[bytes, int, int, dict[str, Any]]:
        """Capture a guaranteed post-call fresh JPEG frame (advances 1 live tick when grabber is running)."""
        with self._lock:
            alive = self._grab_thread is not None and self._grab_thread.is_alive()
        if alive:
            with self._frame_lock:
                cur_seq = self._seq
            self.wait_latest_rgb(last_seq=cur_seq, timeout_s=min(0.15, max(0.05, float(timeout_s))))
        return super().capture_jpeg(
            view=view,
            max_width=max_width,
            jpeg_quality=jpeg_quality,
            timeout_s=timeout_s,
        )

    def wait_latest_rgb(self, *, last_seq: int = -1, timeout_s: float = 0.05) -> RgbFramePacket | None:
        with self._lock:
            self._last_consumer_at = time.monotonic()
            alive = self._grab_thread is not None and self._grab_thread.is_alive()
        if not alive:
            return self.read_rgb(timeout_s=timeout_s)
        deadline = time.monotonic() + max(0.001, float(timeout_s))
        with self._frame_cond:
            while True:
                pkt = self._latest_packet
                if pkt is not None and pkt.seq != last_seq:
                    return RgbFramePacket(
                        rgb_bgr=pkt.rgb_bgr.copy(),
                        right_bgr=pkt.right_bgr.copy() if pkt.right_bgr is not None else None,
                        camera_id=pkt.camera_id,
                        mount_mode=pkt.mount_mode,
                        timestamp_monotonic=pkt.timestamp_monotonic,
                        seq=pkt.seq,
                        meta=dict(pkt.meta),
                    )
                if pkt is None:
                    break
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return None
                self._frame_cond.wait(timeout=rem)
        return self.read_rgb(timeout_s=timeout_s)

    def get_live_stream_stats(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            has_live = self._actual_width > 0 and self._actual_height > 0
            recent = [ts for ts in self._frame_timestamps if (now - ts) <= 2.5]
            measured = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) >= 2 and recent[-1] > recent[0] else 0.0
            active = bool(self._last_frame_mono > 0 and (now - self._last_frame_mono) <= 2.5)
            return {
                "camera_id": self.camera_id,
                "driver": self.driver_name,
                "mount_mode": self.mount_mode,
                "modality": self.modality,
                "online": self.is_online(),
                "configured_width": int(self._descriptor.width),
                "configured_height": int(self._descriptor.height),
                "configured_fps": int(self._descriptor.fps),
                "actual_width": int(self._actual_width if has_live else self._descriptor.width),
                "actual_height": int(self._actual_height if has_live else self._descriptor.height),
                "has_live_frame": has_live,
                "reported_fps": round(self._reported_fps, 1) if self._reported_fps > 0 else float(self._descriptor.fps),
                "measured_fps": round(measured, 1) if active else 0.0,
                "fourcc": self._actual_fourcc,
                "stream_active": active,
                "device": self._left_device(),
                "right_device": self._right_device() if self._usb_mode() == "usb_dual" else None,
            }

    def read_sensor_health(self) -> SensorHealth:
        online = self.is_online()
        with self._lock:
            last_ts = self._last_frame_mono
            err = self._last_error
        return SensorHealth(
            sensor_id=self._descriptor.sensor_id or self.camera_id,
            status="online" if online else "offline",
            safety_critical=False,
            fps=float(self._descriptor.fps) if online else 0.0,
            last_heartbeat=last_ts or (time.monotonic() if online else 0.0),
            error_message="" if online else (err or f"USB 摄像头 /dev/video{self._left_device()} 离线"),
        )


class MujocoRgbCameraSource(CameraSource):
    """MuJoCo HTTP-bridged pure-RGB camera source (`wrist_rgb`, `overhead_rgb`, `third_person`)."""

    def __init__(self, descriptor: CameraDescriptor, *, robot: RobotAdapter) -> None:
        desc = descriptor.model_copy(update={"has_depth": False, "modality": "rgb", "is_simulation": True})
        super().__init__(desc)
        self._robot = robot
        self._lock = threading.RLock()
        self._seq = 0
        self._last_frame_mono = 0.0
        self._last_error = ""
        self._intrinsics: CameraIntrinsicsModel | None = None

    def _camera_name(self) -> str:
        if self._descriptor.camera_name:
            return self._descriptor.camera_name
        if self._descriptor.mount_mode == "eye_to_hand":
            return "overhead_rgb"
        if self._descriptor.mount_mode == "observer":
            return "third_person"
        return "wrist_rgb"

    def is_online(self) -> bool:
        return self._robot.is_online()

    def read_rgb(self, *, timeout_s: float = 0.25) -> RgbFramePacket | None:
        _ = timeout_s
        if not self._robot.is_online():
            with self._lock:
                self._last_error = "MuJoCo 仿真进程离线"
            return None
        cam_name = self._camera_name()
        bgr, _, rmeta = self._robot.render_camera_frame(
            cam_name, int(self._descriptor.width), int(self._descriptor.height), include_depth=False
        )
        if bgr is None or not rmeta.get("live"):
            with self._lock:
                self._last_error = str(rmeta.get("error") or f"MuJoCo 相机 '{cam_name}' 渲染失败")
            return None
        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        raw_k = rmeta.get("intrinsics_k")
        if raw_k is not None:
            k_mat = np.asarray(raw_k, dtype=np.float64).reshape(3, 3)
        else:
            fovy = float(rmeta.get("fovy_deg") or (47.0 if cam_name == "wrist_rgb" else 54.0))
            k_mat = intrinsics_from_fovy(w, h, fovy)
        ts = time.monotonic()
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._last_frame_mono = ts
            self._last_error = ""
            self._intrinsics = CameraIntrinsicsModel.from_matrix(k_mat, w, h)
        src_tag = (
            "mujoco_wrist"
            if cam_name == "wrist_rgb"
            else ("mujoco_overhead" if cam_name == "overhead_rgb" else "mujoco_side")
        )
        meta: dict[str, Any] = {
            "source": src_tag,
            "driver": self.driver_name,
            "camera_name": cam_name,
            "camera_id": self.camera_id,
            "mount_mode": self.mount_mode,
            "hand_eye_mode": str(rmeta.get("hand_eye_mode") or self.mount_mode),
            "modality": "rgb",
            "live": True,
            "actual_width": w,
            "actual_height": h,
            "reported_fps": float(self._descriptor.fps),
            "measured_fps": float(self._descriptor.fps),
            "fourcc": "MJ_RGB",
            "sim_time": rmeta.get("sim_time"),
            "seq": seq,
            "timestamp_monotonic": ts,
        }
        if rmeta.get("t_ee_cam_4x4") is not None:
            meta["t_ee_cam_4x4"] = rmeta["t_ee_cam_4x4"]
        if rmeta.get("t_base_cam_4x4") is not None:
            meta["t_base_cam_4x4"] = rmeta["t_base_cam_4x4"]
        return RgbFramePacket(
            rgb_bgr=bgr,
            camera_id=self.camera_id,
            mount_mode=self.mount_mode,
            timestamp_monotonic=ts,
            seq=seq,
            intrinsics_k=k_mat,
            dist_coeffs=np.zeros(5, dtype=np.float64),
            meta=meta,
        )

    def get_intrinsics(self) -> CameraIntrinsicsModel | None:
        with self._lock:
            if self._intrinsics is not None:
                return self._intrinsics.model_copy(deep=True)
        cam_name = self._camera_name()
        fovy = 47.0 if cam_name == "wrist_rgb" else 54.0
        k = intrinsics_from_fovy(self._descriptor.width, self._descriptor.height, fovy)
        return CameraIntrinsicsModel.from_matrix(k, self._descriptor.width, self._descriptor.height)

    def read_sensor_health(self) -> SensorHealth:
        online = self.is_online()
        with self._lock:
            last_ts = self._last_frame_mono
            err = self._last_error
        return SensorHealth(
            sensor_id=self._descriptor.sensor_id or self.camera_id,
            status="online" if online else "offline",
            safety_critical=False,
            fps=float(self._descriptor.fps) if online else 0.0,
            last_heartbeat=last_ts or (time.monotonic() if online else 0.0),
            error_message="" if online else (err or "MuJoCo 仿真进程离线"),
        )


class MockRgbCameraSource(CameraSource):
    """Deterministic pinhole synthetic pure-RGB camera for multi-camera testing without depth."""

    DEFAULT_T_EE_CAM = np.array(
        [
            [0.0, 0.0, 1.0, -0.095],
            [-1.0, 0.0, 0.0, 0.000],
            [0.0, -1.0, 0.0, 0.055],
            [0.0, 0.0, 0.0, 1.000],
        ],
        dtype=np.float64,
    )
    DEFAULT_T_BASE_CAM = np.array(
        [
            [0.0, -1.0, 0.0, 0.33],
            [-1.0, 0.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.72],
            [0.0, 0.0, 0.0, 1.00],
        ],
        dtype=np.float64,
    )

    def __init__(
        self,
        descriptor: CameraDescriptor,
        *,
        robot: RobotAdapter | None = None,
        t_hand_eye_4x4: np.ndarray | None = None,
    ) -> None:
        desc = descriptor.model_copy(update={"has_depth": False, "modality": "rgb", "is_simulation": True})
        super().__init__(desc)
        self._robot = robot
        self._lock = threading.RLock()
        self._online = True
        self._seq = 0
        self._last_frame_mono = 0.0
        extra_t = (descriptor.metadata or {}).get("hand_eye_matrix_4x4")
        if t_hand_eye_4x4 is not None:
            self._t_hand_eye = np.asarray(t_hand_eye_4x4, dtype=np.float64).reshape(4, 4)
        elif extra_t is not None:
            self._t_hand_eye = np.asarray(extra_t, dtype=np.float64).reshape(4, 4)
        elif descriptor.mount_mode == "eye_to_hand":
            self._t_hand_eye = self.DEFAULT_T_BASE_CAM.copy()
        else:
            self._t_hand_eye = self.DEFAULT_T_EE_CAM.copy()

    def hand_eye_matrix(self) -> np.ndarray:
        with self._lock:
            return self._t_hand_eye.copy()

    def set_online(self, online: bool) -> None:
        with self._lock:
            self._online = bool(online)

    def is_online(self) -> bool:
        with self._lock:
            if not self._online:
                return False
        if self._robot is not None:
            sensors = self._robot.read_sensor_health()
            sh = sensors.get(self._descriptor.sensor_id)
            if sh is not None and sh.status in ("offline", "not_installed"):
                return False
        return True

    def _intrinsics_matrix(self) -> np.ndarray:
        w, h = float(self._descriptor.width), float(self._descriptor.height)
        fx = 440.0 * (w / 640.0)
        fy = 440.0 * (h / 480.0)
        return np.array([[fx, 0.0, w * 0.5], [0.0, fy, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _compute_t_base_cam(self) -> np.ndarray:
        with self._lock:
            t_he = self._t_hand_eye.copy()
        if self.mount_mode != "eye_in_hand":
            return t_he
        if self._robot is None:
            t_be = _make_t4(_euler_rpy_to_matrix(0.0, math.pi / 2.0, 0.0), np.array([0.30, 0.0, 0.34]))
        else:
            p = self._robot.read_arm_state().ee_pose
            t_be = _make_t4(_euler_rpy_to_matrix(p.roll, p.pitch, p.yaw), np.array([p.x, p.y, p.z]))
        return t_be @ t_he

    def read_rgb(self, *, timeout_s: float = 0.25) -> RgbFramePacket | None:
        _ = timeout_s
        if not self.is_online():
            return None
        w, h = int(self._descriptor.width), int(self._descriptor.height)
        k_mat = self._intrinsics_matrix()
        fx, fy, cx, cy = float(k_mat[0, 0]), float(k_mat[1, 1]), float(k_mat[0, 2]), float(k_mat[1, 2])
        t_base_cam = self._compute_t_base_cam()
        t_cam_base = _invert_t4(t_base_cam)

        rgb_bgr = np.full((h, w, 3), (128, 148, 168), dtype=np.uint8)
        rendered_boxes: list[dict[str, Any]] = []
        objects = []
        if self._robot is not None:
            try:
                objects = self._robot.capture_camera_objects()
            except Exception:
                objects = []

        for obj in objects:
            dims = list(obj.dimensions_m or [0.04, 0.04, 0.04])
            dx, dy, dz = float(dims[0]), float(dims[1]), float(dims[2])
            ox, oy, oz = float(obj.pose.x), float(obj.pose.y), float(obj.pose.z)
            # Project footprint corners on desk plane z=0 and top plane z=oz+dz/2
            z_bot = max(0.0, oz - 0.5 * dz)
            corners_base = np.array(
                [
                    [ox - 0.5 * dx, oy - 0.5 * dy, z_bot, 1.0],
                    [ox + 0.5 * dx, oy - 0.5 * dy, z_bot, 1.0],
                    [ox + 0.5 * dx, oy + 0.5 * dy, z_bot, 1.0],
                    [ox - 0.5 * dx, oy + 0.5 * dy, z_bot, 1.0],
                ],
                dtype=np.float64,
            )
            pts_cam = (t_cam_base @ corners_base.T).T
            if np.any(pts_cam[:, 2] <= 0.03):
                continue
            us = fx * (pts_cam[:, 0] / pts_cam[:, 2]) + cx
            vs = fy * (pts_cam[:, 1] / pts_cam[:, 2]) + cy
            x1 = max(0, int(math.floor(float(us.min()))))
            y1 = max(0, int(math.floor(float(vs.min()))))
            x2 = min(w - 1, int(math.ceil(float(us.max()))))
            y2 = min(h - 1, int(math.ceil(float(vs.max()))))
            if x2 <= x1 + 2 or y2 <= y1 + 2:
                continue
            color = _color_for_object(obj.label, obj.category)
            cv2.rectangle(rgb_bgr, (x1, y1), (x2, y2), color, -1)
            rendered_boxes.append(
                {
                    "object_id": obj.object_id,
                    "label": obj.label,
                    "category": obj.category,
                    "bbox_norm": [
                        round(x1 / float(w), 4),
                        round(y1 / float(h), 4),
                        round(x2 / float(w), 4),
                        round(y2 / float(h), 4),
                    ],
                }
            )

        ts = time.monotonic()
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._last_frame_mono = ts
            t_he = self._t_hand_eye.copy()

        cv2.putText(
            rgb_bgr,
            f"SIM RGB ({self.camera_id} · {self.mount_mode})",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 246, 255),
            1,
            cv2.LINE_AA,
        )
        return RgbFramePacket(
            rgb_bgr=rgb_bgr,
            camera_id=self.camera_id,
            mount_mode=self.mount_mode,
            timestamp_monotonic=ts,
            seq=seq,
            intrinsics_k=k_mat,
            dist_coeffs=np.zeros(5, dtype=np.float64),
            meta={
                "source": "mock_rgb",
                "driver": "mock_rgb",
                "camera_id": self.camera_id,
                "mount_mode": self.mount_mode,
                "hand_eye_mode": self.mount_mode,
                "modality": "rgb",
                "live": True,
                "actual_width": w,
                "actual_height": h,
                "reported_fps": float(self._descriptor.fps),
                "measured_fps": float(self._descriptor.fps),
                "fourcc": "MOCK_RGB",
                "rendered_objects": rendered_boxes,
                "t_ee_cam_4x4": t_he.tolist() if self.mount_mode == "eye_in_hand" else None,
                "t_base_cam_4x4": t_he.tolist() if self.mount_mode == "eye_to_hand" else None,
                "seq": seq,
                "timestamp_monotonic": ts,
            },
        )

    def get_intrinsics(self) -> CameraIntrinsicsModel | None:
        return CameraIntrinsicsModel.from_matrix(
            self._intrinsics_matrix(), self._descriptor.width, self._descriptor.height
        )

    def read_sensor_health(self) -> SensorHealth:
        online = self.is_online()
        return SensorHealth(
            sensor_id=self._descriptor.sensor_id or self.camera_id,
            status="online" if online else "offline",
            safety_critical=False,
            fps=float(self._descriptor.fps) if online else 0.0,
            last_heartbeat=self._last_frame_mono or (time.monotonic() if online else 0.0),
            error_message="" if online else f"Mock RGB camera '{self.camera_id}' offline",
        )

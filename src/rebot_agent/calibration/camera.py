"""Monocular & Stereo USB camera manager supporting:
- Monocular USB camera (`usb_mono`, single /dev/videoX)
- Side-by-side binocular USB cameras (`usb_sbs`, single /dev/videoX frame split L|R)
- Dual USB cameras (`usb_dual`, two separate /dev/videoX devices)
- High-fidelity 3D-projected synthetic ChArUco cameras (`mock_mono` & `mock_stereo`) whose
  rendered views obey exact pinhole geometry, radial/tangential lens distortion, 60mm baseline
  (in stereo), and the robot's 6-DOF end-effector pose so real OpenCV ChArUco mono/stereo/hand-eye
  solvers converge cleanly.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rebot_agent.calibration.charuco import (
    create_charuco_board,
    create_charuco_detector,
    detect_charuco_board,
    draw_charuco_overlay,
    generate_charuco_texture,
)
from rebot_agent.calibration.models import (
    DEPTH_SOURCE_TYPES,
    MUJOCO_CAMERA_NAME_MAP,
    MUJOCO_SOURCE_TYPES,
    SIMULATION_SOURCE_TYPES,
    CameraMode,
    CameraStreamConfig,
    HandEyeMode,
    StereoCameraSourceType,
    source_type_to_camera_mode,
)
from rebot_agent.hardware.base import RobotAdapter
from rebot_agent.hardware.cameras.base import RgbdFramePacket, colorize_depth_m

logger = logging.getLogger("rebot_agent.calibration.camera")


@dataclass
class CameraFramePacket:
    """Latest captured frame bundle from the dedicated background USB grabber thread."""

    left_bgr: np.ndarray
    right_bgr: np.ndarray | None
    meta: dict[str, Any]
    seq: int
    timestamp_monotonic: float
    config_gen: int


def euler_rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert ZYX Euler angles (roll, pitch, yaw in rad) to a 3x3 rotation matrix."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def matrix_to_euler_rpy(rot: np.ndarray) -> tuple[float, float, float]:
    """Extract (roll, pitch, yaw) in radians from a 3x3 rotation matrix (ZYX convention)."""
    sy = math.sqrt(float(rot[0, 0] ** 2 + rot[1, 0] ** 2))
    singular = sy < 1e-6
    if not singular:
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        pitch = math.atan2(float(-rot[2, 0]), sy)
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        roll = math.atan2(float(-rot[1, 2]), float(rot[1, 1]))
        pitch = math.atan2(float(-rot[2, 0]), sy)
        yaw = 0.0
    return roll, pitch, yaw


def make_transform_4x4(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans.reshape(3)
    return mat


def invert_transform_4x4(mat: np.ndarray) -> np.ndarray:
    rot = mat[:3, :3]
    trans = mat[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot.T
    inv[:3, 3] = -(rot.T @ trans)
    return inv


def _is_v4l2_metadata_node(device: int) -> bool:
    """Return True if Linux sysfs marks `/dev/video<device>` as a V4L2 metadata/non-capture node."""
    sys_idx_file = Path(f"/sys/class/video4linux/video{int(device)}/index")
    if not sys_idx_file.exists():
        return False
    try:
        return int(sys_idx_file.read_text(encoding="utf-8").strip()) > 0
    except ValueError:
        return False


def _open_usb_capture(
    device: int,
    width: int,
    height: int,
    fps: int,
    *,
    use_mjpg: bool = True,
) -> cv2.VideoCapture | None:
    """Open a USB V4L2 camera with MJPG FourCC and single-frame buffer to avoid Linux select() timeouts."""
    backend = getattr(cv2, "CAP_V4L2", cv2.CAP_ANY)
    cap = cv2.VideoCapture(int(device), backend)
    if not cap.isOpened() and backend != cv2.CAP_ANY:
        cap.release()
        cap = cv2.VideoCapture(int(device))
    if not cap.isOpened():
        cap.release()
        return None

    # Set MJPG BEFORE width/height so 720p/1080p UVC streams don't stall on uncompressed YUYV bandwidth
    if use_mjpg:
        with_mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        cap.set(cv2.CAP_PROP_FOURCC, float(with_mjpg))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    cap.set(cv2.CAP_PROP_FPS, int(fps))
    return cap


def list_usb_video_devices() -> list[dict[str, Any]]:
    """Enumerate available Linux /dev/video* devices (tagging metadata & depth-camera nodes)."""
    from rebot_agent.hardware.cameras.sources import list_usb_video_devices as _list_usb

    return _list_usb()


class StereoCameraManager:
    """Thread-safe monocular/stereo USB & synthetic ChArUco camera provider."""

    # Ground-truth synthetic camera rig parameters (used ONLY in mock_mono / mock_stereo modes)
    # Realistic ~72 deg HFOV desktop USB camera at 640x480
    MOCK_K_LEFT = np.array(
        [[440.0, 0.0, 320.0], [0.0, 440.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    MOCK_K_RIGHT = np.array(
        [[441.5, 0.0, 318.5], [0.0, 441.5, 241.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    MOCK_DIST_LEFT = np.array([-0.04, 0.015, 0.0, 0.0, 0.0], dtype=np.float64)
    MOCK_DIST_RIGHT = np.array([-0.038, 0.012, 0.0, 0.0, 0.0], dtype=np.float64)
    MOCK_BASELINE_M = 0.060  # 60mm stereo baseline
    # Stereo right camera relative to left camera: X_right = R * X_left + T (T_x = -baseline)
    MOCK_R_LR = euler_rpy_to_matrix(0.002, -0.003, 0.001)
    MOCK_T_LR = np.array([-MOCK_BASELINE_M, 0.0005, -0.0004], dtype=np.float64)

    # Ground-truth synthetic hand-eye transforms
    # Eye-in-hand: camera mounted on wrist looking downward (+Z_cam along -Z_ee)
    MOCK_T_EE_CAM = make_transform_4x4(
        euler_rpy_to_matrix(math.pi, 0.0, 0.0),
        np.array([0.045, -0.015, 0.030], dtype=np.float64),
    )
    # Fixed ChArUco board face-up on desk for eye-in-hand (+Z_board points into desk along +Z_cam)
    MOCK_T_BASE_BOARD = make_transform_4x4(
        euler_rpy_to_matrix(math.pi, 0.0, 0.0),
        np.array([0.33, 0.0, 0.02], dtype=np.float64),
    )
    # Eye-to-hand: fixed overhead camera watching desk workspace
    MOCK_T_BASE_CAM = make_transform_4x4(
        euler_rpy_to_matrix(math.pi, 0.08, 0.0),
        np.array([0.36, 0.0, 0.68], dtype=np.float64),
    )
    # ChArUco board attached face-up to end-effector for eye-to-hand (+Z_board along +Z_cam)
    MOCK_T_EE_BOARD = make_transform_4x4(
        euler_rpy_to_matrix(math.pi, 0.0, 0.0),
        np.array([0.0, 0.0, 0.03], dtype=np.float64),
    )

    _SYNTH_PX_PER_SQUARE = 120
    _SYNTH_MARGIN_PX = 48
    _SYNTH_SUPERSAMPLE = 2

    def __init__(
        self,
        robot: RobotAdapter,
        config: CameraStreamConfig | None = None,
        *,
        depth_cameras: Any | None = None,
    ) -> None:
        self._robot = robot
        self._config = config or CameraStreamConfig()
        self._depth_cameras = depth_cameras
        self._hand_eye_mode: HandEyeMode = HandEyeMode.EYE_IN_HAND
        self._lock = threading.RLock()
        self._cap_lock = threading.Lock()
        self._cap_left: cv2.VideoCapture | None = None
        self._cap_right: cv2.VideoCapture | None = None
        self._usb_fail_cooldown_until: float = 0.0
        self._usb_last_error: str = ""
        # Dedicated background USB grabber (drains V4L2 queue with zero contention across tracking & Web MJPEG)
        self._usb_frame_lock = threading.Lock()
        self._usb_frame_cond = threading.Condition(self._usb_frame_lock)
        self._latest_usb_packet: CameraFramePacket | None = None
        self._usb_seq: int = 0
        self._usb_config_gen: int = 0
        self._usb_grab_stop = threading.Event()
        self._usb_grab_thread: threading.Thread | None = None
        self._last_usb_consumer_at: float = 0.0
        self._usb_idle_timeout_sec: float = 8.0
        self._mock_seq: int = 0
        self._override_ee_pose: tuple[float, float, float, float, float, float] | None = None
        # Cached synthetic ChArUco texture and supersampled undistorted camera rays
        self._tex_cache_key: tuple[Any, ...] | None = None
        self._tex_cache_bgr: np.ndarray | None = None
        self._rays_cache: dict[tuple[str, int, int], np.ndarray] = {}
        # Live resolution & frame-rate telemetry (updated on each captured frame)
        self._frame_timestamps: deque[float] = deque(maxlen=30)
        self._actual_width: int = 0
        self._actual_height: int = 0
        self._reported_fps: float = 0.0
        self._actual_fourcc: str = ""
        self._last_frame_mono: float = 0.0

    @staticmethod
    def _decode_fourcc(code: float) -> str:
        val = int(round(code))
        if val <= 0:
            return ""
        chars = [chr((val >> (8 * i)) & 0xFF) for i in range(4)]
        text = "".join(c for c in chars if 32 <= ord(c) < 127).strip()
        return text

    def _reset_live_stats_locked(self) -> None:
        self._frame_timestamps.clear()
        self._actual_width = 0
        self._actual_height = 0
        self._reported_fps = 0.0
        self._actual_fourcc = ""
        self._last_frame_mono = 0.0

    def _compute_measured_fps_locked(self, now: float) -> float:
        recent = [ts for ts in self._frame_timestamps if (now - ts) <= 2.5]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        if span <= 1e-4:
            return 0.0
        return (len(recent) - 1) / span

    def _record_frame_stats_locked(
        self,
        width: int,
        height: int,
        *,
        cap: cv2.VideoCapture | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = time.monotonic() if now is None else now
        self._actual_width = int(width)
        self._actual_height = int(height)
        self._last_frame_mono = ts
        self._frame_timestamps.append(ts)
        if cap is not None:
            get_prop = getattr(cap, "get", None)
            if callable(get_prop):
                rep = float(get_prop(cv2.CAP_PROP_FPS) or 0.0)
                if 0.5 <= rep <= 240.0:
                    self._reported_fps = rep
                fourcc = self._decode_fourcc(float(get_prop(cv2.CAP_PROP_FOURCC) or 0.0))
                if fourcc:
                    self._actual_fourcc = fourcc
        else:
            self._reported_fps = float(self._config.fps)
            self._actual_fourcc = "SIM"
        measured = self._compute_measured_fps_locked(ts)
        return {
            "actual_width": self._actual_width,
            "actual_height": self._actual_height,
            "reported_fps": round(self._reported_fps, 1) if self._reported_fps > 0 else float(self._config.fps),
            "measured_fps": round(measured, 1),
            "fourcc": self._actual_fourcc,
        }

    def get_live_stream_stats(self) -> dict[str, Any]:
        """Return non-blocking snapshot of configured vs actual resolution and frame rate."""
        with self._lock:
            cfg = self._config
            now = time.monotonic()
            measured = self._compute_measured_fps_locked(now)
            has_live = self._actual_width > 0 and self._actual_height > 0
            age = round(max(0.0, now - self._last_frame_mono), 2) if self._last_frame_mono > 0 else None
            stream_active = bool(self._last_frame_mono > 0 and (now - self._last_frame_mono) <= 2.5)
            return {
                "configured_width": int(cfg.width),
                "configured_height": int(cfg.height),
                "configured_fps": int(cfg.fps),
                "actual_width": int(self._actual_width if has_live else cfg.width),
                "actual_height": int(self._actual_height if has_live else cfg.height),
                "has_live_frame": has_live,
                "reported_fps": (
                    round(self._reported_fps, 1) if self._reported_fps > 0 else float(cfg.fps)
                ),
                "measured_fps": round(measured, 1) if stream_active else 0.0,
                "fourcc": self._actual_fourcc
                or ("SIM" if cfg.source_type in SIMULATION_SOURCE_TYPES else ""),
                "stream_active": stream_active,
                "last_frame_age_sec": age,
            }

    def set_depth_cameras(self, depth_cameras: Any | None) -> None:
        with self._lock:
            self._depth_cameras = depth_cameras

    def _resolve_depth_adapter(self, cfg: CameraStreamConfig) -> Any | None:
        mgr = self._depth_cameras
        if mgr is None:
            return None
        adapter = mgr.get_source(cfg.depth_camera_id or None)
        if adapter is None:
            driver_map = {
                StereoCameraSourceType.REALSENSE_RGBD: cfg.depth_driver or "realsense",
                StereoCameraSourceType.DEPTH_CAMERA: cfg.depth_driver or "realsense",
                StereoCameraSourceType.MUJOCO_WRIST_RGBD: "mujoco_wrist_rgbd",
                StereoCameraSourceType.MUJOCO_OVERHEAD_RGBD: "mujoco_overhead_rgbd",
                StereoCameraSourceType.MOCK_RGBD: "mock_rgbd",
            }
            drv = driver_map.get(cfg.source_type)
            if drv:
                mount = (
                    "eye_to_hand"
                    if cfg.source_type == StereoCameraSourceType.MUJOCO_OVERHEAD_RGBD
                    else self._hand_eye_mode.value
                )
                try:
                    adapter = mgr.reconfigure_camera(
                        cfg.depth_camera_id or "camera",
                        driver=drv,
                        serial_number=cfg.depth_serial,
                        width=cfg.width,
                        height=cfg.height,
                        fps=cfg.fps,
                        mount_mode=mount,
                        camera_name=(
                            "overhead_rgb"
                            if cfg.source_type == StereoCameraSourceType.MUJOCO_OVERHEAD_RGBD
                            else ("wrist_rgb" if cfg.source_type == StereoCameraSourceType.MUJOCO_WRIST_RGBD else None)
                        ),
                    )
                except Exception as exc:
                    logger.warning("Failed to lazily configure depth adapter (%s): %s", drv, exc)
                    return None
        return adapter

    def capture_rgbd(self, *, camera_id: str | None = None, timeout_s: float = 0.25) -> RgbdFramePacket | None:
        """Capture an aligned RGB-D frame from the active or specified depth camera adapter."""
        with self._lock:
            cfg = self._config
            mgr = self._depth_cameras
        if mgr is None:
            return None
        adapter = mgr.get_source(camera_id) if camera_id else self._resolve_depth_adapter(cfg)
        if adapter is None:
            return None
        return adapter.read_rgbd(timeout_s=timeout_s)

    def render_depth_preview_jpeg(
        self,
        *,
        camera_id: str | None = None,
        max_width: int = 640,
        jpeg_quality: int = 82,
    ) -> tuple[bytes, dict[str, Any]]:
        """Render a Turbo-colorized metric depth preview JPEG from the active depth camera."""
        pkt = self.capture_rgbd(camera_id=camera_id, timeout_s=0.35)
        if pkt is None or pkt.depth_m is None or pkt.depth_m.size == 0:
            return b"", {"live": False, "error": "当前未获取到有效深度图，请检查深度相机连接。"}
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
        return buf.tobytes(), {**pkt.meta, "live": True, "view": "depth"}

    @property
    def config(self) -> CameraStreamConfig:
        with self._lock:
            return self._config.model_copy(deep=True)

    def set_hand_eye_mode(self, mode: HandEyeMode) -> None:
        with self._lock:
            self._hand_eye_mode = mode

    def set_mock_ee_pose_override(
        self, pose_6d: tuple[float, float, float, float, float, float] | None
    ) -> None:
        """Allow automated calibration capture in simulation to drive full 6-DOF roll/pitch/yaw."""
        with self._lock:
            self._override_ee_pose = pose_6d

    def update_config(
        self, updates: dict[str, Any], *, reconfigure_depth: bool = True
    ) -> CameraStreamConfig:
        old_thread: threading.Thread | None = None
        with self._lock:
            merged = {**self._config.model_dump(), **updates}
            has_mode = "camera_mode" in updates and updates["camera_mode"] is not None
            has_source = "source_type" in updates and updates["source_type"] is not None

            if has_mode and not has_source:
                target_mode = CameraMode(updates["camera_mode"])
                cur_src = self._config.source_type
                if target_mode == CameraMode.MONOCULAR and source_type_to_camera_mode(cur_src) != CameraMode.MONOCULAR:
                    merged["source_type"] = (
                        StereoCameraSourceType.MOCK_MONO
                        if cur_src in SIMULATION_SOURCE_TYPES
                        else StereoCameraSourceType.USB_MONO
                    )
                elif target_mode == CameraMode.STEREO and source_type_to_camera_mode(cur_src) != CameraMode.STEREO:
                    merged["source_type"] = (
                        StereoCameraSourceType.MOCK_STEREO
                        if cur_src in SIMULATION_SOURCE_TYPES
                        else StereoCameraSourceType.USB_SBS
                    )
            elif has_source and not has_mode:
                merged["camera_mode"] = source_type_to_camera_mode(
                    StereoCameraSourceType(updates["source_type"])
                )

            new_cfg = CameraStreamConfig.model_validate(merged)
            need_reopen = (
                new_cfg.source_type != self._config.source_type
                or new_cfg.left_device != self._config.left_device
                or new_cfg.right_device != self._config.right_device
                or new_cfg.depth_camera_id != self._config.depth_camera_id
                or new_cfg.depth_driver != self._config.depth_driver
                or new_cfg.depth_serial != self._config.depth_serial
                or new_cfg.width != self._config.width
                or new_cfg.height != self._config.height
                or new_cfg.fps != self._config.fps
            )
            self._config = new_cfg
            if need_reopen:
                self._usb_config_gen += 1
                self._usb_grab_stop.set()
                old_thread = self._usb_grab_thread
                self._usb_grab_thread = None
                self._reset_live_stats_locked()
                self._usb_fail_cooldown_until = 0.0
                self._usb_last_error = ""
            cfg_copy = self._config.model_copy(deep=True)
            mgr = self._depth_cameras

        if need_reopen:
            self._teardown_usb_grabber_and_captures(old_thread)
            if reconfigure_depth and mgr is not None and cfg_copy.source_type in DEPTH_SOURCE_TYPES:
                drv_map = {
                    StereoCameraSourceType.REALSENSE_RGBD: cfg_copy.depth_driver or "realsense",
                    StereoCameraSourceType.DEPTH_CAMERA: cfg_copy.depth_driver or "realsense",
                    StereoCameraSourceType.MUJOCO_WRIST_RGBD: "mujoco_wrist_rgbd",
                    StereoCameraSourceType.MUJOCO_OVERHEAD_RGBD: "mujoco_overhead_rgbd",
                    StereoCameraSourceType.MOCK_RGBD: "mock_rgbd",
                }
                drv = drv_map.get(cfg_copy.source_type)
                if drv:
                    try:
                        mgr.reconfigure_camera(
                            cfg_copy.depth_camera_id or "camera",
                            driver=drv,
                            serial_number=cfg_copy.depth_serial,
                            width=cfg_copy.width,
                            height=cfg_copy.height,
                            fps=cfg_copy.fps,
                            camera_name=(
                                "overhead_rgb"
                                if cfg_copy.source_type == StereoCameraSourceType.MUJOCO_OVERHEAD_RGBD
                                else ("wrist_rgb" if cfg_copy.source_type == StereoCameraSourceType.MUJOCO_WRIST_RGBD else None)
                            ),
                        )
                    except Exception as exc:
                        logger.warning("Failed to reconfigure depth camera (%s): %s", drv, exc)
        return cfg_copy

    def discover_devices(self) -> list[dict[str, Any]]:
        """Discover available local USB `/dev/video*` devices."""
        return list_usb_video_devices()

    def close(self) -> None:
        with self._lock:
            self._usb_config_gen += 1
            self._usb_grab_stop.set()
            old_thread = self._usb_grab_thread
            self._usb_grab_thread = None
        self._teardown_usb_grabber_and_captures(old_thread)

    def _teardown_usb_grabber_and_captures(self, old_thread: threading.Thread | None) -> None:
        if (
            old_thread is not None
            and old_thread.is_alive()
            and old_thread is not threading.current_thread()
        ):
            old_thread.join(timeout=1.5)
        with self._cap_lock:
            self._release_captures_cap_locked()
        with self._usb_frame_cond:
            self._latest_usb_packet = None
            self._usb_frame_cond.notify_all()

    def _release_captures_cap_locked(self) -> None:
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

    def _ensure_usb_open_cap_locked(
        self,
        cfg: CameraStreamConfig,
        *,
        width_override: int | None = None,
        height_override: int | None = None,
    ) -> tuple[bool, str]:
        req_w = width_override or cfg.width
        req_h = height_override or cfg.height

        if cfg.source_type == StereoCameraSourceType.USB_MONO:
            if _is_v4l2_metadata_node(cfg.left_device):
                return (
                    False,
                    f"/dev/video{cfg.left_device} 是 V4L2 元数据节点（非图像流），请在「设备硬件」中改选视频流设备号（如偶数编号）。",
                )
            if self._cap_left is None or not self._cap_left.isOpened():
                cap = _open_usb_capture(cfg.left_device, req_w, req_h, cfg.fps)
                if cap is None:
                    return (
                        False,
                        f"无法打开 USB 摄像头 /dev/video{cfg.left_device}（可能被旧进程占用或设备号不对）。",
                    )
                self._cap_left = cap
            return True, ""

        if cfg.source_type == StereoCameraSourceType.USB_SBS:
            if _is_v4l2_metadata_node(cfg.left_device):
                return (
                    False,
                    f"/dev/video{cfg.left_device} 是 V4L2 元数据节点（非图像流），请改选视频流设备号。",
                )
            if self._cap_left is None or not self._cap_left.isOpened():
                cap = _open_usb_capture(cfg.left_device, req_w * 2, req_h, cfg.fps)
                if cap is None:
                    return (
                        False,
                        f"无法打开 USB 双目设备 /dev/video{cfg.left_device}（可能被旧进程占用或设备号不对）。",
                    )
                self._cap_left = cap
            return True, ""

        if cfg.source_type == StereoCameraSourceType.USB_DUAL:
            if _is_v4l2_metadata_node(cfg.left_device):
                return False, f"左目 /dev/video{cfg.left_device} 是 V4L2 元数据节点（非图像流），请改选视频流设备号。"
            if _is_v4l2_metadata_node(cfg.right_device):
                return False, f"右目 /dev/video{cfg.right_device} 是 V4L2 元数据节点（非图像流），请改选视频流设备号。"
            if self._cap_left is None or not self._cap_left.isOpened():
                cap_l = _open_usb_capture(cfg.left_device, req_w, req_h, cfg.fps)
                if cap_l is None:
                    return False, f"无法打开左目 USB 摄像头 /dev/video{cfg.left_device}。"
                self._cap_left = cap_l
            if self._cap_right is None or not self._cap_right.isOpened():
                cap_r = _open_usb_capture(cfg.right_device, req_w, req_h, cfg.fps)
                if cap_r is None:
                    self._release_captures_cap_locked()
                    return False, f"无法打开右目 USB 摄像头 /dev/video{cfg.right_device}。"
                self._cap_right = cap_r
            return True, ""
        return False, "未知 USB 摄像头数据源"

    def _read_usb_once_cap_locked(
        self,
        cfg: CameraStreamConfig,
        *,
        allow_fallback: bool,
        fallback_tag: str | None = None,
        flush_stale: bool = False,
    ) -> tuple[bool, np.ndarray | None, np.ndarray | None, dict[str, Any], str, str | None]:
        """Perform a single V4L2 read while holding `_cap_lock` (never holds `_lock` during `cap.read()`)."""
        from rebot_agent.hardware.cameras.sources import _drain_stale_usb_frames

        if cfg.source_type == StereoCameraSourceType.USB_MONO:
            was_open = self._cap_left is not None and self._cap_left.isOpened()
            opened, open_err = self._ensure_usb_open_cap_locked(cfg)
            if opened and self._cap_left is not None:
                if flush_stale:
                    if was_open:
                        _drain_stale_usb_frames(self._cap_left, max_grabs=4)
                    elif isinstance(self._cap_left, cv2.VideoCapture):
                        _drain_stale_usb_frames(self._cap_left, max_grabs=2)
                ok, frame = self._cap_left.read()
                if ok and frame is not None and frame.size > 0:
                    ts = time.monotonic()
                    with self._lock:
                        self._usb_last_error = ""
                        stats_meta = self._record_frame_stats_locked(
                            frame.shape[1], frame.shape[0], cap=self._cap_left, now=ts
                        )
                    meta: dict[str, Any] = {
                        "source": "usb_mono",
                        "camera_mode": CameraMode.MONOCULAR.value,
                        "live": True,
                        "device": cfg.left_device,
                        **stats_meta,
                    }
                    if fallback_tag:
                        meta["resolution_fallback"] = fallback_tag
                    return True, frame.copy(), None, meta, "", fallback_tag

                if allow_fallback:
                    self._release_captures_cap_locked()
                    if cfg.width > 640:
                        fb_open, _ = self._ensure_usb_open_cap_locked(
                            cfg, width_override=640, height_override=480
                        )
                        if fb_open and self._cap_left is not None:
                            ok_fb, frame_fb = self._cap_left.read()
                            if ok_fb and frame_fb is not None and frame_fb.size > 0:
                                logger.warning(
                                    "USB /dev/video%d failed at %dx%d; fell back cleanly to 640x480",
                                    cfg.left_device,
                                    cfg.width,
                                    cfg.height,
                                )
                                ts = time.monotonic()
                                with self._lock:
                                    self._usb_last_error = ""
                                    stats_meta = self._record_frame_stats_locked(
                                        frame_fb.shape[1],
                                        frame_fb.shape[0],
                                        cap=self._cap_left,
                                        now=ts,
                                    )
                                meta_fb: dict[str, Any] = {
                                    "source": "usb_mono",
                                    "camera_mode": CameraMode.MONOCULAR.value,
                                    "live": True,
                                    "device": cfg.left_device,
                                    "resolution_fallback": "640x480",
                                    **stats_meta,
                                }
                                return True, frame_fb.copy(), None, meta_fb, "", "640x480"
                        self._release_captures_cap_locked()
                open_err = (
                    f"USB 摄像头 /dev/video{cfg.left_device} 读取超时（select timeout），"
                    "请检查是否被其他进程占用、更换分辨率为 640×480 或切换其他 /dev/videoN 设备号。"
                )
            err = open_err or f"USB 单目摄像头 /dev/video{cfg.left_device} 打开/读取失败"
            return False, None, None, {}, err, fallback_tag

        if cfg.source_type == StereoCameraSourceType.USB_SBS:
            was_open = self._cap_left is not None and self._cap_left.isOpened()
            opened, open_err = self._ensure_usb_open_cap_locked(cfg)
            if opened and self._cap_left is not None:
                if flush_stale:
                    if was_open:
                        _drain_stale_usb_frames(self._cap_left, max_grabs=4)
                    elif isinstance(self._cap_left, cv2.VideoCapture):
                        _drain_stale_usb_frames(self._cap_left, max_grabs=2)
                ok, frame = self._cap_left.read()
                if ok and frame is not None and frame.shape[1] >= 4:
                    ts = time.monotonic()
                    mid = frame.shape[1] // 2
                    left = frame[:, :mid].copy()
                    right = frame[:, mid : mid * 2].copy()
                    with self._lock:
                        self._usb_last_error = ""
                        stats_meta = self._record_frame_stats_locked(
                            left.shape[1], left.shape[0], cap=self._cap_left, now=ts
                        )
                    return (
                        True,
                        left,
                        right,
                        {
                            "source": "usb_sbs",
                            "camera_mode": CameraMode.STEREO.value,
                            "live": True,
                            "device": cfg.left_device,
                            **stats_meta,
                        },
                        "",
                        None,
                    )
                if allow_fallback:
                    self._release_captures_cap_locked()
                open_err = f"USB 并排双目 /dev/video{cfg.left_device} 读取超时或画面异常。"
            err = open_err or f"USB 双目设备 /dev/video{cfg.left_device} 打开/读取失败"
            return False, None, None, {}, err, None

        if cfg.source_type == StereoCameraSourceType.USB_DUAL:
            was_l_open = self._cap_left is not None and self._cap_left.isOpened()
            was_r_open = self._cap_right is not None and self._cap_right.isOpened()
            opened, open_err = self._ensure_usb_open_cap_locked(cfg)
            if opened and self._cap_left is not None and self._cap_right is not None:
                if flush_stale:
                    if was_l_open:
                        _drain_stale_usb_frames(self._cap_left, max_grabs=4)
                    elif isinstance(self._cap_left, cv2.VideoCapture):
                        _drain_stale_usb_frames(self._cap_left, max_grabs=2)
                    if was_r_open:
                        _drain_stale_usb_frames(self._cap_right, max_grabs=4)
                    elif isinstance(self._cap_right, cv2.VideoCapture):
                        _drain_stale_usb_frames(self._cap_right, max_grabs=2)
                ok_l, left = self._cap_left.read()
                ok_r, right = self._cap_right.read()
                if ok_l and ok_r and left is not None and right is not None:
                    ts = time.monotonic()
                    with self._lock:
                        self._usb_last_error = ""
                        stats_meta = self._record_frame_stats_locked(
                            left.shape[1], left.shape[0], cap=self._cap_left, now=ts
                        )
                    return (
                        True,
                        left.copy(),
                        right.copy(),
                        {
                            "source": "usb_dual",
                            "camera_mode": CameraMode.STEREO.value,
                            "live": True,
                            "devices": [cfg.left_device, cfg.right_device],
                            **stats_meta,
                        },
                        "",
                        None,
                    )
                if allow_fallback:
                    self._release_captures_cap_locked()
                open_err = f"双 USB 摄像头 (/dev/video{cfg.left_device}, /dev/video{cfg.right_device}) 读取超时。"
            err = open_err or "双 USB 摄像头打开/读取失败"
            return False, None, None, {}, err, None

        return False, None, None, {}, "未知 USB 摄像头数据源", None

    def _publish_usb_packet(
        self,
        left: np.ndarray,
        right: np.ndarray | None,
        meta: dict[str, Any],
        *,
        config_gen: int,
        ts: float,
    ) -> CameraFramePacket:
        with self._usb_frame_cond:
            self._usb_seq += 1
            pkt_meta = {**meta, "seq": self._usb_seq, "timestamp_monotonic": ts}
            pkt = CameraFramePacket(
                left_bgr=left,
                right_bgr=right,
                meta=pkt_meta,
                seq=self._usb_seq,
                timestamp_monotonic=ts,
                config_gen=config_gen,
            )
            self._latest_usb_packet = pkt
            self._usb_frame_cond.notify_all()
            return pkt

    def _start_usb_grabber(
        self,
        cfg: CameraStreamConfig,
        *,
        config_gen: int,
        fallback_tag: str | None,
    ) -> None:
        with self._lock:
            if self._usb_config_gen != config_gen:
                return
            if self._usb_grab_thread is not None and self._usb_grab_thread.is_alive():
                return
            self._usb_grab_stop.clear()
            th = threading.Thread(
                target=self._usb_grab_loop,
                args=(config_gen, cfg.model_copy(deep=True), fallback_tag),
                name="rebot-usb-camera-grabber",
                daemon=True,
            )
            self._usb_grab_thread = th
            th.start()

    def _usb_grab_loop(
        self,
        config_gen: int,
        cfg: CameraStreamConfig,
        fallback_tag: str | None,
    ) -> None:
        consecutive_failures = 0
        while not self._usb_grab_stop.is_set():
            now = time.monotonic()
            with self._lock:
                if self._usb_config_gen != config_gen:
                    return
                is_idle = (now - self._last_usb_consumer_at) > self._usb_idle_timeout_sec
            if is_idle:
                # Release V4L2 device cleanly on idle exit so stale buffered frames never leak on next read
                exited_idle = False
                with self._cap_lock:
                    with self._lock:
                        if self._usb_config_gen != config_gen:
                            return
                        if (time.monotonic() - self._last_usb_consumer_at) > self._usb_idle_timeout_sec:
                            self._release_captures_cap_locked()
                            self._usb_grab_thread = None
                            exited_idle = True
                if exited_idle:
                    with self._usb_frame_cond:
                        self._latest_usb_packet = None
                        self._usb_frame_cond.notify_all()
                    return

            t0 = time.monotonic()
            with self._cap_lock:
                ok, left, right, meta, err, fallback_tag = self._read_usb_once_cap_locked(
                    cfg, allow_fallback=False, fallback_tag=fallback_tag
                )
            read_dt = time.monotonic() - t0

            if ok and left is not None:
                consecutive_failures = 0
                ts = time.monotonic()
                with self._lock:
                    if self._usb_config_gen != config_gen:
                        return
                self._publish_usb_packet(left, right, meta, config_gen=config_gen, ts=ts)
                # Pace synthetic zero-delay fake VideoCaptures in tests without slowing real V4L2 streams
                if read_dt < 0.002:
                    self._usb_grab_stop.wait(0.005)
                continue

            consecutive_failures += 1
            if consecutive_failures < 8:
                self._usb_grab_stop.wait(0.015)
                continue

            with self._cap_lock:
                self._release_captures_cap_locked()
            with self._lock:
                if self._usb_config_gen == config_gen:
                    self._usb_last_error = err or "USB 摄像头连续采帧失败"
                    self._usb_fail_cooldown_until = time.monotonic() + 2.0
                    self._usb_grab_thread = None
            with self._usb_frame_cond:
                self._latest_usb_packet = None
                self._usb_frame_cond.notify_all()
            return

    def _packet_to_tuple(
        self, pkt: CameraFramePacket
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
        return (
            pkt.left_bgr.copy(),
            pkt.right_bgr.copy() if pkt.right_bgr is not None else None,
            dict(pkt.meta),
        )

    def _capture_frames_is_overridden(self) -> bool:
        return (
            "capture_frames" in self.__dict__
            or type(self).capture_frames is not StereoCameraManager.capture_frames
        )

    def wait_latest_frame(
        self,
        *,
        last_seq: int = -1,
        timeout: float = 0.05,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]] | None:
        """Wait for a newer camera frame than `last_seq` (zero-contention on USB background grabber).

        Falls back transparently to `capture_frames()` in simulation modes or when tests monkeypatch
        `capture_frames`. Returns `None` if `timeout` expires before a newer USB frame arrives.
        """
        if self._capture_frames_is_overridden():
            return self.capture_frames()

        with self._lock:
            cfg = self._config
            gen = self._usb_config_gen
            is_usb = cfg.source_type in (
                StereoCameraSourceType.USB_MONO,
                StereoCameraSourceType.USB_SBS,
                StereoCameraSourceType.USB_DUAL,
            )
            if is_usb:
                self._last_usb_consumer_at = time.monotonic()
            grabber_alive = self._usb_grab_thread is not None and self._usb_grab_thread.is_alive()

        if not is_usb:
            return self.capture_frames()

        if not grabber_alive:
            return self.capture_frames()

        deadline = time.monotonic() + max(0.001, float(timeout))
        with self._usb_frame_cond:
            while True:
                pkt = self._latest_usb_packet
                if pkt is not None and pkt.config_gen == gen and pkt.seq != last_seq:
                    return self._packet_to_tuple(pkt)
                if pkt is None:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._usb_frame_cond.wait(timeout=remaining)

        return self.capture_frames()

    def capture_frames(self) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
        """Capture frame(s): `(primary_bgr, None, meta)` for monocular or `(left_bgr, right_bgr, meta)` for stereo."""
        with self._lock:
            cfg = self._config
            mode = self._hand_eye_mode
            gen = self._usb_config_gen
            now = time.monotonic()
            is_usb = cfg.source_type in (
                StereoCameraSourceType.USB_MONO,
                StereoCameraSourceType.USB_SBS,
                StereoCameraSourceType.USB_DUAL,
            )
            if is_usb:
                self._last_usb_consumer_at = now
                grabber_alive = self._usb_grab_thread is not None and self._usb_grab_thread.is_alive()
            else:
                grabber_alive = False

        if is_usb:
            # Fast non-blocking path: read latest frame from dedicated background USB grabber
            if grabber_alive:
                with self._usb_frame_lock:
                    pkt = self._latest_usb_packet
                    if (
                        pkt is not None
                        and pkt.config_gen == gen
                        and (now - pkt.timestamp_monotonic) <= 0.5
                    ):
                        return self._packet_to_tuple(pkt)

            # Cold-start or recovery path (runs under _cap_lock so concurrent callers never double-open)
            with self._cap_lock:
                with self._lock:
                    cfg = self._config
                    gen = self._usb_config_gen
                    now = time.monotonic()
                    self._last_usb_consumer_at = now
                    grabber_alive = (
                        self._usb_grab_thread is not None and self._usb_grab_thread.is_alive()
                    )
                    cooldown_active = now < self._usb_fail_cooldown_until
                    last_err = self._usb_last_error

                if grabber_alive:
                    with self._usb_frame_lock:
                        pkt = self._latest_usb_packet
                        if (
                            pkt is not None
                            and pkt.config_gen == gen
                            and (now - pkt.timestamp_monotonic) <= 1.5
                        ):
                            return self._packet_to_tuple(pkt)

                if cooldown_active:
                    if cfg.source_type == StereoCameraSourceType.USB_MONO:
                        return self._error_frame_single(
                            last_err or f"USB /dev/video{cfg.left_device} 读取超时，冷却重试中", cfg
                        )
                    return self._error_frame_pair(
                        last_err or f"USB /dev/video{cfg.left_device} 读取超时，冷却重试中", cfg
                    )

                ok, left, right, meta, err, fb_tag = self._read_usb_once_cap_locked(
                    cfg, allow_fallback=True, flush_stale=True
                )
                if ok and left is not None:
                    ts = time.monotonic()
                    pkt = self._publish_usb_packet(left, right, meta, config_gen=gen, ts=ts)
                    self._start_usb_grabber(cfg, config_gen=gen, fallback_tag=fb_tag)
                    return self._packet_to_tuple(pkt)

                self._release_captures_cap_locked()
                with self._lock:
                    self._usb_last_error = err
                    self._usb_fail_cooldown_until = time.monotonic() + 2.0
                if cfg.source_type == StereoCameraSourceType.USB_MONO:
                    return self._error_frame_single(err, cfg)
                return self._error_frame_pair(err, cfg)

        if cfg.source_type in DEPTH_SOURCE_TYPES:
            adapter = self._resolve_depth_adapter(cfg)
            if adapter is None:
                return self._error_frame_single(
                    f"深度相机源 '{cfg.source_type.value}' 未配置或驱动初始化失败。", cfg
                )
            pkt = adapter.read_rgbd(timeout_s=0.35)
            if pkt is None or pkt.rgb_bgr is None or pkt.rgb_bgr.size == 0:
                health = adapter.read_sensor_health()
                return self._error_frame_single(
                    health.error_message or f"深度相机 '{adapter.driver_name}' 当前离线或取帧超时。",
                    cfg,
                )
            ts = float(pkt.timestamp_monotonic or time.monotonic())
            with self._lock:
                self._mock_seq += 1
                stats_meta = self._record_frame_stats_locked(
                    pkt.rgb_bgr.shape[1], pkt.rgb_bgr.shape[0], now=ts
                )
                if pkt.meta.get("reported_fps"):
                    self._reported_fps = float(pkt.meta["reported_fps"])
                if pkt.meta.get("fourcc"):
                    self._actual_fourcc = str(pkt.meta["fourcc"])
            out_meta: dict[str, Any] = {
                **stats_meta,
                **pkt.meta,
                "source": cfg.source_type.value,
                "camera_mode": CameraMode.MONOCULAR.value,
                "live": True,
                "has_depth": bool(pkt.depth_m is not None and pkt.depth_m.size > 0),
                "depth_scale": float(pkt.depth_scale),
            }
            return pkt.rgb_bgr.copy(), None, out_meta

        if cfg.source_type in MUJOCO_SOURCE_TYPES:
            cam_name = MUJOCO_CAMERA_NAME_MAP[cfg.source_type]
            frame, _, rmeta = self._robot.render_camera_frame(cam_name, cfg.width, cfg.height)
            ts = time.monotonic()
            if frame is None or not rmeta.get("live"):
                return self._error_frame_single(
                    str(rmeta.get("error") or f"MuJoCo 仿真相机 '{cam_name}' 离线或未启动"), cfg
                )
            with self._lock:
                self._mock_seq += 1
                seq = self._mock_seq
                stats_meta = self._record_frame_stats_locked(frame.shape[1], frame.shape[0], now=ts)
            he_mode = str(
                rmeta.get("hand_eye_mode")
                or ("eye_in_hand" if cfg.source_type == StereoCameraSourceType.MUJOCO_WRIST else "eye_to_hand")
            )
            return frame, None, {
                "source": cfg.source_type.value,
                "camera_mode": CameraMode.MONOCULAR.value,
                "camera_name": cam_name,
                "live": True,
                "hand_eye_mode": he_mode,
                "sim_time": rmeta.get("sim_time"),
                "seq": seq,
                "timestamp_monotonic": ts,
                **stats_meta,
            }

        # High-fidelity synthetic 3D-projected ChArUco camera (monocular or stereo)
        with self._lock:
            ee_6d = self._current_ee_pose_6d_locked()
            self._mock_seq += 1
            seq = self._mock_seq
            ts = time.monotonic()
            if cfg.source_type == StereoCameraSourceType.MOCK_MONO:
                frame = self._render_synthetic_charuco_mono(cfg, ee_6d, mode)
                stats_meta = self._record_frame_stats_locked(frame.shape[1], frame.shape[0], now=ts)
                return frame, None, {
                    "source": "mock_mono",
                    "camera_mode": CameraMode.MONOCULAR.value,
                    "live": True,
                    "hand_eye_mode": mode.value,
                    "ee_pose": ee_6d,
                    "seq": seq,
                    "timestamp_monotonic": ts,
                    **stats_meta,
                }

            left, right = self._render_synthetic_charuco_stereo(cfg, ee_6d, mode)
            stats_meta = self._record_frame_stats_locked(left.shape[1], left.shape[0], now=ts)
            return left, right, {
                "source": "mock_stereo",
                "camera_mode": CameraMode.STEREO.value,
                "live": True,
                "hand_eye_mode": mode.value,
                "ee_pose": ee_6d,
                "seq": seq,
                "timestamp_monotonic": ts,
                **stats_meta,
            }

    def capture_stereo_frames(self) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Compatibility helper returning a 2-image tuple (duplicates primary frame if in monocular mode)."""
        left, right, meta = self.capture_frames()
        return left, (right if right is not None else left.copy()), meta

    def _current_ee_pose_6d_locked(self) -> tuple[float, float, float, float, float, float]:
        if self._override_ee_pose is not None:
            return self._override_ee_pose
        arm = self._robot.read_arm_state()
        p = arm.ee_pose
        return (p.x, p.y, p.z, p.roll, p.pitch, p.yaw)

    def _error_frame_single(
        self, msg: str, cfg: CameraStreamConfig
    ) -> tuple[np.ndarray, None, dict[str, Any]]:
        w, h = cfg.width, cfg.height
        frame = np.full((h, w, 3), 24, dtype=np.uint8)
        cv2.putText(frame, "USB MONO OFFLINE", (40, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 90, 240), 2)
        return frame, None, {
            "source": cfg.source_type.value,
            "camera_mode": CameraMode.MONOCULAR.value,
            "live": False,
            "error": msg,
        }

    def _error_frame_pair(
        self, msg: str, cfg: CameraStreamConfig
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        w, h = cfg.width, cfg.height
        left = np.full((h, w, 3), 24, dtype=np.uint8)
        right = np.full((h, w, 3), 24, dtype=np.uint8)
        cv2.putText(left, "USB LEFT OFFLINE", (40, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 90, 240), 2)
        cv2.putText(right, "USB RIGHT OFFLINE", (40, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 90, 240), 2)
        return left, right, {
            "source": cfg.source_type.value,
            "camera_mode": CameraMode.STEREO.value,
            "live": False,
            "error": msg,
        }

    def _get_synthetic_texture_locked(self, cfg: CameraStreamConfig) -> np.ndarray:
        key = (
            cfg.squares_x,
            cfg.squares_y,
            round(cfg.square_size_m, 6),
            round(cfg.marker_size_m, 6),
            cfg.aruco_dict.value,
        )
        if self._tex_cache_key != key or self._tex_cache_bgr is None:
            tex_gray = generate_charuco_texture(
                cfg.squares_x,
                cfg.squares_y,
                cfg.square_size_m,
                cfg.marker_size_m,
                cfg.aruco_dict,
                px_per_square=self._SYNTH_PX_PER_SQUARE,
                margin_px=self._SYNTH_MARGIN_PX,
            )
            tex_bgr = cv2.cvtColor(tex_gray, cv2.COLOR_GRAY2BGR)
            # Slightly off-white paper & dark charcoal ink for realistic camera contrast
            tex_bgr = np.where(
                tex_bgr > 127,
                np.array([235, 238, 242], dtype=np.uint8),
                np.array([18, 20, 24], dtype=np.uint8),
            )
            self._tex_cache_key = key
            self._tex_cache_bgr = tex_bgr
        return self._tex_cache_bgr

    def _get_synthetic_rays_locked(self, eye: str, w: int, h: int) -> np.ndarray:
        cache_key = (eye, w, h)
        cached = self._rays_cache.get(cache_key)
        if cached is not None:
            return cached

        sx, sy = w / 640.0, h / 480.0
        base_k = self.MOCK_K_LEFT if eye == "left" else self.MOCK_K_RIGHT
        dist = self.MOCK_DIST_LEFT if eye == "left" else self.MOCK_DIST_RIGHT
        k_mat = base_k.copy()
        k_mat[0, :] *= sx
        k_mat[1, :] *= sy

        scale = self._SYNTH_SUPERSAMPLE
        w_hi, h_hi = w * scale, h * scale
        u, v = np.meshgrid(
            (np.arange(w_hi, dtype=np.float64) - (scale - 1) / 2.0) / scale,
            (np.arange(h_hi, dtype=np.float64) - (scale - 1) / 2.0) / scale,
        )
        pts = np.stack([u.ravel(), v.ravel()], axis=-1).reshape(-1, 1, 2)
        rays_2d = cv2.undistortPoints(pts, k_mat, dist).reshape(h_hi, w_hi, 2)
        rays = np.concatenate([rays_2d, np.ones((h_hi, w_hi, 1), dtype=np.float64)], axis=-1).astype(
            np.float32
        )
        self._rays_cache[cache_key] = rays
        return rays

    def _compute_cam_board_origin_locked(
        self,
        cfg: CameraStreamConfig,
        ee_6d: tuple[float, float, float, float, float, float],
        mode: HandEyeMode,
    ) -> np.ndarray:
        """Compute T_cam_left_board_origin where board origin is the ChArUco top-left corner (0,0,0)."""
        x, y, z, roll, pitch, yaw = ee_6d
        t_base_ee = make_transform_4x4(
            euler_rpy_to_matrix(roll, pitch, yaw), np.array([x, y, z], dtype=np.float64)
        )

        # Shift from physical board center to OpenCV ChArUco board top-left origin
        t_center_to_origin = make_transform_4x4(
            np.eye(3, dtype=np.float64),
            np.array(
                [-(cfg.squares_x * cfg.square_size_m) / 2.0, -(cfg.squares_y * cfg.square_size_m) / 2.0, 0.0],
                dtype=np.float64,
            ),
        )

        if mode == HandEyeMode.EYE_IN_HAND:
            t_base_cam = t_base_ee @ self.MOCK_T_EE_CAM
            t_cam_board_center = invert_transform_4x4(t_base_cam) @ self.MOCK_T_BASE_BOARD
        else:
            t_base_board_center = t_base_ee @ self.MOCK_T_EE_BOARD
            t_cam_board_center = invert_transform_4x4(self.MOCK_T_BASE_CAM) @ t_base_board_center

        return t_cam_board_center @ t_center_to_origin

    def _render_synthetic_charuco_mono(
        self,
        cfg: CameraStreamConfig,
        ee_6d: tuple[float, float, float, float, float, float],
        mode: HandEyeMode,
    ) -> np.ndarray:
        t_cam_board = self._compute_cam_board_origin_locked(cfg, ee_6d, mode)
        return self._render_single_charuco_view_locked(cfg, t_cam_board, "left", "SIM MONO ChArUco")

    def _render_synthetic_charuco_stereo(
        self,
        cfg: CameraStreamConfig,
        ee_6d: tuple[float, float, float, float, float, float],
        mode: HandEyeMode,
    ) -> tuple[np.ndarray, np.ndarray]:
        t_cam_left_board = self._compute_cam_board_origin_locked(cfg, ee_6d, mode)
        t_right_left = make_transform_4x4(self.MOCK_R_LR, self.MOCK_T_LR)
        t_cam_right_board = t_right_left @ t_cam_left_board

        left = self._render_single_charuco_view_locked(
            cfg, t_cam_left_board, "left", "SIM LEFT ChArUco (60mm)"
        )
        right = self._render_single_charuco_view_locked(
            cfg, t_cam_right_board, "right", "SIM RIGHT ChArUco (60mm)"
        )
        return left, right

    def _render_single_charuco_view_locked(
        self,
        cfg: CameraStreamConfig,
        t_cam_board: np.ndarray,
        eye: str,
        tag: str,
    ) -> np.ndarray:
        """Inverse ray-plane remap rendering of a 3D ChArUco board with exact pinhole & lens distortion."""
        w, h = cfg.width, cfg.height
        tex_bgr = self._get_synthetic_texture_locked(cfg)
        rays = self._get_synthetic_rays_locked(eye, w, h)

        t_board_cam = invert_transform_4x4(t_cam_board)
        r_bc = t_board_cam[:3, :3].astype(np.float32)
        t_bc = t_board_cam[:3, 3].astype(np.float32)

        # Intersect undistorted rays P_cam(t) = t * ray with board plane Z_board = 0
        denom = rays @ r_bc[2]
        valid = np.abs(denom) > 1e-6
        safe_denom = np.where(valid, denom, 1.0)
        t_hit = np.where(valid, -t_bc[2] / safe_denom, -1.0)

        xb = t_hit * (rays @ r_bc[0]) + t_bc[0]
        yb = t_hit * (rays @ r_bc[1]) + t_bc[1]

        px_per_m = float(self._SYNTH_PX_PER_SQUARE) / float(cfg.square_size_m)
        offset = float(self._SYNTH_MARGIN_PX) - 0.5
        map_x = np.where(t_hit > 0.0, xb * px_per_m + offset, -10.0).astype(np.float32)
        map_y = np.where(t_hit > 0.0, yb * px_per_m + offset, -10.0).astype(np.float32)

        hi_res = cv2.remap(
            tex_bgr,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(38, 44, 54),
        )
        img = cv2.resize(hi_res, (w, h), interpolation=cv2.INTER_AREA)
        cv2.putText(img, tag, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (56, 189, 248), 1, cv2.LINE_AA)
        return img

    def capture_single_frame_jpeg(
        self, *, max_width: int = 640, jpeg_quality: int = 80
    ) -> tuple[bytes, dict[str, Any]]:
        """Capture a single live RGB JPEG frame from the active USB camera (empty in mock modes)."""
        frame, _, meta = self.capture_frames()
        if not meta.get("live") or meta.get("source") in ("mock_stereo", "mock_mono"):
            return b"", meta
        if max_width > 0 and frame.shape[1] > max_width:
            scale = max_width / float(frame.shape[1])
            frame = cv2.resize(
                frame,
                (max_width, max(1, int(round(frame.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        return (encoded.tobytes() if ok else b""), meta

    def capture_frame_jpeg(
        self,
        *,
        view: str = "primary",
        max_width: int = 640,
        jpeg_quality: int = 80,
        device: int | None = None,
        draw_corners: bool = False,
        allow_mock: bool = True,
    ) -> tuple[bytes, int, int, dict[str, Any]]:
        """Capture a JPEG image from the active camera or an explicit `/dev/video<device>` override.

        Returns `(jpeg_bytes, width, height, meta)`. `jpeg_bytes` is empty when capture fails.
        """
        cfg = self.config
        if device is not None:
            if (
                cfg.source_type in (StereoCameraSourceType.USB_MONO, StereoCameraSourceType.USB_SBS)
                and cfg.left_device == device
            ):
                left, right, meta = self.capture_frames()
            else:
                if _is_v4l2_metadata_node(int(device)):
                    return (
                        b"",
                        0,
                        0,
                        {
                            "live": False,
                            "source": "usb_override",
                            "camera_mode": CameraMode.MONOCULAR.value,
                            "device": int(device),
                            "error": f"/dev/video{int(device)} 是 V4L2 元数据节点（非图像流），请改选视频流设备号。",
                        },
                    )
                cap = _open_usb_capture(int(device), cfg.width, cfg.height, cfg.fps)
                if cap is None:
                    return (
                        b"",
                        0,
                        0,
                        {
                            "live": False,
                            "source": "usb_override",
                            "camera_mode": CameraMode.MONOCULAR.value,
                            "device": int(device),
                            "error": f"无法打开 USB 摄像头设备 /dev/video{int(device)}（可能被旧进程占用或设备号不对）。",
                        },
                    )
                try:
                    ok, frame = cap.read()
                    if not ok or frame is None or frame.size == 0:
                        return (
                            b"",
                            0,
                            0,
                            {
                                "live": False,
                                "source": "usb_override",
                                "camera_mode": CameraMode.MONOCULAR.value,
                                "device": int(device),
                                "error": f"USB 设备 /dev/video{int(device)} 读取超时，请检查是否被占用或切换分辨率。",
                            },
                        )
                    left = frame.copy()
                    right = None
                    meta = {
                        "live": True,
                        "source": "usb_override",
                        "camera_mode": CameraMode.MONOCULAR.value,
                        "device": int(device),
                    }
                finally:
                    cap.release()
        else:
            with self._lock:
                usb_alive = (
                    self._usb_grab_thread is not None
                    and self._usb_grab_thread.is_alive()
                    and not self._capture_frames_is_overridden()
                )
                cur_seq = self._usb_seq
            if usb_alive:
                fresh_pkt = self.wait_latest_frame(last_seq=cur_seq, timeout=0.15)
                if fresh_pkt is not None:
                    left, right, meta = fresh_pkt
                else:
                    left, right, meta = self.capture_frames()
            else:
                left, right, meta = self.capture_frames()

        if not meta.get("live"):
            return b"", 0, 0, meta

        if not allow_mock and meta.get("source") in ("mock_stereo", "mock_mono"):
            return (
                b"",
                0,
                0,
                {
                    **meta,
                    "live": False,
                    "error": "当前摄像头数据源仍为仿真模式（mock），请先在前端切换到 USB 摄像头并选择设备号。",
                },
            )

        selected_view = (view or "primary").strip().lower()
        if selected_view == "right":
            if right is None:
                return (
                    b"",
                    0,
                    0,
                    {
                        **meta,
                        "live": False,
                        "error": "当前摄像头为单目模式，没有右目画面（right view）。",
                    },
                )
            img = right.copy()
        elif selected_view == "stereo" and right is not None:
            img = np.hstack([left, right])
        else:
            img = left.copy()

        if draw_corners:
            board = create_charuco_board(
                cfg.squares_x, cfg.squares_y, cfg.square_size_m, cfg.marker_size_m, cfg.aruco_dict
            )
            detector = create_charuco_detector(board)
            det = detect_charuco_board(
                img,
                squares_x=cfg.squares_x,
                squares_y=cfg.squares_y,
                square_size_m=cfg.square_size_m,
                marker_size_m=cfg.marker_size_m,
                aruco_dict=cfg.aruco_dict,
                min_corners=cfg.min_charuco_corners,
                board=board,
                detector=detector,
            )
            draw_charuco_overlay(img, det)
            meta = {
                **meta,
                "charuco_valid": det.valid,
                "charuco_corners": det.corners_count,
                "charuco_markers": det.markers_count,
            }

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
            return b"", 0, 0, {**meta, "live": False, "error": "JPEG 编码失败"}
        return encoded.tobytes(), w, h, {**meta, "view": selected_view}

    def render_preview_jpeg(self, *, draw_corners: bool | None = None) -> tuple[bytes, dict[str, Any]]:
        """Capture monocular or side-by-side stereo preview frame with optional ChArUco overlay."""
        cfg = self.config
        left, right, meta = self.capture_frames()
        use_overlay = cfg.draw_corners_overlay if draw_corners is None else draw_corners
        is_mono = cfg.camera_mode == CameraMode.MONOCULAR or right is None

        l_found = False
        r_found = False
        l_corners_cnt = 0
        r_corners_cnt = 0
        l_markers_cnt = 0
        r_markers_cnt = 0

        if use_overlay and meta.get("live", False):
            board = create_charuco_board(
                cfg.squares_x, cfg.squares_y, cfg.square_size_m, cfg.marker_size_m, cfg.aruco_dict
            )
            detector = create_charuco_detector(board)
            det_l = detect_charuco_board(
                left,
                squares_x=cfg.squares_x,
                squares_y=cfg.squares_y,
                square_size_m=cfg.square_size_m,
                marker_size_m=cfg.marker_size_m,
                aruco_dict=cfg.aruco_dict,
                min_corners=cfg.min_charuco_corners,
                board=board,
                detector=detector,
            )
            l_found = det_l.valid
            l_corners_cnt = det_l.corners_count
            l_markers_cnt = det_l.markers_count
            draw_charuco_overlay(left, det_l)

            if not is_mono and right is not None:
                det_r = detect_charuco_board(
                    right,
                    squares_x=cfg.squares_x,
                    squares_y=cfg.squares_y,
                    square_size_m=cfg.square_size_m,
                    marker_size_m=cfg.marker_size_m,
                    aruco_dict=cfg.aruco_dict,
                    min_corners=cfg.min_charuco_corners,
                    board=board,
                    detector=detector,
                )
                r_found = det_r.valid
                r_corners_cnt = det_r.corners_count
                r_markers_cnt = det_r.markers_count
                draw_charuco_overlay(right, det_r)

        l_color = (80, 220, 120) if l_found else (160, 170, 190)
        if is_mono:
            badge = f"ChArUco: {l_corners_cnt} pts / {l_markers_cnt} mk ({'OK' if l_found else '--'})"
            cv2.putText(
                left,
                badge,
                (12, left.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                l_color,
                2,
                cv2.LINE_AA,
            )
            combined = left
        else:
            assert right is not None
            if left.shape != right.shape:
                right = cv2.resize(right, (left.shape[1], left.shape[0]))
            r_color = (80, 220, 120) if r_found else (160, 170, 190)
            cv2.putText(
                left,
                f"L ChArUco: {l_corners_cnt} pts ({'OK' if l_found else '--'})",
                (12, left.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                l_color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                right,
                f"R ChArUco: {r_corners_cnt} pts ({'OK' if r_found else '--'})",
                (12, right.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                r_color,
                2,
                cv2.LINE_AA,
            )
            combined = np.hstack([left, right])

        ok, encoded = cv2.imencode(".jpg", combined, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        jpeg_bytes = encoded.tobytes() if ok else b""
        return jpeg_bytes, {
            **meta,
            "left_corners_found": l_found,
            "right_corners_found": r_found,
            "left_corners_count": l_corners_cnt,
            "right_corners_count": r_corners_cnt,
            "left_markers_count": l_markers_cnt,
            "right_markers_count": r_markers_cnt,
            "timestamp": time.time(),
        }


# Alias for monocular + stereo clarity
CameraManager = StereoCameraManager

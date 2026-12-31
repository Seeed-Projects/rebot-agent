"""Intel RealSense RGB-D camera adapter (D405 sub-millimeter wrist & D415/D435/D435i/D455/L515).

Key D405 hardware handling:
- Dynamically queries `depth_sensor.get_depth_scale()` (D405 uses 0.0001 m = 0.1 mm vs D435's 0.001 m).
- Uses `rs.align(rs.stream.color)` so color & depth frames are pixel-exact aligned across D405 and D435/D455.
- Applies optional spatial/temporal/hole-filling post-processing filters on depth before alignment.
- Runs a single daemon background grabber thread with Condition broadcast so calibration,
  `camera_capture`, `vision_detect`, `vision_localize_rgbd`, `grasp_object`, `place_object`, and Web MJPEG
  never contend on USB or open `/dev/video*` simultaneously.
- Lazy-imports `pyrealsense2` so deployments without RealSense hardware/SDK stay zero-dependency.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from pathlib import Path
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

logger = logging.getLogger("rebot_agent.hardware.cameras.realsense")

INTEL_USB_VID = "8086"
# PID (lowercase hex) -> (Model Name, default_min_depth_m, default_max_depth_m)
REALSENSE_USB_PRODUCTS: dict[str, tuple[str, float, float]] = {
    "0b5b": ("Intel RealSense D405", 0.06, 0.55),
    "0ad3": ("Intel RealSense D415", 0.16, 3.00),
    "0b07": ("Intel RealSense D435", 0.15, 3.00),
    "0b3a": ("Intel RealSense D435i", 0.15, 3.00),
    "0b5c": ("Intel RealSense D455", 0.30, 4.00),
    "0b64": ("Intel RealSense L515", 0.25, 4.00),
    "0b4b": ("Intel RealSense D430", 0.15, 3.00),
}


def _import_pyrealsense2() -> Any:
    """Lazy import hook for `pyrealsense2` (separated for clean unit-test mocking)."""
    try:
        import pyrealsense2 as rs  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "未安装 RealSense Python SDK (`pyrealsense2`)。"
            "请执行 `uv sync --extra realsense` 后重试。"
        ) from exc
    return rs


def _scan_sysfs_realsense_usb() -> list[DepthCameraDeviceInfo]:
    """Read-only Linux sysfs USB fallback probe (works even when `pyrealsense2` is not installed)."""
    usb_root = Path("/sys/bus/usb/devices")
    if not usb_root.exists():
        return []
    found: list[DepthCameraDeviceInfo] = []
    for dev_dir in sorted(usb_root.iterdir()):
        vid_file = dev_dir / "idVendor"
        pid_file = dev_dir / "idProduct"
        if not vid_file.is_file() or not pid_file.is_file():
            continue
        try:
            vid = vid_file.read_text(encoding="utf-8").strip().lower()
            pid = pid_file.read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        if vid != INTEL_USB_VID or pid not in REALSENSE_USB_PRODUCTS:
            continue
        model_name, d_min, d_max = REALSENSE_USB_PRODUCTS[pid]
        serial = ""
        serial_file = dev_dir / "serial"
        if serial_file.is_file():
            try:
                serial = serial_file.read_text(encoding="utf-8").strip()
            except OSError:
                serial = ""
        prod_file = dev_dir / "product"
        raw_name = model_name
        if prod_file.is_file():
            try:
                txt = prod_file.read_text(encoding="utf-8").strip()
                if txt:
                    raw_name = txt
            except OSError:
                pass
        found.append(
            DepthCameraDeviceInfo(
                driver="realsense_d405" if pid == "0b5b" else "realsense",
                model=model_name,
                serial_number=serial,
                name=raw_name,
                usb_port=dev_dir.name,
                firmware_version="",
                min_depth_m=d_min,
                max_depth_m=d_max,
                sdk_available=False,
                capabilities=["camera", "rgb_camera", "depth_camera"],
                metadata={
                    "vendor_id": f"0x{vid}",
                    "product_id": f"0x{pid}",
                    "probe_source": "linux_sysfs_usb",
                    "sdk_hint": "请安装 pyrealsense2 (`uv sync --extra realsense`)",
                },
            )
        )
    return found


def _infer_model_depth_range(model_name: str, driver_hint: str) -> tuple[float, float]:
    low = f"{model_name} {driver_hint}".lower()
    if "d405" in low:
        return (0.06, 0.55)
    if "d455" in low:
        return (0.30, 4.00)
    if "l515" in low:
        return (0.25, 4.00)
    if "d415" in low:
        return (0.16, 3.00)
    return (0.15, 3.00)


def discover_realsense_devices() -> list[DepthCameraDeviceInfo]:
    """Discover connected Intel RealSense depth cameras without interrupting active streams."""
    try:
        rs = _import_pyrealsense2()
    except RuntimeError:
        return _scan_sysfs_realsense_usb()

    devices_out: list[DepthCameraDeviceInfo] = []
    try:
        ctx = rs.context()
        for dev in ctx.query_devices():
            def _safe_info(info_key: Any, _dev: Any = dev) -> str:
                try:
                    if hasattr(_dev, "supports") and not _dev.supports(info_key):
                        return ""
                    return str(_dev.get_info(info_key) or "").strip()
                except Exception:
                    return ""

            name = _safe_info(rs.camera_info.name) or "Intel RealSense"
            serial = _safe_info(rs.camera_info.serial_number)
            fw = _safe_info(rs.camera_info.firmware_version)
            usb_type = _safe_info(rs.camera_info.usb_type_descriptor)
            phys_port = _safe_info(rs.camera_info.physical_port)
            pid = _safe_info(rs.camera_info.product_id).lower().removeprefix("0x")
            is_d405 = "d405" in name.lower() or pid == "0b5b"
            d_min, d_max = _infer_model_depth_range(name, "realsense_d405" if is_d405 else "realsense")
            devices_out.append(
                DepthCameraDeviceInfo(
                    driver="realsense_d405" if is_d405 else "realsense",
                    model=name,
                    serial_number=serial,
                    name=name,
                    usb_port=phys_port or usb_type,
                    firmware_version=fw,
                    min_depth_m=d_min,
                    max_depth_m=d_max,
                    sdk_available=True,
                    capabilities=["camera", "rgb_camera", "depth_camera"],
                    metadata={
                        "usb_type": usb_type,
                        "product_id": f"0x{pid}" if pid else "",
                        "probe_source": "pyrealsense2",
                    },
                )
            )
    except Exception as exc:
        logger.warning("pyrealsense2 device query failed: %s", exc)
        return _scan_sysfs_realsense_usb()
    return devices_out


class RealSenseDepthCameraAdapter(DepthCameraAdapter):
    """Thread-safe Intel RealSense RGB-D driver (D405 / D415 / D435 / D435i / D455 / L515)."""

    def __init__(self, config: DepthCameraConfig) -> None:
        super().__init__(config)
        self._lock = threading.RLock()
        self._frame_cond = threading.Condition(threading.Lock())
        self._stop_event = threading.Event()
        self._grab_thread: threading.Thread | None = None

        self._rs: Any = None
        self._pipeline: Any = None
        self._device: Any = None
        self._align: Any = None
        self._filters: list[Any] = []

        self._online = False
        self._last_error = ""
        self._got_frame_since_start = False
        self._zero_frame_restarts = 0
        self._last_hw_reset_mono = 0.0
        self._first_frame_timeout_ms = 1500
        self._steady_frame_timeout_ms = 1000
        self._hw_reset_wait_sec = 5.0
        self._hw_reset_min_interval_sec = 20.0
        self._depth_scale: float = 0.0001 if "d405" in config.driver.lower() else 0.001
        self._intrinsics: CameraIntrinsicsModel | None = None
        self._device_info = DepthCameraDeviceInfo(
            driver=config.driver or "realsense",
            model="Intel RealSense D405" if "d405" in config.driver.lower() else "Intel RealSense",
            serial_number=config.serial_number,
            name=config.driver or "realsense",
            min_depth_m=config.min_depth_m,
            max_depth_m=config.max_depth_m,
            sdk_available=True,
            capabilities=["camera", "rgb_camera", "depth_camera"],
        )
        self._latest_packet: RgbdFramePacket | None = None
        self._seq: int = 0
        self._frame_timestamps: deque[float] = deque(maxlen=30)
        self._actual_width: int = 0
        self._actual_height: int = 0
        self._actual_fps: float = float(config.fps)
        self._last_frame_mono: float = 0.0
        self._reconnect_cooldown_sec: float = 2.0

    @property
    def driver_name(self) -> str:
        return self._config.driver or "realsense"

    @property
    def is_simulation(self) -> bool:
        return False

    def _candidate_profiles(self) -> list[tuple[int, int, int]]:
        w, h, fps = int(self._config.width), int(self._config.height), int(self._config.fps)
        cands = [
            (w, h, fps),
            (640, 480, 30),
            (640, 480, 15),
            (424, 240, 30),
            (424, 240, 15),
        ]
        deduped: list[tuple[int, int, int]] = []
        for item in cands:
            if item not in deduped:
                deduped.append(item)
        return deduped

    def _build_filters(self, rs: Any) -> list[Any]:
        if not self._config.enable_post_processing:
            return []
        filters: list[Any] = []
        extra = self._config.extra or {}
        if extra.get("spatial_filter", True) and hasattr(rs, "spatial_filter"):
            try:
                filters.append(rs.spatial_filter())
            except Exception:
                pass
        if extra.get("temporal_filter", True) and hasattr(rs, "temporal_filter"):
            try:
                filters.append(rs.temporal_filter())
            except Exception:
                pass
        if extra.get("hole_filling_filter", True) and hasattr(rs, "hole_filling_filter"):
            try:
                filters.append(rs.hole_filling_filter())
            except Exception:
                pass
        return filters

    def _start_pipeline_locked(self) -> None:
        rs = _import_pyrealsense2()
        self._rs = rs
        self._stop_pipeline_locked()

        last_exc: Exception | None = None
        started_profile: Any = None
        chosen_whf: tuple[int, int, int] | None = None
        pipeline = rs.pipeline()

        for attempt in range(3):
            for cw, ch, cfps in self._candidate_profiles():
                cfg = rs.config()
                if self._config.serial_number:
                    cfg.enable_device(self._config.serial_number)
                cfg.enable_stream(rs.stream.depth, cw, ch, rs.format.z16, cfps)
                cfg.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, cfps)
                try:
                    started_profile = pipeline.start(cfg)
                    chosen_whf = (cw, ch, cfps)
                    break
                except Exception as exc:
                    last_exc = exc
                    logger.debug("RealSense profile %dx%d@%d rejected: %s", cw, ch, cfps, exc)
            if started_profile is not None:
                break
            err_low = str(last_exc or "").lower()
            if attempt < 2 and ("busy" in err_low or "errno=16" in err_low):
                logger.info(
                    "RealSense '%s' busy during startup (attempt %d/3); retrying after USB release settle...",
                    self.camera_id,
                    attempt + 1,
                )
                time.sleep(0.45 * (attempt + 1))
                pipeline = rs.pipeline()
                continue
            break

        if started_profile is None or chosen_whf is None:
            raise RuntimeError(
                f"无法启动 RealSense 深度相机管线 (serial={self._config.serial_number or 'auto'}): {last_exc}"
            )

        device = started_profile.get_device()
        depth_sensor = device.first_depth_sensor()
        depth_scale = float(depth_sensor.get_depth_scale())
        if depth_scale <= 0.0 or not np.isfinite(depth_scale):
            depth_scale = 0.0001 if "d405" in self.driver_name.lower() else 0.001

        def _safe_dev_info(key: Any) -> str:
            try:
                if hasattr(device, "supports") and not device.supports(key):
                    return ""
                return str(device.get_info(key) or "").strip()
            except Exception:
                return ""

        model_name = _safe_dev_info(rs.camera_info.name) or self._device_info.model
        serial = _safe_dev_info(rs.camera_info.serial_number) or self._config.serial_number
        fw = _safe_dev_info(rs.camera_info.firmware_version)
        usb_type = _safe_dev_info(rs.camera_info.usb_type_descriptor)
        phys_port = _safe_dev_info(rs.camera_info.physical_port)

        # Extract exact factory-calibrated intrinsics from the active color stream
        color_profile = started_profile.get_stream(rs.stream.color)
        vsp = color_profile.as_video_stream_profile() if hasattr(color_profile, "as_video_stream_profile") else color_profile
        intr = vsp.get_intrinsics()
        intr_model = CameraIntrinsicsModel(
            width=int(getattr(intr, "width", chosen_whf[0])),
            height=int(getattr(intr, "height", chosen_whf[1])),
            fx=float(intr.fx),
            fy=float(intr.fy),
            cx=float(intr.ppx),
            cy=float(intr.ppy),
            dist_coeffs=[float(c) for c in (getattr(intr, "coeffs", None) or [0.0] * 5)],
            distortion_model=str(getattr(intr, "model", "plumb_bob")),
        )

        # Apply D405-appropriate range defaults only if user left generic values
        d_min, d_max = _infer_model_depth_range(model_name, self.driver_name)
        eff_min = float(self._config.min_depth_m)
        eff_max = float(self._config.max_depth_m)
        if "d405" in model_name.lower() and eff_max > 1.2:
            eff_min = min(eff_min, d_min)
            eff_max = d_max

        self._pipeline = pipeline
        self._device = device
        self._align = rs.align(rs.stream.color) if self._config.align_depth_to_color else None
        self._filters = self._build_filters(rs)
        self._got_frame_since_start = False
        self._depth_scale = depth_scale
        self._intrinsics = intr_model
        self._actual_width = intr_model.width
        self._actual_height = intr_model.height
        self._actual_fps = float(chosen_whf[2])
        self._device_info = DepthCameraDeviceInfo(
            driver="realsense_d405" if "d405" in model_name.lower() else self.driver_name,
            model=model_name,
            serial_number=serial,
            name=model_name,
            usb_port=phys_port or usb_type,
            firmware_version=fw,
            min_depth_m=eff_min,
            max_depth_m=eff_max,
            sdk_available=True,
            capabilities=["camera", "rgb_camera", "depth_camera"],
            metadata={
                "depth_scale": depth_scale,
                "usb_type": usb_type,
                "active_profile": f"{chosen_whf[0]}x{chosen_whf[1]}@{chosen_whf[2]}",
                "mount_mode": self._config.mount_mode,
            },
        )
        self._online = True
        self._last_error = ""
        logger.info(
            "Connected %s (serial=%s, %dx%d@%dfps, depth_scale=%.6f m/unit, range=%.2f..%.2fm)",
            model_name,
            serial or "auto",
            intr_model.width,
            intr_model.height,
            chosen_whf[2],
            depth_scale,
            eff_min,
            eff_max,
        )

    def _stop_pipeline_locked(self) -> None:
        pipe, self._pipeline = self._pipeline, None
        self._device = None
        self._align = None
        self._filters = []
        self._got_frame_since_start = False
        if pipe is not None:
            try:
                pipe.stop()
            except Exception:
                pass

    def connect(self) -> None:
        with self._lock:
            if self._grab_thread is not None and self._grab_thread.is_alive():
                # Strict single-grabber invariant: never spawn a second concurrent _grab_loop
                # while the existing thread is alive (even during temporary offline reconnect backoff).
                return
            self._stop_event.clear()
            try:
                self._start_pipeline_locked()
            except Exception as exc:
                self._online = False
                self._last_error = str(exc)
                if "pyrealsense2" in str(exc):
                    self._device_info = self._device_info.model_copy(update={"sdk_available": False})
                raise
            th = threading.Thread(
                target=self._grab_loop,
                name=f"rebot-realsense-{self.camera_id}",
                daemon=True,
            )
            self._grab_thread = th
            th.start()

    def disconnect(self) -> None:
        self._stop_event.set()
        with self._lock:
            th = self._grab_thread
            self._grab_thread = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=2.0)
        with self._lock:
            self._stop_pipeline_locked()
            self._online = False
        with self._frame_cond:
            self._latest_packet = None
            self._frame_cond.notify_all()

    def is_online(self) -> bool:
        with self._lock:
            return self._online

    def _process_frameset(self, frames: Any) -> RgbdFramePacket | None:
        if self._align is not None:
            frames = self._align.process(frames)
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            return None

        for flt in self._filters:
            try:
                depth_frame = flt.process(depth_frame)
            except Exception:
                break

        rgb_bgr = np.asanyarray(color_frame.get_data()).copy()
        depth_raw = np.asanyarray(depth_frame.get_data())
        depth_m = depth_raw.astype(np.float32) * np.float32(self._depth_scale)

        # Zero out out-of-range measurements cleanly
        d_min, d_max = self._device_info.min_depth_m, self._device_info.max_depth_m
        invalid = (~np.isfinite(depth_m)) | (depth_m < d_min) | (depth_m > d_max)
        if np.any(invalid):
            depth_m[invalid] = 0.0

        ts = time.monotonic()
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._last_frame_mono = ts
            self._actual_height, self._actual_width = int(rgb_bgr.shape[0]), int(rgb_bgr.shape[1])
            self._frame_timestamps.append(ts)
            measured_fps = self._measured_fps_locked(ts)
            intr = self._intrinsics
            k_mat = (
                intr.to_matrix_3x3()
                if intr is not None
                else np.array(
                    [[600.0, 0.0, self._actual_width * 0.5], [0.0, 600.0, self._actual_height * 0.5], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
            )
            dist = np.asarray(intr.dist_coeffs, dtype=np.float64) if intr is not None else np.zeros(5, dtype=np.float64)
            serial = self._device_info.serial_number
            model_name = self._device_info.model
            d_scale = self._depth_scale

        return RgbdFramePacket(
            rgb_bgr=rgb_bgr,
            depth_m=depth_m,
            intrinsics_k=k_mat,
            dist_coeffs=dist,
            camera_frame=self._config.camera_frame,
            timestamp_monotonic=ts,
            seq=seq,
            depth_scale=d_scale,
            device_serial=serial,
            meta={
                "source": "realsense_rgbd",
                "driver": self._device_info.driver,
                "model": model_name,
                "serial_number": serial,
                "mount_mode": self._config.mount_mode,
                "hand_eye_mode": self._config.mount_mode,
                "camera_id": self.camera_id,
                "live": True,
                "actual_width": self._actual_width,
                "actual_height": self._actual_height,
                "reported_fps": round(self._actual_fps, 1),
                "measured_fps": round(measured_fps, 1),
                "fourcc": "RS_RGBD",
                "depth_scale": d_scale,
                "min_depth_m": d_min,
                "max_depth_m": d_max,
                "seq": seq,
                "timestamp_monotonic": ts,
            },
        )

    def _grab_loop(self) -> None:
        consecutive_errors = 0
        consecutive_start_failures = 0
        while not self._stop_event.is_set():
            with self._lock:
                pipe = self._pipeline
                got_first = self._got_frame_since_start
            if pipe is None:
                cooldown = min(
                    6.0,
                    self._reconnect_cooldown_sec * (1.0 + 0.5 * min(consecutive_start_failures, 4)),
                )
                if self._stop_event.wait(cooldown):
                    break
                if self._stop_event.is_set():
                    break
                with self._lock:
                    if self._stop_event.is_set():
                        break
                    try:
                        self._start_pipeline_locked()
                        consecutive_errors = 0
                        consecutive_start_failures = 0
                    except Exception as exc:
                        consecutive_start_failures += 1
                        self._online = False
                        self._last_error = str(exc)
                continue

            timeout_ms = self._steady_frame_timeout_ms if got_first else self._first_frame_timeout_ms
            try:
                frames = pipe.wait_for_frames(timeout_ms=timeout_ms)
                pkt = self._process_frameset(frames)
                if pkt is not None:
                    consecutive_errors = 0
                    with self._lock:
                        self._got_frame_since_start = True
                        self._zero_frame_restarts = 0
                    with self._frame_cond:
                        self._latest_packet = pkt
                        self._frame_cond.notify_all()
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                consecutive_errors += 1
                logger.warning("RealSense grab error (%d): %s", consecutive_errors, exc)
                if consecutive_errors >= 5:
                    dev_for_reset: Any = None
                    do_hw_reset = False
                    with self._lock:
                        dev_for_reset = self._device
                        if not self._got_frame_since_start:
                            self._zero_frame_restarts += 1
                        else:
                            self._zero_frame_restarts = 1
                        self._stop_pipeline_locked()
                        self._online = False
                        self._last_error = f"RealSense 连续取帧失败：{exc}"
                        now = time.monotonic()
                        if (
                            self._zero_frame_restarts >= 2
                            and dev_for_reset is not None
                            and callable(getattr(dev_for_reset, "hardware_reset", None))
                            and (now - self._last_hw_reset_mono) >= self._hw_reset_min_interval_sec
                        ):
                            self._last_hw_reset_mono = now
                            self._zero_frame_restarts = 0
                            do_hw_reset = True
                    with self._frame_cond:
                        self._latest_packet = None
                        self._frame_cond.notify_all()
                    if do_hw_reset and not self._stop_event.is_set():
                        logger.warning(
                            "RealSense '%s' wedged across consecutive restarts; issuing USB hardware_reset()...",
                            self.camera_id,
                        )
                        try:
                            dev_for_reset.hardware_reset()
                        except Exception as reset_exc:
                            logger.warning("RealSense hardware_reset failed: %s", reset_exc)
                        if self._stop_event.wait(self._hw_reset_wait_sec):
                            break
                else:
                    self._stop_event.wait(0.05)

    def _measured_fps_locked(self, now: float) -> float:
        recent = [ts for ts in self._frame_timestamps if (now - ts) <= 2.5]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        return (len(recent) - 1) / span if span > 1e-4 else 0.0

    def _clone_packet(self, pkt: RgbdFramePacket) -> RgbdFramePacket:
        return RgbdFramePacket(
            rgb_bgr=pkt.rgb_bgr.copy(),
            depth_m=pkt.depth_m.copy(),
            intrinsics_k=pkt.intrinsics_k.copy(),
            dist_coeffs=pkt.dist_coeffs.copy() if pkt.dist_coeffs is not None else None,
            camera_frame=pkt.camera_frame,
            timestamp_monotonic=pkt.timestamp_monotonic,
            seq=pkt.seq,
            depth_scale=pkt.depth_scale,
            device_serial=pkt.device_serial,
            meta=dict(pkt.meta),
        )

    def read_rgbd(self, timeout_s: float = 0.10) -> RgbdFramePacket | None:
        return self.wait_latest_rgbd(last_seq=-1, timeout_s=timeout_s)

    def wait_latest_rgbd(
        self,
        *,
        last_seq: int = -1,
        timeout_s: float = 0.10,
    ) -> RgbdFramePacket | None:
        if not self.is_online():
            with self._lock:
                has_live_thread = self._grab_thread is not None and self._grab_thread.is_alive()
            if has_live_thread:
                # Single grabber thread is already performing backoff reconnect; avoid concurrent connect() storms.
                return None
            try:
                self.connect()
            except Exception:
                return None

        deadline = time.monotonic() + max(0.005, float(timeout_s))
        with self._frame_cond:
            while True:
                pkt = self._latest_packet
                if pkt is not None and (last_seq < 0 or pkt.seq != last_seq):
                    return self._clone_packet(pkt)
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return self._clone_packet(pkt) if (pkt is not None and last_seq < 0) else None
                self._frame_cond.wait(timeout=rem)

    def get_intrinsics(self) -> CameraIntrinsicsModel | None:
        with self._lock:
            return self._intrinsics.model_copy(deep=True) if self._intrinsics is not None else None

    def get_device_info(self) -> DepthCameraDeviceInfo:
        with self._lock:
            return self._device_info.model_copy(deep=True)

    def read_sensor_health(self) -> SensorHealth:
        now = time.monotonic()
        with self._lock:
            online = self._online
            last_ts = self._last_frame_mono
            err = self._last_error
            fps = self._measured_fps_locked(now) or (self._actual_fps if online else 0.0)
        stale = online and last_ts > 0 and (now - last_ts) > 2.5
        status = "degraded" if stale else ("online" if online else "offline")
        return SensorHealth(
            sensor_id=self._config.sensor_id or self.camera_id,
            status=status,
            safety_critical=False,
            fps=round(float(fps), 1) if online else 0.0,
            last_heartbeat=last_ts if last_ts > 0 else (now if online else 0.0),
            error_message=err if not online else ("RealSense 帧流超时" if stale else ""),
        )

    def get_live_stream_stats(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            measured = self._measured_fps_locked(now)
            has_live = self._actual_width > 0 and self._actual_height > 0
            age = round(max(0.0, now - self._last_frame_mono), 2) if self._last_frame_mono > 0 else None
            stream_active = bool(self._last_frame_mono > 0 and (now - self._last_frame_mono) <= 2.5)
            return {
                "driver": self._device_info.driver,
                "model": self._device_info.model,
                "serial_number": self._device_info.serial_number,
                "camera_id": self.camera_id,
                "online": self._online,
                "configured_width": int(self._config.width),
                "configured_height": int(self._config.height),
                "configured_fps": int(self._config.fps),
                "actual_width": int(self._actual_width if has_live else self._config.width),
                "actual_height": int(self._actual_height if has_live else self._config.height),
                "has_live_frame": has_live,
                "reported_fps": round(self._actual_fps, 1),
                "measured_fps": round(measured, 1) if stream_active else 0.0,
                "fourcc": "RS_RGBD",
                "depth_scale": self._depth_scale,
                "min_depth_m": self._device_info.min_depth_m,
                "max_depth_m": self._device_info.max_depth_m,
                "stream_active": stream_active,
                "last_frame_age_sec": age,
                "error": self._last_error,
            }

"""Orbbec RGB-D camera adapter extension (`pyorbbecsdk`, e.g., Gemini 2 / Femto Bolt / Astra).

Demonstrates and fulfills the multi-vendor depth camera abstraction with lazy SDK loading
and Linux USB VID (0x2bc5) discovery so adding Orbbec hardware requires zero framework changes.
"""

from __future__ import annotations

import logging
import threading
import time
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

logger = logging.getLogger("rebot_agent.hardware.cameras.orbbec")

ORBBEC_USB_VID = "2bc5"


def _import_pyorbbecsdk() -> Any:
    try:
        import pyorbbecsdk as ob  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "未安装奥比中光 Python SDK (`pyorbbecsdk`)。"
            "请先按照 Orbbec SDK 文档安装 `pyorbbecsdk` 后再启用 `driver: orbbec`。"
        ) from exc
    return ob


def discover_orbbec_devices() -> list[DepthCameraDeviceInfo]:
    """Discover connected Orbbec RGB-D cameras via `pyorbbecsdk` or Linux USB VID fallback."""
    try:
        ob = _import_pyorbbecsdk()
        ctx = ob.Context()
        dev_list = ctx.query_devices()
        count = dev_list.get_count() if hasattr(dev_list, "get_count") else len(dev_list)
        out: list[DepthCameraDeviceInfo] = []
        for idx in range(int(count)):
            info = dev_list.get_device_info(idx) if hasattr(dev_list, "get_device_info") else dev_list[idx]
            name = str(info.get_name() if hasattr(info, "get_name") else "Orbbec RGB-D")
            serial = str(info.get_serial_number() if hasattr(info, "get_serial_number") else "")
            fw = str(info.get_firmware_version() if hasattr(info, "get_firmware_version") else "")
            out.append(
                DepthCameraDeviceInfo(
                    driver="orbbec",
                    model=name,
                    serial_number=serial,
                    name=name,
                    firmware_version=fw,
                    min_depth_m=0.15,
                    max_depth_m=3.00,
                    sdk_available=True,
                    capabilities=["camera", "rgb_camera", "depth_camera"],
                    metadata={"probe_source": "pyorbbecsdk"},
                )
            )
        return out
    except RuntimeError:
        pass
    except Exception as exc:
        logger.debug("Orbbec SDK query failed: %s", exc)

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
        if vid != ORBBEC_USB_VID:
            continue
        prod = "Orbbec RGB-D"
        pf = dev_dir / "product"
        if pf.is_file():
            try:
                prod = pf.read_text(encoding="utf-8").strip() or prod
            except OSError:
                pass
        serial = ""
        sf = dev_dir / "serial"
        if sf.is_file():
            try:
                serial = sf.read_text(encoding="utf-8").strip()
            except OSError:
                pass
        found.append(
            DepthCameraDeviceInfo(
                driver="orbbec",
                model=prod,
                serial_number=serial,
                name=prod,
                usb_port=dev_dir.name,
                min_depth_m=0.15,
                max_depth_m=3.00,
                sdk_available=False,
                capabilities=["camera", "rgb_camera", "depth_camera"],
                metadata={
                    "vendor_id": f"0x{vid}",
                    "product_id": f"0x{pid}",
                    "probe_source": "linux_sysfs_usb",
                    "sdk_hint": "请安装 pyorbbecsdk",
                },
            )
        )
    return found


class OrbbecDepthCameraAdapter(DepthCameraAdapter):
    """Thread-safe Orbbec RGB-D adapter implementing `DepthCameraAdapter` via `pyorbbecsdk`."""

    def __init__(self, config: DepthCameraConfig) -> None:
        super().__init__(config)
        self._lock = threading.RLock()
        self._pipeline: Any = None
        self._online = False
        self._last_error = ""
        self._intrinsics: CameraIntrinsicsModel | None = None
        self._seq = 0
        self._last_frame_mono = 0.0
        self._device_info = DepthCameraDeviceInfo(
            driver=config.driver or "orbbec",
            model="Orbbec RGB-D",
            serial_number=config.serial_number,
            name=config.driver or "orbbec",
            min_depth_m=config.min_depth_m,
            max_depth_m=config.max_depth_m,
            sdk_available=True,
        )

    @property
    def driver_name(self) -> str:
        return self._config.driver or "orbbec"

    @property
    def is_simulation(self) -> bool:
        return False

    def connect(self) -> None:
        with self._lock:
            if self._online and self._pipeline is not None:
                return
            try:
                ob = _import_pyorbbecsdk()
            except RuntimeError as exc:
                self._online = False
                self._last_error = str(exc)
                self._device_info = self._device_info.model_copy(update={"sdk_available": False})
                raise

            pipe = ob.Pipeline()
            cfg = ob.Config()
            color_profiles = pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
            depth_profiles = pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
            c_prof = color_profiles.get_default_video_stream_profile()
            d_prof = depth_profiles.get_default_video_stream_profile()
            cfg.enable_stream(c_prof)
            cfg.enable_stream(d_prof)
            if self._config.align_depth_to_color and hasattr(cfg, "set_align_mode"):
                cfg.set_align_mode(ob.OBAlignMode.SW_MODE)
            pipe.start(cfg)
            self._pipeline = pipe
            if hasattr(pipe, "get_camera_param"):
                cp = pipe.get_camera_param()
                rgb_i = cp.rgb_intrinsic
                self._intrinsics = CameraIntrinsicsModel(
                    width=int(getattr(rgb_i, "width", self._config.width)),
                    height=int(getattr(rgb_i, "height", self._config.height)),
                    fx=float(rgb_i.fx),
                    fy=float(rgb_i.fy),
                    cx=float(rgb_i.cx),
                    cy=float(rgb_i.cy),
                )
            self._online = True
            self._last_error = ""

    def disconnect(self) -> None:
        with self._lock:
            pipe, self._pipeline = self._pipeline, None
            self._online = False
        if pipe is not None:
            try:
                pipe.stop()
            except Exception:
                pass

    def is_online(self) -> bool:
        with self._lock:
            return self._online

    def read_rgbd(self, timeout_s: float = 0.10) -> RgbdFramePacket | None:
        if not self.is_online():
            try:
                self.connect()
            except Exception:
                return None
        with self._lock:
            pipe = self._pipeline
        if pipe is None:
            return None
        try:
            frames = pipe.wait_for_frames(int(max(50, timeout_s * 1000)))
            if frames is None:
                return None
            c_frame = frames.get_color_frame()
            d_frame = frames.get_depth_frame()
            if c_frame is None or d_frame is None:
                return None
            w, h = int(c_frame.get_width()), int(c_frame.get_height())
            rgb_bgr = np.frombuffer(c_frame.get_data(), dtype=np.uint8).reshape((h, w, 3)).copy()
            scale = float(d_frame.get_depth_scale()) if hasattr(d_frame, "get_depth_scale") else 0.001
            # Orbbec SDK commonly reports scale in mm/unit -> convert to meters if > 0.05
            if scale > 0.05:
                scale = scale * 0.001
            dw, dh = int(d_frame.get_width()), int(d_frame.get_height())
            depth_m = np.frombuffer(d_frame.get_data(), dtype=np.uint16).reshape((dh, dw)).astype(np.float32) * np.float32(scale)
            ts = time.monotonic()
            with self._lock:
                self._seq += 1
                self._last_frame_mono = ts
                seq = self._seq
                k_mat = (
                    self._intrinsics.to_matrix_3x3()
                    if self._intrinsics is not None
                    else np.array([[600.0, 0.0, w * 0.5], [0.0, 600.0, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
                )
            return RgbdFramePacket(
                rgb_bgr=rgb_bgr,
                depth_m=depth_m,
                intrinsics_k=k_mat,
                camera_frame=self._config.camera_frame,
                timestamp_monotonic=ts,
                seq=seq,
                depth_scale=scale,
                device_serial=self._device_info.serial_number,
                meta={
                    "source": "depth_camera",
                    "driver": self.driver_name,
                    "model": self._device_info.model,
                    "mount_mode": self._config.mount_mode,
                    "hand_eye_mode": self._config.mount_mode,
                    "camera_id": self.camera_id,
                    "live": True,
                    "actual_width": w,
                    "actual_height": h,
                    "seq": seq,
                    "timestamp_monotonic": ts,
                },
            )
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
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

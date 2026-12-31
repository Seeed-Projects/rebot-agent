"""ReSpeaker XVF3800 4-Mic 44mm USB Direction of Arrival (DoA) reader.

Implements the vendor USB control transfer protocol from:
https://github.com/respeaker/reSpeaker_XVF3800_4MIC_44mm/blob/main/python_control/respeaker_get_doa.py
"""

from __future__ import annotations

import contextlib
import errno
import logging
import math
import struct
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger("rebot_agent.voice.respeaker_doa")

DEFAULT_VID = 0x2886
DEFAULT_TIMEOUT_MS = 2000

# USB control transfer constants matching usb.util (kept here so tests work even without libusb)
_CTRL_OUT = 0x00
_CTRL_IN = 0x80
_CTRL_TYPE_VENDOR = 0x40
_CTRL_RECIPIENT_DEVICE = 0x00

# name -> (resid, cmdid, length, access, data_type)
PARAMETERS: dict[str, tuple[int, int, int, str, str]] = {
    "VERSION": (48, 0, 3, "ro", "uint8"),
    "AEC_ASROUTONOFF": (33, 35, 1, "rw", "int32"),
    "AEC_AZIMUTH_VALUES": (33, 75, 16, "ro", "radians"),
    "DOA_VALUE": (20, 18, 4, "ro", "uint16"),
    "AUDIO_MGR_OP_L": (35, 15, 2, "rw", "uint8"),
    "AUDIO_MGR_OP_R": (35, 19, 2, "rw", "uint8"),
    "AUDIO_MGR_OP_CH3": (35, 28, 2, "rw", "uint8"),
    "AUDIO_MGR_OP_CH4": (35, 29, 2, "rw", "uint8"),
    "AUDIO_MGR_OP_CH5": (35, 30, 2, "rw", "uint8"),
    "AUDIO_MGR_OP_CH6": (35, 31, 2, "rw", "uint8"),
    "REBOOT": (48, 7, 1, "wo", "uint8"),
}


class ReSpeakerDoaReading(BaseModel):
    """Structured Direction of Arrival (DoA) snapshot from ReSpeaker XVF3800."""

    available: bool = False
    doa_deg: int | None = None
    adjusted_doa_deg: int | None = None
    speech_detected: bool = False
    azimuth_rad: list[float] = Field(default_factory=list)
    azimuth_deg: list[float] = Field(default_factory=list)
    firmware_version: str | None = None
    vendor_id: str | None = None
    product_id: str | None = None
    sampled_at: float = Field(default_factory=time.monotonic)
    wall_time: float = Field(default_factory=time.time)
    error: str = ""


def _parse_doa_response(raw: list[int] | tuple[int, ...] | bytes | bytearray) -> tuple[int, bool]:
    """Decode XVF3800 DOA_VALUE vendor transfer response.

    Response layout (5 bytes):
      [0]: status byte
      [1]: DOA angle low byte
      [2]: DOA angle high byte (little-endian uint16, 0..359 deg)
      [3]: speech_detected flag (0 or 1)
      [4]: reserved / speech_detected high byte
    """
    if len(raw) < 4:
        raise ValueError(f"Unexpected DOA_VALUE response length: {len(raw)} (expected >= 4)")
    doa_deg = (int(raw[1]) + int(raw[2]) * 256) % 360
    speech_detected = bool(raw[3])
    return doa_deg, speech_detected


def _parse_version_response(raw: list[int] | tuple[int, ...] | bytes | bytearray) -> str:
    if len(raw) < 4:
        return ".".join(str(int(b)) for b in raw[1:]) if len(raw) > 1 else ""
    return f"{int(raw[1])}.{int(raw[2])}.{int(raw[3])}"


def _format_usb_error(exc: Exception, *, vid: int, pid: int | None) -> str:
    err_no = getattr(exc, "errno", None)
    if err_no == errno.EACCES or "access denied" in str(exc).lower() or "insufficient permissions" in str(exc).lower():
        return (
            f"ReSpeaker USB 权限不足 (VID=0x{vid:04x}, Errno 13)。"
            f'请添加 udev 规则: SUBSYSTEM=="usb", ATTR{{idVendor}}=="{vid:04x}", MODE="0666" '
            "并执行 sudo udevadm control --reload-rules && sudo udevadm trigger 后重新插拔设备。"
        )
    if type(exc).__name__ == "NoBackendError":
        return "未检测到 libusb 后端（Linux 请安装 libusb-1.0-0；Windows 请安装 libusb-package）。"
    target = f"VID=0x{vid:04x}" if pid is None else f"VID=0x{vid:04x}, PID=0x{pid:04x}"
    return f"ReSpeaker USB DoA 读取失败 ({target}): {exc}"


class ReSpeakerDevice:
    """Low-level USB vendor control transfer wrapper for ReSpeaker XVF3800."""

    TIMEOUT = DEFAULT_TIMEOUT_MS

    def __init__(self, dev: Any, *, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> None:
        self.dev = dev
        self.timeout_ms = max(100, int(timeout_ms))

    @property
    def vendor_id(self) -> int | None:
        val = getattr(self.dev, "idVendor", None)
        return int(val) if val is not None else None

    @property
    def product_id(self) -> int | None:
        val = getattr(self.dev, "idProduct", None)
        return int(val) if val is not None else None

    def write(self, name: str, data_list: list[Any]) -> None:
        if name not in PARAMETERS:
            raise KeyError(f"Unknown ReSpeaker parameter: {name}")
        resid, cmdid, data_cnt, access, data_type = PARAMETERS[name]
        if access == "ro":
            raise ValueError(f"{name} is read-only")
        if len(data_list) != data_cnt:
            raise ValueError(f"{name} value count is not {data_cnt}")

        payload = bytearray()
        if data_type in ("float", "radians"):
            for item in data_list:
                payload.extend(struct.pack("<f", float(item)))
        elif data_type in ("char", "uint8"):
            for item in data_list:
                payload.extend(int(item).to_bytes(1, byteorder="little"))
        else:
            for item in data_list:
                payload.extend(struct.pack("<i", int(item)))

        self.dev.ctrl_transfer(
            _CTRL_OUT | _CTRL_TYPE_VENDOR | _CTRL_RECIPIENT_DEVICE,
            0,
            cmdid,
            resid,
            bytes(payload),
            self.timeout_ms,
        )

    def read(self, name: str) -> Any:
        if name not in PARAMETERS:
            raise KeyError(f"Unknown ReSpeaker parameter: {name}")
        resid, raw_cmdid, data_len, _access, data_type = PARAMETERS[name]
        cmdid = 0x80 | raw_cmdid
        length = (data_len * 4 + 1) if data_type == "int32" else (data_len + 1)  # +1 byte for status

        response = None
        for _ in range(25):
            response = self.dev.ctrl_transfer(
                _CTRL_IN | _CTRL_TYPE_VENDOR | _CTRL_RECIPIENT_DEVICE,
                0,
                cmdid,
                resid,
                length,
                self.timeout_ms,
            )
            if len(response) > 0 and int(response[0]) == 64:  # SERVICER_COMMAND_RETRY
                time.sleep(0.005)
                continue
            break

        assert response is not None
        if data_type == "radians":
            byte_data = response.tobytes() if hasattr(response, "tobytes") else bytes(response)
            num_values = (length - 1) // 4
            return struct.unpack("<" + "f" * num_values, byte_data[1:length])
        if data_type == "int32":
            byte_data = response.tobytes() if hasattr(response, "tobytes") else bytes(response)
            return struct.unpack("<" + "i" * data_len, byte_data[1:length])
        return response.tolist() if hasattr(response, "tolist") else list(response)

    def configure_6ch_aec_residuals(self) -> dict[str, Any]:
        """Configure XVF3800 USB routing for 6ch full-duplex IPDnet2 + KWS + STT.

        - AEC_ASROUTONOFF = 0  (category 7 outputs 4-mic linear AEC residuals, not 4 ASR beams)
        - CH1 (OP_L)   = (8, 0) processed speech beam (NS + AEC + AES + AGC)
        - CH2 (OP_R)   = (5, 0) aligned far-end speaker reference (MUX_FAR_END_SYSDELAY)
        - CH3..CH6     = (7, 0..3) 4-mic linear AEC residuals
        """
        self.write("AEC_ASROUTONOFF", [0])
        self.write("AUDIO_MGR_OP_L", [8, 0])
        self.write("AUDIO_MGR_OP_R", [5, 0])
        self.write("AUDIO_MGR_OP_CH3", [7, 0])
        self.write("AUDIO_MGR_OP_CH4", [7, 1])
        self.write("AUDIO_MGR_OP_CH5", [7, 2])
        self.write("AUDIO_MGR_OP_CH6", [7, 3])
        time.sleep(0.05)
        asrout = int(self.read("AEC_ASROUTONOFF")[0])
        op_l = tuple(int(v) for v in self.read("AUDIO_MGR_OP_L")[1:3])
        op_r = tuple(int(v) for v in self.read("AUDIO_MGR_OP_R")[1:3])
        ch3_6 = [
            tuple(int(v) for v in self.read(f"AUDIO_MGR_OP_CH{i}")[1:3])
            for i in (3, 4, 5, 6)
        ]
        return {
            "aec_asroutonoff": asrout,
            "audio_mgr_op_l": op_l,
            "audio_mgr_op_r": op_r,
            "ch3_to_ch6_mux": ch3_6,
        }

    def read_version(self) -> str:
        return _parse_version_response(self.read("VERSION"))

    def read_doa(self) -> tuple[int, bool]:
        return _parse_doa_response(self.read("DOA_VALUE"))

    def read_azimuth_radians(self) -> list[float]:
        return [float(v) for v in self.read("AEC_AZIMUTH_VALUES")]

    def close(self) -> None:
        with contextlib.suppress(Exception):
            import usb.util

            usb.util.dispose_resources(self.dev)


def find_respeaker(
    vid: int = DEFAULT_VID,
    pid: int | None = None,
    *,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> ReSpeakerDevice | None:
    """Discover a ReSpeaker XVF3800 USB device by VID (and optional PID)."""
    try:
        import usb.core
    except ImportError as exc:
        raise RuntimeError("未安装 pyusb，请执行 uv add pyusb 后重试。") from exc

    if sys.platform.startswith("win"):
        try:
            import libusb_package
        except ImportError as exc:
            raise RuntimeError(
                "Windows 读取 ReSpeaker USB DoA 需要安装 libusb-package（pip install libusb-package）。"
            ) from exc
        usb_find = libusb_package.find
    else:
        usb_find = usb.core.find

    if pid is not None:
        dev = usb_find(idVendor=vid, idProduct=pid)
        return ReSpeakerDevice(dev, timeout_ms=timeout_ms) if dev is not None else None

    devices = list(usb_find(find_all=True, idVendor=vid) or [])
    if not devices:
        return None
    devices.sort(key=lambda device: getattr(device, "idProduct", 0))
    return ReSpeakerDevice(devices[0], timeout_ms=timeout_ms)


def configure_respeaker_6ch_mode(
    *,
    vid: int = DEFAULT_VID,
    pid: int | None = None,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> dict[str, Any]:
    """Find ReSpeaker XVF3800 over USB and configure its 6ch AEC-residual register routing."""
    dev = find_respeaker(vid=vid, pid=pid, timeout_ms=timeout_ms)
    if dev is None:
        return {"ok": False, "error": f"未检测到 ReSpeaker XVF3800 USB 设备 (VID=0x{vid:04x})。"}
    try:
        state = dev.configure_6ch_aec_residuals()
        return {"ok": True, **state}
    except Exception as exc:
        return {"ok": False, "error": _format_usb_error(exc, vid=vid, pid=pid)}
    finally:
        dev.close()


class ReSpeakerDoaReader:
    """Thread-safe managed ReSpeaker DoA reader with automatic reconnect and caching."""

    def __init__(
        self,
        *,
        vid: int = DEFAULT_VID,
        pid: int | None = None,
        angle_offset_deg: float = 0.0,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        finder: Callable[..., ReSpeakerDevice | None] | None = None,
    ) -> None:
        self._vid = vid
        self._pid = pid
        self._angle_offset_deg = float(angle_offset_deg)
        self._timeout_ms = timeout_ms
        self._finder = finder or find_respeaker
        self._lock = threading.Lock()
        self._device: ReSpeakerDevice | None = None
        self._device_key: tuple[int, int | None] | None = None
        self._firmware_version: str | None = None
        self._last_reading = ReSpeakerDoaReading()

    def last_reading(self) -> ReSpeakerDoaReading:
        with self._lock:
            return self._last_reading.model_copy(deep=True)

    def _close_locked(self) -> None:
        if self._device is not None:
            self._device.close()
        self._device = None
        self._device_key = None
        self._firmware_version = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def read(
        self,
        *,
        include_azimuth: bool = False,
        vid: int | None = None,
        pid: int | None = None,
        angle_offset_deg: float | None = None,
    ) -> ReSpeakerDoaReading:
        """Synchronously read current DoA angle and speech activity over USB."""
        use_vid = self._vid if vid is None else int(vid)
        use_pid = self._pid if pid is None else pid
        use_offset = self._angle_offset_deg if angle_offset_deg is None else float(angle_offset_deg)

        with self._lock:
            if self._device is not None and self._device_key != (use_vid, use_pid):
                self._close_locked()

            try:
                if self._device is None:
                    self._device = self._finder(vid=use_vid, pid=use_pid, timeout_ms=self._timeout_ms)
                    self._device_key = (use_vid, use_pid)
                if self._device is None:
                    target = (
                        f"VID=0x{use_vid:04x}"
                        if use_pid is None
                        else f"VID=0x{use_vid:04x}, PID=0x{use_pid:04x}"
                    )
                    reading = ReSpeakerDoaReading(
                        available=False,
                        error=f"未检测到 ReSpeaker XVF3800 USB 设备 ({target})。",
                    )
                    self._last_reading = reading
                    return reading.model_copy(deep=True)

                if self._firmware_version is None:
                    with contextlib.suppress(Exception):
                        self._firmware_version = self._device.read_version()

                doa_deg, speech_detected = self._device.read_doa()
                adjusted = round(doa_deg + use_offset) % 360

                azimuth_rad: list[float] = []
                azimuth_deg: list[float] = []
                if include_azimuth:
                    with contextlib.suppress(Exception):
                        azimuth_rad = [round(v, 4) for v in self._device.read_azimuth_radians()]
                        azimuth_deg = [round(math.degrees(v) % 360.0, 1) for v in azimuth_rad]

                dev_vid = self._device.vendor_id
                dev_pid = self._device.product_id
                reading = ReSpeakerDoaReading(
                    available=True,
                    doa_deg=doa_deg,
                    adjusted_doa_deg=adjusted,
                    speech_detected=speech_detected,
                    azimuth_rad=azimuth_rad,
                    azimuth_deg=azimuth_deg,
                    firmware_version=self._firmware_version,
                    vendor_id=f"0x{dev_vid:04x}" if dev_vid is not None else f"0x{use_vid:04x}",
                    product_id=f"0x{dev_pid:04x}" if dev_pid is not None else None,
                    error="",
                )
                self._last_reading = reading
                return reading.model_copy(deep=True)
            except Exception as exc:
                self._close_locked()
                reading = ReSpeakerDoaReading(
                    available=False,
                    vendor_id=f"0x{use_vid:04x}",
                    product_id=f"0x{use_pid:04x}" if use_pid is not None else None,
                    error=_format_usb_error(exc, vid=use_vid, pid=use_pid),
                )
                self._last_reading = reading
                return reading.model_copy(deep=True)

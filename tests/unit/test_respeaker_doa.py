"""Unit tests for ReSpeaker XVF3800 USB DoA protocol and reader."""

from __future__ import annotations

import errno
import math
import struct
from typing import Any

import pytest

from rebot_agent.voice import respeaker_doa
from rebot_agent.voice.respeaker_doa import (
    DEFAULT_VID,
    ReSpeakerDevice,
    ReSpeakerDoaReader,
    find_respeaker,
)


class _FakeUsbDev:
    def __init__(
        self,
        *,
        vid: int = DEFAULT_VID,
        pid: int = 0x0024,
        doa_deg: int = 314,
        speech: bool = True,
        version: tuple[int, int, int] = (1, 2, 3),
        azimuth: tuple[float, float, float, float] = (0.0, math.pi / 2, math.pi, 3 * math.pi / 2),
        fail_exc: Exception | None = None,
    ) -> None:
        self.idVendor = vid
        self.idProduct = pid
        self.doa_deg = doa_deg
        self.speech = speech
        self.version = version
        self.azimuth = azimuth
        self.fail_exc = fail_exc
        self.calls: list[tuple[Any, ...]] = []

    def ctrl_transfer(
        self,
        bmRequestType: int,
        bRequest: int,
        wValue: int,
        wIndex: int,
        data_or_wLength: Any,
        timeout: int = 0,
    ) -> bytearray:
        self.calls.append((bmRequestType, bRequest, wValue, wIndex, data_or_wLength, timeout))
        if self.fail_exc is not None:
            raise self.fail_exc
        if bmRequestType == 0xC0:  # CTRL_IN | VENDOR | DEVICE
            if wIndex == 20 and wValue == (0x80 | 18):  # DOA_VALUE
                lo = self.doa_deg & 0xFF
                hi = (self.doa_deg >> 8) & 0xFF
                return bytearray([0, lo, hi, 1 if self.speech else 0, 0])
            if wIndex == 48 and wValue == (0x80 | 0):  # VERSION
                return bytearray([0, *self.version])
            if wIndex == 33 and wValue == (0x80 | 75):  # AEC_AZIMUTH_VALUES
                return bytearray(b"\x00" + struct.pack("<ffff", *self.azimuth))
        if bmRequestType == 0x40:  # CTRL_OUT | VENDOR | DEVICE
            return bytearray()
        raise AssertionError(f"Unexpected USB transfer: {bmRequestType:#x}, {wValue:#x}, {wIndex}")


def test_respeaker_device_protocol_read_and_write() -> None:
    usb_dev = _FakeUsbDev(doa_deg=314, speech=True, version=(2, 0, 5))
    dev = ReSpeakerDevice(usb_dev, timeout_ms=1500)

    assert dev.read_version() == "2.0.5"
    doa, speech = dev.read_doa()
    assert doa == 314
    assert speech is True

    az = dev.read_azimuth_radians()
    assert len(az) == 4
    assert math.isclose(az[1], math.pi / 2, rel_tol=1e-4)

    # Verify exact protocol transfer args for DOA_VALUE
    doa_call = [c for c in usb_dev.calls if c[3] == 20][0]
    assert doa_call[0] == 0xC0
    assert doa_call[1] == 0
    assert doa_call[2] == (0x80 | 18)
    assert doa_call[4] == 5
    assert doa_call[5] == 1500

    # Write works for write-only REBOOT and rejects read-only DOA_VALUE
    dev.write("REBOOT", [1])
    write_call = usb_dev.calls[-1]
    assert write_call[0] == 0x40
    assert write_call[2] == 7
    assert write_call[3] == 48
    assert write_call[4] == b"\x01"

    with pytest.raises(ValueError, match="read-only"):
        dev.write("DOA_VALUE", [0, 0, 0, 0])


def test_respeaker_doa_reader_offset_azimuth_and_recovery() -> None:
    usb_dev = _FakeUsbDev(doa_deg=350, speech=True)
    finder_calls = 0

    def finder(*, vid: int, pid: int | None, timeout_ms: int) -> ReSpeakerDevice | None:
        nonlocal finder_calls
        finder_calls += 1
        return ReSpeakerDevice(usb_dev, timeout_ms=timeout_ms)

    reader = ReSpeakerDoaReader(angle_offset_deg=30.0, finder=finder)
    r1 = reader.read(include_azimuth=True)
    assert r1.available is True
    assert r1.doa_deg == 350
    assert r1.adjusted_doa_deg == 20  # (350 + 30) % 360
    assert r1.speech_detected is True
    assert r1.firmware_version == "1.2.3"
    assert r1.vendor_id == "0x2886"
    assert r1.product_id == "0x0024"
    assert len(r1.azimuth_deg) == 4
    assert finder_calls == 1

    # Negative offset wrapping
    r2 = reader.read(angle_offset_deg=-360.0 + 10.0)
    assert r2.adjusted_doa_deg == 0

    # Simulate USB disconnect / transient error -> closes handle -> recovers on next read
    usb_dev.fail_exc = OSError(errno.ENODEV, "Device disconnected")
    r_err = reader.read()
    assert r_err.available is False
    assert "读取失败" in r_err.error

    usb_dev.fail_exc = None
    usb_dev.doa_deg = 90
    usb_dev.speech = False
    r_ok = reader.read(angle_offset_deg=0.0)
    assert r_ok.available is True
    assert r_ok.doa_deg == 90
    assert r_ok.speech_detected is False
    assert finder_calls == 2
    reader.close()


def test_respeaker_doa_reader_permission_denied_guidance() -> None:
    err = OSError(errno.EACCES, "Access denied (insufficient permissions)")
    usb_dev = _FakeUsbDev(fail_exc=err)
    reader = ReSpeakerDoaReader(finder=lambda **kw: ReSpeakerDevice(usb_dev))
    res = reader.read()
    assert res.available is False
    assert "Errno 13" in res.error
    assert "udev" in res.error
    assert "2886" in res.error


def test_respeaker_doa_reader_device_not_found() -> None:
    reader = ReSpeakerDoaReader(finder=lambda **kw: None)
    res = reader.read()
    assert res.available is False
    assert "未检测到 ReSpeaker" in res.error


def test_find_respeaker_auto_discovers_sorted_by_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    import usb.core

    dev_high = _FakeUsbDev(pid=0x0030)
    dev_low = _FakeUsbDev(pid=0x0018)

    def fake_find(*, find_all: bool = False, idVendor: int = 0, idProduct: int | None = None):
        assert idVendor == DEFAULT_VID
        if find_all:
            return [dev_high, dev_low]
        return dev_high if idProduct == 0x0030 else None

    monkeypatch.setattr(respeaker_doa.sys, "platform", "linux")
    monkeypatch.setattr(usb.core, "find", fake_find)

    auto_dev = find_respeaker()
    assert auto_dev is not None
    assert auto_dev.product_id == 0x0018

    explicit_dev = find_respeaker(pid=0x0030)
    assert explicit_dev is not None
    assert explicit_dev.product_id == 0x0030

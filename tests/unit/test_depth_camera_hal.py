"""Unit tests for the extensible multi-vendor depth camera hardware abstraction layer.

Covers:
1. DepthCameraRegistry: built-in drivers, aliases (realsense_d405, orbbec_gemini, mujoco_wrist_rgbd),
   custom third-party driver registration & pluggable device discovery.
2. RealSenseDepthCameraAdapter (via injected fake `pyrealsense2`): D405 dynamic depth_scale=0.0001,
   pixel alignment, spatial/temporal/hole-filling filter chain, factory intrinsics extraction,
   profile fallback negotiation, background thread streaming, disconnect & SensorHealth.
3. Orbbec & ROS 2 RGB-D adapters graceful fail-closed behavior without SDK.
4. MockDepthCameraAdapter + StereoCameraManager single-pipeline delegation + depth colormap preview.
5. DepthCameraManager multi-camera coexistence (wrist + fixed global cameras simultaneously).
6. Static import invariant: `hardware/cameras/` NEVER imports upper framework layers.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rebot_agent.calibration.camera import StereoCameraManager
from rebot_agent.calibration.models import CameraStreamConfig, StereoCameraSourceType
from rebot_agent.core.config import AppConfig, PeripheralConfig
from rebot_agent.hardware.cameras import (
    CameraIntrinsicsModel,
    DepthCameraAdapter,
    DepthCameraConfig,
    DepthCameraDeviceInfo,
    DepthCameraManager,
    DepthCameraRegistry,
    MockDepthCameraAdapter,
    OrbbecDepthCameraAdapter,
    RealSenseDepthCameraAdapter,
    RgbdFramePacket,
    Ros2DepthCameraAdapter,
    colorize_depth_m,
)
from rebot_agent.hardware.cameras import realsense as rs_mod
from rebot_agent.hardware.mock_robot import MockRobotAdapter
from rebot_agent.world.models import SensorHealth

ROOT = Path(__file__).resolve().parents[2]


def _make_fake_pyrealsense2(
    *,
    model_name: str = "Intel RealSense D405",
    serial: str = "218622271234",
    depth_scale: float = 0.0001,
    fail_first_profile: bool = False,
):
    """Build a self-contained fake `pyrealsense2` module exercising D405 scale, alignment, filters & intrinsics."""
    state = {"start_calls": 0, "align_calls": 0, "filter_calls": 0, "stopped": False}

    class _Stream:
        depth = "depth"
        color = "color"

    class _Format:
        z16 = "z16"
        bgr8 = "bgr8"

    class _CameraInfo:
        name = "name"
        serial_number = "serial"
        firmware_version = "fw"
        usb_type_descriptor = "usb"
        physical_port = "port"
        product_id = "pid"

    class _FakeFrame:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def get_data(self) -> np.ndarray:
            return self._arr

    class _FakeFrameset:
        def __init__(self, depth_u16: np.ndarray, color_bgr: np.ndarray) -> None:
            self._d = _FakeFrame(depth_u16)
            self._c = _FakeFrame(color_bgr)

        def get_depth_frame(self):
            return self._d

        def get_color_frame(self):
            return self._c

    class _FakeFilter:
        def process(self, frame):
            state["filter_calls"] += 1
            return frame

    class _FakeAlign:
        def __init__(self, target):
            self.target = target

        def process(self, frames):
            state["align_calls"] += 1
            return frames

    class _FakeConfig:
        def __init__(self) -> None:
            self.device = None
            self.streams: list[tuple] = []

        def enable_device(self, sn: str) -> None:
            self.device = sn

        def enable_stream(self, stream, w, h, fmt, fps) -> None:
            self.streams.append((stream, w, h, fmt, fps))

    class _FakeDevice:
        def supports(self, _key) -> bool:
            return True

        def get_info(self, key: str) -> str:
            return {
                "name": model_name,
                "serial": serial,
                "fw": "5.15.1.0",
                "usb": "3.2",
                "port": "/usb/1-2",
                "pid": "0B5B" if "D405" in model_name else "0B3A",
            }.get(key, "")

        def first_depth_sensor(self):
            return SimpleNamespace(get_depth_scale=lambda: depth_scale)

    class _FakeStreamProfile:
        def __init__(self, w: int, h: int) -> None:
            self._w, self._h = w, h

        def as_video_stream_profile(self):
            return self

        def get_intrinsics(self):
            return SimpleNamespace(
                width=self._w,
                height=self._h,
                fx=432.5,
                fy=431.8,
                ppx=self._w * 0.5,
                ppy=self._h * 0.5,
                coeffs=[0.01, -0.02, 0.0, 0.0, 0.0],
                model="inverse_brown_conrady",
            )

    class _FakePipelineProfile:
        def __init__(self, w: int, h: int) -> None:
            self._w, self._h = w, h

        def get_device(self):
            return _FakeDevice()

        def get_stream(self, _stream):
            return _FakeStreamProfile(self._w, self._h)

    class _FakePipeline:
        def __init__(self) -> None:
            self._w, self._h = 640, 480

        def start(self, cfg: _FakeConfig):
            state["start_calls"] += 1
            if fail_first_profile and state["start_calls"] == 1:
                raise RuntimeError("USB 2.0 bandwidth exceeded for requested profile")
            _, self._w, self._h, _, _ = cfg.streams[0]
            return _FakePipelineProfile(self._w, self._h)

        def wait_for_frames(self, timeout_ms: int = 1000):
            _ = timeout_ms
            # 250 mm expressed in device depth units (2500 units @ 0.0001 for D405!)
            units = int(round(0.25 / depth_scale))
            depth_u16 = np.full((self._h, self._w), units, dtype=np.uint16)
            color_bgr = np.full((self._h, self._w, 3), (40, 90, 210), dtype=np.uint8)
            return _FakeFrameset(depth_u16, color_bgr)

        def stop(self) -> None:
            state["stopped"] = True

    class _FakeContext:
        def query_devices(self):
            return [_FakeDevice()]

    fake_rs = SimpleNamespace(
        stream=_Stream,
        format=_Format,
        camera_info=_CameraInfo,
        config=_FakeConfig,
        pipeline=_FakePipeline,
        align=_FakeAlign,
        spatial_filter=_FakeFilter,
        temporal_filter=_FakeFilter,
        hole_filling_filter=_FakeFilter,
        context=_FakeContext,
    )
    return fake_rs, state


def test_hardware_cameras_static_import_invariant():
    """Hard Invariant #2: hardware/cameras/ must NEVER import safety/skills/planner/executor/api/agent/mcp/manipulation."""
    forbidden = (
        "rebot_agent.safety",
        "rebot_agent.skills",
        "rebot_agent.planner",
        "rebot_agent.executor",
        "rebot_agent.api",
        "rebot_agent.agent",
        "rebot_agent.mcp_server",
        "rebot_agent.manipulation",
    )
    cam_dir = ROOT / "src" / "rebot_agent" / "hardware" / "cameras"
    py_files = list(cam_dir.rglob("*.py"))
    assert len(py_files) >= 6
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.append(node.module)
            for mod in mods:
                assert not mod.startswith(forbidden), f"{path} illegally imports {mod}"


def test_registry_aliases_and_custom_third_party_driver():
    reg = DepthCameraRegistry()
    assert reg.resolve_driver_id("realsense_d405") == "realsense"
    assert reg.resolve_driver_id("realsense_d435i") == "realsense"
    assert reg.resolve_driver_id("orbbec_gemini") == "orbbec"
    assert reg.resolve_driver_id("mujoco_wrist_rgbd") == "mujoco_rgbd"
    assert reg.resolve_driver_id("ros2_rgbd") == "ros2_rgbd"

    class _CustomZedAdapter(DepthCameraAdapter):
        @property
        def driver_name(self) -> str:
            return "zed_mini"

        @property
        def is_simulation(self) -> bool:
            return False

        def connect(self) -> None:
            return

        def disconnect(self) -> None:
            return

        def is_online(self) -> bool:
            return True

        def read_rgbd(self, timeout_s: float = 0.10) -> RgbdFramePacket | None:
            return None

        def get_intrinsics(self) -> CameraIntrinsicsModel | None:
            return None

        def get_device_info(self) -> DepthCameraDeviceInfo:
            return DepthCameraDeviceInfo(driver="zed_mini", model="Stereolabs ZED Mini", serial_number="ZED-999")

        def read_sensor_health(self) -> SensorHealth:
            return SensorHealth(sensor_id=self.camera_id, status="online", fps=60.0)

    reg.register(
        "zed_mini",
        lambda cfg, _robot: _CustomZedAdapter(cfg),
        label="Stereolabs ZED Mini",
        aliases=("stereolabs_zed",),
        discoverer=lambda: [
            DepthCameraDeviceInfo(driver="zed_mini", model="Stereolabs ZED Mini", serial_number="ZED-999")
        ],
    )
    assert reg.resolve_driver_id("stereolabs_zed") == "zed_mini"
    adapter = reg.create(DepthCameraConfig(camera_id="wrist", driver="stereolabs_zed"))
    assert isinstance(adapter, _CustomZedAdapter)
    discovered = reg.discover_all(driver_filter="zed_mini")
    assert len(discovered) == 1 and discovered[0].serial_number == "ZED-999"


def test_realsense_d405_dynamic_depth_scale_alignment_filters_and_fallback(monkeypatch):
    fake_rs, state = _make_fake_pyrealsense2(
        model_name="Intel RealSense D405",
        serial="D405-SN-001",
        depth_scale=0.0001,
        fail_first_profile=True,
    )
    monkeypatch.setattr(rs_mod, "_import_pyrealsense2", lambda: fake_rs)

    discovered = rs_mod.discover_realsense_devices()
    assert len(discovered) == 1
    assert discovered[0].driver == "realsense_d405"
    assert discovered[0].serial_number == "D405-SN-001"
    assert discovered[0].min_depth_m == pytest.approx(0.06)
    assert discovered[0].max_depth_m == pytest.approx(0.55)

    cfg = DepthCameraConfig(
        camera_id="camera",
        driver="realsense_d405",
        width=848,
        height=480,
        fps=30,
        min_depth_m=0.06,
        max_depth_m=0.55,
        mount_mode="eye_in_hand",
    )
    adapter = RealSenseDepthCameraAdapter(cfg)
    try:
        adapter.connect()
        assert adapter.is_online()
        # First profile (848x480@30) failed -> negotiated cleanly to 640x480@30!
        assert state["start_calls"] == 2
        pkt = adapter.read_rgbd(timeout_s=1.0)
        assert pkt is not None
        assert pkt.rgb_bgr.shape == (480, 640, 3)
        assert pkt.depth_m.shape == (480, 640)
        # Dynamic D405 scale (0.0001 m/unit) converts 2500 -> exact 0.2500 m!
        assert float(np.median(pkt.depth_m)) == pytest.approx(0.25, abs=1e-4)
        assert pkt.depth_scale == pytest.approx(0.0001)
        assert pkt.device_serial == "D405-SN-001"
        assert pkt.intrinsics_k[0, 0] == pytest.approx(432.5)
        assert state["align_calls"] >= 1
        assert state["filter_calls"] >= 3  # spatial + temporal + hole_filling
        intr = adapter.get_intrinsics()
        assert intr is not None and intr.fx == pytest.approx(432.5)
        health = adapter.read_sensor_health()
        assert health.status == "online"
    finally:
        adapter.disconnect()
        assert state["stopped"] is True
        assert not adapter.is_online()


def test_orbbec_and_ros2_graceful_missing_sdk_errors():
    ob = OrbbecDepthCameraAdapter(DepthCameraConfig(camera_id="desk", driver="orbbec", mount_mode="eye_to_hand"))
    with pytest.raises(RuntimeError, match="pyorbbecsdk"):
        ob.connect()
    assert ob.read_sensor_health().status == "offline"

    ros2 = Ros2DepthCameraAdapter(DepthCameraConfig(camera_id="desk", driver="ros2_rgbd", mount_mode="eye_to_hand"))
    with pytest.raises(RuntimeError, match="ROS 2"):
        ros2.connect()
    assert ros2.read_sensor_health().status == "offline"


def test_mock_rgbd_stereo_camera_manager_delegation_and_multi_camera_manager():
    cfg = AppConfig()
    cfg.hardware.peripherals = [
        PeripheralConfig(
            peripheral_id="camera",
            kind="camera",
            label="腕部深度相机",
            installed=True,
            capabilities=["camera", "rgb_camera", "depth_camera", "wrist_camera"],
            sensor_id="rgbd_camera",
            driver="mock_rgbd",
            metadata={"mount": "wrist"},
        ),
        PeripheralConfig(
            peripheral_id="desk_rgbd_camera",
            kind="camera",
            label="全局固定深度相机",
            installed=True,
            capabilities=["camera", "rgb_camera", "depth_camera", "fixed_camera"],
            sensor_id="desk_rgbd_camera",
            driver="mock_rgbd",
            metadata={"mount": "fixed"},
        ),
    ]
    robot = MockRobotAdapter(cfg, motion_step_delay_sec=0.0)
    robot.connect()
    mgr = DepthCameraManager(cfg, robot)
    try:
        assert set(mgr.list_camera_ids()) == {"camera", "desk_rgbd_camera"}
        wrist = mgr.get_source("camera")
        fixed = mgr.get_source("desk_rgbd_camera")
        assert isinstance(wrist, MockDepthCameraAdapter) and wrist.mount_mode == "eye_in_hand"
        assert isinstance(fixed, MockDepthCameraAdapter) and fixed.mount_mode == "eye_to_hand"

        cam_mgr = StereoCameraManager(
            robot,
            CameraStreamConfig(source_type=StereoCameraSourceType.MOCK_RGBD, depth_camera_id="camera"),
            depth_cameras=mgr,
        )
        rgb, right, meta = cam_mgr.capture_frames()
        assert right is None and rgb.shape == (480, 640, 3) and meta["live"] is True and meta["has_depth"] is True

        depth_jpg, dmeta = cam_mgr.render_depth_preview_jpeg()
        assert len(depth_jpg) > 1000 and dmeta["live"] is True

        pkt = mgr.read_rgbd("desk_rgbd_camera")
        assert pkt is not None and pkt.depth_m.shape == (480, 640)
        colored = colorize_depth_m(pkt.depth_m)
        assert colored.shape == (480, 640, 3)
    finally:
        mgr.close_all()
        robot.disconnect()


def test_realsense_single_grab_thread_during_offline_reconnect_and_hardware_reset(monkeypatch):
    """Regression for RealSense USB wedge:
    1. When consecutive frame timeouts drop `_online=False`, concurrent `wait_latest_rgbd()` / `connect()`
       calls MUST NOT spawn duplicate `_grab_loop` threads while the single grab thread is alive.
    2. Cold-start `wait_for_frames` uses >= 1500ms timeout.
    3. Two consecutive zero-frame restart cycles trigger `device.hardware_reset()` once, recovering cleanly.
    """
    import time

    fake_rs, state = _make_fake_pyrealsense2(model_name="Intel RealSense D405", serial="D405-RST-01")
    state["wait_timeouts_seen"] = []
    state["hw_resets"] = 0
    state["wait_calls"] = 0

    orig_pipeline_cls = fake_rs.pipeline

    class _WedgedThenRecoverPipeline(orig_pipeline_cls):
        def start(self, cfg):
            prof = super().start(cfg)
            dev = prof.get_device()

            def _hw_reset():
                state["hw_resets"] += 1

            dev.hardware_reset = _hw_reset
            orig_get_dev = prof.get_device
            prof.get_device = lambda _d=dev, _orig=orig_get_dev: _d
            return prof

        def wait_for_frames(self, timeout_ms: int = 1000):
            state["wait_timeouts_seen"].append(timeout_ms)
            state["wait_calls"] += 1
            if state["hw_resets"] < 1:
                raise RuntimeError(f"Frame didn't arrive within {timeout_ms}")
            return super().wait_for_frames(timeout_ms=timeout_ms)

    fake_rs.pipeline = _WedgedThenRecoverPipeline
    monkeypatch.setattr(rs_mod, "_import_pyrealsense2", lambda: fake_rs)

    cfg = DepthCameraConfig(camera_id="camera", driver="realsense_d405", width=640, height=480, fps=30)
    adapter = RealSenseDepthCameraAdapter(cfg)
    adapter._reconnect_cooldown_sec = 0.05
    adapter._hw_reset_wait_sec = 0.05
    try:
        adapter.connect()
        initial_thread = adapter._grab_thread
        assert initial_thread is not None and initial_thread.is_alive()

        # Hammer connect() and wait_latest_rgbd() repeatedly while camera is wedged/reconnecting
        deadline = time.monotonic() + 5.0
        recovered_pkt = None
        while time.monotonic() < deadline:
            adapter.connect()  # Must be a strict no-op while initial_thread is alive!
            assert adapter._grab_thread is initial_thread
            pkt = adapter.wait_latest_rgbd(timeout_s=0.05)
            if pkt is not None:
                recovered_pkt = pkt
                break
            time.sleep(0.02)

        assert recovered_pkt is not None, "Expected camera to recover cleanly after hardware_reset()"
        assert state["hw_resets"] == 1
        assert state["wait_timeouts_seen"][0] >= 1500
        assert adapter._grab_thread is initial_thread
        assert adapter.is_online()
    finally:
        adapter.disconnect()
        assert not adapter.is_online()


def test_list_usb_video_devices_tolerates_enodev_during_hot_unplug(monkeypatch):
    """Regression for OSError(19, 'No such device') when a USB/RealSense camera vanishes mid-enumeration."""
    import errno

    from rebot_agent.hardware.cameras import sources

    orig_read_text = Path.read_text
    orig_exists = Path.exists
    orig_glob = Path.glob

    fake_dev_nodes = [Path("/dev/video2"), Path("/dev/video8")]

    def _fake_glob(self: Path, pattern: str):
        if self == Path("/dev") and pattern == "video*":
            return iter(fake_dev_nodes)
        return orig_glob(self, pattern)

    def _fake_exists(self: Path) -> bool:
        if self in (
            Path("/dev"),
            Path("/sys/class/video4linux/video2/name"),
            Path("/sys/class/video4linux/video2/index"),
            Path("/sys/class/video4linux/video8/name"),
            Path("/sys/class/video4linux/video8/index"),
        ):
            return True
        return orig_exists(self)

    def _fake_read_text(self: Path, *args, **kwargs) -> str:
        if self == Path("/sys/class/video4linux/video2/name"):
            raise OSError(errno.ENODEV, "No such device")
        if self == Path("/sys/class/video4linux/video2/index"):
            raise OSError(errno.ENODEV, "No such device")
        if self == Path("/sys/class/video4linux/video8/name"):
            return "1080P USB Camera\n"
        if self == Path("/sys/class/video4linux/video8/index"):
            return "0\n"
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "glob", _fake_glob)
    monkeypatch.setattr(Path, "exists", _fake_exists)
    monkeypatch.setattr(Path, "read_text", _fake_read_text)

    devs = sources.list_usb_video_devices()
    assert len(devs) == 1
    assert devs[0]["index"] == 8
    assert devs[0]["name"] == "1080P USB Camera"
    assert sources.is_v4l2_metadata_node(2) is False

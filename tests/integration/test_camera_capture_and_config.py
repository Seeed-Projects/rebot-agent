"""Tests for `camera_capture` MCP Tool (with native ImageContent) & Web USB camera device config API."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import httpx2
import pytest
from fastapi.testclient import TestClient
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from rebot_agent.agent.adapters.pydantic_ai_adapter import PydanticAIAdapter
from rebot_agent.api.app import create_app
from rebot_agent.context.builder import ContextBuilder
from rebot_agent.context.state_source import LocalRobotStateSource
from rebot_agent.core.config import HarnessProfileConfig, load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.intent.conversation import ConversationManager
from rebot_agent.mcp_server.server import RobotMcpServer
from rebot_agent.robot_runtime.lease import CallerContext, LeaseScope
from rebot_agent.robot_runtime.runtime import RobotRuntime

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_robot_runtime(tmp_path: Path) -> RobotRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "cam_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    return RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)


def _make_agent_runtime(tmp_path: Path) -> AgentRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "cam_agent.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    return AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)


@pytest.mark.asyncio
async def test_camera_capture_tool_mcp_image_content_gating_and_pydantic_ai(tmp_path: Path) -> None:
    """Verify `camera_capture`:
    1. Works under READ_ONLY lease, saves JPEG inside isolated tmp_path/data/captures, returns media attachment;
    2. Over live Streamable HTTP MCP, emits BOTH TextContent JSON and native MCP ImageContent (image/jpeg);
    3. PydanticAIAdapter handles `[TextContent, BinaryContent]` from MCP cleanly without JSON errors;
    4. Disabling `camera` peripheral blocks `camera_capture` with HARDWARE_UNAVAILABLE.
    """
    rrt = _make_robot_runtime(tmp_path)
    await rrt.start()
    mcp_srv = RobotMcpServer(rrt, host="127.0.0.1", port=0)
    await mcp_srv.start_background_http()

    try:
        # 1. Direct READ_ONLY call works & saves isolated snapshot
        ro_caller = CallerContext(
            caller_id="cam_ro_reader",
            caller_type="external_mcp",
            scope=LeaseScope.READ_ONLY,
            trusted_internal=False,
        )
        res = await rrt.call_tool(
            "camera_capture",
            {"view": "primary", "max_width": 320, "save_snapshot": True, "include_base64": True},
            caller=ro_caller,
        )
        assert res.ok is True
        assert res.data["width"] == 320
        assert res.data["height"] > 0
        assert res.data["bytes_size"] > 500
        assert res.data["mime_type"] == "image/jpeg"
        assert res.data["saved_path"]
        saved_file = Path(res.data["saved_path"])
        assert saved_file.exists()
        assert str(tmp_path) in str(saved_file)
        assert res.data["data_url"].startswith("data:image/jpeg;base64,")
        assert len(res.media) == 1
        assert res.media[0].mime_type == "image/jpeg"
        # Default model_dump excludes raw `media` so JSON text stays clean
        assert "media" not in res.model_dump()

        # 2. Live Streamable HTTP MCP emits BOTH TextContent and native ImageContent!
        tok, _ = mcp_srv.tokens.issue_external_token(label="cam_mcp", scope=LeaseScope.READ_ONLY)
        async with httpx2.AsyncClient(headers={"Authorization": f"Bearer {tok}"}, timeout=10.0) as hclient:
            async with streamable_http_client(mcp_srv.mcp_url, http_client=hclient) as streams:
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    listed_tools = {t.name: t for t in (await session.list_tools()).tools}
                    assert "camera_capture" in listed_tools
                    cam_ann = listed_tools["camera_capture"].annotations
                    assert cam_ann is not None
                    assert cam_ann.read_only_hint is True
                    assert cam_ann.destructive_hint is False
                    assert cam_ann.idempotent_hint is True
                    assert cam_ann.open_world_hint is False

                    mcp_res = await session.call_tool("camera_capture", {"view": "stereo", "max_width": 480})
                    assert mcp_res.is_error is False
                    types = [getattr(b, "type", None) for b in mcp_res.content]
                    assert "text" in types
                    assert "image" in types

                    text_block = next(b for b in mcp_res.content if getattr(b, "type", None) == "text")
                    img_block = next(b for b in mcp_res.content if getattr(b, "type", None) == "image")
                    parsed = json.loads(text_block.text)  # type: ignore[union-attr]
                    assert parsed["ok"] is True
                    assert parsed["data"]["width"] == 480
                    assert "image_base64" not in parsed["data"]  # Text stays compact by default
                    assert img_block.mime_type == "image/jpeg"  # type: ignore[union-attr]
                    raw_jpeg = base64.b64decode(img_block.data)  # type: ignore[union-attr]
                    assert raw_jpeg.startswith(b"\xff\xd8")

        # 3. PydanticAIAdapter streams `camera_capture` over live HTTP MCP cleanly (BinaryContent safe!)
        lease = rrt.leases.acquire("pydantic_ai", holder_type="harness", scope=LeaseScope.FULL_MOTION)
        pai_tok, _ = mcp_srv.tokens.issue_ephemeral_token(
            caller_id="pydantic_ai",
            caller_type="harness",
            scope=LeaseScope.FULL_MOTION,
            lease_epoch=lease.epoch,
        )
        builder = ContextBuilder(LocalRobotStateSource(rrt), ConversationManager())
        ctx = await builder.build(session_id="cam_ai", user_text="获取摄像头画面", channel="cli")
        adapter = PydanticAIAdapter(secrets=rrt.secrets)
        events = [
            ev
            async for ev in adapter.stream_turn(
                session_id="cam_ai",
                context=ctx,
                profile=HarnessProfileConfig(),
                mcp_url=mcp_srv.mcp_url,
                mcp_token=pai_tok,
                wait_for_completion=True,
            )
        ]
        # Every emitted AgentStreamEvent MUST be cleanly JSON-serializable (no raw BinaryContent crash!)
        for ev in events:
            json.dumps(ev.model_dump(), ensure_ascii=False)
        assert any(e.event_type == "tool_call" and e.tool_name == "camera_capture" for e in events)
        done = [e for e in events if e.event_type == "turn_complete"][-1]
        assert "摄像头画面" in done.text

        # 4. Uninstalling camera peripheral hides & hard-blocks `camera_capture`
        rrt.hardware_profile.set_peripheral_installed("camera", False)
        visible = {s.name for s in rrt.tool_registry.list_specs(visibility_policy="hide_not_installed")}
        assert "camera_capture" not in visible
        blocked = await rrt.call_tool("camera_capture", {})
        assert blocked.ok is False
        assert blocked.error_code == "HARDWARE_UNAVAILABLE"
    finally:
        await mcp_srv.stop_background_http()
        await rrt.stop()


def test_hardware_camera_usb_device_config_persistence_and_capture_rest_api(tmp_path: Path) -> None:
    """Verify GET/PUT /api/v1/hardware/camera, persistence across restart, snapshot API & path safety."""
    rt1 = _make_agent_runtime(tmp_path)
    app1 = create_app(runtime=rt1, root_dir=REPO_ROOT, start_mcp_http=False)

    with TestClient(app1) as client:
        # 1. Read initial camera config + USB device list
        r0 = client.get("/api/v1/hardware/camera")
        assert r0.status_code == 200
        body0 = r0.json()
        assert "camera_config" in body0
        assert isinstance(body0["usb_devices"], list)
        assert body0["camera_installed"] is True

        # 2. Capture snapshot via REST API in simulation mode -> JPEG served cleanly at preview_url
        r_cap = client.post("/api/v1/hardware/camera/capture", json={"view": "primary", "max_width": 400})
        assert r_cap.status_code == 200
        cap_json = r_cap.json()
        assert cap_json["ok"] is True
        preview_url = cap_json["data"]["preview_url"]
        assert preview_url.startswith("/api/v1/hardware/camera/captures/cam_")

        r_img = client.get(preview_url)
        assert r_img.status_code == 200
        assert r_img.headers["content-type"] == "image/jpeg"
        assert r_img.content.startswith(b"\xff\xd8")

        # Path traversal & non-jpg filename MUST be rejected
        assert client.get("/api/v1/hardware/camera/captures/not_found.jpg").status_code == 404
        assert client.get("/api/v1/hardware/camera/captures/secret.txt").status_code == 400

        # 3. Update USB camera device index to /dev/video4 (usb_mono, 1280x720@30fps) -> persisted to disk!
        r_put = client.put(
            "/api/v1/hardware/camera",
            json={
                "source_type": "usb_mono",
                "left_device": 4,
                "right_device": 5,
                "width": 1280,
                "height": 720,
                "fps": 30,
            },
        )
        assert r_put.status_code == 200
        put_body = r_put.json()
        put_cfg = put_body["camera_config"]
        assert put_cfg["camera_mode"] == "monocular"
        assert put_cfg["source_type"] == "usb_mono"
        assert put_cfg["left_device"] == 4
        assert put_cfg["right_device"] == 5
        assert put_cfg["width"] == 1280
        assert put_cfg["height"] == 720
        assert put_cfg["fps"] == 30
        assert put_body["camera_stats"]["configured_fps"] == 30
        assert put_body["camera_stats"]["configured_width"] == 1280
        assert put_body["camera_stats"]["configured_height"] == 720

    # 4. Restart runtime -> USB device index 4, usb_mono & 30fps persist cleanly!
    rt2 = _make_agent_runtime(tmp_path)
    app2 = create_app(runtime=rt2, root_dir=REPO_ROOT, start_mcp_http=False)
    with TestClient(app2) as client2:
        r_after = client2.get("/api/v1/hardware/camera")
        assert r_after.status_code == 200
        cfg2 = r_after.json()["camera_config"]
        assert cfg2["source_type"] == "usb_mono"
        assert cfg2["camera_mode"] == "monocular"
        assert cfg2["left_device"] == 4
        assert cfg2["width"] == 1280
        assert cfg2["height"] == 720
        assert cfg2["fps"] == 30


def test_hardware_arm_speed_slider_api_clamp_and_persistence(tmp_path: Path) -> None:
    """Verify PUT /api/v1/hardware/arm/speed updates speed, clamps to hard ceiling & persists."""
    rt1 = _make_agent_runtime(tmp_path)
    app1 = create_app(runtime=rt1, root_dir=REPO_ROOT, start_mcp_http=False)
    with TestClient(app1) as client1:
        r0 = client1.get("/api/v1/hardware/arm/motors")
        assert r0.status_code == 200
        scfg0 = r0.json()["speed_config"]
        assert scfg0["min_joint_velocity_rad_s"] == pytest.approx(0.10)
        assert scfg0["default_joint_velocity_rad_s"] <= scfg0["max_safe_joint_velocity_rad_s"]

        # Adjust speed to 0.70 rad/s
        r1 = client1.put("/api/v1/hardware/arm/speed", json={"default_joint_velocity_rad_s": 0.70})
        assert r1.status_code == 200
        body1 = r1.json()
        assert body1["ok"] is True
        assert body1["speed_config"]["default_joint_velocity_rad_s"] == pytest.approx(0.70, abs=1e-3)
        assert body1["diagnostics"]["speed_config"]["default_joint_velocity_rad_s"] == pytest.approx(0.70, abs=1e-3)

        # Request above max_safe -> strictly clamped to max_safe_joint_velocity_rad_s
        r_hi = client1.put("/api/v1/hardware/arm/speed", json={"default_joint_velocity_rad_s": 2.90})
        assert r_hi.status_code == 200
        max_safe = r_hi.json()["speed_config"]["max_safe_joint_velocity_rad_s"]
        assert r_hi.json()["speed_config"]["default_joint_velocity_rad_s"] == pytest.approx(max_safe, abs=1e-3)

        # Set to 0.65 rad/s and verify persistence across restart
        r_set = client1.put("/api/v1/hardware/arm/speed", json={"default_joint_velocity_rad_s": 0.65})
        assert r_set.status_code == 200

    rt2 = _make_agent_runtime(tmp_path)
    app2 = create_app(runtime=rt2, root_dir=REPO_ROOT, start_mcp_http=False)
    with TestClient(app2) as client2:
        r_after = client2.get("/api/v1/hardware/arm/motors")
        assert r_after.status_code == 200
        assert r_after.json()["speed_config"]["default_joint_velocity_rad_s"] == pytest.approx(0.65, abs=1e-3)


def test_camera_live_stream_stats_measures_resolution_and_fps(tmp_path: Path) -> None:
    """Verify StereoCameraManager records actual resolution & measured FPS across consecutive captures."""
    rt = _make_agent_runtime(tmp_path)
    cam = rt.calibration.camera
    cam.update_config({"source_type": "mock_mono", "width": 640, "height": 480, "fps": 30})
    assert cam.get_live_stream_stats()["has_live_frame"] is False

    cam.capture_frames()
    time.sleep(0.04)
    cam.capture_frames()
    stats = cam.get_live_stream_stats()
    assert stats["has_live_frame"] is True
    assert stats["actual_width"] == 640
    assert stats["actual_height"] == 480
    assert stats["configured_fps"] == 30
    assert stats["reported_fps"] == 30.0
    assert stats["measured_fps"] > 0.0
    assert stats["stream_active"] is True


@pytest.mark.asyncio
async def test_b601_hardware_camera_stays_online_and_capturable_even_when_arm_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test:
    1. USB camera status on B601-DM is independent of CAN arm online state;
    2. `probe_peripherals(camera_manager=...)` uses `StereoCameraManager.discover_devices()`
       and does NOT falsely mark USB camera offline;
    3. `camera_capture` succeeds while CAN arm remains offline / SafetySupervisor stays FAULT_STOP.
    """
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "hw_cam_data")
    cfg.system.sqlite_path = str(tmp_path / "hw_cam_data" / "hw_cam.db")
    cfg.skills.installed_dir = str(tmp_path / "hw_cam_data" / "installed")

    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT)
    fake_usb_devs = [
        {"index": 4, "path": "/dev/video4", "name": "USB HD Camera", "is_capture": True, "label": "/dev/video4 (USB HD Camera)"}
    ]
    monkeypatch.setattr(rt.robot, "_has_local_usb_video_device", lambda **_kw: True)
    monkeypatch.setattr(rt.calibration.camera, "discover_devices", lambda: fake_usb_devs)
    monkeypatch.setattr(
        rt.calibration.camera,
        "capture_frame_jpeg",
        lambda **_kw: (
            b"\xff\xd8\xff\xe0fake-usb-jpeg-frame\xff\xd9",
            640,
            480,
            {"live": True, "source": "usb_mono", "camera_mode": "monocular", "device": 4, "view": "primary"},
        ),
    )

    # Arm is NOT connected (degraded / offline)
    assert rt.robot.is_online() is False

    # Probe peripherals MUST detect the USB camera as online!
    probe = rt.hardware_profile.probe_peripherals(camera_manager=rt.calibration.camera)
    assert probe["probe_results"]["camera"]["online"] is True
    assert probe["probe_results"]["camera"]["details"]["detected_video_devices"] == 1

    hw_snap = rt.hardware_profile.refresh_world_snapshot()
    assert hw_snap.peripherals["arm"].status == "offline"
    assert hw_snap.peripherals["camera"].status == "online"
    assert "camera" in hw_snap.available_capabilities

    # `camera_capture` tool succeeds even though CAN arm is offline!
    res = await rt.robot_runtime.call_tool("camera_capture", {"view": "primary", "save_snapshot": True})
    assert res.ok is True, res.message
    assert res.data["device"] == 4
    assert res.data["width"] == 640
    assert res.data["height"] == 480
    assert Path(res.data["saved_path"]).exists()


def test_v4l2_metadata_node_fast_reject_and_1080p_timeout_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test for V4L2 errors:
    1. Selecting a V4L2 metadata node (e.g. /dev/video1) fails fast with a clear Chinese hint;
    2. When 1920x1080 read() times out, stuck capture is released and cleanly falls back to 640x480.
    """
    import numpy as np

    import rebot_agent.calibration.camera as cam_mod
    from rebot_agent.calibration.models import CameraStreamConfig, StereoCameraSourceType
    from rebot_agent.hardware.mock_robot import MockRobotAdapter

    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    robot = MockRobotAdapter(cfg, motion_step_delay_sec=0.001)

    # Case 1: Metadata node rejected immediately without touching cv2.VideoCapture
    monkeypatch.setattr(cam_mod, "_is_v4l2_metadata_node", lambda dev: int(dev) == 1)
    mgr_meta = cam_mod.StereoCameraManager(
        robot,
        CameraStreamConfig(source_type=StereoCameraSourceType.USB_MONO, left_device=1),
    )
    jpeg, w, h, meta = mgr_meta.capture_frame_jpeg(allow_mock=False)
    assert jpeg == b""
    assert w == 0 and h == 0
    assert "元数据节点" in str(meta.get("error", ""))

    # Case 2: 1920x1080 read() fails -> releases capture -> falls back cleanly to 640x480
    opened_sizes: list[tuple[int, int]] = []

    class _FakeCap:
        def __init__(self, width: int, height: int) -> None:
            self.width = width
            self.height = height
            self.released = False

        def isOpened(self) -> bool:
            return not self.released

        def read(self):
            if self.width >= 1280:
                return False, None
            return True, np.full((480, 640, 3), 120, dtype=np.uint8)

        def release(self) -> None:
            self.released = True

    def _fake_open(device: int, width: int, height: int, fps: int, *, use_mjpg: bool = True):
        assert use_mjpg is True
        opened_sizes.append((width, height))
        return _FakeCap(width, height)

    monkeypatch.setattr(cam_mod, "_is_v4l2_metadata_node", lambda _dev: False)
    monkeypatch.setattr(cam_mod, "_open_usb_capture", _fake_open)

    mgr_fb = cam_mod.StereoCameraManager(
        robot,
        CameraStreamConfig(source_type=StereoCameraSourceType.USB_MONO, left_device=4, width=1920, height=1080),
    )
    jpeg2, w2, h2, meta2 = mgr_fb.capture_frame_jpeg(max_width=640, allow_mock=False)
    assert jpeg2.startswith(b"\xff\xd8")
    assert w2 == 640 and h2 == 480
    assert meta2["live"] is True
    assert meta2.get("resolution_fallback") == "640x480"
    assert opened_sizes == [(1920, 1080), (640, 480)]
    mgr_fb.close()


def test_usb_background_grabber_shares_frames_without_stealing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify StereoCameraManager's dedicated USB background grabber serves concurrent
    tracking (`wait_latest_frame`) and Web preview (`capture_frames`) consumers from memory
    with monotonic `seq` and zero frame stealing.
    """
    import numpy as np

    import rebot_agent.calibration.camera as cam_mod
    from rebot_agent.calibration.models import CameraStreamConfig, StereoCameraSourceType
    from rebot_agent.hardware.mock_robot import MockRobotAdapter

    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    robot = MockRobotAdapter(cfg, motion_step_delay_sec=0.001)

    class _PacedFakeCap:
        def __init__(self) -> None:
            self.released = False
            self.reads = 0

        def isOpened(self) -> bool:
            return not self.released

        def read(self):
            time.sleep(0.015)  # ~66 FPS simulated hardware stream
            self.reads += 1
            frame = np.full((480, 640, 3), self.reads % 250, dtype=np.uint8)
            return True, frame

        def get(self, _prop: int) -> float:
            return 30.0

        def release(self) -> None:
            self.released = True

    fake_cap = _PacedFakeCap()
    monkeypatch.setattr(cam_mod, "_is_v4l2_metadata_node", lambda _dev: False)
    monkeypatch.setattr(cam_mod, "_open_usb_capture", lambda *_a, **_kw: fake_cap)

    mgr = cam_mod.StereoCameraManager(
        robot,
        CameraStreamConfig(source_type=StereoCameraSourceType.USB_MONO, left_device=2, width=640, height=480, fps=30),
    )
    try:
        # Cold-start grabber
        f0, _, m0 = mgr.capture_frames()
        assert m0["live"] is True
        assert f0.shape == (480, 640, 3)
        seq0 = int(m0["seq"])
        assert seq0 >= 1

        # Concurrent preview reads from memory do NOT block or steal frames from wait_latest_frame
        seqs_tracking: list[int] = []
        last_seq = seq0
        for _ in range(4):
            _pf, _, pm = mgr.capture_frames()  # Simulates Web MJPEG preview reading concurrently
            assert pm["live"] is True
            pkt = mgr.wait_latest_frame(last_seq=last_seq, timeout=0.25)
            assert pkt is not None
            _tf, _, tm = pkt
            assert tm["live"] is True
            cur_seq = int(tm["seq"])
            assert cur_seq > last_seq
            seqs_tracking.append(cur_seq)
            last_seq = cur_seq

        assert len(seqs_tracking) == 4
        assert mgr.get_live_stream_stats()["measured_fps"] > 0.0
    finally:
        mgr.close()
        assert fake_cap.released is True


def test_usb_camera_source_releases_cap_on_idle_and_flushes_stale_v4l2_buffer(monkeypatch):
    """Regression for sub_f56bdfb7d1: USB grabber idle exit must release V4L2 cap so stale frames never leak."""
    import numpy as np

    import rebot_agent.hardware.cameras.sources as src_mod

    state = {"scene_val": 10, "opens": 0}
    caps: list[object] = []

    class _StaleBufferedFakeCap:
        def __init__(self, initial_val: int) -> None:
            self.released = False
            # Simulate V4L2 driver queuing frames while open
            self.buffered_val = initial_val
            self.stale_queue: list[int] = []
            self.grabs = 0

        def isOpened(self) -> bool:
            return not self.released

        def grab(self) -> bool:
            self.grabs += 1
            if self.stale_queue:
                self.stale_queue.pop(0)
                return True  # Instantaneous (< 1 ms) pop from stale kernel ring buffer
            time.sleep(0.016)  # Fresh hardware vsync
            return True

        def read(self):
            if self.stale_queue:
                val = self.stale_queue.pop(0)
                return True, np.full((240, 320, 3), val, dtype=np.uint8)
            return True, np.full((240, 320, 3), state["scene_val"], dtype=np.uint8)

        def get(self, _prop: int) -> float:
            return 30.0

        def release(self) -> None:
            self.released = True

    def _fake_open(*_a, **_kw):
        state["opens"] += 1
        cap = _StaleBufferedFakeCap(state["scene_val"])
        caps.append(cap)
        return cap

    orig_exists = Path.exists
    monkeypatch.setattr(src_mod, "open_usb_capture", _fake_open)
    monkeypatch.setattr(src_mod, "is_v4l2_metadata_node", lambda _d: False)
    monkeypatch.setattr(src_mod, "is_depth_camera_v4l2_node", lambda _d: (False, "USB Camera"))
    monkeypatch.setattr(Path, "exists", lambda self: str(self) == "/dev/video2" or orig_exists(self))

    desc = src_mod.CameraDescriptor(
        camera_id="desk_rgbd_camera",
        mount_mode="eye_to_hand",
        modality="rgb",
        driver="usb_mono",
        device_index=2,
        width=320,
        height=240,
        fps=30,
    )
    cam = src_mod.UsbCameraSource(desc)
    cam._idle_timeout_sec = 0.08
    try:
        # 1. Initial capture before robot moves -> scene_val=10
        pkt1 = cam.read_rgb()
        assert pkt1 is not None
        assert int(pkt1.rgb_bgr[0, 0, 0]) == 10
        assert state["opens"] == 1

        # 2. Robot executes 38s pick-and-place while camera is idle; scene changes to 200
        state["scene_val"] = 200
        time.sleep(0.18)

        # Idle exit MUST have released the old VideoCapture and cleared stale packet!
        assert caps[0].released is True
        assert cam._latest_packet is None

        # 3. Post-place verification capture MUST re-open cleanly and return fresh scene_val=200!
        pkt2 = cam.read_rgb()
        assert pkt2 is not None
        assert state["opens"] == 2
        assert int(pkt2.rgb_bgr[0, 0, 0]) == 200

        # 4. Also verify explicit stale-buffer draining if an already-open cap has queued stale frames
        cam._stop_evt.set()
        if cam._grab_thread is not None:
            cam._grab_thread.join(timeout=1.0)
        cam._grab_thread = None
        caps[-1].stale_queue = [10, 10]
        state["scene_val"] = 220
        pkt3 = cam.read_rgb()
        assert pkt3 is not None
        assert caps[-1].grabs >= 2
        assert int(pkt3.rgb_bgr[0, 0, 0]) == 220
    finally:
        cam.close()


def test_stereo_camera_manager_releases_usb_cap_on_idle_and_returns_fresh_frame(monkeypatch):
    """Mirror regression for StereoCameraManager legacy single-USB path."""
    import numpy as np

    import rebot_agent.calibration.camera as cam_mod
    from rebot_agent.calibration.models import CameraStreamConfig, StereoCameraSourceType
    from rebot_agent.hardware.mock_robot import MockRobotAdapter

    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    robot = MockRobotAdapter(cfg, motion_step_delay_sec=0.001)
    state = {"val": 15, "opens": 0}
    caps: list[object] = []

    class _FakeIdleCap:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return not self.released

        def read(self):
            return True, np.full((240, 320, 3), state["val"], dtype=np.uint8)

        def get(self, _prop: int) -> float:
            return 30.0

        def release(self) -> None:
            self.released = True

    def _fake_open(*_a, **_kw):
        state["opens"] += 1
        c = _FakeIdleCap()
        caps.append(c)
        return c

    monkeypatch.setattr(cam_mod, "_is_v4l2_metadata_node", lambda _dev: False)
    monkeypatch.setattr(cam_mod, "_open_usb_capture", _fake_open)

    mgr = cam_mod.StereoCameraManager(
        robot,
        CameraStreamConfig(source_type=StereoCameraSourceType.USB_MONO, left_device=2, width=320, height=240, fps=30),
    )
    mgr._usb_idle_timeout_sec = 0.08
    try:
        f1, _, m1 = mgr.capture_frames()
        assert m1["live"] is True
        assert int(f1[0, 0, 0]) == 15
        assert state["opens"] == 1

        state["val"] = 210
        time.sleep(0.18)
        assert caps[0].released is True
        assert mgr._latest_usb_packet is None

        f2, _, m2 = mgr.capture_frames()
        assert m2["live"] is True
        assert state["opens"] == 2
        assert int(f2[0, 0, 0]) == 210
    finally:
        mgr.close()




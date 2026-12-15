"""End-to-end integration tests for multi-turn face/object visual tracking, live voice adjustments,
reusable vision_detect / arm_control optical primitives, hardware gating, B601-DM streaming safety,
and visual-tracking SKILL.md progressive loading.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.vision.models import DetectionItem, DetectionResponse
from rebot_agent.world.models import UtteranceDoaRecord

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_textured_scene_frame(center: tuple[int, int] = (200, 120)) -> np.ndarray:
    rng = np.random.default_rng(123)
    gray = rng.integers(150, 190, (240, 320, 1), dtype=np.uint8)
    frame = np.repeat(gray, 3, axis=2)
    cx, cy = center
    x1, y1 = max(0, cx - 32), max(0, cy - 32)
    x2, y2 = min(320, x1 + 64), min(240, y1 + 64)
    patch = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)
    patch[:, :] = (30, 90, 230)
    cv2.circle(patch, ((x2 - x1) // 2, (y2 - y1) // 2), 14, (20, 225, 240), -1)
    frame[y1:y2, x1:x2] = patch
    return frame


def _make_agent_runtime(tmp_path: Path) -> AgentRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "e2e_track.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    return AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)


@pytest.mark.asyncio
async def test_two_turn_face_tracking_and_voice_distance_framing_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full end-to-end conversational scenario:
    Turn 1: '请对着我拍，并实时跟随我的脸' -> DoA turn_to_speaker -> vision_detect('face') -> track_visual_target
    Turn 2: '离我也太远了，过来一些' -> lock-free tracking_control(adjust, forward_m=+0.05)
    Turn 3: '把我放画面左边一点，放大一点' -> lock-free tracking_control(adjust, delta_u=-0.10, scale_factor=1.20)
    Turn 4: '别跟了' -> tracking_control(stop) with settling confirmation & lock release.
    """
    rt = _make_agent_runtime(tmp_path)
    await rt.start()
    try:
        frame = _make_textured_scene_frame(center=(210, 115))
        meta = {"live": True, "source": "mock_mono", "hand_eye_mode": "eye_in_hand"}
        monkeypatch.setattr(rt.calibration.camera, "capture_frames", lambda: (frame.copy(), None, meta))

        # Inject fake face detection returning the exact off-center textured face box
        async def _fake_detect(
            img: np.ndarray, *, query: str = "", detector: str = "auto", conf_thresh=None, max_results: int = 10
        ) -> DetectionResponse:
            item = DetectionItem(
                index=0,
                label="face" if "face" in query or "脸" in query else (query or "cup"),
                label_zh="人脸" if "face" in query or "脸" in query else (query or "水杯"),
                class_id=0,
                confidence=0.94,
                bbox_norm=(178 / 320, 83 / 240, 242 / 320, 147 / 240),
                bbox_px=(178, 83, 242, 147),
                center_norm=(210 / 320, 115 / 240),
                size_norm=(64 / 320, 64 / 240),
                area_ratio=(64 * 64) / (320 * 240),
                detector="yunet_face",
            )
            return DetectionResponse(
                ok=True,
                query=query,
                detector_requested=detector,
                detector_used="yunet_face",
                backend_active="OpenCV YuNet (test)",
                image_width=320,
                image_height=240,
                inference_ms=6.5,
                detections=[item],
                best_match=item,
                message=f"检测到 1 个{item.label_zh}。",
            )

        monkeypatch.setattr(rt.object_detector, "detect_async", _fake_detect)

        # Simulate ReSpeaker DoA at +30° when user speaks Turn 1
        rt.world.record_utterance_doa(
            UtteranceDoaRecord(
                utterance_id="utt_turn_1",
                doa_deg=30,
                adjusted_doa_deg=30,
                speech_detected=True,
            )
        )

        # Turn 1: Human asks arm to turn to them and track their face
        t1 = await rt.handle_user_input(
            "请对着我拍，并实时跟随我的脸",
            session_id="face_demo",
            modality="voice",
        )
        assert t1["reply"]
        # Wait briefly for background tracking loop to dispatch first servo step and register live session
        async with asyncio.timeout(3.0):
            while not rt.tracking_session.is_active() or rt.tracking_session.snapshot()["frames_tracked"] < 1:
                await asyncio.sleep(0.02)

        snap1 = rt.tracking_session.snapshot()
        assert snap1["active"] is True
        assert snap1["state"] == "tracking"
        assert snap1["task_id"] is not None
        assert rt.robot.motion_dispatch_count > 0

        # Turn 2: Human says "离我也太远了，过来一些" while tracking is actively holding ARM_MOTION lock!
        t2 = await rt.handle_user_input(
            "离我也太远了，过来一些",
            session_id="face_demo",
            modality="voice",
        )
        assert "前进靠近 5.0cm" in t2["reply"] or "5.0cm" in t2["reply"] or "跟拍调节" in t2["reply"]
        # Ensure live tracking stays active (no deadlock, no crash!)
        assert rt.tracking_session.is_active() is True

        # Wait a few servo ticks so the optical jog executes in the running loop
        await asyncio.sleep(0.15)
        snap2 = rt.tracking_session.snapshot()
        assert snap2["active"] is True

        # Turn 3: Human adjusts framing position & target size via voice
        h_before = snap2["framing"]["h_ref_norm"]
        t3 = await rt.handle_user_input(
            "把我放画面左边一点，再放大一点",
            session_id="face_demo",
            modality="voice",
        )
        assert t3["reply"]
        await asyncio.sleep(0.08)
        snap3 = rt.tracking_session.snapshot()
        assert snap3["framing"]["u_ref_norm"] < 0.45
        assert snap3["framing"]["h_ref_norm"] > h_before

        # Direct retarget & pause/resume checks via tracking_control MCP tool
        retarget_res = await rt.robot_runtime.call_tool(
            "tracking_control",
            {"action": "retarget", "target_query": "水杯"},
        )
        assert retarget_res.ok is True
        await asyncio.sleep(0.06)
        assert rt.tracking_session.snapshot()["target_label"] == "水杯"

        pause_res = await rt.robot_runtime.call_tool("tracking_control", {"action": "pause"})
        assert pause_res.ok is True
        await asyncio.sleep(0.06)
        assert rt.tracking_session.snapshot()["state"] == "paused"

        resume_res = await rt.robot_runtime.call_tool("tracking_control", {"action": "resume"})
        assert resume_res.ok is True
        await asyncio.sleep(0.06)
        assert rt.tracking_session.snapshot()["state"] == "tracking"

        # Turn 4: Stop tracking cleanly with settling confirmation
        t4 = await rt.handle_user_input("别跟了", session_id="face_demo", modality="voice")
        assert t4["reply"]
        assert rt.tracking_session.is_active() is False
        assert rt.robot.read_arm_state().controller_stopped is True
        assert rt.executor.resource_locks_snapshot()["arm_motion"] is None
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_reusable_tools_skill_loading_and_hardware_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "tools_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    rt = RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt.start()
    try:
        # 1. SKILL.md progressive loading works for new visual-tracking skill
        skill_res = await rt.call_tool("skill_manage", {"action": "load", "skill_name": "visual-tracking"})
        assert skill_res.ok is True
        assert "tracking_control" in skill_res.data["instructions"]
        assert "vision_detect" in skill_res.data["instructions"]

        # 2. Standalone reusable arm_control optical primitives work without active tracking
        await rt.call_tool("arm_control", {"action": "look_forward", "wait": True})
        mv_res = await rt.call_tool(
            "arm_control",
            {"action": "move_camera_relative", "forward_m": 0.05, "wait": True},
        )
        assert mv_res.ok is True, mv_res
        assert mv_res.data["achieved_optical_delta_m"][2] > 0.03

        aim_res = await rt.call_tool(
            "arm_control",
            {"action": "aim_camera", "target_uv": [0.75, 0.35], "wait": True},
        )
        assert aim_res.ok is True, aim_res
        assert aim_res.data["achieved_yaw_deg"] > 5.0

        # 3. Standalone vision_detect works and saves annotated snapshot inside isolated tmp_path/data/captures
        frame = _make_textured_scene_frame()
        meta = {"live": True, "source": "mock_mono", "hand_eye_mode": "eye_in_hand"}
        monkeypatch.setattr(rt.calibration.camera, "capture_frames", lambda: (frame.copy(), None, meta))
        det_res = await rt.call_tool(
            "vision_detect",
            {"query": "", "detector": "auto", "save_annotated": True, "return_image": True},
        )
        assert det_res.ok is True, det_res
        assert det_res.data["saved_path"] is not None
        assert str(tmp_path) in det_res.data["saved_path"]
        assert len(det_res.media) == 1

        # 4. tracking_control(adjust) cleanly rejects when no session active and hints move_camera_relative
        no_sess = await rt.call_tool("tracking_control", {"action": "adjust", "forward_m": 0.05})
        assert no_sess.ok is False
        assert no_sess.error_code == "NO_ACTIVE_TRACKING"
        assert "move_camera_relative" in no_sess.message

        # 5. Disabling camera hides vision_detect, track_visual_target, tracking_control from MCP
        rt.hardware_profile.set_peripheral_installed("camera", False)
        exposed = {s.name for s in rt.tool_registry.list_specs(enabled_only=True, mcp_only=True, visibility_policy="hide_not_installed")}
        assert {"vision_detect", "track_visual_target", "tracking_control"}.isdisjoint(exposed)
        blocked = await rt.call_tool("vision_detect", {"query": "face"})
        assert blocked.ok is False
        assert blocked.error_code == "HARDWARE_UNAVAILABLE"
    finally:
        await rt.stop()


def test_b601_dm_stream_joint_target_respects_layer1_limits_and_soft_stop(tmp_path: Path) -> None:
    """Verify real B601-DM adapter's non-blocking stream_joint_target enforces Layer-1 & settles cleanly."""
    import threading

    class _FakeGroup:
        def __init__(self, sdk: Any, *, is_gripper: bool = False) -> None:
            self.enabled = False
            self._sdk = sdk
            self._is_gripper = is_gripper

        def mode_pos_vel(self, vlim: Any = None) -> bool:
            return True

        def mode_mit(self) -> bool:
            return True

        def enable(self) -> None:
            self.enabled = True

        def disable(self) -> None:
            self.enabled = False

        def send_pos_vel(self, pos: np.ndarray, vlim: Any = None) -> None:
            if self.enabled and not self._sdk.estopped:
                self._sdk.q[:6] = pos[:6].copy()
                self._sdk.qd[:6] = np.zeros(6)

        def send_mit(self, pos: np.ndarray, **kw: Any) -> None:
            if self.enabled and not self._sdk.estopped:
                if self._is_gripper:
                    self._sdk.q[6] = float(pos[0])
                else:
                    kp = kw.get("kp")
                    if kp is None or float(np.max(np.asarray(kp, dtype=np.float64))) > 10.0:
                        self._sdk.q[:6] = pos[:6].copy()
                        self._sdk.qd[:6] = np.zeros(6)

    class _FakeSdk:
        def __init__(self, initial_joints: list[float]) -> None:
            self.q = np.array([*initial_joints, 0.8], dtype=np.float64)
            self.qd = np.zeros(7, dtype=np.float64)
            self.tau = np.zeros(7, dtype=np.float64)
            self.has_gripper = True
            self.arm = _FakeGroup(self, is_gripper=False)
            self.gripper = _FakeGroup(self, is_gripper=True)
            self.estopped = False
            self._running = False
            self._thread: threading.Thread | None = None

        def connect(self) -> None:
            pass

        def get_state(self, request_feedback: bool = True):
            return self.q.copy(), self.qd.copy(), self.tau.copy()

        def start_control_loop(self, fn: Any, rate: float = 100.0) -> None:
            self._running = True

            def _worker() -> None:
                dt = 1.0 / max(20.0, rate)
                while self._running:
                    fn(self, dt)
                    time.sleep(dt)

            self._thread = threading.Thread(target=_worker, daemon=True)
            self._thread.start()

        def stop_control_loop(self) -> None:
            self._running = False
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=2.0)

        def disable_all(self) -> None:
            self.arm.disable()
            self.gripper.disable()

        def estop(self) -> None:
            self.estopped = True
            self.disable_all()

        def disconnect(self) -> None:
            self.stop_control_loop()
            self.disable_all()

    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "b601_stream")
    cfg.hardware.layer1_safety_record.verified = True
    cfg.hardware.transport["control_rate_hz"] = 100.0

    init_q = [0.0, -0.70, -1.00, 0.30, 0.0, 0.0]
    fake_sdk = _FakeSdk(initial_joints=init_q)
    adapter = ReBotB601Adapter(
        cfg,
        root_dir=REPO_ROOT,
        sdk_arm_factory=lambda _hw: fake_sdk,
        stream_hz=80.0,
    )
    adapter.connect()
    try:
        # Non-blocking streaming update executes in <50ms without waiting for full trajectory settle
        t0 = time.monotonic()
        target_q = [0.12, -0.72, -1.02, 0.32, 0.05, 0.0]
        res = adapter.stream_joint_target(target_q, speed_scale=0.5)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert res.ok is True
        assert elapsed_ms < 50.0
        # Unified MIT 200Hz software velocity limiter smoothly ramps toward 0.12 rad at <= 0.225 rad/s (~0.53s)
        time.sleep(0.05)
        st_early = adapter.read_arm_state()
        assert 0.0 < st_early.joint_positions_rad[0] < 0.05
        time.sleep(0.65)
        st = adapter.read_arm_state()
        assert st.joint_positions_rad[0] == pytest.approx(0.12, abs=0.02)

        # Out-of-limits DM J3 (> 0.0) is rejected
        with pytest.raises(ValueError):
            adapter.stream_joint_target([0.0, -0.70, 0.50, 0.30, 0.0, 0.0], speed_scale=0.5)

        # soft_stop freezes target and transitions controller_stopped to True for settling confirmation
        adapter.soft_stop()
        st_after = adapter.read_arm_state()
        assert st_after.controller_stopped is True
    finally:
        adapter.disconnect(park_first=False)


def test_sync_vision_models_copy_in_tmp_dir(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "sync_vision_models", REPO_ROOT / "scripts" / "sync_vision_models.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    src = tmp_path / "src_models"
    (src / "yolo").mkdir(parents=True)
    (src / "nanotrack").mkdir(parents=True)
    (src / "yolo" / "yolov8n_320.onnx").write_bytes(b"fake-yolo")
    (src / "nanotrack" / "head.rknn").write_bytes(b"fake-rknn")

    dst = tmp_path / "dst_models"
    copied = mod.copy_from_camera_holder(src, dst)
    assert len(copied) == 2
    assert (dst / "yolo" / "yolov8n_320.onnx").read_bytes() == b"fake-yolo"
    assert (dst / "nanotrack" / "head.rknn").read_bytes() == b"fake-rknn"

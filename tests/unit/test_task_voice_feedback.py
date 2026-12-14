"""Tests for proactive voice feedback during multi-step tasks and after task completion,
including camera + VLM desktop inspection and frontend toggle persistence.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from rebot_agent.api.app import create_app
from rebot_agent.core.config import ModelProviderConfig, VoiceConfig, load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.executor.engine import TaskState
from rebot_agent.planner.plan_schema import PlanStep, TaskPlan
from rebot_agent.voice.audio_io import FRAME_BYTES, HardwareAudioController
from rebot_agent.voice.base import SttResult
from rebot_agent.voice.pipeline import VoicePipeline

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_runtime(tmp_path: Path, *, motion_delay: float = 0.005) -> AgentRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "task_fb_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    return AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=motion_delay)


def test_task_announce_toggles_api_and_persistence(tmp_path: Path) -> None:
    app1 = create_app(runtime=_make_runtime(tmp_path), root_dir=REPO_ROOT)
    with TestClient(app1) as client:
        init_cfg = client.get("/api/v1/voice/config").json()["config"]
        assert init_cfg["task_step_announce_enabled"] is True
        assert init_cfg["task_result_announce_enabled"] is True

        upd = client.put(
            "/api/v1/voice/config",
            json={"task_step_announce_enabled": False, "task_result_announce_enabled": True},
        )
        assert upd.status_code == 200
        assert upd.json()["config"]["task_step_announce_enabled"] is False
        assert upd.json()["config"]["task_result_announce_enabled"] is True

    app2 = create_app(runtime=_make_runtime(tmp_path), root_dir=REPO_ROOT)
    with TestClient(app2) as client2:
        reloaded = client2.get("/api/v1/voice/config").json()["config"]
        assert reloaded["task_step_announce_enabled"] is False
        assert reloaded["task_result_announce_enabled"] is True


@pytest.mark.asyncio
async def test_detect_objects_uses_live_camera_and_vlm_when_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_requests: list[dict] = []

    def fake_vlm_endpoint(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured_requests.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "我通过摄像头看到桌面上有一个白色马克杯、一支黑色签字笔和一台笔记本电脑。"
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 25},
            },
        )

    orig_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: orig_async_client(transport=httpx.MockTransport(fake_vlm_endpoint), **kw),
    )

    rt = _make_runtime(tmp_path)
    await rt.start()
    try:
        # Simulate an active USB camera returning a real JPEG frame
        monkeypatch.setattr(
            rt.calibration.camera,
            "capture_single_frame_jpeg",
            lambda **kw: (b"\xff\xd8\xff\xe0fake-jpeg-bytes\xff\xd9", {"source": "usb_sbs", "live": True}),
        )
        vlm_cfg = ModelProviderConfig(
            provider_id="vision-cloud",
            name="Vision Cloud",
            vendor="openai",
            kind="openai_compat",
            base_url="https://api.example.com/v1",
            api_key_ref="",
            model_name="gpt-vision-test",
            capabilities=["vision_semantic", "chat"],
            is_local=False,
            enabled=True,
        )
        rt.models.upsert_provider(vlm_cfg)
        rt.models.promote_provider_in_routing("vision-cloud", ["vision_semantic"])

        res = await rt.handle_user_input(
            "查看桌面有什么东西",
            session_id="vlm_sess",
            modality="voice",
            wait_for_completion=True,
        )
        assert res["task"] is not None
        assert res["task"]["state"] == TaskState.SUCCEEDED.value
        assert len(captured_requests) == 1

        # Verify OpenAI multimodal image_url payload was sent
        user_content = captured_requests[0]["messages"][-1]["content"]
        assert isinstance(user_content, list)
        assert any(block.get("type") == "image_url" for block in user_content)

        # Verify final reply speaks the VLM description directly
        assert "白色马克杯" in res["reply"]
        assert "笔记本电脑" in res["reply"]
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_hardware_audio_announces_desk_scan_result_after_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = _make_runtime(tmp_path)
    await rt.start()

    reader = asyncio.StreamReader()
    proc = SimpleNamespace(stdout=reader, returncode=0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    voice_cfg = VoiceConfig(
        vad_provider="energy_vad",
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        hardware_playback_enabled=True,
        playback_volume_percent=80,
        task_step_announce_enabled=True,
        task_result_announce_enabled=True,
        doa_enabled=False,
    )
    pipeline = VoicePipeline(
        voice_cfg,
        rt.secrets,
        rt.event_bus,
        rt.metrics,
        data_dir=tmp_path / "data",
        root_dir=REPO_ROOT,
    )

    # Stub STT to return "查看桌面有什么东西"
    async def fake_transcribe(_audio_bytes: bytes, *, hint_text=None, strict=False) -> SttResult:
        return SttResult(text="查看桌面有什么东西", latency_ms=10.0, provider="fake_stt")

    monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)

    spoken_texts: list[str] = []
    result_spoken = asyncio.Event()

    async def fake_speak_text_stream(text: str, *, on_audio_chunk, preferred_format="pcm") -> bool:
        spoken_texts.append(text)
        if "扫描完成" in text:
            result_spoken.set()
        return True

    async def fake_stream_tts_audio(text: str, *, preferred_format="pcm", strict=False):
        spoken_texts.append(text)
        yield b"\x00\x00\x00\x00", "audio/pcm;rate=24000"

    monkeypatch.setattr(pipeline, "speak_text_stream", fake_speak_text_stream)
    monkeypatch.setattr(pipeline, "stream_tts_audio", fake_stream_tts_audio)

    # Avoid spawning real paplay during test
    from rebot_agent.voice import audio_io as aio_mod

    monkeypatch.setattr(aio_mod.StreamingAudioPlayer, "write", AsyncMock())
    monkeypatch.setattr(aio_mod.StreamingAudioPlayer, "finish", AsyncMock())

    hw = HardwareAudioController(rt.event_bus)
    hw._listening = True
    loop_task = asyncio.create_task(hw._listen_loop(rt, pipeline, "", "", "desk_scan_sess"))

    try:
        silence = bytes(FRAME_BYTES)
        voice = (1800).to_bytes(2, "little") * (FRAME_BYTES // 2)
        reader.feed_data(voice * 16 + silence * 15)

        await asyncio.wait_for(result_spoken.wait(), timeout=4.0)

        # First spoke initial ack, then spoke concrete detected items after task completed
        assert any("正在扫描桌面物体" in t for t in spoken_texts)
        assert any("蓝色积木" in t and "陶瓷水杯" in t for t in spoken_texts)

        # Single-step task must NOT have redundant task_step narration
        snap = hw.status_snapshot()
        kinds = [h.get("kind") for h in snap["turn_history"]]
        assert "task_step" not in kinds
        assert "task_result" in kinds

        # Result was also appended into conversation history for follow-up turns
        hist_texts = [t.text for t in rt.conversations.get_history("desk_scan_sess")]
        assert any("蓝色积木" in t for t in hist_texts)
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task
        await rt.stop()


@pytest.mark.asyncio
async def test_multi_step_task_announces_steps_and_respects_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = _make_runtime(tmp_path, motion_delay=0.02)
    await rt.start()

    reader = asyncio.StreamReader()
    proc = SimpleNamespace(stdout=reader, returncode=0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    voice_cfg = VoiceConfig(
        vad_provider="energy_vad",
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        hardware_playback_enabled=True,
        playback_volume_percent=80,
        task_step_announce_enabled=True,
        task_result_announce_enabled=True,
        doa_enabled=False,
    )
    pipeline = VoicePipeline(
        voice_cfg,
        rt.secrets,
        rt.event_bus,
        rt.metrics,
        data_dir=tmp_path / "data",
        root_dir=REPO_ROOT,
    )

    spoken: list[str] = []
    done_event = asyncio.Event()

    async def fake_speak_text_stream(text: str, *, on_audio_chunk, preferred_format="pcm") -> bool:
        spoken.append(text)
        if "已执行完成" in text:
            done_event.set()
        return True

    monkeypatch.setattr(pipeline, "speak_text_stream", fake_speak_text_stream)

    hw = HardwareAudioController(rt.event_bus)
    hw._listening = True
    loop_task = asyncio.create_task(hw._listen_loop(rt, pipeline, "", "", "multi_step_sess"))

    try:
        await asyncio.sleep(0.05)

        # 1. With task_step_announce_enabled=True -> announces step(s) + final result
        plan1 = TaskPlan(
            goal="双步测试任务",
            source="llm_planner",
            steps=[
                PlanStep(
                    step_id="s1",
                    title="移动到观察位",
                    skill_id="arm.control",
                    params={"action": "move_to_pose", "x": 0.35, "y": 0.05, "z": 0.25},
                ),
                PlanStep(
                    step_id="s2",
                    title="机械臂复位",
                    skill_id="arm.control",
                    params={"action": "home"},
                    depends_on=["s1"],
                ),
            ],
        )
        t1 = await rt.executor.submit_plan(plan1, auto_confirm=True)
        await rt.executor.wait_for_task(t1.task_id, timeout=5.0)
        await asyncio.wait_for(done_event.wait(), timeout=3.0)

        assert any("准备移动到观察位" in s or "准备机械臂复位" in s for s in spoken)
        assert any("双步测试任务" in s and "已执行完成" in s for s in spoken)

        # 2. Turn OFF task_step_announce_enabled -> ZERO step announcements, final result STILL spoken!
        spoken.clear()
        done_event.clear()
        pipeline.update_config({"task_step_announce_enabled": False, "task_result_announce_enabled": True})

        plan2 = TaskPlan(
            goal="静默步骤测试",
            source="llm_planner",
            steps=[
                PlanStep(
                    step_id="s1",
                    title="移动到测试位",
                    skill_id="arm.control",
                    params={"action": "move_to_pose", "x": 0.32, "y": -0.05, "z": 0.24},
                ),
                PlanStep(
                    step_id="s2",
                    title="机械臂复位",
                    skill_id="arm.control",
                    params={"action": "home"},
                    depends_on=["s1"],
                ),
            ],
        )
        t2 = await rt.executor.submit_plan(plan2, auto_confirm=True)
        await rt.executor.wait_for_task(t2.task_id, timeout=5.0)
        await asyncio.wait_for(done_event.wait(), timeout=3.0)

        assert not any("准备移动到测试位" in s or "准备机械臂复位" in s for s in spoken)
        assert any("静默步骤测试" in s and "已执行完成" in s for s in spoken)
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task
        await rt.stop()


@pytest.mark.asyncio
async def test_no_duplicate_task_result_tts_when_tool_already_completed_inline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Agent already awaits/reads a tool result (e.g. control_gripper wait=True) and speaks it,
    proactive task_result TTS MUST NOT repeat the same outcome a second time.
    """
    rt = _make_runtime(tmp_path, motion_delay=0.005)
    await rt.start()

    reader = asyncio.StreamReader()
    proc = SimpleNamespace(stdout=reader, returncode=0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    voice_cfg = VoiceConfig(
        vad_provider="energy_vad",
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        hardware_playback_enabled=True,
        playback_volume_percent=80,
        task_step_announce_enabled=False,
        task_result_announce_enabled=True,
        doa_enabled=False,
    )
    pipeline = VoicePipeline(
        voice_cfg,
        rt.secrets,
        rt.event_bus,
        rt.metrics,
        data_dir=tmp_path / "data",
        root_dir=REPO_ROOT,
    )

    # Simulate an Agent voice turn where LLM invokes `control_gripper(action="close", wait=True)`
    # and then returns a natural-language summary of the completed tool call.
    spoken_texts: list[str] = []
    dialogue_done = asyncio.Event()

    async def fake_process_voice_turn(_runtime, **kwargs):
        res = await rt.robot_runtime.call_tool("gripper_control", {"action": "close"}, wait=True)
        reply = "夹爪已闭合，实测开合度百分之二，当前没有夹持物体。"
        on_reply = kwargs.get("on_reply")
        if callable(on_reply):
            on_reply("合上夹爪", reply)
        on_audio_chunk = kwargs.get("on_audio_chunk")
        if callable(on_audio_chunk):
            await on_audio_chunk(b"\x00\x00\x00\x00", "audio/pcm;rate=24000")
        spoken_texts.append(reply)
        dialogue_done.set()
        return {
            "woken": True,
            "transcript": "合上夹爪",
            "reply": reply,
            "streamed_audio": True,
            "tts_chunks": [],
            "interaction": {
                "task_id": res.task_id,
                "tool_calls": [
                    {
                        "tool_name": "gripper_control",
                        "args": {"action": "close", "wait": True},
                        "result": res.model_dump(),
                    }
                ],
            },
        }

    async def fake_speak_text_stream(text: str, *, on_audio_chunk, preferred_format="pcm") -> bool:
        spoken_texts.append(text)
        return True

    monkeypatch.setattr(pipeline, "process_voice_turn", fake_process_voice_turn)
    monkeypatch.setattr(pipeline, "speak_text_stream", fake_speak_text_stream)

    from rebot_agent.voice import audio_io as aio_mod

    monkeypatch.setattr(aio_mod.StreamingAudioPlayer, "write", AsyncMock())
    monkeypatch.setattr(aio_mod.StreamingAudioPlayer, "finish", AsyncMock())

    hw = HardwareAudioController(rt.event_bus)
    hw._listening = True
    loop_task = asyncio.create_task(hw._listen_loop(rt, pipeline, "", "", "gripper_dedup_sess"))

    try:
        silence = bytes(FRAME_BYTES)
        voice = (1800).to_bytes(2, "little") * (FRAME_BYTES // 2)
        reader.feed_data(voice * 16 + silence * 15)

        await asyncio.wait_for(dialogue_done.wait(), timeout=4.0)
        # Allow any queued task_result events time to fire if they weren't properly suppressed
        await asyncio.sleep(0.35)

        assert spoken_texts == ["夹爪已闭合，实测开合度百分之二，当前没有夹持物体。"]
        kinds = [h.get("kind") for h in hw.status_snapshot()["turn_history"]]
        assert "task_result" not in kinds
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task
        await rt.stop()

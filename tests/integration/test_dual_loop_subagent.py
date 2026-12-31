"""Integration & unit tests for the Three-Layer Collaborative Dual-Loop Architecture:
- Layer 0: normalized stop-keyword classifier, concurrent voice STT stop bypass, strict openWakeWord gating
- Layer 1: foreground lightweight Pydantic AI agent with strict read-only MCP + `subagent_control`
- Layer 2: single-active `SubagentManager` (progress query, steering, auto-replace + settle, real interrupt)
- OpenAI Responses API model selection (`gpt-6.2-sol`, `gpt-5`, `o3`) & Subagent REST APIs
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel

from rebot_agent.agent.adapters.pydantic_ai_adapter import (
    PydanticAIAdapter,
    _build_openai_model,
    _should_use_openai_responses_model,
)
from rebot_agent.agent.base_adapter import AgentAdapter
from rebot_agent.agent.models import (
    AgentStreamEvent,
    HarnessHealth,
    SubagentState,
    match_tool_call_entry,
)
from rebot_agent.api.app import create_app
from rebot_agent.context.models import AgentContextBundle
from rebot_agent.core.config import HarnessProfileConfig, ModelProviderConfig, VoiceConfig, load_config
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.core.stop_keywords import classify_stop_intent
from rebot_agent.models.base import BaseModelProvider, ModelRequest, ModelResponse
from rebot_agent.models.health import ProviderHealthState
from rebot_agent.voice.audio_io import FRAME_BYTES, HardwareAudioController
from rebot_agent.voice.base import SttResult, WakeWordMatch, WakeWordProvider

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_runtime(tmp_path: Path, *, motion_delay: float = 0.005) -> AgentRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "dual_loop_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    return AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=motion_delay)


def test_stop_keywords_normalization_and_false_positive_guards() -> None:
    """Zero-LLM stop classifier catches punctuated stops while rejecting '停靠位'/'不要停'/'desktop'."""
    assert classify_stop_intent("停。") == "soft_stop"
    assert classify_stop_intent("停！") == "soft_stop"
    assert classify_stop_intent("停一下吧") == "soft_stop"
    assert classify_stop_intent("Stop.") == "soft_stop"
    assert classify_stop_intent("别动了！") == "soft_stop"
    assert classify_stop_intent("停止你现在正在执行的任务") == "soft_stop"

    assert classify_stop_intent("急停！") == "estop"
    assert classify_stop_intent("紧急停止") == "estop"
    assert classify_stop_intent("Emergency stop now") == "estop"

    # Non-stop false-positive guards
    assert classify_stop_intent("回到停靠位") is None
    assert classify_stop_intent("把手臂折叠到停靠位置") is None
    assert classify_stop_intent("不要停止跟拍") is None
    assert classify_stop_intent("别停，继续") is None
    assert classify_stop_intent("clean the desktop") is None
    assert classify_stop_intent("取消", pending_confirm=True) is None


def test_openai_responses_model_selection_for_reasoning_models() -> None:
    """Official OpenAI reasoning/GPT-5/6/o-series use OpenAIResponsesModel; third-party keep ChatModel."""
    assert _should_use_openai_responses_model("gpt-6.2-sol", base_url="https://api.openai.com/v1", vendor="openai")
    assert _should_use_openai_responses_model("gpt-5-codex", base_url="https://api.openai.com/v1", vendor="openai")
    assert _should_use_openai_responses_model("o3-mini", base_url="", vendor="openai")
    assert not _should_use_openai_responses_model("gpt-4o", base_url="https://api.openai.com/v1", vendor="openai")
    assert not _should_use_openai_responses_model(
        "gpt-6.2-sol", base_url="https://api.deepseek.com", vendor="deepseek"
    )
    assert not _should_use_openai_responses_model(
        "deepseek-flash", base_url="https://api.deepseek.com", vendor="deepseek"
    )

    m_resp = _build_openai_model(
        "gpt-6.2-sol", api_key="sk-test", base_url="https://api.openai.com/v1", vendor="openai"
    )
    m_chat = _build_openai_model(
        "deepseek-flash", api_key="sk-test", base_url="https://api.deepseek.com", vendor="deepseek"
    )
    assert isinstance(m_resp, OpenAIResponsesModel)
    assert isinstance(m_chat, OpenAIChatModel)


class _ControllableSlowWorkerAdapter(AgentAdapter):
    """Fake Layer-2 pluggable harness that pauses mid-task so we can test progress/steer/replace/cancel."""

    harness_id = "slow_worker"
    display_name = "Slow Worker Stub"
    description = "Test worker adapter simulating a multi-step long robot execution loop."

    def __init__(self) -> None:
        self.started_sessions: list[tuple[str, str]] = []
        self.interrupted_sessions: list[str] = []
        self.step_entered = asyncio.Event()
        self.resumed_after_steer = asyncio.Event()
        self._blockers: dict[str, asyncio.Event] = {}

    async def health_check(self, profile: HarnessProfileConfig) -> HarnessHealth:
        return HarnessHealth(
            harness_id=self.harness_id,
            display_name=self.display_name,
            available=True,
            ready=True,
            model="slow-stub",
        )

    async def stream_turn(
        self,
        *,
        session_id: str,
        context: AgentContextBundle,
        profile: HarnessProfileConfig,
        mcp_url: str,
        mcp_token: str,
        wait_for_completion: bool = False,
        auto_confirm: bool = False,
        max_steps: int | None = None,
        timeout_sec: float | None = None,
        allowed_tools: set[str] | frozenset[str] | None = None,
        extra_toolsets: list[Any] | None = None,
        capability_preference: str = "planning",
        model_override: str = "",
    ) -> AsyncIterator[AgentStreamEvent]:
        user_txt = str(context.user_instruction.get("text") or "")
        self.started_sessions.append((session_id, user_txt))
        blocker = asyncio.Event()
        self._blockers[session_id] = blocker

        is_steered = "实时纠偏提示" in user_txt
        yield AgentStreamEvent(
            event_type="tool_call",
            harness_id=self.harness_id,
            session_id=session_id,
            tool_name="camera_capture",
            tool_call_id="tc_cam_1" if not is_steered else "tc_cam_steer",
            tool_args={"view": "primary"},
        )
        yield AgentStreamEvent(
            event_type="tool_result",
            harness_id=self.harness_id,
            session_id=session_id,
            tool_name="camera_capture",
            tool_call_id="tc_cam_1" if not is_steered else "tc_cam_steer",
            tool_result={"ok": True, "status": "success", "message": "已拍摄桌面画面，定位到目标胶带"},
        )
        if is_steered:
            self.resumed_after_steer.set()
        self.step_entered.set()

        # Hold open until interrupted or explicitly released
        await blocker.wait()
        yield AgentStreamEvent(
            event_type="turn_complete",
            harness_id=self.harness_id,
            session_id=session_id,
            text="任务执行完成。",
            metadata={"is_real_llm": True},
        )

    async def interrupt(self, session_id: str) -> None:
        self.interrupted_sessions.append(session_id)
        ev = self._blockers.get(session_id)
        if ev is not None:
            ev.set()


@pytest.mark.asyncio
async def test_dual_loop_read_write_separation_progress_steer_replace_and_stop(tmp_path: Path) -> None:
    """Verify strict Layer-1 read-only boundary + Layer-2 dispatch/status/steer/replace/stop."""
    rt = _make_runtime(tmp_path)
    await rt.start()
    try:
        # 1. Layer-1 preview context MUST NOT expose physical write tools and enforces oral concise style
        preview = await rt.agent_gateway.preview_context(session_id="s_rw", channel="voice", user_text="夹起胶带")
        sys_voice = preview["sections"]["1_system_prompt"]
        assert "口语化" in sys_voice and "干练简洁" in sys_voice
        assert "语音通道硬约束" in sys_voice
        preview_web = await rt.agent_gateway.preview_context(session_id="s_rw", channel="web", user_text="当前状态")
        sys_web = preview_web["sections"]["1_system_prompt"]
        assert "口语化" in sys_web and "干练" in sys_web
        assert "可简明说明 task_id" not in sys_web
        tool_sec = preview["sections"]["2_tool_definitions"]["usage_guide"]
        assert "subagent_control" in tool_sec
        assert "robot_state" in tool_sec
        assert "`arm_control`" not in tool_sec
        assert "`gripper_control`" not in tool_sec
        assert "`camera_capture`" not in tool_sec

        # 2. Activate slow worker as Layer-2 Harness (Layer-1 stays lightweight PydanticAI!)
        worker = _ControllableSlowWorkerAdapter()
        rt.agent_gateway.registry.register(worker)
        rt.agent_gateway._config.harnesses["slow_worker"] = HarnessProfileConfig(enabled=True)
        await rt.agent_gateway.switch_harness("slow_worker", task_policy="cancel_active")

        # 3. Dispatch long task -> Layer 1 returns immediately without blocking!
        r1 = await rt.handle_user_input("帮我夹起桌上的胶带", session_id="voice_s1", modality="voice")
        assert r1["subagent_job_id"] is not None
        job1_id = r1["subagent_job_id"]
        await asyncio.wait_for(worker.step_entered.wait(), timeout=2.0)

        snap_active = rt.agent_gateway.subagents.status_snapshot()
        assert snap_active["has_active"] is True
        assert snap_active["active_job"]["job_id"] == job1_id
        assert snap_active["active_job"]["step_count"] >= 1

        # 4. Ask progress mid-execution -> Layer 1 answers immediately WITHOUT cancelling Layer 2!
        r_prog = await rt.handle_user_input("现在做到哪一步了？", session_id="voice_s1", modality="voice")
        assert "夹起" in r_prog["reply"] or "步" in r_prog["reply"]
        assert rt.agent_gateway.subagents.active_job() is not None
        assert rt.agent_gateway.subagents.active_job().job_id == job1_id  # type: ignore[union-attr]

        # 5. Mid-task steering hint -> injects hint and resumes Layer 2!
        r_steer = await rt.handle_user_input("往右偏一点", session_id="voice_s1", modality="voice")
        assert "提示" in r_steer["reply"] or "调整" in r_steer["reply"]
        await asyncio.wait_for(worker.resumed_after_steer.wait(), timeout=2.0)
        active_after_steer = rt.agent_gateway.subagents.active_job()
        assert active_after_steer is not None
        assert "往右偏一点" in active_after_steer.pending_hints

        # 6. New physical task -> auto-replaces old Subagent & settles arm (A1!)
        worker.step_entered.clear()
        r_new = await rt.handle_user_input("回到折叠位置", session_id="voice_s1", modality="voice")
        job2_id = r_new["subagent_job_id"]
        assert job2_id is not None and job2_id != job1_id
        old_job = rt.agent_gateway.subagents.get_job(job1_id)
        assert old_job is not None and old_job.state == SubagentState.CANCELLED

        # 7. Punctuated stop ("停。") -> zero-LLM local soft-stop cancels job2 immediately!
        r_stop = await rt.handle_user_input("停。", session_id="voice_s1", modality="voice")
        assert r_stop["control_mode"] == "local_stop"
        assert "已中止" in r_stop["reply"] or "已停止" in r_stop["reply"]
        assert rt.agent_gateway.subagents.active_job() is None
        job2_final = rt.agent_gateway.subagents.get_job(job2_id)
        assert job2_final is not None and job2_final.state == SubagentState.CANCELLED
    finally:
        await rt.stop()


class _HangingProvider(BaseModelProvider):
    """Test LLM provider that blocks forever until cancelled to verify PydanticAIAdapter.interrupt()."""

    def __init__(self, cfg: ModelProviderConfig, started: asyncio.Event) -> None:
        super().__init__(cfg)
        self._started = started

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self._started.set()
        await asyncio.sleep(60.0)
        return ModelResponse(provider_id=self.provider_id, model_name=self.config.model_name, content="never")

    async def stream_complete(self, request: ModelRequest) -> AsyncIterator[str]:
        self._started.set()
        await asyncio.sleep(60.0)
        yield "never"

    async def test_connection(self) -> tuple[bool, str, float]:
        return True, "ok", 0.0


@pytest.mark.asyncio
async def test_pydantic_ai_adapter_real_interrupt_cancels_in_flight_stream(tmp_path: Path) -> None:
    """Verify PydanticAIAdapter.interrupt(session_id) truly cancels a blocked LLM stream immediately."""
    rt = _make_runtime(tmp_path)
    await rt.start()
    try:
        started = asyncio.Event()
        hang_cfg = ModelProviderConfig(
            provider_id="hang-prov",
            name="Hanging Provider",
            kind="custom",
            model_name="hang-1",
            capabilities=["chat", "planning"],
            enabled=True,
            priority=1,
        )
        rt.models._providers["hang-prov"] = _HangingProvider(hang_cfg, started)
        rt.models._routing["chat"] = ["hang-prov"]
        rt.models._routing["planning"] = ["hang-prov"]

        adapter = rt.agent_gateway.registry.get("pydantic_ai")
        assert isinstance(adapter, PydanticAIAdapter)

        ctx = await rt.agent_gateway._context_builder.build(
            session_id="hang_sess", user_text="你好", channel="voice"
        )

        async def _consume() -> list[AgentStreamEvent]:
            out: list[AgentStreamEvent] = []
            async for ev in adapter.stream_turn(
                session_id="hang_sess",
                context=ctx,
                profile=HarnessProfileConfig(timeout_sec=30.0),
                mcp_url=rt.mcp_server.mcp_url,
                mcp_token=rt.agent_gateway.active_mcp_token,
            ):
                out.append(ev)
            return out

        t = asyncio.create_task(_consume())
        await asyncio.wait_for(started.wait(), timeout=2.0)

        # Interrupt MUST unblock and finish almost instantly (not wait 30s!)
        await adapter.interrupt("hang_sess")
        await asyncio.wait_for(t, timeout=1.5)
    finally:
        await rt.stop()


class _ScriptedWakeWordProvider(WakeWordProvider):
    """Deterministic streaming wake-word provider for testing strict openWakeWord gating."""

    def __init__(self) -> None:
        self.trigger_next = False

    @property
    def name(self) -> str:
        return "openwakeword"

    @property
    def supports_audio_stream(self) -> bool:
        return True

    def detect(self, transcript: str, wake_words: list[str]) -> tuple[bool, str]:
        return True, transcript

    def detect_audio_chunk(self, pcm16_bytes: bytes) -> WakeWordMatch:
        if self.trigger_next:
            self.trigger_next = False
            return WakeWordMatch(detected=True, model_name="hey_jarvis", score=0.92, threshold=0.5)
        return WakeWordMatch(detected=False, model_name="hey_jarvis", score=0.01, threshold=0.5)


@pytest.mark.asyncio
async def test_voice_concurrent_stt_stop_bypass_and_strict_openwakeword_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify:
    1) Concurrent STT lets '停。' cancel a stalled foreground turn without queuing behind it;
    2) With openWakeWord enabled & awake window expired, '停止' is ignored until wake word fires.
    """
    from rebot_agent.voice import audio_io as aio_mod

    monkeypatch.setattr(aio_mod.StreamingAudioPlayer, "write", AsyncMock())
    monkeypatch.setattr(aio_mod.StreamingAudioPlayer, "finish", AsyncMock())

    # --- Part A: Concurrent STT + Layer-0 stop bypass ---
    reader_a = asyncio.StreamReader()
    proc_a = SimpleNamespace(stdout=reader_a, returncode=0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc_a))

    first_started = asyncio.Event()
    first_cancelled = asyncio.Event()
    stop_processed = asyncio.Event()
    transcribe_seq = iter(["执行长查询", "停。"])

    async def fake_transcribe_a(_audio: bytes, *, hint_text=None, strict=False) -> SttResult:
        return SttResult(text=next(transcribe_seq), latency_ms=5.0, provider="fake_stt")

    async def fake_turn_a(_runtime: Any, **kwargs: Any) -> dict[str, Any]:
        stt_r: SttResult = kwargs["stt_result"]
        if stt_r.text == "执行长查询":
            first_started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                first_cancelled.set()
                raise
        if stt_r.text == "停。":
            stop_processed.set()
        return {
            "woken": True,
            "transcript": stt_r.text,
            "reply": "已停止",
            "tts_chunks": [],
            "interaction": {},
            "first_voice_response_ms": 20.0,
        }

    bus_a = EventBus()
    cfg_a = VoiceConfig(
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        wake_word_enabled=False,
        hardware_playback_enabled=False,
        doa_enabled=False,
    )
    pipe_a = SimpleNamespace(
        config=cfg_a,
        supports_live_stt=False,
        supports_streaming_turn=False,
        transcribe=fake_transcribe_a,
        process_voice_turn=fake_turn_a,
        interrupt_tts=lambda: False,
    )
    hw_a = HardwareAudioController(bus_a)
    hw_a._listening = True
    loop_a = asyncio.create_task(hw_a._listen_loop(SimpleNamespace(), pipe_a, "", "", "s_bypass"))  # type: ignore[arg-type]

    silence = bytes(FRAME_BYTES)
    voice = (1800).to_bytes(2, "little") * (FRAME_BYTES // 2)
    try:
        reader_a.feed_data(voice * 16 + silence * 14)
        await asyncio.wait_for(first_started.wait(), timeout=2.0)

        # While turn 1 is stuck sleeping, speak "停。" -> MUST cancel turn 1 & run immediately!
        reader_a.feed_data(voice * 16 + silence * 14)
        await asyncio.wait_for(first_cancelled.wait(), timeout=2.0)
        await asyncio.wait_for(stop_processed.wait(), timeout=2.0)
    finally:
        hw_a._listening = False
        loop_a.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_a

    # --- Part B: Strict openWakeWord gating (Req #3: must wake with Hey Jarvis before '停止') ---
    reader_b = asyncio.StreamReader()
    proc_b = SimpleNamespace(stdout=reader_b, returncode=0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc_b))

    wake_prov = _ScriptedWakeWordProvider()
    seen_turns: list[str] = []
    turn_after_wake = asyncio.Event()

    async def fake_transcribe_b(_audio: bytes, *, hint_text=None, strict=False) -> SttResult:
        return SttResult(text="停止", latency_ms=5.0, provider="fake_stt")

    async def fake_turn_b(_runtime: Any, **kwargs: Any) -> dict[str, Any]:
        txt = kwargs["stt_result"].text
        seen_turns.append(txt)
        turn_after_wake.set()
        return {
            "woken": True,
            "transcript": txt,
            "reply": "已停止",
            "tts_chunks": [],
            "interaction": {},
            "first_voice_response_ms": 15.0,
        }

    cfg_b = VoiceConfig(
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        wake_word_enabled=True,
        wake_word_provider="openwakeword",
        wake_word_reply_enabled=False,
        wake_word_session_timeout_sec=10.0,
        hardware_playback_enabled=False,
        doa_enabled=False,
    )
    pipe_b = SimpleNamespace(
        config=cfg_b,
        wake_provider=wake_prov,
        supports_live_stt=False,
        supports_streaming_turn=False,
        transcribe=fake_transcribe_b,
        process_voice_turn=fake_turn_b,
        interrupt_tts=lambda: False,
    )
    hw_b = HardwareAudioController(EventBus())
    hw_b._listening = True
    loop_b = asyncio.create_task(hw_b._listen_loop(SimpleNamespace(), pipe_b, "", "", "s_oww"))  # type: ignore[arg-type]

    try:
        # 1. Speak without wake word -> MUST NOT trigger STT or stop!
        reader_b.feed_data(voice * 16 + silence * 14)
        await asyncio.sleep(0.25)
        assert seen_turns == []
        assert hw_b.status_snapshot()["state"] == "awaiting_wake"

        # 2. Trigger wake word ("Hey Jarvis"), then speak "停止" -> MUST be processed!
        wake_prov.trigger_next = True
        reader_b.feed_data(silence * 4)
        await asyncio.sleep(0.1)
        reader_b.feed_data(voice * 16 + silence * 14)
        await asyncio.wait_for(turn_after_wake.wait(), timeout=2.0)
        assert seen_turns == ["停止"]
    finally:
        hw_b._listening = False
        loop_b.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_b


def test_subagent_rest_api_and_dual_loop_config_persistence(tmp_path: Path) -> None:
    """Verify /api/v1/agent/subagent*, /api/v1/system/overview subagent field, & config persistence."""
    rt1 = _make_runtime(tmp_path)
    app1 = create_app(runtime=rt1, root_dir=REPO_ROOT)

    with TestClient(app1) as client:
        r_ov = client.get("/api/v1/system/overview")
        assert r_ov.status_code == 200
        assert "subagent" in r_ov.json()
        assert r_ov.json()["agent"]["dual_loop_enabled"] is True

        r_sub = client.get("/api/v1/agent/subagent")
        assert r_sub.status_code == 200
        assert r_sub.json()["has_active"] is False

        r_steer = client.post("/api/v1/agent/subagent/steer", json={"hint": "往左偏一点"})
        assert r_steer.status_code == 200
        assert r_steer.json()["ok"] is False  # idle

        r_cancel = client.post("/api/v1/agent/subagent/cancel", json={"reason": "test_cancel"})
        assert r_cancel.status_code == 200
        assert r_cancel.json()["ok"] is True

        r_upd = client.put(
            "/api/v1/agent/config",
            json={
                "dual_loop_enabled": True,
                "foreground_model": "deepseek-flash",
                "foreground_max_steps": 30,
                "foreground_timeout_sec": 240.0,
                "subagent_default_max_steps": 180,
                "subagent_default_timeout_sec": 3000.0,
            },
        )
        assert r_upd.status_code == 200
        cfg = r_upd.json()["config"]
        assert cfg["foreground_model"] == "deepseek-flash"
        assert cfg["foreground_max_steps"] == 30
        assert cfg["foreground_timeout_sec"] == 240.0
        assert cfg["subagent_default_max_steps"] == 180
        assert cfg["subagent_default_timeout_sec"] == 3000.0

    # Restart -> persisted dual-loop config loads cleanly (including expanded complex-task limits)
    rt2 = _make_runtime(tmp_path)
    app2 = create_app(runtime=rt2, root_dir=REPO_ROOT)
    with TestClient(app2) as client2:
        cfg2 = client2.get("/api/v1/agent/config").json()["config"]
        assert cfg2["foreground_model"] == "deepseek-flash"
        assert cfg2["foreground_max_steps"] == 30
        assert cfg2["foreground_timeout_sec"] == 240.0
        assert cfg2["subagent_default_max_steps"] == 180
        assert cfg2["subagent_default_timeout_sec"] == 3000.0


@pytest.mark.asyncio
async def test_fast_failover_disables_hidden_sdk_retries_and_trips_quota_breaker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exhausted/429 primary must NOT retry 3x inside AsyncOpenAI and must trip a 10-min circuit breaker."""
    import json

    import httpx2

    # 1. Verify OpenAI client is built with max_retries=0
    m_resp = _build_openai_model(
        "gpt-6.2-sol", api_key="sk-test", base_url="https://api.openai.com/v1", vendor="openai"
    )
    assert m_resp._provider.client.max_retries == 0

    # 2. Verify ProviderHealthState immediately opens long breaker on quota/auth error & 2-strike on conn error
    h_quota = ProviderHealthState("openai-gpt", failure_threshold=3, cooldown_sec=30.0)
    h_quota.record_failure("status_code: 429, code: credit_balance_exhausted")
    assert h_quota.is_available() is False
    assert h_quota.to_dict()["cooldown_remaining_sec"] >= 590.0

    h_conn = ProviderHealthState("flaky-net", failure_threshold=3, cooldown_sec=30.0)
    h_conn.record_failure("Connection error.")
    assert h_conn.is_available() is True
    h_conn.record_failure("Connection error.")
    assert h_conn.is_available() is False
    assert h_conn.to_dict()["cooldown_remaining_sec"] > 0.0

    # 3. End-to-end: Turn 1 hits 429 primary ONCE (zero hidden retries) -> instant failover to deepseek;
    #    Turn 2 skips primary completely (0 requests to primary)!
    seen_hosts: list[str] = []

    def fake_handler(request: httpx2.Request) -> httpx2.Response:
        host = request.url.host
        seen_hosts.append(host)
        if host == "api.openai.com":
            return httpx2.Response(
                429,
                json={
                    "error": {
                        "message": "You have no credits remaining.",
                        "type": "insufficient_quota",
                        "code": "credit_balance_exhausted",
                    }
                },
            )
        chunk1 = json.dumps(
            {
                "id": "chatcmpl-fast",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "deepseek-flash",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "在呢，随时吩咐。"}, "finish_reason": None}],
            },
            ensure_ascii=False,
        )
        chunk2 = json.dumps(
            {
                "id": "chatcmpl-fast",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "deepseek-flash",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
            ensure_ascii=False,
        )
        sse = f"data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n"
        return httpx2.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    orig_async_client = httpx2.AsyncClient

    class _MockAsyncClient(orig_async_client):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.pop("transport", None)
            super().__init__(*args, transport=httpx2.MockTransport(fake_handler), **kwargs)

    monkeypatch.setattr(httpx2, "AsyncClient", _MockAsyncClient)

    rt = _make_runtime(tmp_path)
    await rt.start()
    try:
        oa_cfg = ModelProviderConfig(
            provider_id="openai-gpt",
            name="OpenAI",
            vendor="openai",
            kind="openai_compat",
            base_url="https://api.openai.com/v1",
            api_key_ref="",
            model_name="gpt-6.2-sol",
            capabilities=["intent_fast", "chat", "planning"],
            is_local=False,
            priority=1,
            timeout_sec=10.0,
            enabled=True,
        )
        ds_cfg = ModelProviderConfig(
            provider_id="deepseek-main",
            name="DeepSeek",
            vendor="deepseek",
            kind="openai_compat",
            base_url="https://api.deepseek.com",
            api_key_ref="",
            model_name="deepseek-flash",
            capabilities=["intent_fast", "chat", "planning"],
            is_local=False,
            priority=2,
            timeout_sec=10.0,
            enabled=True,
        )
        rt.models.load_state(
            [oa_cfg, ds_cfg],
            {
                "intent_fast": ["openai-gpt", "deepseek-main"],
                "chat": ["openai-gpt", "deepseek-main"],
                "planning": ["openai-gpt", "deepseek-main"],
            },
        )

        # Turn 1: primary hit EXACTLY ONCE (not 3x!), immediate failover to deepseek
        r1 = await rt.handle_user_input("你好", session_id="s_failover", modality="voice")
        assert "在呢" in r1["reply"]
        assert seen_hosts == ["api.openai.com", "api.deepseek.com"]
        assert rt.models._health["openai-gpt"].is_available() is False

        # Turn 2: primary skipped entirely (circuit open), direct to deepseek!
        seen_hosts.clear()
        r2 = await rt.handle_user_input("你好", session_id="s_failover", modality="voice")
        assert "在呢" in r2["reply"]
        assert seen_hosts == ["api.deepseek.com"]

        # Updating provider config resets its circuit breaker cleanly
        rt.models.upsert_provider(oa_cfg)
        assert rt.models._health["openai-gpt"].is_available() is True
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_subagent_does_not_inherit_foreground_pydantic_ai_deadline(tmp_path: Path) -> None:
    """Regression test: dispatching a Layer-2 Subagent from inside Layer-1 Foreground Agent's
    `pydantic_ai` run MUST NOT inherit Layer-1's short `run_deadline` ContextVar (e.g. 20s).
    """
    from datetime import UTC, datetime, timedelta

    from pydantic_ai._cancel import inherited_run_deadline, provide_run_deadline

    observed_deadlines: list[Any] = []

    class _DeadlineCheckAdapter(AgentAdapter):
        harness_id = "deadline_worker"
        display_name = "Deadline Check Worker"
        description = "Verifies clean ContextVar isolation for Layer-2 Subagent tasks."

        async def health_check(self, profile: HarnessProfileConfig) -> HarnessHealth:
            return HarnessHealth(harness_id=self.harness_id, available=True, ready=True)

        async def stream_turn(
            self,
            *,
            session_id: str,
            context: AgentContextBundle,
            profile: HarnessProfileConfig,
            mcp_url: str,
            mcp_token: str,
            **kwargs: Any,
        ) -> AsyncIterator[AgentStreamEvent]:
            observed_deadlines.append(inherited_run_deadline())
            await asyncio.sleep(0.25)
            yield AgentStreamEvent(
                event_type="turn_complete",
                harness_id=self.harness_id,
                session_id=session_id,
                text="已完成独立上下文执行",
            )

        async def interrupt(self, session_id: str) -> None:
            return None

    rt = _make_runtime(tmp_path)
    await rt.start()
    try:
        rt.agent_gateway.registry.register(_DeadlineCheckAdapter())
        rt.agent_gateway._config.active_harness = "deadline_worker"
        rt.agent_gateway._config.harnesses["deadline_worker"] = HarnessProfileConfig(
            enabled=True, timeout_sec=60.0
        )

        short_parent_deadline = datetime.now(UTC) + timedelta(seconds=0.10)
        with provide_run_deadline(short_parent_deadline):
            assert inherited_run_deadline() == short_parent_deadline
            res = await rt.agent_gateway.subagents.dispatch(
                goal="保持跟拍香蕉，后退 10 厘米",
                parent_session_id="s_ctx_iso",
                channel="web",
            )

        assert res["ok"] is True
        job = await rt.agent_gateway.subagents.wait_for_job(res["job_id"], timeout=3.0)
        assert job is not None
        assert job.state == SubagentState.SUCCEEDED
        assert observed_deadlines == [None]
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_tracking_control_adjust_subagent_timeout_does_not_soft_stop_active_tracking(
    tmp_path: Path,
) -> None:
    """Regression test: if a Subagent only ran lock-free `tracking_control(adjust)` and then
    timed out generating its summary text, SubagentManager MUST NOT call `soft_stop_all`
    (which would kill the healthy background `track_visual_target` session).
    Conversely, a timed-out Subagent that launched `arm_control` MUST still call `soft_stop_all`.
    """

    class _TimeoutAfterToolAdapter(AgentAdapter):
        harness_id = "timeout_after_tool"
        display_name = "Timeout After Tool"
        description = "Simulates LLM summary timeout after invoking a tool."

        def __init__(self) -> None:
            self.tool_to_call = "tracking_control"
            self.tool_args: dict[str, Any] = {"action": "adjust", "forward_m": -0.10}

        async def health_check(self, profile: HarnessProfileConfig) -> HarnessHealth:
            return HarnessHealth(harness_id=self.harness_id, available=True, ready=True)

        async def stream_turn(
            self,
            *,
            session_id: str,
            context: AgentContextBundle,
            profile: HarnessProfileConfig,
            mcp_url: str,
            mcp_token: str,
            **kwargs: Any,
        ) -> AsyncIterator[AgentStreamEvent]:
            yield AgentStreamEvent(
                event_type="tool_call",
                harness_id=self.harness_id,
                session_id=session_id,
                tool_call_id="tc_1",
                tool_name=self.tool_to_call,
                tool_args=dict(self.tool_args),
            )
            yield AgentStreamEvent(
                event_type="tool_result",
                harness_id=self.harness_id,
                session_id=session_id,
                tool_call_id="tc_1",
                tool_name=self.tool_to_call,
                tool_result={"ok": True, "status": "success", "task_id": "task_bg_track"},
            )
            yield AgentStreamEvent(
                event_type="error",
                harness_id=self.harness_id,
                session_id=session_id,
                text="Pydantic AI 执行失败：响应超时（已耗时 120.0s / 上限 120s），已自动停止。",
                metadata={"error": "响应超时"},
            )

        async def interrupt(self, session_id: str) -> None:
            return None

    rt = _make_runtime(tmp_path)
    await rt.start()
    try:
        adapter = _TimeoutAfterToolAdapter()
        rt.agent_gateway.registry.register(adapter)
        rt.agent_gateway._config.active_harness = adapter.harness_id
        rt.agent_gateway._config.harnesses[adapter.harness_id] = HarnessProfileConfig(
            enabled=True, timeout_sec=60.0
        )

        soft_stop_mock = AsyncMock(return_value={"ok": True, "stopped_task_ids": []})
        rt.agent_gateway.trigger_local_soft_stop = soft_stop_mock  # type: ignore[method-assign]

        # Case 1: Lock-free tracking_control(adjust) -> timeout MUST NOT soft-stop active tracking!
        res1 = await rt.agent_gateway.subagents.dispatch(
            goal="后退一点",
            parent_session_id="s_track_adj",
            channel="web",
        )
        job1 = await rt.agent_gateway.subagents.wait_for_job(res1["job_id"], timeout=3.0)
        assert job1 is not None
        assert job1.state == SubagentState.TIMED_OUT
        assert soft_stop_mock.await_count == 0

        # Case 2: Physical arm_control motion -> timeout MUST still issue soft_stop_all for safety!
        adapter.tool_to_call = "arm_control"
        adapter.tool_args = {"action": "move_relative", "dx_m": -0.05}
        res2 = await rt.agent_gateway.subagents.dispatch(
            goal="向后移动 5 厘米",
            parent_session_id="s_arm_move",
            channel="web",
        )
        job2 = await rt.agent_gateway.subagents.wait_for_job(res2["job_id"], timeout=3.0)
        assert job2 is not None
        assert job2.state == SubagentState.TIMED_OUT
        assert soft_stop_mock.await_count == 1
    finally:
        await rt.stop()


def test_match_tool_call_entry_handles_out_of_order_parallel_and_fallbacks() -> None:
    """Regression for sub_02bac4cddb: out-of-order parallel tool_result matching."""
    entries: list[dict[str, Any]] = [
        {"id": "call_00", "name": "vision_localize_rgbd", "result": None},
        {"id": "call_01", "name": "vision_localize_rgbd", "result": None},
        {"id": "call_02", "name": "camera_capture", "result": None},
    ]
    kw = {
        "get_id": lambda e: e["id"],
        "get_name": lambda e: e["name"],
        "is_pending": lambda e: e["result"] is None,
    }

    # call_00 finishes BEFORE call_01 & call_02 (exact sub_02bac4cddb failure mode)
    m0 = match_tool_call_entry(entries, tool_call_id="call_00", tool_name="vision_localize_rgbd", **kw)
    assert m0 is entries[0]
    m0["result"] = {"target": "green"}

    # Stray unknown tool_call_id must NEVER steal pending siblings with explicit IDs
    m_stray = match_tool_call_entry(entries, tool_call_id="call_unknown", tool_name="camera_capture", **kw)
    assert m_stray is None

    # Remaining siblings settle in arbitrary order
    m2 = match_tool_call_entry(entries, tool_call_id="call_02", tool_name="camera_capture", **kw)
    assert m2 is entries[2]
    m2["result"] = {"camera": "wrist"}

    m1 = match_tool_call_entry(entries, tool_call_id="call_01", tool_name="vision_localize_rgbd", **kw)
    assert m1 is entries[1]
    m1["result"] = {"target": "yellow"}

    # Reused hardcoded tool_call_id on a later turn picks the new pending entry, not the old one
    entries.append({"id": "call_00", "name": "vision_localize_rgbd", "result": None})
    m0_next = match_tool_call_entry(entries, tool_call_id="call_00", tool_name="vision_localize_rgbd", **kw)
    assert m0_next is entries[3]
    m0_next["result"] = {"target": "green_recheck"}

    # Missing tool_call_id falls back cleanly by tool_name among pending entries (FIFO)
    no_id_entries: list[dict[str, Any]] = [
        {"id": "", "name": "camera_capture", "result": None},
        {"id": "", "name": "vision_segment", "result": None},
    ]
    m_cam = match_tool_call_entry(no_id_entries, tool_call_id=None, tool_name="camera_capture", **kw)
    assert m_cam is no_id_entries[0]
    m_cam["result"] = {"ok": True}
    m_seg = match_tool_call_entry(no_id_entries, tool_call_id="", tool_name="vision_segment", **kw)
    assert m_seg is no_id_entries[1]


@pytest.mark.asyncio
async def test_parallel_tool_results_out_of_order_preserved_in_subagent_and_gateway(tmp_path: Path) -> None:
    """Regression for sub_02bac4cddb: parallel tool calls where call_00 finishes before call_01
    must record exact results, durations, and statuses for every call in both SubagentManager and AgentGateway.
    """

    class _ParallelOutOfOrderAdapter(AgentAdapter):
        harness_id = "parallel_ooo"
        display_name = "Parallel Out-Of-Order Stub"
        description = "Emits parallel tool_calls and yields tool_results with call_00 finishing first."

        async def health_check(self, profile: HarnessProfileConfig) -> HarnessHealth:
            return HarnessHealth(harness_id=self.harness_id, available=True, ready=True)

        async def stream_turn(
            self,
            *,
            session_id: str,
            context: AgentContextBundle,
            profile: HarnessProfileConfig,
            mcp_url: str,
            mcp_token: str,
            **kwargs: Any,
        ) -> AsyncIterator[AgentStreamEvent]:
            # Emit two parallel calls: call_00 (vision_localize_rgbd green) & call_01 (skill_manage load)
            yield AgentStreamEvent(
                event_type="tool_call",
                harness_id=self.harness_id,
                session_id=session_id,
                tool_call_id="call_00_green",
                tool_name="vision_localize_rgbd",
                tool_args={"target_query": "绿色木块", "camera_id": "wrist"},
            )
            yield AgentStreamEvent(
                event_type="tool_call",
                harness_id=self.harness_id,
                session_id=session_id,
                tool_call_id="call_01_skill",
                tool_name="skill_manage",
                tool_args={"action": "load", "skill_name": "pick-and-place"},
            )
            # call_00 finishes FIRST (this previously overwrote call_01 and orphaned call_00!)
            yield AgentStreamEvent(
                event_type="tool_result",
                harness_id=self.harness_id,
                session_id=session_id,
                tool_call_id="call_00_green",
                tool_name="vision_localize_rgbd",
                tool_result={
                    "ok": True,
                    "status": "success",
                    "message": "已定位绿色木块",
                    "data": {"label": "绿色木块", "x": 0.282},
                },
            )
            # call_01 finishes SECOND (with tool_name omitted, matching ClaudeCodeAdapter behavior)
            yield AgentStreamEvent(
                event_type="tool_result",
                harness_id=self.harness_id,
                session_id=session_id,
                tool_call_id="call_01_skill",
                tool_name=None,
                tool_result={
                    "ok": True,
                    "status": "success",
                    "message": "Loaded skill 'pick-and-place'.",
                    "data": {"name": "pick-and-place"},
                },
            )
            yield AgentStreamEvent(
                event_type="turn_complete",
                harness_id=self.harness_id,
                session_id=session_id,
                text="并行定位与技能加载已完成。",
                metadata={"model": "stub-parallel"},
            )

        async def interrupt(self, session_id: str) -> None:
            return None

    rt = _make_runtime(tmp_path)
    await rt.start()
    try:
        adapter = _ParallelOutOfOrderAdapter()
        rt.agent_gateway.registry.register(adapter)
        rt.agent_gateway._config.active_harness = adapter.harness_id
        rt.agent_gateway._config.harnesses[adapter.harness_id] = HarnessProfileConfig(
            enabled=True, timeout_sec=30.0
        )

        # 1. Verify Layer-2 SubagentManager preserves both parallel steps without orphaning call_00
        disp = await rt.agent_gateway.subagents.dispatch(
            goal="并行定位绿木块并加载技能",
            parent_session_id="sess_sub_par",
            channel="web",
        )
        job = await rt.agent_gateway.subagents.wait_for_job(disp["job_id"], timeout=3.0)
        assert job is not None
        assert job.state == SubagentState.SUCCEEDED
        assert len(job.steps) == 2

        st0, st1 = job.steps[0], job.steps[1]
        assert st0.tool_call_id == "call_00_green"
        assert st0.status == "success"
        assert st0.finished_at is not None and st0.duration_ms is not None
        assert st0.result is not None and st0.result["data"]["label"] == "绿色木块"
        assert st0.summary == "已定位绿色木块"

        assert st1.tool_call_id == "call_01_skill"
        assert st1.status == "success"
        assert st1.finished_at is not None and st1.duration_ms is not None
        assert st1.result is not None and st1.result["data"]["name"] == "pick-and-place"
        assert "pick-and-place" in rt.agent_gateway._loaded_skills_by_session["sess_sub_par"]

        # 2. Verify AgentGateway (single-loop mode) also preserves both parallel results accurately
        rt.agent_gateway._config.dual_loop_enabled = False
        turn = await rt.agent_gateway.handle_turn(
            "并行定位绿木块并加载技能",
            session_id="sess_gw_par",
            channel="web",
        )
        assert len(turn.tool_calls) == 2
        assert turn.tool_calls[0]["tool_call_id"] == "call_00_green"
        assert turn.tool_calls[0]["result"]["data"]["label"] == "绿色木块"
        assert turn.tool_calls[1]["tool_call_id"] == "call_01_skill"
        assert turn.tool_calls[1]["result"]["data"]["name"] == "pick-and-place"
        assert "pick-and-place" in rt.agent_gateway._loaded_skills_by_session["sess_gw_par"]
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_subagent_error_after_partial_text_marks_failed_and_closes_running_step(
    tmp_path: Path,
) -> None:
    """Regression for sub_8386e045e4 & sub_b5093fdc7f:
    When a Subagent streams narration text (`reply_parts` non-empty) and then aborts with an
    adapter `error` event while a tool step is still running, SubagentManager MUST mark the job
    FAILED (never SUCCEEDED), preserve `job.error`, include the error in `final_summary`, and
    close any orphaned `running` step as `failed`.
    """

    class _ErrorAfterTextAdapter(AgentAdapter):
        harness_id = "err_after_text"
        display_name = "Error After Partial Text"
        description = "Streams narration text, starts a tool call, then emits an adapter error."

        async def health_check(self, profile: HarnessProfileConfig) -> HarnessHealth:
            return HarnessHealth(harness_id=self.harness_id, available=True, ready=True)

        async def stream_turn(
            self,
            *,
            session_id: str,
            context: AgentContextBundle,
            profile: HarnessProfileConfig,
            mcp_url: str,
            mcp_token: str,
            **kwargs: Any,
        ) -> AsyncIterator[AgentStreamEvent]:
            yield AgentStreamEvent(
                event_type="text_delta",
                harness_id=self.harness_id,
                session_id=session_id,
                text="先尝试抓取蓝色圆棒。",
            )
            yield AgentStreamEvent(
                event_type="tool_call",
                harness_id=self.harness_id,
                session_id=session_id,
                tool_call_id="call_grasp_2",
                tool_name="grasp_object",
                tool_args={"target_query": "蓝色圆棒"},
            )
            yield AgentStreamEvent(
                event_type="error",
                harness_id=self.harness_id,
                session_id=session_id,
                text="Pydantic AI 执行失败：Tool 'grasp_object' failed unexpectedly",
                metadata={"error": "Tool 'grasp_object' failed unexpectedly"},
            )

        async def interrupt(self, session_id: str) -> None:
            return None

    rt = _make_runtime(tmp_path)
    await rt.start()
    try:
        adapter = _ErrorAfterTextAdapter()
        rt.agent_gateway.registry.register(adapter)
        rt.agent_gateway._config.active_harness = adapter.harness_id
        rt.agent_gateway._config.harnesses[adapter.harness_id] = HarnessProfileConfig(
            enabled=True, timeout_sec=30.0
        )

        disp = await rt.agent_gateway.subagents.dispatch(
            goal="把蓝色圆棒取出来",
            parent_session_id="sess_err_after_txt",
            channel="web",
        )
        job = await rt.agent_gateway.subagents.wait_for_job(disp["job_id"], timeout=3.0)
        assert job is not None
        assert job.state == SubagentState.FAILED
        assert job.current_phase == "执行失败"
        assert "failed unexpectedly" in job.error
        assert "先尝试抓取蓝色圆棒" in job.final_summary
        assert "[执行中断]" in job.final_summary
        assert len(job.steps) == 1
        assert job.steps[0].status == "failed"
        assert job.steps[0].finished_at is not None
    finally:
        await rt.stop()

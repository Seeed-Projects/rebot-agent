"""Tests for end-to-end voice latency optimizations:
- VAD silence clamping & API validation
- Fast-path rule coverage ("看一下桌面")
- Single-pass streaming LLM (eliminating double cloud LLM calls) & [[ACTION:...]] escalation
- Overlapped LLM -> SentenceSplitter -> Streaming PCM TTS -> Speaker pipelining
- Live streaming ASR during speech capture with batch fallback
- Volcengine PCM SSE chunk-by-chunk streaming
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from rebot_agent.api.app import create_app
from rebot_agent.core.config import ModelProviderConfig, VoiceConfig, load_config
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.core.secrets import SecretStore
from rebot_agent.executor.engine import TaskState
from rebot_agent.models.base import BaseModelProvider, ModelRequest, ModelResponse
from rebot_agent.voice.audio_io import FRAME_BYTES, HardwareAudioController
from rebot_agent.voice.base import LiveSttSession, SttResult, TtsChunk, TtsProvider
from rebot_agent.voice.pipeline import SentenceStreamSplitter, VoicePipeline, clean_text_for_tts
from rebot_agent.voice.volcengine import VolcengineTtsProvider

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_runtime(tmp_path: Path) -> AgentRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "latency_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    return AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.005)


def test_vad_silence_clamping_and_api_validation(tmp_path: Path) -> None:
    assert VoiceConfig().vad_silence_sec == pytest.approx(0.65)
    assert VoiceConfig(vad_silence_sec=10.0).vad_silence_sec == pytest.approx(3.0)
    assert VoiceConfig(vad_silence_sec=0.05).vad_silence_sec == pytest.approx(0.3)

    rt = _make_runtime(tmp_path)
    app = create_app(runtime=rt, root_dir=REPO_ROOT)
    with TestClient(app) as client:
        bad = client.put("/api/v1/voice/config", json={"vad_silence_sec": 10.0})
        assert bad.status_code == 422
        good = client.put("/api/v1/voice/config", json={"vad_silence_sec": 0.6})
        assert good.status_code == 200
        assert good.json()["config"]["vad_silence_sec"] == pytest.approx(0.6)


def test_sentence_splitter_and_markdown_cleanup() -> None:
    raw = "- **拿取/放置**：抓取桌面物件\n- **点按**：按按钮。"
    cleaned = clean_text_for_tts(raw)
    assert "*" not in cleaned
    assert "- " not in cleaned

    splitter = SentenceStreamSplitter()
    assert splitter.feed("我是桌面机械臂助手，") == ["我是桌面机械臂助手，"]
    assert splitter.feed("我可以帮你") == []
    assert splitter.feed("整理桌面和递水杯。") == ["我可以帮你整理桌面和递水杯。"]
    assert splitter.feed("随时告诉我") == []
    assert splitter.flush() == ["随时告诉我"]


@pytest.mark.asyncio
async def test_single_pass_streaming_cloud_llm_eliminates_double_call_and_routes_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pydantic AI + OpenAIChatModel streams chat in 1 SSE call and routes actions via MCP tool_calls."""
    http_calls: list[dict] = []

    def _sse_chunk(delta: dict, finish_reason: str | None = None) -> str:
        payload = {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "deepseek-flash",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    import httpx2

    def fake_openai_sse(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        http_calls.append(body)
        assert body.get("stream") is True
        msgs = body.get("messages") or []
        offered_tools = {
            str((t.get("function") or {}).get("name") or "")
            for t in (body.get("tools") or [])
            if isinstance(t, dict)
        }
        has_tool_return = any(m.get("role") == "tool" for m in msgs)
        last_user = next((str(m.get("content") or "") for m in reversed(msgs) if m.get("role") == "user"), "")

        if has_tool_return:
            sse = (
                _sse_chunk({"role": "assistant", "content": "好的，机械臂已回到初始复位位置。"})
                + _sse_chunk({}, finish_reason="stop")
                + "data: [DONE]\n\n"
            )
        elif "收回去休息" in last_user and "subagent_control" in offered_tools:
            sse = (
                _sse_chunk(
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_fg_dispatch_1",
                                "type": "function",
                                "function": {
                                    "name": "subagent_control",
                                    "arguments": '{"action": "dispatch", "goal": "把手臂收回去休息吧", "replace_active": true}',
                                },
                            }
                        ],
                    }
                )
                + _sse_chunk({}, finish_reason="tool_calls")
                + "data: [DONE]\n\n"
            )
        elif "收回去休息" in last_user and "arm_control" in offered_tools:
            sse = (
                _sse_chunk(
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_home_mcp_1",
                                "type": "function",
                                "function": {"name": "arm_control", "arguments": '{"action": "home", "wait": true}'},
                            }
                        ],
                    }
                )
                + _sse_chunk({}, finish_reason="tool_calls")
                + "data: [DONE]\n\n"
            )
        else:
            sse = (
                _sse_chunk({"role": "assistant", "content": "我是桌面机械臂助手。"})
                + _sse_chunk({"content": "我可以帮你整理桌面和拿水杯。"})
                + _sse_chunk({}, finish_reason="stop")
                + "data: [DONE]\n\n"
            )
        return httpx2.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    orig_async_client = httpx2.AsyncClient

    class _MockAsyncClient(orig_async_client):  # type: ignore[misc,valid-type]
        def __init__(self, *args, **kwargs):
            kwargs.pop("transport", None)
            super().__init__(*args, transport=httpx2.MockTransport(fake_openai_sse), **kwargs)

    monkeypatch.setattr(httpx2, "AsyncClient", _MockAsyncClient)

    rt = _make_runtime(tmp_path)
    await rt.start()
    try:
        cloud_cfg = ModelProviderConfig(
            provider_id="cloud-fast",
            name="Cloud Fast",
            vendor="deepseek",
            kind="openai_compat",
            base_url="https://api.example.com/v1",
            api_key_ref="",
            model_name="deepseek-flash",
            capabilities=["intent_fast", "chat", "planning", "replanning"],
            is_local=False,
            priority=1,
            timeout_sec=10.0,
            enabled=True,
        )
        rt.models.load_state(
            [cloud_cfg],
            {
                "intent_fast": ["cloud-fast"],
                "chat": ["cloud-fast"],
                "planning": ["cloud-fast"],
                "replanning": ["cloud-fast"],
            },
        )

        # 1. Open chat question -> STRICTLY 1 cloud HTTP call, streams tokens immediately + voice style prompt
        deltas: list[str] = []
        res_chat = await rt.handle_user_input(
            "你能干啥？",
            session_id="s_single",
            modality="voice",
            on_reply_delta=deltas.append,
        )
        assert len(http_calls) == 1
        assert res_chat["harness_id"] == "pydantic_ai"
        assert res_chat["reply_streamed"] is True
        assert "".join(deltas) == res_chat["reply"]
        assert "我是桌面机械臂助手" in res_chat["reply"]
        sys_text = " ".join(str(m.get("content") or "") for m in http_calls[0]["messages"] if m.get("role") == "system")
        assert "TTS" in sys_text and ("1–2 句" in sys_text or "1 到 3 句短话" in sys_text)

        # 2. Novel action phrasing -> Pydantic AI issues native MCP tool call `arm_control(action="home")` -> executes arm.control!
        res_act = await rt.handle_user_input(
            "把手臂收回去休息吧",
            session_id="s_single",
            modality="voice",
            auto_confirm=True,
            wait_for_completion=True,
        )
        assert res_act["task"] is not None
        assert res_act["task"]["state"] == TaskState.SUCCEEDED.value
        assert res_act["task"]["plan"]["steps"][0]["skill_id"] == "arm.control"
        assert any(tc.get("tool_name") == "arm_control" for tc in res_act["tool_calls"])
    finally:
        await rt.stop()


class _ControlledStreamingProvider(BaseModelProvider):
    """Test LLM provider that pauses between sentence 1 and sentence 2."""

    def __init__(self, cfg: ModelProviderConfig, gate: asyncio.Event) -> None:
        super().__init__(cfg)
        self._gate = gate

    async def complete(self, request: ModelRequest) -> ModelResponse:
        return ModelResponse(
            provider_id=self.provider_id,
            model_name=self.config.model_name,
            content="我是桌面机械臂助手。我可以帮你整理桌面。",
            is_local=False,
        )

    async def stream_complete(self, request: ModelRequest) -> AsyncIterator[str]:
        yield "我是桌面机械臂助手。"
        await self._gate.wait()
        yield "我可以帮你整理桌面。"

    async def test_connection(self) -> tuple[bool, str, float]:
        return True, "ok", 1.0


class _FastPcmTtsProvider(TtsProvider):
    @property
    def name(self) -> str:
        return "fake_pcm_tts"

    async def synthesize_stream(self, text: str, *, cancel_event=None) -> AsyncIterator[TtsChunk]:
        yield TtsChunk(
            seq=0,
            audio_b64=base64.b64encode(b"\x01\x02\x03\x04").decode("ascii"),
            mime_type="audio/pcm;rate=24000",
            text_segment=text,
            is_final=True,
        )

    async def synthesize_audio_stream(
        self, text: str, *, preferred_format: str = "pcm", cancel_event=None
    ) -> AsyncIterator[tuple[bytes, str]]:
        assert preferred_format == "pcm"
        yield f"PCM:{text}".encode(), "audio/pcm;rate=24000"

    async def test_connection(self) -> tuple[bool, str, float]:
        return True, "ok", 1.0


@pytest.mark.asyncio
async def test_pipelined_voice_turn_emits_first_audio_before_llm_finishes(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    await rt.start()
    gate = asyncio.Event()
    try:
        cfg = ModelProviderConfig(
            provider_id="stream-cloud",
            name="Stream Cloud",
            kind="openai_compat",
            base_url="https://mock.local/v1",
            model_name="fast-stream",
            capabilities=["intent_fast", "chat"],
            is_local=False,
            enabled=True,
        )
        rt.models._providers = {"stream-cloud": _ControlledStreamingProvider(cfg, gate)}
        rt.models._health = {}
        from rebot_agent.models.health import ProviderHealthState

        rt.models._health["stream-cloud"] = ProviderHealthState("stream-cloud")
        rt.models._routing = {"intent_fast": ["stream-cloud"], "chat": ["stream-cloud"]}

        pipeline = VoicePipeline(
            VoiceConfig(),
            rt.secrets,
            rt.event_bus,
            rt.metrics,
            data_dir=tmp_path / "data",
            root_dir=REPO_ROOT,
        )
        pipeline._tts = _FastPcmTtsProvider()

        first_audio_received = asyncio.Event()
        audio_chunks: list[tuple[bytes, str]] = []

        async def on_audio(raw: bytes, mime: str) -> None:
            audio_chunks.append((raw, mime))
            first_audio_received.set()

        turn_task = asyncio.create_task(
            pipeline.process_voice_turn(
                rt,
                transcript_hint="你能干啥？",
                session_id="pipe_sess",
                on_audio_chunk=on_audio,
                preferred_audio_format="pcm",
            )
        )

        # First sentence audio MUST arrive BEFORE we release the LLM gate for sentence 2!
        await asyncio.wait_for(first_audio_received.wait(), timeout=2.0)
        assert not turn_task.done()
        assert len(audio_chunks) == 1
        assert audio_chunks[0][0] == "PCM:我是桌面机械臂助手。".encode()
        assert audio_chunks[0][1] == "audio/pcm;rate=24000"

        gate.set()
        res = await asyncio.wait_for(turn_task, timeout=2.0)
        assert res["streamed_audio"] is True
        assert res["first_voice_response_ms"] is not None
        assert len(audio_chunks) == 2
        assert audio_chunks[1][0] == "PCM:我可以帮你整理桌面。".encode()
    finally:
        gate.set()
        await rt.stop()


@pytest.mark.asyncio
async def test_volcengine_tts_streams_pcm_chunks_incrementally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_formats: list[str] = []

    def fake_sse(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        fmt = body["req_params"]["audio_params"]["format"]
        seen_formats.append(fmt)
        stream = (
            'event: 352\ndata: {"code":0,"data":"AQIDBA=="}\n\n'
            'event: 352\ndata: {"code":0,"data":"BQYHCA=="}\n\n'
            'event: 152\ndata: {"code":20000000,"data":null}\n\n'
        )
        return httpx.Response(200, text=stream)

    orig_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: orig_async_client(transport=httpx.MockTransport(fake_sse), **kw),
    )

    secrets = SecretStore(data_dir=tmp_path / "data")
    secrets.set_secret("VOLCENGINE_TTS_API_KEY", "test-volc-key")
    tts = VolcengineTtsProvider(
        "https://openspeech.bytedance.com/api/v3",
        "VOLCENGINE_TTS_API_KEY",
        secrets,
        "seed-tts-2.0",
        "zh_female_vv_uranus_bigtts",
    )

    pcm_chunks: list[tuple[bytes, str]] = []
    async for raw, mime in tts.synthesize_audio_stream("你好", preferred_format="pcm"):
        pcm_chunks.append((raw, mime))

    assert seen_formats == ["pcm"]
    assert pcm_chunks == [
        (b"\x01\x02\x03\x04", "audio/pcm;rate=24000"),
        (b"\x05\x06\x07\x08", "audio/pcm;rate=24000"),
    ]


class _FakeLiveSttSession(LiveSttSession):
    def __init__(self, *, fail_on_finish: bool = False) -> None:
        self.fed_bytes = bytearray()
        self.aborted = False
        self.finished = False
        self._fail = fail_on_finish

    def feed_pcm(self, pcm16_16k: bytes) -> None:
        self.fed_bytes.extend(pcm16_16k)

    async def finish(self) -> SttResult:
        self.finished = True
        if self._fail:
            raise RuntimeError("simulated ws drop")
        return SttResult(text="你能干啥", language="zh-CN", latency_ms=110.0, provider="volcengine_stt:live")

    async def abort(self) -> None:
        self.aborted = True


@pytest.mark.asyncio
async def test_hardware_audio_loop_streams_live_stt_during_speech_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader = asyncio.StreamReader()
    proc = SimpleNamespace(stdout=reader, returncode=0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    sessions: list[_FakeLiveSttSession] = []
    received_turns: list[dict] = []
    second_done = asyncio.Event()

    def start_live_stt() -> LiveSttSession:
        # Turn 1 succeeds live; Turn 2 fails live finish -> falls back cleanly to batch audio_bytes
        sess = _FakeLiveSttSession(fail_on_finish=(len(sessions) == 1))
        sessions.append(sess)
        return sess

    async def fake_turn(_runtime, *, audio_bytes, **kwargs):
        received_turns.append({"audio_bytes": audio_bytes, **kwargs})
        txt = kwargs["stt_result"].text if kwargs.get("stt_result") else "batch_fallback"
        kwargs["on_reply"](txt, "收到")
        if len(received_turns) == 2:
            second_done.set()
        return {"woken": True, "transcript": txt, "reply": "收到", "tts_chunks": [], "first_voice_response_ms": 220.0}

    cfg = VoiceConfig(vad_rms_threshold=450.0, vad_silence_sec=0.35, hardware_playback_enabled=False)
    pipeline = SimpleNamespace(
        config=cfg,
        supports_live_stt=True,
        start_live_stt=start_live_stt,
        process_voice_turn=fake_turn,
    )
    hw = HardwareAudioController(EventBus())
    hw._listening = True
    loop_task = asyncio.create_task(hw._listen_loop(Mock(), pipeline, "", "", "live_stt_test"))

    try:
        silence = bytes(FRAME_BYTES)
        voice = (1800).to_bytes(2, "little") * (FRAME_BYTES // 2)

        # Feed utterance 1 (live STT succeeds) and utterance 2 (live STT fails -> batch fallback)
        reader.feed_data(voice * 16 + silence * 15)
        reader.feed_data(voice * 16 + silence * 15)
        await asyncio.wait_for(second_done.wait(), timeout=3.0)

        assert len(sessions) == 2
        assert sessions[0].finished is True
        assert len(sessions[0].fed_bytes) >= 16 * FRAME_BYTES
        assert received_turns[0].get("stt_result") is not None
        assert received_turns[0]["stt_result"].text == "你能干啥"

        # Turn 2 failed live finish -> aborted cleanly & called process_voice_turn without stt_result
        assert sessions[1].aborted is True
        assert received_turns[1].get("stt_result") is None
        assert len(received_turns[1]["audio_bytes"]) > 44

        snap = hw.status_snapshot()
        assert snap["turn_history"][0]["first_voice_response_ms"] == pytest.approx(220.0)
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task


def test_metrics_and_event_bus_sanity() -> None:
    mc = MetricsCollector()
    mc.observe("first_voice_response_ms", 420.0, unit="ms")
    assert mc.summarize("first_voice_response_ms").count == 1

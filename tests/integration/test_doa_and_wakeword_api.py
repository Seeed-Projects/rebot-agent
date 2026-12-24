"""Integration tests for ReSpeaker DoA & openWakeWord REST APIs, persistence, and voice gating."""

from __future__ import annotations

import base64
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rebot_agent.api.app import create_app
from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.voice.audio_io import pcm_to_wav_bytes
from rebot_agent.voice.base import WakeWordMatch
from rebot_agent.voice.respeaker_doa import ReSpeakerDoaReading

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_app(tmp_path: Path):
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "doa_wake_test.db")
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.005)
    return create_app(runtime=rt, root_dir=REPO_ROOT)


def test_respeaker_doa_api_and_voice_config_persistence(tmp_path: Path) -> None:
    app1 = _make_app(tmp_path)
    fake_doa = Mock()
    fake_doa.read.return_value = ReSpeakerDoaReading(
        available=True,
        doa_deg=210,
        adjusted_doa_deg=255,
        speech_detected=True,
        azimuth_rad=[0.1, 1.2, 2.3, 3.4],
        azimuth_deg=[5.7, 68.8, 131.8, 194.8],
        firmware_version="1.0.5",
        vendor_id="0x2886",
        product_id="0x0024",
    )
    app1.state.audio_hw._doa_reader = fake_doa

    with TestClient(app1) as client:
        # 1. Read DoA via REST API
        r_doa = client.get("/api/v1/voice/hardware/doa?include_azimuth=true")
        assert r_doa.status_code == 200
        d = r_doa.json()
        assert d["available"] is True
        assert d["doa_deg"] == 210
        assert d["adjusted_doa_deg"] == 255
        assert d["speech_detected"] is True
        assert d["firmware_version"] == "1.0.5"
        assert len(d["azimuth_deg"]) == 4

        # 2. Hardware status includes cached DoA
        hw_status = client.get("/api/v1/voice/hardware/status").json()
        assert hw_status["doa"]["adjusted_doa_deg"] == 255

        # 3. Configure openWakeWord + DoA offset & verify persistence across restart
        upd = client.put(
            "/api/v1/voice/config",
            json={
                "wake_word_enabled": True,
                "wake_word_provider": "openwakeword",
                "wake_word_models": ["hey_jarvis", "alexa"],
                "wake_word_threshold": 0.65,
                "wake_word_cooldown_sec": 3.0,
                "wake_word_session_timeout_sec": 12.0,
                "wake_word_auto_download": False,
                "wake_word_reply_enabled": True,
                "wake_word_reply_text": "我在呢，请讲。",
                "doa_enabled": True,
                "doa_angle_offset_deg": 45.0,
                "doa_poll_interval_sec": 0.2,
            },
        )
        assert upd.status_code == 200
        cfg = upd.json()["config"]
        assert cfg["wake_word_provider"] == "openwakeword"
        assert cfg["wake_word_models"] == ["hey_jarvis", "alexa"]
        assert cfg["wake_word_threshold"] == 0.65
        assert cfg["doa_angle_offset_deg"] == 45.0

        # 4. Wake-word models catalog endpoint reflects isolated data_dir & config
        cat = client.get("/api/v1/voice/wakeword/models").json()
        assert cat["wake_word_provider"] == "openwakeword"
        assert cat["selected_models"] == ["hey_jarvis", "alexa"]
        assert str(tmp_path / "data" / "wakeword_models") == cat["models_dir"]
        assert {m["id"] for m in cat["builtin"]} >= {"hey_jarvis", "alexa", "hey_mycroft"}

        # 5. Service health check includes wake_word & doa sections
        health = client.get("/api/v1/voice/test").json()
        assert health["wake_word"]["provider"] == "openwakeword"
        assert health["doa"]["available"] is True
        assert health["doa"]["doa_deg"] == 210

    # 6. Restart app -> config restored from tmp_path/data/voice_custom.yaml
    app2 = _make_app(tmp_path)
    with TestClient(app2) as client2:
        reloaded = client2.get("/api/v1/voice/config").json()["config"]
        assert reloaded["wake_word_enabled"] is True
        assert reloaded["wake_word_provider"] == "openwakeword"
        assert reloaded["wake_word_models"] == ["hey_jarvis", "alexa"]
        assert reloaded["wake_word_threshold"] == 0.65
        assert reloaded["wake_word_reply_enabled"] is True
        assert reloaded["wake_word_reply_text"] == "我在呢，请讲。"
        assert reloaded["doa_angle_offset_deg"] == 45.0


def test_openwakeword_api_test_upload_download_and_voice_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _make_app(tmp_path)

    # Stub model downloader so no network call is made during test
    from rebot_agent.voice import wakeword as ww_mod

    def fake_download_file(url: str, target_path: Path, *, timeout_sec: float = 90.0) -> Path:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(b"mock-onnx-payload")
        return target_path

    monkeypatch.setattr(ww_mod, "_download_file", fake_download_file)

    wav_quiet = pcm_to_wav_bytes(np.zeros(4800, dtype=np.int16).tobytes())
    wav_loud = pcm_to_wav_bytes(np.full(4800, 4000, dtype=np.int16).tobytes())

    def fake_detect_clip(self, audio_bytes: bytes) -> WakeWordMatch:
        is_loud = audio_bytes == wav_loud
        return WakeWordMatch(
            detected=is_loud,
            model_name="hey_jarvis",
            score=0.91 if is_loud else 0.04,
            threshold=self._threshold,
            scores={"hey_jarvis": 0.91 if is_loud else 0.04},
        )

    monkeypatch.setattr(ww_mod.OpenWakeWordProvider, "detect_audio_clip", fake_detect_clip)

    with TestClient(app) as client:
        # 1. Download openWakeWord model -> stored strictly inside tmp_path/data/wakeword_models
        dl = client.post("/api/v1/voice/wakeword/models/download", json={"models": ["hey_jarvis"]})
        assert dl.status_code == 200
        dl_body = dl.json()
        assert dl_body["ok"] is True
        assert "hey_jarvis" in dl_body["downloaded"]
        assert (tmp_path / "data" / "wakeword_models" / "melspectrogram.onnx").is_file()
        assert (tmp_path / "data" / "wakeword_models" / "embedding_model.onnx").is_file()
        assert (tmp_path / "data" / "wakeword_models" / "hey_jarvis_v0.1.onnx").is_file()

        # 2. Invalid upload is rejected cleanly
        bad_upload = client.post(
            "/api/v1/voice/wakeword/models/upload",
            files={"file": ("not_onnx.txt", b"hello", "text/plain")},
        )
        assert bad_upload.status_code == 400

        # 3. Enable openWakeWord gating
        client.put(
            "/api/v1/voice/config",
            json={
                "wake_word_enabled": True,
                "wake_word_provider": "openwakeword",
                "wake_word_models": ["hey_jarvis"],
                "wake_word_threshold": 0.5,
            },
        )

        # 4. /api/v1/voice/wakeword/test detects loud clip and rejects quiet clip
        t_no = client.post(
            "/api/v1/voice/wakeword/test",
            json={"audio_b64": base64.b64encode(wav_quiet).decode("ascii")},
        ).json()
        assert t_no["ok"] is True
        assert t_no["detected"] is False

        t_yes = client.post(
            "/api/v1/voice/wakeword/test",
            json={"audio_b64": base64.b64encode(wav_loud).decode("ascii")},
        ).json()
        assert t_yes["ok"] is True
        assert t_yes["detected"] is True
        assert t_yes["model_name"] == "hey_jarvis"
        assert t_yes["score"] == pytest.approx(0.91)

        # 5. /api/v1/interact/voice gates audio clips with openWakeWord before STT/agent
        r_blocked = client.post(
            "/api/v1/interact/voice",
            json={
                "audio_b64": base64.b64encode(wav_quiet).decode("ascii"),
                "session_id": "oww_sess",
            },
        ).json()
        assert r_blocked["woken"] is False
        assert r_blocked["transcript"] == ""

        r_woken = client.post(
            "/api/v1/interact/voice",
            json={
                "audio_b64": base64.b64encode(wav_loud).decode("ascii"),
                "session_id": "oww_sess",
                "auto_confirm": True,
                "wait_for_completion": True,
            },
        ).json()
        assert r_woken["woken"] is True
        assert r_woken["wake_word"] == "hey_jarvis"
        assert r_woken["wake_match"]["score"] == pytest.approx(0.91)


@pytest.mark.asyncio
async def test_voice_pipeline_forwards_doa_to_world_state_and_context(tmp_path: Path) -> None:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "doa_forward_test.db")
    cfg.voice.wake_word_enabled = False
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.005)
    await rt.start()
    try:
        captured_turns: list[dict[str, object]] = []
        orig_handle_turn = rt.agent_gateway.handle_turn

        async def _spy_handle_turn(*args, **kwargs):
            captured_turns.append(
                {
                    "doa_deg": kwargs.get("doa_deg"),
                    "utterance_id": kwargs.get("utterance_id"),
                }
            )
            return await orig_handle_turn(*args, **kwargs)

        rt.agent_gateway.handle_turn = _spy_handle_turn  # type: ignore[method-assign]

        # 1. Non-streaming path via VoiceChannel._shim (matches hardware live listening shim)
        res1 = await rt.voice_channel.pipeline.process_voice_turn(
            rt.voice_channel._shim,  # type: ignore[arg-type]
            transcript_hint="现在声源方位角是多少度？",
            session_id="doa_sess",
            synthesize=False,
            doa_deg=354,
            wake_word="hey_jarvis",
        )
        assert res1["woken"] is True
        assert res1["doa_deg"] == 354
        assert captured_turns[-1]["doa_deg"] == 354
        utt1 = captured_turns[-1]["utterance_id"]
        assert isinstance(utt1, str) and utt1.startswith("utt_")

        latest = rt.robot_runtime.world.snapshot().latest_doa
        assert latest is not None
        assert latest.utterance_id == utt1
        assert latest.adjusted_doa_deg == 354
        assert latest.speech_detected is True
        looked_up = rt.robot_runtime.world.lookup_utterance_doa(utt1)
        assert looked_up is not None and looked_up.adjusted_doa_deg == 354

        # Verify robot_state(scope="world") and ContextBuilder both expose fresh latest_doa
        world_tool = await rt.robot_runtime.call_tool("robot_state", {"scope": "world"})
        assert world_tool.ok is True
        assert world_tool.data["latest_doa"]["adjusted_doa_deg"] == 354
        assert world_tool.data["latest_doa"]["fresh"] is True
        assert world_tool.data["latest_doa"]["age_sec"] >= 0.0

        # 2. Streaming TTS path (on_audio_chunk provided, as used by HardwareAudioController)
        streamed_chunks: list[bytes] = []

        async def _on_chunk(raw: bytes, _mime: str) -> None:
            streamed_chunks.append(raw)

        res2 = await rt.voice_channel.pipeline.process_voice_turn(
            rt.voice_channel._shim,  # type: ignore[arg-type]
            transcript_hint="你好",
            session_id="doa_sess",
            synthesize=True,
            on_audio_chunk=_on_chunk,
            doa_deg=128,
            wake_word="hey_jarvis",
        )
        assert res2["woken"] is True
        assert captured_turns[-1]["doa_deg"] == 128
        latest2 = rt.robot_runtime.world.snapshot().latest_doa
        assert latest2 is not None and latest2.adjusted_doa_deg == 128

        # 3. Direct AgentRuntime.handle_user_input also binds DoA cleanly
        await rt.handle_user_input(
            "现在几点了",
            session_id="doa_sess",
            modality="voice",
            doa_deg=42,
        )
        assert captured_turns[-1]["doa_deg"] == 42
        latest3 = rt.robot_runtime.world.snapshot().latest_doa
        assert latest3 is not None and latest3.adjusted_doa_deg == 42
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_live_doa_poll_syncs_world_without_clobbering_utterance_doa(tmp_path: Path) -> None:
    import time

    from rebot_agent.world.models import UtteranceDoaRecord

    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "doa_live_sync_test.db")
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.005)
    await rt.start()
    try:
        t0 = time.monotonic()
        # 1. Initial ambient poll populates latest_doa so text queries see live DoA immediately
        await rt.event_bus.publish(
            "voice.doa_updated",
            {
                "available": True,
                "doa_deg": 9,
                "adjusted_doa_deg": 9,
                "speech_detected": False,
                "sampled_at": t0,
                "wall_time": time.time(),
            },
            source="respeaker_doa",
        )
        snap1 = rt.robot_runtime.world.snapshot()
        assert snap1.latest_doa is not None
        assert snap1.latest_doa.adjusted_doa_deg == 9
        assert snap1.latest_doa.source == "respeaker_live_poll"

        # 2. Spoken utterance DoA binds to utterance_id and overrides ambient poll
        rt.robot_runtime.world.record_utterance_doa(
            UtteranceDoaRecord(
                utterance_id="utt_speak_1",
                doa_deg=354,
                adjusted_doa_deg=354,
                speech_detected=True,
                sampled_at=t0 + 0.5,
            )
        )
        # 3. Ambient silence poll must NOT overwrite the fresh spoken utterance DoA
        await rt.event_bus.publish(
            "voice.doa_updated",
            {
                "available": True,
                "doa_deg": 12,
                "adjusted_doa_deg": 12,
                "speech_detected": False,
                "sampled_at": t0 + 1.0,
                "wall_time": time.time(),
            },
            source="respeaker_doa",
        )
        snap2 = rt.robot_runtime.world.snapshot()
        assert snap2.latest_doa is not None
        assert snap2.latest_doa.utterance_id == "utt_speak_1"
        assert snap2.latest_doa.adjusted_doa_deg == 354

        # 4. Speech poll within protection window (<3s) also keeps utterance binding intact
        await rt.event_bus.publish(
            "voice.doa_updated",
            {
                "available": True,
                "doa_deg": 180,
                "adjusted_doa_deg": 180,
                "speech_detected": True,
                "sampled_at": t0 + 1.5,
                "wall_time": time.time(),
            },
            source="respeaker_doa",
        )
        assert rt.robot_runtime.world.snapshot().latest_doa.adjusted_doa_deg == 354  # type: ignore[union-attr]

        # 5. After protection window (>3s), new speech updates latest_doa without evicting utt_speak_1
        await rt.event_bus.publish(
            "voice.doa_updated",
            {
                "available": True,
                "doa_deg": 180,
                "adjusted_doa_deg": 180,
                "speech_detected": True,
                "sampled_at": t0 + 5.0,
                "wall_time": time.time(),
            },
            source="respeaker_doa",
        )
        snap3 = rt.robot_runtime.world.snapshot()
        assert snap3.latest_doa is not None
        assert snap3.latest_doa.adjusted_doa_deg == 180
        assert rt.robot_runtime.world.lookup_utterance_doa("utt_speak_1") is not None
    finally:
        await rt.stop()


def test_sherpa_kws_config_persistence_and_api_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rebot_agent.voice.sherpa_kws as sk_mod

    app = _make_app(tmp_path)
    wav_loud = pcm_to_wav_bytes(np.full(4800, 4500, dtype=np.int16).tobytes())
    wav_quiet = pcm_to_wav_bytes(np.full(4800, 100, dtype=np.int16).tobytes())

    def fake_detect_clip(self, audio_bytes: bytes) -> WakeWordMatch:
        pcm = audio_bytes[44:] if audio_bytes[:4] == b"RIFF" else audio_bytes
        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(arr**2))) if len(arr) else 0.0
        hit = rms > 1500.0
        return WakeWordMatch(
            detected=hit,
            model_name="你好MOSS" if hit else "",
            score=1.0 if hit else 0.0,
            threshold=self._keywords_threshold,
            scores={"你好MOSS": 1.0} if hit else {},
        )

    monkeypatch.setattr(sk_mod.SherpaKwsWakeWordProvider, "detect_audio_clip", fake_detect_clip)

    with TestClient(app) as client:
        upd = client.put(
            "/api/v1/voice/config",
            json={
                "wake_word_enabled": True,
                "wake_word_provider": "sherpa_kws",
                "sherpa_kws_keywords": ["你好MOSS", "Hello MOSS", "Hey MOSS"],
                "sherpa_kws_score": 2.0,
                "sherpa_kws_threshold": 0.2,
                "audio_input_channel": "left",
            },
        )
        assert upd.status_code == 200
        body = upd.json()
        assert body["config"]["wake_word_provider"] == "sherpa_kws"
        assert body["config"]["sherpa_kws_keywords"] == ["你好MOSS", "Hello MOSS", "Hey MOSS"]
        assert body["config"]["audio_input_channel"] == "left"
        assert "sherpa_kws_status" in body

        # /api/v1/voice/test reports sherpa_kws health
        health = client.get("/api/v1/voice/test").json()
        assert health["wake_word"]["provider"] == "sherpa_kws"
        assert health["wake_word"]["keywords"] == ["你好MOSS", "Hello MOSS", "Hey MOSS"]

        # /api/v1/voice/wakeword/test works with sherpa_kws
        t_no = client.post(
            "/api/v1/voice/wakeword/test",
            json={"audio_b64": base64.b64encode(wav_quiet).decode("ascii")},
        ).json()
        assert t_no["ok"] is True
        assert t_no["provider"] == "sherpa_kws"
        assert t_no["detected"] is False

        t_yes = client.post(
            "/api/v1/voice/wakeword/test",
            json={"audio_b64": base64.b64encode(wav_loud).decode("ascii")},
        ).json()
        assert t_yes["ok"] is True
        assert t_yes["provider"] == "sherpa_kws"
        assert t_yes["detected"] is True
        assert t_yes["model_name"] == "你好MOSS"

    # Restart app and verify sherpa_kws config persists from data/voice_custom.yaml
    app2 = _make_app(tmp_path)
    with TestClient(app2) as client2:
        reloaded = client2.get("/api/v1/voice/config").json()["config"]
        assert reloaded["wake_word_provider"] == "sherpa_kws"
        assert reloaded["sherpa_kws_keywords"] == ["你好MOSS", "Hello MOSS", "Hey MOSS"]
        assert reloaded["sherpa_kws_score"] == pytest.approx(2.0)
        assert reloaded["sherpa_kws_threshold"] == pytest.approx(0.2)
        assert reloaded["audio_input_channel"] == "left"


def test_livekit_kws_config_persistence_and_api_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rebot_agent.voice.livekit_kws as lk_mod

    app = _make_app(tmp_path)
    wav_loud = pcm_to_wav_bytes(np.full(4800, 4500, dtype=np.int16).tobytes())
    wav_quiet = pcm_to_wav_bytes(np.full(4800, 80, dtype=np.int16).tobytes())

    def fake_detect_clip(self, audio_bytes: bytes) -> WakeWordMatch:
        pcm = audio_bytes[44:] if audio_bytes[:4] == b"RIFF" else audio_bytes
        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(arr**2))) if len(arr) else 0.0
        hit = rms > 1500.0
        return WakeWordMatch(
            detected=hit,
            model_name="ni_hao_moss" if hit else "hello_moss",
            score=0.93 if hit else 0.03,
            threshold=self._threshold,
            scores={"ni_hao_moss": 0.93 if hit else 0.02, "hello_moss": 0.03},
        )

    monkeypatch.setattr(lk_mod.LiveKitKwsWakeWordProvider, "detect_audio_clip", fake_detect_clip)

    with TestClient(app) as client:
        # Invalid upload rejected cleanly
        bad_up = client.post(
            "/api/v1/voice/wakeword/livekit/upload",
            files={"file": ("bad.txt", b"not-onnx", "text/plain")},
        )
        assert bad_up.status_code == 400

        upd = client.put(
            "/api/v1/voice/config",
            json={
                "wake_word_enabled": True,
                "wake_word_provider": "livekit_kws",
                "livekit_kws_models": ["hello_moss", "ni_hao_moss"],
                "livekit_kws_threshold": 0.30,
                "livekit_kws_model_thresholds": {"hello_moss": 0.25, "ni_hao_moss": 0.40},
                "audio_input_channel": "dual",
            },
        )
        assert upd.status_code == 200
        body = upd.json()
        assert body["config"]["wake_word_provider"] == "livekit_kws"
        assert body["config"]["livekit_kws_models"] == ["hello_moss", "ni_hao_moss"]
        assert body["config"]["livekit_kws_threshold"] == pytest.approx(0.30)
        assert body["config"]["livekit_kws_model_thresholds"] == {"hello_moss": 0.25, "ni_hao_moss": 0.40}
        assert body["config"]["audio_input_channel"] == "dual"
        assert "livekit_kws_catalog" in body

        health = client.get("/api/v1/voice/test").json()
        assert health["wake_word"]["provider"] == "livekit_kws"
        assert health["wake_word"]["threshold"] == pytest.approx(0.30)

        t_no = client.post(
            "/api/v1/voice/wakeword/test",
            json={"audio_b64": base64.b64encode(wav_quiet).decode("ascii")},
        ).json()
        assert t_no["ok"] is True
        assert t_no["provider"] == "livekit_kws"
        assert t_no["detected"] is False

        t_yes = client.post(
            "/api/v1/voice/wakeword/test",
            json={"audio_b64": base64.b64encode(wav_loud).decode("ascii")},
        ).json()
        assert t_yes["ok"] is True
        assert t_yes["provider"] == "livekit_kws"
        assert t_yes["detected"] is True
        assert t_yes["model_name"] == "ni_hao_moss"
        assert t_yes["score"] == pytest.approx(0.93)

    app2 = _make_app(tmp_path)
    with TestClient(app2) as client2:
        reloaded = client2.get("/api/v1/voice/config").json()["config"]
        assert reloaded["wake_word_provider"] == "livekit_kws"
        assert reloaded["livekit_kws_models"] == ["hello_moss", "ni_hao_moss"]
        assert reloaded["livekit_kws_threshold"] == pytest.approx(0.30)
        assert reloaded["livekit_kws_model_thresholds"] == {"hello_moss": 0.25, "ni_hao_moss": 0.40}
        assert reloaded["audio_input_channel"] == "dual"

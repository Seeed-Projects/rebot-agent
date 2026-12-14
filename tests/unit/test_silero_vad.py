"""Unit & integration tests for Silero VAD v6 ONNX provider, streaming hysteresis, barge-in, and REST APIs."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rebot_agent.api.app import create_app
from rebot_agent.core.config import VoiceConfig, load_config
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.core.secrets import SecretStore
from rebot_agent.voice import silero_vad as sv_mod
from rebot_agent.voice.audio_io import FRAME_BYTES, HardwareAudioController, pcm_to_wav_bytes
from rebot_agent.voice.pipeline import VoicePipeline
from rebot_agent.voice.silero_vad import (
    SILERO_CHUNK_SAMPLES,
    SILERO_CONTEXT_SAMPLES,
    SILERO_VAD_VERSION,
    SileroVadProvider,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeSileroSession:
    """Deterministic fake ONNX session verifying exact Silero VAD v6 tensor contract."""

    def __init__(self, *, prob_fn=None) -> None:
        self.calls: list[dict[str, np.ndarray]] = []
        self._prob_fn = prob_fn

    def run(self, _output_names, ort_inputs: dict[str, np.ndarray]):
        x = ort_inputs["input"]
        state = ort_inputs["state"]
        sr = ort_inputs["sr"]
        assert x.dtype == np.float32
        assert state.dtype == np.float32
        assert state.shape == (2, 1, 128)
        assert sr.dtype == np.int64
        sr_val = int(sr.item())
        expected_len = (512 + 64) if sr_val == 16000 else (256 + 32)
        assert x.shape == (1, expected_len)

        self.calls.append(
            {
                "input": x.copy(),
                "state": state.copy(),
                "sr": sr.copy(),
            }
        )
        # Inspect only the new audio slice (excluding prepended context)
        ctx_len = 64 if sr_val == 16000 else 32
        new_audio = x[:, ctx_len:]
        if self._prob_fn is not None:
            prob = float(self._prob_fn(new_audio, state, len(self.calls)))
        else:
            peak = float(np.max(np.abs(new_audio)))
            prob = min(1.0, peak * 4.0)
        new_state = state + 1.0
        return (np.array([[prob]], dtype=np.float32), new_state.astype(np.float32))


def _pcm_frame(amplitude: int, n_samples: int = FRAME_BYTES // 2) -> bytes:
    return np.full(n_samples, amplitude, dtype=np.int16).tobytes()


def test_silero_vad_v6_tensor_contract_context_state_and_30ms_alignment(tmp_path: Path) -> None:
    """SileroVadProvider must pass (1, 576) float32 + (2, 1, 128) state + int64 sr=16000,
    propagate the 64-sample context window, and buffer 30 ms frames cleanly into 32 ms chunks.
    """
    fake_sess = _FakeSileroSession()
    vad = SileroVadProvider(
        threshold=0.5,
        models_dir=tmp_path / "vad_models",
        session_factory=lambda _path: fake_sess,
    )

    assert vad.name == "silero_vad"
    assert vad.version == SILERO_VAD_VERSION
    assert vad.supports_speech_prob is True
    assert vad.threshold == pytest.approx(0.5)
    assert vad.neg_threshold == pytest.approx(0.35)

    # Frame 1: 480 samples (30 ms) < 512 -> buffered, 0 ONNX calls yet
    frame1 = np.arange(1, 481, dtype=np.int16)
    p1 = vad.process_stream_chunk(frame1.tobytes())
    assert len(fake_sess.calls) == 0
    assert p1 == 0.0

    # Frame 2: +480 = 960 samples -> runs 1st 512-sample chunk, 448 remain
    frame2 = np.arange(481, 961, dtype=np.int16)
    p2 = vad.process_stream_chunk(frame2.tobytes())
    assert len(fake_sess.calls) == 1
    assert 0.0 <= p2 <= 1.0
    # First call must have zero initial context and zero initial state
    assert np.all(fake_sess.calls[0]["input"][:, :SILERO_CONTEXT_SAMPLES] == 0.0)
    assert np.all(fake_sess.calls[0]["state"] == 0.0)
    assert int(fake_sess.calls[0]["sr"].item()) == 16000

    # Frame 3: +480 = 928 samples -> runs 2nd 512-sample chunk
    frame3 = np.arange(961, 1441, dtype=np.int16)
    vad.process_stream_chunk(frame3.tobytes())
    assert len(fake_sess.calls) == 2
    # Second call's prepended context must equal trailing 64 samples of first call's input!
    np.testing.assert_allclose(
        fake_sess.calls[1]["input"][:, :SILERO_CONTEXT_SAMPLES],
        fake_sess.calls[0]["input"][:, -SILERO_CONTEXT_SAMPLES:],
    )
    # Second call's state must equal updated state from first call!
    assert np.all(fake_sess.calls[1]["state"] == 1.0)

    # Stateless clip scoring (WAV & raw PCM16) must NOT disturb live streaming state!
    speech_wav = pcm_to_wav_bytes(_pcm_frame(8000, SILERO_CHUNK_SAMPLES * 2))
    silence_wav = pcm_to_wav_bytes(_pcm_frame(0, SILERO_CHUNK_SAMPLES * 2))
    assert vad.is_speech(speech_wav) is True
    assert vad.is_speech(silence_wav) is False
    # Next streaming frame must still continue from state == 2.0 (untouched by score_audio_clip!)
    vad.process_stream_chunk(_pcm_frame(2000, 480))
    assert np.all(fake_sess.calls[-1]["state"] == 2.0)

    # reset_stream() must clear LSTM state, context, buffer, and last_prob
    vad.reset_stream()
    assert vad.last_prob == 0.0
    vad.process_stream_chunk(_pcm_frame(0, SILERO_CHUNK_SAMPLES))
    assert np.all(fake_sess.calls[-1]["state"] == 0.0)
    assert np.all(fake_sess.calls[-1]["input"][:, :SILERO_CONTEXT_SAMPLES] == 0.0)


def test_silero_vad_v6_8khz_mode_and_invalid_rate(tmp_path: Path) -> None:
    fake_sess = _FakeSileroSession()
    vad = SileroVadProvider(
        sample_rate=8000,
        models_dir=tmp_path / "vad_models",
        session_factory=lambda _path: fake_sess,
    )
    prob = vad.process_stream_chunk(_pcm_frame(6000, 256))
    assert prob > 0.5
    assert fake_sess.calls[0]["input"].shape == (1, 256 + 32)
    assert int(fake_sess.calls[0]["sr"].item()) == 8000

    with pytest.raises(ValueError, match="8000Hz"):
        SileroVadProvider(sample_rate=44100, models_dir=tmp_path / "vad_models")


@pytest.mark.asyncio
async def test_hardware_audio_loop_uses_silero_v6_hysteresis_and_resets_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HardwareAudioController uses Silero VAD v6 probability hysteresis:
    - onset triggers at prob >= vad_threshold (0.60)
    - mid-utterance frames with vad_neg_threshold (0.35) <= prob < vad_threshold (0.60) stay in speech
    - silence triggers only when prob < vad_neg_threshold (0.35)
    - resets Silero LSTM state cleanly after utterance cutoff
    """
    reader = asyncio.StreamReader()
    proc = SimpleNamespace(stdout=reader, returncode=0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    # Map PCM amplitude directly to deterministic Silero probability:
    # amp=0 -> 0.05 (silence), amp=1500 -> 0.45 (hysteresis sustain), amp=4000 -> 0.90 (strong speech)
    def amp_to_prob(audio: np.ndarray, _state: np.ndarray, _n: int) -> float:
        amp = float(np.mean(np.abs(audio))) * 32768.0
        if amp >= 3000.0:
            return 0.90
        if amp >= 1000.0:
            return 0.45
        return 0.05

    fake_sess = _FakeSileroSession(prob_fn=amp_to_prob)
    silero = SileroVadProvider(
        threshold=0.60,
        neg_threshold=0.35,
        models_dir=tmp_path / "vad",
        session_factory=lambda _path: fake_sess,
    )
    reset_calls = 0
    orig_reset = silero.reset_stream

    def counted_reset() -> None:
        nonlocal reset_calls
        reset_calls += 1
        orig_reset()

    monkeypatch.setattr(silero, "reset_stream", counted_reset)

    turns_received: list[bytes] = []
    turn_done = asyncio.Event()

    async def fake_turn(_runtime, *, audio_bytes, **kwargs):
        turns_received.append(audio_bytes)
        kwargs["on_reply"]("测试语音", "好的")
        turn_done.set()
        return {"woken": True, "transcript": "测试语音", "reply": "好的", "tts_chunks": []}

    cfg = VoiceConfig(
        vad_provider="silero_vad",
        vad_threshold=0.60,
        vad_neg_threshold=0.35,
        vad_rms_threshold=9999.0,  # Intentionally unreachable for RMS so ONLY Silero can trigger!
        vad_silence_sec=0.30,
        wake_word_enabled=False,
        hardware_playback_enabled=False,
        doa_enabled=False,
    )
    pipeline = SimpleNamespace(config=cfg, vad_provider=silero, process_voice_turn=fake_turn)
    bus = EventBus()
    hw_events: list[dict] = []
    orig_pub = bus.publish_threadsafe

    def _capture_pub(topic: str, payload: dict, **kwargs) -> None:
        if topic == "voice.hardware_state":
            hw_events.append(payload)
        orig_pub(topic, payload, **kwargs)

    monkeypatch.setattr(bus, "publish_threadsafe", _capture_pub)
    hw = HardwareAudioController(bus)
    hw._listening = True
    loop_task = asyncio.create_task(hw._listen_loop(Mock(), pipeline, "", "", "silero_live"))

    try:
        silence = _pcm_frame(0)
        mid_sustain = _pcm_frame(1500)  # prob=0.45: below onset 0.60, ABOVE neg_threshold 0.35!
        strong_speech = _pcm_frame(4000)  # prob=0.90: triggers onset

        # 1. Mid-level audio alone (prob 0.45 < threshold 0.60) MUST NOT trigger onset
        reader.feed_data(mid_sustain * 14 + silence * 12)
        await asyncio.sleep(0.15)
        assert turns_received == []

        # 2. Strong speech onset (5 frames) + mid sustain (12 frames, prob 0.45 >= 0.35) + silence (14 frames)
        # Must stay in speech through the mid-sustain segment and complete as ONE utterance!
        reader.feed_data(strong_speech * 5 + mid_sustain * 12 + silence * 14)
        await asyncio.wait_for(turn_done.wait(), timeout=3.0)

        assert len(turns_received) == 1
        # Utterance must include the sustained segment (~17+ frames of PCM + WAV header)
        assert len(turns_received[0]) >= 14 * FRAME_BYTES
        assert reset_calls >= 1

        speech_events = [e for e in hw_events if e.get("state") == "speech_detected"]
        assert len(speech_events) == 1
        assert speech_events[0]["vad"]["mode"] == "silero_vad"
        assert speech_events[0]["vad"]["prob"] >= 0.60

        snap = hw.status_snapshot()
        assert snap["vad"]["mode"] == "silero_vad"
        assert snap["vad"]["version"] == SILERO_VAD_VERSION
        assert 0.0 < snap["vad"]["peak_prob"] <= 1.0
        assert snap["vad"]["error"] == ""
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task


@pytest.mark.asyncio
async def test_hardware_audio_loop_falls_back_to_energy_when_silero_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Silero VAD v6 model is absent and auto_download=False, _listen_loop MUST degrade
    cleanly to RMS energy VAD instead of crashing.
    """
    reader = asyncio.StreamReader()
    proc = SimpleNamespace(stdout=reader, returncode=0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    cfg = VoiceConfig(
        vad_provider="silero_vad",
        vad_auto_download=False,
        vad_rms_threshold=450.0,
        vad_silence_sec=0.30,
        wake_word_enabled=False,
        hardware_playback_enabled=False,
        doa_enabled=False,
    )
    rt_secrets = SecretStore(tmp_path / "data")
    bus = EventBus()
    pipeline = VoicePipeline(
        cfg,
        rt_secrets,
        bus,
        data_dir=tmp_path / "data",
        root_dir=tmp_path,
    )

    turn_done = asyncio.Event()

    async def fake_turn(_runtime, *, audio_bytes, **kwargs):
        kwargs["on_reply"]("降级测试", "收到")
        turn_done.set()
        return {"woken": True, "transcript": "降级测试", "reply": "收到", "tts_chunks": []}

    monkeypatch.setattr(pipeline, "process_voice_turn", fake_turn)

    hw = HardwareAudioController(bus)
    hw._listening = True
    loop_task = asyncio.create_task(hw._listen_loop(Mock(), pipeline, "", "", "silero_fallback"))
    try:
        reader.feed_data(_pcm_frame(1800) * 16 + _pcm_frame(0) * 14)
        await asyncio.wait_for(turn_done.wait(), timeout=3.0)
        snap = hw.status_snapshot()
        assert snap["vad"]["mode"] == "energy_vad_fallback"
        assert snap["vad"]["error"] != ""
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task


def test_silero_vad_api_config_persistence_and_download_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REST API must persist Silero VAD v6 config cleanly and support explicit ONNX download."""
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "silero_api.db")

    def fake_download(url: str, target_path: Path, *, timeout_sec: float = 90.0) -> Path:
        assert "silero-vad" in url and "v6" in url
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(b"fake-silero-v6-onnx-payload")
        return target_path

    monkeypatch.setattr(sv_mod, "_download_file", fake_download)

    rt1 = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.005)
    app1 = create_app(runtime=rt1, root_dir=REPO_ROOT)
    with TestClient(app1) as client:
        vc = client.get("/api/v1/voice/config").json()
        assert vc["config"]["vad_provider"] == "silero_vad"
        assert vc["vad_status"]["provider"] == "silero_vad"
        assert vc["vad_status"]["version"] == SILERO_VAD_VERSION
        assert vc["vad_status"]["ready"] is False

        # Trigger explicit model download into isolated tmp_path/data/models/vad/
        dl = client.post("/api/v1/voice/vad/download")
        assert dl.status_code == 200
        dl_json = dl.json()
        assert dl_json["ok"] is True
        assert dl_json["downloaded"] is True
        assert dl_json["vad_status"]["ready"] is True
        assert (tmp_path / "data" / "models" / "vad" / "silero_vad_v6.onnx").is_file()

        # Update Silero thresholds & check persistence
        upd = client.put(
            "/api/v1/voice/config",
            json={
                "vad_provider": "silero_vad",
                "vad_threshold": 0.62,
                "vad_neg_threshold": 0.42,
                "vad_silence_sec": 0.7,
                "vad_auto_download": False,
            },
        )
        assert upd.status_code == 200
        u = upd.json()
        assert u["config"]["vad_threshold"] == pytest.approx(0.62)
        assert u["config"]["vad_neg_threshold"] == pytest.approx(0.42)
        assert u["vad_status"]["ready"] is True

        # Service health endpoint reports Silero v6 status cleanly
        health = client.get("/api/v1/voice/test").json()
        assert health["vad"]["provider"] == "silero_vad"
        assert health["vad"]["version"] == SILERO_VAD_VERSION
        assert health["vad"]["ok"] is True
        assert health["vad"]["ready"] is True
        assert health["vad"]["threshold"] == pytest.approx(0.62)
        assert health["vad"]["neg_threshold"] == pytest.approx(0.42)

        # Clear vad_neg_threshold back to auto (None)
        upd2 = client.put("/api/v1/voice/config", json={"vad_neg_threshold": None})
        assert upd2.status_code == 200
        assert upd2.json()["config"]["vad_neg_threshold"] is None

    # Restart -> persisted Silero VAD v6 config restores cleanly
    rt2 = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.005)
    app2 = create_app(runtime=rt2, root_dir=REPO_ROOT)
    with TestClient(app2) as client2:
        reloaded = client2.get("/api/v1/voice/config").json()
        assert reloaded["config"]["vad_provider"] == "silero_vad"
        assert reloaded["config"]["vad_threshold"] == pytest.approx(0.62)
        assert reloaded["config"]["vad_neg_threshold"] is None
        assert reloaded["config"]["vad_auto_download"] is False
        assert reloaded["vad_status"]["ready"] is True

"""Unit tests for LiveKit WakeWord v2 streaming ONNX provider and ReSpeaker dual-channel routing."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rebot_agent.core.config import VoiceConfig
from rebot_agent.voice.audio_io import FRAME_BYTES, HardwareAudioController, pcm_to_wav_bytes
from rebot_agent.voice.livekit_kws import (
    BUNDLED_LIVEKIT_KWS_ASSETS_DIR,
    LIVEKIT_KWS_FRAME_SAMPLES,
    LiveKitKwsWakeWordProvider,
    canonical_model_id,
    delete_livekit_kws_model,
    friendly_model_label,
    list_livekit_kws_models,
    resolve_livekit_model_paths,
    resolve_livekit_models_dir,
)


class _FakeOrtIO:
    def __init__(self, name: str, shape: list[int], dtype: str = "tensor(float)") -> None:
        self.name = name
        self.shape = shape
        self.type = dtype


class _FakeLiveKitSession:
    """Deterministic stateful ONNX session mimicking livekit-wakeword v2 (`chunk` + state tensors)."""

    def __init__(self, *, trigger_rms: float = 0.08, high_score: float = 0.88) -> None:
        self.trigger_rms = trigger_rms
        self.high_score = high_score
        self.run_calls = 0

    def get_inputs(self) -> list[_FakeOrtIO]:
        return [
            _FakeOrtIO("chunk", [1, LIVEKIT_KWS_FRAME_SAMPLES], "tensor(float)"),
            _FakeOrtIO("state0", [1, 4], "tensor(float)"),
            _FakeOrtIO("step", [1], "tensor(int64)"),
        ]

    def get_outputs(self) -> list[_FakeOrtIO]:
        return [
            _FakeOrtIO("score", [1], "tensor(float)"),
            _FakeOrtIO("state0_out", [1, 4], "tensor(float)"),
            _FakeOrtIO("step_out", [1], "tensor(int64)"),
        ]

    def run(self, _output_names: object, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.run_calls += 1
        chunk = inputs["chunk"]
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        score = self.high_score if rms >= self.trigger_rms else 0.02
        next_state = inputs["state0"] + np.float32(rms)
        next_step = inputs["step"] + np.int64(1)
        return [np.array([score], dtype=np.float32), next_state, next_step]


def _pcm_frame(amplitude: int, n_samples: int) -> bytes:
    return np.full(n_samples, amplitude, dtype=np.int16).tobytes()


def test_canonical_id_and_model_discovery_prefers_int8(tmp_path: Path) -> None:
    assert canonical_model_id("ni_hao_moss.int8.onnx") == "ni_hao_moss"
    assert canonical_model_id("hello_moss.onnx") == "hello_moss"
    assert friendly_model_label("ni_hao_moss.int8") == "你好 MOSS"
    assert friendly_model_label("hello_moss") == "Hello MOSS"

    (tmp_path / "hello_moss.onnx").write_bytes(b"fp32")
    (tmp_path / "hello_moss.int8.onnx").write_bytes(b"int8")
    (tmp_path / "ni_hao_moss.int8.onnx").write_bytes(b"int8")

    resolved = resolve_livekit_model_paths([], tmp_path)
    by_id = dict(resolved)
    assert set(by_id.keys()) == {"hello_moss", "ni_hao_moss"}
    assert by_id["hello_moss"].name == "hello_moss.int8.onnx"

    cat = list_livekit_kws_models(tmp_path)
    assert cat["models_ready"] is True
    assert len(cat["models"]) == 3

    assert delete_livekit_kws_model(tmp_path, "hello_moss.onnx") is True
    assert delete_livekit_kws_model(tmp_path, "missing.onnx") is False


def test_livekit_provider_streaming_per_model_thresholds_and_cooldown(tmp_path: Path) -> None:
    sessions = {
        "hello_moss": _FakeLiveKitSession(trigger_rms=0.05, high_score=0.40),
        "hey_moss": _FakeLiveKitSession(trigger_rms=0.05, high_score=0.35),
    }
    provider = LiveKitKwsWakeWordProvider(
        models=["hello_moss", "hey_moss"],
        threshold=0.30,
        model_thresholds={"hello_moss": 0.45, "hey_moss": 0.30},
        cooldown_sec=1.0,
        models_dir=tmp_path,
        session_factory=lambda spec, **_kw: sessions[canonical_model_id(spec)],
    )

    quiet = _pcm_frame(100, LIVEKIT_KWS_FRAME_SAMPLES)
    m0 = provider.detect_audio_chunk(quiet)
    assert m0.detected is False
    assert m0.scores == {"hello_moss": 0.02, "hey_moss": 0.02}

    # Loud frame: hello_moss scores 0.40 (< 0.45 override), hey_moss scores 0.35 (>= 0.30 override)
    loud = _pcm_frame(4000, LIVEKIT_KWS_FRAME_SAMPLES)
    m1 = provider.detect_audio_chunk(loud)
    assert m1.detected is True
    assert m1.model_name == "hey_moss"
    assert m1.score == pytest.approx(0.35)
    assert m1.threshold == pytest.approx(0.30)

    # Immediately feeding loud audio within cooldown must not retrigger
    m2 = provider.detect_audio_chunk(loud)
    assert m2.detected is False


def test_livekit_provider_detect_audio_clip(tmp_path: Path) -> None:
    provider = LiveKitKwsWakeWordProvider(
        models=["ni_hao_moss"],
        threshold=0.30,
        models_dir=tmp_path,
        session_factory=lambda _spec, **_kw: _FakeLiveKitSession(trigger_rms=0.05, high_score=0.91),
    )

    quiet_wav = pcm_to_wav_bytes(_pcm_frame(50, 3200))
    loud_wav = pcm_to_wav_bytes(_pcm_frame(5000, 3200))

    r_no = provider.detect_audio_clip(quiet_wav)
    assert r_no.detected is False
    assert r_no.scores["ni_hao_moss"] == pytest.approx(0.02)

    r_yes = provider.detect_audio_clip(loud_wav)
    assert r_yes.detected is True
    assert r_yes.model_name == "ni_hao_moss"
    assert r_yes.score == pytest.approx(0.91)


async def test_hardware_audio_dual_channel_splits_right_to_kws_and_left_to_vad_stt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In `dual` mode: right channel (ch1 raw) triggers LiveKit KWS while left channel (ch0 AGC) feeds VAD/STT."""
    reader = asyncio.StreamReader()
    proc = SimpleNamespace(stdout=reader, returncode=0)
    spawned_cmds: list[tuple[object, ...]] = []

    async def fake_spawn(*cmd, **kwargs):
        spawned_cmds.append(cmd)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)

    provider = LiveKitKwsWakeWordProvider(
        models=["ni_hao_moss"],
        threshold=0.30,
        cooldown_sec=0.5,
        models_dir=tmp_path,
        session_factory=lambda _spec, **_kw: _FakeLiveKitSession(trigger_rms=0.06, high_score=0.92),
    )

    turns_received: list[dict] = []
    turn_done = asyncio.Event()

    async def fake_turn(_runtime, *, audio_bytes, **kwargs):
        turns_received.append({"audio_bytes": audio_bytes, **kwargs})
        kwargs["on_reply"]("你好", "收到")
        turn_done.set()
        return {"woken": True, "transcript": "你好", "reply": "收到", "tts_chunks": []}

    cfg = VoiceConfig(
        vad_provider="energy_vad",
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        wake_word_enabled=True,
        wake_word_provider="livekit_kws",
        livekit_kws_threshold=0.30,
        wake_word_reply_enabled=False,
        audio_input_channel="dual",
        doa_enabled=False,
    )
    pipeline = SimpleNamespace(config=cfg, wake_provider=provider, process_voice_turn=fake_turn)
    hw = HardwareAudioController(Mock())
    hw._listening = True
    loop_task = asyncio.create_task(
        hw._listen_loop(Mock(), pipeline, "", "", "dual_livekit_sess", input_channel="dual")
    )

    def _stereo(left_amp: int, right_amp: int, n_samples: int) -> bytes:
        arr = np.empty(n_samples * 2, dtype=np.int16)
        arr[0::2] = left_amp
        arr[1::2] = right_amp
        return arr.tobytes()

    try:
        # 1. Right channel carries wake phrase (loud), left channel is quiet -> MUST still wake!
        wake_stereo = _stereo(100, 4500, LIVEKIT_KWS_FRAME_SAMPLES)
        # 2. Command speech on left channel (ch0 AGC loud), right channel quiet -> MUST trigger VAD/STT!
        cmd_stereo = _stereo(1800, 80, FRAME_BYTES // 2)
        silence_stereo = _stereo(0, 0, FRAME_BYTES // 2)

        reader.feed_data(wake_stereo + silence_stereo * 2 + cmd_stereo * 16 + silence_stereo * 14)
        await asyncio.wait_for(turn_done.wait(), timeout=2.5)

        assert any("--channels=2" in str(a) for a in spawned_cmds[0])
        assert len(turns_received) == 1
        assert turns_received[0]["wake_verified"] is True
        assert turns_received[0]["wake_word"] == "ni_hao_moss"
        # Verify the WAV audio passed to STT came from LEFT channel (~1800 amplitude, not right's 80)
        wav = turns_received[0]["audio_bytes"]
        pcm = np.frombuffer(wav[44:], dtype=np.int16)
        assert float(np.max(np.abs(pcm))) >= 1500.0
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task


def test_real_moss_livekit_int8_models_load_and_infer_if_present(tmp_path: Path) -> None:
    """Verify package-bundled MOSS INT8 LiveKit ONNX models load & infer from an empty isolated dir."""
    assert BUNDLED_LIVEKIT_KWS_ASSETS_DIR.is_dir()
    empty_models_dir = tmp_path / "empty_livekit_kws"

    cat = list_livekit_kws_models(empty_models_dir)
    assert cat["models_ready"] is True
    assert cat["using_bundled"] is True
    assert {m["id"] for m in cat["models"]} == {"hello_moss", "hey_moss", "hi_moss", "ni_hao_moss"}
    assert all(m["bundled"] is True for m in cat["models"])

    provider = LiveKitKwsWakeWordProvider(models_dir=empty_models_dir, threshold=0.30)
    provider.ensure_loaded()
    assert set(provider.loaded_models) == {"hello_moss", "hey_moss", "hi_moss", "ni_hao_moss"}

    # Silence should produce near-zero scores and never trigger
    silence_match = provider.detect_audio_chunk(bytes(LIVEKIT_KWS_FRAME_SAMPLES * 2))
    assert silence_match.detected is False
    assert all(0.0 <= sc < 0.2 for sc in silence_match.scores.values())


def test_livekit_models_dir_env_expansion_and_user_override_priority(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify REBOT_LIVEKIT_KWS_MODELS_DIR expansion and user override priority over bundled assets."""
    custom_dir = tmp_path / "custom_kws"
    custom_dir.mkdir()
    monkeypatch.setenv("CUSTOM_KWS_ROOT", str(tmp_path))
    monkeypatch.setenv("REBOT_LIVEKIT_KWS_MODELS_DIR", "$CUSTOM_KWS_ROOT/custom_kws")
    assert resolve_livekit_models_dir(root_dir=tmp_path) == custom_dir

    # When user puts a custom model in models_dir, auto-discovery and named lookup prefer user dir
    user_hello = custom_dir / "hello_moss.int8.onnx"
    user_hello.write_bytes(b"custom-hello")
    by_id = dict(resolve_livekit_model_paths([], custom_dir))
    assert by_id == {"hello_moss": user_hello.resolve()}

    # Named lookup for a non-overridden bundled model still finds the bundled MOSS model
    named = dict(resolve_livekit_model_paths(["hello_moss", "ni_hao_moss"], custom_dir))
    assert named["hello_moss"] == user_hello.resolve()
    assert named["ni_hao_moss"] == (BUNDLED_LIVEKIT_KWS_ASSETS_DIR / "ni_hao_moss.int8.onnx").resolve()

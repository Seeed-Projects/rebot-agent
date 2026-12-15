"""Unit tests for openWakeWord local acoustic wake-word detection and live audio gating."""

from __future__ import annotations

import asyncio
import base64
import io
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from rebot_agent.core.config import VoiceConfig
from rebot_agent.voice.audio_io import FRAME_BYTES, HardwareAudioController, generate_wake_chime_wav
from rebot_agent.voice.base import TtsChunk
from rebot_agent.voice.respeaker_doa import ReSpeakerDoaReading
from rebot_agent.voice.wakeword import (
    OWW_CHUNK_SAMPLES,
    OWW_WARMUP_FRAMES,
    OpenWakeWordProvider,
    decode_audio_to_pcm16_16k,
    delete_custom_wakeword_model,
    list_openwakeword_models,
    normalize_builtin_id,
    resolve_wakeword_model_specs,
    save_custom_wakeword_model,
)


class _FakeOwwModel:
    """Deterministic stand-in for openwakeword.model.Model expecting 16-bit int16 chunks."""

    def __init__(self, names: list[str], *, trigger_rms: float = 2000.0) -> None:
        self.names = list(names)
        self.trigger_rms = trigger_rms
        self.predict_calls = 0
        self.reset_calls = 0
        self.last_dtypes: list[np.dtype] = []

    def reset(self) -> None:
        self.reset_calls += 1

    def predict(self, x: np.ndarray) -> dict[str, float]:
        assert isinstance(x, np.ndarray)
        assert x.dtype == np.int16
        self.predict_calls += 1
        self.last_dtypes.append(x.dtype)
        rms = float(np.sqrt(np.mean(x.astype(np.float32) ** 2))) if len(x) else 0.0
        score = 0.88 if rms >= self.trigger_rms else 0.03
        return {name: score for name in self.names}


def _pcm_frame(amplitude: int, n_samples: int) -> bytes:
    return np.full(n_samples, amplitude, dtype=np.int16).tobytes()


def test_openwakeword_streaming_buffering_detection_and_cooldown(tmp_path: Path) -> None:
    fake = _FakeOwwModel(["hey_jarvis"], trigger_rms=2500.0)
    provider = OpenWakeWordProvider(
        models=["hey_jarvis"],
        threshold=0.5,
        cooldown_sec=1.5,
        models_dir=tmp_path / "models",
        model_factory=lambda **kw: fake,
    )

    assert provider.supports_audio_stream is True

    # Feed two 30ms frames (960*2 = 1920 < 2560 bytes) -> buffered, no predict call yet
    m1 = provider.detect_audio_chunk(_pcm_frame(500, FRAME_BYTES // 2))
    assert not m1.detected
    assert fake.predict_calls == 0

    m2 = provider.detect_audio_chunk(_pcm_frame(500, FRAME_BYTES // 2))
    assert not m2.detected
    assert fake.predict_calls == 0

    # Feed third quiet 30ms frame -> reaches 2880 >= 2560 -> 1 predict call, below threshold
    m3 = provider.detect_audio_chunk(_pcm_frame(500, FRAME_BYTES // 2))
    assert not m3.detected
    assert fake.predict_calls == 1
    assert m3.scores["hey_jarvis"] == pytest.approx(0.03)

    # Feed loud wake audio (>= 2560 bytes) -> triggers detection and resets model
    m_wake = provider.detect_audio_chunk(_pcm_frame(4000, OWW_CHUNK_SAMPLES))
    assert m_wake.detected is True
    assert m_wake.model_name == "hey_jarvis"
    assert m_wake.score == pytest.approx(0.88)
    assert fake.reset_calls == 1

    # Immediate second loud chunk is suppressed by cooldown
    m_cool = provider.detect_audio_chunk(_pcm_frame(4000, OWW_CHUNK_SAMPLES))
    assert m_cool.detected is False

    # After cooldown expires, detection triggers again
    provider._last_trigger_mono = time.monotonic() - 2.0
    m_again = provider.detect_audio_chunk(_pcm_frame(4000, OWW_CHUNK_SAMPLES))
    assert m_again.detected is True


def test_openwakeword_clip_detection_wav_resample_and_warmup(tmp_path: Path) -> None:
    # Build a 48kHz stereo WAV clip (0.2s) and verify resampling to 16kHz mono int16
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        samples = np.full((9600, 2), 3500, dtype=np.int16)
        wf.writeframes(samples.tobytes())
    wav_bytes = buf.getvalue()

    pcm16 = decode_audio_to_pcm16_16k(wav_bytes)
    assert len(pcm16) == 3200 * 2  # 0.2s * 16000Hz * 2 bytes

    fake = _FakeOwwModel(["alexa"], trigger_rms=2500.0)
    provider = OpenWakeWordProvider(
        models=["alexa"],
        threshold=0.6,
        models_dir=tmp_path / "models",
        model_factory=lambda **kw: fake,
    )
    match = provider.detect_audio_clip(wav_bytes)
    assert match.detected is True
    assert match.model_name == "alexa"
    # Warm-up frames (5) + clip chunks (3) = 8 calls
    assert fake.predict_calls >= OWW_WARMUP_FRAMES + 2

    # Text fallback still works when audio is absent
    hit, cleaned = provider.detect("Alexa 把灯打开", ["小臂"])
    assert hit is True
    assert "把灯打开" in cleaned


def test_model_catalog_resolution_and_custom_onnx_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "wakeword_models"
    models_dir.mkdir()

    assert normalize_builtin_id("Hey Jarvis") == "hey_jarvis"
    assert normalize_builtin_id("hey_jarvis_v0.1.onnx") == "hey_jarvis"
    assert normalize_builtin_id("unknown_word") is None

    # Create dummy built-in and custom .onnx files in isolated tmp dir
    (models_dir / "hey_jarvis_v0.1.onnx").write_bytes(b"fake-onnx")
    (models_dir / "custom_rebot.onnx").write_bytes(b"fake-custom-onnx")

    cat = list_openwakeword_models(models_dir)
    jarvis = next(m for m in cat["builtin"] if m["id"] == "hey_jarvis")
    assert jarvis["installed"] is True
    assert [c["filename"] for c in cat["custom"]] == ["custom_rebot.onnx"]

    resolved = resolve_wakeword_model_specs(
        ["hey_jarvis", "custom_rebot.onnx"], models_dir, auto_download=False
    )
    assert [name for name, _ in resolved] == ["hey_jarvis", "custom_rebot"]

    # Missing model raises when auto_download=False
    with pytest.raises(FileNotFoundError):
        resolve_wakeword_model_specs(["nonexistent_wake_model"], models_dir, auto_download=False)

    # Custom upload rejects path traversal, wrong extension, internal name, and corrupt ONNX
    with pytest.raises(ValueError, match="非法"):
        save_custom_wakeword_model(models_dir, "../evil.onnx", b"abc")
    with pytest.raises(ValueError, match=".onnx"):
        save_custom_wakeword_model(models_dir, "bad.tflite", b"abc")
    with pytest.raises(ValueError, match="内部特征"):
        save_custom_wakeword_model(models_dir, "melspectrogram.onnx", b"abc")
    with pytest.raises(ValueError, match="无效的 ONNX"):
        save_custom_wakeword_model(models_dir, "corrupt.onnx", b"not-a-valid-onnx-model")

    # Deleting custom model works; built-in/internal files are protected
    assert delete_custom_wakeword_model(models_dir, "custom_rebot.onnx") is True
    assert delete_custom_wakeword_model(models_dir, "custom_rebot.onnx") is False
    with pytest.raises(ValueError, match="不能删除"):
        delete_custom_wakeword_model(models_dir, "hey_jarvis_v0.1.onnx")


async def test_hardware_audio_controller_openwakeword_gating_and_doa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = asyncio.StreamReader()
    proc = SimpleNamespace(stdout=reader, returncode=0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    # Fake openWakeWord triggers ONLY on high amplitude >= 4000 (wake word),
    # while regular command speech uses amplitude 1500 (above VAD 450, below wake 4000).
    fake_oww = _FakeOwwModel(["hey_jarvis"], trigger_rms=3500.0)
    wake_provider = OpenWakeWordProvider(
        models=["hey_jarvis"],
        threshold=0.5,
        cooldown_sec=0.5,
        models_dir=tmp_path / "models",
        model_factory=lambda **kw: fake_oww,
    )

    doa_reader = Mock()
    doa_reader.read.return_value = ReSpeakerDoaReading(
        available=True,
        doa_deg=120,
        adjusted_doa_deg=135,
        speech_detected=True,
        firmware_version="1.0.5",
        vendor_id="0x2886",
        product_id="0x0024",
    )

    events: list[tuple[str, dict]] = []
    event_bus = Mock()
    event_bus.publish_threadsafe.side_effect = lambda topic, payload, **kw: events.append((topic, payload))

    turns_received: list[dict] = []
    turn_done = asyncio.Event()

    async def fake_turn(_runtime, *, audio_bytes, **kwargs):
        turns_received.append({"audio_bytes": audio_bytes, **kwargs})
        kwargs["on_reply"]("把杯子拿过来", "好的，正在抓取杯子。")
        turn_done.set()
        return {"woken": True, "transcript": "把杯子拿过来", "reply": "好的，正在抓取杯子。", "tts_chunks": []}

    cfg = VoiceConfig(
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        wake_word_enabled=True,
        wake_word_provider="openwakeword",
        wake_word_models=["hey_jarvis"],
        wake_word_threshold=0.5,
        wake_word_session_timeout_sec=10.0,
        wake_word_reply_enabled=False,
        doa_enabled=True,
        doa_poll_interval_sec=0.05,
    )
    pipeline = SimpleNamespace(config=cfg, wake_provider=wake_provider, process_voice_turn=fake_turn)
    hw = HardwareAudioController(event_bus, doa_reader=doa_reader)
    hw._listening = True
    loop_task = asyncio.create_task(hw._listen_loop(Mock(), pipeline, "", "", "live_oww"))

    try:
        silence = bytes(FRAME_BYTES)
        ambient_speech = _pcm_frame(1500, FRAME_BYTES // 2)  # above VAD, NOT a wake word
        wake_audio = _pcm_frame(4500, OWW_CHUNK_SAMPLES)  # triggers openWakeWord!

        # 1. Ambient speech WITHOUT wake word must NOT trigger STT/process_voice_turn or poll DoA
        reader.feed_data(ambient_speech * 16 + silence * 14)
        await asyncio.sleep(0.15)
        assert turns_received == []
        assert hw.status_snapshot()["state"] == "awaiting_wake"
        assert doa_reader.read.call_count == 0
        assert hw.status_snapshot()["doa"]["available"] is False

        # 2. Say wake word -> wakes up -> say command -> DoA is read once after listening finishes
        reader.feed_data(wake_audio + silence * 2 + ambient_speech * 16 + silence * 14)
        await asyncio.wait_for(turn_done.wait(), timeout=3.0)

        assert doa_reader.read.call_count == 1
        assert len(turns_received) == 1
        assert turns_received[0]["wake_verified"] is True
        assert turns_received[0]["wake_word"] == "hey_jarvis"
        assert turns_received[0]["doa_deg"] == 135

        wake_events = [p for topic, p in events if topic == "voice.wake_word_detected"]
        assert len(wake_events) == 1
        assert wake_events[0]["wake_word"] == "hey_jarvis"
        assert wake_events[0]["doa_deg"] is None

        doa_events = [p for topic, p in events if topic == "voice.doa_updated"]
        assert len(doa_events) == 1
        assert doa_events[0]["adjusted_doa_deg"] == 135

        snap = hw.status_snapshot()
        assert snap["doa"]["adjusted_doa_deg"] == 135
        assert snap["turns_count"] == 1
        assert snap["turn_history"][0]["doa_deg"] == 135
        assert snap["turn_history"][0]["wake_word"] == "hey_jarvis"
        assert snap["wake_word"]["last_wake_word"] == "hey_jarvis"
        assert snap["wake_word"]["last_wake_doa_deg"] is None
        assert snap["wake_word"]["wake_count"] == 1
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task


async def test_hardware_audio_controller_wake_reply_tts_caching_and_echo_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify chime generator produces a valid 16kHz mono WAV
    chime = generate_wake_chime_wav()
    assert chime[:4] == b"RIFF"
    with wave.open(io.BytesIO(chime), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2

    reader = asyncio.StreamReader()
    proc = SimpleNamespace(stdout=reader, returncode=0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    fake_oww = _FakeOwwModel(["hey_jarvis"], trigger_rms=3500.0)
    wake_provider = OpenWakeWordProvider(
        models=["hey_jarvis"],
        threshold=0.5,
        cooldown_sec=0.5,
        models_dir=tmp_path / "models",
        model_factory=lambda **kw: fake_oww,
    )

    synth_calls: list[str] = []

    async def fake_synthesize(text: str, *, strict: bool = False):
        synth_calls.append(text)
        chunk = TtsChunk(
            seq=0,
            audio_b64=base64.b64encode(b"fake-mp3-reply").decode("ascii"),
            mime_type="audio/mpeg",
            text_segment=text,
            is_final=True,
        )
        return [chunk], 12.0

    played_clips: list[tuple[bytes, str]] = []
    play_started = asyncio.Event()
    release_play = asyncio.Event()

    async def fake_play_audio(audio_bytes: bytes, *, mime_type: str = "audio/mpeg", **kwargs):
        played_clips.append((audio_bytes, mime_type))
        play_started.set()
        await release_play.wait()

    turns_received: list[dict] = []
    turn_done = asyncio.Event()

    async def fake_turn(_runtime, *, audio_bytes, **kwargs):
        turns_received.append({"audio_bytes": audio_bytes, **kwargs})
        kwargs["on_reply"]("帮我倒杯水", "好的。")
        turn_done.set()
        return {"woken": True, "transcript": "帮我倒杯水", "reply": "好的。", "tts_chunks": []}

    cfg = VoiceConfig(
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        tts_vendor="volcengine",
        tts_provider="volcengine_tts",
        tts_voice="zh_female_vv_uranus_bigtts",
        wake_word_enabled=True,
        wake_word_provider="openwakeword",
        wake_word_models=["hey_jarvis"],
        wake_word_threshold=0.5,
        wake_word_session_timeout_sec=10.0,
        wake_word_reply_enabled=True,
        wake_word_reply_text="我在，请说。",
        hardware_playback_enabled=True,
        playback_volume_percent=80,
        doa_enabled=False,
    )
    pipeline = SimpleNamespace(
        config=cfg,
        wake_provider=wake_provider,
        synthesize_chunks=fake_synthesize,
        process_voice_turn=fake_turn,
    )
    hw = HardwareAudioController(Mock())
    monkeypatch.setattr(hw, "play_audio_bytes", fake_play_audio)
    hw._listening = True
    loop_task = asyncio.create_task(hw._listen_loop(Mock(), pipeline, "", "", "live_reply"))

    try:
        silence = bytes(FRAME_BYTES)
        echo_speech = _pcm_frame(1600, FRAME_BYTES // 2)
        wake_audio = _pcm_frame(4500, OWW_CHUNK_SAMPLES)

        # Trigger wake word (pad to >= 3 * 960B frames so 2560B openWakeWord chunk completes)
        reader.feed_data(wake_audio + silence)
        await asyncio.wait_for(play_started.wait(), timeout=2.0)

        assert hw.status_snapshot()["state"] == "woken"
        assert hw.status_snapshot()["wake_word"]["wake_count"] == 1
        assert hw.status_snapshot()["wake_word"]["last_wake_reply"] == "我在，请说。"
        assert played_clips == [(b"fake-mp3-reply", "audio/mpeg")]
        assert synth_calls == ["我在，请说。"]  # Pre-warmed / cached once

        # Loud speaker echo arriving WHILE wake reply plays must be drained & ignored (NOT sent to STT)
        reader.feed_data(echo_speech * 16 + silence * 14)
        await asyncio.sleep(0.05)
        assert turns_received == []

        # Finish wake reply + wait past 180ms echo guard -> enters 'listening' and accepts user command
        release_play.set()
        await asyncio.sleep(0.25)
        assert hw.status_snapshot()["state"] == "listening"
        assert turns_received == []

        reader.feed_data(echo_speech * 16 + silence * 14)
        await asyncio.wait_for(turn_done.wait(), timeout=2.0)
        assert len(turns_received) == 1
        assert turns_received[0]["wake_verified"] is True
        assert turns_received[0]["wake_word"] == "hey_jarvis"
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task


async def test_wake_session_window_resets_after_reply_playback_and_expires_on_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = asyncio.StreamReader()
    proc = SimpleNamespace(stdout=reader, returncode=0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    fake_oww = _FakeOwwModel(["hey_jarvis"], trigger_rms=3500.0)
    wake_provider = OpenWakeWordProvider(
        models=["hey_jarvis"],
        threshold=0.5,
        cooldown_sec=0.5,
        models_dir=tmp_path / "models",
        model_factory=lambda **kw: fake_oww,
    )

    turns_received: list[dict] = []
    turn1_done = asyncio.Event()
    turn2_done = asyncio.Event()

    async def fake_turn(_runtime, *, audio_bytes, **kwargs):
        idx = len(turns_received) + 1
        turns_received.append({"idx": idx, **kwargs})
        kwargs["on_reply"](f"问题{idx}", f"回答{idx}")
        return {
            "woken": True,
            "transcript": f"问题{idx}",
            "reply": f"回答{idx}",
            "tts_chunks": [
                {
                    "seq": 0,
                    "audio_b64": base64.b64encode(generate_wake_chime_wav()).decode("ascii"),
                    "mime_type": "audio/wav",
                    "text_segment": f"回答{idx}",
                    "is_final": True,
                }
            ],
        }

    async def fake_play_tts(chunks, **kwargs):
        await asyncio.sleep(0.05)
        if len(turns_received) == 1:
            turn1_done.set()
        elif len(turns_received) == 2:
            turn2_done.set()

    cfg = VoiceConfig(
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        wake_word_enabled=True,
        wake_word_provider="openwakeword",
        wake_word_models=["hey_jarvis"],
        wake_word_threshold=0.5,
        wake_word_session_timeout_sec=2.0,
        wake_word_reply_enabled=False,
        hardware_playback_enabled=True,
        playback_volume_percent=80,
        doa_enabled=False,
    )
    pipeline = SimpleNamespace(config=cfg, wake_provider=wake_provider, process_voice_turn=fake_turn)
    hw = HardwareAudioController(Mock())
    monkeypatch.setattr(hw, "play_tts_chunks", fake_play_tts)
    hw._listening = True
    loop_task = asyncio.create_task(hw._listen_loop(Mock(), pipeline, "", "", "multi_turn_wake"))

    try:
        silence = bytes(FRAME_BYTES)
        cmd_speech = _pcm_frame(1500, FRAME_BYTES // 2)
        wake_audio = _pcm_frame(4500, OWW_CHUNK_SAMPLES)

        # 1. Wake word + Turn 1
        reader.feed_data(wake_audio + silence * 2 + cmd_speech * 16 + silence * 14)
        await asyncio.wait_for(turn1_done.wait(), timeout=2.5)
        await asyncio.sleep(0.05)

        # After reply finishes playing, device MUST reset awake window and stay in 'listening'
        snap1 = hw.status_snapshot()
        assert snap1["state"] == "listening"
        assert snap1["wake_word"]["awake"] is True
        assert snap1["wake_word"]["awake_remaining_sec"] > 0.5

        # 2. Wait past 150ms echo guard, then speak Turn 2 WITHOUT repeating wake word
        await asyncio.sleep(0.2)
        reader.feed_data(cmd_speech * 16 + silence * 14)
        await asyncio.wait_for(turn2_done.wait(), timeout=2.5)
        assert len(turns_received) == 2
        assert turns_received[1]["wake_verified"] is True

        # 3. Expire the awake window -> feeding silence returns cleanly to 'awaiting_wake'
        await asyncio.sleep(0.2)
        hw._awake_until_mono = time.monotonic() - 0.1
        reader.feed_data(silence * 4)
        for _ in range(30):
            await asyncio.sleep(0.02)
            if hw.status_snapshot()["state"] == "awaiting_wake":
                break
        assert hw.status_snapshot()["state"] == "awaiting_wake"
        assert hw.status_snapshot()["wake_word"]["awake"] is False
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task


async def test_hardware_audio_controller_doa_updates_only_after_listening_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader = asyncio.StreamReader()
    proc = SimpleNamespace(stdout=reader, returncode=0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    # Simulate XVF3800 returning latched DoA angle after end-of-utterance silence (speech_detected=False)
    readings = [
        ReSpeakerDoaReading(
            available=True,
            doa_deg=80,
            adjusted_doa_deg=90,
            speech_detected=False,
            firmware_version="1.0.5",
            vendor_id="0x2886",
            product_id="0x0024",
        ),
        ReSpeakerDoaReading(
            available=True,
            doa_deg=235,
            adjusted_doa_deg=245,
            speech_detected=False,
            firmware_version="1.0.5",
            vendor_id="0x2886",
            product_id="0x0024",
        ),
    ]
    doa_reader = Mock()
    doa_reader.read.side_effect = readings

    events: list[tuple[str, dict]] = []
    event_bus = Mock()
    event_bus.publish_threadsafe.side_effect = lambda topic, payload, **kw: events.append((topic, payload))

    turns_received: list[dict] = []
    turn_events = [asyncio.Event(), asyncio.Event(), asyncio.Event()]

    async def fake_turn(_runtime, *, audio_bytes, **kwargs):
        idx = len(turns_received)
        turns_received.append({"idx": idx + 1, "audio_bytes": audio_bytes, **kwargs})
        kwargs["on_reply"](f"指令{idx + 1}", f"收到{idx + 1}")
        if idx < len(turn_events):
            turn_events[idx].set()
        return {"woken": True, "transcript": f"指令{idx + 1}", "reply": f"收到{idx + 1}", "tts_chunks": []}

    cfg = VoiceConfig(
        vad_provider="energy_vad",
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        wake_word_enabled=False,
        doa_enabled=True,
        doa_poll_interval_sec=0.05,
    )
    pipeline = SimpleNamespace(config=cfg, wake_provider=None, process_voice_turn=fake_turn)
    hw = HardwareAudioController(event_bus, doa_reader=doa_reader)
    hw._listening = True
    loop_task = asyncio.create_task(hw._listen_loop(Mock(), pipeline, "", "", "live_doa_post_listen"))

    try:
        silence = bytes(FRAME_BYTES)
        speech = _pcm_frame(1500, FRAME_BYTES // 2)

        # 1. Idle silence must NOT poll or update DoA
        reader.feed_data(silence * 15)
        await asyncio.sleep(0.15)
        assert doa_reader.read.call_count == 0
        assert hw.status_snapshot()["doa"]["available"] is False

        # 2. Mid-speech (before listening ends) must NOT poll or update DoA yet
        reader.feed_data(speech * 16)
        await asyncio.sleep(0.12)
        assert hw.status_snapshot()["state"] == "speech_detected"
        assert doa_reader.read.call_count == 0

        # 3. Trailing silence ends Turn 1 listening -> DoA updates once to 90 deg
        reader.feed_data(silence * 14)
        await asyncio.wait_for(turn_events[0].wait(), timeout=2.5)
        assert doa_reader.read.call_count == 1
        assert turns_received[0]["doa_deg"] == 90
        assert hw.status_snapshot()["doa"]["adjusted_doa_deg"] == 90

        # 4. Subsequent idle silence must NOT trigger extra DoA reads
        reader.feed_data(silence * 15)
        await asyncio.sleep(0.15)
        assert doa_reader.read.call_count == 1

        # 5. Turn 2 completes listening -> DoA updates once more to 245 deg
        reader.feed_data(speech * 16 + silence * 14)
        await asyncio.wait_for(turn_events[1].wait(), timeout=2.5)
        assert doa_reader.read.call_count == 2
        assert turns_received[1]["doa_deg"] == 245
        assert hw.status_snapshot()["doa"]["adjusted_doa_deg"] == 245

        doa_events = [p for topic, p in events if topic == "voice.doa_updated"]
        assert [e["adjusted_doa_deg"] for e in doa_events] == [90, 245]

        # 6. Disabling doa_enabled skips reading on Turn 3 and passes doa_deg=None
        pipeline.config = cfg.model_copy(update={"doa_enabled": False})
        reader.feed_data(speech * 16 + silence * 14)
        await asyncio.wait_for(turn_events[2].wait(), timeout=2.5)
        assert doa_reader.read.call_count == 2
        assert turns_received[2]["doa_deg"] is None
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task

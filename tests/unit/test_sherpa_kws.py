"""Unit tests for Sherpa-ONNX bilingual (zh/en) KWS wake-word provider and stereo channel extraction."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from rebot_agent.core.config import VoiceConfig
from rebot_agent.voice.audio_io import (
    FRAME_BYTES,
    HardwareAudioController,
    extract_channel_pcm16,
    pcm_to_wav_bytes,
)
from rebot_agent.voice.sherpa_kws import (
    SHERPA_KWS_CHUNK_SAMPLES,
    SherpaKwsWakeWordProvider,
    compile_sherpa_keywords,
    find_sherpa_kws_artifacts,
)


class _FakeSherpaStream:
    def __init__(self) -> None:
        self.samples: list[np.ndarray] = []
        self.finished = False
        self.ready = False
        self.hit = ""

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        assert sample_rate == 16000
        arr = np.asarray(samples, dtype=np.float32)
        self.samples.append(arr)
        self.ready = True

    def input_finished(self) -> None:
        self.finished = True


class _FakeSherpaSpotter:
    """Deterministic offline stand-in for sherpa_onnx.KeywordSpotter."""

    def __init__(self, *, trigger_rms: float = 0.08, hit_label: str = "你好MOSS") -> None:
        self.trigger_rms = trigger_rms
        self.hit_label = hit_label
        self.decode_calls = 0
        self.reset_calls = 0

    def create_stream(self) -> _FakeSherpaStream:
        return _FakeSherpaStream()

    def is_ready(self, stream: _FakeSherpaStream) -> bool:
        return stream.ready

    def decode_stream(self, stream: _FakeSherpaStream) -> None:
        self.decode_calls += 1
        stream.ready = False
        if not stream.samples:
            return
        last = stream.samples[-1]
        rms = float(np.sqrt(np.mean(last**2))) if len(last) else 0.0
        if rms >= self.trigger_rms:
            stream.hit = self.hit_label

    def get_result(self, stream: _FakeSherpaStream) -> str:
        return stream.hit

    def reset_stream(self, stream: _FakeSherpaStream) -> None:
        self.reset_calls += 1
        stream.samples.clear()
        stream.hit = ""
        stream.ready = False


def _pcm_frame(amplitude: int, n_samples: int) -> bytes:
    return np.full(n_samples, amplitude, dtype=np.int16).tobytes()


def test_compile_sherpa_keywords_bilingual_sandhi_and_raw_passthrough(tmp_path: Path) -> None:
    tokens_path = tmp_path / "tokens.txt"
    tokens_path.write_text(
        "\n".join(
            f"{tok} {i}"
            for i, tok in enumerate(
                [
                    "<blk>",
                    "n",
                    "í",
                    "ǐ",
                    "h",
                    "ǎo",
                    "āi",
                    "m",
                    "ò",
                    "ō",
                    "s",
                    "ī",
                    "HH",
                    "AH0",
                    "EH0",
                    "L",
                    "OW1",
                    "EY1",
                    "M",
                    "AO1",
                    "AA1",
                    "S",
                ]
            )
        ),
        encoding="utf-8",
    )
    en_phone_path = tmp_path / "en.phone"
    en_phone_path.write_text(
        "HELLO HH AH0 L OW1\nHEY HH EY1\nMOSS M AO1 S\n",
        encoding="utf-8",
    )

    compiled, skipped = compile_sherpa_keywords(
        [
            "你好MOSS",
            "Hello MOSS",
            "Hey MOSS :1.6 #0.25",
            "嗨MOSS",
            "n ǐ h ǎo M AO1 S :2.0 #0.18 @CustomMoss",
            "UNKNOWNWORD",
        ],
        tokens_path=tokens_path,
        en_phone_path=en_phone_path,
        default_boost=1.8,
        default_threshold=0.22,
    )

    lines = [line for line in compiled.splitlines() if line.strip()]
    assert skipped == ["UNKNOWNWORD"]
    # Mandarin 3rd-tone sandhi emits both n ǐ h ǎo and n í h ǎo
    assert any("n ǐ h ǎo M AO1 S :1.80 #0.22 @你好MOSS" == line for line in lines)
    assert any("n í h ǎo M AO1 S :1.80 #0.22 @你好MOSS" == line for line in lines)
    # American AA1 variant & Chinese-accented MOSS variant included
    assert any("n ǐ h ǎo M AA1 S :1.80 #0.22 @你好MOSS" == line for line in lines)
    assert any("n ǐ h ǎo m ò s ī :1.80 #0.22 @你好MOSS" == line for line in lines)
    # Hello / Hey / 嗨 variants & inline modifiers preserved
    assert any("HH AH0 L OW1 M AO1 S :1.80 #0.22 @Hello_MOSS" == line for line in lines)
    assert any("HH EY1 M AO1 S :1.6 #0.25 @Hey_MOSS" == line for line in lines)
    assert any("h āi M AO1 S :1.80 #0.22 @嗨MOSS" == line for line in lines)
    # Raw pre-tokenized line passed through cleanly
    assert "n ǐ h ǎo M AO1 S :2.0 #0.18 @CustomMoss" in lines
    # No comment lines (sherpa-onnx parses leading '#' as float threshold)
    assert all(not line.startswith("#") for line in lines)


def test_sherpa_kws_streaming_detection_cooldown_and_clip(tmp_path: Path) -> None:
    fake = _FakeSherpaSpotter(trigger_rms=0.08, hit_label="你好MOSS")
    provider = SherpaKwsWakeWordProvider(
        keywords=["你好MOSS", "Hey MOSS"],
        keywords_score=1.8,
        keywords_threshold=0.22,
        cooldown_sec=1.5,
        models_dir=tmp_path / "sherpa_kws",
        spotter_factory=lambda **kw: fake,
    )
    assert provider.name == "sherpa_kws"
    assert provider.supports_audio_stream is True

    # Quiet chunk (< trigger_rms) -> no hit
    quiet = provider.detect_audio_chunk(_pcm_frame(400, SHERPA_KWS_CHUNK_SAMPLES))
    assert quiet.detected is False
    assert fake.decode_calls == 1

    # Loud chunk (>= trigger_rms) -> hit + reset
    hit = provider.detect_audio_chunk(_pcm_frame(5000, SHERPA_KWS_CHUNK_SAMPLES))
    assert hit.detected is True
    assert hit.model_name == "你好MOSS"
    assert hit.score == pytest.approx(1.0)
    assert fake.reset_calls == 1

    # Cooldown suppresses immediate repeat trigger
    cool = provider.detect_audio_chunk(_pcm_frame(5000, SHERPA_KWS_CHUNK_SAMPLES))
    assert cool.detected is False

    # After cooldown expires, triggers again
    provider._last_trigger_mono = time.monotonic() - 2.0
    hit2 = provider.detect_audio_chunk(_pcm_frame(5000, SHERPA_KWS_CHUNK_SAMPLES))
    assert hit2.detected is True

    # Standalone WAV clip detection uses a fresh stream and detects cleanly
    wav = pcm_to_wav_bytes(_pcm_frame(5000, SHERPA_KWS_CHUNK_SAMPLES * 2))
    clip_hit = provider.detect_audio_clip(wav)
    assert clip_hit.detected is True
    assert clip_hit.model_name == "你好MOSS"


def test_find_sherpa_kws_artifacts_prefers_int8_or_fp32(tmp_path: Path) -> None:
    mdir = tmp_path / "model"
    mdir.mkdir()
    for fname in (
        "tokens.txt",
        "encoder-chunk-16.int8.onnx",
        "encoder-chunk-16.onnx",
        "decoder-chunk-16.onnx",
        "joiner-chunk-16.int8.onnx",
        "joiner-chunk-16.onnx",
        "en.phone",
    ):
        (mdir / fname).write_bytes(b"stub")

    art_int8 = find_sherpa_kws_artifacts(mdir, use_int8=True)
    assert art_int8 is not None
    assert art_int8["encoder"].name == "encoder-chunk-16.int8.onnx"
    assert art_int8["joiner"].name == "joiner-chunk-16.int8.onnx"
    assert "en_phone" in art_int8

    art_fp32 = find_sherpa_kws_artifacts(mdir, use_int8=False)
    assert art_fp32 is not None
    assert art_fp32["encoder"].name == "encoder-chunk-16.onnx"
    assert art_fp32["joiner"].name == "joiner-chunk-16.onnx"


def test_extract_channel_pcm16_separates_left_and_right() -> None:
    stereo = np.column_stack(
        [
            np.array([1000, 2000, 3000, 4000], dtype=np.int16),
            np.array([-500, -600, -700, -800], dtype=np.int16),
        ]
    ).tobytes()

    left = np.frombuffer(extract_channel_pcm16(stereo, "left"), dtype=np.int16)
    right = np.frombuffer(extract_channel_pcm16(stereo, "right"), dtype=np.int16)
    assert list(left) == [1000, 2000, 3000, 4000]
    assert list(right) == [-500, -600, -700, -800]


@pytest.mark.asyncio
async def test_hardware_audio_controller_sherpa_kws_gating_with_left_channel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HardwareAudioController gates with sherpa_kws and extracts stereo left channel."""
    fake_spotter = _FakeSherpaSpotter(trigger_rms=0.08, hit_label="Hey_MOSS")
    wake_provider = SherpaKwsWakeWordProvider(
        keywords=["Hey MOSS"],
        cooldown_sec=0.5,
        models_dir=tmp_path / "sherpa_kws",
        spotter_factory=lambda **kw: fake_spotter,
    )

    events: list[tuple[str, dict]] = []

    class _FakeBus:
        def publish_threadsafe(self, topic: str, payload: dict, **kwargs) -> None:
            events.append((topic, payload))

        def subscribe(self, topic: str, handler):
            return lambda: None

    cfg = VoiceConfig(
        vad_provider="energy_vad",
        vad_rms_threshold=300.0,
        vad_silence_sec=0.3,
        wake_word_enabled=True,
        wake_word_provider="sherpa_kws",
        wake_word_reply_enabled=False,
        audio_input_channel="left",
        hardware_playback_enabled=False,
        doa_enabled=False,
    )
    voice_pipeline = SimpleNamespace(
        config=cfg,
        vad_provider=None,
        wake_provider=wake_provider,
        supports_live_stt=False,
        process_voice_turn=AsyncMock(return_value={"woken": True, "transcript": "test", "reply": "ok", "tts_chunks": []}),
    )

    # Interleaved stereo: Left=5000 (loud -> triggers wake), Right=10 (silent)
    n_samples = FRAME_BYTES // 2
    loud_left_stereo = np.column_stack(
        [
            np.full(n_samples, 5000, dtype=np.int16),
            np.full(n_samples, 10, dtype=np.int16),
        ]
    ).tobytes()
    # 4 frames (120ms > 80ms chunk) then EOF
    stream_bytes = loud_left_stereo * 4

    class _FakeStdout:
        def __init__(self, data: bytes) -> None:
            self._buf = bytearray(data)

        async def readexactly(self, n: int) -> bytes:
            if len(self._buf) < n:
                raise asyncio.IncompleteReadError(bytes(self._buf), n)
            out = bytes(self._buf[:n])
            del self._buf[:n]
            return out

    captured_cmds: list[tuple[str, ...]] = []

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = _FakeStdout(stream_bytes)
            self.stderr = _FakeStdout(b"")
            self.returncode = 0

        def terminate(self) -> None:
            pass

        async def wait(self) -> int:
            return 0

    async def _fake_exec(*cmd, **kwargs):
        captured_cmds.append(tuple(str(c) for c in cmd))
        return _FakeProc()

    monkeypatch.setattr("asyncio.create_subprocess_exec", _fake_exec)
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        "rebot_agent.voice.audio_io.list_audio_devices",
        lambda: {
            "supported": True,
            "inputs": [{"name": "mock_respeaker_in", "label": "ReSpeaker", "is_respeaker": True}],
            "outputs": [{"name": "mock_respeaker_out", "label": "ReSpeaker", "is_respeaker": True}],
            "recommended_input": "mock_respeaker_in",
            "recommended_output": "mock_respeaker_out",
        },
    )

    ctrl = HardwareAudioController(_FakeBus())
    snap = await ctrl.start_listening(SimpleNamespace(), voice_pipeline, session_id="test_sherpa")
    assert snap["input_channel"] == "left"
    assert snap["wake_word"]["mode"] == "sherpa_kws"

    assert ctrl._listen_task is not None
    await asyncio.wait_for(ctrl._listen_task, timeout=3.0)

    # parecord was invoked in stereo (--channels=2) for left channel extraction
    assert captured_cmds and "--channels=2" in captured_cmds[0]
    wake_events = [p for t, p in events if t == "voice.wake_word_detected"]
    assert len(wake_events) == 1
    assert wake_events[0]["wake_word"] == "Hey_MOSS"

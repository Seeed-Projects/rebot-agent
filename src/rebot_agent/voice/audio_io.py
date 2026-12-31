"""Hardware audio I/O controller for ReSpeaker XVF3800 & Linux PulseAudio/PipeWire."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import logging
import math
import os
import re
import shutil
import struct
import subprocess
import time
import wave
from collections import deque
from typing import TYPE_CHECKING, Any

from rebot_agent.core.stop_keywords import classify_stop_intent
from rebot_agent.voice.audio_focus import (
    PAPLAY_CLIENT_NAME,
    PAPLAY_STREAM_NAME,
    AudioFocusManager,
)
from rebot_agent.voice.providers import pcm16_rms
from rebot_agent.voice.respeaker_doa import ReSpeakerDoaReader, ReSpeakerDoaReading
from rebot_agent.voice.wakeword import OWW_CHUNK_BYTES

if TYPE_CHECKING:
    from rebot_agent.core.config import VoiceConfig
    from rebot_agent.core.event_bus import EventBus
    from rebot_agent.core.runtime import AgentRuntime
    from rebot_agent.voice.base import LiveSttSession
    from rebot_agent.voice.pipeline import VoicePipeline

logger = logging.getLogger("rebot_agent.voice.audio_io")

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit s16le
FRAME_MS = 30
FRAME_BYTES = int(SAMPLE_RATE * SAMPLE_WIDTH * FRAME_MS / 1000)  # 960 bytes
ACOUSTIC_WAKE_PROVIDERS = ("openwakeword", "sherpa_kws", "livekit_kws")


def _c_env() -> dict[str, str]:
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    return env


def pcm_to_wav_bytes(pcm_bytes: bytes, *, rate: int = SAMPLE_RATE, channels: int = CHANNELS) -> bytes:
    """Wrap raw 16-bit signed LE PCM bytes into a standard WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def extract_channel_pcm16(stereo_pcm: bytes, channel: str) -> bytes:
    """Extract left (ch0) or right (ch1) mono int16 PCM from interleaved stereo s16le bytes."""
    ch = (channel or "mono").strip().lower()
    if ch not in ("left", "right") or len(stereo_pcm) < 4:
        return stereo_pcm
    usable = (len(stereo_pcm) // 4) * 4
    samples = memoryview(stereo_pcm[:usable]).cast("h")
    offset = 0 if ch == "left" else 1
    return samples[offset::2].tobytes()


def generate_wake_chime_wav(rate: int = SAMPLE_RATE) -> bytes:
    """Generate a crisp, pleasant ascending two-tone chime WAV for local wake confirmation."""
    pcm = bytearray()
    notes: list[tuple[float, float]] = [(587.33, 0.085), (0.0, 0.025), (880.0, 0.13)]
    for freq_hz, dur_sec in notes:
        n_samples = max(1, int(rate * dur_sec))
        if freq_hz <= 0.0:
            pcm.extend(bytes(n_samples * 2))
            continue
        fade = max(1, min(n_samples // 4, int(rate * 0.015)))
        for i in range(n_samples):
            env = 1.0
            if i < fade:
                env = i / fade
            elif i >= n_samples - fade:
                env = max(0.0, (n_samples - 1 - i) / fade)
            sample = int(9000 * env * math.sin(2.0 * math.pi * freq_hz * i / rate))
            pcm.extend(struct.pack("<h", sample))
    return pcm_to_wav_bytes(bytes(pcm), rate=rate, channels=1)


def _parse_pactl_blocks(raw: str, *, exclude_monitors: bool = False) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    cur: dict[str, str] = {}
    for line in raw.splitlines():
        s = line.strip()
        if s.startswith("Source #") or s.startswith("Sink #"):
            if cur.get("name"):
                devices.append(_finalize_device(cur))
            cur = {}
        elif s.startswith("Name:"):
            cur["name"] = s.split("Name:", 1)[1].strip()
        elif s.startswith("Description:"):
            cur["description"] = s.split("Description:", 1)[1].strip()
        elif s.startswith("State:"):
            cur["state"] = s.split("State:", 1)[1].strip()
    if cur.get("name"):
        devices.append(_finalize_device(cur))
    if exclude_monitors:
        devices = [d for d in devices if not str(d["name"]).endswith(".monitor")]
    return devices


def _finalize_device(cur: dict[str, str]) -> dict[str, Any]:
    name = cur.get("name", "")
    desc = cur.get("description", name)
    combined = f"{name} {desc}".lower()
    is_respeaker = any(k in combined for k in ("respeaker", "xvf3800", "seeed"))
    return {
        "name": name,
        "label": desc,
        "state": cur.get("state", "UNKNOWN"),
        "is_respeaker": is_respeaker,
    }


def list_audio_devices() -> dict[str, Any]:
    """Enumerate PulseAudio/PipeWire capture mics & playback speakers, highlighting ReSpeaker."""
    has_pactl = shutil.which("pactl") is not None
    has_parecord = shutil.which("parecord") is not None
    has_paplay = shutil.which("paplay") is not None
    has_ffmpeg = shutil.which("ffmpeg") is not None

    inputs: list[dict[str, Any]] = []
    outputs: list[dict[str, Any]] = []
    if has_pactl:
        try:
            src_out = subprocess.check_output(
                ["pactl", "list", "sources"], env=_c_env(), text=True, timeout=3.0
            )
            inputs = _parse_pactl_blocks(src_out, exclude_monitors=True)
        except Exception as exc:
            logger.debug("pactl list sources failed: %s", exc)
        try:
            snk_out = subprocess.check_output(
                ["pactl", "list", "sinks"], env=_c_env(), text=True, timeout=3.0
            )
            outputs = _parse_pactl_blocks(snk_out, exclude_monitors=False)
        except Exception as exc:
            logger.debug("pactl list sinks failed: %s", exc)

    # Sort ReSpeaker devices to the very top for instant discoverability
    inputs.sort(key=lambda d: (0 if d["is_respeaker"] else 1, d["label"]))
    outputs.sort(key=lambda d: (0 if d["is_respeaker"] else 1, d["label"]))

    respeaker_in = next((d for d in inputs if d["is_respeaker"]), None)
    respeaker_out = next((d for d in outputs if d["is_respeaker"]), None)

    return {
        "supported": has_parecord and has_paplay,
        "tools": {
            "pactl": has_pactl,
            "parecord": has_parecord,
            "paplay": has_paplay,
            "ffmpeg": has_ffmpeg,
        },
        "respeaker_detected": respeaker_in is not None,
        "recommended_input": respeaker_in["name"] if respeaker_in else (inputs[0]["name"] if inputs else ""),
        "recommended_output": respeaker_out["name"] if respeaker_out else (outputs[0]["name"] if outputs else ""),
        "inputs": inputs,
        "outputs": outputs,
    }


def _parse_pcm_rate(mime_type: str, default: int = 24000) -> int:
    match = re.search(r"rate\s*=\s*(\d+)", mime_type, flags=re.IGNORECASE)
    return int(match.group(1)) if match else default


class StreamingAudioPlayer:
    """Zero-buffering async audio player streaming PCM/WAV/MP3 chunks straight into paplay."""

    def __init__(self, *, output_device: str = "", volume_percent: int = 100) -> None:
        self._output_device = output_device
        self._volume_percent = max(0, min(100, int(volume_percent)))
        self._mode: str | None = None  # "pcm" | "mp3"
        self._play_proc: asyncio.subprocess.Process | None = None
        self._ffmpeg_proc: asyncio.subprocess.Process | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._odd_byte: bytes = b""
        self._stopped = False
        self._started = False

    @property
    def active(self) -> bool:
        return self._started and not self._stopped

    async def _start_pcm(self, *, rate: int = 24000, channels: int = 1) -> None:
        if shutil.which("paplay") is None:
            raise RuntimeError("未找到系统播放工具 paplay（pulseaudio-utils）。")
        cmd = [
            "paplay",
            f"--client-name={PAPLAY_CLIENT_NAME}",
            f"--stream-name={PAPLAY_STREAM_NAME}",
            f"--volume={round(65536 * self._volume_percent / 100)}",
            "--latency-msec=40",
            "--raw",
            "--format=s16le",
            f"--rate={rate}",
            f"--channels={channels}",
        ]
        if self._output_device:
            cmd.append(f"--device={self._output_device}")
        self._play_proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._writer = self._play_proc.stdin
        self._mode = "pcm"
        self._started = True

    async def _start_mp3(self) -> None:
        if shutil.which("paplay") is None:
            raise RuntimeError("未找到系统播放工具 paplay（pulseaudio-utils）。")
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("播放流式 MP3 需要系统工具 ffmpeg。")
        play_cmd = [
            "paplay",
            f"--client-name={PAPLAY_CLIENT_NAME}",
            f"--stream-name={PAPLAY_STREAM_NAME}",
            f"--volume={round(65536 * self._volume_percent / 100)}",
            "--latency-msec=40",
            "--raw",
            "--format=s16le",
            "--rate=24000",
            "--channels=1",
        ]
        if self._output_device:
            play_cmd.append(f"--device={self._output_device}")
        r_fd, w_fd = os.pipe()
        try:
            self._ffmpeg_proc = await asyncio.create_subprocess_exec(
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "mp3",
                "-i",
                "pipe:0",
                "-f",
                "s16le",
                "-ar",
                "24000",
                "-ac",
                "1",
                "pipe:1",
                stdin=asyncio.subprocess.PIPE,
                stdout=w_fd,
                stderr=asyncio.subprocess.PIPE,
            )
            self._play_proc = await asyncio.create_subprocess_exec(
                *play_cmd,
                stdin=r_fd,
                stderr=asyncio.subprocess.PIPE,
            )
        finally:
            os.close(r_fd)
            os.close(w_fd)
        self._writer = self._ffmpeg_proc.stdin
        self._mode = "mp3"
        self._started = True

    async def write(self, data: bytes, mime_type: str) -> None:
        if self._stopped or not data:
            return
        mt = mime_type.lower()
        payload = data
        if "wav" in mt:
            rate = 16000
            channels = 1
            if data[:4] == b"RIFF" and len(data) >= 44:
                with wave.open(io.BytesIO(data), "rb") as wf:
                    rate = wf.getframerate()
                    channels = wf.getnchannels()
                    payload = wf.readframes(wf.getnframes())
            if not self._started:
                await self._start_pcm(rate=rate, channels=channels)
        elif "pcm" in mt:
            if not self._started:
                await self._start_pcm(rate=_parse_pcm_rate(mt, 24000), channels=1)
        else:
            if not self._started:
                await self._start_mp3()

        if self._stopped or self._writer is None:
            return

        if self._mode == "pcm":
            if self._odd_byte:
                payload = self._odd_byte + payload
                self._odd_byte = b""
            if len(payload) % 2 == 1:
                self._odd_byte = payload[-1:]
                payload = payload[:-1]
            if not payload:
                return

        try:
            self._writer.write(payload)
            await self._writer.drain()
        except (BrokenPipeError, ConnectionResetError, OSError):
            if not self._stopped:
                logger.debug("Streaming audio writer pipe closed early.")

    async def finish(self) -> None:
        if not self._started:
            return
        if self._writer is not None:
            with contextlib.suppress(Exception):
                self._writer.close()
            self._writer = None
        for proc in (self._ffmpeg_proc, self._play_proc):
            if proc is not None and proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=30.0)
                except TimeoutError:
                    with contextlib.suppress(Exception):
                        proc.kill()
                        await proc.wait()
        self._ffmpeg_proc = None
        self._play_proc = None
        self._started = False

    def stop(self) -> bool:
        """Synchronously terminate active streaming playback (safe to call on barge-in)."""
        self._stopped = True
        stopped = False
        if self._writer is not None:
            with contextlib.suppress(Exception):
                self._writer.close()
            self._writer = None
        for attr in ("_play_proc", "_ffmpeg_proc"):
            proc = getattr(self, attr)
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(Exception):
                    proc.terminate()
                stopped = True
            setattr(self, attr, None)
        self._started = False
        return stopped


class HardwareAudioController:
    """Manages ReSpeaker XVF3800 continuous microphone capture, local wake-word, DoA, VAD, and playback."""

    def __init__(
        self,
        event_bus: EventBus,
        *,
        doa_reader: ReSpeakerDoaReader | None = None,
        audio_focus: AudioFocusManager | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._doa_reader = doa_reader or ReSpeakerDoaReader()
        self._audio_focus = audio_focus or AudioFocusManager(event_bus=event_bus)
        self._listen_task: asyncio.Task[None] | None = None
        self._record_proc: asyncio.subprocess.Process | None = None
        self._play_proc: subprocess.Popen[bytes] | None = None
        self._ffmpeg_proc: subprocess.Popen[bytes] | None = None
        self._stream_player: StreamingAudioPlayer | None = None

        self._listening: bool = False
        # idle | awaiting_wake | listening | speech_detected | processing | speaking | error
        self._state: str = "idle"
        self._session_id: str = "respeaker_live"
        self._active_input: str = ""
        self._active_input_channel: str = "mono"
        self._active_output: str = ""
        self._current_rms: float = 0.0
        self._peak_rms: float = 0.0
        self._vad_mode: str = "silero_vad"
        self._vad_version: str = ""
        self._current_vad_prob: float = 0.0
        self._peak_vad_prob: float = 0.0
        self._vad_error: str = ""
        self._last_transcript: str = ""
        self._last_reply: str = ""
        self._last_error: str = ""
        self._turn_history: deque[dict[str, Any]] = deque(maxlen=30)
        self._turns_count: int = 0
        self._updated_at: float = time.time()

        self._last_doa = ReSpeakerDoaReading()
        self._wake_mode: str = "off"
        self._awake_until_mono: float = 0.0
        self._wake_count: int = 0
        self._peak_wake_score: float = 0.0
        self._last_wake_word: str = ""
        self._last_wake_score: float = 0.0
        self._last_wake_scores: dict[str, float] = {}
        self._last_wake_at: float | None = None
        self._last_wake_doa_deg: int | None = None
        self._last_wake_reply: str = ""
        self._keep_awake_for_teaching: bool = False
        self._wake_reply_cache: dict[tuple[str, str, str, str, str], tuple[bytes, str]] = {}
        self._wake_reply_lock: asyncio.Lock | None = None
        self._teach_event_unsubs: list[Any] = [
            self._event_bus.subscribe("teaching.started", self._on_teaching_started_event),
            self._event_bus.subscribe("teaching.skill_saved", self._on_teaching_ended_event),
            self._event_bus.subscribe("teaching.cancelled", self._on_teaching_ended_event),
            self._event_bus.subscribe("safety.estop", self._on_teaching_ended_event),
            self._event_bus.subscribe("safety.fault_stop", self._on_teaching_ended_event),
        ]

    def _on_teaching_started_event(self, event: Any) -> None:
        payload = getattr(event, "payload", None) or {}
        if payload.get("keep_voice_awake", True):
            self._keep_awake_for_teaching = True
            self._awake_until_mono = max(self._awake_until_mono, time.monotonic() + 30.0)

    def _on_teaching_ended_event(self, _event: Any) -> None:
        if self._keep_awake_for_teaching:
            self._keep_awake_for_teaching = False
            # Leave a short natural follow-up window after teaching finishes so user can immediately test the skill
            self._awake_until_mono = max(self._awake_until_mono, time.monotonic() + 10.0)

    async def _prepare_wake_reply_audio(self, voice_pipeline: Any) -> tuple[bytes, str, str]:
        """Return (audio_bytes, mime_type, reply_label) for wake confirmation, cached for instant playback."""
        cfg = voice_pipeline.config
        text = str(getattr(cfg, "wake_word_reply_text", "") or "").strip()
        if not text or cfg.tts_provider == "mock_tts" or not hasattr(voice_pipeline, "synthesize_chunks"):
            return generate_wake_chime_wav(), "audio/wav", "提示音"

        cache_key = (
            str(cfg.tts_provider),
            str(cfg.tts_vendor),
            str(cfg.tts_model),
            str(cfg.tts_voice),
            text,
        )
        cached = self._wake_reply_cache.get(cache_key)
        if cached is not None:
            return cached[0], cached[1], text

        if self._wake_reply_lock is None:
            self._wake_reply_lock = asyncio.Lock()

        async with self._wake_reply_lock:
            cached = self._wake_reply_cache.get(cache_key)
            if cached is not None:
                return cached[0], cached[1], text
            try:
                if hasattr(voice_pipeline, "stream_tts_audio"):
                    raw_buf = bytearray()
                    mime_type = "audio/mpeg"

                    async def _collect_stream() -> None:
                        nonlocal mime_type
                        async for raw, ct in voice_pipeline.stream_tts_audio(
                            text, preferred_format="pcm", strict=True
                        ):
                            raw_buf.extend(raw)
                            mime_type = ct

                    await asyncio.wait_for(_collect_stream(), timeout=6.0)
                    if raw_buf:
                        if "pcm" in mime_type.lower():
                            rate = _parse_pcm_rate(mime_type, 24000)
                            wav = pcm_to_wav_bytes(bytes(raw_buf), rate=rate, channels=1)
                            result = (wav, "audio/wav")
                        else:
                            result = (bytes(raw_buf), mime_type)
                        self._wake_reply_cache[cache_key] = result
                        return result[0], result[1], text

                chunks, _ = await asyncio.wait_for(
                    voice_pipeline.synthesize_chunks(text, strict=True),
                    timeout=6.0,
                )
                combined = bytearray()
                mime_type = "audio/mpeg"
                for ch in chunks:
                    ch_dict = ch.model_dump() if hasattr(ch, "model_dump") else dict(ch)
                    b64 = ch_dict.get("audio_b64") or ""
                    if b64:
                        combined.extend(base64.b64decode(b64))
                        if ch_dict.get("mime_type"):
                            mime_type = str(ch_dict["mime_type"])
                if combined:
                    result = (bytes(combined), mime_type)
                    self._wake_reply_cache[cache_key] = result
                    return result[0], result[1], text
            except Exception as exc:
                logger.warning("Wake-word TTS synthesis failed (%s); falling back to chime.", exc)

        return generate_wake_chime_wav(), "audio/wav", "提示音"

    def close(self) -> None:
        """Release ReSpeaker USB DoA handle and stop any playback."""
        for unsub in self._teach_event_unsubs:
            with contextlib.suppress(Exception):
                unsub()
        self._teach_event_unsubs.clear()
        self.stop_playback()
        self._doa_reader.close()

    async def read_doa(
        self,
        *,
        cfg: VoiceConfig | None = None,
        include_azimuth: bool = False,
    ) -> ReSpeakerDoaReading:
        """Read current ReSpeaker XVF3800 DoA angle over USB without blocking the event loop."""
        vid = cfg.doa_usb_vid if cfg is not None else None
        pid = cfg.doa_usb_pid if cfg is not None else None
        offset = cfg.doa_angle_offset_deg if cfg is not None else None
        reading = await asyncio.to_thread(
            self._doa_reader.read,
            include_azimuth=include_azimuth,
            vid=vid,
            pid=pid,
            angle_offset_deg=offset,
        )
        self._last_doa = reading
        if reading.available:
            self._event_bus.publish_threadsafe(
                "voice.doa_updated", reading.model_dump(), source="respeaker_doa", priority=55
            )
        return reading

    def status_snapshot(self) -> dict[str, Any]:
        now_mono = time.monotonic()
        awake_remaining = max(0.0, self._awake_until_mono - now_mono)
        return {
            "listening": self._listening,
            "state": self._state,
            "session_id": self._session_id,
            "input_device": self._active_input,
            "input_channel": self._active_input_channel,
            "output_device": self._active_output,
            "current_rms": round(self._current_rms, 1),
            "peak_rms": round(self._peak_rms, 1),
            "vad": {
                "mode": self._vad_mode,
                "version": self._vad_version,
                "prob": round(self._current_vad_prob, 4),
                "peak_prob": round(self._peak_vad_prob, 4),
                "error": self._vad_error,
            },
            "last_transcript": self._last_transcript,
            "last_reply": self._last_reply,
            "last_error": self._last_error,
            "turns_count": self._turns_count,
            "turn_history": list(self._turn_history),
            "doa": self._last_doa.model_dump(),
            "wake_word": {
                "mode": self._wake_mode,
                "awake": awake_remaining > 0.0 or self._state == "woken" or self._keep_awake_for_teaching,
                "keep_awake_for_teaching": self._keep_awake_for_teaching,
                "awake_remaining_sec": round(awake_remaining, 1),
                "wake_count": self._wake_count,
                "peak_score": round(self._peak_wake_score, 4),
                "last_wake_word": self._last_wake_word,
                "last_wake_score": round(self._last_wake_score, 4),
                "last_scores": dict(self._last_wake_scores),
                "last_wake_at": self._last_wake_at,
                "last_wake_doa_deg": self._last_wake_doa_deg,
                "last_wake_reply": self._last_wake_reply,
            },
            "audio_focus": self._audio_focus.status_snapshot(),
            "updated_at": self._updated_at,
        }

    def _set_state(self, state: str, *, error: str = "") -> None:
        self._state = state
        if error:
            self._last_error = error
        self._updated_at = time.time()
        self._event_bus.publish_threadsafe(
            "voice.hardware_state", self.status_snapshot(), source="hardware_audio", priority=60
        )

    def resolve_devices(self, input_pref: str, output_pref: str) -> tuple[str, str]:
        info = list_audio_devices()
        live_inputs = {str(d.get("name", "")) for d in info.get("inputs", []) if d.get("name")}
        live_outputs = {str(d.get("name", "")) for d in info.get("outputs", []) if d.get("name")}

        if not input_pref or input_pref == "auto":
            in_dev = info["recommended_input"]
        elif live_inputs and input_pref not in live_inputs and info.get("recommended_input"):
            logger.warning(
                "Configured audio input '%s' not found; falling back to '%s'.",
                input_pref,
                info["recommended_input"],
            )
            in_dev = info["recommended_input"]
        else:
            in_dev = input_pref

        if not output_pref or output_pref == "auto":
            out_dev = info["recommended_output"]
        elif live_outputs and output_pref not in live_outputs and info.get("recommended_output"):
            logger.warning(
                "Configured audio output '%s' not found; falling back to '%s'.",
                output_pref,
                info["recommended_output"],
            )
            out_dev = info["recommended_output"]
        else:
            out_dev = output_pref

        return in_dev, out_dev

    async def record_clip(
        self,
        *,
        duration_sec: float = 4.0,
        input_device: str = "auto",
        input_channel: str = "mono",
        dual_role: str = "speech",
    ) -> bytes:
        """Record a fixed-duration 16kHz mono WAV clip from the selected microphone."""
        if shutil.which("parecord") is None:
            raise RuntimeError("未找到系统录音工具 parecord（pulseaudio-utils）。")
        in_dev, _ = await asyncio.to_thread(self.resolve_devices, input_device, "auto")
        ch_mode = (input_channel or "mono").strip().lower()
        capture_channels = 2 if ch_mode in ("left", "right", "dual") else CHANNELS
        cmd = [
            "parecord",
            "--raw",
            "--latency-msec=100",
            "--format=s16le",
            f"--rate={SAMPLE_RATE}",
            f"--channels={capture_channels}",
        ]
        if in_dev:
            cmd.append(f"--device={in_dev}")

        target_bytes = int(SAMPLE_RATE * SAMPLE_WIDTH * capture_channels * max(0.5, min(15.0, duration_sec)))
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            assert proc.stdout is not None
            raw_pcm = await asyncio.wait_for(proc.stdout.readexactly(target_bytes), timeout=duration_sec + 5)
        except TimeoutError as exc:
            raise RuntimeError("等待麦克风数据超时，请检查输入设备和音频服务。") from exc
        except asyncio.IncompleteReadError as exc:
            assert proc.stderr is not None
            detail = (await proc.stderr.read()).decode(errors="replace").strip()
            raise RuntimeError(f"麦克风采集提前结束：{detail or '录音长度不足'}") from exc
        finally:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
            await proc.communicate()
        extract_target = ("right" if dual_role == "kws" else "left") if ch_mode == "dual" else ch_mode
        pcm = extract_channel_pcm16(raw_pcm, extract_target) if capture_channels == 2 else raw_pcm
        return pcm_to_wav_bytes(pcm)

    @property
    def audio_focus(self) -> AudioFocusManager:
        return self._audio_focus

    def _own_playback_pids(self) -> set[int]:
        pids: set[int] = {os.getpid()}
        if self._play_proc is not None and self._play_proc.pid:
            pids.add(self._play_proc.pid)
        if self._stream_player is not None:
            sp_proc = getattr(self._stream_player, "_play_proc", None)
            if sp_proc is not None and getattr(sp_proc, "pid", None):
                pids.add(int(sp_proc.pid))
        return pids

    def stop_playback(self) -> bool:
        """Immediately halt any active speaker playback (used by Barge-in & stop)."""
        stopped = False
        if self._stream_player is not None:
            stopped = self._stream_player.stop() or stopped
            self._stream_player = None
        for attr in ("_play_proc", "_ffmpeg_proc"):
            proc = getattr(self, attr)
            if proc is not None and proc.poll() is None:
                with contextlib.suppress(Exception):
                    proc.terminate()
                    proc.wait(timeout=0.5)
                stopped = True
            setattr(self, attr, None)
        return stopped

    def _play_sync(self, audio_bytes: bytes, mime_type: str, output_device: str, volume_percent: int = 100) -> None:
        if not audio_bytes:
            raise RuntimeError("语音合成服务返回了空音频。")
        if shutil.which("paplay") is None:
            raise RuntimeError("未找到系统播放工具 paplay（pulseaudio-utils）。")
        self.stop_playback()
        out_dev = output_device
        if not out_dev or out_dev == "auto":
            _, out_dev = self.resolve_devices("auto", output_device)
        cmd = [
            "paplay",
            f"--client-name={PAPLAY_CLIENT_NAME}",
            f"--stream-name={PAPLAY_STREAM_NAME}",
            f"--volume={round(65536 * volume_percent / 100)}",
            "--latency-msec=60",
        ]
        if out_dev:
            cmd.append(f"--device={out_dev}")

        if "wav" not in mime_type.lower():
            if shutil.which("ffmpeg") is None:
                raise RuntimeError(f"播放 {mime_type} 需要系统工具 ffmpeg。")
            # Feed explicit PCM to paplay. Streaming WAV headers can have an unknown length.
            decode = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
                 "-f", "s16le", "-ar", "24000", "-ac", "1", "pipe:1"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            self._ffmpeg_proc = decode
            try:
                audio_bytes, err = decode.communicate(audio_bytes, timeout=30)
                if decode.returncode or not audio_bytes:
                    raise RuntimeError(f"音频解码失败：{err.decode(errors='replace').strip()}")
            finally:
                if decode.poll() is None:
                    decode.kill()
                    decode.communicate()
                if self._ffmpeg_proc is decode:
                    self._ffmpeg_proc = None
            cmd.extend(["--raw", "--format=s16le", "--rate=24000", "--channels=1"])
        play = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self._play_proc = play
        try:
            _, err = play.communicate(audio_bytes, timeout=30)
            if play.returncode:
                raise RuntimeError(f"扬声器播放失败：{err.decode(errors='replace').strip()}")
        finally:
            if play.poll() is None:
                play.kill()
                play.communicate()
            if self._play_proc is play:
                self._play_proc = None

    async def play_audio_bytes(
        self, audio_bytes: bytes, *, mime_type: str = "audio/mpeg", output_device: str = "auto", volume_percent: int = 100
    ) -> None:
        await asyncio.to_thread(self._play_sync, audio_bytes, mime_type, output_device, volume_percent)

    async def play_tts_chunks(self, chunks: list[dict[str, Any]], *, output_device: str = "auto", volume_percent: int = 100) -> None:
        if not chunks:
            raise RuntimeError("语音合成服务返回了空音频。")
        combined = bytearray()
        mime_type = "audio/wav"
        for ch in chunks:
            b64 = ch.get("audio_b64") or ""
            if b64:
                combined.extend(base64.b64decode(b64))
                if ch.get("mime_type"):
                    mime_type = str(ch["mime_type"])
        await self.play_audio_bytes(bytes(combined), mime_type=mime_type, output_device=output_device, volume_percent=volume_percent)

    async def start_listening(
        self,
        runtime: AgentRuntime,
        voice_pipeline: VoicePipeline,
        *,
        session_id: str = "respeaker_live",
    ) -> dict[str, Any]:
        """Start background ReSpeaker continuous listening + VAD + STT + LLM + TTS loop."""
        if self._listening and self._listen_task is not None and not self._listen_task.done():
            return self.status_snapshot()
        if shutil.which("parecord") is None:
            raise RuntimeError("系统未安装 parecord，无法开启 ReSpeaker 实时语音监听。")

        cfg = voice_pipeline.config
        in_dev, out_dev = self.resolve_devices(cfg.audio_input_device, cfg.audio_output_device)
        in_channel = str(getattr(cfg, "audio_input_channel", "mono") or "mono").strip().lower()
        if in_channel not in ("mono", "left", "right", "dual"):
            in_channel = "mono"
        self._active_input = in_dev
        self._active_input_channel = in_channel
        self._active_output = out_dev
        self._session_id = session_id
        self._last_error = ""
        self._awake_until_mono = 0.0
        self._listening = True
        use_acoustic_wake = bool(
            cfg.wake_word_enabled and cfg.wake_word_provider in ACOUSTIC_WAKE_PROVIDERS
        )
        self._wake_mode = (
            cfg.wake_word_provider if use_acoustic_wake else ("keyword" if cfg.wake_word_enabled else "off")
        )
        self._vad_mode = str(getattr(cfg, "vad_provider", "silero_vad") or "silero_vad")
        self._vad_version = str(getattr(getattr(voice_pipeline, "vad_provider", None), "version", ""))
        self._current_vad_prob = 0.0
        self._peak_vad_prob = 0.0
        self._vad_error = ""
        self._set_state("awaiting_wake" if use_acoustic_wake else "listening")

        self._listen_task = asyncio.create_task(
            self._listen_loop(runtime, voice_pipeline, in_dev, out_dev, session_id, input_channel=in_channel),
            name="respeaker-voice-loop",
        )
        return self.status_snapshot()

    async def stop_listening(self) -> dict[str, Any]:
        self._listening = False
        self._awake_until_mono = 0.0
        self._wake_mode = "off"
        self.stop_playback()
        if self._record_proc is not None and self._record_proc.returncode is None:
            with contextlib.suppress(Exception):
                self._record_proc.terminate()
        if self._listen_task is not None:
            self._listen_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._listen_task
            self._listen_task = None
        self._record_proc = None
        await asyncio.to_thread(self._audio_focus.release_voice_focus, reason="listening_stopped")
        self._current_rms = 0.0
        self._current_vad_prob = 0.0
        self._peak_vad_prob = 0.0
        self._set_state("idle")
        return self.status_snapshot()

    async def _listen_loop(
        self,
        runtime: AgentRuntime,
        voice_pipeline: VoicePipeline,
        in_dev: str,
        out_dev: str,
        session_id: str,
        *,
        input_channel: str = "mono",
    ) -> None:
        ch_mode = (input_channel or "mono").strip().lower()
        capture_channels = 2 if ch_mode in ("left", "right", "dual") else CHANNELS
        read_frame_bytes = FRAME_BYTES * capture_channels
        cmd = [
            "parecord",
            "--raw",
            "--latency-msec=30",
            "--format=s16le",
            f"--rate={SAMPLE_RATE}",
            f"--channels={capture_channels}",
        ]
        if in_dev:
            cmd.append(f"--device={in_dev}")

        announce_queue: asyncio.Queue[tuple[str, str, str | None, str]] = asyncio.Queue(maxsize=32)
        playback_lock = asyncio.Lock()
        fg_turn_lock = asyncio.Lock()
        latest_step_by_task: dict[str, str] = {}
        finished_tasks: set[str] = set()
        suppressed_cancel_tasks: set[str] = set()
        reported_in_turn_tasks: set[str] = set()
        voice_initiated_tasks: set[str] = set()
        voice_initiated_jobs: set[str] = set()
        stt_tasks: set[asyncio.Task[None]] = set()
        active_fg_task: asyncio.Task[None] | None = None
        active_stop_task: asyncio.Task[None] | None = None
        announce_worker: asyncio.Task[None] | None = None
        wake_reply_task: asyncio.Task[None] | None = None
        prewarm_task: asyncio.Task[None] | None = None
        task_event_unsubs: list[Any] = []
        live_stt: LiveSttSession | None = None
        in_speech = False
        playing = False
        wake_replying = False
        echo_guard_until_mono = 0.0

        def has_active_turn() -> bool:
            return bool(
                (active_fg_task is not None and not active_fg_task.done())
                or (active_stop_task is not None and not active_stop_task.done())
                or stt_tasks
            )

        def can_stream_stt() -> bool:
            return bool(
                getattr(voice_pipeline, "supports_live_stt", False)
                and hasattr(voice_pipeline, "start_live_stt")
            )

        async def abort_live_stt() -> None:
            nonlocal live_stt
            if live_stt is not None:
                sess = live_stt
                live_stt = None
                with contextlib.suppress(Exception):
                    await sess.abort()

        def is_oww_active() -> bool:
            c = voice_pipeline.config
            wp = getattr(voice_pipeline, "wake_provider", None)
            return bool(
                c.wake_word_enabled
                and c.wake_word_provider in ACOUSTIC_WAKE_PROVIDERS
                and wp is not None
                and getattr(wp, "supports_audio_stream", False)
            )

        def idle_listen_state() -> str:
            if is_oww_active() and not self._keep_awake_for_teaching and time.monotonic() >= self._awake_until_mono:
                return "awaiting_wake"
            return "listening"

        def refresh_awake_window() -> None:
            if is_oww_active():
                self._awake_until_mono = time.monotonic() + float(
                    voice_pipeline.config.wake_word_session_timeout_sec
                )

        async def _speak_proactive_text(text: str) -> bool:
            nonlocal playing, echo_guard_until_mono
            cfg = voice_pipeline.config
            if not (cfg.hardware_playback_enabled and cfg.playback_volume_percent > 0):
                return False
            if hasattr(voice_pipeline, "speak_text_stream"):
                player = StreamingAudioPlayer(
                    output_device=out_dev,
                    volume_percent=cfg.playback_volume_percent,
                )
                self._stream_player = player
                try:
                    async def _on_chunk(
                        raw_bytes: bytes,
                        mime_type: str,
                        _player: StreamingAudioPlayer = player,
                    ) -> None:
                        nonlocal playing
                        if not playing:
                            playing = True
                            self._set_state("speaking")
                        await _player.write(raw_bytes, mime_type)

                    emitted = await voice_pipeline.speak_text_stream(
                        text,
                        on_audio_chunk=_on_chunk,
                        preferred_format="pcm",
                    )
                    if emitted:
                        await player.finish()
                    return emitted
                finally:
                    if self._stream_player is player:
                        with contextlib.suppress(Exception):
                            await player.finish()
                        self._stream_player = None
                    if playing:
                        playing = False
                        if not wake_replying:
                            echo_guard_until_mono = time.monotonic() + 0.15
            if hasattr(voice_pipeline, "synthesize_chunks"):
                chunks, _ = await voice_pipeline.synthesize_chunks(text)
                chunk_dicts = [
                    c.model_dump() if hasattr(c, "model_dump") else dict(c) for c in chunks
                ]
                if chunk_dicts:
                    playing = True
                    self._set_state("speaking")
                    try:
                        await self.play_tts_chunks(
                            chunk_dicts,
                            output_device=out_dev,
                            volume_percent=cfg.playback_volume_percent,
                        )
                    finally:
                        playing = False
                        if not wake_replying:
                            echo_guard_until_mono = time.monotonic() + 0.15
                    return True
            return False

        def _record_task_feedback(kind: str, task_id: str, text: str) -> None:
            self._turns_count += 1
            self._last_reply = text
            self._turn_history.append(
                {
                    "id": self._turns_count,
                    "transcript": "",
                    "reply": text,
                    "kind": kind,
                    "task_id": task_id,
                }
            )
            self._updated_at = time.time()
            self._event_bus.publish_threadsafe(
                "voice.task_feedback",
                {
                    "session_id": session_id,
                    "task_id": task_id,
                    "kind": kind,
                    "text": text,
                },
                source="hardware_audio",
                priority=65,
            )
            if kind == "task_result":
                convs = getattr(runtime, "conversations", None)
                if convs is not None and hasattr(convs, "add_turn"):
                    with contextlib.suppress(Exception):
                        from rebot_agent.intent.schemas import ConversationTurn

                        convs.add_turn(
                            session_id,
                            ConversationTurn(
                                role="assistant",
                                text=text,
                                modality="voice",
                                intent_type="TASK_RESULT",
                                task_id=task_id,
                            ),
                        )

        async def _on_task_event(event: Any) -> None:
            if not self._listening:
                return
            payload = getattr(event, "payload", None)
            topic = getattr(event, "topic", "")
            if not isinstance(payload, dict):
                return
            cfg = voice_pipeline.config
            if topic in ("agent.subagent_completed", "agent.subagent_failed"):
                if not cfg.task_result_announce_enabled:
                    return
                if payload.get("waited_inline") or payload.get("has_running_robot_task"):
                    return
                if not payload.get("is_real_llm"):
                    return
                if str(payload.get("parent_session_id") or "") != session_id:
                    return
                job_id = str(payload.get("job_id") or "")
                summary = str(payload.get("final_summary") or payload.get("error") or "").strip()
                if not job_id or not summary:
                    return
                with contextlib.suppress(asyncio.QueueFull):
                    announce_queue.put_nowait(("subagent_result", job_id, None, summary))
                return

            task_id = str(payload.get("task_id") or "")
            if not task_id:
                return

            if topic == "task.step_started":
                total_steps = int(payload.get("total_steps") or 1)
                if total_steps <= 1 or not cfg.task_step_announce_enabled:
                    return
                step_id = str(payload.get("step_id") or "")
                step_title = str(payload.get("step_title") or "").strip()
                step_index = payload.get("step_index")
                if not step_title:
                    return
                latest_step_by_task[task_id] = step_id
                prefix = f"第{step_index}步，" if isinstance(step_index, int) and step_index > 0 else ""
                text = f"{prefix}准备{step_title}。"
                with contextlib.suppress(asyncio.QueueFull):
                    announce_queue.put_nowait(("task_step", task_id, step_id, text))
                return

            if topic in (
                "task.succeeded",
                "task.failed",
                "task.cancelled",
                "task.preempted_by_safety",
            ):
                finished_tasks.add(task_id)
                latest_step_by_task.pop(task_id, None)
                if not cfg.task_result_announce_enabled:
                    return
                failure_reason = str(payload.get("failure_reason") or "")
                if topic == "task.cancelled" and (
                    task_id in suppressed_cancel_tasks or failure_reason.startswith("用户指令中断:")
                ):
                    suppressed_cancel_tasks.discard(task_id)
                    return

                summary = ""
                executor = getattr(runtime, "executor", None)
                summarizer = getattr(runtime, "summarize_task_result", None)
                task_rec = executor.get_task(task_id) if executor is not None else None
                # If the caller awaited this task inline (e.g. MCP direct_tool with wait=True),
                # the Agent already received the final result and speaks it in its turn reply —
                # skip duplicate proactive task_result TTS (never suppress safety preemption!).
                if (
                    topic != "task.preempted_by_safety"
                    and task_rec is not None
                    and bool((getattr(task_rec.plan, "metadata", None) or {}).get("waited_inline"))
                ):
                    return
                if task_rec is not None and callable(summarizer):
                    cand = summarizer(task_rec)
                    if isinstance(cand, str):
                        summary = cand.strip()
                if not summary:
                    goal = str(payload.get("goal") or "当前任务")
                    if topic == "task.succeeded":
                        summary = f"任务“{goal}”已执行完成。"
                    elif topic == "task.failed":
                        summary = f"任务“{goal}”未能完成：{failure_reason or '执行失败'}。"
                    elif topic == "task.preempted_by_safety":
                        summary = f"安全系统已触发保护，任务“{goal}”已中止。"
                    else:
                        summary = f"任务“{goal}”已取消。"

                with contextlib.suppress(asyncio.QueueFull):
                    announce_queue.put_nowait(("task_result", task_id, None, summary))

        async def announce_task_events() -> None:
            while True:
                kind, task_id, step_id, text = await announce_queue.get()
                try:
                    if not self._listening:
                        continue
                    cfg = voice_pipeline.config
                    if kind == "task_step":
                        if not cfg.task_step_announce_enabled:
                            continue
                        # Drop stale or superseded step narrations so we never speak outdated steps
                        if task_id in finished_tasks:
                            continue
                        if step_id and latest_step_by_task.get(task_id) != step_id:
                            continue
                        if in_speech or has_active_turn():
                            continue
                    elif kind in ("task_result", "subagent_result"):
                        if not cfg.task_result_announce_enabled:
                            continue
                        # Wait briefly for any in-flight foreground ack turn to finish speaking
                        # instead of silently dropping terminal result announcements.
                        if active_fg_task is not None and not active_fg_task.done():
                            with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
                                await asyncio.wait_for(asyncio.shield(active_fg_task), timeout=8.0)

                    async with playback_lock:
                        if not self._listening:
                            continue
                        if kind == "task_result" and task_id in reported_in_turn_tasks:
                            reported_in_turn_tasks.discard(task_id)
                            continue
                        if kind == "task_step":
                            if task_id in finished_tasks or (
                                step_id and latest_step_by_task.get(task_id) != step_id
                            ):
                                continue
                            if in_speech or has_active_turn():
                                continue
                        # Record feedback immediately for Web UI / conversation history
                        _record_task_feedback(kind, task_id, text)
                        spoke = False
                        if not in_speech and (kind != "task_step" or not has_active_turn()):
                            spoke = await _speak_proactive_text(text)
                        if (
                            kind == "task_result"
                            and (spoke or task_id in voice_initiated_tasks)
                            and (task_id in voice_initiated_tasks or self._awake_until_mono > 0.0)
                        ):
                            voice_initiated_tasks.discard(task_id)
                            refresh_awake_window()
                        elif kind == "subagent_result" and (spoke or task_id in voice_initiated_jobs):
                            voice_initiated_jobs.discard(task_id)
                            refresh_awake_window()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Proactive task announcement failed (%s): %s", kind, exc)
                finally:
                    announce_queue.task_done()
                    if (
                        self._listening
                        and not playing
                        and not wake_replying
                        and not in_speech
                        and not has_active_turn()
                    ):
                        self._set_state(idle_listen_state())

        async def _execute_voice_turn(
            *,
            wav_bytes: bytes,
            stt_res: Any,
            wake_verified: bool,
            wake_word: str | None,
            turn_doa: int | None,
        ) -> None:
            nonlocal playing, echo_guard_until_mono
            self._set_state("processing")
            turn_entry: dict[str, Any] | None = None

            def record_reply(
                transcript: str,
                reply: str,
                *,
                _doa: int | None = turn_doa,
                _wake: str | None = wake_word,
            ) -> None:
                nonlocal turn_entry
                self._turns_count += 1
                self._last_transcript = transcript
                self._last_reply = reply
                entry: dict[str, Any] = {
                    "id": self._turns_count,
                    "transcript": self._last_transcript,
                    "reply": self._last_reply,
                    "kind": "dialogue",
                }
                if _doa is not None:
                    entry["doa_deg"] = _doa
                if _wake:
                    entry["wake_word"] = _wake
                self._turn_history.append(entry)
                turn_entry = entry
                self._last_error = ""

            player: StreamingAudioPlayer | None = None
            turn_woken = False
            playback_acquired = False
            try:
                cfg = voice_pipeline.config
                should_play = bool(cfg.hardware_playback_enabled and cfg.playback_volume_percent > 0)
                use_streaming_play = should_play and bool(
                    getattr(voice_pipeline, "supports_streaming_turn", False)
                )

                turn_kwargs: dict[str, Any] = {
                    "audio_bytes": wav_bytes,
                    "session_id": session_id,
                    "wait_for_completion": False,
                    "on_reply": record_reply,
                    "synthesize": should_play,
                    "wake_verified": wake_verified,
                    "wake_word": wake_word,
                    "doa_deg": turn_doa,
                }
                if stt_res is not None:
                    turn_kwargs["stt_result"] = stt_res

                if use_streaming_play:
                    player = StreamingAudioPlayer(
                        output_device=out_dev,
                        volume_percent=cfg.playback_volume_percent,
                    )

                    async def _on_audio_chunk(
                        raw_bytes: bytes,
                        mime_type: str,
                        _player: StreamingAudioPlayer = player,
                    ) -> None:
                        nonlocal playing, playback_acquired
                        # Acquire playback_lock lazily ONLY when audio actually starts playing!
                        if not playback_acquired:
                            await playback_lock.acquire()
                            playback_acquired = True
                            self._stream_player = _player
                        if not playing:
                            playing = True
                            self._set_state("speaking")
                        await _player.write(raw_bytes, mime_type)

                    turn_kwargs["on_audio_chunk"] = _on_audio_chunk
                    turn_kwargs["preferred_audio_format"] = "pcm"

                turn = await voice_pipeline.process_voice_turn(runtime, **turn_kwargs)
                if turn_entry is not None and turn.get("first_voice_response_ms") is not None:
                    turn_entry["first_voice_response_ms"] = round(
                        float(turn["first_voice_response_ms"]), 1
                    )
                if turn_entry is not None and turn.get("latencies_ms"):
                    turn_entry["latencies_ms"] = turn["latencies_ms"]

                interaction = turn.get("interaction") or {}
                intent_dump = interaction.get("intent") or {}
                if interaction.get("subagent_job_id"):
                    voice_initiated_jobs.add(str(interaction["subagent_job_id"]))
                # Suppress duplicate proactive task_result TTS for any task whose terminal
                # result was ALREADY returned to the Agent in this turn's tool calls.
                for tc in interaction.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    if tc.get("tool_name") == "subagent_control":
                        continue
                    res_d = tc.get("result") if isinstance(tc.get("result"), dict) else {}
                    args_d = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                    res_tid = str(res_d.get("task_id") or "")
                    res_status = str(res_d.get("status") or "").lower()
                    if res_tid and res_status in (
                        "success",
                        "succeeded",
                        "failed",
                        "error",
                        "blocked",
                        "cancelled",
                    ):
                        reported_in_turn_tasks.add(res_tid)
                    if tc.get("tool_name") == "task_control" and str(args_d.get("action") or "") == "status":
                        data_d = res_d.get("data") if isinstance(res_d.get("data"), dict) else {}
                        polled_state = str(data_d.get("state") or "").upper()
                        polled_tid = str(data_d.get("task_id") or args_d.get("task_id") or "")
                        if polled_tid and polled_state in ("SUCCEEDED", "FAILED", "CANCELLED"):
                            reported_in_turn_tasks.add(polled_tid)

                if intent_dump.get("intent_type") == "STOP_CANCEL" and interaction.get("task_id"):
                    suppressed_cancel_tasks.add(str(interaction["task_id"]))
                elif wake_verified and interaction.get("task_id"):
                    voice_initiated_tasks.add(str(interaction["task_id"]))

                if not turn["woken"]:
                    if not turn["transcript"]:
                        self._set_state(idle_listen_state(), error="未识别到语音，请再说一次。")
                    return

                turn_woken = True
                if player is not None and turn.get("streamed_audio"):
                    await player.finish()
                elif should_play and turn.get("tts_chunks"):
                    async with playback_lock:
                        playing = True
                        self._set_state("speaking")
                        await self.play_tts_chunks(
                            turn["tts_chunks"],
                            output_device=out_dev,
                            volume_percent=cfg.playback_volume_percent,
                        )
            except asyncio.CancelledError:
                if player is not None:
                    player.stop()
                raise
            except Exception as exc:
                self._set_state(idle_listen_state(), error=str(exc) or type(exc).__name__)
            finally:
                if player is not None and self._stream_player is player:
                    with contextlib.suppress(Exception):
                        await player.finish()
                    self._stream_player = None
                if playback_acquired:
                    playback_lock.release()
                if playing:
                    playing = False
                    if not wake_replying:
                        echo_guard_until_mono = time.monotonic() + 0.15
                if self._listening and turn_woken:
                    refresh_awake_window()
                if self._listening and not in_speech and not playing and not wake_replying:
                    self._set_state(idle_listen_state())

        async def _handle_captured_utterance(
            pcm: bytes,
            wake_verified: bool,
            wake_word: str | None,
            doa_read_task: asyncio.Task[ReSpeakerDoaReading] | None,
            active_live_stt: LiveSttSession | None,
        ) -> None:
            """Layer-0 concurrent STT + post-listening DoA update + zero-LLM stop bypass + Layer-1 dispatch."""
            nonlocal active_fg_task, active_stop_task

            def _extract_doa(reading: ReSpeakerDoaReading | None) -> int | None:
                if reading is not None and reading.available and reading.adjusted_doa_deg is not None:
                    return int(reading.adjusted_doa_deg)
                return None

            wav_bytes = pcm_to_wav_bytes(pcm)
            stt_res = None
            try:
                if active_live_stt is not None:
                    try:
                        stt_res = await active_live_stt.finish()
                    except asyncio.CancelledError:
                        await active_live_stt.abort()
                        raise
                    except Exception as exc:
                        logger.warning(
                            "Live streaming ASR failed (%s); falling back to batch WAV transcription.",
                            exc,
                        )
                        await active_live_stt.abort()
                        stt_res = None

                if stt_res is None and hasattr(voice_pipeline, "transcribe"):
                    try:
                        stt_res = await voice_pipeline.transcribe(wav_bytes)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        self._set_state(idle_listen_state(), error=str(exc) or type(exc).__name__)
                        return

                text = (stt_res.text or "").strip() if stt_res is not None else ""
                if stt_res is not None and not text:
                    if doa_read_task is not None and not doa_read_task.done():
                        with contextlib.suppress(TimeoutError, Exception):
                            await asyncio.wait_for(asyncio.shield(doa_read_task), timeout=0.5)
                    if not has_active_turn() or len(stt_tasks) <= 1:
                        self._set_state(idle_listen_state(), error="未识别到语音，请再说一次。")
                    return

                cfg = voice_pipeline.config
                stop_kind = (
                    classify_stop_intent(
                        text,
                        extra_soft_stop_keywords=cfg.soft_stop_keywords,
                        teach_mode=self._keep_awake_for_teaching,
                    )
                    if text
                    else None
                )

                # Layer-0 high-priority stop bypass: NEVER wait behind any foreground turn or USB DoA read!
                if stop_kind is not None:
                    self._audio_focus.suppress_resume(reason=f"stop_intent:{stop_kind}")
                    if hasattr(voice_pipeline, "interrupt_tts"):
                        voice_pipeline.interrupt_tts()
                    self.stop_playback()
                    if active_fg_task is not None and not active_fg_task.done():
                        active_fg_task.cancel()
                    if active_stop_task is not None and not active_stop_task.done():
                        active_stop_task.cancel()
                    stop_doa: int | None = None
                    if doa_read_task is not None and doa_read_task.done() and not doa_read_task.cancelled():
                        with contextlib.suppress(Exception):
                            stop_doa = _extract_doa(doa_read_task.result())
                    active_stop_task = asyncio.create_task(
                        _execute_voice_turn(
                            wav_bytes=wav_bytes,
                            stt_res=stt_res,
                            wake_verified=True,
                            wake_word=wake_word,
                            turn_doa=stop_doa,
                        ),
                        name="respeaker-stop-turn",
                    )
                    return

                turn_doa: int | None = None
                if doa_read_task is not None:
                    try:
                        turn_doa = _extract_doa(await asyncio.wait_for(doa_read_task, timeout=0.5))
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.debug("Post-listening DoA read failed or timed out: %s", exc)

                # Normal utterance -> serialize fast Layer-1 foreground turns without dropping back-to-back speech,
                # while Layer-0 stop commands always cancel & bypass fg_turn_lock immediately.
                async def _run_serialized_fg() -> None:
                    async with fg_turn_lock:
                        await _execute_voice_turn(
                            wav_bytes=wav_bytes,
                            stt_res=stt_res,
                            wake_verified=wake_verified,
                            wake_word=wake_word,
                            turn_doa=turn_doa,
                        )

                prev_fg = active_fg_task
                active_fg_task = asyncio.create_task(_run_serialized_fg(), name="respeaker-fg-turn")
                if prev_fg is not None and not prev_fg.done():
                    stt_tasks.add(prev_fg)
                    prev_fg.add_done_callback(stt_tasks.discard)
            finally:
                if doa_read_task is not None and not doa_read_task.done():
                    doa_read_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await doa_read_task

        async def play_wake_ack() -> None:
            nonlocal wake_replying, echo_guard_until_mono
            try:
                audio_bytes, mime_type, label = await self._prepare_wake_reply_audio(voice_pipeline)
                self._last_wake_reply = label
                cur_cfg = voice_pipeline.config
                if (
                    self._listening
                    and cur_cfg.hardware_playback_enabled
                    and cur_cfg.playback_volume_percent > 0
                ):
                    await self.play_audio_bytes(
                        audio_bytes,
                        mime_type=mime_type,
                        output_device=out_dev,
                        volume_percent=cur_cfg.playback_volume_percent,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Wake reply playback failed: %s", exc)
            finally:
                wake_replying = False
                echo_guard_until_mono = time.monotonic() + 0.18
                if self._listening:
                    # Start fresh command timeout window after wake confirmation finishes playing
                    self._awake_until_mono = time.monotonic() + float(
                        voice_pipeline.config.wake_word_session_timeout_sec
                    )
                    self._set_state("listening")

        async def prewarm_wake_reply() -> None:
            with contextlib.suppress(Exception):
                c = voice_pipeline.config
                if c.wake_word_reply_enabled and c.hardware_playback_enabled and c.playback_volume_percent > 0:
                    await self._prepare_wake_reply_audio(voice_pipeline)

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            self._record_proc = proc
            assert proc.stdout is not None

            pre_roll: deque[bytes] = deque(maxlen=10)  # ~300ms pre-roll
            oww_buf = bytearray()
            loaded_wake_provider: Any = None
            loaded_vad_provider: Any = None
            vad_fallback_energy = False
            vad_stream_dirty = False
            speech_buf = bytearray()
            in_speech = False
            onset_hits = 0
            active_speech_frames = 0
            silence_frames = 0
            live_stt_sent_bytes = 0
            live_stt_failed = False
            tail_keep_frames = 8  # ~240ms tail so soft Chinese final syllables aren't clipped
            max_speech_frames = int(12.0 * 1000 / FRAME_MS)
            min_speech_bytes = int(SAMPLE_RATE * SAMPLE_WIDTH * 0.35)

            def reset_vad_stream(provider: Any) -> None:
                nonlocal vad_stream_dirty
                self._current_vad_prob = 0.0
                if vad_stream_dirty and provider is not None and hasattr(provider, "reset_stream"):
                    with contextlib.suppress(Exception):
                        provider.reset_stream()
                vad_stream_dirty = False

            async def eval_silero_prob(provider: Any, pcm_frame: bytes) -> float | None:
                nonlocal vad_fallback_energy, vad_stream_dirty
                try:
                    prob = float(await asyncio.to_thread(provider.process_stream_chunk, pcm_frame))
                    vad_stream_dirty = True
                    self._current_vad_prob = prob
                    self._peak_vad_prob = max(self._peak_vad_prob * 0.94, prob)
                    return prob
                except Exception as exc:
                    logger.warning("Silero VAD v6 runtime failed (%s); falling back to RMS energy VAD.", exc)
                    vad_fallback_energy = True
                    self._vad_mode = "energy_vad_fallback"
                    self._vad_error = str(exc)
                    self._current_vad_prob = 0.0
                    return None

            announce_worker = asyncio.create_task(announce_task_events(), name="respeaker-task-announce")
            if hasattr(self._event_bus, "subscribe"):
                for topic in (
                    "task.step_started",
                    "task.succeeded",
                    "task.failed",
                    "task.cancelled",
                    "task.preempted_by_safety",
                    "agent.subagent_completed",
                    "agent.subagent_failed",
                ):
                    task_event_unsubs.append(self._event_bus.subscribe(topic, _on_task_event))

            while self._listening:
                raw_frame = await proc.stdout.readexactly(read_frame_bytes)
                if ch_mode == "dual":
                    frame = extract_channel_pcm16(raw_frame, "left")
                    kws_frame = extract_channel_pcm16(raw_frame, "right")
                else:
                    frame = extract_channel_pcm16(raw_frame, ch_mode) if capture_channels == 2 else raw_frame
                    kws_frame = frame
                rms = pcm16_rms(frame)
                self._current_rms = rms
                self._peak_rms = max(self._peak_rms * 0.96, rms)

                cfg = voice_pipeline.config
                threshold = max(80.0, float(cfg.vad_rms_threshold))
                silence_limit = max(6, int(float(cfg.vad_silence_sec) * 1000 / FRAME_MS))
                silero_threshold = float(getattr(cfg, "vad_threshold", 0.5))
                silero_neg_threshold = float(
                    getattr(cfg, "effective_vad_neg_threshold", max(0.01, silero_threshold - 0.15))
                )

                vad_provider = getattr(voice_pipeline, "vad_provider", None)
                want_silero = (
                    getattr(cfg, "vad_provider", "") == "silero_vad"
                    and vad_provider is not None
                    and bool(getattr(vad_provider, "supports_speech_prob", False))
                )
                if want_silero:
                    if loaded_vad_provider is not vad_provider:
                        loaded_vad_provider = vad_provider
                        vad_fallback_energy = False
                        vad_stream_dirty = False
                        try:
                            if hasattr(vad_provider, "ensure_loaded"):
                                await asyncio.to_thread(vad_provider.ensure_loaded)
                            self._vad_mode = "silero_vad"
                            self._vad_version = str(getattr(vad_provider, "version", "v6"))
                            self._vad_error = ""
                        except Exception as exc:
                            logger.warning(
                                "Failed to load Silero VAD v6 (%s); falling back to RMS energy VAD.", exc
                            )
                            vad_fallback_energy = True
                            self._vad_mode = "energy_vad_fallback"
                            self._vad_version = str(getattr(vad_provider, "version", "v6"))
                            self._vad_error = str(exc)
                    use_silero = not vad_fallback_energy
                else:
                    loaded_vad_provider = None
                    vad_fallback_energy = False
                    use_silero = False
                    self._vad_mode = (
                        cfg.vad_provider if cfg.vad_provider in ("energy_vad", "mock_vad") else "energy_vad"
                    )
                    self._vad_version = ""
                    self._vad_error = ""
                    self._current_vad_prob = 0.0

                # Keep draining mic pipe while wake confirmation audio plays (+ short echo guard)
                # so the robot never captures its own "我在，请说。" reply as user speech.
                if wake_replying or time.monotonic() < echo_guard_until_mono:
                    if live_stt is not None:
                        await abort_live_stt()
                    oww_buf.clear()
                    pre_roll.clear()
                    speech_buf.clear()
                    reset_vad_stream(vad_provider)
                    in_speech = False
                    onset_hits = 0
                    active_speech_frames = 0
                    silence_frames = 0
                    live_stt_sent_bytes = 0
                    live_stt_failed = False
                    continue

                wake_provider = getattr(voice_pipeline, "wake_provider", None)
                use_oww = is_oww_active()
                self._wake_mode = (
                    cfg.wake_word_provider if use_oww else ("keyword" if cfg.wake_word_enabled else "off")
                )

                # Local openWakeWord streaming detection (80ms chunks)
                if use_oww and wake_provider is not None:
                    if loaded_wake_provider is not wake_provider:
                        if hasattr(wake_provider, "ensure_loaded"):
                            await asyncio.to_thread(wake_provider.ensure_loaded)
                        loaded_wake_provider = wake_provider
                        oww_buf.clear()
                        self._awake_until_mono = 0.0
                        if prewarm_task is None or prewarm_task.done():
                            prewarm_task = asyncio.create_task(
                                prewarm_wake_reply(), name="respeaker-wake-prewarm"
                            )
                        if not in_speech and not playing and not has_active_turn():
                            self._set_state("awaiting_wake")

                    now_mono = time.monotonic()
                    need_oww = not in_speech and (playing or now_mono >= self._awake_until_mono)
                    if need_oww:
                        oww_buf.extend(kws_frame)
                        while len(oww_buf) >= OWW_CHUNK_BYTES:
                            chunk = bytes(oww_buf[:OWW_CHUNK_BYTES])
                            del oww_buf[:OWW_CHUNK_BYTES]
                            match = await asyncio.to_thread(wake_provider.detect_audio_chunk, chunk)
                            if match.scores:
                                self._last_wake_scores = match.scores
                                top_live = max(match.scores.values())
                                self._peak_wake_score = max(self._peak_wake_score * 0.94, top_live)
                            if match.detected:
                                self._wake_count += 1
                                self._awake_until_mono = time.monotonic() + float(
                                    cfg.wake_word_session_timeout_sec
                                )
                                self._last_wake_word = match.model_name
                                self._last_wake_score = match.score
                                self._peak_wake_score = max(self._peak_wake_score, match.score)
                                self._last_wake_at = time.time()
                                wake_doa: int | None = None
                                self._last_wake_doa_deg = None
                                acquired_leases = []
                                if cfg.barge_in_enabled:
                                    if playing:
                                        if hasattr(voice_pipeline, "interrupt_tts"):
                                            voice_pipeline.interrupt_tts()
                                        self.stop_playback()
                                    acquired_leases = await asyncio.to_thread(
                                        self._audio_focus.acquire_voice_focus,
                                        reason=f"wake:{match.model_name}",
                                        own_pids=self._own_playback_pids(),
                                    )
                                # Start command capture fresh right after the wake phrase
                                if live_stt is not None:
                                    await abort_live_stt()
                                oww_buf.clear()
                                pre_roll.clear()
                                speech_buf.clear()
                                reset_vad_stream(vad_provider)
                                in_speech = False
                                onset_hits = 0
                                active_speech_frames = 0
                                silence_frames = 0
                                live_stt_sent_bytes = 0
                                live_stt_failed = False
                                reply_text = str(cfg.wake_word_reply_text or "").strip()
                                self._event_bus.publish_threadsafe(
                                    "voice.wake_word_detected",
                                    {
                                        "wake_word": match.model_name,
                                        "score": match.score,
                                        "threshold": match.threshold,
                                        "doa_deg": wake_doa,
                                        "reply_text": reply_text if cfg.wake_word_reply_enabled else "",
                                        "suspended_media": [lease.to_dict() for lease in acquired_leases],
                                        "session_id": session_id,
                                    },
                                    source=cfg.wake_word_provider,
                                    priority=80,
                                )
                                if (
                                    cfg.wake_word_reply_enabled
                                    and cfg.hardware_playback_enabled
                                    and cfg.playback_volume_percent > 0
                                ):
                                    if wake_reply_task is not None and not wake_reply_task.done():
                                        wake_reply_task.cancel()
                                    wake_replying = True
                                    self._set_state("woken")
                                    wake_reply_task = asyncio.create_task(
                                        play_wake_ack(), name="respeaker-wake-ack"
                                    )
                                else:
                                    self._set_state("listening")
                                break
                    else:
                        oww_buf.clear()

                    if wake_replying:
                        continue

                    now_mono = time.monotonic()
                    if self._keep_awake_for_teaching:
                        # Keep voice continuously responsive during kinesthetic drag-teaching
                        self._awake_until_mono = max(self._awake_until_mono, now_mono + 5.0)
                    # Strict openWakeWord gating: once awake window expires, ALWAYS require wake word
                    # (including "Hey Jarvis" before saying "停止" during a running background task).
                    if not in_speech and not playing and not self._keep_awake_for_teaching:
                        if now_mono >= self._awake_until_mono:
                            if self._awake_until_mono > 0.0:
                                self._awake_until_mono = 0.0
                            reset_vad_stream(vad_provider)
                            if not has_active_turn():
                                if self._audio_focus.is_focused or self._audio_focus.active_leases:
                                    await asyncio.to_thread(
                                        self._audio_focus.release_voice_focus,
                                        reason="awake_timeout",
                                    )
                                if self._state != "awaiting_wake":
                                    self._set_state("awaiting_wake")
                            continue
                else:
                    loaded_wake_provider = None
                    oww_buf.clear()
                    if self._state == "awaiting_wake":
                        self._set_state("listening")

                # If currently playing back TTS, watch for user barge-in speech
                if playing and not in_speech:
                    allow_barge = (
                        cfg.barge_in_enabled
                        and (not use_oww or time.monotonic() < self._awake_until_mono)
                    )
                    is_barge_speech = False
                    if allow_barge:
                        if use_silero and vad_provider is not None:
                            barge_prob = await eval_silero_prob(vad_provider, frame)
                            if barge_prob is not None:
                                barge_threshold = min(0.95, max(silero_threshold + 0.15, 0.65))
                                is_barge_speech = barge_prob >= barge_threshold
                            else:
                                is_barge_speech = rms >= threshold * 1.8
                        else:
                            is_barge_speech = rms >= threshold * 1.8
                    else:
                        reset_vad_stream(vad_provider)

                    if is_barge_speech:
                        onset_hits += 1
                        if onset_hits >= 3:
                            if hasattr(voice_pipeline, "interrupt_tts"):
                                voice_pipeline.interrupt_tts()
                            self.stop_playback()
                            onset_hits = 0
                            in_speech = True
                            active_speech_frames = 3
                            silence_frames = 0
                            live_stt_sent_bytes = 0
                            live_stt_failed = False
                            speech_buf = bytearray(b"".join(pre_roll))
                            speech_buf.extend(frame)
                            self._set_state("speech_detected")
                    else:
                        onset_hits = 0
                        pre_roll.append(frame)
                    continue

                vad_prob: float | None = None
                if use_silero and vad_provider is not None:
                    vad_prob = await eval_silero_prob(vad_provider, frame)

                if not in_speech:
                    pre_roll.append(frame)
                    speech_hit = (
                        vad_prob >= silero_threshold if vad_prob is not None else (rms >= threshold)
                    )
                    if speech_hit:
                        onset_hits += 1
                        if onset_hits >= 2:
                            in_speech = True
                            active_speech_frames = onset_hits
                            silence_frames = 0
                            live_stt_sent_bytes = 0
                            live_stt_failed = False
                            speech_buf = bytearray(b"".join(pre_roll))
                            self._set_state("speech_detected")
                    else:
                        onset_hits = 0
                else:
                    speech_buf.extend(frame)
                    is_silence_frame = (
                        vad_prob < silero_neg_threshold
                        if vad_prob is not None
                        else (rms < threshold * 0.60)
                    )
                    if is_silence_frame:
                        silence_frames += 1
                    else:
                        silence_frames = 0
                        active_speech_frames += 1

                    # Start live streaming ASR once speech is sustained (~120ms) so WS handshake & upload
                    # overlap with the user's speech instead of waiting for end-of-utterance silence.
                    if (
                        live_stt is None
                        and not live_stt_failed
                        and active_speech_frames >= 4
                        and can_stream_stt()
                    ):
                        try:
                            live_stt = voice_pipeline.start_live_stt()
                            live_stt.feed_pcm(bytes(speech_buf))
                            live_stt_sent_bytes = len(speech_buf)
                        except Exception as exc:
                            logger.warning("Failed to start live ASR stream (%s); will use batch STT.", exc)
                            live_stt = None
                            live_stt_failed = True
                    elif live_stt is not None and silence_frames <= tail_keep_frames:
                        if len(speech_buf) > live_stt_sent_bytes:
                            live_stt.feed_pcm(bytes(speech_buf[live_stt_sent_bytes:]))
                            live_stt_sent_bytes = len(speech_buf)

                    if silence_frames >= silence_limit or len(speech_buf) >= max_speech_frames * FRAME_BYTES:
                        # Keep ~240ms of trailing audio so quiet final syllables aren't clipped.
                        trim_bytes = max(0, silence_frames - tail_keep_frames) * FRAME_BYTES
                        utterance_pcm = bytes(speech_buf[: len(speech_buf) - trim_bytes])
                        speech_buf.clear()
                        pre_roll.clear()
                        reset_vad_stream(vad_provider)
                        in_speech = False
                        onset_hits = 0
                        active_speech_frames = 0
                        silence_frames = 0
                        live_stt_sent_bytes = 0
                        live_stt_failed = False
                        if len(utterance_pcm) >= min_speech_bytes:
                            # Update DoA strictly once right after each listening utterance finishes.
                            doa_read_task: asyncio.Task[ReSpeakerDoaReading] | None = None
                            if cfg.doa_enabled:
                                doa_read_task = asyncio.create_task(
                                    self.read_doa(cfg=cfg),
                                    name="respeaker-utterance-doa",
                                )
                            item_wake_word = self._last_wake_word if use_oww else None
                            turn_live_stt = live_stt
                            live_stt = None
                            stt_t = asyncio.create_task(
                                _handle_captured_utterance(
                                    utterance_pcm,
                                    use_oww,
                                    item_wake_word,
                                    doa_read_task,
                                    turn_live_stt,
                                ),
                                name="respeaker-utterance-stt",
                            )
                            stt_tasks.add(stt_t)
                            stt_t.add_done_callback(stt_tasks.discard)
                        else:
                            await abort_live_stt()
                            if not has_active_turn():
                                self._set_state(idle_listen_state())
        except asyncio.CancelledError:
            raise
        except asyncio.IncompleteReadError:
            if self._listening:
                self._listening = False
                self._set_state("error", error="麦克风采集流意外断开，请检查 ReSpeaker USB 连接。")
        except Exception as exc:
            logger.exception("Hardware audio loop error")
            self._listening = False
            self._set_state("error", error=str(exc))
        finally:
            for unsub in task_event_unsubs:
                if callable(unsub):
                    with contextlib.suppress(Exception):
                        unsub()
            await abort_live_stt()
            bg_all: list[asyncio.Task[Any] | None] = [
                prewarm_task,
                wake_reply_task,
                announce_worker,
                active_fg_task,
                active_stop_task,
                *list(stt_tasks),
            ]
            for bg_task in bg_all:
                if bg_task is not None and not bg_task.done():
                    bg_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await bg_task
            self.stop_playback()
            await asyncio.to_thread(self._audio_focus.release_voice_focus, reason="loop_exit")
            if self._record_proc is not None and self._record_proc.returncode is None:
                with contextlib.suppress(Exception):
                    self._record_proc.terminate()
                    await asyncio.wait_for(self._record_proc.wait(), timeout=1.0)
            self._record_proc = None

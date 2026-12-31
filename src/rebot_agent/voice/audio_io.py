"""Hardware audio I/O controller for ReSpeaker XVF3800 & Linux PulseAudio/PipeWire."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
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
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rebot_agent.core.stop_keywords import classify_stop_intent
from rebot_agent.voice.audio_focus import (
    PAPLAY_CLIENT_NAME,
    PAPLAY_STREAM_NAME,
    AudioFocusManager,
)
from rebot_agent.voice.ipdnet2_doa import (
    USB_6CH_CHANNELS,
    IPDnet2ONNXDoaEngine,
    ReSpeaker6ChProcessor,
    resolve_doa_model_path,
)
from rebot_agent.voice.providers import pcm16_rms
from rebot_agent.voice.respeaker_doa import (
    ReSpeakerDoaReader,
    ReSpeakerDoaReading,
    configure_respeaker_6ch_mode,
)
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


def extract_6ch_channel_pcm16(raw_6ch_pcm: bytes, channel_idx: int) -> bytes:
    """Extract a single mono int16 PCM channel (0..5) from interleaved 6ch s16le bytes."""
    stride = USB_6CH_CHANNELS * SAMPLE_WIDTH
    if channel_idx < 0 or channel_idx >= USB_6CH_CHANNELS or len(raw_6ch_pcm) < stride:
        return raw_6ch_pcm
    usable = (len(raw_6ch_pcm) // stride) * stride
    samples = memoryview(raw_6ch_pcm[:usable]).cast("h")
    return samples[channel_idx::USB_6CH_CHANNELS].tobytes()


def find_respeaker_alsa_capture_device(
    *,
    vid: int = 0x2886,
    pid: int | None = None,
) -> str | None:
    """Find the direct ALSA `hw:<card>,0` capture device for ReSpeaker XVF3800 via sysfs USB VID."""
    from pathlib import Path

    vid_hex = f"{int(vid):04x}"
    pid_hex = f"{int(pid):04x}" if pid is not None else None
    sound_root = Path("/sys/class/sound")
    if sound_root.is_dir():
        for card_dir in sorted(sound_root.glob("card[0-9]*")):
            m = re.match(r"card(\d+)$", card_dir.name)
            if not m:
                continue
            card_num = int(m.group(1))
            for rel in ("device/../idVendor", "device/idVendor"):
                vpath = card_dir / rel
                if vpath.is_file():
                    try:
                        if vpath.read_text().strip().lower() == vid_hex:
                            if pid_hex is not None:
                                ppath = vpath.parent / "idProduct"
                                if not ppath.is_file() or ppath.read_text().strip().lower() != pid_hex:
                                    continue
                            return f"hw:{card_num},0"
                    except OSError:
                        pass

    if shutil.which("arecord") is not None:
        try:
            out = subprocess.check_output(["arecord", "-l"], env=_c_env(), text=True, timeout=3.0)
            for line in out.splitlines():
                low = line.lower()
                if any(k in low for k in ("c16k6ch", "respeaker", "xvf3800", "seeed")):
                    mc = re.search(r"card\s+(\d+):", line)
                    md = re.search(r"device\s+(\d+):", line)
                    if mc:
                        return f"hw:{mc.group(1)},{md.group(1) if md else '0'}"
        except Exception:
            pass
    return None


def ensure_respeaker_6ch_alsa_mode(
    *,
    vid: int = 0x2886,
    pid: int | None = None,
) -> dict[str, Any]:
    """Configure PipeWire to output-only (`output:analog-stereo`) so direct ALSA 6ch capture has zero dropouts.

    Why: PipeWire's `pro-audio` profile causes ~44% periodic zero-block dropouts on 16 kHz USB 6ch
    capture, while `analog-surround-51` scrambles rear/center/LFE channel order and mutes channels.
    Switching PipeWire to `output:analog-stereo` keeps `paplay` full-duplex playback working while
    releasing ALSA `hw:<card>,0` capture for bit-exact, zero-dropout `arecord -c 6`.
    """
    alsa_dev = find_respeaker_alsa_capture_device(vid=vid, pid=pid)
    if shutil.which("pactl") is None:
        return {"ok": alsa_dev is not None, "changed": False, "alsa_device": alsa_dev, "reason": "pactl_not_found"}
    try:
        raw = subprocess.check_output(["pactl", "list", "cards"], env=_c_env(), text=True, timeout=3.0)
    except Exception as exc:
        return {"ok": False, "changed": False, "alsa_device": alsa_dev, "reason": str(exc)}

    card_name = ""
    active_profile = ""
    has_out_only = False
    cur_name = ""
    cur_desc = ""
    cur_active = ""
    cur_out_only = False

    def _flush() -> None:
        nonlocal card_name, active_profile, has_out_only
        combined = f"{cur_name} {cur_desc}".lower()
        if cur_name and any(k in combined for k in ("respeaker", "xvf3800", "c16k6ch", "seeed")):
            card_name = cur_name
            active_profile = cur_active
            has_out_only = cur_out_only

    for line in raw.splitlines():
        s = line.strip()
        if s.startswith("Card #"):
            _flush()
            cur_name = cur_desc = cur_active = ""
            cur_out_only = False
        elif s.startswith("Name:"):
            cur_name = s.split("Name:", 1)[1].strip()
        elif s.startswith("device.description ="):
            cur_desc = s.split("=", 1)[1].strip().strip('"')
        elif s.startswith("output:analog-stereo:"):
            cur_out_only = True
        elif s.startswith("Active Profile:"):
            cur_active = s.split("Active Profile:", 1)[1].strip()
    _flush()

    if not card_name:
        return {"ok": alsa_dev is not None, "changed": False, "alsa_device": alsa_dev, "reason": "respeaker_card_not_found"}
    if not has_out_only:
        return {"ok": False, "changed": False, "card": card_name, "alsa_device": alsa_dev, "reason": "output_analog_stereo_unavailable"}
    if active_profile == "output:analog-stereo":
        return {"ok": True, "changed": False, "card": card_name, "profile": "output:analog-stereo", "alsa_device": alsa_dev}

    try:
        subprocess.check_call(
            ["pactl", "set-card-profile", card_name, "output:analog-stereo"],
            env=_c_env(),
            timeout=3.0,
        )
        time.sleep(0.35)
        logger.info(
            "Switched ReSpeaker PipeWire card '%s' profile: %s -> output:analog-stereo (direct ALSA capture=%s)",
            card_name,
            active_profile,
            alsa_dev,
        )
        return {"ok": True, "changed": True, "card": card_name, "profile": "output:analog-stereo", "alsa_device": alsa_dev}
    except Exception as exc:
        logger.warning("Failed to switch ReSpeaker card '%s' to output:analog-stereo: %s", card_name, exc)
        return {"ok": False, "changed": False, "card": card_name, "alsa_device": alsa_dev, "reason": str(exc)}


def _build_capture_cmd(
    *,
    capture_channels: int,
    in_dev: str,
    latency_msec: int = 30,
) -> list[str]:
    """Build subprocess capture command: direct ALSA `arecord` for 6ch `hw:*`, else `parecord`."""
    if capture_channels == USB_6CH_CHANNELS and in_dev.startswith("hw:") and shutil.which("arecord") is not None:
        period_us = max(10000, int(latency_msec) * 1000)
        buffer_us = max(period_us * 4, 120000)
        return [
            "arecord",
            "-q",
            "-D",
            in_dev,
            "-f",
            "S16_LE",
            "-r",
            str(SAMPLE_RATE),
            "-c",
            str(USB_6CH_CHANNELS),
            "-t",
            "raw",
            f"--period-time={period_us}",
            f"--buffer-time={buffer_us}",
        ]
    cmd = [
        "parecord",
        "--raw",
        f"--latency-msec={latency_msec}",
        "--format=s16le",
        f"--rate={SAMPLE_RATE}",
        f"--channels={capture_channels}",
    ]
    if capture_channels == USB_6CH_CHANNELS:
        cmd.append("--channel-map=aux0,aux1,aux2,aux3,aux4,aux5")
    if in_dev:
        cmd.append(f"--device={in_dev}")
    return cmd


def generate_wake_chime_wav(rate: int = SAMPLE_RATE) -> bytes:
    """Generate a soft, warm overlapping two-note marimba/chime WAV for wake confirmation."""
    total_sec = 0.34
    n_total = max(1, int(round(rate * total_sec)))
    buf = [0.0] * n_total

    # Warm open fifth (G4 -> D5) with gentle overlap, soft cosine attack, and natural exponential decay
    notes: list[tuple[float, float, float, float, float, float]] = [
        # (start_sec, dur_sec, freq_hz, amp, attack_sec, decay_tau_sec)
        (0.000, 0.230, 392.00, 3600.0, 0.022, 0.095),
        (0.085, 0.255, 587.33, 4100.0, 0.025, 0.115),
    ]
    for start_sec, dur_sec, freq_hz, amp, attack_sec, tau_sec in notes:
        i0 = int(round(start_sec * rate))
        n_note = max(1, int(round(dur_sec * rate)))
        n_att = max(1, int(round(attack_sec * rate)))
        n_tail = max(1, int(round(0.035 * rate)))
        for k in range(n_note):
            idx = i0 + k
            if idx >= n_total:
                break
            t = k / rate
            # Smooth raised-cosine attack (zero click) * natural exponential decay
            att = 0.5 * (1.0 - math.cos(math.pi * k / n_att)) if k < n_att else 1.0
            dec = math.exp(-t / tau_sec)
            tail = (
                0.5 * (1.0 + math.cos(math.pi * (k - (n_note - n_tail)) / n_tail))
                if k >= n_note - n_tail
                else 1.0
            )
            env = att * dec * tail
            # Fundamental + subtle warm 2nd harmonic that decays twice as fast (acoustic bell/marimba feel)
            h1 = math.sin(2.0 * math.pi * freq_hz * t)
            h2 = 0.10 * math.exp(-t / (tau_sec * 0.45)) * math.sin(4.0 * math.pi * freq_hz * t)
            buf[idx] += amp * env * (h1 + h2)

    pcm = bytearray(n_total * 2)
    for idx, val in enumerate(buf):
        clamped = max(-32767, min(32767, int(round(val))))
        struct.pack_into("<h", pcm, idx * 2, clamped)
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
        processor_6ch_factory: Callable[..., ReSpeaker6ChProcessor] | None = None,
        data_dir: Path | None = None,
        root_dir: Path | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._doa_reader = doa_reader or ReSpeakerDoaReader()
        self._audio_focus = audio_focus or AudioFocusManager(event_bus=event_bus)
        self._processor_6ch_factory = processor_6ch_factory
        self._data_dir: Path | None = Path(data_dir) if data_dir is not None else None
        self._root_dir: Path | None = Path(root_dir) if root_dir is not None else None
        self._processor_6ch: ReSpeaker6ChProcessor | None = None
        self._doa_source: str = "respeaker_usb"
        self._doa_barge_in_count: int = 0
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
        self._current_kws_rms: float = 0.0
        self._peak_kws_rms: float = 0.0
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
        self._stt_recording_dir: str = ""
        self._stt_saved_count: int = 0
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
        """Read current DoA angle (live IPDnet2 ONNX in 6ch mode, else ReSpeaker USB)."""
        if (
            self._active_input_channel == "6ch"
            and self._processor_6ch is not None
            and self._processor_6ch.last_reading is not None
        ):
            reading = self._processor_6ch.last_reading.model_copy(deep=True)
            self._last_doa = reading
            if reading.available:
                self._event_bus.publish_threadsafe(
                    "voice.doa_updated", reading.model_dump(), source="ipdnet2_doa", priority=55
                )
            return reading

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
            "current_kws_rms": round(self._current_kws_rms, 1),
            "peak_kws_rms": round(self._peak_kws_rms, 1),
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
            "doa_source": self._doa_source,
            "doa_barge_in_count": self._doa_barge_in_count,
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
            "stt_recording_dir": self._stt_recording_dir,
            "stt_saved_count": self._stt_saved_count,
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
        ch_mode = (input_channel or "mono").strip().lower()
        if ch_mode == "6ch":
            prep = await asyncio.to_thread(ensure_respeaker_6ch_alsa_mode)
            await asyncio.to_thread(configure_respeaker_6ch_mode)
            in_dev = str(prep.get("alsa_device") or "")
            if not in_dev:
                in_dev, _ = await asyncio.to_thread(self.resolve_devices, input_device, "auto")
        else:
            if shutil.which("parecord") is None:
                raise RuntimeError("未找到系统录音工具 parecord（pulseaudio-utils）。")
            in_dev, _ = await asyncio.to_thread(self.resolve_devices, input_device, "auto")
        capture_channels = (
            USB_6CH_CHANNELS if ch_mode == "6ch" else (2 if ch_mode in ("left", "right", "dual") else CHANNELS)
        )
        cmd = _build_capture_cmd(capture_channels=capture_channels, in_dev=in_dev, latency_msec=30 if ch_mode == "6ch" else 100)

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
        if capture_channels == USB_6CH_CHANNELS:
            # Stream in 30ms frames through 6ch processor to match live KWS / MVDR+PEM STT pipeline
            fallback_ch = 2 if dual_role == "kws" else 0
            try:
                proc6 = self._create_6ch_processor(None)
                if proc6 is not None:
                    step_b = FRAME_BYTES * USB_6CH_CHANNELS
                    out_buf = bytearray()
                    for off in range(0, len(raw_pcm), step_b):
                        res6 = proc6.process_frame(raw_pcm[off : off + step_b])
                        out_buf.extend(res6.kws_pcm if dual_role == "kws" else res6.speech_pcm)
                    pcm = bytes(out_buf)
                else:
                    pcm = extract_6ch_channel_pcm16(raw_pcm, fallback_ch)
            except Exception:
                pcm = extract_6ch_channel_pcm16(raw_pcm, fallback_ch)
        else:
            extract_target = ("right" if dual_role == "kws" else "left") if ch_mode == "dual" else ch_mode
            pcm = extract_channel_pcm16(raw_pcm, extract_target) if capture_channels == 2 else raw_pcm
        return pcm_to_wav_bytes(pcm)

    def _create_6ch_processor(
        self,
        cfg: VoiceConfig | None,
        *,
        voice_pipeline: Any | None = None,
    ) -> ReSpeaker6ChProcessor | None:
        if self._processor_6ch_factory is not None:
            return self._processor_6ch_factory(cfg)
        model_spec = str(getattr(cfg, "doa_onnx_model_path", "") or "") if cfg is not None else ""
        eff_root_dir = self._root_dir or getattr(voice_pipeline, "_root_dir", None)
        eff_data_dir = self._data_dir or getattr(voice_pipeline, "_data_dir", None)
        model_path = resolve_doa_model_path(
            model_spec,
            root_dir=eff_root_dir,
            data_dir=eff_data_dir,
        )
        if not model_path.is_file():
            logger.warning("IPDnet2 ONNX DoA model not found at '%s'; 6ch DOA/MVDR disabled.", model_path)
            return None
        logger.info("Using 6ch IPDnet2 ONNX DoA model: %s", model_path)
        mse_th = getattr(cfg, "doa_mse_threshold", None) if cfg is not None else None
        num_threads = int(getattr(cfg, "doa_onnx_num_threads", 2)) if cfg is not None else 2
        offset = float(getattr(cfg, "doa_angle_offset_deg", 0.0)) if cfg is not None else 0.0
        flip = bool(getattr(cfg, "doa_flip_sign", False)) if cfg is not None else False
        engine = IPDnet2ONNXDoaEngine(
            model_path,
            mse_thresh=mse_th,
            num_threads=num_threads,
            angle_offset_deg=offset,
            flip_sign=flip,
        )
        return ReSpeaker6ChProcessor(
            engine,
            angle_offset_deg=offset,
            flip_sign=flip,
            mse_thresh=mse_th,
            speech_source=(
                str(getattr(cfg, "audio_6ch_speech_source", "mvdr_pem") or "mvdr_pem")
                if cfg is not None
                else "mvdr_pem"
            ),
            speech_gain=float(getattr(cfg, "audio_6ch_speech_gain", 4.5)) if cfg is not None else 4.5,
            speech_hpf_hz=float(getattr(cfg, "audio_6ch_speech_hpf_hz", 90.0)) if cfg is not None else 90.0,
            pem_floor=float(getattr(cfg, "audio_6ch_pem_floor", 0.28)) if cfg is not None else 0.28,
        )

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
        in_channel = str(getattr(cfg, "audio_input_channel", "mono") or "mono").strip().lower()
        if in_channel not in ("mono", "left", "right", "dual", "6ch"):
            in_channel = "mono"
        alsa_6ch_dev = ""
        if in_channel == "6ch":
            pw_res = await asyncio.to_thread(
                ensure_respeaker_6ch_alsa_mode,
                vid=cfg.doa_usb_vid,
                pid=cfg.doa_usb_pid,
            )
            usb_res = await asyncio.to_thread(
                configure_respeaker_6ch_mode,
                vid=cfg.doa_usb_vid,
                pid=cfg.doa_usb_pid,
            )
            alsa_6ch_dev = str(pw_res.get("alsa_device") or "")
            logger.info("ReSpeaker 6ch hardware prep: alsa_pipewire=%s usb=%s", pw_res, usb_res)
        in_dev, out_dev = self.resolve_devices(cfg.audio_input_device, cfg.audio_output_device)
        if in_channel == "6ch" and alsa_6ch_dev and shutil.which("arecord") is not None:
            in_dev = alsa_6ch_dev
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
        capture_channels = (
            USB_6CH_CHANNELS if ch_mode == "6ch" else (2 if ch_mode in ("left", "right", "dual") else CHANNELS)
        )
        read_frame_bytes = FRAME_BYTES * capture_channels
        cmd = _build_capture_cmd(capture_channels=capture_channels, in_dev=in_dev, latency_msec=30)

        announce_queue: asyncio.Queue[tuple[str, str, str | None, str]] = asyncio.Queue(maxsize=32)
        playback_lock = asyncio.Lock()
        fg_turn_lock = asyncio.Lock()
        stt_save_lock = asyncio.Lock()
        latest_step_by_task: dict[str, str] = {}
        finished_tasks: set[str] = set()
        suppressed_cancel_tasks: set[str] = set()
        reported_in_turn_tasks: set[str] = set()
        safe_sid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(session_id or "session")).strip("_") or "session"
        session_started_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        stt_save_seq = 0
        self._stt_recording_dir = ""
        self._stt_saved_count = 0

        def _resolve_stt_session_dir(cfg_obj: Any) -> Path | None:
            if not bool(getattr(cfg_obj, "save_stt_audio_enabled", False)):
                return None
            raw_dir = str(
                getattr(cfg_obj, "save_stt_audio_dir", "data/stt_recordings") or "data/stt_recordings"
            ).strip()
            expanded = Path(os.path.expandvars(raw_dir)).expanduser()
            if expanded.is_absolute():
                base_dir = expanded
            else:
                eff_data_dir = self._data_dir or getattr(voice_pipeline, "_data_dir", None)
                eff_root_dir = self._root_dir or getattr(voice_pipeline, "_root_dir", None) or Path.cwd()
                norm_raw = raw_dir.replace("\\", "/")
                if eff_data_dir is not None and (norm_raw == "data" or norm_raw.startswith("data/")):
                    sub = norm_raw[len("data/") :] if norm_raw.startswith("data/") else ""
                    base_dir = (Path(eff_data_dir) / sub) if sub else Path(eff_data_dir)
                else:
                    base_dir = Path(eff_root_dir) / expanded
            return base_dir / f"{session_started_stamp}_{safe_sid}"

        def _write_stt_wav_sync(path: Path, data: bytes) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

        def _append_stt_manifest_sync(manifest_path: Path, record: dict[str, Any]) -> None:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            with manifest_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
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
                        if not wake_replying and not in_speech:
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
                        if not wake_replying and not in_speech:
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
                        # Refresh awake window BEFORE proactive playback begins for voice-initiated
                        # tasks/subagents so DOA barge-in stays active even if arm motion exceeded 10s.
                        if (
                            (kind == "task_result" and (task_id in voice_initiated_tasks or self._awake_until_mono > 0.0))
                            or (kind == "subagent_result" and (task_id in voice_initiated_jobs or self._awake_until_mono > 0.0))
                            or (kind == "task_step" and (task_id in voice_initiated_tasks or self._awake_until_mono > 0.0))
                        ):
                            refresh_awake_window()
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
                            refresh_awake_window()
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
                        logger.info(
                            "Empty STT transcript in voice turn; returning silently to %s.",
                            idle_listen_state(),
                        )
                        self._set_state(idle_listen_state())
                    return

                turn_woken = True
                if player is not None and turn.get("streamed_audio"):
                    await player.finish()
                elif should_play and turn.get("tts_chunks"):
                    async with playback_lock:
                        playing = True
                        refresh_awake_window()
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
                    if not wake_replying and not in_speech:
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
            raw_6ch_pcm: bytes = b"",
            save_index: int = 0,
        ) -> None:
            """Layer-0 concurrent STT + post-listening DoA update + zero-LLM stop bypass + Layer-1 dispatch."""
            nonlocal active_fg_task, active_stop_task, stt_save_seq

            def _extract_doa(reading: ReSpeakerDoaReading | None) -> int | None:
                if reading is not None and reading.available and reading.adjusted_doa_deg is not None:
                    return int(reading.adjusted_doa_deg)
                return None

            wav_bytes = pcm_to_wav_bytes(pcm)
            pcm_rms_val = pcm16_rms(pcm)
            duration_ms = int(round(len(pcm) / float(SAMPLE_RATE * SAMPLE_WIDTH) * 1000.0))
            used_live_stt = active_live_stt is not None
            saved_wav_path: Path | None = None
            saved_6ch_path: Path | None = None
            saved_index = save_index
            saved_wake_count = self._wake_count
            saved_ts_iso = datetime.now().isoformat(timespec="milliseconds")
            cfg_now = voice_pipeline.config
            rec_dir = _resolve_stt_session_dir(cfg_now)
            if rec_dir is not None:
                if saved_index <= 0:
                    stt_save_seq += 1
                    saved_index = stt_save_seq
                hms = datetime.now().strftime("%H%M%S")
                fname = f"{saved_index:04d}_w{saved_wake_count:02d}_{hms}_{duration_ms}ms.wav"
                saved_wav_path = rec_dir / fname
                try:
                    async with stt_save_lock:
                        await asyncio.to_thread(_write_stt_wav_sync, saved_wav_path, wav_bytes)
                        if ch_mode == "6ch" and raw_6ch_pcm:
                            fname_6ch = fname.replace(".wav", "_6ch.wav")
                            saved_6ch_path = rec_dir / fname_6ch
                            wav_6ch_bytes = pcm_to_wav_bytes(
                                raw_6ch_pcm, rate=SAMPLE_RATE, channels=USB_6CH_CHANNELS
                            )
                            await asyncio.to_thread(_write_stt_wav_sync, saved_6ch_path, wav_6ch_bytes)
                    self._stt_recording_dir = str(rec_dir)
                    self._stt_saved_count += 1
                    logger.info(
                        "Saved STT audio #%d: %s (%dms, rms=%.1f%s)",
                        saved_index,
                        saved_wav_path,
                        duration_ms,
                        pcm_rms_val,
                        f", raw6ch={saved_6ch_path.name}" if saved_6ch_path is not None else "",
                    )
                except Exception as exc:
                    logger.warning("Failed to save STT audio to %s: %s", saved_wav_path, exc)
                    saved_wav_path = None
                    saved_6ch_path = None

            stt_res = None
            stt_text_for_manifest = ""
            stt_err_for_manifest = ""
            manifest_doa: int | None = None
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
                        stt_err_for_manifest = str(exc) or type(exc).__name__
                        self._set_state(idle_listen_state(), error=stt_err_for_manifest)
                        return

                text = (stt_res.text or "").strip() if stt_res is not None else ""
                stt_text_for_manifest = text
                if stt_res is not None and not text:
                    logger.info(
                        "STT returned empty transcript (pcm_bytes=%d, rms=%.1f); returning silently to %s.",
                        len(pcm),
                        pcm_rms_val,
                        idle_listen_state(),
                    )
                    if doa_read_task is not None and not doa_read_task.done():
                        with contextlib.suppress(TimeoutError, Exception):
                            manifest_doa = _extract_doa(
                                await asyncio.wait_for(asyncio.shield(doa_read_task), timeout=0.5)
                            )
                    elif doa_read_task is not None and doa_read_task.done() and not doa_read_task.cancelled():
                        with contextlib.suppress(Exception):
                            manifest_doa = _extract_doa(doa_read_task.result())
                    if not has_active_turn() or len(stt_tasks) <= 1:
                        self._set_state(idle_listen_state())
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
                    manifest_doa = stop_doa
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
                manifest_doa = turn_doa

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
                if saved_wav_path is not None:
                    rec_meta = {
                        "index": saved_index,
                        "wake_count": saved_wake_count,
                        "timestamp": saved_ts_iso,
                        "file": saved_wav_path.name,
                        **({"file_6ch": saved_6ch_path.name} if saved_6ch_path is not None else {}),
                        "duration_ms": duration_ms,
                        "pcm_bytes": len(pcm),
                        "rms": round(pcm_rms_val, 1),
                        "channel_mode": ch_mode,
                        "speech_source": (
                            str(getattr(voice_pipeline.config, "audio_6ch_speech_source", "mvdr_pem") or "mvdr_pem")
                            if ch_mode == "6ch"
                            else ch_mode
                        ),
                        "doa_deg": manifest_doa,
                        "wake_word": wake_word or "",
                        "used_live_stt": used_live_stt,
                        "transcript": stt_text_for_manifest,
                        "error": stt_err_for_manifest,
                    }
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(
                            _append_stt_manifest_sync,
                            saved_wav_path.parent / "manifest.jsonl",
                            rec_meta,
                        )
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

            retro_ms = int(getattr(voice_pipeline.config, "audio_6ch_retro_preroll_ms", 450))
            retro_frames = max(0, int(round(retro_ms / FRAME_MS)))
            pre_roll: deque[bytes] = deque(maxlen=10)  # ~300ms mono pre-roll
            pre_roll_6ch: deque[bytes] = deque(maxlen=max(10, retro_frames))  # ~450ms raw 6ch pre-roll
            utterance_raw_6ch = bytearray()
            preroll_rebeamformed = False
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
            barge_in_grace_frames = 0
            live_stt_sent_bytes = 0
            live_stt_failed = False
            tail_keep_frames = 8  # ~240ms tail so soft Chinese final syllables aren't clipped
            max_speech_frames = int(12.0 * 1000 / FRAME_MS)
            min_speech_bytes = int(SAMPLE_RATE * SAMPLE_WIDTH * 0.35)
            min_active_speech_frames = 5  # ~150ms of actual speech frames required before STT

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

            processor_6ch: ReSpeaker6ChProcessor | None = None
            if ch_mode == "6ch":
                try:
                    processor_6ch = await asyncio.to_thread(
                        self._create_6ch_processor,
                        voice_pipeline.config,
                        voice_pipeline=voice_pipeline,
                    )
                except Exception as exc:
                    logger.warning("Failed to initialize 6ch IPDnet2 DOA processor (%s); falling back to CH1/CH3.", exc)
                    processor_6ch = None
            self._processor_6ch = processor_6ch
            self._doa_source = "ipdnet2_onnx" if processor_6ch is not None else "respeaker_usb"
            last_doa_publish_mono = 0.0
            last_doa_log_mono = 0.0
            last_kws_log_mono = 0.0
            prev_playing = False
            playing_started_mono = 0.0
            recent_active_doa_reading: ReSpeakerDoaReading | None = None
            recent_active_doa_mono = 0.0
            utterance_doa_reading: ReSpeakerDoaReading | None = None

            while self._listening:
                raw_frame = await proc.stdout.readexactly(read_frame_bytes)
                cfg = voice_pipeline.config
                if playing and not prev_playing:
                    playing_started_mono = time.monotonic()
                    if processor_6ch is not None:
                        processor_6ch.clear_barge_history()
                prev_playing = playing
                if (playing or in_speech or has_active_turn()) and not wake_replying and self._awake_until_mono > 0.0:
                    # Keep the active conversation window alive throughout speech capture,
                    # STT/LLM processing, and TTS playback so DOA barge-in never turns off
                    # mid-turn and KWS never re-arms during an active dialogue reply.
                    refresh_awake_window()
                current_6ch_steer_deg: float | None = None
                if ch_mode == "6ch":
                    if processor_6ch is not None:
                        res6 = await asyncio.to_thread(
                            processor_6ch.process_frame,
                            raw_frame,
                            angle_offset_deg=cfg.doa_angle_offset_deg,
                            flip_sign=bool(getattr(cfg, "doa_flip_sign", False)),
                            mse_thresh=getattr(cfg, "doa_mse_threshold", None),
                        )
                        frame = res6.speech_pcm
                        kws_frame = res6.kws_pcm
                        current_6ch_steer_deg = res6.steer_deg
                        if res6.doa_reading is not None:
                            self._last_doa = res6.doa_reading
                            now_d = time.monotonic()
                            if res6.doa_reading.speech_detected:
                                recent_active_doa_reading = res6.doa_reading
                                recent_active_doa_mono = now_d
                                if in_speech:
                                    utterance_doa_reading = res6.doa_reading
                            if res6.doa_reading.speech_detected or (now_d - last_doa_publish_mono) >= 0.5:
                                last_doa_publish_mono = now_d
                                self._event_bus.publish_threadsafe(
                                    "voice.doa_updated",
                                    res6.doa_reading.model_dump(),
                                    source="ipdnet2_doa",
                                    priority=55,
                                )
                    else:
                        frame = extract_6ch_channel_pcm16(raw_frame, 0)
                        kws_frame = extract_6ch_channel_pcm16(raw_frame, 2)
                elif ch_mode == "dual":
                    frame = extract_channel_pcm16(raw_frame, "left")
                    kws_frame = extract_channel_pcm16(raw_frame, "right")
                else:
                    frame = extract_channel_pcm16(raw_frame, ch_mode) if capture_channels == 2 else raw_frame
                    kws_frame = frame
                rms = pcm16_rms(frame)
                self._current_rms = rms
                self._peak_rms = max(self._peak_rms * 0.96, rms)
                kws_rms = pcm16_rms(kws_frame)
                self._current_kws_rms = kws_rms
                self._peak_kws_rms = max(self._peak_kws_rms * 0.96, kws_rms)
                if (
                    ch_mode == "6ch"
                    and processor_6ch is not None
                    and processor_6ch.last_step is not None
                    and processor_6ch.last_step.speech_detected
                    and (time.monotonic() - last_doa_log_mono) >= 0.5
                ):
                    last_doa_log_mono = time.monotonic()
                    st_d = processor_6ch.last_step
                    logger.info(
                        "[6ch DOA] azi=%.1f° mse=%.3f ch1_rms=%.1f speech_rms=%.1f kws_rms=%.1f ref_rms=%.1f playing=%s",
                        st_d.adjusted_azi_deg,
                        st_d.mse,
                        res6.ch1_rms,
                        rms,
                        kws_rms,
                        res6.ref_rms,
                        playing,
                    )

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
                    pre_roll_6ch.clear()
                    speech_buf.clear()
                    utterance_raw_6ch.clear()
                    preroll_rebeamformed = False
                    reset_vad_stream(vad_provider)
                    in_speech = False
                    onset_hits = 0
                    active_speech_frames = 0
                    silence_frames = 0
                    barge_in_grace_frames = 0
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
                    barge_mode = str(getattr(cfg, "barge_in_mode", "speech") or "speech").strip().lower()
                    use_doa_barge_active = (
                        barge_mode != "wake_word"
                        and ch_mode == "6ch"
                        and processor_6ch is not None
                        and bool(getattr(cfg, "doa_barge_in_enabled", True))
                    )
                    # During active-conversation playback:
                    # - In `wake_word` mode, keep KWS active so only wake words can interrupt playback
                    #   (still protected by IPDnet2 DOA anti-echo gating).
                    # - In 6ch `speech` (DOA-barge-in) mode, skip KWS while awake playback runs so
                    #   low-threshold KWS never false-triggers on TTS echo.
                    need_oww = not in_speech and (
                        (playing and (not use_doa_barge_active or now_mono >= self._awake_until_mono))
                        or now_mono >= self._awake_until_mono
                    )
                    if need_oww:
                        oww_buf.extend(kws_frame)
                        while len(oww_buf) >= OWW_CHUNK_BYTES:
                            chunk = bytes(oww_buf[:OWW_CHUNK_BYTES])
                            del oww_buf[:OWW_CHUNK_BYTES]
                            match = await asyncio.to_thread(wake_provider.detect_audio_chunk, chunk)
                            if match.scores:
                                self._last_wake_scores = match.scores
                                top_name, top_live = max(match.scores.items(), key=lambda kv: kv[1])
                                self._peak_wake_score = max(self._peak_wake_score * 0.94, top_live)
                                if top_live >= 0.08 and (time.monotonic() - last_kws_log_mono) >= 0.4:
                                    last_kws_log_mono = time.monotonic()
                                    logger.info(
                                        "[KWS] %s=%.4f (thr=%.2f, ch1_rms=%.1f, kws_rms=%.1f, ch=%s)",
                                        top_name,
                                        top_live,
                                        match.threshold,
                                        rms,
                                        kws_rms,
                                        ch_mode,
                                    )
                            if match.detected:
                                wake_doa: int | None = None
                                if (
                                    ch_mode == "6ch"
                                    and recent_active_doa_reading is not None
                                    and (time.monotonic() - recent_active_doa_mono) <= 1.2
                                    and recent_active_doa_reading.adjusted_doa_deg is not None
                                ):
                                    wake_doa = int(recent_active_doa_reading.adjusted_doa_deg)
                                # During 6ch playback (e.g. proactive announcement while asleep), reject
                                # low-confidence KWS hits (< 0.55) if IPDnet2 DOA saw no human speech.
                                if (
                                    playing
                                    and ch_mode == "6ch"
                                    and processor_6ch is not None
                                    and wake_doa is None
                                    and match.score < 0.55
                                ):
                                    logger.info(
                                        "Suppressed playback KWS echo false-wake: %s=%.4f (no IPDnet2 DOA speech)",
                                        match.model_name,
                                        match.score,
                                    )
                                    continue
                                self._wake_count += 1
                                self._awake_until_mono = time.monotonic() + float(
                                    cfg.wake_word_session_timeout_sec
                                )
                                self._last_wake_word = match.model_name
                                self._last_wake_score = match.score
                                self._peak_wake_score = max(self._peak_wake_score, match.score)
                                self._last_wake_at = time.time()
                                self._last_wake_doa_deg = wake_doa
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
                                pre_roll_6ch.clear()
                                speech_buf.clear()
                                utterance_raw_6ch.clear()
                                preroll_rebeamformed = False
                                reset_vad_stream(vad_provider)
                                in_speech = False
                                onset_hits = 0
                                active_speech_frames = 0
                                silence_frames = 0
                                barge_in_grace_frames = 0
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
                    if (
                        not in_speech
                        and not playing
                        and not has_active_turn()
                        and not self._keep_awake_for_teaching
                    ):
                        if now_mono >= self._awake_until_mono:
                            if self._awake_until_mono > 0.0:
                                self._awake_until_mono = 0.0
                            reset_vad_stream(vad_provider)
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
                    barge_mode = str(getattr(cfg, "barge_in_mode", "speech") or "speech").strip().lower()
                    allow_barge = (
                        cfg.barge_in_enabled
                        and barge_mode != "wake_word"
                        and (not use_oww or time.monotonic() < self._awake_until_mono)
                    )
                    use_doa_barge = (
                        ch_mode == "6ch"
                        and processor_6ch is not None
                        and bool(getattr(cfg, "doa_barge_in_enabled", True))
                    )
                    doa_barge_triggered = False
                    doa_barge_info: tuple[float | None, float, float] = (None, 1.0, 360.0)
                    doa_barge_frames = max(1, int(getattr(cfg, "doa_barge_in_frames", 3)))
                    doa_barge_window = max(doa_barge_frames, int(getattr(cfg, "doa_barge_in_window_frames", 5)))
                    if allow_barge and use_doa_barge:
                        # In 6ch DOA-barge-in mode, rely exclusively on 4-layer guarded IPDnet2 DOA
                        # (mono Silero VAD on AGC-boosted CH1 cannot distinguish residual TTS echo
                        # from user speech and would cause self-interruption).
                        reset_vad_stream(vad_provider)
                        grace_sec = float(getattr(cfg, "doa_barge_in_grace_sec", 0.40))
                        min_kws_rms = float(getattr(cfg, "doa_barge_in_min_kws_rms", 80.0))
                        max_mse = float(getattr(cfg, "doa_barge_in_mse_threshold", 0.18))
                        max_spread = float(getattr(cfg, "doa_barge_in_max_spread_deg", 35.0))
                        if (time.monotonic() - playing_started_mono) >= grace_sec and kws_rms >= min_kws_rms:
                            ok_c, mean_deg, max_mse_c, spread_c = processor_6ch.eval_barge_cluster(
                                required_frames=doa_barge_frames,
                                window_frames=doa_barge_window,
                                max_mse=max_mse,
                                max_spread_deg=max_spread,
                            )
                            if ok_c:
                                doa_barge_triggered = True
                                doa_barge_info = (mean_deg, max_mse_c, spread_c)

                    is_barge_speech = False
                    if allow_barge and not use_doa_barge:
                        if use_silero and vad_provider is not None:
                            barge_prob = await eval_silero_prob(vad_provider, frame)
                            if barge_prob is not None:
                                barge_threshold = min(0.95, max(silero_threshold + 0.15, 0.65))
                                is_barge_speech = barge_prob >= barge_threshold
                            else:
                                is_barge_speech = rms >= threshold * 1.8
                        else:
                            is_barge_speech = rms >= threshold * 1.8
                    elif not allow_barge:
                        reset_vad_stream(vad_provider)

                    if doa_barge_triggered or is_barge_speech:
                        if not doa_barge_triggered:
                            onset_hits += 1
                        if doa_barge_triggered or onset_hits >= 3:
                            if not doa_barge_triggered:
                                logger.info(
                                    "Mono VAD/RMS barge-in triggered (ch1_rms=%.1f, vad_prob=%.3f)",
                                    rms,
                                    self._current_vad_prob,
                                )
                            if hasattr(voice_pipeline, "interrupt_tts"):
                                voice_pipeline.interrupt_tts()
                            self.stop_playback()
                            refresh_awake_window()
                            if doa_barge_triggered:
                                self._doa_barge_in_count += 1
                                b_deg, b_mse, b_spread = doa_barge_info
                                if processor_6ch is not None:
                                    processor_6ch.clear_barge_history()
                                utterance_doa_reading = recent_active_doa_reading
                                logger.info(
                                    "IPDnet2 DOA double-talk barge-in triggered "
                                    "(azi=%s, spread=%.1f°, max_mse=%.3f, kws_rms=%.1f, frames=%d)",
                                    round(b_deg, 1) if b_deg is not None else None,
                                    b_spread,
                                    b_mse,
                                    kws_rms,
                                    doa_barge_frames,
                                )
                                self._event_bus.publish_threadsafe(
                                    "voice.barge_in_triggered",
                                    {
                                        "source": "ipdnet2_doa",
                                        "doa_deg": round(b_deg) % 360 if b_deg is not None else None,
                                        "spread_deg": round(b_spread, 1),
                                        "mse": round(b_mse, 4),
                                        "kws_rms": round(kws_rms, 1),
                                        "streak": doa_barge_frames,
                                        "session_id": session_id,
                                    },
                                    source="ipdnet2_doa",
                                    priority=75,
                                )
                            onset_hits = 0
                            in_speech = True
                            active_speech_frames = 5 if doa_barge_triggered else 3
                            silence_frames = 0
                            barge_in_grace_frames = 14 if doa_barge_triggered else 0
                            live_stt_sent_bytes = 0
                            live_stt_failed = False
                            # On DOA barge-in with 6ch MVDR+PEM, retroactively re-beamform up to
                            # `retro_frames` (~450ms) of raw 6ch pre-roll toward the newly locked
                            # raw DOA angle using the frozen playback-adapted R_nn (rescues barge-in
                            # first syllables while nulling playback echo).
                            utterance_raw_6ch.clear()
                            preroll_rebeamformed = False
                            if (
                                doa_barge_triggered
                                and ch_mode == "6ch"
                                and processor_6ch is not None
                                and retro_frames > 0
                                and hasattr(processor_6ch, "rebeamform_preroll")
                            ):
                                kept_6ch_frames = list(pre_roll_6ch)[-retro_frames:]
                                kept_6ch_frames.append(raw_frame)
                                kept_6ch = b"".join(kept_6ch_frames)
                                utterance_raw_6ch.extend(kept_6ch)
                                raw_steer = current_6ch_steer_deg
                                if raw_steer is None:
                                    raw_steer = getattr(processor_6ch, "last_active_raw_deg", None)
                                rebeam = (
                                    await asyncio.to_thread(
                                        processor_6ch.rebeamform_preroll, kept_6ch, raw_steer
                                    )
                                    if raw_steer is not None
                                    else b""
                                )
                                if rebeam:
                                    speech_buf = bytearray(rebeam)
                                    preroll_rebeamformed = True
                                else:
                                    kept_pre = list(pre_roll)[-6:]
                                    speech_buf = bytearray(b"".join(kept_pre))
                                    speech_buf.extend(frame)
                            else:
                                kept_pre = list(pre_roll)[-6:] if doa_barge_triggered else list(pre_roll)
                                speech_buf = bytearray(b"".join(kept_pre))
                                speech_buf.extend(frame)
                                if ch_mode == "6ch":
                                    utterance_raw_6ch.extend(b"".join(list(pre_roll_6ch)[-len(kept_pre) :]))
                                    utterance_raw_6ch.extend(raw_frame)
                            self._set_state("speech_detected")
                    else:
                        onset_hits = 0
                        pre_roll.append(frame)
                        if ch_mode == "6ch":
                            pre_roll_6ch.append(raw_frame)
                    continue

                vad_prob: float | None = None
                if use_silero and vad_provider is not None:
                    vad_prob = await eval_silero_prob(vad_provider, frame)

                if not in_speech:
                    pre_roll.append(frame)
                    if ch_mode == "6ch":
                        pre_roll_6ch.append(raw_frame)
                    speech_hit = (
                        vad_prob >= silero_threshold if vad_prob is not None else (rms >= threshold)
                    )
                    if speech_hit:
                        onset_hits += 1
                        if onset_hits >= 2:
                            in_speech = True
                            if recent_active_doa_reading is not None and (time.monotonic() - recent_active_doa_mono) <= 0.8:
                                utterance_doa_reading = recent_active_doa_reading
                            active_speech_frames = onset_hits
                            silence_frames = 0
                            barge_in_grace_frames = 0
                            live_stt_sent_bytes = 0
                            live_stt_failed = False
                            utterance_raw_6ch.clear()
                            preroll_rebeamformed = False
                            if ch_mode == "6ch":
                                utterance_raw_6ch.extend(b"".join(pre_roll_6ch))
                            speech_buf = bytearray(b"".join(pre_roll))
                            if (
                                ch_mode == "6ch"
                                and processor_6ch is not None
                                and retro_frames > 0
                                and hasattr(processor_6ch, "rebeamform_preroll")
                                and current_6ch_steer_deg is not None
                                and utterance_raw_6ch
                            ):
                                rebeam = await asyncio.to_thread(
                                    processor_6ch.rebeamform_preroll,
                                    bytes(utterance_raw_6ch),
                                    current_6ch_steer_deg,
                                )
                                if rebeam:
                                    speech_buf = bytearray(rebeam)
                                    preroll_rebeamformed = True
                            self._set_state("speech_detected")
                    else:
                        onset_hits = 0
                else:
                    speech_buf.extend(frame)
                    if ch_mode == "6ch":
                        utterance_raw_6ch.extend(raw_frame)
                    is_silence_frame = (
                        vad_prob < silero_neg_threshold
                        if vad_prob is not None
                        else (rms < threshold * 0.60)
                    )
                    if is_silence_frame:
                        if barge_in_grace_frames > 0:
                            barge_in_grace_frames -= 1
                        else:
                            silence_frames += 1
                    else:
                        barge_in_grace_frames = 0
                        silence_frames = 0
                        active_speech_frames += 1

                    # If utterance began before DOA locked (stale > hold_sec), retroactively re-beamform
                    # the buffered 4ch pre-roll + onset frames as soon as fresh DOA locks and BEFORE live_stt starts.
                    if (
                        live_stt is None
                        and not preroll_rebeamformed
                        and ch_mode == "6ch"
                        and processor_6ch is not None
                        and retro_frames > 0
                        and hasattr(processor_6ch, "rebeamform_preroll")
                        and current_6ch_steer_deg is not None
                        and utterance_raw_6ch
                    ):
                        rebeam = await asyncio.to_thread(
                            processor_6ch.rebeamform_preroll,
                            bytes(utterance_raw_6ch),
                            current_6ch_steer_deg,
                        )
                        if rebeam:
                            speech_buf = bytearray(rebeam)
                            preroll_rebeamformed = True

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
                        trim_frames = max(0, silence_frames - tail_keep_frames)
                        trim_bytes = trim_frames * FRAME_BYTES
                        utterance_pcm = bytes(speech_buf[: len(speech_buf) - trim_bytes])
                        trim_6ch_bytes = trim_frames * FRAME_BYTES * USB_6CH_CHANNELS
                        utterance_6ch_pcm = (
                            bytes(utterance_raw_6ch[: max(0, len(utterance_raw_6ch) - trim_6ch_bytes)])
                            if ch_mode == "6ch" and utterance_raw_6ch
                            else b""
                        )
                        if (
                            live_stt is None
                            and not preroll_rebeamformed
                            and ch_mode == "6ch"
                            and processor_6ch is not None
                            and retro_frames > 0
                            and hasattr(processor_6ch, "rebeamform_preroll")
                            and current_6ch_steer_deg is not None
                            and utterance_6ch_pcm
                        ):
                            rebeam = await asyncio.to_thread(
                                processor_6ch.rebeamform_preroll,
                                utterance_6ch_pcm,
                                current_6ch_steer_deg,
                            )
                            if rebeam:
                                utterance_pcm = rebeam
                        captured_active_frames = active_speech_frames
                        speech_buf.clear()
                        utterance_raw_6ch.clear()
                        preroll_rebeamformed = False
                        pre_roll.clear()
                        pre_roll_6ch.clear()
                        reset_vad_stream(vad_provider)
                        in_speech = False
                        onset_hits = 0
                        active_speech_frames = 0
                        silence_frames = 0
                        barge_in_grace_frames = 0
                        live_stt_sent_bytes = 0
                        live_stt_failed = False
                        utterance_rms = pcm16_rms(utterance_pcm)
                        if (
                            len(utterance_pcm) >= min_speech_bytes
                            and captured_active_frames >= min_active_speech_frames
                            and utterance_rms >= 80.0
                        ):
                            # Use captured IPDnet2 utterance DOA in 6ch mode; otherwise poll ReSpeaker USB once.
                            doa_read_task: asyncio.Task[ReSpeakerDoaReading] | None = None
                            if cfg.doa_enabled:
                                if ch_mode == "6ch" and processor_6ch is not None:
                                    snap_doa = utterance_doa_reading or (
                                        recent_active_doa_reading
                                        if (time.monotonic() - recent_active_doa_mono) <= 2.5
                                        else processor_6ch.last_reading
                                    )
                                    utterance_doa_reading = None
                                    if snap_doa is not None:
                                        snap_copy = snap_doa.model_copy(deep=True)

                                        async def _return_cached_doa(
                                            _r: ReSpeakerDoaReading = snap_copy,
                                        ) -> ReSpeakerDoaReading:
                                            return _r

                                        doa_read_task = asyncio.create_task(
                                            _return_cached_doa(),
                                            name="ipdnet2-utterance-doa",
                                        )
                                else:
                                    doa_read_task = asyncio.create_task(
                                        self.read_doa(cfg=cfg),
                                        name="respeaker-utterance-doa",
                                    )
                            else:
                                utterance_doa_reading = None
                            item_wake_word = self._last_wake_word if use_oww else None
                            turn_live_stt = live_stt
                            live_stt = None
                            stt_save_seq += 1
                            utt_save_idx = stt_save_seq
                            stt_t = asyncio.create_task(
                                _handle_captured_utterance(
                                    utterance_pcm,
                                    use_oww,
                                    item_wake_word,
                                    doa_read_task,
                                    turn_live_stt,
                                    utterance_6ch_pcm,
                                    utt_save_idx,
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
            self._processor_6ch = None

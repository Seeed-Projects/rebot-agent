"""Hardware audio I/O controller for ReSpeaker XVF3800 & Linux PulseAudio/PipeWire."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import logging
import os
import shutil
import subprocess
import time
import wave
from collections import deque
from typing import TYPE_CHECKING, Any

from rebot_agent.voice.providers import pcm16_rms

if TYPE_CHECKING:
    from rebot_agent.core.event_bus import EventBus
    from rebot_agent.core.runtime import AgentRuntime
    from rebot_agent.voice.pipeline import VoicePipeline

logger = logging.getLogger("rebot_agent.voice.audio_io")

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit s16le
FRAME_MS = 30
FRAME_BYTES = int(SAMPLE_RATE * SAMPLE_WIDTH * FRAME_MS / 1000)  # 960 bytes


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


class HardwareAudioController:
    """Manages ReSpeaker XVF3800 continuous microphone capture, VAD segmentation, and speaker playback."""

    def __init__(self, event_bus: EventBus) -> None:
        self._event_bus = event_bus
        self._listen_task: asyncio.Task[None] | None = None
        self._record_proc: asyncio.subprocess.Process | None = None
        self._play_proc: subprocess.Popen[bytes] | None = None
        self._ffmpeg_proc: subprocess.Popen[bytes] | None = None

        self._listening: bool = False
        self._state: str = "idle"  # idle | listening | speech_detected | processing | speaking | error
        self._session_id: str = "respeaker_live"
        self._active_input: str = ""
        self._active_output: str = ""
        self._current_rms: float = 0.0
        self._peak_rms: float = 0.0
        self._last_transcript: str = ""
        self._last_reply: str = ""
        self._last_error: str = ""
        self._turns_count: int = 0
        self._updated_at: float = time.time()

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "listening": self._listening,
            "state": self._state,
            "session_id": self._session_id,
            "input_device": self._active_input,
            "output_device": self._active_output,
            "current_rms": round(self._current_rms, 1),
            "peak_rms": round(self._peak_rms, 1),
            "last_transcript": self._last_transcript,
            "last_reply": self._last_reply,
            "last_error": self._last_error,
            "turns_count": self._turns_count,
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
        in_dev = info["recommended_input"] if (not input_pref or input_pref == "auto") else input_pref
        out_dev = info["recommended_output"] if (not output_pref or output_pref == "auto") else output_pref
        return in_dev, out_dev

    async def record_clip(self, *, duration_sec: float = 4.0, input_device: str = "auto") -> bytes:
        """Record a fixed-duration 16kHz mono WAV clip from the selected microphone."""
        if shutil.which("parecord") is None:
            raise RuntimeError("未找到系统录音工具 parecord（pulseaudio-utils）。")
        in_dev, _ = self.resolve_devices(input_device, "auto")
        cmd = [
            "parecord",
            "--raw",
            "--format=s16le",
            f"--rate={SAMPLE_RATE}",
            f"--channels={CHANNELS}",
        ]
        if in_dev:
            cmd.append(f"--device={in_dev}")

        target_bytes = int(SAMPLE_RATE * SAMPLE_WIDTH * max(0.5, min(15.0, duration_sec)))
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        buf = bytearray()
        try:
            assert proc.stdout is not None
            deadline = time.monotonic() + duration_sec + 2.0
            while len(buf) < target_bytes and time.monotonic() < deadline:
                chunk = await asyncio.wait_for(
                    proc.stdout.read(min(4096, target_bytes - len(buf))), timeout=1.5
                )
                if not chunk:
                    break
                buf.extend(chunk)
        finally:
            if proc.returncode is None:
                proc.terminate()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
        if len(buf) < 3200:
            raise RuntimeError("录音采集数据为空，请检查 ReSpeaker 麦克风连接与系统权限。")
        return pcm_to_wav_bytes(bytes(buf))

    def stop_playback(self) -> bool:
        """Immediately halt any active speaker playback (used by Barge-in & stop)."""
        stopped = False
        for attr in ("_play_proc", "_ffmpeg_proc"):
            proc = getattr(self, attr)
            if proc is not None and proc.poll() is None:
                with contextlib.suppress(Exception):
                    proc.terminate()
                    proc.wait(timeout=0.5)
                stopped = True
            setattr(self, attr, None)
        return stopped

    def _play_sync(self, audio_bytes: bytes, mime_type: str, output_device: str) -> None:
        if not audio_bytes or shutil.which("paplay") is None:
            return
        self.stop_playback()
        _, out_dev = self.resolve_devices("auto", output_device)
        paplay_cmd = ["paplay"]
        if out_dev:
            paplay_cmd.append(f"--device={out_dev}")

        if "wav" in mime_type.lower():
            proc = subprocess.Popen(
                paplay_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._play_proc = proc
            try:
                assert proc.stdin is not None
                proc.stdin.write(audio_bytes)
                proc.stdin.close()
                proc.wait(timeout=30.0)
            finally:
                self._play_proc = None
            return

        # Decode MP3 / other formats via ffmpeg -> raw WAV -> paplay
        if shutil.which("ffmpeg") is None:
            logger.warning("ffmpeg not installed; cannot play %s audio locally.", mime_type)
            return
        ff = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "wav", "pipe:1"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert ff.stdout is not None and ff.stdin is not None
        play = subprocess.Popen(
            paplay_cmd,
            stdin=ff.stdout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ff.stdout.close()
        self._ffmpeg_proc = ff
        self._play_proc = play
        try:
            with contextlib.suppress(BrokenPipeError):
                ff.stdin.write(audio_bytes)
                ff.stdin.close()
            play.wait(timeout=30.0)
            ff.wait(timeout=5.0)
        finally:
            self._play_proc = None
            self._ffmpeg_proc = None

    async def play_audio_bytes(
        self, audio_bytes: bytes, *, mime_type: str = "audio/mpeg", output_device: str = "auto"
    ) -> None:
        await asyncio.to_thread(self._play_sync, audio_bytes, mime_type, output_device)

    async def play_tts_chunks(self, chunks: list[dict[str, Any]], *, output_device: str = "auto") -> None:
        if not chunks:
            return
        combined = bytearray()
        mime_type = "audio/wav"
        for ch in chunks:
            b64 = ch.get("audio_b64") or ""
            if b64:
                combined.extend(base64.b64decode(b64))
                if ch.get("mime_type"):
                    mime_type = str(ch["mime_type"])
        if combined:
            await self.play_audio_bytes(bytes(combined), mime_type=mime_type, output_device=output_device)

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
        self._active_input = in_dev
        self._active_output = out_dev
        self._session_id = session_id
        self._last_error = ""
        self._listening = True
        self._set_state("listening")

        self._listen_task = asyncio.create_task(
            self._listen_loop(runtime, voice_pipeline, in_dev, out_dev, session_id),
            name="respeaker-voice-loop",
        )
        return self.status_snapshot()

    async def stop_listening(self) -> dict[str, Any]:
        self._listening = False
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
        self._current_rms = 0.0
        self._set_state("idle")
        return self.status_snapshot()

    async def _listen_loop(
        self,
        runtime: AgentRuntime,
        voice_pipeline: VoicePipeline,
        in_dev: str,
        out_dev: str,
        session_id: str,
    ) -> None:
        cmd = [
            "parecord",
            "--raw",
            "--format=s16le",
            f"--rate={SAMPLE_RATE}",
            f"--channels={CHANNELS}",
        ]
        if in_dev:
            cmd.append(f"--device={in_dev}")

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            self._record_proc = proc
            assert proc.stdout is not None

            pre_roll: deque[bytes] = deque(maxlen=12)  # ~360ms pre-roll
            speech_buf = bytearray()
            in_speech = False
            onset_hits = 0
            silence_frames = 0
            max_speech_frames = int(12.0 * 1000 / FRAME_MS)
            min_speech_bytes = int(SAMPLE_RATE * SAMPLE_WIDTH * 0.35)
            speaking_task: asyncio.Task[None] | None = None

            while self._listening:
                frame = await proc.stdout.readexactly(FRAME_BYTES)
                rms = pcm16_rms(frame)
                self._current_rms = rms
                self._peak_rms = max(self._peak_rms * 0.96, rms)

                cfg = voice_pipeline.config
                threshold = max(80.0, float(cfg.vad_rms_threshold))
                silence_limit = max(6, int(float(cfg.vad_silence_sec) * 1000 / FRAME_MS))

                # If currently playing back TTS, watch for user barge-in speech
                is_playing_now = speaking_task is not None and not speaking_task.done()
                if is_playing_now:
                    if cfg.barge_in_enabled and rms >= threshold * 1.8:
                        onset_hits += 1
                        if onset_hits >= 3:
                            voice_pipeline.interrupt_tts()
                            self.stop_playback()
                            if speaking_task is not None:
                                speaking_task.cancel()
                                with contextlib.suppress(asyncio.CancelledError, Exception):
                                    await speaking_task
                                speaking_task = None
                            onset_hits = 0
                            in_speech = True
                            speech_buf = bytearray(b"".join(pre_roll))
                            speech_buf.extend(frame)
                            self._set_state("speech_detected")
                    else:
                        onset_hits = 0
                        pre_roll.append(frame)
                    continue

                if not in_speech:
                    pre_roll.append(frame)
                    if rms >= threshold:
                        onset_hits += 1
                        if onset_hits >= 2:
                            in_speech = True
                            silence_frames = 0
                            speech_buf = bytearray(b"".join(pre_roll))
                            self._set_state("speech_detected")
                    else:
                        onset_hits = 0
                else:
                    speech_buf.extend(frame)
                    if rms < threshold * 0.75:
                        silence_frames += 1
                    else:
                        silence_frames = 0

                    if silence_frames >= silence_limit or len(speech_buf) >= max_speech_frames * FRAME_BYTES:
                        utterance_pcm = bytes(speech_buf)
                        speech_buf.clear()
                        in_speech = False
                        onset_hits = 0
                        silence_frames = 0

                        if len(utterance_pcm) < min_speech_bytes:
                            self._set_state("listening")
                            continue

                        wav_bytes = pcm_to_wav_bytes(utterance_pcm)
                        self._set_state("processing")
                        try:
                            turn = await voice_pipeline.process_voice_turn(
                                runtime,
                                audio_bytes=wav_bytes,
                                session_id=session_id,
                                wait_for_completion=False,
                            )
                            self._turns_count += 1
                            self._last_transcript = str(turn.get("transcript", ""))
                            self._last_reply = str(turn.get("reply", ""))
                            self._last_error = ""
                            chunks = turn.get("tts_chunks") or []
                            if cfg.hardware_playback_enabled and chunks:
                                self._set_state("speaking")
                                speaking_task = asyncio.create_task(
                                    self._speak_then_listen(chunks, out_dev)
                                )
                            else:
                                self._set_state("listening")
                        except Exception as exc:
                            logger.warning("ReSpeaker voice turn error: %s", exc)
                            self._set_state("listening", error=str(exc))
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
            if self._record_proc is not None and self._record_proc.returncode is None:
                with contextlib.suppress(Exception):
                    self._record_proc.terminate()
                    await asyncio.wait_for(self._record_proc.wait(), timeout=1.0)
            self._record_proc = None

    async def _speak_then_listen(self, chunks: list[dict[str, Any]], out_dev: str) -> None:
        try:
            await self.play_tts_chunks(chunks, output_device=out_dev)
        finally:
            if self._listening:
                self._set_state("listening")

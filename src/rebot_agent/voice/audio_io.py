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
        self._turn_history: deque[dict[str, Any]] = deque(maxlen=30)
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
            "turn_history": list(self._turn_history),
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
        in_dev, _ = await asyncio.to_thread(self.resolve_devices, input_device, "auto")
        cmd = [
            "parecord",
            "--raw",
            "--latency-msec=100",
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
        try:
            assert proc.stdout is not None
            pcm = await asyncio.wait_for(proc.stdout.readexactly(target_bytes), timeout=duration_sec + 5)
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
        return pcm_to_wav_bytes(pcm)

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

    def _play_sync(self, audio_bytes: bytes, mime_type: str, output_device: str, volume_percent: int = 100) -> None:
        if not audio_bytes:
            raise RuntimeError("语音合成服务返回了空音频。")
        if shutil.which("paplay") is None:
            raise RuntimeError("未找到系统播放工具 paplay（pulseaudio-utils）。")
        self.stop_playback()
        out_dev = output_device
        if not out_dev or out_dev == "auto":
            _, out_dev = self.resolve_devices("auto", output_device)
        cmd = ["paplay", f"--volume={round(65536 * volume_percent / 100)}", "--latency-msec=60"]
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
            "--latency-msec=100",
            "--format=s16le",
            f"--rate={SAMPLE_RATE}",
            f"--channels={CHANNELS}",
        ]
        if in_dev:
            cmd.append(f"--device={in_dev}")

        pending: asyncio.Queue[bytes] = asyncio.Queue(maxsize=2)
        worker: asyncio.Task[None] | None = None
        playing = False

        def record_reply(transcript: str, reply: str) -> None:
            self._turns_count += 1
            self._last_transcript = transcript
            self._last_reply = reply
            self._turn_history.append(
                {
                    "id": self._turns_count,
                    "transcript": self._last_transcript,
                    "reply": self._last_reply,
                }
            )
            self._last_error = ""

        async def process_turns() -> None:
            nonlocal playing
            while True:
                pcm = await pending.get()
                self._set_state("processing")
                try:
                    turn = await voice_pipeline.process_voice_turn(
                        runtime,
                        audio_bytes=pcm_to_wav_bytes(pcm),
                        session_id=session_id,
                        wait_for_completion=False,
                        on_reply=record_reply,
                        synthesize=voice_pipeline.config.hardware_playback_enabled
                        and voice_pipeline.config.playback_volume_percent > 0,
                    )
                    if not turn["woken"]:
                        if not turn["transcript"]:
                            self._set_state("listening", error="未识别到语音，请再说一次。")
                        continue
                    cfg = voice_pipeline.config
                    if cfg.hardware_playback_enabled and cfg.playback_volume_percent and turn["tts_chunks"]:
                        playing = True
                        self._set_state("speaking")
                        await self.play_tts_chunks(
                            turn["tts_chunks"],
                            output_device=out_dev,
                            volume_percent=cfg.playback_volume_percent,
                        )
                except Exception as exc:
                    self._set_state("listening", error=str(exc) or type(exc).__name__)
                finally:
                    playing = False
                    pending.task_done()
                    if self._listening:
                        self._set_state("listening")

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
            worker = asyncio.create_task(process_turns(), name="respeaker-turns")

            while self._listening:
                frame = await proc.stdout.readexactly(FRAME_BYTES)
                rms = pcm16_rms(frame)
                self._current_rms = rms
                self._peak_rms = max(self._peak_rms * 0.96, rms)

                cfg = voice_pipeline.config
                threshold = max(80.0, float(cfg.vad_rms_threshold))
                silence_limit = max(6, int(float(cfg.vad_silence_sec) * 1000 / FRAME_MS))

                # If currently playing back TTS, watch for user barge-in speech
                if playing and not in_speech:
                    if cfg.barge_in_enabled and rms >= threshold * 1.8:
                        onset_hits += 1
                        if onset_hits >= 3:
                            self.stop_playback()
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
                        # Endpoint silence has served its purpose. Keep just a short tail for ASR.
                        trim_bytes = max(0, silence_frames - 3) * FRAME_BYTES
                        utterance_pcm = bytes(speech_buf[:len(speech_buf) - trim_bytes])
                        speech_buf.clear()
                        pre_roll.clear()
                        in_speech = False
                        onset_hits = 0
                        silence_frames = 0
                        if len(utterance_pcm) >= min_speech_bytes:
                            try:
                                pending.put_nowait(utterance_pcm)
                            except asyncio.QueueFull:
                                self._set_state("processing", error="前面的对话仍在处理，请稍后重复刚才的话。")
                        elif pending.empty():
                            self._set_state("listening")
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
            if worker is not None:
                worker.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await worker
            self.stop_playback()
            if self._record_proc is not None and self._record_proc.returncode is None:
                with contextlib.suppress(Exception):
                    self._record_proc.terminate()
                    await asyncio.wait_for(self._record_proc.wait(), timeout=1.0)
            self._record_proc = None

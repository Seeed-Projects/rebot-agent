"""Streaming VoicePipeline coordinating VAD, WakeWord, STT, TTS, barge-in,
and auxiliary voice soft-stop (never replacing hardware/safety E-Stop).
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import threading
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rebot_agent.core.config import VoiceConfig
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.core.secrets import SecretStore
from rebot_agent.core.stop_keywords import classify_stop_intent
from rebot_agent.models.presets import STT_VENDOR_PRESETS, TTS_VENDOR_PRESETS

if TYPE_CHECKING:
    from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.voice.base import (
    LiveSttSession,
    SttProvider,
    SttResult,
    TtsChunk,
    TtsProvider,
    VadProvider,
    WakeWordProvider,
)
from rebot_agent.voice.livekit_kws import LiveKitKwsWakeWordProvider, resolve_livekit_models_dir
from rebot_agent.voice.providers import (
    EdgeTtsProvider,
    EnergyVadProvider,
    KeywordWakeWordProvider,
    MockSttProvider,
    MockTtsProvider,
    MockVadProvider,
    OpenAICompatSttProvider,
    OpenAICompatTtsProvider,
)
from rebot_agent.voice.sherpa_kws import SherpaKwsWakeWordProvider
from rebot_agent.voice.silero_vad import SileroVadProvider, resolve_silero_model_path
from rebot_agent.voice.volcengine import VolcengineSttProvider, VolcengineTtsProvider
from rebot_agent.voice.wakeword import OpenWakeWordProvider

logger = logging.getLogger("rebot_agent.voice")

_STT_PRESET_MAP = {p["vendor_id"]: p for p in STT_VENDOR_PRESETS}
_TTS_PRESET_MAP = {p["vendor_id"]: p for p in TTS_VENDOR_PRESETS}

_STRONG_BREAKS = frozenset("。！？!?\n")
_CLAUSE_BREAKS = frozenset("，；：,;:")


def clean_text_for_tts(text: str) -> str:
    """Strip Markdown punctuation/bullets so TTS speaks cleanly and quickly."""
    cleaned = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    cleaned = re.sub(r"(?m)^\s*[-*•#]+\s*", "", cleaned)
    cleaned = re.sub(r"[*_`~]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


class SentenceStreamSplitter:
    """Incrementally splits streamed LLM text into low-latency speakable TTS segments."""

    def __init__(self) -> None:
        self._buf = ""
        self._emitted_first = False

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        segments: list[str] = []

        while True:
            cut_idx = self._find_split_index()
            if cut_idx is None:
                break
            raw_seg = self._buf[: cut_idx + 1]
            self._buf = self._buf[cut_idx + 1 :]
            seg = clean_text_for_tts(raw_seg)
            if seg:
                segments.append(seg)
                self._emitted_first = True
        return segments

    def flush(self) -> list[str]:
        seg = clean_text_for_tts(self._buf)
        self._buf = ""
        if seg:
            self._emitted_first = True
            return [seg]
        return []

    def _find_split_index(self) -> int | None:
        min_strong = 4 if not self._emitted_first else 6
        min_clause = 10 if not self._emitted_first else 36

        for idx, ch in enumerate(self._buf):
            if ch in _STRONG_BREAKS and len(clean_text_for_tts(self._buf[: idx + 1])) >= min_strong:
                return idx
        for idx, ch in enumerate(self._buf):
            if ch in _CLAUSE_BREAKS and len(clean_text_for_tts(self._buf[: idx + 1])) >= min_clause:
                return idx
        return None


class VoicePipeline:
    """Modular voice interaction pipeline with hot-swappable local/remote providers and barge-in."""

    def __init__(
        self,
        config: VoiceConfig,
        secrets: SecretStore,
        event_bus: EventBus,
        metrics: MetricsCollector | None = None,
        *,
        data_dir: Path | None = None,
        root_dir: Path | None = None,
    ) -> None:
        self._config = config.model_copy(deep=True)
        self._secrets = secrets
        self._event_bus = event_bus
        self._metrics = metrics
        self._root_dir = Path(root_dir) if root_dir is not None else Path.cwd()
        self._data_dir = Path(data_dir) if data_dir is not None else (self._root_dir / "data")

        self._vad: VadProvider = MockVadProvider()
        self._wake: WakeWordProvider = KeywordWakeWordProvider()
        self._stt: SttProvider = MockSttProvider()
        self._tts: TtsProvider = MockTtsProvider()

        self._is_speaking = False
        self._tts_cancel_event = threading.Event()
        self._rebuild_providers()

    @property
    def config(self) -> VoiceConfig:
        return self._config.model_copy(deep=True)

    @property
    def vad_provider(self) -> VadProvider:
        return self._vad

    @property
    def vad_models_dir(self) -> Path:
        return self._data_dir / "models" / "vad"

    @property
    def vad_model_path(self) -> Path:
        return resolve_silero_model_path(
            model_path=self._config.vad_model_path,
            models_dir=self.vad_models_dir,
            root_dir=self._root_dir,
        )

    @property
    def wake_provider(self) -> WakeWordProvider:
        return self._wake

    @property
    def wake_word_models_dir(self) -> Path:
        raw = self._config.wake_word_models_dir.strip()
        if raw:
            p = Path(raw)
            return p if p.is_absolute() else (self._root_dir / p)
        return self._data_dir / "wakeword_models"

    @property
    def sherpa_kws_models_dir(self) -> Path:
        return self._data_dir / "models" / "sherpa_kws"

    @property
    def livekit_kws_models_dir(self) -> Path:
        return resolve_livekit_models_dir(
            models_dir=self._config.livekit_kws_models_dir,
            default_models_dir=self._data_dir / "models" / "livekit_kws",
            root_dir=self._root_dir,
        )

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    @property
    def supports_live_stt(self) -> bool:
        return self._stt.supports_live_stream

    @property
    def supports_streaming_turn(self) -> bool:
        return True

    def start_live_stt(self) -> LiveSttSession:
        return self._stt.start_live_stream(language=self._config.language)

    async def stream_tts_audio(
        self,
        text: str,
        *,
        preferred_format: str = "pcm",
        strict: bool = False,
    ) -> AsyncIterator[tuple[bytes, str]]:
        """Stream raw audio bytes from the active TTS provider (for low-latency hardware playback)."""
        clean = clean_text_for_tts(text) or text.strip()
        if not clean:
            return
        try:
            async for raw, mime_type in self._tts.synthesize_audio_stream(
                clean,
                preferred_format=preferred_format,
                cancel_event=self._tts_cancel_event,
            ):
                if self._tts_cancel_event.is_set():
                    return
                if raw:
                    yield raw, mime_type
        except Exception as exc:
            if strict or self._config.tts_provider == "volcengine_tts":
                raise
            logger.warning("Primary streaming TTS '%s' failed (%s); falling back to mock_tts.", self._tts.name, exc)
            async for raw, mime_type in MockTtsProvider().synthesize_audio_stream(
                clean,
                preferred_format=preferred_format,
                cancel_event=self._tts_cancel_event,
            ):
                if self._tts_cancel_event.is_set():
                    return
                if raw:
                    yield raw, mime_type

    async def speak_text_stream(
        self,
        text: str,
        *,
        on_audio_chunk: Callable[[bytes, str], Any],
        preferred_format: str = "pcm",
    ) -> bool:
        """Stream TTS audio for proactive robot announcements (step progress / task results)."""
        clean = clean_text_for_tts(text) or text.strip()
        if not clean:
            return False
        self._tts_cancel_event.clear()
        self._is_speaking = True
        emitted = False
        try:
            splitter = SentenceStreamSplitter()
            segments = splitter.feed(clean) + splitter.flush()
            if not segments:
                segments = [clean]
            for seg in segments:
                if self._tts_cancel_event.is_set():
                    break
                async for raw, mime_type in self.stream_tts_audio(
                    seg, preferred_format=preferred_format
                ):
                    if self._tts_cancel_event.is_set():
                        break
                    emitted = True
                    res = on_audio_chunk(raw, mime_type)
                    if inspect.isawaitable(res):
                        await res
        finally:
            self._is_speaking = False
        return emitted

    def _effective_stt_base_url(self) -> str:
        if self._config.remote_stt_base_url.strip():
            return self._config.remote_stt_base_url.strip()
        preset = _STT_PRESET_MAP.get(self._config.stt_vendor)
        return str(preset["default_base_url"]) if preset else ""

    def _effective_tts_base_url(self) -> str:
        if self._config.remote_tts_base_url.strip():
            return self._config.remote_tts_base_url.strip()
        preset = _TTS_PRESET_MAP.get(self._config.tts_vendor)
        return str(preset["default_base_url"]) if preset else ""

    def _rebuild_providers(self) -> None:
        if self._config.vad_provider == "silero_vad":
            self._vad = SileroVadProvider(
                threshold=self._config.vad_threshold,
                neg_threshold=self._config.vad_neg_threshold,
                model_path=self._config.vad_model_path,
                models_dir=self.vad_models_dir,
                root_dir=self._root_dir,
                auto_download=self._config.vad_auto_download,
            )
        elif self._config.vad_provider == "energy_vad":
            self._vad = EnergyVadProvider(threshold_rms=self._config.vad_rms_threshold)
        else:
            self._vad = MockVadProvider()
        if self._config.wake_word_provider == "openwakeword":
            self._wake = OpenWakeWordProvider(
                models=self._config.wake_word_models,
                threshold=self._config.wake_word_threshold,
                cooldown_sec=self._config.wake_word_cooldown_sec,
                models_dir=self.wake_word_models_dir,
                root_dir=self._root_dir,
                auto_download=self._config.wake_word_auto_download,
            )
        elif self._config.wake_word_provider == "sherpa_kws":
            self._wake = SherpaKwsWakeWordProvider(
                keywords=self._config.sherpa_kws_keywords,
                keywords_file=self._config.sherpa_kws_keywords_file,
                keywords_score=self._config.sherpa_kws_score,
                keywords_threshold=self._config.sherpa_kws_threshold,
                cooldown_sec=self._config.wake_word_cooldown_sec,
                model_dir=self._config.sherpa_kws_model_dir,
                models_dir=self.sherpa_kws_models_dir,
                root_dir=self._root_dir,
                use_int8=self._config.sherpa_kws_use_int8,
                auto_download=self._config.wake_word_auto_download,
            )
        elif self._config.wake_word_provider == "livekit_kws":
            self._wake = LiveKitKwsWakeWordProvider(
                models=self._config.livekit_kws_models,
                threshold=self._config.livekit_kws_threshold,
                model_thresholds=self._config.livekit_kws_model_thresholds,
                cooldown_sec=self._config.wake_word_cooldown_sec,
                models_dir=self._config.livekit_kws_models_dir,
                default_models_dir=self._data_dir / "models" / "livekit_kws",
                root_dir=self._root_dir,
                num_threads=self._config.livekit_kws_num_threads,
            )
        else:
            self._wake = KeywordWakeWordProvider()

        if self._config.stt_provider == "volcengine_stt":
            self._stt = VolcengineSttProvider(
                self._effective_stt_base_url(),
                self._config.active_stt_key_ref,
                self._secrets,
                self._config.stt_model,
            )
        elif self._config.stt_provider == "openai_compat_stt":
            self._stt = OpenAICompatSttProvider(
                self._effective_stt_base_url(),
                self._config.stt_api_key_ref,
                self._secrets,
                model=self._config.stt_model,
            )
        else:
            self._stt = MockSttProvider()

        if self._config.tts_provider == "edge_tts":
            self._tts = EdgeTtsProvider(voice=self._config.tts_voice)
        elif self._config.tts_provider == "volcengine_tts":
            self._tts = VolcengineTtsProvider(
                self._effective_tts_base_url(),
                self._config.active_tts_key_ref,
                self._secrets,
                self._config.tts_model,
                self._config.tts_voice,
            )
        elif self._config.tts_provider == "openai_compat_tts":
            self._tts = OpenAICompatTtsProvider(
                self._effective_tts_base_url(),
                self._config.tts_api_key_ref,
                self._secrets,
                model=self._config.tts_model,
                voice=self._config.tts_voice,
            )
        else:
            self._tts = MockTtsProvider()

    def update_config(self, updates: dict[str, Any]) -> VoiceConfig:
        merged = {**self._config.model_dump(), **updates}
        # Auto-sync stt_provider / tts_provider when vendor changes explicitly
        for kind, presets in (("stt", _STT_PRESET_MAP), ("tts", _TTS_PRESET_MAP)):
            vendor = updates.get(f"{kind}_vendor")
            preset = presets.get(vendor)
            if preset:
                provider_field = f"{kind}_provider"
                merged[provider_field] = updates.get(provider_field, preset[provider_field])
                if vendor != getattr(self._config, f"{kind}_vendor"):
                    for field, default in (
                        (f"{kind}_model", preset["models"][0]),
                        (f"remote_{kind}_base_url", preset["default_base_url"]),
                    ):
                        merged[field] = updates.get(field, default)
                    if kind == "tts":
                        merged["tts_voice"] = updates.get("tts_voice", preset["voices"][0]["id"])
        self._config = VoiceConfig.model_validate(merged)
        self._rebuild_providers()
        return self.config

    def interrupt_tts(self) -> bool:
        """Barge-in: immediately cancel active TTS playback when user starts speaking."""
        was_speaking = self._is_speaking
        self._tts_cancel_event.set()
        self._is_speaking = False
        return was_speaking

    def detect_vad(self, pcm_bytes: bytes) -> bool:
        speech = self._vad.is_speech(pcm_bytes)
        if speech and self._config.barge_in_enabled and self._is_speaking:
            self.interrupt_tts()
            self._event_bus.publish_threadsafe(
                "voice.barge_in", {"interrupted": True}, source="voice_pipeline", priority=85
            )
        return speech

    async def transcribe(
        self, audio_bytes: bytes, *, hint_text: str | None = None, strict: bool = False
    ) -> SttResult:
        try:
            return await self._stt.transcribe(
                audio_bytes, language=self._config.language, hint_text=hint_text
            )
        except Exception as exc:
            if strict or self._config.stt_provider == "volcengine_stt":
                raise
            logger.warning("Primary STT '%s' failed (%s); falling back to mock_stt.", self._stt.name, exc)
            return await MockSttProvider().transcribe(
                audio_bytes, language=self._config.language, hint_text=hint_text
            )

    async def synthesize_chunks(
        self,
        text: str,
        *,
        speech_end_monotonic: float | None = None,
        strict: bool = False,
    ) -> tuple[list[TtsChunk], float | None]:
        """Synthesize streaming TTS chunks, honoring barge-in cancel and recording first-chunk latency."""
        self._tts_cancel_event.clear()
        self._is_speaking = True
        chunks: list[TtsChunk] = []
        first_resp_ms: float | None = None
        t_ref = time.monotonic() if speech_end_monotonic is None else speech_end_monotonic

        try:
            try:
                stream = self._tts.synthesize_stream(text, cancel_event=self._tts_cancel_event)
                async for chunk in stream:
                    if first_resp_ms is None:
                        first_resp_ms = round((time.monotonic() - t_ref) * 1000.0, 3)
                        if self._metrics is not None:
                            self._metrics.observe("first_voice_response_ms", first_resp_ms, unit="ms")
                    chunks.append(chunk)
            except Exception as exc:
                if strict or self._config.tts_provider == "volcengine_tts":
                    raise
                logger.warning("Primary TTS '%s' failed (%s); falling back to mock_tts.", self._tts.name, exc)
                async for chunk in MockTtsProvider().synthesize_stream(
                    text, cancel_event=self._tts_cancel_event
                ):
                    if first_resp_ms is None:
                        first_resp_ms = round((time.monotonic() - t_ref) * 1000.0, 3)
                        if self._metrics is not None:
                            self._metrics.observe("first_voice_response_ms", first_resp_ms, unit="ms")
                    chunks.append(chunk)
        finally:
            self._is_speaking = False
        return chunks, first_resp_ms

    @staticmethod
    async def _invoke_handle_user_input(
        runtime: Any,
        text: str,
        *,
        session_id: str,
        modality: str,
        auto_confirm: bool,
        wait_for_completion: bool,
        on_reply_delta: Callable[[str], Any] | None = None,
        utterance_id: str | None = None,
        doa_deg: int | None = None,
        wake_word: str | None = None,
    ) -> dict[str, Any]:
        fn = runtime.handle_user_input
        kwargs: dict[str, Any] = {
            "session_id": session_id,
            "modality": modality,
            "auto_confirm": auto_confirm,
            "wait_for_completion": wait_for_completion,
        }
        if on_reply_delta is not None:
            kwargs["on_reply_delta"] = on_reply_delta
        optional_extra = {
            "utterance_id": utterance_id,
            "doa_deg": doa_deg,
            "wake_word": wake_word,
        }
        try:
            params = inspect.signature(fn).parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            for key, val in optional_extra.items():
                if accepts_var_kw or key in params:
                    kwargs[key] = val
        except (TypeError, ValueError):
            kwargs.update(optional_extra)
        return await fn(text, **kwargs)

    async def process_voice_turn(
        self,
        runtime: AgentRuntime,
        *,
        audio_bytes: bytes = b"",
        transcript_hint: str | None = None,
        session_id: str = "default",
        auto_confirm: bool = False,
        wait_for_completion: bool = False,
        on_reply: Callable[[str, str], None] | None = None,
        synthesize: bool = True,
        wake_verified: bool = False,
        wake_word: str | None = None,
        utterance_id: str | None = None,
        doa_deg: int | None = None,
        stt_result: SttResult | None = None,
        on_audio_chunk: Callable[[bytes, str], Any] | None = None,
        preferred_audio_format: str = "pcm",
    ) -> dict[str, Any]:
        """End-to-end voice turn: VAD/barge-in -> (local openWakeWord) -> STT -> AgentRuntime -> Streaming TTS."""
        speech_end_mono = time.monotonic()
        if self._config.barge_in_enabled and self._is_speaking:
            self.interrupt_tts()

        # Acoustic openWakeWord pre-gate on standalone audio clips (avoids unnecessary cloud STT calls)
        wake_match_dump: dict[str, Any] | None = None
        if (
            self._config.wake_word_enabled
            and not wake_verified
            and stt_result is None
            and self._wake.supports_audio_stream
            and audio_bytes
            and not transcript_hint
        ):
            match = await asyncio.to_thread(self._wake.detect_audio_clip, audio_bytes)
            wake_match_dump = match.model_dump()
            if not match.detected:
                return {
                    "woken": False,
                    "transcript": "",
                    "reply": "",
                    "tts_chunks": [],
                    "first_voice_response_ms": None,
                    "wake_match": wake_match_dump,
                    "doa_deg": doa_deg,
                }
            wake_verified = True
            wake_word = match.model_name

        stt_res = (
            stt_result
            if stt_result is not None
            else await self.transcribe(audio_bytes, hint_text=transcript_hint)
        )
        text = stt_res.text.strip()
        if not text:
            return {
                "woken": False,
                "transcript": "",
                "reply": "",
                "tts_chunks": [],
                "first_voice_response_ms": None,
                "doa_deg": doa_deg,
            }

        # Optional wake-word gating (bypassed if already acoustically verified or auxiliary soft-stop keyword)
        is_soft_stop = (
            classify_stop_intent(text, extra_soft_stop_keywords=self._config.soft_stop_keywords) is not None
        )
        if self._config.wake_word_enabled and not wake_verified and not is_soft_stop:
            detected, cleaned = self._wake.detect(text, self._config.wake_words)
            if not detected:
                return {
                    "woken": False,
                    "transcript": text,
                    "reply": "",
                    "tts_chunks": [],
                    "first_voice_response_ms": None,
                    "doa_deg": doa_deg,
                }
            text = cleaned

        tts_chunks: list[TtsChunk] = []
        first_voice_ms: float | None = None
        tts_first_audio_ms: float | None = None
        streamed_audio = False

        if synthesize and on_audio_chunk is not None:
            # True low-latency pipeline: LLM deltas -> sentence splitter -> streaming TTS -> live speaker
            self._tts_cancel_event.clear()
            self._is_speaking = True
            splitter = SentenceStreamSplitter()
            seg_queue: asyncio.Queue[str | None] = asyncio.Queue()
            first_seg_mono: float | None = None
            tts_error: list[Exception] = []

            async def _tts_consumer() -> None:
                nonlocal first_voice_ms, tts_first_audio_ms, streamed_audio
                try:
                    while True:
                        seg = await seg_queue.get()
                        if seg is None:
                            return
                        if self._tts_cancel_event.is_set():
                            continue
                        async for raw, mime_type in self.stream_tts_audio(
                            seg, preferred_format=preferred_audio_format
                        ):
                            if self._tts_cancel_event.is_set():
                                break
                            if first_voice_ms is None:
                                now_m = time.monotonic()
                                first_voice_ms = round((now_m - speech_end_mono) * 1000.0, 3)
                                if first_seg_mono is not None:
                                    tts_first_audio_ms = round((now_m - first_seg_mono) * 1000.0, 3)
                                if self._metrics is not None:
                                    self._metrics.observe("first_voice_response_ms", first_voice_ms, unit="ms")
                            streamed_audio = True
                            res = on_audio_chunk(raw, mime_type)
                            if inspect.isawaitable(res):
                                await res
                except Exception as exc:
                    tts_error.append(exc)

            def _on_reply_delta(delta: str) -> None:
                nonlocal first_seg_mono
                if self._tts_cancel_event.is_set():
                    return
                for seg in splitter.feed(delta):
                    if first_seg_mono is None:
                        first_seg_mono = time.monotonic()
                    seg_queue.put_nowait(seg)

            tts_task = asyncio.create_task(_tts_consumer(), name="voice-tts-stream")
            try:
                interaction = await self._invoke_handle_user_input(
                    runtime,
                    text,
                    session_id=session_id,
                    modality="voice",
                    auto_confirm=auto_confirm,
                    wait_for_completion=wait_for_completion,
                    on_reply_delta=_on_reply_delta,
                    utterance_id=utterance_id,
                    doa_deg=doa_deg,
                    wake_word=wake_word,
                )
                reply = interaction.get("reply", "")
                if on_reply is not None:
                    on_reply(text, reply)

                if interaction.get("reply_streamed"):
                    tail_segs = splitter.flush()
                else:
                    tail_segs = splitter.feed(reply) + splitter.flush()

                for seg in tail_segs:
                    if self._tts_cancel_event.is_set():
                        break
                    if first_seg_mono is None:
                        first_seg_mono = time.monotonic()
                    seg_queue.put_nowait(seg)
                seg_queue.put_nowait(None)
                await tts_task
                if tts_error and not self._tts_cancel_event.is_set():
                    raise tts_error[0]
            finally:
                if not tts_task.done():
                    self._tts_cancel_event.set()
                    seg_queue.put_nowait(None)
                    await asyncio.gather(tts_task, return_exceptions=True)
                self._is_speaking = False
        else:
            interaction = await self._invoke_handle_user_input(
                runtime,
                text,
                session_id=session_id,
                modality="voice",
                auto_confirm=auto_confirm,
                wait_for_completion=wait_for_completion,
                utterance_id=utterance_id,
                doa_deg=doa_deg,
                wake_word=wake_word,
            )
            reply = interaction.get("reply", "")
            if on_reply is not None:
                on_reply(text, reply)
            if synthesize:
                tts_chunks, first_voice_ms = await self.synthesize_chunks(
                    clean_text_for_tts(reply) or reply,
                    speech_end_monotonic=speech_end_mono,
                )

        trace_latencies = (interaction.get("trace") or {}).get("latencies_ms") or {}
        latencies_ms: dict[str, Any] = {
            "stt_ms": stt_res.latency_ms,
            "intent_ms": trace_latencies.get("intent_ms"),
            "llm_first_token_ms": trace_latencies.get("llm_first_token_ms"),
            "tts_first_audio_ms": tts_first_audio_ms,
            "first_voice_response_ms": first_voice_ms,
        }
        await self._event_bus.publish(
            "voice.turn_completed",
            {
                "session_id": session_id,
                "transcript": text,
                "reply": reply,
                "stt_ms": stt_res.latency_ms,
                "first_voice_response_ms": first_voice_ms,
                "latencies_ms": latencies_ms,
                "wake_word": wake_word,
                "doa_deg": doa_deg,
            },
            source="voice_pipeline",
        )
        result: dict[str, Any] = {
            "woken": True,
            "transcript": text,
            "stt": stt_res.model_dump(),
            "interaction": interaction,
            "reply": reply,
            "tts_chunks": [c.model_dump() for c in tts_chunks],
            "streamed_audio": streamed_audio,
            "first_voice_response_ms": first_voice_ms,
            "latencies_ms": latencies_ms,
            "wake_word": wake_word,
            "doa_deg": doa_deg,
            "note": "语音停止仅作为辅助软停方式，不替代独立安全急停机制。",
        }
        if wake_match_dump is not None:
            result["wake_match"] = wake_match_dump
        return result

    async def test_services(self) -> dict[str, Any]:
        stt_ok, stt_msg, stt_ms = await self._stt.test_connection()
        tts_ok, tts_msg, tts_ms = await self._tts.test_connection()
        wake_health = {
            **self._wake.health_info(),
            "enabled": self._config.wake_word_enabled,
            "wake_words": list(self._config.wake_words),
            "wake_word_models": list(self._config.wake_word_models),
            "sherpa_kws_keywords": list(self._config.sherpa_kws_keywords),
            "livekit_kws_models": list(self._config.livekit_kws_models),
            "threshold": (
                self._config.sherpa_kws_threshold
                if self._config.wake_word_provider == "sherpa_kws"
                else (
                    self._config.livekit_kws_threshold
                    if self._config.wake_word_provider == "livekit_kws"
                    else self._config.wake_word_threshold
                )
            ),
        }
        vad_health = {
            **self._vad.health_info(),
            "threshold": self._config.vad_threshold,
            "neg_threshold": self._config.effective_vad_neg_threshold,
            "threshold_rms": self._config.vad_rms_threshold,
            "silence_sec": self._config.vad_silence_sec,
        }
        return {
            "vad": vad_health,
            "wake_word": wake_health,
            "stt": {
                "vendor": self._config.stt_vendor,
                "provider": self._stt.name,
                "model": self._config.stt_model,
                "base_url": self._effective_stt_base_url(),
                "ok": stt_ok,
                "message": stt_msg,
                "latency_ms": stt_ms,
            },
            "tts": {
                "vendor": self._config.tts_vendor,
                "provider": self._tts.name,
                "model": self._config.tts_model,
                "voice": self._config.tts_voice,
                "base_url": self._effective_tts_base_url(),
                "ok": tts_ok,
                "message": tts_msg,
                "latency_ms": tts_ms,
            },
        }

"""Streaming VoicePipeline coordinating VAD, WakeWord, STT, TTS, barge-in,
and auxiliary voice soft-stop (never replacing hardware/safety E-Stop).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from rebot_agent.core.config import VoiceConfig
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.core.secrets import SecretStore
from rebot_agent.models.presets import STT_VENDOR_PRESETS, TTS_VENDOR_PRESETS
from rebot_agent.voice.base import (
    SttProvider,
    SttResult,
    TtsChunk,
    TtsProvider,
    VadProvider,
    WakeWordProvider,
)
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
from rebot_agent.voice.volcengine import VolcengineSttProvider, VolcengineTtsProvider

logger = logging.getLogger("rebot_agent.voice")

_STT_PRESET_MAP = {p["vendor_id"]: p for p in STT_VENDOR_PRESETS}
_TTS_PRESET_MAP = {p["vendor_id"]: p for p in TTS_VENDOR_PRESETS}


class VoicePipeline:
    """Modular voice interaction pipeline with hot-swappable local/remote providers and barge-in."""

    def __init__(
        self,
        config: VoiceConfig,
        secrets: SecretStore,
        event_bus: EventBus,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self._config = config.model_copy(deep=True)
        self._secrets = secrets
        self._event_bus = event_bus
        self._metrics = metrics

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
    def is_speaking(self) -> bool:
        return self._is_speaking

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
        self._vad = (
            EnergyVadProvider(threshold_rms=self._config.vad_rms_threshold)
            if self._config.vad_provider == "energy_vad"
            else MockVadProvider()
        )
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
    ) -> dict[str, Any]:
        """End-to-end voice turn: VAD/barge-in -> STT -> WakeWord -> AgentRuntime -> Streaming TTS."""
        speech_end_mono = time.monotonic()
        if self._config.barge_in_enabled and self._is_speaking:
            self.interrupt_tts()

        stt_res = await self.transcribe(audio_bytes, hint_text=transcript_hint)
        text = stt_res.text.strip()
        if not text:
            return {"woken": False, "transcript": "", "reply": "", "tts_chunks": [], "first_voice_response_ms": None}

        # Optional wake-word gating (bypassed for auxiliary soft-stop keywords!)
        is_soft_stop = any(k in text.lower() for k in self._config.soft_stop_keywords)
        if self._config.wake_word_enabled and not is_soft_stop:
            detected, cleaned = self._wake.detect(text, self._config.wake_words)
            if not detected:
                return {
                    "woken": False,
                    "transcript": text,
                    "reply": "",
                    "tts_chunks": [],
                    "first_voice_response_ms": None,
                }
            text = cleaned

        interaction = await runtime.handle_user_input(
            text,
            session_id=session_id,
            modality="voice",
            auto_confirm=auto_confirm,
            wait_for_completion=wait_for_completion,
        )
        reply = interaction.get("reply", "")
        if on_reply is not None:
            on_reply(text, reply)
        tts_chunks, first_voice_ms = [], None
        if synthesize:
            tts_chunks, first_voice_ms = await self.synthesize_chunks(reply, speech_end_monotonic=speech_end_mono)
        await self._event_bus.publish(
            "voice.turn_completed",
            {
                "session_id": session_id,
                "transcript": text,
                "reply": reply,
                "stt_ms": stt_res.latency_ms,
                "first_voice_response_ms": first_voice_ms,
            },
            source="voice_pipeline",
        )
        return {
            "woken": True,
            "transcript": text,
            "stt": stt_res.model_dump(),
            "interaction": interaction,
            "reply": reply,
            "tts_chunks": [c.model_dump() for c in tts_chunks],
            "first_voice_response_ms": first_voice_ms,
            "note": "语音停止仅作为辅助软停方式，不替代独立安全急停机制。",
        }

    async def test_services(self) -> dict[str, Any]:
        stt_ok, stt_msg, stt_ms = await self._stt.test_connection()
        tts_ok, tts_msg, tts_ms = await self._tts.test_connection()
        return {
            "vad": {"provider": self._vad.name, "threshold_rms": self._config.vad_rms_threshold, "ok": True},
            "wake_word": {"provider": self._wake.name, "ok": True, "enabled": self._config.wake_word_enabled},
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

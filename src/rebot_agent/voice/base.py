"""Abstract Provider interfaces for VAD, WakeWord, STT, and TTS."""

from __future__ import annotations

import base64
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel, Field


class WakeWordMatch(BaseModel):
    detected: bool = False
    model_name: str = ""
    score: float = 0.0
    threshold: float = 0.5
    scores: dict[str, float] = Field(default_factory=dict)


class SttResult(BaseModel):
    text: str
    confidence: float = 0.95
    language: str = "zh-CN"
    latency_ms: float = 0.0
    provider: str = "mock_stt"


class TtsChunk(BaseModel):
    seq: int
    audio_b64: str
    mime_type: str = "audio/wav"
    text_segment: str = ""
    is_final: bool = False
    first_chunk_latency_ms: float | None = None


class VadProvider(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    def supports_speech_prob(self) -> bool:
        return False

    @abstractmethod
    def is_speech(self, pcm_bytes: bytes) -> bool:
        ...

    def speech_probability(self, pcm_bytes: bytes) -> float:
        """Return speech probability in [0.0, 1.0] for a PCM16 chunk or audio clip."""
        return 1.0 if self.is_speech(pcm_bytes) else 0.0

    def process_stream_chunk(self, pcm16_bytes: bytes) -> float:
        """Process a streaming 16kHz 16-bit mono PCM chunk and return speech probability [0.0, 1.0]."""
        return self.speech_probability(pcm16_bytes)

    def reset_stream(self) -> None:  # noqa: B027
        """Reset streaming audio/recurrent state if applicable."""

    def health_info(self) -> dict[str, Any]:
        """Return diagnostic health summary for /api/v1/voice/test."""
        return {"provider": self.name, "ok": True, "ready": True}


class WakeWordProvider(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    def supports_audio_stream(self) -> bool:
        return False

    @abstractmethod
    def detect(self, transcript: str, wake_words: list[str]) -> tuple[bool, str]:
        """Return (detected, cleaned_command_without_wake_word)."""
        ...

    def detect_audio_chunk(self, pcm16_bytes: bytes) -> WakeWordMatch:
        """Process a streaming 16kHz 16-bit mono PCM chunk (optional acoustic wake word)."""
        return WakeWordMatch()

    def detect_audio_clip(self, audio_bytes: bytes) -> WakeWordMatch:
        """Detect wake word inside a complete WAV or raw 16kHz 16-bit mono PCM clip."""
        return WakeWordMatch()

    def reset_stream(self) -> None:  # noqa: B027
        """Reset streaming audio/prediction state if applicable."""

    def health_info(self) -> dict[str, Any]:
        """Return diagnostic health summary for /api/v1/voice/test."""
        return {"provider": self.name, "ok": True}


class LiveSttSession(ABC):
    """Streaming speech-to-text session that accepts live 16kHz int16 mono PCM frames."""

    @abstractmethod
    def feed_pcm(self, pcm16_16k: bytes) -> None:
        """Enqueue a live PCM chunk without blocking the audio capture loop."""
        ...

    @abstractmethod
    async def finish(self) -> SttResult:
        """Signal end-of-speech and await the final transcription result."""
        ...

    @abstractmethod
    async def abort(self) -> None:
        """Cancel the live stream cleanly (e.g. utterance too short or barge-in)."""
        ...


class SttProvider(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    def supports_live_stream(self) -> bool:
        return False

    def start_live_stream(self, *, language: str = "zh-CN") -> LiveSttSession:
        raise NotImplementedError(f"STT provider '{self.name}' does not support live streaming.")

    @abstractmethod
    async def transcribe(
        self, audio_bytes: bytes, *, language: str = "zh-CN", hint_text: str | None = None
    ) -> SttResult:
        ...

    @abstractmethod
    async def test_connection(self) -> tuple[bool, str, float]:
        ...


class TtsProvider(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    async def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> AsyncIterator[TtsChunk]:
        ...

    async def synthesize_audio_stream(
        self,
        text: str,
        *,
        preferred_format: str = "pcm",
        cancel_event: threading.Event | None = None,
    ) -> AsyncIterator[tuple[bytes, str]]:
        """Yield incremental `(raw_audio_bytes, mime_type)` chunks as soon as audio arrives."""
        _ = preferred_format
        async for chunk in self.synthesize_stream(text, cancel_event=cancel_event):
            if cancel_event is not None and cancel_event.is_set():
                return
            if chunk.audio_b64:
                yield base64.b64decode(chunk.audio_b64), chunk.mime_type

    @abstractmethod
    async def test_connection(self) -> tuple[bool, str, float]:
        ...

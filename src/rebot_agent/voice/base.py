"""Abstract Provider interfaces for VAD, WakeWord, STT, and TTS."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from pydantic import BaseModel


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

    @abstractmethod
    def is_speech(self, pcm_bytes: bytes) -> bool:
        ...


class WakeWordProvider(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def detect(self, transcript: str, wake_words: list[str]) -> tuple[bool, str]:
        """Return (detected, cleaned_command_without_wake_word)."""
        ...


class SttProvider(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        ...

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

    @abstractmethod
    async def test_connection(self) -> tuple[bool, str, float]:
        ...

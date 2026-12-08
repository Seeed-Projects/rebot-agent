"""Base model provider interfaces, capabilities, and request/response schemas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from rebot_agent.core.config import ModelProviderConfig


class ModelCapability(StrEnum):
    INTENT_FAST = "intent_fast"
    CHAT = "chat"
    PLANNING = "planning"
    REPLANNING = "replanning"
    VISION_LOCAL = "vision_local"
    VISION_SEMANTIC = "vision_semantic"


class ChatMessage(BaseModel):
    role: str  # system | user | assistant
    content: str


class ModelRequest(BaseModel):
    capability: ModelCapability
    messages: list[ChatMessage]
    temperature: float = 0.2
    max_tokens: int = 1024
    json_mode: bool = False
    images_b64: list[str] = Field(default_factory=list)
    context: dict[str, Any] = Field(default_factory=dict)


class ModelResponse(BaseModel):
    provider_id: str
    model_name: str
    content: str
    parsed_json: dict[str, Any] | None = None
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    is_local: bool = True
    fallback_used: bool = False
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class BaseModelProvider(ABC):
    def __init__(self, config: ModelProviderConfig) -> None:
        self.config = config

    @property
    def provider_id(self) -> str:
        return self.config.provider_id

    @abstractmethod
    async def complete(self, request: ModelRequest) -> ModelResponse:
        ...

    async def stream_complete(self, request: ModelRequest) -> AsyncIterator[str]:
        """Yield incremental text deltas. Subclasses may override with native SSE streaming."""
        resp = await self.complete(request)
        if resp.content:
            yield resp.content

    @abstractmethod
    async def test_connection(self) -> tuple[bool, str, float]:
        """Return (ok, message, latency_ms)."""
        ...

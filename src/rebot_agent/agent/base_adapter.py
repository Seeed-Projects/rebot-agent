"""AgentAdapter ABC & open HarnessRegistry (extensible for future local/offline LLM Harnesses)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from rebot_agent.agent.models import AgentStreamEvent, HarnessHealth
from rebot_agent.context.models import AgentContextBundle
from rebot_agent.core.config import HarnessProfileConfig


class AgentAdapter(ABC):
    """Abstract adapter bridging any external/pluggable Agent Harness into AgentGateway."""

    harness_id: str
    display_name: str
    description: str

    def capabilities(self) -> dict[str, Any]:
        return {
            "harness_id": self.harness_id,
            "display_name": self.display_name,
            "description": self.description,
            "supports_streaming": True,
            "supports_mcp": True,
            "supports_interrupt": True,
        }

    @abstractmethod
    async def health_check(self, profile: HarnessProfileConfig) -> HarnessHealth:
        ...

    @abstractmethod
    def stream_turn(
        self,
        *,
        session_id: str,
        context: AgentContextBundle,
        profile: HarnessProfileConfig,
        mcp_url: str,
        mcp_token: str,
        wait_for_completion: bool = False,
        auto_confirm: bool = False,
        max_steps: int | None = None,
        timeout_sec: float | None = None,
        allowed_tools: set[str] | frozenset[str] | None = None,
        extra_toolsets: list[Any] | None = None,
        capability_preference: str = "planning",
        model_override: str = "",
    ) -> AsyncIterator[AgentStreamEvent]:
        ...

    async def interrupt(self, session_id: str) -> None:
        return None

    async def close_session(self, session_id: str) -> None:
        return None


class HarnessRegistry:
    """Extensible registry of pluggable Agent Harnesses (open for future local/offline LLM adapters)."""

    def __init__(self) -> None:
        self._adapters: dict[str, AgentAdapter] = {}

    def register(self, adapter: AgentAdapter, *, overwrite: bool = True) -> None:
        if adapter.harness_id in self._adapters and not overwrite:
            raise ValueError(f"Harness '{adapter.harness_id}' is already registered.")
        self._adapters[adapter.harness_id] = adapter

    def get(self, harness_id: str) -> AgentAdapter | None:
        return self._adapters.get(harness_id)

    def list_ids(self) -> list[str]:
        return list(self._adapters.keys())

    def list_adapters(self) -> list[AgentAdapter]:
        return list(self._adapters.values())

"""Pluggable Agent Gateway & External Harness Adapters package."""

from rebot_agent.agent.base_adapter import AgentAdapter, HarnessRegistry
from rebot_agent.agent.gateway import AgentGateway
from rebot_agent.agent.models import AgentStreamEvent, AgentTurnResult, HarnessHealth, HarnessType

__all__ = [
    "AgentAdapter",
    "AgentGateway",
    "AgentStreamEvent",
    "AgentTurnResult",
    "HarnessHealth",
    "HarnessRegistry",
    "HarnessType",
]

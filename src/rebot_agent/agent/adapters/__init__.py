"""Pluggable Agent Harness adapters (Pydantic AI, Claude Code, Codex, External Bridge)."""

from rebot_agent.agent.adapters.claude_code_adapter import ClaudeCodeAdapter
from rebot_agent.agent.adapters.codex_adapter import CodexAdapter
from rebot_agent.agent.adapters.external_bridge_adapter import ExternalBridgeAdapter
from rebot_agent.agent.adapters.pydantic_ai_adapter import PydanticAIAdapter

__all__ = [
    "ClaudeCodeAdapter",
    "CodexAdapter",
    "ExternalBridgeAdapter",
    "PydanticAIAdapter",
]

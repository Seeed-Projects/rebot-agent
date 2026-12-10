"""Data models for pluggable Agent Gateway & Harness Adapters."""

from __future__ import annotations

import time
import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class HarnessType(StrEnum):
    PYDANTIC_AI = "pydantic_ai"
    CLAUDE_CODE = "claude_code"
    CODEX = "codex"
    EXTERNAL_MCP = "external_mcp"


class AgentStreamEvent(BaseModel):
    """Unified streaming event emitted by every Agent Harness Adapter."""

    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    event_type: str  # text_delta | tool_call | tool_result | status | turn_complete | error
    harness_id: str = ""
    session_id: str = "default"
    text: str = ""
    tool_name: str | None = None
    tool_call_id: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    tool_result: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: float = Field(default_factory=time.time)


class HarnessHealth(BaseModel):
    harness_id: str
    display_name: str
    available: bool
    ready: bool
    version: str = ""
    model: str = ""
    message: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class AgentTurnResult(BaseModel):
    """Normalized turn output compatible with VoiceChannel, CliChannel, WebChannel & existing APIs."""

    session_id: str
    harness_id: str
    reply: str
    reply_streamed: bool = False
    control_mode: str = "chat"  # chat | direct_tool | plan_and_execute | local_stop | confirmation
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    task_id: str | None = None
    task: dict[str, Any] | None = None
    needs_confirmation: bool = False
    needs_clarification: bool = False
    context_snapshot_id: str = ""
    intent: dict[str, Any] = Field(default_factory=dict)
    trace: dict[str, Any] = Field(default_factory=dict)

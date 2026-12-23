"""Data models for Robot Runtime atomic Tools & execution results."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from rebot_agent.skills.sdk import HardwareResource, SafetyLevel, SideEffectLevel


class ToolExecutionMode(StrEnum):
    REQUEST_RESPONSE = "request_response"      # Fast read/control; returns result immediately
    ASYNC_JOB = "async_job"                    # Tracked job/plan; returns task_id or waits if requested
    PERSISTENT_SERVICE = "persistent_service"  # Continuous background controller (tracking, etc.)


class ToolSpec(BaseModel):
    """Canonical specification for an atomic Robot Tool exposed to MCP & Context Builder."""

    name: str  # MCP-safe identifier matching ^[a-zA-Z0-9_-]{1,64}$
    canonical_id: str  # Internal ID (e.g. 'arm.control' or 'runtime.robot_state')
    title: str
    description: str
    category: str = "general"  # state | perception | manipulation | tracking | interaction | planning | skill | memory | custom
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    execution_mode: ToolExecutionMode = ToolExecutionMode.REQUEST_RESPONSE
    safety_level: SafetyLevel = SafetyLevel.READ_ONLY
    side_effect_level: SideEffectLevel = SideEffectLevel.NONE
    required_resources: list[HardwareResource] = Field(default_factory=list)
    required_hardware: list[str] = Field(default_factory=list)
    optional_hardware: list[str] = Field(default_factory=list)
    preconditions: list[str] = Field(default_factory=list)
    expected_postconditions: list[str] = Field(default_factory=list)
    timeout_sec: float = 15.0
    cancellable: bool = True
    requires_confirmation: bool = False
    workflow_allowed: bool = False
    read_only_actions: tuple[str, ...] = ()
    can_use_in_plan: bool = False
    mcp_exposed: bool = True
    enabled: bool = True
    origin: str = "builtin"  # builtin | skill_plugin | custom
    tags: list[str] = Field(default_factory=list)
    foreground_allowed: bool = False
    foreground_alias: str = ""
    control_mode: str = ""
    action_modes: dict[str, str] = Field(default_factory=dict)
    stationary_actions: tuple[str, ...] = ()
    guidance: str = ""
    intent_examples: dict[str, dict[str, Any]] = Field(default_factory=dict)
    trigger_keywords: list[str] = Field(default_factory=list)


class ToolMediaAttachment(BaseModel):
    """Binary media payload (e.g. JPEG camera frame) emitted as MCP ImageContent."""

    mime_type: str = "image/jpeg"
    data_base64: str
    label: str = ""


class ToolCallResult(BaseModel):
    """Unified structured result returned by ToolRuntime & Robot MCP Server."""

    ok: bool
    status: str = "success"  # success | accepted | running | awaiting_confirmation | failed | rejected | cancelled
    error_code: str = "OK"
    message: str = ""
    tool_name: str = ""
    canonical_id: str = ""
    task_id: str | None = None
    plan_id: str | None = None
    revision: int | None = None
    verification_outcome: str | None = None
    confirmation_prompt: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    media: list[ToolMediaAttachment] = Field(default_factory=list, exclude=True)
    latency_ms: float = 0.0
    timestamp: float = Field(default_factory=time.time)


NativeToolHandler = Callable[[dict[str, Any], Any], Awaitable[ToolCallResult]]

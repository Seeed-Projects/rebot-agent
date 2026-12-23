"""Data models for pluggable Agent Gateway, Harness Adapters & Dual-Loop Subagent Execution."""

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


class SubagentState(StrEnum):
    """Lifecycle states of the single-active Layer-2 Execution Subagent."""

    IDLE = "IDLE"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    STEERING = "STEERING"
    CANCELLING = "CANCELLING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


class SubagentStepTrace(BaseModel):
    """One structured tool invocation executed inside a Layer-2 Subagent job."""

    may_move: bool = True
    seq: int
    tool_call_id: str = ""
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    summary: str = ""
    status: str = "running"  # running | success | failed
    started_at: float = Field(default_factory=time.time)
    finished_at: float | None = None
    duration_ms: float | None = None


class SubagentJob(BaseModel):
    """Authoritative runtime snapshot of a Layer-2 background Execution Subagent job."""

    job_id: str = Field(default_factory=lambda: f"sub_{uuid.uuid4().hex[:10]}")
    parent_session_id: str = "default"
    worker_session_id: str = ""
    harness_id: str = "pydantic_ai"
    goal: str
    channel: str = "web"
    state: SubagentState = SubagentState.STARTING
    current_phase: str = "准备启动后台机械臂执行器"
    step_count: int = 0
    max_steps: int = 20
    timeout_sec: float = 120.0
    steps: list[SubagentStepTrace] = Field(default_factory=list)
    pending_hints: list[str] = Field(default_factory=list)
    active_robot_task_id: str | None = None
    control_mode: str = "direct_tool"
    needs_confirmation: bool = False
    confirmation_prompt: str = ""
    needs_clarification: bool = False
    final_summary: str = ""
    error: str = ""
    adapter_meta: dict[str, Any] = Field(default_factory=dict)
    started_at_wall: float = Field(default_factory=time.time)
    started_at_mono: float = Field(default_factory=time.monotonic)
    updated_at_wall: float = Field(default_factory=time.time)
    finished_at_wall: float | None = None
    elapsed_sec: float = 0.0

    def is_terminal(self) -> bool:
        return self.state in (
            SubagentState.SUCCEEDED,
            SubagentState.FAILED,
            SubagentState.CANCELLED,
            SubagentState.TIMED_OUT,
        )

    def is_active(self) -> bool:
        return self.state in (
            SubagentState.STARTING,
            SubagentState.RUNNING,
            SubagentState.STEERING,
            SubagentState.CANCELLING,
        )

    def compact_summary_dict(self) -> dict[str, Any]:
        """Compact, token-efficient summary injected into Layer-1 ContextBuilder."""
        elapsed = (
            round(self.finished_at_wall - self.started_at_wall, 1)
            if self.finished_at_wall is not None
            else round(max(0.0, time.monotonic() - self.started_at_mono), 1)
        )
        return {
            "job_id": self.job_id,
            "harness_id": self.harness_id,
            "goal": self.goal,
            "state": self.state.value,
            "current_phase": self.current_phase,
            "step_count": self.step_count,
            "max_steps": self.max_steps,
            "elapsed_sec": elapsed,
            "active_robot_task_id": self.active_robot_task_id,
            "pending_hints": list(self.pending_hints[-3:]),
            "recent_steps": [
                {
                    "seq": s.seq,
                    "tool_name": s.tool_name,
                    "status": s.status,
                    "summary": s.summary,
                    "duration_ms": s.duration_ms,
                }
                for s in self.steps[-8:]
            ],
            "final_summary": self.final_summary,
            "error": self.error,
        }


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
    control_mode: str = "chat"  # chat | direct_tool | plan_and_execute | subagent | local_stop | confirmation
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    task_id: str | None = None
    task: dict[str, Any] | None = None
    subagent_job_id: str | None = None
    subagent: dict[str, Any] | None = None
    needs_confirmation: bool = False
    needs_clarification: bool = False
    context_snapshot_id: str = ""
    intent: dict[str, Any] = Field(default_factory=dict)
    trace: dict[str, Any] = Field(default_factory=dict)

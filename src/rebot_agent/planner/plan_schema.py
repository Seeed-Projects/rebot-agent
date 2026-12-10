"""Structured TaskPlan (DAG) data models."""

from __future__ import annotations

import time
import uuid
from enum import StrEnum
from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class FailureAction(StrEnum):
    ABORT = "abort"
    RETRY_SAFE_ONLY = "retry_safe_only"
    REPERCEIVE_AND_REPLAN = "reperceive_and_replan"
    ASK_USER = "ask_user"
    SKIP = "skip"


class PlanStep(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    step_id: str = Field(validation_alias=AliasChoices("step_id", "id"))
    title: str = ""
    skill_id: str = Field(validation_alias=AliasChoices("skill_id", "tool"))
    params: dict[str, Any] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("params", "args"),
    )
    depends_on: list[str] = Field(default_factory=list)
    save_as: str | None = None
    condition: str | None = None
    expected_postconditions: list[str] = Field(default_factory=list)
    on_failure: FailureAction = FailureAction.REPERCEIVE_AND_REPLAN
    max_retries: int = 0
    timeout_sec: float | None = None
    requires_confirmation: bool = False
    allow_parallel: bool = False


class TaskPlan(BaseModel):
    plan_id: str = Field(default_factory=lambda: f"plan_{uuid.uuid4().hex[:10]}")
    revision: int = 1
    goal: str
    source: str = "llm_planner"  # fast_path | direct_tool | llm_planner | mcp_plan | skill_workflow | replan
    priority: int = 50
    steps: list[PlanStep] = Field(default_factory=list)
    max_replan_attempts: int = 2
    requires_user_confirmation: bool = False
    confirmation_prompt: str = ""
    created_at: float = Field(default_factory=time.time)
    metadata: dict[str, Any] = Field(default_factory=dict)

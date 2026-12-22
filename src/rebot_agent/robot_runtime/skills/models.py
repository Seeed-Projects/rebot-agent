"""Data models for Robot Runtime Skills (SKILL.md knowledge/workflows + .zip plugins)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class SkillLifecycleStatus(StrEnum):
    DRAFT = "draft"
    VALIDATING = "validating"
    ACTIVE = "active"
    DISABLED = "disabled"


class SkillCatalogItem(BaseModel):
    """Lightweight metadata injected into Context Builder (progressive disclosure)."""

    name: str
    description: str
    version: str = "0.1.0"
    origin: str = "builtin"  # builtin | custom | learned | zip_plugin
    execution_type: str = "knowledge"  # knowledge | workflow | tool_plugin | learned_trajectory
    status: SkillLifecycleStatus = SkillLifecycleStatus.ACTIVE
    tags: list[str] = Field(default_factory=list)
    capability_group: str = ""
    preferred: bool = False
    trigger_phrases: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    recorded_mode: str = ""  # "" | hardware | simulation
    required_tools: list[str] = Field(default_factory=list)
    required_hardware: list[str] = Field(default_factory=list)
    available: bool = True
    missing_hardware: list[str] = Field(default_factory=list)
    unavailable_reason: str = ""
    has_workflow: bool = False
    landmarks_count: int = 0
    backed_tool_name: str | None = None
    backed_skill_id: str | None = None
    editable: bool = False


class SkillEntry(SkillCatalogItem):
    """Full Skill record including SKILL.md body, optional workflow JSON, landmarks, and resource files."""

    body: str = ""
    path: str = ""
    workflow: dict[str, Any] | None = None
    landmarks: list[dict[str, Any]] = Field(default_factory=list)
    resources: list[str] = Field(default_factory=list)

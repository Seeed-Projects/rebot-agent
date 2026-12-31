"""Standardized Skill SDK for pluggable embodied robotic arm capabilities."""

from __future__ import annotations

import time
from enum import StrEnum
from typing import Any, TypeVar

from pydantic import BaseModel, Field


class SafetyLevel(StrEnum):
    READ_ONLY = "read_only"
    LOW_RISK = "low_risk"
    MEDIUM_RISK = "medium_risk"
    HIGH_RISK = "high_risk"


class SideEffectLevel(StrEnum):
    NONE = "none"
    REVERSIBLE = "reversible"
    PHYSICAL_STATE_CHANGE = "physical_state_change"
    CRITICAL = "critical"


class HardwareResource(StrEnum):
    ARM_MOTION = "arm_motion"
    GRIPPER = "gripper"
    RGBD_CAMERA = "rgbd_camera"
    AUDIO_OUT = "audio_out"


class SkillErrorCode(StrEnum):
    OK = "OK"
    INVALID_PARAMS = "INVALID_PARAMS"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    RESOURCE_BUSY = "RESOURCE_BUSY"
    SAFETY_BLOCKED = "SAFETY_BLOCKED"
    SAFETY_PREEMPTED = "SAFETY_PREEMPTED"
    CALIBRATION_INVALID = "CALIBRATION_INVALID"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"
    OBJECT_NOT_FOUND = "OBJECT_NOT_FOUND"
    IK_UNREACHABLE = "IK_UNREACHABLE"
    POSTCONDITION_FAILED = "POSTCONDITION_FAILED"
    GRASP_EMPTY = "GRASP_EMPTY"
    HARDWARE_ERROR = "HARDWARE_ERROR"
    INTERNAL_ERROR = "INTERNAL_ERROR"


_RESOURCE_TO_CAPABILITY: dict[HardwareResource, str] = {
    HardwareResource.ARM_MOTION: "arm",
    HardwareResource.GRIPPER: "gripper",
    HardwareResource.RGBD_CAMERA: "camera",
    HardwareResource.AUDIO_OUT: "audio_out",
}


class SkillManifest(BaseModel):
    skill_id: str
    tool_name: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    read_only_actions: tuple[str, ...] = ()
    name: str
    description: str
    version: str = "0.1.0"
    category: str  # perception | manipulation | tracking | emotion | safety_sim | external
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    preconditions: list[str] = Field(default_factory=list)
    expected_postconditions: list[str] = Field(default_factory=list)
    required_resources: list[HardwareResource] = Field(default_factory=list)
    required_hardware: list[str] = Field(default_factory=list)
    optional_hardware: list[str] = Field(default_factory=list)
    safety_level: SafetyLevel = SafetyLevel.READ_ONLY
    side_effect_level: SideEffectLevel = SideEffectLevel.NONE
    timeout_sec: float = 15.0
    cancellable: bool = True
    concurrent_allowed: bool = False
    requires_confirmation: bool = False
    transport: str = "in_process"  # in_process | ipc | http_rpc | mcp | ros2
    enabled: bool = True
    implementation_mode: str = "mock"  # mock | hardware | hybrid
    origin: str = "builtin"  # builtin | uploaded | remote | local_dir
    author: str = "rebot-agent"
    tags: list[str] = Field(default_factory=list)
    guidance: str = ""
    intent_examples: dict[str, dict[str, Any]] = Field(default_factory=dict)
    trigger_keywords: list[str] = Field(default_factory=list)
    removable: bool = False
    overrides_builtin: bool = False

    def effective_required_hardware(self) -> list[str]:
        """Return explicit required_hardware, or derive canonical capabilities from required_resources."""
        if self.required_hardware:
            return list(dict.fromkeys(self.required_hardware))
        caps: list[str] = []
        for res in self.required_resources:
            cap = _RESOURCE_TO_CAPABILITY.get(res)
            if cap and cap not in caps:
                caps.append(cap)
        return caps


InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)


class SkillResult(BaseModel):
    ok: bool
    error_code: SkillErrorCode = SkillErrorCode.OK
    message: str = ""
    output: dict[str, Any] = Field(default_factory=dict)
    started_at: float = Field(default_factory=time.monotonic)
    finished_at: float = Field(default_factory=time.monotonic)
    first_motion_at: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

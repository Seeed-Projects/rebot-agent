"""Safety state machine enums, events, verdicts, and incident records."""

from __future__ import annotations

import time
import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class SafetyState(StrEnum):
    BOOTING = "BOOTING"
    SELF_CHECK = "SELF_CHECK"
    SAFE_IDLE = "SAFE_IDLE"
    SAFE_ACTIVE = "SAFE_ACTIVE"
    WARNING = "WARNING"
    FAULT_STOP = "FAULT_STOP"
    ESTOP_LATCHED = "ESTOP_LATCHED"
    RECOVERY_REQUIRED = "RECOVERY_REQUIRED"


class SafetyVerdict(BaseModel):
    allowed: bool
    state: SafetyState
    reason: str = "OK"
    effective_speed_scale: float = 1.0
    requires_user_confirmation: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class SafetyIncident(BaseModel):
    incident_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: float = Field(default_factory=time.time)
    monotonic_ts: float = Field(default_factory=time.monotonic)
    previous_state: SafetyState
    new_state: SafetyState
    severity: str  # info | warning | fault | estop
    source: str
    reason: str
    event_to_stop_cmd_ms: float | None = None
    event_to_rest_ms: float | None = None
    stopping_distance_mm: float | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class SettlingResult(BaseModel):
    settled: bool
    reason: str
    elapsed_ms: float
    last_max_joint_vel_rad_s: float = 0.0
    fault_triggered: bool = False

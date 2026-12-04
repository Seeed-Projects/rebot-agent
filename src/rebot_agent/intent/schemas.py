"""Schemas for intent classification, multi-turn clarification, and interaction traces."""

from __future__ import annotations

import time
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class IntentType(StrEnum):
    STOP_CANCEL = "STOP_CANCEL"
    SIMPLE_CONTROL = "SIMPLE_CONTROL"
    EMOTION = "EMOTION"
    COMPLEX_TASK = "COMPLEX_TASK"
    CHAT = "CHAT"
    CLARIFICATION_NEEDED = "CLARIFICATION_NEEDED"
    CONFIRMATION_REPLY = "CONFIRMATION_REPLY"


class IntentResult(BaseModel):
    intent_type: IntentType
    confidence: float = 0.95
    fast_path: bool = False
    goal: str = ""
    action: str | None = None
    target_object: str | None = None
    target_zone: str | None = None
    emotion: str | None = None
    constraints: dict[str, Any] = Field(default_factory=dict)
    priority: int = 50
    clarification_question: str = ""
    confirmed: bool | None = None
    route_source: str = "rule"  # rule | local_slm | cloud_llm
    latency_ms: float = 0.0


class ConversationTurn(BaseModel):
    role: str  # user | assistant
    text: str
    modality: str = "text"  # text | voice
    timestamp: float = Field(default_factory=time.time)
    intent_type: str | None = None
    task_id: str | None = None


class PendingClarification(BaseModel):
    original_text: str
    missing_slot: str  # target_object | target_zone | confirm_task
    task_id: str | None = None
    partial_intent: dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)

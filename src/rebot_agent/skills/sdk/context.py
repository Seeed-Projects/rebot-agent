"""Standardized Skill SDK for pluggable embodied robotic arm capabilities."""

from __future__ import annotations

import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rebot_agent.core.event_bus import EventBus
    from rebot_agent.core.metrics import MetricsCollector
    from rebot_agent.hardware.base import RobotAdapter
    from rebot_agent.safety.supervisor import SafetySupervisor
    from rebot_agent.skills.observation import ObservationAdapter
    from rebot_agent.world.state_store import WorldStateStore


@dataclass
class SkillContext:
    world: WorldStateStore
    robot: RobotAdapter
    safety: SafetySupervisor
    observation: ObservationAdapter
    event_bus: EventBus
    cancel_event: threading.Event = field(default_factory=threading.Event)
    metrics: MetricsCollector | None = None
    task_id: str = "standalone"
    step_id: str = "step_0"
    step_outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    vision_inspector: Callable[[str], Awaitable[dict[str, Any] | None]] | None = None

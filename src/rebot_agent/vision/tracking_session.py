"""Thread-safe live session controller bridging background visual tracking and lock-free voice adjustments."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from rebot_agent.core.event_bus import EventBus
from rebot_agent.vision.models import TrackingLiveState


@dataclass
class TrackingCommand:
    kind: str  # "adjust" | "retarget" | "pause" | "resume"
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.monotonic)


class TrackingSessionController:
    """Lock-free control plane owned by RobotRuntime for active NanoTrack IBVS sessions."""

    def __init__(self, event_bus: EventBus | None = None) -> None:
        self._event_bus = event_bus
        self._lock = threading.RLock()
        self._state = TrackingLiveState()
        self._commands: deque[TrackingCommand] = deque(maxlen=32)
        self._session_token: str | None = None

    def register_active(
        self,
        *,
        task_id: str,
        target_query: str | None,
        target_label: str,
        tracker_backend: str,
        geometry_source: str,
        bbox_norm: tuple[float, float, float, float],
        speed_scale: float,
        distance_keeping: bool,
        appearance_thresh: float,
    ) -> str:
        token = f"{task_id}:{time.monotonic_ns()}"
        with self._lock:
            self._session_token = token
            self._commands.clear()
            self._state = TrackingLiveState(
                active=True,
                state="starting",
                task_id=task_id,
                target_query=target_query,
                target_label=target_label,
                tracker_backend=tracker_backend,
                geometry_source=geometry_source,
                bbox_norm=bbox_norm,
                confidence=1.0,
                speed_scale=speed_scale,
                distance_keeping=distance_keeping,
                appearance_thresh=appearance_thresh,
                updated_at=time.monotonic(),
            )
        self._emit("tracking.state_changed", self.snapshot())
        return token

    def update_live_state(self, token: str, **updates: Any) -> None:
        with self._lock:
            if self._session_token != token:
                return
            updates["updated_at"] = time.monotonic()
            self._state = self._state.model_copy(update=updates)

    def unregister(self, token: str, *, final_reason: str = "") -> None:
        with self._lock:
            if self._session_token != token:
                return
            self._session_token = None
            self._commands.clear()
            self._state = TrackingLiveState(
                active=False,
                state="idle",
                warnings=[final_reason] if final_reason else [],
                updated_at=time.monotonic(),
            )
        self._emit("tracking.state_changed", self.snapshot())

    def is_active(self) -> bool:
        with self._lock:
            return bool(self._state.active and self._session_token is not None)

    def active_task_id(self) -> str | None:
        with self._lock:
            return self._state.task_id if self._state.active else None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._state.model_dump()

    def enqueue_command(self, kind: str, payload: dict[str, Any] | None = None) -> tuple[bool, str]:
        with self._lock:
            if not self._state.active or self._session_token is None:
                return False, "当前没有正在运行的视觉跟拍会话。"
            cmd = TrackingCommand(kind=kind, payload=dict(payload or {}))
            self._commands.append(cmd)
        self._emit("tracking.adjusted", {"kind": kind, "payload": dict(payload or {})})
        return True, "OK"

    def drain_commands(self, token: str) -> list[TrackingCommand]:
        with self._lock:
            if self._session_token != token:
                return []
            items = list(self._commands)
            self._commands.clear()
            return items

    def _emit(self, topic: str, payload: dict[str, Any]) -> None:
        if self._event_bus is not None:
            self._event_bus.publish_threadsafe(topic, payload, source="tracking_session", priority=50)

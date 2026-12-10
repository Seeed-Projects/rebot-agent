"""Async event bus with thread-safe publishing for cross-thread safety notifications."""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import threading
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger("rebot_agent.event_bus")


class Event(BaseModel):
    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    sequence: int = 0
    topic: str
    source: str = "system"
    priority: int = 50  # Higher value = higher priority (safety = 100)
    timestamp: float = Field(default_factory=time.time)
    monotonic_ts: float = Field(default_factory=time.monotonic)
    payload: dict[str, Any] = Field(default_factory=dict)


EventHandler = Callable[[Event], Awaitable[None] | None]


class EventBus:
    """In-process pub/sub event bus supporting wildcard patterns and threadsafe publish."""

    def __init__(self, history_size: int = 500) -> None:
        self._subscribers: list[tuple[str, EventHandler]] = []
        self._history: deque[Event] = deque(maxlen=history_size)
        self._lock = threading.RLock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._seq: int = 0

    def _next_sequence_locked(self) -> int:
        self._seq += 1
        return self._seq

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self, pattern: str, handler: EventHandler) -> Callable[[], None]:
        """Subscribe to topic pattern (supports fnmatch wildcards like 'safety.*' or '*')."""
        entry = (pattern, handler)
        with self._lock:
            self._subscribers.append(entry)

        def _unsubscribe() -> None:
            with self._lock:
                if entry in self._subscribers:
                    self._subscribers.remove(entry)

        return _unsubscribe

    async def publish(
        self,
        topic: str,
        payload: dict[str, Any] | None = None,
        *,
        source: str = "system",
        priority: int = 50,
    ) -> Event:
        event = Event(
            topic=topic,
            source=source,
            priority=priority,
            payload=payload or {},
        )
        return await self.publish_event(event)

    async def publish_event(self, event: Event) -> Event:
        with self._lock:
            if event.sequence <= 0:
                event = event.model_copy(update={"sequence": self._next_sequence_locked()})
            self._history.append(event)
            matched = [
                handler
                for pattern, handler in self._subscribers
                if fnmatch.fnmatch(event.topic, pattern)
            ]

        for handler in matched:
            try:
                res = handler(event)
                if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                    await res
            except Exception as exc:
                logger.warning("Event handler error for topic %s: %s", event.topic, exc)
        return event

    def publish_threadsafe(
        self,
        topic: str,
        payload: dict[str, Any] | None = None,
        *,
        source: str = "system",
        priority: int = 50,
    ) -> Event:
        """Safe to call from dedicated threads (e.g., SafetySupervisor monitor thread)."""
        event = Event(
            topic=topic,
            source=source,
            priority=priority,
            payload=payload or {},
        )
        with self._lock:
            event = event.model_copy(update={"sequence": self._next_sequence_locked()})
            self._history.append(event)
        loop = self._loop
        if loop is not None and loop.is_running():
            asyncio.run_coroutine_threadsafe(self._dispatch_only(event), loop)
        return event

    async def _dispatch_only(self, event: Event) -> None:
        with self._lock:
            matched = [
                handler
                for pattern, handler in self._subscribers
                if fnmatch.fnmatch(event.topic, pattern)
            ]
        for handler in matched:
            try:
                res = handler(event)
                if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                    await res
            except Exception as exc:
                logger.warning("Threadsafe event handler error for %s: %s", event.topic, exc)

    def recent_events(self, topic_pattern: str = "*", limit: int = 50) -> list[Event]:
        with self._lock:
            items = list(self._history)
        matched = [e for e in reversed(items) if fnmatch.fnmatch(e.topic, topic_pattern)]
        return matched[:limit]

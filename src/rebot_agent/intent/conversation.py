"""Multi-turn conversation state, pending clarification slots, and session trace storage."""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from typing import Any

from rebot_agent.intent.schemas import ConversationTurn, PendingClarification


class ConversationManager:
    """Manages multi-turn dialogue context, pending clarifications, and debug traces."""

    def __init__(self, max_turns: int = 30, max_traces: int = 50) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, deque[ConversationTurn]] = defaultdict(
            lambda: deque(maxlen=max_turns)
        )
        self._pending: dict[str, PendingClarification] = {}
        self._traces: dict[str, deque[dict[str, Any]]] = defaultdict(
            lambda: deque(maxlen=max_traces)
        )

    def add_turn(self, session_id: str, turn: ConversationTurn) -> None:
        with self._lock:
            self._sessions[session_id].append(turn)

    def get_history(self, session_id: str, limit: int = 12) -> list[ConversationTurn]:
        with self._lock:
            turns = list(self._sessions.get(session_id, []))
        return turns[-limit:]

    def set_pending(self, session_id: str, pending: PendingClarification | None) -> None:
        with self._lock:
            if pending is None:
                self._pending.pop(session_id, None)
            else:
                self._pending[session_id] = pending

    def get_pending(self, session_id: str) -> PendingClarification | None:
        with self._lock:
            p = self._pending.get(session_id)
            return p.model_copy(deep=True) if p else None

    def add_trace(self, session_id: str, trace: dict[str, Any]) -> None:
        with self._lock:
            self._traces[session_id].append(trace)

    def get_traces(self, session_id: str, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._traces.get(session_id, []))[-limit:]

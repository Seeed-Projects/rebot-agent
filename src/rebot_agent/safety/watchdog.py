"""Software watchdog tracking sensor, hardware, and runtime heartbeats."""

from __future__ import annotations

import threading
import time


class WatchdogMonitor:
    """Tracks monotonic heartbeats for critical subsystems; fail-closed on expiry."""

    def __init__(self, default_timeout_sec: float = 2.0) -> None:
        self._default_timeout = default_timeout_sec
        self._lock = threading.RLock()
        self._heartbeats: dict[str, float] = {}
        self._timeouts: dict[str, float] = {}

    def register(self, name: str, timeout_sec: float | None = None) -> None:
        with self._lock:
            self._heartbeats[name] = time.monotonic()
            self._timeouts[name] = timeout_sec if timeout_sec is not None else self._default_timeout

    def unregister(self, name: str) -> None:
        with self._lock:
            self._heartbeats.pop(name, None)
            self._timeouts.pop(name, None)

    def feed(self, name: str, sampled_at: float | None = None) -> None:
        with self._lock:
            self._heartbeats[name] = time.monotonic() if sampled_at is None else sampled_at
            if name not in self._timeouts:
                self._timeouts[name] = self._default_timeout

    def expired(self, now_monotonic: float | None = None) -> list[tuple[str, float]]:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        expired_items: list[tuple[str, float]] = []
        with self._lock:
            for name, last_ts in self._heartbeats.items():
                limit = self._timeouts.get(name, self._default_timeout)
                age = now - last_ts
                if age > limit:
                    expired_items.append((name, age))
        return expired_items

    def snapshot(self) -> dict[str, float]:
        now = time.monotonic()
        with self._lock:
            return {name: round(now - ts, 4) for name, ts in self._heartbeats.items()}

"""Circuit breaker and network/provider health tracker for ModelRouter."""

from __future__ import annotations

import threading
import time
from typing import Any


class ProviderHealthState:
    def __init__(self, provider_id: str, failure_threshold: int = 3, cooldown_sec: float = 30.0) -> None:
        self.provider_id = provider_id
        self.failure_threshold = failure_threshold
        self.cooldown_sec = cooldown_sec
        self.consecutive_failures: int = 0
        self.circuit_open_until: float = 0.0
        self.last_error: str = ""
        self.last_latency_ms: float | None = None
        self.total_calls: int = 0
        self.total_failures: int = 0
        self._lock = threading.RLock()

    def is_available(self, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        with self._lock:
            return t >= self.circuit_open_until

    def record_success(self, latency_ms: float) -> None:
        with self._lock:
            self.total_calls += 1
            self.consecutive_failures = 0
            self.circuit_open_until = 0.0
            self.last_error = ""
            self.last_latency_ms = round(latency_ms, 2)

    def record_failure(self, error: str) -> None:
        with self._lock:
            self.total_calls += 1
            self.total_failures += 1
            self.consecutive_failures += 1
            self.last_error = error
            if self.consecutive_failures >= self.failure_threshold:
                self.circuit_open_until = time.monotonic() + self.cooldown_sec

    def reset(self) -> None:
        with self._lock:
            self.consecutive_failures = 0
            self.circuit_open_until = 0.0
            self.last_error = ""

    def to_dict(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            circuit_open = now < self.circuit_open_until
            return {
                "provider_id": self.provider_id,
                "healthy": not circuit_open,
                "circuit_open": circuit_open,
                "cooldown_remaining_sec": round(max(0.0, self.circuit_open_until - now), 1),
                "consecutive_failures": self.consecutive_failures,
                "total_calls": self.total_calls,
                "total_failures": self.total_failures,
                "last_latency_ms": self.last_latency_ms,
                "last_error": self.last_error,
            }

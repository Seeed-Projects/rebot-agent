"""Circuit breaker and network/provider health tracker for ModelRouter."""

from __future__ import annotations

import threading
import time
from typing import Any

# Non-transient account/billing/auth errors that will NOT self-heal in 30 seconds.
_HARD_FAILURE_MARKERS = (
    "credit_balance_exhausted",
    "insufficient_quota",
    "no credits remaining",
    "exceeded your current quota",
    "billing_hard_limit",
    "invalid_api_key",
    "incorrect api key",
    "authentication_error",
    "permission_denied",
    "account_deactivated",
    "status_code: 401",
    "status_code: 403",
    "401 unauthorized",
)

_CONN_FAILURE_MARKERS = (
    "connection error",
    "apiconnectionerror",
    "connecttimeout",
    "connecterror",
    "readtimeout",
    "timed out",
    "响应超时",
)


def is_hard_provider_error(error: str) -> bool:
    low = (error or "").lower()
    return any(m in low for m in _HARD_FAILURE_MARKERS)


def is_connection_provider_error(error: str) -> bool:
    low = (error or "").lower()
    return any(m in low for m in _CONN_FAILURE_MARKERS)


class ProviderHealthState:
    def __init__(
        self,
        provider_id: str,
        failure_threshold: int = 3,
        cooldown_sec: float = 30.0,
        hard_error_cooldown_sec: float = 600.0,
    ) -> None:
        self.provider_id = provider_id
        self.failure_threshold = failure_threshold
        self.cooldown_sec = cooldown_sec
        self.hard_error_cooldown_sec = hard_error_cooldown_sec
        self.consecutive_failures: int = 0
        self.trip_count: int = 0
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
            self.trip_count = 0
            self.circuit_open_until = 0.0
            self.last_error = ""
            self.last_latency_ms = round(latency_ms, 2)

    def record_failure(self, error: str) -> None:
        with self._lock:
            self.total_calls += 1
            self.total_failures += 1
            self.consecutive_failures += 1
            self.last_error = error
            if is_hard_provider_error(error):
                # Quota/billing/auth errors won't recover in 30s; fail over immediately for 10 min.
                self.trip_count += 1
                self.circuit_open_until = time.monotonic() + max(
                    self.cooldown_sec, self.hard_error_cooldown_sec
                )
                return
            eff_threshold = (
                min(self.failure_threshold, 2)
                if is_connection_provider_error(error)
                else self.failure_threshold
            )
            if self.consecutive_failures >= eff_threshold:
                self.trip_count += 1
                backoff = min(300.0, self.cooldown_sec * (2 ** min(self.trip_count - 1, 4)))
                self.circuit_open_until = time.monotonic() + backoff

    def reset(self) -> None:
        with self._lock:
            self.consecutive_failures = 0
            self.trip_count = 0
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

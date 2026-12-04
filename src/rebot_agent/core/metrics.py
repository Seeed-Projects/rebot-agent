"""Monotonic-clock latency, reliability, and resource telemetry collector."""

from __future__ import annotations

import math
import os
import threading
import time
from collections import defaultdict, deque
from typing import Any

import psutil
from pydantic import BaseModel


class MetricSummary(BaseModel):
    name: str
    unit: str
    count: int
    p50: float | None = None
    p95: float | None = None
    max: float | None = None
    mean: float | None = None


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_vals[low]
    return sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * (rank - low)


class MetricsCollector:
    """Tracks monotonic latency distributions, task/recovery counters, and system usage."""

    def __init__(self, max_samples: int = 1000) -> None:
        self._samples: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=max_samples))
        self._units: dict[str, str] = {}
        self._counters: dict[str, int] = defaultdict(int)
        self._lock = threading.RLock()
        self._process = psutil.Process(os.getpid())
        self._started_monotonic = time.monotonic()

    def observe(self, name: str, value: float, unit: str = "ms") -> None:
        with self._lock:
            self._samples[name].append(float(value))
            self._units[name] = unit

    def observe_duration_ms(self, name: str, start_monotonic: float, end_monotonic: float | None = None) -> float:
        end = time.monotonic() if end_monotonic is None else end_monotonic
        duration_ms = max(0.0, (end - start_monotonic) * 1000.0)
        self.observe(name, duration_ms, unit="ms")
        return duration_ms

    def increment(self, counter: str, delta: int = 1) -> None:
        with self._lock:
            self._counters[counter] += delta

    def summarize(self, name: str) -> MetricSummary:
        with self._lock:
            vals = sorted(self._samples.get(name, []))
            unit = self._units.get(name, "ms")
        if not vals:
            return MetricSummary(name=name, unit=unit, count=0)
        return MetricSummary(
            name=name,
            unit=unit,
            count=len(vals),
            p50=round(_percentile(vals, 50.0), 3),
            p95=round(_percentile(vals, 95.0), 3),
            max=round(vals[-1], 3),
            mean=round(sum(vals) / len(vals), 3),
        )

    def all_summaries(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            names = list(self._samples.keys())
        return {name: self.summarize(name).model_dump() for name in names}

    def counters(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counters)

    def system_resources(self) -> dict[str, Any]:
        vm = psutil.virtual_memory()
        proc_mem = self._process.memory_info()
        return {
            "uptime_sec": round(time.monotonic() - self._started_monotonic, 2),
            "process_cpu_percent": round(self._process.cpu_percent(interval=None), 2),
            "process_rss_mb": round(proc_mem.rss / (1024 * 1024), 2),
            "system_cpu_percent": round(psutil.cpu_percent(interval=None), 2),
            "system_memory_percent": round(vm.percent, 2),
            "system_memory_available_mb": round(vm.available / (1024 * 1024), 1),
        }

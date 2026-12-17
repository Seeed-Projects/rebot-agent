"""Compact lossless-quantized trajectory codec, endpoint-preserving smoother, and pacing helpers.

Format matches the proven int32 second-difference + zlib + base64 layout used by B601 baked motions,
stored directly in SI units (`rad` for joints 0..dof-1, `0..1` open ratio for channel `dof`).
"""

from __future__ import annotations

import base64
import math
import zlib
from collections.abc import Sequence
from typing import Any

import numpy as np

TRAJ_ENCODING = "int32 second differences, zlib, base64"
DEFAULT_STEP_RAD = 1e-6


def encode_trajectory_frames(
    frames: np.ndarray,
    *,
    step_rad: float = DEFAULT_STEP_RAD,
) -> dict[str, Any]:
    """Encode an `(N, C)` float trajectory matrix into a compact JSON-safe dict."""
    arr = np.asarray(frames, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D trajectory array, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return {
            "shape": [0, int(arr.shape[1])],
            "step_rad": float(step_rad),
            "encoding": TRAJ_ENCODING,
            "data": "",
        }
    q = np.round(arr / float(step_rad)).astype(np.int64)
    d2 = np.diff(q, n=2, axis=0, prepend=np.zeros((2, q.shape[1]), dtype=np.int64))
    if d2.size > 0 and int(np.abs(d2).max()) >= 2**31:
        raise ValueError("Trajectory second difference exceeds signed int32 range.")
    raw = zlib.compress(d2.astype("<i4").tobytes(), level=9)
    return {
        "shape": [int(q.shape[0]), int(q.shape[1])],
        "step_rad": float(step_rad),
        "encoding": TRAJ_ENCODING,
        "data": base64.b64encode(raw).decode("ascii"),
    }


def decode_trajectory_frames(stored: dict[str, Any]) -> np.ndarray:
    """Decode an encoded trajectory dict back to `(N, C)` float64 ndarray."""
    shape = stored.get("shape") or [0, 7]
    if len(shape) != 2:
        raise ValueError(f"Invalid trajectory shape metadata: {shape!r}")
    rows, cols = int(shape[0]), int(shape[1])
    if rows == 0:
        return np.zeros((0, cols), dtype=np.float64)
    if stored.get("encoding") != TRAJ_ENCODING:
        raise ValueError(f"Unsupported trajectory encoding: {stored.get('encoding')!r}")
    raw_bytes = zlib.decompress(base64.b64decode(str(stored.get("data") or "")))
    d2 = np.frombuffer(raw_bytes, dtype="<i4").reshape((rows, cols)).astype(np.int64)
    step = float(stored.get("step_rad", DEFAULT_STEP_RAD))
    return np.cumsum(np.cumsum(d2, axis=0), axis=0).astype(np.float64) * step


def smooth_endpoint_preserving(frames: np.ndarray, *, window: int = 5) -> np.ndarray:
    """Apply zero-phase box/triangular smoothing while preserving exact start and end poses."""
    arr = np.asarray(frames, dtype=np.float64).copy()
    n = arr.shape[0]
    w = max(3, int(window) | 1)  # odd >= 3
    if n < w + 2:
        return arr
    half = w // 2
    weights = np.array([half + 1 - abs(k) for k in range(-half, half + 1)], dtype=np.float64)
    weights /= float(weights.sum())
    out = arr.copy()
    for i in range(1, n - 1):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = arr[lo:hi]
        # Align kernel slice to boundary
        k_lo = half - (i - lo)
        k_hi = k_lo + (hi - lo)
        kw = weights[k_lo:k_hi]
        kw = kw / float(kw.sum())
        out[i] = np.sum(seg * kw[:, None], axis=0)
    out[0] = arr[0]
    out[-1] = arr[-1]
    return out


def resample_segment_uniform(
    times_sec: Sequence[float] | np.ndarray,
    frames: np.ndarray,
    *,
    fps: float = 30.0,
    min_duration_sec: float = 0.25,
    max_nominal_vel_rad_s: float = 0.70,
    dof: int = 6,
) -> tuple[np.ndarray, float]:
    """Resample unevenly-spaced demonstration samples onto a smooth uniform `fps` grid.

    Automatically stretches ultra-fast synthetic/mock drags so peak joint speed stays safe.
    """
    arr = np.asarray(frames, dtype=np.float64)
    t = np.asarray(times_sec, dtype=np.float64)
    if arr.shape[0] == 0:
        return np.zeros((0, arr.shape[1]), dtype=np.float64), 0.0
    if arr.shape[0] == 1:
        return arr.copy(), 0.0

    # Ensure strictly non-decreasing timestamps
    t_rel = t - float(t[0])
    raw_dur = float(t_rel[-1])
    # Compute cumulative joint path excursion for conservative minimum duration
    step_deltas = np.max(np.abs(np.diff(arr[:, :dof], axis=0)), axis=1)
    total_excursion = float(np.sum(step_deltas))
    safe_min_dur = max(float(min_duration_sec), total_excursion / max(0.10, float(max_nominal_vel_rad_s)))
    eff_dur = max(raw_dur, safe_min_dur)

    n_out = max(2, int(math.ceil(eff_dur * float(fps))) + 1)
    if raw_dur <= 1e-6:
        # Parameterize by cumulative joint arc length when samples share identical timestamps
        cum = np.concatenate([[0.0], np.cumsum(np.maximum(step_deltas, 1e-6))])
        t_src = (cum / float(cum[-1])) * eff_dur
    else:
        scale = eff_dur / raw_dur
        t_src = t_rel * scale
        # Deduplicate strictly identical timestamps for np.interp monotonicity
        for i in range(1, len(t_src)):
            if t_src[i] <= t_src[i - 1]:
                t_src[i] = t_src[i - 1] + 1e-6
        eff_dur = float(t_src[-1])

    t_grid = np.linspace(0.0, eff_dur, n_out)
    out = np.empty((n_out, arr.shape[1]), dtype=np.float64)
    for col in range(arr.shape[1]):
        out[:, col] = np.interp(t_grid, t_src, arr[:, col])
    out[0] = arr[0]
    out[-1] = arr[-1]
    return out, round(eff_dur, 3)


def compute_replay_frame_dt(
    q_prev_rad: Sequence[float] | np.ndarray,
    q_next_rad: Sequence[float] | np.ndarray,
    *,
    nominal_dt: float,
    max_joint_vel_rad_s: float | None,
) -> float:
    """Return velocity-bounded frame duration so real hardware never exceeds safe joint speed."""
    dt = max(0.005, float(nominal_dt))
    if max_joint_vel_rad_s is None or max_joint_vel_rad_s <= 0.0:
        return dt
    prev = np.asarray(q_prev_rad, dtype=np.float64)
    nxt = np.asarray(q_next_rad, dtype=np.float64)
    max_dq = float(np.max(np.abs(nxt - prev))) if prev.size else 0.0
    if max_dq <= 1e-6:
        return dt
    return max(dt, max_dq / float(max_joint_vel_rad_s))

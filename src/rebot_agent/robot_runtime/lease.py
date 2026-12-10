"""Exclusive motion ControlLeaseManager with monotonically increasing fencing epochs.

Guarantees that at most ONE active Agent Harness / external controller holds arm motion
control at a time, and any delayed/stale tool calls from a previously active Harness
are deterministically rejected with LEASE_REVOKED after switching.
"""

from __future__ import annotations

import threading
import time
import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class LeaseScope(StrEnum):
    READ_ONLY = "read_only"
    STANDARD = "standard"        # Read + safe/verified skills & plans
    FULL_MOTION = "full_motion"  # Read + atomic motion tools + plans + skills


class CallerContext(BaseModel):
    """Authenticated caller identity derived strictly from transport/session auth (never LLM args)."""

    caller_id: str = "internal"
    caller_type: str = "harness"  # harness | external_mcp | cli | web | system
    scope: LeaseScope = LeaseScope.FULL_MOTION
    lease_epoch: int | None = None
    session_id: str = "default"
    trusted_internal: bool = False


class ControlLease(BaseModel):
    lease_id: str = Field(default_factory=lambda: f"lease_{uuid.uuid4().hex[:10]}")
    holder_id: str
    holder_type: str = "harness"
    epoch: int
    scope: LeaseScope = LeaseScope.FULL_MOTION
    issued_at: float = Field(default_factory=time.time)
    issued_mono: float = Field(default_factory=time.monotonic)
    reason: str = ""


class ControlLeaseManager:
    """Thread-safe exclusive control lease arbiter with fencing epochs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._epoch: int = 0
        self._active: ControlLease | None = None
        self._history: list[ControlLease] = []

    @property
    def current_epoch(self) -> int:
        with self._lock:
            return self._epoch

    @property
    def active_lease(self) -> ControlLease | None:
        with self._lock:
            return self._active.model_copy(deep=True) if self._active else None

    def acquire(
        self,
        holder_id: str,
        *,
        holder_type: str = "harness",
        scope: LeaseScope = LeaseScope.FULL_MOTION,
        reason: str = "",
    ) -> ControlLease:
        """Issue a new exclusive control lease, revoking any previous lease via epoch increment."""
        with self._lock:
            self._epoch += 1
            lease = ControlLease(
                holder_id=holder_id,
                holder_type=holder_type,
                epoch=self._epoch,
                scope=scope,
                reason=reason,
            )
            self._active = lease
            self._history.append(lease)
            if len(self._history) > 50:
                self._history = self._history[-50:]
            return lease.model_copy(deep=True)

    def revoke_active(self, *, reason: str = "revoked") -> int:
        """Revoke the current lease without assigning a new holder; increments fencing epoch."""
        with self._lock:
            self._epoch += 1
            self._active = None
            return self._epoch

    def verify_control(
        self,
        caller: CallerContext,
        *,
        requires_mutation: bool,
    ) -> tuple[bool, str, str]:
        """Verify whether `caller` is permitted to execute a read or mutating/motion tool.

        Returns `(allowed, error_code, message)`.
        """
        if not requires_mutation:
            return True, "OK", "Read-only access permitted."

        if caller.scope == LeaseScope.READ_ONLY:
            return (
                False,
                "PERMISSION_DENIED",
                f"Caller '{caller.caller_id}' has read_only scope and cannot invoke mutating/motion tools.",
            )

        with self._lock:
            active = self._active
            cur_epoch = self._epoch

        # If caller explicitly carries a fencing epoch (e.g. Harness session token), it MUST match!
        if caller.lease_epoch is not None and caller.lease_epoch != cur_epoch:
            return (
                False,
                "LEASE_REVOKED",
                (
                    f"Control lease epoch {caller.lease_epoch} for '{caller.caller_id}' has been revoked "
                    f"(active epoch is {cur_epoch}, holder='{active.holder_id if active else 'none'}')."
                ),
            )

        if caller.trusted_internal:
            return True, "OK", "Trusted internal caller authorized."

        if active is None:
            # No active exclusive holder -> allow external authenticated caller with write scope
            # to auto-claim control if epoch was not stale.
            return True, "OK", "No competing lease holder; control authorized."

        if active.holder_id == caller.caller_id:
            return True, "OK", "Active lease holder verified."

        # External BYOA mode: when active lease is held by external_mcp wildcard, allow external_mcp callers
        if active.holder_id == "external_mcp" and caller.caller_type == "external_mcp":
            return True, "OK", "External BYOA control lease verified."

        return (
            False,
            "LEASE_CONFLICT",
            (
                f"Arm control lease is currently held by '{active.holder_id}' (epoch={active.epoch}); "
                f"caller '{caller.caller_id}' cannot dispatch mutating/motion tools."
            ),
        )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "current_epoch": self._epoch,
                "active_lease": self._active.model_dump() if self._active else None,
                "recent_leases": [lease.model_dump() for lease in self._history[-10:]],
            }

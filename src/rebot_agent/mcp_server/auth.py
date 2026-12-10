"""Authentication & ControlLease token management for Robot MCP Server.

Security invariant (Hard Invariant #6):
- External API tokens are NEVER stored in plaintext on disk; only SHA-256 hashes + metadata
  are persisted in `token_store_file`, and raw tokens are registered with SecretStore redaction.
- Internal Harness session tokens are ephemeral, in-memory only, and bound to a `lease_epoch`
  so switching Harnesses immediately invalidates the old Harness's MCP token.
"""

from __future__ import annotations

import contextvars
import hashlib
import secrets
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from rebot_agent.core.secrets import SecretStore
from rebot_agent.robot_runtime.lease import CallerContext, LeaseScope

CURRENT_CALLER: contextvars.ContextVar[CallerContext | None] = contextvars.ContextVar(
    "rebot_mcp_caller", default=None
)


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


class ExternalTokenRecord(BaseModel):
    token_id: str = Field(default_factory=lambda: f"tok_{uuid.uuid4().hex[:10]}")
    label: str
    scope: LeaseScope = LeaseScope.STANDARD
    token_hash: str
    token_prefix: str
    created_at: float = Field(default_factory=time.time)
    revoked: bool = False


class EphemeralSessionToken(BaseModel):
    token_id: str
    caller_id: str
    caller_type: str = "harness"
    session_id: str = "default"
    scope: LeaseScope = LeaseScope.FULL_MOTION
    lease_epoch: int | None = None
    trusted_internal: bool = False
    created_at: float = Field(default_factory=time.time)


class McpTokenManager:
    """Issues, persists (hashed), authenticates, and revokes MCP Bearer tokens."""

    def __init__(
        self,
        *,
        token_store_path: Path,
        secrets_store: SecretStore | None = None,
    ) -> None:
        self._store_path = token_store_path
        self._secrets = secrets_store
        self._lock = threading.RLock()
        self._external_by_hash: dict[str, ExternalTokenRecord] = {}
        self._external_by_id: dict[str, ExternalTokenRecord] = {}
        self._ephemeral_by_hash: dict[str, EphemeralSessionToken] = {}
        self._load_persisted()

    def _load_persisted(self) -> None:
        if not self._store_path.exists():
            return
        try:
            raw = yaml.safe_load(self._store_path.read_text(encoding="utf-8")) or {}
            items = raw.get("tokens") or []
            with self._lock:
                self._external_by_hash.clear()
                self._external_by_id.clear()
                for item in items:
                    rec = ExternalTokenRecord.model_validate(item)
                    if not rec.revoked:
                        self._external_by_hash[rec.token_hash] = rec
                        self._external_by_id[rec.token_id] = rec
        except Exception:
            pass

    def _persist(self) -> None:
        self._store_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = {
                "tokens": [
                    rec.model_dump(mode="json")
                    for rec in self._external_by_id.values()
                    if not rec.revoked
                ]
            }
        self._store_path.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def issue_ephemeral_token(
        self,
        *,
        caller_id: str,
        caller_type: str = "harness",
        session_id: str = "default",
        scope: LeaseScope = LeaseScope.FULL_MOTION,
        lease_epoch: int | None = None,
        trusted_internal: bool = False,
    ) -> tuple[str, EphemeralSessionToken]:
        """Issue an in-memory Bearer token bound to an internal Harness / Gateway / Channel session."""
        raw_token = f"rbt_ses_{secrets.token_urlsafe(24)}"
        token_hash = _hash_token(raw_token)
        rec = EphemeralSessionToken(
            token_id=f"ses_{uuid.uuid4().hex[:10]}",
            caller_id=caller_id,
            caller_type=caller_type,
            session_id=session_id,
            scope=scope,
            lease_epoch=lease_epoch,
            trusted_internal=trusted_internal,
        )
        with self._lock:
            self._ephemeral_by_hash[token_hash] = rec
        if self._secrets is not None:
            self._secrets.register_ephemeral_secret(raw_token)
        return raw_token, rec

    def revoke_ephemeral_by_caller(self, caller_id: str) -> int:
        with self._lock:
            stale = [h for h, rec in self._ephemeral_by_hash.items() if rec.caller_id == caller_id]
            for h in stale:
                self._ephemeral_by_hash.pop(h, None)
            return len(stale)

    def issue_external_token(
        self,
        *,
        label: str,
        scope: LeaseScope = LeaseScope.STANDARD,
    ) -> tuple[str, dict[str, Any]]:
        """Create a persistent external BYOA MCP Bearer token (plaintext returned ONCE)."""
        raw_token = f"rbt_ext_{secrets.token_urlsafe(28)}"
        token_hash = _hash_token(raw_token)
        rec = ExternalTokenRecord(
            label=label.strip() or "external-agent",
            scope=scope,
            token_hash=token_hash,
            token_prefix=f"{raw_token[:12]}****",
        )
        with self._lock:
            self._external_by_hash[token_hash] = rec
            self._external_by_id[rec.token_id] = rec
        self._persist()
        if self._secrets is not None:
            self._secrets.register_ephemeral_secret(raw_token)
        return raw_token, self._public_view(rec)

    def revoke_external_token(self, token_id: str) -> bool:
        with self._lock:
            rec = self._external_by_id.pop(token_id, None)
            if rec is None:
                return False
            self._external_by_hash.pop(rec.token_hash, None)
        self._persist()
        return True

    def list_external_tokens(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = [self._public_view(r) for r in self._external_by_id.values() if not r.revoked]
        rows.sort(key=lambda r: float(r["created_at"]), reverse=True)
        return rows

    def authenticate_bearer(self, auth_header: str | None) -> CallerContext | None:
        if not auth_header:
            return None
        parts = auth_header.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None
        token = parts[1].strip()
        if not token:
            return None
        token_hash = _hash_token(token)
        with self._lock:
            eph = self._ephemeral_by_hash.get(token_hash)
            if eph is not None:
                return CallerContext(
                    caller_id=eph.caller_id,
                    caller_type=eph.caller_type,
                    scope=eph.scope,
                    lease_epoch=eph.lease_epoch,
                    session_id=eph.session_id,
                    trusted_internal=eph.trusted_internal,
                )
            ext = self._external_by_hash.get(token_hash)
            if ext is not None and not ext.revoked:
                return CallerContext(
                    caller_id=f"ext:{ext.token_id}:{ext.label}",
                    caller_type="external_mcp",
                    scope=ext.scope,
                    lease_epoch=None,
                    session_id=f"ext_{ext.token_id}",
                    trusted_internal=False,
                )
        return None

    @staticmethod
    def _public_view(rec: ExternalTokenRecord) -> dict[str, Any]:
        return {
            "token_id": rec.token_id,
            "label": rec.label,
            "scope": rec.scope.value,
            "token_masked": rec.token_prefix,
            "created_at": rec.created_at,
        }

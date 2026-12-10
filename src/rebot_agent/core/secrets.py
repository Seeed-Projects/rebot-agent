"""Encrypted backend secret store and automatic redaction utilities.

API keys are never exposed in plaintext via REST APIs or written into logs.
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

_SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"\brbt_(?:ses|ext)_[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9_\-\.]{10,}"),
    re.compile(r"(?i)(api[_-]?key\s*[:=]\s*['\"]?)[A-Za-z0-9_\-]{8,}(['\"]?)"),
]


def mask_secret(value: str | None) -> str:
    """Return a display-safe masked representation of a secret."""
    if not value:
        return ""
    text = value.strip()
    if len(text) <= 6:
        return "****"
    return f"{text[:3]}****{text[-4:]}"


class SecretStore:
    """Fernet-encrypted secret storage backed by local key file or env key."""

    def __init__(self, data_dir: str | Path = "data") -> None:
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._key_path = self._data_dir / ".secret.key"
        self._store_path = self._data_dir / ".secrets.enc"
        self._lock = threading.RLock()
        self._fernet = self._init_fernet()
        self._cache: dict[str, str] = {}
        self._ephemeral_secrets: set[str] = set()
        self._load()

    def _init_fernet(self) -> Fernet:
        env_key = os.getenv("REBOT_SECRET_KEY", "").strip()
        if env_key:
            return Fernet(env_key.encode("utf-8"))
        if self._key_path.exists():
            key = self._key_path.read_bytes().strip()
        else:
            key = Fernet.generate_key()
            self._key_path.write_bytes(key)
            try:
                os.chmod(self._key_path, 0o600)
            except OSError:
                pass
        return Fernet(key)

    def _load(self) -> None:
        with self._lock:
            if not self._store_path.exists():
                self._cache = {}
                return
            try:
                raw = self._fernet.decrypt(self._store_path.read_bytes())
                data = json.loads(raw.decode("utf-8"))
                if isinstance(data, dict):
                    self._cache = {str(k): str(v) for k, v in data.items() if v}
            except (InvalidToken, json.JSONDecodeError, OSError):
                self._cache = {}

    def _persist(self) -> None:
        payload = json.dumps(self._cache, ensure_ascii=False).encode("utf-8")
        token = self._fernet.encrypt(payload)
        self._store_path.write_bytes(token)
        try:
            os.chmod(self._store_path, 0o600)
        except OSError:
            pass

    def set_secret(self, ref: str, value: str) -> str:
        """Store or update an encrypted secret and return its masked preview."""
        if not ref:
            raise ValueError("Secret ref must not be empty")
        with self._lock:
            clean = value.strip()
            if not clean:
                self._cache.pop(ref, None)
            else:
                self._cache[ref] = clean
            self._persist()
            return mask_secret(clean)

    def delete_secret(self, ref: str) -> None:
        with self._lock:
            if ref in self._cache:
                self._cache.pop(ref, None)
                self._persist()

    def get_secret(self, ref: str) -> str | None:
        """Retrieve plaintext secret for backend-only usage (store overrides env)."""
        if not ref:
            return None
        with self._lock:
            if ref in self._cache:
                return self._cache[ref]
        env_val = os.getenv(ref, "").strip()
        return env_val or None

    def get_masked(self, ref: str) -> str:
        return mask_secret(self.get_secret(ref))

    def has_secret(self, ref: str) -> bool:
        return bool(self.get_secret(ref))

    def list_refs(self) -> dict[str, str]:
        with self._lock:
            return {k: mask_secret(v) for k, v in self._cache.items()}

    def register_ephemeral_secret(self, value: str) -> None:
        """Register an in-memory secret (e.g., ephemeral MCP token) for log redaction without persisting."""
        clean = value.strip()
        if len(clean) >= 6:
            with self._lock:
                self._ephemeral_secrets.add(clean)

    def redact_text(self, text: str) -> str:
        """Mask any known secret values and common API key patterns in text."""
        if not text:
            return text
        result = text
        with self._lock:
            secrets_snapshot = [*self._cache.values(), *self._ephemeral_secrets]
        for secret in secrets_snapshot:
            if len(secret) >= 6 and secret in result:
                result = result.replace(secret, mask_secret(secret))
        for pattern in _SECRET_PATTERNS:
            if pattern.groups >= 1:
                result = pattern.sub(r"\1****", result)
            else:
                result = pattern.sub("sk-****", result)
        return result

"""Structured logging with automatic secret redaction and queryable ring buffer."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any

from pydantic import BaseModel, Field

from rebot_agent.core.secrets import SecretStore


class LogEntry(BaseModel):
    timestamp: float = Field(default_factory=time.time)
    level: str = "INFO"
    category: str = "system"  # system | task | model | safety | skill | voice
    logger_name: str = "rebot_agent"
    message: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class RedactingLogBuffer:
    """Thread-safe ring buffer storing redacted structured logs for Web UI & diagnostics."""

    def __init__(self, secret_store: SecretStore | None = None, maxlen: int = 2000) -> None:
        self._secret_store = secret_store
        self._entries: deque[LogEntry] = deque(maxlen=maxlen)
        self._lock = threading.RLock()

    def _redact_obj(self, value: Any) -> Any:
        if self._secret_store is None:
            return value
        if isinstance(value, str):
            return self._secret_store.redact_text(value)
        if isinstance(value, dict):
            redacted: dict[str, Any] = {}
            for k, v in value.items():
                if any(token in str(k).lower() for token in ("api_key", "secret", "password", "token")):
                    redacted[k] = "****" if v else ""
                else:
                    redacted[k] = self._redact_obj(v)
            return redacted
        if isinstance(value, list):
            return [self._redact_obj(item) for item in value]
        return value

    def record(
        self,
        *,
        level: str,
        category: str,
        message: str,
        logger_name: str = "rebot_agent",
        details: dict[str, Any] | None = None,
    ) -> LogEntry:
        clean_msg = self._secret_store.redact_text(message) if self._secret_store else message
        clean_details = self._redact_obj(details or {})
        entry = LogEntry(
            level=level.upper(),
            category=category,
            logger_name=logger_name,
            message=clean_msg,
            details=clean_details,
        )
        with self._lock:
            self._entries.append(entry)
        return entry

    def query(
        self,
        *,
        category: str | None = None,
        level: str | None = None,
        search: str | None = None,
        limit: int = 100,
    ) -> list[LogEntry]:
        with self._lock:
            items = list(self._entries)
        result: list[LogEntry] = []
        for entry in reversed(items):
            if category and entry.category != category:
                continue
            if level and entry.level != level.upper():
                continue
            if search and search.lower() not in entry.message.lower():
                continue
            result.append(entry)
            if len(result) >= limit:
                break
        return result


class _SecretRedactingFilter(logging.Filter):
    def __init__(self, secret_store: SecretStore) -> None:
        super().__init__()
        self._secret_store = secret_store

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            redacted = self._secret_store.redact_text(rendered)
            record.msg = redacted
            record.args = ()
        except Exception:
            pass
        return True


class _BufferHandler(logging.Handler):
    def __init__(self, buffer: RedactingLogBuffer) -> None:
        super().__init__()
        self._buffer = buffer

    def emit(self, record: logging.LogRecord) -> None:
        category = getattr(record, "category", "system")
        details = getattr(record, "details", {})
        self._buffer.record(
            level=record.levelname,
            category=category,
            logger_name=record.name,
            message=record.getMessage(),
            details=details if isinstance(details, dict) else {},
        )


def configure_logging(
    secret_store: SecretStore,
    level: str = "INFO",
    buffer_size: int = 2000,
) -> RedactingLogBuffer:
    """Configure root rebot_agent logger with secret redaction and in-memory buffer."""
    log_buffer = RedactingLogBuffer(secret_store=secret_store, maxlen=buffer_size)
    root_logger = logging.getLogger("rebot_agent")
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    root_logger.handlers.clear()
    root_logger.propagate = False

    redactor = _SecretRedactingFilter(secret_store)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s")
    )
    stream_handler.addFilter(redactor)
    root_logger.addHandler(stream_handler)

    buf_handler = _BufferHandler(log_buffer)
    buf_handler.addFilter(redactor)
    root_logger.addHandler(buf_handler)
    return log_buffer

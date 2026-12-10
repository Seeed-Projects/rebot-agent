"""MEMORY.md Persistent Memory Store with hot-reload, dedup, CJK+EN recall & secret redaction."""

from __future__ import annotations

import datetime as _dt
import hashlib
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from rebot_agent.core.config import MemoryConfig
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.secrets import SecretStore

MEMORY_CATEGORIES: dict[str, str] = {
    "preferences": "User Preferences",
    "workspace": "Workspace & Objects",
    "lessons": "Lessons & Workflow",
    "notes": "General Notes",
}

_CATEGORY_ALIASES: dict[str, str] = {
    "preference": "preferences",
    "preferences": "preferences",
    "user_preferences": "preferences",
    "user": "preferences",
    "偏好": "preferences",
    "习惯": "preferences",
    "workspace": "workspace",
    "objects": "workspace",
    "desk": "workspace",
    "workspace_objects": "workspace",
    "桌面": "workspace",
    "物品": "workspace",
    "环境": "workspace",
    "lesson": "lessons",
    "lessons": "lessons",
    "workflow": "lessons",
    "feedback": "lessons",
    "经验": "lessons",
    "教训": "lessons",
    "流程": "lessons",
    "note": "notes",
    "notes": "notes",
    "general": "notes",
    "备注": "notes",
    "通用": "notes",
}

_HEADING_TO_CATEGORY: dict[str, str] = {
    heading.lower(): key for key, heading in MEMORY_CATEGORIES.items()
}
_HEADING_TO_CATEGORY.update(
    {
        "preferences": "preferences",
        "用户偏好": "preferences",
        "workspace": "workspace",
        "桌面与物品": "workspace",
        "lessons": "lessons",
        "经验与教训": "lessons",
        "notes": "notes",
        "通用备注": "notes",
    }
)

_MANAGED_ENTRY_RE = re.compile(
    r"^\s*-\s+\[(?P<id>mem-[a-zA-Z0-9_-]+)\]\s*"
    r"(?P<pin>\[pin\]\s*)?"
    r"(?:\((?P<date>\d{4}-\d{2}-\d{2})(?:\s*\|\s*source:\s*(?P<source>[^)]+))?\)\s*)?"
    r"(?P<content>.+?)\s*$"
)
_BULLET_RE = re.compile(r"^\s*[-*]\s+(?P<content>.+?)\s*$")
_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\brbt_(?:ext|ses)_[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{12,}\b", re.IGNORECASE),
    re.compile(
        r"(?i)\b(?:api[_-]?key|access[_-]?token|secret[_-]?key|password)\s*[:=]\s*['\"]?([^\s'\"]{6,})['\"]?"
    ),
)

_DEFAULT_HEADER = (
    "# ReBot Agent Persistent Memory\n\n"
    "<!-- Managed by ReBot MemoryStore. Human edits are preserved and hot-reloaded automatically. -->\n"
    "<!-- Note: Memory stores preferences, habits & lessons only — never live sensor coordinates or secrets. -->\n"
)


def normalize_category(category: str | None) -> str:
    raw = (category or "").strip().lower()
    if not raw:
        return "preferences"
    return _CATEGORY_ALIASES.get(raw, "notes")


def _tokenize_cjk_en(text: str) -> set[str]:
    """Hybrid tokenizer supporting English/ASCII words AND Chinese character unigrams/bigrams."""
    low = text.lower()
    tokens: set[str] = set()
    # ASCII/Latin words & numbers (length >= 2)
    for w in re.findall(r"[a-z0-9_]{2,}", low):
        tokens.add(w)
    # CJK runs -> character bigrams (primary) + unigrams (fallback for single-char words like "笔"/"杯")
    for run in re.findall(r"[\u4e00-\u9fff]+", low):
        if len(run) == 1:
            tokens.add(run)
        else:
            for ch in run:
                tokens.add(ch)
            for idx in range(len(run) - 1):
                tokens.add(run[idx : idx + 2])
    return tokens


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


class MemoryEntry(BaseModel):
    """Single parsed memory bullet stored inside `MEMORY.md`."""

    memory_id: str
    category: str = "preferences"  # preferences | workspace | lessons | notes
    content: str
    updated_date: str = Field(default_factory=lambda: _dt.date.today().isoformat())
    source: str = "agent"  # agent | user | cli | web | manual
    pinned: bool = False
    is_manual: bool = False


class MemorySnapshot(BaseModel):
    """Full structured snapshot of `MEMORY.md`."""

    enabled: bool = True
    path: str
    exists: bool = True
    raw_markdown: str = ""
    entries: list[MemoryEntry] = Field(default_factory=list)
    total_entries: int = 0
    total_lines: int = 0
    total_chars: int = 0
    categories: dict[str, str] = Field(default_factory=lambda: dict(MEMORY_CATEGORIES))
    mtime: float = 0.0


class MemoryStore:
    """Single-file Markdown persistent memory (`<data_dir>/memory/MEMORY.md`).

    Design highlights:
    - Human-first Markdown format: users can open and edit `MEMORY.md` directly at any time.
    - Hot-reload on mtime change: external edits take effect immediately without restart.
    - Preserves custom headings & hand-written lines outside managed bullets.
    - Smart duplicate/near-duplicate upsert prevents memory bloat.
    - Token-budgeted CJK+English relevance recall for ContextBuilder prompt injection.
    - Secret redaction + atomic `os.replace` writes (Hard Invariant #6).
    """

    def __init__(
        self,
        config: MemoryConfig | None = None,
        *,
        data_dir: str | Path,
        secrets: SecretStore | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        self._config = (config or MemoryConfig()).model_copy(deep=True)
        self._data_dir = Path(data_dir)
        self._secrets = secrets
        self._event_bus = event_bus
        self._lock = threading.RLock()

        raw_path = Path(self._config.file_path)
        self._path = raw_path if raw_path.is_absolute() else (self._data_dir / raw_path)

        # Cached parsed state invalidated whenever file stat changes
        self._cached_sig: tuple[int, int] | None = None
        self._cached_raw: str = ""
        self._cached_entries: list[MemoryEntry] = []
        self._cached_extra_sections: list[tuple[str, list[str]]] = []

        if self._config.enabled:
            self._ensure_file_exists()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def config(self) -> MemoryConfig:
        return self._config

    def _ensure_file_exists(self) -> None:
        with self._lock:
            if not self._path.exists():
                self._path.parent.mkdir(parents=True, exist_ok=True)
                initial = self._render_markdown([], [])
                self._atomic_write(initial)

    def _scrub_secrets(self, text: str) -> tuple[str, bool]:
        """Redact any secret tokens; returns (scrubbed_text, had_secret)."""
        original = text
        cleaned = text
        for pat in _SECRET_PATTERNS:
            cleaned = pat.sub("[REDACTED]", cleaned)
        if self._secrets is not None:
            cleaned = self._secrets.redact_text(cleaned)
        return cleaned, (cleaned != original)

    def _atomic_write(self, content: str) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_name(f".{self._path.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, self._path)
        st = self._path.stat()
        self._cached_sig = (st.st_mtime_ns, st.st_size)

    def _reload_if_needed(self) -> None:
        with self._lock:
            if not self._path.exists():
                if self._config.enabled:
                    self._ensure_file_exists()
                else:
                    self._cached_raw = ""
                    self._cached_entries = []
                    self._cached_extra_sections = []
                    self._cached_sig = None
                    return
            st = self._path.stat()
            sig = (st.st_mtime_ns, st.st_size)
            if self._cached_sig == sig:
                return
            raw = self._path.read_text(encoding="utf-8")
            entries, extra_sections = self._parse_markdown(raw)
            self._cached_raw = raw
            self._cached_entries = entries
            self._cached_extra_sections = extra_sections
            self._cached_sig = sig

    @staticmethod
    def _parse_markdown(raw: str) -> tuple[list[MemoryEntry], list[tuple[str, list[str]]]]:
        """Parse `MEMORY.md` into structured entries while preserving custom sections."""
        entries: list[MemoryEntry] = []
        extra_sections: list[tuple[str, list[str]]] = []
        current_category: str | None = "notes"
        current_extra_heading: str | None = None
        current_extra_lines: list[str] = []

        def _flush_extra() -> None:
            nonlocal current_extra_heading, current_extra_lines
            if current_extra_heading is not None:
                extra_sections.append((current_extra_heading, list(current_extra_lines)))
                current_extra_heading = None
                current_extra_lines = []

        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.startswith("# ") or stripped.startswith("<!--"):
                continue

            if stripped.startswith("## "):
                _flush_extra()
                heading_text = stripped[3:].strip()
                mapped = _HEADING_TO_CATEGORY.get(heading_text.lower())
                if mapped is not None:
                    current_category = mapped
                else:
                    current_category = None
                    current_extra_heading = heading_text
                    current_extra_lines = []
                continue

            if current_extra_heading is not None:
                current_extra_lines.append(line)
                # Also index bullet items inside custom sections as manual memories for recall!
                m_custom = _BULLET_RE.match(line)
                if m_custom:
                    txt = m_custom.group("content").strip()
                    if txt:
                        digest = hashlib.sha256(f"{current_extra_heading}:{txt}".encode()).hexdigest()[:8]
                        entries.append(
                            MemoryEntry(
                                memory_id=f"manual-{digest}",
                                category="notes",
                                content=f"[{current_extra_heading}] {txt}",
                                source="manual",
                                is_manual=True,
                            )
                        )
                continue

            if not stripped:
                continue

            cat = current_category or "notes"
            m_managed = _MANAGED_ENTRY_RE.match(line)
            if m_managed:
                entries.append(
                    MemoryEntry(
                        memory_id=m_managed.group("id"),
                        category=cat,
                        content=m_managed.group("content").strip(),
                        updated_date=m_managed.group("date") or _dt.date.today().isoformat(),
                        source=(m_managed.group("source") or "agent").strip(),
                        pinned=bool(m_managed.group("pin")),
                        is_manual=False,
                    )
                )
                continue

            m_bullet = _BULLET_RE.match(line)
            if m_bullet:
                txt = m_bullet.group("content").strip()
                if txt:
                    digest = hashlib.sha256(f"{cat}:{txt}".encode()).hexdigest()[:8]
                    entries.append(
                        MemoryEntry(
                            memory_id=f"manual-{digest}",
                            category=cat,
                            content=txt,
                            source="manual",
                            is_manual=True,
                        )
                    )

        _flush_extra()
        return entries, extra_sections

    @staticmethod
    def _format_entry_line(entry: MemoryEntry) -> str:
        if entry.is_manual:
            return f"- {entry.content}"
        pin_bit = " [pin]" if entry.pinned else ""
        return f"- [{entry.memory_id}]{pin_bit} ({entry.updated_date} | source: {entry.source}) {entry.content}"

    @classmethod
    def _render_markdown(
        cls,
        entries: list[MemoryEntry],
        extra_sections: list[tuple[str, list[str]]],
    ) -> str:
        by_cat: dict[str, list[MemoryEntry]] = {k: [] for k in MEMORY_CATEGORIES}
        for entry in entries:
            # Skip entries mirrored from custom extra sections to avoid duplication on rewrite
            if entry.is_manual and entry.content.startswith("[") and "] " in entry.content:
                prefix = entry.content[1 : entry.content.index("] ")]
                if any(h == prefix for h, _ in extra_sections):
                    continue
            target_cat = entry.category if entry.category in by_cat else "notes"
            by_cat[target_cat].append(entry)

        parts: list[str] = [_DEFAULT_HEADER.rstrip()]
        for cat_key, heading in MEMORY_CATEGORIES.items():
            parts.append("")
            parts.append(f"## {heading}")
            cat_entries = by_cat[cat_key]
            # Sort pinned first while preserving insertion order within each group
            ordered = [e for e in cat_entries if e.pinned] + [e for e in cat_entries if not e.pinned]
            for e in ordered:
                parts.append(cls._format_entry_line(e))

        for heading, lines in extra_sections:
            parts.append("")
            parts.append(f"## {heading}")
            # Strip leading/trailing empty lines cleanly
            trimmed = list(lines)
            while trimmed and not trimmed[0].strip():
                trimmed.pop(0)
            while trimmed and not trimmed[-1].strip():
                trimmed.pop()
            parts.extend(trimmed)

        return "\n".join(parts).rstrip() + "\n"

    def _emit_changed(self, action: str, detail: dict[str, Any] | None = None) -> None:
        if self._event_bus is not None:
            self._event_bus.publish_threadsafe(
                "memory.updated",
                {
                    "action": action,
                    "path": str(self._path),
                    "total_entries": len(self._cached_entries),
                    **(detail or {}),
                },
                source="memory_store",
            )

    def snapshot(self) -> MemorySnapshot:
        """Return the latest live snapshot of `MEMORY.md` (hot-reloading human edits)."""
        with self._lock:
            self._reload_if_needed()
            exists = self._path.exists()
            mtime = self._path.stat().st_mtime if exists else 0.0
            lines = self._cached_raw.splitlines() if self._cached_raw else []
            return MemorySnapshot(
                enabled=self._config.enabled,
                path=str(self._path),
                exists=exists,
                raw_markdown=self._cached_raw,
                entries=[e.model_copy(deep=True) for e in self._cached_entries],
                total_entries=len(self._cached_entries),
                total_lines=len(lines),
                total_chars=len(self._cached_raw),
                mtime=mtime,
            )

    def save_entry(
        self,
        content: str,
        *,
        category: str = "preferences",
        source: str = "agent",
        pinned: bool = False,
        memory_id: str | None = None,
    ) -> dict[str, Any]:
        """Add or deduplicate/update a persistent memory entry inside `MEMORY.md`."""
        clean_raw = " ".join(str(content or "").strip().splitlines()).strip()
        if not clean_raw:
            raise ValueError("Memory content cannot be empty.")
        if len(clean_raw) > 500:
            clean_raw = clean_raw[:497].rstrip() + "..."

        scrubbed, had_secret = self._scrub_secrets(clean_raw)
        remainder = re.sub(r"(\[REDACTED\]|[A-Za-z0-9_-]{0,4}\*{4}[A-Za-z0-9_-]{0,4})", "", scrubbed)
        if had_secret and remainder.strip(" :;,.-_=") == "":
            raise ValueError("Refusing to store secrets or API credentials in MEMORY.md.")

        cat = normalize_category(category)
        today = _dt.date.today().isoformat()

        with self._lock:
            self._reload_if_needed()
            entries = [e.model_copy(deep=True) for e in self._cached_entries]
            extra = [(h, list(ls)) for h, ls in self._cached_extra_sections]

            # 1. Explicit update by memory_id
            if memory_id:
                for idx, existing in enumerate(entries):
                    if existing.memory_id == memory_id and not existing.is_manual:
                        updated = existing.model_copy(
                            update={
                                "category": cat,
                                "content": scrubbed,
                                "updated_date": today,
                                "source": source,
                                "pinned": pinned or existing.pinned,
                            }
                        )
                        entries[idx] = updated
                        self._persist_locked(entries, extra, action="updated", detail={"memory_id": updated.memory_id})
                        return {
                            "action": "updated",
                            "deduplicated": False,
                            "redacted_secret": had_secret,
                            "entry": updated.model_dump(),
                            "path": str(self._path),
                        }

            # 2. Smart duplicate / near-duplicate upsert within same category
            new_tokens = _tokenize_cjk_en(scrubbed)
            norm_new = re.sub(r"\s+", " ", scrubbed).strip().lower()
            for idx, existing in enumerate(entries):
                if existing.is_manual:
                    continue
                norm_old = re.sub(r"\s+", " ", existing.content).strip().lower()
                old_tokens = _tokenize_cjk_en(existing.content)
                exact_match = norm_old == norm_new
                near_dup = (
                    existing.category == cat
                    and len(new_tokens) >= 3
                    and len(old_tokens) >= 3
                    and _jaccard_similarity(new_tokens, old_tokens) >= 0.78
                )
                if exact_match or near_dup:
                    updated = existing.model_copy(
                        update={
                            "category": cat,
                            "content": scrubbed,
                            "updated_date": today,
                            "source": source,
                            "pinned": pinned or existing.pinned,
                        }
                    )
                    entries[idx] = updated
                    self._persist_locked(entries, extra, action="updated", detail={"memory_id": updated.memory_id})
                    return {
                        "action": "updated",
                        "deduplicated": True,
                        "redacted_secret": had_secret,
                        "entry": updated.model_dump(),
                        "path": str(self._path),
                    }

            # 3. Append new managed entry (enforce max_entries cap cleanly)
            new_entry = MemoryEntry(
                memory_id=f"mem-{uuid.uuid4().hex[:8]}",
                category=cat,
                content=scrubbed,
                updated_date=today,
                source=source,
                pinned=pinned,
                is_manual=False,
            )
            entries.append(new_entry)
            managed_count = sum(1 for e in entries if not e.is_manual)
            if managed_count > self._config.max_entries:
                # Prune oldest non-pinned managed entry (prefer notes first)
                prune_idx: int | None = None
                for prio_cat in ("notes", "lessons", "workspace", "preferences"):
                    for i, e in enumerate(entries):
                        if not e.is_manual and not e.pinned and e.category == prio_cat and e.memory_id != new_entry.memory_id:
                            prune_idx = i
                            break
                    if prune_idx is not None:
                        break
                if prune_idx is not None:
                    entries.pop(prune_idx)

            self._persist_locked(entries, extra, action="created", detail={"memory_id": new_entry.memory_id})
            return {
                "action": "created",
                "deduplicated": False,
                "redacted_secret": had_secret,
                "entry": new_entry.model_dump(),
                "path": str(self._path),
            }

    def delete_entry(self, *, memory_id: str = "", query: str = "") -> dict[str, Any]:
        """Delete memory entries by exact `memory_id` or keyword match."""
        target_id = memory_id.strip()
        target_query = query.strip()
        if not target_id and not target_query:
            raise ValueError("Either memory_id or query must be provided to delete memory.")

        with self._lock:
            self._reload_if_needed()
            entries = [e.model_copy(deep=True) for e in self._cached_entries]
            extra = [(h, list(ls)) for h, ls in self._cached_extra_sections]
            removed: list[MemoryEntry] = []
            kept: list[MemoryEntry] = []

            q_low = target_query.lower()
            q_tokens = _tokenize_cjk_en(target_query) if target_query else set()

            for e in entries:
                matched = False
                if target_id and e.memory_id == target_id:
                    matched = True
                elif target_query and not target_id:
                    if q_low in e.content.lower():
                        matched = True
                    elif q_tokens:
                        e_tokens = _tokenize_cjk_en(e.content)
                        overlap = len(q_tokens & e_tokens) / max(1, len(q_tokens))
                        if overlap >= 0.7:
                            matched = True
                if matched:
                    removed.append(e)
                else:
                    kept.append(e)

            if not removed:
                return {"deleted": False, "removed_count": 0, "removed": []}

            # Also strip matching manual lines from custom extra sections if deleted by id/query
            removed_contents = {r.content for r in removed if r.is_manual}
            if removed_contents:
                cleaned_extra: list[tuple[str, list[str]]] = []
                for h, ls in extra:
                    new_ls = [
                        ln
                        for ln in ls
                        if not (
                            _BULLET_RE.match(ln)
                            and f"[{h}] {_BULLET_RE.match(ln).group('content').strip()}" in removed_contents  # type: ignore[union-attr]
                        )
                    ]
                    cleaned_extra.append((h, new_ls))
                extra = cleaned_extra

            self._persist_locked(
                kept,
                extra,
                action="deleted",
                detail={"removed_ids": [r.memory_id for r in removed]},
            )
            return {
                "deleted": True,
                "removed_count": len(removed),
                "removed": [r.model_dump() for r in removed],
            }

    def save_raw_markdown(self, raw_markdown: str) -> MemorySnapshot:
        """Directly save human-edited `MEMORY.md` content (with secret redaction & atomic write)."""
        scrubbed, _had_secret = self._scrub_secrets(raw_markdown)
        normalized = scrubbed.rstrip() + "\n" if scrubbed.strip() else self._render_markdown([], [])
        with self._lock:
            self._atomic_write(normalized)
            entries, extra = self._parse_markdown(normalized)
            self._cached_raw = normalized
            self._cached_entries = entries
            self._cached_extra_sections = extra
            self._emit_changed("raw_saved")
            return self.snapshot()

    def clear_all(self) -> MemorySnapshot:
        """Reset `MEMORY.md` back to a clean empty template."""
        with self._lock:
            self._persist_locked([], [], action="cleared")
            return self.snapshot()

    def _persist_locked(
        self,
        entries: list[MemoryEntry],
        extra: list[tuple[str, list[str]]],
        *,
        action: str,
        detail: dict[str, Any] | None = None,
    ) -> None:
        rendered = self._render_markdown(entries, extra)
        self._atomic_write(rendered)
        self._cached_raw = rendered
        self._cached_entries = entries
        self._cached_extra_sections = extra
        self._emit_changed(action, detail)

    def search(
        self,
        query: str = "",
        *,
        category: str = "",
        limit: int = 30,
    ) -> list[MemoryEntry]:
        """Search memories by category and hybrid CJK+English relevance score."""
        with self._lock:
            self._reload_if_needed()
            entries = list(self._cached_entries)

        cat_filter = normalize_category(category) if category.strip() else ""
        if cat_filter:
            entries = [e for e in entries if e.category == cat_filter]

        q = query.strip()
        if not q:
            ordered = [e for e in entries if e.pinned] + [e for e in entries if not e.pinned]
            return [e.model_copy(deep=True) for e in ordered[:limit]]

        q_low = q.lower()
        q_tokens = _tokenize_cjk_en(q)
        scored: list[tuple[float, MemoryEntry]] = []
        for idx, e in enumerate(entries):
            score = 0.0
            if q_low in e.content.lower():
                score += 4.0
            e_tokens = _tokenize_cjk_en(e.content)
            if q_tokens and e_tokens:
                overlap = len(q_tokens & e_tokens)
                if overlap > 0:
                    score += 3.0 * (overlap / len(q_tokens)) + _jaccard_similarity(q_tokens, e_tokens)
            if score > 0:
                if e.pinned:
                    score += 1.5
                score += 0.001 * idx  # subtle recency tie-breaker
                scored.append((score, e))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [e.model_copy(deep=True) for _, e in scored[:limit]]

    def build_prompt_slice(self, query: str = "") -> dict[str, Any]:
        """Build a token-budgeted `MEMORY.md` snippet for ContextBuilder prompt injection.

        - Returns empty markdown when no memories exist (zero token overhead).
        - Injects full curated memories when within `max_prompt_chars` & `max_prompt_lines`.
        - When exceeding budget, selects Pinned + Query-Relevant + Preferences memories up to budget.
        """
        with self._lock:
            self._reload_if_needed()
            if not self._config.enabled or not self._config.auto_inject_into_context:
                return {
                    "enabled": False,
                    "path": str(self._path),
                    "total_entries": len(self._cached_entries),
                    "included_entries": 0,
                    "truncated": False,
                    "markdown": "",
                    "entries": [],
                }
            entries = [e.model_copy(deep=True) for e in self._cached_entries]

        if not entries:
            return {
                "enabled": True,
                "path": str(self._path),
                "total_entries": 0,
                "included_entries": 0,
                "truncated": False,
                "markdown": "",
                "entries": [],
            }

        cat_weight = {"preferences": 1.4, "workspace": 1.2, "lessons": 1.0, "notes": 0.6}
        q = query.strip()
        q_low = q.lower()
        q_tokens = _tokenize_cjk_en(q) if q else set()

        def _score(idx: int, e: MemoryEntry) -> float:
            s = cat_weight.get(e.category, 0.5)
            if e.pinned:
                s += 10.0
            if q:
                if q_low in e.content.lower():
                    s += 5.0
                if q_tokens:
                    e_tokens = _tokenize_cjk_en(e.content)
                    if e_tokens:
                        s += 4.0 * (len(q_tokens & e_tokens) / len(q_tokens))
            s += 0.002 * idx
            return s

        # Check whether everything fits comfortably within budget
        max_chars = self._config.max_prompt_chars
        max_lines = self._config.max_prompt_lines

        ranked_indices = sorted(range(len(entries)), key=lambda i: _score(i, entries[i]), reverse=True)
        selected: list[MemoryEntry] = []
        used_chars = 0
        used_lines = 0
        truncated = False

        for idx in ranked_indices:
            e = entries[idx]
            line = f"- [{e.memory_id}] ({e.category}) {e.content}"
            if selected and (used_chars + len(line) + 1 > max_chars or used_lines + 1 > max_lines):
                truncated = True
                break
            selected.append(e)
            used_chars += len(line) + 1
            used_lines += 1

        # Group selected entries cleanly by category heading for maximum LLM readability
        by_cat: dict[str, list[MemoryEntry]] = {k: [] for k in MEMORY_CATEGORIES}
        for e in selected:
            by_cat.setdefault(e.category, []).append(e)

        md_lines: list[str] = []
        for cat_key, heading in MEMORY_CATEGORIES.items():
            grp = by_cat.get(cat_key) or []
            if not grp:
                continue
            md_lines.append(f"### {heading}")
            for e in grp:
                pin_mark = " [pin]" if e.pinned else ""
                md_lines.append(f"- [{e.memory_id}]{pin_mark} {e.content}")

        if truncated:
            md_lines.append(
                f"\n*(已按当前上下文预算加载 {len(selected)}/{len(entries)} 条高相关记忆；"
                "如需更多请调用 `memory_manage(action='read', query=...)`)*"
            )

        return {
            "enabled": True,
            "path": str(self._path),
            "total_entries": len(entries),
            "included_entries": len(selected),
            "truncated": truncated,
            "markdown": "\n".join(md_lines),
            "entries": [e.model_dump() for e in selected],
            "updated_at": round(time.time(), 3),
        }

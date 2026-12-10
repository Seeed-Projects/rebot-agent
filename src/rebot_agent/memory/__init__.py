"""Persistent Markdown-backed Agent Memory (`MEMORY.md`).

Inspired by Claude Code / OpenClaw / Letta memory architectures:
- Single human-readable, hand-editable `MEMORY.md` file under `<data_dir>/memory/MEMORY.md`.
- Hot-reloads external human edits automatically via mtime check.
- Token-budgeted CJK + English relevance recall for ContextBuilder injection.
- Cross-Harness sharing via Robot MCP tools (`read_memory`, `save_memory`, `delete_memory`)
  and MCP resource `robot://memory`.
- Enforces secret redaction (Hard Invariant #6) and atomic writes.
"""

from rebot_agent.memory.store import (
    MEMORY_CATEGORIES,
    MemoryEntry,
    MemorySnapshot,
    MemoryStore,
)

__all__ = [
    "MEMORY_CATEGORIES",
    "MemoryEntry",
    "MemorySnapshot",
    "MemoryStore",
]

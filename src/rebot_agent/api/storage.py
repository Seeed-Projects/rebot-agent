"""SQLite WAL repository persisting task history, safety incidents, and audit events."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import aiosqlite


class SqliteRepository:
    """Lightweight single-file SQLite (WAL mode) persistence suitable for PC & RK3588."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: aiosqlite.Connection | None = None

    async def init(self) -> None:
        self._conn = await aiosqlite.connect(self._db_path)
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA synchronous=NORMAL;")
        await self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS task_history (
                task_id TEXT PRIMARY KEY,
                goal TEXT NOT NULL,
                source TEXT NOT NULL,
                state TEXT NOT NULL,
                progress REAL NOT NULL,
                failure_reason TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        await self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS safety_incidents (
                incident_id TEXT PRIMARY KEY,
                timestamp REAL NOT NULL,
                severity TEXT NOT NULL,
                source TEXT NOT NULL,
                previous_state TEXT NOT NULL,
                new_state TEXT NOT NULL,
                reason TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def upsert_task(self, task_dict: dict[str, Any]) -> None:
        if self._conn is None:
            return
        await self._conn.execute(
            """
            INSERT INTO task_history (
                task_id, goal, source, state, progress, failure_reason, created_at, updated_at, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_id) DO UPDATE SET
                state=excluded.state,
                progress=excluded.progress,
                failure_reason=excluded.failure_reason,
                updated_at=excluded.updated_at,
                payload_json=excluded.payload_json
            """,
            (
                task_dict["task_id"],
                task_dict.get("goal", ""),
                task_dict.get("source", ""),
                task_dict.get("state", ""),
                float(task_dict.get("progress", 0.0)),
                task_dict.get("failure_reason", ""),
                float(task_dict.get("created_at", time.time())),
                float(task_dict.get("updated_at", time.time())),
                json.dumps(task_dict, ensure_ascii=False),
            ),
        )
        await self._conn.commit()

    async def list_tasks(self, limit: int = 50) -> list[dict[str, Any]]:
        if self._conn is None:
            return []
        async with self._conn.execute(
            "SELECT payload_json FROM task_history ORDER BY created_at DESC LIMIT ?", (limit,)
        ) as cursor:
            rows = await cursor.fetchall()
        return [json.loads(r[0]) for r in rows]

    async def save_safety_incident(self, incident: dict[str, Any]) -> None:
        if self._conn is None:
            return
        await self._conn.execute(
            """
            INSERT OR REPLACE INTO safety_incidents (
                incident_id, timestamp, severity, source, previous_state, new_state, reason, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                incident.get("incident_id", str(time.time_ns())),
                float(incident.get("timestamp", time.time())),
                incident.get("severity", "info"),
                incident.get("source", "safety_supervisor"),
                incident.get("previous_state", ""),
                incident.get("new_state", ""),
                incident.get("reason", ""),
                json.dumps(incident, ensure_ascii=False),
            ),
        )
        await self._conn.commit()

    async def list_safety_incidents(self, limit: int = 100) -> list[dict[str, Any]]:
        if self._conn is None:
            return []
        async with self._conn.execute(
            "SELECT payload_json FROM safety_incidents ORDER BY timestamp DESC LIMIT ?", (limit,)
        ) as cursor:
            rows = await cursor.fetchall()
        return [json.loads(r[0]) for r in rows]

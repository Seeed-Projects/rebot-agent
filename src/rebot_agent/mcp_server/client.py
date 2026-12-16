"""RobotMcpClient: cross-process MCP Streamable HTTP + Runtime Control Plane client.

Enables decoupled `AgentGateway`, `ContextBuilder`, `VoiceChannel`, and `CliChannel`
processes to communicate with a standalone `rebot-agent mcp-server` process over HTTP/MCP.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import httpx2
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from rebot_agent.world.models import UtteranceDoaRecord


class RobotMcpClient:
    """Async client for a standalone RobotMcpServer process."""

    def __init__(
        self,
        mcp_url: str,
        *,
        token: str,
        timeout_sec: float = 20.0,
    ) -> None:
        self._mcp_url = mcp_url.rstrip("/")
        self._token = token
        self._timeout = timeout_sec

    @property
    def mcp_url(self) -> str:
        return self._mcp_url

    @property
    def runtime_base_url(self) -> str:
        if self._mcp_url.endswith("/mcp"):
            return self._mcp_url[: -len("/mcp")]
        return self._mcp_url

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"} if self._token else {}

    async def list_tools(self) -> list[dict[str, Any]]:
        async with httpx2.AsyncClient(headers=self._headers(), timeout=self._timeout) as hclient:
            async with streamable_http_client(self._mcp_url, http_client=hclient) as streams:
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.list_tools()
                    return [
                        {
                            "name": t.name,
                            "title": t.title or t.name,
                            "description": t.description or "",
                            "input_schema": dict(getattr(t, "input_schema", None) or {}),
                            "annotations": (
                                t.annotations.model_dump(by_alias=True, exclude_none=True)
                                if getattr(t, "annotations", None) is not None
                                else {}
                            ),
                        }
                        for t in res.tools
                    ]

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        async with httpx2.AsyncClient(headers=self._headers(), timeout=self._timeout) as hclient:
            async with streamable_http_client(self._mcp_url, http_client=hclient) as streams:
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.call_tool(name, arguments or {})
                    structured = getattr(res, "structured_content", None)
                    image_count = sum(1 for b in res.content if getattr(b, "type", None) == "image")
                    if structured and isinstance(structured, dict):
                        out = dict(structured)
                        if image_count > 0:
                            out.setdefault("image_blocks", image_count)
                        return out
                    is_err = bool(getattr(res, "is_error", False))
                    for block in res.content:
                        txt = getattr(block, "text", None)
                        if isinstance(txt, str) and txt.strip():
                            try:
                                parsed = json.loads(txt)
                                if isinstance(parsed, dict):
                                    if image_count > 0:
                                        parsed.setdefault("image_blocks", image_count)
                                    return parsed
                            except json.JSONDecodeError:
                                return {"ok": not is_err, "message": txt, "data": {}}
                    return {"ok": not is_err, "message": "", "data": {}}

    async def health(self) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{self.runtime_base_url}/runtime/health")
            resp.raise_for_status()
            return dict(resp.json())

    async def fetch_runtime_state(self, *, query: str = "") -> dict[str, Any]:
        params = {"query": query} if query else None
        async with httpx.AsyncClient(headers=self._headers(), timeout=10.0) as client:
            resp = await client.get(f"{self.runtime_base_url}/runtime/state", params=params)
            resp.raise_for_status()
            return dict(resp.json())

    async def get_memory(self, *, query: str = "", category: str = "") -> dict[str, Any]:
        params = {k: v for k, v in (("query", query), ("category", category)) if v}
        async with httpx.AsyncClient(headers=self._headers(), timeout=10.0) as client:
            resp = await client.get(f"{self.runtime_base_url}/runtime/memory", params=params or None)
            resp.raise_for_status()
            return dict(resp.json())

    async def save_memory(
        self,
        content: str,
        *,
        category: str = "preferences",
        pinned: bool = False,
        source: str = "cli",
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(headers=self._headers(), timeout=10.0) as client:
            resp = await client.post(
                f"{self.runtime_base_url}/runtime/memory",
                json={"content": content, "category": category, "pinned": pinned, "source": source},
            )
            resp.raise_for_status()
            return dict(resp.json())

    async def delete_memory(
        self, *, memory_id: str = "", query: str = "", clear_all: bool = False
    ) -> dict[str, Any]:
        params: dict[str, str] = {}
        if memory_id:
            params["memory_id"] = memory_id
        if query:
            params["query"] = query
        if clear_all:
            params["clear_all"] = "true"
        async with httpx.AsyncClient(headers=self._headers(), timeout=10.0) as client:
            resp = await client.delete(f"{self.runtime_base_url}/runtime/memory", params=params)
            resp.raise_for_status()
            return dict(resp.json())

    async def get_hardware_profile(self) -> dict[str, Any]:
        async with httpx.AsyncClient(headers=self._headers(), timeout=10.0) as client:
            resp = await client.get(f"{self.runtime_base_url}/runtime/hardware-profile")
            resp.raise_for_status()
            return dict(resp.json())

    async def update_hardware_profile(
        self, peripherals: list[dict[str, Any]], *, replace_all: bool = False
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(headers=self._headers(), timeout=10.0) as client:
            resp = await client.put(
                f"{self.runtime_base_url}/runtime/hardware-profile",
                json={"peripherals": peripherals, "replace_all": replace_all},
            )
            resp.raise_for_status()
            return dict(resp.json())

    async def probe_hardware(self) -> dict[str, Any]:
        async with httpx.AsyncClient(headers=self._headers(), timeout=10.0) as client:
            resp = await client.post(f"{self.runtime_base_url}/runtime/hardware-probe")
            resp.raise_for_status()
            return dict(resp.json())

    async def get_teaching_status(self) -> dict[str, Any]:
        async with httpx.AsyncClient(headers=self._headers(), timeout=10.0) as client:
            resp = await client.get(f"{self.runtime_base_url}/runtime/teaching")
            resp.raise_for_status()
            return dict(resp.json())

    async def invoke_teaching_action(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(headers=self._headers(), timeout=30.0) as client:
            resp = await client.post(
                f"{self.runtime_base_url}/runtime/teaching/action",
                json=payload,
            )
            resp.raise_for_status()
            return dict(resp.json())

    async def get_landmarks(self, *, skill_name: str = "") -> dict[str, Any]:
        params = {"skill_name": skill_name} if skill_name else None
        async with httpx.AsyncClient(headers=self._headers(), timeout=10.0) as client:
            resp = await client.get(f"{self.runtime_base_url}/runtime/landmarks", params=params)
            resp.raise_for_status()
            return dict(resp.json())

    async def soft_stop_all(self, *, reason: str = "Soft stop") -> dict[str, Any]:
        async with httpx.AsyncClient(headers=self._headers(), timeout=10.0) as client:
            resp = await client.post(
                f"{self.runtime_base_url}/runtime/soft-stop",
                json={"reason": reason},
            )
            resp.raise_for_status()
            return dict(resp.json())

    async def trigger_estop(self, *, source: str, reason: str) -> dict[str, Any]:
        async with httpx.AsyncClient(headers=self._headers(), timeout=10.0) as client:
            resp = await client.post(
                f"{self.runtime_base_url}/runtime/estop",
                json={"source": source, "reason": reason},
            )
            resp.raise_for_status()
            return dict(resp.json())

    async def report_utterance_doa(self, record: UtteranceDoaRecord) -> dict[str, Any]:
        async with httpx.AsyncClient(headers=self._headers(), timeout=5.0) as client:
            resp = await client.post(
                f"{self.runtime_base_url}/runtime/doa",
                json=record.model_dump(),
            )
            resp.raise_for_status()
            return dict(resp.json())

    async def acquire_lease(
        self,
        *,
        holder_id: str,
        holder_type: str = "harness",
        scope: str = "full_motion",
        reason: str = "",
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(headers=self._headers(), timeout=10.0) as client:
            resp = await client.post(
                f"{self.runtime_base_url}/runtime/leases/acquire",
                json={
                    "holder_id": holder_id,
                    "holder_type": holder_type,
                    "scope": scope,
                    "reason": reason,
                },
            )
            resp.raise_for_status()
            return dict(resp.json())

    async def stream_events(self) -> AsyncIterator[dict[str, Any]]:
        async with httpx.AsyncClient(headers=self._headers(), timeout=None) as client:
            async with client.stream("GET", f"{self.runtime_base_url}/runtime/events") as resp:
                resp.raise_for_status()
                cur_data: list[str] = []
                async for line in resp.aiter_lines():
                    if line.startswith("data:"):
                        cur_data.append(line[5:].strip())
                    elif not line and cur_data:
                        raw = "\n".join(cur_data)
                        cur_data.clear()
                        try:
                            parsed = json.loads(raw)
                            if isinstance(parsed, dict) and "topic" in parsed:
                                yield parsed
                        except json.JSONDecodeError:
                            continue

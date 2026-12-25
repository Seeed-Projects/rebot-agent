"""Pluggable Agent Harness: External MCP (BYOA) & Optional Remote Agent Bridge Adapter."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from rebot_agent.agent.base_adapter import AgentAdapter
from rebot_agent.agent.models import AgentStreamEvent, HarnessHealth
from rebot_agent.context.models import AgentContextBundle
from rebot_agent.core.config import HarnessProfileConfig
from rebot_agent.core.secrets import SecretStore

logger = logging.getLogger("rebot_agent.agent.external_bridge")


class ExternalBridgeAdapter(AgentAdapter):
    """Supports user-owned External Agents (BYOA).

    - Passive MCP mode (endpoint empty): External Agent connects directly to Robot MCP Server
      with an issued Bearer Token; control lease is granted to `external_mcp`.
    - Active Bridge mode (endpoint configured): Forwards Voice / Web / CLI turns to the external
      Agent's HTTP+SSE Bridge (`POST /turn`, `POST /interrupt`, `GET /health`).
    """

    harness_id = "external_mcp"
    display_name = "External Agent (BYOA / Bridge)"
    description = "用户自有外部 Agent（直连 Robot MCP Server；配置 Bridge URL 后可接入语音与控制台对话）。"

    def __init__(self, *, secrets: SecretStore | None = None) -> None:
        self._secrets = secrets

    def _headers(self, profile: HarnessProfileConfig) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._secrets is not None and profile.api_key_ref:
            tok = self._secrets.get_secret(profile.api_key_ref)
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
        return headers

    async def health_check(self, profile: HarnessProfileConfig) -> HarnessHealth:
        ep = profile.endpoint.strip().rstrip("/")
        if not ep:
            return HarnessHealth(
                harness_id=self.harness_id,
                display_name=self.display_name,
                available=True,
                ready=profile.enabled,
                version="mcp-byoa",
                model="external",
                message="就绪（纯 MCP BYOA 模式：外部 Agent 可使用签发 Token 直连 Robot MCP Server）",
                details={"bridge_configured": False},
            )
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{ep}/health", headers=self._headers(profile))
                ok = resp.status_code < 400
                return HarnessHealth(
                    harness_id=self.harness_id,
                    display_name=self.display_name,
                    available=ok,
                    ready=ok and profile.enabled,
                    version="bridge-v1",
                    model="external-bridge",
                    message=f"Bridge {ep} 连通 (HTTP {resp.status_code})" if ok else f"Bridge 返回 HTTP {resp.status_code}",
                    details={"bridge_configured": True, "endpoint": ep},
                )
        except Exception as exc:
            return HarnessHealth(
                harness_id=self.harness_id,
                display_name=self.display_name,
                available=False,
                ready=False,
                message=f"无法连接外部 Agent Bridge ({ep}): {exc}",
                details={"bridge_configured": True, "endpoint": ep},
            )

    async def stream_turn(
        self,
        *,
        session_id: str,
        context: AgentContextBundle,
        profile: HarnessProfileConfig,
        mcp_url: str,
        mcp_token: str,
        wait_for_completion: bool = False,
        auto_confirm: bool = False,
        max_steps: int | None = None,
        timeout_sec: float | None = None,
        allowed_tools: set[str] | frozenset[str] | None = None,
        extra_toolsets: list[Any] | None = None,
        capability_preference: str = "planning",
        model_override: str = "",
    ) -> AsyncIterator[AgentStreamEvent]:
        t0 = time.monotonic()
        ep = profile.endpoint.strip().rstrip("/")
        if not ep:
            msg = (
                "当前处于外部 Agent (BYOA / MCP) 模式且未配置远程 Bridge 地址。"
                f"请使用外部 MCP 客户端连接 {mcp_url}，或在「Agent 与 MCP」中配置外部 Agent Bridge URL。"
            )
            yield AgentStreamEvent(
                event_type="text_delta",
                harness_id=self.harness_id,
                session_id=session_id,
                text=msg,
            )
            yield AgentStreamEvent(
                event_type="turn_complete",
                harness_id=self.harness_id,
                session_id=session_id,
                text=msg,
                metadata={"mode": "passive_mcp"},
            )
            return

        payload = {
            "session_id": session_id,
            "context": context.model_dump(),
            "mcp_url": mcp_url,
            "wait_for_completion": wait_for_completion,
        }
        parts: list[str] = []
        eff_timeout = max(5.0, float(timeout_sec if timeout_sec is not None else profile.timeout_sec))
        try:
            async with httpx.AsyncClient(timeout=eff_timeout) as client:
                async with client.stream(
                    "POST",
                    f"{ep}/turn",
                    headers=self._headers(profile),
                    json=payload,
                ) as resp:
                    resp.raise_for_status()
                    ctype = resp.headers.get("content-type", "")
                    if "text/event-stream" in ctype:
                        async for line in resp.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            raw = line[5:].strip()
                            if not raw or raw == "[DONE]":
                                continue
                            try:
                                obj = json.loads(raw)
                            except json.JSONDecodeError:
                                continue
                            ev_type = str(obj.get("event_type") or obj.get("type") or "text_delta")
                            txt = str(obj.get("text") or obj.get("delta") or "")
                            if ev_type == "text_delta" and txt:
                                parts.append(txt)
                            yield AgentStreamEvent(
                                event_type=ev_type,
                                harness_id=self.harness_id,
                                session_id=session_id,
                                text=txt,
                                tool_name=obj.get("tool_name"),
                                tool_call_id=obj.get("tool_call_id"),
                                tool_args=dict(obj.get("tool_args") or {}),
                                tool_result=dict(obj.get("tool_result") or {}),
                            )
                    else:
                        data = json.loads((await resp.aread()).decode(errors="replace"))
                        reply = str(data.get("reply") or data.get("text") or "")
                        if reply:
                            parts.append(reply)
                            yield AgentStreamEvent(
                                event_type="text_delta",
                                harness_id=self.harness_id,
                                session_id=session_id,
                                text=reply,
                            )
            yield AgentStreamEvent(
                event_type="turn_complete",
                harness_id=self.harness_id,
                session_id=session_id,
                text="".join(parts),
                metadata={"latency_ms": round((time.monotonic() - t0) * 1000.0, 2)},
            )
        except Exception as exc:
            safe_err = self._secrets.redact_text(str(exc)) if self._secrets else str(exc)
            yield AgentStreamEvent(
                event_type="error",
                harness_id=self.harness_id,
                session_id=session_id,
                text=f"外部 Agent Bridge 调用失败：{safe_err}",
            )

    async def interrupt(self, session_id: str) -> None:
        return None

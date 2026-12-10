"""Unified multi-channel contracts (`VoiceChannel`, `CliChannel`, `WebChannel`).

`AgentChannelTarget` decouples every Channel from whether the Agent Gateway runs:
- In-process (`LocalGatewayChannelTarget`),
- In a separate headless `rebot-agent gateway` process (`HttpGatewayChannelTarget`), or
- As a user-owned external Agent Bridge!
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, Field

from rebot_agent.agent.gateway import AgentGateway
from rebot_agent.agent.models import AgentStreamEvent, AgentTurnResult
from rebot_agent.mcp_server.client import RobotMcpClient
from rebot_agent.world.models import UtteranceDoaRecord


class ChannelKind(StrEnum):
    VOICE = "voice"
    WEB = "web"
    CLI = "cli"


class ChannelMessage(BaseModel):
    channel: ChannelKind
    session_id: str = "default"
    text: str
    utterance_id: str | None = None
    doa_deg: int | None = None
    wake_word: str | None = None
    auto_confirm: bool = False
    wait_for_completion: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


ChannelEventCallback = Callable[[AgentStreamEvent], Awaitable[None] | None]


@runtime_checkable
class AgentChannelTarget(Protocol):
    """Minimal transport-agnostic interface any Channel uses to drive an Agent."""

    async def submit_turn(
        self,
        message: ChannelMessage,
        *,
        on_event: ChannelEventCallback | None = None,
        on_reply_delta: Callable[[str], Any] | None = None,
    ) -> AgentTurnResult: ...

    async def interrupt_session(self, session_id: str, *, reason: str = "") -> None: ...

    async def trigger_local_soft_stop(self, *, reason: str = "") -> dict[str, Any]: ...

    async def trigger_emergency_stop(self, *, source: str, reason: str) -> dict[str, Any]: ...

    async def report_utterance_doa(self, record: UtteranceDoaRecord) -> None: ...


class LocalGatewayChannelTarget:
    """In-process AgentChannelTarget wired directly to AgentGateway."""

    def __init__(self, gateway: AgentGateway) -> None:
        self._gateway = gateway

    @property
    def gateway(self) -> AgentGateway:
        return self._gateway

    async def submit_turn(
        self,
        message: ChannelMessage,
        *,
        on_event: ChannelEventCallback | None = None,
        on_reply_delta: Callable[[str], Any] | None = None,
    ) -> AgentTurnResult:
        return await self._gateway.handle_turn(
            message.text,
            session_id=message.session_id,
            channel=message.channel.value,
            utterance_id=message.utterance_id,
            doa_deg=message.doa_deg,
            auto_confirm=message.auto_confirm,
            wait_for_completion=message.wait_for_completion,
            on_event=on_event,
            on_reply_delta=on_reply_delta,
        )

    async def interrupt_session(self, session_id: str, *, reason: str = "") -> None:
        await self._gateway.interrupt_session(session_id, reason=reason)

    async def trigger_local_soft_stop(self, *, reason: str = "") -> dict[str, Any]:
        return await self._gateway.trigger_local_soft_stop(reason=reason)

    async def trigger_emergency_stop(self, *, source: str, reason: str) -> dict[str, Any]:
        return await self._gateway.trigger_emergency_stop(source=source, reason=reason)

    async def report_utterance_doa(self, record: UtteranceDoaRecord) -> None:
        rt = getattr(self._gateway, "_robot_runtime", None)
        if rt is not None:
            rt.world.record_utterance_doa(record)
            return
        client = getattr(self._gateway, "_mcp_client", None)
        if client is not None:
            await client.report_utterance_doa(record)


class HttpGatewayChannelTarget:
    """Cross-process AgentChannelTarget connecting to standalone `rebot-agent gateway` (or external Bridge).

    Optionally also accepts `mcp_client` so local soft-stop / E-stop / DoA can bypass the Agent
    process and hit `rebot-agent mcp-server` directly with minimal latency!
    """

    def __init__(
        self,
        gateway_url: str,
        *,
        mcp_client: RobotMcpClient | None = None,
        api_token: str = "",
        timeout_sec: float = 90.0,
    ) -> None:
        self._base_url = gateway_url.rstrip("/")
        self._mcp_client = mcp_client
        self._api_token = api_token
        self._timeout = timeout_sec

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self._api_token:
            h["Authorization"] = f"Bearer {self._api_token}"
        return h

    async def submit_turn(
        self,
        message: ChannelMessage,
        *,
        on_event: ChannelEventCallback | None = None,
        on_reply_delta: Callable[[str], Any] | None = None,
    ) -> AgentTurnResult:
        payload = {
            "text": message.text,
            "session_id": message.session_id,
            "channel": message.channel.value,
            "utterance_id": message.utterance_id,
            "doa_deg": message.doa_deg,
            "auto_confirm": message.auto_confirm,
            "wait_for_completion": message.wait_for_completion,
        }
        stream_path = (
            "/agent/stream"
            if not self._base_url.endswith("/turn")
            else ""
        )
        if on_event is not None or on_reply_delta is not None:
            url = f"{self._base_url}{stream_path}" if stream_path else self._base_url
            final_result: dict[str, Any] | None = None
            text_parts: list[str] = []
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                async with client.stream("POST", url, headers=self._headers(), json=payload) as resp:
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
                                item = json.loads(raw)
                            except json.JSONDecodeError:
                                continue
                            if item.get("event_type") == "result" and isinstance(item.get("result"), dict):
                                final_result = item["result"]
                                continue
                            ev = AgentStreamEvent(
                                event_type=str(item.get("event_type") or item.get("type") or "text_delta"),
                                harness_id=str(item.get("harness_id") or "remote"),
                                session_id=message.session_id,
                                text=str(item.get("text") or item.get("delta") or ""),
                                tool_name=item.get("tool_name"),
                                tool_call_id=item.get("tool_call_id"),
                                tool_args=dict(item.get("tool_args") or {}),
                                tool_result=dict(item.get("tool_result") or {}),
                            )
                            if ev.event_type == "text_delta" and ev.text:
                                text_parts.append(ev.text)
                                if on_reply_delta is not None:
                                    r2 = on_reply_delta(ev.text)
                                    if inspect.isawaitable(r2):
                                        await r2
                            if on_event is not None:
                                r1 = on_event(ev)
                                if inspect.isawaitable(r1):
                                    await r1
                    else:
                        data = json.loads((await resp.aread()).decode(errors="replace"))
                        final_result = data if isinstance(data, dict) else {"reply": str(data)}
            if final_result is not None:
                if "session_id" not in final_result:
                    final_result = {
                        "session_id": message.session_id,
                        "harness_id": "remote",
                        "reply": str(final_result.get("reply") or final_result.get("text") or "".join(text_parts)),
                    }
                return AgentTurnResult.model_validate(final_result)
            return AgentTurnResult(
                session_id=message.session_id,
                harness_id="remote",
                reply="".join(text_parts),
                reply_streamed=bool(text_parts),
            )

        url = f"{self._base_url}/agent/turn" if not self._base_url.endswith("/turn") else self._base_url
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(url, headers=self._headers(), json=payload)
            resp.raise_for_status()
            data = resp.json()
            if "session_id" not in data:
                return AgentTurnResult(
                    session_id=message.session_id,
                    harness_id="remote",
                    reply=str(data.get("reply") or data.get("text") or ""),
                )
            return AgentTurnResult.model_validate(data)

    async def interrupt_session(self, session_id: str, *, reason: str = "") -> None:
        base = self._base_url.removesuffix("/turn")
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(
                f"{base}/agent/interrupt",
                headers=self._headers(),
                json={"session_id": session_id, "reason": reason},
            )

    async def trigger_local_soft_stop(self, *, reason: str = "") -> dict[str, Any]:
        if self._mcp_client is not None:
            return await self._mcp_client.soft_stop_all(reason=reason)
        base = self._base_url.removesuffix("/turn")
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{base}/agent/soft-stop",
                headers=self._headers(),
                json={"reason": reason},
            )
            resp.raise_for_status()
            return dict(resp.json())

    async def trigger_emergency_stop(self, *, source: str, reason: str) -> dict[str, Any]:
        if self._mcp_client is not None:
            return await self._mcp_client.trigger_estop(source=source, reason=reason)
        base = self._base_url.removesuffix("/turn")
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{base}/agent/estop",
                headers=self._headers(),
                json={"source": source, "reason": reason},
            )
            resp.raise_for_status()
            return dict(resp.json())

    async def report_utterance_doa(self, record: UtteranceDoaRecord) -> None:
        if self._mcp_client is not None:
            await self._mcp_client.report_utterance_doa(record)

    async def switch_harness(self, harness_id: str, *, task_policy: str = "cancel_active") -> dict[str, Any]:
        base = self._base_url.removesuffix("/turn")
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.put(
                f"{base}/agent/harness",
                headers=self._headers(),
                json={"harness_id": harness_id, "task_policy": task_policy},
            )
            resp.raise_for_status()
            return dict(resp.json())

    async def preview_context(self, *, session_id: str = "default", channel: str = "cli", text: str = "") -> dict[str, Any]:
        base = self._base_url.removesuffix("/turn")
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                f"{base}/agent/context/preview",
                headers=self._headers(),
                params={"session_id": session_id, "channel": channel, "text": text},
            )
            resp.raise_for_status()
            return dict(resp.json())

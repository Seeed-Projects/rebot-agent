"""WebChannel: connects Web Management Console (REST / SSE / WebSocket) to AgentGateway."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any

from rebot_agent.agent.models import AgentStreamEvent, AgentTurnResult
from rebot_agent.channels.base import AgentChannelTarget, ChannelKind, ChannelMessage


class WebChannel:
    """Web UI interaction channel supporting synchronous REST and streaming SSE/WS."""

    def __init__(self, target: AgentChannelTarget) -> None:
        self._target = target

    async def submit_text(
        self,
        text: str,
        *,
        session_id: str = "default",
        auto_confirm: bool = False,
        wait_for_completion: bool = False,
    ) -> AgentTurnResult:
        return await self._target.submit_turn(
            ChannelMessage(
                channel=ChannelKind.WEB,
                session_id=session_id,
                text=text,
                auto_confirm=auto_confirm,
                wait_for_completion=wait_for_completion,
            )
        )

    async def stream_sse(
        self,
        text: str,
        *,
        session_id: str = "default",
        auto_confirm: bool = False,
        wait_for_completion: bool = False,
    ) -> AsyncIterator[str]:
        """Yield SSE `data: {...}\\n\\n` frames with live text_delta, tool_call, tool_result & final result."""
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def _on_ev(ev: AgentStreamEvent) -> None:
            await queue.put(ev.model_dump())

        async def _runner() -> None:
            try:
                res = await self._target.submit_turn(
                    ChannelMessage(
                        channel=ChannelKind.WEB,
                        session_id=session_id,
                        text=text,
                        auto_confirm=auto_confirm,
                        wait_for_completion=wait_for_completion,
                    ),
                    on_event=_on_ev,
                )
                await queue.put({"event_type": "result", "result": res.model_dump()})
            except Exception as exc:
                await queue.put({"event_type": "error", "text": str(exc)})
            finally:
                await queue.put(None)

        task = asyncio.create_task(_runner(), name=f"web-channel-sse-{session_id}")
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
        except asyncio.CancelledError:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            raise

    async def interrupt(self, session_id: str) -> None:
        await self._target.interrupt_session(session_id, reason="web_interrupt")

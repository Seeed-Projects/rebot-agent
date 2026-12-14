"""Headless standalone HTTP/SSE server for AgentGateway (`rebot-agent gateway --port 8002`).

Zero dependency on Web UI (`api/app.py` / React); enables independent VoiceChannel and CliChannel
processes to talk to AgentGateway over clean HTTP+SSE.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from rebot_agent.agent.gateway import AgentGateway
from rebot_agent.agent.models import AgentStreamEvent


def create_gateway_http_app(gateway: AgentGateway) -> Starlette:
    """Create a headless Starlette ASGI app exposing AgentGateway over HTTP + SSE."""

    @asynccontextmanager
    async def _lifespan(_app: Starlette) -> AsyncIterator[None]:
        await gateway.start()
        try:
            yield
        finally:
            await gateway.stop()

    async def _health(_request: Request) -> JSONResponse:
        snap = await gateway.status_snapshot()
        return JSONResponse({"ok": True, "service": "rebot-agent-gateway", **snap})

    async def _turn(request: Request) -> JSONResponse:
        body = await request.json()
        res = await gateway.handle_turn(
            str(body.get("text") or ""),
            session_id=str(body.get("session_id") or "default"),
            channel=str(body.get("channel") or "cli"),
            utterance_id=body.get("utterance_id"),
            doa_deg=body.get("doa_deg"),
            auto_confirm=bool(body.get("auto_confirm", False)),
            wait_for_completion=bool(body.get("wait_for_completion", False)),
        )
        return JSONResponse(res.model_dump())

    async def _stream(request: Request) -> StreamingResponse:
        body = await request.json()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def _on_ev(ev: AgentStreamEvent) -> None:
            await queue.put(ev.model_dump())

        async def _runner() -> None:
            try:
                res = await gateway.handle_turn(
                    str(body.get("text") or ""),
                    session_id=str(body.get("session_id") or "default"),
                    channel=str(body.get("channel") or "cli"),
                    utterance_id=body.get("utterance_id"),
                    doa_deg=body.get("doa_deg"),
                    auto_confirm=bool(body.get("auto_confirm", False)),
                    wait_for_completion=bool(body.get("wait_for_completion", False)),
                    on_event=_on_ev,
                )
                await queue.put({"event_type": "result", "result": res.model_dump()})
            except Exception as exc:
                await queue.put({"event_type": "error", "text": str(exc)})
            finally:
                await queue.put(None)

        task = asyncio.create_task(_runner())

        async def _gen() -> AsyncIterator[str]:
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

        return StreamingResponse(_gen(), media_type="text/event-stream")

    async def _interrupt(request: Request) -> JSONResponse:
        body = await request.json() if await request.body() else {}
        sid = str(body.get("session_id") or "default")
        await gateway.interrupt_session(sid, reason=str(body.get("reason") or "http_interrupt"))
        return JSONResponse({"ok": True, "session_id": sid})

    async def _switch_harness(request: Request) -> JSONResponse:
        body = await request.json()
        try:
            res = await gateway.switch_harness(
                str(body["harness_id"]),
                task_policy=str(body.get("task_policy") or "cancel_active"),
                reason=str(body.get("reason") or "gateway_api"),
            )
            return JSONResponse(res)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    async def _context_preview(request: Request) -> JSONResponse:
        qp = request.query_params
        preview = await gateway.preview_context(
            session_id=str(qp.get("session_id") or "default"),
            channel=str(qp.get("channel") or "cli"),
            user_text=str(qp.get("text") or ""),
        )
        return JSONResponse(preview)

    async def _soft_stop(request: Request) -> JSONResponse:
        body = await request.json() if await request.body() else {}
        res = await gateway.trigger_local_soft_stop(reason=str(body.get("reason") or "gateway_soft_stop"))
        return JSONResponse(res)

    async def _estop(request: Request) -> JSONResponse:
        body = await request.json() if await request.body() else {}
        res = await gateway.trigger_emergency_stop(
            source=str(body.get("source") or "gateway_api"),
            reason=str(body.get("reason") or "gateway_estop"),
        )
        return JSONResponse(res)

    async def _subagent_status(_request: Request) -> JSONResponse:
        return JSONResponse(gateway.subagents.status_snapshot())

    async def _subagent_cancel(request: Request) -> JSONResponse:
        body = await request.json() if await request.body() else {}
        res = await gateway.subagents.cancel(
            job_id=body.get("job_id"),
            reason=str(body.get("reason") or "gateway_cancel"),
            stop_robot=bool(body.get("stop_robot", True)),
        )
        return JSONResponse(res)

    async def _subagent_steer(request: Request) -> JSONResponse:
        body = await request.json() if await request.body() else {}
        res = await gateway.subagents.steer(
            str(body.get("hint") or ""),
            job_id=body.get("job_id"),
        )
        return JSONResponse(res)

    return Starlette(
        lifespan=_lifespan,
        routes=[
            Route("/agent/health", _health, methods=["GET"]),
            Route("/agent/turn", _turn, methods=["POST"]),
            Route("/agent/stream", _stream, methods=["POST"]),
            Route("/agent/interrupt", _interrupt, methods=["POST"]),
            Route("/agent/harness", _switch_harness, methods=["PUT"]),
            Route("/agent/context/preview", _context_preview, methods=["GET"]),
            Route("/agent/soft-stop", _soft_stop, methods=["POST"]),
            Route("/agent/estop", _estop, methods=["POST"]),
            Route("/agent/subagent", _subagent_status, methods=["GET"]),
            Route("/agent/subagent/cancel", _subagent_cancel, methods=["POST"]),
            Route("/agent/subagent/steer", _subagent_steer, methods=["POST"]),
        ],
    )

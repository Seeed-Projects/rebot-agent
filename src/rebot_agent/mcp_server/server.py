"""Standalone Robot MCP Server (Streamable HTTP + stdio + in-memory test transport).

Completely decoupled from the Web Management Console (`api/app.py`):
- Serves standard MCP protocol at `http://<host>:<port>/mcp` (or stdio)
- Exposes lightweight headless `/runtime/*` control-plane endpoints (health, SSE events,
  local soft-stop, direct E-stop, DoA utterance binding, control leases) for decoupled
  `AgentGateway`, `VoiceChannel`, and `CliChannel` processes.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import socket
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import mcp.types as mcp_types
import uvicorn
from mcp.client.session import ClientSession
from mcp.server.lowlevel import Server as McpLowLevelServer
from mcp.server.stdio import stdio_server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.shared.memory import create_client_server_memory_streams
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.types import ASGIApp, Receive, Scope, Send

from rebot_agent.core.event_bus import Event
from rebot_agent.mcp_server.auth import CURRENT_CALLER, McpTokenManager
from rebot_agent.robot_runtime.lease import CallerContext, LeaseScope
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.robot_runtime.tools.models import ToolCallResult, ToolSpec
from rebot_agent.skills.sdk import SafetyLevel, SideEffectLevel
from rebot_agent.world.models import UtteranceDoaRecord

logger = logging.getLogger("rebot_agent.mcp_server")


def _build_tool_annotations(spec: ToolSpec) -> mcp_types.ToolAnnotations:
    """Map internal ToolSpec safety/side-effect metadata to standard MCP ToolAnnotations."""
    is_read_only = (
        spec.safety_level == SafetyLevel.READ_ONLY
        and spec.side_effect_level == SideEffectLevel.NONE
    )
    is_destructive = (
        spec.safety_level == SafetyLevel.HIGH_RISK
        or spec.side_effect_level in (SideEffectLevel.PHYSICAL_STATE_CHANGE, SideEffectLevel.CRITICAL)
    )
    return mcp_types.ToolAnnotations(
        title=spec.title,
        readOnlyHint=is_read_only,
        destructiveHint=is_destructive,
        idempotentHint=is_read_only,
        openWorldHint=False,
    )


class _McpBearerAuthMiddleware:
    """ASGI middleware authenticating Bearer tokens on `/mcp` and setting CURRENT_CALLER."""

    def __init__(self, app: ASGIApp, token_manager: McpTokenManager) -> None:
        self._app = app
        self._tokens = token_manager

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
        caller = self._tokens.authenticate_bearer(headers.get("authorization"))
        if caller is None:
            resp = JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "error": {
                        "code": -32001,
                        "message": "Unauthorized: valid Bearer token required for Robot MCP Server.",
                    },
                },
                status_code=401,
            )
            await resp(scope, receive, send)
            return
        token = CURRENT_CALLER.set(caller)
        try:
            await self._app(scope, receive, send)
        finally:
            CURRENT_CALLER.reset(token)


class RobotMcpServer:
    """Independent Robot MCP Server + headless Runtime Control Plane."""

    def __init__(
        self,
        robot_runtime: RobotRuntime,
        *,
        token_manager: McpTokenManager | None = None,
        host: str | None = None,
        port: int | None = None,
        mount_path: str | None = None,
    ) -> None:
        self._rt = robot_runtime
        cfg = robot_runtime.config.mcp
        self._host = host or cfg.host
        self._port = cfg.port if port is None else port
        self._mount_path = (mount_path or cfg.mount_path or "/mcp").rstrip("/") or "/mcp"

        tok_path = Path(cfg.token_store_file)
        if not tok_path.is_absolute():
            if cfg.token_store_file.startswith("data/"):
                tok_path = robot_runtime.data_dir / cfg.token_store_file[len("data/") :]
            else:
                tok_path = robot_runtime.root_dir / tok_path
        self.tokens = token_manager or McpTokenManager(
            token_store_path=tok_path,
            secrets_store=robot_runtime.secrets,
        )

        # Issue a built-in internal control token for local/same-process & CLI bootstrap
        self._internal_token, _ = self.tokens.issue_ephemeral_token(
            caller_id="system_internal",
            caller_type="system",
            scope=LeaseScope.FULL_MOTION,
            lease_epoch=None,
            trusted_internal=True,
        )

        self._mcp_server = self._build_mcp_server()
        self._uvicorn_server: uvicorn.Server | None = None
        self._serve_task: asyncio.Task[None] | None = None
        self._bound_port: int | None = None

    @property
    def internal_token(self) -> str:
        return self._internal_token

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._bound_port if self._bound_port is not None else self._port

    @property
    def base_url(self) -> str:
        connect_host = "127.0.0.1" if self._host in ("0.0.0.0", "::", "") else self._host
        return f"http://{connect_host}:{self.port}"

    @property
    def mcp_url(self) -> str:
        return f"{self.base_url}{self._mount_path}"

    @property
    def running_http(self) -> bool:
        return self._serve_task is not None and not self._serve_task.done()

    def _build_mcp_server(
        self, *, default_caller: CallerContext | None = None
    ) -> McpLowLevelServer[Any]:
        async def _on_list_tools(
            _ctx: Any, _params: mcp_types.PaginatedRequestParams | None
        ) -> mcp_types.ListToolsResult:
            caller = CURRENT_CALLER.get() or default_caller
            scope = caller.scope if caller is not None else LeaseScope.FULL_MOTION
            policy = self._rt.config.mcp.tool_visibility_policy
            specs = self._rt.tool_registry.list_specs(
                enabled_only=True,
                mcp_only=True,
                include_safety_sim=False,
                scope=scope,
                visibility_policy=policy,
            )
            tools = [
                mcp_types.Tool(
                    name=s.name,
                    title=s.title,
                    description=(
                        f"{s.description} "
                        f"[mode={s.execution_mode.value}, safety={s.safety_level.value}, "
                        f"side_effect={s.side_effect_level.value}"
                        + (
                            f", required_hardware={','.join(s.required_hardware)}"
                            if s.required_hardware
                            else ""
                        )
                        + f", canonical_id={s.canonical_id}]"
                    ),
                    inputSchema=s.input_schema or {"type": "object", "properties": {}},
                    annotations=_build_tool_annotations(s),
                )
                for s in specs
            ]
            return mcp_types.ListToolsResult(tools=tools)

        async def _on_call_tool(
            _ctx: Any, params: mcp_types.CallToolRequestParams
        ) -> mcp_types.CallToolResult:
            caller = CURRENT_CALLER.get() or default_caller or CallerContext(
                caller_id="stdio_client",
                caller_type="external_mcp",
                scope=LeaseScope.FULL_MOTION,
            )
            entry = self._rt.tool_registry.get(params.name)
            if entry and (not entry.spec.mcp_exposed or entry.spec.category == "safety_sim"):
                result = ToolCallResult(
                    ok=False, status="rejected", error_code="TOOL_UNAVAILABLE",
                    message="Tool unavailable over MCP.", tool_name=params.name,
                )
            else:
                result = await self._rt.call_tool(
                    params.name, dict(params.arguments or {}), caller=caller,
                )
            payload = result.model_dump()
            content_blocks: list[mcp_types.ContentBlock] = [
                mcp_types.TextContent(
                    type="text",
                    text=json.dumps(payload, ensure_ascii=False),
                )
            ]
            for attachment in result.media:
                if attachment.data_base64 and attachment.mime_type.startswith("image/"):
                    content_blocks.append(
                        mcp_types.ImageContent(
                            type="image",
                            data=attachment.data_base64,
                            mimeType=attachment.mime_type,
                        )
                    )
            return mcp_types.CallToolResult(
                content=content_blocks,
                structuredContent=payload,
                isError=not result.ok,
            )

        async def _on_list_resources(
            _ctx: Any, _params: mcp_types.PaginatedRequestParams | None
        ) -> mcp_types.ListResourcesResult:
            return mcp_types.ListResourcesResult(
                resources=[
                    mcp_types.Resource(
                        uri="robot://state",  # type: ignore[arg-type]
                        name="Robot State",
                        description="Current arm pose, gripper, safety, calibration and control lease.",
                        mimeType="application/json",
                    ),
                    mcp_types.Resource(
                        uri="robot://world",  # type: ignore[arg-type]
                        name="World State",
                        description="Current desk layout, detected objects, obstacles, and DoA.",
                        mimeType="application/json",
                    ),
                    mcp_types.Resource(
                        uri="robot://skills",  # type: ignore[arg-type]
                        name="Skill Catalog",
                        description="Published SKILL.md and installed plugin skill catalog.",
                        mimeType="application/json",
                    ),
                    mcp_types.Resource(
                        uri="robot://hardware",  # type: ignore[arg-type]
                        name="Hardware Profile",
                        description="Actual attached robot peripherals, online status, and available hardware capabilities.",
                        mimeType="application/json",
                    ),
                    mcp_types.Resource(
                        uri="robot://memory",  # type: ignore[arg-type]
                        name="Persistent Memory (MEMORY.md)",
                        description="Human-editable persistent Agent memory (user preferences, object habits, workflow lessons).",
                        mimeType="application/json",
                    ),
                    mcp_types.Resource(
                        uri="robot://landmarks",  # type: ignore[arg-type]
                        name="Spatial Landmarks",
                        description="Active teaching session & draft 6-DoF spatial landmarks (skill-scoped landmarks live inside each skill's landmarks.json).",
                        mimeType="application/json",
                    ),
                ]
            )

        async def _on_read_resource(
            _ctx: Any, params: mcp_types.ReadResourceRequestParams
        ) -> mcp_types.ReadResourceResult:
            uri = str(params.uri)
            caller = CURRENT_CALLER.get() or default_caller or CallerContext(trusted_internal=True)
            if uri == "robot://state":
                res = await self._rt.call_tool("robot_state", {"scope": "robot"}, caller=caller)
                data: Any = res.data if res.ok else res.model_dump()
            elif uri == "robot://world":
                res = await self._rt.call_tool("robot_state", {"scope": "world"}, caller=caller)
                data = res.data if res.ok else res.model_dump()
            elif uri == "robot://skills":
                res = await self._rt.call_tool("skill_manage", {"action": "list"}, caller=caller)
                data = res.data if res.ok else res.model_dump()
            elif uri == "robot://hardware":
                res = await self._rt.call_tool("robot_state", {"scope": "hardware"}, caller=caller)
                data = res.data if res.ok else res.model_dump()
            elif uri == "robot://memory":
                data = self._rt.memory.snapshot().model_dump()
            elif uri == "robot://landmarks":
                data = {
                    "draft_landmarks": [lm.compact_summary() for lm in self._rt.landmarks.load_draft_landmarks()],
                    "has_staged_approach": self._rt.landmarks.peek_staged_approach() is not None,
                    "teaching_landmarks": [lm.compact_summary() for lm in self._rt.teaching.list_session_landmarks()]
                    if self._rt.teaching.is_active
                    else [],
                }
            else:
                raise ValueError(f"Unknown resource URI: {uri}")
            return mcp_types.ReadResourceResult(
                contents=[
                    mcp_types.TextResourceContents(
                        uri=params.uri,
                        mimeType="application/json",
                        text=json.dumps(data, ensure_ascii=False),
                    )
                ]
            )

        return McpLowLevelServer(
            name="rebot-robot-mcp",
            version="0.2.0",
            instructions="Use the current tools/list schemas. Verify physical results and never blindly retry actions.",
            on_list_tools=_on_list_tools,
            on_call_tool=_on_call_tool,
            on_list_resources=_on_list_resources,
            on_read_resource=_on_read_resource,
        )

    def build_asgi_app(self) -> Starlette:
        """Build standalone Starlette ASGI app serving `/mcp` and headless `/runtime/*` control plane."""
        session_manager = StreamableHTTPSessionManager(
            app=self._mcp_server,
            json_response=True,
            stateless=True,
        )

        async def _mcp_asgi(scope: Scope, receive: Receive, send: Send) -> None:
            await session_manager.handle_request(scope, receive, send)

        authed_mcp = _McpBearerAuthMiddleware(_mcp_asgi, self.tokens)

        def _require_auth(request: Request) -> CallerContext | None:
            return self.tokens.authenticate_bearer(request.headers.get("authorization"))

        async def _runtime_health(_request: Request) -> JSONResponse:
            return JSONResponse(
                {
                    "ok": True,
                    "service": "rebot-robot-mcp",
                    "started": self._rt.started,
                    "adapter": self._rt.robot.adapter_name,
                    "safety_state": self._rt.safety.state.value,
                    "mcp_path": self._mount_path,
                    "tools_count": len(self._rt.tool_registry.list_specs(enabled_only=True, mcp_only=True)),
                    "lease": self._rt.leases.snapshot(),
                }
            )

        async def _runtime_state(request: Request) -> JSONResponse:
            caller = _require_auth(request)
            if caller is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            policy = self._rt.config.mcp.tool_visibility_policy
            robot_res = await self._rt.call_tool("robot_state", {"scope": "robot"}, caller=caller)
            world_res = await self._rt.call_tool("robot_state", {"scope": "world"}, caller=caller)
            tasks_res = await self._rt.call_tool("task_control", {"action": "list", "limit": 10}, caller=caller)
            skills_res = await self._rt.call_tool("skill_manage", {"action": "list"}, caller=caller)
            for result in (robot_res, world_res, tasks_res, skills_res):
                if not result.ok:
                    return JSONResponse(result.model_dump(), status_code=503)
            tools = [
                s.model_dump()
                for s in self._rt.tool_registry.list_specs(
                    enabled_only=True,
                    mcp_only=True,
                    scope=caller.scope,
                    visibility_policy=policy,
                )
            ]
            query_hint = str(request.query_params.get("query") or "")
            return JSONResponse(
                {
                    "robot_state": robot_res.data,
                    "world_state": world_res.data,
                    "tasks": tasks_res.data.get("tasks", []),
                    "skills": skills_res.data.get("skills", []),
                    "tools": tools,
                    "unavailable_tools": self._rt.tool_registry.list_unavailable_for_hardware(),
                    "recent_receipts": [r.model_dump() for r in self._rt.world.snapshot().recent_receipts[-8:]],
                    "persistent_memory": self._rt.memory.build_prompt_slice(query=query_hint),
                }
            )

        async def _runtime_hardware_get(request: Request) -> JSONResponse:
            if _require_auth(request) is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            snap = self._rt.hardware_profile.refresh_world_snapshot()
            return JSONResponse(
                {
                    "hardware_profile": snap.model_dump(),
                    "unavailable_tools": self._rt.tool_registry.list_unavailable_for_hardware(),
                }
            )

        async def _runtime_hardware_put(request: Request) -> JSONResponse:
            caller = _require_auth(request)
            if caller is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            if not caller.trusted_internal and caller.scope != LeaseScope.FULL_MOTION:
                return JSONResponse({"error": "Forbidden"}, status_code=403)
            body = await request.json()
            peripherals = list(body.get("peripherals") or [])
            replace_all = bool(body.get("replace_all", False))
            snap = self._rt.hardware_profile.update_peripherals(peripherals, replace_all=replace_all)
            return JSONResponse(
                {
                    "ok": True,
                    "hardware_profile": snap.model_dump(),
                    "unavailable_tools": self._rt.tool_registry.list_unavailable_for_hardware(),
                }
            )

        async def _runtime_hardware_probe(request: Request) -> JSONResponse:
            if _require_auth(request) is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            res = self._rt.hardware_profile.probe_peripherals(camera_manager=self._rt.calibration.camera)
            return JSONResponse(res)

        async def _runtime_memory_get(request: Request) -> JSONResponse:
            if _require_auth(request) is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            q = str(request.query_params.get("query") or "")
            cat = str(request.query_params.get("category") or "")
            snap = self._rt.memory.snapshot()
            payload = snap.model_dump()
            if q or cat:
                payload["matched_entries"] = [
                    e.model_dump() for e in self._rt.memory.search(query=q, category=cat)
                ]
            return JSONResponse(payload)

        async def _runtime_memory_post(request: Request) -> JSONResponse:
            caller = _require_auth(request)
            if caller is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            if not caller.trusted_internal and caller.scope == LeaseScope.READ_ONLY:
                return JSONResponse({"error": "Forbidden"}, status_code=403)
            body = await request.json()
            try:
                res = self._rt.memory.save_entry(
                    content=str(body.get("content") or ""),
                    category=str(body.get("category") or "preferences"),
                    source=str(body.get("source") or caller.caller_id or "client"),
                    pinned=bool(body.get("pinned", False)),
                    memory_id=body.get("memory_id"),
                )
                return JSONResponse({"ok": True, **res})
            except ValueError as exc:
                return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

        async def _runtime_memory_put(request: Request) -> JSONResponse:
            caller = _require_auth(request)
            if caller is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            if not caller.trusted_internal and caller.scope == LeaseScope.READ_ONLY:
                return JSONResponse({"error": "Forbidden"}, status_code=403)
            body = await request.json()
            snap = self._rt.memory.save_raw_markdown(str(body.get("raw_markdown") or ""))
            return JSONResponse({"ok": True, "memory": snap.model_dump()})

        async def _runtime_memory_delete(request: Request) -> JSONResponse:
            caller = _require_auth(request)
            if caller is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            if not caller.trusted_internal and caller.scope == LeaseScope.READ_ONLY:
                return JSONResponse({"error": "Forbidden"}, status_code=403)
            mid = str(request.query_params.get("memory_id") or "")
            q = str(request.query_params.get("query") or "")
            if str(request.query_params.get("clear_all") or "").lower() in ("1", "true", "yes"):
                snap = self._rt.memory.clear_all()
                return JSONResponse({"ok": True, "cleared": True, "memory": snap.model_dump()})
            try:
                res = self._rt.memory.delete_entry(memory_id=mid, query=q)
                return JSONResponse({"ok": True, **res})
            except ValueError as exc:
                return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

        async def _runtime_teaching_get(request: Request) -> JSONResponse:
            if _require_auth(request) is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            return JSONResponse(self._rt.teaching.status_snapshot())

        async def _runtime_teaching_action(request: Request) -> JSONResponse:
            caller = _require_auth(request)
            if caller is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            if not caller.trusted_internal and caller.scope == LeaseScope.READ_ONLY:
                return JSONResponse({"error": "Forbidden"}, status_code=403)
            body = await request.json() if await request.body() else {}
            res = await self._rt.call_tool("teach_skill", dict(body), caller=caller)
            return JSONResponse(
                {
                    "ok": res.ok,
                    "status": res.status,
                    "message": res.message,
                    "error_code": res.error_code,
                    **(res.data if isinstance(res.data, dict) else {}),
                }
            )

        async def _runtime_soft_stop(request: Request) -> JSONResponse:
            caller = _require_auth(request)
            if caller is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            body = await request.json() if await request.body() else {}
            reason = str(body.get("reason") or "Soft stop via runtime control plane")
            stopped = await self._rt.soft_stop_all(reason=reason)
            return JSONResponse(
                {
                    "ok": True,
                    "stopped_task_ids": [t.task_id for t in stopped],
                    "safety": self._rt.safety.status_snapshot(),
                }
            )

        async def _runtime_estop(request: Request) -> JSONResponse:
            caller = _require_auth(request)
            if caller is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            body = await request.json() if await request.body() else {}
            source = str(body.get("source") or f"runtime_api:{caller.caller_id}")
            reason = str(body.get("reason") or "Emergency stop requested")
            incident = self._rt.safety.trigger_estop(source, reason)
            return JSONResponse(
                {
                    "ok": True,
                    "incident": incident.model_dump(),
                    "safety": self._rt.safety.status_snapshot(),
                }
            )

        async def _runtime_doa(request: Request) -> JSONResponse:
            caller = _require_auth(request)
            if caller is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            body = await request.json()
            rec = UtteranceDoaRecord.model_validate(body)
            self._rt.world.record_utterance_doa(rec)
            return JSONResponse({"ok": True, "doa": rec.model_dump()})

        async def _runtime_leases_get(request: Request) -> JSONResponse:
            if _require_auth(request) is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            return JSONResponse(self._rt.leases.snapshot())

        async def _runtime_leases_acquire(request: Request) -> JSONResponse:
            caller = _require_auth(request)
            if caller is None or (not caller.trusted_internal and caller.scope != LeaseScope.FULL_MOTION):
                return JSONResponse(
                    {"error": "Forbidden: trusted internal or full_motion token required"},
                    status_code=403,
                )
            body = await request.json()
            holder_id = str(body.get("holder_id") or "harness")
            holder_type = str(body.get("holder_type") or "harness")
            scope = LeaseScope(str(body.get("scope") or "full_motion"))
            reason = str(body.get("reason") or "lease_acquired")
            lease = self._rt.leases.acquire(
                holder_id, holder_type=holder_type, scope=scope, reason=reason
            )
            raw_tok, _ = self.tokens.issue_ephemeral_token(
                caller_id=holder_id,
                caller_type=holder_type,
                scope=scope,
                lease_epoch=lease.epoch,
                trusted_internal=False,
            )
            return JSONResponse({"ok": True, "lease": lease.model_dump(), "mcp_token": raw_tok})

        async def _runtime_events_sse(request: Request) -> StreamingResponse | JSONResponse:
            if _require_auth(request) is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=128)

            def _on_evt(evt: Event) -> None:
                with contextlib.suppress(asyncio.QueueFull):
                    queue.put_nowait(evt)

            unsub = self._rt.event_bus.subscribe("*", _on_evt)

            async def _gen() -> AsyncIterator[str]:
                try:
                    yield f"event: ready\ndata: {json.dumps({'time': time.time()})}\n\n"
                    while True:
                        try:
                            evt = await asyncio.wait_for(queue.get(), timeout=15.0)
                            yield (
                                f"id: {evt.sequence}\n"
                                f"event: {evt.topic}\n"
                                f"data: {json.dumps(evt.model_dump(), ensure_ascii=False)}\n\n"
                            )
                        except TimeoutError:
                            yield ": keepalive\n\n"
                except asyncio.CancelledError:
                    return
                finally:
                    unsub()

            return StreamingResponse(_gen(), media_type="text/event-stream")

        async def _runtime_landmarks_get(request: Request) -> JSONResponse:
            if _require_auth(request) is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            skill_name = request.query_params.get("skill_name", "").strip()
            if skill_name:
                lms = self._rt.landmarks.load_skill_landmarks(skill_name)
                return JSONResponse(
                    {
                        "scope": f"skill:{skill_name}",
                        "skill_name": skill_name,
                        "landmarks": [lm.model_dump() for lm in lms],
                    }
                )
            return JSONResponse(
                {
                    "scope": "draft",
                    "draft_landmarks": [lm.model_dump() for lm in self._rt.landmarks.load_draft_landmarks()],
                    "has_staged_approach": self._rt.landmarks.peek_staged_approach() is not None,
                    "teaching_landmarks": [lm.model_dump() for lm in self._rt.teaching.list_session_landmarks()]
                    if self._rt.teaching.is_active
                    else [],
                }
            )

        @asynccontextmanager
        async def _lifespan(_app: Starlette) -> AsyncIterator[None]:
            async with session_manager.run():
                yield

        return Starlette(
            lifespan=_lifespan,
            routes=[
                Route("/runtime/health", _runtime_health, methods=["GET"]),
                Route("/runtime/state", _runtime_state, methods=["GET"]),
                Route("/runtime/hardware-profile", _runtime_hardware_get, methods=["GET"]),
                Route("/runtime/hardware-profile", _runtime_hardware_put, methods=["PUT"]),
                Route("/runtime/hardware-probe", _runtime_hardware_probe, methods=["POST"]),
                Route("/runtime/memory", _runtime_memory_get, methods=["GET"]),
                Route("/runtime/memory", _runtime_memory_post, methods=["POST"]),
                Route("/runtime/memory", _runtime_memory_put, methods=["PUT"]),
                Route("/runtime/memory", _runtime_memory_delete, methods=["DELETE"]),
                Route("/runtime/teaching", _runtime_teaching_get, methods=["GET"]),
                Route("/runtime/teaching/action", _runtime_teaching_action, methods=["POST"]),
                Route("/runtime/landmarks", _runtime_landmarks_get, methods=["GET"]),
                Route("/runtime/soft-stop", _runtime_soft_stop, methods=["POST"]),
                Route("/runtime/estop", _runtime_estop, methods=["POST"]),
                Route("/runtime/doa", _runtime_doa, methods=["POST"]),
                Route("/runtime/leases", _runtime_leases_get, methods=["GET"]),
                Route("/runtime/leases/acquire", _runtime_leases_acquire, methods=["POST"]),
                Route("/runtime/events", _runtime_events_sse, methods=["GET"]),
                Mount(self._mount_path, app=authed_mcp),
            ],
        )

    async def start_background_http(self) -> str:
        """Launch standalone HTTP MCP Server inside the current asyncio event loop (supports port=0)."""
        if self.running_http:
            return self.mcp_url
        app = self.build_asgi_app()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self._host, self._port))
        sock.listen(64)
        sock.setblocking(False)
        self._bound_port = int(sock.getsockname()[1])

        config = uvicorn.Config(
            app,
            host=self._host,
            port=self._bound_port,
            log_level="warning",
            access_log=False,
        )
        self._uvicorn_server = uvicorn.Server(config)
        self._uvicorn_server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

        async def _run() -> None:
            try:
                assert self._uvicorn_server is not None
                await self._uvicorn_server.serve(sockets=[sock])
            finally:
                with contextlib.suppress(Exception):
                    sock.close()

        self._serve_task = asyncio.create_task(_run(), name="rebot-mcp-http")
        # Wait briefly until uvicorn finishes startup lifespan
        deadline = time.monotonic() + 5.0
        while not self._uvicorn_server.started and time.monotonic() < deadline:
            if self._serve_task.done():
                exc = self._serve_task.exception()
                if exc is not None:
                    raise exc
                break
            await asyncio.sleep(0.02)
        logger.info("Standalone Robot MCP Server listening at %s", self.mcp_url)
        return self.mcp_url

    async def stop_background_http(self) -> None:
        if self._uvicorn_server is not None:
            self._uvicorn_server.should_exit = True
        if self._serve_task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(self._serve_task, timeout=5.0)
            self._serve_task = None
        self._uvicorn_server = None
        self._bound_port = None

    async def serve_stdio(self, *, caller: CallerContext | None = None) -> None:
        """Serve the Robot MCP Server directly over stdio (headless single-client transport)."""
        ctx_caller = caller or CallerContext(
            caller_id="stdio_mcp_client",
            caller_type="external_mcp",
            scope=LeaseScope.FULL_MOTION,
        )
        srv = self._build_mcp_server(default_caller=ctx_caller)
        async with stdio_server() as (read_stream, write_stream):
            await srv.run(
                read_stream,
                write_stream,
                srv.create_initialization_options(),
            )

    @asynccontextmanager
    async def open_in_memory_client(
        self,
        *,
        caller: CallerContext | None = None,
    ) -> AsyncIterator[ClientSession]:
        """Open a real MCP ClientSession over in-memory streams (zero ports; true MCP protocol)."""
        ctx_caller = caller or CallerContext(
            caller_id="in_memory_harness",
            caller_type="harness",
            scope=LeaseScope.FULL_MOTION,
            lease_epoch=self._rt.leases.current_epoch or None,
            trusted_internal=True,
        )
        srv = self._build_mcp_server(default_caller=ctx_caller)
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            client_read, client_write = client_streams
            server_read, server_write = server_streams

            async def _run_srv() -> None:
                try:
                    await srv.run(
                        server_read,
                        server_write,
                        srv.create_initialization_options(),
                    )
                except asyncio.CancelledError:
                    return

            srv_task = asyncio.create_task(_run_srv(), name="rebot-mcp-inmem-srv")
            try:
                async with ClientSession(client_read, client_write) as session:
                    await session.initialize()
                    yield session
            finally:
                srv_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await srv_task

    def status_snapshot(self) -> dict[str, Any]:
        specs = self._rt.tool_registry.list_specs(enabled_only=True, mcp_only=True)
        return {
            "enabled": self._rt.config.mcp.enabled,
            "running_http": self.running_http,
            "host": self._host,
            "port": self.port,
            "mount_path": self._mount_path,
            "mcp_url": self.mcp_url,
            "tools_exposed_count": len(specs),
            "allow_external_clients": self._rt.config.mcp.allow_external_clients,
            "lease": self._rt.leases.snapshot(),
            "external_tokens_count": len(self.tokens.list_external_tokens()),
            "client_config_examples": {
                "claude_code_mcp_json": {
                    "mcpServers": {
                        "rebot": {
                            "type": "http",
                            "url": self.mcp_url,
                            "headers": {"Authorization": "Bearer <YOUR_MCP_TOKEN>"},
                        }
                    }
                },
                "codex_cli_args": [
                    f'-c \'mcp_servers.rebot.url="{self.mcp_url}"\'',
                    '-c \'mcp_servers.rebot.bearer_token_env_var="REBOT_MCP_TOKEN"\'',
                ],
                "stdio_command": "uv run rebot-agent mcp-server --transport stdio",
            },
        }

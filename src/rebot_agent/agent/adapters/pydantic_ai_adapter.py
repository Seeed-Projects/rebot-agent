"""Default Pluggable Agent Harness: Pydantic AI + Robot MCP Server.

Features:
- Connects strictly via MCP (`MCPToolset` over Streamable HTTP when standalone MCP HTTP is running,
  or `InProcessMcpToolset` over real MCP JSON-RPC memory streams when running in-process without a port).
- Reuses existing user-configured LLM providers from `ModelRouter` (OpenAI-compatible / DeepSeek /
  Qwen / Gemini / SiliconFlow / Ollama / Anthropic) with encrypted `SecretStore` keys.
- In zero-API-key simulation/test environments where only mock providers are configured, uses a
  deterministic `FunctionModel` INSIDE the real `pydantic_ai.Agent` loop that issues genuine MCP
  `ToolCallPart`s (direct or planned) against `RobotMcpServer`.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx2
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from pydantic_ai import Agent, CancellationToken, RunContext
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.mcp import MCPToolset, StreamableHttpTransport
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
)
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import AgentInfo, DeltaToolCalls, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.run import AgentRunResultEvent
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool
from pydantic_ai.usage import UsageLimits
from pydantic_core import SchemaValidator

from rebot_agent.agent.base_adapter import AgentAdapter
from rebot_agent.agent.intent_context import _extract_tool_return_dict
from rebot_agent.agent.local_model import _build_foreground_simulation_model, _build_simulation_mcp_model
from rebot_agent.agent.models import AgentStreamEvent, HarnessHealth
from rebot_agent.context.models import AgentContextBundle
from rebot_agent.core.config import HarnessProfileConfig
from rebot_agent.core.secrets import SecretStore
from rebot_agent.mcp_server.server import RobotMcpServer
from rebot_agent.models.anthropic_provider import AnthropicProvider as RebotAnthropicProvider
from rebot_agent.models.base import (
    BaseModelProvider,
    ChatMessage,
    ModelCapability,
)
from rebot_agent.models.base import (
    ModelRequest as RebotModelRequest,
)
from rebot_agent.models.mock_provider import MockModelProvider
from rebot_agent.models.openai_compat import OpenAICompatibleProvider
from rebot_agent.models.router import ModelRouter
from rebot_agent.robot_runtime.lease import CallerContext, LeaseScope

logger = logging.getLogger("rebot_agent.agent.pydantic_ai")

_PASSTHROUGH_VALIDATOR = SchemaValidator({"type": "any"})


class _InProcessMcpToolset(AbstractToolset[Any]):
    """Pydantic AI Toolset speaking genuine MCP JSON-RPC over in-memory streams (zero ports)."""

    def __init__(self, mcp_server: RobotMcpServer, caller: CallerContext) -> None:
        self._mcp_server = mcp_server
        self._caller = caller

    @property
    def id(self) -> str:
        return "rebot-mcp-in-memory"

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        async with self._mcp_server.open_in_memory_client(caller=self._caller) as session:
            listed = await session.list_tools()
        tools: dict[str, ToolsetTool[Any]] = {}
        for t in listed.tools:
            schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {
                "type": "object",
                "properties": {},
            }
            tool_def = ToolDefinition(
                name=t.name,
                description=t.description or "",
                parameters_json_schema=dict(schema),
            )
            tools[t.name] = ToolsetTool(
                toolset=self,
                tool_def=tool_def,
                max_retries=0,
                args_validator=_PASSTHROUGH_VALIDATOR,
            )
        return tools

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
    ) -> Any:
        async with self._mcp_server.open_in_memory_client(caller=self._caller) as session:
            res = await session.call_tool(name, tool_args or {})
            structured = getattr(res, "structured_content", None)
            if structured is not None:
                return structured
            texts = [getattr(c, "text", "") for c in res.content if getattr(c, "text", "")]
            joined = "\n".join(texts)
            try:
                return json.loads(joined)
            except json.JSONDecodeError:
                return {"ok": not res.is_error, "message": joined}



def _build_custom_provider_streaming_model(
    provider: BaseModelProvider,
    context: AgentContextBundle,
) -> FunctionModel:
    """Wrap a custom Python BaseModelProvider subclass inside Pydantic AI FunctionModel."""
    sys_prompt = context.render_system_instructions(include_full_tool_schemas=False)
    user_text = str(context.user_instruction.get("text") or "").strip()

    def _build_req() -> RebotModelRequest:
        return RebotModelRequest(
            capability=ModelCapability.CHAT,
            messages=[
                ChatMessage(role="system", content=sys_prompt),
                ChatMessage(role="user", content=user_text),
            ],
            max_tokens=256,
            temperature=0.3,
        )

    async def _call(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        resp = await provider.complete(_build_req())
        return ModelResponse(parts=[TextPart(content=resp.content)])

    async def _stream(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        async for chunk in provider.stream_complete(_build_req()):
            if chunk:
                yield chunk

    return FunctionModel(_call, stream_function=_stream, model_name=provider.config.model_name)


def _should_use_openai_responses_model(
    model_name: str,
    *,
    base_url: str = "",
    vendor: str = "",
) -> bool:
    """Use OpenAIResponsesModel for official OpenAI reasoning/GPT-5/6/o-series models.

    OpenAI rejects Chat Completions with tools when reasoning is enabled on GPT-5/6/o-series
    models; third-party OpenAI-compatible gateways (DeepSeek, Qwen, Ollama, SiliconFlow) keep
    OpenAIChatModel.
    """
    url_low = (base_url or "").strip().lower()
    ven_low = (vendor or "").strip().lower()
    is_openai_endpoint = ven_low == "openai" or not url_low or "api.openai.com" in url_low
    if not is_openai_endpoint:
        return False
    m = (model_name or "").strip().lower()
    return m.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4", "codex")) or "reasoning" in m


def _build_openai_model(
    model_name: str,
    *,
    api_key: str,
    base_url: str | None = None,
    vendor: str = "",
    http_client: httpx2.AsyncClient | None = None,
) -> Model:
    # Disable hidden SDK retries (default max_retries=2 in AsyncOpenAI burns 13-17s on 429/ConnectionError
    # before PydanticAIAdapter's outer multi-provider failover can switch to a healthy fallback!).
    openai_client = AsyncOpenAI(
        api_key=api_key or "not-needed",
        base_url=base_url or None,
        max_retries=0,
        http_client=http_client,
    )
    provider = OpenAIProvider(openai_client=openai_client)
    if _should_use_openai_responses_model(model_name, base_url=base_url or "", vendor=vendor):
        return OpenAIResponsesModel(model_name, provider=provider)
    return OpenAIChatModel(model_name, provider=provider)


class PydanticAIAdapter(AgentAdapter):
    """Default Pluggable Harness powered by Pydantic AI + Robot MCP Server."""

    harness_id = "pydantic_ai"
    display_name = "Pydantic AI"
    description = "默认 Python 原生 Agent Harness，复用「模型管理」多厂商配置并经 MCP 驱动机械臂。"

    def __init__(
        self,
        *,
        model_router: ModelRouter | None = None,
        secrets: SecretStore | None = None,
        in_process_mcp_server: RobotMcpServer | None = None,
    ) -> None:
        self._model_router = model_router
        self._secrets = secrets
        self._in_process_mcp_server = in_process_mcp_server
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}
        self._cancel_tokens: dict[str, CancellationToken] = {}

    def is_simulation_mode(
        self,
        profile: HarnessProfileConfig | None = None,
        *,
        capability_preference: str = "planning",
    ) -> bool:
        """Return True when no real LLM provider will be selected (zero-API-key simulation mode)."""
        if profile is not None:
            explicit = profile.model.strip()
            if explicit and self._secrets is not None and profile.api_key_ref:
                if self._secrets.get_secret(profile.api_key_ref):
                    return False
        if self._model_router is None:
            return True
        caps = (
            (ModelCapability.CHAT, ModelCapability.INTENT_FAST, ModelCapability.PLANNING)
            if capability_preference == "chat"
            else (ModelCapability.PLANNING, ModelCapability.CHAT)
        )
        for cap in caps:
            for prov in self._model_router._candidate_chain(cap, prefer_local=False):
                health = self._model_router._health.get(prov.provider_id)
                if health is not None and not health.is_available():
                    continue
                if isinstance(prov, MockModelProvider) or prov.config.kind == "mock":
                    if not isinstance(prov, MockModelProvider) or not prov.force_error:
                        break
                    continue
                return False
        return True

    def _resolve_model_candidates(
        self,
        profile: HarnessProfileConfig,
        context: AgentContextBundle,
        *,
        wait_for_completion: bool,
        owned_clients: list[httpx2.AsyncClient],
        capability_preference: str = "planning",
        model_override: str = "",
    ) -> list[tuple[Model, str, str, bool, bool]]:
        """Resolve ordered candidate list: (pydantic_model, label, provider_id, is_real_llm, fallback_used)."""
        candidates: list[tuple[Model, str, str, bool, bool]] = []

        # 1. Explicit profile API key / model override
        explicit_model = (model_override or profile.model).strip()
        if explicit_model and self._secrets is not None and profile.api_key_ref:
            key = self._secrets.get_secret(profile.api_key_ref)
            if key:
                if "claude" in explicit_model.lower():
                    client = httpx2.AsyncClient(
                        timeout=httpx2.Timeout(connect=5.0, read=profile.timeout_sec, write=10.0, pool=4.0)
                    )
                    owned_clients.append(client)
                    anth_client = AsyncAnthropic(api_key=key, max_retries=0, http_client=client)
                    candidates.append(
                        (
                            AnthropicModel(explicit_model, provider=AnthropicProvider(anthropic_client=anth_client)),
                            explicit_model,
                            "profile_override",
                            True,
                            False,
                        )
                    )
                else:
                    client = httpx2.AsyncClient(
                        timeout=httpx2.Timeout(connect=5.0, read=profile.timeout_sec, write=10.0, pool=4.0)
                    )
                    owned_clients.append(client)
                    candidates.append(
                        (
                            _build_openai_model(
                                explicit_model,
                                api_key=key,
                                vendor="openai",
                                http_client=client,
                            ),
                            explicit_model,
                            "profile_override",
                            True,
                            False,
                        )
                    )
                return candidates

        # 2. Reuse healthy active LLM providers from ModelRouter (BYOM, respecting network_online & circuit breaker)
        if self._model_router is not None:
            seen_pids: set[str] = set()
            mock_candidates: list[MockModelProvider] = []
            caps = (
                (ModelCapability.CHAT, ModelCapability.INTENT_FAST, ModelCapability.PLANNING)
                if capability_preference == "chat"
                else (ModelCapability.PLANNING, ModelCapability.CHAT)
            )
            for cap in caps:
                chain = self._model_router._candidate_chain(cap, prefer_local=False)
                # Respect routing priority: stop collecting real providers for this capability
                # once a healthy mock provider has higher routing priority (avoids hijacking a VLM-only provider).
                for prov in chain:
                    health = self._model_router._health.get(prov.provider_id)
                    if health is not None and not health.is_available():
                        continue
                    if isinstance(prov, MockModelProvider) or prov.config.kind == "mock":
                        if isinstance(prov, MockModelProvider) and prov.provider_id not in seen_pids:
                            seen_pids.add(prov.provider_id)
                            mock_candidates.append(prov)
                        if not isinstance(prov, MockModelProvider) or not prov.force_error:
                            break
                        continue
                    if prov.provider_id in seen_pids:
                        continue
                    seen_pids.add(prov.provider_id)
                    pcfg = prov.config
                    model_name = explicit_model or pcfg.model_name
                    api_key = (
                        self._secrets.get_secret(pcfg.api_key_ref)
                        if (self._secrets and pcfg.api_key_ref)
                        else None
                    )
                    if isinstance(prov, RebotAnthropicProvider) and api_key:
                        client = httpx2.AsyncClient(
                            timeout=httpx2.Timeout(connect=3.5, read=pcfg.timeout_sec, write=10.0, pool=4.0)
                        )
                        owned_clients.append(client)
                        anth_client = AsyncAnthropic(
                            api_key=api_key,
                            base_url=pcfg.base_url or None,
                            max_retries=0,
                            http_client=client,
                        )
                        candidates.append(
                            (
                                AnthropicModel(
                                    model_name,
                                    provider=AnthropicProvider(anthropic_client=anth_client),
                                ),
                                f"{pcfg.provider_id}/{model_name}",
                                pcfg.provider_id,
                                True,
                                len(candidates) > 0,
                            )
                        )
                    elif isinstance(prov, OpenAICompatibleProvider):
                        # Short connect timeout (3.5s) ensures dead proxies/endpoints fail fast
                        # and hand over immediately to healthy fallback providers.
                        client = httpx2.AsyncClient(
                            timeout=httpx2.Timeout(connect=3.5, read=pcfg.timeout_sec, write=10.0, pool=4.0)
                        )
                        owned_clients.append(client)
                        candidates.append(
                            (
                                _build_openai_model(
                                    model_name,
                                    api_key=api_key or "not-needed",
                                    base_url=pcfg.base_url or None,
                                    vendor=pcfg.vendor,
                                    http_client=client,
                                ),
                                f"{pcfg.provider_id}/{model_name}",
                                pcfg.provider_id,
                                True,
                                len(candidates) > 0,
                            )
                        )
                    else:
                        # Custom Python BaseModelProvider subclass (e.g., streaming test provider or plugin)
                        candidates.append(
                            (
                                _build_custom_provider_streaming_model(prov, context),
                                f"{pcfg.provider_id}/{model_name}",
                                pcfg.provider_id,
                                True,
                                len(candidates) > 0,
                            )
                        )

            if candidates:
                return candidates

            # 3. Zero-API-key simulation mode: respect mock provider failover & offline degradation
            sim_pid = "offline_deterministic_fallback"
            sim_fallback = False
            for idx, mprov in enumerate(mock_candidates):
                if mprov.force_error:
                    health = self._model_router._health.get(mprov.provider_id)
                    if health is not None:
                        health.record_failure(mprov.force_error)
                    sim_fallback = True
                    continue
                sim_pid = mprov.provider_id
                sim_fallback = sim_fallback or idx > 0
                break
            sim_model = (
                _build_foreground_simulation_model(context)
                if context.role == "foreground"
                else _build_simulation_mcp_model(context, wait_for_completion=wait_for_completion)
            )
            return [
                (
                    sim_model,
                    f"pydantic-ai-sim-mcp/{sim_pid}",
                    sim_pid,
                    False,
                    sim_fallback,
                )
            ]

        # 4. Headless / no ModelRouter simulation fallback running INSIDE real pydantic_ai.Agent + real MCP!
        sim_model = (
            _build_foreground_simulation_model(context)
            if context.role == "foreground"
            else _build_simulation_mcp_model(context, wait_for_completion=wait_for_completion)
        )
        return [
            (
                sim_model,
                "pydantic-ai-sim-mcp",
                "simulation",
                False,
                False,
            )
        ]

    async def health_check(self, profile: HarnessProfileConfig) -> HarnessHealth:
        import pydantic_ai

        real_model = ""
        if self._model_router is not None:
            for cap in (ModelCapability.PLANNING, ModelCapability.CHAT):
                prov = self._model_router.primary_provider(cap, prefer_local=False)
                if prov is not None and prov.config.kind != "mock":
                    real_model = f"{prov.config.provider_id}/{profile.model or prov.config.model_name}"
                    break
        return HarnessHealth(
            harness_id=self.harness_id,
            display_name=self.display_name,
            available=True,
            ready=profile.enabled,
            version=getattr(pydantic_ai, "__version__", "2.x"),
            model=real_model or profile.model or "simulation-mcp-model",
            message=(
                f"就绪（使用已配置模型 {real_model}）"
                if real_model
                else "就绪（当前为仿真零 Key MCP 模式，在「模型管理」启用真实模型即可自动接入）"
            ),
            details={"using_real_llm": bool(real_model)},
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
        owned_clients: list[httpx2.AsyncClient] = []
        cancel_token = CancellationToken()
        self._cancel_tokens[session_id] = cancel_token
        eff_timeout = max(5.0, float(timeout_sec if timeout_sec is not None else profile.timeout_sec))
        eff_max_steps = max(1, int(max_steps)) if max_steps is not None else 25
        usage_limits = UsageLimits(request_limit=eff_max_steps)

        try:
            candidates = self._resolve_model_candidates(
                profile,
                context,
                wait_for_completion=wait_for_completion,
                owned_clients=owned_clients,
                capability_preference=capability_preference,
                model_override=model_override,
            )
            # Prefer live HTTP MCP when server is bound; fall back to in-memory MCP streams in portless tests
            use_http = bool(mcp_url) and (
                self._in_process_mcp_server is None or self._in_process_mcp_server.running_http
            )
            mcp_toolset: AbstractToolset[Any]
            if use_http:
                transport = StreamableHttpTransport(
                    url=mcp_url,
                    headers={"Authorization": f"Bearer {mcp_token}"} if mcp_token else None,
                )
                # Return MCP `isError=True` tool outcomes (e.g., OBJECT_NOT_FOUND / IK_UNREACHABLE)
                # cleanly to the model via `ToolFailed` without burning Pydantic AI's per-tool
                # `ModelRetry` quota (default max_retries=1 would abort the whole Agent loop after 2 misses).
                mcp_toolset = MCPToolset(
                    transport,
                    cache_tools=False,
                    tool_error_behavior="failed",
                )
            else:
                assert self._in_process_mcp_server is not None
                caller = self._in_process_mcp_server.tokens.authenticate_bearer(f"Bearer {mcp_token}")
                if caller is None:
                    caller = CallerContext(
                        caller_id="pydantic_ai",
                        caller_type="harness",
                        scope=LeaseScope.FULL_MOTION,
                        session_id=session_id,
                        trusted_internal=True,
                    )
                mcp_toolset = _InProcessMcpToolset(self._in_process_mcp_server, caller)

            if allowed_tools is not None:
                allow_set = set(allowed_tools)
                mcp_toolset = mcp_toolset.filtered(
                    lambda _ctx, td, _allow=allow_set: td.name in _allow
                )

            all_toolsets: list[AbstractToolset[Any]] = [mcp_toolset]
            if extra_toolsets:
                all_toolsets.extend(extra_toolsets)

            instructions = context.render_system_instructions(include_full_tool_schemas=False)
            user_prompt = context.render_dynamic_turn_context(include_history=True)

            last_err = ""
            last_model_label = candidates[0][1]
            for idx, (model, model_label, provider_id, is_real_llm, initial_fallback) in enumerate(candidates):
                if cancel_token.cancelled:
                    return
                remaining_turn_timeout = max(2.0, eff_timeout - (time.monotonic() - t0))
                has_fallback_next = idx + 1 < len(candidates)
                # Don't let a stalling primary candidate consume the entire turn budget before trying fallback.
                attempt_timeout = (
                    min(remaining_turn_timeout, max(6.0, eff_timeout * 0.45))
                    if has_fallback_next
                    else remaining_turn_timeout
                )
                last_model_label = model_label
                agent = Agent(
                    model=model,
                    instructions=instructions,
                    toolsets=all_toolsets,
                    name="rebot-pydantic-ai",
                )

                emitted_text = ""
                final_text = ""
                emitted_any = False
                ev_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

                async def _producer(
                    _agent: Agent[Any, Any] = agent,
                    _q: asyncio.Queue[tuple[str, Any]] = ev_queue,
                    _timeout: float = attempt_timeout,
                ) -> None:
                    try:
                        async with asyncio.timeout(_timeout):
                            async with _agent.run_stream_events(
                                user_prompt,
                                usage_limits=usage_limits,
                                cancellation_token=cancel_token,
                                timeout=_timeout,
                            ) as event_stream:
                                async for ev in event_stream:
                                    await _q.put(("ev", ev))
                        await _q.put(("done", None))
                    except asyncio.CancelledError:
                        await _q.put(("cancelled", None))
                        raise
                    except BaseException as exc:
                        await _q.put(("err", exc))

                # Isolate producer task in a clean ContextVar context so an outer Agent's
                # deadline can never prematurely cut short this turn's own `attempt_timeout`.
                prod_task = asyncio.create_task(
                    _producer(),
                    name=f"pydantic-ai-{session_id}",
                    context=contextvars.Context(),
                )
                self._active_tasks[session_id] = prod_task
                try:
                    while True:
                        kind, payload = await ev_queue.get()
                        if kind == "done":
                            break
                        if kind == "cancelled":
                            raise asyncio.CancelledError()
                        if kind == "err":
                            raise payload

                        ev = payload
                        if isinstance(ev, PartStartEvent) and isinstance(ev.part, TextPart):
                            first_chunk = ev.part.content
                            if first_chunk:
                                emitted_any = True
                                emitted_text += first_chunk
                                yield AgentStreamEvent(
                                    event_type="text_delta",
                                    harness_id=self.harness_id,
                                    session_id=session_id,
                                    text=first_chunk,
                                )
                        elif isinstance(ev, PartDeltaEvent) and isinstance(ev.delta, TextPartDelta):
                            delta = ev.delta.content_delta
                            if delta:
                                emitted_any = True
                                emitted_text += delta
                                yield AgentStreamEvent(
                                    event_type="text_delta",
                                    harness_id=self.harness_id,
                                    session_id=session_id,
                                    text=delta,
                                )
                        elif isinstance(ev, FunctionToolCallEvent):
                            emitted_any = True
                            args_dict = ev.part.args_as_dict() if hasattr(ev.part, "args_as_dict") else {}
                            yield AgentStreamEvent(
                                event_type="tool_call",
                                harness_id=self.harness_id,
                                session_id=session_id,
                                tool_name=ev.part.tool_name,
                                tool_call_id=ev.part.tool_call_id,
                                tool_args=args_dict if isinstance(args_dict, dict) else {},
                            )
                        elif isinstance(ev, FunctionToolResultEvent):
                            emitted_any = True
                            part = ev.part
                            raw_content = getattr(part, "content", ev.content)
                            content = _extract_tool_return_dict(raw_content)
                            yield AgentStreamEvent(
                                event_type="tool_result",
                                harness_id=self.harness_id,
                                session_id=session_id,
                                tool_name=getattr(part, "tool_name", None),
                                tool_call_id=getattr(part, "tool_call_id", None),
                                tool_result=content,
                            )
                        elif isinstance(ev, AgentRunResultEvent):
                            final_text = str(ev.result.output or "")
                            if final_text and not emitted_text:
                                emitted_any = True
                                emitted_text = final_text
                                yield AgentStreamEvent(
                                    event_type="text_delta",
                                    harness_id=self.harness_id,
                                    session_id=session_id,
                                    text=final_text,
                                )

                    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    if self._model_router is not None and provider_id in self._model_router._health:
                        self._model_router._health[provider_id].record_success(latency_ms)

                    yield AgentStreamEvent(
                        event_type="turn_complete",
                        harness_id=self.harness_id,
                        session_id=session_id,
                        text=final_text or emitted_text,
                        metadata={
                            "model": model_label,
                            "provider_id": provider_id,
                            "fallback_used": initial_fallback or idx > 0,
                            "is_real_llm": is_real_llm,
                            "mcp_transport": "streamable_http" if use_http else "in_memory",
                            "latency_ms": latency_ms,
                        },
                    )
                    return
                except asyncio.CancelledError:
                    if cancel_token.cancelled:
                        return
                    raise
                except TimeoutError as exc:
                    elapsed_s = round(time.monotonic() - t0, 1)
                    last_err = (
                        f"响应超时（已耗时 {elapsed_s:.1f}s / 上限 {attempt_timeout:.0f}s），已自动停止。"
                    )
                    if self._model_router is not None and provider_id in self._model_router._health:
                        self._model_router._health[provider_id].record_failure(last_err)
                    logger.warning(
                        "PydanticAIAdapter candidate '%s' timed out after %.1fs (limit=%.1fs, exc=%s: %s)",
                        model_label,
                        elapsed_s,
                        attempt_timeout,
                        type(exc).__name__,
                        exc,
                    )
                    if emitted_any or idx + 1 >= len(candidates) or (time.monotonic() - t0) >= eff_timeout:
                        break
                except UsageLimitExceeded:
                    last_err = f"执行达到单轮步数上限（{eff_max_steps} 步），已自动停止。"
                    logger.warning(
                        "PydanticAIAdapter candidate '%s' hit request_limit=%d", model_label, eff_max_steps
                    )
                    break
                except Exception as exc:
                    if cancel_token.cancelled:
                        return
                    safe_err = self._secrets.redact_text(str(exc)) if self._secrets else str(exc)
                    last_err = safe_err
                    if self._model_router is not None and provider_id in self._model_router._health:
                        self._model_router._health[provider_id].record_failure(safe_err)
                    logger.warning("PydanticAIAdapter candidate '%s' failed: %s", model_label, safe_err)
                    # Never blindly fail over if physical tool calls or text already started streaming
                    if emitted_any or idx + 1 >= len(candidates):
                        break
                finally:
                    if self._active_tasks.get(session_id) is prod_task:
                        self._active_tasks.pop(session_id, None)
                    if not prod_task.done():
                        cancel_token.cancel()
                        prod_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await prod_task

            yield AgentStreamEvent(
                event_type="error",
                harness_id=self.harness_id,
                session_id=session_id,
                text=f"Pydantic AI 执行失败：{last_err}",
                metadata={"model": last_model_label, "error": last_err},
            )
        finally:
            if self._cancel_tokens.get(session_id) is cancel_token:
                self._cancel_tokens.pop(session_id, None)
            for client in owned_clients:
                with contextlib.suppress(Exception):
                    await client.aclose()

    async def interrupt(self, session_id: str) -> None:
        tok = self._cancel_tokens.pop(session_id, None)
        if tok is not None:
            with contextlib.suppress(Exception):
                tok.cancel()
        task = self._active_tasks.pop(session_id, None)
        if task is not None and not task.done():
            task.cancel()

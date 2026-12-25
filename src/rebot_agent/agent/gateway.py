"""AgentGateway: session routing, pluggable Harness switching, ControlLease handoff,
local fast soft-stop/E-stop interception, and whitelisted EventWakeupDispatcher.

Works identically in TWO decoupled topologies:
1. In-process: directly wired to local `(RobotRuntime, RobotMcpServer)` (for `run`, `serve`, tests)
2. Cross-process: connected ONLY via `RobotMcpClient` to a standalone `rebot-agent mcp-server` process!
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import yaml

from rebot_agent.agent.adapters.claude_code_adapter import ClaudeCodeAdapter
from rebot_agent.agent.adapters.codex_adapter import CodexAdapter
from rebot_agent.agent.adapters.external_bridge_adapter import ExternalBridgeAdapter
from rebot_agent.agent.adapters.pydantic_ai_adapter import PydanticAIAdapter
from rebot_agent.agent.base_adapter import HarnessRegistry
from rebot_agent.agent.models import AgentStreamEvent, AgentTurnResult, match_tool_call_entry
from rebot_agent.agent.subagent import ForegroundSubagentToolset, SubagentManager
from rebot_agent.agent.teaching_language import _infer_teach_goal_from_utterance
from rebot_agent.context.builder import ContextBuilder
from rebot_agent.context.models import AgentContextBundle
from rebot_agent.core.config import AgentConfig, HarnessProfileConfig
from rebot_agent.core.event_bus import Event, EventBus
from rebot_agent.core.secrets import SecretStore
from rebot_agent.core.stop_keywords import classify_stop_intent
from rebot_agent.executor.engine import TaskState
from rebot_agent.intent.conversation import ConversationManager
from rebot_agent.intent.schemas import ConversationTurn, PendingClarification
from rebot_agent.mcp_server.client import RobotMcpClient
from rebot_agent.mcp_server.server import RobotMcpServer
from rebot_agent.models.router import ModelRouter
from rebot_agent.robot_runtime.capabilities.discovery import extensions
from rebot_agent.robot_runtime.lease import LeaseScope
from rebot_agent.robot_runtime.runtime import RobotRuntime

logger = logging.getLogger("rebot_agent.agent.gateway")

_CONFIRM_YES = ("确认", "好的", "可以", "执行", "是的", "行", "ok", "yes", "confirm")
_CONFIRM_NO = ("不要", "算了", "拒绝", "不执行", "取消", "no", "deny")

StreamEventCallback = Callable[[AgentStreamEvent], Awaitable[None] | None]


class AgentGateway:
    """Central Harness-agnostic gateway uniting Channels, ContextBuilder, Harnesses & Robot MCP."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        context_builder: ContextBuilder,
        conversations: ConversationManager,
        data_dir: Path,
        secrets: SecretStore | None = None,
        event_bus: EventBus | None = None,
        model_router: ModelRouter | None = None,
        robot_runtime: RobotRuntime | None = None,
        mcp_server: RobotMcpServer | None = None,
        mcp_client: RobotMcpClient | None = None,
        registry: HarnessRegistry | None = None,
    ) -> None:
        self._config = config.model_copy(deep=True)
        self._context_builder = context_builder
        self._conversations = conversations
        self._data_dir = data_dir
        self._custom_agent_file = data_dir / "agent_custom.yaml"
        self._secrets = secrets
        self._event_bus = event_bus
        self._model_router = model_router
        self._robot_runtime = robot_runtime
        self._mcp_server = mcp_server
        self._mcp_client = mcp_client

        sandbox_root = Path(config.sandbox_dir)
        if not sandbox_root.is_absolute():
            if config.sandbox_dir.startswith("data/"):
                sandbox_root = data_dir / config.sandbox_dir[len("data/") :]
            else:
                sandbox_root = data_dir / "agent_sandboxes"
        self._sandbox_root = sandbox_root
        self._sandbox_root.mkdir(parents=True, exist_ok=True)

        self.registry = registry or HarnessRegistry()
        if not self.registry.list_ids():
            self._register_default_adapters()

        self._session_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._session_generations: dict[str, int] = defaultdict(int)
        self._loaded_skills_by_session: dict[str, list[str]] = defaultdict(list)

        # Layer-2 single-active Execution Subagent manager
        self.subagents = SubagentManager(self)

        # Active Harness lease + MCP session token
        self._active_lease_epoch: int | None = None
        self._active_mcp_token: str = ""
        self._wakeup_unsub: Callable[[], None] | None = None
        self._remote_event_task: asyncio.Task[None] | None = None
        self._started = False

    def is_worker_simulation_mode(self) -> bool:
        """Return True when Layer-2 worker harness uses zero-API-key deterministic simulation."""
        if self._config.active_harness != "pydantic_ai":
            return False
        adapter = self.registry.get("pydantic_ai")
        if not isinstance(adapter, PydanticAIAdapter):
            return False
        return adapter.is_simulation_mode(
            self._get_profile("pydantic_ai"), capability_preference="planning"
        )

    def _register_default_adapters(self) -> None:
        self.registry.register(
            PydanticAIAdapter(
                model_router=self._model_router,
                secrets=self._secrets,
                in_process_mcp_server=self._mcp_server,
            )
        )
        self.registry.register(
            ClaudeCodeAdapter(sandbox_root=self._sandbox_root, secrets=self._secrets)
        )
        self.registry.register(
            CodexAdapter(sandbox_root=self._sandbox_root, secrets=self._secrets)
        )
        self.registry.register(ExternalBridgeAdapter(secrets=self._secrets))

    @property
    def config(self) -> AgentConfig:
        return self._config.model_copy(deep=True)

    @property
    def active_harness_id(self) -> str:
        return self._config.active_harness

    @property
    def active_mcp_token(self) -> str:
        return self._active_mcp_token

    @property
    def active_lease_epoch(self) -> int | None:
        return self._active_lease_epoch

    def current_mcp_url(self) -> str:
        if self._mcp_client is not None:
            return self._mcp_client.mcp_url
        if self._mcp_server is not None:
            return self._mcp_server.mcp_url
        return ""

    # --- Lifecycle & Persistence ---

    async def start(self) -> None:
        if self._started:
            return
        self.load_persisted_config()
        await self._acquire_lease_for_active_harness(reason="gateway_startup")
        if self._event_bus is not None:
            self._wakeup_unsub = self._event_bus.subscribe("task.*", self._on_local_event)
        elif self._mcp_client is not None:
            self._remote_event_task = asyncio.create_task(
                self._remote_event_wakeup_loop(), name="gateway-remote-events"
            )
        self._started = True

    async def stop(self) -> None:
        if not self._started:
            return
        if self._wakeup_unsub is not None:
            with contextlib.suppress(Exception):
                self._wakeup_unsub()
            self._wakeup_unsub = None
        if self._remote_event_task is not None:
            self._remote_event_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._remote_event_task
            self._remote_event_task = None
        for sid in list(self._session_locks.keys()):
            await self.interrupt_session(sid, reason="gateway_stopping")
        await self.subagents.cancel(reason="gateway_stopping", stop_robot=False)
        self._started = False

    def load_persisted_config(self) -> AgentConfig | None:
        if not self._custom_agent_file.exists():
            return None
        try:
            raw = yaml.safe_load(self._custom_agent_file.read_text(encoding="utf-8")) or {}
            loaded = AgentConfig.model_validate(raw)
            if self.registry.get(loaded.active_harness) is not None:
                self._config = loaded
                logger.info("Loaded persisted agent config (active_harness=%s)", loaded.active_harness)
                return loaded
        except Exception as exc:
            logger.warning("Failed to load persisted agent config: %s", exc)
        return None

    def save_config(self) -> None:
        self._custom_agent_file.parent.mkdir(parents=True, exist_ok=True)
        self._custom_agent_file.write_text(
            yaml.safe_dump(self._config.model_dump(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def _get_profile(self, harness_id: str) -> HarnessProfileConfig:
        return self._config.harnesses.get(harness_id) or HarnessProfileConfig()

    async def _acquire_lease_for_active_harness(self, *, reason: str) -> None:
        hid = self._config.active_harness
        holder_type = "external_mcp" if hid == "external_mcp" else "harness"
        if self._robot_runtime is not None and self._mcp_server is not None:
            # Revoke previous internal tokens for old holders
            lease = self._robot_runtime.leases.acquire(
                hid,
                holder_type=holder_type,
                scope=LeaseScope.FULL_MOTION,
                reason=reason,
            )
            raw_tok, _ = self._mcp_server.tokens.issue_ephemeral_token(
                caller_id=hid,
                caller_type=holder_type,
                scope=LeaseScope.FULL_MOTION,
                lease_epoch=lease.epoch,
                trusted_internal=False,
            )
            self._active_lease_epoch = lease.epoch
            self._active_mcp_token = raw_tok
        elif self._mcp_client is not None:
            try:
                res = await self._mcp_client.acquire_lease(
                    holder_id=hid,
                    holder_type=holder_type,
                    scope=LeaseScope.FULL_MOTION.value,
                    reason=reason,
                )
                self._active_lease_epoch = int((res.get("lease") or {}).get("epoch", 0)) or None
                self._active_mcp_token = str(res.get("mcp_token") or "")
            except Exception as exc:
                logger.warning("Failed to acquire remote control lease: %s", exc)

    # --- Safe 5-Step Harness Hot-Switching ---

    async def switch_harness(
        self,
        harness_id: str,
        *,
        task_policy: str = "cancel_active",  # cancel_active | keep_running
        reason: str = "operator_switch",
    ) -> dict[str, Any]:
        """Safely switch active Agent Harness with ControlLease epoch fencing and task handoff."""
        adapter = self.registry.get(harness_id)
        if adapter is None:
            raise ValueError(
                f"Unknown harness '{harness_id}'. Available: {self.registry.list_ids()}"
            )
        profile = self._get_profile(harness_id)
        if not profile.enabled:
            raise ValueError(f"Harness '{harness_id}' is disabled.")

        prev_id = self._config.active_harness
        prev_adapter = self.registry.get(prev_id)

        # Step 1: Interrupt in-flight LLM turns & advance all session generations
        for sid in list(self._session_generations.keys()):
            self._session_generations[sid] += 1
            if prev_adapter is not None:
                with contextlib.suppress(Exception):
                    await prev_adapter.interrupt(sid)

        # Step 2: Handle running Subagent & robot tasks deterministically (never blindly replay!)
        stopped_tasks: list[str] = []
        if task_policy == "cancel_active":
            await self.subagents.cancel(
                reason=f"Agent harness switched ({prev_id} -> {harness_id})",
                stop_robot=False,
            )
            stop_res = await self.trigger_local_soft_stop(
                reason=f"Agent harness switched ({prev_id} -> {harness_id})"
            )
            stopped_tasks = list(stop_res.get("stopped_task_ids") or [])

        # Step 3: Switch active harness & acquire new exclusive ControlLease (revokes old epoch!)
        self._config.active_harness = harness_id
        await self._acquire_lease_for_active_harness(reason=f"{reason}: {prev_id}->{harness_id}")

        # Step 4: Persist config (metadata only; zero plaintext secrets)
        self.save_config()

        if self._event_bus is not None:
            await self._event_bus.publish(
                "agent.harness_switched",
                {
                    "previous_harness": prev_id,
                    "active_harness": harness_id,
                    "lease_epoch": self._active_lease_epoch,
                    "stopped_tasks": stopped_tasks,
                    "task_policy": task_policy,
                },
                source="agent_gateway",
                priority=70,
            )

        return {
            "ok": True,
            "previous_harness": prev_id,
            "active_harness": harness_id,
            "lease_epoch": self._active_lease_epoch,
            "stopped_tasks": stopped_tasks,
            "health": (await adapter.health_check(profile)).model_dump(),
        }

    def update_config(
        self,
        *,
        updates: dict[str, Any] | None = None,
        harness_updates: dict[str, dict[str, Any]] | None = None,
        harness_api_keys: dict[str, str] | None = None,
    ) -> AgentConfig:
        """Update AgentGateway & per-Harness profiles (encrypting any API keys via SecretStore)."""
        merged = self._config.model_dump()
        if updates:
            for key in (
                "dual_loop_enabled",
                "foreground_model",
                "foreground_max_steps",
                "foreground_timeout_sec",
                "subagent_default_max_steps",
                "subagent_default_timeout_sec",
                "prefer_plan_for_multi_step",
                "local_fast_stop_enabled",
                "wakeup_on_replan",
                "wakeup_on_task_failure",
                "max_history_turns",
            ):
                if key in updates and updates[key] is not None:
                    merged[key] = updates[key]

        harnesses = dict(merged.get("harnesses") or {})
        for hid, patch in (harness_updates or {}).items():
            cur = dict(harnesses.get(hid) or HarnessProfileConfig().model_dump())
            for k, v in patch.items():
                if v is not None and k != "api_key":
                    cur[k] = v
            harnesses[hid] = cur

        for hid, raw_key in (harness_api_keys or {}).items():
            if raw_key and raw_key.strip() and self._secrets is not None:
                cur = dict(harnesses.get(hid) or HarnessProfileConfig().model_dump())
                key_ref = str(cur.get("api_key_ref") or f"HARNESS_KEY_{hid.upper()}")
                self._secrets.set_secret(key_ref, raw_key.strip())
                cur["api_key_ref"] = key_ref
                harnesses[hid] = cur

        merged["harnesses"] = harnesses
        self._config = AgentConfig.model_validate(merged)
        self.save_config()
        return self.config

    async def status_snapshot(self) -> dict[str, Any]:
        harnesses_info: list[dict[str, Any]] = []
        for adapter in self.registry.list_adapters():
            prof = self._get_profile(adapter.harness_id)
            health = await adapter.health_check(prof)
            key_ref = prof.api_key_ref
            harnesses_info.append(
                {
                    "harness_id": adapter.harness_id,
                    "display_name": adapter.display_name,
                    "description": adapter.description,
                    "active": adapter.harness_id == self._config.active_harness,
                    "profile": prof.model_dump(),
                    "has_api_key": bool(self._secrets and key_ref and self._secrets.has_secret(key_ref)),
                    "api_key_masked": (
                        self._secrets.get_masked(key_ref) if (self._secrets and key_ref) else ""
                    ),
                    "health": health.model_dump(),
                    "capabilities": adapter.capabilities(),
                }
            )
        lease_snap = (
            self._robot_runtime.leases.snapshot()
            if self._robot_runtime is not None
            else {"current_epoch": self._active_lease_epoch, "active_lease": None}
        )
        return {
            "active_harness": self._config.active_harness,
            "dual_loop_enabled": self._config.dual_loop_enabled,
            "foreground_model": self._config.foreground_model,
            "config": self._config.model_dump(),
            "mcp_url": self.current_mcp_url(),
            "lease": lease_snap,
            "harnesses": harnesses_info,
            "subagent": self.subagents.status_snapshot(),
        }

    async def preview_context(
        self,
        *,
        session_id: str = "default",
        channel: str = "web",
        user_text: str = "",
    ) -> dict[str, Any]:
        use_dual = self._config.dual_loop_enabled
        bundle = await self._context_builder.build(
            session_id=session_id,
            user_text=user_text,
            channel=channel,
            loaded_skills=self._loaded_skills_by_session.get(session_id, []),
            exclude_latest_user_turn=False,
            role="foreground" if use_dual else "default",
            subagent_snapshot=self.subagents.context_snapshot() if use_dual else None,
        )
        return bundle.to_preview_dict()

    # --- Local Fast-Path Stops & Interruption (Zero LLM Latency) ---

    async def interrupt_session(
        self,
        session_id: str,
        *,
        reason: str = "",
        include_subagent: bool = True,
    ) -> None:
        self._session_generations[session_id] += 1
        for hid in {self._config.active_harness, "pydantic_ai"}:
            adapter = self.registry.get(hid)
            if adapter is not None:
                with contextlib.suppress(Exception):
                    await adapter.interrupt(session_id)
        if include_subagent:
            with contextlib.suppress(Exception):
                await self.subagents.cancel(reason=reason or "session_interrupted", stop_robot=False)

    async def trigger_local_soft_stop(self, *, reason: str = "User soft stop") -> dict[str, Any]:
        if self._robot_runtime is not None:
            stopped = await self._robot_runtime.soft_stop_all(reason=reason)
            return {
                "ok": True,
                "stopped_task_ids": [t.task_id for t in stopped],
                "stopped_tasks": [t.model_dump() for t in stopped],
                "safety": self._robot_runtime.safety.status_snapshot(),
            }
        if self._mcp_client is not None:
            return await self._mcp_client.soft_stop_all(reason=reason)
        return {"ok": True, "stopped_task_ids": []}

    async def trigger_emergency_stop(self, *, source: str, reason: str) -> dict[str, Any]:
        if self._robot_runtime is not None:
            incident = self._robot_runtime.safety.trigger_estop(source, reason)
            return {
                "ok": True,
                "incident": incident.model_dump(),
                "safety": self._robot_runtime.safety.status_snapshot(),
            }
        if self._mcp_client is not None:
            return await self._mcp_client.trigger_estop(source=source, reason=reason)
        return {"ok": False, "error": "No robot runtime connected."}

    async def get_teaching_status(self) -> dict[str, Any]:
        if self._robot_runtime is not None:
            return self._robot_runtime.teaching.status_snapshot()
        if self._mcp_client is not None:
            try:
                return await self._mcp_client.get_teaching_status()
            except Exception as exc:
                logger.debug("Failed to fetch remote teaching status: %s", exc)
        return {"active": False, "state": "IDLE"}

    async def invoke_teaching_action(
        self,
        payload: dict[str, Any],
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute a kinesthetic teaching control action locally or via cross-process MCP control plane."""
        action = str(payload.get("action") or "status").strip().lower()
        if action == "start":
            # Ensure no autonomous background Subagent competes with human drag-teaching
            await self.subagents.cancel(reason="entering_teach_mode", stop_robot=True)
            if session_id:
                self._conversations.set_pending(session_id, None)
        if self._robot_runtime is not None:
            res = await self._robot_runtime.call_tool("teach_skill", dict(payload))
            data = dict(res.data) if isinstance(res.data, dict) else {}
            data.setdefault("ok", res.ok)
            data.setdefault("message", res.message)
            return data
        if self._mcp_client is not None:
            return await self._mcp_client.invoke_teaching_action(dict(payload))
        return {"ok": False, "message": "未连接机械臂运行时，无法控制示教模式。"}

    async def get_drag_mode_status(self) -> dict[str, Any]:
        if self._robot_runtime is not None:
            res = await self._robot_runtime.call_tool("drag_mode", {"action": "status"})
            if isinstance(res.data, dict):
                return dict(res.data)
            return {"active": False, "paused": False, "timeout_sec": None}
        if self._mcp_client is not None:
            try:
                out = await self._mcp_client.call_tool("drag_mode", {"action": "status"})
                data = out.get("data") if isinstance(out, dict) else None
                if isinstance(data, dict):
                    return dict(data)
            except Exception as exc:
                logger.debug("Failed to fetch remote drag_mode status: %s", exc)
        return {"active": False, "paused": False, "timeout_sec": None}

    async def invoke_drag_mode_action(
        self,
        payload: dict[str, Any],
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute an unlimited free-drag / zero-gravity mode action locally or over MCP."""
        action = str(payload.get("action") or "status").strip().lower()
        if action == "enter":
            await self.subagents.cancel(reason="entering_free_drag_mode", stop_robot=True)
            if session_id:
                self._conversations.set_pending(session_id, None)
        if self._robot_runtime is not None:
            res = await self._robot_runtime.call_tool("drag_mode", dict(payload))
            data = dict(res.data) if isinstance(res.data, dict) else {}
            data.setdefault("ok", res.ok)
            data.setdefault("message", res.message)
            return data
        if self._mcp_client is not None:
            out = await self._mcp_client.call_tool("drag_mode", dict(payload))
            data = dict(out.get("data")) if isinstance(out, dict) and isinstance(out.get("data"), dict) else {}
            data.setdefault("ok", bool(out.get("ok")) if isinstance(out, dict) else False)
            data.setdefault("message", str(out.get("message") or "") if isinstance(out, dict) else "")
            return data
        return {"ok": False, "message": "未连接机械臂运行时，无法控制自由拖拽/零重力模式。"}

    async def invoke_landmark_action(
        self,
        payload: dict[str, Any],
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute a zero-motion skill-scoped spatial landmark action locally or over MCP."""
        _ = session_id
        if self._robot_runtime is not None:
            res = await self._robot_runtime.call_tool("landmark_manage", dict(payload))
            data = dict(res.data) if isinstance(res.data, dict) else {}
            data.setdefault("ok", res.ok)
            data.setdefault("message", res.message)
            return data
        if self._mcp_client is not None:
            out = await self._mcp_client.call_tool("landmark_manage", dict(payload))
            data = dict(out.get("data")) if isinstance(out, dict) and isinstance(out.get("data"), dict) else {}
            data.setdefault("ok", bool(out.get("ok")) if isinstance(out, dict) else False)
            data.setdefault("message", str(out.get("message") or "") if isinstance(out, dict) else "")
            return data
        return {"ok": False, "message": "未连接机械臂运行时，无法记录空间地标。"}

    # --- Main Unified Turn Processing (AgentChannelTarget compatible) ---

    async def handle_turn(
        self,
        text: str,
        *,
        session_id: str = "default",
        channel: str = "web",
        utterance_id: str | None = None,
        doa_deg: int | None = None,
        auto_confirm: bool = False,
        wait_for_completion: bool = False,
        system_event: dict[str, Any] | None = None,
        on_event: StreamEventCallback | None = None,
        on_reply_delta: Callable[[str], Any] | None = None,
    ) -> AgentTurnResult:
        """Process a user instruction (or system wakeup event) through ContextBuilder + active Harness."""
        t0 = time.monotonic()
        clean = text.strip()
        low = clean.lower()

        async def _emit(ev: AgentStreamEvent) -> None:
            if on_event is not None:
                res = on_event(ev)
                if inspect.isawaitable(res):
                    await res
            if ev.event_type == "text_delta" and ev.text and on_reply_delta is not None:
                res2 = on_reply_delta(ev.text)
                if inspect.isawaitable(res2):
                    await res2

        if clean and system_event is None:
            self._conversations.add_turn(
                session_id,
                ConversationTurn(role="user", text=clean, modality=channel),
            )

        # 1. Highest-priority local bypass: Emergency Stop & Soft Stop (NEVER wait for LLM!)
        pending = self._conversations.get_pending(session_id)
        teaching_snap = await self.get_teaching_status() if system_event is None else {"active": False}
        teach_active = bool(teaching_snap.get("active"))
        drag_snap = (
            await self.get_drag_mode_status()
            if (system_event is None and not teach_active)
            else {"active": False, "paused": False}
        )
        drag_active = bool(drag_snap.get("active"))
        if self._config.local_fast_stop_enabled and system_event is None and clean:
            stop_kind = classify_stop_intent(
                clean,
                pending_confirm=bool(pending and pending.missing_slot == "confirm_task"),
                teach_mode=teach_active or drag_active,
            )
            if stop_kind == "estop":
                await self.interrupt_session(session_id, reason="emergency_stop", include_subagent=True)
                await self.trigger_emergency_stop(source=f"{channel}_stop", reason=f"用户急停指令: {clean}")
                self._conversations.set_pending(session_id, None)
                reply = "已立即触发紧急停止并锁定运动，请现场检查安全后由人工复位。"
                await _emit(AgentStreamEvent(event_type="text_delta", harness_id="local_safety", session_id=session_id, text=reply))
                return self._finalize_turn(
                    session_id=session_id,
                    channel=channel,
                    user_text=clean,
                    harness_id="local_safety",
                    reply=reply,
                    control_mode="local_stop",
                    intent={"intent_type": "STOP_CANCEL", "route_source": "local_estop"},
                    started_mono=t0,
                )

            if stop_kind == "soft_stop":
                if teach_active:
                    # During kinesthetic teaching, standalone "停/别动" safely locks current pose instead of discarding
                    pause_res = await self.invoke_teaching_action({"action": "pause"}, session_id=session_id)
                    reply = str(
                        pause_res.get("message")
                        or "已帮你先锁住当前位置，说「继续」可恢复拖动，或说「教完了」保存技能。"
                    )
                    await _emit(AgentStreamEvent(event_type="text_delta", harness_id="local_safety", session_id=session_id, text=reply))
                    return self._finalize_turn(
                        session_id=session_id,
                        channel=channel,
                        user_text=clean,
                        harness_id="local_safety",
                        reply=reply,
                        control_mode="teaching",
                        intent={"intent_type": "TEACHING_PAUSE", "route_source": "local_teach_pause"},
                        started_mono=t0,
                    )
                if drag_active:
                    pause_res = await self.invoke_drag_mode_action({"action": "pause"}, session_id=session_id)
                    reply = str(
                        pause_res.get("message")
                        or "已原地锁稳当前姿态，说「继续拖拽」恢复零重力，或「退出拖拽模式」恢复正常控制。"
                    )
                    await _emit(AgentStreamEvent(event_type="text_delta", harness_id="local_safety", session_id=session_id, text=reply))
                    return self._finalize_turn(
                        session_id=session_id,
                        channel=channel,
                        user_text=clean,
                        harness_id="local_safety",
                        reply=reply,
                        control_mode="drag_mode",
                        intent={"intent_type": "DRAG_PAUSE", "route_source": "local_drag_pause"},
                        started_mono=t0,
                    )
                sub_res = await self.subagents.cancel(
                    reason=f"用户指令中断: {clean}",
                    stop_robot=False,
                )
                await self.interrupt_session(session_id, reason="user_soft_stop", include_subagent=False)
                self._conversations.set_pending(session_id, None)
                stop_res = await self.trigger_local_soft_stop(reason=f"用户指令中断: {clean}")
                stopped_ids = stop_res.get("stopped_task_ids") or []
                stopped_tasks = stop_res.get("stopped_tasks") or []
                cancelled_sub = bool(sub_res.get("cancelled"))
                if stopped_ids:
                    reply = f"已停止当前 {len(stopped_ids)} 个运行中的任务并完成停稳确认。"
                elif cancelled_sub:
                    reply = "已中止当前后台执行任务并完成停稳确认。"
                else:
                    reply = "当前没有正在执行的任务，机械臂处于待机状态。"
                await _emit(AgentStreamEvent(event_type="text_delta", harness_id="local_safety", session_id=session_id, text=reply))
                return self._finalize_turn(
                    session_id=session_id,
                    channel=channel,
                    user_text=clean,
                    harness_id="local_safety",
                    reply=reply,
                    control_mode="local_stop",
                    task_id=stopped_ids[0] if stopped_ids else None,
                    task=stopped_tasks[0] if stopped_tasks else None,
                    subagent_job_id=sub_res.get("job_id") if cancelled_sub else None,
                    subagent=sub_res.get("job") if cancelled_sub else None,
                    intent={"intent_type": "STOP_CANCEL", "route_source": "local_soft_stop"},
                    started_mono=t0,
                )

        if system_event is None and clean:
            for hook in sorted(extensions("turn"), key=lambda h: h.priority):
                if hook.during_teaching != teach_active:
                    continue
                if self._robot_runtime:
                    entry = self._robot_runtime.tool_registry.get(hook.tool_name)
                    if not entry or not entry.spec.enabled:
                        continue
                response = await hook.handle(
                    self, clean, session_id=session_id, channel=channel, teaching_snap=teaching_snap,
                    drag_snap=drag_snap, started_mono=t0, emit_fn=_emit,
                )
                if response is not None:
                    return response

        # 2. Fast confirmation resolution for pending high-risk task
        if pending is not None and pending.missing_slot == "confirm_task" and pending.task_id and system_event is None:
            approved: bool | None = None
            if any(k in low for k in _CONFIRM_YES):
                approved = True
            elif any(k in low for k in _CONFIRM_NO):
                approved = False
            if approved is not None:
                self._conversations.set_pending(session_id, None)
                task_dump = await self._confirm_pending_task(
                    pending.task_id, approved=approved, wait_for_completion=wait_for_completion
                )
                goal = str((task_dump or {}).get("goal") or pending.original_text)
                reply = (
                    f"已确认并完成任务：{goal}。"
                    if approved and (task_dump or {}).get("state") == TaskState.SUCCEEDED.value
                    else (
                        f"已确认并开始执行任务：{goal}。"
                        if approved
                        else f"已取消该高风险任务：{goal}。"
                    )
                )
                await _emit(AgentStreamEvent(event_type="text_delta", harness_id=self._config.active_harness, session_id=session_id, text=reply))
                return self._finalize_turn(
                    session_id=session_id,
                    channel=channel,
                    user_text=clean,
                    harness_id=self._config.active_harness,
                    reply=reply,
                    control_mode="confirmation",
                    task_id=pending.task_id,
                    task=task_dump,
                    intent={"intent_type": "CONFIRMATION_REPLY", "confirmed": approved},
                    started_mono=t0,
                )

        # 3. Serialize per-session foreground turns with generation fencing & active preemption
        my_gen = self._session_generations[session_id] + 1
        self._session_generations[session_id] = my_gen
        sess_lock = self._session_locks[session_id]
        if sess_lock.locked():
            # Actively interrupt a stalled previous foreground turn (never killing background Subagent!)
            for hid in {self._config.active_harness, "pydantic_ai"}:
                adp = self.registry.get(hid)
                if adp is not None:
                    with contextlib.suppress(Exception):
                        await adp.interrupt(session_id)

        async with sess_lock:
            if self._session_generations[session_id] != my_gen:
                return AgentTurnResult(
                    session_id=session_id,
                    harness_id=self._config.active_harness,
                    reply="",
                    trace={"superseded": True},
                )

            if not self._active_mcp_token:
                await self._acquire_lease_for_active_harness(reason="turn_bootstrap")

            use_dual = bool(
                self._config.dual_loop_enabled
                and system_event is None
                and self.registry.get("pydantic_ai") is not None
            )

            if use_dual:
                harness_id = "pydantic_ai"
                adapter = self.registry.get("pydantic_ai")
                assert adapter is not None
                profile = self._get_profile("pydantic_ai")
                fg_tracker: dict[str, Any] = {}
                fg_toolset = ForegroundSubagentToolset(
                    self.subagents,
                    parent_session_id=session_id,
                    channel=channel,
                    utterance_id=utterance_id,
                    doa_deg=doa_deg,
                    auto_confirm=auto_confirm,
                    wait_for_completion=wait_for_completion,
                    tracker=fg_tracker,
                )
                context: AgentContextBundle = await self._context_builder.build(
                    session_id=session_id,
                    user_text=clean,
                    channel=channel,
                    utterance_id=utterance_id,
                    doa_deg=doa_deg,
                    system_event=system_event,
                    loaded_skills=self._loaded_skills_by_session.get(session_id, []),
                    exclude_latest_user_turn=True,
                    role="foreground",
                    subagent_snapshot=self.subagents.context_snapshot(),
                )
                stream_iter = adapter.stream_turn(
                    session_id=session_id,
                    context=context,
                    profile=profile,
                    mcp_url=self.current_mcp_url(),
                    mcp_token=self._active_mcp_token,
                    wait_for_completion=wait_for_completion,
                    auto_confirm=auto_confirm,
                    max_steps=self._config.foreground_max_steps,
                    timeout_sec=self._config.foreground_timeout_sec,
                    allowed_tools={
                        spec["name"] for spec in context.tool_definitions if spec.get("foreground_allowed")
                    },
                    extra_toolsets=[fg_toolset, *[
                        hook.Toolset(self, session_id=session_id, tracker=fg_tracker)
                        for hook in extensions("foreground")
                        if context.tool_metadata(hook.public_name)
                    ]],
                    capability_preference="chat",
                    model_override=self._config.foreground_model,
                )
            else:
                fg_tracker = {}
                harness_id = self._config.active_harness
                adapter = self.registry.get(harness_id)
                if adapter is None:
                    raise RuntimeError(f"Active harness '{harness_id}' is not registered.")
                profile = self._get_profile(harness_id)

                # Build fresh 6-section AgentContextBundle
                context = await self._context_builder.build(
                    session_id=session_id,
                    user_text=clean,
                    channel=channel,
                    utterance_id=utterance_id,
                    doa_deg=doa_deg,
                    system_event=system_event,
                    loaded_skills=self._loaded_skills_by_session.get(session_id, []),
                    exclude_latest_user_turn=True,
                )
                stream_iter = adapter.stream_turn(
                    session_id=session_id,
                    context=context,
                    profile=profile,
                    mcp_url=self.current_mcp_url(),
                    mcp_token=self._active_mcp_token,
                    wait_for_completion=wait_for_completion,
                    auto_confirm=auto_confirm,
                    max_steps=self._config.subagent_default_max_steps,
                    timeout_sec=profile.timeout_sec,
                    capability_preference="planning",
                )

            reply_parts: list[str] = []
            reply_streamed = False
            tool_calls: list[dict[str, Any]] = []
            last_task_id: str | None = None
            subagent_job_id: str | None = None
            subagent_dump: dict[str, Any] | None = None
            needs_confirmation = False
            confirmation_prompt = ""
            needs_clarification = False
            control_mode = "chat"
            adapter_meta: dict[str, Any] = {}
            first_token_ms: float | None = None

            async for ev in stream_iter:
                if self._session_generations[session_id] != my_gen:
                    break

                if ev.event_type == "text_delta" and ev.text:
                    if first_token_ms is None:
                        first_token_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    reply_parts.append(ev.text)
                    reply_streamed = True
                elif ev.event_type == "tool_call":
                    tool_calls.append(
                        {
                            "tool_call_id": ev.tool_call_id,
                            "tool_name": ev.tool_name,
                            "args": ev.tool_args,
                            "result": None,
                        }
                    )
                    mode = context.control_mode(ev.tool_name, ev.tool_args)
                    if mode and mode != "load_skill":
                        control_mode = mode
                    elif control_mode == "chat":
                        control_mode = "direct_tool"
                elif ev.event_type == "tool_result":
                    res_dict = ev.tool_result or {}
                    matched_tc = match_tool_call_entry(
                        tool_calls,
                        tool_call_id=ev.tool_call_id,
                        tool_name=ev.tool_name,
                        get_id=lambda tc: str(tc.get("tool_call_id") or ""),
                        get_name=lambda tc: str(tc.get("tool_name") or ""),
                        is_pending=lambda tc: tc.get("result") is None,
                    )
                    if matched_tc is not None:
                        matched_tc["result"] = res_dict
                    resolved_tool_name = (matched_tc or {}).get("tool_name") or ev.tool_name
                    if (
                        context.control_mode(resolved_tool_name, (matched_tc or {}).get("args") or {}) == "load_skill"
                        and res_dict.get("ok")
                    ):
                        sname = str((res_dict.get("data") or {}).get("name") or "")
                        if sname and sname not in self._loaded_skills_by_session[session_id]:
                            self._loaded_skills_by_session[session_id].append(sname)
                    if res_dict.get("task_id"):
                        last_task_id = str(res_dict["task_id"])
                    if res_dict.get("status") == "awaiting_confirmation":
                        needs_confirmation = True
                        confirmation_prompt = str(
                            res_dict.get("confirmation_prompt") or res_dict.get("message") or ""
                        )
                elif ev.event_type == "turn_complete":
                    adapter_meta = dict(ev.metadata or {})
                    if ev.text and not reply_parts:
                        reply_parts.append(ev.text)
                elif ev.event_type == "error":
                    if ev.text:
                        reply_parts.append(ev.text)
                    adapter_meta = dict(ev.metadata or {})

                await _emit(ev)

            # Merge Layer-2 Subagent job status (awaiting completion ONLY when wait_for_completion=True)
            dispatched_job_id = fg_tracker.get("dispatched_job_id")
            if dispatched_job_id:
                subagent_job_id = str(dispatched_job_id)
                job = (
                    await self.subagents.wait_for_job(subagent_job_id)
                    if wait_for_completion
                    else self.subagents.get_job(subagent_job_id)
                )
                if job is not None:
                    subagent_dump = job.model_dump()
                    if job.active_robot_task_id:
                        last_task_id = job.active_robot_task_id
                    if wait_for_completion or (job.is_terminal() and self.is_worker_simulation_mode()):
                        if job.steps:
                            for st in job.steps:
                                tool_calls.append(
                                    {
                                        "tool_call_id": st.tool_call_id,
                                        "tool_name": st.tool_name,
                                        "args": st.args,
                                        "result": st.result,
                                    }
                                )
                        if job.control_mode:
                            control_mode = job.control_mode
                        if job.adapter_meta:
                            adapter_meta = dict(job.adapter_meta)
                        if job.needs_confirmation and not auto_confirm:
                            needs_confirmation = True
                            confirmation_prompt = job.confirmation_prompt or confirmation_prompt
                        if job.needs_clarification:
                            needs_clarification = True
                        if job.final_summary and (wait_for_completion or job.needs_confirmation or job.needs_clarification):
                            reply_parts = [job.final_summary]

            # Auto-confirm handling (for automated tests / --auto-confirm)
            if needs_confirmation and auto_confirm and last_task_id:
                needs_confirmation = False
                await self._confirm_pending_task(
                    last_task_id, approved=True, wait_for_completion=wait_for_completion
                )

            # Fetch authoritative task snapshot (and wait if caller requested wait_for_completion)
            task_dump: dict[str, Any] | None = None
            if last_task_id:
                task_dump = await self._fetch_task_snapshot(
                    last_task_id, wait_for_completion=wait_for_completion and not needs_confirmation
                )
                if task_dump and task_dump.get("state") == TaskState.AWAITING_CONFIRM.value and not auto_confirm:
                    needs_confirmation = True
                    confirmation_prompt = str(task_dump.get("confirmation_prompt") or confirmation_prompt)

            # Manage pending confirmation / clarification session state
            reply = "".join(reply_parts).strip()
            if needs_confirmation and last_task_id:
                self._conversations.set_pending(
                    session_id,
                    PendingClarification(
                        original_text=clean,
                        missing_slot="confirm_task",
                        task_id=last_task_id,
                    ),
                )
                if not reply:
                    reply = confirmation_prompt or "该操作包含高风险步骤，请回复“确认”继续或“取消”中止。"
            elif "哪件物品" in reply and not last_task_id:
                needs_clarification = True
                self._conversations.set_pending(
                    session_id,
                    PendingClarification(
                        original_text=clean,
                        missing_slot="target_object",
                        partial_intent={},
                    ),
                )
            elif (
                not last_task_id
                and not subagent_job_id
                and control_mode != "teaching"
                and ("教我" in reply or "示教" in reply)
                and any(k in reply for k in ("不会", "还没学", "没有学", "暂不支持"))
            ):
                self._conversations.set_pending(
                    session_id,
                    PendingClarification(
                        original_text=clean,
                        missing_slot="teach_offer",
                        partial_intent={"goal": _infer_teach_goal_from_utterance(clean)},
                    ),
                )
            else:
                self._conversations.set_pending(session_id, None)

            if not reply and task_dump is not None:
                reply = f"任务“{task_dump.get('goal', clean)}”状态：{task_dump.get('state')}。"
            elif not reply:
                reply = f"已收到：{clean}"

            return self._finalize_turn(
                session_id=session_id,
                channel=channel,
                user_text=clean,
                harness_id=harness_id,
                reply=reply,
                reply_streamed=reply_streamed,
                control_mode=control_mode,
                tool_calls=tool_calls,
                task_id=last_task_id,
                task=task_dump,
                subagent_job_id=subagent_job_id,
                subagent=subagent_dump,
                needs_confirmation=needs_confirmation,
                needs_clarification=needs_clarification,
                context_snapshot_id=context.snapshot_id,
                adapter_meta=adapter_meta,
                first_token_ms=first_token_ms,
                started_mono=t0,
            )

    async def _confirm_pending_task(
        self, task_id: str, *, approved: bool, wait_for_completion: bool
    ) -> dict[str, Any] | None:
        if self._robot_runtime is not None:
            rec = await self._robot_runtime.executor.confirm_task(task_id, approved=approved)
            if approved and wait_for_completion:
                rec = await self._robot_runtime.executor.wait_for_task(task_id)
            return rec.model_dump()
        if self._mcp_client is not None:
            await self._mcp_client.call_tool(
                "task_control", {"action": "confirm", "task_id": task_id, "approved": approved}
            )
            return await self._fetch_task_snapshot(task_id, wait_for_completion=approved and wait_for_completion)
        return None

    async def _fetch_task_snapshot(
        self, task_id: str, *, wait_for_completion: bool
    ) -> dict[str, Any] | None:
        if self._robot_runtime is not None:
            rec = self._robot_runtime.executor.get_task(task_id)
            if rec is None:
                return None
            if wait_for_completion and rec.state not in (
                TaskState.SUCCEEDED,
                TaskState.FAILED,
                TaskState.CANCELLED,
                TaskState.PREEMPTED_BY_SAFETY,
                TaskState.AWAITING_CONFIRM,
            ):
                rec = await self._robot_runtime.executor.wait_for_task(task_id)
            return rec.model_dump()
        if self._mcp_client is not None:
            deadline = time.monotonic() + 30.0
            while True:
                res = await self._mcp_client.call_tool(
                    "task_control", {"action": "status", "task_id": task_id}
                )
                data = res.get("data") if isinstance(res.get("data"), dict) else None
                if not data or not wait_for_completion:
                    return data
                if data.get("state") in (
                    "SUCCEEDED",
                    "FAILED",
                    "CANCELLED",
                    "PREEMPTED_BY_SAFETY",
                    "AWAITING_CONFIRM",
                ):
                    return data
                if time.monotonic() >= deadline:
                    return data
                await asyncio.sleep(0.05)
        return None

    def _finalize_turn(
        self,
        *,
        session_id: str,
        channel: str,
        user_text: str,
        harness_id: str,
        reply: str,
        control_mode: str,
        started_mono: float,
        reply_streamed: bool = False,
        tool_calls: list[dict[str, Any]] | None = None,
        task_id: str | None = None,
        task: dict[str, Any] | None = None,
        subagent_job_id: str | None = None,
        subagent: dict[str, Any] | None = None,
        needs_confirmation: bool = False,
        needs_clarification: bool = False,
        context_snapshot_id: str = "",
        intent: dict[str, Any] | None = None,
        adapter_meta: dict[str, Any] | None = None,
        first_token_ms: float | None = None,
    ) -> AgentTurnResult:
        total_ms = round((time.monotonic() - started_mono) * 1000.0, 2)
        latencies: dict[str, Any] = {"total_ms": total_ms}
        if first_token_ms is not None:
            latencies["llm_first_token_ms"] = first_token_ms
        meta = adapter_meta or {}
        trace: dict[str, Any] = {
            "timestamp": time.time(),
            "user_text": user_text,
            "modality": channel,
            "harness_id": harness_id,
            "control_mode": control_mode,
            "context_snapshot_id": context_snapshot_id,
            "tool_calls": tool_calls or [],
            "task_id": task_id,
            "subagent_job_id": subagent_job_id,
            "reply": reply,
            "adapter_meta": meta,
            "latencies_ms": latencies,
            "intent": intent or {"intent_type": control_mode.upper(), "route_source": harness_id},
        }
        if meta.get("provider_id"):
            trace["planning"] = {
                "provider_id": meta["provider_id"],
                "model": meta.get("model", ""),
                "fallback_used": bool(meta.get("fallback_used", False)),
            }
        self._conversations.add_turn(
            session_id,
            ConversationTurn(
                role="assistant",
                text=reply,
                modality=channel,
                intent_type=control_mode.upper(),
                task_id=task_id,
            ),
        )
        self._conversations.add_trace(session_id, trace)
        return AgentTurnResult(
            session_id=session_id,
            harness_id=harness_id,
            reply=reply,
            reply_streamed=reply_streamed,
            control_mode=control_mode,
            tool_calls=tool_calls or [],
            task_id=task_id,
            task=task,
            subagent_job_id=subagent_job_id,
            subagent=subagent,
            needs_confirmation=needs_confirmation,
            needs_clarification=needs_clarification,
            context_snapshot_id=context_snapshot_id,
            intent=trace["intent"],
            trace=trace,
        )

    # --- Whitelisted EventWakeupDispatcher (Anti-Storm) ---

    async def _on_local_event(self, event: Event) -> None:
        await self._maybe_wakeup_on_event(event.topic, event.payload)

    async def _remote_event_wakeup_loop(self) -> None:
        assert self._mcp_client is not None
        while True:
            try:
                async for evt in self._mcp_client.stream_events():
                    await self._maybe_wakeup_on_event(
                        str(evt.get("topic") or ""),
                        dict(evt.get("payload") or {}),
                    )
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.debug("Remote event stream disconnected (%s); retrying in 2s", exc)
                await asyncio.sleep(2.0)

    async def _maybe_wakeup_on_event(self, topic: str, payload: dict[str, Any]) -> None:
        should_wake = (
            (topic == "task.replan_required" and self._config.wakeup_on_replan)
            or (topic == "task.failed" and self._config.wakeup_on_task_failure)
        )
        if not should_wake:
            return
        if self._config.active_harness == "external_mcp" and not self._get_profile("external_mcp").endpoint:
            return
        # If TaskExecutor already has an inline sync replan_callback running, don't double-replan
        if topic == "task.replan_required" and self._robot_runtime is not None:
            if getattr(self._robot_runtime.executor, "_replan_callback", None) is not None:
                return

        session_id = str(payload.get("session_id") or "default")
        asyncio.create_task(
            self.handle_turn(
                f"系统事件通知：{topic}（task_id={payload.get('task_id')}，原因={payload.get('reason') or payload.get('failure_reason')}），请结合最新状态决定是否修订剩余计划或向用户说明。",
                session_id=session_id,
                channel="system",
                system_event={"topic": topic, **payload},
            ),
            name=f"gateway-wakeup-{topic}",
        )

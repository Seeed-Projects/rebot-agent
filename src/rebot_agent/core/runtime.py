"""AgentRuntime: top-level lifecycle coordinator uniting safety, world state, models,
skills, intent routing, task planning, deterministic execution, and observability.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rebot_agent.calibration.service import CalibrationService
from rebot_agent.core.config import (
    AppConfig,
    ModelProviderConfig,
    VoiceConfig,
    WorkspaceConfig,
    load_config,
)
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.logging import RedactingLogBuffer, configure_logging
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.core.secrets import SecretStore
from rebot_agent.executor.engine import TaskExecutor, TaskRecord, TaskState
from rebot_agent.hardware.base import RobotAdapter
from rebot_agent.hardware.mock_robot import MockRobotAdapter
from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter
from rebot_agent.hardware.ros2_bridge import Ros2RobotAdapter
from rebot_agent.intent.conversation import ConversationManager
from rebot_agent.intent.router import IntentRouter
from rebot_agent.intent.schemas import ConversationTurn, IntentResult, IntentType, PendingClarification
from rebot_agent.models.base import ChatMessage, ModelCapability, ModelRequest
from rebot_agent.models.router import ModelRouter
from rebot_agent.planner.plan_schema import PlanStep, TaskPlan
from rebot_agent.planner.planner import TaskPlanner
from rebot_agent.safety.supervisor import SafetySupervisor
from rebot_agent.skills.mock.manipulation_skills import (
    HomeArmSkill,
    MoveToPoseSkill,
    PickObjectSkill,
    PlaceObjectSkill,
)
from rebot_agent.skills.mock.perception_skills import DetectObjectsSkill, LocateObjectSkill
from rebot_agent.skills.observation import ObservationAdapter
from rebot_agent.skills.package_manager import SkillPackageManager
from rebot_agent.skills.registry import SkillRegistry
from rebot_agent.skills.remote_registry import RemoteSkillRegistryClient

logger = logging.getLogger("rebot_agent.runtime")


class AgentRuntime:
    """Complete embodied robotic arm Agent runtime."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        config_path: str | Path | None = None,
        root_dir: str | Path | None = None,
        robot_adapter: RobotAdapter | None = None,
        motion_step_delay_sec: float = 0.01,
    ) -> None:
        self.config = config or load_config(config_path=config_path, root_dir=root_dir)
        self._root_dir = Path(root_dir) if root_dir is not None else Path.cwd()
        data_dir = Path(self.config.system.data_dir)
        if not data_dir.is_absolute():
            data_dir = self._root_dir / data_dir
        self._data_dir = data_dir
        self._custom_workspace_file = self._data_dir / "workspace_desk_custom.yaml"
        self._custom_models_file = self._data_dir / "models_custom.yaml"
        self._custom_voice_file = self._data_dir / "voice_custom.yaml"
        self.secrets = SecretStore(data_dir=data_dir)
        self.log_buffer: RedactingLogBuffer = configure_logging(
            self.secrets, level=self.config.system.log_level
        )
        self.event_bus = EventBus()
        self.metrics = MetricsCollector()

        # World state & hardware adapter
        from rebot_agent.world.state_store import WorldStateStore

        self.world = WorldStateStore(self.config)
        self.robot: RobotAdapter = robot_adapter or self._build_robot_adapter(motion_step_delay_sec)
        self.observation = ObservationAdapter(self.robot, self.world)

        # Independent safety supervisor
        self.safety = SafetySupervisor(
            self.config, self.robot, self.world, self.event_bus, self.metrics
        )

        # Stereo camera & hand-eye calibration service
        self.calibration = CalibrationService(
            self.config,
            self.robot,
            self.world,
            self.safety,
            self.event_bus,
            root_dir=self._root_dir,
        )

        # Skills, Dynamic Package Manager, Remote Skill Hub, Models, Planning, Intent, Execution
        self.skills = SkillRegistry()
        self._register_default_skills()
        self.skill_packages = SkillPackageManager(
            self.config, self.skills, self.event_bus, root_dir=self._root_dir
        )
        self.remote_skills = RemoteSkillRegistryClient(
            self.config,
            self.secrets,
            self.skills,
            self.skill_packages,
            root_dir=self._root_dir,
        )

        self.models = ModelRouter(self.config, self.secrets, self.event_bus, self.metrics)
        self.planner = TaskPlanner(self.config, self.models, self.skills, self.metrics)
        self.intent_router = IntentRouter(self.models, self.metrics, registry=self.skills)
        self.conversations = ConversationManager()

        self.executor = TaskExecutor(
            config=self.config,
            registry=self.skills,
            world=self.world,
            robot=self.robot,
            safety=self.safety,
            observation=self.observation,
            event_bus=self.event_bus,
            metrics=self.metrics,
            replan_callback=self._handle_dynamic_replan,
            vision_inspector=self._inspect_desk_with_camera_and_vlm,
        )
        self._started = False

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    def _build_robot_adapter(self, motion_step_delay_sec: float) -> RobotAdapter:
        kind = self.config.hardware.adapter
        if kind == "mock":
            return MockRobotAdapter(self.config, motion_step_delay_sec=motion_step_delay_sec)
        if kind in ("rebot_b601_dm", "rebot_b601_rs"):
            return ReBotB601Adapter(self.config)
        if kind == "ros2":
            return Ros2RobotAdapter(self.config)
        return MockRobotAdapter(self.config, motion_step_delay_sec=motion_step_delay_sec)

    def _register_default_skills(self) -> None:
        # Phase 2A core skills
        self.skills.register(DetectObjectsSkill())
        self.skills.register(LocateObjectSkill())
        self.skills.register(MoveToPoseSkill())
        self.skills.register(PickObjectSkill())
        self.skills.register(PlaceObjectSkill())
        self.skills.register(HomeArmSkill())

        # Register Phase 2B extended skills if available
        try:
            from rebot_agent.skills.examples.desk_greeting_skill import DeskGreetingSkill
            from rebot_agent.skills.mock.emotion_skills import ExpressEmotionSkill
            from rebot_agent.skills.mock.safety_sim_skills import (
                SimulateEstopSkill,
                SimulateObstacleSkill,
            )
            from rebot_agent.skills.mock.tracking_skills import TrackTargetSkill

            self.skills.register(TrackTargetSkill())
            self.skills.register(ExpressEmotionSkill())
            self.skills.register(SimulateObstacleSkill())
            self.skills.register(SimulateEstopSkill())
            self.skills.register(DeskGreetingSkill())
        except ImportError:
            pass

    async def start(self) -> None:
        if self._started:
            return
        try:
            self.event_bus.bind_loop(asyncio.get_running_loop())
        except RuntimeError:
            pass
        self.robot.connect()
        self.safety.start()
        self.load_persisted_workspace()
        self.load_persisted_models()
        self.calibration.load_persisted_calibration()
        loaded_plugins = self.skill_packages.load_installed_skills()
        if loaded_plugins:
            logger.info("Auto-loaded %d persisted installed skill(s): %s", len(loaded_plugins), loaded_plugins)
        try:
            await asyncio.to_thread(self.observation.observe_objects, replace_all=True)
        except Exception as exc:
            logger.warning("Initial desk perception skipped: %s", exc)
        self._started = True
        await self.event_bus.publish(
            "system.started",
            {"mode": self.config.system.mode, "adapter": self.robot.adapter_name},
            source="runtime",
        )

    async def stop(self) -> None:
        if not self._started:
            return
        try:
            await self.executor.soft_stop_all(reason="System shutting down")
        except Exception:
            pass
        self.calibration.close()
        self.safety.stop()
        self.robot.disconnect()
        self._started = False

    def load_persisted_workspace(self) -> WorkspaceConfig | None:
        """Load user-customized desktop layout if saved previously."""
        if not self._custom_workspace_file.exists():
            return None
        try:
            import yaml

            raw = yaml.safe_load(self._custom_workspace_file.read_text(encoding="utf-8")) or {}
            ws = WorkspaceConfig.model_validate(raw)
            self.world.update_workspace(ws)
            logger.info("Loaded persisted custom workspace layout from %s", self._custom_workspace_file)
            return ws
        except Exception as exc:
            logger.warning("Failed to load custom workspace layout: %s", exc)
            return None

    def save_workspace_layout(self, workspace: WorkspaceConfig) -> WorkspaceConfig:
        """Apply workspace layout hot to WorldState/MotionGuard and persist to disk."""
        import yaml

        self.world.update_workspace(workspace)
        self._custom_workspace_file.parent.mkdir(parents=True, exist_ok=True)
        self._custom_workspace_file.write_text(
            yaml.safe_dump(workspace.model_dump(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        self.event_bus.publish_threadsafe(
            "workspace.updated",
            {
                "desk_surface": workspace.desk_surface.model_dump(),
                "arm_base": workspace.arm_base.model_dump(),
                "zones_count": len(workspace.desk_zones),
            },
            source="runtime",
        )
        return workspace

    def reset_workspace_layout(self) -> WorkspaceConfig:
        """Delete custom override and reload default workspace_desk.yaml."""
        if self._custom_workspace_file.exists():
            self._custom_workspace_file.unlink()
        fresh = load_config(root_dir=self._root_dir).workspace
        self.world.update_workspace(fresh)
        self.event_bus.publish_threadsafe("workspace.reset", {}, source="runtime")
        return fresh

    def load_persisted_models(self) -> bool:
        """Restore previously saved model providers and routing table (without raw API keys)."""
        if not self._custom_models_file.exists():
            return False
        try:
            import yaml

            raw = yaml.safe_load(self._custom_models_file.read_text(encoding="utf-8")) or {}
            providers = [ModelProviderConfig.model_validate(p) for p in raw.get("providers", [])]
            routing = {str(k): [str(x) for x in v] for k, v in (raw.get("routing") or {}).items()}
            if providers:
                self.models.load_state(providers, routing)
                logger.info("Loaded %d persisted model provider(s) from %s", len(providers), self._custom_models_file)
                return True
        except Exception as exc:
            logger.warning("Failed to load persisted models config: %s", exc)
        return False

    def save_models_config(self) -> None:
        """Persist current model providers (metadata + api_key_ref only) & routing table."""
        import yaml

        self._custom_models_file.parent.mkdir(parents=True, exist_ok=True)
        self._custom_models_file.write_text(
            yaml.safe_dump(self.models.export_state(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def load_persisted_voice_config(self) -> VoiceConfig | None:
        """Restore persisted voice configuration (without raw API keys)."""
        if not self._custom_voice_file.exists():
            return None
        try:
            import yaml

            raw = yaml.safe_load(self._custom_voice_file.read_text(encoding="utf-8")) or {}
            cfg = VoiceConfig.model_validate(raw)
            logger.info("Loaded persisted voice config from %s", self._custom_voice_file)
            return cfg
        except Exception as exc:
            logger.warning("Failed to load persisted voice config: %s", exc)
            return None

    def save_voice_config(self, voice_cfg: VoiceConfig) -> None:
        """Persist voice configuration metadata (API keys remain encrypted in SecretStore)."""
        import yaml

        self._custom_voice_file.parent.mkdir(parents=True, exist_ok=True)
        self._custom_voice_file.write_text(
            yaml.safe_dump(voice_cfg.model_dump(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    async def _inspect_desk_with_camera_and_vlm(self, query: str) -> dict[str, Any] | None:
        """Capture a live USB camera frame and analyze it with a configured vision LLM when available."""
        cap: ModelCapability | None = None
        for cand_cap in (ModelCapability.VISION_SEMANTIC, ModelCapability.VISION_LOCAL):
            prov = self.models.primary_provider(cand_cap)
            if prov is not None and prov.config.kind != "mock":
                cap = cand_cap
                break
        if cap is None:
            return None

        jpeg_bytes, meta = await asyncio.to_thread(self.calibration.camera.capture_single_frame_jpeg)
        if not jpeg_bytes:
            return None

        img_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        resp = await self.models.complete(
            ModelRequest(
                capability=cap,
                messages=[
                    ChatMessage(
                        role="system",
                        content=(
                            "你正在通过桌面机械臂的摄像头实时观察桌面。"
                            "请用1到2句简洁自然的中文口语直接说出画面里桌面上有哪些物品及大致位置，"
                            "不要使用Markdown符号或列表。"
                        ),
                    ),
                    ChatMessage(role="user", content=query or "请告诉我桌面上有什么东西？"),
                ],
                images_b64=[img_b64],
                max_tokens=180,
                temperature=0.2,
            )
        )
        desc = resp.content.strip()
        if not desc:
            return None
        return {
            "source": "camera_vlm",
            "description": desc,
            "model_name": resp.model_name,
            "camera_source": meta.get("source"),
        }

    async def _handle_dynamic_replan(
        self,
        record: TaskRecord,
        failed_step: PlanStep,
        reason: str,
    ) -> TaskPlan | None:
        """Re-perceive latest desk state and ask TaskPlanner for an updated DAG plan."""
        try:
            await asyncio.to_thread(self.observation.observe_objects, replace_all=True)
        except Exception as exc:
            logger.warning("Replan re-perception error: %s", exc)
        world = self.world.snapshot()
        new_plan, _ = await self.planner.plan(
            record.goal,
            world=world,
            priority=record.priority,
            source="replan",
            failure_context=f"步骤 '{failed_step.title}' ({failed_step.skill_id}) 失败: {reason}",
        )
        return new_plan

    async def handle_user_input(
        self,
        text: str,
        *,
        session_id: str = "default",
        modality: str = "text",
        auto_confirm: bool = False,
        wait_for_completion: bool = False,
        on_reply_delta: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        """Full embodied interaction entry: Intent -> Fast Path / Planner -> Validator -> Executor."""
        submitted_mono = time.monotonic()
        self.conversations.add_turn(
            session_id, ConversationTurn(role="user", text=text, modality=modality)
        )
        world = self.world.snapshot()
        pending = self.conversations.get_pending(session_id)

        single_pass_reply: str | None = None
        single_pass_streamed = False
        first_token_ms: float | None = None

        intent = self.intent_router.classify_fast_rules(text, world=world, pending=pending)
        if intent is None:
            if self._should_use_single_pass_chat():
                (
                    intent,
                    single_pass_reply,
                    single_pass_streamed,
                    first_token_ms,
                ) = await self._single_pass_intent_or_chat(
                    session_id,
                    text,
                    modality=modality,
                    on_reply_delta=on_reply_delta,
                )
            else:
                intent = await self.intent_router.classify(text, world=world, pending=pending)

        trace: dict[str, Any] = {
            "timestamp": time.time(),
            "user_text": text,
            "modality": modality,
            "intent": intent.model_dump(),
            "planning": {},
            "task_id": None,
            "latencies_ms": {"intent_ms": intent.latency_ms},
        }
        if first_token_ms is not None:
            trace["latencies_ms"]["llm_first_token_ms"] = first_token_ms

        # 1. User soft-stop / cancel preemption (bypasses planner)
        if intent.intent_type == IntentType.STOP_CANCEL:
            self.conversations.set_pending(session_id, None)
            stopped = await self.executor.soft_stop_all(reason=f"用户指令中断: {text}")
            reply = (
                f"已停止当前 {len(stopped)} 个运行中的任务并完成停稳确认。"
                if stopped
                else "当前没有正在执行的任务，机械臂处于待机状态。"
            )
            return self._finish_interaction(session_id, reply, intent, trace, task=stopped[0] if stopped else None)

        # 2. Confirmation reply for pending high-risk task
        if intent.intent_type == IntentType.CONFIRMATION_REPLY and pending and pending.task_id:
            self.conversations.set_pending(session_id, None)
            approved = bool(intent.confirmed)
            task = await self.executor.confirm_task(pending.task_id, approved=approved)
            if approved and wait_for_completion:
                task = await self.executor.wait_for_task(task.task_id)
            reply = (
                f"已确认并开始执行任务：{task.goal}。"
                if approved
                else f"已取消该高风险任务：{task.goal}。"
            )
            return self._finish_interaction(session_id, reply, intent, trace, task=task)

        # 3. Clarification needed (missing object / ambiguous instruction)
        if intent.intent_type == IntentType.CLARIFICATION_NEEDED:
            self.conversations.set_pending(
                session_id,
                PendingClarification(
                    original_text=text,
                    missing_slot="target_object",
                    partial_intent={"target_zone": intent.target_zone},
                ),
            )
            return self._finish_interaction(
                session_id,
                intent.clarification_question,
                intent,
                trace,
                needs_clarification=True,
            )

        self.conversations.set_pending(session_id, None)

        # 4. Pure chat
        if intent.intent_type == IntentType.CHAT:
            if single_pass_reply is not None:
                return self._finish_interaction(
                    session_id,
                    single_pass_reply,
                    intent,
                    trace,
                    reply_streamed=single_pass_streamed,
                )
            reply, streamed, chat_ttft = await self._generate_chat_reply_stream(
                session_id,
                text,
                modality=modality,
                on_reply_delta=on_reply_delta,
            )
            if chat_ttft is not None:
                trace["latencies_ms"]["llm_first_token_ms"] = chat_ttft
            return self._finish_interaction(
                session_id,
                reply,
                intent,
                trace,
                reply_streamed=streamed,
            )

        # 5. Fast Path simple control / emotion -> single-step TaskPlan -> SAME PlanValidator -> Executor
        if intent.intent_type in (IntentType.SIMPLE_CONTROL, IntentType.EMOTION):
            plan, fast_reply = self._build_fast_path_plan(intent)
            if plan is None:
                reply, streamed, chat_ttft = await self._generate_chat_reply_stream(
                    session_id,
                    text,
                    modality=modality,
                    on_reply_delta=on_reply_delta,
                )
                if chat_ttft is not None:
                    trace["latencies_ms"]["llm_first_token_ms"] = chat_ttft
                return self._finish_interaction(
                    session_id,
                    reply,
                    intent,
                    trace,
                    reply_streamed=streamed,
                )

            task = await self.executor.submit_plan(
                plan,
                auto_confirm=auto_confirm,
                submitted_at_monotonic=submitted_mono,
            )
            if wait_for_completion and task.state not in (
                TaskState.FAILED,
                TaskState.AWAITING_CONFIRM,
            ):
                task = await self.executor.wait_for_task(task.task_id)
            reply = self._summarize_task_reply(task, default_reply=fast_reply)
            return self._finish_interaction(session_id, reply, intent, trace, task=task)

        # 6. Complex task -> Ensure fresh world perception -> TaskPlanner -> PlanValidator -> TaskExecutor
        if not world.is_fresh("objects", self.config.world.object_ttl_sec):
            try:
                await asyncio.to_thread(self.observation.observe_objects, replace_all=True)
                world = self.world.snapshot()
            except Exception as exc:
                logger.warning("Pre-plan perception refresh failed: %s", exc)

        plan_t0 = time.monotonic()
        plan, plan_trace = await self.planner.plan(
            intent.goal or text,
            world=world,
            priority=intent.priority,
            source="llm_planner",
        )
        trace["planning"] = plan_trace
        trace["latencies_ms"]["plan_ms"] = round((time.monotonic() - plan_t0) * 1000.0, 2)

        task = await self.executor.submit_plan(
            plan,
            auto_confirm=auto_confirm,
            submitted_at_monotonic=submitted_mono,
        )

        if task.state == TaskState.AWAITING_CONFIRM:
            self.conversations.set_pending(
                session_id,
                PendingClarification(
                    original_text=text,
                    missing_slot="confirm_task",
                    task_id=task.task_id,
                ),
            )
            return self._finish_interaction(
                session_id,
                task.confirmation_prompt or "该操作包含高风险步骤，请回复“确认”继续或“取消”中止。",
                intent,
                trace,
                task=task,
                needs_confirmation=True,
            )

        if wait_for_completion and task.state != TaskState.FAILED:
            task = await self.executor.wait_for_task(task.task_id)

        reply = self._summarize_task_reply(task, default_reply=f"已规划并启动任务：{task.goal}。")
        return self._finish_interaction(session_id, reply, intent, trace, task=task)

    def _build_fast_path_plan(self, intent: Any) -> tuple[TaskPlan | None, str]:
        if intent.intent_type == IntentType.EMOTION:
            emotion = intent.emotion or "nod"
            if self.skills.get("emotion.express") is None:
                return None, "我陪着你，先休息一下吧！"
            plan = self.planner.build_fast_single_step_plan(
                goal=intent.goal or f"情绪表达:{emotion}",
                step_id=f"fast_emotion_{emotion}",
                title=f"情绪表达 ({emotion})",
                skill_id="emotion.express",
                params={"emotion": emotion},
                priority=intent.priority,
            )
            reply = (
                "抱抱你，工作辛苦了！我做了个安抚动作陪着你，需要我帮你递杯水吗？"
                if emotion == "comfort"
                else f"好的，正在执行“{emotion}”动作。"
            )
            return plan, reply

        action = intent.action
        if action == "invoke_skill":
            skill_id = str(intent.constraints.get("skill_id", ""))
            skill_name = str(intent.constraints.get("skill_name", skill_id))
            if skill_id and self.skills.get(skill_id) is not None:
                return (
                    self.planner.build_fast_single_step_plan(
                        goal=intent.goal or skill_name,
                        step_id=f"dynamic_{skill_id.replace('.', '_')}",
                        title=f"执行技能: {skill_name}",
                        skill_id=skill_id,
                        params={},
                        priority=intent.priority,
                    ),
                    f"正在执行已安装技能「{skill_name}」。",
                )
        if action == "home":
            return (
                self.planner.build_fast_single_step_plan(
                    goal=intent.goal or "机械臂复位",
                    step_id="fast_home",
                    title="机械臂复位",
                    skill_id="arm.home",
                    params={},
                    priority=80,
                    expected_postconditions=["arm_homed"],
                ),
                "好的，机械臂正在回到初始复位位置。",
            )
        if action == "locate_object" and intent.target_object:
            return (
                self.planner.build_fast_single_step_plan(
                    goal=intent.goal or f"定位{intent.target_object}",
                    step_id="fast_locate",
                    title=f"定位 {intent.target_object}",
                    skill_id="perception.locate_object",
                    params={"target": intent.target_object, "refresh_vision": True},
                    priority=70,
                ),
                f"正在帮您定位 {intent.target_object}。",
            )
        if action == "detect_objects":
            return (
                self.planner.build_fast_single_step_plan(
                    goal=intent.goal or "检测桌面物体",
                    step_id="fast_detect",
                    title="检测桌面物体",
                    skill_id="perception.detect_objects",
                    params={"analyze_with_vlm": True, "query": intent.goal or "桌面上有什么东西？"},
                    priority=70,
                ),
                "好的，正在扫描桌面物体。",
            )
        if action == "track_hand" and self.skills.get("tracking.track_target") is not None:
            return (
                self.planner.build_fast_single_step_plan(
                    goal=intent.goal or "手部追踪",
                    step_id="fast_track_hand",
                    title="手部目标追踪",
                    skill_id="tracking.track_target",
                    params={"target_type": "hand", "steps": 3},
                    priority=75,
                ),
                "好的，开始安全跟随您的手部移动，随时说“停止”可中止。",
            )
        return None, ""

    def _should_use_single_pass_chat(self) -> bool:
        """Avoid double serial LLM calls when intent_fast would hit a remote or shared real LLM."""
        primary_intent = self.models.primary_provider(ModelCapability.INTENT_FAST, prefer_local=True)
        if primary_intent is None or primary_intent.config.kind == "mock":
            return False
        if not primary_intent.config.is_local:
            return True
        primary_chat = self.models.primary_provider(ModelCapability.CHAT, prefer_local=True)
        return primary_chat is not None and primary_chat.provider_id == primary_intent.provider_id

    def _build_chat_system_prompt(self, *, modality: str, include_action_router: bool = False) -> str:
        custom_skills = [
            m.name
            for m in self.skills.list_manifests(enabled_only=True)
            if m.origin != "builtin" and m.name
        ]
        cap_summary = "扫描定位桌面物体、抓取递送与整理放置、机械臂复位、手部追踪、点头摇头安慰等互动动作"
        if custom_skills:
            cap_summary += f"，以及已安装技能（{'、'.join(custom_skills[:6])}）"

        parts = [f"你是友善、专业的桌面具身机械臂助手，实际支持的能力包括：{cap_summary}。"]
        if modality == "voice":
            parts.append(
                "当前为实时语音对话，请用简洁自然的中文口语直接回复，控制在1到3句短话（约25到60字），"
                "严禁使用Markdown格式、星号、编号或项目符号列表。"
            )
        else:
            parts.append("回答简洁自然、条理清晰。")
        if include_action_router:
            parts.append(
                "仅当用户明确指令你立刻控制机械臂执行物理动作（而非询问你能做什么或日常闲聊）时，"
                "只输出一行动作标记且不要附带其他文字：[[ACTION:COMPLEX_TASK]]、"
                "[[ACTION:SIMPLE_CONTROL:home]]、[[ACTION:SIMPLE_CONTROL:detect_objects]]、"
                "[[ACTION:EMOTION:nod]]、[[ACTION:EMOTION:shake]] 或 [[ACTION:STOP_CANCEL]]；"
                "否则直接输出自然回复，绝对不要输出方括号标记。"
            )
        return "".join(parts)

    @staticmethod
    async def _emit_delta(callback: Callable[[str], Any] | None, delta: str) -> None:
        if callback is None or not delta:
            return
        res = callback(delta)
        if inspect.isawaitable(res):
            await res

    @staticmethod
    def _parse_action_tag(raw_tag: str, text: str, latency_ms: float) -> IntentResult | None:
        match = re.search(r"\[\[ACTION:([A-Z_]+)(?::([a-zA-Z0-9_.\-]+))?\]\]", raw_tag.strip(), re.IGNORECASE)
        if not match:
            return None
        kind = match.group(1).upper()
        arg = (match.group(2) or "").strip().lower() or None
        if kind == "STOP_CANCEL":
            return IntentResult(
                intent_type=IntentType.STOP_CANCEL,
                confidence=0.95,
                fast_path=True,
                goal=text,
                action="soft_stop",
                priority=100,
                route_source="cloud_single_pass",
                latency_ms=latency_ms,
            )
        if kind == "SIMPLE_CONTROL" and arg in ("home", "detect_objects", "track_hand"):
            return IntentResult(
                intent_type=IntentType.SIMPLE_CONTROL,
                confidence=0.9,
                fast_path=True,
                goal=text,
                action=arg,
                priority=75,
                route_source="cloud_single_pass",
                latency_ms=latency_ms,
            )
        if kind == "EMOTION" and arg:
            return IntentResult(
                intent_type=IntentType.EMOTION,
                confidence=0.9,
                fast_path=True,
                goal=text,
                emotion=arg,
                priority=65,
                route_source="cloud_single_pass",
                latency_ms=latency_ms,
            )
        if kind in ("COMPLEX_TASK", "SIMPLE_CONTROL"):
            return IntentResult(
                intent_type=IntentType.COMPLEX_TASK,
                confidence=0.88,
                fast_path=False,
                goal=text,
                route_source="cloud_single_pass",
                latency_ms=latency_ms,
            )
        return None

    async def _single_pass_intent_or_chat(
        self,
        session_id: str,
        text: str,
        *,
        modality: str,
        on_reply_delta: Callable[[str], Any] | None = None,
    ) -> tuple[IntentResult, str | None, bool, float | None]:
        """Classify open utterance & stream chat reply in ONE LLM round-trip."""
        t0 = time.monotonic()
        history = self.conversations.get_history(session_id, limit=6)
        messages = [
            ChatMessage(
                role="system",
                content=self._build_chat_system_prompt(modality=modality, include_action_router=True),
            )
        ]
        for turn in history:
            messages.append(ChatMessage(role=turn.role, content=turn.text))

        req = ModelRequest(
            capability=ModelCapability.CHAT,
            messages=messages,
            temperature=0.3,
            max_tokens=220 if modality == "voice" else 512,
        )
        action_prefix = "[[ACTION:"
        decided: str | None = None  # None | "chat" | "action"
        head_buf = ""
        full_parts: list[str] = []
        first_token_ms: float | None = None

        try:
            async for delta in self.models.stream_complete(req, prefer_local=True):
                if not delta:
                    continue
                if decided == "chat":
                    full_parts.append(delta)
                    await self._emit_delta(on_reply_delta, delta)
                elif decided == "action":
                    head_buf += delta
                    if "]]" in head_buf:
                        break
                else:
                    head_buf += delta
                    stripped = head_buf.lstrip()
                    if not stripped:
                        continue
                    upper = stripped.upper()
                    if upper.startswith(action_prefix):
                        decided = "action"
                        if "]]" in stripped:
                            break
                    elif action_prefix.startswith(upper):
                        continue
                    else:
                        decided = "chat"
                        first_token_ms = round((time.monotonic() - t0) * 1000.0, 2)
                        full_parts.append(stripped)
                        await self._emit_delta(on_reply_delta, stripped)
        except Exception as exc:
            logger.warning("Single-pass streaming chat failed (%s); falling back to offline reply.", exc)
            fallback = f"收到：{text}（当前离线模式，基础机械臂控制与本地技能仍可用）。"
            dur_ms = round((time.monotonic() - t0) * 1000.0, 2)
            self.metrics.observe("intent_latency_ms", dur_ms, unit="ms")
            return (
                IntentResult(
                    intent_type=IntentType.CHAT,
                    confidence=0.7,
                    fast_path=True,
                    goal=text,
                    route_source="rule_fallback",
                    latency_ms=dur_ms,
                ),
                fallback,
                False,
                None,
            )

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if decided == "action":
            parsed_intent = self._parse_action_tag(head_buf, text, elapsed_ms)
            if parsed_intent is not None:
                self.metrics.observe("intent_latency_ms", elapsed_ms, unit="ms")
                return parsed_intent, None, False, first_token_ms
            # Unrecognized tag -> fall back to treating cleaned text as chat
            cleaned = head_buf.strip()
            if cleaned:
                full_parts.append(cleaned)
                await self._emit_delta(on_reply_delta, cleaned)
        elif decided is None and head_buf.strip():
            stripped = head_buf.strip()
            first_token_ms = elapsed_ms
            full_parts.append(stripped)
            await self._emit_delta(on_reply_delta, stripped)

        reply = "".join(full_parts).strip() or f"收到：{text}"
        intent_ms = first_token_ms if first_token_ms is not None else elapsed_ms
        self.metrics.observe("intent_latency_ms", intent_ms, unit="ms")
        intent = IntentResult(
            intent_type=IntentType.CHAT,
            confidence=0.92,
            fast_path=True,
            goal=text,
            route_source="cloud_single_pass",
            latency_ms=intent_ms,
        )
        return intent, reply, bool(on_reply_delta is not None and full_parts), first_token_ms

    async def _generate_chat_reply_stream(
        self,
        session_id: str,
        text: str,
        *,
        modality: str = "text",
        on_reply_delta: Callable[[str], Any] | None = None,
    ) -> tuple[str, bool, float | None]:
        history = self.conversations.get_history(session_id, limit=6)
        messages = [
            ChatMessage(
                role="system",
                content=self._build_chat_system_prompt(modality=modality, include_action_router=False),
            )
        ]
        for turn in history:
            messages.append(ChatMessage(role=turn.role, content=turn.text))
        req = ModelRequest(
            capability=ModelCapability.CHAT,
            messages=messages,
            temperature=0.3,
            max_tokens=220 if modality == "voice" else 512,
        )
        t0 = time.monotonic()
        if on_reply_delta is None:
            try:
                resp = await self.models.complete(req, prefer_local=True)
                return resp.content, False, round((time.monotonic() - t0) * 1000.0, 2)
            except Exception:
                return f"收到：{text}（当前离线模式，基础机械臂控制与本地技能仍可用）。", False, None

        parts: list[str] = []
        first_token_ms: float | None = None
        try:
            async for delta in self.models.stream_complete(req, prefer_local=True):
                if not delta:
                    continue
                if first_token_ms is None:
                    first_token_ms = round((time.monotonic() - t0) * 1000.0, 2)
                parts.append(delta)
                await self._emit_delta(on_reply_delta, delta)
            reply = "".join(parts).strip() or f"收到：{text}"
            return reply, bool(parts), first_token_ms
        except Exception:
            if parts:
                return "".join(parts).strip(), True, first_token_ms
            return f"收到：{text}（当前离线模式，基础机械臂控制与本地技能仍可用）。", False, None

    async def _generate_chat_reply(self, session_id: str, text: str, *, modality: str = "text") -> str:
        reply, _, _ = await self._generate_chat_reply_stream(session_id, text, modality=modality)
        return reply

    def summarize_task_result(self, task: TaskRecord, *, default_reply: str = "") -> str:
        """Build a concise, natural spoken summary of a task's actual execution outcome."""
        return self._summarize_task_reply(task, default_reply=default_reply)

    def _zone_display_name(self, zone_id: str | None) -> str:
        if not zone_id:
            return "桌面"
        zones = self.world.snapshot().desk_zones
        z = zones.get(zone_id)
        if isinstance(z, dict):
            return str(z.get("label") or zone_id)
        if z is not None and hasattr(z, "label"):
            return str(z.label)
        return zone_id

    def _summarize_task_reply(self, task: TaskRecord, *, default_reply: str) -> str:
        if task.state == TaskState.SUCCEEDED:
            ordered_steps = [
                task.steps[s.step_id]
                for s in task.plan.steps
                if s.step_id in task.steps
            ] or list(task.steps.values())

            # If any step captured a real camera + VLM description, speak that directly!
            for sr in reversed(ordered_steps):
                vlm_desc = str(sr.output.get("vlm_description") or "").strip()
                if vlm_desc:
                    return vlm_desc

            if len(ordered_steps) == 1:
                sr = ordered_steps[0]
                if sr.skill_id == "perception.detect_objects":
                    objs = sr.output.get("objects") or []
                    if not objs:
                        return "扫描完成，当前桌面上没有检测到明显物体。"
                    labels: list[str] = []
                    for obj in objs:
                        if not isinstance(obj, dict):
                            continue
                        lbl = str(obj.get("label") or obj.get("object_id") or "").strip()
                        if not lbl:
                            continue
                        if len(objs) <= 3 and obj.get("zone"):
                            labels.append(f"{lbl}（{self._zone_display_name(str(obj['zone']))}）")
                        else:
                            labels.append(lbl)
                    if not labels:
                        return f"扫描完成，当前桌面上共检测到 {len(objs)} 件物品。"
                    if len(labels) == 1:
                        return f"扫描完成，当前桌面上有 1 件物品：{labels[0]}。"
                    joined = "、".join(labels[:-1]) + f"和{labels[-1]}"
                    return f"扫描完成，当前桌面上共有 {len(labels)} 件物品：{joined}。"
                if sr.skill_id == "perception.locate_object" and sr.output.get("pose"):
                    p = sr.output["pose"]
                    zone_name = self._zone_display_name(sr.output.get("zone"))
                    return (
                        f"已找到 {sr.output.get('label', sr.output.get('object_id'))}，"
                        f"位于 ({p['x']:.2f}m, {p['y']:.2f}m, {p['z']:.2f}m)，区域：{zone_name}。"
                    )
                if sr.skill_id == "arm.home":
                    return "机械臂已回到初始复位位置。"
                reminder = str(sr.output.get("reminder_text") or sr.output.get("summary") or "").strip()
                msg = str(sr.message or "").strip()
                has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in msg)
                if has_cjk and reminder and reminder not in msg:
                    return f"{msg}{reminder}"
                if reminder:
                    return reminder
                if has_cjk:
                    return msg
                return f"已完成「{sr.title or task.goal}」。"

            return f"任务“{task.goal}”已执行完成，共完成 {len(ordered_steps)} 个步骤并通过传感后置核验。"
        if task.state == TaskState.FAILED:
            return f"任务“{task.goal}”未能完成：{task.failure_reason}"
        if task.state == TaskState.PREEMPTED_BY_SAFETY:
            return f"安全系统已接管并中止任务：{task.failure_reason}"
        if task.state == TaskState.CANCELLED:
            return f"任务“{task.goal}”已取消并确认停稳。"
        return default_reply

    def _finish_interaction(
        self,
        session_id: str,
        reply: str,
        intent: Any,
        trace: dict[str, Any],
        *,
        task: TaskRecord | None = None,
        needs_confirmation: bool = False,
        needs_clarification: bool = False,
        reply_streamed: bool = False,
    ) -> dict[str, Any]:
        trace["task_id"] = task.task_id if task else None
        trace["reply"] = reply
        self.conversations.add_turn(
            session_id,
            ConversationTurn(
                role="assistant",
                text=reply,
                intent_type=intent.intent_type.value,
                task_id=task.task_id if task else None,
            ),
        )
        self.conversations.add_trace(session_id, trace)
        return {
            "session_id": session_id,
            "reply": reply,
            "intent": intent.model_dump(),
            "task_id": task.task_id if task else None,
            "task": task.model_dump() if task else None,
            "needs_confirmation": needs_confirmation,
            "needs_clarification": needs_clarification,
            "reply_streamed": reply_streamed,
            "trace": trace,
        }

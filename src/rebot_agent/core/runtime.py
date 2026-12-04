"""AgentRuntime: top-level lifecycle coordinator uniting safety, world state, models,
skills, intent routing, task planning, deterministic execution, and observability.
"""

from __future__ import annotations

import asyncio
import logging
import time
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
from rebot_agent.intent.schemas import ConversationTurn, IntentType, PendingClarification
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
        )
        self._started = False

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
    ) -> dict[str, Any]:
        """Full embodied interaction entry: Intent -> Fast Path / Planner -> Validator -> Executor."""
        submitted_mono = time.monotonic()
        self.conversations.add_turn(
            session_id, ConversationTurn(role="user", text=text, modality=modality)
        )
        world = self.world.snapshot()
        pending = self.conversations.get_pending(session_id)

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
            reply = await self._generate_chat_reply(session_id, text)
            return self._finish_interaction(session_id, reply, intent, trace)

        # 5. Fast Path simple control / emotion -> single-step TaskPlan -> SAME PlanValidator -> Executor
        if intent.intent_type in (IntentType.SIMPLE_CONTROL, IntentType.EMOTION):
            plan, fast_reply = self._build_fast_path_plan(intent)
            if plan is None:
                reply = await self._generate_chat_reply(session_id, text)
                return self._finish_interaction(session_id, reply, intent, trace)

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
                    params={},
                    priority=70,
                ),
                "正在扫描桌面物体。",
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

    async def _generate_chat_reply(self, session_id: str, text: str) -> str:
        history = self.conversations.get_history(session_id, limit=6)
        messages = [
            ChatMessage(role="system", content="你是友善、专业的桌面具身机械臂助手，回答简洁自然。")
        ]
        for turn in history:
            messages.append(ChatMessage(role=turn.role, content=turn.text))
        try:
            resp = await self.models.complete(
                ModelRequest(capability=ModelCapability.CHAT, messages=messages),
                prefer_local=True,
            )
            return resp.content
        except Exception:
            return f"收到：{text}（当前离线模式，基础机械臂控制与本地技能仍可用）。"

    def _summarize_task_reply(self, task: TaskRecord, *, default_reply: str) -> str:
        if task.state == TaskState.SUCCEEDED:
            # Summarize locate result clearly if it was a single locate step
            if len(task.steps) == 1:
                sr = next(iter(task.steps.values()))
                if sr.skill_id == "perception.locate_object" and sr.output.get("pose"):
                    p = sr.output["pose"]
                    return (
                        f"已找到 {sr.output.get('label', sr.output.get('object_id'))}，"
                        f"位于 ({p['x']:.2f}m, {p['y']:.2f}m, {p['z']:.2f}m)，区域：{sr.output.get('zone') or '桌面'}。"
                    )
            return f"任务“{task.goal}”已执行完成并通过传感后置核验。"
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
            "trace": trace,
        }

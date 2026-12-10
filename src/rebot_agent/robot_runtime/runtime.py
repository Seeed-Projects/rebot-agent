"""RobotRuntime: standalone headless robot execution, safety, state, tool & skill core.

Strictly decoupled from Web UI (`api/`, `web/`), Agent Harnesses (`agent/`), and Channels (`channels/`).
Can be run completely standalone behind `RobotMcpServer` (HTTP or stdio) or embedded in-process.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from rebot_agent.calibration.service import CalibrationService
from rebot_agent.core.config import AppConfig, WorkspaceConfig, load_config
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.logging import RedactingLogBuffer, configure_logging
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.core.secrets import SecretStore
from rebot_agent.executor.engine import ReplanCallback, TaskExecutor, TaskRecord
from rebot_agent.hardware.base import RobotAdapter
from rebot_agent.hardware.mock_robot import MockRobotAdapter
from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter
from rebot_agent.hardware.ros2_bridge import Ros2RobotAdapter
from rebot_agent.memory.store import MemoryStore
from rebot_agent.robot_runtime.hardware_profile import HardwareProfileManager
from rebot_agent.robot_runtime.lease import CallerContext, ControlLeaseManager
from rebot_agent.robot_runtime.skills.manager import SkillManager
from rebot_agent.robot_runtime.tools.builtin_tools import register_builtin_runtime_tools
from rebot_agent.robot_runtime.tools.models import ToolCallResult
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.robot_runtime.tools.runtime import ToolRuntime
from rebot_agent.safety.supervisor import SafetySupervisor
from rebot_agent.skills.mock.manipulation_skills import (
    HomeArmSkill,
    MoveToPoseSkill,
    PickObjectSkill,
    PlaceObjectSkill,
)
from rebot_agent.skills.mock.perception_skills import DetectObjectsSkill, LocateObjectSkill
from rebot_agent.skills.nanotrack.skill import NanoTrackSkill
from rebot_agent.skills.observation import ObservationAdapter
from rebot_agent.skills.package_manager import SkillPackageManager
from rebot_agent.skills.registry import SkillRegistry
from rebot_agent.skills.remote_registry import RemoteSkillRegistryClient
from rebot_agent.world.state_store import WorldStateStore

logger = logging.getLogger("rebot_agent.robot_runtime")


class RobotRuntime:
    """Headless device-side runtime uniting hardware, safety, world state, tools, skills & DAG executor."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        config_path: str | Path | None = None,
        root_dir: str | Path | None = None,
        robot_adapter: RobotAdapter | None = None,
        motion_step_delay_sec: float = 0.01,
        event_bus: EventBus | None = None,
        secrets: SecretStore | None = None,
        metrics: MetricsCollector | None = None,
        log_buffer: RedactingLogBuffer | None = None,
        replan_callback: ReplanCallback | None = None,
        vision_inspector: Callable[[str], Awaitable[dict[str, Any] | None]] | None = None,
    ) -> None:
        self.config = config or load_config(config_path=config_path, root_dir=root_dir)
        self._root_dir = Path(root_dir) if root_dir is not None else Path.cwd()
        data_dir = Path(self.config.system.data_dir)
        if not data_dir.is_absolute():
            data_dir = self._root_dir / data_dir
        self._data_dir = data_dir
        self._custom_workspace_file = self._data_dir / "workspace_desk_custom.yaml"

        self.secrets = secrets or SecretStore(data_dir=data_dir)
        self.log_buffer = log_buffer or configure_logging(
            self.secrets, level=self.config.system.log_level
        )
        self.event_bus = event_bus or EventBus()
        self.metrics = metrics or MetricsCollector()

        # World state, hardware adapter & sensor observation
        self.world = WorldStateStore(self.config)
        self.robot: RobotAdapter = robot_adapter or self._build_robot_adapter(motion_step_delay_sec)
        self.observation = ObservationAdapter(self.robot, self.world)

        # Independent 60Hz SafetySupervisor (Hard Invariant #1: completely isolated)
        self.safety = SafetySupervisor(
            self.config, self.robot, self.world, self.event_bus, self.metrics
        )

        # Stereo/Monocular & Hand-Eye Calibration Service
        self.calibration = CalibrationService(
            self.config,
            self.robot,
            self.world,
            self.safety,
            self.event_bus,
            root_dir=self._root_dir,
        )

        # Executable Skill SDK Registry + Dynamic .zip Package Manager + Remote Skill Hub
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

        # Control Lease Arbiter + HardwareProfileManager + Persistent MEMORY.md Store + Unified ToolManager + SkillManager
        self.leases = ControlLeaseManager()
        self.memory = MemoryStore(
            self.config.memory,
            data_dir=self._data_dir,
            secrets=self.secrets,
            event_bus=self.event_bus,
        )
        self.hardware_profile = HardwareProfileManager(
            self.config,
            self.robot,
            self.world,
            self.event_bus,
            data_dir=self._data_dir,
        )
        self.tool_registry = ToolRegistry(
            self.skills,
            self.event_bus,
            hardware_profile=self.hardware_profile,
        )
        self.skill_manager = SkillManager(
            self.config,
            self.skills,
            self.tool_registry,
            self.skill_packages,
            self.event_bus,
            root_dir=self._root_dir,
            data_dir=self._data_dir,
            hardware_profile=self.hardware_profile,
        )

        # Deterministic DAG Executor (Plan-and-Execute)
        self.executor = TaskExecutor(
            config=self.config,
            registry=self.skills,
            world=self.world,
            robot=self.robot,
            safety=self.safety,
            observation=self.observation,
            event_bus=self.event_bus,
            metrics=self.metrics,
            replan_callback=replan_callback,
            vision_inspector=vision_inspector,
        )
        self.executor.set_skill_alias_resolver(self.tool_registry.resolve_canonical_skill_id)
        self.executor.set_hardware_profile_refresher(self.hardware_profile.refresh_world_snapshot)

        # Shared ToolRuntime (Direct Tool Calling + Plan-and-Execute unified safety & verification kernel)
        self.tool_runtime = ToolRuntime(self, self.tool_registry, self.leases)
        register_builtin_runtime_tools(self, self.tool_registry)

        self._started = False

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    @property
    def root_dir(self) -> Path:
        return self._root_dir

    @property
    def started(self) -> bool:
        return self._started

    def _build_robot_adapter(self, motion_step_delay_sec: float) -> RobotAdapter:
        kind = self.config.hardware.adapter
        if kind == "mock":
            return MockRobotAdapter(self.config, motion_step_delay_sec=motion_step_delay_sec)
        if kind in ("rebot_b601_dm", "rebot_b601_rs"):
            return ReBotB601Adapter(self.config, root_dir=self._root_dir)
        if kind == "ros2":
            return Ros2RobotAdapter(self.config)
        return MockRobotAdapter(self.config, motion_step_delay_sec=motion_step_delay_sec)

    def _register_default_skills(self) -> None:
        self.skills.register(DetectObjectsSkill())
        self.skills.register(LocateObjectSkill())
        self.skills.register(MoveToPoseSkill())
        self.skills.register(PickObjectSkill())
        self.skills.register(PlaceObjectSkill())
        self.skills.register(HomeArmSkill())
        self.skills.register(NanoTrackSkill(self.calibration, self.config.hardware.model_name))

        try:
            from rebot_agent.skills.examples.desk_greeting_skill import DeskGreetingSkill
            from rebot_agent.skills.mock.emotion_skills import ExpressEmotionSkill
            from rebot_agent.skills.mock.safety_sim_skills import (
                SimulateEstopSkill,
                SimulateObstacleSkill,
            )
            from rebot_agent.skills.mock.tracking_skills import TrackTargetSkill
            from rebot_agent.skills.mock.voice_control_skills import (
                ControlGripperSkill,
                MoveJointsSkill,
                MoveRelativeSkill,
                ParkArmSkill,
                TurnToSpeakerSkill,
            )

            self.skills.register(MoveRelativeSkill())
            self.skills.register(ControlGripperSkill())
            self.skills.register(MoveJointsSkill())
            self.skills.register(ParkArmSkill())
            self.skills.register(TurnToSpeakerSkill())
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
        self.calibration.load_persisted_calibration()
        loaded_plugins = self.skill_packages.load_installed_skills()
        if loaded_plugins:
            logger.info("Auto-loaded %d installed skill plugin(s): %s", len(loaded_plugins), loaded_plugins)
        self.skill_manager.refresh(notify=False)
        hw_snap = self.hardware_profile.refresh_world_snapshot()
        if "camera" in hw_snap.available_capabilities:
            try:
                await asyncio.to_thread(self.observation.observe_objects, replace_all=True)
            except Exception as exc:
                logger.warning("Initial desk perception skipped: %s", exc)
        else:
            logger.info("Initial desk perception skipped: camera peripheral is not available.")
        self._started = True
        await self.event_bus.publish(
            "robot_runtime.started",
            {"mode": self.config.system.mode, "adapter": self.robot.adapter_name},
            source="robot_runtime",
        )

    async def stop(self) -> None:
        if not self._started:
            return
        try:
            await self.executor.soft_stop_all(reason="RobotRuntime shutting down")
        except Exception:
            pass
        self.calibration.close()
        self.safety.stop()
        self.robot.disconnect()
        self._started = False

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        caller: CallerContext | None = None,
        wait: bool | None = None,
        auto_confirm: bool = False,
    ) -> ToolCallResult:
        """Unified entry for invoking any atomic Tool (Direct Tool Calling or Plan management)."""
        return await self.tool_runtime.invoke(
            tool_name,
            arguments,
            caller=caller,
            wait=wait,
            auto_confirm=auto_confirm,
        )

    async def soft_stop_all(self, *, reason: str = "Soft stop requested") -> list[TaskRecord]:
        """Immediately preempt and settle-confirm all active robot tasks."""
        return await self.executor.soft_stop_all(reason=reason)

    def load_persisted_workspace(self) -> WorkspaceConfig | None:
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
            source="robot_runtime",
        )
        return workspace

    def reset_workspace_layout(self) -> WorkspaceConfig:
        if self._custom_workspace_file.exists():
            self._custom_workspace_file.unlink()
        fresh = load_config(root_dir=self._root_dir).workspace
        self.world.update_workspace(fresh)
        self.event_bus.publish_threadsafe("workspace.reset", {}, source="robot_runtime")
        return fresh

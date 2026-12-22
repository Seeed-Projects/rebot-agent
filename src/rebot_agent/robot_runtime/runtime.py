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
from rebot_agent.manipulation import GraspBackendRegistry
from rebot_agent.manipulation.student6d import Student6DGraspRunner
from rebot_agent.memory.store import MemoryStore
from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.discovery import CapabilityLoader
from rebot_agent.robot_runtime.hardware_profile import HardwareProfileManager
from rebot_agent.robot_runtime.landmarks import SkillLandmarkManager
from rebot_agent.robot_runtime.lease import CallerContext, ControlLeaseManager
from rebot_agent.robot_runtime.skills.manager import SkillManager
from rebot_agent.robot_runtime.teaching.manager import TeachSessionManager
from rebot_agent.robot_runtime.tools.builtin_tools import register_builtin_runtime_tools
from rebot_agent.robot_runtime.tools.models import ToolCallResult
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.robot_runtime.tools.runtime import ToolRuntime
from rebot_agent.safety.supervisor import SafetySupervisor
from rebot_agent.skills.builtin import (
    ArmControlSkill,
    GripperControlSkill,
    InteractionControlSkill,
    LearnedTrajectoryReplaySkill,
    NanoTrackSkill,
    VisionInspectSkill,
    WaitForSkill,
)
from rebot_agent.skills.builtin import PickObjectSkill as VisualPickObjectSkill
from rebot_agent.skills.observation import ObservationAdapter
from rebot_agent.skills.package_manager import SkillPackageManager
from rebot_agent.skills.registry import SkillRegistry
from rebot_agent.skills.remote_registry import RemoteSkillRegistryClient
from rebot_agent.skills.sdk import SkillErrorCode, SkillResult
from rebot_agent.vision.detectors import UnifiedObjectDetector, VlmGrounder
from rebot_agent.vision.fastsam import FastSamSegmenter
from rebot_agent.vision.models import resolve_vision_models_dir
from rebot_agent.vision.tracking_session import TrackingSessionController
from rebot_agent.world.state_store import WorldStateStore

logger = logging.getLogger("rebot_agent.robot_runtime")

# Read-only / perception native tools safely callable as DAG steps inside `workflow.json`
_WORKFLOW_SAFE_NATIVE_TOOLS = frozenset(
    {"vision_detect", "vision_segment", "camera_capture", "landmark_manage", "robot_state"}
)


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
        vision_grounder: VlmGrounder | None = None,
        vision_verifier: Callable[[Any, str, Any | None], Awaitable[dict[str, Any] | None]] | None = None,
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

        # Reusable Vision Detection Engine (YuNet + YOLOv8n + VLM Grounding) & Live Tracking Session Controller
        self.vision_models_dir = resolve_vision_models_dir(
            self.config, data_dir=self._data_dir, root_dir=self._root_dir
        )
        self.object_detector = UnifiedObjectDetector(
            self.vision_models_dir,
            yolo_conf_thresh=self.config.vision.yolo_conf_thresh,
            yolo_iou_thresh=self.config.vision.yolo_iou_thresh,
            face_conf_thresh=self.config.vision.face_conf_thresh,
            vlm_grounder=vision_grounder,
        )
        self.segmenter = FastSamSegmenter(
            self.vision_models_dir,
            model_path=self.config.vision.fastsam_model_path,
            root_dir=self._root_dir,
            auto_download=self.config.vision.fastsam_auto_download,
            imgsz=self.config.vision.fastsam_imgsz,
            conf_thresh=self.config.vision.fastsam_conf_thresh,
            iou_thresh=self.config.vision.fastsam_iou_thresh,
            max_masks=self.config.vision.fastsam_max_masks,
            min_area_ratio=self.config.vision.fastsam_min_area_ratio,
        )
        self.tracking_session = TrackingSessionController(self.event_bus)

        # Skill-Scoped Spatial Landmark Store (`<skill_dir>/landmarks.json` + optional draft)
        self.landmarks = SkillLandmarkManager(
            data_dir=self._data_dir,
            event_bus=self.event_bus,
        )

        # Executable Skill SDK Registry + Dynamic .zip Package Manager + Remote Skill Hub
        self.skills = SkillRegistry()
        self._vision_verifier = vision_verifier
        self.grasp_backends = GraspBackendRegistry()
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
        self.landmarks.set_skill_manager(self.skill_manager)
        # Register guarded learned-trajectory replay skill (`learned.replay` -> `replay_learned_skill`)
        self.skills.register(
            LearnedTrajectoryReplaySkill(
                self.skill_manager,
                calibration=self.calibration,
                model_name=self.config.hardware.model_name,
                detector=self.object_detector,
                vision_verifier=vision_verifier,
                default_hfov_deg=self.config.vision.default_hfov_deg,
                allow_nominal_urdf_fallback=self.config.vision.allow_nominal_urdf_fallback,
            ),
            overwrite=True,
        )
        self.tool_registry.sync_from_skill_registry(notify=False)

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
        self.executor.set_native_tool_bridge(
            spec_resolver=self._resolve_workflow_native_tool_spec,
            invoker=self._invoke_workflow_native_tool,
        )

        # Kinesthetic Teaching & Demo-to-Skill Session Controller (headless, zero Web/Agent dependency)
        self.teaching = TeachSessionManager(
            config=self.config,
            robot=self.robot,
            safety=self.safety,
            world=self.world,
            skill_manager=self.skill_manager,
            event_bus=self.event_bus,
            data_dir=self._data_dir,
            calibration=self.calibration,
            executor=self.executor,
            detector=self.object_detector,
            segmenter=self.segmenter,
            landmark_manager=self.landmarks,
            tool_registry=self.tool_registry,
        )

        # Shared ToolRuntime (Direct Tool Calling + Plan-and-Execute unified safety & verification kernel)
        self.tool_runtime = ToolRuntime(self, self.tool_registry, self.leases)
        register_builtin_runtime_tools(self, self.tool_registry)
        self.capabilities = CapabilityLoader(CapabilityContext(self))
        self.capabilities.discover()
        self.capabilities.register_all()

        self._started = False
        self.robot_connect_error: str | None = None

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    @property
    def root_dir(self) -> Path:
        return self._root_dir

    @property
    def started(self) -> bool:
        return self._started

    def _resolve_workflow_native_tool_spec(self, tool_name: str) -> dict[str, Any] | None:
        """Expose allowlisted read-only/perception native tools to PlanValidator without reverse imports."""
        entry = self.tool_registry.get(tool_name)
        if entry is None or entry.backed_by_skill_id is not None:
            return None
        allowed = entry.spec.name in _WORKFLOW_SAFE_NATIVE_TOOLS
        return {
            "name": entry.spec.name,
            "allowed_in_workflow": allowed,
            "required_hardware": list(entry.spec.required_hardware),
            "timeout_sec": 30.0,
            "validate_params": lambda raw, e=entry: self.tool_registry.validate_native_args(e, raw),
        }

    async def _invoke_workflow_native_tool(
        self, tool_name: str, params: dict[str, Any]
    ) -> SkillResult:
        """Invoke an allowlisted read-only/perception native tool from a workflow DAG step."""
        import time as _time

        t0 = _time.monotonic()
        res = await self.call_tool(
            tool_name,
            params,
            caller=CallerContext(
                caller_id="workflow_executor",
                caller_type="system",
                trusted_internal=True,
            ),
        )
        return SkillResult(
            ok=res.ok,
            error_code=SkillErrorCode.OK if res.ok else SkillErrorCode.INTERNAL_ERROR,
            message=res.message,
            output=dict(res.data) if isinstance(res.data, dict) else {"value": res.data},
            started_at=t0,
            finished_at=_time.monotonic(),
        )

    def _build_robot_adapter(self, motion_step_delay_sec: float) -> RobotAdapter:
        kind = self.config.hardware.adapter
        if kind == "mock":
            return MockRobotAdapter(
                self.config,
                motion_step_delay_sec=motion_step_delay_sec,
                root_dir=self._root_dir,
            )
        if kind in ("rebot_b601_dm", "rebot_b601_rs"):
            return ReBotB601Adapter(self.config, root_dir=self._root_dir)
        if kind == "ros2":
            return Ros2RobotAdapter(self.config)
        return MockRobotAdapter(
            self.config,
            motion_step_delay_sec=motion_step_delay_sec,
            root_dir=self._root_dir,
        )

    def _register_default_skills(self) -> None:
        # 1. Core built-in primitive skills (real B601 hardware + desktop simulation).
        #    Self-contained vertical skill packages (e.g. `skills/builtin/b601-emotion/` declaring
        #    `entry_point` in SKILL.md) are auto-discovered, AST-audited, and registered by SkillManager.
        self.skills.register(ArmControlSkill(landmark_manager=self.landmarks))
        self.skills.register(GripperControlSkill())
        self.skills.register(WaitForSkill())
        self.skills.register(InteractionControlSkill())
        self.skills.register(VisionInspectSkill())
        self.skills.register(
            NanoTrackSkill(
                self.calibration,
                self.config.hardware.model_name,
                models_dir=self.vision_models_dir,
                detector=self.object_detector,
                session=self.tracking_session,
                default_hfov_deg=self.config.vision.default_hfov_deg,
                allow_nominal_urdf_fallback=self.config.vision.allow_nominal_urdf_fallback,
            )
        )

        if not self.robot.is_simulation and self.config.grasp.enabled:
            self.grasp_backends.register(Student6DGraspRunner(self.config, root_dir=self._root_dir))
            self.skills.register(
                VisualPickObjectSkill(
                    self.calibration, self.config.grasp, self.grasp_backends,
                    detector=self.object_detector, vision_verifier=self._vision_verifier,
                )
            )

        # 2. Simulation-only 3D pick-and-place skills (NEVER registered or exposed on real B601 hardware!)
        if self.robot.is_simulation:
            from rebot_agent.skills.simulation import (
                LocateObjectSkill,
                PickObjectSkill,
                PlaceObjectSkill,
            )

            self.skills.register(LocateObjectSkill())
            self.skills.register(PickObjectSkill())
            self.skills.register(PlaceObjectSkill())

    async def start(self) -> None:
        if self._started:
            return
        try:
            self.event_bus.bind_loop(asyncio.get_running_loop())
        except RuntimeError:
            pass
        try:
            self.robot.connect()
            self.robot_connect_error = None
        except Exception as exc:
            # Degraded startup: allow `rebot-agent serve` & Web UI to launch even if serial/CAN is
            # unplugged, busy, or Layer-1 is not yet verified. SafetySupervisor enters fail-closed
            # FAULT_STOP so NO physical motion can execute while offline or unverified.
            self.robot_connect_error = str(exc)
            logger.warning(
                "Robot adapter '%s' failed to connect during startup; starting in degraded offline mode "
                "(Web UI & diagnostics remain available, physical motion stays blocked): %s",
                self.robot.adapter_name,
                exc,
            )
            if "Layer-1" in str(exc):
                logger.warning(
                    "Hint: `configs/hardware_b601_dm.yaml` is the unverified repo template. "
                    "For verified local B601-DM hardware, launch with `--config data/hardware_b601_dm_local.yaml`."
                )
                # Best-effort zero-torque read-only probe so Web UI immediately shows live joint telemetry
                try:
                    await asyncio.to_thread(self.robot.probe_read_only)
                except Exception:
                    pass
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

    async def _close_grasp_backends(self) -> None:
        try:
            self.capabilities.lifecycle.close()
        except Exception:
            logger.exception("Error closing capability providers")
        try:
            await asyncio.to_thread(self.grasp_backends.close_all)
        except Exception:
            logger.exception("Error closing grasp backends")

    async def stop(self) -> None:
        if not self._started:
            await self._close_grasp_backends()
            return
        try:
            if self.teaching.is_active:
                await self.teaching.cancel_session(reason="RobotRuntime shutting down")
        except Exception:
            pass
        try:
            await self.executor.soft_stop_all(reason="RobotRuntime shutting down")
        except Exception:
            pass
        await self._close_grasp_backends()
        self.calibration.close()
        self.object_detector.close()
        self.segmenter.close()
        self.safety.stop()
        try:
            self.robot.disconnect()
        except Exception as exc:
            logger.warning("Robot disconnect during shutdown raised error: %s", exc)
        self._started = False

    async def reconnect_robot(self, *, serial_port: str | None = None) -> dict[str, Any]:
        """Attempt to (re-)connect the robot adapter and recover SafetySupervisor if healthy."""
        try:
            await self.executor.soft_stop_all(reason="Reconnecting robot adapter")
        except Exception:
            pass
        if serial_port is not None:
            t = dict(self.config.hardware.transport or {})
            t["serial_port"] = serial_port.strip() or "auto"
            self.config.hardware.transport = t
        try:
            await asyncio.to_thread(self.robot.disconnect)
        except Exception:
            pass
        try:
            await asyncio.to_thread(self.robot.connect)
            self.robot_connect_error = None
        except Exception as exc:
            self.robot_connect_error = str(exc)
            self.hardware_profile.refresh_world_snapshot()
            return {
                "ok": False,
                "connected": self.robot.is_online(),
                "connect_error": self.robot_connect_error,
                "message": f"机械臂重连失败：{exc}",
                "diagnostics": self.robot.read_motor_diagnostics(),
            }

        # Clear any zero-calibration motion block and re-run safety self-check so SafetySupervisor
        # exits startup offline FAULT_STOP / RECOVERY_REQUIRED cleanly.
        self.safety.unblock_motion()
        reset_ok = False
        reset_msg = "已连接"
        try:
            reset_ok, reset_msg = await asyncio.to_thread(
                self.safety.reset_safety,
                operator="hardware_reconnect",
                reason="Operator reconnected robot arm from console",
            )
        except Exception as exc:
            logger.warning("Safety reset after hardware reconnect failed: %s", exc)
            reset_msg = str(exc)

        self.hardware_profile.refresh_world_snapshot()
        await self.event_bus.publish(
            "hardware.reconnected",
            {
                "adapter": self.robot.adapter_name,
                "connected": self.robot.is_online(),
                "safety_state": self.safety.state.value,
                "safety_reset_ok": reset_ok,
            },
            source="robot_runtime",
        )
        return {
            "ok": True,
            "connected": self.robot.is_online(),
            "connect_error": None,
            "safety_state": self.safety.state.value,
            "safety_reset_ok": reset_ok,
            "message": f"机械臂已成功连接（安全状态：{self.safety.state.value}，{reset_msg}）。",
            "diagnostics": self.robot.read_motor_diagnostics(),
        }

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

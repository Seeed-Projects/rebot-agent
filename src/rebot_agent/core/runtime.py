"""AgentRuntime: composable application facade assembling decoupled RobotRuntime,
standalone RobotMcpServer, 6-section ContextBuilder, pluggable AgentGateway,
and multi-channel entry points (VoiceChannel / WebChannel / CliChannel).
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rebot_agent.agent.gateway import AgentGateway
from rebot_agent.channels.base import LocalGatewayChannelTarget
from rebot_agent.channels.voice_channel import VoiceChannel
from rebot_agent.channels.web_channel import WebChannel
from rebot_agent.context.builder import ContextBuilder
from rebot_agent.context.state_source import LocalRobotStateSource
from rebot_agent.core.config import (
    AgentConfig,
    AppConfig,
    ModelProviderConfig,
    VoiceConfig,
    WorkspaceConfig,
    load_config,
)
from rebot_agent.core.event_bus import Event, EventBus
from rebot_agent.core.logging import RedactingLogBuffer, configure_logging
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.core.secrets import SecretStore
from rebot_agent.executor.engine import TaskRecord, TaskState
from rebot_agent.hardware.base import RobotAdapter
from rebot_agent.intent.conversation import ConversationManager
from rebot_agent.intent.router import IntentRouter
from rebot_agent.mcp_server.server import RobotMcpServer
from rebot_agent.models.base import ChatMessage, ModelCapability, ModelRequest
from rebot_agent.models.router import ModelRouter
from rebot_agent.planner.plan_schema import PlanStep, TaskPlan
from rebot_agent.planner.planner import TaskPlanner
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.world.models import UtteranceDoaRecord

logger = logging.getLogger("rebot_agent.runtime")


class AgentRuntime:
    """Top-level composable runtime uniting RobotRuntime, MCP Server, ContextBuilder,
    AgentGateway (Pydantic AI / Claude Code / Codex / External MCP), and Channels.
    """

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
        self._custom_models_file = self._data_dir / "models_custom.yaml"
        self._custom_voice_file = self._data_dir / "voice_custom.yaml"

        self.secrets = SecretStore(data_dir=data_dir)
        self.log_buffer: RedactingLogBuffer = configure_logging(
            self.secrets, level=self.config.system.log_level
        )
        self.event_bus = EventBus()
        self.metrics = MetricsCollector()

        # 1. Model provider config & routing (used by PydanticAIAdapter BYOM + VLM desk inspection)
        self.models = ModelRouter(self.config, self.secrets, self.event_bus, self.metrics)
        self.conversations = ConversationManager()

        # 2. Independent Headless Robot Runtime (Hardware + Safety + World + Calibration + Tools + Skills + DAG)
        self.robot_runtime = RobotRuntime(
            config=self.config,
            root_dir=self._root_dir,
            robot_adapter=robot_adapter,
            motion_step_delay_sec=motion_step_delay_sec,
            event_bus=self.event_bus,
            secrets=self.secrets,
            metrics=self.metrics,
            log_buffer=self.log_buffer,
            replan_callback=self._handle_dynamic_replan,
            vision_inspector=self._inspect_desk_with_camera_and_vlm,
            vision_grounder=self._ground_object_with_vlm,
            vision_verifier=self._verify_action_with_vlm,
        )

        # Backwards-compatible aliases pointing directly to RobotRuntime internals
        self.world = self.robot_runtime.world
        self.robot = self.robot_runtime.robot
        self.observation = self.robot_runtime.observation
        self.safety = self.robot_runtime.safety
        self.calibration = self.robot_runtime.calibration
        self.object_detector = self.robot_runtime.object_detector
        self.segmenter = self.robot_runtime.segmenter
        self.tracking_session = self.robot_runtime.tracking_session
        self.skills = self.robot_runtime.skills
        self.skill_packages = self.robot_runtime.skill_packages
        self.remote_skills = self.robot_runtime.remote_skills
        self.tool_registry = self.robot_runtime.tool_registry
        self.tool_runtime = self.robot_runtime.tool_runtime
        self.skill_manager = self.robot_runtime.skill_manager
        self.hardware_profile = self.robot_runtime.hardware_profile
        self.memory = self.robot_runtime.memory
        self.landmarks = self.robot_runtime.landmarks
        self.teaching = self.robot_runtime.teaching
        self.leases = self.robot_runtime.leases
        self.executor = self.robot_runtime.executor
        self.teaching.set_semantic_enricher(self._enrich_taught_skill_with_llm)

        # Retained deterministic planner & intent utilities (replan callback / benchmarks / tests)
        self.planner = TaskPlanner(self.config, self.models, self.skills, self.metrics)
        self.intent_router = IntentRouter(self.models, self.metrics, registry=self.skills)

        # 3. Standalone Robot MCP Server (independent HTTP :8001/mcp + stdio + in-memory transport)
        self.mcp_server = RobotMcpServer(self.robot_runtime)

        # 4. 6-Section Context Builder
        self.context_builder = ContextBuilder(
            state_source=LocalRobotStateSource(self.robot_runtime),
            conversations=self.conversations,
            config=self.config.context,
        )

        # 5. Pluggable Agent Gateway (Default: pydantic_ai; switchable to claude_code / codex / external_mcp)
        self.agent_gateway = AgentGateway(
            config=self.config.agent,
            context_builder=self.context_builder,
            conversations=self.conversations,
            data_dir=self._data_dir,
            secrets=self.secrets,
            event_bus=self.event_bus,
            model_router=self.models,
            robot_runtime=self.robot_runtime,
            mcp_server=self.mcp_server,
        )

        # 6. Decoupled Channels (VoiceChannel & WebChannel wired to LocalGatewayChannelTarget)
        self.channel_target = LocalGatewayChannelTarget(self.agent_gateway)
        self.voice_channel = VoiceChannel(
            config=self.config.voice,
            secrets=self.secrets,
            event_bus=self.event_bus,
            target=self.channel_target,
            metrics=self.metrics,
            data_dir=self._data_dir,
            root_dir=self._root_dir,
            conversations=self.conversations,
            executor=self.executor,
            summarizer=self.summarize_task_result,
        )
        self.web_channel = WebChannel(self.channel_target)

        def _on_voice_doa_updated(event: Event) -> None:
            payload = event.payload or {}
            if not payload.get("available"):
                return
            adj = payload.get("adjusted_doa_deg")
            raw = payload.get("doa_deg")
            if adj is None and raw is None:
                return
            sampled_at = payload.get("sampled_at")
            wall_time = payload.get("wall_time")
            self.robot_runtime.world.record_live_doa(
                UtteranceDoaRecord(
                    utterance_id="live_poll",
                    doa_deg=int(raw) if raw is not None else int(adj),
                    adjusted_doa_deg=int(adj) if adj is not None else int(raw),
                    speech_detected=bool(payload.get("speech_detected", False)),
                    sampled_at=float(sampled_at) if sampled_at is not None else time.monotonic(),
                    wall_time=float(wall_time) if wall_time is not None else time.time(),
                    source="respeaker_live_poll",
                )
            )
            doa_details: dict[str, Any] = {"found": True}
            if payload.get("vendor_id"):
                doa_details["vendor_id"] = str(payload["vendor_id"])
            if payload.get("product_id"):
                doa_details["product_id"] = str(payload["product_id"])
            if payload.get("firmware_version"):
                doa_details["firmware_version"] = str(payload["firmware_version"])
            self.robot_runtime.hardware_profile.report_peripheral_status(
                "mic_array",
                online=True,
                source="respeaker_live_doa",
                details=doa_details,
            )

        self.event_bus.subscribe("voice.doa_updated", _on_voice_doa_updated)

        self._started = False

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    @property
    def root_dir(self) -> Path:
        return self._root_dir

    async def start(self, *, start_mcp_http: bool = False) -> None:
        if self._started:
            return
        await self.robot_runtime.start()
        self.load_persisted_models()
        persisted_voice = self.load_persisted_voice_config()
        if persisted_voice is not None:
            self.config.voice = persisted_voice.model_copy(deep=True)
            self.voice_channel.update_config(persisted_voice.model_dump())
        if start_mcp_http and self.config.mcp.enabled:
            await self.mcp_server.start_background_http()
        await self.agent_gateway.start()
        self._started = True
        await self.event_bus.publish(
            "system.started",
            {
                "mode": self.config.system.mode,
                "adapter": self.robot.adapter_name,
                "active_harness": self.agent_gateway.active_harness_id,
                "mcp_url": self.mcp_server.mcp_url if self.mcp_server.running_http else "in_memory",
            },
            source="runtime",
        )

    async def stop(self) -> None:
        if not self._started:
            return
        await self.voice_channel.close()
        await self.agent_gateway.stop()
        await self.mcp_server.stop_background_http()
        await self.robot_runtime.stop()
        self._started = False

    # --- Persistence helpers (metadata only; API keys remain encrypted in SecretStore) ---

    def load_persisted_workspace(self) -> WorkspaceConfig | None:
        return self.robot_runtime.load_persisted_workspace()

    def save_workspace_layout(self, workspace: WorkspaceConfig) -> WorkspaceConfig:
        return self.robot_runtime.save_workspace_layout(workspace)

    def reset_workspace_layout(self) -> WorkspaceConfig:
        return self.robot_runtime.reset_workspace_layout()

    def load_persisted_models(self) -> bool:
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
        import yaml

        self._custom_models_file.parent.mkdir(parents=True, exist_ok=True)
        self._custom_models_file.write_text(
            yaml.safe_dump(self.models.export_state(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def load_persisted_voice_config(self) -> VoiceConfig | None:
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
        import yaml

        self.config.voice = voice_cfg.model_copy(deep=True)
        self._custom_voice_file.parent.mkdir(parents=True, exist_ok=True)
        self._custom_voice_file.write_text(
            yaml.safe_dump(voice_cfg.model_dump(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def load_persisted_agent_config(self) -> AgentConfig | None:
        return self.agent_gateway.load_persisted_config()

    def save_agent_config(self) -> None:
        self.agent_gateway.save_config()

    # --- Vision Inspector & Dynamic Replan Hooks ---

    async def _inspect_desk_with_camera_and_vlm(
        self, query: str, *, camera: str = "auto"
    ) -> dict[str, Any] | None:
        cap: ModelCapability | None = None
        for cand_cap in (ModelCapability.VISION_SEMANTIC, ModelCapability.VISION_LOCAL):
            prov = self.models.primary_provider(cand_cap)
            if prov is not None and prov.config.kind != "mock":
                cap = cand_cap
                break
        if cap is None:
            return None

        cameras_hub = getattr(self.robot_runtime, "cameras", None)
        cam_override = self.calibration.camera._capture_frames_is_overridden()
        jpeg_bytes = b""
        meta: dict[str, Any] = {}
        cam_id_used: str | None = None
        mount_used: str | None = None

        if cameras_hub is not None and not cam_override:
            src = cameras_hub.resolve_camera(camera or "auto", purpose="inspect")
            if src is not None and src.driver_name not in ("mock_rgb",):
                jpeg_bytes, _w, _h, meta = await asyncio.to_thread(src.capture_jpeg, max_width=640, jpeg_quality=80)
                cam_id_used = src.camera_id
                mount_used = src.mount_mode

        if not jpeg_bytes:
            jpeg_bytes, meta = await asyncio.to_thread(self.calibration.camera.capture_single_frame_jpeg)
        if not jpeg_bytes:
            return None

        view_hint = "全局固定俯视摄像头" if mount_used == "eye_to_hand" else "腕部摄像头"
        img_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        resp = await self.models.complete(
            ModelRequest(
                capability=cap,
                messages=[
                    ChatMessage(
                        role="system",
                        content=(
                            f"你正在通过桌面机械臂的{view_hint}实时观察桌面。"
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
            "camera_id": cam_id_used,
            "mount_mode": mount_used,
        }

    async def _ground_object_with_vlm(self, frame_bgr: Any, query: str) -> dict[str, Any] | None:
        """Open-vocabulary 2D bounding-box grounding using configured real VISION model."""
        import json
        import re

        import cv2

        cap: ModelCapability | None = None
        for cand_cap in (ModelCapability.VISION_SEMANTIC, ModelCapability.VISION_LOCAL):
            prov = self.models.primary_provider(cand_cap)
            if prov is not None and prov.config.kind != "mock":
                cap = cand_cap
                break
        if cap is None:
            return None

        # Downscale wide frames gently for fast low-token VLM grounding
        h, w = frame_bgr.shape[:2]
        if w > 640:
            scale = 640.0 / w
            resized = cv2.resize(frame_bgr, (640, max(60, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        else:
            resized = frame_bgr
        ok_enc, buf = await asyncio.to_thread(
            cv2.imencode, ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        )
        if not ok_enc:
            return None

        img_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        resp = await self.models.complete(
            ModelRequest(
                capability=cap,
                messages=[
                    ChatMessage(
                        role="system",
                        content=(
                            "你是机器人视觉定位器。请在图像中寻找用户指定的目标物体，并仅输出严格 JSON（不要 Markdown 代码块）。"
                            '格式：{"found": true/false, "label": "目标名", "confidence": 0.0~1.0, '
                            '"bbox_norm": [x1, y1, x2, y2]}。'
                            "bbox_norm 为归一化坐标（0.0 到 1.0，左上角 [0,0]，右下角 [1,1]）；未找到时 found=false。"
                        ),
                    ),
                    ChatMessage(role="user", content=f"请定位画面中的目标：{query}"),
                ],
                images_b64=[img_b64],
                max_tokens=160,
                temperature=0.0,
            )
        )
        raw = resp.content.strip()
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not m:
            return None
        try:
            parsed = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, dict):
            return None
        parsed["model_name"] = resp.model_name
        return parsed

    async def _handle_dynamic_replan(
        self,
        record: TaskRecord,
        failed_step: PlanStep,
        reason: str,
    ) -> TaskPlan | None:
        """Re-perceive latest desk state and build an updated DAG plan after physical displacement."""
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

    # --- Unified Interaction Facade (routes through AgentGateway + ContextBuilder + MCP!) ---

    async def handle_user_input(
        self,
        text: str,
        *,
        session_id: str = "default",
        modality: str = "text",
        auto_confirm: bool = False,
        wait_for_completion: bool = False,
        on_reply_delta: Callable[[str], Any] | None = None,
        utterance_id: str | None = None,
        doa_deg: int | None = None,
        wake_word: str | None = None,
    ) -> dict[str, Any]:
        del wake_word
        channel = "voice" if modality == "voice" else ("cli" if modality == "cli" else "web")
        utt_id = utterance_id
        if doa_deg is not None:
            utt_id = utt_id or f"utt_{uuid.uuid4().hex[:10]}"
            self.robot_runtime.world.record_utterance_doa(
                UtteranceDoaRecord(
                    utterance_id=utt_id,
                    doa_deg=doa_deg,
                    adjusted_doa_deg=doa_deg,
                    speech_detected=True,
                    sampled_at=time.monotonic(),
                )
            )
        result = await self.agent_gateway.handle_turn(
            text,
            session_id=session_id,
            channel=channel,
            utterance_id=utt_id,
            doa_deg=doa_deg,
            auto_confirm=auto_confirm,
            wait_for_completion=wait_for_completion,
            on_reply_delta=on_reply_delta,
        )
        return result.model_dump()

    # --- Concise Spoken Task Summary Helper (used by VoiceChannel proactive announcements) ---

    def summarize_task_result(self, task: TaskRecord, *, default_reply: str = "") -> str:
        if task.state == TaskState.SUCCEEDED:
            ordered_steps = [
                task.steps[s.step_id]
                for s in task.plan.steps
                if s.step_id in task.steps
            ] or list(task.steps.values())

            for sr in reversed(ordered_steps):
                vlm_desc = str(sr.output.get("vlm_description") or "").strip()
                if vlm_desc:
                    return vlm_desc

            if len(ordered_steps) == 1:
                sr = ordered_steps[0]
                if sr.skill_id == "vision.inspect":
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
                if sr.skill_id == "arm.control" and sr.output.get("action") == "home":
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

    async def _enrich_taught_skill_with_llm(self, summary: dict[str, Any]) -> dict[str, Any] | None:
        """Optional fast multimodal VLM / LLM semantic enrichment for newly taught skills (fails soft)."""
        has_real_provider = any(
            p.enabled and p.kind != "mock" for p in self.config.models.providers
        )
        if not has_real_provider:
            return None

        raw_kfs = summary.get("keyframes") if isinstance(summary.get("keyframes"), list) else []
        images_b64: list[str] = []
        kf_meta: list[dict[str, Any]] = []
        if self.config.teaching.vlm_enrich_keyframes and raw_kfs:
            for item in raw_kfs[:3]:
                if isinstance(item, dict) and item.get("jpeg_b64"):
                    images_b64.append(str(item["jpeg_b64"]))
                    kf_meta.append(
                        {
                            "keyframe_id": item.get("keyframe_id"),
                            "trigger": item.get("trigger"),
                            "label": item.get("label"),
                        }
                    )

        cap: ModelCapability = ModelCapability.CHAT
        use_images = False
        if images_b64:
            for cand_cap in (ModelCapability.VISION_SEMANTIC, ModelCapability.VISION_LOCAL):
                prov = self.models.primary_provider(cand_cap)
                if prov is not None and prov.config.kind != "mock":
                    cap = cand_cap
                    use_images = True
                    break

        clean_summary = {
            "goal": summary.get("goal"),
            "display_title": summary.get("display_title"),
            "suggested_slug": summary.get("suggested_slug"),
            "segments": summary.get("segments") or [],
            "keyframes": kf_meta,
        }
        try:
            prompt = (
                "根据机械臂示教摘要（及附带关键帧图片）生成简洁严格 JSON（严禁输出 Markdown 围栏）：\n"
                '{"slug":"简短英文kebab-case技能名","description":"1句清晰的中文能力描述，说明何时调用",'
                '"trigger_phrases":["2到5个常见中文口语触发短语"],'
                '"segment_titles":{"motion_1":"可选更自然中文步骤名"},'
                '"anchor_targets":{"kf_001":{"target_query":"主要操作目标物体名","verify_prompt":"动作后视觉验收问题"}}}\n'
                f"示教信息：{clean_summary}"
            )
            req = ModelRequest(
                capability=cap,
                messages=[
                    ChatMessage(role="system", content="你是机械臂技能元数据与视觉锚点整理助手，只输出严格 JSON。"),
                    ChatMessage(role="user", content=prompt),
                ],
                images_b64=images_b64 if use_images else [],
                temperature=0.1,
                max_tokens=340,
                json_mode=True,
            )
            resp = await asyncio.wait_for(self.models.complete(req), timeout=6.0 if use_images else 4.0)
            if isinstance(resp.parsed_json, dict):
                return resp.parsed_json
        except Exception as exc:
            logger.debug("LLM/VLM taught-skill enrichment skipped: %s", exc)
        return None

    async def _verify_action_with_vlm(
        self,
        live_bgr: Any,
        prompt: str,
        ref_bgr: Any | None = None,
    ) -> dict[str, Any] | None:
        """Bounded-timeout multimodal VLM post-action judge (returns None cleanly if no real VLM configured)."""
        import json
        import re

        import cv2

        cap: ModelCapability | None = None
        for cand_cap in (ModelCapability.VISION_SEMANTIC, ModelCapability.VISION_LOCAL):
            prov = self.models.primary_provider(cand_cap)
            if prov is not None and prov.config.kind != "mock":
                cap = cand_cap
                break
        if cap is None:
            return None

        def _encode_small(img: Any) -> str | None:
            if img is None or getattr(img, "size", 0) == 0:
                return None
            h, w = img.shape[:2]
            resized = (
                cv2.resize(img, (480, max(60, int(round(h * (480.0 / w))))), interpolation=cv2.INTER_AREA)
                if w > 480
                else img
            )
            ok_enc, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            return base64.b64encode(buf.tobytes()).decode("ascii") if ok_enc else None

        imgs: list[str] = []
        if ref_bgr is not None:
            b_ref = await asyncio.to_thread(_encode_small, ref_bgr)
            if b_ref:
                imgs.append(b_ref)
        b_live = await asyncio.to_thread(_encode_small, live_bgr)
        if not b_live:
            return None
        imgs.append(b_live)

        img_hint = "第1张为示教参考完成图，第2张为当前动作后实时画面。" if len(imgs) == 2 else "图片为当前动作后实时画面。"
        try:
            resp = await asyncio.wait_for(
                self.models.complete(
                    ModelRequest(
                        capability=cap,
                        messages=[
                            ChatMessage(
                                role="system",
                                content=(
                                    "你是机械臂动作后视觉核验裁判。请如实判断动作是否达成目标，仅输出严格 JSON："
                                    '{"passed": true/false, "confidence": 0.0~1.0, "observation": "一句简短中文观察结论"}。'
                                    "不要臆测，若画面模糊无法确认请设 passed=true 且降低 confidence。"
                                ),
                            ),
                            ChatMessage(role="user", content=f"{img_hint}请核验：{prompt}"),
                        ],
                        images_b64=imgs,
                        max_tokens=160,
                        temperature=0.0,
                    )
                ),
                timeout=5.0,
            )
            raw = resp.content.strip()
            m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not m:
                return None
            parsed = json.loads(m.group(0))
            if not isinstance(parsed, dict) or "passed" not in parsed:
                return None
            parsed["model_name"] = resp.model_name
            return parsed
        except Exception as exc:
            logger.debug("VLM post-action verification skipped: %s", exc)
            return None

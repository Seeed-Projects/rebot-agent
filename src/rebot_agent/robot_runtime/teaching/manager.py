"""TeachSessionManager: headless kinesthetic teaching lifecycle orchestrator owned by RobotRuntime.

Coordinates:
- Pre-teach task settlement (`executor.soft_stop_all`)
- Guarded gravity-compensation entry/exit via `SafetySupervisor.enter_teach_mode` / `exit_teach_mode`
- 25Hz background trajectory sampling thread
- Guarded live gripper actuation during teaching (with holding torque to prevent object drops)
- Live step annotations, explicit wait markers, pause/resume posture lock, and optional keyframe snapshots
- Demo segmentation, skill compilation to `data/skills/learned/<slug>/`, and immediate `SkillManager.refresh`
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rebot_agent.core.config import AppConfig
from rebot_agent.core.event_bus import EventBus
from rebot_agent.hardware.base import MotionCommand, MotionCommandType, RobotAdapter
from rebot_agent.robot_runtime.landmarks import (
    LandmarkKind,
    SkillLandmarkManager,
    SpatialLandmark,
    default_approach_offset_for_kind,
    match_landmark_in_list,
    resolve_robot_arm_build,
    slugify_landmark_id,
)
from rebot_agent.robot_runtime.teaching.anchor_extractor import (
    RollingCameraFrame,
    VisualAnchorExtractor,
)
from rebot_agent.robot_runtime.teaching.codec import decode_trajectory_frames
from rebot_agent.robot_runtime.teaching.compiler import (
    DemoToSkillCompiler,
    SemanticEnricher,
    slugify_skill_name,
)
from rebot_agent.robot_runtime.teaching.models import (
    KeyframeAnchor,
    LearnedTrajectoryV1,
    TeachEvent,
    TeachSampleFrame,
    TeachSessionSnapshot,
    TeachSessionState,
)
from rebot_agent.robot_runtime.teaching.optimizer import SkillOptimizer, _match_segments
from rebot_agent.robot_runtime.teaching.segmenter import DemoSegmenter
from rebot_agent.safety.states import SafetyState
from rebot_agent.safety.supervisor import SafetySupervisor
from rebot_agent.world.state_store import WorldStateStore

if TYPE_CHECKING:
    from rebot_agent.calibration.service import CalibrationService
    from rebot_agent.executor.engine import TaskExecutor
    from rebot_agent.robot_runtime.skills.manager import SkillManager
    from rebot_agent.robot_runtime.tools.registry import ToolRegistry
    from rebot_agent.vision.detectors import UnifiedObjectDetector
    from rebot_agent.vision.fastsam import FastSamSegmenter

logger = logging.getLogger("rebot_agent.robot_runtime.teaching")


def _resolve_arm_build(robot: RobotAdapter, config: AppConfig) -> Literal["dm", "rs", "sim"]:
    if robot.is_simulation:
        return "sim"
    combined = f"{robot.adapter_name} {config.hardware.adapter} {config.hardware.model_name}".lower()
    if "b601_rs" in combined or "b601-rs" in combined or combined.strip().endswith(("_rs", "-rs")):
        return "rs"
    return "dm"


class TeachSessionManager:
    """Single-active kinesthetic teaching session controller (zero Web / Agent dependency)."""

    def __init__(
        self,
        *,
        config: AppConfig,
        robot: RobotAdapter,
        safety: SafetySupervisor,
        world: WorldStateStore,
        skill_manager: SkillManager,
        event_bus: EventBus,
        data_dir: Path,
        calibration: CalibrationService | None = None,
        executor: TaskExecutor | None = None,
        semantic_enricher: SemanticEnricher | None = None,
        detector: UnifiedObjectDetector | None = None,
        segmenter: FastSamSegmenter | None = None,
        landmark_manager: SkillLandmarkManager | None = None,
        tool_registry: ToolRegistry | None = None,
    ) -> None:
        self._config = config
        self._robot = robot
        self._safety = safety
        self._world = world
        self._skill_manager = skill_manager
        self._event_bus = event_bus
        self._data_dir = data_dir
        self._calibration = calibration
        self._executor = executor
        self._semantic_enricher = semantic_enricher
        self._detector = detector
        self._segmenter = segmenter
        self._landmarks = landmark_manager
        self._tool_registry = tool_registry
        self._optimizer = SkillOptimizer(
            self._skill_manager,
            self._config.teaching,
            self._config.hardware.arm_limits,
        )

        self._lock = threading.RLock()
        self._state: TeachSessionState = TeachSessionState.IDLE
        self._session_mode: Literal["new_skill", "re_teach_segment"] = "new_skill"
        self._teach_mode: Literal["auto", "trajectory", "waypoint"] = "auto"
        self._target_skill_name: str | None = None
        self._target_segment_id: str | None = None
        self._session_id: str | None = None
        self._goal: str = ""
        self._suggested_name: str = ""
        self._started_mono: float = 0.0
        self._paused_total_sec: float = 0.0
        self._paused_at_mono: float | None = None
        self._capture_keyframes: bool = True
        self._samples: list[TeachSampleFrame] = []
        self._events: list[TeachEvent] = []
        self._keyframes: list[KeyframeAnchor] = []
        self._keyframe_jpegs: dict[str, bytes] = {}
        self._session_landmarks: list[SpatialLandmark] = []
        self._session_staged_approach: dict[str, Any] | None = None
        self._active_tool_block: dict[str, Any] | None = None
        self._tool_steps_count: int = 0
        max_roll = max(
            4,
            int(round(float(config.teaching.rolling_camera_hz) * float(config.teaching.rolling_camera_window_sec))),
        )
        self._rolling_frames: deque[RollingCameraFrame] = deque(maxlen=max_roll)
        self._last_event: str = ""
        self._last_saved_skill: dict[str, Any] | None = None
        self._last_error: str = ""

        self._sampler_stop = threading.Event()
        self._sampler_thread: threading.Thread | None = None
        self._cam_buf_stop = threading.Event()
        self._cam_buf_thread: threading.Thread | None = None
        self._kf_seq: int = 0

        # Auto-abort teaching safely if SafetySupervisor triggers E-Stop / Fault Stop
        self._safety.register_preemption_callback(self._on_safety_preemption)

    def set_executor(self, executor: TaskExecutor) -> None:
        self._executor = executor

    def set_semantic_enricher(self, enricher: SemanticEnricher | None) -> None:
        self._semantic_enricher = enricher

    def set_landmark_manager(self, landmark_manager: SkillLandmarkManager | None) -> None:
        self._landmarks = landmark_manager

    def set_tool_registry(self, tool_registry: ToolRegistry | None) -> None:
        self._tool_registry = tool_registry

    def list_session_landmarks(self) -> list[SpatialLandmark]:
        with self._lock:
            return [lm.model_copy(deep=True) for lm in self._session_landmarks]

    def resolve_session_landmark(self, query: str) -> SpatialLandmark | None:
        with self._lock:
            hit = match_landmark_in_list(self._session_landmarks, query)
            return hit.model_copy(deep=True) if hit is not None else None

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._state in (TeachSessionState.RECORDING, TeachSessionState.PAUSED, TeachSessionState.COMPILING)

    def _rel_time_locked(self) -> float:
        if self._started_mono <= 0.0:
            return 0.0
        now = time.monotonic()
        paused = self._paused_total_sec
        if self._paused_at_mono is not None:
            paused += max(0.0, now - self._paused_at_mono)
        return max(0.0, round(now - self._started_mono - paused, 4))

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            active = self._state in (TeachSessionState.RECORDING, TeachSessionState.PAUSED, TeachSessionState.COMPILING)
            elapsed = self._rel_time_locked() if active else 0.0
            annotations = [e.label for e in self._events if e.kind == "annotation" and e.label][-6:]
            snap = TeachSessionSnapshot(
                active=active,
                session_id=self._session_id if active else None,
                state=self._state,
                mode=self._session_mode if active else "new_skill",
                teach_mode=self._teach_mode if active else "auto",
                target_skill_name=self._target_skill_name if active else None,
                target_segment_id=self._target_segment_id if active else None,
                goal=self._goal if active else "",
                suggested_name=self._suggested_name if active else "",
                elapsed_sec=round(elapsed, 2),
                sample_count=len(self._samples) if active else 0,
                events_count=len(self._events) if active else 0,
                keyframes_count=len(self._keyframes) if active else 0,
                anchors_count=sum(1 for k in self._keyframes if k.trigger == "visual_anchor") if active else 0,
                landmarks_count=len(self._session_landmarks) if active else 0,
                tool_steps_count=self._tool_steps_count if active else 0,
                active_tool_block=dict(self._active_tool_block) if (active and self._active_tool_block) else None,
                has_staged_approach=bool(self._session_staged_approach is not None) if active else False,
                gripper_open_ratio=round(self._world.snapshot().gripper_feedback.open_ratio, 3),
                gripper_compliant=bool(getattr(self._robot, "is_gripper_compliant", False)),
                arm_control_mode=str(getattr(self._robot, "arm_control_mode", "") or ""),
                gravity_comp_active=bool(self._robot.is_gravity_comp_active),
                last_event=self._last_event,
                recent_annotations=annotations,
                last_saved_skill=dict(self._last_saved_skill) if self._last_saved_skill else None,
                error=self._last_error,
            )
            return snap.model_dump()

    def _on_safety_preemption(self, new_state: SafetyState, reason: str) -> None:
        if new_state not in (SafetyState.ESTOP_LATCHED, SafetyState.FAULT_STOP):
            return
        with self._lock:
            if not self.is_active:
                return
            sid = self._session_id
            goal = self._goal
            self._sampler_stop.set()
            self._cam_buf_stop.set()
            self._state = TeachSessionState.IDLE
            self._session_mode = "new_skill"
            self._teach_mode = "auto"
            self._target_skill_name = None
            self._target_segment_id = None
            self._session_id = None
            self._session_landmarks = []
            self._session_staged_approach = None
            self._active_tool_block = None
            self._tool_steps_count = 0
            self._last_error = f"示教因安全事件中止（{new_state.value}）：{reason}"
            self._last_event = self._last_error
        self._event_bus.publish_threadsafe(
            "teaching.cancelled",
            {
                "session_id": sid,
                "goal": goal,
                "reason": f"safety_preempted:{new_state.value}:{reason}",
            },
            source="teaching_manager",
            priority=95,
        )

    def _capture_single_sample_sync(self, *, force: bool = False) -> TeachSampleFrame | None:
        try:
            arm = self._robot.read_arm_state()
            grip = self._robot.read_gripper_feedback()
        except Exception as exc:
            logger.debug("Teach sample telemetry read error: %s", exc)
            return None
        with self._lock:
            if not force and self._state != TeachSessionState.RECORDING:
                return None
            t_rel = self._rel_time_locked()
            frame = TeachSampleFrame(
                t_sec=t_rel,
                joints_rad=[round(float(v), 5) for v in arm.joint_positions_rad],
                ee_pose_xyz=[round(float(arm.ee_pose.x), 5), round(float(arm.ee_pose.y), 5), round(float(arm.ee_pose.z), 5)],
                ee_pose_rpy=[
                    round(float(arm.ee_pose.roll), 5),
                    round(float(arm.ee_pose.pitch), 5),
                    round(float(arm.ee_pose.yaw), 5),
                ],
                gripper_open_ratio=round(float(grip.open_ratio), 4),
                gripper_holding=bool(grip.is_holding_detected),
                joint_torques_nm=[round(float(v), 3) for v in arm.joint_torques_nm],
            )
            self._samples.append(frame)
            return frame

    def _capture_teaching_jpeg(self, *, jpeg_quality: int = 75) -> bytes | None:
        if self._calibration is None:
            return None
        cameras_hub = getattr(self._calibration, "_cameras", None)
        cam_mgr = getattr(self._calibration, "camera", None)
        if (
            cameras_hub is not None
            and (cam_mgr is None or not getattr(cam_mgr, "_capture_frames_is_overridden", lambda: False)())
        ):
            wrist_src = cameras_hub.resolve_camera("wrist", purpose="teach_anchor")
            if wrist_src is not None and wrist_src.driver_name not in ("mock_rgb",):
                raw, _w, _h, _meta = wrist_src.capture_jpeg(
                    view="primary", max_width=640, jpeg_quality=jpeg_quality
                )
                if raw:
                    return bytes(raw)
        if cam_mgr is not None:
            raw, _w, _h, _meta = cam_mgr.capture_frame_jpeg(
                view="primary",
                max_width=640,
                jpeg_quality=jpeg_quality,
                allow_mock=bool(self._robot.is_simulation),
            )
            if raw:
                return bytes(raw)
        return None

    def _capture_keyframe_sync(self, *, trigger: str, label: str = "") -> KeyframeAnchor | None:
        with self._lock:
            if not self._capture_keyframes:
                return None
            if len(self._keyframes) >= int(self._config.teaching.max_keyframes):
                return None
            self._kf_seq += 1
            kf_id = f"kf_{self._kf_seq:03d}"
            t_rel = self._rel_time_locked()

        arm = self._robot.read_arm_state()
        grip = self._robot.read_gripper_feedback()
        world_snap = self._world.snapshot()

        jpeg_bytes: bytes | None = None
        if self._calibration is not None:
            try:
                jpeg_bytes = self._capture_teaching_jpeg(jpeg_quality=75)
            except Exception as exc:
                logger.debug("Optional teaching keyframe camera capture skipped: %s", exc)

        anchor = KeyframeAnchor(
            keyframe_id=kf_id,
            t_sec=t_rel,
            trigger=trigger,
            label=label,
            joints_rad=[round(float(v), 5) for v in arm.joint_positions_rad],
            ee_pose_base_link={
                "x": round(float(arm.ee_pose.x), 4),
                "y": round(float(arm.ee_pose.y), 4),
                "z": round(float(arm.ee_pose.z), 4),
                "roll": round(float(arm.ee_pose.roll), 4),
                "pitch": round(float(arm.ee_pose.pitch), 4),
                "yaw": round(float(arm.ee_pose.yaw), 4),
            },
            gripper_open_ratio=round(float(grip.open_ratio), 3),
            calibration_version=world_snap.calibration_version if world_snap.calibration_valid else None,
        )
        with self._lock:
            self._keyframes.append(anchor)
            if jpeg_bytes:
                self._keyframe_jpegs[kf_id] = jpeg_bytes
        return anchor

    def _start_sampler_thread(self) -> None:
        self._stop_sampler_thread()
        self._sampler_stop.clear()
        period = 1.0 / max(5.0, float(self._config.teaching.sample_hz))
        max_dur = float(self._config.teaching.max_duration_sec)

        def _loop() -> None:
            last_progress_pub = 0.0
            while not self._sampler_stop.is_set():
                t0 = time.monotonic()
                with self._lock:
                    st = self._state
                    elapsed = self._rel_time_locked()
                if st == TeachSessionState.RECORDING:
                    self._capture_single_sample_sync()
                    if elapsed >= max_dur:
                        logger.warning("Teaching session reached max_duration_sec (%.0fs); auto-pausing.", max_dur)
                        with self._lock:
                            self._state = TeachSessionState.PAUSED
                            self._paused_at_mono = time.monotonic()
                            self._last_event = f"已达单次示教最长时长 ({max_dur:.0f}s)，已自动锁定姿态，请说「教完了」保存或「取消示教」。"
                        try:
                            self._robot.pause_gravity_compensation()
                        except Exception:
                            pass
                        self._event_bus.publish_threadsafe(
                            "teaching.progress",
                            self.status_snapshot(),
                            source="teaching_manager",
                            priority=70,
                        )
                    elif t0 - last_progress_pub >= 0.5:
                        last_progress_pub = t0
                        self._event_bus.publish_threadsafe(
                            "teaching.progress",
                            self.status_snapshot(),
                            source="teaching_manager",
                            priority=40,
                        )
                sleep_for = max(0.005, period - (time.monotonic() - t0))
                self._sampler_stop.wait(sleep_for)

        self._sampler_thread = threading.Thread(
            target=_loop,
            name="rebot-teach-sampler",
            daemon=True,
        )
        self._sampler_thread.start()

    def _stop_sampler_thread(self) -> None:
        self._sampler_stop.set()
        self._cam_buf_stop.set()
        t = self._sampler_thread
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        self._sampler_thread = None
        ct = self._cam_buf_thread
        if ct is not None and ct.is_alive():
            ct.join(timeout=1.5)
        self._cam_buf_thread = None

    def _start_rolling_camera_thread(self) -> None:
        """Dedicated low-rate (2Hz) rolling camera snapshot buffer for L2 look-back pre-approach anchor extraction."""
        if not self._capture_keyframes or self._calibration is None:
            return
        cam_mgr = getattr(self._calibration, "camera", None)
        if cam_mgr is None:
            return
        self._cam_buf_stop.clear()
        period = 1.0 / max(0.5, float(self._config.teaching.rolling_camera_hz))

        def _cam_loop() -> None:
            while not self._cam_buf_stop.is_set():
                t0 = time.monotonic()
                with self._lock:
                    st = self._state
                    t_rel = self._rel_time_locked()
                if st == TeachSessionState.RECORDING:
                    try:
                        raw = self._capture_teaching_jpeg(jpeg_quality=72)
                        if raw:
                            arm = self._robot.read_arm_state()
                            rf = RollingCameraFrame(
                                t_sec=t_rel,
                                joints_rad=[round(float(v), 5) for v in arm.joint_positions_rad],
                                ee_pose_base_link={
                                    "x": round(float(arm.ee_pose.x), 4),
                                    "y": round(float(arm.ee_pose.y), 4),
                                    "z": round(float(arm.ee_pose.z), 4),
                                    "roll": round(float(arm.ee_pose.roll), 4),
                                    "pitch": round(float(arm.ee_pose.pitch), 4),
                                    "yaw": round(float(arm.ee_pose.yaw), 4),
                                },
                                jpeg_bytes=bytes(raw),
                            )
                            with self._lock:
                                if self._state == TeachSessionState.RECORDING:
                                    self._rolling_frames.append(rf)
                    except Exception as exc:
                        logger.debug("Rolling teaching camera frame skipped: %s", exc)
                sleep_for = max(0.05, period - (time.monotonic() - t0))
                self._cam_buf_stop.wait(sleep_for)

        self._cam_buf_thread = threading.Thread(
            target=_cam_loop,
            name="rebot-teach-cam-buf",
            daemon=True,
        )
        self._cam_buf_thread.start()

    # --- Public Async Lifecycle API ---

    async def start_session(
        self,
        *,
        goal: str,
        skill_name: str | None = None,
        teach_mode: Literal["auto", "trajectory", "waypoint"] = "auto",
        kp: float | None = None,
        kd: float | None = None,
        capture_keyframes: bool | None = None,
    ) -> dict[str, Any]:
        """Settle running tasks, enter guarded gravity compensation, and begin sampling."""
        if not self._config.teaching.enabled:
            return {"ok": False, "message": "示教功能已在配置中关闭。", "teaching": self.status_snapshot()}

        clean_goal = (goal or "").strip() or "自定义示教动作"
        eff_teach_mode: Literal["auto", "trajectory", "waypoint"] = (
            teach_mode if teach_mode in ("auto", "trajectory", "waypoint") else "auto"
        )
        with self._lock:
            if self.is_active:
                return {
                    "ok": False,
                    "message": f"当前已在示教「{self._goal}」中，请先说「教完了」保存或「取消示教」。",
                    "teaching": self.status_snapshot(),
                }

        # Hard Invariant #5: settle any running robot tasks before releasing arm into compliant gravity comp
        if self._executor is not None:
            await self._executor.soft_stop_all(reason=f"Entering kinesthetic teaching for '{clean_goal}'")

        # If standalone unlimited free-drag mode is active, cleanly hand off (exiting back to SAFE_IDLE/park first)
        if self._safety.is_teach_mode and not self.is_active:
            await asyncio.to_thread(self._safety.exit_teach_mode, reason="handoff_to_teaching")

        # Unified starting posture: always park smoothly via SafetySupervisor before entering teaching mode
        parked_before_teach = False
        if self._config.teaching.park_before_teach:
            park_q = self._robot.get_preset_joints("park")
            if park_q:
                arm_cur = await asyncio.to_thread(self._robot.read_arm_state)
                q_cur = arm_cur.joint_positions_rad[: len(park_q)]
                max_diff = max((abs(float(a) - float(b)) for a, b in zip(q_cur, park_q, strict=True)), default=0.0)
                if max_diff > 0.12:
                    park_cmd = MotionCommand(
                        command_type=MotionCommandType.PARK,
                        speed_scale=0.6,
                        metadata={"phase": "pre_teach_park", "goal": clean_goal},
                    )
                    verdict_p, park_res = await asyncio.to_thread(
                        self._safety.execute_guarded_motion,
                        park_cmd,
                        lambda spd: self._robot.park(speed_scale=spd),
                    )
                    if not verdict_p.allowed:
                        return {
                            "ok": False,
                            "message": f"示教前回停靠位（park）被安全门禁拦截：{verdict_p.reason}",
                            "teaching": self.status_snapshot(),
                        }
                    if park_res is None or not park_res.ok:
                        return {
                            "ok": False,
                            "message": (
                                f"示教前回停靠位（park）失败，未开启示教："
                                f"{park_res.message if park_res else 'park failed'}"
                            ),
                            "teaching": self.status_snapshot(),
                        }
                    parked_before_teach = True

        ok, msg = await asyncio.to_thread(
            self._safety.enter_teach_mode,
            reason=f"kinesthetic_teaching:{clean_goal}",
            kp=kp,
            kd=kd,
        )
        if not ok:
            return {
                "ok": False,
                "message": f"无法开启示教模式：{msg}",
                "teaching": self.status_snapshot(),
            }

        sid = f"teach_{uuid.uuid4().hex[:8]}"
        suggested = slugify_skill_name(skill_name or clean_goal)
        use_kf = self._config.teaching.capture_keyframes if capture_keyframes is None else bool(capture_keyframes)

        with self._lock:
            self._state = TeachSessionState.RECORDING
            self._session_mode = "new_skill"
            self._teach_mode = eff_teach_mode
            self._target_skill_name = None
            self._target_segment_id = None
            self._session_id = sid
            self._goal = clean_goal
            self._suggested_name = suggested
            self._started_mono = time.monotonic()
            self._paused_total_sec = 0.0
            self._paused_at_mono = None
            self._capture_keyframes = use_kf
            self._samples = []
            self._events = []
            self._keyframes = []
            self._keyframe_jpegs = {}
            self._session_landmarks = []
            self._session_staged_approach = None
            self._active_tool_block = None
            self._tool_steps_count = 0
            self._rolling_frames.clear()
            self._kf_seq = 0
            self._last_error = ""
            mode_tag = "打点编排示教" if eff_teach_mode == "waypoint" else "示教"
            self._last_event = f"已开启{mode_tag}：{clean_goal}"

        # Record initial sample and start keyframe immediately
        await asyncio.to_thread(self._capture_single_sample_sync)
        await asyncio.to_thread(self._capture_keyframe_sync, trigger="start", label="示教起点")
        self._start_sampler_thread()
        self._start_rolling_camera_thread()

        snap = self.status_snapshot()
        await self._event_bus.publish(
            "teaching.started",
            {
                "session_id": sid,
                "goal": clean_goal,
                "suggested_name": suggested,
                "teach_mode": eff_teach_mode,
                "keep_voice_awake": bool(self._config.teaching.keep_voice_awake_during_teach),
                "teaching": snap,
            },
            source="teaching_manager",
            priority=80,
        )
        if eff_teach_mode == "waypoint":
            prefix = "已先回到停靠位（park）并进入" if parked_before_teach else "已进入"
            start_msg = (
                f"{prefix}打点编排示教模式（waypoint），请开始编排「{clean_goal}」："
                "拖到关键位置说「记住这里叫 XX」（凹槽/按钮可先说「记进出预备点」），"
                "或说「准备调用某工具 … 好了继续」插入 Tool 步骤，完成后说「教完了」自动生成多步工作流。"
            )
        else:
            start_msg = (
                f"已先回到折叠停靠位（park）并进入重力补偿示教模式，请开始示范「{clean_goal}」。"
                if parked_before_teach
                else f"已在停靠位进入重力补偿示教模式，请开始示范「{clean_goal}」。"
            )
        return {
            "ok": True,
            "session_id": sid,
            "goal": clean_goal,
            "suggested_name": suggested,
            "teach_mode": eff_teach_mode,
            "parked_before_teach": parked_before_teach,
            "message": start_msg,
            "teaching": snap,
        }

    async def control_gripper(
        self,
        action: Literal["open", "close", "half", "set", "release"] = "close",
        *,
        open_ratio: float | None = None,
        label: str = "",
    ) -> dict[str, Any]:
        """Actuate or release gripper safely during active teaching (supports both hand-drag & guarded clamp)."""
        with self._lock:
            if not self.is_active:
                return {"ok": False, "message": "当前未处于示教模式。", "teaching": self.status_snapshot()}

        if action == "release":
            rel_res = await asyncio.to_thread(self._robot.release_gripper_compliant)
            ok_rel = bool(rel_res.get("ok", True))
            msg_rel = str(rel_res.get("message") or "夹爪已释放为柔顺手掰态。")
            if ok_rel:
                with self._lock:
                    self._last_event = "夹爪已释放为手掰柔顺态"
            snap = self.status_snapshot()
            await self._event_bus.publish("teaching.progress", snap, source="teaching_manager", priority=55)
            return {
                "ok": ok_rel,
                "action": "release",
                "gripper_compliant": bool(rel_res.get("gripper_compliant", ok_rel)),
                "message": msg_rel,
                "teaching": snap,
            }

        ratio_map = {"open": 1.0, "close": 0.0, "half": 0.5}
        if action == "set":
            target_ratio = 0.5 if open_ratio is None else max(0.0, min(1.0, float(open_ratio)))
        else:
            target_ratio = ratio_map[action]

        cmd = MotionCommand(
            command_type=MotionCommandType.SET_GRIPPER,
            gripper_open_ratio=target_ratio,
            speed_scale=0.6,
            metadata={"allow_in_teach_mode": True, "source": "teaching_manager"},
        )
        verdict, motion_res = await asyncio.to_thread(
            self._safety.execute_guarded_motion,
            cmd,
            lambda _spd: self._robot.set_gripper(target_ratio),
        )
        if not verdict.allowed:
            return {"ok": False, "message": f"夹爪操作被安全门禁拦截：{verdict.reason}", "teaching": self.status_snapshot()}
        if motion_res is None or not motion_res.ok:
            return {
                "ok": False,
                "message": motion_res.message if motion_res else "夹爪控制失败。",
                "teaching": self.status_snapshot(),
            }

        fb = await asyncio.to_thread(self._robot.read_gripper_feedback)
        action_zh = {"open": "松开", "close": "夹紧", "half": "半开", "set": f"调至 {target_ratio:.0%}"}[action]
        with self._lock:
            t_rel = self._rel_time_locked()
            self._events.append(
                TeachEvent(
                    t_sec=t_rel,
                    kind="gripper",
                    label=label or f"夹爪{action_zh}",
                    payload={
                        "action": action,
                        "open_ratio": round(target_ratio, 3),
                        "measured_open_ratio": round(fb.open_ratio, 3),
                        "is_holding_detected": bool(fb.is_holding_detected),
                    },
                )
            )
            self._last_event = f"夹爪已{action_zh}（开合度 {fb.open_ratio:.0%}）"
        await asyncio.to_thread(self._capture_single_sample_sync)
        await asyncio.to_thread(
            self._capture_keyframe_sync,
            trigger=f"gripper_{action}",
            label=label or f"夹爪{action_zh}",
        )
        snap = self.status_snapshot()
        await self._event_bus.publish("teaching.progress", snap, source="teaching_manager", priority=55)
        return {
            "ok": True,
            "action": action,
            "measured_open_ratio": fb.open_ratio,
            "is_holding_detected": fb.is_holding_detected,
            "message": f"夹爪已{action_zh}。",
            "teaching": snap,
        }

    async def mark_step(self, label: str) -> dict[str, Any]:
        """Attach a live semantic voice/UI annotation and capture an optional keyframe."""
        clean = (label or "").strip()
        if not clean:
            return {"ok": False, "message": "步骤标注内容不能为空。", "teaching": self.status_snapshot()}
        with self._lock:
            if not self.is_active:
                return {"ok": False, "message": "当前未处于示教模式。", "teaching": self.status_snapshot()}
            t_rel = self._rel_time_locked()
            self._events.append(TeachEvent(t_sec=t_rel, kind="annotation", label=clean))
            self._last_event = f"已标记步骤：{clean}"
        await asyncio.to_thread(self._capture_single_sample_sync)
        await asyncio.to_thread(self._capture_keyframe_sync, trigger="annotation", label=clean)
        snap = self.status_snapshot()
        await self._event_bus.publish("teaching.progress", snap, source="teaching_manager", priority=50)
        return {"ok": True, "label": clean, "message": f"已记录步骤标注：{clean}。", "teaching": snap}

    async def mark_anchor(self, *, label: str = "", target_query: str = "") -> dict[str, Any]:
        """Capture an explicit high-priority L2 pre-approach visual anchor snapshot during teaching."""
        with self._lock:
            if not self.is_active:
                return {"ok": False, "message": "当前未处于示教模式。", "teaching": self.status_snapshot()}
            t_rel = self._rel_time_locked()
            clean_label = (label or target_query or "视觉锚点").strip()
            self._events.append(
                TeachEvent(
                    t_sec=t_rel,
                    kind="visual_anchor",
                    label=clean_label,
                    payload={"target_query": (target_query or "").strip()},
                )
            )
            self._last_event = f"已记录 L2 视觉锚点：{clean_label}"
        await asyncio.to_thread(self._capture_single_sample_sync, force=True)
        kf = await asyncio.to_thread(self._capture_keyframe_sync, trigger="visual_anchor", label=clean_label)
        has_img = bool(kf and self._keyframe_jpegs.get(kf.keyframe_id))
        snap = self.status_snapshot()
        await self._event_bus.publish("teaching.progress", snap, source="teaching_manager", priority=55)
        return {
            "ok": True,
            "keyframe_id": kf.keyframe_id if kf else None,
            "image_captured": has_img,
            "label": clean_label,
            "message": (
                f"已记录视觉锚点「{clean_label}」（已抓拍参考画面，继续示范抓取/按键即可）。"
                if has_img
                else f"已记录锚点「{clean_label}」（当前未读到摄像头画面，将仅记录关节位姿）。"
            ),
            "teaching": snap,
        }

    # --- Skill-Scoped Spatial Landmark Marking & Mode-2 Tool Placeholder Insertion ---

    async def stage_landmark_approach(self) -> dict[str, Any]:
        """Stage current arm posture as the two-point safe approach for the next landmark marked in teaching."""
        with self._lock:
            if not self.is_active:
                return {"ok": False, "message": "当前未处于示教模式。", "teaching": self.status_snapshot()}
        arm = await asyncio.to_thread(self._robot.read_arm_state)
        staged = {
            "joints_rad": [round(float(v), 5) for v in arm.joint_positions_rad],
            "ee_pose_base_link": {
                "x": round(float(arm.ee_pose.x), 5),
                "y": round(float(arm.ee_pose.y), 5),
                "z": round(float(arm.ee_pose.z), 5),
                "roll": round(float(arm.ee_pose.roll), 5),
                "pitch": round(float(arm.ee_pose.pitch), 5),
                "yaw": round(float(arm.ee_pose.yaw), 5),
            },
            "captured_while_moving": bool(arm.is_moving),
            "staged_at_wall": time.time(),
        }
        with self._lock:
            self._session_staged_approach = staged
            self._last_event = "已暂存双点进出预备位（下一个打点将自动配对）"
        snap = self.status_snapshot()
        await self._event_bus.publish("teaching.progress", snap, source="teaching_manager", priority=55)
        xyz = staged["ee_pose_base_link"]
        return {
            "ok": True,
            "staged_approach": staged,
            "message": (
                f"已暂存当前位置为双点进出预备位（{xyz['x']:.3f}, {xyz['y']:.3f}, {xyz['z']:.3f} m）。"
                "现在请将机械臂推进到目标点并说「记住这里叫 XX」，系统将自动绑定无碰撞进出路径。"
            ),
            "teaching": snap,
        }

    async def mark_landmark(
        self,
        *,
        name: str,
        kind: LandmarkKind = "pose",
        aliases: list[str] | None = None,
        approach_offset_m: list[float] | None = None,
        retract_offset_m: list[float] | None = None,
        notes: str = "",
        overwrite: bool = True,
        landmark_phase: Literal["approach_then_target", "target", "approach", "retract"] = "approach_then_target",
    ) -> dict[str, Any]:
        """Mark a skill-scoped 6-DoF spatial landmark directly inside the active teaching session."""
        clean_name = (name or "").strip()
        if not clean_name:
            return {"ok": False, "message": "地标名称不能为空。", "teaching": self.status_snapshot()}
        with self._lock:
            if not self.is_active:
                return {"ok": False, "message": "当前未处于示教模式。", "teaching": self.status_snapshot()}

        arm = await asyncio.to_thread(self._robot.read_arm_state)
        grip = await asyncio.to_thread(self._robot.read_gripper_feedback)
        world_snap = self._world.snapshot()

        with self._lock:
            staged = self._session_staged_approach
            self._session_staged_approach = None

        app_joints: list[float] | None = None
        app_pose: dict[str, float] | None = None
        if staged is not None:
            app_joints = [float(v) for v in staged.get("joints_rad") or []] or None
            raw_p = staged.get("ee_pose_base_link")
            if isinstance(raw_p, dict):
                app_pose = {str(k): float(v) for k, v in raw_p.items()}

        eff_offset = (
            [round(float(v), 4) for v in approach_offset_m[:3]]
            if approach_offset_m is not None and len(approach_offset_m) >= 3
            else ([0.0, 0.0, 0.0] if app_joints is not None else default_approach_offset_for_kind(kind))
        )
        eff_retract = (
            [round(float(v), 4) for v in retract_offset_m[:3]]
            if retract_offset_m is not None and len(retract_offset_m) >= 3
            else None
        )
        now = time.time()
        lm = SpatialLandmark(
            landmark_id=slugify_landmark_id(clean_name),
            name=clean_name,
            aliases=[str(a).strip() for a in (aliases or []) if str(a).strip()],
            kind=kind,
            joints_rad=[round(float(v), 5) for v in arm.joint_positions_rad],
            ee_pose_base_link={
                "x": round(float(arm.ee_pose.x), 5),
                "y": round(float(arm.ee_pose.y), 5),
                "z": round(float(arm.ee_pose.z), 5),
                "roll": round(float(arm.ee_pose.roll), 5),
                "pitch": round(float(arm.ee_pose.pitch), 5),
                "yaw": round(float(arm.ee_pose.yaw), 5),
            },
            gripper_open_ratio=round(float(grip.open_ratio), 3),
            approach_joints_rad=app_joints,
            approach_ee_pose_base_link=app_pose,
            approach_offset_m=eff_offset,
            retract_offset_m=eff_retract,
            recorded_mode="simulation" if self._robot.is_simulation else "hardware",
            arm_build=resolve_robot_arm_build(self._robot, self._world),
            recorded_adapter=str(getattr(self._robot, "adapter_name", "") or ""),
            calibration_version=world_snap.calibration_version if world_snap.calibration_valid else None,
            captured_while_moving=bool(arm.is_moving),
            notes=(notes or "").strip(),
            created_at_wall=now,
            updated_at_wall=now,
        )

        with self._lock:
            existing_idx = next(
                (
                    idx
                    for idx, cur in enumerate(self._session_landmarks)
                    if cur.landmark_id == lm.landmark_id or cur.name == lm.name
                ),
                None,
            )
            if existing_idx is not None:
                if not overwrite:
                    return {
                        "ok": False,
                        "message": f"当前示教会话已存在同名地标「{clean_name}」。",
                        "teaching": self.status_snapshot(),
                    }
                prev_lm = self._session_landmarks[existing_idx]
                lm = lm.model_copy(update={"created_at_wall": prev_lm.created_at_wall, "updated_at_wall": now})
                self._session_landmarks[existing_idx] = lm
            else:
                self._session_landmarks.append(lm)

            t_rel = self._rel_time_locked()
            self._events.append(
                TeachEvent(
                    t_sec=t_rel,
                    kind="landmark_mark",
                    label=lm.name,
                    payload={
                        "landmark_id": lm.landmark_id,
                        "name": lm.name,
                        "kind": lm.kind,
                        "landmark_phase": landmark_phase,
                    },
                )
            )
            self._last_event = f"已为本技能打点：{lm.name} ({lm.landmark_id})"

        await asyncio.to_thread(self._capture_single_sample_sync, force=True)
        await asyncio.to_thread(self._capture_keyframe_sync, trigger="annotation", label=f"地标:{lm.name}")
        snap = self.status_snapshot()
        await self._event_bus.publish("teaching.progress", snap, source="teaching_manager", priority=55)
        app_note = "（已配对双点无碰撞预备位）" if lm.approach_joints_rad else ""
        xyz = lm.ee_pose_base_link
        return {
            "ok": True,
            "scope": "teaching_session",
            "landmark": lm.model_dump(),
            "message": (
                f"已为当前示教技能记录空间地标「{lm.name}」(`{lm.landmark_id}`){app_note}，"
                f"末端 ({xyz['x']:.3f}, {xyz['y']:.3f}, {xyz['z']:.3f}) m。"
            ),
            "teaching": snap,
        }

    async def set_landmark_approach(self, name: str) -> dict[str, Any]:
        """Bind current arm posture as the two-point safe approach for an already-marked session landmark."""
        clean = (name or "").strip()
        if not clean:
            return {"ok": False, "message": "请提供要绑定预备位的地标名称。", "teaching": self.status_snapshot()}
        with self._lock:
            if not self.is_active:
                return {"ok": False, "message": "当前未处于示教模式。", "teaching": self.status_snapshot()}
            hit = match_landmark_in_list(self._session_landmarks, clean)
            if hit is None:
                return {
                    "ok": False,
                    "message": f"当前示教会话中未找到地标「{clean}」。",
                    "teaching": self.status_snapshot(),
                }
        arm = await asyncio.to_thread(self._robot.read_arm_state)
        app_q = [round(float(v), 5) for v in arm.joint_positions_rad]
        app_p = {
            "x": round(float(arm.ee_pose.x), 5),
            "y": round(float(arm.ee_pose.y), 5),
            "z": round(float(arm.ee_pose.z), 5),
            "roll": round(float(arm.ee_pose.roll), 5),
            "pitch": round(float(arm.ee_pose.pitch), 5),
            "yaw": round(float(arm.ee_pose.yaw), 5),
        }
        updated: SpatialLandmark | None = None
        with self._lock:
            for idx, cur in enumerate(self._session_landmarks):
                if cur.landmark_id == hit.landmark_id:
                    updated = cur.model_copy(
                        update={
                            "approach_joints_rad": app_q,
                            "approach_ee_pose_base_link": app_p,
                            "updated_at_wall": time.time(),
                        }
                    )
                    self._session_landmarks[idx] = updated
                    self._last_event = f"已绑定地标「{updated.name}」的双点进出预备位"
                    break
        if updated is None:
            return {"ok": False, "message": f"未找到地标「{clean}」。", "teaching": self.status_snapshot()}
        snap = self.status_snapshot()
        await self._event_bus.publish("teaching.progress", snap, source="teaching_manager", priority=55)
        return {
            "ok": True,
            "landmark": updated.model_dump(),
            "message": f"已将当前位姿绑定为地标「{updated.name}」的双点无碰撞进出预备位。",
            "teaching": snap,
        }

    def _is_tool_registered(self, tool_name: str) -> bool:
        if self._tool_registry is None:
            return True
        if self._tool_registry.get(tool_name) is not None:
            return True
        canonical = self._tool_registry.resolve_canonical_skill_id(tool_name)
        return self._tool_registry.get(canonical) is not None

    async def begin_tool_step(
        self,
        *,
        tool_name: str,
        tool_params: dict[str, Any] | None = None,
        param_bindings: dict[str, str] | None = None,
        label: str = "",
    ) -> dict[str, Any]:
        """Start a Mode-2 hand-drag placeholder block; raw frames until `end_tool_step` will be auto-cropped."""
        clean_tool = (tool_name or "").strip()
        if not clean_tool:
            return {"ok": False, "message": "开启 Tool 占位段需要提供 `tool_name`。", "teaching": self.status_snapshot()}
        with self._lock:
            if not self.is_active:
                return {"ok": False, "message": "当前未处于示教模式。", "teaching": self.status_snapshot()}

        # Snapshot boundary frame right before placeholder block begins
        await asyncio.to_thread(self._capture_single_sample_sync, force=True)

        clean_params = dict(tool_params or {})
        clean_bindings = {
            str(k).strip(): str(v).strip()
            for k, v in (param_bindings or {}).items()
            if str(k).strip() and str(v).strip()
        }
        clean_label = (label or "").strip() or f"调用 {clean_tool}"
        with self._lock:
            t_rel = self._rel_time_locked()
            self._events.append(
                TeachEvent(
                    t_sec=t_rel,
                    kind="tool_block_start",
                    label=clean_label,
                    payload={
                        "tool_name": clean_tool,
                        "tool_params": clean_params,
                        "param_bindings": clean_bindings,
                    },
                )
            )
            self._active_tool_block = {
                "tool_name": clean_tool,
                "label": clean_label,
                "started_t_sec": t_rel,
                "tool_params": clean_params,
                "param_bindings": clean_bindings,
            }
            self._tool_steps_count += 1
            self._last_event = f"Tool 占位进行中：{clean_label} ({clean_tool})"

        registered = self._is_tool_registered(clean_tool)
        pending_note = "" if registered else f"（注：`{clean_tool}` 尚未注册，保存时将标为待实装 Tool 步骤）"
        snap = self.status_snapshot()
        await self._event_bus.publish("teaching.progress", snap, source="teaching_manager", priority=60)
        return {
            "ok": True,
            "tool_name": clean_tool,
            "tool_registered": registered,
            "active_tool_block": dict(self._active_tool_block or {}),
            "message": (
                f"已开启 Tool 占位段「{clean_label}」（`{clean_tool}`）{pending_note}。"
                "请直接手拖完成该过渡示范，期间原始轨迹编译时会自动裁剪替换为 Tool 调用；"
                "完成后说「夹好了 / 工具步骤结束」继续后续录制。"
            ),
            "teaching": snap,
        }

    async def end_tool_step(self, *, label: str = "") -> dict[str, Any]:
        """Close the active Mode-2 hand-drag placeholder block and resume normal trajectory recording."""
        with self._lock:
            if not self.is_active:
                return {"ok": False, "message": "当前未处于示教模式。", "teaching": self.status_snapshot()}
            if self._active_tool_block is None:
                return {
                    "ok": False,
                    "message": "当前没有进行中的 Tool 占位段。",
                    "teaching": self.status_snapshot(),
                }
            active_blk = dict(self._active_tool_block)
            t_rel = self._rel_time_locked()
            clean_label = (label or "").strip() or active_blk.get("label") or f"结束 {active_blk['tool_name']}"
            self._events.append(
                TeachEvent(
                    t_sec=t_rel,
                    kind="tool_block_end",
                    label=clean_label,
                    payload={"tool_name": active_blk["tool_name"]},
                )
            )
            self._active_tool_block = None
            self._last_event = f"已结束 Tool 占位段：{active_blk['label']}，恢复正常录制"

        # Capture clean boundary frame right at handover posture
        await asyncio.to_thread(self._capture_single_sample_sync, force=True)
        snap = self.status_snapshot()
        await self._event_bus.publish("teaching.progress", snap, source="teaching_manager", priority=60)
        return {
            "ok": True,
            "closed_tool_block": active_blk,
            "message": (
                f"已结束 Tool 占位段「{active_blk['label']}」（编译时该段手拖帧会自动裁剪为 `{active_blk['tool_name']}` 调用），"
                "现在可以继续示范下一步了。"
            ),
            "teaching": snap,
        }

    async def insert_tool_step(
        self,
        *,
        tool_name: str,
        tool_params: dict[str, Any] | None = None,
        param_bindings: dict[str, str] | None = None,
        label: str = "",
    ) -> dict[str, Any]:
        """Insert a zero-span declarative tool step at the current point (ideal for `waypoint` mode)."""
        clean_tool = (tool_name or "").strip()
        if not clean_tool:
            return {"ok": False, "message": "插入 Tool 步骤需要提供 `tool_name`。", "teaching": self.status_snapshot()}
        with self._lock:
            if not self.is_active:
                return {"ok": False, "message": "当前未处于示教模式。", "teaching": self.status_snapshot()}
            t_rel = self._rel_time_locked()
            clean_params = dict(tool_params or {})
            clean_bindings = {
                str(k).strip(): str(v).strip()
                for k, v in (param_bindings or {}).items()
                if str(k).strip() and str(v).strip()
            }
            clean_label = (label or "").strip() or f"调用 {clean_tool}"
            self._events.append(
                TeachEvent(
                    t_sec=t_rel,
                    kind="tool_step",
                    label=clean_label,
                    payload={
                        "tool_name": clean_tool,
                        "tool_params": clean_params,
                        "param_bindings": clean_bindings,
                    },
                )
            )
            self._tool_steps_count += 1
            self._last_event = f"已插入 Tool 步骤：{clean_label} ({clean_tool})"

        await asyncio.to_thread(self._capture_single_sample_sync, force=True)
        registered = self._is_tool_registered(clean_tool)
        pending_note = "" if registered else f"（注：`{clean_tool}` 尚未注册，将作为待实装 Tool 保存）"
        snap = self.status_snapshot()
        await self._event_bus.publish("teaching.progress", snap, source="teaching_manager", priority=55)
        return {
            "ok": True,
            "tool_name": clean_tool,
            "tool_registered": registered,
            "message": f"已插入 Tool 步骤「{clean_label}」（`{clean_tool}`）{pending_note}。",
            "teaching": snap,
        }

    async def start_segment_reteach(
        self,
        *,
        skill_name: str,
        segment_id: str,
        kp: float | None = None,
        kd: float | None = None,
    ) -> dict[str, Any]:
        """Safely start partial single-segment re-teaching without dropping the elevated arm.

        Moves via SafetySupervisor to the segment's starting posture and holds steady in `PAUSED`
        state until the user supports the arm and confirms `resume`.
        """
        if not self._config.teaching.enabled:
            return {"ok": False, "message": "示教功能已在配置中关闭。", "teaching": self.status_snapshot()}
        with self._lock:
            if self.is_active:
                return {
                    "ok": False,
                    "message": f"当前已在示教「{self._goal}」中，请先结束或取消当前示教。",
                    "teaching": self.status_snapshot(),
                }

        try:
            _entry, raw = self._skill_manager.load_learned_trajectory(skill_name)
            traj = LearnedTrajectoryV1.model_validate(raw)
        except (KeyError, FileNotFoundError, ValueError) as exc:
            return {"ok": False, "message": f"无法加载待重教技能 '{skill_name}'：{exc}", "teaching": self.status_snapshot()}

        matched = _match_segments(traj.segments, segment_id, kind_filter="motion")
        if not matched:
            return {
                "ok": False,
                "message": f"在技能「{traj.display_title}」中未找到可重教的运动段 '{segment_id}'。",
                "teaching": self.status_snapshot(),
            }
        target_seg = matched[0]
        frames = decode_trajectory_frames(traj.frames_encoded)
        dof = int(traj.dof)
        f_start = max(0, min(frames.shape[0] - 1, int(target_seg.frame_start or 0)))
        q_seg_start = [float(v) for v in frames[f_start, :dof]]

        if self._executor is not None:
            await self._executor.soft_stop_all(reason=f"Preparing segment re-teach for '{skill_name}:{target_seg.segment_id}'")

        # Drop-proof POS_VEL -> MIT preparation: NEVER switch POS_VEL -> MIT while elevated in mid-air!
        # If the hardware adapter runs normal motion in POS_VEL, fold safely to `park` first,
        # switch to stiff MIT+g(q) hold at `park`, and THEN smoothly raise to `q_seg_start` in MIT.
        prep_mit_fn = getattr(self._robot, "prepare_mit_mode_at_park", None)
        restore_mode_fn = getattr(self._robot, "restore_configured_arm_mode_at_park", None)
        switched_mit_for_reteach = False
        if callable(prep_mit_fn) and str(getattr(self._robot, "arm_control_mode", "") or "") != "mit":
            park_q = self._robot.get_preset_joints("park")
            if park_q:
                arm_cur = await asyncio.to_thread(self._robot.read_arm_state)
                q_cur = arm_cur.joint_positions_rad[: len(park_q)]
                max_diff = max((abs(float(a) - float(b)) for a, b in zip(q_cur, park_q, strict=True)), default=0.0)
                if max_diff > 0.12:
                    park_cmd = MotionCommand(
                        command_type=MotionCommandType.PARK,
                        speed_scale=0.6,
                        metadata={"phase": "pre_reteach_park", "skill_name": skill_name, "segment_id": target_seg.segment_id},
                    )
                    verdict_p, park_res = await asyncio.to_thread(
                        self._safety.execute_guarded_motion,
                        park_cmd,
                        lambda spd: self._robot.park(speed_scale=spd),
                    )
                    if not verdict_p.allowed:
                        return {
                            "ok": False,
                            "message": f"单段重教前回停靠位（park）被安全门禁拦截：{verdict_p.reason}",
                            "teaching": self.status_snapshot(),
                        }
                    if park_res is None or not park_res.ok:
                        return {
                            "ok": False,
                            "message": f"单段重教前回停靠位（park）失败：{park_res.message if park_res else 'park failed'}",
                            "teaching": self.status_snapshot(),
                        }
            prep_res = await asyncio.to_thread(prep_mit_fn)
            if not bool(prep_res.get("ok")):
                return {
                    "ok": False,
                    "message": str(prep_res.get("message") or "停靠位切入 MIT 模式失败，已取消单段重教。"),
                    "teaching": self.status_snapshot(),
                }
            switched_mit_for_reteach = bool(prep_res.get("switched", False))

        # Guarded move to segment start posture (now safely inside MIT+g(q) when on hardware!)
        cmd_start = MotionCommand(
            command_type=MotionCommandType.MOVE_JOINTS,
            target_joints_rad=q_seg_start,
            speed_scale=0.5,
            metadata={"phase": "pre_reteach_move", "skill_name": skill_name, "segment_id": target_seg.segment_id},
        )
        verdict, move_res = await asyncio.to_thread(
            self._safety.execute_guarded_motion,
            cmd_start,
            lambda spd: self._robot.move_joints(q_seg_start, speed_scale=spd),
        )
        if not verdict.allowed:
            if switched_mit_for_reteach and callable(restore_mode_fn):
                await asyncio.to_thread(restore_mode_fn)
            return {"ok": False, "message": f"移至重教段起点被安全门禁拦截：{verdict.reason}", "teaching": self.status_snapshot()}
        if move_res is None or not move_res.ok:
            if switched_mit_for_reteach and callable(restore_mode_fn):
                await asyncio.to_thread(restore_mode_fn)
            return {
                "ok": False,
                "message": f"移至重教段起点失败：{move_res.message if move_res else 'move failed'}",
                "teaching": self.status_snapshot(),
            }

        ok, msg = await asyncio.to_thread(
            self._safety.enter_teach_mode,
            reason=f"re_teach_segment:{skill_name}:{target_seg.segment_id}",
            kp=kp,
            kd=kd,
            park_first=False,
        )
        if not ok:
            if switched_mit_for_reteach and callable(restore_mode_fn):
                await asyncio.to_thread(restore_mode_fn)
            return {"ok": False, "message": f"无法进入单段重教模式：{msg}", "teaching": self.status_snapshot()}

        # CRITICAL SAFETY: immediately lock steady in PAUSED posture so elevated arm NEVER sags before user holds it!
        await asyncio.to_thread(self._robot.pause_gravity_compensation)

        sid = f"reteach_{uuid.uuid4().hex[:8]}"
        now_m = time.monotonic()
        with self._lock:
            self._state = TeachSessionState.PAUSED
            self._session_mode = "re_teach_segment"
            self._target_skill_name = traj.skill_name
            self._target_segment_id = target_seg.segment_id
            self._session_id = sid
            self._goal = f"{traj.display_title} · 重教「{target_seg.title}」"
            self._suggested_name = traj.skill_name
            self._started_mono = now_m
            self._paused_total_sec = 0.0
            self._paused_at_mono = now_m
            self._capture_keyframes = bool(self._config.teaching.capture_keyframes)
            self._samples = []
            self._events = []
            self._keyframes = []
            self._keyframe_jpegs = {}
            self._rolling_frames.clear()
            self._kf_seq = 0
            self._last_error = ""
            self._last_event = f"已就位并锁稳在「{target_seg.title}」起点，请扶好机械臂后说「继续」开始重教"

        await asyncio.to_thread(self._capture_single_sample_sync, force=True)
        self._start_sampler_thread()
        self._start_rolling_camera_thread()

        snap = self.status_snapshot()
        await self._event_bus.publish("teaching.started", {"session_id": sid, "mode": "re_teach_segment", "teaching": snap}, source="teaching_manager", priority=80)
        return {
            "ok": True,
            "session_id": sid,
            "mode": "re_teach_segment",
            "skill_name": traj.skill_name,
            "segment_id": target_seg.segment_id,
            "segment_title": target_seg.title,
            "message": (
                f"已将机械臂平滑移至「{target_seg.title}」起点并原地锁稳（零下坠）。"
                "请用手扶好机械臂后说「继续」（或点击恢复拖动）开始重教这一段，完成后说「教完了」自动替换保存。"
            ),
            "teaching": snap,
        }

    # --- Post-Teaching Optimization / Refinement / Rollback Facades ---

    async def optimize_skill(
        self,
        skill_name: str,
        *,
        mode: Literal["simplify_transit", "direct_transit", "smooth_all"] = "simplify_transit",
        segment_target: str | None = None,
        simplify_tol_rad: float = 0.06,
        drop_short_waits_sec: float | None = None,
    ) -> dict[str, Any]:
        report = await asyncio.to_thread(
            self._optimizer.optimize_trajectory,
            skill_name,
            mode=mode,
            segment_target=segment_target,
            simplify_tol_rad=simplify_tol_rad,
            drop_short_waits_sec=drop_short_waits_sec,
        )
        return {"ok": True, **report.model_dump()}

    async def refine_skill(self, skill_name: str, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._optimizer.refine, skill_name, **kwargs)

    async def rollback_skill(self, skill_name: str, *, revision_id: str | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(self._optimizer.rollback, skill_name, revision_id=revision_id)

    async def add_wait(self, duration_sec: float, *, label: str = "") -> dict[str, Any]:
        """Insert an explicit parameterized wait segment at the current point in the demonstration."""
        dur = max(0.3, min(300.0, float(duration_sec)))
        with self._lock:
            if not self.is_active:
                return {"ok": False, "message": "当前未处于示教模式。", "teaching": self.status_snapshot()}
            t_rel = self._rel_time_locked()
            text = label.strip() or f"等待 {dur:g} 秒"
            self._events.append(
                TeachEvent(
                    t_sec=t_rel,
                    kind="explicit_wait",
                    label=text,
                    payload={"duration_sec": round(dur, 2)},
                )
            )
            self._last_event = f"已添加等待：{dur:g} 秒"
        await asyncio.to_thread(self._capture_single_sample_sync)
        snap = self.status_snapshot()
        await self._event_bus.publish("teaching.progress", snap, source="teaching_manager", priority=50)
        return {"ok": True, "duration_sec": round(dur, 2), "message": f"已记录等待 {dur:g} 秒。", "teaching": snap}

    async def pause_session(self, *, reason: str = "user_paused") -> dict[str, Any]:
        """Temporarily lock arm posture in MIT mode (zero mode-switch, zero drop) and pause recording."""
        with self._lock:
            if self._state != TeachSessionState.RECORDING:
                return {"ok": False, "message": "当前不在录制状态。", "teaching": self.status_snapshot()}
            self._state = TeachSessionState.PAUSED
            self._paused_at_mono = time.monotonic()
            self._events.append(TeachEvent(t_sec=self._rel_time_locked(), kind="pause", label=reason))
            self._last_event = "示教已暂停并原地锁稳机械臂"
        await asyncio.to_thread(self._robot.pause_gravity_compensation)
        snap = self.status_snapshot()
        await self._event_bus.publish("teaching.progress", snap, source="teaching_manager", priority=65)
        return {
            "ok": True,
            "message": "已帮你先锁住当前位置，说「继续」可恢复拖动，或说「教完了」保存技能。",
            "teaching": snap,
        }

    async def resume_session(self) -> dict[str, Any]:
        """Smoothly re-enter compliant gravity compensation and resume recording after a pause."""
        with self._lock:
            if self._state != TeachSessionState.PAUSED:
                return {"ok": False, "message": "当前不在暂停状态。", "teaching": self.status_snapshot()}
        res = await asyncio.to_thread(self._robot.resume_gravity_compensation)
        if not res.get("ok"):
            return {"ok": False, "message": str(res.get("message") or "恢复重力补偿失败。"), "teaching": self.status_snapshot()}
        with self._lock:
            if self._paused_at_mono is not None:
                self._paused_total_sec += max(0.0, time.monotonic() - self._paused_at_mono)
                self._paused_at_mono = None
            self._state = TeachSessionState.RECORDING
            self._events.append(TeachEvent(t_sec=self._rel_time_locked(), kind="resume", label="继续示教"))
            self._last_event = "已恢复重力补偿拖动录制"
        snap = self.status_snapshot()
        await self._event_bus.publish("teaching.progress", snap, source="teaching_manager", priority=65)
        return {"ok": True, "message": "已恢复重力补偿，请继续拖动示范。", "teaching": snap}

    async def record_mock_drag(
        self,
        *,
        joints_rad: list[float] | None = None,
        pose_xyz: list[float] | None = None,
        gripper_open_ratio: float | None = None,
        step_label: str = "",
    ) -> dict[str, Any]:
        """Simulation-only helper to simulate a human dragging the arm during an active teaching session."""
        if not self._robot.is_simulation:
            return {"ok": False, "message": "真机模式不支持虚拟拖动接口，请直接手扶机械臂拖动。"}
        drag_fn = getattr(self._robot, "simulate_manual_drag", None)
        if not callable(drag_fn):
            return {"ok": False, "message": "当前仿真适配器未实现虚拟拖动钩子。"}
        with self._lock:
            if self._state != TeachSessionState.RECORDING:
                return {"ok": False, "message": "当前未处于示教录制中。"}
        arm = await asyncio.to_thread(
            drag_fn,
            joints_rad=joints_rad,
            pose_xyz=pose_xyz,
            gripper_open_ratio=gripper_open_ratio,
        )
        self._world.update_arm_state(arm)
        self._world.update_gripper_feedback(self._robot.read_gripper_feedback())
        await asyncio.to_thread(self._capture_single_sample_sync)
        if step_label.strip():
            await self.mark_step(step_label.strip())
        return {
            "ok": True,
            "arm_state": arm.model_dump(),
            "teaching": self.status_snapshot(),
        }

    async def finish_session(
        self,
        *,
        skill_name: str | None = None,
        description: str | None = None,
        trigger_phrases: list[str] | None = None,
        overwrite: bool = True,
        compile_mode: Literal["auto", "trajectory", "waypoint"] | None = None,
    ) -> dict[str, Any]:
        """Lock arm, segment & compile demonstration into `data/skills/learned/<slug>/`, and hot-load."""
        with self._lock:
            if self._state not in (TeachSessionState.RECORDING, TeachSessionState.PAUSED):
                return {"ok": False, "message": "当前没有正在进行的示教会话。", "teaching": self.status_snapshot()}
            self._state = TeachSessionState.COMPILING

        # Capture final sample & end keyframe before stopping sampler & locking arm
        await asyncio.to_thread(self._capture_single_sample_sync, force=True)
        await asyncio.to_thread(self._capture_keyframe_sync, trigger="end", label="示教终点")
        self._stop_sampler_thread()

        await asyncio.to_thread(self._safety.exit_teach_mode, reason="teaching_finished")

        with self._lock:
            sid = self._session_id
            mode = self._session_mode
            recorded_teach_mode = self._teach_mode
            target_skill = self._target_skill_name
            target_seg = self._target_segment_id
            goal = self._goal
            suggested = self._suggested_name
            samples = list(self._samples)
            events = list(self._events)
            keyframes = list(self._keyframes)
            kf_jpegs = dict(self._keyframe_jpegs)
            rolling = list(self._rolling_frames)
            session_landmarks = [lm.model_copy(deep=True) for lm in self._session_landmarks]

        # Branch A: Partial single-segment re-teach splice into existing skill
        if mode == "re_teach_segment" and target_skill and target_seg:
            try:
                replaced = await asyncio.to_thread(
                    self._optimizer.replace_segment,
                    target_skill,
                    target_seg,
                    new_samples=samples,
                    new_keyframes=keyframes,
                    new_keyframe_jpegs=kf_jpegs,
                )
                with self._lock:
                    self._state = TeachSessionState.IDLE
                    self._session_mode = "new_skill"
                    self._target_skill_name = None
                    self._target_segment_id = None
                    self._session_id = None
                    self._last_event = str(replaced.get("message") or "单段重教已完成。")
                    self._last_error = ""
                await self._event_bus.publish(
                    "teaching.skill_saved",
                    {"session_id": sid, "mode": "re_teach_segment", "result": replaced},
                    source="teaching_manager",
                    priority=80,
                )
                return {**replaced, "teaching": self.status_snapshot()}
            except Exception as exc:
                with self._lock:
                    self._state = TeachSessionState.IDLE
                    self._session_mode = "new_skill"
                    self._target_skill_name = None
                    self._target_segment_id = None
                    self._session_id = None
                    self._last_error = str(exc)
                    self._last_event = f"单段重教替换失败：{exc}"
                return {
                    "ok": False,
                    "message": f"机械臂已安全锁稳，但单段重教替换失败：{exc}",
                    "teaching": self.status_snapshot(),
                }

        # Branch B: Compile brand-new learned skill (auto-dispatches pure L1 vs multi-step hybrid DAG)
        try:
            world_snap = self._world.snapshot()
            recorded_mode: Literal["hardware", "simulation"] = (
                "simulation" if self._robot.is_simulation else "hardware"
            )
            arm_build = _resolve_arm_build(self._robot, self._config)
            target_slug = slugify_skill_name(skill_name or suggested or goal)
            eff_teach_mode: Literal["auto", "trajectory", "waypoint"] = (
                compile_mode
                if compile_mode in ("trajectory", "waypoint")
                else recorded_teach_mode
            )

            segmenter = DemoSegmenter(self._config.teaching, self._config.hardware.arm_limits)
            traj, seg_warnings = segmenter.segment(
                skill_name=target_slug,
                display_title=goal,
                goal=goal,
                samples=samples,
                events=events,
                keyframes=keyframes,
                recorded_mode=recorded_mode,
                recorded_adapter=self._robot.adapter_name,
                arm_build=arm_build,
                calibration_version=world_snap.calibration_version if world_snap.calibration_valid else None,
                teach_mode=eff_teach_mode,
            )

            # Only invoke legacy L2 wrist-cam visual anchor extractor when user explicitly marked visual_anchor
            # AND we are not in hybrid tool/waypoint mode. Default simple L1 stays cleanly visual_alignment="off".
            has_explicit_anchor = any(e.kind == "visual_anchor" for e in events)
            has_tool_calls = any(s.kind == "tool_call" for s in traj.segments)
            if has_explicit_anchor and eff_teach_mode != "waypoint" and not has_tool_calls:
                anchor_extractor = VisualAnchorExtractor(
                    self._config.teaching,
                    detector=self._detector,
                    segmenter=self._segmenter,
                )
                traj, kf_jpegs, anchor_warnings = await asyncio.to_thread(
                    anchor_extractor.enrich_trajectory,
                    trajectory=traj,
                    keyframe_jpegs=kf_jpegs,
                    rolling_frames=rolling,
                )
                seg_warnings.extend(anchor_warnings)
            else:
                traj = traj.model_copy(update={"visual_alignment_mode": "off"})

            compiler = DemoToSkillCompiler(
                learned_skills_dir=self._skill_manager.learned_skills_dir,
                data_dir=self._data_dir,
                default_replay_speed_scale=self._config.teaching.default_replay_speed_scale,
                archive_raw_episode=self._config.teaching.archive_raw_episode,
                semantic_enricher=self._semantic_enricher,
            )
            compiled = await compiler.compile_and_save(
                trajectory=traj,
                keyframe_jpegs=kf_jpegs,
                raw_samples=samples,
                raw_events=events,
                explicit_slug=skill_name,
                explicit_description=description,
                explicit_triggers=trigger_phrases,
                overwrite=overwrite,
                warnings=seg_warnings,
                landmarks=session_landmarks,
                available_tool_resolver=self._is_tool_registered,
            )

            # Hot-load into SkillManager immediately so next user turn can execute it!
            self._skill_manager.refresh(notify=True)
            compiled_dict = compiled.model_dump()
            with self._lock:
                self._state = TeachSessionState.IDLE
                self._session_mode = "new_skill"
                self._teach_mode = "auto"
                self._target_skill_name = None
                self._target_segment_id = None
                self._session_id = None
                self._session_landmarks = []
                self._session_staged_approach = None
                self._active_tool_block = None
                self._tool_steps_count = 0
                self._last_saved_skill = compiled_dict
                self._last_event = f"已学会并保存本地技能：{compiled.skill_name}（{compiled.display_title}）"
                self._last_error = ""

            await self._event_bus.publish(
                "teaching.skill_saved",
                {
                    "session_id": sid,
                    "goal": goal,
                    "skill": compiled_dict,
                },
                source="teaching_manager",
                priority=80,
            )
            extra_parts: list[str] = []
            if compiled.compiled_style == "hybrid_waypoint_tools":
                extra_parts.append(f"打点编排 {compiled.workflow_steps_count} 步工作流")
            elif compiled.compiled_style == "hybrid_trajectory_tools":
                extra_parts.append(f"轨迹+Tool 混合 {compiled.workflow_steps_count} 步工作流")
            if compiled.landmarks_saved > 0:
                extra_parts.append(f"含 {compiled.landmarks_saved} 个技能空间地标")
            if compiled.visual_anchors_count > 0:
                extra_parts.append(f"含 {compiled.visual_anchors_count} 个 L2 视觉锚点")
            if compiled.pending_tools:
                extra_parts.append(f"待实装 Tool: {', '.join(compiled.pending_tools)}")
            hint = f"（{'，'.join(extra_parts)}）" if extra_parts else ""
            return {
                "ok": True,
                "skill": compiled_dict,
                "message": (
                    f"好了，我已经学会「{compiled.display_title}」{hint}，并且把它保存在本地 skill（{compiled.skill_name}）了，"
                    + (
                        "待对应 Tool 注册上线后即可运行。"
                        if compiled.pending_tools
                        else "下次你可以直接让我完成这个任务咯，现在你可以试试。"
                    )
                ),
                "teaching": self.status_snapshot(),
            }
        except Exception as exc:
            logger.warning("Failed to compile taught demonstration '%s': %s", goal, exc)
            with self._lock:
                self._state = TeachSessionState.IDLE
                self._teach_mode = "auto"
                self._session_id = None
                self._session_landmarks = []
                self._session_staged_approach = None
                self._active_tool_block = None
                self._tool_steps_count = 0
                self._last_error = str(exc)
                self._last_event = f"示教保存失败：{exc}"
            await self._event_bus.publish(
                "teaching.cancelled",
                {"session_id": sid, "goal": goal, "reason": f"compile_failed:{exc}"},
                source="teaching_manager",
                priority=75,
            )
            return {
                "ok": False,
                "message": f"示教已安全锁稳，但技能编译未完成：{exc}",
                "teaching": self.status_snapshot(),
            }

    async def cancel_session(self, *, reason: str = "user_cancelled") -> dict[str, Any]:
        """Safely abort active teaching session, lock arm, and discard unsaved buffers."""
        self._stop_sampler_thread()
        await asyncio.to_thread(self._safety.exit_teach_mode, reason=f"teaching_cancelled:{reason}")
        with self._lock:
            was_active = self.is_active
            sid = self._session_id
            goal = self._goal
            self._state = TeachSessionState.IDLE
            self._session_mode = "new_skill"
            self._teach_mode = "auto"
            self._target_skill_name = None
            self._target_segment_id = None
            self._session_id = None
            self._samples = []
            self._events = []
            self._keyframes = []
            self._keyframe_jpegs = {}
            self._session_landmarks = []
            self._session_staged_approach = None
            self._active_tool_block = None
            self._tool_steps_count = 0
            self._rolling_frames.clear()
            self._last_event = f"已取消示教（{reason}）" if was_active else self._last_event
        await self._event_bus.publish(
            "teaching.cancelled",
            {"session_id": sid, "goal": goal, "reason": reason},
            source="teaching_manager",
            priority=75,
        )
        return {
            "ok": True,
            "cancelled": was_active,
            "message": "已取消本次示教，机械臂已安全锁稳。" if was_active else "当前没有进行中的示教。",
            "teaching": self.status_snapshot(),
        }

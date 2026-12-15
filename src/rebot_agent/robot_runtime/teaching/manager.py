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
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rebot_agent.core.config import AppConfig
from rebot_agent.core.event_bus import EventBus
from rebot_agent.hardware.base import MotionCommand, MotionCommandType, RobotAdapter
from rebot_agent.robot_runtime.teaching.compiler import (
    DemoToSkillCompiler,
    SemanticEnricher,
    slugify_skill_name,
)
from rebot_agent.robot_runtime.teaching.models import (
    KeyframeAnchor,
    TeachEvent,
    TeachSampleFrame,
    TeachSessionSnapshot,
    TeachSessionState,
)
from rebot_agent.robot_runtime.teaching.segmenter import DemoSegmenter
from rebot_agent.safety.states import SafetyState
from rebot_agent.safety.supervisor import SafetySupervisor
from rebot_agent.world.state_store import WorldStateStore

if TYPE_CHECKING:
    from rebot_agent.calibration.service import CalibrationService
    from rebot_agent.executor.engine import TaskExecutor
    from rebot_agent.robot_runtime.skills.manager import SkillManager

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

        self._lock = threading.RLock()
        self._state: TeachSessionState = TeachSessionState.IDLE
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
        self._last_event: str = ""
        self._last_saved_skill: dict[str, Any] | None = None
        self._last_error: str = ""

        self._sampler_stop = threading.Event()
        self._sampler_thread: threading.Thread | None = None
        self._kf_seq: int = 0

        # Auto-abort teaching safely if SafetySupervisor triggers E-Stop / Fault Stop
        self._safety.register_preemption_callback(self._on_safety_preemption)

    def set_executor(self, executor: TaskExecutor) -> None:
        self._executor = executor

    def set_semantic_enricher(self, enricher: SemanticEnricher | None) -> None:
        self._semantic_enricher = enricher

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
                goal=self._goal if active else "",
                suggested_name=self._suggested_name if active else "",
                elapsed_sec=round(elapsed, 2),
                sample_count=len(self._samples) if active else 0,
                events_count=len(self._events) if active else 0,
                keyframes_count=len(self._keyframes) if active else 0,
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
            self._state = TeachSessionState.IDLE
            self._session_id = None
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
            cam_mgr = getattr(self._calibration, "camera", None)
            if cam_mgr is not None:
                try:
                    raw, _w, _h, _meta = cam_mgr.capture_frame_jpeg(
                        view="primary",
                        max_width=640,
                        jpeg_quality=75,
                        allow_mock=bool(self._robot.is_simulation),
                    )
                    if raw:
                        jpeg_bytes = bytes(raw)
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
        t = self._sampler_thread
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        self._sampler_thread = None

    # --- Public Async Lifecycle API ---

    async def start_session(
        self,
        *,
        goal: str,
        skill_name: str | None = None,
        kp: float | None = None,
        kd: float | None = None,
        capture_keyframes: bool | None = None,
    ) -> dict[str, Any]:
        """Settle running tasks, enter guarded gravity compensation, and begin sampling."""
        if not self._config.teaching.enabled:
            return {"ok": False, "message": "示教功能已在配置中关闭。", "teaching": self.status_snapshot()}

        clean_goal = (goal or "").strip() or "自定义示教动作"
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
            self._kf_seq = 0
            self._last_error = ""
            self._last_event = f"已开启示教：{clean_goal}"

        # Record initial sample and start keyframe immediately
        await asyncio.to_thread(self._capture_single_sample_sync)
        await asyncio.to_thread(self._capture_keyframe_sync, trigger="start", label="示教起点")
        self._start_sampler_thread()

        snap = self.status_snapshot()
        await self._event_bus.publish(
            "teaching.started",
            {
                "session_id": sid,
                "goal": clean_goal,
                "suggested_name": suggested,
                "keep_voice_awake": bool(self._config.teaching.keep_voice_awake_during_teach),
                "teaching": snap,
            },
            source="teaching_manager",
            priority=80,
        )
        return {
            "ok": True,
            "session_id": sid,
            "goal": clean_goal,
            "suggested_name": suggested,
            "parked_before_teach": parked_before_teach,
            "message": (
                f"已先回到折叠停靠位（park）并进入重力补偿示教模式，请开始示范「{clean_goal}」。"
                if parked_before_teach
                else f"已在停靠位进入重力补偿示教模式，请开始示范「{clean_goal}」。"
            ),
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
            goal = self._goal
            suggested = self._suggested_name
            samples = list(self._samples)
            events = list(self._events)
            keyframes = list(self._keyframes)
            kf_jpegs = dict(self._keyframe_jpegs)

        try:
            world_snap = self._world.snapshot()
            recorded_mode: Literal["hardware", "simulation"] = (
                "simulation" if self._robot.is_simulation else "hardware"
            )
            arm_build = _resolve_arm_build(self._robot, self._config)
            target_slug = slugify_skill_name(skill_name or suggested or goal)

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
            )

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
            )

            # Hot-load into SkillManager immediately so next user turn can execute it!
            self._skill_manager.refresh(notify=True)
            compiled_dict = compiled.model_dump()
            with self._lock:
                self._state = TeachSessionState.IDLE
                self._session_id = None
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
            return {
                "ok": True,
                "skill": compiled_dict,
                "message": (
                    f"好了，我已经学会「{compiled.display_title}」，并且把它保存在本地 skill（{compiled.skill_name}）了，"
                    "下次你可以直接让我完成这个任务咯，现在你可以试试。"
                ),
                "teaching": self.status_snapshot(),
            }
        except Exception as exc:
            logger.warning("Failed to compile taught demonstration '%s': %s", goal, exc)
            with self._lock:
                self._state = TeachSessionState.IDLE
                self._session_id = None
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
            self._session_id = None
            self._samples = []
            self._events = []
            self._keyframes = []
            self._keyframe_jpegs = {}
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

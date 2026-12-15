"""Guarded playback skill for kinesthetically learned skills (`learned.replay` -> MCP `replay_learned_skill`).

Replays segmented `LearnedTrajectoryV1` bundles (`motion` + `gripper` + parameterized `wait`)
with full SafetySupervisor enforcement:
- Honest sim-vs-real isolation (blocks simulation recordings on real hardware by default)
- Hardware build compatibility check (DM vs RS joint-frame guard)
- Folded-posture safe transition before start pose
- Per-frame `SafetySupervisor.execute_guarded_motion()` + `stream_joint_target()`
- Real-hardware motor temperature watch & velocity-bounded pacing
- Millisecond cancellation during both trajectory streaming and dwell waits
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.hardware.base import MotionCommand, MotionCommandType
from rebot_agent.robot_runtime.teaching.codec import compute_replay_frame_dt, decode_trajectory_frames
from rebot_agent.robot_runtime.teaching.models import LearnedTrajectoryV1
from rebot_agent.skills.sdk import (
    BaseSkill,
    HardwareResource,
    SafetyLevel,
    SideEffectLevel,
    SkillContext,
    SkillErrorCode,
    SkillManifest,
    SkillResult,
)

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.skills.manager import SkillManager

logger = logging.getLogger("rebot_agent.skills.learned_replay")

_THERMAL_LIMITS_C: dict[str, tuple[float, float]] = {
    "dm": (57.0, 61.0),
    "rs": (135.0, 140.0),
}


class LearnedReplayInput(BaseModel):
    skill_name: str = Field(
        ...,
        min_length=1,
        description="已学习并保存在本地 data/skills/learned/ 中的技能名称（slug，如 'make-coffee'）。",
    )
    speed_scale: float = Field(
        default=0.65,
        ge=0.1,
        le=1.0,
        description="回放速度安全倍率（0.1~1.0，默认 0.65；实机仍严格受配置中的硬件安全速度上限约束）。",
    )
    wait_scale: float = Field(
        default=1.0,
        ge=0.1,
        le=3.0,
        description="等待段全局时长缩放倍率（默认 1.0）。",
    )
    wait_overrides: dict[str, float] = Field(
        default_factory=dict,
        description="按参数名覆盖指定等待段的时长（秒），例如 {'wait_1_sec': 12.0}。",
    )
    return_posture: Literal["keep", "home", "park"] = Field(
        default="keep",
        description="回放完成后的收尾姿态：keep（原地保持）| home（回温和待机位）| park（折叠停靠）。",
    )
    allow_cross_mode: bool = Field(
        default=False,
        description="仅当用户明确确认后，才允许将仿真录制的轨迹以低速在真机回放（默认严禁 False）。",
    )


class LearnedReplayOutput(BaseModel):
    skill_name: str
    display_title: str
    recorded_mode: str
    segments_executed: int
    frames_executed: int
    gripper_actions_executed: int
    wait_sec_executed: float
    duration_sec: float
    warnings: list[str] = Field(default_factory=list)


class LearnedTrajectoryReplaySkill(BaseSkill[LearnedReplayInput, LearnedReplayOutput]):
    """Plays kinesthetically learned skills safely through SafetySupervisor & MotionGuard."""

    input_model = LearnedReplayInput
    output_model = LearnedReplayOutput

    def __init__(self, skill_manager: SkillManager) -> None:
        super().__init__()
        self._skill_manager = skill_manager

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="learned.replay",
            name="习得技能安全回放",
            description=(
                "安全回放通过人工拖动示教保存在本地 data/skills/learned/ 中的分段技能（含轨迹运动段、夹爪开合动作与可调等待段），"
                "支持调速 (speed_scale)、覆盖等待时长 (wait_overrides) 与多技能 DAG 组合编排，全程受 SafetySupervisor 门禁与温控保护。"
            ),
            version="1.0.0",
            implementation_mode="hybrid",
            category="learned",
            preconditions=["safety_ready"],
            expected_postconditions=[],
            required_resources=[HardwareResource.ARM_MOTION, HardwareResource.GRIPPER],
            required_hardware=["arm"],
            optional_hardware=["gripper"],
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.PHYSICAL_STATE_CHANGE,
            timeout_sec=240.0,
            cancellable=True,
            concurrent_allowed=False,
            tags=["learned", "teaching", "replay", "trajectory"],
        )

    async def execute(self, ctx: SkillContext, params: LearnedReplayInput) -> SkillResult:
        self._dispatch_count += 1
        self._last_status = "running"

        worker = asyncio.create_task(asyncio.to_thread(self._replay_sync, ctx, params))
        try:
            res = await asyncio.shield(worker)
            self._last_status = (
                "idle"
                if res.ok
                else ("cancelled" if res.error_code == SkillErrorCode.CANCELLED else "error")
            )
            self._last_error = "" if res.ok else res.message
            return res
        except asyncio.CancelledError:
            ctx.cancel_event.set()
            await worker
            self._last_status = "cancelled"
            raise

    @staticmethod
    def _resolve_runtime_build(ctx: SkillContext) -> Literal["dm", "rs", "sim"]:
        if ctx.robot.is_simulation:
            return "sim"
        cfg_ref = getattr(ctx.world, "_config", None)
        combined = " ".join(
            [
                str(getattr(ctx.robot, "adapter_name", "") or ""),
                str(getattr(getattr(cfg_ref, "hardware", None), "adapter", "") or ""),
                str(getattr(getattr(cfg_ref, "hardware", None), "model_name", "") or ""),
            ]
        ).lower()
        if "b601_rs" in combined or "b601-rs" in combined or combined.strip().endswith(("_rs", "-rs")):
            return "rs"
        return "dm"

    @staticmethod
    def _effective_velocity_cap(ctx: SkillContext, effective_speed_scale: float) -> float | None:
        if ctx.robot.is_simulation:
            return None
        eff_fn = getattr(ctx.robot, "_effective_joint_vel", None)
        if callable(eff_fn):
            try:
                return max(0.05, float(eff_fn(effective_speed_scale)))
            except Exception:
                pass
        cfg_ref = getattr(ctx.world, "_config", None)
        arm_limits = getattr(getattr(cfg_ref, "hardware", None), "arm_limits", None)
        if arm_limits is not None:
            return max(0.05, float(arm_limits.max_joint_velocity_rad_s) * max(0.1, float(effective_speed_scale)))
        return 0.45

    @staticmethod
    def _read_max_motor_temp_c(ctx: SkillContext) -> float | None:
        if ctx.robot.is_simulation:
            return None
        try:
            diag = ctx.robot.read_motor_diagnostics()
        except Exception:
            return None
        hottest: float | None = None
        for motor in diag.get("motors") or []:
            if not isinstance(motor, dict) or not motor.get("online", True):
                continue
            for key in ("t_mos_c", "t_rotor_c"):
                val = motor.get(key)
                if isinstance(val, (int, float)) and math.isfinite(val):
                    hottest = float(val) if hottest is None else max(hottest, float(val))
        return hottest

    @staticmethod
    def _guarded_move_joints(
        ctx: SkillContext,
        joints_rad: list[float],
        *,
        speed_scale: float,
        metadata: dict[str, Any],
    ) -> tuple[bool, SkillErrorCode, str, float | None]:
        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_JOINTS,
            target_joints_rad=joints_rad,
            speed_scale=speed_scale,
            metadata=metadata,
        )
        verdict, res = ctx.safety.execute_guarded_motion(
            cmd,
            lambda spd, j=joints_rad: ctx.robot.move_joints(j, speed_scale=spd, cancel_event=ctx.cancel_event),
        )
        if not verdict.allowed:
            return False, SkillErrorCode.SAFETY_BLOCKED, verdict.reason, None
        if res is None or not res.ok:
            cancelled = bool(res and res.details.get("cancelled")) or ctx.cancel_event.is_set()
            return (
                False,
                SkillErrorCode.CANCELLED if cancelled else SkillErrorCode.HARDWARE_ERROR,
                res.message if res else "Transition motion to learned start pose failed.",
                res.first_motion_at if res else None,
            )
        return True, SkillErrorCode.OK, res.message, res.first_motion_at

    def _replay_sync(self, ctx: SkillContext, params: LearnedReplayInput) -> SkillResult:
        started = time.monotonic()
        warnings: list[str] = []
        first_motion_at: float | None = None
        dispatched_stream = False
        segments_executed = 0
        frames_executed = 0
        gripper_actions_executed = 0
        wait_sec_executed = 0.0

        def fail(code: SkillErrorCode, message: str) -> SkillResult:
            return SkillResult(
                ok=False,
                error_code=code,
                message=message,
                started_at=started,
                finished_at=time.monotonic(),
                first_motion_at=first_motion_at,
                output={
                    "skill_name": params.skill_name,
                    "segments_executed": segments_executed,
                    "frames_executed": frames_executed,
                    "gripper_actions_executed": gripper_actions_executed,
                    "wait_sec_executed": round(wait_sec_executed, 2),
                    "warnings": warnings,
                },
            )

        try:
            # 1. Load & parse trajectory bundle
            try:
                _entry, raw_traj = self._skill_manager.load_learned_trajectory(params.skill_name)
                traj = LearnedTrajectoryV1.model_validate(raw_traj)
            except (KeyError, FileNotFoundError, ValueError) as exc:
                return fail(SkillErrorCode.INVALID_PARAMS, f"无法加载习得技能 '{params.skill_name}'：{exc}")

            runtime_build = self._resolve_runtime_build(ctx)

            # 2. Hard Invariant #8: Honest Simulation-vs-Hardware Isolation & DM/RS Build Match
            eff_speed = float(params.speed_scale)
            if not ctx.robot.is_simulation:
                if traj.recorded_mode == "simulation" and not params.allow_cross_mode:
                    return fail(
                        SkillErrorCode.SAFETY_BLOCKED,
                        f"技能 '{traj.skill_name}' 是在仿真模式下录制的，默认禁止直接在真实机械臂回放。"
                        "请在真实机械臂上重新拖动示教一次（或确认安全后显式授权低速试跑）。",
                    )
                if traj.recorded_mode == "simulation" and params.allow_cross_mode:
                    eff_speed = min(eff_speed, 0.35)
                    warnings.append("仿真录制轨迹在真机低速试跑，已自动限幅 speed_scale <= 0.35。")
                if traj.arm_build in ("dm", "rs") and traj.arm_build != runtime_build:
                    return fail(
                        SkillErrorCode.PRECONDITION_FAILED,
                        f"硬件构型不匹配：技能 '{traj.skill_name}' 录制于 B601-{traj.arm_build.upper()}，"
                        f"当前运行于 B601-{runtime_build.upper()}，禁止直接跨构型回放。",
                    )

            # 3. Pre-flight motor thermal guard on real hardware
            temp_warn, temp_abort = _THERMAL_LIMITS_C.get(runtime_build, (57.0, 61.0))
            if not ctx.robot.is_simulation:
                hottest0 = self._read_max_motor_temp_c(ctx)
                if hottest0 is not None and hottest0 >= temp_abort:
                    return fail(
                        SkillErrorCode.HARDWARE_ERROR,
                        f"电机温度已达 {hottest0:.1f}°C（上限 {temp_abort:.0f}°C），已拒绝启动技能回放。",
                    )

            # 4. Decode master trajectory matrix (N x (dof + 1))
            frames = decode_trajectory_frames(traj.frames_encoded)
            dof = int(traj.dof)
            if frames.shape[1] < dof:
                return fail(SkillErrorCode.INVALID_PARAMS, f"轨迹自由度不匹配：{frames.shape[1]} < {dof}。")

            is_periph_installed = getattr(ctx.robot, "is_peripheral_installed", None)
            gripper_installed = True if not callable(is_periph_installed) else bool(is_periph_installed("gripper"))
            if traj.has_gripper_actions and not gripper_installed:
                warnings.append("当前未装配夹爪外设，将跳过示教中的夹爪开合步骤。")

            # 5. Safe transition to recorded starting joint posture (respects folded clearance!)
            if traj.start_joints_rad and len(traj.start_joints_rad) == dof:
                arm_cur = ctx.observation.observe_arm()
                q_cur = [float(v) for v in arm_cur.joint_positions_rad[:dof]]
                max_err = max((abs(a - b) for a, b in zip(q_cur, traj.start_joints_rad, strict=True)), default=0.0)
                if max_err > 0.03:
                    if ctx.cancel_event.is_set():
                        return fail(SkillErrorCode.CANCELLED, f"习得技能 '{traj.display_title}' 在起始过渡前已取消。")
                    ok, err_code, msg, t_mot = self._guarded_move_joints(
                        ctx,
                        list(traj.start_joints_rad),
                        speed_scale=min(0.65, max(0.30, eff_speed)),
                        metadata={"phase": "learned_start_transition", "skill_name": traj.skill_name},
                    )
                    first_motion_at = first_motion_at or t_mot
                    if not ok:
                        return fail(err_code, msg)

            # 6. Execute each semantic segment sequentially
            fps = max(10.0, float(traj.fps))
            nominal_dt = (1.0 / fps) / max(0.20, eff_speed)
            last_temp_check = -math.inf
            warned_temp = False
            q_prev = (
                list(traj.start_joints_rad)
                if len(traj.start_joints_rad) == dof
                else [float(v) for v in ctx.observation.observe_arm().joint_positions_rad[:dof]]
            )

            for seg in traj.segments:
                if ctx.cancel_event.is_set():
                    return fail(SkillErrorCode.CANCELLED, f"习得技能 '{traj.display_title}' 已取消。")

                if seg.kind == "motion":
                    f_start = max(0, int(seg.frame_start or 0))
                    f_end = min(int(frames.shape[0]), int(seg.frame_end or 0))
                    if f_end <= f_start:
                        segments_executed += 1
                        continue
                    seg_arr = frames[f_start:f_end]

                    # Smoothly bridge small discontinuity if previous pose drifted slightly from segment start
                    q_seg0 = [float(v) for v in seg_arr[0, :dof]]
                    bridge_err = max(abs(a - b) for a, b in zip(q_prev, q_seg0, strict=True))
                    if bridge_err > 0.12:
                        ok, err_code, msg, t_mot = self._guarded_move_joints(
                            ctx,
                            q_seg0,
                            speed_scale=min(0.55, eff_speed),
                            metadata={"phase": "segment_bridge", "skill_name": traj.skill_name, "segment_id": seg.segment_id},
                        )
                        first_motion_at = first_motion_at or t_mot
                        if not ok:
                            return fail(err_code, msg)
                        q_prev = q_seg0

                    for row in seg_arr:
                        if ctx.cancel_event.is_set():
                            return fail(SkillErrorCode.CANCELLED, f"习得技能 '{traj.display_title}' 在「{seg.title}」段取消。")

                        now_mono = time.monotonic()
                        if not ctx.robot.is_simulation and (now_mono - last_temp_check) >= 1.0:
                            last_temp_check = now_mono
                            hottest = self._read_max_motor_temp_c(ctx)
                            if hottest is not None:
                                if hottest >= temp_abort:
                                    return fail(
                                        SkillErrorCode.HARDWARE_ERROR,
                                        f"电机温度达到 {hottest:.1f}°C（上限 {temp_abort:.0f}°C），已中止技能回放。",
                                    )
                                if hottest >= temp_warn and not warned_temp:
                                    warned_temp = True
                                    warnings.append(f"电机温度偏高 ({hottest:.1f}°C)，请注意散热。")

                        q_rad = [float(v) for v in row[:dof]]
                        cmd = MotionCommand(
                            command_type=MotionCommandType.REPLAY_TRAJECTORY,
                            target_joints_rad=q_rad,
                            speed_scale=eff_speed,
                            metadata={
                                "phase": "learned_motion",
                                "skill_name": traj.skill_name,
                                "segment_id": seg.segment_id,
                            },
                        )
                        t_frame_start = time.monotonic()
                        verdict, res = ctx.safety.execute_guarded_motion(
                            cmd,
                            lambda spd, j=q_rad: ctx.robot.stream_joint_target(
                                j,
                                speed_scale=spd,
                                cancel_event=ctx.cancel_event,
                            ),
                        )
                        if not verdict.allowed:
                            return fail(SkillErrorCode.SAFETY_BLOCKED, verdict.reason)
                        if res is None or not res.ok:
                            cancelled = bool(res and res.details.get("cancelled")) or ctx.cancel_event.is_set()
                            return fail(
                                SkillErrorCode.CANCELLED if cancelled else SkillErrorCode.HARDWARE_ERROR,
                                res.message if res else f"技能段「{seg.title}」回放失败。",
                            )

                        dispatched_stream = True
                        if first_motion_at is None:
                            first_motion_at = res.first_motion_at
                        frames_executed += 1

                        if not ctx.robot.is_simulation:
                            eff_vlim = self._effective_velocity_cap(ctx, verdict.effective_speed_scale)
                            target_dt = compute_replay_frame_dt(
                                q_prev,
                                q_rad,
                                nominal_dt=nominal_dt,
                                max_joint_vel_rad_s=eff_vlim,
                            )
                            remaining = target_dt - (time.monotonic() - t_frame_start)
                            if remaining > 0.001 and ctx.cancel_event.wait(remaining):
                                return fail(SkillErrorCode.CANCELLED, f"习得技能 '{traj.display_title}' 已取消。")
                        q_prev = q_rad

                    # Settle briefly at the end of a motion segment before gripper/wait transition
                    if dispatched_stream:
                        ctx.robot.soft_stop()
                        dispatched_stream = False
                    segments_executed += 1

                elif seg.kind == "gripper":
                    if not gripper_installed:
                        segments_executed += 1
                        continue
                    ratio = 0.5 if seg.target_open_ratio is None else max(0.0, min(1.0, float(seg.target_open_ratio)))
                    cmd_g = MotionCommand(
                        command_type=MotionCommandType.SET_GRIPPER,
                        gripper_open_ratio=ratio,
                        speed_scale=0.6,
                        metadata={
                            "phase": "learned_gripper",
                            "skill_name": traj.skill_name,
                            "segment_id": seg.segment_id,
                        },
                    )
                    verdict, g_res = ctx.safety.execute_guarded_motion(
                        cmd_g,
                        lambda _spd, r=ratio: ctx.robot.set_gripper(r),
                    )
                    if not verdict.allowed:
                        return fail(SkillErrorCode.SAFETY_BLOCKED, verdict.reason)
                    if g_res is None or not g_res.ok:
                        return fail(
                            SkillErrorCode.HARDWARE_ERROR,
                            g_res.message if g_res else f"夹爪步骤「{seg.title}」执行失败。",
                        )
                    if first_motion_at is None:
                        first_motion_at = g_res.first_motion_at
                    gripper_actions_executed += 1
                    segments_executed += 1

                elif seg.kind == "wait":
                    base_dur = float(seg.duration_sec)
                    if seg.param_name and seg.param_name in params.wait_overrides:
                        target_wait = max(0.0, float(params.wait_overrides[seg.param_name]))
                    elif seg.segment_id in params.wait_overrides:
                        target_wait = max(0.0, float(params.wait_overrides[seg.segment_id]))
                    else:
                        target_wait = max(0.0, base_dur * float(params.wait_scale))

                    # In simulation mode, cap wall-clock sleep so tests stay fast while reporting logical wait
                    sleep_dur = min(target_wait, 0.05) if ctx.robot.is_simulation else target_wait
                    if sleep_dur > 0.0:
                        deadline = time.monotonic() + sleep_dur
                        while time.monotonic() < deadline:
                            rem = min(0.05, deadline - time.monotonic())
                            if rem > 0 and ctx.cancel_event.wait(rem):
                                return fail(
                                    SkillErrorCode.CANCELLED,
                                    f"习得技能 '{traj.display_title}' 在等待段「{seg.title}」已取消。",
                                )
                    wait_sec_executed += target_wait
                    segments_executed += 1

            # 7. Optional return posture
            if ctx.cancel_event.is_set():
                return fail(SkillErrorCode.CANCELLED, f"习得技能 '{traj.display_title}' 在收尾阶段已取消。")

            if params.return_posture == "home":
                cmd_home = MotionCommand(
                    command_type=MotionCommandType.HOME,
                    speed_scale=min(0.6, eff_speed),
                    metadata={"phase": "learned_return_home", "skill_name": traj.skill_name},
                )
                verdict, res = ctx.safety.execute_guarded_motion(
                    cmd_home,
                    lambda spd: ctx.robot.home(speed_scale=spd, cancel_event=ctx.cancel_event),
                )
                if not verdict.allowed:
                    return fail(SkillErrorCode.SAFETY_BLOCKED, verdict.reason)
                if res is None or not res.ok:
                    return fail(SkillErrorCode.HARDWARE_ERROR, res.message if res else "回放后复位失败。")
            elif params.return_posture == "park":
                cmd_park = MotionCommand(
                    command_type=MotionCommandType.PARK,
                    speed_scale=min(0.5, eff_speed),
                    metadata={"phase": "learned_return_park", "skill_name": traj.skill_name},
                )
                verdict, res = ctx.safety.execute_guarded_motion(
                    cmd_park,
                    lambda spd: ctx.robot.park(speed_scale=spd, cancel_event=ctx.cancel_event),
                )
                if not verdict.allowed:
                    return fail(SkillErrorCode.SAFETY_BLOCKED, verdict.reason)
                if res is None or not res.ok:
                    return fail(SkillErrorCode.HARDWARE_ERROR, res.message if res else "回放后折叠停靠失败。")

            finished = time.monotonic()
            out = LearnedReplayOutput(
                skill_name=traj.skill_name,
                display_title=traj.display_title,
                recorded_mode=traj.recorded_mode,
                segments_executed=segments_executed,
                frames_executed=frames_executed,
                gripper_actions_executed=gripper_actions_executed,
                wait_sec_executed=round(wait_sec_executed, 2),
                duration_sec=round(finished - started, 3),
                warnings=warnings,
            )
            return SkillResult(
                ok=True,
                error_code=SkillErrorCode.OK,
                message=(
                    f"已完成已学习技能「{traj.display_title}」（{segments_executed} 段 / {frames_executed} 帧，"
                    f"夹爪动作 {gripper_actions_executed} 次，等待 {wait_sec_executed:g}s）。"
                ),
                output=out.model_dump(),
                started_at=started,
                finished_at=finished,
                first_motion_at=first_motion_at,
            )
        except Exception as exc:
            logger.exception("Learned skill replay '%s' raised unexpected error", params.skill_name)
            return fail(SkillErrorCode.HARDWARE_ERROR, f"习得技能回放异常：{exc}")
        finally:
            if dispatched_stream:
                try:
                    ctx.robot.soft_stop()
                except Exception:
                    pass

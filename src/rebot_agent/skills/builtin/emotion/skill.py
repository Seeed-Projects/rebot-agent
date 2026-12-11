"""Built-in B601 baked emotion expression skill (`emotion.play` -> MCP `play_emotion`).

Plays simulation-checked 30 Hz emotional body language (`neutral`, `happy`, `afraid`,
`curious`, `sad`, `angry`, `surprised`, `calm`) natively through `RobotAdapter` and
`SafetySupervisor.execute_guarded_motion()` on both B601-DM (Damiao 24V) and B601-RS
(RobStride 48V), as well as desktop Mock simulation.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.hardware.base import MotionCommand, MotionCommandType
from rebot_agent.skills.builtin.emotion.player import (
    EMOTION_LABELS_ZH,
    FACE_LIMIT_DEG,
    BakedEmotionBank,
    BuildId,
    EmotionName,
    compute_frame_pacing_dt,
    lerobot_frame_to_motor_rad,
    load_baked_bank,
    motor_pan_to_face_deg,
    resolve_arm_build,
)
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

logger = logging.getLogger("rebot_agent.skills.emotion")


class EmotionPlayInput(BaseModel):
    emotion: EmotionName = Field(
        default="happy",
        description=(
            "要播放的 B601 烘焙情绪动作："
            "neutral（中性直立待机）| happy（开心愉悦/打招呼）| afraid（害怕退缩）| "
            "curious（好奇张望）| sad（难过低落）| angry（生气不满）| "
            "surprised（惊讶一惊）| calm（平静呼吸/安抚）。"
        ),
    )
    emotions: list[EmotionName] | None = Field(
        default=None,
        min_length=1,
        max_length=6,
        description="可选连续情绪序列（最多 6 个，如 ['surprised', 'happy']）；传入时按顺序播放并覆盖 emotion。",
    )
    face_deg: float | None = Field(
        default=None,
        ge=-FACE_LIMIT_DEG,
        le=FACE_LIMIT_DEG,
        description=(
            "可选面向观众的底座方位角（度，-90~+90；正值朝机械臂左侧/逆时针，负值朝右侧）。"
            "留空时若 use_doa=true 则读取 ReSpeaker DoA，否则保持当前非折叠朝向（折叠态默认正前方 0°）。"
        ),
    )
    use_doa: bool = Field(
        default=False,
        description="当未指定 face_deg 时，是否自动读取 ReSpeaker 声源方位角 (DoA) 面向说话人表达情绪。",
    )
    speed_scale: float = Field(
        default=0.8,
        ge=0.1,
        le=1.0,
        description="情绪动作速度安全倍率（0.1~1.0，默认 0.8；实机仍严格受配置中的硬件安全速度上限约束）。",
    )
    animate_gripper: bool = Field(
        default=True,
        description="是否同步播放烘焙轨迹中的夹爪开合表情（未安装夹爪或检测到正夹持物品时自动跳过以防掉落）。",
    )
    return_posture: Literal["neutral", "home", "park", "keep"] = Field(
        default="neutral",
        description=(
            "播放完成后的收尾姿态："
            "neutral（默认，平滑停留在情绪直立中性位，便于连续对话/连续情绪）| "
            "home（回到桌面待机位）| "
            "park（先将底座回正再平滑折叠至停靠位）| "
            "keep（原地保持当前姿态）。"
        ),
    )
    apply_friction_lead: bool = Field(
        default=False,
        description="是否叠加 MIT 静摩擦死区前馈（仅适用于无积分低刚度 MIT 模式；默认 POS_VEL 闭环模式无需开启）。",
    )


class EmotionPlayOutput(BaseModel):
    build: str
    emotion: str
    emotions_played: list[str]
    frames_executed: int
    face_deg: float
    gripper_animated: bool
    return_posture: str
    duration_sec: float
    warnings: list[str] = Field(default_factory=list)


class EmotionPlaySkill(BaseSkill[EmotionPlayInput, EmotionPlayOutput]):
    """Plays simulation-verified B601-DM / B601-RS baked emotion body language safely via MotionGuard."""

    input_model = EmotionPlayInput
    output_model = EmotionPlayOutput

    def __init__(self, *, model_name: str = "") -> None:
        super().__init__()
        self._model_name = str(model_name or "")

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="emotion.play",
            name="B601 情绪肢体表达",
            description=(
                "基于 Seeed reBot B601-DM/RS 仿真校验的 30Hz 烘焙情绪动作库，播放 8 种拟人情绪肢体语言："
                "neutral(中性) / happy(开心) / afraid(害怕) / curious(好奇) / sad(难过) / "
                "angry(生气) / surprised(惊讶) / calm(平静安抚)。支持单段或序列连播、面向观众或声源方位 "
                "(face_deg / use_doa)、夹爪同步微表情（持物自动防掉落）及安全展开/收尾。"
            ),
            version="2.0.0",
            implementation_mode="hybrid",
            category="emotion",
            preconditions=["safety_ready"],
            expected_postconditions=[],
            required_resources=[HardwareResource.ARM_MOTION],
            required_hardware=["arm"],
            optional_hardware=["gripper", "mic_array_doa"],
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=90.0,
            cancellable=True,
            concurrent_allowed=False,
            tags=["emotion", "b601", "expressive", "body_language"],
        )

    async def execute(self, ctx: SkillContext, params: EmotionPlayInput) -> SkillResult:
        self._dispatch_count += 1
        self._last_status = "running"

        worker = asyncio.create_task(asyncio.to_thread(self._play_sync, ctx, params))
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

    # --- Helpers ---

    def _resolve_build(self, ctx: SkillContext) -> BuildId:
        cfg_ref = getattr(ctx.world, "_config", None)
        cfg_model = str(getattr(getattr(cfg_ref, "hardware", None), "model_name", "") or "")
        cfg_adapter = str(getattr(getattr(cfg_ref, "hardware", None), "adapter", "") or "")
        adapter_name = str(getattr(ctx.robot, "adapter_name", "") or "")
        return resolve_arm_build(
            adapter_name=f"{adapter_name} {cfg_adapter}",
            model_name=cfg_model or self._model_name,
        )

    @staticmethod
    def _joint_limits_from_world(ctx: SkillContext) -> tuple[list[float] | None, list[float] | None]:
        cfg_ref = getattr(ctx.world, "_config", None)
        arm_limits = getattr(getattr(cfg_ref, "hardware", None), "arm_limits", None)
        if arm_limits is None:
            return None, None
        return list(arm_limits.joint_min_rad), list(arm_limits.joint_max_rad)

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
        return 0.50

    @staticmethod
    def _probe_doa_deg_sync(ctx: SkillContext) -> float | None:
        latest = ctx.world.snapshot().latest_doa
        if latest is not None and (latest.adjusted_doa_deg is not None or latest.doa_deg is not None):
            raw = latest.adjusted_doa_deg if latest.adjusted_doa_deg is not None else latest.doa_deg
            if raw is not None:
                return ((float(raw) + 180.0) % 360.0) - 180.0
        if ctx.robot.is_simulation:
            return None
        cfg_ref = getattr(ctx.world, "_config", None)
        voice_cfg = getattr(cfg_ref, "voice", None)
        if voice_cfg is not None and not getattr(voice_cfg, "doa_enabled", True):
            return None
        try:
            from rebot_agent.voice.respeaker_doa import ReSpeakerDoaReader

            vid = int(getattr(voice_cfg, "doa_usb_vid", 0x2886)) if voice_cfg is not None else 0x2886
            pid = getattr(voice_cfg, "doa_usb_pid", None) if voice_cfg is not None else None
            offset = float(getattr(voice_cfg, "doa_angle_offset_deg", 0.0)) if voice_cfg is not None else 0.0
            reader = ReSpeakerDoaReader(vid=vid, pid=pid, angle_offset_deg=offset, timeout_ms=400)
            try:
                reading = reader.read()
                if reading.available and reading.adjusted_doa_deg is not None:
                    return ((float(reading.adjusted_doa_deg) + 180.0) % 360.0) - 180.0
            finally:
                reader.close()
        except Exception:
            return None
        return None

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
    def _is_folded(q_rad: list[float]) -> bool:
        if len(q_rad) < 3:
            return False
        return abs(float(q_rad[1])) < 0.08 and abs(float(q_rad[2])) < 0.08

    @staticmethod
    def _guarded_move_joints(
        ctx: SkillContext,
        joints_rad: list[float],
        *,
        speed_scale: float,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[bool, SkillErrorCode, str, float | None]:
        cmd = MotionCommand(
            command_type=MotionCommandType.EMOTION,
            target_joints_rad=joints_rad,
            speed_scale=speed_scale,
            metadata=metadata or {},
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
                res.message if res else "Emotion transition motion failed.",
                res.first_motion_at if res else None,
            )
        return True, SkillErrorCode.OK, res.message, res.first_motion_at

    # --- Main Synchronous Worker (runs in asyncio.to_thread) ---

    def _play_sync(self, ctx: SkillContext, params: EmotionPlayInput) -> SkillResult:
        started = time.monotonic()
        warnings: list[str] = []
        first_motion_at: float | None = None
        dispatched_stream = False
        frames_executed = 0
        emotions_played: list[str] = []

        def fail(code: SkillErrorCode, message: str) -> SkillResult:
            return SkillResult(
                ok=False,
                error_code=code,
                message=message,
                started_at=started,
                finished_at=time.monotonic(),
                first_motion_at=first_motion_at,
                output={
                    "emotions_played": emotions_played,
                    "frames_executed": frames_executed,
                    "warnings": warnings,
                },
            )

        try:
            build = self._resolve_build(ctx)
            bank: BakedEmotionBank = load_baked_bank(build)
            jmin, jmax = self._joint_limits_from_world(ctx)

            sequence: list[EmotionName] = list(params.emotions) if params.emotions else [params.emotion]
            for emo in sequence:
                m = bank.motions.get(emo)
                if m is None or m.kind != "clip":
                    return fail(
                        SkillErrorCode.INVALID_PARAMS,
                        f"未知情绪动作 '{emo}'，可选：{', '.join(bank.clips)}。",
                    )
                if not m.passes:
                    return fail(
                        SkillErrorCode.PRECONDITION_FAILED,
                        f"情绪动作 '{emo}' 未通过 {bank.arm} 仿真校验。",
                    )

            arm_state = ctx.observation.observe_arm()
            q_cur = [float(v) for v in arm_state.joint_positions_rad]
            if len(q_cur) < 6 or not all(math.isfinite(v) for v in q_cur[:6]):
                return fail(SkillErrorCode.HARDWARE_ERROR, "无法读取有效的 6 轴关节反馈。")

            # Pre-flight thermal guard on real hardware before moving
            if not ctx.robot.is_simulation:
                hottest0 = self._read_max_motor_temp_c(ctx)
                if hottest0 is not None and hottest0 >= bank.spec.temp_abort_c:
                    warn_msg = (
                        f"电机启动前温度已达 {hottest0:.1f}°C（上限 {bank.spec.temp_abort_c:.0f}°C），"
                        "已拒绝启动情绪动作以保护电机。"
                    )
                    warnings.append(warn_msg)
                    return fail(SkillErrorCode.HARDWARE_ERROR, warn_msg)

            folded_start = self._is_folded(q_cur)

            # Determine viewer facing angle (LeRobot pan convention: +CCW/left, -CW/right, ±90°)
            if params.face_deg is not None:
                face_deg = max(-FACE_LIMIT_DEG, min(FACE_LIMIT_DEG, float(params.face_deg)))
            elif params.use_doa:
                doa = self._probe_doa_deg_sync(ctx)
                if doa is not None:
                    face_deg = max(-FACE_LIMIT_DEG, min(FACE_LIMIT_DEG, float(doa)))
                else:
                    face_deg = 0.0 if folded_start else motor_pan_to_face_deg(q_cur[0], build)
                    warnings.append("未获取到 ReSpeaker 声源方位角 (DoA)，沿用当前朝向。")
            else:
                face_deg = 0.0 if folded_start else motor_pan_to_face_deg(q_cur[0], build)

            # Gripper animation gating: skip safely when absent or currently holding an object
            is_periph_installed = getattr(ctx.robot, "is_peripheral_installed", None)
            gripper_installed = True if not callable(is_periph_installed) else bool(is_periph_installed("gripper"))
            world_snap = ctx.world.snapshot()
            holding_object = bool(world_snap.gripper_feedback.is_holding_detected)
            animate_gripper = bool(params.animate_gripper and gripper_installed and not holding_object)
            if params.animate_gripper and holding_object:
                warnings.append("检测到夹爪正持有物品，已自动跳过夹爪情绪开合以防掉落。")
            elif params.animate_gripper and not gripper_installed:
                warnings.append("当前未装配夹爪外设，已跳过夹爪表情同步。")

            neutral_straight_rad, neutral_grip = lerobot_frame_to_motor_rad(
                bank.neutral_deg,
                build,
                face_deg=0.0,
                joint_min_rad=jmin,
                joint_max_rad=jmax,
            )
            neutral_faced_rad, _ = lerobot_frame_to_motor_rad(
                bank.neutral_deg,
                build,
                face_deg=face_deg,
                joint_min_rad=jmin,
                joint_max_rad=jmax,
            )

            transition_speed = min(0.7, max(0.35, float(params.speed_scale)))

            # Safety rule from b601-emotion: NEVER rotate J1 pan while folded!
            # Unfold straight ahead first (ReBotB601Adapter automatically injects J3-first clearance on DM),
            # then turn pan to face_deg once upright.
            if folded_start and abs(face_deg) > 1.0:
                if ctx.cancel_event.is_set():
                    return fail(SkillErrorCode.CANCELLED, "情绪动作在展开前已取消。")
                ok, err_code, msg, t_mot = self._guarded_move_joints(
                    ctx,
                    neutral_straight_rad,
                    speed_scale=transition_speed,
                    metadata={"phase": "unfold", "build": build},
                )
                first_motion_at = first_motion_at or t_mot
                if not ok:
                    return fail(err_code, msg)

            # Transition cleanly to upright neutral facing the target bearing
            cur_after_unfold = [float(v) for v in ctx.observation.observe_arm().joint_positions_rad]
            max_err = max(abs(a - b) for a, b in zip(cur_after_unfold[:6], neutral_faced_rad, strict=True))
            if max_err > 0.03:
                if ctx.cancel_event.is_set():
                    return fail(SkillErrorCode.CANCELLED, "情绪动作在进入中性位前已取消。")
                ok, err_code, msg, t_mot = self._guarded_move_joints(
                    ctx,
                    neutral_faced_rad,
                    speed_scale=transition_speed,
                    metadata={"phase": "enter_neutral", "build": build, "face_deg": round(face_deg, 1)},
                )
                first_motion_at = first_motion_at or t_mot
                if not ok:
                    return fail(err_code, msg)

            # Stream each baked emotion clip frame-by-frame through MotionGuard
            band_arr = bank.identified_band_deg
            nominal_dt = (1.0 / bank.fps) / max(0.25, float(params.speed_scale))
            q_prev = list(neutral_faced_rad)
            last_temp_check = -math.inf
            warned_temp = False

            for emo_name in sequence:
                motion = bank.motions[emo_name]
                frames = motion.active_frames_deg
                leads = motion.active_lead

                for frame_deg, lead_dir in zip(frames, leads, strict=True):
                    if ctx.cancel_event.is_set():
                        return fail(SkillErrorCode.CANCELLED, f"情绪动作 '{emo_name}' 已取消。")

                    now_mono = time.monotonic()
                    if not ctx.robot.is_simulation and (now_mono - last_temp_check) >= 1.0:
                        last_temp_check = now_mono
                        hottest = self._read_max_motor_temp_c(ctx)
                        if hottest is not None:
                            if hottest >= bank.spec.temp_abort_c:
                                warn_msg = (
                                    f"电机温度达到 {hottest:.1f}°C（上限 {bank.spec.temp_abort_c:.0f}°C），"
                                    "已中止情绪播放并安全保持姿态。"
                                )
                                warnings.append(warn_msg)
                                return fail(SkillErrorCode.HARDWARE_ERROR, warn_msg)
                            if hottest >= bank.spec.temp_warn_c and not warned_temp:
                                warned_temp = True
                                warnings.append(
                                    f"电机温度偏高 ({hottest:.1f}°C，达到 {bank.spec.temp_abort_c:.0f}°C 将自动中止)。"
                                )

                    q_rad, g_ratio = lerobot_frame_to_motor_rad(
                        frame_deg,
                        build,
                        face_deg=face_deg,
                        lead_direction=lead_dir,
                        band_deg_arr=band_arr,
                        apply_lead=params.apply_friction_lead,
                        joint_min_rad=jmin,
                        joint_max_rad=jmax,
                    )
                    grip_arg = g_ratio if animate_gripper else None

                    cmd = MotionCommand(
                        command_type=MotionCommandType.EMOTION,
                        target_joints_rad=q_rad,
                        gripper_open_ratio=grip_arg,
                        speed_scale=params.speed_scale,
                        metadata={
                            "phase": "clip",
                            "build": build,
                            "emotion": emo_name,
                            "face_deg": round(face_deg, 1),
                        },
                    )
                    t_frame_start = time.monotonic()
                    verdict, res = ctx.safety.execute_guarded_motion(
                        cmd,
                        lambda spd, j=q_rad, g=grip_arg: ctx.robot.stream_joint_target(
                            j,
                            speed_scale=spd,
                            gripper_open_ratio=g,
                            cancel_event=ctx.cancel_event,
                        ),
                    )
                    if not verdict.allowed:
                        return fail(SkillErrorCode.SAFETY_BLOCKED, verdict.reason)
                    if res is None or not res.ok:
                        cancelled = bool(res and res.details.get("cancelled")) or ctx.cancel_event.is_set()
                        return fail(
                            SkillErrorCode.CANCELLED if cancelled else SkillErrorCode.HARDWARE_ERROR,
                            res.message if res else f"情绪动作 '{emo_name}' 执行失败。",
                        )

                    dispatched_stream = True
                    if first_motion_at is None:
                        first_motion_at = res.first_motion_at
                    frames_executed += 1

                    # Real-hardware velocity-bounded pacing; zero artificial wall-clock sleep in simulation
                    if not ctx.robot.is_simulation:
                        eff_vlim = self._effective_velocity_cap(ctx, verdict.effective_speed_scale)
                        target_dt = compute_frame_pacing_dt(
                            q_prev,
                            q_rad,
                            nominal_dt=nominal_dt,
                            max_joint_vel_rad_s=eff_vlim,
                        )
                        elapsed = time.monotonic() - t_frame_start
                        remaining = target_dt - elapsed
                        if remaining > 0.001 and ctx.cancel_event.wait(remaining):
                            return fail(SkillErrorCode.CANCELLED, f"情绪动作 '{emo_name}' 已取消。")

                    q_prev = q_rad

                emotions_played.append(emo_name)

            # Clean post-playback settle & return posture
            if ctx.cancel_event.is_set():
                return fail(SkillErrorCode.CANCELLED, "情绪动作在收尾阶段已取消。")

            if params.return_posture == "neutral":
                ok, err_code, msg, _ = self._guarded_move_joints(
                    ctx,
                    neutral_faced_rad,
                    speed_scale=transition_speed,
                    metadata={"phase": "settle_neutral", "build": build},
                )
                if not ok:
                    return fail(err_code, msg)
                dispatched_stream = False
            elif params.return_posture == "home":
                cmd_home = MotionCommand(
                    command_type=MotionCommandType.HOME,
                    speed_scale=transition_speed,
                    metadata={"phase": "return_home", "build": build},
                )
                verdict, res = ctx.safety.execute_guarded_motion(
                    cmd_home,
                    lambda spd: ctx.robot.home(speed_scale=spd, cancel_event=ctx.cancel_event),
                )
                if not verdict.allowed:
                    return fail(SkillErrorCode.SAFETY_BLOCKED, verdict.reason)
                if res is None or not res.ok:
                    cancelled = bool(res and res.details.get("cancelled")) or ctx.cancel_event.is_set()
                    return fail(
                        SkillErrorCode.CANCELLED if cancelled else SkillErrorCode.HARDWARE_ERROR,
                        res.message if res else "情绪结束后回待机位失败。",
                    )
                dispatched_stream = False
            elif params.return_posture == "park":
                # Safety rule: turn back to straight ahead (face=0) BEFORE folding to rest!
                if abs(face_deg) > 1.0:
                    ok, err_code, msg, _ = self._guarded_move_joints(
                        ctx,
                        neutral_straight_rad,
                        speed_scale=transition_speed,
                        metadata={"phase": "turn_center_before_park", "build": build},
                    )
                    if not ok:
                        return fail(err_code, msg)
                cmd_park = MotionCommand(
                    command_type=MotionCommandType.PARK,
                    speed_scale=min(0.6, transition_speed),
                    metadata={"phase": "return_park", "build": build},
                )
                verdict, res = ctx.safety.execute_guarded_motion(
                    cmd_park,
                    lambda spd: ctx.robot.park(speed_scale=spd, cancel_event=ctx.cancel_event),
                )
                if not verdict.allowed:
                    return fail(SkillErrorCode.SAFETY_BLOCKED, verdict.reason)
                if res is None or not res.ok:
                    cancelled = bool(res and res.details.get("cancelled")) or ctx.cancel_event.is_set()
                    return fail(
                        SkillErrorCode.CANCELLED if cancelled else SkillErrorCode.HARDWARE_ERROR,
                        res.message if res else "情绪结束后折叠停靠失败。",
                    )
                dispatched_stream = False
            else:
                # return_posture == "keep": mark streaming controller cleanly settled
                if dispatched_stream:
                    ctx.robot.soft_stop()
                    dispatched_stream = False

            finished = time.monotonic()
            duration_sec = round(finished - started, 3)
            labels = " → ".join(EMOTION_LABELS_ZH.get(e, e) for e in emotions_played)
            face_note = f"（朝向 {face_deg:+.0f}°）" if abs(face_deg) >= 1.0 else ""
            out = EmotionPlayOutput(
                build=build,
                emotion=emotions_played[-1],
                emotions_played=emotions_played,
                frames_executed=frames_executed,
                face_deg=round(face_deg, 1),
                gripper_animated=animate_gripper,
                return_posture=params.return_posture,
                duration_sec=duration_sec,
                warnings=warnings,
            )
            return SkillResult(
                ok=True,
                error_code=SkillErrorCode.OK,
                message=f"已完成 B601-{build.upper()} 情绪表达：{labels}{face_note}（共 {frames_executed} 帧）。",
                output=out.model_dump(),
                started_at=started,
                finished_at=finished,
                first_motion_at=first_motion_at,
            )
        except Exception as exc:
            logger.exception("B601 emotion playback raised unexpected error")
            return fail(SkillErrorCode.HARDWARE_ERROR, f"情绪播放异常：{exc}")
        finally:
            if dispatched_stream:
                try:
                    ctx.robot.soft_stop()
                except Exception:
                    pass

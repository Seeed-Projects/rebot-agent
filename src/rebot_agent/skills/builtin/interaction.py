"""Unified human-robot interaction skill (`interaction.control` -> MCP `interaction_control`).

Consolidates social & audio-guided interaction primitives:
- `turn_to_speaker`: rotate base J1 toward speaker using ReSpeaker DoA (clamped within ±90° desktop hemisphere)
- `express_emotion`: safe anthropomorphic gestures (nod, shake, wave, happy, curious, comfort) verified on DM URDF
- `get_sound_direction`: read-only ReSpeaker XVF3800 DoA query
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.hardware.base import MotionCommand, MotionCommandType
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

# Verified via Pinocchio FK on ReBot_Arm_DM.urdf:
# joint2 ∈ [-3.14, 0.0], joint3 ∈ [-3.14, 0.0], joint4 ∈ [-1.87, 1.57], joint5 ∈ [-1.57, 1.57]
# All keyframes stay safely above desktop (z >= 0.25m) and within both DM URDF & mock limits.
_EMOTION_TRAJECTORIES: dict[str, list[list[float]]] = {
    "nod": [
        [0.0, -0.45, -0.55, 0.35, 0.0, 0.0],
        [0.0, -0.45, -0.55, -0.10, 0.0, 0.0],
        [0.0, -0.45, -0.55, 0.20, 0.0, 0.0],
    ],
    "shake": [
        [0.20, -0.45, -0.55, 0.20, 0.20, 0.0],
        [-0.20, -0.45, -0.55, 0.20, -0.20, 0.0],
        [0.0, -0.45, -0.55, 0.20, 0.0, 0.0],
    ],
    "wave": [
        [0.0, -0.75, -0.90, 0.15, 0.40, 0.25],
        [0.0, -0.75, -0.90, 0.15, -0.40, -0.25],
        [0.0, -0.75, -0.90, 0.15, 0.40, 0.25],
        [0.0, -0.45, -0.55, 0.20, 0.0, 0.0],
    ],
    "happy": [
        [0.14, -0.55, -0.70, 0.25, 0.20, 0.20],
        [-0.14, -0.55, -0.70, 0.25, -0.20, -0.20],
        [0.0, -0.45, -0.55, 0.20, 0.0, 0.0],
    ],
    "curious": [
        [0.10, -0.50, -0.65, 0.30, 0.35, 0.30],
        [0.0, -0.45, -0.55, 0.20, 0.0, 0.0],
    ],
    "comfort": [
        [0.0, -0.40, -0.50, 0.25, 0.0, 0.0],
        [0.08, -0.42, -0.52, 0.22, 0.0, 0.0],
        [-0.08, -0.42, -0.52, 0.22, 0.0, 0.0],
        [0.0, -0.45, -0.55, 0.20, 0.0, 0.0],
    ],
}


class InteractionControlInput(BaseModel):
    action: Literal["turn_to_speaker", "express_emotion", "get_sound_direction"] = Field(
        default="express_emotion",
        description=(
            "人机交互动作："
            "turn_to_speaker（结合 ReSpeaker DoA 转向说话人）| "
            "express_emotion（点头/摇头/挥手等拟人表情）| "
            "get_sound_direction（只读查询当前声源方位角）。"
        ),
    )
    # turn_to_speaker parameters
    azimuth_deg: float | None = Field(
        default=None,
        description="[turn_to_speaker] 可选目标方位角（度，-180~360）；留空则自动读取 ReSpeaker DoA。",
    )
    posture: Literal["look_forward", "keep", "home"] = Field(
        default="look_forward",
        description=(
            "[turn_to_speaker] 转向时采用的机械臂仰角姿态："
            "look_forward（默认，抬头水平平视，适合面向说话人拍摄/人脸跟随）| "
            "keep（保持当前臂姿仅转 J1，若当前折叠则抬至待机位）| "
            "home（温和待机位转向）。"
        ),
    )
    # express_emotion parameters
    emotion: Literal["nod", "shake", "wave", "happy", "curious", "comfort"] = Field(
        default="nod",
        description="[express_emotion] 情绪动作类型：nod(点头) | shake(摇头) | wave(挥手) | happy | curious | comfort。",
    )
    # get_sound_direction parameters
    utterance_id: str | None = Field(
        default=None,
        description="[get_sound_direction] 可选语音轮次 utterance_id；留空返回最近一次 DoA。",
    )
    live_probe: bool = Field(
        default=True,
        description="[get_sound_direction] 若缓存中无声源记录且连接了 ReSpeaker 麦阵，是否主动实时读取一次 DoA。",
    )
    speed_scale: float = Field(default=0.5, ge=0.1, le=0.8, description="交互动作速度比例（默认 0.5，上限 0.8）。")


class InteractionControlOutput(BaseModel):
    action: str
    emotion: str | None = None
    keyframes_executed: int | None = None
    doa_deg: float | None = None
    target_j1_deg: float | None = None
    sound_direction: dict[str, Any] | None = None


class InteractionControlSkill(BaseSkill[InteractionControlInput, InteractionControlOutput]):
    input_model = InteractionControlInput
    output_model = InteractionControlOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="interaction.control",
            name="人机社交与声源交互",
            description=(
                "统一处理人机交互动作：结合 ReSpeaker 麦阵声源定位转向说话人 (turn_to_speaker)、"
                "查询声源方位角 (get_sound_direction) 以及挥手/点头/摇头等拟人情绪表达 (express_emotion)。"
            ),
            version="1.0.0",
            implementation_mode="hybrid",
            category="interaction",
            preconditions=["safety_ready"],
            expected_postconditions=[],
            required_resources=[HardwareResource.ARM_MOTION],
            required_hardware=["arm"],
            optional_hardware=["mic_array_doa"],
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=14.0,
            cancellable=True,
            concurrent_allowed=False,
        )

    async def execute(self, ctx: SkillContext, params: InteractionControlInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

        if params.action == "get_sound_direction":
            return await self._exec_get_sound_direction(ctx, params, started)
        if params.action == "turn_to_speaker":
            return await self._exec_turn_to_speaker(ctx, params, started)
        if params.action == "express_emotion":
            return await self._exec_express_emotion(ctx, params, started)

        self._last_status = "error"
        return SkillResult(
            ok=False,
            error_code=SkillErrorCode.INVALID_PARAMS,
            message=f"Unsupported interaction_control action: {params.action}",
            started_at=started,
            finished_at=time.monotonic(),
        )

    async def _probe_live_doa(self, ctx: SkillContext) -> tuple[int, int, bool] | None:
        """Best-effort live USB ReSpeaker DoA read when world cache is empty on hardware."""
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

            def _read_once() -> tuple[int, int, bool] | None:
                reader = ReSpeakerDoaReader(vid=vid, pid=pid, angle_offset_deg=offset, timeout_ms=500)
                try:
                    reading = reader.read()
                    if reading.available and reading.adjusted_doa_deg is not None:
                        raw = reading.doa_deg if reading.doa_deg is not None else reading.adjusted_doa_deg
                        return int(raw), int(reading.adjusted_doa_deg), bool(reading.speech_detected)
                    return None
                finally:
                    reader.close()

            return await asyncio.to_thread(_read_once)
        except Exception:
            return None

    async def _exec_get_sound_direction(
        self, ctx: SkillContext, params: InteractionControlInput, started: float
    ) -> SkillResult:
        rec = ctx.world.lookup_utterance_doa(params.utterance_id)
        if rec is None and params.live_probe:
            live = await self._probe_live_doa(ctx)
            if live is not None:
                raw_deg, adj_deg, speech = live
                data = {
                    "available": True,
                    "utterance_id": params.utterance_id,
                    "raw_doa_deg": raw_deg,
                    "adjusted_doa_deg": adj_deg,
                    "speech_detected": speech,
                    "age_sec": 0.0,
                    "fresh": True,
                    "source": "respeaker_live_usb",
                }
                self._last_status = "idle"
                return SkillResult(
                    ok=True,
                    error_code=SkillErrorCode.OK,
                    message=f"实时读取到 ReSpeaker 声源方位角 {adj_deg}°。",
                    output={
                        "action": "get_sound_direction",
                        "doa_deg": float(adj_deg),
                        "sound_direction": data,
                    },
                    started_at=started,
                    finished_at=time.monotonic(),
                )

        if rec is None:
            self._last_status = "idle"
            return SkillResult(
                ok=True,
                error_code=SkillErrorCode.OK,
                message="尚未采集到 ReSpeaker 声源方位角记录。",
                output={
                    "action": "get_sound_direction",
                    "sound_direction": {"available": False, "utterance_id": params.utterance_id},
                },
                started_at=started,
                finished_at=time.monotonic(),
            )
        age_sec = round(max(0.0, time.monotonic() - rec.sampled_at), 3)
        adj = rec.adjusted_doa_deg if rec.adjusted_doa_deg is not None else rec.doa_deg
        data = {
            "available": adj is not None,
            "utterance_id": rec.utterance_id,
            "raw_doa_deg": rec.doa_deg,
            "adjusted_doa_deg": adj,
            "speech_detected": rec.speech_detected,
            "age_sec": age_sec,
            "fresh": rec.is_fresh(),
            "source": rec.source,
        }
        self._last_status = "idle"
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=(
                f"说话人方位角 {adj}°（采集于 {age_sec}s 前）。"
                if adj is not None
                else "声源方位角记录缺少有效角度。"
            ),
            output={
                "action": "get_sound_direction",
                "doa_deg": float(adj) if adj is not None else None,
                "sound_direction": data,
            },
            started_at=started,
            finished_at=time.monotonic(),
        )

    async def _exec_turn_to_speaker(
        self, ctx: SkillContext, params: InteractionControlInput, started: float
    ) -> SkillResult:
        doa_deg = params.azimuth_deg
        if doa_deg is None:
            latest = ctx.world.snapshot().latest_doa
            if latest is not None and (latest.adjusted_doa_deg is not None or latest.doa_deg is not None):
                doa_deg = float(
                    latest.adjusted_doa_deg if latest.adjusted_doa_deg is not None else latest.doa_deg
                )
            else:
                live = await self._probe_live_doa(ctx)
                if live is not None:
                    doa_deg = float(live[1])
            if doa_deg is None:
                self._last_status = "idle"
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.PRECONDITION_FAILED,
                    message="尚未收到 ReSpeaker 声源定位角度（DoA），请通过麦阵说话或显式指定 azimuth_deg。",
                    started_at=started,
                    finished_at=time.monotonic(),
                )

        signed_deg = ((float(doa_deg) + 180.0) % 360.0) - 180.0
        target_j1 = max(-1.57, min(1.57, math.radians(signed_deg)))

        cur_state = await asyncio.to_thread(ctx.robot.read_arm_state)
        q_cur = list(cur_state.joint_positions_rad)
        is_folded = abs(q_cur[1]) < 0.08 and abs(q_cur[2]) < 0.08

        if params.posture == "look_forward":
            preset = ctx.robot.get_preset_joints("look_forward") or [0.0, -0.70, -1.00, 0.30, 0.0, 0.0]
            q_target = list(preset)
            q_target[0] = target_j1
        elif params.posture == "home" or is_folded:
            preset = ctx.robot.get_preset_joints("home") or [0.0, -0.45, -0.55, 0.20, 0.0, 0.0]
            q_target = list(preset)
            q_target[0] = target_j1
        else:
            q_target = list(q_cur)
            q_target[0] = target_j1

        cfg_ref = getattr(ctx.world, "_config", None)
        if cfg_ref is not None:
            lim = cfg_ref.hardware.arm_limits
            for j_i in range(min(len(q_target), lim.dof)):
                q_target[j_i] = max(lim.joint_min_rad[j_i], min(lim.joint_max_rad[j_i], q_target[j_i]))
            target_j1 = q_target[0]

        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_JOINTS,
            target_joints_rad=q_target,
            speed_scale=params.speed_scale,
        )
        verdict, motion_res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.move_joints(q_target, speed_scale=spd, cancel_event=ctx.cancel_event),
        )
        if not verdict.allowed:
            self._last_status = "blocked"
            self._last_error = verdict.reason
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.SAFETY_BLOCKED,
                message=verdict.reason,
                started_at=started,
                finished_at=time.monotonic(),
            )
        if motion_res is None or not motion_res.ok:
            cancelled = bool(motion_res and motion_res.details.get("cancelled")) or ctx.cancel_event.is_set()
            self._last_status = "cancelled" if cancelled else "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.CANCELLED if cancelled else SkillErrorCode.HARDWARE_ERROR,
                message=motion_res.message if motion_res else "Turn to speaker failed.",
                started_at=started,
                finished_at=time.monotonic(),
                first_motion_at=motion_res.first_motion_at if motion_res else None,
            )

        self._last_status = "idle"
        self._last_error = ""
        target_deg = round(math.degrees(target_j1), 1)
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"已根据声源方位（{doa_deg:.0f}°）转向说话人方向（底座 J1 = {target_deg:+.1f}°）。",
            output={"action": "turn_to_speaker", "doa_deg": round(doa_deg, 1), "target_j1_deg": target_deg},
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=motion_res.first_motion_at,
        )

    async def _exec_express_emotion(
        self, ctx: SkillContext, params: InteractionControlInput, started: float
    ) -> SkillResult:
        keyframes = _EMOTION_TRAJECTORIES[params.emotion]
        executed = 0
        first_motion_at: float | None = None

        for joints in keyframes:
            if ctx.cancel_event.is_set():
                self._last_status = "cancelled"
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.CANCELLED,
                    message=f"Emotion '{params.emotion}' cancelled.",
                    started_at=started,
                    finished_at=time.monotonic(),
                    first_motion_at=first_motion_at,
                )
            cmd = MotionCommand(
                command_type=MotionCommandType.EMOTION,
                target_joints_rad=joints,
                speed_scale=params.speed_scale,
            )
            verdict, res = await asyncio.to_thread(
                ctx.safety.execute_guarded_motion,
                cmd,
                lambda spd, j=joints: ctx.robot.move_joints(j, speed_scale=spd, cancel_event=ctx.cancel_event),
            )
            if not verdict.allowed:
                self._last_status = "blocked"
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.SAFETY_BLOCKED,
                    message=verdict.reason,
                    started_at=started,
                    finished_at=time.monotonic(),
                    first_motion_at=first_motion_at,
                )
            if res is None or not res.ok:
                cancelled = bool(res and res.details.get("cancelled")) or ctx.cancel_event.is_set()
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.CANCELLED if cancelled else SkillErrorCode.HARDWARE_ERROR,
                    message=res.message if res else "Emotion motion failed",
                    started_at=started,
                    finished_at=time.monotonic(),
                    first_motion_at=first_motion_at or (res.first_motion_at if res else None),
                )
            if first_motion_at is None:
                first_motion_at = res.first_motion_at
            executed += 1

        self._last_status = "idle"
        self._last_error = ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"Executed emotion '{params.emotion}' ({executed} keyframes).",
            output={"action": "express_emotion", "emotion": params.emotion, "keyframes_executed": executed},
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=first_motion_at,
        )

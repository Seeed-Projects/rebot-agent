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
            return self._exec_get_sound_direction(ctx, params, started)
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

    def _exec_get_sound_direction(
        self, ctx: SkillContext, params: InteractionControlInput, started: float
    ) -> SkillResult:
        rec = ctx.world.get_utterance_doa(params.utterance_id)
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
        age_sec = round(max(0.0, time.monotonic() - rec.captured_at), 3)
        data = {
            "available": True,
            "utterance_id": rec.utterance_id,
            "raw_doa_deg": rec.raw_doa_deg,
            "adjusted_doa_deg": rec.adjusted_doa_deg,
            "vad_active": rec.vad_active,
            "age_sec": age_sec,
            "fresh": age_sec <= 5.0,
        }
        self._last_status = "idle"
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"说话人方位角 {rec.adjusted_doa_deg}°（采集于 {age_sec}s 前）。",
            output={
                "action": "get_sound_direction",
                "doa_deg": float(rec.adjusted_doa_deg),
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
            if latest is None:
                self._last_status = "idle"
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.PRECONDITION_FAILED,
                    message="尚未收到 ReSpeaker 声源定位角度（DoA），请通过麦阵说话或显式指定 azimuth_deg。",
                    started_at=started,
                    finished_at=time.monotonic(),
                )
            doa_deg = float(latest.adjusted_doa_deg)

        signed_deg = ((float(doa_deg) + 180.0) % 360.0) - 180.0
        target_j1 = max(-1.57, min(1.57, math.radians(signed_deg)))

        cur_state = await asyncio.to_thread(ctx.robot.read_arm_state)
        q_target = list(cur_state.joint_positions_rad)
        if abs(q_target[1]) < 0.08 and abs(q_target[2]) < 0.08:
            q_target = [target_j1, -0.45, -0.55, 0.20, 0.0, 0.0]
        else:
            cfg_ref = getattr(ctx.world, "_config", None)
            if cfg_ref is not None:
                lim = cfg_ref.hardware.arm_limits
                for j_i in range(1, min(len(q_target), lim.dof)):
                    q_target[j_i] = max(lim.joint_min_rad[j_i], min(lim.joint_max_rad[j_i], q_target[j_i]))
            q_target[0] = target_j1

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

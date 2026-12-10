"""Anthropomorphic emotion expression skill (nod, shake, happy, curious, comfort)."""

from __future__ import annotations

import asyncio
import time
from typing import Literal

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


class ExpressEmotionInput(BaseModel):
    emotion: Literal["nod", "shake", "wave", "happy", "curious", "comfort"] = Field(default="nod")
    speed_scale: float = Field(default=0.5, ge=0.1, le=0.8)


class ExpressEmotionOutput(BaseModel):
    emotion: str
    keyframes_executed: int


class ExpressEmotionSkill(BaseSkill[ExpressEmotionInput, ExpressEmotionOutput]):
    input_model = ExpressEmotionInput
    output_model = ExpressEmotionOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="emotion.express",
            name="情绪表达动作",
            description="执行点头、摇头、挥手打招呼、开心、疑惑、安抚等轻幅拟人化机械臂交互动作（适配 B601-DM 实机安全限位）。",
            version="0.2.0",
            category="emotion",
            preconditions=["safety_ready"],
            expected_postconditions=["emotion_completed"],
            required_resources=[HardwareResource.ARM_MOTION],
            required_hardware=["arm"],
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=12.0,
            cancellable=True,
            concurrent_allowed=False,
        )

    async def execute(self, ctx: SkillContext, params: ExpressEmotionInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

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
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"Executed emotion '{params.emotion}' ({executed} keyframes).",
            output={"emotion": params.emotion, "keyframes_executed": executed},
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=first_motion_at,
        )

"""Community sample skill: StretchBreakSkill (wellness break stretch motion)."""

from __future__ import annotations

import asyncio
import time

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


class StretchBreakInput(BaseModel):
    speed_scale: float = Field(default=0.4, ge=0.1, le=0.7)


class StretchBreakOutput(BaseModel):
    keyframes_completed: int
    tip: str


class StretchBreakSkill(BaseSkill[StretchBreakInput, StretchBreakOutput]):
    input_model = StretchBreakInput
    output_model = StretchBreakOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="community.stretch_break",
            name="伸展放松互动",
            description="机械臂执行柔和的伸展律动动作，陪伴用户短暂放松颈肩。",
            version="0.1.0",
            category="emotion",
            preconditions=["safety_ready"],
            expected_postconditions=["stretch_completed"],
            required_resources=[HardwareResource.ARM_MOTION],
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=15.0,
            cancellable=True,
            concurrent_allowed=False,
            implementation_mode="hybrid",
            trigger_keywords=["伸个懒腰", "休息提醒", "放松一下", "stretch"],
        )

    async def execute(self, ctx: SkillContext, params: StretchBreakInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        keyframes = [
            [0.0, -0.15, 0.35, 0.0, 0.25, 0.0],
            [0.25, -0.25, 0.55, 0.2, 0.40, 0.2],
            [-0.25, -0.25, 0.55, -0.2, 0.40, -0.2],
            [0.0, -0.35, 0.70, 0.0, 0.45, 0.0],
        ]
        done = 0
        first_motion_at: float | None = None

        for joints in keyframes:
            if ctx.cancel_event.is_set():
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.CANCELLED,
                    message="Stretch break cancelled.",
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
                lambda spd, j=joints: ctx.robot.move_joints(
                    j, speed_scale=spd, cancel_event=ctx.cancel_event
                ),
            )
            if not verdict.allowed or res is None or not res.ok:
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.SAFETY_BLOCKED if not verdict.allowed else SkillErrorCode.HARDWARE_ERROR,
                    message=verdict.reason if not verdict.allowed else (res.message if res else "Motion failed"),
                    started_at=started,
                    finished_at=time.monotonic(),
                    first_motion_at=first_motion_at,
                )
            if first_motion_at is None:
                first_motion_at = res.first_motion_at
            done += 1

        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message="伸展互动完成，记得眺望远方放松眼睛哦！",
            output={"keyframes_completed": done, "tip": "久坐办公建议每小时起身活动 3 分钟。"},
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=first_motion_at,
        )

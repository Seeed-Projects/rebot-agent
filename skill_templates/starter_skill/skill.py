"""Starter template skill for ReBot Agent (Seeed reBot Arm B601)."""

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


class StarterWaveInput(BaseModel):
    cycles: int = Field(default=1, ge=1, le=3, description="致意动作重复次数")
    speed_scale: float = Field(default=0.45, ge=0.1, le=0.75, description="安全速度倍率")


class StarterWaveOutput(BaseModel):
    cycles_completed: int
    message: str


class StarterWaveSkill(BaseSkill[StarterWaveInput, StarterWaveOutput]):
    input_model = StarterWaveInput
    output_model = StarterWaveOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="custom.starter_wave",
            name="模板示例：轻幅点头致意",
            description="供开发者与 AI Agent 拷贝参考的标准技能模板。",
            version="0.1.0",
            category="emotion",
            preconditions=["safety_ready"],
            expected_postconditions=["bow_completed"],
            required_resources=[HardwareResource.ARM_MOTION],
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=12.0,
            cancellable=True,
            concurrent_allowed=False,
            implementation_mode="hybrid",
            trigger_keywords=["致意", "鞠躬", "starter_wave"],
        )

    async def execute(self, ctx: SkillContext, params: StarterWaveInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        completed = 0
        first_motion_at: float | None = None

        keyframes = [
            [0.0, -0.25, 0.60, 0.0, 0.62, 0.0],
            [0.0, -0.35, 0.70, 0.0, 0.45, 0.0],
        ]

        for _ in range(params.cycles):
            for joints in keyframes:
                if ctx.cancel_event.is_set():
                    return SkillResult(
                        ok=False,
                        error_code=SkillErrorCode.CANCELLED,
                        message="Starter skill cancelled.",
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
                if not verdict.allowed:
                    return SkillResult(
                        ok=False,
                        error_code=SkillErrorCode.SAFETY_BLOCKED,
                        message=verdict.reason,
                        started_at=started,
                        finished_at=time.monotonic(),
                        first_motion_at=first_motion_at,
                    )
                if res is None or not res.ok:
                    return SkillResult(
                        ok=False,
                        error_code=SkillErrorCode.HARDWARE_ERROR,
                        message=res.message if res else "Motion failed",
                        started_at=started,
                        finished_at=time.monotonic(),
                        first_motion_at=first_motion_at,
                    )
                if first_motion_at is None:
                    first_motion_at = res.first_motion_at
            completed += 1

        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"已完成 {completed} 次轻幅点头致意。",
            output={"cycles_completed": completed, "message": "致意完成"},
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=first_motion_at,
        )

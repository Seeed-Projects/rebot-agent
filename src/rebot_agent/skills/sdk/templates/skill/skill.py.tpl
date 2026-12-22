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


class {cls_name}Input(BaseModel):
    speed_scale: float = Field(default=0.5, ge=0.1, le=0.8, description="运动速度倍率")


class {cls_name}Output(BaseModel):
    summary: str


class {cls_name}(BaseSkill[{cls_name}Input, {cls_name}Output]):
    input_model = {cls_name}Input
    output_model = {cls_name}Output

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id={skill_id!r},
            name={name!r},
            description={description!r},
            version="0.1.0",
            category={category!r},
            preconditions=["safety_ready"],
            expected_postconditions=["action_completed"],
            required_resources=[HardwareResource.ARM_MOTION],
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=12.0,
            cancellable=True,
            concurrent_allowed=False,
            implementation_mode={implementation_mode!r},
            trigger_keywords={keywords!r},
        )

    async def execute(self, ctx: SkillContext, params: {cls_name}Input) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        target_joints = [0.0, -0.35, 0.70, 0.0, 0.55, 0.0]

        if ctx.cancel_event.is_set():
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.CANCELLED,
                message="Skill cancelled before motion.",
                started_at=started,
                finished_at=time.monotonic(),
            )

        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_JOINTS,
            target_joints_rad=target_joints,
            speed_scale=params.speed_scale,
        )
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.move_joints(
                target_joints, speed_scale=spd, cancel_event=ctx.cancel_event
            ),
        )
        if not verdict.allowed:
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.SAFETY_BLOCKED,
                message=verdict.reason,
                started_at=started,
                finished_at=time.monotonic(),
            )
        if res is None or not res.ok:
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.HARDWARE_ERROR,
                message=res.message if res else "Motion failed",
                started_at=started,
                finished_at=time.monotonic(),
            )

        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message={message!r},
            output={{"summary": {message!r}}},
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=res.first_motion_at,
        )

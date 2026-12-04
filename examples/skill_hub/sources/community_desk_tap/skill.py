"""Community sample skill: DeskTapSkill (gentle desktop tap reminder)."""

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
from rebot_agent.world.models import Pose3D


class DeskTapInput(BaseModel):
    taps: int = Field(default=2, ge=1, le=5, description="轻敲次数")
    speed_scale: float = Field(default=0.5, ge=0.1, le=0.75)


class DeskTapOutput(BaseModel):
    taps_completed: int
    reminder_text: str


class DeskTapSkill(BaseSkill[DeskTapInput, DeskTapOutput]):
    input_model = DeskTapInput
    output_model = DeskTapOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="community.desk_tap",
            name="轻敲桌面提醒",
            description="在安全工作空间内轻幅度上下点触，提醒用户注意时间或休息。",
            version="0.1.0",
            category="emotion",
            preconditions=["safety_ready"],
            expected_postconditions=["tap_completed"],
            required_resources=[HardwareResource.ARM_MOTION],
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=12.0,
            cancellable=True,
            concurrent_allowed=False,
            implementation_mode="hybrid",
            trigger_keywords=["敲桌子", "敲两下", "桌面提醒", "tap"],
        )

    async def execute(self, ctx: SkillContext, params: DeskTapInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        completed = 0
        first_motion_at: float | None = None

        up_pose = Pose3D(x=0.30, y=0.0, z=0.18, frame_id="base_link", unit="m", source="desk_tap")
        down_pose = Pose3D(x=0.30, y=0.0, z=0.08, frame_id="base_link", unit="m", source="desk_tap")

        for _ in range(params.taps):
            for wp in (down_pose, up_pose):
                if ctx.cancel_event.is_set():
                    return SkillResult(
                        ok=False,
                        error_code=SkillErrorCode.CANCELLED,
                        message="Desk tap cancelled.",
                        started_at=started,
                        finished_at=time.monotonic(),
                        first_motion_at=first_motion_at,
                    )
                cmd = MotionCommand(
                    command_type=MotionCommandType.MOVE_POSE,
                    target_pose=wp,
                    speed_scale=params.speed_scale,
                )
                verdict, res = await asyncio.to_thread(
                    ctx.safety.execute_guarded_motion,
                    cmd,
                    lambda spd, p=wp: ctx.robot.move_pose(p, speed_scale=spd, cancel_event=ctx.cancel_event),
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
                        message=res.message if res else "Tap motion failed",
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
            message=f"已轻敲桌面 {completed} 下提醒您。",
            output={"taps_completed": completed, "reminder_text": "该起来活动一下喝口水啦！"},
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=first_motion_at,
        )

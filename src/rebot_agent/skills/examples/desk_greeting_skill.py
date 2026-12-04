"""Complete third-party example skill: DeskGreetingSkill.

Demonstrates how external developers add a custom skill using Skill SDK without modifying
any Agent core files. See `docs/skill_sdk_guide.md` for full tutorial.
"""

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


class DeskGreetingInput(BaseModel):
    user_name: str = Field(default="朋友", description="问候对象称呼")
    wave_cycles: int = Field(default=2, ge=1, le=4, description="挥手次数")


class DeskGreetingOutput(BaseModel):
    greeting_text: str
    waves_completed: int


class DeskGreetingSkill(BaseSkill[DeskGreetingInput, DeskGreetingOutput]):
    input_model = DeskGreetingInput
    output_model = DeskGreetingOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="example.desk_greeting",
            name="桌面挥手问候（示例插件）",
            description="第三方示例技能：执行安全的小幅度挥手动作并生成问候语。",
            version="1.0.0",
            category="emotion",
            preconditions=["safety_ready"],
            expected_postconditions=["greeting_completed"],
            required_resources=[HardwareResource.ARM_MOTION],
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=10.0,
            cancellable=True,
            concurrent_allowed=False,
            trigger_keywords=["挥手", "打招呼", "问候", "wave"],
        )

    async def execute(self, ctx: SkillContext, params: DeskGreetingInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        completed = 0
        for _ in range(params.wave_cycles):
            for wrist_angle in (0.35, -0.35):
                if ctx.cancel_event.is_set():
                    return SkillResult(
                        ok=False,
                        error_code=SkillErrorCode.CANCELLED,
                        message="Greeting cancelled.",
                        started_at=started,
                        finished_at=time.monotonic(),
                    )
                joints = [0.0, -0.30, 0.65, 0.0, 0.40, wrist_angle]
                cmd = MotionCommand(
                    command_type=MotionCommandType.EMOTION,
                    target_joints_rad=joints,
                    speed_scale=0.5,
                )
                verdict, res = await asyncio.to_thread(
                    ctx.safety.execute_guarded_motion,
                    cmd,
                    lambda spd, j=joints: ctx.robot.move_joints(j, speed_scale=spd, cancel_event=ctx.cancel_event),
                )
                if not verdict.allowed or res is None or not res.ok:
                    return SkillResult(
                        ok=False,
                        error_code=SkillErrorCode.SAFETY_BLOCKED if not verdict.allowed else SkillErrorCode.HARDWARE_ERROR,
                        message=verdict.reason if not verdict.allowed else (res.message if res else "Wave failed"),
                        started_at=started,
                        finished_at=time.monotonic(),
                    )
            completed += 1

        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"你好，{params.user_name}！很高兴为你服务。",
            output={
                "greeting_text": f"你好，{params.user_name}！很高兴为你服务。",
                "waves_completed": completed,
            },
            started_at=started,
            finished_at=time.monotonic(),
        )

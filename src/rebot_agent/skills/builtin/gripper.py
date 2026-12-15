"""Parallel gripper control skill (`gripper.control` -> MCP `gripper_control`)."""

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


class GripperControlInput(BaseModel):
    action: Literal["open", "close", "half", "set"] = Field(
        default="open",
        description="夹爪动作：open（完全张开）| close（闭合夹紧）| half（半开）| set（按 open_ratio 设置）。",
    )
    open_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="仅当 action='set' 时生效的目标开合比例（0.0=全闭，1.0=全开）。",
    )


class GripperControlOutput(BaseModel):
    action: str
    target_open_ratio: float
    measured_open_ratio: float
    is_holding_detected: bool


class GripperControlSkill(BaseSkill[GripperControlInput, GripperControlOutput]):
    input_model = GripperControlInput
    output_model = GripperControlOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="gripper.control",
            name="夹爪开合控制",
            description="独立控制机械臂末端并行夹爪张开、闭合、半开或调整至指定开合比例，并返回实测反馈。",
            version="1.0.0",
            implementation_mode="hybrid",
            category="gripper",
            preconditions=["safety_ready"],
            expected_postconditions=[],
            required_resources=[HardwareResource.GRIPPER],
            required_hardware=["arm", "gripper"],
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=8.0,
            cancellable=False,
            concurrent_allowed=False,
        )

    async def execute(self, ctx: SkillContext, params: GripperControlInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

        ratio_map = {"open": 1.0, "close": 0.0, "half": 0.5}
        if params.action == "set":
            ratio = 0.5 if params.open_ratio is None else max(0.0, min(1.0, float(params.open_ratio)))
        else:
            ratio = ratio_map[params.action]

        cmd = MotionCommand(
            command_type=MotionCommandType.SET_GRIPPER,
            gripper_open_ratio=ratio,
            speed_scale=0.6,
            metadata={"allow_in_teach_mode": True, "source": "gripper_control"},
        )
        verdict, motion_res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda _spd: ctx.robot.set_gripper(ratio),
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
            self._last_status = "error"
            self._last_error = motion_res.message if motion_res else "Gripper command failed."
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.HARDWARE_ERROR,
                message=self._last_error,
                started_at=started,
                finished_at=time.monotonic(),
            )

        fb = await asyncio.to_thread(ctx.robot.read_gripper_feedback)
        action_zh = {"open": "张开", "close": "闭合", "half": "半开", "set": f"调整至 {ratio:.0%}"}[params.action]
        self._last_status = "idle"
        self._last_error = ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"夹爪已{action_zh}（当前开合度 {fb.open_ratio:.0%}）。",
            output={
                "action": params.action,
                "target_open_ratio": ratio,
                "measured_open_ratio": fb.open_ratio,
                "is_holding_detected": fb.is_holding_detected,
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=motion_res.first_motion_at,
        )

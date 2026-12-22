"""Simulation-only 3D object locate, pick, and place skills.

Honest simulation-vs-hardware isolation (Hard Invariant #8):
These skills rely on simulated/mock 3D object coordinates and are ONLY registered
when `robot.is_simulation` is True. They are NOT exposed to LLMs on real B601 hardware
until Stage-3 real 3D perception & grasp planning is implemented.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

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


class PickObjectInput(BaseModel):
    object_id: str = Field(..., description="待抓取物体 ID 或名称")
    speed_scale: float = Field(default=0.6, ge=0.05, le=1.0)


class PickObjectOutput(BaseModel):
    object_id: str
    grasp_pose: dict[str, Any]
    reported_held: bool


class PickObjectSkill(BaseSkill[PickObjectInput, PickObjectOutput]):
    input_model = PickObjectInput
    output_model = PickObjectOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="sim.pick_object",
            tool_name="pick_object",
            name="物体夹取（仿真）",
            description="[仅仿真模式] 基于深度标定坐标移动到目标上方并执行夹取（具物理副作用，禁止盲目重试）。",
            version="0.1.0",
            implementation_mode="mock",
            category="simulation",
            preconditions=["safety_ready", "object_fresh_in_world", "gripper_empty", "calibration_valid"],
            expected_postconditions=["holding_object"],
            required_resources=[HardwareResource.ARM_MOTION, HardwareResource.GRIPPER],
            required_hardware=["arm", "gripper", "camera", "camera_calibrated"],
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.PHYSICAL_STATE_CHANGE,
            timeout_sec=20.0,
            cancellable=True,
            concurrent_allowed=False,
        )

    async def check_preconditions(self, ctx: SkillContext, params: PickObjectInput) -> tuple[bool, str]:
        snap = ctx.world.snapshot()
        if not snap.calibration_valid:
            return False, "Camera-to-base calibration invalid; pick blocked."
        obj = snap.find_object(params.object_id)
        if obj is None:
            return False, f"Object '{params.object_id}' not present in WorldState; perceive first."
        if not obj.is_fresh():
            return False, f"Observation for '{obj.object_id}' is stale; re-perception required before pick."
        if snap.gripper_feedback.is_holding_detected:
            return False, f"Gripper already holding '{snap.gripper_feedback.held_object_hint}'."
        return True, "OK"

    async def execute(self, ctx: SkillContext, params: PickObjectInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

        snap = ctx.world.snapshot()
        obj = snap.find_object(params.object_id)
        if obj is None:
            self._last_status = "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.OBJECT_NOT_FOUND,
                message=f"Object '{params.object_id}' not found in WorldState.",
                started_at=started,
                finished_at=time.monotonic(),
            )

        pre_grasp = obj.pose.model_copy(update={"z": min(0.45, obj.pose.z + 0.08)})
        grasp_pose = obj.pose.model_copy()
        lift_pose = obj.pose.model_copy(update={"z": min(0.45, obj.pose.z + 0.12)})
        first_motion_at: float | None = None

        open_cmd = MotionCommand(command_type=MotionCommandType.SET_GRIPPER, gripper_open_ratio=1.0)
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            open_cmd,
            lambda _spd: ctx.robot.set_gripper(1.0),
        )
        if not verdict.allowed:
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.SAFETY_BLOCKED,
                message=verdict.reason,
                started_at=started,
                finished_at=time.monotonic(),
            )
        if res and res.first_motion_at:
            first_motion_at = res.first_motion_at

        for target in (pre_grasp, grasp_pose):
            if ctx.cancel_event.is_set():
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.CANCELLED,
                    message="Pick cancelled before grasp",
                    started_at=started,
                    finished_at=time.monotonic(),
                    first_motion_at=first_motion_at,
                )
            move_cmd = MotionCommand(
                command_type=MotionCommandType.MOVE_POSE,
                target_pose=target,
                speed_scale=params.speed_scale,
                estimated_payload_kg=0.0,
                requires_calibration_check=True,
            )
            verdict, res = await asyncio.to_thread(
                ctx.safety.execute_guarded_motion,
                move_cmd,
                lambda spd, t=target: ctx.robot.move_pose(t, speed_scale=spd, cancel_event=ctx.cancel_event),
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
                cancelled = bool(res and res.details.get("cancelled")) or ctx.cancel_event.is_set()
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.CANCELLED if cancelled else SkillErrorCode.HARDWARE_ERROR,
                    message=res.message if res else "Move to grasp failed",
                    started_at=started,
                    finished_at=time.monotonic(),
                    first_motion_at=first_motion_at or (res.first_motion_at if res else None),
                )
            if first_motion_at is None:
                first_motion_at = res.first_motion_at

        close_cmd = MotionCommand(
            command_type=MotionCommandType.SET_GRIPPER,
            gripper_open_ratio=0.15,
            estimated_payload_kg=obj.mass_kg,
        )
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            close_cmd,
            lambda _spd: ctx.robot.set_gripper(0.15, target_object_id=obj.object_id),
        )
        if not verdict.allowed or res is None or not res.ok:
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.SAFETY_BLOCKED if not verdict.allowed else SkillErrorCode.HARDWARE_ERROR,
                message=verdict.reason if not verdict.allowed else (res.message if res else "Gripper close failed"),
                started_at=started,
                finished_at=time.monotonic(),
                first_motion_at=first_motion_at,
            )

        lift_cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_POSE,
            target_pose=lift_pose,
            speed_scale=params.speed_scale,
            estimated_payload_kg=obj.mass_kg,
            requires_calibration_check=True,
        )
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            lift_cmd,
            lambda spd: ctx.robot.move_pose(lift_pose, speed_scale=spd, cancel_event=ctx.cancel_event),
        )
        if not verdict.allowed or res is None or not res.ok:
            cancelled = bool(res and res.details.get("cancelled")) or ctx.cancel_event.is_set()
            return SkillResult(
                ok=False,
                error_code=(
                    SkillErrorCode.SAFETY_BLOCKED
                    if not verdict.allowed
                    else (SkillErrorCode.CANCELLED if cancelled else SkillErrorCode.HARDWARE_ERROR)
                ),
                message=verdict.reason if not verdict.allowed else (res.message if res else "Lift failed"),
                started_at=started,
                finished_at=time.monotonic(),
                first_motion_at=first_motion_at,
            )

        self._last_status = "idle"
        self._last_error = ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"Pick routine completed for {obj.label} ({obj.object_id}); awaiting sensor verification.",
            output={
                "object_id": obj.object_id,
                "grasp_pose": grasp_pose.model_dump(),
                "reported_held": True,
                "original_pose": obj.pose.model_dump(),
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=first_motion_at,
        )



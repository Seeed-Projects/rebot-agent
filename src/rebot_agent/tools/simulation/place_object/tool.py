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
from rebot_agent.world.models import Pose3D


class PlaceObjectInput(BaseModel):
    object_id: str = Field(..., description="待放置物体 ID")
    target_zone: str | None = Field(default=None, description="目标桌面区域 ID 或名称，如 left_storage / drink_zone")
    x: float | None = None
    y: float | None = None
    z: float | None = None
    speed_scale: float = Field(default=0.6, ge=0.05, le=1.0)


class PlaceObjectOutput(BaseModel):
    object_id: str
    target_zone: str | None
    placed_pose: dict[str, Any]


class PlaceObjectSkill(BaseSkill[PlaceObjectInput, PlaceObjectOutput]):
    input_model = PlaceObjectInput
    output_model = PlaceObjectOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="sim.place_object",
            tool_name="place_object",
            name="物体放置（仿真）",
            description="[仅仿真模式] 将夹爪中物体平稳搬运至目标桌面区域或坐标并释放（具物理副作用，禁止盲目重试）。",
            version="0.1.0",
            implementation_mode="mock",
            category="simulation",
            preconditions=["safety_ready", "holding_object"],
            expected_postconditions=["object_in_target_zone", "gripper_empty"],
            required_resources=[HardwareResource.ARM_MOTION, HardwareResource.GRIPPER],
            required_hardware=["arm", "gripper"],
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.PHYSICAL_STATE_CHANGE,
            timeout_sec=20.0,
            cancellable=True,
            concurrent_allowed=False,
        )

    async def check_preconditions(self, ctx: SkillContext, params: PlaceObjectInput) -> tuple[bool, str]:
        snap = ctx.world.snapshot()
        if not snap.gripper_feedback.is_holding_detected:
            return False, "Gripper feedback does not confirm holding an object; place blocked."
        return True, "OK"

    async def execute(self, ctx: SkillContext, params: PlaceObjectInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

        target_pose: Pose3D | None = None
        if params.target_zone:
            target_pose = ctx.world.get_zone_center(params.target_zone)
            if target_pose is None:
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.INVALID_PARAMS,
                    message=f"Unknown desk zone '{params.target_zone}'.",
                    started_at=started,
                    finished_at=time.monotonic(),
                )
        elif params.x is not None and params.y is not None and params.z is not None:
            target_pose = Pose3D(
                x=params.x,
                y=params.y,
                z=params.z,
                frame_id="base_link",
                unit="m",
                source="place_target",
                calibration_version=ctx.world.calibration.version,
            )
        else:
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.INVALID_PARAMS,
                message="Either target_zone or (x, y, z) must be provided.",
                started_at=started,
                finished_at=time.monotonic(),
            )

        approach = target_pose.model_copy(update={"z": min(0.45, target_pose.z + 0.10)})
        retreat = target_pose.model_copy(update={"z": min(0.45, target_pose.z + 0.12)})
        first_motion_at: float | None = None

        for waypoint in (approach, target_pose):
            if ctx.cancel_event.is_set():
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.CANCELLED,
                    message="Place cancelled before release",
                    started_at=started,
                    finished_at=time.monotonic(),
                    first_motion_at=first_motion_at,
                )
            cmd = MotionCommand(
                command_type=MotionCommandType.MOVE_POSE,
                target_pose=waypoint,
                speed_scale=params.speed_scale,
            )
            verdict, res = await asyncio.to_thread(
                ctx.safety.execute_guarded_motion,
                cmd,
                lambda spd, wp=waypoint: ctx.robot.move_pose(wp, speed_scale=spd, cancel_event=ctx.cancel_event),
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
                    message=verdict.reason if not verdict.allowed else (res.message if res else "Move to place failed"),
                    started_at=started,
                    finished_at=time.monotonic(),
                    first_motion_at=first_motion_at,
                )
            if first_motion_at is None:
                first_motion_at = res.first_motion_at

        release_cmd = MotionCommand(command_type=MotionCommandType.SET_GRIPPER, gripper_open_ratio=1.0)
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            release_cmd,
            lambda _spd: ctx.robot.set_gripper(1.0),
        )
        if not verdict.allowed or res is None or not res.ok:
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.SAFETY_BLOCKED if not verdict.allowed else SkillErrorCode.HARDWARE_ERROR,
                message=verdict.reason if not verdict.allowed else "Gripper release failed",
                started_at=started,
                finished_at=time.monotonic(),
                first_motion_at=first_motion_at,
            )

        retreat_cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_POSE,
            target_pose=retreat,
            speed_scale=params.speed_scale,
        )
        await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            retreat_cmd,
            lambda spd: ctx.robot.move_pose(retreat, speed_scale=spd, cancel_event=ctx.cancel_event),
        )

        self._last_status = "idle"
        self._last_error = ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"Place routine completed at {params.target_zone or 'target pose'}; awaiting post-action verification.",
            output={
                "object_id": params.object_id,
                "target_zone": params.target_zone,
                "placed_pose": target_pose.model_dump(),
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=first_motion_at,
        )

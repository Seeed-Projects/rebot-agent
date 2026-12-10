"""Target tracking skill: hand tracking, human tracking, and specified object tracking."""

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
from rebot_agent.world.models import Pose3D


class TrackTargetInput(BaseModel):
    target_type: Literal["hand", "human", "object"] = Field(default="hand")
    target_id: str | None = Field(default=None, description="当 target_type=object 时的物体 ID")
    steps: int = Field(default=3, ge=1, le=20, description="追踪迭代步数")
    speed_scale: float = Field(default=0.45, ge=0.1, le=0.8)


class TrackTargetOutput(BaseModel):
    target_type: str
    completed_steps: int
    last_target_pose: dict[str, float]


class TrackTargetSkill(BaseSkill[TrackTargetInput, TrackTargetOutput]):
    input_model = TrackTargetInput
    output_model = TrackTargetOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="tracking.track_target",
            name="目标追踪",
            description="支持手部追踪、人体追踪与指定物体追踪，每步均经过安全工作空间与人机安全距离校验。",
            version="0.1.0",
            category="tracking",
            preconditions=["safety_ready", "rgbd_camera_online"],
            expected_postconditions=["tracking_completed_safely"],
            required_resources=[HardwareResource.ARM_MOTION, HardwareResource.RGBD_CAMERA],
            required_hardware=["arm", "camera"],
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=20.0,
            cancellable=True,
            concurrent_allowed=False,
        )

    async def execute(self, ctx: SkillContext, params: TrackTargetInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"
        completed = 0
        last_pose = {"x": 0.30, "y": 0.0, "z": 0.25}
        first_motion_at: float | None = None

        for step_idx in range(params.steps):
            if ctx.cancel_event.is_set():
                self._last_status = "cancelled"
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.CANCELLED,
                    message=f"Tracking cancelled after {completed} step(s).",
                    output={
                        "target_type": params.target_type,
                        "completed_steps": completed,
                        "last_target_pose": last_pose,
                    },
                    started_at=started,
                    finished_at=time.monotonic(),
                    first_motion_at=first_motion_at,
                )

            if params.target_type in ("hand", "human"):
                human = await asyncio.to_thread(ctx.observation.observe_human)
                if not human.detected or human.hand_pose is None:
                    return SkillResult(
                        ok=False,
                        error_code=SkillErrorCode.OBJECT_NOT_FOUND,
                        message="No human/hand detected for tracking.",
                        started_at=started,
                        finished_at=time.monotonic(),
                    )
                base_target = human.hand_pose
                # Maintain safe standoff offset from human hand while smoothly following
                follow_pose = Pose3D(
                    x=max(0.16, min(0.48, base_target.x - 0.05 + step_idx * 0.01)),
                    y=max(-0.35, min(0.35, base_target.y)),
                    z=max(0.10, min(0.45, base_target.z)),
                    frame_id="base_link",
                    unit="m",
                    source="rgbd_camera",
                    calibration_version=ctx.world.calibration.version,
                )
            else:
                await asyncio.to_thread(ctx.observation.observe_objects, replace_all=True)
                snap = ctx.world.snapshot()
                obj = snap.find_object(params.target_id or "block_1")
                if obj is None:
                    return SkillResult(
                        ok=False,
                        error_code=SkillErrorCode.OBJECT_NOT_FOUND,
                        message=f"Tracking target '{params.target_id}' not found.",
                        started_at=started,
                        finished_at=time.monotonic(),
                    )
                follow_pose = obj.pose.model_copy(update={"z": min(0.42, obj.pose.z + 0.14)})

            cmd = MotionCommand(
                command_type=MotionCommandType.TRACK_STEP,
                target_pose=follow_pose,
                speed_scale=params.speed_scale,
                requires_calibration_check=True,
            )
            verdict, res = await asyncio.to_thread(
                ctx.safety.execute_guarded_motion,
                cmd,
                lambda spd, p=follow_pose: ctx.robot.move_pose(p, speed_scale=spd, cancel_event=ctx.cancel_event),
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
                    message=res.message if res else "Track step failed",
                    started_at=started,
                    finished_at=time.monotonic(),
                    first_motion_at=first_motion_at or (res.first_motion_at if res else None),
                )
            if first_motion_at is None:
                first_motion_at = res.first_motion_at
            completed += 1
            last_pose = {"x": follow_pose.x, "y": follow_pose.y, "z": follow_pose.z}

        self._last_status = "idle"
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"Completed {completed} safe tracking step(s) for {params.target_type}.",
            output={
                "target_type": params.target_type,
                "completed_steps": completed,
                "last_target_pose": last_pose,
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=first_motion_at,
        )

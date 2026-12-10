"""Manipulation skills: move_to_pose, pick_object, place_object, home_arm.

All motion primitives pass synchronously through SafetySupervisor.execute_guarded_motion().
Physical state-changing skills (pick/place) are tagged SideEffectLevel.PHYSICAL_STATE_CHANGE
and NEVER mutate WorldState to falsely claim grasp/placement success — TaskExecutor verifies
outcomes via fresh post-action observations!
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


class MoveToPoseInput(BaseModel):
    x: float
    y: float
    z: float
    speed_scale: float = Field(default=0.7, ge=0.05, le=1.0)
    calibration_version: str | None = None


class MoveToPoseOutput(BaseModel):
    reached_pose: dict[str, Any]


class MoveToPoseSkill(BaseSkill[MoveToPoseInput, MoveToPoseOutput]):
    input_model = MoveToPoseInput
    output_model = MoveToPoseOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="arm.move_to_pose",
            name="机械臂移动",
            description="控制机械臂末端安全移动至 base_link 指定三维坐标。",
            version="0.1.0",
            category="manipulation",
            preconditions=["safety_ready", "pose_in_workspace"],
            expected_postconditions=["arm_at_target_pose"],
            required_resources=[HardwareResource.ARM_MOTION],
            required_hardware=["arm"],
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=15.0,
            cancellable=True,
            concurrent_allowed=False,
        )

    async def execute(self, ctx: SkillContext, params: MoveToPoseInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

        pose = Pose3D(
            x=params.x,
            y=params.y,
            z=params.z,
            frame_id="base_link",
            unit="m",
            source="skill_target",
            calibration_version=params.calibration_version or ctx.world.calibration.version,
        )
        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_POSE,
            target_pose=pose,
            speed_scale=params.speed_scale,
            requires_calibration_check=params.calibration_version is not None,
        )
        verdict, motion_res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.move_pose(pose, speed_scale=spd, cancel_event=ctx.cancel_event),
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
            cancelled = bool(motion_res and motion_res.details.get("cancelled")) or ctx.cancel_event.is_set()
            self._last_status = "cancelled" if cancelled else "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.CANCELLED if cancelled else SkillErrorCode.HARDWARE_ERROR,
                message=motion_res.message if motion_res else "Motion execution failed",
                started_at=started,
                finished_at=time.monotonic(),
                first_motion_at=motion_res.first_motion_at if motion_res else None,
            )

        self._last_status = "idle"
        self._last_error = ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"Moved end-effector to ({pose.x:.3f}, {pose.y:.3f}, {pose.z:.3f}).",
            output={"reached_pose": pose.model_dump()},
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=motion_res.first_motion_at,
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
            skill_id="arm.pick_object",
            name="物体夹取",
            description="基于最新深度标定坐标移动到目标上方并执行夹取（具物理副作用，禁止盲目重试）。",
            version="0.1.0",
            category="manipulation",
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

        # Open gripper, move above object, descend to grasp pose, close gripper, lift
        pre_grasp = obj.pose.model_copy(update={"z": min(0.45, obj.pose.z + 0.08)})
        grasp_pose = obj.pose.model_copy()
        lift_pose = obj.pose.model_copy(update={"z": min(0.45, obj.pose.z + 0.12)})

        first_motion_at: float | None = None

        # Step 1: Open gripper
        open_cmd = MotionCommand(
            command_type=MotionCommandType.SET_GRIPPER,
            gripper_open_ratio=1.0,
        )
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

        # Step 2: Move to pre-grasp -> grasp pose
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

        # Step 3: Close gripper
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

        # Step 4: Lift vertically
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
        # Return plugin receipt ONLY; Executor + PostConditionVerifier verifies physical truth via sensors!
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
            skill_id="arm.place_object",
            name="物体放置",
            description="将夹爪中物体平稳搬运至目标桌面区域或坐标并释放（具物理副作用，禁止盲目重试）。",
            version="0.1.0",
            category="manipulation",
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

        # Open gripper to release object
        release_cmd = MotionCommand(
            command_type=MotionCommandType.SET_GRIPPER,
            gripper_open_ratio=1.0,
        )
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

        # Retreat safely upward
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


class HomeArmInput(BaseModel):
    speed_scale: float = Field(default=0.7, ge=0.05, le=1.0)


class HomeArmOutput(BaseModel):
    homed: bool


class HomeArmSkill(BaseSkill[HomeArmInput, HomeArmOutput]):
    input_model = HomeArmInput
    output_model = HomeArmOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="arm.home",
            name="机械臂复位",
            description="将机械臂平滑移动回安全的桌面待机复位姿态。",
            version="0.1.0",
            category="manipulation",
            preconditions=["safety_ready"],
            expected_postconditions=["arm_homed"],
            required_resources=[HardwareResource.ARM_MOTION],
            required_hardware=["arm"],
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=12.0,
            cancellable=True,
            concurrent_allowed=False,
        )

    async def execute(self, ctx: SkillContext, params: HomeArmInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

        cmd = MotionCommand(
            command_type=MotionCommandType.HOME,
            speed_scale=params.speed_scale,
        )
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.home(speed_scale=spd, cancel_event=ctx.cancel_event),
        )
        if not verdict.allowed:
            self._last_status = "blocked"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.SAFETY_BLOCKED,
                message=verdict.reason,
                started_at=started,
                finished_at=time.monotonic(),
            )
        if res is None or not res.ok:
            cancelled = bool(res and res.details.get("cancelled")) or ctx.cancel_event.is_set()
            self._last_status = "cancelled" if cancelled else "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.CANCELLED if cancelled else SkillErrorCode.HARDWARE_ERROR,
                message=res.message if res else "Home failed",
                started_at=started,
                finished_at=time.monotonic(),
                first_motion_at=res.first_motion_at if res else None,
            )

        self._last_status = "idle"
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message="Arm returned to home pose.",
            output={"homed": True},
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=res.first_motion_at,
        )

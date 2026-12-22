"""Test-only manipulation skills for verifying PostConditionVerifier, single-dispatch
no-blind-retry, fragile confirmation, DAG $ref, and dynamic replanning invariants
against MockRobotAdapter without polluting production `src/rebot_agent/tools/`.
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


class TestLocateInput(BaseModel):
    target: str
    refresh_vision: bool = True


class TestLocateOutput(BaseModel):
    object_id: str
    label: str
    category: str
    pose: dict[str, Any]
    zone: str | None
    fragile: bool
    mass_kg: float


class TestLocateSkill(BaseSkill[TestLocateInput, TestLocateOutput]):
    input_model = TestLocateInput
    output_model = TestLocateOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="test.locate_object",
            tool_name="test_locate_object",
            name="Test Object Locate",
            description="Test-only 3D object locator reading MockRobotAdapter ground truth.",
            version="0.1.0",
            implementation_mode="mock",
            category="test",
            preconditions=["rgbd_camera_online", "calibration_valid"],
            expected_postconditions=["target_located"],
            required_resources=[HardwareResource.RGBD_CAMERA],
            required_hardware=["camera", "camera_calibrated"],
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
            timeout_sec=8.0,
            cancellable=True,
            concurrent_allowed=True,
        )

    async def execute(self, ctx: SkillContext, params: TestLocateInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        if params.refresh_vision:
            await asyncio.to_thread(ctx.observation.observe_objects, replace_all=True)
        obj = ctx.world.snapshot().find_object(params.target)
        if obj is None:
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.OBJECT_NOT_FOUND,
                message=f"Object '{params.target}' not found.",
                started_at=started,
                finished_at=time.monotonic(),
            )
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"Located {obj.object_id}",
            output={
                "object_id": obj.object_id,
                "label": obj.label,
                "category": obj.category,
                "pose": obj.pose.model_dump(),
                "zone": obj.zone,
                "fragile": obj.fragile,
                "mass_kg": obj.mass_kg,
            },
            started_at=started,
            finished_at=time.monotonic(),
        )


class TestPickInput(BaseModel):
    object_id: str
    speed_scale: float = Field(default=0.6, ge=0.05, le=1.0)


class TestPickOutput(BaseModel):
    object_id: str
    grasp_pose: dict[str, Any]
    reported_held: bool


class TestPickSkill(BaseSkill[TestPickInput, TestPickOutput]):
    input_model = TestPickInput
    output_model = TestPickOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="test.pick_object",
            tool_name="test_pick_object",
            name="Test Object Pick",
            description="Test-only physical grasp skill for PostConditionVerifier & safety testing.",
            version="0.1.0",
            implementation_mode="mock",
            category="test",
            tags=["grasp"],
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

    async def execute(self, ctx: SkillContext, params: TestPickInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        snap = ctx.world.snapshot()
        obj = snap.find_object(params.object_id)
        if obj is None:
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.OBJECT_NOT_FOUND,
                message=f"Object '{params.object_id}' not found.",
                started_at=started,
                finished_at=time.monotonic(),
            )
        pre_grasp = obj.pose.model_copy(update={"z": min(0.45, obj.pose.z + 0.08)})
        grasp_pose = obj.pose.model_copy()
        lift_pose = obj.pose.model_copy(update={"z": min(0.45, obj.pose.z + 0.12)})
        first_motion_at: float | None = None

        open_cmd = MotionCommand(command_type=MotionCommandType.SET_GRIPPER, gripper_open_ratio=1.0)
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion, open_cmd, lambda _spd: ctx.robot.set_gripper(1.0)
        )
        if not verdict.allowed:
            return SkillResult(ok=False, error_code=SkillErrorCode.SAFETY_BLOCKED, message=verdict.reason, started_at=started)
        if res and res.first_motion_at:
            first_motion_at = res.first_motion_at

        for target in (pre_grasp, grasp_pose):
            move_cmd = MotionCommand(
                command_type=MotionCommandType.MOVE_POSE,
                target_pose=target,
                speed_scale=params.speed_scale,
                requires_calibration_check=True,
            )
            verdict, res = await asyncio.to_thread(
                ctx.safety.execute_guarded_motion,
                move_cmd,
                lambda spd, t=target: ctx.robot.move_pose(t, speed_scale=spd, cancel_event=ctx.cancel_event),
            )
            if not verdict.allowed or res is None or not res.ok:
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.SAFETY_BLOCKED if not verdict.allowed else SkillErrorCode.HARDWARE_ERROR,
                    message=verdict.reason if not verdict.allowed else (res.message if res else "Move failed"),
                    started_at=started,
                    first_motion_at=first_motion_at,
                )
            first_motion_at = first_motion_at or res.first_motion_at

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
                message=verdict.reason if not verdict.allowed else (res.message if res else "Close failed"),
                started_at=started,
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
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.SAFETY_BLOCKED if not verdict.allowed else SkillErrorCode.HARDWARE_ERROR,
                message=verdict.reason if not verdict.allowed else (res.message if res else "Lift failed"),
                started_at=started,
                first_motion_at=first_motion_at,
            )
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"Picked {obj.object_id}",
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


class TestPlaceInput(BaseModel):
    object_id: str
    target_zone: str | None = None
    x: float | None = None
    y: float | None = None
    z: float | None = None
    speed_scale: float = Field(default=0.6, ge=0.05, le=1.0)


class TestPlaceOutput(BaseModel):
    object_id: str
    target_zone: str | None
    placed_pose: dict[str, Any]


class TestPlaceSkill(BaseSkill[TestPlaceInput, TestPlaceOutput]):
    input_model = TestPlaceInput
    output_model = TestPlaceOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="test.place_object",
            tool_name="test_place_object",
            name="Test Object Place",
            description="Test-only physical place skill for PostConditionVerifier & DAG testing.",
            version="0.1.0",
            implementation_mode="mock",
            category="test",
            tags=["place"],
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

    async def execute(self, ctx: SkillContext, params: TestPlaceInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        target_pose = (
            ctx.world.get_zone_center(params.target_zone)
            if params.target_zone
            else Pose3D(
                x=float(params.x or 0.30),
                y=float(params.y or 0.0),
                z=float(params.z or 0.05),
                frame_id="base_link",
                unit="m",
                source="test_place",
                calibration_version=ctx.world.calibration.version,
            )
        )
        if target_pose is None:
            return SkillResult(ok=False, error_code=SkillErrorCode.INVALID_PARAMS, message="Unknown zone", started_at=started)

        first_motion_at: float | None = None
        for wp in (target_pose.model_copy(update={"z": min(0.45, target_pose.z + 0.10)}), target_pose):
            cmd = MotionCommand(command_type=MotionCommandType.MOVE_POSE, target_pose=wp, speed_scale=params.speed_scale)
            verdict, res = await asyncio.to_thread(
                ctx.safety.execute_guarded_motion,
                cmd,
                lambda spd, w=wp: ctx.robot.move_pose(w, speed_scale=spd, cancel_event=ctx.cancel_event),
            )
            if not verdict.allowed or res is None or not res.ok:
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.SAFETY_BLOCKED if not verdict.allowed else SkillErrorCode.HARDWARE_ERROR,
                    message=verdict.reason if not verdict.allowed else (res.message if res else "Move failed"),
                    started_at=started,
                    first_motion_at=first_motion_at,
                )
            first_motion_at = first_motion_at or res.first_motion_at

        rel_cmd = MotionCommand(command_type=MotionCommandType.SET_GRIPPER, gripper_open_ratio=1.0)
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion, rel_cmd, lambda _spd: ctx.robot.set_gripper(1.0)
        )
        if not verdict.allowed or res is None or not res.ok:
            return SkillResult(ok=False, error_code=SkillErrorCode.HARDWARE_ERROR, message="Release failed", started_at=started)

        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"Placed {params.object_id}",
            output={
                "object_id": params.object_id,
                "target_zone": params.target_zone,
                "placed_pose": target_pose.model_dump(),
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=first_motion_at,
        )


def register_test_manipulation_skills(rt: Any) -> tuple[TestLocateSkill, TestPickSkill, TestPlaceSkill]:
    """Register test-only locate/pick/place skills into a RobotRuntime or AgentRuntime."""
    loc, pick, place = TestLocateSkill(), TestPickSkill(), TestPlaceSkill()
    for sk in (loc, pick, place):
        rt.skills.register(sk, overwrite=True)
    return loc, pick, place

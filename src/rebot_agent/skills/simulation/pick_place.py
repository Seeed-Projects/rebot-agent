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


class LocateObjectInput(BaseModel):
    target: str = Field(..., description="物体 ID、名称或类别，如 block_1 / 积木 / 水杯 / 笔")
    refresh_vision: bool = Field(default=True, description="是否触发一次实时视觉刷新")


class LocateObjectOutput(BaseModel):
    object_id: str
    label: str
    category: str
    pose: dict[str, Any]
    zone: str | None
    fragile: bool
    mass_kg: float


class LocateObjectSkill(BaseSkill[LocateObjectInput, LocateObjectOutput]):
    input_model = LocateObjectInput
    output_model = LocateObjectOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="sim.locate_object",
            name="目标空间定位（仿真）",
            description="[仅仿真模式] 获取指定桌面目标在 base_link 下的 3D 坐标与所在区域。",
            version="0.1.0",
            implementation_mode="mock",
            category="simulation",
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

    async def execute(self, ctx: SkillContext, params: LocateObjectInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"
        try:
            if params.refresh_vision:
                await asyncio.to_thread(ctx.observation.observe_objects, replace_all=True)
            snap = ctx.world.snapshot()
            obj = snap.find_object(params.target)
            if obj is None:
                self._last_status = "idle"
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.OBJECT_NOT_FOUND,
                    message=f"Object '{params.target}' not found on desk.",
                    started_at=started,
                    finished_at=time.monotonic(),
                )
            self._last_status = "idle"
            self._last_error = ""
            return SkillResult(
                ok=True,
                error_code=SkillErrorCode.OK,
                message=f"Located {obj.label} ({obj.object_id}) at ({obj.pose.x:.3f}, {obj.pose.y:.3f}, {obj.pose.z:.3f}).",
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
        except ValueError as exc:
            self._last_status = "error"
            self._last_error = str(exc)
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.CALIBRATION_INVALID,
                message=str(exc),
                started_at=started,
                finished_at=time.monotonic(),
            )
        except Exception as exc:
            self._last_status = "error"
            self._last_error = str(exc)
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.HARDWARE_ERROR,
                message=f"Object localization failed: {exc}",
                started_at=started,
                finished_at=time.monotonic(),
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

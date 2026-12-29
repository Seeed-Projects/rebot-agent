"""Depth-free generic safe placement skill (`manipulation.place_at_target` -> MCP `place_at_target`).

Enables complete pick-and-place workflows on pure-RGB setups (Topologies 3 & 4) as well as
multi-camera setups without requiring a depth camera:
- Place onto a configured `desk_zone` (e.g. `left_storage`, `stationery_zone`)
- Place at a recorded 6-DoF skill/draft `landmark` (using recorded safe `approach_joints_rad` when available)
- Place at an explicit `target_pose_base` (e.g. from `vision_localize_plane` table-plane projection)

Every arm and gripper motion passes strictly through `SafetySupervisor.execute_guarded_motion()`
(Hard Invariant #2) and undergoes independent post-action `gripper_empty` sensor verification.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any, Literal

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


class PlaceAtTargetInput(BaseModel):
    target_zone: str | None = Field(
        default=None,
        description="预配置的桌面命名区域 ID 或中文标签（如 'left_storage'、'左侧收纳区'）。",
    )
    landmark: str | None = Field(
        default=None,
        description="可选已记录的 6-DoF 空间地标名/别名/ID（优先使用录制的无碰撞进出预备位）。",
    )
    skill_name: str | None = Field(
        default=None,
        description="与 landmark 配合指定的技能名；留空时按全局/草稿地标查找。",
    )
    target_pose_base: dict[str, Any] | None = Field(
        default=None,
        description="可选显式 base_link 放置目标位姿 {x, y, z, roll?, pitch?, yaw?}（米/弧度，可承接 vision_localize_plane 输出）。",
    )
    object_height_m: float = Field(
        default=0.04,
        ge=0.005,
        le=0.25,
        description="当前夹持物体的估计高度（米，默认 0.04m；放置到桌面平面或区域时用于抬高释放点避免压桌）。",
    )
    release_clearance_m: float = Field(
        default=0.010,
        ge=0.0,
        le=0.05,
        description="释放前相对表面/地标的额外安全余量（米，默认 0.010m）。",
    )
    approach_offset_z_m: float = Field(
        default=0.08,
        ge=0.02,
        le=0.25,
        description="下降前的正上方安全预备悬停高度偏移（米，默认 0.08m）。",
    )
    retract_height_m: float = Field(
        default=0.08,
        ge=0.02,
        le=0.25,
        description="开爪释放后垂直安全上抬撤退高度（米，默认 0.08m）。",
    )
    speed_scale: float = Field(
        default=0.45,
        ge=0.05,
        le=1.0,
        description="运动速度倍率（0.05~1.0）。",
    )
    post_action: Literal["retract", "home", "look_desk"] = Field(
        default="home",
        description="松爪上抬后的收尾姿态：home（默认安全撤退后回 home 待机位并将空夹爪轻度闭合至约 20%）| retract（原地安全撤退）| look_desk。",
    )
    dry_run: bool = Field(
        default=False,
        description="仅计算放置轨迹并校验工作区，不下发物理运动。",
    )


class PlaceAtTargetOutput(BaseModel):
    destination_kind: str
    destination_label: str
    placed_pose: dict[str, Any]
    released: bool = False
    steps_executed: int = 0
    termination_reason: str


def _clamp_pose(pose: Pose3D, bounds: Any | None, *, floor_z_m: float = 0.015) -> Pose3D:
    z = max(float(floor_z_m), float(pose.z))
    if bounds is None:
        return pose.model_copy(update={"z": round(z, 5)})
    return pose.model_copy(
        update={
            "x": round(max(float(bounds.x_min), min(float(bounds.x_max), float(pose.x))), 5),
            "y": round(max(float(bounds.y_min), min(float(bounds.y_max), float(pose.y))), 5),
            "z": round(max(float(bounds.z_min), min(float(bounds.z_max), z)), 5),
        }
    )


class PlaceAtTargetSkill(BaseSkill[PlaceAtTargetInput, PlaceAtTargetOutput]):
    """Depth-free safe placement onto a desk zone, recorded landmark, or explicit plane pose."""

    input_model = PlaceAtTargetInput
    output_model = PlaceAtTargetOutput

    def __init__(self, *, landmarks: Any | None = None) -> None:
        super().__init__()
        self._landmarks = landmarks

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            guidance=(
                "将机械臂当前已夹持的物体安全放到指定桌面分区（`target_zone`）、已记录地标（`landmark`）、"
                "单目平面定位坐标（`target_pose_base`）或双 RGB 三角测高得到的真实 3D 顶面坐标（`vision_triangulate_rgb` 输出的 `place_top_pose_base`，`z_assumed=false`）时调用 `place_at_target(...)`；无需深度相机。"
                "严禁把未测高的 `z_assumed=true` 桌面平面坐标用于未知高度物体的顶面叠放（叠放必须先用 `vision_triangulate_rgb` 实测顶面高度或使用深度相机 `place_rgbd`）。"
            ),
            skill_id="manipulation.place_at_target",
            tool_name="place_at_target",
            category="manipulation",
            implementation_mode="hybrid",
            name="通用安全放置（分区/地标/平面坐标）",
            description=(
                "不依赖深度相机，将当前夹持物体按「上方悬停 → 缓降 → 开爪释放 → 垂直撤退」安全放到"
                "桌面命名分区（target_zone）、示教空间地标（landmark）或桌面平面坐标（target_pose_base），"
                "并执行独立的夹爪空爪传感器后置核验。"
            ),
            required_resources=[HardwareResource.ARM_MOTION, HardwareResource.GRIPPER],
            required_hardware=["arm", "gripper"],
            preconditions=["safety_ready", "holding_object"],
            expected_postconditions=["gripper_empty"],
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.PHYSICAL_STATE_CHANGE,
            cancellable=True,
            concurrent_allowed=False,
            tags=["manipulation", "place", "depth_free"],
            timeout_sec=60.0,
        )

    async def check_preconditions(
        self, ctx: SkillContext, params: PlaceAtTargetInput
    ) -> tuple[bool, str]:
        if not any(
            (
                (params.target_zone or "").strip(),
                (params.landmark or "").strip(),
                params.target_pose_base is not None,
            )
        ):
            return False, "place_at_target 必须提供 target_zone、landmark 或 target_pose_base 之一。"
        if not params.dry_run and not ctx.world.snapshot().gripper_feedback.is_holding_detected:
            return False, "夹爪当前未检测到夹持物体，无法执行放置动作。"
        return True, "OK"

    async def execute(self, ctx: SkillContext, params: PlaceAtTargetInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

        def _fail(code: SkillErrorCode, msg: str, *, steps: int = 0) -> SkillResult:
            self._last_status = "error"
            self._last_error = msg
            return SkillResult(
                ok=False,
                error_code=code,
                message=msg,
                started_at=started,
                finished_at=time.monotonic(),
                output={"steps_executed": steps},
            )

        cfg_ref = getattr(ctx.world, "_config", None)
        bounds = getattr(getattr(cfg_ref, "workspace", None), "safe_workspace_bounds", None)
        floor_z = float(getattr(bounds, "z_min", 0.015))

        dest_kind = ""
        dest_label = ""
        place_pose: Pose3D | None = None
        landmark_joints: list[float] | None = None
        landmark_approach_joints: list[float] | None = None
        needs_cal_check = False

        # 1. Resolve destination geometry (landmark -> target_zone -> target_pose_base)
        if (params.landmark or "").strip():
            if self._landmarks is None:
                return _fail(SkillErrorCode.PRECONDITION_FAILED, "地标管理器未初始化。")
            lm, _lm_scope = self._landmarks.resolve(
                params.landmark.strip(),
                skill_name=(params.skill_name or "").strip() or None,
            )
            if lm is None:
                return _fail(
                    SkillErrorCode.INVALID_PARAMS,
                    f"未找到空间地标 '{params.landmark}'（skill={params.skill_name or 'any'}）。",
                )
            cur_mode = "simulation" if ctx.robot.is_simulation else "hardware"
            if lm.recorded_mode and lm.recorded_mode != cur_mode:
                return _fail(
                    SkillErrorCode.PRECONDITION_FAILED,
                    f"地标 '{lm.name}' 录制于 {lm.recorded_mode} 模式，与当前 {cur_mode} 模式不匹配（Hard Invariant #8）。",
                )
            dest_kind = "landmark"
            dest_label = lm.name or lm.landmark_id
            ee = lm.ee_pose_base_link or {}
            place_pose = Pose3D(
                x=float(ee.get("x", 0.28)),
                y=float(ee.get("y", 0.0)),
                z=float(ee.get("z", 0.10)),
                roll=float(ee.get("roll", 0.0)),
                pitch=float(ee.get("pitch", math.pi / 2.0)),
                yaw=float(ee.get("yaw", 0.0)),
                frame_id="base_link",
                unit="m",
                source="landmark",
            )
            if lm.joints_rad:
                landmark_joints = [float(v) for v in lm.joints_rad]
            if lm.approach_joints_rad:
                landmark_approach_joints = [float(v) for v in lm.approach_joints_rad]
        elif (params.target_zone or "").strip():
            z_query = params.target_zone.strip()
            zc = ctx.world.get_zone_center(z_query)
            if zc is None:
                return _fail(SkillErrorCode.INVALID_PARAMS, f"未找到桌面命名分区 '{z_query}'。")
            dest_kind = "desk_zone"
            dest_label = z_query
            z_release = max(floor_z, float(zc.z) + 0.5 * float(params.object_height_m) + float(params.release_clearance_m))
            place_pose = _clamp_pose(
                zc.model_copy(update={"z": z_release, "roll": 0.0, "pitch": math.pi / 2.0, "yaw": 0.0}),
                bounds,
                floor_z_m=floor_z,
            )
        elif params.target_pose_base is not None:
            raw = params.target_pose_base
            for ax in ("x", "y", "z"):
                if ax not in raw or not math.isfinite(float(raw[ax])):
                    return _fail(SkillErrorCode.INVALID_PARAMS, f"target_pose_base 缺少有效坐标 '{ax}'。")
            dest_kind = "plane_pose" if raw.get("z_assumed") else "pose"
            dest_label = f"({float(raw['x']):.3f}, {float(raw['y']):.3f}, {float(raw['z']):.3f})m"
            z_release = max(
                floor_z,
                float(raw["z"]) + 0.5 * float(params.object_height_m) + float(params.release_clearance_m),
            )
            cal_ver = raw.get("calibration_version")
            needs_cal_check = bool(cal_ver)
            place_pose = _clamp_pose(
                Pose3D(
                    x=float(raw["x"]),
                    y=float(raw["y"]),
                    z=z_release,
                    roll=float(raw.get("roll", 0.0)),
                    pitch=float(raw.get("pitch", math.pi / 2.0)),
                    yaw=float(raw.get("yaw", 0.0)),
                    frame_id=str(raw.get("frame_id") or "base_link"),
                    unit=str(raw.get("unit") or "m"),
                    source=str(raw.get("source") or "place_at_target"),
                    calibration_version=cal_ver,
                ),
                bounds,
                floor_z_m=floor_z,
            )
        else:
            return _fail(SkillErrorCode.INVALID_PARAMS, "缺少放置目标。")

        assert place_pose is not None
        approach_pose = _clamp_pose(
            place_pose.model_copy(update={"z": place_pose.z + float(params.approach_offset_z_m)}),
            bounds,
            floor_z_m=floor_z,
        )
        retract_pose = _clamp_pose(
            place_pose.model_copy(update={"z": place_pose.z + float(params.retract_height_m)}),
            bounds,
            floor_z_m=floor_z,
        )

        if params.dry_run:
            self._last_status = "idle"
            return SkillResult(
                ok=True,
                error_code=SkillErrorCode.OK,
                message=f"通用放置试运行完成（目标={dest_label}，未下发物理运动）。",
                output=PlaceAtTargetOutput(
                    destination_kind=dest_kind,
                    destination_label=dest_label,
                    placed_pose=place_pose.model_dump(),
                    released=False,
                    steps_executed=0,
                    termination_reason="dry_run_completed",
                ).model_dump(),
                started_at=started,
                finished_at=time.monotonic(),
                metadata={"dry_run": True},
            )

        steps = 0
        first_motion_at: float | None = None

        async def _run_guarded(cmd: MotionCommand, dispatch_fn: Any) -> tuple[bool, SkillErrorCode, str]:
            nonlocal steps, first_motion_at
            if ctx.cancel_event.is_set():
                return False, SkillErrorCode.CANCELLED, "放置任务已取消。"
            verdict, mres = await asyncio.to_thread(
                ctx.safety.execute_guarded_motion, cmd, dispatch_fn
            )
            steps += 1
            if not verdict.allowed:
                return False, SkillErrorCode.SAFETY_BLOCKED, verdict.reason
            if mres is None or not mres.ok:
                return (
                    False,
                    SkillErrorCode.CANCELLED if ctx.cancel_event.is_set() else SkillErrorCode.HARDWARE_ERROR,
                    mres.message if mres else "运动指令执行失败",
                )
            first_motion_at = first_motion_at or mres.first_motion_at
            return True, SkillErrorCode.OK, ""

        # Step 1: Approach hover (prefer recorded landmark approach joints when present)
        if landmark_approach_joints is not None:
            ok, code, msg = await _run_guarded(
                MotionCommand(
                    command_type=MotionCommandType.MOVE_JOINTS,
                    target_joints_rad=landmark_approach_joints,
                    speed_scale=params.speed_scale,
                    metadata={"source": "place_at_target", "phase": "approach_landmark"},
                ),
                lambda spd: ctx.robot.move_joints(
                    landmark_approach_joints, speed_scale=spd, cancel_event=ctx.cancel_event
                ),
            )
        else:
            ok, code, msg = await _run_guarded(
                MotionCommand(
                    command_type=MotionCommandType.MOVE_POSE,
                    target_pose=approach_pose,
                    speed_scale=params.speed_scale,
                    requires_calibration_check=needs_cal_check,
                    metadata={"source": "place_at_target", "phase": "approach"},
                ),
                lambda spd: ctx.robot.move_pose(
                    approach_pose, speed_scale=spd, cancel_event=ctx.cancel_event
                ),
            )
        if not ok:
            return _fail(code, f"移动至放置预备位失败：{msg}", steps=steps)

        # Step 2: Conservative descent to release pose / landmark joints
        descend_spd = min(float(params.speed_scale), 0.35)
        if landmark_joints is not None:
            ok, code, msg = await _run_guarded(
                MotionCommand(
                    command_type=MotionCommandType.MOVE_JOINTS,
                    target_joints_rad=landmark_joints,
                    speed_scale=descend_spd,
                    metadata={"source": "place_at_target", "phase": "descend_landmark"},
                ),
                lambda spd: ctx.robot.move_joints(
                    landmark_joints, speed_scale=spd, cancel_event=ctx.cancel_event
                ),
            )
        else:
            ok, code, msg = await _run_guarded(
                MotionCommand(
                    command_type=MotionCommandType.MOVE_POSE,
                    target_pose=place_pose,
                    speed_scale=descend_spd,
                    requires_calibration_check=needs_cal_check,
                    metadata={"source": "place_at_target", "phase": "descend"},
                ),
                lambda spd: ctx.robot.move_pose(
                    place_pose, speed_scale=spd, cancel_event=ctx.cancel_event
                ),
            )
        if not ok:
            return _fail(code, f"下放至放置位失败：{msg}", steps=steps)

        # Step 3: Release gripper
        ok, code, msg = await _run_guarded(
            MotionCommand(
                command_type=MotionCommandType.SET_GRIPPER,
                gripper_open_ratio=1.0,
                metadata={"source": "place_at_target", "phase": "release"},
            ),
            lambda _spd: ctx.robot.set_gripper(1.0),
        )
        if not ok:
            return _fail(code, f"松爪释放失败：{msg}", steps=steps)

        await asyncio.sleep(0.06)

        # Step 4: Safe retract
        if landmark_approach_joints is not None:
            ok, code, msg = await _run_guarded(
                MotionCommand(
                    command_type=MotionCommandType.MOVE_JOINTS,
                    target_joints_rad=landmark_approach_joints,
                    speed_scale=params.speed_scale,
                    metadata={"source": "place_at_target", "phase": "retract_landmark"},
                ),
                lambda spd: ctx.robot.move_joints(
                    landmark_approach_joints, speed_scale=spd, cancel_event=ctx.cancel_event
                ),
            )
        else:
            ok, code, msg = await _run_guarded(
                MotionCommand(
                    command_type=MotionCommandType.MOVE_POSE,
                    target_pose=retract_pose,
                    speed_scale=params.speed_scale,
                    requires_calibration_check=needs_cal_check,
                    metadata={"source": "place_at_target", "phase": "retract"},
                ),
                lambda spd: ctx.robot.move_pose(
                    retract_pose, speed_scale=spd, cancel_event=ctx.cancel_event
                ),
            )
        if not ok:
            return _fail(code, f"放置后安全撤退失败：{msg}", steps=steps)

        # Step 5: Optional post_action
        homed_with_rest_gripper = False
        if params.post_action == "home":
            ok_home, _, _ = await _run_guarded(
                MotionCommand(
                    command_type=MotionCommandType.HOME,
                    speed_scale=params.speed_scale,
                    metadata={"source": "place_at_target", "phase": "post_home"},
                ),
                lambda spd: ctx.robot.home(speed_scale=spd, cancel_event=ctx.cancel_event),
            )
            if ok_home and not ctx.cancel_event.is_set():
                grip_after = await asyncio.to_thread(ctx.robot.read_gripper_feedback)
                if not grip_after.is_holding_detected:
                    ok_g, _, _ = await _run_guarded(
                        MotionCommand(
                            command_type=MotionCommandType.SET_GRIPPER,
                            gripper_open_ratio=0.20,
                            gripper_max_torque_nm=0.40,
                            metadata={"source": "place_at_target", "phase": "post_home_rest_gripper"},
                        ),
                        lambda _spd: ctx.robot.set_gripper(0.20, max_torque_nm=0.40),
                    )
                    homed_with_rest_gripper = bool(ok_g)
        elif params.post_action == "look_desk":
            q_desk = ctx.robot.get_preset_joints("look_desk")
            if q_desk is not None:
                await _run_guarded(
                    MotionCommand(
                        command_type=MotionCommandType.MOVE_JOINTS,
                        target_joints_rad=q_desk,
                        speed_scale=params.speed_scale,
                        metadata={"source": "place_at_target", "phase": "post_look_desk"},
                    ),
                    lambda spd: ctx.robot.look_desk(speed_scale=spd, cancel_event=ctx.cancel_event),
                )

        action_end = time.monotonic()
        self._last_status = "idle"
        self._last_error = ""
        tail_msg = (
            "，已回到 home 待机位并轻闭夹爪。"
            if params.post_action == "home" and homed_with_rest_gripper
            else ("并已回到 home 待机位。" if params.post_action == "home" else "并完成撤退。")
        )
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"已将物体安全放置到「{dest_label}」{tail_msg}",
            started_at=started,
            finished_at=action_end,
            first_motion_at=first_motion_at,
            output=PlaceAtTargetOutput(
                destination_kind=dest_kind,
                destination_label=dest_label,
                placed_pose=place_pose.model_dump(),
                released=True,
                steps_executed=steps,
                termination_reason="placed_and_homed" if params.post_action == "home" else "placed_and_retracted",
            ).model_dump(),
        )

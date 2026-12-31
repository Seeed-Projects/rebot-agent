"""Unified 6-DOF arm motion control skill (`arm.control` -> MCP `arm_control`).

Consolidates all core arm motion primitives into a single cohesive tool:
- `home`: move smoothly to desktop ready pose
- `park`: fold smoothly to drop-proof resting park pose (before power-off / idle)
- `look_desk`: raise arm to elevated desk-inspection pose (gripper pointing straight down)
- `look_forward`: raise arm to elevated horizontal forward-looking pose
- `move_relative`: incremental Cartesian jog in base_link (dx_m, dy_m, dz_m)
- `move_joints`: full 6-DOF joint target or single-joint turn (e.g. J1 base rotate)
- `move_to_pose`: absolute Cartesian pose target (x, y, z in base_link, meters)

Every motion primitive passes synchronously through `SafetySupervisor.execute_guarded_motion()`.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.hardware.base import MotionCommand, MotionCommandType
from rebot_agent.robot_runtime.landmarks import resolve_robot_arm_build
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
from rebot_agent.vision.kinematics import (
    CameraIntrinsics,
    build_urdf_chain,
    effective_joint_limits_from_config,
    solve_optical_displacement,
    solve_pixel_aim,
)
from rebot_agent.world.models import Pose3D

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.landmarks import SkillLandmarkManager


def _rpy_to_rot3(roll: float, pitch: float, yaw: float) -> tuple[tuple[float, float, float], ...]:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def _so3_angle_error_deg(
    rpy_a: tuple[float, float, float],
    rpy_b: tuple[float, float, float],
) -> float:
    ra = _rpy_to_rot3(*rpy_a)
    rb = _rpy_to_rot3(*rpy_b)
    trace = sum(ra[i][j] * rb[i][j] for i in range(3) for j in range(3))
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    return math.degrees(math.acos(cos_theta))


class ArmControlInput(BaseModel):
    action: Literal[
        "home",
        "park",
        "look_desk",
        "look_forward",
        "move_relative",
        "move_camera_relative",
        "aim_camera",
        "move_joints",
        "move_to_pose",
        "goto_landmark",
    ] = Field(
        default="home",
        description=(
            "机械臂动作类型："
            "home（回温和待机位）| park（折叠停靠防坠落）| "
            "look_desk（起来看桌面，夹爪垂直朝下俯视桌面）| "
            "look_forward（起来看水平方向，夹爪水平向前平视）| "
            "move_relative（base_link 相对增量移动 dx_m/dy_m/dz_m）| "
            "move_camera_relative（沿相机当前光学坐标系前进/后退/左右/上下/偏航/俯仰，适配任意 J1 朝向）| "
            "aim_camera（单步光学逆运动学，将镜头对准画面中的归一化像素点或目标框）| "
            "move_joints（全 6 轴或单关节转动）| "
            "move_to_pose（移动到绝对坐标 x/y/z）| "
            "goto_landmark（按名称/ID 安全前往技能内空间地标，支持双点无碰撞预备位进出）。"
        ),
    )
    # move_relative parameters
    dx_m: float = Field(default=0.0, ge=-0.25, le=0.25, description="[move_relative] base_link 前(+)/后(-) 增量（米，单步 ±0.25m）。")
    dy_m: float = Field(default=0.0, ge=-0.25, le=0.25, description="[move_relative] base_link 左(+)/右(-) 增量（米，单步 ±0.25m）。")
    dz_m: float = Field(default=0.0, ge=-0.20, le=0.25, description="[move_relative] base_link 上(+)/下(-) 增量（米，单步 -0.20~+0.25m）。")
    # move_camera_relative parameters (camera optical frame)
    forward_m: float = Field(default=0.0, ge=-0.20, le=0.20, description="[move_camera_relative] 沿相机光轴前进(+)/后退(-) 增量（米，如 0.05=前进5cm）。")
    right_m: float = Field(default=0.0, ge=-0.20, le=0.20, description="[move_camera_relative] 沿相机画面右(+)/左(-) 平移增量（米）。")
    up_m: float = Field(default=0.0, ge=-0.20, le=0.20, description="[move_camera_relative] 沿相机画面上(+)/下(-) 平移增量（米）。")
    yaw_deg: float = Field(default=0.0, ge=-45.0, le=45.0, description="[move_camera_relative] 镜头水平向右(+)/向左(-) 转动角度（度）。")
    pitch_deg: float = Field(default=0.0, ge=-35.0, le=35.0, description="[move_camera_relative] 镜头抬头(+)/低头(-) 角度（度）。")
    # aim_camera parameters
    target_uv: tuple[float, float] | None = Field(
        default=None,
        description="[aim_camera] 目标在画面中的归一化坐标 [u, v] ∈ [0,1]（左上角为 [0,0]，中心 [0.5,0.5]）。",
    )
    target_bbox: tuple[float, float, float, float] | None = Field(
        default=None,
        description="[aim_camera] 可选目标归一化框 [x1, y1, x2, y2]，自动取其中心对准。",
    )
    anchor_uv: tuple[float, float] = Field(
        default=(0.5, 0.5),
        description="[aim_camera] 期望目标落点在画面中的归一化位置（默认中心 [0.5, 0.5]）。",
    )
    hfov_deg: float = Field(default=78.0, ge=30.0, le=140.0, description="[aim_camera] 相机水平视场角（度，默认 78°）。")
    # move_joints parameters
    joints_rad: list[float] | None = Field(default=None, description="[move_joints] 6 个关节目标绝对弧度 [J1..J6]。")
    joint_index: int | None = Field(
        default=None,
        ge=1,
        le=6,
        description="[move_joints] 单独微调第几个关节（1=底座, 2=肩, 3=肘, 4=腕俯仰, 5=腕偏航, 6=滚转）。",
    )
    delta_deg: float = Field(default=0.0, ge=-60.0, le=60.0, description="[move_joints] 相对转动角度（度，±60°）。")
    target_deg: float | None = Field(default=None, description="[move_joints] 单关节目标绝对角度（度）。")
    # move_to_pose parameters
    x: float | None = Field(default=None, description="[move_to_pose] base_link 目标 X 坐标（米）。")
    y: float | None = Field(default=None, description="[move_to_pose] base_link 目标 Y 坐标（米）。")
    z: float | None = Field(default=None, description="[move_to_pose] base_link 目标 Z 坐标（米）。")
    roll: float | None = Field(
        default=None,
        description="[move_to_pose] 可选目标滚转角 roll（弧度）；与 pitch/yaw 均省略时保持当前末端姿态。",
    )
    pitch: float | None = Field(
        default=None,
        description="[move_to_pose] 可选目标俯仰角 pitch（弧度，如 1.5708 表示垂直俯视桌面，0.0 表示水平平视）。",
    )
    yaw: float | None = Field(
        default=None,
        description="[move_to_pose] 可选目标偏航角 yaw（弧度）。",
    )
    target_pose: dict[str, Any] | None = Field(
        default=None,
        description=(
            "[move_to_pose] 可选完整 6-DoF 目标位姿字典 {x, y, z, roll?, pitch?, yaw?}（单位 m/rad），"
            "可直接传入 vision_localize_plane 返回的 recommended_wrist_inspect_pose（含垂直俯视姿态）一步对准目标。"
        ),
    )
    calibration_version: str | None = Field(default=None, description="[move_to_pose] 可选标定版本号校验。")
    # goto_landmark parameters
    landmark: str | None = Field(
        default=None,
        description="[goto_landmark] 目标空间地标名称或 ID（如「咖啡机出水口」或 'coffee-spout'）。",
    )
    skill_name: str | None = Field(
        default=None,
        description="[goto_landmark] 该地标所属技能英文 slug（留空时查草稿地标区）。",
    )
    landmark_phase: Literal["approach_then_target", "target", "approach", "retract"] = Field(
        default="approach_then_target",
        description=(
            "[goto_landmark] 进出阶段："
            "approach_then_target（先到预备位再慢速切入目标点，默认防撞）| "
            "target（直达目标点）| approach（仅到预备位）| retract（从目标点沿安全路径撤回预备位）。"
        ),
    )
    apply_gripper: bool = Field(
        default=False,
        description="[goto_landmark] 到达地标后是否同步到地标记录的夹爪开合度（默认 false，防搬运时意外松爪）。",
    )
    allow_cross_mode: bool = Field(
        default=False,
        description="[goto_landmark] 仅人工确认安全后才允许将仿真地标低速跑在真机上（默认严禁 false）。",
    )
    # Shared speed scaling & optional idle gripper tuck on home
    speed_scale: float = Field(default=0.5, ge=0.05, le=1.0, description="保守速度比例（0.05–1.0，默认 0.5）。")
    rest_gripper: bool = Field(
        default=False,
        description="[home] 回到 home 待机位后，若确认空爪未夹持物体，是否将夹爪柔和微闭至约 20% 整理姿态（默认 false；独立任务收尾回待机位时建议传 true）。",
    )


class ArmControlOutput(BaseModel):
    action: str
    preset: str | None = None
    landmark_id: str | None = None
    landmark_name: str | None = None
    landmark_phase: str | None = None
    reached_pose: dict[str, Any] | None = None
    target_joints_rad: list[float] | None = None
    measured_joints_rad: list[float] | None = None
    homed: bool | None = None
    parked: bool | None = None
    gripper_rested: bool | None = None
    achieved_optical_delta_m: list[float] | None = None
    achieved_yaw_deg: float | None = None
    achieved_pitch_deg: float | None = None
    warnings: list[str] = Field(default_factory=list)


class ArmControlSkill(BaseSkill[ArmControlInput, ArmControlOutput]):
    input_model = ArmControlInput
    output_model = ArmControlOutput

    def __init__(self, landmark_manager: SkillLandmarkManager | None = None) -> None:
        super().__init__()
        self._landmark_manager = landmark_manager

    def set_landmark_manager(self, landmark_manager: SkillLandmarkManager | None) -> None:
        self._landmark_manager = landmark_manager

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            guidance='- `arm_control(action="home|park|look_desk|look_forward|move_relative|move_camera_relative|aim_camera|move_joints|move_to_pose|goto_landmark", ...)`：机械臂复位、折叠停靠、俯视桌面、水平平视、微调、沿相机光轴移动、光学对准、转关节、定姿移动以及安全前往指定技能的 6-DoF 空间地标（`goto_landmark` 支持双点无碰撞预备位与 `skill_name` 隔离）',
            skill_id="arm.control",
            tool_name="arm_control",
            name="机械臂运动控制",
            description=(
                "统一控制 6 轴机械臂运动：回待机位 (home)、折叠停靠 (park)、"
                "起来看桌面/夹爪朝下 (look_desk)、起来看水平方向/平视 (look_forward)、"
                "base_link 相对微调 (move_relative)、沿相机光学轴前进/平移/转角 (move_camera_relative)、"
                "单步光学逆解对准像素目标 (aim_camera)、关节角/底座旋转 (move_joints)、"
                "绝对坐标移动 (move_to_pose) 与按名安全前往空间地标 (goto_landmark)。"
            ),
            version="1.0.0",
            implementation_mode="hybrid",
            category="arm",
            preconditions=["safety_ready"],
            expected_postconditions=[],
            required_resources=[HardwareResource.ARM_MOTION],
            required_hardware=["arm"],
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=18.0,
            cancellable=True,
            concurrent_allowed=False,
        )

    async def execute(self, ctx: SkillContext, params: ArmControlInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

        if params.action == "home":
            return await self._exec_home(ctx, params, started)
        if params.action == "park":
            return await self._exec_park(ctx, params, started)
        if params.action in ("look_desk", "look_forward"):
            return await self._exec_preset_pose(ctx, params, started, preset=params.action)
        if params.action == "move_relative":
            return await self._exec_move_relative(ctx, params, started)
        if params.action == "move_camera_relative":
            return await self._exec_move_camera_relative(ctx, params, started)
        if params.action == "aim_camera":
            return await self._exec_aim_camera(ctx, params, started)
        if params.action == "move_joints":
            return await self._exec_move_joints(ctx, params, started)
        if params.action == "move_to_pose":
            return await self._exec_move_to_pose(ctx, params, started)
        if params.action == "goto_landmark":
            return await self._exec_goto_landmark(ctx, params, started)

        self._last_status = "error"
        return SkillResult(
            ok=False,
            error_code=SkillErrorCode.INVALID_PARAMS,
            message=f"Unsupported arm_control action: {params.action}",
            started_at=started,
            finished_at=time.monotonic(),
        )

    async def _exec_home(self, ctx: SkillContext, params: ArmControlInput, started: float) -> SkillResult:
        cmd = MotionCommand(command_type=MotionCommandType.HOME, speed_scale=params.speed_scale)
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.home(speed_scale=spd, cancel_event=ctx.cancel_event),
        )
        if not verdict.allowed:
            return self._fail_blocked(verdict.reason, started)
        if res is None or not res.ok:
            return self._fail_motion(ctx, res, "Home motion failed.", started)

        gripper_rested: bool | None = None
        if params.rest_gripper and not ctx.cancel_event.is_set():
            has_gripper_fn = getattr(ctx.robot, "is_peripheral_installed", None)
            has_gripper = True if not callable(has_gripper_fn) else bool(has_gripper_fn("gripper"))
            if has_gripper:
                grip = await asyncio.to_thread(ctx.robot.read_gripper_feedback)
                if not grip.is_holding_detected and grip.open_ratio > 0.25:
                    cmd_grip = MotionCommand(
                        command_type=MotionCommandType.SET_GRIPPER,
                        gripper_open_ratio=0.20,
                        gripper_max_torque_nm=0.40,
                        metadata={"source": "arm_control", "phase": "home_rest_gripper"},
                    )
                    v_g, r_g = await asyncio.to_thread(
                        ctx.safety.execute_guarded_motion,
                        cmd_grip,
                        lambda _spd: ctx.robot.set_gripper(0.20, max_torque_nm=0.40),
                    )
                    gripper_rested = bool(v_g.allowed and r_g is not None and r_g.ok)
                else:
                    gripper_rested = False

        after = await asyncio.to_thread(ctx.robot.read_arm_state)
        self._last_status = "idle"
        self._last_error = ""
        msg = (
            "机械臂已平滑回到安全待机位，空夹爪已轻度闭合整理。"
            if gripper_rested
            else "机械臂已平滑回到安全待机位。"
        )
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=msg,
            output={
                "action": "home",
                "homed": True,
                "gripper_rested": gripper_rested,
                "reached_pose": after.ee_pose.model_dump(),
                "measured_joints_rad": [round(v, 4) for v in after.joint_positions_rad],
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=res.first_motion_at,
        )

    async def _exec_park(self, ctx: SkillContext, params: ArmControlInput, started: float) -> SkillResult:
        spd_cap = min(0.8, params.speed_scale)
        cmd = MotionCommand(command_type=MotionCommandType.PARK, speed_scale=spd_cap)
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.park(speed_scale=spd, cancel_event=ctx.cancel_event),
        )
        if not verdict.allowed:
            return self._fail_blocked(verdict.reason, started)
        if res is None or not res.ok:
            return self._fail_motion(ctx, res, "Park motion failed.", started)
        after = await asyncio.to_thread(ctx.robot.read_arm_state)
        self._last_status = "idle"
        self._last_error = ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message="机械臂已低速折叠回安全停靠位，可安全休眠或断电。",
            output={
                "action": "park",
                "parked": True,
                "reached_pose": after.ee_pose.model_dump(),
                "measured_joints_rad": [round(v, 4) for v in after.joint_positions_rad],
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=res.first_motion_at,
        )

    async def _exec_preset_pose(
        self,
        ctx: SkillContext,
        params: ArmControlInput,
        started: float,
        *,
        preset: Literal["look_desk", "look_forward"],
    ) -> SkillResult:
        q_target = ctx.robot.get_preset_joints(preset)
        if not q_target:
            self._last_status = "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.INVALID_PARAMS,
                message=f"机械臂未配置预设姿态：{preset}。",
                started_at=started,
                finished_at=time.monotonic(),
            )
        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_JOINTS,
            target_joints_rad=q_target,
            speed_scale=params.speed_scale,
            metadata={"preset": preset},
        )
        dispatch_fn = ctx.robot.look_desk if preset == "look_desk" else ctx.robot.look_forward
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: dispatch_fn(speed_scale=spd, cancel_event=ctx.cancel_event),
        )
        if not verdict.allowed:
            return self._fail_blocked(verdict.reason, started)
        if res is None or not res.ok:
            return self._fail_motion(ctx, res, f"Preset posture '{preset}' motion failed.", started)
        after = await asyncio.to_thread(ctx.robot.read_arm_state)
        self._last_status = "idle"
        self._last_error = ""
        msg = (
            "机械臂已抬起至俯视桌面位（夹爪垂直朝下）。"
            if preset == "look_desk"
            else "机械臂已抬起至水平平视位（夹爪水平向前）。"
        )
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=msg,
            output={
                "action": preset,
                "preset": preset,
                "target_joints_rad": [round(v, 4) for v in q_target],
                "measured_joints_rad": [round(v, 4) for v in after.joint_positions_rad],
                "reached_pose": after.ee_pose.model_dump(),
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=res.first_motion_at,
        )

    async def _exec_move_relative(self, ctx: SkillContext, params: ArmControlInput, started: float) -> SkillResult:
        if abs(params.dx_m) < 1e-4 and abs(params.dy_m) < 1e-4 and abs(params.dz_m) < 1e-4:
            self._last_status = "idle"
            cur = await asyncio.to_thread(ctx.robot.read_arm_state)
            return SkillResult(
                ok=True,
                error_code=SkillErrorCode.OK,
                message="相对偏移为 0，机械臂保持当前位置。",
                output={"action": "move_relative", "reached_pose": cur.ee_pose.model_dump()},
                started_at=started,
                finished_at=time.monotonic(),
            )

        cur_state = await asyncio.to_thread(ctx.robot.read_arm_state)
        cur = cur_state.ee_pose
        target = Pose3D(
            x=round(cur.x + params.dx_m, 4),
            y=round(cur.y + params.dy_m, 4),
            z=round(cur.z + params.dz_m, 4),
            roll=cur.roll,
            pitch=cur.pitch,
            yaw=cur.yaw,
            frame_id=cur.frame_id or "base_link",
            unit="m",
            source="relative_jog",
            calibration_version=ctx.world.calibration.version,
        )
        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_POSE,
            target_pose=target,
            speed_scale=params.speed_scale,
            requires_calibration_check=False,
        )
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.move_pose(target, speed_scale=spd, cancel_event=ctx.cancel_event),
        )
        if not verdict.allowed:
            return self._fail_blocked(verdict.reason, started)
        if res is None or not res.ok:
            return self._fail_motion(ctx, res, "Relative move failed.", started)
        after = await asyncio.to_thread(ctx.robot.read_arm_state)
        self._last_status = "idle"
        self._last_error = ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=(
                f"已完成相对微调 (Δx={params.dx_m:+.2f}m, Δy={params.dy_m:+.2f}m, Δz={params.dz_m:+.2f}m)，"
                f"当前位置 ({after.ee_pose.x:.3f}, {after.ee_pose.y:.3f}, {after.ee_pose.z:.3f})m。"
            ),
            output={
                "action": "move_relative",
                "reached_pose": after.ee_pose.model_dump(),
                "measured_joints_rad": [round(v, 4) for v in after.joint_positions_rad],
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=res.first_motion_at,
        )

    async def _exec_move_camera_relative(
        self, ctx: SkillContext, params: ArmControlInput, started: float
    ) -> SkillResult:
        if (
            abs(params.forward_m) < 1e-4
            and abs(params.right_m) < 1e-4
            and abs(params.up_m) < 1e-4
            and abs(params.yaw_deg) < 0.1
            and abs(params.pitch_deg) < 0.1
        ):
            self._last_status = "idle"
            cur = await asyncio.to_thread(ctx.robot.read_arm_state)
            return SkillResult(
                ok=True,
                error_code=SkillErrorCode.OK,
                message="相机光轴相对增量为 0，机械臂保持当前位置。",
                output={"action": "move_camera_relative", "reached_pose": cur.ee_pose.model_dump()},
                started_at=started,
                finished_at=time.monotonic(),
            )

        snap = ctx.world.snapshot()
        if snap.hardware_profile is not None and not (
            {"wrist_rgb_camera", "wrist_camera"} & set(snap.hardware_profile.available_capabilities)
        ):
            self._last_status = "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.PRECONDITION_FAILED,
                message="move_camera_relative 仅支持腕部摄像头（Eye-in-Hand），当前未装配可用的腕部摄像头。",
                started_at=started,
                finished_at=time.monotonic(),
            )
        cfg_ref = getattr(ctx.world, "_config", None)
        model_name = (
            str(getattr(getattr(cfg_ref, "hardware", None), "model_name", ""))
            or "Seeed-reBot-Arm-B601-DM"
        )
        cur_state = await asyncio.to_thread(ctx.robot.read_arm_state)
        q_cur = list(cur_state.joint_positions_rad)
        try:
            chain, profile = build_urdf_chain(model_name)
        except (ValueError, FileNotFoundError) as exc:
            self._last_status = "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.HARDWARE_ERROR,
                message=f"无法加载机械臂 URDF 运动学模型：{exc}",
                started_at=started,
                finished_at=time.monotonic(),
            )

        q_min, q_max = effective_joint_limits_from_config(
            chain, profile, cfg_ref, is_simulation=not ctx.robot.uses_realtime_dynamics
        )
        ready_pose = ctx.robot.get_preset_joints("look_forward") or list(profile.ready_pose)
        sol = solve_optical_displacement(
            chain,
            q_cur,
            forward_m=params.forward_m,
            right_m=params.right_m,
            up_m=params.up_m,
            yaw_rad=math.radians(params.yaw_deg),
            pitch_rad=math.radians(params.pitch_deg),
            servo_joints=profile.servo_joint_indices,
            q_min=q_min,
            q_max=q_max,
            ready_pose=ready_pose,
            workspace_radius_m=profile.workspace_radius_m,
            workspace_z_min_m=profile.workspace_z_min_m,
            enforce_workspace=ctx.robot.uses_realtime_dynamics,
        )

        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_JOINTS,
            target_joints_rad=sol.q_target,
            speed_scale=params.speed_scale,
            metadata={"optical_move": True},
        )
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.move_joints(sol.q_target, speed_scale=spd, cancel_event=ctx.cancel_event),
        )
        if not verdict.allowed:
            return self._fail_blocked(verdict.reason, started)
        if res is None or not res.ok:
            return self._fail_motion(ctx, res, "Camera-frame relative move failed.", started)
        after = await asyncio.to_thread(ctx.robot.read_arm_state)
        self._last_status = "idle"
        self._last_error = ""
        fwd_cm = sol.achieved_optical_delta_m[2] * 100.0
        warn_suffix = f"（{'；'.join(sol.warnings)}）" if sol.warnings else ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=(
                f"已沿相机光轴移动完成（前进 {fwd_cm:+.1f}cm，右移 {sol.achieved_optical_delta_m[0]*100:+.1f}cm，"
                f"偏航 {sol.achieved_yaw_deg:+.1f}°，俯仰 {sol.achieved_pitch_deg:+.1f}°）{warn_suffix}。"
            ),
            output={
                "action": "move_camera_relative",
                "target_joints_rad": [round(v, 4) for v in sol.q_target],
                "measured_joints_rad": [round(v, 4) for v in after.joint_positions_rad],
                "reached_pose": after.ee_pose.model_dump(),
                "achieved_optical_delta_m": list(sol.achieved_optical_delta_m),
                "achieved_yaw_deg": sol.achieved_yaw_deg,
                "achieved_pitch_deg": sol.achieved_pitch_deg,
                "warnings": list(sol.warnings or []),
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=res.first_motion_at,
        )

    async def _exec_aim_camera(
        self, ctx: SkillContext, params: ArmControlInput, started: float
    ) -> SkillResult:
        uv: tuple[float, float] | None = params.target_uv
        if uv is None and params.target_bbox is not None:
            x1, y1, x2, y2 = params.target_bbox
            if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                self._last_status = "error"
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.INVALID_PARAMS,
                    message="aim_camera 的 target_bbox 必须是合法归一化框 [x1, y1, x2, y2]。",
                    started_at=started,
                    finished_at=time.monotonic(),
                )
            uv = (0.5 * (x1 + x2), 0.5 * (y1 + y2))
        if uv is None:
            self._last_status = "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.INVALID_PARAMS,
                message="aim_camera 需要提供 target_uv 或 target_bbox。",
                started_at=started,
                finished_at=time.monotonic(),
            )
        if not (0.0 <= uv[0] <= 1.0 and 0.0 <= uv[1] <= 1.0):
            self._last_status = "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.INVALID_PARAMS,
                message="aim_camera 的 target_uv 必须在 [0, 1] 范围内。",
                started_at=started,
                finished_at=time.monotonic(),
            )

        snap = ctx.world.snapshot()
        if snap.hardware_profile is not None and not (
            {"wrist_rgb_camera", "wrist_camera"} & set(snap.hardware_profile.available_capabilities)
        ):
            self._last_status = "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.PRECONDITION_FAILED,
                message="aim_camera 仅支持腕部摄像头（Eye-in-Hand），当前未装配可用的腕部摄像头。",
                started_at=started,
                finished_at=time.monotonic(),
            )
        cfg_ref = getattr(ctx.world, "_config", None)
        model_name = (
            str(getattr(getattr(cfg_ref, "hardware", None), "model_name", ""))
            or "Seeed-reBot-Arm-B601-DM"
        )
        cur_state = await asyncio.to_thread(ctx.robot.read_arm_state)
        q_cur = list(cur_state.joint_positions_rad)
        try:
            chain, profile = build_urdf_chain(model_name)
        except (ValueError, FileNotFoundError) as exc:
            self._last_status = "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.HARDWARE_ERROR,
                message=f"无法加载机械臂 URDF 运动学模型：{exc}",
                started_at=started,
                finished_at=time.monotonic(),
            )

        q_min, q_max = effective_joint_limits_from_config(
            chain, profile, cfg_ref, is_simulation=not ctx.robot.uses_realtime_dynamics
        )
        ready_pose = ctx.robot.get_preset_joints("look_forward") or list(profile.ready_pose)
        intrinsics = CameraIntrinsics.from_hfov(640, 480, params.hfov_deg)
        sol = solve_pixel_aim(
            chain,
            q_cur,
            uv,
            anchor_uv=params.anchor_uv,
            intrinsics=intrinsics,
            servo_joints=profile.servo_joint_indices,
            q_min=q_min,
            q_max=q_max,
            ready_pose=ready_pose,
            workspace_radius_m=profile.workspace_radius_m,
            workspace_z_min_m=profile.workspace_z_min_m,
            enforce_workspace=ctx.robot.uses_realtime_dynamics,
        )

        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_JOINTS,
            target_joints_rad=sol.q_target,
            speed_scale=params.speed_scale,
            metadata={"aim_camera": True, "target_uv": list(uv)},
        )
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.move_joints(sol.q_target, speed_scale=spd, cancel_event=ctx.cancel_event),
        )
        if not verdict.allowed:
            return self._fail_blocked(verdict.reason, started)
        if res is None or not res.ok:
            return self._fail_motion(ctx, res, "Aim camera motion failed.", started)
        after = await asyncio.to_thread(ctx.robot.read_arm_state)
        self._last_status = "idle"
        self._last_error = ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=(
                f"已通过光学逆运动学将镜头对准目标 ({uv[0]:.2f}, {uv[1]:.2f}) "
                f"（偏航 {sol.achieved_yaw_deg:+.1f}°，俯仰 {sol.achieved_pitch_deg:+.1f}°）。"
            ),
            output={
                "action": "aim_camera",
                "target_joints_rad": [round(v, 4) for v in sol.q_target],
                "measured_joints_rad": [round(v, 4) for v in after.joint_positions_rad],
                "reached_pose": after.ee_pose.model_dump(),
                "achieved_yaw_deg": sol.achieved_yaw_deg,
                "achieved_pitch_deg": sol.achieved_pitch_deg,
                "warnings": list(sol.warnings or []),
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=res.first_motion_at,
        )

    async def _exec_move_joints(self, ctx: SkillContext, params: ArmControlInput, started: float) -> SkillResult:
        cur_state = await asyncio.to_thread(ctx.robot.read_arm_state)
        q_cur = list(cur_state.joint_positions_rad)

        if params.joints_rad is not None:
            if len(params.joints_rad) != len(q_cur):
                self._last_status = "error"
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.INVALID_PARAMS,
                    message=f"需要 {len(q_cur)} 个关节角，实际收到 {len(params.joints_rad)} 个。",
                    started_at=started,
                    finished_at=time.monotonic(),
                )
            q_target = [float(v) for v in params.joints_rad]
        elif params.joint_index is not None:
            q_target = list(q_cur)
            idx = params.joint_index - 1
            cfg_ref = getattr(ctx.world, "_config", None)
            if cfg_ref is not None:
                lim = cfg_ref.hardware.arm_limits
                for j_i in range(min(len(q_target), lim.dof)):
                    if j_i != idx:
                        q_target[j_i] = max(lim.joint_min_rad[j_i], min(lim.joint_max_rad[j_i], q_target[j_i]))
            if params.target_deg is not None:
                q_target[idx] = math.radians(params.target_deg)
            else:
                q_target[idx] = q_cur[idx] + math.radians(params.delta_deg)
        else:
            self._last_status = "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.INVALID_PARAMS,
                message="move_joints 需要提供 joints_rad 或 joint_index（配合 delta_deg / target_deg）。",
                started_at=started,
                finished_at=time.monotonic(),
            )

        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_JOINTS,
            target_joints_rad=q_target,
            speed_scale=params.speed_scale,
        )
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.move_joints(q_target, speed_scale=spd, cancel_event=ctx.cancel_event),
        )
        if not verdict.allowed:
            return self._fail_blocked(verdict.reason, started)
        if res is None or not res.ok:
            return self._fail_motion(ctx, res, "Joint motion failed.", started)
        after = await asyncio.to_thread(ctx.robot.read_arm_state)
        self._last_status = "idle"
        self._last_error = ""
        if params.joint_index is not None:
            msg = f"关节 J{params.joint_index} 已转动至 {math.degrees(after.joint_positions_rad[params.joint_index - 1]):+.1f}°。"
        else:
            msg = "全部关节已平稳移动至目标角度。"
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=msg,
            output={
                "action": "move_joints",
                "target_joints_rad": [round(v, 4) for v in q_target],
                "measured_joints_rad": [round(v, 4) for v in after.joint_positions_rad],
                "reached_pose": after.ee_pose.model_dump(),
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=res.first_motion_at,
        )

    async def _exec_move_to_pose(self, ctx: SkillContext, params: ArmControlInput, started: float) -> SkillResult:
        tp = params.target_pose if isinstance(params.target_pose, dict) else {}
        raw_x = params.x if params.x is not None else tp.get("x")
        raw_y = params.y if params.y is not None else tp.get("y")
        raw_z = params.z if params.z is not None else tp.get("z")
        if raw_x is None or raw_y is None or raw_z is None:
            self._last_status = "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.INVALID_PARAMS,
                message="move_to_pose 必须提供 x, y, z 目标坐标或包含 x, y, z 的 target_pose（单位：米）。",
                started_at=started,
                finished_at=time.monotonic(),
            )
        raw_roll = params.roll if params.roll is not None else tp.get("roll")
        raw_pitch = params.pitch if params.pitch is not None else tp.get("pitch")
        raw_yaw = params.yaw if params.yaw is not None else tp.get("yaw")
        try:
            x_val, y_val, z_val = float(raw_x), float(raw_y), float(raw_z)
            roll_val = float(raw_roll) if raw_roll is not None else 0.0
            pitch_val = float(raw_pitch) if raw_pitch is not None else 0.0
            yaw_val = float(raw_yaw) if raw_yaw is not None else 0.0
            if not all(math.isfinite(v) for v in (x_val, y_val, z_val, roll_val, pitch_val, yaw_val)):
                raise ValueError("坐标与姿态角必须为有限数值。")
        except (TypeError, ValueError) as exc:
            self._last_status = "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.INVALID_PARAMS,
                message=f"move_to_pose 参数无效：{exc}",
                started_at=started,
                finished_at=time.monotonic(),
            )
        pose = Pose3D(
            x=x_val,
            y=y_val,
            z=z_val,
            roll=roll_val,
            pitch=pitch_val,
            yaw=yaw_val,
            frame_id=str(tp.get("frame_id") or "base_link"),
            unit=str(tp.get("unit") or "m"),
            source=str(tp.get("source") or "skill_target"),
            calibration_version=params.calibration_version or tp.get("calibration_version") or ctx.world.calibration.version,
        )
        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_POSE,
            target_pose=pose,
            speed_scale=params.speed_scale,
            requires_calibration_check=params.calibration_version is not None,
        )
        explicit_orientation = any(v is not None for v in (raw_roll, raw_pitch, raw_yaw))
        strict_orientation = False
        if explicit_orientation and hasattr(ctx.robot, "solve_pose_ik"):
            ok_strict, _, _ = await asyncio.to_thread(
                ctx.robot.solve_pose_ik,
                pose,
                require_orientation=True,
            )
            strict_orientation = bool(ok_strict)
            # If caller only specified pitch (e.g. pitch=1.5708 for downward view) and yaw=0 hits wrist
            # limits at y != 0, try natural radial yaw = atan2(y, x) while keeping strict orientation.
            if not strict_orientation and raw_pitch is not None and raw_roll is None and raw_yaw is None:
                radial_pose = pose.model_copy(update={"yaw": round(math.atan2(y_val, x_val), 5)})
                ok_rad, _, _ = await asyncio.to_thread(
                    ctx.robot.solve_pose_ik,
                    radial_pose,
                    require_orientation=True,
                )
                if ok_rad:
                    pose = radial_pose
                    cmd = cmd.model_copy(update={"target_pose": pose})
                    strict_orientation = True

        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.move_pose(
                pose,
                speed_scale=spd,
                cancel_event=ctx.cancel_event,
                require_orientation=strict_orientation,
            ),
        )
        if not verdict.allowed:
            return self._fail_blocked(verdict.reason, started)
        if res is None or not res.ok:
            return self._fail_motion(ctx, res, "Move to pose failed.", started)
        after = await asyncio.to_thread(ctx.robot.read_arm_state)
        self._last_status = "idle"
        self._last_error = ""
        output: dict[str, Any] = {
            "action": "move_to_pose",
            "reached_pose": after.ee_pose.model_dump(),
            "measured_joints_rad": [round(v, 4) for v in after.joint_positions_rad],
        }
        msg = f"末端已移动至 ({pose.x:.3f}, {pose.y:.3f}, {pose.z:.3f})m。"
        if explicit_orientation:
            if raw_pitch is not None and raw_roll is None and raw_yaw is None:
                orient_err_deg = abs(math.degrees(after.ee_pose.pitch - pitch_val))
            else:
                orient_err_deg = _so3_angle_error_deg(
                    (pose.roll, pose.pitch, pose.yaw),
                    (after.ee_pose.roll, after.ee_pose.pitch, after.ee_pose.yaw),
                )
            orientation_achieved = orient_err_deg <= 15.0
            output["orientation_achieved"] = orientation_achieved
            output["orientation_error_deg"] = round(orient_err_deg, 1)
            if not orientation_achieved:
                msg = (
                    f"末端已移动至 ({after.ee_pose.x:.3f}, {after.ee_pose.y:.3f}, {after.ee_pose.z:.3f})m，"
                    f"但请求姿态 (roll={roll_val:.2f}, pitch={pitch_val:.2f}, yaw={yaw_val:.2f})rad 在该位置超出机械臂关节可达区，"
                    f"已降级为位置优先到达（实测 pitch={after.ee_pose.pitch:.2f}rad，姿态偏差 {orient_err_deg:.1f}°）；"
                    "如需保持俯视或目标姿态，请减小前伸距离/高度或使用 look_desk 预设。"
                )
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=msg,
            output=output,
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=res.first_motion_at,
        )

    async def _exec_goto_landmark(self, ctx: SkillContext, params: ArmControlInput, started: float) -> SkillResult:
        lm_query = (params.landmark or "").strip()
        if not lm_query:
            self._last_status = "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.INVALID_PARAMS,
                message="goto_landmark 必须提供 `landmark` 地标名称或 ID。",
                started_at=started,
                finished_at=time.monotonic(),
            )
        if self._landmark_manager is None:
            self._last_status = "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.PRECONDITION_FAILED,
                message="空间地标管理器尚未初始化，无法执行 goto_landmark。",
                started_at=started,
                finished_at=time.monotonic(),
            )

        lm, scope = await asyncio.to_thread(
            self._landmark_manager.resolve,
            lm_query,
            skill_name=(params.skill_name or "").strip() or None,
        )
        if lm is None:
            self._last_status = "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.INVALID_PARAMS,
                message=f"未找到空间地标 '{lm_query}'（scope={scope}）。请先通过拖拽或示教打点记录该地标。",
                started_at=started,
                finished_at=time.monotonic(),
            )

        # Hard Invariant #8: strict simulation-vs-hardware & DM/RS build isolation
        eff_speed = float(params.speed_scale)
        warnings: list[str] = []
        if not ctx.robot.is_simulation:
            if lm.recorded_mode == "simulation" and not params.allow_cross_mode:
                return self._fail_blocked(
                    f"地标「{lm.name}」是在仿真模式下记录的，默认禁止直接在真实机械臂执行。"
                    "请在真机上重新拖拽打点（或确认安全后显式设置 allow_cross_mode=true 低速试跑）。",
                    started,
                )
            if lm.recorded_mode == "simulation" and params.allow_cross_mode:
                eff_speed = min(eff_speed, 0.35)
                warnings.append("仿真地标在真机低速试跑，已自动限幅 speed_scale <= 0.35。")
            runtime_build = resolve_robot_arm_build(ctx.robot, ctx.world)
            if lm.arm_build in ("dm", "rs") and lm.arm_build != runtime_build:
                self._last_status = "error"
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.PRECONDITION_FAILED,
                    message=(
                        f"地标构型不匹配：「{lm.name}」录制于 B601-{lm.arm_build.upper()}，"
                        f"当前运行于 B601-{runtime_build.upper()}，禁止跨构型执行。"
                    ),
                    started_at=started,
                    finished_at=time.monotonic(),
                )

        if not lm.joints_rad:
            self._last_status = "error"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.INVALID_PARAMS,
                message=f"地标「{lm.name}」缺少有效关节角数据。",
                started_at=started,
                finished_at=time.monotonic(),
            )

        first_motion_at: float | None = None

        async def _move_q(q_tgt: list[float], spd: float, sub_phase: str) -> SkillResult | None:
            nonlocal first_motion_at
            cmd = MotionCommand(
                command_type=MotionCommandType.MOVE_JOINTS,
                target_joints_rad=q_tgt,
                speed_scale=spd,
                metadata={"landmark_id": lm.landmark_id, "landmark_phase": sub_phase},
            )
            verdict, res = await asyncio.to_thread(
                ctx.safety.execute_guarded_motion,
                cmd,
                lambda s: ctx.robot.move_joints(q_tgt, speed_scale=s, cancel_event=ctx.cancel_event),
            )
            if not verdict.allowed:
                return self._fail_blocked(verdict.reason, started)
            if res is None or not res.ok:
                return self._fail_motion(ctx, res, f"Landmark '{lm.name}' {sub_phase} motion failed.", started)
            if first_motion_at is None and res.first_motion_at is not None:
                first_motion_at = res.first_motion_at
            return None

        async def _move_offset_pose(offset_xyz: list[float], spd: float, sub_phase: str) -> SkillResult | None:
            nonlocal first_motion_at
            pose = Pose3D(
                x=float(lm.ee_pose_base_link.get("x", 0.0)) + float(offset_xyz[0]),
                y=float(lm.ee_pose_base_link.get("y", 0.0)) + float(offset_xyz[1]),
                z=float(lm.ee_pose_base_link.get("z", 0.0)) + float(offset_xyz[2]),
                roll=float(lm.ee_pose_base_link.get("roll", 0.0)),
                pitch=float(lm.ee_pose_base_link.get("pitch", 0.0)),
                yaw=float(lm.ee_pose_base_link.get("yaw", 0.0)),
                frame_id="base_link",
                unit="m",
                source="landmark_approach",
            )
            cmd = MotionCommand(
                command_type=MotionCommandType.MOVE_POSE,
                target_pose=pose,
                speed_scale=spd,
                requires_calibration_check=False,
                metadata={"landmark_id": lm.landmark_id, "landmark_phase": sub_phase},
            )
            verdict, res = await asyncio.to_thread(
                ctx.safety.execute_guarded_motion,
                cmd,
                lambda s: ctx.robot.move_pose(pose, speed_scale=s, cancel_event=ctx.cancel_event),
            )
            if not verdict.allowed:
                return self._fail_blocked(verdict.reason, started)
            if res is None or not res.ok:
                return self._fail_motion(ctx, res, f"Landmark '{lm.name}' {sub_phase} pose motion failed.", started)
            if first_motion_at is None and res.first_motion_at is not None:
                first_motion_at = res.first_motion_at
            return None

        phase = params.landmark_phase
        has_two_pt = bool(lm.approach_joints_rad and len(lm.approach_joints_rad) >= len(lm.joints_rad))
        app_off = list(lm.approach_offset_m or [0.0, 0.0, 0.0])
        ret_off = list(lm.retract_offset_m) if lm.retract_offset_m is not None else app_off
        has_app_off = len(app_off) == 3 and any(abs(float(v)) > 1e-4 for v in app_off)
        has_ret_off = len(ret_off) == 3 and any(abs(float(v)) > 1e-4 for v in ret_off)

        if phase in ("approach", "approach_then_target"):
            if has_two_pt and lm.approach_joints_rad is not None:
                err_r = await _move_q(lm.approach_joints_rad[: len(lm.joints_rad)], eff_speed, "approach")
                if err_r is not None:
                    return err_r
            elif has_app_off:
                err_r = await _move_offset_pose(app_off, eff_speed, "approach")
                if err_r is not None:
                    return err_r
            elif phase == "approach":
                warnings.append(f"地标「{lm.name}」未配置预备点偏移，直接移动至目标位。")
                err_r = await _move_q(lm.joints_rad, eff_speed, "target")
                if err_r is not None:
                    return err_r

        if phase in ("target", "approach_then_target"):
            # Slower gentle final entry when entering from an approach pose
            entry_spd = min(eff_speed, 0.45) if phase == "approach_then_target" and (has_two_pt or has_app_off) else eff_speed
            err_r = await _move_q(lm.joints_rad, entry_spd, "target")
            if err_r is not None:
                return err_r

        if phase == "retract":
            if has_two_pt and lm.approach_joints_rad is not None:
                err_r = await _move_q(lm.approach_joints_rad[: len(lm.joints_rad)], min(eff_speed, 0.45), "retract")
                if err_r is not None:
                    return err_r
            elif has_ret_off:
                err_r = await _move_offset_pose(ret_off, min(eff_speed, 0.45), "retract")
                if err_r is not None:
                    return err_r
            else:
                warnings.append(f"地标「{lm.name}」未配置撤离偏移，保持当前位置。")

        if params.apply_gripper and phase in ("target", "approach_then_target"):
            g_ratio = max(0.0, min(1.0, float(lm.gripper_open_ratio)))
            g_cmd = MotionCommand(
                command_type=MotionCommandType.SET_GRIPPER,
                gripper_open_ratio=g_ratio,
                metadata={"landmark_id": lm.landmark_id},
            )
            g_verdict, g_res = await asyncio.to_thread(
                ctx.safety.execute_guarded_motion,
                g_cmd,
                lambda _s: ctx.robot.set_gripper(g_ratio),
            )
            if not g_verdict.allowed:
                return self._fail_blocked(g_verdict.reason, started)
            if g_res is None or not g_res.ok:
                return self._fail_motion(ctx, g_res, f"Landmark '{lm.name}' gripper sync failed.", started)

        after = await asyncio.to_thread(ctx.robot.read_arm_state)
        self._last_status = "idle"
        self._last_error = ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"已按「{phase}」安全到达空间地标「{lm.name}」(`{lm.landmark_id}`)。",
            output={
                "action": "goto_landmark",
                "landmark_id": lm.landmark_id,
                "landmark_name": lm.name,
                "landmark_phase": phase,
                "target_joints_rad": [round(float(v), 4) for v in lm.joints_rad],
                "measured_joints_rad": [round(float(v), 4) for v in after.joint_positions_rad],
                "reached_pose": after.ee_pose.model_dump(),
                "warnings": warnings,
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=first_motion_at,
        )

    def _fail_blocked(self, reason: str, started: float) -> SkillResult:
        self._last_status = "blocked"
        self._last_error = reason
        return SkillResult(
            ok=False,
            error_code=SkillErrorCode.SAFETY_BLOCKED,
            message=reason,
            started_at=started,
            finished_at=time.monotonic(),
        )

    def _fail_motion(self, ctx: SkillContext, res: Any, default_msg: str, started: float) -> SkillResult:
        cancelled = bool(res and res.details.get("cancelled")) or ctx.cancel_event.is_set()
        self._last_status = "cancelled" if cancelled else "error"
        self._last_error = res.message if res else default_msg
        return SkillResult(
            ok=False,
            error_code=SkillErrorCode.CANCELLED if cancelled else SkillErrorCode.HARDWARE_ERROR,
            message=res.message if res else default_msg,
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=res.first_motion_at if res else None,
        )

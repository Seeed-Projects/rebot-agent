"""Stage 1 P0 Voice-Control Skills for Seeed reBot Arm B601-DM (and Mock simulation).

All motion primitives pass synchronously through `SafetySupervisor.execute_guarded_motion()`
(Hard Invariant #2) and declare explicit `required_hardware` capabilities:
- `arm.move_relative`           -> MCP `move_relative`   (incremental dx/dy/dz in meters)
- `arm.control_gripper`         -> MCP `control_gripper` (open / close / half / set ratio)
- `arm.move_joints`             -> MCP `move_joints`     (safe joint-space absolute or single-joint delta)
- `arm.park`                    -> MCP `park_arm`        (smooth fold to safe resting park pose)
- `interaction.turn_to_speaker` -> MCP `turn_to_speaker` (base J1 turn toward ReSpeaker DoA)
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

# ---------------------------------------------------------------------------
# 1. arm.move_relative (Incremental Cartesian Voice Jogging)
# ---------------------------------------------------------------------------


class MoveRelativeInput(BaseModel):
    dx_m: float = Field(default=0.0, ge=-0.25, le=0.25, description="沿 X 轴前后增量（米，正值为向前伸，单步限幅 ±0.25m）。")
    dy_m: float = Field(default=0.0, ge=-0.25, le=0.25, description="沿 Y 轴左右增量（米，正值为向左，单步限幅 ±0.25m）。")
    dz_m: float = Field(default=0.0, ge=-0.25, le=0.25, description="沿 Z 轴上下增量（米，正值为向上抬高，单步限幅 ±0.25m）。")
    speed_scale: float = Field(default=0.5, ge=0.1, le=1.0, description="运动速度比例（0.1–1.0，默认 0.5 温和速度）。")


class MoveRelativeOutput(BaseModel):
    previous_pose: dict[str, Any]
    target_pose: dict[str, Any]
    reached_pose: dict[str, Any]


class MoveRelativeSkill(BaseSkill[MoveRelativeInput, MoveRelativeOutput]):
    input_model = MoveRelativeInput
    output_model = MoveRelativeOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="arm.move_relative",
            name="相对增量微调",
            description="基于当前末端位置沿前后(X)/左右(Y)/上下(Z)增量安全移动机械臂（适合语音“往前5厘米/抬高一点”）。",
            version="0.1.0",
            implementation_mode="hybrid",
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

    async def execute(self, ctx: SkillContext, params: MoveRelativeInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

        if abs(params.dx_m) < 1e-4 and abs(params.dy_m) < 1e-4 and abs(params.dz_m) < 1e-4:
            self._last_status = "idle"
            cur = ctx.robot.read_arm_state().ee_pose
            return SkillResult(
                ok=True,
                error_code=SkillErrorCode.OK,
                message="相对位移为零，机械臂保持当前位置。",
                output={
                    "previous_pose": cur.model_dump(),
                    "target_pose": cur.model_dump(),
                    "reached_pose": cur.model_dump(),
                },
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
            frame_id=cur.frame_id,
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
        verdict, motion_res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.move_pose(target, speed_scale=spd, cancel_event=ctx.cancel_event),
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
                message=motion_res.message if motion_res else "Relative motion failed.",
                started_at=started,
                finished_at=time.monotonic(),
                first_motion_at=motion_res.first_motion_at if motion_res else None,
            )

        after = await asyncio.to_thread(ctx.robot.read_arm_state)
        self._last_status = "idle"
        self._last_error = ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=(
                f"已相对移动 (dx={params.dx_m:+.3f}m, dy={params.dy_m:+.3f}m, dz={params.dz_m:+.3f}m)，"
                f"当前位置 ({after.ee_pose.x:.3f}, {after.ee_pose.y:.3f}, {after.ee_pose.z:.3f})m。"
            ),
            output={
                "previous_pose": cur.model_dump(),
                "target_pose": target.model_dump(),
                "reached_pose": after.ee_pose.model_dump(),
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=motion_res.first_motion_at,
        )


# ---------------------------------------------------------------------------
# 2. arm.control_gripper (Standalone Gripper Open / Close / Ratio)
# ---------------------------------------------------------------------------


class ControlGripperInput(BaseModel):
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


class ControlGripperOutput(BaseModel):
    action: str
    target_open_ratio: float
    measured_open_ratio: float
    is_holding_detected: bool


class ControlGripperSkill(BaseSkill[ControlGripperInput, ControlGripperOutput]):
    input_model = ControlGripperInput
    output_model = ControlGripperOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="arm.control_gripper",
            name="夹爪开合控制",
            description="独立控制机械臂末端并行夹爪张开、闭合或调整至指定开合比例，并返回实测反馈。",
            version="0.1.0",
            implementation_mode="hybrid",
            category="manipulation",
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

    async def execute(self, ctx: SkillContext, params: ControlGripperInput) -> SkillResult:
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
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.HARDWARE_ERROR,
                message=motion_res.message if motion_res else "Gripper command failed.",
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


# ---------------------------------------------------------------------------
# 3. arm.move_joints (Safe Joint-Space Control & Single-Joint Voice Turn)
# ---------------------------------------------------------------------------


class MoveJointsInput(BaseModel):
    joints_rad: list[float] | None = Field(
        default=None,
        description="可选：6 个关节的目标绝对弧度值 [J1..J6]；与 joint_index 二选一。",
    )
    joint_index: int | None = Field(
        default=None,
        ge=1,
        le=6,
        description="可选：单独调整第几个关节（1=底座旋转, 2=肩, 3=肘, 4=腕俯仰, 5=腕偏航, 6=末端滚转）。",
    )
    delta_deg: float = Field(
        default=0.0,
        ge=-60.0,
        le=60.0,
        description="配合 joint_index 使用的相对转动角度（度，单步限幅 ±60°）。",
    )
    target_deg: float | None = Field(
        default=None,
        ge=-180.0,
        le=180.0,
        description="配合 joint_index 使用的目标绝对角度（度）。",
    )
    speed_scale: float = Field(default=0.5, ge=0.1, le=1.0, description="速度比例（默认 0.5，遵循 <=0.50 rad/s 保守限速）。")


class MoveJointsOutput(BaseModel):
    target_joints_rad: list[float]
    measured_joints_rad: list[float]


class MoveJointsSkill(BaseSkill[MoveJointsInput, MoveJointsOutput]):
    input_model = MoveJointsInput
    output_model = MoveJointsOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="arm.move_joints",
            name="关节角度控制",
            description="在安全关节限位与保守限速下控制全部 6 轴或单独微调指定关节（如“底座向左转 30 度”）。",
            version="0.1.0",
            implementation_mode="hybrid",
            category="manipulation",
            preconditions=["safety_ready"],
            expected_postconditions=[],
            required_resources=[HardwareResource.ARM_MOTION],
            required_hardware=["arm"],
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=15.0,
            cancellable=True,
            concurrent_allowed=False,
        )

    async def execute(self, ctx: SkillContext, params: MoveJointsInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

        cur_state = await asyncio.to_thread(ctx.robot.read_arm_state)
        q_cur = list(cur_state.joint_positions_rad)

        if params.joints_rad is not None:
            if len(params.joints_rad) != len(q_cur):
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.INVALID_INPUT,
                    message=f"需要 {len(q_cur)} 个关节角，实际收到 {len(params.joints_rad)} 个。",
                    started_at=started,
                    finished_at=time.monotonic(),
                )
            q_target = [float(v) for v in params.joints_rad]
        elif params.joint_index is not None:
            q_target = list(q_cur)
            idx = params.joint_index - 1
            # Clamp unchanged sibling joints into hardware limits so tiny resting zero sag (e.g. J2/J3=+0.008rad)
            # never falsely rejects a single-joint turn on J1; the requested joint stays un-clamped for MotionGuard.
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
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.INVALID_INPUT,
                message="请提供 joints_rad 或 joint_index（配合 delta_deg / target_deg）。",
                started_at=started,
                finished_at=time.monotonic(),
            )

        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_JOINTS,
            target_joints_rad=q_target,
            speed_scale=params.speed_scale,
        )
        verdict, motion_res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.move_joints(q_target, speed_scale=spd, cancel_event=ctx.cancel_event),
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
                message=motion_res.message if motion_res else "Joint motion failed.",
                started_at=started,
                finished_at=time.monotonic(),
                first_motion_at=motion_res.first_motion_at if motion_res else None,
            )

        after = await asyncio.to_thread(ctx.robot.read_arm_state)
        self._last_status = "idle"
        self._last_error = ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=(
                f"已完成关节 J{params.joint_index} 调节。"
                if params.joint_index is not None
                else "已完成 6 轴关节安全移动。"
            ),
            output={
                "target_joints_rad": [round(v, 4) for v in q_target],
                "measured_joints_rad": [round(v, 4) for v in after.joint_positions_rad],
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=motion_res.first_motion_at,
        )


# ---------------------------------------------------------------------------
# 4. arm.park (Drop-Proof Resting / Pre-Shutdown Fold Pose)
# ---------------------------------------------------------------------------


class ParkArmInput(BaseModel):
    speed_scale: float = Field(default=0.5, ge=0.1, le=0.8, description="回停靠位速度比例（上限 0.8）。")


class ParkArmOutput(BaseModel):
    parked: bool
    joints_rad: list[float]


class ParkArmSkill(BaseSkill[ParkArmInput, ParkArmOutput]):
    input_model = ParkArmInput
    output_model = ParkArmOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="arm.park",
            name="安全停靠收臂",
            description="平滑低速收拢机械臂回到安全停靠折叠位（Park Pose，防止关机/下电时砸桌）。",
            version="0.1.0",
            implementation_mode="hybrid",
            category="manipulation",
            preconditions=["safety_ready"],
            expected_postconditions=["arm_homed"],
            required_resources=[HardwareResource.ARM_MOTION],
            required_hardware=["arm"],
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=18.0,
            cancellable=True,
            concurrent_allowed=False,
        )

    async def execute(self, ctx: SkillContext, params: ParkArmInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

        cmd = MotionCommand(
            command_type=MotionCommandType.PARK,
            speed_scale=params.speed_scale,
        )
        verdict, motion_res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.park(speed_scale=spd, cancel_event=ctx.cancel_event),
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
                message=motion_res.message if motion_res else "Park motion failed.",
                started_at=started,
                finished_at=time.monotonic(),
                first_motion_at=motion_res.first_motion_at if motion_res else None,
            )

        after = await asyncio.to_thread(ctx.robot.read_arm_state)
        self._last_status = "idle"
        self._last_error = ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message="机械臂已平滑收拢至安全停靠位。",
            output={
                "parked": True,
                "joints_rad": [round(v, 4) for v in after.joint_positions_rad],
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=motion_res.first_motion_at,
        )


# ---------------------------------------------------------------------------
# 5. interaction.turn_to_speaker (ReSpeaker DoA Base Yaw Alignment)
# ---------------------------------------------------------------------------


class TurnToSpeakerInput(BaseModel):
    azimuth_deg: float | None = Field(
        default=None,
        ge=-360.0,
        le=360.0,
        description="可选：显式指定朝向方位角（度）；留空则自动读取最新 ReSpeaker 声源定位 DoA。",
    )
    speed_scale: float = Field(default=0.5, ge=0.1, le=0.8, description="转向速度比例（上限 0.8）。")


class TurnToSpeakerOutput(BaseModel):
    doa_deg: float
    target_j1_rad: float
    target_j1_deg: float


class TurnToSpeakerSkill(BaseSkill[TurnToSpeakerInput, TurnToSpeakerOutput]):
    input_model = TurnToSpeakerInput
    output_model = TurnToSpeakerOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="interaction.turn_to_speaker",
            name="声源转向面向用户",
            description="结合 ReSpeaker 麦阵声源方位角 (DoA)，安全旋转机械臂底座 J1 朝向正在说话的人。",
            version="0.1.0",
            implementation_mode="hybrid",
            category="interaction",
            preconditions=["safety_ready"],
            expected_postconditions=[],
            required_resources=[HardwareResource.ARM_MOTION],
            required_hardware=["arm", "mic_array_doa"],
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=12.0,
            cancellable=True,
            concurrent_allowed=False,
        )

    async def execute(self, ctx: SkillContext, params: TurnToSpeakerInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

        doa_deg = params.azimuth_deg
        if doa_deg is None:
            latest = ctx.world.snapshot().latest_doa
            if latest is None:
                self._last_status = "idle"
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.PRECONDITION_FAILED,
                    message="尚未收到 ReSpeaker 声源定位角度（DoA），请通过麦阵说话或显式指定方位角。",
                    started_at=started,
                    finished_at=time.monotonic(),
                )
            doa_deg = float(latest.adjusted_doa_deg)

        # Normalize [0, 360) -> signed [-180, +180] and clamp conservatively inside front desktop hemisphere (±90°)
        signed_deg = ((float(doa_deg) + 180.0) % 360.0) - 180.0
        target_j1 = math.radians(signed_deg)
        # Conservative desktop base yaw clamp within [-1.57, +1.57] rad (±90°) to avoid swinging behind desk/monitor
        target_j1 = max(-1.57, min(1.57, target_j1))

        cur_state = await asyncio.to_thread(ctx.robot.read_arm_state)
        q_target = list(cur_state.joint_positions_rad)
        # If arm is completely folded at zero, lift slightly to a natural greeting posture while turning
        if abs(q_target[1]) < 0.08 and abs(q_target[2]) < 0.08:
            q_target = [target_j1, -0.45, -0.55, 0.20, 0.0, 0.0]
        else:
            cfg_ref = getattr(ctx.world, "_config", None)
            if cfg_ref is not None:
                lim = cfg_ref.hardware.arm_limits
                for j_i in range(1, min(len(q_target), lim.dof)):
                    q_target[j_i] = max(lim.joint_min_rad[j_i], min(lim.joint_max_rad[j_i], q_target[j_i]))
            q_target[0] = target_j1

        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_JOINTS,
            target_joints_rad=q_target,
            speed_scale=params.speed_scale,
        )
        verdict, motion_res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.move_joints(q_target, speed_scale=spd, cancel_event=ctx.cancel_event),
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
                message=motion_res.message if motion_res else "Turn-to-speaker motion failed.",
                started_at=started,
                finished_at=time.monotonic(),
                first_motion_at=motion_res.first_motion_at if motion_res else None,
            )

        self._last_status = "idle"
        self._last_error = ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"已根据声源方位 ({doa_deg:.0f}°) 转向面对您（底座 J1={math.degrees(target_j1):+.1f}°）。",
            output={
                "doa_deg": round(doa_deg, 1),
                "target_j1_rad": round(target_j1, 4),
                "target_j1_deg": round(math.degrees(target_j1), 1),
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=motion_res.first_motion_at,
        )

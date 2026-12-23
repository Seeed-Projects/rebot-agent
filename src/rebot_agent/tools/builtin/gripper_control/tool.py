"""Parallel gripper control skill (`gripper.control` -> MCP `gripper_control`)."""

from __future__ import annotations

import asyncio
import time
from typing import Literal

from pydantic import BaseModel, Field

from rebot_agent.hardware.base import (
    MotionCommand,
    MotionCommandType,
    resolve_gripper_torque_limit_nm,
)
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
    grip_force: Literal["soft", "normal", "firm"] = Field(
        default="normal",
        description=(
            "夹取力度档位（默认 normal，全程 200Hz 实时力矩限幅）："
            "soft（轻柔 ~0.40 Nm，适合纸杯/易碎物防捏扁）| "
            "normal（标准 ~0.90 Nm，适合常规物体）| "
            "firm（牢固 ~1.80 Nm，适合满水杯/重物防打滑，配合真实电机温度降额保护）。"
        ),
    )
    max_torque_nm: float | None = Field(
        default=None,
        ge=0.15,
        le=2.20,
        description="可选自定义最大夹爪电机力矩上限（Nm，覆盖 grip_force 预设；硬件安全硬上限 2.20 Nm）。",
    )


class GripperControlOutput(BaseModel):
    action: str
    target_open_ratio: float
    measured_open_ratio: float
    is_holding_detected: bool
    grip_force: str = "normal"
    applied_max_torque_nm: float | None = None
    measured_torque_nm: float | None = None
    temperature_c: float | None = None
    thermal_derated: bool = False


class GripperControlSkill(BaseSkill[GripperControlInput, GripperControlOutput]):
    input_model = GripperControlInput
    output_model = GripperControlOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            guidance='- `gripper_control(action="open|close|half|set", grip_force="soft|normal|firm", max_torque_nm=..., ...)`：并行夹爪开合与实时力控抓取（`soft` ~0.40 Nm 轻柔防捏扁 / `normal` ~0.90 Nm 标准 / `firm` ~1.80 Nm 牢固抓重物，含真实温度降额保护）',
            skill_id="gripper.control",
            tool_name="gripper_control",
            name="夹爪开合与力控抓取",
            description=(
                "独立控制机械臂末端并行夹爪张开、闭合、半开或按比例调节，"
                "支持 soft/normal/firm 力度档位与自定义最大力矩实时限幅，并返回实测开合度、力矩与温度反馈。"
            ),
            version="1.1.0",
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

        transport = ctx.robot.transport_config()
        # Resolve target torque limit without pre-clamping so MotionGuard enforces the hard safety ceiling fail-closed
        req_torque_nm, max_safe_nm = resolve_gripper_torque_limit_nm(
            transport,
            grip_force=params.grip_force,
            max_torque_nm=params.max_torque_nm,
            clamp_to_safe=False,
        )
        # Opening jaws never crushes an object: ensure brisk travel torque across long (-4.5 rad) strokes
        if params.action == "open" and params.max_torque_nm is None:
            req_torque_nm = round(min(max_safe_nm, max(req_torque_nm, 1.40)), 3)

        cmd = MotionCommand(
            command_type=MotionCommandType.SET_GRIPPER,
            gripper_open_ratio=ratio,
            gripper_max_torque_nm=req_torque_nm,
            speed_scale=0.6,
            metadata={
                "allow_in_teach_mode": True,
                "source": "gripper_control",
                "grip_force": params.grip_force,
            },
        )
        verdict, motion_res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda _spd: ctx.robot.set_gripper(ratio, max_torque_nm=req_torque_nm),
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
        force_zh = {"soft": "轻柔", "normal": "标准", "firm": "牢固"}[params.grip_force]
        eff_max_torque = fb.max_torque_nm if fb.max_torque_nm is not None else req_torque_nm
        extra_parts: list[str] = []
        if params.action in ("close", "set") and ratio < 0.5:
            extra_parts.append(f"力度：{force_zh}/上限 {eff_max_torque:.2f} Nm")
        if fb.torque_nm is not None and abs(fb.torque_nm) > 0.05:
            extra_parts.append(f"实测力矩 {abs(fb.torque_nm):.2f} Nm")
        if fb.thermal_derated:
            temp_note = f" {fb.temperature_c:.0f}°C" if fb.temperature_c is not None else ""
            extra_parts.append(f"已触发过温降额保护{temp_note}")
        extra_str = ("，" + "，".join(extra_parts)) if extra_parts else ""

        self._last_status = "idle"
        self._last_error = ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"夹爪已{action_zh}（当前开合度 {fb.open_ratio:.0%}{extra_str}）。",
            output={
                "action": params.action,
                "target_open_ratio": ratio,
                "measured_open_ratio": fb.open_ratio,
                "is_holding_detected": fb.is_holding_detected,
                "grip_force": params.grip_force,
                "applied_max_torque_nm": round(eff_max_torque, 3),
                "measured_torque_nm": fb.torque_nm,
                "temperature_c": fb.temperature_c,
                "thermal_derated": fb.thermal_derated,
            },
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=motion_res.first_motion_at,
        )

"""Unified read-only robot/world/safety/hardware state query tool (`robot_state`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.robot_runtime.lease import CallerContext
from rebot_agent.robot_runtime.services.state import robot_state
from rebot_agent.robot_runtime.tools.models import ToolCallResult, ToolExecutionMode, ToolSpec
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import SafetyLevel, SideEffectLevel

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


class RobotStateInput(BaseModel):
    scope: Literal["robot", "world", "safety", "hardware", "capabilities", "all"] = Field(
        default="robot",
        description=(
            "查询范围："
            "robot（关节/末端位姿、夹爪、标定、资源锁与租约）| "
            "world（桌面布局、已感知物体、障碍物、人体距离、DoA）| "
            "safety（独立 60Hz SafetySupervisor 状态与事件，只读）| "
            "hardware（实际装配外设清单、在线状态与受限工具）| "
            "capabilities（型号、限位、控制模式与可用工具契约）| "
            "all（一次返回完整综合快照）。"
        ),
    )


def register(rt: RobotRuntime, registry: ToolRegistry) -> None:
    async def _robot_state(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        return await robot_state(rt, args)

    registry.register_native(
        ToolSpec(
            foreground_allowed=True,
            guidance='- `robot_state(scope="robot|world|safety|hardware|capabilities|all")`：统一只读状态与外设查询',
            workflow_allowed=True,
            name="robot_state",
            canonical_id="runtime.robot_state",
            title="查询机器人与环境状态",
            description=(
                "统一只读状态查询：按 scope 读取机械臂/夹爪姿态 (robot)、桌面物体与环境 (world)、"
                "60Hz 安全监督态 (safety)、装配外设档案 (hardware)、能力契约 (capabilities) 或完整快照 (all)。"
            ),
            category="state",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
        ),
        _robot_state,
        input_model=RobotStateInput,
    )

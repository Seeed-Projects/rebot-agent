"""Unified task lifecycle & stopping control tool (`task_control`).

Security invariant:
- Safety reset / E-stop latch clearing (`reset_safety`, `clear_estop_latch`) are NEVER exposed here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.robot_runtime.lease import CallerContext
from rebot_agent.robot_runtime.services.task import task_control
from rebot_agent.robot_runtime.tools.models import ToolCallResult, ToolExecutionMode, ToolSpec
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import SafetyLevel, SideEffectLevel

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


class TaskControlInput(BaseModel):
    action: Literal["status", "list", "pause", "resume", "cancel", "confirm", "soft_stop"] = Field(
        default="list",
        description=(
            "任务控制操作："
            "status（查询指定 task_id 详细状态与步骤结果）| "
            "list（列出活跃/历史任务）| "
            "pause（暂停运行中任务）| resume（恢复已暂停任务）| "
            "cancel（取消任务并停稳确认）| "
            "confirm（批准/拒绝 AWAITING_CONFIRM 高风险任务）| "
            "soft_stop（立即软停所有活跃任务并停稳确认）。"
        ),
    )
    task_id: str | None = Field(
        default=None,
        description="目标任务 ID（status / pause / resume / cancel / confirm 必填）。",
    )
    approved: bool | None = Field(
        default=None,
        description="[confirm] true 确认执行高风险任务，false 取消。",
    )
    reason: str = Field(default="", description="[cancel / soft_stop] 取消或软停原因。")
    active_only: bool = Field(default=False, description="[list] 仅列出运行中/活跃任务。")
    limit: int = Field(default=15, ge=1, le=100, description="[list] 最大返回条数。")


def register(rt: RobotRuntime, registry: ToolRegistry) -> None:
    async def _task_control(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        return await task_control(rt, args)

    registry.register_native(
        ToolSpec(
            foreground_allowed=True,
            guidance='- `task_control(action="status|list|pause|resume|cancel|confirm|soft_stop", ...)`：任务查询、授权确认与软停',
            read_only_actions=('status', 'list'),
            name="task_control",
            canonical_id="runtime.task_control",
            title="任务查询、控制与软停",
            description=(
                "统一管理机械臂任务生命周期：查询状态 (status)、列出任务 (list)、暂停 (pause)、"
                "恢复 (resume)、带停稳确认取消 (cancel)、高风险任务授权确认 (confirm) 及全局软停 (soft_stop)。"
            ),
            category="task",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
        ),
        _task_control,
        input_model=TaskControlInput,
    )

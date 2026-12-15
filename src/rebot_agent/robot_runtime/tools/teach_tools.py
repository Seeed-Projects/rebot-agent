"""Unified kinesthetic teaching MCP tool (`teach_skill`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.robot_runtime.lease import CallerContext
from rebot_agent.robot_runtime.tools.models import ToolCallResult, ToolExecutionMode, ToolSpec
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import HardwareResource, SafetyLevel, SideEffectLevel

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


class TeachSkillInput(BaseModel):
    action: Literal[
        "start",
        "status",
        "gripper",
        "mark_step",
        "add_wait",
        "pause",
        "resume",
        "finish",
        "cancel",
    ] = Field(
        default="status",
        description=(
            "拖动示教控制操作："
            "start（开启重力补偿拖动示教）| status（查询示教状态）| "
            "gripper（示教中控制夹爪开合防掉落）| mark_step（记录当前步骤语义标注）| "
            "add_wait（插入参数化等待段）| pause（暂停并锁稳当前位置）| "
            "resume（恢复拖动示教）| finish（结束示教并编译保存为本地 learned skill 热加载）| "
            "cancel（放弃示教并锁稳机械臂）。"
        ),
    )
    goal: str | None = Field(default=None, description="[start] 要学习的任务中文/英文目标描述，如「泡咖啡」。")
    skill_name: str | None = Field(default=None, description="[start/finish] 可选指定英文技能 slug，如 'make-coffee'。")
    description: str | None = Field(default=None, description="[finish] 可选技能描述。")
    trigger_phrases: list[str] | None = Field(default=None, description="[finish] 可选自然语言触发短语列表。")
    gripper_action: Literal["open", "close", "half", "set", "release"] = Field(
        default="close",
        description="[gripper] 夹爪动作：open（松开张开）| close（夹紧闭合）| half（半开）| set（按 open_ratio）| release（释放为手掰柔顺态）。",
    )
    open_ratio: float | None = Field(default=None, ge=0.0, le=1.0, description="[gripper] 仅 action='set' 时的开合比例。")
    step_label: str | None = Field(default=None, description="[mark_step/add_wait/gripper] 步骤语义标注，如「拿杯子」「按按钮」。")
    wait_sec: float | None = Field(default=None, ge=0.3, le=300.0, description="[add_wait] 等待时长（秒）。")
    overwrite: bool = Field(default=True, description="[finish] 若同名习得技能已存在是否覆盖更新。")


def register_teach_tools(rt: RobotRuntime, registry: ToolRegistry) -> None:
    async def _teach_skill(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        action = str(args.get("action") or "status")

        if action == "status":
            snap = rt.teaching.status_snapshot()
            msg = (
                f"正在示教「{snap['goal']}」（状态={snap['state']}，已采 {snap['sample_count']} 帧，耗时 {snap['elapsed_sec']}s）。"
                if snap.get("active")
                else "当前未处于示教模式。"
            )
            return ToolCallResult(ok=True, status="success", message=msg, data=snap)

        if action == "start":
            res = await rt.teaching.start_session(
                goal=str(args.get("goal") or "").strip() or "自定义示教动作",
                skill_name=args.get("skill_name"),
            )
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "TEACH_START_FAILED",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "gripper":
            g_act = str(args.get("gripper_action") or "close")
            if g_act not in ("open", "close", "half", "set", "release"):
                g_act = "close"
            res = await rt.teaching.control_gripper(
                g_act,  # type: ignore[arg-type]
                open_ratio=args.get("open_ratio"),
                label=str(args.get("step_label") or ""),
            )
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "TEACH_GRIPPER_FAILED",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "mark_step":
            res = await rt.teaching.mark_step(str(args.get("step_label") or ""))
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "rejected",
                error_code="" if res.get("ok") else "INVALID_PARAMS",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "add_wait":
            dur = float(args.get("wait_sec") or 3.0)
            res = await rt.teaching.add_wait(dur, label=str(args.get("step_label") or ""))
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "TEACH_WAIT_FAILED",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "pause":
            res = await rt.teaching.pause_session()
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "resume":
            res = await rt.teaching.resume_session()
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "finish":
            res = await rt.teaching.finish_session(
                skill_name=args.get("skill_name"),
                description=args.get("description"),
                trigger_phrases=args.get("trigger_phrases"),
                overwrite=bool(args.get("overwrite", True)),
            )
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "TEACH_COMPILE_FAILED",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "cancel":
            res = await rt.teaching.cancel_session(reason="tool_cancelled")
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                message=str(res.get("message") or ""),
                data=res,
            )

        return ToolCallResult(
            ok=False,
            status="rejected",
            error_code="INVALID_ACTION",
            message=f"Unsupported teach_skill action: {action}",
        )

    registry.register_native(
        ToolSpec(
            name="teach_skill",
            canonical_id="runtime.teach_skill",
            title="拖动示教与本地技能学习",
            description=(
                "控制机械臂重力补偿拖动示教全流程：开启示教 (start)、查询状态 (status)、"
                "示教期控夹爪防掉落 (gripper)、步骤语义打标 (mark_step)、插入等待 (add_wait)、"
                "暂停/恢复 (pause/resume)、结束并编译为本地 learned skill 热加载 (finish) 或取消 (cancel)。"
            ),
            category="teaching",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            required_resources=[HardwareResource.ARM_MOTION],
            required_hardware=["arm"],
            tags=["teaching", "kinesthetic", "skill_learning", "gravity_compensation"],
        ),
        _teach_skill,
        input_model=TeachSkillInput,
    )

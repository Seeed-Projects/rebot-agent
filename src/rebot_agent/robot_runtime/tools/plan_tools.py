"""Unified Plan-and-Execute DAG submission & revision tool (`plan_execute`)."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.executor.engine import TaskState
from rebot_agent.planner.plan_schema import FailureAction, PlanStep, TaskPlan
from rebot_agent.robot_runtime.lease import CallerContext
from rebot_agent.robot_runtime.tools.models import ToolCallResult, ToolExecutionMode, ToolSpec
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import SafetyLevel, SideEffectLevel

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


class PlanStepInput(BaseModel):
    step_id: str = Field(description="步骤唯一 ID，如 s1_home。")
    title: str = Field(default="", description="步骤简短中文标题。")
    skill_id: str = Field(
        description="可执行工具名或 canonical skill_id（如 arm_control / gripper_control / play_emotion / interaction_control / vision_inspect）。",
    )
    params: dict[str, Any] = Field(default_factory=dict, description="工具参数，支持 $ref 与 $steps.<id>.output.<k>。")
    depends_on: list[str] = Field(default_factory=list, description="前置依赖 step_id 列表。")
    save_as: str | None = Field(default=None, description="写入 Blackboard 的别名，供后续 $ref 引用。")
    condition: str | None = Field(default=None, description="可选安全条件表达式。")
    expected_postconditions: list[str] = Field(default_factory=list, description="期望后置传感核验条件。")
    on_failure: str = Field(
        default="reperceive_and_replan",
        description="失败策略：abort | retry_safe_only | reperceive_and_replan | ask_user | skip。",
    )
    allow_parallel: bool = Field(default=False, description="是否允许与同级就绪步骤并行执行。")


class PlanExecuteInput(BaseModel):
    action: Literal["submit", "replace_remaining"] = Field(
        default="submit",
        description="计划编排操作：submit（提交多步 DAG 计划）| replace_remaining（按乐观锁版本替换未完成步骤）。",
    )
    # submit fields
    goal: str = Field(default="", description="[submit] 本次多步骤任务的明确目标描述。")
    steps: list[PlanStepInput] = Field(default_factory=list, description="DAG 步骤列表（submit / replace_remaining 必填）。")
    priority: int = Field(default=55, ge=1, le=100, description="[submit] 任务优先级。")
    max_replan_attempts: int = Field(default=2, ge=0, le=5, description="[submit] 最大动态重规划次数。")
    wait: bool = Field(default=False, description="[submit] 是否等待整个 DAG 执行完成；默认 false 立即返回 task_id。")
    # replace_remaining fields
    task_id: str | None = Field(default=None, description="[replace_remaining] 待修订的任务 ID。")
    expected_revision: int | None = Field(
        default=None, ge=1, description="[replace_remaining] 乐观锁版本号，必须匹配当前 revision。"
    )


def _parse_plan_steps(raw_steps: list[dict[str, Any]]) -> list[PlanStep]:
    parsed: list[PlanStep] = []
    for s in raw_steps:
        on_fail_raw = str(s.get("on_failure", "reperceive_and_replan"))
        try:
            on_fail = FailureAction(on_fail_raw)
        except ValueError:
            on_fail = FailureAction.REPERCEIVE_AND_REPLAN
        parsed.append(
            PlanStep(
                step_id=str(s["step_id"]),
                title=str(s.get("title") or s["step_id"]),
                skill_id=str(s["skill_id"]),
                params=dict(s.get("params") or {}),
                depends_on=[str(d) for d in (s.get("depends_on") or [])],
                save_as=s.get("save_as"),
                condition=s.get("condition"),
                expected_postconditions=[str(c) for c in (s.get("expected_postconditions") or [])],
                on_failure=on_fail,
                allow_parallel=bool(s.get("allow_parallel", False)),
            )
        )
    return parsed


async def submit_and_format_plan(
    rt: RobotRuntime,
    plan: TaskPlan,
    *,
    caller: CallerContext,
    wait: bool = False,
    auto_confirm: bool = False,
) -> ToolCallResult:
    t0 = time.monotonic()
    meta = dict(plan.metadata or {})
    meta["waited_inline"] = bool(wait)
    plan.metadata = meta

    rec = await rt.executor.submit_plan(
        plan,
        auto_confirm=auto_confirm,
        submitted_at_monotonic=t0,
        lease_owner=caller.caller_id,
    )
    if rec.state == TaskState.AWAITING_CONFIRM:
        return ToolCallResult(
            ok=True,
            status="awaiting_confirmation",
            error_code="CONFIRMATION_REQUIRED",
            message=rec.confirmation_prompt
            or "计划包含高风险或易碎物品操作，请先向用户确认后再调用 task_control(action='confirm')。",
            task_id=rec.task_id,
            plan_id=rec.plan.plan_id,
            revision=rec.revision,
            confirmation_prompt=rec.confirmation_prompt,
            data={"state": rec.state.value, "steps": [s.step_id for s in rec.plan.steps]},
        )
    if rec.state == TaskState.FAILED:
        return ToolCallResult(
            ok=False,
            status="rejected",
            error_code="PLAN_VALIDATION_FAILED",
            message=rec.failure_reason or "Plan validation failed.",
            task_id=rec.task_id,
            plan_id=rec.plan.plan_id,
            revision=rec.revision,
            data={"validation_errors": rec.validation_errors},
        )
    if not wait:
        return ToolCallResult(
            ok=True,
            status="accepted",
            error_code="OK",
            message=(
                f"Plan '{rec.plan.plan_id}' accepted as task '{rec.task_id}' (revision={rec.revision}, "
                f"{len(rec.plan.steps)} steps). Note: accepted does NOT mean completed."
            ),
            task_id=rec.task_id,
            plan_id=rec.plan.plan_id,
            revision=rec.revision,
            data={
                "state": rec.state.value,
                "steps": [s.step_id for s in rec.plan.steps],
                "validation_warnings": rec.validation_warnings,
            },
        )

    final = await rt.executor.wait_for_task(rec.task_id)
    ok = final.state == TaskState.SUCCEEDED
    return ToolCallResult(
        ok=ok,
        status="success" if ok else final.state.value.lower(),
        error_code="OK" if ok else "TASK_FAILED",
        message=(
            f"Plan task '{final.task_id}' succeeded ({len(final.steps)} steps verified)."
            if ok
            else (final.failure_reason or f"Task ended in state {final.state.value}.")
        ),
        task_id=final.task_id,
        plan_id=final.plan.plan_id,
        revision=final.revision,
        data={
            "state": final.state.value,
            "progress": final.progress,
            "replan_count": final.replan_count,
            "steps": {sid: sr.model_dump() for sid, sr in final.steps.items()},
        },
    )


def register_plan_tools(rt: RobotRuntime, registry: ToolRegistry) -> None:
    async def _plan_execute(args: dict[str, Any], caller: CallerContext) -> ToolCallResult:
        action = str(args.get("action") or "submit")
        raw_steps = args.get("steps") or []
        if not raw_steps:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="INVALID_PARAMS",
                message=f"plan_execute(action='{action}') requires non-empty `steps`.",
            )

        if action == "submit":
            goal = str(args.get("goal") or "").strip() or "Multi-step robot DAG plan"
            plan = TaskPlan(
                goal=goal,
                source="mcp_plan",
                priority=int(args.get("priority", 55)),
                max_replan_attempts=int(args.get("max_replan_attempts", 2)),
                steps=_parse_plan_steps(raw_steps),
                metadata={
                    "invocation_mode": "plan_and_execute",
                    "caller_id": caller.caller_id,
                    "session_id": caller.session_id,
                },
            )
            return await submit_and_format_plan(
                rt,
                plan,
                caller=caller,
                wait=bool(args.get("wait", False)),
            )

        if action == "replace_remaining":
            task_id = str(args.get("task_id") or "").strip()
            expected_rev = args.get("expected_revision")
            if not task_id or expected_rev is None:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="INVALID_PARAMS",
                    message="plan_execute(action='replace_remaining') requires `task_id` and `expected_revision`.",
                )
            try:
                ok, msg, rec = await rt.executor.replace_remaining_plan(
                    task_id,
                    expected_revision=int(expected_rev),
                    new_steps=_parse_plan_steps(raw_steps),
                )
            except KeyError as exc:
                return ToolCallResult(
                    ok=False,
                    status="failed",
                    error_code="TASK_NOT_FOUND",
                    message=str(exc),
                )
            return ToolCallResult(
                ok=ok,
                status="success" if ok else "rejected",
                error_code="OK" if ok else "REVISION_OR_VALIDATION_ERROR",
                message=msg,
                task_id=rec.task_id,
                plan_id=rec.plan.plan_id,
                revision=rec.revision,
                data={"state": rec.state.value, "revision": rec.revision},
            )

        return ToolCallResult(
            ok=False,
            status="rejected",
            error_code="INVALID_ACTION",
            message=f"Unsupported plan_execute action: {action}",
        )

    registry.register_native(
        ToolSpec(
            name="plan_execute",
            canonical_id="runtime.plan_execute",
            title="DAG 多步计划编排与修订 (Plan-and-Execute)",
            description=(
                "提交结构化多步 DAG 计划 (action='submit'，支持 depends_on、条件分支、save_as+$ref 变量与后置传感核验)，"
                "或按乐观锁版本号 expected_revision 替换未完成步骤 (action='replace_remaining'，保留已完成物理动作)。"
            ),
            category="planning",
            execution_mode=ToolExecutionMode.ASYNC_JOB,
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.PHYSICAL_STATE_CHANGE,
        ),
        _plan_execute,
        input_model=PlanExecuteInput,
    )

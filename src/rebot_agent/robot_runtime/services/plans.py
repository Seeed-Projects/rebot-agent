from __future__ import annotations

import time
from typing import TYPE_CHECKING

from rebot_agent.executor.engine import TaskState
from rebot_agent.planner.plan_schema import TaskPlan
from rebot_agent.robot_runtime.lease import CallerContext
from rebot_agent.robot_runtime.tools.models import ToolCallResult

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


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

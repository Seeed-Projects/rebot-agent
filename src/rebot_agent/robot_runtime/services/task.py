from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rebot_agent.robot_runtime.tools.models import ToolCallResult

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


async def task_control(rt: RobotRuntime, args: dict[str, Any]) -> ToolCallResult:
    action = str(args.get("action") or "list")

    if action == "list":
        active_only = bool(args.get("active_only", False))
        limit = int(args.get("limit", 15))
        records = rt.executor.active_tasks() if active_only else rt.executor.list_tasks(limit=limit)
        rows = [
            {
                "task_id": r.task_id,
                "plan_id": r.plan.plan_id,
                "revision": r.revision,
                "goal": r.goal,
                "source": r.source,
                "state": r.state.value,
                "progress": r.progress,
                "failure_reason": r.failure_reason,
                "confirmation_prompt": r.confirmation_prompt,
            }
            for r in records[:limit]
        ]
        return ToolCallResult(
            ok=True,
            status="success",
            message=f"Found {len(rows)} task(s).",
            data={"tasks": rows},
        )

    if action == "soft_stop":
        stopped = await rt.executor.soft_stop_all(
            reason=str(args.get("reason") or "Soft stop requested via task_control")
        )
        return ToolCallResult(
            ok=True,
            status="cancelled",
            message=(
                f"已停止 {len(stopped)} 个运行中任务并完成停稳确认。"
                if stopped
                else "当前没有活跃任务，机械臂处于待机状态。"
            ),
            data={"stopped_task_ids": [t.task_id for t in stopped]},
        )

    task_id = str(args.get("task_id") or "").strip()
    if not task_id:
        return ToolCallResult(
            ok=False,
            status="rejected",
            error_code="INVALID_PARAMS",
            message=f"task_control(action='{action}') requires a non-empty task_id.",
        )

    if action == "status":
        rec = rt.executor.get_task(task_id)
        if rec is None:
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="TASK_NOT_FOUND",
                message=f"Task '{task_id}' not found.",
            )
        return ToolCallResult(
            ok=True,
            status="success",
            message=f"Task '{task_id}' is in state {rec.state.value} (progress={rec.progress:.0%}).",
            task_id=rec.task_id,
            plan_id=rec.plan.plan_id,
            revision=rec.revision,
            data={
                "task_id": rec.task_id,
                "plan_id": rec.plan.plan_id,
                "revision": rec.revision,
                "goal": rec.goal,
                "source": rec.source,
                "state": rec.state.value,
                "progress": rec.progress,
                "replan_count": rec.replan_count,
                "failure_reason": rec.failure_reason,
                "confirmation_prompt": rec.confirmation_prompt,
                "steps": {sid: sr.model_dump() for sid, sr in rec.steps.items()},
            },
        )

    if action == "confirm":
        if args.get("approved") is None:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="INVALID_PARAMS",
                message="task_control(action='confirm') requires boolean `approved`.",
            )
        approved = bool(args["approved"])
        try:
            rec = await rt.executor.confirm_task(task_id, approved=approved)
        except KeyError as exc:
            return ToolCallResult(ok=False, status="failed", error_code="TASK_NOT_FOUND", message=str(exc))
        return ToolCallResult(
            ok=True,
            status="accepted" if approved else "cancelled",
            message=(
                f"Task '{rec.task_id}' confirmed and resumed (state={rec.state.value})."
                if approved
                else f"Task '{rec.task_id}' declined and cancelled."
            ),
            task_id=rec.task_id,
            plan_id=rec.plan.plan_id,
            revision=rec.revision,
            data={"state": rec.state.value},
        )

    if action == "pause":
        try:
            rec = await rt.executor.pause_task(task_id)
        except KeyError as exc:
            return ToolCallResult(ok=False, status="failed", error_code="TASK_NOT_FOUND", message=str(exc))
        return ToolCallResult(
            ok=True,
            status="success",
            message=f"Task '{rec.task_id}' paused (state={rec.state.value}).",
            task_id=rec.task_id,
            data={"state": rec.state.value},
        )

    if action == "resume":
        try:
            ok, msg, rec = await rt.executor.resume_task(task_id)
        except KeyError as exc:
            return ToolCallResult(ok=False, status="failed", error_code="TASK_NOT_FOUND", message=str(exc))
        return ToolCallResult(
            ok=ok,
            status="success" if ok else "rejected",
            error_code="OK" if ok else "SAFETY_BLOCKED",
            message=msg,
            task_id=rec.task_id,
            data={"state": rec.state.value},
        )

    if action == "cancel":
        try:
            rec = await rt.executor.cancel_task(
                task_id, reason=str(args.get("reason") or "Cancelled by Agent")
            )
        except KeyError as exc:
            return ToolCallResult(ok=False, status="failed", error_code="TASK_NOT_FOUND", message=str(exc))
        return ToolCallResult(
            ok=True,
            status="cancelled",
            message=f"Task '{rec.task_id}' cancelled and settled (state={rec.state.value}).",
            task_id=rec.task_id,
            data={"state": rec.state.value},
        )

    return ToolCallResult(
        ok=False,
        status="rejected",
        error_code="INVALID_ACTION",
        message=f"Unsupported task_control action: {action}",
    )

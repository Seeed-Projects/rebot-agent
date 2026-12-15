"""Unified ToolRuntime: shared safety-, lease-, lock-, and post-verification-enforced execution kernel.

Both Direct Tool Calling (via MCP) and Plan-and-Execute (DAG steps) pass through the SAME
validation, MotionGuard, SkillReceipt, ObservationAdapter, PostConditionVerifier, and
settling-confirmed cancellation guarantees.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

from rebot_agent.planner.plan_schema import FailureAction, PlanStep, TaskPlan
from rebot_agent.robot_runtime.lease import CallerContext, ControlLeaseManager
from rebot_agent.robot_runtime.tools.models import ToolCallResult, ToolExecutionMode
from rebot_agent.robot_runtime.tools.registry import RegisteredTool, ToolRegistry
from rebot_agent.skills.sdk import SafetyLevel, SkillErrorCode

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime

logger = logging.getLogger("rebot_agent.robot_runtime.tool_runtime")

# Sub-actions on consolidated multi-action tools that are strictly read-only
_READ_ONLY_ACTIONS: dict[str, set[str]] = {
    "task_control": {"status", "list"},
    "skill_manage": {"list", "load", "read_resource"},
    "memory_manage": {"read"},
    "interaction_control": {"get_sound_direction"},
    "tracking_control": {"status"},
    "teach_skill": {"status"},
}


class ToolRuntime:
    """Single authoritative execution gateway for all atomic Robot Tools."""

    def __init__(
        self,
        robot_runtime: RobotRuntime,
        registry: ToolRegistry,
        leases: ControlLeaseManager,
    ) -> None:
        self._rt = robot_runtime
        self._registry = registry
        self._leases = leases

    async def invoke(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        caller: CallerContext | None = None,
        wait: bool | None = None,
        auto_confirm: bool = False,
    ) -> ToolCallResult:
        """Invoke any registered atomic Tool with full lease, safety, lock & verification enforcement."""
        t0 = time.monotonic()
        ctx_caller = caller or CallerContext(trusted_internal=True)
        raw_args = dict(arguments or {})

        entry = self._registry.get(tool_name)
        if entry is None:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="UNKNOWN_TOOL",
                message=f"Tool '{tool_name}' is not registered.",
                tool_name=tool_name,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
            )

        spec = entry.spec
        if not spec.enabled:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="TOOL_DISABLED",
                message=f"Tool '{spec.name}' is currently disabled.",
                tool_name=spec.name,
                canonical_id=spec.canonical_id,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
            )

        # 1. Control lease & permission enforcement (strictly from verified CallerContext)
        action_val = str(raw_args.get("action") or "")
        if spec.name in _READ_ONLY_ACTIONS and action_val in _READ_ONLY_ACTIONS[spec.name]:
            requires_mutation = False
        else:
            requires_mutation = spec.safety_level != SafetyLevel.READ_ONLY
        allowed, lease_code, lease_msg = self._leases.verify_control(
            ctx_caller, requires_mutation=requires_mutation
        )
        if not allowed:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code=lease_code,
                message=lease_msg,
                tool_name=spec.name,
                canonical_id=spec.canonical_id,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
            )

        # 1.5 Hardware capability availability hard gate (Direct Tool Calling)
        if spec.required_hardware and getattr(self._rt, "hardware_profile", None) is not None:
            hw_snap = self._rt.hardware_profile.refresh_world_snapshot()
            chk = self._rt.hardware_profile.evaluate_requirements(spec.required_hardware, snap=hw_snap)
            if not chk.satisfied and not (chk.has_uncalibrated_only and entry.backed_by_skill_id is not None):
                latency = round((time.monotonic() - t0) * 1000.0, 2)
                err_msg = "；".join(chk.reasons)
                self._registry.record_execution(spec.name, ok=False, latency_ms=latency, error=err_msg)
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="CALIBRATION_INVALID" if chk.has_uncalibrated_only else "HARDWARE_UNAVAILABLE",
                    message=f"工具 '{spec.name}' 当前不可用：{err_msg}",
                    tool_name=spec.name,
                    canonical_id=spec.canonical_id,
                    data={
                        "required_hardware": list(spec.required_hardware),
                        "missing_hardware": list(chk.missing_capabilities),
                        "unavailable_details": chk.details,
                        "available_capabilities": list(hw_snap.available_capabilities),
                    },
                    latency_ms=latency,
                )

        # 2. Dispatch native atomic tools vs Skill-backed physical/perception tools
        if entry.handler is not None:
            return await self._invoke_native(entry, raw_args, ctx_caller, t0)

        if entry.backed_by_skill_id is not None:
            return await self._invoke_skill_tool(
                entry,
                raw_args,
                ctx_caller,
                wait=wait,
                auto_confirm=auto_confirm,
                t0=t0,
            )

        return ToolCallResult(
            ok=False,
            status="failed",
            error_code="INTERNAL_ERROR",
            message=f"Tool '{spec.name}' has no bound handler.",
            tool_name=spec.name,
            canonical_id=spec.canonical_id,
            latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
        )

    async def _invoke_native(
        self,
        entry: RegisteredTool,
        raw_args: dict[str, Any],
        caller: CallerContext,
        t0: float,
    ) -> ToolCallResult:
        spec = entry.spec
        valid, parsed_or_err = self._registry.validate_native_args(entry, raw_args)
        if not valid:
            latency = round((time.monotonic() - t0) * 1000.0, 2)
            self._registry.record_execution(spec.name, ok=False, latency_ms=latency, error=str(parsed_or_err))
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code=SkillErrorCode.INVALID_PARAMS.value,
                message=str(parsed_or_err),
                tool_name=spec.name,
                canonical_id=spec.canonical_id,
                latency_ms=latency,
            )

        try:
            assert entry.handler is not None
            res = await entry.handler(parsed_or_err, caller)
            latency = round((time.monotonic() - t0) * 1000.0, 2)
            res = res.model_copy(
                update={
                    "tool_name": spec.name,
                    "canonical_id": spec.canonical_id,
                    "latency_ms": latency,
                }
            )
            self._registry.record_execution(
                spec.name, ok=res.ok, latency_ms=latency, error="" if res.ok else res.message
            )
            return res
        except Exception as exc:
            latency = round((time.monotonic() - t0) * 1000.0, 2)
            logger.exception("Native tool '%s' raised an exception", spec.name)
            self._registry.record_execution(spec.name, ok=False, latency_ms=latency, error=str(exc))
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code=SkillErrorCode.INTERNAL_ERROR.value,
                message=f"Tool '{spec.name}' execution error: {exc}",
                tool_name=spec.name,
                canonical_id=spec.canonical_id,
                latency_ms=latency,
            )

    async def _invoke_skill_tool(
        self,
        entry: RegisteredTool,
        raw_args: dict[str, Any],
        caller: CallerContext,
        *,
        wait: bool | None,
        auto_confirm: bool,
        t0: float,
    ) -> ToolCallResult:
        """Execute a Skill-backed Tool through the SAME PlanValidator + TaskExecutor pipeline.

        This guarantees Direct Tool Calling NEVER bypasses:
        - PlanValidator (workspace bounds, calibration, side-effect retry ban, fragile confirmation)
        - ResourceLockManager (exclusive ARM_MOTION / GRIPPER locks)
        - MotionGuard (synchronous safety gate)
        - SkillReceipt + ObservationAdapter + PostConditionVerifier (empty-grasp & shift detection)
        - Settling-confirmed cancellation (`wait_until_settled`)
        """
        from rebot_agent.executor.engine import TaskState

        spec = entry.spec
        assert entry.backed_by_skill_id is not None
        skill_id = entry.backed_by_skill_id

        # Extract optional `wait` execution hint without polluting skill params
        params = dict(raw_args)
        arg_wait = params.pop("wait", None)
        should_wait: bool
        if wait is not None:
            should_wait = wait
        elif isinstance(arg_wait, bool):
            should_wait = arg_wait
        else:
            # Default semantics:
            # - request_response (perception/read) or read-only sub-action -> wait inline
            # - async_job (motion/manipulation) -> non-blocking accepted + task_id unless wait=True
            # - persistent_service (tracking) -> start and return running + task_id
            action_val = str(params.get("action") or "")
            is_read_subaction = spec.name in _READ_ONLY_ACTIONS and action_val in _READ_ONLY_ACTIONS[spec.name]
            should_wait = spec.execution_mode == ToolExecutionMode.REQUEST_RESPONSE or is_read_subaction

        step_id = f"tc_{spec.name}"
        plan = TaskPlan(
            goal=f"Direct tool call: {spec.title}",
            source="direct_tool",
            priority=75 if spec.execution_mode == ToolExecutionMode.REQUEST_RESPONSE else 65,
            max_replan_attempts=0,
            steps=[
                PlanStep(
                    step_id=step_id,
                    title=spec.title,
                    skill_id=skill_id,
                    params=params,
                    depends_on=[],
                    expected_postconditions=list(spec.expected_postconditions),
                    on_failure=FailureAction.ABORT,
                    max_retries=0,
                )
            ],
            metadata={
                "invocation_mode": "direct_tool",
                "tool_name": spec.name,
                "caller_id": caller.caller_id,
                "session_id": caller.session_id,
                "waited_inline": bool(should_wait),
            },
        )

        record = await self._rt.executor.submit_plan(
            plan,
            auto_confirm=auto_confirm,
            submitted_at_monotonic=t0,
            lease_owner=caller.caller_id,
        )

        if record.state == TaskState.AWAITING_CONFIRM:
            latency = round((time.monotonic() - t0) * 1000.0, 2)
            self._registry.record_execution(spec.name, ok=True, latency_ms=latency)
            return ToolCallResult(
                ok=True,
                status="awaiting_confirmation",
                error_code="CONFIRMATION_REQUIRED",
                message=record.confirmation_prompt or "高风险或易碎物品操作，请先向用户确认后再调用 task_control(action='confirm', ...)。",
                tool_name=spec.name,
                canonical_id=spec.canonical_id,
                task_id=record.task_id,
                plan_id=record.plan.plan_id,
                revision=record.revision,
                confirmation_prompt=record.confirmation_prompt,
                data={"task_state": record.state.value, "task_id": record.task_id},
                latency_ms=latency,
            )

        if record.state == TaskState.FAILED:
            latency = round((time.monotonic() - t0) * 1000.0, 2)
            self._registry.record_execution(
                spec.name, ok=False, latency_ms=latency, error=record.failure_reason
            )
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code=SkillErrorCode.SAFETY_BLOCKED.value
                if "Safety" in record.failure_reason or "workspace" in record.failure_reason.lower()
                else SkillErrorCode.INVALID_PARAMS.value,
                message=record.failure_reason or "Tool validation failed.",
                tool_name=spec.name,
                canonical_id=spec.canonical_id,
                task_id=record.task_id,
                plan_id=record.plan.plan_id,
                revision=record.revision,
                data={"validation_errors": record.validation_errors},
                latency_ms=latency,
            )

        if not should_wait:
            status_str = (
                "running"
                if spec.execution_mode == ToolExecutionMode.PERSISTENT_SERVICE
                else "accepted"
            )
            latency = round((time.monotonic() - t0) * 1000.0, 2)
            self._registry.record_execution(spec.name, ok=True, latency_ms=latency)
            return ToolCallResult(
                ok=True,
                status=status_str,
                error_code="OK",
                message=(
                    f"Tool '{spec.name}' accepted and running in background as task '{record.task_id}'. "
                    "Note: accepted does NOT mean completed; check task_control(action='status', task_id=...) for physical verification."
                ),
                tool_name=spec.name,
                canonical_id=spec.canonical_id,
                task_id=record.task_id,
                plan_id=record.plan.plan_id,
                revision=record.revision,
                data={"task_state": record.state.value, "task_id": record.task_id},
                latency_ms=latency,
            )

        final = await self._rt.executor.wait_for_task(record.task_id, timeout=spec.timeout_sec + 5.0)
        step_rec = final.steps.get(step_id)
        latency = round((time.monotonic() - t0) * 1000.0, 2)

        if final.state == TaskState.SUCCEEDED:
            self._registry.record_execution(spec.name, ok=True, latency_ms=latency)
            return ToolCallResult(
                ok=True,
                status="success",
                error_code="OK",
                message=(step_rec.message if step_rec else "") or f"Tool '{spec.name}' succeeded.",
                tool_name=spec.name,
                canonical_id=spec.canonical_id,
                task_id=final.task_id,
                plan_id=final.plan.plan_id,
                revision=final.revision,
                verification_outcome=step_rec.verification_outcome if step_rec else None,
                data=dict(step_rec.output) if step_rec else {},
                latency_ms=latency,
            )

        status_map = {
            TaskState.CANCELLED: "cancelled",
            TaskState.PREEMPTED_BY_SAFETY: "rejected",
            TaskState.FAILED: "failed",
        }
        err_code = (
            step_rec.error_code
            if step_rec and step_rec.error_code
            else (
                SkillErrorCode.SAFETY_PREEMPTED.value
                if final.state == TaskState.PREEMPTED_BY_SAFETY
                else SkillErrorCode.INTERNAL_ERROR.value
            )
        )
        msg = final.failure_reason or (step_rec.message if step_rec else "Tool execution failed.")
        self._registry.record_execution(spec.name, ok=False, latency_ms=latency, error=msg)
        return ToolCallResult(
            ok=False,
            status=status_map.get(final.state, "failed"),
            error_code=err_code,
            message=msg,
            tool_name=spec.name,
            canonical_id=spec.canonical_id,
            task_id=final.task_id,
            plan_id=final.plan.plan_id,
            revision=final.revision,
            verification_outcome=step_rec.verification_outcome if step_rec else None,
            data={
                "task_state": final.state.value,
                "step_output": dict(step_rec.output) if step_rec else {},
            },
            latency_ms=latency,
        )

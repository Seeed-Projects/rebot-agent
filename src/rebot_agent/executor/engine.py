"""Deterministic TaskExecutor: priority scheduling, Task & Step FSM, resource locks,
post-action observation verification, settling-confirmed cancellation, and safety preemption.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from rebot_agent.core.config import AppConfig
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.executor.resource_lock import ResourceLockManager
from rebot_agent.executor.verifier import PostConditionVerifier
from rebot_agent.hardware.base import RobotAdapter
from rebot_agent.planner.condition_eval import evaluate_condition
from rebot_agent.planner.plan_schema import FailureAction, PlanStep, TaskPlan
from rebot_agent.planner.reference_resolver import resolve_params
from rebot_agent.planner.validator import PlanValidator
from rebot_agent.safety.states import SafetyState
from rebot_agent.safety.supervisor import SafetySupervisor
from rebot_agent.skills.observation import ObservationAdapter
from rebot_agent.skills.registry import SkillRegistry
from rebot_agent.skills.sdk import (
    HardwareResource,
    SafetyLevel,
    SideEffectLevel,
    SkillContext,
    SkillErrorCode,
    SkillResult,
)
from rebot_agent.world.models import ActiveTaskSummary, SkillReceipt
from rebot_agent.world.state_store import WorldStateStore

logger = logging.getLogger("rebot_agent.executor")


class TaskState(StrEnum):
    PENDING = "PENDING"
    VALIDATING = "VALIDATING"
    AWAITING_CONFIRM = "AWAITING_CONFIRM"
    READY = "READY"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    REPLANNING = "REPLANNING"
    CANCELLING = "CANCELLING"
    CANCELLED = "CANCELLED"
    PREEMPTED_BY_SAFETY = "PREEMPTED_BY_SAFETY"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class StepState(StrEnum):
    PENDING = "PENDING"
    WAITING_DEPS = "WAITING_DEPS"
    ACQUIRING_LOCKS = "ACQUIRING_LOCKS"
    PRECHECK = "PRECHECK"
    EXECUTING = "EXECUTING"
    VERIFYING = "VERIFYING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    CANCELLED = "CANCELLED"
    ABORTED = "ABORTED"


class StepExecutionRecord(BaseModel):
    step_id: str
    title: str
    skill_id: str
    state: StepState = StepState.PENDING
    attempts: int = 0
    started_at: float | None = None
    finished_at: float | None = None
    duration_ms: float | None = None
    error_code: str | None = None
    message: str = ""
    output: dict[str, Any] = Field(default_factory=dict)
    verification_outcome: str | None = None


class TaskRecord(BaseModel):
    task_id: str = Field(default_factory=lambda: f"task_{uuid.uuid4().hex[:10]}")
    goal: str
    source: str = "llm_planner"
    priority: int = 50
    revision: int = 1
    lease_owner: str = ""
    state: TaskState = TaskState.PENDING
    plan: TaskPlan
    steps: dict[str, StepExecutionRecord] = Field(default_factory=dict)
    blackboard: dict[str, Any] = Field(default_factory=dict)
    validation_errors: list[str] = Field(default_factory=list)
    validation_warnings: list[str] = Field(default_factory=list)
    confirmation_prompt: str = ""
    replan_count: int = 0
    failure_reason: str = ""
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    progress: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


ReplanCallback = Callable[[TaskRecord, PlanStep, str], Awaitable[TaskPlan | None]]


class _ActiveTaskControl:
    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        self.cancel_event = threading.Event()
        self.pause_event = asyncio.Event()
        self.pause_event.set()  # Set = not paused
        self.confirm_event = asyncio.Event()
        self.confirm_approved: bool | None = None
        self.safety_preempted: bool = False
        self.safety_preempt_reason: str = ""
        self.cancel_requested_at: float | None = None
        self.stop_issued_at: float | None = None
        self.uses_motion: bool = False
        self.active_motion_step: bool = False
        self.asyncio_task: asyncio.Task[TaskRecord] | None = None


class TaskExecutor:
    """Deterministic DAG & FSM execution engine decoupled from LLM reasoning."""

    def __init__(
        self,
        config: AppConfig,
        registry: SkillRegistry,
        world: WorldStateStore,
        robot: RobotAdapter,
        safety: SafetySupervisor,
        observation: ObservationAdapter,
        event_bus: EventBus,
        metrics: MetricsCollector | None = None,
        replan_callback: ReplanCallback | None = None,
        vision_inspector: Callable[[str], Awaitable[dict[str, Any] | None]] | None = None,
    ) -> None:
        self._config = config
        self._registry = registry
        self._world = world
        self._robot = robot
        self._safety = safety
        self._observation = observation
        self._event_bus = event_bus
        self._metrics = metrics
        self._replan_callback = replan_callback
        self._vision_inspector = vision_inspector

        self._validator = PlanValidator(config)
        self._hardware_refresher: Callable[[], Any] | None = None
        self._native_tool_spec_resolver: Callable[[str], dict[str, Any] | None] | None = None
        self._native_tool_invoker: Callable[[str, dict[str, Any]], Awaitable[SkillResult]] | None = None
        self._locks = ResourceLockManager()
        self._verifier = PostConditionVerifier()

        self._tasks: dict[str, TaskRecord] = {}
        self._controls: dict[str, _ActiveTaskControl] = {}
        self._lock = threading.RLock()

        # Subscribe directly to SafetySupervisor preemption callback (synchronous!)
        self._safety.register_preemption_callback(self._on_safety_preemption)

    def set_hardware_profile_refresher(self, refresher: Callable[[], Any] | None) -> None:
        self._hardware_refresher = refresher

    def set_replan_callback(self, cb: ReplanCallback | None) -> None:
        self._replan_callback = cb

    def set_skill_alias_resolver(self, resolver: Callable[[str], str] | None) -> None:
        self._validator.set_skill_alias_resolver(resolver)

    def set_native_tool_bridge(
        self,
        *,
        spec_resolver: Callable[[str], dict[str, Any] | None] | None,
        invoker: Callable[[str, dict[str, Any]], Awaitable[SkillResult]] | None,
    ) -> None:
        """Optionally bridge allowlisted read-only/perception native tools into DAG workflows."""
        self._native_tool_spec_resolver = spec_resolver
        self._native_tool_invoker = invoker
        self._validator.set_native_tool_spec_resolver(spec_resolver)

    def resource_locks_snapshot(self) -> dict[str, str | None]:
        return self._locks.snapshot()

    def get_task(self, task_id: str) -> TaskRecord | None:
        with self._lock:
            rec = self._tasks.get(task_id)
            return rec.model_copy(deep=True) if rec else None

    def list_tasks(self, limit: int = 50) -> list[TaskRecord]:
        with self._lock:
            items = sorted(self._tasks.values(), key=lambda t: t.created_at, reverse=True)
            return [t.model_copy(deep=True) for t in items[:limit]]

    def active_tasks(self) -> list[TaskRecord]:
        terminal = {
            TaskState.SUCCEEDED,
            TaskState.FAILED,
            TaskState.CANCELLED,
            TaskState.PREEMPTED_BY_SAFETY,
        }
        with self._lock:
            return [
                t.model_copy(deep=True)
                for t in self._tasks.values()
                if t.state not in terminal
            ]

    def _on_safety_preemption(self, safety_state: SafetyState, reason: str) -> None:
        """Synchronous callback fired directly from SafetySupervisor thread on FAULT_STOP / ESTOP."""
        with self._lock:
            controls = list(self._controls.values())
        for ctrl in controls:
            ctrl.safety_preempted = True
            ctrl.safety_preempt_reason = f"{safety_state.value}: {reason}"
            ctrl.cancel_event.set()
            ctrl.pause_event.set()
            ctrl.confirm_approved = False
            ctrl.confirm_event.set()

    # --- Submission & Lifecycle Controls ---

    async def submit_plan(
        self,
        plan: TaskPlan,
        *,
        auto_confirm: bool = False,
        submitted_at_monotonic: float | None = None,
        lease_owner: str = "",
    ) -> TaskRecord:
        """Validate a structured TaskPlan and start asynchronous execution."""
        record = TaskRecord(
            goal=plan.goal,
            source=plan.source,
            priority=plan.priority,
            revision=plan.revision,
            lease_owner=lease_owner,
            state=TaskState.VALIDATING,
            plan=plan,
            steps={
                s.step_id: StepExecutionRecord(
                    step_id=s.step_id, title=s.title or s.step_id, skill_id=s.skill_id
                )
                for s in plan.steps
            },
            metadata={
                **plan.metadata,
                "submitted_at_monotonic": submitted_at_monotonic or time.monotonic(),
            },
        )

        if self._hardware_refresher is not None:
            self._hardware_refresher()
        validation = self._validator.validate(
            plan,
            registry=self._registry,
            world=self._world.snapshot(),
            safety=self._safety,
        )
        record.validation_errors = list(validation.errors)
        record.validation_warnings = list(validation.warnings)

        if not validation.valid or validation.sanitized_plan is None:
            record.state = TaskState.FAILED
            record.failure_reason = "; ".join(validation.errors)
            record.finished_at = time.time()
            record.updated_at = time.time()
            with self._lock:
                self._tasks[record.task_id] = record
            await self._publish_task_event("task.failed", record)
            return record.model_copy(deep=True)

        sanitized_plan = validation.sanitized_plan
        record.plan = sanitized_plan
        record.confirmation_prompt = sanitized_plan.confirmation_prompt

        ctrl = _ActiveTaskControl(record.task_id)
        ctrl.uses_motion = any(
            self._registry.get_manifest(s.skill_id).safety_level != SafetyLevel.READ_ONLY
            for s in sanitized_plan.steps
            if self._registry.get(s.skill_id) is not None
        )

        if validation.requires_confirmation and not auto_confirm:
            record.state = TaskState.AWAITING_CONFIRM
        else:
            record.state = TaskState.READY
            ctrl.confirm_approved = True
            ctrl.confirm_event.set()

        with self._lock:
            self._tasks[record.task_id] = record
            self._controls[record.task_id] = ctrl

        await self._publish_task_event("task.submitted", record)
        ctrl.asyncio_task = asyncio.create_task(self._run_task(record, ctrl))
        return record.model_copy(deep=True)

    async def wait_for_task(self, task_id: str, timeout: float | None = None) -> TaskRecord:
        with self._lock:
            ctrl = self._controls.get(task_id)
            rec = self._tasks.get(task_id)
        if ctrl is not None and ctrl.asyncio_task is not None:
            if timeout is not None:
                await asyncio.wait_for(asyncio.shield(ctrl.asyncio_task), timeout=timeout)
            else:
                await asyncio.shield(ctrl.asyncio_task)
        with self._lock:
            final_rec = self._tasks.get(task_id) or rec
        if final_rec is None:
            raise KeyError(f"Task '{task_id}' not found.")
        return final_rec.model_copy(deep=True)

    async def confirm_task(self, task_id: str, *, approved: bool) -> TaskRecord:
        with self._lock:
            rec = self._tasks.get(task_id)
            ctrl = self._controls.get(task_id)
        if rec is None:
            raise KeyError(f"Task '{task_id}' not found.")
        if rec.state != TaskState.AWAITING_CONFIRM or ctrl is None:
            return rec.model_copy(deep=True)
        ctrl.confirm_approved = approved
        ctrl.confirm_event.set()
        await asyncio.sleep(0)
        return self.get_task(task_id) or rec.model_copy(deep=True)

    async def pause_task(self, task_id: str) -> TaskRecord:
        with self._lock:
            rec = self._tasks.get(task_id)
            ctrl = self._controls.get(task_id)
        if rec is None:
            raise KeyError(f"Task '{task_id}' not found.")
        if rec.state == TaskState.RUNNING and ctrl is not None:
            ctrl.pause_event.clear()
            rec.state = TaskState.PAUSED
            rec.updated_at = time.time()
            await self._publish_task_event("task.paused", rec)
        return rec.model_copy(deep=True)

    async def resume_task(self, task_id: str) -> tuple[bool, str, TaskRecord]:
        with self._lock:
            rec = self._tasks.get(task_id)
            ctrl = self._controls.get(task_id)
        if rec is None:
            raise KeyError(f"Task '{task_id}' not found.")
        if rec.state != TaskState.PAUSED or ctrl is None:
            return False, f"Task is in state {rec.state.value}, cannot resume.", rec.model_copy(deep=True)
        if self._safety.state not in (SafetyState.SAFE_IDLE, SafetyState.SAFE_ACTIVE, SafetyState.WARNING):
            return (
                False,
                f"Cannot resume task while safety state is {self._safety.state.value}.",
                rec.model_copy(deep=True),
            )
        if self._safety.is_motion_blocked:
            return False, "Cannot resume task while motion is blocked.", rec.model_copy(deep=True)
        rec.state = TaskState.RUNNING
        rec.updated_at = time.time()
        ctrl.pause_event.set()
        await self._publish_task_event("task.resumed", rec)
        return True, "Task resumed after safety verification.", rec.model_copy(deep=True)

    async def cancel_task(
        self,
        task_id: str,
        *,
        reason: str = "User cancelled",
        request_monotonic: float | None = None,
    ) -> TaskRecord:
        req_ts = time.monotonic() if request_monotonic is None else request_monotonic
        with self._lock:
            rec = self._tasks.get(task_id)
            ctrl = self._controls.get(task_id)
        if rec is None:
            raise KeyError(f"Task '{task_id}' not found.")
        if rec.state in (
            TaskState.SUCCEEDED,
            TaskState.FAILED,
            TaskState.CANCELLED,
            TaskState.PREEMPTED_BY_SAFETY,
        ):
            return rec.model_copy(deep=True)

        if ctrl is not None:
            ctrl.cancel_requested_at = req_ts
            ctrl.cancel_event.set()
            ctrl.pause_event.set()
            ctrl.confirm_approved = False
            ctrl.confirm_event.set()

            if rec.state == TaskState.RUNNING and ctrl.uses_motion:
                # Immediately enter CANCELLING, block ALL new motion, and issue soft_stop
                rec.state = TaskState.CANCELLING
                rec.failure_reason = reason
                rec.updated_at = time.time()
                self._safety.block_motion(f"Task {task_id} cancelling; awaiting settling confirmation")
                ctrl.stop_issued_at = self._robot.soft_stop()
                await self._publish_task_event("task.cancelling", rec)
            else:
                rec.state = TaskState.CANCELLING
                rec.failure_reason = reason
                rec.updated_at = time.time()
                await self._publish_task_event("task.cancelling", rec)

            if ctrl.asyncio_task is not None:
                await asyncio.shield(ctrl.asyncio_task)

        return self.get_task(task_id) or rec.model_copy(deep=True)

    async def replace_remaining_plan(
        self,
        task_id: str,
        *,
        expected_revision: int,
        new_steps: list[PlanStep],
    ) -> tuple[bool, str, TaskRecord]:
        """Atomically replace uncompleted steps using optimistic revision locking.

        Completed steps are preserved intact so physical actions are NEVER blindly replayed.
        """
        with self._lock:
            rec = self._tasks.get(task_id)
            ctrl = self._controls.get(task_id)
        if rec is None:
            raise KeyError(f"Task '{task_id}' not found.")
        if rec.revision != expected_revision:
            return (
                False,
                f"Revision conflict: expected {expected_revision}, current is {rec.revision}.",
                rec.model_copy(deep=True),
            )
        terminal = {
            TaskState.SUCCEEDED,
            TaskState.FAILED,
            TaskState.CANCELLED,
            TaskState.PREEMPTED_BY_SAFETY,
        }
        if rec.state in terminal or ctrl is None:
            return (
                False,
                f"Task is in terminal state {rec.state.value}; cannot replace remaining plan.",
                rec.model_copy(deep=True),
            )

        completed_steps = [
            s
            for s in rec.plan.steps
            if rec.steps.get(s.step_id)
            and rec.steps[s.step_id].state in (StepState.SUCCEEDED, StepState.SKIPPED)
        ]
        completed_ids = {s.step_id for s in completed_steps}
        candidate_new = [s for s in new_steps if s.step_id not in completed_ids]
        candidate_plan = rec.plan.model_copy(
            update={
                "steps": candidate_new,
                "revision": rec.revision + 1,
                "source": "replan",
            }
        )
        if self._hardware_refresher is not None:
            self._hardware_refresher()
        val = self._validator.validate(
            candidate_plan,
            registry=self._registry,
            world=self._world.snapshot(),
            safety=self._safety,
            completed_step_ids=completed_ids,
        )
        if not val.valid or val.sanitized_plan is None:
            return False, "; ".join(val.errors), rec.model_copy(deep=True)

        merged_steps = [*completed_steps, *val.sanitized_plan.steps]
        with self._lock:
            rec.revision += 1
            rec.plan = rec.plan.model_copy(update={"steps": merged_steps, "revision": rec.revision})
            new_step_records = {
                s.step_id: rec.steps[s.step_id]
                for s in completed_steps
                if s.step_id in rec.steps
            }
            for s in val.sanitized_plan.steps:
                new_step_records[s.step_id] = StepExecutionRecord(
                    step_id=s.step_id, title=s.title or s.step_id, skill_id=s.skill_id
                )
            rec.steps = new_step_records
            rec.updated_at = time.time()
            ctrl.uses_motion = ctrl.uses_motion or any(
                self._registry.get_manifest(s.skill_id).safety_level != SafetyLevel.READ_ONLY
                for s in val.sanitized_plan.steps
                if self._registry.get(s.skill_id) is not None
            )

        await self._publish_task_event("task.plan_replaced", rec)
        return True, f"Plan updated to revision {rec.revision}.", rec.model_copy(deep=True)

    async def soft_stop_all(self, *, reason: str = "User requested stop") -> list[TaskRecord]:
        """Immediately preempt and cancel all running/pending tasks with settling confirmation."""
        req_ts = time.monotonic()
        active = self.active_tasks()
        results: list[TaskRecord] = []
        for task in active:
            res = await self.cancel_task(task.task_id, reason=reason, request_monotonic=req_ts)
            results.append(res)
        return results

    # --- Internal Execution Loop ---

    async def _run_task(self, record: TaskRecord, ctrl: _ActiveTaskControl) -> TaskRecord:
        try:
            # 1. Wait for high-risk confirmation if needed
            if record.state == TaskState.AWAITING_CONFIRM:
                await self._publish_task_event("task.awaiting_confirm", record)
                await ctrl.confirm_event.wait()
                if ctrl.safety_preempted:
                    return await self._finalize_safety_preempted(record, ctrl)
                if not ctrl.confirm_approved:
                    record.state = TaskState.CANCELLED
                    record.failure_reason = "User declined high-risk action confirmation."
                    record.finished_at = time.time()
                    record.updated_at = time.time()
                    await self._publish_task_event("task.cancelled", record)
                    return record

            if ctrl.cancel_event.is_set():
                return await self._finalize_cancelled(record, ctrl)

            record.state = TaskState.RUNNING
            record.started_at = time.time()
            record.updated_at = time.time()
            self._sync_active_task_world(record)
            await self._publish_task_event("task.started", record)

            if self._metrics is not None:
                self._metrics.increment("tasks_total")

            # 2. Execute DAG steps (with optional dynamic replanning loop)
            while True:
                outcome = await self._execute_plan_dag(record, ctrl)

                if outcome == "succeeded":
                    record.state = TaskState.SUCCEEDED
                    record.progress = 1.0
                    record.finished_at = time.time()
                    record.updated_at = time.time()
                    if self._metrics is not None:
                        self._metrics.increment("tasks_succeeded")
                    await self._publish_task_event("task.succeeded", record)
                    return record

                if outcome == "safety_preempted":
                    return await self._finalize_safety_preempted(record, ctrl)

                if outcome == "cancelled":
                    return await self._finalize_cancelled(record, ctrl)

                if outcome == "replan":
                    continue

                # Failed
                record.state = TaskState.FAILED
                record.finished_at = time.time()
                record.updated_at = time.time()
                if self._metrics is not None:
                    self._metrics.increment("tasks_failed")
                await self._publish_task_event("task.failed", record)
                return record
        except Exception as exc:
            logger.exception("Unexpected error in task %s: %s", record.task_id, exc)
            record.state = TaskState.FAILED
            record.failure_reason = f"Internal executor error: {exc}"
            record.finished_at = time.time()
            record.updated_at = time.time()
            await self._publish_task_event("task.failed", record)
            return record
        finally:
            self._world.set_active_task(None)
            with self._lock:
                self._controls.pop(record.task_id, None)

    async def _execute_plan_dag(self, record: TaskRecord, ctrl: _ActiveTaskControl) -> str:
        completed: set[str] = {
            sid
            for sid, sr in record.steps.items()
            if sr.state in (StepState.SUCCEEDED, StepState.SKIPPED)
        }
        step_outputs: dict[str, dict[str, Any]] = {
            sid: sr.output for sid, sr in record.steps.items() if sr.state == StepState.SUCCEEDED
        }
        first_motion_recorded = False

        while len(completed) < len(record.plan.steps):
            if ctrl.safety_preempted:
                return "safety_preempted"
            if ctrl.cancel_event.is_set():
                return "cancelled"

            await ctrl.pause_event.wait()
            if ctrl.safety_preempted:
                return "safety_preempted"
            if ctrl.cancel_event.is_set():
                return "cancelled"

            ready_steps = [
                step
                for step in record.plan.steps
                if step.step_id not in completed
                and all(dep in completed for dep in step.depends_on)
            ]
            if not ready_steps:
                record.failure_reason = "DAG deadlock: no ready steps remaining."
                return "failed"

            # Conditional parallel batch when multiple ready steps explicitly opt in
            batch = (
                ready_steps
                if len(ready_steps) > 1 and all(s.allow_parallel for s in ready_steps)
                else [ready_steps[0]]
            )

            results = await asyncio.gather(
                *[
                    self._execute_single_step(record, ctrl, step, step_outputs)
                    for step in batch
                ]
            )

            for step, (step_outcome, reason, first_motion_at) in zip(batch, results, strict=True):
                if first_motion_at is not None and not first_motion_recorded:
                    first_motion_recorded = True
                    sub_ts = record.metadata.get("submitted_at_monotonic")
                    if self._metrics is not None and isinstance(sub_ts, float):
                        self._metrics.observe_duration_ms("first_motion_latency_ms", sub_ts, first_motion_at)

                if step_outcome == "safety_preempted":
                    return "safety_preempted"
                if step_outcome == "cancelled":
                    return "cancelled"
                if step_outcome in ("succeeded", "skipped"):
                    completed.add(step.step_id)
                    record.progress = round(len(completed) / max(1, len(record.plan.steps)), 3)
                    self._sync_active_task_world(record, current_step=step.step_id)
                    continue

                if step_outcome == "replan":
                    replanned = await self._attempt_replan(record, ctrl, step, reason)
                    if replanned:
                        return "replan"
                    record.failure_reason = reason
                    return "failed"

                record.failure_reason = reason
                return "failed"

        return "succeeded"

    async def _execute_single_step(
        self,
        record: TaskRecord,
        ctrl: _ActiveTaskControl,
        step: PlanStep,
        step_outputs: dict[str, dict[str, Any]],
    ) -> tuple[str, str, float | None]:
        step_rec = record.steps[step.step_id]
        step_ready_monotonic = time.monotonic()

        # 1. Evaluate optional condition expression
        if step.condition:
            env = {
                "world": self._world.snapshot().model_dump(),
                "steps": {sid: {"output": out} for sid, out in step_outputs.items()},
            }
            try:
                should_run = evaluate_condition(step.condition, env)
            except Exception as exc:
                step_rec.state = StepState.FAILED
                step_rec.message = f"Condition evaluation error: {exc}"
                return "failed", step_rec.message, None
            if not should_run:
                step_rec.state = StepState.SKIPPED
                step_rec.message = f"Skipped because condition '{step.condition}' evaluated False."
                await self._publish_task_event("task.step_skipped", record, step_id=step.step_id)
                return "skipped", "OK", None

        skill = self._registry.get(step.skill_id)
        if skill is None:
            # Allowlisted read-only/perception native tool bridge (no reverse import into robot_runtime)
            native_spec = (
                self._native_tool_spec_resolver(step.skill_id)
                if self._native_tool_spec_resolver is not None
                else None
            )
            if (
                native_spec is not None
                and native_spec.get("allowed_in_workflow", False)
                and self._native_tool_invoker is not None
            ):
                resolved_params = self._resolve_params(step.params, step_outputs, record.blackboard)
                validate_fn = native_spec.get("validate_params")
                if callable(validate_fn):
                    ok_np, err_np = validate_fn(resolved_params)
                    if not ok_np:
                        step_rec.state = StepState.FAILED
                        step_rec.error_code = SkillErrorCode.INVALID_PARAMS.value
                        step_rec.message = str(err_np)
                        return "failed", step_rec.message, None
                step_rec.attempts = 1
                step_rec.state = StepState.EXECUTING
                step_rec.started_at = time.time()
                exec_start_mono = time.monotonic()
                await self._publish_task_event("task.step_started", record, step_id=step.step_id)
                timeout_sec = step.timeout_sec or float(native_spec.get("timeout_sec") or 30.0)
                try:
                    n_res = await asyncio.wait_for(
                        self._native_tool_invoker(step.skill_id, resolved_params),
                        timeout=timeout_sec,
                    )
                except TimeoutError:
                    n_res = SkillResult(
                        ok=False,
                        error_code=SkillErrorCode.TIMEOUT,
                        message=f"Native tool '{step.skill_id}' timed out after {timeout_sec}s.",
                        started_at=exec_start_mono,
                        finished_at=time.monotonic(),
                    )
                except Exception as exc:
                    n_res = SkillResult(
                        ok=False,
                        error_code=SkillErrorCode.INTERNAL_ERROR,
                        message=f"Native tool '{step.skill_id}' error: {exc}",
                        started_at=exec_start_mono,
                        finished_at=time.monotonic(),
                    )
                step_rec.finished_at = time.time()
                step_rec.duration_ms = round((time.monotonic() - exec_start_mono) * 1000.0, 2)
                if ctrl.safety_preempted:
                    step_rec.state = StepState.ABORTED
                    step_rec.message = ctrl.safety_preempt_reason
                    return "safety_preempted", ctrl.safety_preempt_reason, None
                if ctrl.cancel_event.is_set():
                    step_rec.state = StepState.CANCELLED
                    step_rec.error_code = SkillErrorCode.CANCELLED.value
                    step_rec.message = "Cancelled"
                    return "cancelled", "Cancelled", None
                if n_res.ok:
                    step_rec.state = StepState.SUCCEEDED
                    step_rec.error_code = SkillErrorCode.OK.value
                    step_rec.message = n_res.message
                    step_rec.output = dict(n_res.output)
                    step_outputs[step.step_id] = dict(n_res.output)
                    record.blackboard[step.step_id] = {
                        "status": "success",
                        "message": n_res.message,
                        "data": dict(n_res.output),
                        **dict(n_res.output),
                    }
                    if step.save_as:
                        record.blackboard[step.save_as] = record.blackboard[step.step_id]
                    await self._publish_task_event("task.step_succeeded", record, step_id=step.step_id)
                    return "succeeded", "OK", None
                step_rec.state = StepState.FAILED
                step_rec.error_code = n_res.error_code.value
                step_rec.message = n_res.message
                await self._publish_task_event("task.step_failed", record, step_id=step.step_id)
                return "failed", n_res.message, None

            step_rec.state = StepState.FAILED
            step_rec.message = f"Skill '{step.skill_id}' not found."
            return "failed", step_rec.message, None

        manifest = self._registry.get_manifest(step.skill_id)
        resolved_params = self._resolve_params(step.params, step_outputs, record.blackboard)
        valid_params, parsed_or_err = self._registry.validate_params(step.skill_id, resolved_params)
        if not valid_params:
            step_rec.state = StepState.FAILED
            step_rec.error_code = SkillErrorCode.INVALID_PARAMS.value
            step_rec.message = str(parsed_or_err)
            return "failed", step_rec.message, None

        max_attempts = (
            1 + step.max_retries
            if manifest.side_effect_level == SideEffectLevel.NONE
            and step.on_failure == FailureAction.RETRY_SAFE_ONLY
            else 1
        )

        is_motion_step = (
            HardwareResource.ARM_MOTION in manifest.required_resources
            or HardwareResource.GRIPPER in manifest.required_resources
        )

        for attempt in range(1, max_attempts + 1):
            step_rec.attempts = attempt
            step_rec.state = StepState.ACQUIRING_LOCKS
            self._sync_active_task_world(record, current_step=step.step_id)

            async with self._locks.acquire(
                manifest.required_resources,
                owner=f"{record.task_id}:{step.step_id}",
                concurrent_allowed=manifest.concurrent_allowed,
            ):
                if ctrl.safety_preempted:
                    step_rec.state = StepState.ABORTED
                    return "safety_preempted", ctrl.safety_preempt_reason, None
                if ctrl.cancel_event.is_set():
                    step_rec.state = StepState.CANCELLED
                    return "cancelled", "Cancelled before execution", None

                # Precondition check
                step_rec.state = StepState.PRECHECK
                pre_obs = self._world.snapshot()
                ctx = SkillContext(
                    world=self._world,
                    robot=self._robot,
                    safety=self._safety,
                    observation=self._observation,
                    event_bus=self._event_bus,
                    cancel_event=ctrl.cancel_event,
                    metrics=self._metrics,
                    task_id=record.task_id,
                    step_id=step.step_id,
                    step_outputs=step_outputs,
                    vision_inspector=self._vision_inspector,
                )
                pre_ok, pre_msg = await skill.check_preconditions(ctx, parsed_or_err)
                if not pre_ok:
                    step_rec.state = StepState.FAILED
                    step_rec.error_code = SkillErrorCode.PRECONDITION_FAILED.value
                    step_rec.message = pre_msg
                    if step.on_failure == FailureAction.REPERCEIVE_AND_REPLAN:
                        return "replan", pre_msg, None
                    return "failed", pre_msg, None

                # Execute skill
                step_rec.state = StepState.EXECUTING
                step_rec.started_at = time.time()
                exec_start_mono = time.monotonic()
                if self._metrics is not None:
                    self._metrics.observe_duration_ms(
                        "skill_dispatch_overhead_ms", step_ready_monotonic, exec_start_mono
                    )
                await self._publish_task_event("task.step_started", record, step_id=step.step_id)

                ctrl.active_motion_step = is_motion_step
                timeout_sec = step.timeout_sec or manifest.timeout_sec
                try:
                    result = await asyncio.wait_for(
                        skill.execute(ctx, parsed_or_err),
                        timeout=timeout_sec,
                    )
                except TimeoutError:
                    ctrl.cancel_event.set()
                    await skill.on_cancel(ctx)
                    result = SkillResult(
                        ok=False,
                        error_code=SkillErrorCode.TIMEOUT,
                        message=f"Skill '{step.skill_id}' timed out after {timeout_sec}s.",
                        started_at=exec_start_mono,
                        finished_at=time.monotonic(),
                    )
                finally:
                    ctrl.active_motion_step = False

                # If cancelled mid-motion, perform settling confirmation BEFORE releasing hardware lock!
                if ctrl.safety_preempted:
                    step_rec.state = StepState.ABORTED
                    step_rec.message = ctrl.safety_preempt_reason
                    return "safety_preempted", ctrl.safety_preempt_reason, result.first_motion_at

                if ctrl.cancel_event.is_set() or result.error_code == SkillErrorCode.CANCELLED:
                    step_rec.state = StepState.CANCELLED
                    step_rec.error_code = SkillErrorCode.CANCELLED.value
                    step_rec.message = result.message or "Cancelled"
                    if is_motion_step:
                        stop_ts = ctrl.stop_issued_at or self._robot.soft_stop()
                        self._safety.block_motion(
                            f"Task {record.task_id} step {step.step_id} settling confirmation"
                        )
                        settling = await asyncio.to_thread(self._safety.wait_until_settled, stop_ts)
                        if not settling.settled:
                            ctrl.safety_preempted = True
                            ctrl.safety_preempt_reason = settling.reason
                            step_rec.state = StepState.ABORTED
                            step_rec.message = settling.reason
                            return "safety_preempted", settling.reason, result.first_motion_at
                        # Settled cleanly -> record cancel metric and release motion block!
                        if self._metrics is not None and ctrl.cancel_requested_at is not None:
                            self._metrics.observe_duration_ms(
                                "cancel_to_settled_ms", ctrl.cancel_requested_at
                            )
                        self._safety.unblock_motion()
                    return "cancelled", "Cancelled and settled", result.first_motion_at

                # Record skill receipt separately from physical sensor observations
                self._world.record_skill_receipt(
                    SkillReceipt(
                        receipt_id=uuid.uuid4().hex[:10],
                        task_id=record.task_id,
                        step_id=step.step_id,
                        skill_id=step.skill_id,
                        reported_success=result.ok,
                        reported_output=result.output,
                        action_started_at=result.started_at,
                        action_finished_at=result.finished_at,
                    )
                )

                # Post-action sensor observation & verification
                step_rec.state = StepState.VERIFYING
                needs_post_vision = manifest.side_effect_level == SideEffectLevel.PHYSICAL_STATE_CHANGE or any(
                    c in (step.expected_postconditions or manifest.expected_postconditions)
                    for c in ("holding_object", "object_in_target_zone")
                )
                if is_motion_step or needs_post_vision:
                    try:
                        post_obs = await asyncio.to_thread(
                            self._observation.observe_after_action,
                            result.finished_at,
                            include_vision=needs_post_vision,
                        )
                    except Exception as exc:
                        post_obs = self._world.snapshot()
                        logger.warning("Post-action observation error: %s", exc)
                else:
                    post_obs = self._world.snapshot()

                ver = self._verifier.verify(
                    step,
                    manifest,
                    result,
                    post_obs=post_obs,
                    pre_obs=pre_obs,
                )
                step_rec.verification_outcome = ver.outcome
                step_rec.finished_at = time.time()
                step_rec.duration_ms = round((time.monotonic() - exec_start_mono) * 1000.0, 2)

                if ver.passed:
                    step_rec.state = StepState.SUCCEEDED
                    step_rec.error_code = SkillErrorCode.OK.value
                    step_rec.message = result.message
                    step_rec.output = result.output
                    step_outputs[step.step_id] = result.output
                    record.blackboard[step.step_id] = {
                        "status": "success",
                        "message": result.message,
                        "data": result.output,
                        **result.output,
                    }
                    if step.save_as:
                        record.blackboard[step.save_as] = record.blackboard[step.step_id]
                    await self._publish_task_event("task.step_succeeded", record, step_id=step.step_id)
                    return "succeeded", "OK", result.first_motion_at

                # Verification or skill failed!
                if ver.should_reperceive:
                    try:
                        await asyncio.to_thread(self._observation.observe_objects, replace_all=True)
                    except Exception as exc:
                        logger.warning("Re-perception failed: %s", exc)

                step_rec.error_code = (
                    SkillErrorCode.GRASP_EMPTY.value
                    if ver.outcome == "empty_grasp_conflict"
                    else (
                        result.error_code.value
                        if not result.ok
                        else SkillErrorCode.POSTCONDITION_FAILED.value
                    )
                )
                step_rec.message = ver.reason

                # Empty grasp conflict: NEVER retry or resend pick! Halt subsequent carry immediately.
                if ver.outcome == "empty_grasp_conflict":
                    step_rec.state = StepState.FAILED
                    await self._publish_task_event("task.step_failed", record, step_id=step.step_id)
                    return "failed", ver.reason, result.first_motion_at

                # Safe read-only retry
                if attempt < max_attempts:
                    continue

                if step.on_failure == FailureAction.SKIP:
                    step_rec.state = StepState.SKIPPED
                    await self._publish_task_event("task.step_skipped", record, step_id=step.step_id)
                    return "skipped", ver.reason, result.first_motion_at

                if (
                    ver.allow_replan
                    and step.on_failure == FailureAction.REPERCEIVE_AND_REPLAN
                    and self._replan_callback is not None
                    and record.replan_count < record.plan.max_replan_attempts
                ):
                    step_rec.state = StepState.FAILED
                    await self._publish_task_event("task.step_replan", record, step_id=step.step_id)
                    return "replan", ver.reason, result.first_motion_at

                step_rec.state = StepState.FAILED
                await self._publish_task_event("task.step_failed", record, step_id=step.step_id)
                return "failed", ver.reason, result.first_motion_at

        return "failed", step_rec.message or "Step exhausted attempts", None

    async def _attempt_replan(
        self,
        record: TaskRecord,
        ctrl: _ActiveTaskControl,
        failed_step: PlanStep,
        reason: str,
    ) -> bool:
        if self._replan_callback is None or record.replan_count >= record.plan.max_replan_attempts:
            return False

        record.state = TaskState.REPLANNING
        record.replan_count += 1
        record.updated_at = time.time()
        await self._publish_task_event("task.replanning", record, step_id=failed_step.step_id)
        await self._event_bus.publish(
            "task.replan_required",
            {
                "task_id": record.task_id,
                "plan_id": record.plan.plan_id,
                "revision": record.revision,
                "goal": record.goal,
                "failed_step": failed_step.step_id,
                "failed_skill_id": failed_step.skill_id,
                "reason": reason,
                "completed_steps": [
                    sid for sid, sr in record.steps.items() if sr.state == StepState.SUCCEEDED
                ],
                "replan_count": record.replan_count,
                "max_replan_attempts": record.plan.max_replan_attempts,
            },
            source="task_executor",
            priority=82,
        )

        try:
            new_plan = await self._replan_callback(record.model_copy(deep=True), failed_step, reason)
        except Exception as exc:
            logger.warning("Replan callback failed: %s", exc)
            return False

        if new_plan is None or not new_plan.steps:
            return False

        val = self._validator.validate(
            new_plan,
            registry=self._registry,
            world=self._world.snapshot(),
            safety=self._safety,
        )
        if not val.valid or val.sanitized_plan is None:
            record.validation_errors.extend(val.errors)
            return False

        record.revision += 1
        record.plan = val.sanitized_plan.model_copy(update={"revision": record.revision})
        record.steps = {
            s.step_id: StepExecutionRecord(
                step_id=s.step_id, title=s.title or s.step_id, skill_id=s.skill_id
            )
            for s in val.sanitized_plan.steps
        }
        record.state = TaskState.RUNNING
        record.updated_at = time.time()
        if self._metrics is not None:
            self._metrics.increment("replan_succeeded")
        await self._publish_task_event("task.replanned", record)
        return True

    async def _finalize_cancelled(self, record: TaskRecord, ctrl: _ActiveTaskControl) -> TaskRecord:
        if ctrl.uses_motion and self._safety.is_motion_blocked and self._safety.state in (
            SafetyState.SAFE_IDLE,
            SafetyState.SAFE_ACTIVE,
            SafetyState.WARNING,
        ):
            stop_ts = ctrl.stop_issued_at or self._robot.soft_stop()
            settling = await asyncio.to_thread(self._safety.wait_until_settled, stop_ts)
            if not settling.settled:
                ctrl.safety_preempted = True
                ctrl.safety_preempt_reason = settling.reason
                return await self._finalize_safety_preempted(record, ctrl)
            if self._metrics is not None and ctrl.cancel_requested_at is not None:
                self._metrics.observe_duration_ms("cancel_to_settled_ms", ctrl.cancel_requested_at)
            self._safety.unblock_motion()

        record.state = TaskState.CANCELLED
        record.finished_at = time.time()
        record.updated_at = time.time()
        await self._publish_task_event("task.cancelled", record)
        return record

    async def _finalize_safety_preempted(self, record: TaskRecord, ctrl: _ActiveTaskControl) -> TaskRecord:
        record.state = TaskState.PREEMPTED_BY_SAFETY
        record.failure_reason = ctrl.safety_preempt_reason or "Preempted by SafetySupervisor"
        record.finished_at = time.time()
        record.updated_at = time.time()
        for sr in record.steps.values():
            if sr.state in (StepState.PENDING, StepState.EXECUTING, StepState.ACQUIRING_LOCKS, StepState.PRECHECK):
                sr.state = StepState.ABORTED
        await self._publish_task_event("task.preempted_by_safety", record)
        return record

    def _resolve_params(
        self,
        params: dict[str, Any],
        step_outputs: dict[str, dict[str, Any]],
        blackboard: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return resolve_params(params, step_outputs, blackboard)

    def _sync_active_task_world(self, record: TaskRecord, *, current_step: str | None = None) -> None:
        self._world.set_active_task(
            ActiveTaskSummary(
                task_id=record.task_id,
                goal=record.goal,
                state=record.state.value,
                current_step_id=current_step,
                progress=record.progress,
            )
        )

    async def _publish_task_event(
        self, topic: str, record: TaskRecord, *, step_id: str | None = None
    ) -> None:
        step_title = ""
        step_skill_id = ""
        step_index: int | None = None
        if step_id is not None:
            sr = record.steps.get(step_id)
            if sr is not None:
                step_title = sr.title
                step_skill_id = sr.skill_id
            for idx, plan_step in enumerate(record.plan.steps, start=1):
                if plan_step.step_id == step_id:
                    step_index = idx
                    if not step_title:
                        step_title = plan_step.title
                    if not step_skill_id:
                        step_skill_id = plan_step.skill_id
                    break
        await self._event_bus.publish(
            topic,
            {
                "task_id": record.task_id,
                "goal": record.goal,
                "source": record.source,
                "state": record.state.value,
                "progress": record.progress,
                "step_id": step_id,
                "step_title": step_title,
                "step_skill_id": step_skill_id,
                "step_index": step_index,
                "total_steps": len(record.plan.steps),
                "failure_reason": record.failure_reason,
            },
            source="task_executor",
            priority=75,
        )

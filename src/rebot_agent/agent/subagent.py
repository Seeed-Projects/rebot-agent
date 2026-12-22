"""Layer-2 Execution Subagent Manager & Layer-1 Foreground Control Toolset.

Implements strict read/write separation for the Three-Layer Collaborative Architecture:
- Layer 1 (Foreground Conversational Agent) holds ONLY read-only status/memory tools plus
  `subagent_control(dispatch | status | steer | cancel)`.
- Layer 2 (Background Execution Subagent) runs in an isolated async task using the active
  pluggable Harness (`pydantic_ai` | `claude_code` | `codex` | `external_mcp`) with exclusive
  write access to all Robot MCP tools under `ControlLease` epoch fencing.
- Single-active invariant: at most one Execution Subagent may control the physical arm at any
  moment; replacing or cancelling always runs `interrupt -> soft_stop_all -> wait_until_settled`.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import time
from collections import deque
from typing import TYPE_CHECKING, Any

from pydantic_ai import RunContext
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool
from pydantic_core import SchemaValidator

from rebot_agent.agent.models import SubagentJob, SubagentState, SubagentStepTrace
from rebot_agent.executor.engine import TaskState
from rebot_agent.intent.schemas import ConversationTurn, PendingClarification

if TYPE_CHECKING:
    from rebot_agent.agent.gateway import AgentGateway

logger = logging.getLogger("rebot_agent.agent.subagent")

_PASSTHROUGH_VALIDATOR = SchemaValidator({"type": "any"})

_TOOL_LABELS: dict[str, str] = {
    "arm_control": "控制机械臂动作",
    "gripper_control": "控制并行夹爪",
    "pick_object": "抓取目标",
    "play_emotion": "播放肢体情绪动作",
    "interaction_control": "交互与声源转向",
    "camera_capture": "抓取实时摄像头画面",
    "vision_detect": "视觉目标/人脸检测",
    "vision_segment": "FastSAM 图像实例分割",
    "vision_inspect": "扫描并分析桌面环境",
    "track_visual_target": "启动实时视觉跟拍",
    "tracking_control": "调节实时视觉跟拍",
    "plan_execute": "提交多步骤任务计划",
    "skill_manage": "加载/运行技能工作流",
    "teach_skill": "控制机械臂拖动示教",
    "drag_mode": "控制机械臂自由拖拽/零重力模式",
    "landmark_manage": "技能空间地标打点与管理",
    "wait_for": "精准可取消等待",
    "replay_learned_skill": "回放已学习的本地技能",
    "robot_state": "查询机械臂与环境状态",
    "task_control": "查询/控制设备任务",
    "memory_manage": "读写长期记忆",
}


_NON_MOTION_SUBAGENT_TOOLS: frozenset[str] = frozenset(
    {"robot_state", "memory_manage", "camera_capture", "vision_detect", "vision_segment", "landmark_manage"}
)


def _step_invokes_robot_motion(step: SubagentStepTrace) -> bool:
    """Return True if a Subagent step may have started a physical robot motion task."""
    tname = step.tool_name
    if tname in _NON_MOTION_SUBAGENT_TOOLS:
        return False
    action = str((step.args or {}).get("action") or "").strip().lower()
    if tname == "tracking_control":
        # Lock-free live framing/distance/retarget/pause/resume/status NEVER launches a new arm task;
        # timing out during LLM reply generation after such an adjustment must NOT kill active tracking!
        return action == "stop"
    if tname == "task_control":
        return action not in ("status", "list")
    if tname == "skill_manage":
        return action == "run_workflow"
    if tname == "interaction_control":
        return action != "get_sound_direction"
    if tname == "teach_skill":
        return action != "status"
    if tname == "drag_mode":
        return action != "status"
    return True


def _should_soft_stop_on_timeout(job: SubagentJob) -> bool:
    """Decide whether a TIMED_OUT Subagent should issue soft_stop_all on the robot.

    Prevents a timed-out read-only or lock-free `tracking_control(adjust)` Subagent from
    accidentally cancelling an already-running persistent visual tracking session.
    """
    return any(_step_invokes_robot_motion(st) for st in job.steps)


def _summarize_tool_call(tool_name: str, args: dict[str, Any]) -> str:
    base = _TOOL_LABELS.get(tool_name, f"调用 {tool_name}")
    action = args.get("action")
    if action:
        detail = f"{base} ({action})"
    elif tool_name == "play_emotion" and args.get("emotion"):
        detail = f"{base} ({args['emotion']})"
    elif tool_name == "vision_detect" and args.get("query"):
        detail = f"{base} ({args['query']})"
    elif tool_name == "vision_segment":
        seg_hint = args.get("query") or args.get("mode")
        detail = f"{base} ({seg_hint})" if seg_hint else base
    elif tool_name == "pick_object" and args.get("dry_run"):
        detail = "视觉抓取试运行（无运动）"
    elif tool_name in ("track_visual_target", "pick_object") and args.get("target_query"):
        detail = f"{base} ({args['target_query']})"
    elif tool_name == "plan_execute" and args.get("goal"):
        detail = f"{base}：{str(args['goal'])[:24]}"
    else:
        detail = base
    return detail


def _sanitize_tool_result(result: dict[str, Any]) -> dict[str, Any]:
    """Keep structured metadata while stripping oversized binary/base64 payloads."""
    cleaned: dict[str, Any] = {}
    for k, v in result.items():
        if k in ("image_b64", "audio_b64", "raw_bytes"):
            continue
        if isinstance(v, str) and len(v) > 600:
            cleaned[k] = v[:597] + "..."
        elif isinstance(v, dict):
            sub: dict[str, Any] = {}
            for sk, sv in v.items():
                if sk in ("image_b64", "audio_b64", "raw_bytes"):
                    continue
                if isinstance(sv, str) and len(sv) > 400:
                    sub[sk] = sv[:397] + "..."
                else:
                    sub[sk] = sv
            cleaned[k] = sub
        else:
            cleaned[k] = v
    return cleaned


class SubagentManager:
    """Single-active background Execution Subagent manager owned by `AgentGateway`."""

    def __init__(self, gateway: AgentGateway) -> None:
        self._gateway = gateway
        self._lock = asyncio.Lock()
        self._active_job: SubagentJob | None = None
        self._active_task: asyncio.Task[None] | None = None
        self._history: deque[SubagentJob] = deque(maxlen=15)
        self._jobs_by_id: dict[str, SubagentJob] = {}
        self._job_events: dict[str, asyncio.Event] = {}
        self._steer_requested_job_id: str | None = None
        self._cancel_requested_job_id: str | None = None

    def active_job(self) -> SubagentJob | None:
        job = self._active_job
        if job is not None and job.is_active():
            return job.model_copy(deep=True)
        return None

    def get_job(self, job_id: str) -> SubagentJob | None:
        job = self._jobs_by_id.get(job_id)
        return job.model_copy(deep=True) if job is not None else None

    def recent_jobs(self, limit: int = 8) -> list[SubagentJob]:
        items: list[SubagentJob] = []
        if self._active_job is not None:
            items.append(self._active_job.model_copy(deep=True))
        for j in reversed(self._history):
            if self._active_job is not None and j.job_id == self._active_job.job_id:
                continue
            items.append(j.model_copy(deep=True))
            if len(items) >= limit:
                break
        return items

    def status_snapshot(self) -> dict[str, Any]:
        """Full snapshot for REST APIs, WebSocket telemetry, and Playground UI."""
        active = self.active_job()
        if active is not None:
            active.elapsed_sec = round(max(0.0, time.monotonic() - active.started_at_mono), 1)
        history = [
            j.model_dump()
            for j in reversed(self._history)
            if active is None or j.job_id != active.job_id
        ][:8]
        return {
            "has_active": active is not None,
            "active_job": active.model_dump() if active is not None else None,
            "recent_jobs": history,
        }

    def context_snapshot(self) -> dict[str, Any]:
        """Compact token-budgeted snapshot injected into Layer-1 ContextBuilder."""
        active = self.active_job()
        last_finished = self._history[-1].compact_summary_dict() if self._history else None
        return {
            "has_active": active is not None,
            "active_job": active.compact_summary_dict() if active is not None else None,
            "last_finished_job": last_finished,
        }

    async def _publish(self, topic: str, payload: dict[str, Any], *, priority: int = 60) -> None:
        bus = getattr(self._gateway, "_event_bus", None)
        if bus is not None:
            await bus.publish(topic, payload, source="subagent_manager", priority=priority)

    async def dispatch(
        self,
        *,
        goal: str,
        parent_session_id: str,
        channel: str = "web",
        utterance_id: str | None = None,
        doa_deg: int | None = None,
        auto_confirm: bool = False,
        wait_for_completion: bool = False,
        max_steps: int | None = None,
        timeout_sec: float | None = None,
        replace_active: bool = True,
    ) -> dict[str, Any]:
        """Dispatch a robot execution goal to the single-active Layer-2 Execution Subagent."""
        clean_goal = goal.strip()
        if not clean_goal:
            return {"ok": False, "status": "error", "message": "缺少需要执行的任务目标 (goal)。"}

        cfg = self._gateway.config
        eff_max_steps = max(1, min(60, int(max_steps or cfg.subagent_default_max_steps)))
        eff_timeout = max(10.0, min(600.0, float(timeout_sec or cfg.subagent_default_timeout_sec)))

        replaced_id: str | None = None
        async with self._lock:
            if self._active_job is not None and self._active_job.is_active():
                if not replace_active:
                    cur = self._active_job.compact_summary_dict()
                    return {
                        "ok": False,
                        "status": "busy",
                        "message": f"后台正在执行任务「{self._active_job.goal}」（{self._active_job.current_phase}）。",
                        "active_job": cur,
                    }
                replaced_id = self._active_job.job_id
                await self._cancel_locked(
                    reason=f"被新任务替换: {clean_goal}",
                    stop_robot=True,
                )

            job = SubagentJob(
                parent_session_id=parent_session_id,
                harness_id=self._gateway.active_harness_id,
                goal=clean_goal,
                channel=channel,
                state=SubagentState.STARTING,
                current_phase="正在启动后台机械臂执行器...",
                max_steps=eff_max_steps,
                timeout_sec=eff_timeout,
            )
            job.worker_session_id = f"sub_{job.job_id}"
            done_ev = asyncio.Event()
            self._active_job = job
            self._jobs_by_id[job.job_id] = job
            self._job_events[job.job_id] = done_ev
            self._steer_requested_job_id = None
            self._cancel_requested_job_id = None

            # Run Layer-2 Subagent in a fresh ContextVar context so it NEVER inherits
            # Layer-1 Foreground Agent's short `pydantic_ai.run_deadline` (e.g. 20s)
            # when dispatched from inside ForegroundSubagentToolset.call_tool().
            self._active_task = asyncio.create_task(
                self._run_job(
                    job,
                    utterance_id=utterance_id,
                    doa_deg=doa_deg,
                    auto_confirm=auto_confirm,
                    wait_for_completion=wait_for_completion,
                ),
                name=f"subagent-{job.job_id}",
                context=contextvars.Context(),
            )

        await self._publish(
            "agent.subagent_started",
            {
                "job_id": job.job_id,
                "parent_session_id": parent_session_id,
                "harness_id": job.harness_id,
                "goal": job.goal,
                "max_steps": job.max_steps,
                "timeout_sec": job.timeout_sec,
                "replaced_job_id": replaced_id,
                "job": job.model_dump(),
            },
            priority=70,
        )

        # In zero-API-key deterministic simulation mode, the worker finishes submitting its
        # non-blocking TaskExecutor plan (or confirmation/clarification) in ~2ms; wait briefly so
        # callers immediately receive `task_id` / `needs_confirmation` / `needs_clarification`.
        if not wait_for_completion and self._gateway.is_worker_simulation_mode():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(done_ev.wait(), timeout=2.5)

        cur_job = self._jobs_by_id.get(job.job_id, job)
        return {
            "ok": True,
            "status": cur_job.state.value.lower() if cur_job.is_terminal() else "accepted",
            "job_id": cur_job.job_id,
            "harness_id": cur_job.harness_id,
            "replaced_job_id": replaced_id,
            "task_id": cur_job.active_robot_task_id,
            "needs_confirmation": cur_job.needs_confirmation,
            "confirmation_prompt": cur_job.confirmation_prompt,
            "needs_clarification": cur_job.needs_clarification,
            "final_summary": cur_job.final_summary,
            "message": (
                cur_job.final_summary
                if cur_job.is_terminal() and cur_job.final_summary
                else (
                    f"已停稳上一个任务，现在开始：{cur_job.goal}。"
                    if replaced_id
                    else f"好的，已经开始执行：{cur_job.goal}。"
                )
            ),
            "job": cur_job.compact_summary_dict(),
        }

    async def wait_for_job(self, job_id: str, *, timeout: float | None = None) -> SubagentJob | None:
        ev = self._job_events.get(job_id)
        if ev is not None:
            if timeout is not None:
                await asyncio.wait_for(ev.wait(), timeout=timeout)
            else:
                await ev.wait()
        return self.get_job(job_id)

    async def steer(self, hint: str, *, job_id: str | None = None) -> dict[str, Any]:
        """Inject a human-in-the-loop steering hint into the currently running Subagent."""
        clean_hint = hint.strip()
        if not clean_hint:
            return {"ok": False, "status": "error", "message": "纠偏提示内容为空。"}

        async with self._lock:
            job = self._active_job
            if job is None or not job.is_active():
                return {"ok": False, "status": "idle", "message": "当前没有正在运行的后台执行任务。"}
            if job_id and job.job_id != job_id:
                return {"ok": False, "status": "not_found", "message": f"后台任务 '{job_id}' 已结束或不存在。"}

            job.pending_hints.append(clean_hint)
            job.state = SubagentState.STEERING
            job.current_phase = f"收到用户纠偏提示，正在调整：{clean_hint}"
            job.updated_at_wall = time.time()
            self._steer_requested_job_id = job.job_id

            adapter = self._gateway.registry.get(job.harness_id)
            if adapter is not None:
                with contextlib.suppress(Exception):
                    await adapter.interrupt(job.worker_session_id)

        await self._publish(
            "agent.subagent_progress",
            {
                "job_id": job.job_id,
                "parent_session_id": job.parent_session_id,
                "state": job.state.value,
                "step_count": job.step_count,
                "current_phase": job.current_phase,
                "hint": clean_hint,
                "job": job.model_dump(),
            },
            priority=65,
        )
        return {
            "ok": True,
            "status": "steering",
            "job_id": job.job_id,
            "message": f"收到提示「{clean_hint}」，下一步马上调整。",
            "job": job.compact_summary_dict(),
        }

    async def cancel(
        self,
        *,
        job_id: str | None = None,
        reason: str = "用户主动取消",
        stop_robot: bool = True,
    ) -> dict[str, Any]:
        """Atomically cancel active Subagent + interrupt adapter + settle robot motion."""
        async with self._lock:
            if self._active_job is None or not self._active_job.is_active():
                stopped_ids: list[str] = []
                if stop_robot:
                    stop_res = await self._gateway.trigger_local_soft_stop(reason=reason)
                    stopped_ids = list(stop_res.get("stopped_task_ids") or [])
                return {
                    "ok": True,
                    "cancelled": False,
                    "stopped_task_ids": stopped_ids,
                    "message": (
                        f"已停止当前 {len(stopped_ids)} 个运行中的设备任务并完成停稳确认。"
                        if stopped_ids
                        else "当前没有正在运行的后台任务。"
                    ),
                }
            if job_id and self._active_job.job_id != job_id:
                return {"ok": False, "cancelled": False, "message": f"后台任务 '{job_id}' 未在运行。"}

            cancelled_job, stopped_ids = await self._cancel_locked(reason=reason, stop_robot=stop_robot)
            return {
                "ok": True,
                "cancelled": True,
                "job_id": cancelled_job.job_id,
                "stopped_task_ids": stopped_ids,
                "message": f"已中止「{cancelled_job.goal}」，机械臂已停稳。",
                "job": cancelled_job.compact_summary_dict(),
            }

    async def _cancel_locked(
        self,
        *,
        reason: str,
        stop_robot: bool,
    ) -> tuple[SubagentJob, list[str]]:
        assert self._active_job is not None
        job = self._active_job
        task = self._active_task

        self._cancel_requested_job_id = job.job_id
        self._steer_requested_job_id = None
        job.state = SubagentState.CANCELLING
        job.current_phase = f"正在中止并停稳机械臂：{reason}"
        job.updated_at_wall = time.time()

        await self._publish(
            "agent.subagent_progress",
            {
                "job_id": job.job_id,
                "parent_session_id": job.parent_session_id,
                "state": job.state.value,
                "step_count": job.step_count,
                "current_phase": job.current_phase,
                "job": job.model_dump(),
            },
            priority=80,
        )

        # 1. Interrupt adapter (kills in-flight LLM request / CLI subprocess immediately)
        adapter = self._gateway.registry.get(job.harness_id)
        if adapter is not None:
            with contextlib.suppress(Exception):
                await adapter.interrupt(job.worker_session_id)

        # 2. Cancel & await worker coroutine cleanly
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(task), timeout=3.0)

        # 3. Hard Invariant #5: settle physical arm motion via SafetySupervisor + TaskExecutor
        stopped_ids: list[str] = []
        if stop_robot:
            stop_res = await self._gateway.trigger_local_soft_stop(reason=reason)
            stopped_ids = list(stop_res.get("stopped_task_ids") or [])

        # 4. Finalize job record & release single-writer slot
        now_w = time.time()
        job.state = SubagentState.CANCELLED
        job.error = reason
        job.final_summary = f"任务「{job.goal}」已中止（{reason}）。"
        job.current_phase = "已中止并停稳"
        job.finished_at_wall = now_w
        job.updated_at_wall = now_w
        job.elapsed_sec = round(max(0.0, time.monotonic() - job.started_at_mono), 2)

        self._archive_job(job)
        if self._active_job is job:
            self._active_job = None
            self._active_task = None

        ev = self._job_events.get(job.job_id)
        if ev is not None:
            ev.set()

        await self._publish(
            "agent.subagent_cancelled",
            {
                "job_id": job.job_id,
                "parent_session_id": job.parent_session_id,
                "harness_id": job.harness_id,
                "goal": job.goal,
                "reason": reason,
                "stopped_task_ids": stopped_ids,
                "job": job.model_dump(),
            },
            priority=80,
        )
        return job, stopped_ids

    def _archive_job(self, job: SubagentJob) -> None:
        if not any(existing.job_id == job.job_id for existing in self._history):
            self._history.append(job)

    def _build_steering_prompt(self, job: SubagentJob) -> str:
        steps_lines = [
            f"- 第 {s.seq} 步 `{s.tool_name}` ({s.status}): {s.summary}"
            for s in job.steps[-6:]
        ]
        hints_lines = [f"- {h}" for h in job.pending_hints[-4:]]
        return "\n".join(
            [
                f"继续执行原任务目标：{job.goal}",
                "",
                "已完成的步骤记录（请勿重复已完成的有效步骤）：",
                *(steps_lines or ["- （暂无已完成步骤）"]),
                "",
                "用户刚刚在执行过程中补充了以下实时纠偏提示，请立即采纳并据此调整后续动作：",
                *hints_lines,
            ]
        )

    async def _run_job(
        self,
        job: SubagentJob,
        *,
        utterance_id: str | None = None,
        doa_deg: int | None = None,
        auto_confirm: bool = False,
        wait_for_completion: bool = False,
    ) -> None:
        done_ev = self._job_events[job.job_id]
        deadline_mono = job.started_at_mono + job.timeout_sec
        is_continuation = False
        reply_parts: list[str] = []
        adapter_meta: dict[str, Any] = {}
        error_msg = ""

        try:
            while True:
                if self._cancel_requested_job_id == job.job_id:
                    return

                remaining_timeout = deadline_mono - time.monotonic()
                remaining_steps = job.max_steps - job.step_count
                if remaining_timeout <= 0.5 or remaining_steps <= 0:
                    job.state = SubagentState.TIMED_OUT
                    job.error = (
                        f"后台执行超时（超过 {job.timeout_sec:.0f}s）"
                        if remaining_timeout <= 0.5
                        else f"达到最大执行步数上限（{job.max_steps} 步）"
                    )
                    job.current_phase = job.error
                    job.final_summary = f"任务「{job.goal}」已自动停止：{job.error}。"
                    break

                if not self._gateway.active_mcp_token:
                    await self._gateway._acquire_lease_for_active_harness(reason="subagent_bootstrap")

                adapter = self._gateway.registry.get(job.harness_id)
                if adapter is None:
                    raise RuntimeError(f"未找到执行 Harness '{job.harness_id}'。")
                profile = self._gateway._get_profile(job.harness_id)

                worker_text = self._build_steering_prompt(job) if is_continuation else job.goal
                context = await self._gateway._context_builder.build(
                    session_id=job.worker_session_id,
                    user_text=worker_text,
                    channel=job.channel,
                    utterance_id=utterance_id,
                    doa_deg=doa_deg,
                    loaded_skills=self._gateway._loaded_skills_by_session.get(job.parent_session_id, []),
                    exclude_latest_user_turn=True,
                    role="subagent",
                )

                job.state = SubagentState.RUNNING
                if not is_continuation:
                    job.current_phase = f"正在规划并执行：{job.goal}"
                job.updated_at_wall = time.time()
                await self._publish(
                    "agent.subagent_progress",
                    {
                        "job_id": job.job_id,
                        "parent_session_id": job.parent_session_id,
                        "state": job.state.value,
                        "step_count": job.step_count,
                        "current_phase": job.current_phase,
                        "job": job.model_dump(),
                    },
                )

                reply_parts = []
                error_msg = ""
                steered_mid_stream = False

                try:
                    async for ev in adapter.stream_turn(
                        session_id=job.worker_session_id,
                        context=context,
                        profile=profile,
                        mcp_url=self._gateway.current_mcp_url(),
                        mcp_token=self._gateway.active_mcp_token,
                        wait_for_completion=wait_for_completion,
                        auto_confirm=auto_confirm,
                        max_steps=remaining_steps,
                        timeout_sec=remaining_timeout,
                        capability_preference="planning",
                    ):
                        if self._cancel_requested_job_id == job.job_id:
                            return
                        if self._steer_requested_job_id == job.job_id:
                            steered_mid_stream = True
                            break

                        if ev.event_type == "text_delta" and ev.text:
                            reply_parts.append(ev.text)
                        elif ev.event_type == "tool_call" and ev.tool_name:
                            job.step_count += 1
                            summary = _summarize_tool_call(ev.tool_name, ev.tool_args)
                            step = SubagentStepTrace(
                                seq=job.step_count,
                                tool_call_id=str(ev.tool_call_id or ""),
                                tool_name=ev.tool_name,
                                args=dict(ev.tool_args or {}),
                                summary=summary,
                                status="running",
                            )
                            job.steps.append(step)
                            job.current_phase = f"第 {job.step_count} 步：{summary}"
                            job.updated_at_wall = time.time()
                            job.elapsed_sec = round(max(0.0, time.monotonic() - job.started_at_mono), 1)
                            if ev.tool_name == "plan_execute" or (
                                ev.tool_name == "skill_manage"
                                and str((ev.tool_args or {}).get("action") or "") == "run_workflow"
                            ):
                                job.control_mode = "plan_and_execute"
                            await self._publish(
                                "agent.subagent_progress",
                                {
                                    "job_id": job.job_id,
                                    "parent_session_id": job.parent_session_id,
                                    "state": job.state.value,
                                    "step_count": job.step_count,
                                    "current_phase": job.current_phase,
                                    "last_tool": ev.tool_name,
                                    "job": job.model_dump(),
                                },
                            )
                        elif ev.event_type == "tool_result":
                            res_dict = dict(ev.tool_result or {})
                            sanitized = _sanitize_tool_result(res_dict)
                            matched: SubagentStepTrace | None = None
                            for st in reversed(job.steps):
                                if (ev.tool_call_id and st.tool_call_id == ev.tool_call_id) or st.result is None:
                                    matched = st
                                    break
                            if matched is not None:
                                now_w = time.time()
                                matched.result = sanitized
                                matched.finished_at = now_w
                                matched.duration_ms = round(max(0.0, (now_w - matched.started_at) * 1000.0), 1)
                                matched.status = "success" if res_dict.get("ok", True) else "failed"
                                msg_snippet = str(res_dict.get("message") or "").strip()
                                if msg_snippet:
                                    matched.summary = msg_snippet[:80]
                                    job.current_phase = f"第 {matched.seq} 步完成：{msg_snippet[:60]}"
                            if (
                                ev.tool_name == "skill_manage"
                                and matched is not None
                                and str(matched.args.get("action") or "") == "load"
                                and res_dict.get("ok")
                            ):
                                sname = str((res_dict.get("data") or {}).get("name") or "")
                                loaded = self._gateway._loaded_skills_by_session[job.parent_session_id]
                                if sname and sname not in loaded:
                                    loaded.append(sname)
                            if res_dict.get("task_id"):
                                job.active_robot_task_id = str(res_dict["task_id"])
                            if res_dict.get("status") == "awaiting_confirmation":
                                job.needs_confirmation = True
                                job.confirmation_prompt = str(
                                    res_dict.get("confirmation_prompt") or res_dict.get("message") or ""
                                )
                            job.updated_at_wall = time.time()
                            job.elapsed_sec = round(max(0.0, time.monotonic() - job.started_at_mono), 1)
                            await self._publish(
                                "agent.subagent_progress",
                                {
                                    "job_id": job.job_id,
                                    "parent_session_id": job.parent_session_id,
                                    "state": job.state.value,
                                    "step_count": job.step_count,
                                    "current_phase": job.current_phase,
                                    "last_tool": ev.tool_name or (matched.tool_name if matched else ""),
                                    "job": job.model_dump(),
                                },
                            )
                        elif ev.event_type == "turn_complete":
                            adapter_meta = dict(ev.metadata or {})
                            if ev.text and not reply_parts:
                                reply_parts.append(ev.text)
                        elif ev.event_type == "error":
                            error_msg = ev.text or str((ev.metadata or {}).get("error") or "执行异常")
                            adapter_meta = dict(ev.metadata or {})
                except asyncio.CancelledError:
                    if self._steer_requested_job_id == job.job_id and self._cancel_requested_job_id != job.job_id:
                        steered_mid_stream = True
                    else:
                        raise

                if steered_mid_stream or self._steer_requested_job_id == job.job_id:
                    self._steer_requested_job_id = None
                    is_continuation = True
                    continue

                # Post-run finalization
                job.adapter_meta = adapter_meta
                if error_msg and not reply_parts:
                    is_timeout = "超时" in error_msg or "request_limit" in error_msg or "timeout" in error_msg.lower()
                    job.state = SubagentState.TIMED_OUT if is_timeout else SubagentState.FAILED
                    job.error = error_msg
                    job.final_summary = error_msg
                    job.current_phase = "执行超时" if is_timeout else "执行失败"
                else:
                    if job.needs_confirmation and auto_confirm and job.active_robot_task_id:
                        job.needs_confirmation = False
                        await self._gateway._confirm_pending_task(
                            job.active_robot_task_id,
                            approved=True,
                            wait_for_completion=wait_for_completion,
                        )

                    task_dump: dict[str, Any] | None = None
                    if job.active_robot_task_id:
                        task_dump = await self._gateway._fetch_task_snapshot(
                            job.active_robot_task_id,
                            wait_for_completion=wait_for_completion and not job.needs_confirmation,
                        )
                        if (
                            task_dump
                            and task_dump.get("state") == TaskState.AWAITING_CONFIRM.value
                            and not auto_confirm
                        ):
                            job.needs_confirmation = True
                            job.confirmation_prompt = str(
                                task_dump.get("confirmation_prompt") or job.confirmation_prompt
                            )

                    final_text = "".join(reply_parts).strip()
                    if job.needs_confirmation and job.active_robot_task_id:
                        self._gateway._conversations.set_pending(
                            job.parent_session_id,
                            PendingClarification(
                                original_text=job.goal,
                                missing_slot="confirm_task",
                                task_id=job.active_robot_task_id,
                            ),
                        )
                        if not final_text:
                            final_text = (
                                job.confirmation_prompt
                                or "该操作包含高风险步骤，请回复“确认”继续或“取消”中止。"
                            )
                    elif "哪件物品" in final_text and not job.active_robot_task_id:
                        job.needs_clarification = True
                        self._gateway._conversations.set_pending(
                            job.parent_session_id,
                            PendingClarification(
                                original_text=job.goal,
                                missing_slot="target_object",
                                partial_intent={},
                            ),
                        )

                    if not final_text and task_dump is not None:
                        final_text = f"任务“{task_dump.get('goal', job.goal)}”状态：{task_dump.get('state')}。"
                    elif not final_text:
                        final_text = f"已完成任务：{job.goal}。"

                    job.final_summary = final_text
                    job.state = SubagentState.SUCCEEDED
                    job.current_phase = "已完成"
                break
        except asyncio.CancelledError:
            if self._cancel_requested_job_id != job.job_id:
                now_w = time.time()
                job.state = SubagentState.CANCELLED
                job.current_phase = "已中止"
                job.finished_at_wall = now_w
                job.updated_at_wall = now_w
                job.elapsed_sec = round(max(0.0, time.monotonic() - job.started_at_mono), 2)
                self._archive_job(job)
                if self._active_job is job:
                    self._active_job = None
                    self._active_task = None
                done_ev.set()
            raise
        except Exception as exc:
            logger.exception("Subagent job '%s' failed unexpectedly", job.job_id)
            job.state = SubagentState.FAILED
            job.error = str(exc) or type(exc).__name__
            job.final_summary = f"后台任务执行出错：{job.error}"
            job.current_phase = "执行异常"

        if self._cancel_requested_job_id == job.job_id:
            return

        # Settle arm if timed out while THIS Subagent may have started a physical motion task.
        # Do NOT kill an unrelated already-running persistent tracking session when a pure
        # read-only or lock-free `tracking_control(adjust)` Subagent times out!
        if job.state == SubagentState.TIMED_OUT and _should_soft_stop_on_timeout(job):
            with contextlib.suppress(Exception):
                await self._gateway.trigger_local_soft_stop(reason=job.error or "Subagent timed out")

        now_w = time.time()
        job.finished_at_wall = now_w
        job.updated_at_wall = now_w
        job.elapsed_sec = round(max(0.0, time.monotonic() - job.started_at_mono), 2)

        async with self._lock:
            self._archive_job(job)
            if self._active_job is job:
                self._active_job = None
                self._active_task = None

        # Determine whether a non-waited Robot TaskExecutor task is still running in the background
        has_running_robot_task = False
        if job.active_robot_task_id and self._gateway._robot_runtime is not None:
            rec = self._gateway._robot_runtime.executor.get_task(job.active_robot_task_id)
            if rec is not None and rec.state in (
                TaskState.PENDING,
                TaskState.VALIDATING,
                TaskState.RUNNING,
                TaskState.PAUSED,
                TaskState.REPLANNING,
            ):
                has_running_robot_task = True

        # For asynchronous real-LLM runs, persist the Subagent summary into parent conversation history
        # so Layer 1 naturally remembers the outcome in follow-up turns.
        if (
            not wait_for_completion
            and not self._gateway.is_worker_simulation_mode()
            and job.final_summary
        ):
            self._gateway._conversations.add_turn(
                job.parent_session_id,
                ConversationTurn(
                    role="assistant",
                    text=job.final_summary,
                    modality=job.channel,
                    intent_type="SUBAGENT_RESULT",
                    task_id=job.active_robot_task_id,
                ),
            )

        topic = (
            "agent.subagent_completed"
            if job.state == SubagentState.SUCCEEDED
            else "agent.subagent_failed"
        )
        await self._publish(
            topic,
            {
                "job_id": job.job_id,
                "parent_session_id": job.parent_session_id,
                "harness_id": job.harness_id,
                "goal": job.goal,
                "state": job.state.value,
                "final_summary": job.final_summary,
                "error": job.error,
                "elapsed_sec": job.elapsed_sec,
                "active_robot_task_id": job.active_robot_task_id,
                "has_running_robot_task": has_running_robot_task,
                "waited_inline": wait_for_completion,
                "is_real_llm": bool(job.adapter_meta.get("is_real_llm")),
                "job": job.model_dump(),
            },
            priority=75,
        )
        done_ev.set()


class ForegroundSubagentToolset(AbstractToolset[Any]):
    """Local toolset injected ONLY into Layer-1 Foreground Agent (`PydanticAIAdapter`).

    Keeps `robot_runtime/` and `mcp_server/` strictly decoupled from `agent/` while giving
    Layer 1 clean dispatch / status / steer / cancel control over Layer 2.
    """

    def __init__(
        self,
        manager: SubagentManager,
        *,
        parent_session_id: str,
        channel: str,
        utterance_id: str | None = None,
        doa_deg: int | None = None,
        auto_confirm: bool = False,
        wait_for_completion: bool = False,
        tracker: dict[str, Any] | None = None,
    ) -> None:
        self._manager = manager
        self._parent_session_id = parent_session_id
        self._channel = channel
        self._utterance_id = utterance_id
        self._doa_deg = doa_deg
        self._auto_confirm = auto_confirm
        self._wait_for_completion = wait_for_completion
        self._tracker = tracker if tracker is not None else {}

    @property
    def id(self) -> str:
        return "rebot-foreground-subagent"

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["dispatch", "status", "steer", "cancel"],
                    "description": (
                        "dispatch: 派发机械臂动作或视觉作业给后台执行 Subagent；"
                        "status: 查询当前后台执行进度与最近步骤；"
                        "steer: 向运行中的后台任务注入实时纠偏提示；"
                        "cancel: 中止当前后台任务并停稳机械臂。"
                    ),
                },
                "goal": {
                    "type": "string",
                    "description": "action=dispatch 时必填，完整清晰的自然语言任务目标。",
                },
                "hint": {
                    "type": "string",
                    "description": "action=steer 时必填，用户的实时纠偏或补充指令。",
                },
                "max_steps": {
                    "type": "integer",
                    "description": "可选，后台 Subagent 最大执行步数预算（默认 20）。",
                },
                "replace_active": {
                    "type": "boolean",
                    "default": True,
                    "description": "action=dispatch 时，若后台已有运行中任务，是否自动中止停稳并替换为新任务（默认 true）。",
                },
                "reason": {
                    "type": "string",
                    "description": "action=cancel 时的取消原因说明。",
                },
            },
            "required": ["action"],
        }
        tool_def = ToolDefinition(
            name="subagent_control",
            description=(
                "统一管理后台机械臂执行器 (Layer-2 Subagent)。"
                "所有涉及机械臂运动、夹爪开合、情绪动作、摄像头看图/检测/跟拍、桌面整理或抓取的任务，"
                "必须通过 action='dispatch' 交给后台执行；执行中可随时调用 action='status' 查进度、"
                "action='steer' 注入纠偏提示，或 action='cancel' 立即中止停稳。"
            ),
            parameters_json_schema=schema,
        )
        return {
            "subagent_control": ToolsetTool(
                toolset=self,
                tool_def=tool_def,
                max_retries=0,
                args_validator=_PASSTHROUGH_VALIDATOR,
            )
        }

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
    ) -> Any:
        action = str((tool_args or {}).get("action") or "status").strip().lower()
        if action == "dispatch":
            goal = str(tool_args.get("goal") or "").strip()
            replace_active = bool(tool_args.get("replace_active", True))
            max_steps = tool_args.get("max_steps")
            res = await self._manager.dispatch(
                goal=goal,
                parent_session_id=self._parent_session_id,
                channel=self._channel,
                utterance_id=self._utterance_id,
                doa_deg=self._doa_deg,
                auto_confirm=self._auto_confirm,
                wait_for_completion=self._wait_for_completion,
                max_steps=int(max_steps) if max_steps is not None else None,
                replace_active=replace_active,
            )
            if res.get("job_id"):
                self._tracker["dispatched_job_id"] = res["job_id"]
                self._tracker["dispatch_result"] = res
            return res

        if action == "steer":
            hint = str(tool_args.get("hint") or tool_args.get("goal") or "").strip()
            return await self._manager.steer(hint)

        if action == "cancel":
            reason = str(tool_args.get("reason") or "用户语音/对话取消").strip()
            return await self._manager.cancel(reason=reason, stop_robot=True)

        # action == "status"
        snap = self._manager.context_snapshot()
        return {"ok": True, "status": "success", "data": snap}


class ForegroundTeachToolset(AbstractToolset[Any]):
    """Scoped teaching toolset injected ONLY into Layer-1 Foreground Agent (`PydanticAIAdapter`).

    Permits synchronous start/control/finish of kinesthetic gravity-compensation teaching
    (which locks out autonomous motion via `SafetySupervisor.enter_teach_mode`), without
    ever exposing arbitrary arm motion write tools to Layer 1.
    """

    def __init__(self, gateway: AgentGateway, *, session_id: str, tracker: dict[str, Any] | None = None) -> None:
        self._gateway = gateway
        self._session_id = session_id
        self._tracker = tracker if tracker is not None else {}

    @property
    def id(self) -> str:
        return "rebot-foreground-teach"

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "start",
                        "status",
                        "gripper",
                        "mark_step",
                        "mark_anchor",
                        "mark_landmark",
                        "stage_approach",
                        "begin_tool_step",
                        "end_tool_step",
                        "insert_tool_step",
                        "add_wait",
                        "pause",
                        "resume",
                        "finish",
                        "cancel",
                        "optimize",
                        "refine",
                        "re_teach_segment",
                        "rollback_refine",
                    ],
                    "description": (
                        "start: 进入重力补偿示教模式（可选 teach_mode='auto'|'waypoint'）；status: 查询示教进度；"
                        "gripper: 示教期间开合夹爪（保压防掉落）；mark_step: 标记当前步骤；"
                        "mark_anchor: 记录 L2 视觉锚点；mark_landmark: 记录归属本技能的 6-DoF 空间地标；"
                        "stage_approach: 暂存双点无碰撞进出预备位；"
                        "begin_tool_step / end_tool_step: 方式2手拖占位自动裁剪（占位区间帧替换为声明式 Tool）；"
                        "insert_tool_step: 零跨度插入 Tool 步骤；add_wait: 插入参数化等待段；"
                        "pause/resume: 暂停锁稳或继续拖动；finish: 结束示教并编译保存；cancel: 放弃；"
                        "optimize / refine / re_teach_segment / rollback_refine: 优化与微调已学技能。"
                    ),
                },
                "goal": {"type": "string", "description": "[start] 要学习的动作目标名，如「泡咖啡」。"},
                "teach_mode": {
                    "type": "string",
                    "enum": ["auto", "trajectory", "waypoint"],
                    "description": "[start] 示教模式：auto（默认统一入口）| waypoint（纯打点+Tool 编排，不录废轨迹）。",
                },
                "compile_mode": {
                    "type": "string",
                    "enum": ["auto", "trajectory", "waypoint"],
                    "description": "[finish] 可选在保存时覆盖编译模式。",
                },
                "skill_name": {"type": "string", "description": "[start/finish/optimize/refine/re_teach_segment/rollback_refine] 技能英文 slug。"},
                "landmark_name": {"type": "string", "description": "[mark_landmark] 地标名称，如「咖啡机出水口」。"},
                "landmark_kind": {
                    "type": "string",
                    "enum": ["pose", "place_zone", "recess_target", "press_target", "grasp_point", "waypoint"],
                },
                "landmark_phase": {
                    "type": "string",
                    "enum": ["approach_then_target", "target", "approach", "retract"],
                },
                "tool_name": {"type": "string", "description": "[begin_tool_step/insert_tool_step] Tool/Skill 名（如 'pick_object'）。"},
                "tool_params": {"type": "object", "description": "[begin_tool_step/insert_tool_step] Tool 默认参数。"},
                "param_bindings": {"type": "object", "description": "[begin_tool_step/insert_tool_step] 参数模板映射。"},
                "gripper_action": {
                    "type": "string",
                    "enum": ["open", "close", "half", "set", "release"],
                    "description": "[gripper] 夹爪动作：open/close/half/set/release（释放手掰柔顺态）。",
                },
                "open_ratio": {"type": "number", "description": "[gripper] action='set' 时的开合比例 0..1。"},
                "step_label": {"type": "string", "description": "[mark_step/mark_anchor/add_wait/gripper] 步骤语义标注。"},
                "target_query": {"type": "string", "description": "[mark_anchor/refine] L2 视觉锚点目标物体名。"},
                "wait_sec": {"type": "number", "description": "[add_wait] 等待秒数。"},
                "overwrite": {"type": "boolean", "default": True, "description": "[finish] 同名技能是否覆盖更新。"},
                "segment_id": {"type": "string", "description": "[optimize/refine/re_teach_segment] 步骤段 ID、序号或中文名。"},
                "optimize_mode": {"type": "string", "enum": ["simplify_transit", "direct_transit", "smooth_all"]},
                "drop_short_waits_sec": {"type": "number", "description": "[optimize] 可选删减短于该秒数的误录停顿。"},
                "offset_xyz_m": {"type": "array", "items": {"type": "number"}, "description": "[refine] [dx,dy,dz] 米制增量偏置。"},
                "offset_yaw_deg": {"type": "number", "description": "[refine] 偏航角增量（度）。"},
                "speed_scale": {"type": "number", "description": "[refine] 单段或全局回放速度倍率 0.1..1.0。"},
                "apply_speed_globally": {"type": "boolean", "description": "[refine] 是否应用为默认全局速度。"},
                "wait_overrides": {"type": "object", "description": "[refine] 更新等待段时长字典。"},
                "visual_alignment_mode": {"type": "string", "enum": ["auto", "required", "off"]},
                "verify_mode": {"type": "string", "enum": ["auto", "proprioceptive", "vlm", "off"]},
                "trigger_phrases": {"type": "array", "items": {"type": "string"}, "description": "[finish/refine] 触发语列表。"},
                "delete_segment_id": {"type": "string", "description": "[refine] 删除指定多余步骤段。"},
                "revision_id": {"type": "string", "description": "[rollback_refine] 指定回滚版本号（可选）。"},
            },
            "required": ["action"],
        }
        tool_def = ToolDefinition(
            name="teach_control",
            description=(
                "控制机械臂重力补偿拖动示教流程（进入示教、控夹爪、步骤标注、加等待、保存为本地 skill 或取消）。"
                "当用户要求打开示教功能或正在示教过程中时调用。"
            ),
            parameters_json_schema=schema,
        )
        drag_schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "enter",
                        "exit",
                        "pause",
                        "resume",
                        "set_payload",
                        "weigh_payload",
                        "clear_payload",
                        "release_gripper",
                        "status",
                    ],
                    "description": (
                        "自由拖拽/零重力模式（无超时限制，不录制技能，支持带重物补偿）："
                        "enter（进入零重力自由拖拽；带重物时传 payload_kg 或 auto_weigh=true，自动保持夹爪夹紧）| "
                        "exit（安全退出并清零负载补偿）| pause（原地锁稳暂停）| resume（恢复零重力拖拽）| "
                        "weigh_payload（松手 0.5s 自动称重并补偿）| set_payload（手动设 payload_kg 负载）| "
                        "clear_payload（清零负载补偿）| release_gripper（仅释放夹爪为无阻力手掰态，非电动张开；"
                        "电动打开/张开/关闭夹爪应使用 gripper_control）| status（查状态）。"
                    ),
                },
                "park_first": {
                    "type": "boolean",
                    "default": True,
                    "description": "[enter] 进入前是否先回停靠位 park（默认 true）。",
                },
                "payload_kg": {
                    "type": "number",
                    "description": "[enter/set_payload] 夹爪所携重物重量（kg，0.0~1.20，保守防上飘补偿，松爪自动清零）。",
                },
                "auto_weigh": {
                    "type": "boolean",
                    "default": False,
                    "description": "[enter] 是否启用 0.5s 静止自动称重补偿重物。",
                },
                "keep_gripper_locked": {
                    "type": "boolean",
                    "description": "[enter] 是否保持夹爪夹紧防掉重物（夹持物体或带负载时默认 true）。",
                },
                "kp": {"type": "number", "description": "[enter] 可选柔顺刚度 kp。"},
                "kd": {"type": "number", "description": "[enter] 可选柔顺阻尼 kd。"},
            },
            "required": ["action"],
        }
        drag_def = ToolDefinition(
            name="drag_mode",
            description=(
                "控制机械臂进入、暂停、恢复或退出自由拖拽/零重力模式（MIT 重力补偿），"
                "无超时时间限制且不录制技能。当用户只想手动拖动/摆姿或开启零重力模式（而非录制示教技能）时调用。"
            ),
            parameters_json_schema=drag_schema,
        )
        return {
            "teach_control": ToolsetTool(
                toolset=self,
                tool_def=tool_def,
                max_retries=0,
                args_validator=_PASSTHROUGH_VALIDATOR,
            ),
            "drag_mode": ToolsetTool(
                toolset=self,
                tool_def=drag_def,
                max_retries=0,
                args_validator=_PASSTHROUGH_VALIDATOR,
            ),
        }

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
    ) -> Any:
        payload = dict(tool_args or {})
        if name == "drag_mode":
            res = await self._gateway.invoke_drag_mode_action(payload, session_id=self._session_id)
            self._tracker["drag_mode_action"] = str(payload.get("action") or "status")
            self._tracker["drag_mode_result"] = res
            return res
        res = await self._gateway.invoke_teaching_action(payload, session_id=self._session_id)
        self._tracker["teaching_action"] = str(payload.get("action") or "status")
        self._tracker["teaching_result"] = res
        return res

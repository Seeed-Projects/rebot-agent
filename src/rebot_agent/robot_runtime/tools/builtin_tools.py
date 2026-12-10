"""Standard versioned native Robot Runtime Tools (State, Skills, Plan-and-Execute DAG, Task Control).

Security invariant:
- Safety reset / E-stop latch clearing (`reset_safety`, `clear_estop_latch`, `unblock_motion`)
  are NEVER registered here and MUST ONLY be invoked by an explicit human operator.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from rebot_agent.executor.engine import TaskState
from rebot_agent.planner.plan_schema import FailureAction, PlanStep, TaskPlan
from rebot_agent.robot_runtime.lease import CallerContext
from rebot_agent.robot_runtime.tools.models import ToolCallResult, ToolExecutionMode, ToolSpec
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import SafetyLevel, SideEffectLevel

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


# --- Typed Input Schemas ---


class EmptyInput(BaseModel):
    pass


class GetSoundDirectionInput(BaseModel):
    utterance_id: str | None = Field(
        default=None,
        description="语音轮次对应的 utterance_id；不传则返回最近一次有效 ReSpeaker DoA 方位。",
    )


class ListSkillsInput(BaseModel):
    include_disabled: bool = Field(default=False, description="是否包含已禁用的技能。")


class LoadSkillInput(BaseModel):
    skill_name: str = Field(description="技能名称（来自 list_skills 或 Skill Catalog 的 name）。")


class ReadSkillResourceInput(BaseModel):
    skill_name: str = Field(description="技能名称。")
    rel_path: str = Field(description="技能目录内的相对路径，例如 references/guide.md。")


class RunSkillWorkflowInput(BaseModel):
    skill_name: str = Field(description="具备 workflow.json 的技能名称。")
    params: dict[str, Any] = Field(default_factory=dict, description="工作流可选参数覆盖。")
    wait: bool = Field(default=False, description="是否等待工作流任务完成；false 立即返回 task_id。")


class PlanStepInput(BaseModel):
    step_id: str = Field(description="步骤唯一 ID，如 s1_locate。")
    title: str = Field(default="", description="步骤简短中文标题。")
    skill_id: str = Field(
        description="可执行工具名或 canonical skill_id（如 locate_object / arm.pick_object / arm.place_object）。"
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


class SubmitPlanInput(BaseModel):
    goal: str = Field(description="本次多步骤任务的明确目标描述。")
    steps: list[PlanStepInput] = Field(min_length=1, description="DAG 步骤列表。")
    priority: int = Field(default=55, ge=1, le=100, description="任务优先级。")
    max_replan_attempts: int = Field(default=2, ge=0, le=5, description="最大动态重规划次数。")
    wait: bool = Field(default=False, description="是否等待整个 DAG 执行结束；默认 false 立即返回 task_id。")


class TaskIdInput(BaseModel):
    task_id: str = Field(description="任务 ID。")


class ListTasksInput(BaseModel):
    active_only: bool = Field(default=False, description="仅列出活跃/运行中的任务。")
    limit: int = Field(default=15, ge=1, le=100, description="最大返回条数。")


class ReplaceRemainingPlanInput(BaseModel):
    task_id: str = Field(description="待修订的任务 ID。")
    expected_revision: int = Field(ge=1, description="乐观锁版本号，必须匹配当前任务 revision。")
    steps: list[PlanStepInput] = Field(min_length=1, description="新的未完成步骤列表（已完成物理步骤会被保留）。")


class ConfirmTaskInput(BaseModel):
    task_id: str = Field(description="处于 AWAITING_CONFIRM 状态的任务 ID。")
    approved: bool = Field(description="true 确认执行，false 取消该高风险任务。")


class CancelTaskInput(BaseModel):
    task_id: str = Field(description="要取消的任务 ID。")
    reason: str = Field(default="Cancelled by Agent", description="取消原因。")


class SoftStopAllInput(BaseModel):
    reason: str = Field(default="Soft stop requested", description="软停原因。")


class ReadMemoryInput(BaseModel):
    query: str = Field(default="", description="可选检索关键词（支持中英文混合匹配）；留空则返回全部记忆摘要。")
    category: str = Field(
        default="",
        description="可选分类过滤：preferences | workspace | lessons | notes。",
    )
    limit: int = Field(default=30, ge=1, le=200, description="最多返回条数。")


class SaveMemoryInput(BaseModel):
    content: str = Field(min_length=1, max_length=500, description="要长期记住的简洁事实、用户偏好、桌面物品习惯或经验教训（严禁包含密钥或瞬时坐标）。")
    category: str = Field(
        default="preferences",
        description="记忆分类：preferences（用户偏好）| workspace（桌面与物品）| lessons（经验教训）| notes（通用备注）。",
    )
    pinned: bool = Field(default=False, description="是否置顶固定注入到每轮上下文。")
    memory_id: str | None = Field(default=None, description="可选：指定已有 memory_id 进行原地更新。")


class DeleteMemoryInput(BaseModel):
    memory_id: str = Field(default="", description="要删除的记忆 ID（如 mem-a1b2c3d4）。")
    query: str = Field(default="", description="或按关键词匹配删除不再适用的旧记忆。")


def register_builtin_runtime_tools(rt: RobotRuntime, registry: ToolRegistry) -> None:
    """Register all standard Robot Runtime native Tools into `registry`."""

    # --- 1. Discovery & State (READ_ONLY) ---

    async def _get_capabilities(_args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        policy = rt.config.mcp.tool_visibility_policy
        tool_specs = registry.list_specs(enabled_only=True, mcp_only=True, visibility_policy=policy)
        skill_catalog = rt.skill_manager.get_catalog(enabled_only=True)
        hw_snap = rt.hardware_profile.refresh_world_snapshot()
        return ToolCallResult(
            ok=True,
            status="success",
            message="Loaded robot capabilities.",
            data={
                "api_version": "v1",
                "robot_model": rt.config.hardware.model_name,
                "adapter": rt.robot.adapter_name,
                "mode": rt.config.system.mode,
                "is_simulation": rt.robot.is_simulation,
                "arm_limits": rt.config.hardware.arm_limits.model_dump(),
                "control_modes": ["direct_tool_calling", "plan_and_execute_dag"],
                "hardware_profile": hw_snap.model_dump(),
                "tools_count": len(tool_specs),
                "skills_count": len(skill_catalog),
                "unavailable_tools": registry.list_unavailable_for_hardware(),
                "plan_executable_tools": [
                    {
                        "name": s.name,
                        "canonical_id": s.canonical_id,
                        "required_hardware": list(s.required_hardware),
                        "safety_level": s.safety_level.value,
                        "side_effect_level": s.side_effect_level.value,
                    }
                    for s in tool_specs
                    if s.can_use_in_plan
                ],
            },
        )

    registry.register_native(
        ToolSpec(
            name="get_capabilities",
            canonical_id="runtime.get_capabilities",
            title="查询机器人能力契约",
            description="获取机械臂型号、实际装配外设与在线能力档案、仿真/实机模式、支持的控制模式及当前可用工具摘要。",
            category="state",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
        ),
        _get_capabilities,
        input_model=EmptyInput,
    )

    async def _get_hardware_profile(_args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        hw_snap = rt.hardware_profile.refresh_world_snapshot()
        return ToolCallResult(
            ok=True,
            status="success",
            message=hw_snap.summary_text,
            data={
                **hw_snap.model_dump(),
                "unavailable_tools": registry.list_unavailable_for_hardware(),
            },
        )

    registry.register_native(
        ToolSpec(
            name="get_hardware_profile",
            canonical_id="runtime.get_hardware_profile",
            title="查询实际硬件装配与能力状态",
            description="读取机械臂实际装配的外设清单（机械臂/夹爪/摄像头/麦阵/避障/自定义外设）、在线状态、可用能力与受限工具。",
            category="state",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
        ),
        _get_hardware_profile,
        input_model=EmptyInput,
    )

    async def _get_robot_state(_args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        hw_snap = rt.hardware_profile.refresh_world_snapshot()
        world = rt.world.snapshot()
        safety = rt.safety.status_snapshot()
        now_m = time.monotonic()
        return ToolCallResult(
            ok=True,
            status="success",
            message=f"Robot safety={safety['state']}, arm_moving={world.arm.is_moving}.",
            data={
                "captured_at_wall": world.wall_time,
                "hardware_profile": hw_snap.model_dump(),
                "arm": {
                    **world.arm.model_dump(),
                    "age_sec": round(max(0.0, now_m - world.arm.sampled_at), 3),
                },
                "gripper": {
                    **world.gripper_feedback.model_dump(),
                    "age_sec": round(max(0.0, now_m - world.gripper_feedback.sampled_at), 3),
                },
                "safety": {
                    "state": safety["state"],
                    "reason": safety["reason"],
                    "motion_blocked": safety["motion_blocked"],
                    "estop_latched": safety["estop_latched"],
                    "hardware_estop_active": safety["hardware_estop_active"],
                    "simulation_mode": safety["simulation_mode"],
                },
                "sensors": {k: v.model_dump() for k, v in world.sensors.items()},
                "calibration": {
                    "version": world.calibration_version,
                    "valid": world.calibration_valid,
                },
                "locks": rt.executor.resource_locks_snapshot(),
                "control_lease": rt.leases.snapshot(),
                "active_task": world.active_task.model_dump() if world.active_task else None,
            },
        )

    registry.register_native(
        ToolSpec(
            name="get_robot_state",
            canonical_id="runtime.get_robot_state",
            title="获取机械臂与设备状态",
            description="读取机械臂当前关节/末端姿态(base_link, 单位 m)、夹爪物理反馈、安全状态机、标定有效性、资源锁及控制租约。",
            category="state",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
        ),
        _get_robot_state,
        input_model=EmptyInput,
    )

    async def _get_world_state(_args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        world = rt.world.snapshot()
        now_m = time.monotonic()
        objects_fresh = world.is_fresh("objects", rt.config.world.object_ttl_sec, now_m)
        return ToolCallResult(
            ok=True,
            status="success",
            message=f"World has {len(world.objects)} perceived object(s) (fresh={objects_fresh}).",
            data={
                "captured_at_wall": world.wall_time,
                "calibration_version": world.calibration_version,
                "calibration_valid": world.calibration_valid,
                "objects_is_fresh": objects_fresh,
                "objects_age_sec": (
                    round(max(0.0, now_m - world.objects_updated_at), 3)
                    if world.objects_updated_at > 0
                    else None
                ),
                "desk_surface": rt.config.workspace.desk_surface.model_dump(),
                "desk_zones": world.desk_zones,
                "objects": {
                    oid: {
                        "object_id": o.object_id,
                        "label": o.label,
                        "category": o.category,
                        "zone": o.zone,
                        "pose": {
                            "x": o.pose.x,
                            "y": o.pose.y,
                            "z": o.pose.z,
                            "frame_id": o.pose.frame_id,
                            "unit": o.pose.unit,
                        },
                        "fragile": o.fragile,
                        "mass_kg": o.mass_kg,
                        "confidence": o.confidence,
                        "is_fresh": o.is_fresh(now_m),
                    }
                    for oid, o in world.objects.items()
                },
                "obstacles": [o.model_dump() for o in world.obstacles],
                "human": world.human.model_dump(),
                "latest_doa": world.latest_doa.model_dump() if world.latest_doa else None,
            },
        )

    registry.register_native(
        ToolSpec(
            name="get_world_state",
            canonical_id="runtime.get_world_state",
            title="获取世界环境与已感知目标",
            description="获取当前桌面布局分区、已检测物体位姿及新鲜度标记、障碍物、人体距离及最新声源 DoA 信息。",
            category="state",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
        ),
        _get_world_state,
        input_model=EmptyInput,
    )

    async def _get_safety_status(_args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        snap = rt.safety.status_snapshot()
        return ToolCallResult(
            ok=True,
            status="success",
            message=f"Safety state is {snap['state']}.",
            data=snap,
        )

    registry.register_native(
        ToolSpec(
            name="get_safety_status",
            canonical_id="runtime.get_safety_status",
            title="查询安全监督状态",
            description="读取独立 60Hz SafetySupervisor 状态、急停锁存状态、运动封锁原因、看门狗与近期安全事件（只读；复位仅限人工）。",
            category="state",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
        ),
        _get_safety_status,
        input_model=EmptyInput,
    )

    async def _get_sound_direction(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        utt_id = args.get("utterance_id")
        rec = rt.world.lookup_utterance_doa(utt_id)
        if rec is None:
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="DOA_NOT_AVAILABLE",
                message="No ReSpeaker DoA measurement available for the requested utterance.",
                data={"utterance_id": utt_id},
            )
        fresh = rec.is_fresh()
        return ToolCallResult(
            ok=True,
            status="success",
            message=f"Sound direction: {rec.adjusted_doa_deg}° (fresh={fresh}).",
            data={**rec.model_dump(), "is_fresh": fresh},
        )

    registry.register_native(
        ToolSpec(
            name="get_sound_direction",
            canonical_id="runtime.get_sound_direction",
            title="获取声源方位 (ReSpeaker DoA)",
            description="按 utterance_id 查询 ReSpeaker 麦克风阵列采集的说话人声源方位角与新鲜度。",
            category="perception",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
            required_hardware=["mic_array_doa"],
        ),
        _get_sound_direction,
        input_model=GetSoundDirectionInput,
    )

    # --- 2. Skill Knowledge & Workflow Management ---

    async def _list_skills(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        include_disabled = bool(args.get("include_disabled", False))
        catalog = rt.skill_manager.get_catalog(enabled_only=not include_disabled)
        return ToolCallResult(
            ok=True,
            status="success",
            message=f"Found {len(catalog)} skill(s).",
            data={"skills": [c.model_dump() for c in catalog]},
        )

    registry.register_native(
        ToolSpec(
            name="list_skills",
            canonical_id="runtime.list_skills",
            title="列出技能目录",
            description="列出本地技能库中可用的知识/工作流技能（SKILL.md）及已安装插件摘要。",
            category="skill",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
        ),
        _list_skills,
        input_model=ListSkillsInput,
    )

    async def _load_skill(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        name = str(args["skill_name"])
        entry = rt.skill_manager.load_skill(name)
        if entry is None:
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="SKILL_NOT_FOUND",
                message=f"Skill '{name}' not found.",
            )
        return ToolCallResult(
            ok=True,
            status="success",
            message=f"Loaded skill '{entry.name}' v{entry.version}.",
            data={
                "name": entry.name,
                "version": entry.version,
                "description": entry.description,
                "execution_type": entry.execution_type,
                "required_tools": entry.required_tools,
                "has_workflow": entry.workflow is not None,
                "resources": entry.resources,
                "instructions": entry.body,
                "backed_tool_name": entry.backed_tool_name,
            },
        )

    registry.register_native(
        ToolSpec(
            name="load_skill",
            canonical_id="runtime.load_skill",
            title="加载技能说明 (SKILL.md)",
            description="渐进式加载指定技能的完整 SKILL.md 指导正文、工作流及附属资源列表。",
            category="skill",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
        ),
        _load_skill,
        input_model=LoadSkillInput,
    )

    async def _read_skill_resource(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        try:
            content = rt.skill_manager.read_resource(str(args["skill_name"]), str(args["rel_path"]))
        except (KeyError, FileNotFoundError, ValueError) as exc:
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="RESOURCE_ERROR",
                message=str(exc),
            )
        return ToolCallResult(
            ok=True,
            status="success",
            message="Skill resource loaded.",
            data={
                "skill_name": args["skill_name"],
                "rel_path": args["rel_path"],
                "content": content,
            },
        )

    registry.register_native(
        ToolSpec(
            name="read_skill_resource",
            canonical_id="runtime.read_skill_resource",
            title="读取技能参考资料",
            description="安全读取技能目录下的受控附属文档（如 references/*.md），严禁路径穿越。",
            category="skill",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
        ),
        _read_skill_resource,
        input_model=ReadSkillResourceInput,
    )

    async def _run_skill_workflow(args: dict[str, Any], caller: CallerContext) -> ToolCallResult:
        skill_name = str(args["skill_name"])
        params = dict(args.get("params") or {})
        wait = bool(args.get("wait", False))
        try:
            plan = rt.skill_manager.build_workflow_plan(skill_name, params=params)
        except (KeyError, ValueError) as exc:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="WORKFLOW_ERROR",
                message=str(exc),
            )
        return await _submit_and_format_plan(rt, plan, caller=caller, wait=wait)

    registry.register_native(
        ToolSpec(
            name="run_skill_workflow",
            canonical_id="runtime.run_skill_workflow",
            title="执行技能声明式工作流",
            description="将已发布技能的 workflow.json 校验并提交至确定性 DAG 执行器运行。",
            category="skill",
            execution_mode=ToolExecutionMode.ASYNC_JOB,
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.PHYSICAL_STATE_CHANGE,
        ),
        _run_skill_workflow,
        input_model=RunSkillWorkflowInput,
    )

    # --- 3. Plan-and-Execute (DAG) & Task Lifecycle ---

    async def _submit_plan(args: dict[str, Any], caller: CallerContext) -> ToolCallResult:
        raw_steps = args.get("steps") or []
        plan_steps: list[PlanStep] = []
        for s in raw_steps:
            on_fail_raw = str(s.get("on_failure", "reperceive_and_replan"))
            try:
                on_fail = FailureAction(on_fail_raw)
            except ValueError:
                on_fail = FailureAction.REPERCEIVE_AND_REPLAN
            plan_steps.append(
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
        plan = TaskPlan(
            goal=str(args["goal"]),
            source="mcp_plan",
            priority=int(args.get("priority", 55)),
            max_replan_attempts=int(args.get("max_replan_attempts", 2)),
            steps=plan_steps,
            metadata={
                "invocation_mode": "plan_and_execute",
                "caller_id": caller.caller_id,
                "session_id": caller.session_id,
            },
        )
        return await _submit_and_format_plan(
            rt,
            plan,
            caller=caller,
            wait=bool(args.get("wait", False)),
        )

    registry.register_native(
        ToolSpec(
            name="submit_plan",
            canonical_id="runtime.submit_plan",
            title="提交多步骤 DAG 任务计划 (Plan-and-Execute)",
            description=(
                "提交结构化 DAG 计划（支持 depends_on、条件分支、save_as + $ref 变量引用与后置传感核验）。"
                "所有多步骤或有前后依赖的机械臂操作优先使用本工具；提交后快速返回 task_id 与 revision。"
            ),
            category="planning",
            execution_mode=ToolExecutionMode.ASYNC_JOB,
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.PHYSICAL_STATE_CHANGE,
        ),
        _submit_plan,
        input_model=SubmitPlanInput,
    )

    async def _get_task_status(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        task_id = str(args["task_id"])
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

    for tname, ttitle in (
        ("get_task_status", "查询任务执行状态"),
        ("get_plan_status", "查询 DAG 计划状态"),
    ):
        registry.register_native(
            ToolSpec(
                name=tname,
                canonical_id=f"runtime.{tname}",
                title=ttitle,
                description="查询指定任务/计划的当前状态、版本 revision、各步骤执行结果与后置传感核验结论。",
                category="planning",
                execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
                safety_level=SafetyLevel.READ_ONLY,
                side_effect_level=SideEffectLevel.NONE,
            ),
            _get_task_status,
            input_model=TaskIdInput,
        )

    async def _list_tasks(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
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

    registry.register_native(
        ToolSpec(
            name="list_tasks",
            canonical_id="runtime.list_tasks",
            title="列出活跃与历史任务",
            description="查询机械臂执行器中当前运行、待确认或最近完成的任务摘要。",
            category="planning",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
        ),
        _list_tasks,
        input_model=ListTasksInput,
    )

    async def _replace_remaining_plan(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        task_id = str(args["task_id"])
        expected_rev = int(args["expected_revision"])
        new_steps = [
            PlanStep(
                step_id=str(s["step_id"]),
                title=str(s.get("title") or s["step_id"]),
                skill_id=str(s["skill_id"]),
                params=dict(s.get("params") or {}),
                depends_on=[str(d) for d in (s.get("depends_on") or [])],
                save_as=s.get("save_as"),
                condition=s.get("condition"),
                expected_postconditions=[str(c) for c in (s.get("expected_postconditions") or [])],
                on_failure=FailureAction(s.get("on_failure", "reperceive_and_replan")),
                allow_parallel=bool(s.get("allow_parallel", False)),
            )
            for s in args["steps"]
        ]
        try:
            ok, msg, rec = await rt.executor.replace_remaining_plan(
                task_id,
                expected_revision=expected_rev,
                new_steps=new_steps,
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

    registry.register_native(
        ToolSpec(
            name="replace_remaining_plan",
            canonical_id="runtime.replace_remaining_plan",
            title="修订剩余计划步骤",
            description="基于计划版本号 expected_revision 替换尚未完成的步骤（保留已完成步骤，避免重复物理动作）。",
            category="planning",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
        ),
        _replace_remaining_plan,
        input_model=ReplaceRemainingPlanInput,
    )

    async def _confirm_task(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        try:
            rec = await rt.executor.confirm_task(str(args["task_id"]), approved=bool(args["approved"]))
        except KeyError as exc:
            return ToolCallResult(
                ok=False, status="failed", error_code="TASK_NOT_FOUND", message=str(exc)
            )
        return ToolCallResult(
            ok=True,
            status="accepted" if args["approved"] else "cancelled",
            message=(
                f"Task '{rec.task_id}' confirmed and resumed (state={rec.state.value})."
                if args["approved"]
                else f"Task '{rec.task_id}' declined and cancelled."
            ),
            task_id=rec.task_id,
            plan_id=rec.plan.plan_id,
            revision=rec.revision,
            data={"state": rec.state.value},
        )

    registry.register_native(
        ToolSpec(
            name="confirm_task",
            canonical_id="runtime.confirm_task",
            title="确认或拒绝高风险任务",
            description="在获得用户明确口头或界面授权后，批准或拒绝处于 AWAITING_CONFIRM 状态的任务。",
            category="planning",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
        ),
        _confirm_task,
        input_model=ConfirmTaskInput,
    )

    async def _pause_task(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        try:
            rec = await rt.executor.pause_task(str(args["task_id"]))
        except KeyError as exc:
            return ToolCallResult(ok=False, status="failed", error_code="TASK_NOT_FOUND", message=str(exc))
        return ToolCallResult(
            ok=True,
            status="success",
            message=f"Task '{rec.task_id}' paused (state={rec.state.value}).",
            task_id=rec.task_id,
            data={"state": rec.state.value},
        )

    registry.register_native(
        ToolSpec(
            name="pause_task",
            canonical_id="runtime.pause_task",
            title="暂停任务",
            description="暂停指定正在运行的 DAG 任务。",
            category="planning",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
        ),
        _pause_task,
        input_model=TaskIdInput,
    )

    async def _resume_task(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        try:
            ok, msg, rec = await rt.executor.resume_task(str(args["task_id"]))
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

    registry.register_native(
        ToolSpec(
            name="resume_task",
            canonical_id="runtime.resume_task",
            title="恢复任务",
            description="在安全检查通过前提下恢复已暂停的任务。",
            category="planning",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
        ),
        _resume_task,
        input_model=TaskIdInput,
    )

    async def _cancel_task(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        try:
            rec = await rt.executor.cancel_task(
                str(args["task_id"]), reason=str(args.get("reason") or "Cancelled by Agent")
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

    registry.register_native(
        ToolSpec(
            name="cancel_task",
            canonical_id="runtime.cancel_task",
            title="取消指定任务（含停稳确认）",
            description="请求取消指定任务；若机械臂处于运动中，将强制经过封锁运动→软停→停稳确认后才释放锁。",
            category="planning",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
        ),
        _cancel_task,
        input_model=CancelTaskInput,
    )

    async def _soft_stop_all(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        stopped = await rt.executor.soft_stop_all(
            reason=str(args.get("reason") or "Soft stop requested via tool")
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

    registry.register_native(
        ToolSpec(
            name="soft_stop_all",
            canonical_id="runtime.soft_stop_all",
            title="软停所有运行中任务",
            description="立即停止全部活跃机械臂任务并执行停稳确认（不触发硬急停锁存）。",
            category="planning",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
        ),
        _soft_stop_all,
        input_model=SoftStopAllInput,
    )

    # --- 5. Persistent Markdown Memory (MEMORY.md) ---

    async def _read_memory(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        query = str(args.get("query") or "")
        category = str(args.get("category") or "")
        limit = int(args.get("limit", 30))
        snap = rt.memory.snapshot()
        entries = rt.memory.search(query=query, category=category, limit=limit)
        return ToolCallResult(
            ok=True,
            status="success",
            message=(
                f"从 MEMORY.md 读取到 {len(entries)}/{snap.total_entries} 条持久化记忆。"
                if entries
                else "当前 MEMORY.md 中暂无匹配的持久化记忆。"
            ),
            data={
                "path": snap.path,
                "total_entries": snap.total_entries,
                "matched_count": len(entries),
                "entries": [e.model_dump() for e in entries],
                "raw_markdown": snap.raw_markdown if not query and not category else "",
            },
        )

    registry.register_native(
        ToolSpec(
            name="read_memory",
            canonical_id="runtime.read_memory",
            title="读取/检索持久化记忆 (MEMORY.md)",
            description="从持久化 MEMORY.md 读取或按中英文关键词检索用户的长期偏好、桌面物品习惯与操作教训。",
            category="memory",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
        ),
        _read_memory,
        input_model=ReadMemoryInput,
    )

    async def _save_memory(args: dict[str, Any], caller: CallerContext) -> ToolCallResult:
        try:
            res = rt.memory.save_entry(
                content=str(args.get("content") or ""),
                category=str(args.get("category") or "preferences"),
                source=caller.caller_id or "agent",
                pinned=bool(args.get("pinned", False)),
                memory_id=args.get("memory_id"),
            )
            action_zh = "更新" if res["action"] == "updated" else "记住"
            return ToolCallResult(
                ok=True,
                status="success",
                message=f"已{action_zh}并持久化到 MEMORY.md：[{res['entry']['memory_id']}] {res['entry']['content']}",
                data=res,
            )
        except ValueError as exc:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="INVALID_MEMORY",
                message=str(exc),
            )

    registry.register_native(
        ToolSpec(
            name="save_memory",
            canonical_id="runtime.save_memory",
            title="写入/更新持久化记忆 (MEMORY.md)",
            description="将用户长期偏好、物体习惯或操作经验写入 MEMORY.md（自动去重合并并脱敏，严禁保存密钥或瞬时物理坐标）。",
            category="memory",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
        ),
        _save_memory,
        input_model=SaveMemoryInput,
    )

    async def _delete_memory(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        try:
            res = rt.memory.delete_entry(
                memory_id=str(args.get("memory_id") or ""),
                query=str(args.get("query") or ""),
            )
            if not res["deleted"]:
                return ToolCallResult(
                    ok=False,
                    status="not_found",
                    error_code="MEMORY_NOT_FOUND",
                    message="未在 MEMORY.md 中找到要删除的记忆条目。",
                    data=res,
                )
            return ToolCallResult(
                ok=True,
                status="success",
                message=f"已从 MEMORY.md 删除 {res['removed_count']} 条记忆。",
                data=res,
            )
        except ValueError as exc:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="INVALID_MEMORY",
                message=str(exc),
            )

    registry.register_native(
        ToolSpec(
            name="delete_memory",
            canonical_id="runtime.delete_memory",
            title="删除过时持久化记忆 (MEMORY.md)",
            description="按 memory_id 或关键词从 MEMORY.md 移除不再适用的旧记忆。",
            category="memory",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
        ),
        _delete_memory,
        input_model=DeleteMemoryInput,
    )


async def _submit_and_format_plan(
    rt: RobotRuntime,
    plan: TaskPlan,
    *,
    caller: CallerContext,
    wait: bool = False,
    auto_confirm: bool = False,
) -> ToolCallResult:
    t0 = time.monotonic()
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
            message=rec.confirmation_prompt or "计划包含高风险或易碎物品操作，请先向用户确认后再调用 confirm_task。",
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

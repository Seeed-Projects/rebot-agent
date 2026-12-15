"""Unified skill knowledge & workflow management tool (`skill_manage`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.robot_runtime.lease import CallerContext
from rebot_agent.robot_runtime.tools.models import ToolCallResult, ToolExecutionMode, ToolSpec
from rebot_agent.robot_runtime.tools.plan_tools import submit_and_format_plan
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import SafetyLevel, SideEffectLevel

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


class SkillManageInput(BaseModel):
    action: Literal["list", "load", "read_resource", "run_workflow"] = Field(
        default="list",
        description=(
            "技能库操作："
            "list（列出本地 SKILL.md 目录）| "
            "load（渐进加载指定 skill_name 的 SKILL.md 指导与工作流）| "
            "read_resource（读取技能目录内参考文档）| "
            "run_workflow（校验并运行指定技能的 workflow.json DAG）。"
        ),
    )
    skill_name: str | None = Field(default=None, description="技能名称（load / read_resource / run_workflow 必填）。")
    rel_path: str | None = Field(default=None, description="[read_resource] 技能目录内相对路径，如 references/guide.md。")
    params: dict[str, Any] = Field(default_factory=dict, description="[run_workflow] 工作流参数覆盖。")
    wait: bool = Field(default=False, description="[run_workflow] 是否等待工作流执行完成。")
    include_disabled: bool = Field(default=False, description="[list] 是否包含已禁用的技能。")


def register_skill_tools(rt: RobotRuntime, registry: ToolRegistry) -> None:
    async def _skill_manage(args: dict[str, Any], caller: CallerContext) -> ToolCallResult:
        action = str(args.get("action") or "list")

        if action == "list":
            include_disabled = bool(args.get("include_disabled", False))
            catalog = rt.skill_manager.get_catalog(enabled_only=not include_disabled)
            return ToolCallResult(
                ok=True,
                status="success",
                message=f"Found {len(catalog)} skill(s).",
                data={"skills": [c.model_dump() for c in catalog]},
            )

        skill_name = str(args.get("skill_name") or "").strip()
        if not skill_name:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="INVALID_PARAMS",
                message=f"skill_manage(action='{action}') requires `skill_name`.",
            )

        if action == "load":
            entry = rt.skill_manager.load_skill(skill_name)
            if entry is None:
                return ToolCallResult(
                    ok=False,
                    status="failed",
                    error_code="SKILL_NOT_FOUND",
                    message=f"Skill '{skill_name}' not found.",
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
                    "origin": entry.origin,
                    "recorded_mode": entry.recorded_mode,
                    "trigger_phrases": entry.trigger_phrases,
                    "parameters": entry.parameters,
                    "required_tools": entry.required_tools,
                    "has_workflow": entry.workflow is not None,
                    "resources": entry.resources,
                    "instructions": entry.body,
                    "backed_tool_name": entry.backed_tool_name,
                },
            )

        if action == "read_resource":
            rel_path = str(args.get("rel_path") or "").strip()
            if not rel_path:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="INVALID_PARAMS",
                    message="skill_manage(action='read_resource') requires `rel_path`.",
                )
            try:
                content = rt.skill_manager.read_resource(skill_name, rel_path)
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
                data={"skill_name": skill_name, "rel_path": rel_path, "content": content},
            )

        if action == "run_workflow":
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
            return await submit_and_format_plan(rt, plan, caller=caller, wait=wait)

        return ToolCallResult(
            ok=False,
            status="rejected",
            error_code="INVALID_ACTION",
            message=f"Unsupported skill_manage action: {action}",
        )

    registry.register_native(
        ToolSpec(
            name="skill_manage",
            canonical_id="runtime.skill_manage",
            title="技能知识库与工作流管理",
            description=(
                "统一管理本地技能包：列出目录 (list)、渐进加载 SKILL.md 指导 (load)、"
                "读取受控参考文档 (read_resource) 或执行声明式 workflow.json 工作流 (run_workflow)。"
            ),
            category="skill",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
        ),
        _skill_manage,
        input_model=SkillManageInput,
    )

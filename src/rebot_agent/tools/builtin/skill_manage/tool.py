"""Unified skill knowledge & workflow management tool (`skill_manage`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.robot_runtime.lease import CallerContext
from rebot_agent.robot_runtime.services.plans import submit_and_format_plan
from rebot_agent.robot_runtime.teaching.compiler import build_trigger_phrases, slugify_skill_name
from rebot_agent.robot_runtime.tools.models import ToolCallResult, ToolExecutionMode, ToolSpec
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import SafetyLevel, SideEffectLevel

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


class SkillManageInput(BaseModel):
    action: Literal["list", "load", "read_resource", "run_workflow", "save_workflow", "delete"] = Field(
        default="list",
        description=(
            "技能库操作："
            "list（列出本地 SKILL.md 目录）| "
            "load（渐进加载指定 skill_name 的 SKILL.md、工作流与技能空间地标）| "
            "read_resource（读取技能目录内参考文档）| "
            "run_workflow（校验并运行指定技能的 workflow.json DAG）| "
            "save_workflow（直接通过对话将 Tool + 技能地标 + wait_for + 轨迹分片编排保存为自定义混合工作流技能，自动吸收草稿地标）| "
            "delete（删除自定义/示教技能及其内置 landmarks.json）。"
        ),
    )
    skill_name: str | None = Field(
        default=None,
        description="技能名称或 slug（load / read_resource / run_workflow / save_workflow / delete 必填）。",
    )
    rel_path: str | None = Field(default=None, description="[read_resource] 技能目录内相对路径，如 references/guide.md。")
    params: dict[str, Any] = Field(default_factory=dict, description="[run_workflow] 工作流参数覆盖。")
    wait: bool = Field(default=False, description="[run_workflow] 是否等待工作流执行完成。")
    include_disabled: bool = Field(default=False, description="[list] 是否包含已禁用的技能。")
    # Scene D: Text/Dialogue Hybrid Workflow Authoring (`save_workflow`)
    description: str | None = Field(default=None, description="[save_workflow] 技能中文/英文描述。")
    goal: str | None = Field(default=None, description="[save_workflow] 工作流目标（默认同 description）。")
    trigger_phrases: list[str] | None = Field(default=None, description="[save_workflow] 自然语言触发短语列表。")
    parameters: dict[str, Any] | None = Field(default=None, description="[save_workflow] 工作流可覆盖参数说明元数据。")
    defaults: dict[str, Any] | None = Field(default=None, description="[save_workflow] workflow.json 默认参数字典。")
    steps: list[dict[str, Any]] | None = Field(
        default=None,
        description=(
            "[save_workflow] 声明式 DAG 步骤列表，每步含 step_id / title / skill_id (或 tool) / params / depends_on / save_as。"
            "可组合 arm_control(goto_landmark)、gripper_control、wait_for、replay_learned_skill、vision_detect 以及未来待实装 Tool。"
        ),
    )
    absorb_draft_landmarks: list[str] | None = Field(
        default=None,
        description="[save_workflow] 可选显式指定从草稿区迁入本技能 landmarks.json 的地标名列表（留空时自动吸收步骤中引用的草稿地标）。",
    )
    instructions: str | None = Field(default=None, description="[save_workflow] 可选自定义 SKILL.md 正文说明。")
    tags: list[str] | None = Field(default=None, description="[save_workflow] 可选标签列表。")
    overwrite: bool = Field(default=True, description="[save_workflow] 若同名自定义技能已存在是否覆盖。")


def register(rt: RobotRuntime, registry: ToolRegistry) -> None:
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
                    "available": entry.available,
                    "unavailable_reason": entry.unavailable_reason,
                    "has_workflow": entry.workflow is not None,
                    "landmarks_count": entry.landmarks_count,
                    "landmarks": entry.landmarks,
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

        if action == "save_workflow":
            raw_steps = args.get("steps")
            if not isinstance(raw_steps, list) or not raw_steps:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="INVALID_PARAMS",
                    message="save_workflow 需要提供非空的 `steps` 步骤列表。",
                )
            slug = slugify_skill_name(skill_name)
            overwrite = bool(args.get("overwrite", True))
            existing = rt.skill_manager.load_skill(slug)
            if existing is not None and not overwrite:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="SKILL_EXISTS",
                    message=f"技能 '{slug}' 已存在（如需覆盖请设置 overwrite=true）。",
                )
            if existing is not None and not existing.editable:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="SKILL_READONLY",
                    message=f"技能 '{slug}' 是内置或插件托管技能，不能用 save_workflow 覆盖。",
                )

            # Normalize steps & bind skill-scoped goto_landmark references to `slug`
            norm_steps: list[dict[str, Any]] = []
            referenced_landmarks: list[str] = []
            prev_sid: str | None = None
            for idx, st in enumerate(raw_steps, start=1):
                if not isinstance(st, dict):
                    continue
                st_copy = dict(st)
                sid = str(st_copy.get("step_id") or st_copy.get("id") or f"step_{idx}").strip()
                st_copy["step_id"] = sid
                tool_id = str(st_copy.get("skill_id") or st_copy.get("tool") or "").strip()
                st_copy["skill_id"] = tool_id
                st_copy.pop("tool", None)
                st_params = dict(st_copy.get("params") or st_copy.get("args") or {})
                st_copy.pop("args", None)
                if tool_id in ("arm.control", "arm_control") and str(st_params.get("action") or "") == "goto_landmark":
                    if not str(st_params.get("skill_name") or "").strip():
                        st_params["skill_name"] = slug
                    lm_ref = str(st_params.get("landmark") or "").strip()
                    if lm_ref and not (lm_ref.startswith("{{") and lm_ref.endswith("}}")):
                        if lm_ref not in referenced_landmarks:
                            referenced_landmarks.append(lm_ref)
                st_copy["params"] = st_params
                if "depends_on" not in st_copy:
                    st_copy["depends_on"] = [prev_sid] if prev_sid else []
                if "on_failure" not in st_copy:
                    st_copy["on_failure"] = "abort"
                norm_steps.append(st_copy)
                prev_sid = sid

            goal_text = str(args.get("goal") or args.get("description") or skill_name).strip()
            desc_text = str(args.get("description") or f"自定义混合工作流技能：{goal_text}").strip()
            defaults = dict(args.get("defaults") or {})
            workflow_obj: dict[str, Any] = {
                "goal": goal_text,
                "priority": 55,
                "defaults": defaults,
                "steps": norm_steps,
            }

            # Discover draft landmarks eligible for auto-absorption into `<skill_dir>/landmarks.json`
            drafts = rt.landmarks.load_draft_landmarks()
            explicit_absorb = [str(x).strip() for x in (args.get("absorb_draft_landmarks") or []) if str(x).strip()]
            names_to_absorb: list[str] = list(dict.fromkeys(explicit_absorb))
            for lm_ref in referenced_landmarks:
                if any(lm.matches(lm_ref) for lm in drafts) and lm_ref not in names_to_absorb:
                    names_to_absorb.append(lm_ref)

            candidate_lm_keys: list[str] = []
            for dlm in drafts:
                if any(dlm.matches(q) for q in names_to_absorb):
                    candidate_lm_keys.extend([dlm.landmark_id, dlm.name, *dlm.aliases])

            validation = rt.skill_manager.validate_workflow_draft(
                workflow_obj,
                skill_name=slug,
                candidate_landmarks=candidate_lm_keys,
            )
            if not validation["valid"]:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="WORKFLOW_INVALID",
                    message="混合工作流静态校验未通过：" + "；".join(validation["errors"]),
                    data=validation,
                )

            triggers = build_trigger_phrases(goal_text, extra=args.get("trigger_phrases"))
            tags = list(dict.fromkeys(["custom", "hybrid_workflow", *(args.get("tags") or [])]))
            params_meta = dict(args.get("parameters") or {})
            if not params_meta and defaults:
                for dk, dv in defaults.items():
                    params_meta[dk] = {"default": dv, "description": f"工作流参数 {dk}"}

            body_text = str(args.get("instructions") or "").strip()
            if not body_text:
                step_lines = [
                    f"{i}. **{s.get('title') or s['step_id']}** (`{s['skill_id']}`)"
                    for i, s in enumerate(norm_steps, start=1)
                ]
                pending_section = (
                    [
                        "",
                        "## 待实装 Tool 提示",
                        f"- 引用了尚未注册的 Tool：`{', '.join(validation['pending_tools'])}`。",
                    ]
                    if validation["pending_tools"]
                    else []
                )
                missing_lm_section = (
                    [
                        "",
                        "## 待补打技能地标",
                        f"- 尚未打点的地标：`{', '.join(validation['missing_landmarks'])}`（请进入 `drag_mode` 拖到对应位置调用 `landmark_manage(action='mark', skill_name='{slug}', name='...')`）。",
                    ]
                    if validation["missing_landmarks"]
                    else []
                )
                body_text = "\n".join(
                    [
                        f"# {goal_text}",
                        "",
                        f"- **触发语**：{', '.join(triggers) if triggers else slug}",
                        "",
                        "## 执行步骤",
                        *step_lines,
                        *pending_section,
                        *missing_lm_section,
                        "",
                        "## 调用方式",
                        f"- `skill_manage(action=\"run_workflow\", skill_name=\"{slug}\", wait=true)`",
                    ]
                )

            try:
                saved_entry = rt.skill_manager.save_doc_skill(
                    name=slug,
                    description=desc_text,
                    body=body_text,
                    tags=tags,
                    trigger_phrases=triggers,
                    parameters=params_meta,
                    required_tools=validation["required_tools"],
                    workflow=workflow_obj,
                    origin="custom",
                )
            except ValueError as exc:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="SAVE_WORKFLOW_FAILED",
                    message=str(exc),
                )

            absorbed: list[dict[str, Any]] = []
            if names_to_absorb:
                absorbed_objs = rt.landmarks.absorb_draft_into_skill(
                    slug,
                    names_to_absorb,
                    remove_from_draft=True,
                )
                absorbed = [lm.compact_summary() for lm in absorbed_objs]
                if absorbed:
                    rt.skill_manager.refresh(notify=True)
                    refreshed = rt.skill_manager.load_skill(slug)
                    if refreshed is not None:
                        saved_entry = refreshed

            warn_parts: list[str] = []
            if absorbed:
                warn_parts.append(f"已从草稿区吸收 {len(absorbed)} 个空间地标至本技能")
            if validation["pending_tools"]:
                warn_parts.append(f"待实装 Tool: {', '.join(validation['pending_tools'])}")
            if validation["missing_landmarks"]:
                warn_parts.append(f"待补打地标: {', '.join(validation['missing_landmarks'])}")
            warn_suffix = f"（{'；'.join(warn_parts)}）" if warn_parts else ""
            return ToolCallResult(
                ok=True,
                status="success",
                message=f"已保存自定义混合工作流技能「{slug}」（共 {len(norm_steps)} 步）{warn_suffix}。",
                data={
                    "skill_name": saved_entry.name,
                    "path": saved_entry.path,
                    "steps_count": len(norm_steps),
                    "landmarks_count": saved_entry.landmarks_count,
                    "absorbed_landmarks": absorbed,
                    "pending_tools": validation["pending_tools"],
                    "missing_landmarks": validation["missing_landmarks"],
                    "available": saved_entry.available,
                    "unavailable_reason": saved_entry.unavailable_reason,
                },
            )

        if action == "delete":
            try:
                rt.skill_manager.delete_doc_skill(skill_name)
            except (KeyError, ValueError) as exc:
                return ToolCallResult(
                    ok=False,
                    status="failed",
                    error_code="DELETE_SKILL_FAILED",
                    message=str(exc),
                )
            return ToolCallResult(
                ok=True,
                status="success",
                message=f"已删除技能「{skill_name}」及其目录下的所有配置文件与空间地标。",
                data={"skill_name": skill_name, "deleted": True},
            )

        return ToolCallResult(
            ok=False,
            status="rejected",
            error_code="INVALID_ACTION",
            message=f"Unsupported skill_manage action: {action}",
        )

    registry.register_native(
        ToolSpec(
            action_modes={"run_workflow": "plan_and_execute", "load": "load_skill"},
            guidance='- `skill_manage(action="list|load|read_resource|run_workflow|save_workflow|delete", ...)`：技能库加载、工作流运行，以及通过 `save_workflow` 直接用对话将 Tool + 技能地标（自动吸收草稿地标）+ `wait_for` + 分片 `learned.replay` 编排保存为本地混合工作流技能（允许引用未来待实装 Tool 并提示 `pending_tools`）',
            read_only_actions=('list', 'load', 'read_resource'),
            name="skill_manage",
            canonical_id="runtime.skill_manage",
            title="技能知识库与混合工作流管理",
            description=(
                "统一管理本地技能包：列出目录 (list)、渐进加载 SKILL.md 指导与技能地标 (load)、"
                "读取受控参考文档 (read_resource)、运行声明式 workflow.json DAG (run_workflow)、"
                "通过对话直接编排保存自定义混合工作流技能 (save_workflow) 或删除自定义/示教技能 (delete)。"
            ),
            category="skill",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
        ),
        _skill_manage,
        input_model=SkillManageInput,
    )

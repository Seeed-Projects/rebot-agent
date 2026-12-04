"""Static PlanValidator: DAG acyclicity, skill/schema checks, side-effect retry prohibition,
calibration & safety prechecks, and high-risk confirmation tagging.
"""

from __future__ import annotations

from collections import deque

from pydantic import BaseModel, Field

from rebot_agent.core.config import AppConfig
from rebot_agent.planner.condition_eval import validate_condition_expression
from rebot_agent.planner.plan_schema import FailureAction, TaskPlan
from rebot_agent.safety.states import SafetyState
from rebot_agent.safety.supervisor import SafetySupervisor
from rebot_agent.skills.registry import SkillRegistry
from rebot_agent.skills.sdk import SafetyLevel, SideEffectLevel
from rebot_agent.world.models import WorldSnapshot


class PlanValidationResult(BaseModel):
    valid: bool
    sanitized_plan: TaskPlan | None = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    requires_confirmation: bool = False
    confirmation_reasons: list[str] = Field(default_factory=list)


class PlanValidator:
    """Validates every TaskPlan (both complex LLM plans and Fast Path single-step plans)."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    def validate(
        self,
        plan: TaskPlan,
        *,
        registry: SkillRegistry,
        world: WorldSnapshot,
        safety: SafetySupervisor,
    ) -> PlanValidationResult:
        errors: list[str] = []
        warnings: list[str] = []
        confirm_reasons: list[str] = []

        if not plan.steps:
            errors.append("TaskPlan contains no executable steps.")
            return PlanValidationResult(valid=False, errors=errors)

        sanitized = plan.model_copy(deep=True)
        step_map = {}
        for step in sanitized.steps:
            if step.step_id in step_map:
                errors.append(f"Duplicate step_id '{step.step_id}'.")
            step_map[step.step_id] = step

        # 1. Dependency existence & DAG cycle detection (Kahn's algorithm)
        in_degree = {s.step_id: 0 for s in sanitized.steps}
        adj: dict[str, list[str]] = {s.step_id: [] for s in sanitized.steps}
        for step in sanitized.steps:
            for dep in step.depends_on:
                if dep not in step_map:
                    errors.append(f"Step '{step.step_id}' depends on unknown step '{dep}'.")
                else:
                    adj[dep].append(step.step_id)
                    in_degree[step.step_id] += 1

        queue = deque([sid for sid, deg in in_degree.items() if deg == 0])
        visited = 0
        while queue:
            cur = queue.popleft()
            visited += 1
            for nxt in adj[cur]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)
        if visited != len(sanitized.steps):
            errors.append("TaskPlan dependency graph contains a cycle.")

        has_motion = False
        needs_calibration = False

        # 2. Per-step skill, schema, condition, side-effect, and safety validation
        for step in sanitized.steps:
            skill = registry.get(step.skill_id)
            if skill is None:
                errors.append(f"Step '{step.step_id}' references unregistered skill '{step.skill_id}'.")
                continue
            if not registry.is_enabled(step.skill_id):
                errors.append(f"Step '{step.step_id}' references disabled skill '{step.skill_id}'.")
                continue

            manifest = registry.get_manifest(step.skill_id)

            # Validate parameter schema (skip only dynamic $steps.* placeholders if present)
            concrete_params = {
                k: v for k, v in step.params.items() if not (isinstance(v, str) and v.startswith("$"))
            }
            if len(concrete_params) == len(step.params):
                ok_params, err_or_val = registry.validate_params(step.skill_id, step.params)
                if not ok_params:
                    errors.append(f"Step '{step.step_id}': {err_or_val}")

            # Validate condition AST
            if step.condition:
                ok_cond, cond_msg = validate_condition_expression(step.condition)
                if not ok_cond:
                    errors.append(f"Step '{step.step_id}': {cond_msg}")

            # Physical side-effect blind retry prohibition
            if manifest.side_effect_level in (
                SideEffectLevel.PHYSICAL_STATE_CHANGE,
                SideEffectLevel.CRITICAL,
            ):
                if step.max_retries > 0:
                    warnings.append(
                        f"Step '{step.step_id}' ({step.skill_id}) has physical side effects; "
                        "max_retries forced to 0 to forbid blind retry."
                    )
                    step.max_retries = 0
                if step.on_failure == FailureAction.RETRY_SAFE_ONLY:
                    warnings.append(
                        f"Step '{step.step_id}' changed from retry_safe_only to reperceive_and_replan."
                    )
                    step.on_failure = FailureAction.REPERCEIVE_AND_REPLAN

            # Propagate default expected postconditions from manifest if unspecified
            if not step.expected_postconditions and manifest.expected_postconditions:
                step.expected_postconditions = list(manifest.expected_postconditions)

            if manifest.safety_level != SafetyLevel.READ_ONLY:
                has_motion = True

            if step.skill_id in ("arm.pick_object", "perception.detect_objects", "perception.locate_object"):
                needs_calibration = True

            # High-risk / fragile confirmation checks
            if manifest.requires_confirmation or manifest.safety_level == SafetyLevel.HIGH_RISK or step.requires_confirmation:
                confirm_reasons.append(f"步骤 '{step.title}' 涉及高风险操作 ({step.skill_id})")
            if step.skill_id == "arm.pick_object" and self._config.safety.require_confirmation_for_fragile:
                obj_q = str(step.params.get("object_id", ""))
                obj = world.find_object(obj_q) if obj_q else None
                if obj is not None and obj.fragile:
                    confirm_reasons.append(f"目标物体 '{obj.label}' 标记为易碎/液体物品，需要操作确认")
                if obj is not None and obj.mass_kg >= self._config.safety.high_risk_payload_kg:
                    confirm_reasons.append(
                        f"目标物体 '{obj.label}' 估计重量 {obj.mass_kg}kg 达到高风险阈值"
                    )

            # Static workspace bounds precheck for explicit coordinate moves
            if step.skill_id == "arm.move_to_pose" and all(k in step.params for k in ("x", "y", "z")):
                try:
                    x, y, z = float(step.params["x"]), float(step.params["y"]), float(step.params["z"])
                    if not self._config.workspace.safe_workspace_bounds.contains(x, y, z):
                        errors.append(
                            f"Step '{step.step_id}' target ({x:.3f}, {y:.3f}, {z:.3f}) outside safe workspace."
                        )
                    for kz in self._config.workspace.keep_out_zones:
                        if kz.contains(x, y, z):
                            errors.append(
                                f"Step '{step.step_id}' target intrudes keep-out zone '{kz.zone_id}'."
                            )
                except (TypeError, ValueError):
                    pass

        # 3. Calibration precheck for vision/grasp tasks
        if needs_calibration and not world.calibration_valid:
            errors.append("Camera-to-base calibration is invalid or missing; plan rejected.")

        # 4. Global safety state precheck for motion plans
        if has_motion:
            if safety.state not in (SafetyState.SAFE_IDLE, SafetyState.SAFE_ACTIVE, SafetyState.WARNING):
                errors.append(
                    f"Safety state is '{safety.state.value}'; motion plan cannot be scheduled."
                )
            elif safety.is_motion_blocked:
                errors.append("Motion resources are currently blocked pending settling or safety reset.")

        requires_confirm = sanitized.requires_user_confirmation or bool(confirm_reasons)
        sanitized.requires_user_confirmation = requires_confirm
        if requires_confirm and not sanitized.confirmation_prompt and confirm_reasons:
            sanitized.confirmation_prompt = "；".join(confirm_reasons) + "，是否确认执行？"

        return PlanValidationResult(
            valid=len(errors) == 0,
            sanitized_plan=sanitized if len(errors) == 0 else None,
            errors=errors,
            warnings=warnings,
            requires_confirmation=requires_confirm,
            confirmation_reasons=confirm_reasons,
        )

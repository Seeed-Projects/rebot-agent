"""Static PlanValidator: DAG acyclicity, skill/schema checks, side-effect retry prohibition,
calibration & safety prechecks, and high-risk confirmation tagging.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from rebot_agent.core.config import AppConfig
from rebot_agent.planner.condition_eval import validate_condition_expression
from rebot_agent.planner.plan_schema import FailureAction, TaskPlan
from rebot_agent.planner.reference_resolver import (
    collect_references,
    is_reference_value,
    validate_reference_syntax,
)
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
    """Validates every TaskPlan (both complex LLM plans and Fast Path / Direct Tool single-step plans)."""

    def __init__(
        self,
        config: AppConfig,
        *,
        skill_alias_resolver: Callable[[str], str] | None = None,
        native_tool_spec_resolver: Callable[[str], dict[str, Any] | None] | None = None,
    ) -> None:
        self._config = config
        self._skill_alias_resolver = skill_alias_resolver
        self._native_tool_spec_resolver = native_tool_spec_resolver

    def set_skill_alias_resolver(self, resolver: Callable[[str], str] | None) -> None:
        self._skill_alias_resolver = resolver

    def set_native_tool_spec_resolver(
        self, resolver: Callable[[str], dict[str, Any] | None] | None
    ) -> None:
        self._native_tool_spec_resolver = resolver

    def validate(
        self,
        plan: TaskPlan,
        *,
        registry: SkillRegistry,
        world: WorldSnapshot,
        safety: SafetySupervisor,
        completed_step_ids: set[str] | None = None,
    ) -> PlanValidationResult:
        errors: list[str] = []
        warnings: list[str] = []
        confirm_reasons: list[str] = []

        if not plan.steps:
            errors.append("TaskPlan contains no executable steps.")
            return PlanValidationResult(valid=False, errors=errors)

        sanitized = plan.model_copy(deep=True)
        already_done = set(completed_step_ids or set())
        step_map = {}
        alias_map: dict[str, str] = {}
        for step in sanitized.steps:
            if not step.title:
                step.title = step.step_id
            if step.step_id in step_map:
                errors.append(f"Duplicate step_id '{step.step_id}'.")
            step_map[step.step_id] = step
            if step.save_as:
                alias_map[step.save_as] = step.step_id

        # 1. Dependency existence & DAG cycle detection (Kahn's algorithm)
        in_degree = {s.step_id: 0 for s in sanitized.steps}
        adj: dict[str, list[str]] = {s.step_id: [] for s in sanitized.steps}
        for step in sanitized.steps:
            for dep in step.depends_on:
                if dep in already_done:
                    continue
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

        # 2. Per-step skill, schema, condition, reference, side-effect, and safety validation
        for step in sanitized.steps:
            resolved_sid = step.skill_id
            if registry.get(resolved_sid) is None and self._skill_alias_resolver is not None:
                resolved_sid = self._skill_alias_resolver(resolved_sid)
                step.skill_id = resolved_sid

            skill = registry.get(step.skill_id)
            if skill is None:
                native_spec = (
                    self._native_tool_spec_resolver(step.skill_id)
                    if self._native_tool_spec_resolver is not None
                    else None
                )
                if native_spec is None:
                    errors.append(f"Step '{step.step_id}' references unregistered skill '{step.skill_id}'.")
                    continue
                if not native_spec.get("allowed_in_workflow", False):
                    errors.append(
                        f"Step '{step.step_id}' invokes native tool '{step.skill_id}' which is forbidden inside DAG workflows."
                    )
                    continue
                # Validate references, params, condition & hardware for allowlisted read-only/perception native tool
                refs = collect_references(step.params)
                for ref_expr in refs:
                    ok_ref, ref_msg = validate_reference_syntax(ref_expr)
                    if not ok_ref:
                        errors.append(f"Step '{step.step_id}': {ref_msg}")
                        continue
                    if ref_expr.startswith("$steps."):
                        src_sid = ref_expr.split(".")[1]
                    else:
                        head = ref_expr.split(".")[0]
                        src_sid = alias_map.get(head, head)
                    if src_sid not in step_map and src_sid not in already_done:
                        errors.append(
                            f"Step '{step.step_id}' references unknown step/alias '{src_sid}' in '{ref_expr}'."
                        )
                validate_fn = native_spec.get("validate_params")
                if callable(validate_fn) and not is_reference_value(step.params):
                    ok_p, err_p = validate_fn(step.params)
                    if not ok_p:
                        errors.append(f"Step '{step.step_id}': {err_p}")
                if step.condition:
                    ok_cond, cond_msg = validate_condition_expression(step.condition)
                    if not ok_cond:
                        errors.append(f"Step '{step.step_id}': {cond_msg}")
                req_hw_native = list(native_spec.get("required_hardware") or [])
                if world.hardware_profile is not None and req_hw_native:
                    avail_caps = set(world.hardware_profile.available_capabilities)
                    unavail_map = world.hardware_profile.unavailable_capabilities
                    for cap in req_hw_native:
                        if cap in avail_caps:
                            continue
                        info = unavail_map.get(cap) or {}
                        st = str(info.get("status") or "not_installed")
                        reason = str(info.get("reason") or f"硬件能力 '{cap}' 当前不可用")
                        errors.append(
                            f"Step '{step.step_id}' ({step.skill_id}) requires unavailable hardware "
                            f"'{cap}' ({st}): {reason}"
                        )
                continue
            if not registry.is_enabled(step.skill_id):
                errors.append(f"Step '{step.step_id}' references disabled skill '{step.skill_id}'.")
                continue

            manifest = registry.get_manifest(step.skill_id)

            # Validate any dynamic $steps.* or {"$ref": "..."} expressions safely (zero eval)
            refs = collect_references(step.params)
            for ref_expr in refs:
                ok_ref, ref_msg = validate_reference_syntax(ref_expr)
                if not ok_ref:
                    errors.append(f"Step '{step.step_id}': {ref_msg}")
                    continue
                if ref_expr.startswith("$steps."):
                    src_sid = ref_expr.split(".")[1]
                else:
                    head = ref_expr.split(".")[0]
                    src_sid = alias_map.get(head, head)
                if src_sid not in step_map and src_sid not in already_done:
                    errors.append(
                        f"Step '{step.step_id}' references unknown step/alias '{src_sid}' in '{ref_expr}'."
                    )

            # Validate parameter schema when no unresolved dynamic placeholders remain
            has_dynamic_ref = is_reference_value(step.params)
            if not has_dynamic_ref:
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

            # Hardware peripheral / capability validation per step
            req_hw = manifest.effective_required_hardware()
            cal_caps = (
                "camera_calibrated",
                "eye_in_hand_calibrated",
                "eye_to_hand_calibrated",
                "depth_camera_calibrated",
                "wrist_depth_calibrated",
                "fixed_depth_calibrated",
                "rgb_plane_calibrated",
            )
            requires_any_cal = any(c in req_hw for c in cal_caps)
            if requires_any_cal:
                if "camera_calibrated" in req_hw:
                    if world.hardware_profile is None or "camera" in world.hardware_profile.installed_capabilities:
                        needs_calibration = True
                else:
                    needs_calibration = True
            elif step.skill_id == "vision.inspect" and world.hardware_profile is None:
                needs_calibration = True

            if world.hardware_profile is not None and req_hw:
                avail_caps = set(world.hardware_profile.available_capabilities)
                unavail_map = world.hardware_profile.unavailable_capabilities
                cal_parent = {
                    "camera_calibrated": "camera",
                    "eye_in_hand_calibrated": "wrist_camera",
                    "eye_to_hand_calibrated": "fixed_camera",
                    "depth_camera_calibrated": "depth_camera",
                    "wrist_depth_calibrated": "wrist_depth_camera",
                    "fixed_depth_calibrated": "fixed_depth_camera",
                    "rgb_plane_calibrated": "rgb_camera",
                }
                for cap in req_hw:
                    if cap in avail_caps:
                        continue
                    if cap in cal_parent:
                        parent_cap = cal_parent[cap]
                        cam_info = unavail_map.get(parent_cap) or {}
                        if cam_info.get("status") == "not_installed" and parent_cap in req_hw:
                            # Already reported by missing camera capability check; avoid duplicate noise
                            continue
                        if cap == "camera_calibrated":
                            if cam_info.get("status") == "not_installed":
                                continue
                            needs_calibration = True
                            continue
                    info = unavail_map.get(cap) or {}
                    st = str(info.get("status") or "not_installed")
                    reason = str(info.get("reason") or f"硬件能力 '{cap}' 当前不可用")
                    errors.append(
                        f"Step '{step.step_id}' ({step.skill_id}) requires unavailable hardware "
                        f"'{cap}' ({st}): {reason}"
                    )

            # High-risk / fragile confirmation checks
            if manifest.requires_confirmation or manifest.safety_level == SafetyLevel.HIGH_RISK or step.requires_confirmation:
                confirm_reasons.append(f"步骤 '{step.title}' 涉及高风险操作 ({step.skill_id})")
            if "grasp" in manifest.tags and self._config.safety.require_confirmation_for_fragile:
                obj_q = str(step.params.get("object_id", ""))
                obj = world.find_object(obj_q) if obj_q else None
                if obj is not None and obj.fragile:
                    confirm_reasons.append(f"目标物体 '{obj.label}' 标记为易碎/液体物品，需要操作确认")
                if obj is not None and obj.mass_kg >= self._config.safety.high_risk_payload_kg:
                    confirm_reasons.append(
                        f"目标物体 '{obj.label}' 估计重量 {obj.mass_kg}kg 达到高风险阈值"
                    )

            # Static workspace bounds precheck for explicit coordinate moves
            if (
                step.skill_id == "arm.control"
                and step.params.get("action") == "move_to_pose"
                and all(step.params.get(k) is not None for k in ("x", "y", "z"))
            ):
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

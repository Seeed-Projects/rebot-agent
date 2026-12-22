"""TaskPlanner: structured DAG planning (fast single-step, LLM planner, and dynamic replanner)."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from rebot_agent.core.config import AppConfig
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.models.base import ChatMessage, ModelCapability, ModelRequest
from rebot_agent.models.router import ModelRouter
from rebot_agent.planner.plan_schema import FailureAction, PlanStep, TaskPlan
from rebot_agent.skills.registry import SkillRegistry
from rebot_agent.world.models import WorldSnapshot

logger = logging.getLogger("rebot_agent.planner")


class TaskPlanner:
    """Produces strictly typed TaskPlan (DAG) objects; never executes skills directly."""

    def __init__(
        self,
        config: AppConfig,
        model_router: ModelRouter,
        registry: SkillRegistry,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self._config = config
        self._model_router = model_router
        self._registry = registry
        self._metrics = metrics

    def build_fast_single_step_plan(
        self,
        *,
        goal: str,
        step_id: str,
        title: str,
        skill_id: str,
        params: dict[str, Any] | None = None,
        priority: int = 70,
        expected_postconditions: list[str] | None = None,
    ) -> TaskPlan:
        """Build a 1-step TaskPlan for simple control/emotion commands (still goes through PlanValidator!)."""
        return TaskPlan(
            goal=goal,
            source="fast_path",
            priority=priority,
            max_replan_attempts=0,
            steps=[
                PlanStep(
                    step_id=step_id,
                    title=title,
                    skill_id=skill_id,
                    params=params or {},
                    depends_on=[],
                    expected_postconditions=expected_postconditions or [],
                    on_failure=FailureAction.ABORT,
                    max_retries=0,
                )
            ],
        )

    async def plan(
        self,
        goal: str,
        *,
        world: WorldSnapshot,
        priority: int = 50,
        source: str = "llm_planner",
        failure_context: str | None = None,
    ) -> tuple[TaskPlan, dict[str, Any]]:
        """Generate a structured TaskPlan using ModelRouter with deterministic offline fallback."""
        t0 = time.monotonic()
        tools = self._registry.export_llm_tool_schemas(include_safety_sim=False)
        world_summary = {
            "calibration_valid": world.calibration_valid,
            "calibration_version": world.calibration_version,
            "desk_zones": list(world.desk_zones.keys()),
            "objects": {
                oid: {
                    "label": o.label,
                    "category": o.category,
                    "zone": o.zone,
                    "pose": {"x": o.pose.x, "y": o.pose.y, "z": o.pose.z},
                    "fragile": o.fragile,
                }
                for oid, o in world.objects.items()
            },
            "holding_object": world.gripper_feedback.held_object_hint
            if world.gripper_feedback.is_holding_detected
            else None,
        }

        sys_prompt = (
            "你是办公桌面具身机械臂任务规划器。请严格输出合法 JSON 对象："
            '{"goal": str, "steps": [{"step_id": str, "title": str, "skill_id": str, '
            '"params": dict, "depends_on": [str], "expected_postconditions": [str], '
            '"on_failure": "abort"|"retry_safe_only"|"reperceive_and_replan"|"ask_user"|"skip"}]}.\n'
            f"可用技能: {json.dumps([t['function']['name'] for t in tools], ensure_ascii=False)}\n"
            f"当前世界状态: {json.dumps(world_summary, ensure_ascii=False)}"
        )
        user_msg = goal
        if failure_context:
            user_msg = f"{goal}\n[上一步执行失败/环境变化，请基于最新世界状态重新规划]: {failure_context}"

        capability = ModelCapability.REPLANNING if source == "replan" else ModelCapability.PLANNING
        trace: dict[str, Any] = {"source": source, "fallback_rule_used": False}

        try:
            resp = await self._model_router.complete(
                ModelRequest(
                    capability=capability,
                    messages=[
                        ChatMessage(role="system", content=sys_prompt),
                        ChatMessage(role="user", content=user_msg),
                    ],
                    json_mode=True,
                    context=world_summary,
                )
            )
            trace["provider_id"] = resp.provider_id
            trace["model_name"] = resp.model_name
            trace["model_latency_ms"] = resp.latency_ms
            trace["fallback_used"] = resp.fallback_used

            raw_plan = resp.parsed_json
            if raw_plan is None and resp.content:
                raw_plan = self._extract_json(resp.content)
            if isinstance(raw_plan, dict) and raw_plan.get("steps"):
                plan = TaskPlan(
                    goal=str(raw_plan.get("goal") or goal),
                    source=source,
                    priority=priority,
                    requires_user_confirmation=bool(raw_plan.get("requires_user_confirmation", False)),
                    confirmation_prompt=str(raw_plan.get("confirmation_prompt", "")),
                    steps=[PlanStep.model_validate(s) for s in raw_plan["steps"]],
                    metadata={"provider_id": resp.provider_id, "fallback_used": resp.fallback_used},
                )
                if self._metrics is not None:
                    self._metrics.observe_duration_ms("planning_latency_ms", t0)
                return plan, trace
        except Exception as exc:
            logger.warning("Model planning failed (%s); using deterministic offline rule planner.", exc)
            trace["model_error"] = str(exc)

        # Offline deterministic rule-based planner fallback
        trace["fallback_rule_used"] = True
        plan = self._rule_fallback_plan(goal, world=world, priority=priority, source=source)
        if self._metrics is not None:
            self._metrics.observe_duration_ms("planning_latency_ms", t0)
        return plan, trace

    def _extract_json(self, text: str) -> dict[str, Any] | None:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            obj = json.loads(text[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None

    def _rule_fallback_plan(
        self,
        goal: str,
        *,
        world: WorldSnapshot,
        priority: int,
        source: str,
    ) -> TaskPlan:
        g = goal.lower()
        steps: list[PlanStep] = []

        if any(k in g for k in ("巡检", "整理", "tidy", "演示", "demo")):
            steps = [
                PlanStep(
                    step_id="s1_scan",
                    title="扫描桌面物体",
                    skill_id="vision.inspect",
                    params={},
                    expected_postconditions=["world.objects_fresh"],
                ),
                PlanStep(
                    step_id="s2_home",
                    title="机械臂复位待机",
                    skill_id="arm.control",
                    params={"action": "home", "speed_scale": 0.5},
                    depends_on=["s1_scan"],
                    expected_postconditions=["arm_homed"],
                ),
            ]
        elif any(k in g for k in ("复位", "回位", "home")):
            steps = [
                PlanStep(
                    step_id="s1_home",
                    title="机械臂复位",
                    skill_id="arm.control",
                    params={"action": "home"},
                    expected_postconditions=["arm_homed"],
                )
            ]
        else:
            steps = [
                PlanStep(
                    step_id="s1_detect",
                    title="检测桌面环境",
                    skill_id="vision.inspect",
                    params={},
                    expected_postconditions=["world.objects_fresh"],
                )
            ]

        return TaskPlan(
            goal=goal,
            source=source,
            priority=priority,
            steps=steps,
            metadata={"offline_rule_fallback": True},
        )

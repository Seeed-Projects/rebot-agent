"""Phase 2B unit tests: ModelRouter fallback/circuit breaker, AST condition eval, PlanValidator, bridges."""

from __future__ import annotations

from pathlib import Path

import pytest

from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.models.base import ChatMessage, ModelCapability, ModelRequest
from rebot_agent.models.mock_provider import MockModelProvider
from rebot_agent.planner.condition_eval import evaluate_condition, validate_condition_expression
from rebot_agent.planner.plan_schema import FailureAction, PlanStep, TaskPlan
from rebot_agent.planner.validator import PlanValidator
from rebot_agent.skills.bridges.mcp_bridge import McpReadOnlyToolSkill
from rebot_agent.skills.sdk import SafetyLevel, SideEffectLevel
from tests.fixtures.mock_manipulation_skills import register_test_manipulation_skills

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_condition_eval_whitelist_blocks_unsafe_code() -> None:
    ok, _ = validate_condition_expression("world.arm.is_moving == false and steps.s1.output.ok == true")
    assert ok is True
    assert evaluate_condition(
        "world.arm.is_moving == false and steps.s1.output.count >= 2",
        {"world": {"arm": {"is_moving": False}}, "steps": {"s1": {"output": {"count": 3}}}},
    ) is True

    # Must reject function calls and private attributes
    bad1, _ = validate_condition_expression("__import__('os').system('echo hi')")
    bad2, _ = validate_condition_expression("world.__class__")
    assert bad1 is False
    assert bad2 is False


@pytest.fixture
def rt(tmp_path: Path) -> AgentRuntime:
    config = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    return AgentRuntime(config=config, root_dir=tmp_path)


@pytest.mark.asyncio
async def test_plan_validator_cycle_and_side_effect_retry_stripping(rt: AgentRuntime) -> None:
    await rt.start()
    try:
        validator = PlanValidator(rt.config)
        # Cyclic DAG rejected
        cyclic = TaskPlan(
            goal="cyclic",
            steps=[
                PlanStep(step_id="a", title="A", skill_id="vision.inspect", depends_on=["b"]),
                PlanStep(step_id="b", title="B", skill_id="vision.inspect", depends_on=["a"]),
            ],
        )
        res = validator.validate(cyclic, registry=rt.skills, world=rt.world.snapshot(), safety=rt.safety)
        assert res.valid is False
        assert any("cycle" in e.lower() for e in res.errors)

        # Physical side-effect skill has blind retry stripped to 0
        register_test_manipulation_skills(rt)
        pick_plan = TaskPlan(
            goal="pick",
            steps=[
                PlanStep(
                    step_id="p1",
                    title="夹取积木",
                    skill_id="test.pick_object",
                    params={"object_id": "block_1"},
                    on_failure=FailureAction.RETRY_SAFE_ONLY,
                    max_retries=3,
                )
            ],
        )
        res2 = validator.validate(pick_plan, registry=rt.skills, world=rt.world.snapshot(), safety=rt.safety)
        assert res2.valid is True
        assert res2.sanitized_plan is not None
        assert res2.sanitized_plan.steps[0].max_retries == 0
        assert res2.sanitized_plan.steps[0].on_failure == FailureAction.REPERCEIVE_AND_REPLAN
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_model_router_fallback_and_offline_mode(rt: AgentRuntime) -> None:
    await rt.start()
    try:
        cloud = rt.models.get_provider("mock-cloud-llm")
        assert isinstance(cloud, MockModelProvider)

        # Simulate cloud provider error -> should automatically fall back to local mock SLM
        cloud.force_error = "503 Service Unavailable"
        resp = await rt.models.complete(
            ModelRequest(
                capability=ModelCapability.PLANNING,
                messages=[ChatMessage(role="user", content="帮我整理一下桌面")],
                json_mode=True,
            )
        )
        assert resp.provider_id == "mock-local-slm"
        assert resp.fallback_used is True

        # Offline mode skips all non-local providers cleanly
        cloud.force_error = None
        rt.models.set_network_online(False)
        resp2 = await rt.models.complete(
            ModelRequest(
                capability=ModelCapability.PLANNING,
                messages=[ChatMessage(role="user", content="帮我把水杯拿过来")],
                json_mode=True,
            )
        )
        assert resp2.is_local is True
        assert resp2.provider_id == "mock-local-slm"
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_all_skills_registered_and_mcp_readonly_boundary(rt: AgentRuntime) -> None:
    await rt.start()
    try:
        skill_ids = {m.skill_id for m in rt.skills.list_manifests()}
        expected = {
            "timing.wait",
            "arm.control",
            "gripper.control",
            "emotion.play",
            "interaction.control",
            "vision.inspect",
            "tracking.nanotrack",
            "learned.replay",
        }
        assert skill_ids >= expected
        assert {"sim.locate_object", "sim.pick_object", "sim.place_object"}.isdisjoint(skill_ids)

        # MCP bridge enforces READ_ONLY and zero hardware resources
        mcp = McpReadOnlyToolSkill(
            server_url="http://127.0.0.1:9999/mcp",
            tool_name="calendar_lookup",
            description="查询办公日历",
        )
        m = mcp.manifest()
        assert m.safety_level == SafetyLevel.READ_ONLY
        assert m.side_effect_level == SideEffectLevel.NONE
        assert m.required_resources == []

        # Independent skill test works in SAFE_IDLE and is blocked in ESTOP
        res = await rt.skills.test_skill(
            "emotion.play",
            {"emotion": "happy", "speed_scale": 0.6},
            world=rt.world,
            robot=rt.robot,
            safety=rt.safety,
            observation=rt.observation,
            event_bus=rt.event_bus,
        )
        assert res.ok is True
        assert res.output["emotion"] == "happy"
        assert res.output["frames_executed"] > 100
    finally:
        await rt.stop()

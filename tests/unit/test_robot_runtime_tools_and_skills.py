"""Unit tests for RobotRuntime: ToolManager, SkillManager, ControlLease, Dual-Mode & DAG $ref."""

from __future__ import annotations

from pathlib import Path

import pytest

from rebot_agent.core.config import load_config
from rebot_agent.executor.engine import TaskState
from rebot_agent.hardware.mock_robot import MockRobotAdapter
from rebot_agent.planner.plan_schema import PlanStep, TaskPlan
from rebot_agent.planner.reference_resolver import resolve_params
from rebot_agent.robot_runtime.lease import CallerContext, LeaseScope
from rebot_agent.robot_runtime.runtime import RobotRuntime
from tests.fixtures.mock_manipulation_skills import register_test_manipulation_skills

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_runtime(tmp_path: Path, *, delay: float = 0.004) -> RobotRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    return RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=delay)


@pytest.mark.asyncio
async def test_direct_tool_calling_enforces_safety_postcondition_and_no_blind_retry(
    tmp_path: Path,
) -> None:
    """Direct Tool Calling MUST go through PlanValidator + TaskExecutor + PostConditionVerifier."""
    rrt = _make_runtime(tmp_path)
    await rrt.start()
    try:
        # 1. ToolRegistry never exposes safety reset / estop clear to Agents
        all_names = {s.name for s in rrt.tool_registry.list_specs(enabled_only=False, include_safety_sim=True)}
        assert "reset_safety" not in all_names
        assert "clear_estop_latch" not in all_names

        # 2. Direct tool call on fragile cup triggers confirmation gate (cannot bypass PlanValidator!)
        _, pick_skill, _ = register_test_manipulation_skills(rrt)
        res_fragile = await rrt.call_tool("test_pick_object", {"object_id": "cup_1", "wait": True})
        assert res_fragile.ok is True
        assert res_fragile.status == "awaiting_confirmation"
        assert res_fragile.task_id is not None

        # Cancel pending confirmation cleanly
        res_cancel = await rrt.call_tool("task_control", {"action": "cancel", "task_id": res_fragile.task_id})
        assert res_cancel.ok is True

        # 3. Direct pick on empty grasp -> PostConditionVerifier fails it AND dispatch_count == 1!
        robot = rrt.robot
        assert isinstance(robot, MockRobotAdapter)
        pick_skill.reset_dispatch_count()

        robot.inject_empty_grasp("pen_1", enabled=True)
        res_empty = await rrt.call_tool("test_pick_object", {"object_id": "pen_1", "wait": True})
        assert res_empty.ok is False
        assert res_empty.status == "failed"
        assert pick_skill.dispatch_count == 1
        assert all(v is None for v in rrt.executor.resource_locks_snapshot().values())
    finally:
        await rrt.stop()


@pytest.mark.asyncio
async def test_control_lease_epoch_fencing_blocks_stale_harness(tmp_path: Path) -> None:
    """When control lease moves to a new harness, stale epoch callers get LEASE_REVOKED on mutating tools."""
    rrt = _make_runtime(tmp_path)
    await rrt.start()
    try:
        lease1 = rrt.leases.acquire("pydantic_ai", holder_type="harness", scope=LeaseScope.FULL_MOTION)
        stale_caller = CallerContext(
            caller_id="pydantic_ai",
            caller_type="harness",
            scope=LeaseScope.FULL_MOTION,
            lease_epoch=lease1.epoch,
            trusted_internal=False,
        )

        # Active lease holder succeeds on mutating tool
        ok_res = await rrt.call_tool("arm_control", {"action": "home", "wait": True}, caller=stale_caller)
        assert ok_res.ok is True

        # Switch lease to claude_code -> epoch advances
        lease2 = rrt.leases.acquire("claude_code", holder_type="harness", scope=LeaseScope.FULL_MOTION)
        assert lease2.epoch > lease1.epoch

        # Old caller is blocked on mutating tool with LEASE_REVOKED
        blocked = await rrt.call_tool("arm_control", {"action": "home", "wait": True}, caller=stale_caller)
        assert blocked.ok is False
        assert blocked.error_code == "LEASE_REVOKED"

        # Read-only state queries remain allowed for observability
        ro = await rrt.call_tool("robot_state", {"scope": "robot"}, caller=stale_caller)
        assert ro.ok is True

        # New lease holder succeeds
        new_caller = CallerContext(
            caller_id="claude_code",
            caller_type="harness",
            scope=LeaseScope.FULL_MOTION,
            lease_epoch=lease2.epoch,
            trusted_internal=False,
        )
        ok_new = await rrt.call_tool("arm_control", {"action": "home", "wait": True}, caller=new_caller)
        assert ok_new.ok is True
    finally:
        await rrt.stop()


@pytest.mark.asyncio
async def test_skill_manager_progressive_disclosure_path_safety_and_workflow(tmp_path: Path) -> None:
    """SkillManager scans SKILL.md, blocks path traversal, supports CRUD & executes workflow.json."""
    rrt = _make_runtime(tmp_path)
    await rrt.start()
    try:
        catalog = rrt.skill_manager.get_catalog()
        names = {c.name for c in catalog}
        assert {"desk-inspection", "voice-control-demo", "b601-emotion"}.issubset(names)
        assert {"pick-and-place", "tidy-desk"}.isdisjoint(names)

        # Progressive load full SKILL.md
        demo = rrt.skill_manager.load_skill("voice-control-demo")
        assert demo is not None
        assert demo.workflow is not None
        assert len(demo.body) > 20

        # Path traversal MUST be rejected
        with pytest.raises(ValueError, match="traversal|denied|outside"):
            rrt.skill_manager.read_resource("voice-control-demo", "../../../etc/passwd")

        # Save a custom SKILL.md into isolated tmp data/skills/custom/
        saved = rrt.skill_manager.save_doc_skill(
            name="custom-desk-check",
            description="自定义桌面巡检指导技能",
            body="## 执行步骤\n1. 先调用 `vision_inspect`。\n2. 播报结果。",
            tags=["custom", "inspection"],
            required_tools=["vision_inspect"],
            workflow={
                "goal": "自定义巡检",
                "steps": [
                    {
                        "step_id": "s_scan",
                        "title": "扫描桌面",
                        "tool": "vision_inspect",
                        "args": {},
                    }
                ],
            },
        )
        assert saved.name == "custom-desk-check"
        assert saved.origin == "custom"

        # Run workflow.json via skill_manage(action='run_workflow') MCP tool
        wf_res = await rrt.call_tool(
            "skill_manage",
            {"action": "run_workflow", "skill_name": "custom-desk-check", "wait": True},
        )
        assert wf_res.ok is True
        assert wf_res.status == "success"
        assert wf_res.task_id is not None

        # Delete custom skill cleanly
        rrt.skill_manager.delete_doc_skill("custom-desk-check")
        assert rrt.skill_manager.load_skill("custom-desk-check") is None

        # Built-in SKILL.md cannot be deleted
        with pytest.raises(ValueError):
            rrt.skill_manager.delete_doc_skill("desk-inspection")
    finally:
        await rrt.stop()


@pytest.mark.asyncio
async def test_reference_resolver_and_replace_remaining_plan_optimistic_lock(tmp_path: Path) -> None:
    """DAG supports save_as + {$ref} variable resolution and optimistic revision replacement."""
    # Unit test safe zero-eval resolver
    resolved = resolve_params(
        {
            "x": {"$ref": "loc.pose.x"},
            "nested": [{"y": "$steps.s1.output.pose.y"}],
            "literal": "keep",
        },
        step_outputs={"s1": {"pose": {"x": 0.35, "y": -0.12}}},
        blackboard={"loc": {"pose": {"x": 0.35, "y": -0.12}}},
    )
    assert resolved["x"] == pytest.approx(0.35)
    assert resolved["nested"][0]["y"] == pytest.approx(-0.12)
    assert resolved["literal"] == "keep"

    # End-to-end DAG with save_as + $ref and replace_remaining_plan
    rrt = _make_runtime(tmp_path)
    await rrt.start()
    try:
        register_test_manipulation_skills(rrt)
        plan = TaskPlan(
            goal="定位并移动到积木上方",
            steps=[
                PlanStep(
                    step_id="s1",
                    title="定位积木",
                    skill_id="test.locate_object",
                    params={"target": "block_1", "refresh_vision": True},
                    save_as="blk",
                ),
                PlanStep(
                    step_id="s2",
                    title="移动到积木上方",
                    skill_id="arm.control",
                    params={
                        "action": "move_to_pose",
                        "x": {"$ref": "blk.pose.x"},
                        "y": {"$ref": "blk.pose.y"},
                        "z": 0.20,
                    },
                    depends_on=["s1"],
                ),
            ],
        )
        rec = await rrt.executor.submit_plan(plan, auto_confirm=True)
        final = await rrt.executor.wait_for_task(rec.task_id)
        assert final.state == TaskState.SUCCEEDED
        assert "blk" in final.blackboard

        # Test optimistic revision conflict on AWAITING_CONFIRM task
        fragile_plan = TaskPlan(
            goal="易碎品任务",
            steps=[
                PlanStep(
                    step_id="p1",
                    title="夹水杯",
                    skill_id="test.pick_object",
                    params={"object_id": "cup_1"},
                )
            ],
        )
        rec2 = await rrt.executor.submit_plan(fragile_plan, auto_confirm=False)
        assert rec2.state == TaskState.AWAITING_CONFIRM
        assert rec2.revision == 1

        # Wrong revision -> rejected via tool
        bad_rep = await rrt.call_tool(
            "plan_execute",
            {
                "action": "replace_remaining",
                "task_id": rec2.task_id,
                "expected_revision": 999,
                "reason": "stale revision test",
                "steps": [
                    {"step_id": "h1", "title": "复位", "skill_id": "arm.control", "params": {"action": "home"}}
                ],
            },
        )
        assert bad_rep.ok is False
        assert bad_rep.error_code == "REVISION_OR_VALIDATION_ERROR"

        # Correct revision -> succeeds and bumps revision to 2
        good_rep = await rrt.call_tool(
            "plan_execute",
            {
                "action": "replace_remaining",
                "task_id": rec2.task_id,
                "expected_revision": 1,
                "reason": "replace fragile with home",
                "steps": [
                    {"step_id": "h1", "title": "复位", "skill_id": "arm.control", "params": {"action": "home"}}
                ],
            },
        )
        assert good_rep.ok is True
        assert good_rep.revision == 2
        await rrt.call_tool("task_control", {"action": "cancel", "task_id": rec2.task_id})
    finally:
        await rrt.stop()

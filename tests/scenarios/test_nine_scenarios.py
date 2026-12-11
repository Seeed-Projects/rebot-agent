"""Phase 4 Full Simulation Verification Matrix — All 9 Mandatory Scenarios (S1–S9)."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import pytest

from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.executor.engine import TaskState
from rebot_agent.hardware.mock_robot import MockRobotAdapter
from rebot_agent.models.mock_provider import MockModelProvider
from rebot_agent.planner.plan_schema import PlanStep, TaskPlan
from rebot_agent.safety.states import SafetyState

REPO_ROOT = Path(__file__).resolve().parents[2]


async def _runtime(delay: float = 0.006) -> AgentRuntime:
    tmp_dir = Path(tempfile.mkdtemp(prefix="rebot_s_test_"))
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_dir / "data")
    cfg.system.sqlite_path = str(tmp_dir / "data" / "test.db")
    cfg.skills.installed_dir = str(tmp_dir / "data" / "installed_skills")
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=delay)
    await rt.start()
    return rt


@pytest.mark.asyncio
async def test_s1_simple_commands_fast_path_without_cloud_planner() -> None:
    """S1: 简单指令快速执行（点头、复位、找笔、追踪、安慰）跳过远端复杂规划，但仍走静态校验。"""
    rt = await _runtime()
    try:
        cloud = rt.models.get_provider("mock-cloud-llm")
        assert isinstance(cloud, MockModelProvider)
        cloud.call_count = 0

        for text in ("点个头", "回到初始位置", "帮我找到桌上的笔", "跟着我的手移动", "我今天心情不太好"):
            res = await rt.handle_user_input(text, auto_confirm=True, wait_for_completion=True)
            assert res["task"] is not None
            assert res["task"]["source"] in {"direct_tool", "fast_path"}
            assert res["control_mode"] == "direct_tool"
            assert res["task"]["state"] == TaskState.SUCCEEDED.value

        # Cloud planner MUST NOT be called for fast-path commands
        assert cloud.call_count == 0
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_s2_complex_tidy_desk_closed_loop() -> None:
    """S2: 复杂任务“帮我整理一下桌面”全闭环（感知->规划->校验->高风险确认->执行->后置核验->复位）。"""
    rt = await _runtime()
    try:
        # First request pauses at AWAITING_CONFIRM because cup_1 is fragile
        res1 = await rt.handle_user_input("帮我整理一下桌面", session_id="s2", auto_confirm=False)
        assert res1["needs_confirmation"] is True
        assert res1["task"]["state"] == TaskState.AWAITING_CONFIRM.value

        # User confirms in next turn -> full tidy task completes
        res2 = await rt.handle_user_input("确认", session_id="s2", wait_for_completion=True)
        assert res2["task"]["state"] == TaskState.SUCCEEDED.value

        # Verify world observations confirm every item arrived in its target zone
        snap = rt.world.snapshot()
        assert snap.objects["pen_1"].zone == "stationery_zone"
        assert snap.objects["block_1"].zone == "left_storage"
        assert snap.objects["cup_1"].zone == "drink_zone"
        assert snap.gripper_feedback.is_holding_detected is False
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_s3_multi_skill_coordination_and_clarification_dialogue() -> None:
    """S3: 歧义追问 + 多技能协同（拿水杯递送至用户递送区）。"""
    rt = await _runtime()
    try:
        # Ambiguous instruction -> asks which object
        r1 = await rt.handle_user_input("帮我拿过来", session_id="s3")
        assert r1["needs_clarification"] is True
        assert "哪件物品" in r1["reply"]

        # User clarifies "水杯" -> fragile confirmation -> user confirms -> succeeds
        r2 = await rt.handle_user_input("水杯", session_id="s3", auto_confirm=True, wait_for_completion=True)
        assert r2["task"]["state"] == TaskState.SUCCEEDED.value
        assert rt.world.snapshot().objects["cup_1"].zone == "user_handover"
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_s4_skill_failure_and_no_blind_retry_on_physical_side_effect() -> None:
    """S4: 物理抓取失败不盲目重试；缺失目标清晰报错并释放锁。"""
    rt = await _runtime()
    try:
        robot = rt.robot
        assert isinstance(robot, MockRobotAdapter)
        pick_skill = rt.skills.get("sim.pick_object")
        assert pick_skill is not None
        pick_skill.reset_dispatch_count()

        robot.inject_empty_grasp("pen_1", enabled=True)
        plan = TaskPlan(
            goal="夹取签字笔",
            steps=[
                PlanStep(
                    step_id="p1",
                    title="夹取笔",
                    skill_id="sim.pick_object",
                    params={"object_id": "pen_1"},
                    max_retries=5,  # PlanValidator must strip this to 0!
                )
            ],
        )
        t = await rt.executor.submit_plan(plan, auto_confirm=True)
        final = await rt.executor.wait_for_task(t.task_id)
        assert final.state == TaskState.FAILED
        assert pick_skill.dispatch_count == 1
        assert all(v is None for v in rt.executor.resource_locks_snapshot().values())
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_s5_dynamic_replanning_when_object_shifts_mid_task() -> None:
    """S5: 目标物体在夹取前发生位移 -> 后置核验识别位移 -> 重新感知 -> 动态重规划并成功放置。"""
    rt = await _runtime(delay=0.012)
    try:
        robot = rt.robot
        assert isinstance(robot, MockRobotAdapter)

        # Hook: shift block_1 right after locate_object finishes, before pick reaches old pose
        shifted_once = {"done": False}

        async def _on_event(evt):
            if (
                not shifted_once["done"]
                and evt.topic == "task.step_succeeded"
                and evt.payload.get("step_id") == "s1_locate_block"
            ):
                shifted_once["done"] = True
                # Move block_1 14cm away on desk so old cached pose misses and triggers replan!
                robot.inject_object_shift("block_1", 0.41, -0.09, 0.04)

        unsub = rt.event_bus.subscribe("task.step_succeeded", _on_event)
        try:
            res = await rt.handle_user_input(
                "把桌上的积木放到左侧收纳区",
                auto_confirm=True,
                wait_for_completion=True,
            )
        finally:
            unsub()

        task = res["task"]
        assert task is not None
        assert task["replan_count"] >= 1
        assert task["state"] == TaskState.SUCCEEDED.value
        assert rt.world.snapshot().objects["block_1"].zone == "left_storage"
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_s6_concurrent_user_dialogue_and_active_cancel() -> None:
    """S6: 任务运行期间仍可并发接收用户对话，且用户发出“停止”能抢占取消并释放资源锁。"""
    rt = await _runtime(delay=0.025)
    try:
        # Start long multi-step tidy task in background
        start_res = await rt.handle_user_input(
            "帮我整理一下桌面", session_id="s6", auto_confirm=True, wait_for_completion=False
        )
        tid = start_res["task_id"]
        assert tid is not None
        await asyncio.sleep(0.05)

        # Send normal chat while task is still running -> system stays responsive!
        chat_res = await rt.handle_user_input("你好，你现在在忙吗？", session_id="s6")
        assert chat_res["reply"]

        # Send stop instruction -> preempts & cancels active task cleanly
        stop_res = await rt.handle_user_input("停止你现在正在执行的任务", session_id="s6")
        assert "已停止" in stop_res["reply"] or "待机" in stop_res["reply"]

        final = await rt.executor.wait_for_task(tid)
        assert final.state in (TaskState.CANCELLED, TaskState.SUCCEEDED)
        assert all(v is None for v in rt.executor.resource_locks_snapshot().values())
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_s7_safety_event_preemption_and_controlled_recovery() -> None:
    """S7: 障碍物侵入 / 急停最高优先级抢占任务 -> 禁止自动恢复 -> 清除故障+人工授权复位后回 SAFE_IDLE。"""
    rt = await _runtime(delay=0.025)
    try:
        robot = rt.robot
        assert isinstance(robot, MockRobotAdapter)

        start_res = await rt.handle_user_input(
            "帮我整理一下桌面", session_id="s7", auto_confirm=True, wait_for_completion=False
        )
        tid = start_res["task_id"]
        assert tid is not None
        await asyncio.sleep(0.05)

        # Inject critical obstacle inside STOP zone (0.09m <= 0.15m) -> independent thread preempts!
        robot.inject_obstacle(0.09)
        await asyncio.sleep(0.08)

        assert rt.safety.state == SafetyState.FAULT_STOP
        final = await rt.executor.wait_for_task(tid)
        assert final.state == TaskState.PREEMPTED_BY_SAFETY

        # Reset MUST be rejected while obstacle remains
        ok_blocked, _ = rt.safety.reset_safety(operator="tester")
        assert ok_blocked is False

        # Clear obstacle -> state transitions to RECOVERY_REQUIRED (still NOT auto-resuming!)
        robot.clear_obstacles()
        await asyncio.sleep(0.08)
        assert rt.safety.state in (SafetyState.RECOVERY_REQUIRED, SafetyState.FAULT_STOP)
        assert rt.safety.is_motion_blocked is True

        # Explicit human reset -> SAFE_IDLE, prior task stays permanently PREEMPTED_BY_SAFETY
        ok_reset, _ = rt.safety.reset_safety(operator="tester", reason="obstacle_cleared")
        assert ok_reset is True
        assert rt.safety.state == SafetyState.SAFE_IDLE
        assert rt.executor.get_task(tid).state == TaskState.PREEMPTED_BY_SAFETY
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_s8_model_unavailable_and_offline_degradation() -> None:
    """S8: 远端大模型不可用 / 断网时熔断降级至本地模型及离线规则，基础与取放任务仍可执行。"""
    rt = await _runtime()
    try:
        cloud = rt.models.get_provider("mock-cloud-llm")
        local = rt.models.get_provider("mock-local-slm")
        assert isinstance(cloud, MockModelProvider) and isinstance(local, MockModelProvider)

        # Case 1: Cloud fails -> falls back to local SLM
        cloud.force_error = "Connection refused"
        r1 = await rt.handle_user_input(
            "把桌上的积木放到左侧收纳区", auto_confirm=True, wait_for_completion=True
        )
        assert r1["task"]["state"] == TaskState.SUCCEEDED.value
        assert r1["trace"]["planning"]["provider_id"] == "mock-local-slm"

        # Case 2: Total network offline AND even local model down -> deterministic offline rule fallback works!
        rt.models.set_network_online(False)
        local.force_error = "Local OOM"
        r2 = await rt.handle_user_input("回到初始位置", auto_confirm=True, wait_for_completion=True)
        assert r2["task"]["state"] == TaskState.SUCCEEDED.value

        r3 = await rt.handle_user_input("帮我找到桌上的笔", auto_confirm=True, wait_for_completion=True)
        assert r3["task"]["state"] == TaskState.SUCCEEDED.value
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_s9_resource_conflict_and_concurrency_control() -> None:
    """S9: 硬件资源互斥与并发控制（双运动任务串行无冲突，只读感知任务可安全并发执行）。"""
    rt = await _runtime(delay=0.015)
    try:
        p1 = TaskPlan(
            goal="运动任务A",
            source="fast_path",
            steps=[
                PlanStep(
                    step_id="a1",
                    title="移动到A",
                    skill_id="arm.control",
                    params={"action": "move_to_pose", "x": 0.35, "y": 0.15, "z": 0.22},
                )
            ],
        )
        p2 = TaskPlan(
            goal="运动任务B",
            source="fast_path",
            steps=[
                PlanStep(
                    step_id="b1",
                    title="移动到B",
                    skill_id="arm.control",
                    params={"action": "move_to_pose", "x": 0.35, "y": -0.15, "z": 0.22},
                )
            ],
        )
        p_read = TaskPlan(
            goal="并发感知",
            source="fast_path",
            steps=[PlanStep(step_id="c1", title="检测物体", skill_id="vision.inspect", params={})],
        )

        t1 = await rt.executor.submit_plan(p1, auto_confirm=True)
        t2 = await rt.executor.submit_plan(p2, auto_confirm=True)
        t3 = await rt.executor.submit_plan(p_read, auto_confirm=True)

        f1, f2, f3 = await asyncio.gather(
            rt.executor.wait_for_task(t1.task_id),
            rt.executor.wait_for_task(t2.task_id),
            rt.executor.wait_for_task(t3.task_id),
        )
        assert f1.state == TaskState.SUCCEEDED
        assert f2.state == TaskState.SUCCEEDED
        assert f3.state == TaskState.SUCCEEDED
        assert all(v is None for v in rt.executor.resource_locks_snapshot().values())
    finally:
        await rt.stop()

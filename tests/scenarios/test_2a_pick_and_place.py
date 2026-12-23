"""Phase 2A Mandatory Acceptance Tests (Single-Object Pick-and-Place & Grasp Plugin Contract).

Per PLAN.md Section 八 (2A 取放验收):
1. 正常放置: Post-action observation identifies specific block and confirms it entered left_storage
   before task is marked SUCCEEDED.
2. 夹空但插件返回成功: Inject observation "block still at original pose" even though pick plugin
   reports success -> Executor stops subsequent carry/place, re-perceives, records failure reason,
   and pick command is sent EXACTLY ONCE (dispatch_count == 1).
3. 运动中取消: Mock SDK returns early while controller feedback still reports moving; simultaneously
   submit a second motion command -> ZERO dispatches of second command before settling confirmation!
   Verify BOTH:
   - (3a) Arm settles -> lock released -> subsequent motion accepted
   - (3b) Settling feedback times out -> enters FAULT_STOP, continues blocking motion until
          fault cleared + human reset + self-check.
4. Grasp plugin contract check & calibration mismatch blocking.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import pytest

from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.executor.engine import StepState, TaskState
from rebot_agent.hardware.mock_robot import MockRobotAdapter
from rebot_agent.planner.plan_schema import FailureAction, PlanStep, TaskPlan
from rebot_agent.safety.states import SafetyState
from rebot_agent.skills.contracts.grasp_plugin import (
    ContractVerificationStatus,
    validate_grasp_plugin_contract,
)
from tests.fixtures.mock_manipulation_skills import register_test_manipulation_skills

REPO_ROOT = Path(__file__).resolve().parents[2]


def _block_pick_place_plan() -> TaskPlan:
    return TaskPlan(
        goal="把桌上的积木放到左侧收纳区",
        steps=[
            PlanStep(
                step_id="s1_locate_block",
                title="定位蓝色积木",
                skill_id="test.locate_object",
                params={"target": "block_1", "refresh_vision": True},
            ),
            PlanStep(
                step_id="s2_pick_block",
                title="夹取蓝色积木",
                skill_id="test.pick_object",
                params={"object_id": "block_1"},
                depends_on=["s1_locate_block"],
                expected_postconditions=["holding_object"],
                on_failure=FailureAction.REPERCEIVE_AND_REPLAN,
            ),
            PlanStep(
                step_id="s3_place_block",
                title="将积木放入左侧收纳区",
                skill_id="test.place_object",
                params={"object_id": "block_1", "target_zone": "left_storage"},
                depends_on=["s2_pick_block"],
                expected_postconditions=["object_in_target_zone", "gripper_empty"],
                on_failure=FailureAction.ABORT,
            ),
        ],
    )


async def _make_runtime(motion_step_delay_sec: float = 0.01) -> AgentRuntime:
    tmp_dir = Path(tempfile.mkdtemp(prefix="rebot_2a_test_"))
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_dir / "data")
    cfg.system.sqlite_path = str(tmp_dir / "data" / "test.db")
    cfg.skills.installed_dir = str(tmp_dir / "data" / "installed_skills")
    rt = AgentRuntime(
        config=cfg,
        root_dir=REPO_ROOT,
        motion_step_delay_sec=motion_step_delay_sec,
    )
    await rt.start()
    return rt


@pytest.mark.asyncio
async def test_2a_acceptance_1_normal_pick_and_place_verified_by_observation() -> None:
    """2A 验收 1：正常放置 — 动作后新观测确认蓝色积木进入左侧收纳区，任务才标记 SUCCEEDED。"""
    rt = await _make_runtime()
    try:
        register_test_manipulation_skills(rt)
        rec = await rt.executor.submit_plan(_block_pick_place_plan(), auto_confirm=True)
        final = await rt.executor.wait_for_task(rec.task_id)
        assert final.state == TaskState.SUCCEEDED

        # Verify post-action sensor observation (independent of skill receipt) confirms block_1 in left_storage
        snap = rt.world.snapshot()
        block = snap.objects.get("block_1")
        assert block is not None
        assert block.zone == "left_storage"
        assert snap.gripper_feedback.is_holding_detected is False
        assert final.steps["s3_place_block"].verification_outcome == "verified"
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_2a_acceptance_2_empty_grasp_plugin_reports_success_halted_single_dispatch() -> None:
    """2A 验收 2：夹空但插件返回成功 — 停止后续搬运、重感知记录失败原因，抓取命令只发送一次。"""
    rt = await _make_runtime()
    try:
        robot = rt.robot
        assert isinstance(robot, MockRobotAdapter)
        _, pick_skill, place_skill = register_test_manipulation_skills(rt)
        pick_skill.reset_dispatch_count()
        place_skill.reset_dispatch_count()

        # Inject empty grasp: pick skill returns ok=True, but block_1 physically stays on table!
        robot.inject_empty_grasp("block_1", enabled=True)

        rec = await rt.executor.submit_plan(_block_pick_place_plan(), auto_confirm=True)
        final = await rt.executor.wait_for_task(rec.task_id)
        assert final.state == TaskState.FAILED
        assert "Empty grasp detected" in final.failure_reason

        # Pick command MUST be sent EXACTLY ONCE (no blind retry, no replan resend)
        assert pick_skill.dispatch_count == 1
        # Subsequent place step MUST NOT execute
        assert place_skill.dispatch_count == 0
        assert final.steps["s3_place_block"].state == StepState.PENDING

        # Re-perception refreshed WorldState showing block_1 still at work_center, not left_storage
        snap = rt.world.snapshot()
        assert snap.objects["block_1"].zone == "work_center"
        assert snap.gripper_feedback.is_holding_detected is False
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_2a_acceptance_3a_cancel_during_motion_blocks_second_cmd_until_settled() -> None:
    """2A 验收 3a：运动中取消（SDK 提前返回但反馈仍在减速）— 停稳确认前第二条运动下发次数为 0，停稳后释放锁。"""
    rt = await _make_runtime(motion_step_delay_sec=0.03)
    try:
        robot = rt.robot
        assert isinstance(robot, MockRobotAdapter)
        rt.config.hardware.settling.hold_duration_sec = 0.06
        rt.config.hardware.settling.confirm_timeout_sec = 1.0
        # Configure SDK to return early while arm continues decelerating for 0.18s
        robot.inject_early_sdk_return_with_trailing_motion(0.18)

        plan1 = TaskPlan(
            goal="长距离移动",
            source="fast_path",
            steps=[
                PlanStep(
                    step_id="m1",
                    title="移动到右侧",
                    skill_id="arm.control",
                    params={"action": "move_to_pose", "x": 0.45, "y": -0.25, "z": 0.20, "speed_scale": 0.5},
                )
            ],
        )
        t1 = await rt.executor.submit_plan(plan1, auto_confirm=True)
        # Wait until arm actually starts moving
        for _ in range(30):
            if robot.read_arm_state().is_moving:
                break
            await asyncio.sleep(0.01)

        # Start cancelling Task 1 while simultaneously attempting a second motion command!
        cancel_coro = asyncio.create_task(rt.executor.cancel_task(t1.task_id, reason="Mid-motion cancel"))
        await asyncio.sleep(0.03)  # Now inside CANCELLING & trailing deceleration window

        count_before_second = robot.motion_dispatch_count
        plan2 = TaskPlan(
            goal="并发第二条运动",
            source="fast_path",
            steps=[
                PlanStep(
                    step_id="m2",
                    title="抢占移动",
                    skill_id="arm.control",
                    params={"action": "move_to_pose", "x": 0.30, "y": 0.15, "z": 0.22},
                )
            ],
        )
        t2_during = await rt.executor.submit_plan(plan2, auto_confirm=True)
        # Second motion command MUST be rejected/blocked with ZERO hardware dispatches!
        assert t2_during.state == TaskState.FAILED
        assert robot.motion_dispatch_count == count_before_second

        # Wait for Task 1 settling confirmation to complete
        t1_final = await cancel_coro
        assert t1_final.state == TaskState.CANCELLED
        assert rt.safety.state == SafetyState.SAFE_IDLE
        assert rt.safety.is_motion_blocked is False

        # After settling, lock is released and a new motion command succeeds cleanly
        t3_after = await rt.executor.submit_plan(plan2, auto_confirm=True)
        t3_final = await rt.executor.wait_for_task(t3_after.task_id)
        assert t3_final.state == TaskState.SUCCEEDED
        assert robot.motion_dispatch_count == count_before_second + 1
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_2a_acceptance_3b_cancel_settling_timeout_enters_fault_and_keeps_motion_blocked() -> None:
    """2A 验收 3b：运动中取消但停稳反馈超时 -> 进入 FAULT_STOP，持续封锁运动直至故障清除+人工复位+自检。"""
    rt = await _make_runtime(motion_step_delay_sec=0.03)
    try:
        robot = rt.robot
        assert isinstance(robot, MockRobotAdapter)
        rt.config.hardware.settling.confirm_timeout_sec = 0.15
        robot.inject_settling_stall(True)

        plan1 = TaskPlan(
            goal="将被取消且停稳超时的移动",
            source="fast_path",
            steps=[
                PlanStep(
                    step_id="m1",
                    title="移动",
                    skill_id="arm.control",
                    params={"action": "move_to_pose", "x": 0.45, "y": 0.20, "z": 0.20, "speed_scale": 0.5},
                )
            ],
        )
        t1 = await rt.executor.submit_plan(plan1, auto_confirm=True)
        for _ in range(30):
            if robot.read_arm_state().is_moving:
                break
            await asyncio.sleep(0.01)

        t1_final = await rt.executor.cancel_task(t1.task_id, reason="Cancel with stalled feedback")
        assert t1_final.state == TaskState.PREEMPTED_BY_SAFETY
        assert rt.safety.state == SafetyState.FAULT_STOP
        assert rt.safety.is_motion_blocked is True

        # New motion command MUST remain blocked (0 dispatches) while faulted
        dispatches_at_fault = robot.motion_dispatch_count
        plan_new = TaskPlan(
            goal="故障后尝试移动",
            source="fast_path",
            steps=[
                PlanStep(
                    step_id="m_new",
                    title="复位",
                    skill_id="arm.control",
                    params={"action": "home"},
                )
            ],
        )
        t_blocked = await rt.executor.submit_plan(plan_new, auto_confirm=True)
        assert t_blocked.state == TaskState.FAILED
        assert robot.motion_dispatch_count == dispatches_at_fault

        # Clear fault + explicit human reset + self-check -> SAFE_IDLE -> new task accepted
        robot.inject_settling_stall(False)
        ok, msg = rt.safety.reset_safety(operator="engineer", reason="cleared_stall")
        assert ok is True, msg
        assert rt.safety.state == SafetyState.SAFE_IDLE

        t_ok = await rt.executor.submit_plan(plan_new, auto_confirm=True)
        t_ok_final = await rt.executor.wait_for_task(t_ok.task_id)
        assert t_ok_final.state == TaskState.SUCCEEDED
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_2a_grasp_plugin_contract_and_calibration_block() -> None:
    """2A 契约测试与标定失配阻断测试。"""
    rt = await _make_runtime()
    try:
        calib_ver = rt.config.calibration.camera_to_base_version
        # Contract check with mock payloads -> marks external real plugin PENDING_VERIFICATION
        report = validate_grasp_plugin_contract(
            req_payload={
                "object_id": "block_1",
                "target_pose": {
                    "x": 0.32,
                    "y": 0.02,
                    "z": 0.04,
                    "frame_id": "base_link",
                    "unit": "m",
                    "source": "rgbd_camera",
                    "calibration_version": calib_ver,
                },
            },
            resp_payload={"ok": True, "plugin_error_code": "OK", "cancelled": False},
            expected_calibration_version=calib_ver,
            from_real_plugin_samples=False,
        )
        assert report.checks_failed == []
        assert report.status == ContractVerificationStatus.PENDING_VERIFICATION

        # Invalid calibration blocks calibrated pick plan at PlanValidator before any robot motion
        register_test_manipulation_skills(rt)
        rt.world.set_calibration(valid=False)
        dispatches_before = rt.robot.motion_dispatch_count
        rec = await rt.executor.submit_plan(_block_pick_place_plan(), auto_confirm=True)
        assert rec.state == TaskState.FAILED
        assert "calibration" in rec.failure_reason.lower()
        assert rt.robot.motion_dispatch_count == dispatches_before
    finally:
        await rt.stop()

"""Comprehensive tests for skill-scoped spatial landmarks, Mode-2 Tool placeholder cropping,
unified auto/waypoint teaching dispatch, Scene D dialogue workflow authoring, Layer-1 voice
fast-paths, and B601 mode-switch watchdog keep-alive.

All tests strictly isolate `data_dir` and `sqlite_path` under `tmp_path` (Hard Invariant #7).
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter
from rebot_agent.planner.plan_schema import PlanStep, TaskPlan
from rebot_agent.robot_runtime.landmarks import SpatialLandmark, default_approach_offset_for_kind
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.skills.sdk import SkillContext, SkillErrorCode
from rebot_agent.tools.builtin.wait_for.tool import WaitForInput, WaitForSkill

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_sim_config(tmp_path: Path):
    cfg = load_config(config_path="configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "test.db")
    cfg.hardware.adapter = "mock"
    cfg.teaching.capture_keyframes = False
    return cfg


class _FakeMotor:
    def __init__(self, *, slow_sec: float = 0.0) -> None:
        self.enabled = True
        self._slow_sec = slow_sec

    def disable(self) -> None:
        if self._slow_sec:
            time.sleep(self._slow_sec)
        self.enabled = False

    def enable(self) -> None:
        self.enabled = True

    def get_state(self) -> Any:
        class _St:
            status_code = 1
            fault_code = 0

        return _St()


class _FakeB601ArmProxy:
    def __init__(self, q: list[float], *, mode_delay_sec: float = 0.0, fail_first: bool = False) -> None:
        self._q = np.array(q, dtype=np.float64)
        self._mode_delay_sec = mode_delay_sec
        self._fail_first = fail_first
        self.mode_calls = 0
        self.enable_calls = 0

    def mode_mit(self) -> bool:
        self.mode_calls += 1
        if self._mode_delay_sec:
            time.sleep(self._mode_delay_sec)
        if self._fail_first and self.mode_calls == 1:
            return False
        return True

    def mode_pos_vel(self, vlim: Any = None) -> bool:
        _ = vlim
        self.mode_calls += 1
        if self._mode_delay_sec:
            time.sleep(self._mode_delay_sec)
        return True

    def enable(self) -> None:
        self.enable_calls += 1

    def send_mit(self, *args: Any, **kwargs: Any) -> None:
        pass

    def send_pos_vel(self, *args: Any, **kwargs: Any) -> None:
        pass


class _FakeB601SDK:
    def __init__(self, q: list[float], *, mode_delay_sec: float = 0.0, fail_first: bool = False) -> None:
        self._q = np.array(q, dtype=np.float64)
        self.has_gripper = True
        self.arm = _FakeB601ArmProxy(q, mode_delay_sec=mode_delay_sec, fail_first=fail_first)
        self.gripper = _FakeB601ArmProxy([0.0])
        self._motor_map = {f"joint{i}": _FakeMotor() for i in range(1, 7)}
        self._running = False
        self._thread: threading.Thread | None = None

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        self.stop_control_loop()

    def enable_all(self) -> None:
        pass

    def disable_all(self) -> None:
        pass

    def start_control_loop(self, fn: Any, rate: float = 100.0) -> None:
        self._running = True

        def _worker() -> None:
            dt = 1.0 / max(30.0, rate)
            while self._running:
                fn(self, dt)
                time.sleep(dt)

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def stop_control_loop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def get_state(self, request_feedback: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _ = request_feedback
        q_all = np.concatenate([self._q, [0.0]])
        return q_all, np.zeros(7), np.zeros(7)


class _MinimalKinematics:
    def fk_xyz_rpy(self, q: list[float]) -> tuple[float, float, float, float, float, float]:
        _ = q
        return (0.28, 0.0, 0.20, 0.0, 0.0, 0.0)

    def gravity_torque(self, q: list[float]) -> list[float]:
        return [0.0] * len(q)

    def ik_solve(self, *args: Any, **kwargs: Any) -> tuple[bool, list[float], str]:
        return True, [0.0] * 6, "ok"


# ---------------------------------------------------------------------------
# 1. Skill-Scoped Spatial Landmark Isolation, Two-Point Approach & Hard Invariant #8
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skill_scoped_landmarks_isolation_two_point_and_hard_invariant_8(tmp_path: Path) -> None:
    cfg = _make_sim_config(tmp_path)
    rt = RobotRuntime(cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.001)
    await rt.start()
    try:
        # Kind-based safe default approach offsets (never descend vertically into recessed spout/button!)
        assert default_approach_offset_for_kind("place_zone") == [0.0, 0.0, 0.08]
        assert default_approach_offset_for_kind("grasp_point") == [0.0, 0.0, 0.08]
        assert default_approach_offset_for_kind("recess_target") == [0.0, 0.0, 0.0]
        assert default_approach_offset_for_kind("press_target") == [0.0, 0.0, 0.0]

        # Create two distinct skills that share the SAME Chinese landmark name "放置点" at DIFFERENT poses
        rt.skill_manager.save_doc_skill(
            name="skill-alpha",
            description="Alpha skill",
            body="# Alpha",
        )
        rt.skill_manager.save_doc_skill(
            name="skill-beta",
            description="Beta skill",
            body="# Beta",
        )

        # Stage two-point approach then mark "放置点" inside skill-alpha
        q_app = [0.10, -0.35, 0.65, 0.0, 0.30, 0.0]
        q_alpha = [0.10, -0.50, 0.85, 0.0, 0.45, 0.0]
        q_beta = [-0.35, -0.40, 0.70, 0.1, 0.25, 0.0]

        await rt.call_tool("arm_control", {"action": "move_joints", "joints_rad": q_app}, wait=True)
        res_stage = await rt.call_tool("landmark_manage", {"action": "stage_approach"})
        assert res_stage.ok is True

        await rt.call_tool("arm_control", {"action": "move_joints", "joints_rad": q_alpha}, wait=True)
        res_m1 = await rt.call_tool(
            "landmark_manage",
            {"action": "mark", "skill_name": "skill-alpha", "name": "放置点", "kind": "recess_target"},
        )
        assert res_m1.ok is True
        lm_alpha = res_m1.data["landmark"]
        assert lm_alpha["approach_joints_rad"] is not None
        assert len(lm_alpha["approach_joints_rad"]) == 6

        await rt.call_tool("arm_control", {"action": "move_joints", "joints_rad": q_beta}, wait=True)
        res_m2 = await rt.call_tool(
            "landmark_manage",
            {"action": "mark", "skill_name": "skill-beta", "name": "放置点", "kind": "place_zone"},
        )
        assert res_m2.ok is True
        lm_beta = res_m2.data["landmark"]
        assert lm_beta["approach_joints_rad"] is None
        assert lm_beta["approach_offset_m"] == [0.0, 0.0, 0.08]

        # Strict skill isolation: skill-alpha and skill-beta resolve to their own distinct landmarks.json
        a_hit, a_scope = rt.landmarks.resolve("放置点", skill_name="skill-alpha")
        b_hit, b_scope = rt.landmarks.resolve("放置点", skill_name="skill-beta")
        assert a_hit is not None and b_hit is not None
        assert a_scope == "skill:skill-alpha" and b_scope == "skill:skill-beta"
        assert abs(a_hit.joints_rad[0] - q_alpha[0]) < 1e-3
        assert abs(b_hit.joints_rad[0] - q_beta[0]) < 1e-3
        assert (Path(rt.skill_manager.custom_skills_dir) / "skill-alpha" / "landmarks.json").is_file()
        assert (Path(rt.skill_manager.custom_skills_dir) / "skill-beta" / "landmarks.json").is_file()

        # Execute guarded `arm_control(action="goto_landmark", ...)` using two-point approach -> target -> retract
        res_goto = await rt.call_tool(
            "arm_control",
            {
                "action": "goto_landmark",
                "skill_name": "skill-alpha",
                "landmark": "放置点",
                "landmark_phase": "approach_then_target",
            },
            wait=True,
        )
        assert res_goto.ok is True, res_goto.message
        arm_after = rt.robot.read_arm_state()
        assert max(abs(a - b) for a, b in zip(arm_after.joint_positions_rad, q_alpha, strict=True)) < 0.02

        res_retract = await rt.call_tool(
            "arm_control",
            {
                "action": "goto_landmark",
                "skill_name": "skill-alpha",
                "landmark": "放置点",
                "landmark_phase": "retract",
            },
            wait=True,
        )
        assert res_retract.ok is True
        arm_retracted = rt.robot.read_arm_state()
        assert max(abs(a - b) for a, b in zip(arm_retracted.joint_positions_rad, q_app, strict=True)) < 0.02

        # Deleting skill-alpha removes its landmarks.json without affecting skill-beta
        del_res = await rt.call_tool("skill_manage", {"action": "delete", "skill_name": "skill-alpha"})
        assert del_res.ok is True
        assert not (Path(rt.skill_manager.custom_skills_dir) / "skill-alpha").exists()
        b_still, _ = rt.landmarks.resolve("放置点", skill_name="skill-beta")
        assert b_still is not None
    finally:
        await rt.stop()

    # Hard Invariant #8: Simulation landmark MUST be blocked on real B601-DM hardware by default!
    hw_cfg = load_config(config_path="configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    hw_cfg.system.data_dir = cfg.system.data_dir
    hw_cfg.system.sqlite_path = str(tmp_path / "data" / "hw_lm.db")
    hw_cfg.hardware.layer1_safety_record.verified = True
    hw_cfg.hardware.transport["control_rate_hz"] = 100.0
    fake_sdk = _FakeB601SDK([0.0, -0.45, -0.55, 0.20, 0.0, 0.0])
    hw_adapter = ReBotB601Adapter(
        hw_cfg,
        root_dir=REPO_ROOT,
        sdk_arm_factory=lambda _yaml: fake_sdk,
        kinematics_backend=_MinimalKinematics(),
    )
    hw_rt = RobotRuntime(hw_cfg, root_dir=REPO_ROOT, robot_adapter=hw_adapter)
    await hw_rt.start()
    try:
        blocked = await hw_rt.call_tool(
            "arm_control",
            {
                "action": "goto_landmark",
                "skill_name": "skill-beta",
                "landmark": "放置点",
            },
            wait=True,
        )
        assert blocked.ok is False
        assert "仿真" in blocked.message or "SAFETY_BLOCKED" in str(blocked.error_code)

        # Cross-build guard: RS landmark blocked on DM hardware
        rs_lm = SpatialLandmark(
            landmark_id="rs-spot",
            name="RS专属点",
            joints_rad=[0.0, -0.4, -0.5, 0.2, 0.0, 0.0],
            ee_pose_base_link={"x": 0.28, "y": 0.0, "z": 0.20, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            recorded_mode="hardware",
            arm_build="rs",
        )
        hw_rt.landmarks.upsert_skill_landmark("skill-beta", rs_lm)
        cross_build = await hw_rt.call_tool(
            "arm_control",
            {
                "action": "goto_landmark",
                "skill_name": "skill-beta",
                "landmark": "RS专属点",
            },
            wait=True,
        )
        assert cross_build.ok is False
        assert "构型不匹配" in cross_build.message
    finally:
        await hw_rt.stop()


# ---------------------------------------------------------------------------
# 2. Unified Teaching Dispatch (Scenes A, B, C) & Mode-2 Placeholder Cropping
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_three_teaching_scenes_and_mode2_cropping(tmp_path: Path) -> None:
    cfg = _make_sim_config(tmp_path)
    rt = RobotRuntime(cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.001)
    await rt.start()
    try:
        # --- Scene A: `teach_mode="auto"`, simple drag, NO tool placeholder -> Pure L1 1-step workflow ---
        s_a = await rt.teaching.start_session(goal="简单挥手", skill_name="simple-wave", teach_mode="auto")
        assert s_a["ok"] is True
        await rt.teaching.record_mock_drag(joints_rad=[0.0, -0.40, 0.70, 0.0, 0.30, 0.0])
        await asyncio.sleep(0.06)
        await rt.teaching.record_mock_drag(joints_rad=[0.25, -0.45, 0.75, 0.1, 0.35, 0.0])
        await asyncio.sleep(0.06)
        await rt.teaching.record_mock_drag(joints_rad=[-0.20, -0.45, 0.75, -0.1, 0.35, 0.0])
        f_a = await rt.teaching.finish_session()
        assert f_a["ok"] is True
        skill_a = f_a["skill"]
        assert skill_a["compiled_style"] == "l1_trajectory"
        assert skill_a["visual_alignment_mode"] == "off"
        assert skill_a["workflow_steps_count"] == 1
        assert skill_a["pending_tools"] == []
        entry_a = rt.skill_manager.load_skill("simple-wave")
        assert entry_a is not None and entry_a.workflow is not None
        assert len(entry_a.workflow["steps"]) == 1
        assert entry_a.workflow["steps"][0]["skill_id"] == "learned.replay"
        assert entry_a.workflow["defaults"]["visual_alignment"] == "off"

        # --- Scene B: `teach_mode="auto"` + Mode-2 Tool placeholder auto-cropping + future unregistered tool ---
        s_b = await rt.teaching.start_session(goal="混合泡咖啡", skill_name="hybrid-coffee", teach_mode="auto")
        assert s_b["ok"] is True
        # Pre-tool approach trajectory (kept!)
        await rt.teaching.record_mock_drag(joints_rad=[0.0, -0.30, 0.50, 0.0, 0.20, 0.0])
        await asyncio.sleep(0.06)
        await rt.teaching.record_mock_drag(joints_rad=[0.20, -0.45, 0.75, 0.0, 0.35, 0.0])
        await asyncio.sleep(0.06)

        # Begin Mode-2 placeholder for future real-hardware tool `future_pick_object`
        b_start = await rt.teaching.begin_tool_step(
            tool_name="future_pick_object",
            tool_params={"target": "白色杯子"},
            param_bindings={"target": "cup"},
            label="抓取杯子",
        )
        assert b_start["ok"] is True
        assert b_start["tool_registered"] is False
        assert rt.teaching.status_snapshot()["active_tool_block"]["tool_name"] == "future_pick_object"

        # Noisy hand-drag & gripper pinch INSIDE placeholder span -> MUST BE CROPPED OUT!
        await asyncio.sleep(0.06)
        await rt.teaching.record_mock_drag(joints_rad=[0.35, -0.60, 0.95, 0.2, 0.50, 0.0], gripper_open_ratio=0.1)
        await asyncio.sleep(0.06)
        await rt.teaching.record_mock_drag(joints_rad=[0.40, -0.55, 0.90, 0.2, 0.45, 0.0], gripper_open_ratio=0.1)
        await asyncio.sleep(0.06)

        b_end = await rt.teaching.end_tool_step(label="抓杯完成")
        assert b_end["ok"] is True
        assert rt.teaching.status_snapshot()["active_tool_block"] is None

        # Post-tool carrying trajectory to spout + release (kept!)
        await asyncio.sleep(0.06)
        await rt.teaching.record_mock_drag(joints_rad=[-0.25, -0.45, 0.75, 0.0, 0.35, 0.0], gripper_open_ratio=0.1)
        await asyncio.sleep(0.06)
        await rt.teaching.control_gripper("open", label="松开杯子")
        await asyncio.sleep(0.05)

        f_b = await rt.teaching.finish_session()
        assert f_b["ok"] is True
        skill_b = f_b["skill"]
        assert skill_b["compiled_style"] == "hybrid_trajectory_tools"
        assert skill_b["tool_call_segments"] == 1
        assert skill_b["pending_tools"] == ["future_pick_object"]
        assert skill_b["workflow_steps_count"] == 3  # slice_1 -> future_pick_object -> slice_2

        entry_b = rt.skill_manager.load_skill("hybrid-coffee")
        assert entry_b is not None and entry_b.workflow is not None
        wf_steps_b = entry_b.workflow["steps"]
        assert wf_steps_b[0]["skill_id"] == "learned.replay"
        assert wf_steps_b[1]["skill_id"] == "future_pick_object"
        assert wf_steps_b[1]["params"]["target"] == "{{cup}}"
        assert entry_b.workflow["defaults"]["cup"] == "白色杯子"
        assert wf_steps_b[2]["skill_id"] == "learned.replay"
        assert wf_steps_b[2]["params"]["preserve_gripper_state"] is True
        assert wf_steps_b[2]["depends_on"] == [wf_steps_b[1]["step_id"]]

        # Verify no bogus gripper close leaked from inside the cropped placeholder!
        _, raw_traj_b = rt.skill_manager.load_learned_trajectory("hybrid-coffee")
        segs_b = raw_traj_b["segments"]
        gripper_segs_b = [s for s in segs_b if s["kind"] == "gripper"]
        assert len(gripper_segs_b) == 1
        assert gripper_segs_b[0]["gripper_action"] == "open"

        # Running a workflow referencing unregistered `future_pick_object` MUST fail closed via PlanValidator!
        run_b = await rt.call_tool("skill_manage", {"action": "run_workflow", "skill_name": "hybrid-coffee", "wait": True})
        assert run_b.ok is False
        assert "future_pick_object" in run_b.message or "unregistered" in run_b.message.lower()

        # --- Scene C: `teach_mode="waypoint"` pure landmark + gripper + wait + tool DAG (zero raw motion!) ---
        s_c = await rt.teaching.start_session(goal="定点搬运", skill_name="waypoint-transfer", teach_mode="waypoint")
        assert s_c["ok"] is True
        assert s_c["teach_mode"] == "waypoint"

        # Random noisy hand motion before/between landmarks should be completely ignored!
        await rt.teaching.record_mock_drag(joints_rad=[0.4, -0.2, 0.3, 0.1, 0.1, 0.0])
        await asyncio.sleep(0.05)
        await rt.teaching.record_mock_drag(joints_rad=[0.12, -0.32, 0.62, 0.0, 0.25, 0.0])
        st_app = await rt.teaching.stage_landmark_approach()
        assert st_app["ok"] is True

        await asyncio.sleep(0.05)
        await rt.teaching.record_mock_drag(joints_rad=[0.12, -0.48, 0.82, 0.0, 0.40, 0.0])
        mk_1 = await rt.teaching.mark_landmark(name="咖啡机出水口", kind="recess_target")
        assert mk_1["ok"] is True
        await asyncio.sleep(0.05)
        await rt.teaching.control_gripper("close", label="夹紧杯子")
        await asyncio.sleep(0.05)
        await rt.teaching.add_wait(0.35, label="等待萃取")
        await asyncio.sleep(0.05)
        ins_t = await rt.teaching.insert_tool_step(
            tool_name="robot_state",
            tool_params={"scope": "robot"},
            label="核对状态",
        )
        assert ins_t["ok"] is True
        await asyncio.sleep(0.05)
        await rt.teaching.record_mock_drag(joints_rad=[-0.22, -0.40, 0.72, 0.0, 0.30, 0.0])
        mk_2 = await rt.teaching.mark_landmark(name="上菜区", kind="place_zone")
        assert mk_2["ok"] is True
        await asyncio.sleep(0.05)
        await rt.teaching.control_gripper("open", label="松开杯子")

        f_c = await rt.teaching.finish_session()
        assert f_c["ok"] is True
        skill_c = f_c["skill"]
        assert skill_c["compiled_style"] == "hybrid_waypoint_tools"
        assert skill_c["motion_segments"] == 0  # Zero hand-drag trajectory frames compiled!
        assert skill_c["landmark_segments"] == 2
        assert skill_c["landmarks_saved"] == 2
        assert skill_c["pending_tools"] == []

        # Skill-scoped landmarks.json exists inside waypoint-transfer/
        lm_file_c = Path(skill_c["skill_dir"]) / "landmarks.json"
        assert lm_file_c.is_file()
        lm_json_c = json.loads(lm_file_c.read_text(encoding="utf-8"))
        assert len(lm_json_c["landmarks"]) == 2

        entry_c = rt.skill_manager.load_skill("waypoint-transfer")
        assert entry_c is not None and entry_c.workflow is not None
        step_skills = [st["skill_id"] for st in entry_c.workflow["steps"]]
        assert step_skills == [
            "arm.control",
            "gripper.control",
            "timing.wait",
            "robot_state",
            "arm.control",
            "gripper.control",
        ]

        # Execute the compiled Scene C hybrid DAG end-to-end (including bridged native tool `robot_state`)!
        run_c = await rt.call_tool(
            "skill_manage",
            {"action": "run_workflow", "skill_name": "waypoint-transfer", "wait": True},
        )
        assert run_c.ok is True, run_c.message
    finally:
        await rt.stop()


# ---------------------------------------------------------------------------
# 3. `timing.wait` Millisecond Cancellation Test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wait_for_skill_millisecond_cancellation(tmp_path: Path) -> None:
    cfg = _make_sim_config(tmp_path)
    rt = RobotRuntime(cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.001)
    await rt.start()
    try:
        wait_skill = WaitForSkill()
        cancel_ev = threading.Event()
        ctx = SkillContext(
            world=rt.world,
            robot=rt.robot,
            safety=rt.safety,
            observation=rt.observation,
            event_bus=rt.event_bus,
            cancel_event=cancel_ev,
            task_id="t_wait",
            step_id="s_wait",
        )

        async def _trigger_cancel() -> None:
            await asyncio.sleep(0.12)
            cancel_ev.set()

        t0 = time.monotonic()
        canceller = asyncio.create_task(_trigger_cancel())
        res = await wait_skill.execute(ctx, WaitForInput(seconds=30.0, reason="等待咖啡萃取"))
        await canceller
        elapsed = time.monotonic() - t0
        assert res.ok is False
        assert res.error_code == SkillErrorCode.CANCELLED
        assert elapsed < 0.6  # Exited well before 30s
    finally:
        await rt.stop()


# ---------------------------------------------------------------------------
# 4. Scene D: Text/Dialogue Workflow Authoring + Draft Landmark Absorption + Guards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scene_d_save_workflow_absorbs_draft_landmarks_and_blocks_forbidden_tools(tmp_path: Path) -> None:
    cfg = _make_sim_config(tmp_path)
    rt = RobotRuntime(cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.001)
    await rt.start()
    try:
        # 1. Enter free-drag mode, mark two draft landmarks, exit drag mode
        await rt.call_tool("drag_mode", {"action": "enter"})
        rt.robot.simulate_manual_drag(joints_rad=[0.18, -0.45, 0.78, 0.0, 0.35, 0.0])
        m1 = await rt.call_tool("landmark_manage", {"action": "mark", "name": "美式按钮", "kind": "press_target"})
        assert m1.ok is True and m1.data["scope"] == "draft"
        rt.robot.simulate_manual_drag(joints_rad=[-0.18, -0.42, 0.74, 0.0, 0.32, 0.0])
        m2 = await rt.call_tool("landmark_manage", {"action": "mark", "name": "杯垫", "kind": "place_zone"})
        assert m2.ok is True and m2.data["scope"] == "draft"
        await rt.call_tool("drag_mode", {"action": "exit"})
        assert len(rt.landmarks.load_draft_landmarks()) == 2

        # 2. Save custom workflow via `skill_manage(action="save_workflow")` -> auto-absorbs draft landmarks!
        save_res = await rt.call_tool(
            "skill_manage",
            {
                "action": "save_workflow",
                "skill_name": "dialogue-coffee-flow",
                "description": "对话编排的按钮与放杯流程",
                "trigger_phrases": ["按美式再放杯垫"],
                "steps": [
                    {
                        "step_id": "s1_press",
                        "title": "前往美式按钮",
                        "skill_id": "arm_control",
                        "params": {"action": "goto_landmark", "landmark": "美式按钮"},
                    },
                    {
                        "step_id": "s2_wait",
                        "title": "等待出液",
                        "skill_id": "wait_for",
                        "params": {"seconds": 0.15, "reason": "萃取"},
                    },
                    {
                        "step_id": "s3_place",
                        "title": "前往杯垫",
                        "skill_id": "arm_control",
                        "params": {"action": "goto_landmark", "landmark": "杯垫"},
                    },
                ],
            },
        )
        assert save_res.ok is True, save_res.message
        assert len(save_res.data["absorbed_landmarks"]) == 2
        assert save_res.data["missing_landmarks"] == []
        assert save_res.data["pending_tools"] == []
        assert len(rt.landmarks.load_draft_landmarks()) == 0  # Draft cleanly moved into skill!

        # Verify absorbed landmarks live in `<custom_skill>/landmarks.json` and workflow runs end-to-end!
        loaded = rt.skill_manager.load_skill("dialogue-coffee-flow")
        assert loaded is not None and loaded.landmarks_count == 2
        run_res = await rt.call_tool(
            "skill_manage",
            {"action": "run_workflow", "skill_name": "dialogue-coffee-flow", "wait": True},
        )
        assert run_res.ok is True, run_res.message

        # 3. Forbidden nested meta-tool (`drag_mode` / `plan_execute`) MUST be rejected both at save AND PlanValidator!
        bad_save = await rt.call_tool(
            "skill_manage",
            {
                "action": "save_workflow",
                "skill_name": "bad-nested-meta",
                "steps": [{"step_id": "s1", "skill_id": "drag_mode", "params": {"action": "enter"}}],
            },
        )
        assert bad_save.ok is False
        assert "禁止" in bad_save.message

        bad_plan = TaskPlan(
            goal="attempt forbidden native tool",
            steps=[PlanStep(step_id="s1", title="drag", skill_id="drag_mode", params={"action": "enter"})],
        )
        val = rt.executor._validator.validate(
            bad_plan,
            registry=rt.skills,
            world=rt.world.snapshot(),
            safety=rt.safety,
        )
        assert val.valid is False
        assert any("forbidden" in e.lower() for e in val.errors)

        # 4. Pending tool + missing landmark allowed to save with clear warnings!
        future_save = await rt.call_tool(
            "skill_manage",
            {
                "action": "save_workflow",
                "skill_name": "future-coffee-draft",
                "steps": [
                    {"step_id": "s1", "skill_id": "custom_pick_cup", "params": {"target": "白杯"}},
                    {
                        "step_id": "s2",
                        "skill_id": "arm_control",
                        "params": {"action": "goto_landmark", "landmark": "未打点位置"},
                    },
                ],
            },
        )
        assert future_save.ok is True
        assert future_save.data["pending_tools"] == ["custom_pick_cup"]
        assert future_save.data["missing_landmarks"] == ["未打点位置"]
    finally:
        await rt.stop()


# ---------------------------------------------------------------------------
# 5. Layer-1 Voice Fast-Paths & Anchor vs Landmark Disambiguation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_layer1_voice_fast_paths_for_waypoint_landmarks_and_tool_placeholders(tmp_path: Path) -> None:
    cfg = _make_sim_config(tmp_path)
    app_rt = AgentRuntime(cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.001)
    await app_rt.start()
    try:
        # 1. Explicit waypoint-mode entry fast-path
        t1 = await app_rt.handle_user_input("开启打点示教，教定点冲咖啡", session_id="v_s1", modality="voice")
        assert t1["harness_id"] == "teaching_fast_path"
        assert t1["tool_calls"][0]["args"]["action"] == "start"
        assert t1["tool_calls"][0]["args"]["teach_mode"] == "waypoint"
        assert app_rt.teaching.status_snapshot()["teach_mode"] == "waypoint"

        # 2. Stage two-point approach fast-path
        t2 = await app_rt.handle_user_input("记进出预备点", session_id="v_s1", modality="voice")
        assert t2["harness_id"] == "teaching_fast_path"
        assert t2["tool_calls"][0]["args"]["action"] == "stage_approach"
        assert app_rt.teaching.status_snapshot()["has_staged_approach"] is True

        # 3. Named landmark fast-path (MUST NOT misroute to `mark_anchor`!)
        t3 = await app_rt.handle_user_input("记住这里叫咖啡机出水口", session_id="v_s1", modality="voice")
        assert t3["harness_id"] == "teaching_fast_path"
        assert t3["tool_calls"][0]["args"]["action"] == "mark_landmark"
        assert t3["tool_calls"][0]["args"]["landmark_name"] == "咖啡机出水口"
        assert t3["tool_calls"][0]["args"]["landmark_kind"] == "recess_target"
        assert app_rt.teaching.status_snapshot()["landmarks_count"] == 1

        # 4. Begin Mode-2 Tool placeholder fast-path (MUST NOT misroute "抓" to gripper_close!)
        t4 = await app_rt.handle_user_input("准备调用 pick_object 抓白色杯子", session_id="v_s1", modality="voice")
        assert t4["harness_id"] == "teaching_fast_path"
        assert t4["tool_calls"][0]["args"]["action"] == "begin_tool_step"
        assert t4["tool_calls"][0]["args"]["tool_name"] == "pick_object"
        assert t4["tool_calls"][0]["args"]["tool_params"].get("target") == "白色杯子"
        assert app_rt.teaching.status_snapshot()["active_tool_block"] is not None

        # 5. End Mode-2 Tool placeholder fast-path (MUST NOT finish whole teaching session!)
        t5 = await app_rt.handle_user_input("夹好了继续", session_id="v_s1", modality="voice")
        assert t5["harness_id"] == "teaching_fast_path"
        assert t5["tool_calls"][0]["args"]["action"] == "end_tool_step"
        assert app_rt.teaching.is_active is True
        assert app_rt.teaching.status_snapshot()["active_tool_block"] is None

        # 6. Explicit L2 visual anchor fast-path remains intact
        t6 = await app_rt.handle_user_input("记录锚点", session_id="v_s1", modality="voice")
        assert t6["harness_id"] == "teaching_fast_path"
        assert t6["tool_calls"][0]["args"]["action"] == "mark_anchor"

        await app_rt.teaching.cancel_session(reason="test_cleanup")

        # 7. Outside teaching (e.g. idle / drag_mode), named landmark fast-path saves to draft
        t7 = await app_rt.handle_user_input("记住这里叫上菜区", session_id="v_s1", modality="voice")
        assert t7["harness_id"] == "landmark_fast_path"
        assert t7["tool_calls"][0]["tool_name"] == "landmark_manage"
        assert t7["tool_calls"][0]["args"]["name"] == "上菜区"
        assert len(app_rt.landmarks.load_draft_landmarks()) == 1
    finally:
        await app_rt.stop()


# ---------------------------------------------------------------------------
# 6. B601 Mode-Switch Watchdog Keep-Alive Fix
# ---------------------------------------------------------------------------


def test_b601_switch_arm_mode_at_park_refreshes_watchdog_telemetry(tmp_path: Path) -> None:
    cfg = load_config(config_path="configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "wd.db")
    cfg.hardware.layer1_safety_record.verified = True
    fake_sdk = _FakeB601SDK([0.0] * 6, mode_delay_sec=0.05, fail_first=True)
    adapter = ReBotB601Adapter(
        cfg,
        root_dir=REPO_ROOT,
        sdk_arm_factory=lambda _yaml: fake_sdk,
        kinematics_backend=_MinimalKinematics(),
    )
    # Simulate aged telemetry right before mode switch
    adapter._last_telemetry_at = time.monotonic() - 1.5
    t_before = adapter._last_telemetry_at
    adapter._switch_arm_mode_at_park(
        fake_sdk,
        target_mode="mit",
        q_hold=np.zeros(6, dtype=np.float64),
        has_gripper=True,
    )
    assert fake_sdk.arm.mode_calls == 2
    assert fake_sdk.arm.enable_calls == 1
    assert adapter._last_telemetry_at > t_before + 1.0
    assert (time.monotonic() - adapter._last_telemetry_at) < 0.5


# ---------------------------------------------------------------------------
# 7. REST APIs & MCP Resource / Runtime Endpoints for Landmarks & Tool Steps
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rest_and_mcp_endpoints_for_skill_landmarks_and_tool_steps(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from rebot_agent.api.app import create_app
    from rebot_agent.mcp_server.client import RobotMcpClient
    from rebot_agent.mcp_server.server import RobotMcpServer

    cfg = _make_sim_config(tmp_path)
    app_rt = AgentRuntime(cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.001)
    await app_rt.start()
    mcp_srv = RobotMcpServer(app_rt.robot_runtime, host="127.0.0.1", port=0)
    await mcp_srv.start_background_http()
    try:
        app = create_app(app_rt)
        client = TestClient(app)

        # 1. Start waypoint teaching via REST, stage approach, mark landmark, insert tool step, finish
        r_start = client.post(
            "/api/v1/teaching/start",
            json={"goal": "接口测试技能", "skill_name": "api-lm-skill", "teach_mode": "waypoint"},
        )
        assert r_start.status_code == 200, r_start.text
        assert r_start.json()["teach_mode"] == "waypoint"

        r_stage = client.post("/api/v1/teaching/landmark", json={"action": "stage_approach"})
        assert r_stage.status_code == 200, r_stage.text

        r_mark = client.post(
            "/api/v1/teaching/landmark",
            json={"action": "mark", "name": "出水口", "kind": "recess_target"},
        )
        assert r_mark.status_code == 200, r_mark.text

        r_tool = client.post(
            "/api/v1/teaching/tool-step",
            json={"action": "insert", "tool_name": "future_grasp", "tool_params": {"target": "杯子"}},
        )
        assert r_tool.status_code == 200, r_tool.text

        r_fin = client.post("/api/v1/teaching/finish", json={})
        assert r_fin.status_code == 200, r_fin.text
        assert r_fin.json()["skill"]["compiled_style"] == "hybrid_waypoint_tools"
        assert r_fin.json()["skill"]["pending_tools"] == ["future_grasp"]

        # 2. Inspect skill doc & skill-scoped landmarks via REST
        r_doc = client.get("/api/v1/skills/docs/api-lm-skill")
        assert r_doc.status_code == 200
        doc_skill = r_doc.json()["skill"]
        assert doc_skill["landmarks_count"] == 1
        assert doc_skill["pending_tools"] == ["future_grasp"]

        r_lms = client.get("/api/v1/skills/api-lm-skill/landmarks")
        assert r_lms.status_code == 200
        lms = r_lms.json()["landmarks"]
        assert len(lms) == 1
        lm_id = lms[0]["landmark_id"]

        # 3. Goto skill landmark via REST
        r_goto = client.post(
            f"/api/v1/skills/api-lm-skill/landmarks/{lm_id}/goto",
            json={"landmark_phase": "approach_then_target", "wait": True},
        )
        assert r_goto.status_code == 200
        assert r_goto.json()["ok"] is True

        # 4. Cross-process MCP `/runtime/landmarks` endpoint
        mcp_client = RobotMcpClient(mcp_srv.mcp_url, token=mcp_srv.internal_token)
        remote_lms = await mcp_client.get_landmarks(skill_name="api-lm-skill")
        assert remote_lms["skill_name"] == "api-lm-skill"
        assert len(remote_lms["landmarks"]) == 1
    finally:
        await mcp_srv.stop_background_http()
        await app_rt.stop()


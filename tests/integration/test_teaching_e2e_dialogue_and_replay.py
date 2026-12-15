"""End-to-end integration tests for the interactive teaching loop, replay, composition,
sim-vs-real isolation, voice wake keep-alive, CLI `/teach`, cross-process MCP, and Web REST APIs.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rebot_agent.api.app import create_app
from rebot_agent.channels.cli_channel import CliChannel
from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.executor.engine import TaskState
from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter
from rebot_agent.mcp_server.client import RobotMcpClient
from rebot_agent.mcp_server.server import RobotMcpServer
from rebot_agent.planner.plan_schema import PlanStep, TaskPlan
from rebot_agent.robot_runtime.runtime import RobotRuntime

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_isolated_config(tmp_path: Path) -> Any:
    cfg = load_config(config_path="configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    cfg.mcp.port = 0
    return cfg


@pytest.mark.asyncio
async def test_e2e_coffee_dialogue_teach_save_and_immediate_replay(tmp_path: Path) -> None:
    """Reproduces the exact target 4-turn user scenario end-to-end."""
    cfg = _make_isolated_config(tmp_path)
    rt = AgentRuntime(cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.001)
    await rt.start()
    try:
        sid = "coffee_session"
        initial_dispatches = rt.robot.motion_dispatch_count

        # Turn 1: User asks for an unlearned composite task -> Agent honestly offers teaching!
        t1 = await rt.handle_user_input("帮我泡个咖啡", session_id=sid, wait_for_completion=True)
        assert "不会" in t1["reply"]
        assert "教我" in t1["reply"]
        # Zero accidental arm motion!
        assert rt.robot.motion_dispatch_count == initial_dispatches
        pending = rt.conversations.get_pending(sid)
        assert pending is not None and pending.missing_slot == "teach_offer"
        assert "泡咖啡" in str(pending.partial_intent.get("goal")) or "泡个咖啡" in str(pending.partial_intent.get("goal"))

        # Turn 2: User accepts and asks to open teaching -> parks to park pose first, enters gravity comp & keeps voice awake!
        t2 = await rt.handle_user_input("好，请你打开示教功能，我来教你。", session_id=sid, wait_for_completion=True)
        assert "请开始" in t2["reply"]
        assert rt.teaching.is_active is True
        assert rt.safety.is_teach_mode is True
        assert rt.robot.is_gravity_comp_active is True
        assert rt.robot.is_gripper_compliant is True
        assert rt.voice_channel.audio_hw._keep_awake_for_teaching is True
        park_q = rt.robot.get_preset_joints("park") or [0.0] * 6
        cur_q = rt.robot.read_arm_state().joint_positions_rad
        assert max(abs(a - b) for a, b in zip(cur_q, park_q, strict=True)) <= 0.05

        # Turn 3: Human drags arm (pick cup -> close -> press button -> wait 3s -> serve out -> open) + voice cues
        await rt.teaching.record_mock_drag(joints_rad=[0.20, -0.55, 0.80, 0.10, 0.40, 0.0])
        await asyncio.sleep(0.05)
        r_mark1 = await rt.handle_user_input("现在拿杯子", session_id=sid, wait_for_completion=True)
        assert "记下了" in r_mark1["reply"]

        r_grip1 = await rt.handle_user_input("夹紧", session_id=sid, wait_for_completion=True)
        assert "夹紧" in r_grip1["reply"]
        assert rt.robot.read_gripper_feedback().open_ratio == pytest.approx(0.0, abs=0.05)

        await rt.teaching.record_mock_drag(joints_rad=[-0.22, -0.48, 0.72, 0.25, 0.35, 0.0])
        await asyncio.sleep(0.05)
        await rt.handle_user_input("按咖啡机按钮", session_id=sid, wait_for_completion=True)

        r_wait = await rt.handle_user_input("这里等3秒", session_id=sid, wait_for_completion=True)
        assert "3" in r_wait["reply"]

        # Standalone "停" during teaching pauses & locks arm safely without aborting!
        r_pause = await rt.handle_user_input("停", session_id=sid, wait_for_completion=True)
        assert "锁" in r_pause["reply"]
        assert rt.teaching.status_snapshot()["state"] == "PAUSED"
        assert rt.robot.is_gravity_comp_active is False

        r_resume = await rt.handle_user_input("继续", session_id=sid, wait_for_completion=True)
        assert "恢复" in r_resume["reply"]
        assert rt.teaching.status_snapshot()["state"] == "RECORDING"
        assert rt.robot.is_gravity_comp_active is True

        await rt.teaching.record_mock_drag(joints_rad=[0.05, -0.30, 0.52, 0.0, 0.38, 0.0])
        await asyncio.sleep(0.05)
        r_grip2 = await rt.handle_user_input("松开", session_id=sid, wait_for_completion=True)
        assert "松开" in r_grip2["reply"]
        assert rt.robot.read_gripper_feedback().open_ratio == pytest.approx(1.0, abs=0.05)

        # Finish teaching via natural voice phrase -> compiles & hot-loads local skill!
        t3 = await rt.handle_user_input("好了，教完了", session_id=sid, wait_for_completion=True)
        assert "学会" in t3["reply"]
        assert "skill" in t3["reply"].lower() or "技能" in t3["reply"]
        assert rt.teaching.is_active is False
        assert rt.safety.is_teach_mode is False
        assert rt.robot.is_gravity_comp_active is False
        assert rt.voice_channel.audio_hw._keep_awake_for_teaching is False

        # Verify persisted skill under isolated tmp_path/data/skills/learned/make-coffee/
        learned_entry = rt.skill_manager.load_skill("make-coffee")
        assert learned_entry is not None
        assert learned_entry.origin == "learned"
        assert learned_entry.execution_type == "learned_trajectory"
        assert (Path(learned_entry.path) / "SKILL.md").is_file()
        assert (Path(learned_entry.path) / "workflow.json").is_file()
        assert (Path(learned_entry.path) / "trajectory.json").is_file()

        # Turn 4: Immediately test the newly learned skill by voice/text!
        pre_replay_dispatches = rt.robot.motion_dispatch_count
        t4 = await rt.handle_user_input("现在帮我泡个咖啡", session_id=sid, wait_for_completion=True)
        assert "不会" not in t4["reply"]
        assert rt.robot.motion_dispatch_count > pre_replay_dispatches
        assert t4.get("task") is not None
        assert t4["task"]["state"] == TaskState.SUCCEEDED.value

        # Verify multi-skill DAG composition ("越来越聪明": learned skill + builtin home!)
        combo_plan = TaskPlan(
            goal="泡咖啡后自动复位",
            source="llm_planner",
            steps=[
                PlanStep(
                    step_id="s1_coffee",
                    title="执行习得泡咖啡",
                    skill_id="learned.replay",
                    params={"skill_name": "make-coffee", "speed_scale": 0.6, "wait_overrides": {"wait_1_sec": 5.0}},
                    depends_on=[],
                ),
                PlanStep(
                    step_id="s2_home",
                    title="完成后复位",
                    skill_id="arm.control",
                    params={"action": "home"},
                    depends_on=["s1_coffee"],
                ),
            ],
        )
        rec = await rt.executor.submit_plan(combo_plan, auto_confirm=True)
        done = await rt.executor.wait_for_task(rec.task_id, timeout=15.0)
        assert done.state == TaskState.SUCCEEDED
        assert done.steps["s1_coffee"].output["wait_sec_executed"] == pytest.approx(5.0, abs=0.1)
    finally:
        await rt.stop()


class _MinimalFakeArmGroup:
    def __init__(self, parent: _MinimalFakeB601SDK) -> None:
        self._parent = parent
        self.num_joints = 6
        self.enabled = False
        self.mode = "pos_vel"

    def mode_pos_vel(self, vlim: np.ndarray | None = None) -> bool:
        _ = vlim
        self.mode = "pos_vel"
        return True

    def mode_mit(self) -> bool:
        self.mode = "mit"
        return True

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def send_pos_vel(self, pos: np.ndarray, vlim: np.ndarray | None = None) -> None:
        _ = vlim
        with self._parent._lock:
            if self.enabled and not self._parent.estopped:
                self._parent.q[:6] = pos[:6].copy()

    def send_mit(self, pos: np.ndarray, **kwargs: Any) -> None:
        kp = kwargs.get("kp")
        if self.enabled and not self._parent.estopped and (kp is None or float(np.max(np.asarray(kp, dtype=np.float64))) > 10.0):
            with self._parent._lock:
                self._parent.q[:6] = np.asarray(pos, dtype=np.float64)[:6].copy()


class _MinimalFakeGripperGroup:
    def __init__(self, parent: _MinimalFakeB601SDK) -> None:
        self._parent = parent
        self.num_joints = 1
        self.enabled = False

    def mode_mit(self) -> bool:
        return True

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def send_mit(self, pos: np.ndarray, **_kwargs: Any) -> None:
        with self._parent._lock:
            if self.enabled and not self._parent.estopped:
                self._parent.q[6] = float(pos[0])


class _MinimalFakeB601SDK:
    def __init__(self, initial_joints: list[float], initial_gripper: float = 0.8) -> None:
        self._lock = threading.RLock()
        self.q = np.array([*initial_joints, initial_gripper], dtype=np.float64)
        self.qd = np.zeros(7, dtype=np.float64)
        self.tau = np.zeros(7, dtype=np.float64)
        self.has_gripper = True
        self.arm = _MinimalFakeArmGroup(self)
        self.gripper = _MinimalFakeGripperGroup(self)
        self.estopped = False
        self._running = False
        self._thread: threading.Thread | None = None

    def connect(self) -> None:
        pass

    def get_state(self, request_feedback: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _ = request_feedback
        with self._lock:
            return self.q.copy(), self.qd.copy(), self.tau.copy()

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

    def enable_all(self) -> None:
        self.arm.enable()
        self.gripper.enable()

    def disable_all(self) -> None:
        self.arm.disable()
        self.gripper.disable()

    def estop(self) -> None:
        self.estopped = True
        self.disable_all()

    def disconnect(self) -> None:
        self.stop_control_loop()
        self.disable_all()


class _MinimalFakeKinematics:
    def fk(self, q_arm: list[float] | np.ndarray) -> tuple[list[float], list[float]]:
        _ = q_arm
        return [0.28, 0.0, 0.28], [0.0, 0.0, 0.0]

    def gravity_torque(self, q_arm: list[float] | np.ndarray) -> np.ndarray:
        _ = q_arm
        return np.zeros(6, dtype=np.float64)


@pytest.mark.asyncio
async def test_simulation_recorded_skill_blocked_on_real_hardware_by_default(tmp_path: Path) -> None:
    """Hard Invariant #8: simulation recordings MUST NOT silently execute on real hardware."""
    # 1. Record a skill in simulation mode into shared tmp_path data_dir
    sim_cfg = _make_isolated_config(tmp_path)
    sim_rt = RobotRuntime(sim_cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.001)
    await sim_rt.start()
    try:
        res_s = await sim_rt.teaching.start_session(goal="按开关", skill_name="press-switch")
        assert res_s["ok"] is True
        await sim_rt.teaching.record_mock_drag(joints_rad=[0.1, -0.5, 0.7, 0.1, 0.3, 0.0])
        await asyncio.sleep(0.05)
        await sim_rt.teaching.record_mock_drag(joints_rad=[0.2, -0.6, 0.8, 0.2, 0.3, 0.0])
        res_f = await sim_rt.teaching.finish_session()
        assert res_f["ok"] is True
        assert res_f["skill"]["recorded_mode"] == "simulation"
    finally:
        await sim_rt.stop()

    # 2. Boot a real B601-DM runtime pointing at the same data_dir and attempt replay without allow_cross_mode
    hw_cfg = load_config(config_path="configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    hw_cfg.system.data_dir = sim_cfg.system.data_dir
    hw_cfg.system.sqlite_path = str(tmp_path / "data" / "hw_test.db")
    hw_cfg.hardware.layer1_safety_record.verified = True
    hw_cfg.hardware.transport["control_rate_hz"] = 100.0
    fake_sdk = _MinimalFakeB601SDK([0.0, -0.45, -0.55, 0.20, 0.0, 0.0])
    hw_adapter = ReBotB601Adapter(
        hw_cfg,
        root_dir=REPO_ROOT,
        sdk_arm_factory=lambda _yaml: fake_sdk,
        kinematics_backend=_MinimalFakeKinematics(),
    )
    hw_rt = RobotRuntime(hw_cfg, root_dir=REPO_ROOT, robot_adapter=hw_adapter)
    await hw_rt.start()
    try:
        call_res = await hw_rt.call_tool(
            "replay_learned_skill",
            {"skill_name": "press-switch", "wait": True},
        )
        assert call_res.ok is False
        assert "仿真模式" in call_res.message or "SAFETY_BLOCKED" in str(call_res.error_code)
    finally:
        await hw_rt.stop()


@pytest.mark.asyncio
async def test_cross_process_mcp_and_cli_teach_commands(tmp_path: Path) -> None:
    cfg = _make_isolated_config(tmp_path)
    rt = RobotRuntime(cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.001)
    await rt.start()
    mcp_srv = RobotMcpServer(rt, host="127.0.0.1", port=0)
    await mcp_srv.start_background_http()
    try:
        client = RobotMcpClient(mcp_srv.mcp_url, token=mcp_srv.internal_token)
        st0 = await client.get_teaching_status()
        assert st0["active"] is False

        start_res = await client.invoke_teaching_action({"action": "start", "goal": "递纸巾"})
        assert start_res["ok"] is True
        st1 = await client.get_teaching_status()
        assert st1["active"] is True

        await rt.teaching.record_mock_drag(joints_rad=[0.18, -0.50, 0.72, 0.05, 0.40, 0.0])
        await asyncio.sleep(0.05)
        await client.invoke_teaching_action({"action": "gripper", "gripper_action": "close"})
        await rt.teaching.record_mock_drag(joints_rad=[-0.12, -0.42, 0.60, 0.05, 0.40, 0.0])
        fin_res = await client.invoke_teaching_action({"action": "finish"})
        assert fin_res["ok"] is True
        assert fin_res["skill"]["skill_name"] == "hand-tissue"
    finally:
        await mcp_srv.stop_background_http()
        await rt.stop()

    # Verify CLI `/teach` slash commands work cleanly against LocalGatewayChannelTarget
    agent_rt = AgentRuntime(cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.001)
    await agent_rt.start()
    try:
        cli = CliChannel(agent_rt.channel_target)
        _, out1 = await cli.handle_slash_command("/teach start 倒水")
        assert "重力补偿" in out1
        _, out_drag = await cli.handle_slash_command("/teach drag 0.1 -0.5 0.7 0.1 0.4 0.0")
        assert '"ok": true' in out_drag.lower()
        _, out_wait = await cli.handle_slash_command("/teach wait 2")
        assert "2" in out_wait
        _, out_fin = await cli.handle_slash_command("/teach finish")
        assert "倒水" in out_fin or "pour-water" in out_fin
    finally:
        await agent_rt.stop()


def test_web_api_teaching_lifecycle_and_keyframe_preview(tmp_path: Path) -> None:
    cfg = _make_isolated_config(tmp_path)
    rt = AgentRuntime(cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.001)
    app = create_app(rt)
    with TestClient(app) as client:
        st0 = client.get("/api/v1/teaching/status")
        assert st0.status_code == 200
        assert st0.json()["active"] is False

        r_start = client.post("/api/v1/teaching/start", json={"goal": "泡咖啡"})
        assert r_start.status_code == 200
        assert r_start.json()["ok"] is True

        r_drag1 = client.post(
            "/api/v1/teaching/mock-drag",
            json={"joints_rad": [0.22, -0.58, 0.82, 0.12, 0.35, 0.0], "step_label": "拿杯子"},
        )
        assert r_drag1.status_code == 200

        r_g = client.post("/api/v1/teaching/gripper", json={"action": "close", "label": "抓紧杯子"})
        assert r_g.status_code == 200

        r_w = client.post("/api/v1/teaching/wait", json={"duration_sec": 4.0, "label": "等咖啡萃取"})
        assert r_w.status_code == 200

        r_drag2 = client.post(
            "/api/v1/teaching/mock-drag",
            json={"joints_rad": [-0.10, -0.35, 0.62, 0.05, 0.40, 0.0], "step_label": "端出来"},
        )
        assert r_drag2.status_code == 200

        r_fin = client.post("/api/v1/teaching/finish", json={})
        assert r_fin.status_code == 200
        saved_slug = r_fin.json()["skill"]["skill_name"]
        assert saved_slug == "make-coffee"

        # Inspect learned skill detail + trajectory summary + keyframe image preview!
        doc_resp = client.get(f"/api/v1/skills/docs/{saved_slug}")
        assert doc_resp.status_code == 200
        doc = doc_resp.json()["skill"]
        assert doc["origin"] == "learned"
        assert "trajectory_summary" in doc
        assert len(doc["trajectory_summary"]["segments"]) >= 3
        kf_urls = [k["image_url"] for k in doc["trajectory_summary"]["keyframes"] if k.get("image_url")]
        if kf_urls:
            img_resp = client.get(kf_urls[0])
            assert img_resp.status_code == 200
            assert img_resp.headers["content-type"].startswith("image/")

        # Execute the learned skill workflow via Web API
        run_resp = client.post(
            f"/api/v1/skills/docs/{saved_slug}/run",
            json={"params": {"speed_scale": 0.6}, "wait": True},
        )
        assert run_resp.status_code == 200
        assert run_resp.json()["ok"] is True


@pytest.mark.asyncio
async def test_e2e_teaching_voice_close_open_and_release_gripper(tmp_path: Path) -> None:
    """Regression test: '关闭夹爪', '打开夹爪', '释放夹爪' actuate gripper in teaching; '开抽屉' stays annotation."""
    cfg = _make_isolated_config(tmp_path)
    rt = AgentRuntime(cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.001)
    await rt.start()
    try:
        sid = "teach_gripper_voice"
        r0 = await rt.agent_gateway.handle_turn("打开示教功能，我来教你开抽屉", session_id=sid, channel="voice")
        assert rt.teaching.is_active is True
        assert "请开始" in r0.reply or "示教" in r0.reply
        assert rt.robot.is_gripper_compliant is True

        # "开抽屉" must NOT trigger gripper (recorded as step annotation)
        r_ann = await rt.agent_gateway.handle_turn("现在开抽屉", session_id=sid, channel="voice")
        assert "记下了" in r_ann.reply
        assert rt.robot.read_gripper_feedback().open_ratio == pytest.approx(1.0, abs=0.05)

        # "关闭夹爪" MUST actuate gripper closed (regression for learned-skill-d9ec5d bug!)
        r_close = await rt.agent_gateway.handle_turn("关闭夹爪", session_id=sid, channel="voice")
        assert "夹紧" in r_close.reply
        assert rt.robot.read_gripper_feedback().open_ratio == pytest.approx(0.0, abs=0.05)
        assert rt.robot.is_gripper_compliant is False

        # "释放夹爪" MUST switch clamped gripper back to compliant hand-drag without opening
        r_rel = await rt.agent_gateway.handle_turn("释放夹爪", session_id=sid, channel="voice")
        assert "手掰" in r_rel.reply or "释放" in r_rel.reply
        assert rt.robot.is_gripper_compliant is True

        # "把夹爪打开" MUST actuate gripper open and remain hand-draggable
        r_open = await rt.agent_gateway.handle_turn("把夹爪打开", session_id=sid, channel="voice")
        assert "松开" in r_open.reply
        assert rt.robot.read_gripper_feedback().open_ratio == pytest.approx(1.0, abs=0.05)
        assert rt.robot.is_gripper_compliant is True

        await rt.teaching.cancel_session(reason="test_done")
    finally:
        await rt.stop()

"""Tests for the unlimited free-drag / zero-gravity mode tool (`drag_mode`),
gateway voice fast-path, REST API, teaching handoff, and B601 posvel drop-proof switching.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rebot_agent.api.app import create_app
from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.asyncio
async def test_drag_mode_mcp_tool_unlimited_lifecycle_safety_and_teaching_handoff(tmp_path: Path) -> None:
    """Verify `drag_mode` enters unlimited gravity comp without recording, blocks autonomous arm motion,
    allows gripper control, supports pause/resume/exit, and hands off cleanly with `teach_skill`.
    """
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "drag_mode.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")

    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt.start()
    try:
        # 1. Initial status is inactive with explicit timeout_sec=None
        st0 = await rt.robot_runtime.call_tool("drag_mode", {"action": "status"})
        assert st0.ok is True
        assert st0.data["active"] is False
        assert st0.data["timeout_sec"] is None
        assert st0.data["teaching_active"] is False

        # 2. Enter unlimited free-drag mode -> active, gravity_comp_active, NO teaching recording started
        ent = await rt.robot_runtime.call_tool("drag_mode", {"action": "enter"})
        assert ent.ok is True
        assert ent.data["active"] is True
        assert ent.data["paused"] is False
        assert ent.data["gravity_comp_active"] is True
        assert ent.data["timeout_sec"] is None
        assert rt.teaching.is_active is False
        assert rt.safety.is_teach_mode is True

        # 3. Autonomous arm motion MUST be hard-blocked while in drag_mode; gripper_control MUST still work!
        blocked_arm = await rt.robot_runtime.call_tool("arm_control", {"action": "home"}, wait=True)
        assert blocked_arm.ok is False
        assert "teaching mode" in blocked_arm.message.lower() or "blocked" in blocked_arm.message.lower()

        ok_grip = await rt.robot_runtime.call_tool("gripper_control", {"action": "close", "grip_force": "soft"}, wait=True)
        assert ok_grip.ok is True

        rel_g = await rt.robot_runtime.call_tool("drag_mode", {"action": "release_gripper"})
        assert rel_g.ok is True

        # 4. Pause & resume lock/unlock posture while staying inside free-drag mode
        p_res = await rt.robot_runtime.call_tool("drag_mode", {"action": "pause"})
        assert p_res.ok is True
        assert p_res.data["active"] is True
        assert p_res.data["paused"] is True
        assert p_res.data["gravity_comp_active"] is False

        r_res = await rt.robot_runtime.call_tool("drag_mode", {"action": "resume"})
        assert r_res.ok is True
        assert r_res.data["active"] is True
        assert r_res.data["paused"] is False
        assert r_res.data["gravity_comp_active"] is True

        # 5. Starting a teaching session while in free-drag mode hands off cleanly without failing
        t_start = await rt.teaching.start_session(goal="测试切换示教", skill_name="handoff-test")
        assert t_start["ok"] is True
        assert rt.teaching.is_active is True

        # While teaching recording is active, drag_mode enter/exit MUST NOT corrupt teaching session
        drag_during_teach = await rt.robot_runtime.call_tool("drag_mode", {"action": "exit"})
        assert drag_during_teach.ok is False
        assert drag_during_teach.error_code == "TEACHING_ACTIVE"

        # Cancel teaching, re-enter drag_mode, then exit cleanly and verify autonomous arm_control works again
        await rt.teaching.cancel_session(reason="test_done")
        ent2 = await rt.robot_runtime.call_tool("drag_mode", {"action": "enter"})
        assert ent2.ok is True
        ex = await rt.robot_runtime.call_tool("drag_mode", {"action": "exit"})
        assert ex.ok is True
        assert ex.data["active"] is False
        assert rt.safety.is_teach_mode is False

        ok_arm = await rt.robot_runtime.call_tool("arm_control", {"action": "home"}, wait=True)
        assert ok_arm.ok is True
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_drag_mode_gateway_voice_fast_path_and_rest_api(tmp_path: Path) -> None:
    """Verify voice/chat fast-path phrases and REST API endpoints for unlimited drag_mode."""
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "drag_api.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")

    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt.start()
    try:
        # 1. Gateway voice fast-path: enter -> pause -> resume -> exit (zero LLM roundtrip)
        res_enter = await rt.agent_gateway.handle_turn("进入零重力模式", session_id="s_drag", channel="voice")
        assert res_enter.control_mode == "drag_mode"
        assert res_enter.tool_calls and res_enter.tool_calls[0]["tool_name"] == "drag_mode"
        assert rt.safety.is_teach_mode is True
        assert rt.teaching.is_active is False

        # Standalone "停" during free drag safely pauses (locks stiff in MIT) instead of failing
        res_stop = await rt.agent_gateway.handle_turn("停", session_id="s_drag", channel="voice")
        assert res_stop.control_mode == "drag_mode"
        assert rt.robot.is_gravity_comp_active is False
        assert rt.safety.is_teach_mode is True

        res_resume = await rt.agent_gateway.handle_turn("继续拖拽", session_id="s_drag", channel="voice")
        assert res_resume.control_mode == "drag_mode"
        assert rt.robot.is_gravity_comp_active is True

        res_exit = await rt.agent_gateway.handle_turn("退出零重力模式", session_id="s_drag", channel="voice")
        assert res_exit.control_mode == "drag_mode"
        assert rt.safety.is_teach_mode is False
    finally:
        await rt.stop()

    # 2. REST API GET/POST /api/v1/arm/drag-mode
    rt2 = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    app = create_app(runtime=rt2, root_dir=REPO_ROOT, start_mcp_http=False)
    with TestClient(app) as client:
        r0 = client.get("/api/v1/arm/drag-mode")
        assert r0.status_code == 200
        assert r0.json()["drag_mode"]["active"] is False
        assert r0.json()["drag_mode"]["timeout_sec"] is None

        r1 = client.post("/api/v1/arm/drag-mode", json={"action": "enter"})
        assert r1.status_code == 200
        assert r1.json()["active"] is True
        assert r1.json()["timeout_sec"] is None

        r2 = client.post("/api/v1/arm/drag-mode", json={"action": "pause"})
        assert r2.status_code == 200
        assert r2.json()["paused"] is True

        r3 = client.post("/api/v1/arm/drag-mode", json={"action": "exit"})
        assert r3.status_code == 200
        assert r3.json()["active"] is False


@pytest.mark.asyncio
async def test_drag_mode_b601_posvel_parks_before_mit_switch_and_never_times_out(tmp_path: Path) -> None:
    """Verify `drag_mode` on B601-DM (`posvel` default) parks safely before POS_VEL<->MIT transitions
    so the arm never drops mid-air, and remains active with no timeout limit.
    """
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "b601_drag_data")
    cfg.system.sqlite_path = str(tmp_path / "b601_drag_data" / "drag.db")
    cfg.skills.installed_dir = str(tmp_path / "b601_drag_data" / "installed")
    cfg.hardware.layer1_safety_record.verified = True
    cfg.hardware.transport["control_rate_hz"] = 100.0

    class _MState:
        def __init__(self, pos: float = 0.0) -> None:
            self.status_code = 1
            self.fault_code = 0
            self.pos = pos
            self.vel = 0.0
            self.torq = 0.0
            self.t_mos = 31.0
            self.t_rotor = 32.0

    class _MHandle:
        def __init__(self, st: _MState) -> None:
            self._st = st

        def get_state(self) -> _MState:
            return self._st

        def request_feedback(self) -> None:
            pass

    class _JCfg:
        def __init__(self, name: str, mid: int) -> None:
            self.name = name
            self.motor_id = mid
            self.model = "4340P" if mid <= 3 else "4310"

    class _FakeArm:
        def __init__(self, parent: Any) -> None:
            self._p = parent
            self.mode = "pos_vel"
            self.mode_switch_poses: list[tuple[str, list[float]]] = []

        def enable(self) -> None:
            pass

        def disable(self) -> None:
            pass

        def mode_pos_vel(self, vlim: Any = None) -> bool:
            _ = vlim
            self.mode = "pos_vel"
            self.mode_switch_poses.append(("pos_vel", [float(x) for x in self._p.q[:6]]))
            return True

        def mode_mit(self, kp: Any = None, kd: Any = None) -> bool:
            _ = (kp, kd)
            self.mode = "mit"
            self.mode_switch_poses.append(("mit", [float(x) for x in self._p.q[:6]]))
            return True

        def send_pos_vel(self, pos: np.ndarray, vlim: Any = None) -> None:
            _ = vlim
            with self._p._lock:
                self._p.q[:6] = np.asarray(pos, dtype=np.float64)[:6]
                for i in range(6):
                    self._p._states[i].pos = float(self._p.q[i])

        def send_mit(self, pos: np.ndarray, **kw: Any) -> None:
            _ = kw
            with self._p._lock:
                self._p.q[:6] = np.asarray(pos, dtype=np.float64)[:6]
                for i in range(6):
                    self._p._states[i].pos = float(self._p.q[i])

    class _FakeGrip:
        def __init__(self, parent: Any) -> None:
            self._p = parent
            self.mode = "mit"

        def enable(self) -> None:
            pass

        def disable(self) -> None:
            pass

        def mode_mit(self, kp: Any = None, kd: Any = None) -> bool:
            _ = (kp, kd)
            self.mode = "mit"
            return True

        def send_mit(self, pos: np.ndarray, **kw: Any) -> None:
            _ = (pos, kw)

    class _FakeSDK:
        def __init__(self) -> None:
            self._lock = threading.RLock()
            self.has_gripper = True
            # Start elevated at home pose (NOT parked!)
            self.q = np.array([0.0, -0.45, -0.55, 0.20, 0.0, 0.0, -1.0], dtype=np.float64)
            self.qd = np.zeros(7, dtype=np.float64)
            self.tau = np.zeros(7, dtype=np.float64)
            self._states = [_MState(float(self.q[i])) for i in range(7)]
            self._all_joints = [_JCfg(f"joint{i + 1}", i + 1) for i in range(6)] + [_JCfg("gripper", 7)]
            self._motor_map = {
                **{f"joint{i + 1}": _MHandle(self._states[i]) for i in range(6)},
                "gripper": _MHandle(self._states[6]),
            }
            self.arm = _FakeArm(self)
            self.gripper = _FakeGrip(self)
            self._running = False
            self._th: threading.Thread | None = None

        def connect(self) -> None:
            pass

        def get_state(self, request_feedback: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            _ = request_feedback
            with self._lock:
                return self.q.copy(), self.qd.copy(), self.tau.copy()

        def start_control_loop(self, cb: Any, rate: float = 100.0) -> None:
            self._running = True
            dt = 1.0 / max(20.0, float(rate))

            def _loop() -> None:
                while self._running:
                    cb(self, dt)
                    time.sleep(dt)

            self._th = threading.Thread(target=_loop, daemon=True)
            self._th.start()

        def stop_control_loop(self) -> None:
            self._running = False
            if self._th is not None and self._th.is_alive():
                self._th.join(timeout=1.0)

        def disconnect(self) -> None:
            self.stop_control_loop()

    fake_sdk = _FakeSDK()
    adapter = ReBotB601Adapter(cfg, root_dir=REPO_ROOT, sdk_arm_factory=lambda _hw: fake_sdk, stream_hz=80.0)
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, robot_adapter=adapter)
    await rt.start()
    try:
        assert adapter.arm_control_mode == "posvel"
        # Enter drag_mode from elevated home pose -> MUST park to [0,0,0,0,0,0] BEFORE switching to MIT!
        ent = await rt.robot_runtime.call_tool("drag_mode", {"action": "enter"})
        assert ent.ok is True
        assert ent.data["active"] is True
        assert ent.data["timeout_sec"] is None
        mit_switches = [pose for mode, pose in fake_sdk.arm.mode_switch_poses if mode == "mit"]
        assert mit_switches, "Expected POS_VEL -> MIT switch"
        assert max(abs(x) for x in mit_switches[-1]) <= 0.15, (
            f"POS_VEL -> MIT switched away from park: {mit_switches[-1]}"
        )

        # Simulate user dragging arm elevated in zero-gravity mode
        with fake_sdk._lock:
            fake_sdk.q[:6] = np.array([0.2, -0.6, -0.7, 0.3, 0.0, 0.0])
            for i in range(6):
                fake_sdk._states[i].pos = float(fake_sdk.q[i])
        time.sleep(0.05)

        # Exit drag_mode -> MUST fold safely back to park in MIT BEFORE switching back to POS_VEL!
        ex = await rt.robot_runtime.call_tool("drag_mode", {"action": "exit"})
        assert ex.ok is True
        assert ex.data["active"] is False
        assert adapter.arm_control_mode == "posvel"
        pv_switches = [pose for mode, pose in fake_sdk.arm.mode_switch_poses if mode == "pos_vel"]
        assert len(pv_switches) >= 2
        assert max(abs(x) for x in pv_switches[-1]) <= 0.20, (
            f"MIT -> POS_VEL switched away from park: {pv_switches[-1]}"
        )
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_drag_mode_heavy_payload_auto_weigh_keep_gripper_and_anti_float_clear(tmp_path: Path) -> None:
    """Verify heavy-object drag mode on B601-DM:
    1. Auto-weighs 0.80 kg held object from stationary Pinocchio Jacobian residuals (~85% anti-float scale).
    2. Preserves gripper lock (`keep_gripper_locked=True`) on entry so heavy object is NEVER dropped.
    3. Adds exact payload gravity feedforward with collision-safe dynamic torque cap (>9 Nm on J3).
    4. Auto-clears payload compensation to 0.0 kg on gripper open or release_gripper (anti-float safety!).
    5. Rejects weighing if arm is shaking/pushed by human hand, and rejects out-of-range payload_kg.
    """
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "b601_heavy_drag")
    cfg.system.sqlite_path = str(tmp_path / "b601_heavy_drag" / "heavy.db")
    cfg.skills.installed_dir = str(tmp_path / "b601_heavy_drag" / "installed")
    cfg.hardware.layer1_safety_record.verified = True
    cfg.hardware.transport["control_rate_hz"] = 100.0
    cfg.hardware.transport["gripper_closed_rad"] = 0.0
    cfg.hardware.transport["gripper_open_rad"] = -2.0

    class _MState:
        def __init__(self, pos: float = 0.0) -> None:
            self.status_code = 1
            self.fault_code = 0
            self.pos = pos
            self.vel = 0.0
            self.torq = 0.0
            self.t_mos = 31.0
            self.t_rotor = 32.0

    class _MHandle:
        def __init__(self, st: _MState) -> None:
            self._st = st

        def get_state(self) -> _MState:
            return self._st

        def request_feedback(self) -> None:
            pass

    class _JCfg:
        def __init__(self, name: str, mid: int) -> None:
            self.name = name
            self.motor_id = mid
            self.model = "4340P" if mid <= 3 else "4310"

    class _FakeArm:
        def __init__(self, parent: Any) -> None:
            self._p = parent
            self.mode = "pos_vel"
            self.mit_taus: list[np.ndarray] = []

        def enable(self) -> None:
            pass

        def disable(self) -> None:
            pass

        def mode_pos_vel(self, vlim: Any = None) -> bool:
            _ = vlim
            self.mode = "pos_vel"
            return True

        def mode_mit(self, kp: Any = None, kd: Any = None) -> bool:
            _ = (kp, kd)
            self.mode = "mit"
            return True

        def send_pos_vel(self, pos: np.ndarray, vlim: Any = None) -> None:
            _ = vlim
            with self._p._lock:
                self._p.q[:6] = np.asarray(pos, dtype=np.float64)[:6]
                for i in range(6):
                    self._p._states[i].pos = float(self._p.q[i])

        def send_mit(self, pos: np.ndarray, **kw: Any) -> None:
            with self._p._lock:
                self._p.q[:6] = np.asarray(pos, dtype=np.float64)[:6]
                if "tau" in kw and kw["tau"] is not None:
                    self.mit_taus.append(np.asarray(kw["tau"], dtype=np.float64).copy())
                for i in range(6):
                    self._p._states[i].pos = float(self._p.q[i])

    class _FakeGrip:
        def __init__(self, parent: Any) -> None:
            self._p = parent
            self.mode = "mit"
            self.last_kp: float = 6.0

        def enable(self) -> None:
            pass

        def disable(self) -> None:
            pass

        def mode_mit(self, kp: Any = None, kd: Any = None) -> bool:
            _ = (kp, kd)
            self.mode = "mit"
            return True

        def send_mit(self, pos: np.ndarray, **kw: Any) -> None:
            with self._p._lock:
                if "kp" in kw and kw["kp"] is not None:
                    self.last_kp = float(np.asarray(kw["kp"]).reshape(-1)[0])
                q_s = float(np.asarray(pos).reshape(-1)[0])
                if self.last_kp > 0.1:
                    self._p.q[6] = q_s
                    self._p._states[6].pos = q_s
                    if q_s < -0.95:
                        self._p.tau[6] = 0.05
                        self._p._states[6].torq = 0.05

    class _FakeHeavySDK:
        def __init__(self) -> None:
            self._lock = threading.RLock()
            self.has_gripper = True
            # Start extended carrying an 0.80 kg heavy mug, gripper clamped at -0.9 rad with 1.4 Nm holding torque
            self.q = np.array([0.2, -0.8, -0.7, 0.3, 0.1, 0.2, -0.9], dtype=np.float64)
            self.qd = np.zeros(7, dtype=np.float64)
            self.tau = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.4], dtype=np.float64)
            self._states = [_MState(float(self.q[i])) for i in range(7)]
            self._states[6].torq = 1.4
            self._all_joints = [_JCfg(f"joint{i + 1}", i + 1) for i in range(6)] + [_JCfg("gripper", 7)]
            self._motor_map = {
                **{f"joint{i + 1}": _MHandle(self._states[i]) for i in range(6)},
                "gripper": _MHandle(self._states[6]),
            }
            self.arm = _FakeArm(self)
            self.gripper = _FakeGrip(self)
            self._running = False
            self._th: threading.Thread | None = None

        def connect(self) -> None:
            pass

        def get_state(self, request_feedback: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            _ = request_feedback
            with self._lock:
                return self.q.copy(), self.qd.copy(), self.tau.copy()

        def start_control_loop(self, cb: Any, rate: float = 100.0) -> None:
            self._running = True
            dt = 1.0 / max(20.0, float(rate))

            def _loop() -> None:
                while self._running:
                    cb(self, dt)
                    time.sleep(dt)

            self._th = threading.Thread(target=_loop, daemon=True)
            self._th.start()

        def stop_control_loop(self) -> None:
            self._running = False
            if self._th is not None and self._th.is_alive():
                self._th.join(timeout=1.0)

        def disconnect(self) -> None:
            self.stop_control_loop()

    fake_sdk = _FakeHeavySDK()
    adapter = ReBotB601Adapter(cfg, root_dir=REPO_ROOT, sdk_arm_factory=lambda _hw: fake_sdk, stream_hz=80.0)
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, robot_adapter=adapter)
    await rt.start()
    try:
        # Seed realistic physical motor torque = g_empty(q) + tau_payload(q, 0.80 kg) using real Pinocchio kinematics!
        assert adapter._kin is not None
        q_ext = fake_sdk.q[:6].copy()
        g_empty_ext = adapter._kin.gravity_torque(q_ext)
        tau_08_ext = adapter._kin.payload_gravity_torque(q_ext, 0.80)
        with fake_sdk._lock:
            fake_sdk.tau[:6] = g_empty_ext + tau_08_ext
            for i in range(6):
                fake_sdk._states[i].torq = float(fake_sdk.tau[i])
        time.sleep(0.06)

        # 1. Enter drag_mode with auto_weigh=True -> weighs 0.80 kg -> applies ~0.68 kg (85%), keeps gripper LOCKED!
        ent = await rt.robot_runtime.call_tool("drag_mode", {"action": "enter", "auto_weigh": True})
        assert ent.ok is True
        assert ent.data["active"] is True
        assert ent.data["gripper_compliant"] is False, "Gripper MUST stay locked when carrying heavy payload!"
        assert fake_sdk.gripper.last_kp == pytest.approx(6.0, abs=0.2)

        # Wait for 0.40s smooth payload ramp to complete, then move to extended pose and inspect feedforward torque
        time.sleep(0.45)
        assert adapter.gravity_comp_payload_kg == pytest.approx(0.68, abs=0.03)
        tau_loaded = adapter._compute_gravity_comp_tau(q_ext, np.zeros(6), include_soft_wall=False)
        expected_tau_loaded = g_empty_ext + adapter._kin.payload_gravity_torque(q_ext, 0.68)
        # J3 magnitude exceeds unloaded 9.0 Nm cap (~10.47 Nm) and matches exact Pinocchio payload model!
        assert abs(float(tau_loaded[2])) > 9.5
        assert np.allclose(tau_loaded, expected_tau_loaded, atol=0.15)

        # 2. Disturbance rejection: while hand shakes the arm (qd=0.25), weigh_payload MUST refuse cleanly
        with fake_sdk._lock:
            fake_sdk.qd[1] = 0.25
        w_bad = await rt.robot_runtime.call_tool("drag_mode", {"action": "weigh_payload"})
        assert w_bad.ok is False
        assert "静止" in w_bad.message
        with fake_sdk._lock:
            fake_sdk.qd[1] = 0.0

        # 3. Anti-float safety: opening gripper MUST automatically clear payload compensation to 0.0 kg!
        open_res = await rt.robot_runtime.call_tool("gripper_control", {"action": "open"}, wait=True)
        assert open_res.ok is True
        time.sleep(0.25)
        assert adapter.gravity_comp_payload_kg == pytest.approx(0.0, abs=1e-3)

        # 4. Manual set_payload + release_gripper ALSO clears payload to 0.0 kg
        set_p = await rt.robot_runtime.call_tool("drag_mode", {"action": "set_payload", "payload_kg": 0.60})
        assert set_p.ok is True
        time.sleep(0.45)
        assert adapter.gravity_comp_payload_kg == pytest.approx(0.54, abs=0.02)  # 90% anti-float scale

        rel_res = await rt.robot_runtime.call_tool("drag_mode", {"action": "release_gripper"})
        assert rel_res.ok is True
        time.sleep(0.25)
        assert adapter.gravity_comp_payload_kg == pytest.approx(0.0, abs=1e-3)

        # 5. Out-of-range payload (>1.20 kg) rejected fail-closed
        bad_p = await rt.robot_runtime.call_tool("drag_mode", {"action": "set_payload", "payload_kg": 1.80})
        assert bad_p.ok is False
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_drag_mode_voice_fast_path_heavy_payload_phrases(tmp_path: Path) -> None:
    """Verify Chinese voice fast-path parses weights (g/kg) and weigh/clear commands cleanly."""
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "drag_heavy_voice.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")

    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt.start()
    try:
        # 1. Enter with explicit gram weight ("带着500克重物进入拖拽模式")
        r1 = await rt.agent_gateway.handle_turn("带着500克重物进入拖拽模式", session_id="s_heavy", channel="voice")
        assert r1.control_mode == "drag_mode"
        assert r1.tool_calls[0]["args"]["payload_kg"] == pytest.approx(0.50)
        assert r1.tool_calls[0]["args"]["keep_gripper_locked"] is True
        assert rt.robot.is_gripper_compliant is False
        assert rt.robot.gravity_comp_payload_kg == pytest.approx(0.45, abs=0.01)

        # 1.5 Saying "打开夹爪" during drag_mode MUST call motorized `gripper_control(open)` (NOT release_gripper!)
        # AND auto-clear payload compensation to 0.0 kg!
        r_open = await rt.agent_gateway.handle_turn("打开夹爪", session_id="s_heavy", channel="voice")
        assert r_open.control_mode == "drag_mode"
        assert r_open.tool_calls[0]["tool_name"] == "gripper_control"
        assert r_open.tool_calls[0]["args"]["action"] == "open"
        assert rt.robot.gravity_comp_payload_kg == pytest.approx(0.0, abs=1e-3)

        # Saying "用力关闭夹爪" calls `gripper_control(close, grip_force="firm")`
        r_close = await rt.agent_gateway.handle_turn("用力关闭夹爪", session_id="s_heavy", channel="voice")
        assert r_close.control_mode == "drag_mode"
        assert r_close.tool_calls[0]["tool_name"] == "gripper_control"
        assert r_close.tool_calls[0]["args"]["action"] == "close"
        assert r_close.tool_calls[0]["args"]["grip_force"] == "firm"

        # 2. Update weight mid-drag ("设置负载 0.8 公斤")
        r2 = await rt.agent_gateway.handle_turn("设置负载 0.8 公斤", session_id="s_heavy", channel="voice")
        assert r2.control_mode == "drag_mode"
        assert r2.tool_calls[0]["args"]["action"] == "set_payload"
        assert rt.robot.gravity_comp_payload_kg == pytest.approx(0.72, abs=0.01)

        # 3. Clear payload ("清零负载")
        r3 = await rt.agent_gateway.handle_turn("清零负载", session_id="s_heavy", channel="voice")
        assert r3.control_mode == "drag_mode"
        assert r3.tool_calls[0]["args"]["action"] == "clear_payload"
        assert rt.robot.gravity_comp_payload_kg == pytest.approx(0.0, abs=1e-3)

        # 4. Auto-weigh ("称重")
        r4 = await rt.agent_gateway.handle_turn("称重", session_id="s_heavy", channel="voice")
        assert r4.control_mode == "drag_mode"
        assert r4.tool_calls[0]["args"]["action"] == "weigh_payload"

        # 5. Exit drag mode
        r5 = await rt.agent_gateway.handle_turn("退出拖拽模式", session_id="s_heavy", channel="voice")
        assert r5.control_mode == "drag_mode"
        assert rt.safety.is_teach_mode is False
    finally:
        await rt.stop()

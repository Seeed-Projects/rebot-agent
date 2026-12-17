"""Tests for real-time gripper force limiting, force presets (soft/normal/firm),
temperature-aware thermal derating, MotionGuard torque ceiling, GripperControlSkill,
and learned-skill grip force refinement/replay.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.hardware.base import (
    MotionCommand,
    MotionCommandType,
    resolve_gripper_torque_limit_nm,
)
from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeMotorState:
    def __init__(
        self,
        *,
        pos: float = 0.0,
        vel: float = 0.0,
        torq: float = 0.0,
        t_mos: float = 32.0,
        t_rotor: float = 34.0,
    ) -> None:
        self.status_code = 1
        self.fault_code = 0
        self.pos = pos
        self.vel = vel
        self.torq = torq
        self.t_mos = t_mos
        self.t_rotor = t_rotor


class _FakeMotorHandle:
    def __init__(self, state: _FakeMotorState) -> None:
        self._state = state

    def get_state(self) -> _FakeMotorState:
        return self._state

    def request_feedback(self) -> None:
        pass


class _FakeJointCfg:
    def __init__(self, name: str, motor_id: int, model: str = "4310") -> None:
        self.name = name
        self.motor_id = motor_id
        self.model = model


class _FakeArmGroup:
    def __init__(self, parent: _FakeForceGripperSDK) -> None:
        self._parent = parent
        self.mode = "pos_vel"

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
        _ = (pos, vlim)

    def send_mit(self, pos: np.ndarray, **kwargs: Any) -> None:
        _ = (pos, kwargs)


class _FakeGripperGroup:
    def __init__(self, parent: _FakeForceGripperSDK) -> None:
        self._parent = parent
        self.mode = "mit"
        self.mit_history: list[dict[str, float]] = []

    def enable(self) -> None:
        pass

    def disable(self) -> None:
        pass

    def mode_mit(self, kp: Any = None, kd: Any = None) -> bool:
        _ = (kp, kd)
        self.mode = "mit"
        return True

    def send_mit(
        self,
        pos: np.ndarray,
        vel: np.ndarray | None = None,
        kp: np.ndarray | None = None,
        kd: np.ndarray | None = None,
        tau: np.ndarray | None = None,
    ) -> None:
        q_send = float(np.asarray(pos).reshape(-1)[0])
        kp_v = float(np.asarray(kp).reshape(-1)[0]) if kp is not None else 6.0
        kd_v = float(np.asarray(kd).reshape(-1)[0]) if kd is not None else 0.35
        tau_ff = float(np.asarray(tau).reshape(-1)[0]) if tau is not None else 0.0
        self._parent.step_gripper_physics(q_send=q_send, kp=kp_v, kd=kd_v, tau_ff=tau_ff)


class _FakeForceGripperSDK:
    """Simulated B601-DM SDK with realistic MIT gripper contact against a rigid object."""

    def __init__(
        self,
        *,
        initial_gripper: float = -2.0,
        object_contact_rad: float | None = -1.0,
    ) -> None:
        self._lock = threading.RLock()
        self.has_gripper = True
        self.q = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, initial_gripper], dtype=np.float64)
        self.qd = np.zeros(7, dtype=np.float64)
        self.tau = np.zeros(7, dtype=np.float64)
        self.object_contact_rad = object_contact_rad
        self.gripper_state = _FakeMotorState(pos=initial_gripper, t_mos=32.0, t_rotor=34.0)
        self._all_joints = [
            _FakeJointCfg(f"joint{i + 1}", i + 1, "4340P" if i < 3 else "4310")
            for i in range(6)
        ] + [_FakeJointCfg("gripper", 7, "4310")]
        self._motor_map: dict[str, _FakeMotorHandle] = {
            f"joint{i + 1}": _FakeMotorHandle(_FakeMotorState(t_mos=31.0, t_rotor=32.0))
            for i in range(6)
        }
        self._motor_map["gripper"] = _FakeMotorHandle(self.gripper_state)
        self.arm = _FakeArmGroup(self)
        self.gripper = _FakeGripperGroup(self)
        self._ctrl_running = False
        self._ctrl_thread: threading.Thread | None = None

    def step_gripper_physics(self, *, q_send: float, kp: float, kd: float, tau_ff: float) -> None:
        with self._lock:
            q_cur = float(self.q[6])
            cmd_tau = kp * (q_send - q_cur) + tau_ff
            self.gripper.mit_history.append(
                {
                    "q_send": q_send,
                    "q_meas": q_cur,
                    "kp": kp,
                    "kd": kd,
                    "cmd_tau": cmd_tau,
                }
            )
            # Move toward q_send until hitting object_contact_rad (closing is toward 0.0 from -2.0)
            step = float(np.clip(q_send - q_cur, -0.04, 0.04))
            q_next = q_cur + step
            if self.object_contact_rad is not None and q_send > self.object_contact_rad and q_next >= self.object_contact_rad:
                self.q[6] = self.object_contact_rad
                self.qd[6] = 0.0
                self.tau[6] = kp * (q_send - self.object_contact_rad) + tau_ff
            else:
                self.q[6] = q_next
                self.qd[6] = step / 0.01
                self.tau[6] = 0.06 if abs(step) > 1e-4 else 0.0
            self.gripper_state.pos = float(self.q[6])
            self.gripper_state.vel = float(self.qd[6])
            self.gripper_state.torq = float(self.tau[6])

    def connect(self) -> None:
        pass

    def get_state(self, request_feedback: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _ = request_feedback
        with self._lock:
            return self.q.copy(), self.qd.copy(), self.tau.copy()

    def start_control_loop(self, callback: Any, rate: float = 100.0) -> None:
        self._ctrl_running = True
        dt = 1.0 / max(20.0, float(rate))

        def _loop() -> None:
            while self._ctrl_running:
                callback(self, dt)
                time.sleep(dt)

        self._ctrl_thread = threading.Thread(target=_loop, daemon=True)
        self._ctrl_thread.start()

    def stop_control_loop(self) -> None:
        self._ctrl_running = False
        if self._ctrl_thread is not None and self._ctrl_thread.is_alive():
            self._ctrl_thread.join(timeout=1.0)

    def disconnect(self) -> None:
        self.stop_control_loop()


def test_b601_realtime_mit_gripper_force_clamping_from_ms_zero(tmp_path: Path) -> None:
    """Verify 200Hz MIT position-lead clamping enforces soft/normal/firm torque ceilings
    from the very first tick (zero first-contact impact spike) without dropping firm grasps early.
    """
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "b601_force_data")
    cfg.hardware.layer1_safety_record.verified = True
    cfg.hardware.transport["control_rate_hz"] = 100.0
    cfg.hardware.transport["gripper_closed_rad"] = 0.0
    cfg.hardware.transport["gripper_open_rad"] = -2.0

    sdk = _FakeForceGripperSDK(initial_gripper=-2.0, object_contact_rad=-1.0)
    adapter = ReBotB601Adapter(cfg, root_dir=REPO_ROOT, sdk_arm_factory=lambda _hw: sdk, stream_hz=80.0)
    adapter.connect()
    try:
        # 1. SOFT grasp (0.40 Nm): closing onto cup at -1.0 rad MUST NEVER exceed 0.40 Nm at ANY tick!
        sdk.gripper.mit_history.clear()
        res_soft = adapter.set_gripper(0.0, max_torque_nm=0.40)
        assert res_soft.ok is True
        assert sdk.gripper.mit_history, "Expected MIT frames sent during soft close"
        peak_soft_tau = max(abs(h["cmd_tau"]) for h in sdk.gripper.mit_history)
        assert peak_soft_tau <= 0.41, f"Soft close spiked to {peak_soft_tau:.3f} Nm (> 0.40 Nm limit!)"
        fb_soft = adapter.read_gripper_feedback()
        assert fb_soft.is_holding_detected is True
        assert fb_soft.max_torque_nm == pytest.approx(0.40, abs=0.01)
        assert fb_soft.torque_nm is not None and abs(fb_soft.torque_nm) <= 0.42

        # 2. Re-open, then FIRM grasp (1.80 Nm): reaches high holding torque for heavy objects without exceeding 1.80 Nm
        res_open = adapter.set_gripper(1.0)
        assert res_open.ok is True
        sdk.gripper.mit_history.clear()
        res_firm = adapter.set_gripper(0.0, max_torque_nm=1.80)
        assert res_firm.ok is True
        peak_firm_tau = max(abs(h["cmd_tau"]) for h in sdk.gripper.mit_history)
        assert 1.50 <= peak_firm_tau <= 1.82, f"Expected firm close peak near 1.80 Nm, got {peak_firm_tau:.3f} Nm"
        fb_firm = adapter.read_gripper_feedback()
        assert fb_firm.is_holding_detected is True
        assert fb_firm.max_torque_nm == pytest.approx(1.80, abs=0.01)
        assert fb_firm.thermal_derated is False

        # 3. Holding FIRM at cool temp (34°C) after >3s (simulating 5s transit) MUST NOT drop torque!
        with adapter._lock:
            adapter._gripper_last_cmd_at = time.monotonic() - 5.0
        time.sleep(0.08)
        fb_transit = adapter.read_gripper_feedback()
        assert fb_transit.thermal_derated is False
        assert fb_transit.max_torque_nm == pytest.approx(1.80, abs=0.01)
        assert fb_transit.torque_nm is not None and abs(fb_transit.torque_nm) >= 1.50

        # 4. Real motor temperature rises to 63°C (mid warn=58 / limit=68) -> linear derating kicks in
        sdk.gripper_state.t_rotor = 63.0
        with adapter._lock:
            adapter._last_meta_poll_at = 0.0
        time.sleep(0.08)
        fb_warm = adapter.read_gripper_feedback()
        assert fb_warm.thermal_derated is True
        assert fb_warm.temperature_c == pytest.approx(63.0, abs=0.5)
        assert fb_warm.max_torque_nm is not None and 0.90 <= fb_warm.max_torque_nm <= 1.35

        # 5. Motor temperature reaches >= 68°C -> hard thermal derating to 0.50 Nm immediately caps MIT lead
        sdk.gripper_state.t_rotor = 70.0
        with adapter._lock:
            adapter._last_meta_poll_at = 0.0
        time.sleep(0.08)
        fb_hot = adapter.read_gripper_feedback()
        assert fb_hot.thermal_derated is True
        assert fb_hot.max_torque_nm == pytest.approx(0.50, abs=0.02)
        assert abs(sdk.gripper.mit_history[-1]["cmd_tau"]) <= 0.52

        # 6. Long unattended idle (>45s) with missing temp telemetry -> fallback safety derating
        sdk.gripper_state.t_rotor = 0.0
        sdk.gripper_state.t_mos = 0.0
        with adapter._lock:
            adapter._last_meta_poll_at = 0.0
            adapter._gripper_last_cmd_at = time.monotonic() - 50.0
        time.sleep(0.08)
        fb_idle = adapter.read_gripper_feedback()
        assert fb_idle.thermal_derated is True
        assert fb_idle.max_torque_nm is not None and fb_idle.max_torque_nm <= 0.61
    finally:
        adapter.disconnect(park_first=False)


@pytest.mark.asyncio
async def test_gripper_skill_presets_and_motion_guard_torque_ceiling(tmp_path: Path) -> None:
    """Verify GripperControlSkill (soft/normal/firm/custom) and MotionGuard fail-closed ceiling."""
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "gripper_force.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    cfg.hardware.transport["gripper_max_safe_torque_nm"] = 2.00

    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt.start()
    try:
        # 1. Resolve helper defaults & overrides
        t_soft, ceiling = resolve_gripper_torque_limit_nm(cfg.hardware.transport, grip_force="soft")
        assert t_soft == pytest.approx(0.40)
        assert ceiling == pytest.approx(2.00)

        # 2. Direct MotionGuard check rejects over-ceiling torque fail-closed
        bad_cmd = MotionCommand(
            command_type=MotionCommandType.SET_GRIPPER,
            gripper_open_ratio=0.0,
            gripper_max_torque_nm=2.50,
        )
        verdict, res = rt.safety.execute_guarded_motion(bad_cmd, lambda _spd: rt.robot.set_gripper(0.0, max_torque_nm=2.50))
        assert verdict.allowed is False
        assert res is None
        assert "outside safe range" in verdict.reason

        # 3. Call gripper_control via MCP tool with soft, firm, and custom torque
        r_soft = await rt.robot_runtime.call_tool(
            "gripper_control",
            {"action": "close", "grip_force": "soft"},
            wait=True,
        )
        assert r_soft.ok is True
        assert r_soft.data["grip_force"] == "soft"
        assert r_soft.data["applied_max_torque_nm"] == pytest.approx(0.40, abs=0.01)
        assert "轻柔" in r_soft.message

        r_firm = await rt.robot_runtime.call_tool(
            "gripper_control",
            {"action": "close", "grip_force": "firm"},
            wait=True,
        )
        assert r_firm.ok is True
        assert r_firm.data["grip_force"] == "firm"
        assert r_firm.data["applied_max_torque_nm"] == pytest.approx(1.80, abs=0.01)
        assert "牢固" in r_firm.message

        # 4. Custom torque exceeding configured transport ceiling (2.00 Nm) blocked by MotionGuard
        r_over = await rt.robot_runtime.call_tool(
            "gripper_control",
            {"action": "close", "max_torque_nm": 2.15},
            wait=True,
        )
        assert r_over.ok is False
        assert "2.00" in r_over.message or "safe range" in r_over.message.lower()
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_learned_skill_refine_and_replay_grip_force(tmp_path: Path) -> None:
    """Verify taught skills support persistent grip_force refinement and runtime replay override."""
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "teach_force.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")

    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt.start()
    try:
        # Record a quick 1-grasp skill in simulation
        s_res = await rt.teaching.start_session(goal="拿满水杯", skill_name="carry-heavy-mug")
        assert s_res["ok"] is True
        rt.robot.simulate_manual_drag(joints_rad=[0.05, -0.45, 0.72, 0.0, 0.45, 0.0])
        time.sleep(0.08)
        await rt.teaching.control_gripper(action="close", label="抓水杯")
        rt.robot.simulate_manual_drag(joints_rad=[0.15, -0.35, 0.65, 0.0, 0.40, 0.0])
        time.sleep(0.08)
        await rt.teaching.control_gripper(action="open", label="放水杯")
        f_res = await rt.teaching.finish_session(skill_name="carry-heavy-mug")
        assert f_res["ok"] is True

        # Persist grip_force="firm" onto closing gripper segment via teach_skill(action="refine")
        ref = await rt.robot_runtime.call_tool(
            "teach_skill",
            {"action": "refine", "skill_name": "carry-heavy-mug", "grip_force": "firm"},
            wait=True,
        )
        assert ref.ok is True
        assert "firm" in ref.message

        # Verify persisted segment field & rollback works
        loaded = rt.robot_runtime.skill_manager.load_learned_trajectory("carry-heavy-mug")
        assert loaded is not None
        _entry, traj = loaded
        close_segs = [s for s in traj["segments"] if s["kind"] == "gripper" and s.get("gripper_action") == "close"]
        assert close_segs and close_segs[0]["grip_force"] == "firm"

        # Runtime replay with grip_force="soft" overrides persisted firm force cleanly
        rep = await rt.robot_runtime.call_tool(
            "replay_learned_skill",
            {
                "skill_name": "carry-heavy-mug",
                "visual_alignment": "off",
                "verify_after_action": "off",
                "grip_force": "soft",
            },
            wait=True,
        )
        assert rep.ok is True
        assert rt.robot.read_gripper_feedback().max_torque_nm == pytest.approx(0.40, abs=0.01)
    finally:
        await rt.stop()


def test_b601_gripper_long_stroke_4_5_rad_open_and_0x07_disabled_self_heal(tmp_path: Path) -> None:
    """Verify two real B601-DM field fixes:
    1. Full -4.5 rad opening stroke under realistic friction (~1.6 rad/s) completes without false stall timeout.
    2. If gripper motor 0x07 drops into DISABLED / zero-torque non-response (`status_code=0`, `tau=-0.01 Nm`),
       `set_gripper(1.0)` re-asserts MIT + enable on ONLY motor 0x07 and opens cleanly.
    """
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "b601_long_open")
    cfg.hardware.layer1_safety_record.verified = True
    cfg.hardware.transport["control_rate_hz"] = 100.0
    cfg.hardware.transport["gripper_closed_rad"] = 0.0
    cfg.hardware.transport["gripper_open_rad"] = -4.5

    class _RecoverableGripperHandle(_FakeMotorHandle):
        def __init__(self, state: _FakeMotorState) -> None:
            super().__init__(state)
            self.ensure_mode_calls = 0
            self.enable_calls = 0

        def ensure_mode(self, mode: Any, timeout_ms: int = 1000) -> None:
            _ = (mode, timeout_ms)
            self.ensure_mode_calls += 1

        def enable(self) -> None:
            self.enable_calls += 1
            self._state.status_code = 1

    class _LongStrokeFrictionSDK(_FakeForceGripperSDK):
        def __init__(self) -> None:
            super().__init__(initial_gripper=-0.086, object_contact_rad=None)
            self.grip_handle = _RecoverableGripperHandle(self.gripper_state)
            self._motor_map["gripper"] = self.grip_handle

        def step_gripper_physics(self, *, q_send: float, kp: float, kd: float, tau_ff: float) -> None:
            with self._lock:
                q_cur = float(self.q[6])
                if self.gripper_state.status_code == 0:
                    # Simulate disabled 0x07: ignores send_mit, stays frozen with -0.01 Nm noise
                    self.qd[6] = 0.0
                    self.tau[6] = -0.01
                    self.gripper_state.pos = q_cur
                    self.gripper_state.vel = 0.0
                    self.gripper_state.torq = -0.01
                    return
                # Realistic damped rack speed (~1.7 rad/s at 1.4 Nm with ~0.25 Nm friction)
                cmd_tau = kp * (q_send - q_cur) + tau_ff
                net = max(0.0, abs(cmd_tau) - 0.25)
                v_rad_s = math.copysign(min(2.6, net / max(kd, 0.25)), cmd_tau) if net > 0.0 else 0.0
                q_next = q_cur + v_rad_s * 0.01
                if (q_send - q_cur) * (q_send - q_next) < 0:
                    q_next = q_send
                self.q[6] = q_next
                self.qd[6] = v_rad_s
                self.tau[6] = -0.22 if v_rad_s < -0.05 else (0.22 if v_rad_s > 0.05 else -0.02)
                self.gripper_state.pos = float(self.q[6])
                self.gripper_state.vel = float(self.qd[6])
                self.gripper_state.torq = float(self.tau[6])

    import math

    sdk = _LongStrokeFrictionSDK()
    adapter = ReBotB601Adapter(cfg, root_dir=REPO_ROOT, sdk_arm_factory=lambda _hw: sdk, stream_hz=80.0)
    adapter.connect()
    try:
        # Simulate motor 0x07 mysteriously falling into DISABLED (status_code=0) with zero fault
        sdk.gripper_state.status_code = 0
        res = adapter.set_gripper(1.0)
        assert res.ok is True, f"Expected self-healed full -4.5 rad open to succeed, got: {res.message}"
        assert sdk.grip_handle.ensure_mode_calls >= 1
        assert sdk.grip_handle.enable_calls >= 1
        assert sdk.q[6] == pytest.approx(-4.5, abs=0.08)
        assert adapter.read_gripper_feedback().open_ratio >= 0.98
    finally:
        adapter.disconnect(park_first=False)

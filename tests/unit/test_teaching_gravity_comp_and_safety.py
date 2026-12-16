"""Unit tests for B601-DM gravity-compensation kinesthetic teaching & SafetySupervisor teach guard."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot_agent.core.config import load_config
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.stop_keywords import classify_stop_intent
from rebot_agent.hardware.base import MotionCommand, MotionCommandType
from rebot_agent.hardware.mock_robot import MockRobotAdapter
from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter
from rebot_agent.safety.states import SafetyState
from rebot_agent.safety.supervisor import SafetySupervisor
from rebot_agent.world.models import HumanState, Pose3D
from rebot_agent.world.state_store import WorldStateStore

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeArmGroup:
    def __init__(self, parent: _FakeB601TeachSDK) -> None:
        self._parent = parent
        self.num_joints = 6
        self.enabled = False
        self.mode = "pos_vel"
        self._mit_kp = np.array([120.0, 120.0, 120.0, 18.0, 18.0, 18.0], dtype=np.float64)
        self._mit_kd = np.array([8.0, 8.0, 8.0, 2.0, 2.0, 2.0], dtype=np.float64)
        self.mode_pos_vel_calls: int = 0
        self.mode_mit_calls: int = 0
        self.mit_calls: list[dict[str, Any]] = []
        self.pos_vel_calls: int = 0

    def mode_pos_vel(self, vlim: np.ndarray | None = None) -> bool:
        _ = vlim
        self.mode = "pos_vel"
        self.mode_pos_vel_calls += 1
        return True

    def mode_mit(self) -> bool:
        self.mode = "mit"
        self.mode_mit_calls += 1
        return True

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def send_pos_vel(self, pos: np.ndarray, vlim: np.ndarray | None = None) -> None:
        _ = vlim
        self.pos_vel_calls += 1
        with self._parent._lock:
            if self.enabled and not self._parent.estopped:
                self._parent.q[:6] = pos[:6].copy()

    def send_mit(
        self,
        pos: np.ndarray,
        vel: np.ndarray | None = None,
        kp: np.ndarray | None = None,
        kd: np.ndarray | None = None,
        tau: np.ndarray | None = None,
    ) -> None:
        with self._parent._lock:
            kp_arr = np.asarray(kp, dtype=np.float64).copy() if kp is not None else np.zeros(6)
            kd_arr = np.asarray(kd, dtype=np.float64).copy() if kd is not None else np.zeros(6)
            self.mit_calls.append(
                {
                    "pos": np.asarray(pos, dtype=np.float64).copy(),
                    "vel": np.asarray(vel, dtype=np.float64).copy() if vel is not None else np.zeros(6),
                    "kp": kp_arr,
                    "kd": kd_arr,
                    "tau": np.asarray(tau, dtype=np.float64).copy() if tau is not None else np.zeros(6),
                    "t": time.monotonic(),
                }
            )
            # In stiff autonomous MIT mode (kp > 10), track commanded position smoothly
            if self.enabled and not self._parent.estopped and float(np.max(kp_arr)) > 10.0:
                self._parent.q[:6] = np.asarray(pos, dtype=np.float64)[:6].copy()


class _FakeGripperGroup:
    def __init__(self, parent: _FakeB601TeachSDK) -> None:
        self._parent = parent
        self.num_joints = 1
        self.enabled = False
        self.mode = "mit"
        self.mit_calls: int = 0
        self.mit_history: list[dict[str, float]] = []

    def mode_mit(self) -> bool:
        self.mode = "mit"
        return True

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def send_mit(self, pos: np.ndarray, **kwargs: Any) -> None:
        with self._parent._lock:
            self.mit_calls += 1
            kp_v = float(np.asarray(kwargs.get("kp", [6.0]), dtype=np.float64).reshape(-1)[0])
            kd_v = float(np.asarray(kwargs.get("kd", [1.0]), dtype=np.float64).reshape(-1)[0])
            self.mit_history.append({"pos": float(pos[0]), "kp": kp_v, "kd": kd_v})
            if self.enabled and not self._parent.estopped and kp_v > 0.1:
                self._parent.q[6] = float(pos[0])


class _FakeB601TeachSDK:
    def __init__(self, initial_joints: list[float], initial_gripper: float = 0.8) -> None:
        self._lock = threading.RLock()
        self.q = np.array([*initial_joints, initial_gripper], dtype=np.float64)
        self.qd = np.zeros(7, dtype=np.float64)
        self.tau = np.zeros(7, dtype=np.float64)
        self.has_gripper = True
        self.arm = _FakeArmGroup(self)
        self.gripper = _FakeGripperGroup(self)
        self.connected = False
        self.estopped = False
        self._running = False
        self._thread: threading.Thread | None = None

    def connect(self) -> None:
        self.connected = True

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
        self.connected = False


class _FakeKinematics:
    def fk(self, q_arm: list[float] | np.ndarray) -> tuple[list[float], list[float]]:
        _ = q_arm
        return [0.28, 0.0, 0.28], [0.0, 0.0, 0.0]

    def gravity_torque(self, q_arm: list[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(q_arm, dtype=np.float64)
        # Non-trivial gravity profile (bounded)
        return np.array([0.0, -2.5 * np.cos(arr[1]), -1.2 * np.cos(arr[2]), -0.4, 0.1, 0.0], dtype=np.float64)


def _make_b601_config(tmp_path: Path, *, verified: bool) -> Any:
    cfg = load_config(config_path="configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "test.db")
    cfg.hardware.layer1_safety_record.verified = verified
    cfg.hardware.transport["control_rate_hz"] = 100.0
    return cfg


def test_b601_gravity_comp_blocked_when_layer1_unverified(tmp_path: Path) -> None:
    cfg = _make_b601_config(tmp_path, verified=False)
    fake_sdk = _FakeB601TeachSDK([0.0, -0.45, -0.55, 0.20, 0.0, 0.0])
    adapter = ReBotB601Adapter(
        cfg,
        root_dir=REPO_ROOT,
        sdk_arm_factory=lambda _yaml: fake_sdk,
        kinematics_backend=_FakeKinematics(),
    )
    with pytest.raises(RuntimeError, match="Layer-1"):
        adapter.enter_gravity_compensation()
    assert not adapter.is_gravity_comp_active


def test_b601_gravity_comp_fade_soft_limit_gripper_and_zero_jump_exit(tmp_path: Path) -> None:
    """Verify optional unified MIT mode (`arm_control_mode='mit'`) parks to [0,0,0,0,0,0] before teaching,
    enters/pauses/resumes/exits with 0ms mode switches, and unconditionally releases gripper
    to zero-resistance hand-draggable MIT (kp=0, kd=0) even if left partially closed with residual torque."""
    cfg = _make_b601_config(tmp_path, verified=True)
    cfg.hardware.transport["arm_control_mode"] = "mit"
    cfg.hardware.transport["default_joint_velocity_rad_s"] = 0.90
    cfg.hardware.transport["max_safe_joint_velocity_rad_s"] = 0.90
    init_q = [0.0, -0.45, -0.55, 0.20, 0.0, 0.0]
    # Reproduce real hardware state: gripper left at 24% open (-0.48 rad) with residual static torque (-0.35 Nm)
    fake_sdk = _FakeB601TeachSDK(init_q, initial_gripper=-0.48)
    fake_sdk.tau[6] = -0.35
    adapter = ReBotB601Adapter(
        cfg,
        root_dir=REPO_ROOT,
        sdk_arm_factory=lambda _yaml: fake_sdk,
        kinematics_backend=_FakeKinematics(),
    )
    adapter.connect()
    try:
        assert adapter.is_online()
        # B601-DM default is unified MIT: mode_mit() runs ONCE at connect and NEVER mode_pos_vel()
        assert fake_sdk.arm.mode == "mit"
        assert adapter.arm_control_mode == "mit"
        assert fake_sdk.arm.mode_mit_calls == 1
        assert fake_sdk.arm.mode_pos_vel_calls == 0

        # Enter teaching from elevated home pose -> MUST park to [0,0,0,0,0,0] first, with ZERO extra mode_mit()!
        res_enter = adapter.enter_gravity_compensation(kp=1.5, kd=1.0, transition_duration=0.12)
        assert res_enter["ok"] is True
        assert res_enter["seamless_transition"] is True
        assert res_enter["parked_before_switch"] is True
        assert adapter.is_gravity_comp_active is True
        assert adapter.is_gripper_compliant is True
        assert fake_sdk.arm.mode == "mit"
        assert fake_sdk.arm.mode_mit_calls == 1  # Zero runtime mode switch!
        # Started cleanly at folded park pose [0,0,0,0,0,0]
        assert float(np.max(np.abs(adapter.read_arm_state().joint_positions_rad))) <= 0.12

        # Wait briefly for several 100Hz MIT gravity-comp frames after fade completes
        time.sleep(0.15)
        assert len(fake_sdk.arm.mit_calls) >= 5
        last_mit = fake_sdk.arm.mit_calls[-1]
        assert float(last_mit["kp"][1]) == pytest.approx(1.5, abs=0.25)
        assert float(last_mit["kd"][1]) == pytest.approx(1.0, abs=0.25)
        # Gravity torque applied and clamped safely within cap
        assert abs(float(last_mit["tau"][1])) > 0.5
        assert float(np.max(np.abs(last_mit["tau"]))) <= 9.0

        # Gripper MUST unconditionally be in zero-resistance hand-draggable MIT (kp=0.0, kd=0.0)
        assert fake_sdk.gripper.mit_history[-1]["kp"] == pytest.approx(0.0, abs=1e-6)
        assert fake_sdk.gripper.mit_history[-1]["kd"] == pytest.approx(0.0, abs=1e-6)

        # Autonomous arm move MUST be rejected while gravity compensation is active
        blocked = adapter.move_joints([0.1, -0.5, -0.6, 0.2, 0.0, 0.0])
        assert blocked.ok is False
        assert "gravity-compensation" in blocked.message

        # Closing gripper via command engages active MIT holding stiffness (kp=6.0) & moves closed
        g_close = adapter.set_gripper(0.0)
        assert g_close.ok is True
        assert adapter.is_gripper_compliant is False
        time.sleep(0.05)
        assert fake_sdk.gripper.mit_history[-1]["kp"] == pytest.approx(6.0, abs=0.1)

        # Releasing gripper returns to zero-resistance hand-draggable mode without moving jaws
        g_rel = adapter.release_gripper_compliant()
        assert g_rel["ok"] is True
        assert adapter.is_gripper_compliant is True
        time.sleep(0.05)
        assert fake_sdk.gripper.mit_history[-1]["kp"] == pytest.approx(0.0, abs=1e-6)
        assert fake_sdk.gripper.mit_history[-1]["kd"] == pytest.approx(0.0, abs=1e-6)

        # Opening gripper via command drives open, then returns to hand-draggable compliant mode
        g_open = adapter.set_gripper(1.0)
        assert g_open.ok is True
        assert adapter.is_gripper_compliant is True

        # Pause & resume stay in MIT with ZERO mode switches!
        p_res = adapter.pause_gravity_compensation()
        assert p_res["ok"] is True
        assert adapter.is_gravity_comp_active is False
        assert fake_sdk.arm.mode_mit_calls == 1
        assert fake_sdk.arm.mode_pos_vel_calls == 0
        assert float(fake_sdk.arm.mit_calls[-1]["kp"][1]) > 50.0
        r_res = adapter.resume_gravity_compensation()
        assert r_res["ok"] is True
        assert adapter.is_gravity_comp_active is True
        assert fake_sdk.arm.mode_mit_calls == 1

        # Simulate human dragging arm to a new pose near J2 soft upper limit (0.0)
        with fake_sdk._lock:
            fake_sdk.q[:6] = np.array([0.35, -0.02, -0.75, 0.30, 0.10, -0.05], dtype=np.float64)
        time.sleep(0.08)
        tau_near_lim = adapter._compute_gravity_comp_tau(
            np.array([0.35, -0.01, -0.75, 0.30, 0.10, -0.05]), np.zeros(6), include_soft_wall=True
        )
        # Soft limit wall pushes J2 downward (negative) away from 0.0 upper bound
        assert float(tau_near_lim[1]) < -1.0

        # Zero-jump exit locks onto live dragged pose seamlessly in MIT (ZERO mode_pos_vel call!)
        res_exit = adapter.exit_gravity_compensation()
        assert res_exit["ok"] is True
        assert adapter.is_gravity_comp_active is False
        assert adapter.is_gripper_compliant is False
        assert fake_sdk.arm.mode == "mit"
        assert fake_sdk.arm.mode_pos_vel_calls == 0
        arm_after = adapter.read_arm_state()
        assert arm_after.joint_positions_rad[0] == pytest.approx(0.35, abs=0.05)

        # Emergency stop clears gravity comp immediately
        assert adapter.enter_gravity_compensation(transition_duration=0.05)["ok"] is True
        adapter.emergency_stop("test_estop")
        assert adapter.is_gravity_comp_active is False
    finally:
        adapter.disconnect(park_first=False)


def test_b601_posvel_fallback_auto_parks_before_mit_switch_and_exit(tmp_path: Path) -> None:
    """Default B601-DM config uses POS_VEL for normal motion and MIT+g(q) for teaching:
    NEVER switch POS_VEL<->MIT in mid-air; auto-park before entering MIT and before exiting back to POS_VEL."""
    cfg = _make_b601_config(tmp_path, verified=True)
    # Default in configs/hardware_b601_dm.yaml is now "posvel" without any manual override
    assert cfg.hardware.transport["arm_control_mode"] == "posvel"
    cfg.hardware.transport["default_joint_velocity_rad_s"] = 0.90
    cfg.hardware.transport["max_safe_joint_velocity_rad_s"] = 0.90
    elevated_q = [0.0, -0.45, -0.55, 0.20, 0.0, 0.0]
    fake_sdk = _FakeB601TeachSDK(elevated_q, initial_gripper=-2.0)

    q_at_mode_mit: list[np.ndarray] = []
    q_at_mode_pos_vel: list[np.ndarray] = []
    orig_mode_mit = fake_sdk.arm.mode_mit
    orig_mode_pv = fake_sdk.arm.mode_pos_vel

    def _spy_mode_mit() -> bool:
        with fake_sdk._lock:
            q_at_mode_mit.append(fake_sdk.q[:6].copy())
        return orig_mode_mit()

    def _spy_mode_pv(vlim: np.ndarray | None = None) -> bool:
        with fake_sdk._lock:
            q_at_mode_pos_vel.append(fake_sdk.q[:6].copy())
        return orig_mode_pv(vlim)

    fake_sdk.arm.mode_mit = _spy_mode_mit  # type: ignore[method-assign]
    fake_sdk.arm.mode_pos_vel = _spy_mode_pv  # type: ignore[method-assign]

    adapter = ReBotB601Adapter(
        cfg,
        root_dir=REPO_ROOT,
        sdk_arm_factory=lambda _yaml: fake_sdk,
        kinematics_backend=_FakeKinematics(),
    )
    adapter.connect()
    try:
        assert fake_sdk.arm.mode == "pos_vel"
        assert adapter.arm_control_mode == "posvel"

        # Entering teach mode from elevated home pose MUST auto-park to [0,0,0,0,0,0] BEFORE mode_mit()!
        res_enter = adapter.enter_gravity_compensation(transition_duration=0.05)
        assert res_enter["ok"] is True
        assert res_enter["parked_before_switch"] is True
        assert len(q_at_mode_mit) == 1
        assert float(np.max(np.abs(q_at_mode_mit[0]))) <= 0.15

        # Simulate human lifting the arm during teaching, then exiting back to POS_VEL
        with fake_sdk._lock:
            fake_sdk.q[:6] = np.array([0.20, -0.50, -0.60, 0.25, 0.0, 0.0], dtype=np.float64)
        time.sleep(0.06)

        q_at_mode_pos_vel.clear()
        res_exit = adapter.exit_gravity_compensation()
        assert res_exit["ok"] is True
        assert fake_sdk.arm.mode == "pos_vel"
        assert len(q_at_mode_pos_vel) == 1
        # MUST have safely folded back to park in stiff MIT BEFORE switching to POS_VEL!
        assert float(np.max(np.abs(q_at_mode_pos_vel[0]))) <= 0.18
    finally:
        adapter.disconnect(park_first=False)


def test_b601_posvel_segment_reteach_never_switches_mode_in_midair(tmp_path: Path) -> None:
    """Drop-proof L2 partial segment re-teach in default POS_VEL mode:
    1. Rejects prepare_mit_mode_at_park() while elevated;
    2. Parks in POS_VEL -> switches POS_VEL->MIT ONLY at park -> rises to elevated q_seg_start in MIT;
    3. Enters gravity comp with park_first=False cleanly at q_seg_start without dropping or bouncing to park;
    4. Exits back to POS_VEL ONLY after folding back to park in MIT."""
    cfg = _make_b601_config(tmp_path, verified=True)
    cfg.hardware.transport["default_joint_velocity_rad_s"] = 0.90
    cfg.hardware.transport["max_safe_joint_velocity_rad_s"] = 0.90
    elevated_q = [0.0, -0.45, -0.55, 0.20, 0.0, 0.0]
    seg_start_q = [0.18, -0.50, -0.60, 0.25, 0.0, 0.0]
    fake_sdk = _FakeB601TeachSDK(elevated_q, initial_gripper=-2.0)

    q_at_mode_mit: list[np.ndarray] = []
    q_at_mode_pos_vel: list[np.ndarray] = []
    orig_mit = fake_sdk.arm.mode_mit
    orig_pv = fake_sdk.arm.mode_pos_vel

    def _spy_mit() -> bool:
        with fake_sdk._lock:
            q_at_mode_mit.append(fake_sdk.q[:6].copy())
        return orig_mit()

    def _spy_pv(vlim: np.ndarray | None = None) -> bool:
        with fake_sdk._lock:
            q_at_mode_pos_vel.append(fake_sdk.q[:6].copy())
        return orig_pv(vlim)

    fake_sdk.arm.mode_mit = _spy_mit  # type: ignore[method-assign]
    fake_sdk.arm.mode_pos_vel = _spy_pv  # type: ignore[method-assign]

    adapter = ReBotB601Adapter(
        cfg,
        root_dir=REPO_ROOT,
        sdk_arm_factory=lambda _yaml: fake_sdk,
        kinematics_backend=_FakeKinematics(),
    )
    adapter.connect()
    try:
        assert adapter.arm_control_mode == "posvel"
        # Refuses mid-air POS_VEL -> MIT switch!
        rej = adapter.prepare_mit_mode_at_park()
        assert rej["ok"] is False
        assert len(q_at_mode_mit) == 0

        # Park in POS_VEL -> switch to stiff MIT at park -> move up to elevated segment start
        assert adapter.park(speed_scale=0.8).ok is True
        prep = adapter.prepare_mit_mode_at_park()
        assert prep["ok"] is True
        assert prep["switched"] is True
        assert adapter.arm_control_mode == "mit"
        assert len(q_at_mode_mit) == 1
        assert float(np.max(np.abs(q_at_mode_mit[0]))) <= 0.15

        assert adapter.move_joints(seg_start_q, speed_scale=0.8).ok is True
        # Enter teaching at elevated seg_start_q seamlessly (already in MIT, park_first=False)
        res_gc = adapter.enter_gravity_compensation(transition_duration=0.05, park_first=False)
        assert res_gc["ok"] is True
        assert res_gc["seamless_transition"] is True
        assert res_gc["parked_before_switch"] is False
        assert len(q_at_mode_mit) == 1  # Zero extra mode_mit() call!
        # Remained cleanly at elevated seg_start_q instead of bouncing back to park
        assert adapter.read_arm_state().joint_positions_rad[0] == pytest.approx(0.18, abs=0.04)

        # Lock paused, then exit -> folds back to park in MIT BEFORE switching back to POS_VEL!
        assert adapter.pause_gravity_compensation()["ok"] is True
        q_at_mode_pos_vel.clear()
        res_exit = adapter.exit_gravity_compensation()
        assert res_exit["ok"] is True
        assert adapter.arm_control_mode == "posvel"
        assert len(q_at_mode_pos_vel) == 1
        assert float(np.max(np.abs(q_at_mode_pos_vel[0]))) <= 0.18
    finally:
        adapter.disconnect(park_first=False)


def test_teach_voice_gripper_classifier_chinese_variants_and_guards() -> None:
    """Verify natural Chinese/English close/open/half/release commands match without false positives."""
    import re

    from rebot_agent.agent.gateway import _classify_teach_gripper_intent

    def _classify(text: str) -> str | None:
        compact = re.sub(r"[\s。，、！？!?,.;:：；'\"“”‘’]+", "", text.strip().lower())
        trimmed = re.sub(r"(?:啊|呀|吧|啦|呢|嘛|哦|哈|咯)+$", "", compact)
        return _classify_teach_gripper_intent(text.strip(), compact, trimmed)

    for phrase in (
        "关闭夹爪",
        "夹爪关闭",
        "把夹爪关上",
        "关一下夹爪",
        "关夹爪",
        "合上夹爪",
        "关闭",
        "关上",
        "合上",
        "夹紧",
        "夹住抽屉把手",
        "close gripper",
    ):
        assert _classify(phrase) == "close", f"Expected close for {phrase!r}"

    for phrase in (
        "打开夹爪",
        "夹爪打开",
        "把夹爪打开",
        "打开一下夹爪",
        "开夹爪",
        "张开夹爪",
        "松开夹爪",
        "打开",
        "松开",
        "张开",
        "松开抽屉把手",
        "open gripper",
    ):
        assert _classify(phrase) == "open", f"Expected open for {phrase!r}"

    assert _classify("半开") == "half"
    assert _classify("释放夹爪") == "release"
    assert _classify("手掰夹爪") == "release"

    # Negative guards: scene object open/close annotations MUST NOT false-trigger gripper
    for non_gripper in ("开抽屉", "现在开抽屉", "关抽屉", "按开关", "打开咖啡机", "开灯", "关门", "打开示教功能"):
        assert _classify(non_gripper) is None, f"Unexpected gripper match for {non_gripper!r}"


def test_safety_supervisor_teach_mode_gates_and_estop(tmp_path: Path) -> None:
    cfg = load_config(config_path="configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "test.db")

    bus = EventBus()
    world = WorldStateStore(cfg)
    robot = MockRobotAdapter(cfg, motion_step_delay_sec=0.001, root_dir=REPO_ROOT)
    robot.connect()
    safety = SafetySupervisor(cfg, robot, world, bus)
    safety.start()
    try:
        assert safety.state == SafetyState.SAFE_IDLE
        ok, _ = safety.enter_teach_mode(reason="test_coffee")
        assert ok is True
        assert safety.is_teach_mode is True
        assert robot.is_gravity_comp_active is True
        assert safety.status_snapshot()["teach_mode"] is True

        # Autonomous arm motion is strictly blocked by MotionGuard during teach mode
        verdict_arm = safety.validate_motion(
            MotionCommand(
                command_type=MotionCommandType.MOVE_JOINTS,
                target_joints_rad=[0.0, -0.35, 0.70, 0.0, 0.45, 0.0],
            )
        )
        assert verdict_arm.allowed is False
        assert "teaching mode" in verdict_arm.reason.lower()

        verdict_replay = safety.validate_motion(
            MotionCommand(
                command_type=MotionCommandType.REPLAY_TRAJECTORY,
                target_joints_rad=[0.0, -0.35, 0.70, 0.0, 0.45, 0.0],
            )
        )
        assert verdict_replay.allowed is False

        # Unauthorized gripper call is also blocked; explicitly authorized teach gripper passes even with close human!
        world.update_human(
            HumanState(
                detected=True,
                hand_pose=Pose3D(x=0.30, y=0.0, z=0.25),
                min_distance_m=0.05,
            )
        )
        verdict_g_unauth = safety.validate_motion(
            MotionCommand(command_type=MotionCommandType.SET_GRIPPER, gripper_open_ratio=0.0)
        )
        assert verdict_g_unauth.allowed is False

        verdict_g_auth, g_res = safety.execute_guarded_motion(
            MotionCommand(
                command_type=MotionCommandType.SET_GRIPPER,
                gripper_open_ratio=0.0,
                metadata={"allow_in_teach_mode": True},
            ),
            lambda _spd: robot.set_gripper(0.0),
        )
        assert verdict_g_auth.allowed is True
        assert g_res is not None and g_res.ok is True

        # E-Stop during teaching immediately clears teach mode & latches ESTOP
        safety.trigger_estop("test_btn", "Emergency stop during teach")
        assert safety.state == SafetyState.ESTOP_LATCHED
        assert safety.is_teach_mode is False
        assert robot.is_gravity_comp_active is False
    finally:
        safety.stop()
        robot.disconnect()


def test_stop_keywords_teach_mode_semantics() -> None:
    # Tier-1 E-Stop ALWAYS wins, even in teach mode
    assert classify_stop_intent("急停", teach_mode=True) == "estop"
    assert classify_stop_intent("紧急停止！", teach_mode=True) == "estop"

    # Explicit teach-finish phrases MUST NOT be intercepted as generic soft_stop in teach mode
    assert classify_stop_intent("停止示教", teach_mode=True) is None
    assert classify_stop_intent("好了，结束示教吧", teach_mode=True) is None
    assert classify_stop_intent("停止录制", teach_mode=True) is None

    # Outside teach mode, "停止示教" still classifies as soft_stop (contains 停止)
    assert classify_stop_intent("停止示教", teach_mode=False) == "soft_stop"

    # Standalone "停" / "别动" in teach mode still returns soft_stop (Gateway converts to safe pose-lock pause!)
    assert classify_stop_intent("停", teach_mode=True) == "soft_stop"
    assert classify_stop_intent("别动", teach_mode=True) == "soft_stop"

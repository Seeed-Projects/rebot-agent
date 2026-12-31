"""Stage 1 B601-DM real-adapter kinematics/safety tests & P0 voice-control skill tests.

Uses a deterministic in-memory fake RebotArm SDK paired with the REAL Pinocchio DM URDF
(`third_party/reBotArm_control_py/urdf/DM/urdf/ReBot_Arm_DM.urdf`) so every hardware safety
invariant is verified automatically without energizing `/dev/ttyACM0`.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter
from rebot_agent.world.models import Pose3D, UtteranceDoaRecord

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeJointGroup:
    def __init__(self, name: str, num_joints: int, parent: _FakeRebotArmSDK) -> None:
        self.name = name
        self.num_joints = num_joints
        self._parent = parent
        self.enabled = False
        self.mode = "mit"
        self.last_vlim: np.ndarray | None = None

    def mode_pos_vel(self, vlim: np.ndarray | None = None) -> bool:
        self.mode = "pos_vel"
        self.last_vlim = vlim.copy() if vlim is not None else None
        return True

    def mode_mit(self) -> bool:
        self.mode = "mit"
        return True

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def send_pos_vel(self, pos: np.ndarray, vlim: np.ndarray | None = None) -> None:
        self.last_vlim = vlim.copy() if vlim is not None else None
        self._parent.apply_arm_cmd(pos, vlim)

    def send_mit(self, pos: np.ndarray, **kwargs: Any) -> None:
        if self.name == "arm":
            kp = kwargs.get("kp")
            if kp is None or float(np.max(np.asarray(kp, dtype=np.float64))) > 10.0:
                vel = kwargs.get("vel")
                vlim_obs = np.abs(np.asarray(vel, dtype=np.float64)) if vel is not None else None
                self._parent.apply_arm_cmd(pos, vlim_obs)
        else:
            kp = kwargs.get("kp")
            if kp is None or float(np.max(np.asarray(kp, dtype=np.float64))) > 0.1:
                self._parent.apply_gripper_cmd(float(pos[0]))


class _FakeRebotArmSDK:
    """In-memory twin of `reBotArm_control_py.actuator.RebotArm` for deterministic testing."""

    def __init__(self, initial_joints: list[float], initial_gripper: float = 0.8) -> None:
        self._lock = threading.RLock()
        self.q = np.array([*initial_joints, initial_gripper], dtype=np.float64)
        self.qd = np.zeros(7, dtype=np.float64)
        self.tau = np.zeros(7, dtype=np.float64)
        self.has_gripper = True
        self.arm = _FakeJointGroup("arm", 6, self)
        self.gripper = _FakeJointGroup("gripper", 1, self)
        self.connected = False
        self.estopped = False
        self.disconnected_at_q: list[float] | None = None
        self.commanded_positions: list[list[float]] = []
        self.max_observed_vlim: float = 0.0

        self._running = False
        self._thread: threading.Thread | None = None

    def connect(self) -> None:
        self.connected = True

    def get_state(self, request_feedback: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with self._lock:
            return self.q.copy(), self.qd.copy(), self.tau.copy()

    def apply_arm_cmd(self, pos: np.ndarray, vlim: np.ndarray | None) -> None:
        with self._lock:
            if not self.arm.enabled or self.estopped:
                return
            if vlim is not None:
                self.max_observed_vlim = max(self.max_observed_vlim, float(np.max(vlim)))
            # Track target smoothly
            diff = pos[:6] - self.q[:6]
            self.qd[:6] = np.clip(diff * 20.0, -0.5, 0.5)
            self.q[:6] = pos[:6].copy()
            self.qd[:6] = np.zeros(6)
            self.commanded_positions.append([float(x) for x in pos[:6]])

    def apply_gripper_cmd(self, target_rad: float) -> None:
        with self._lock:
            if not self.gripper.enabled or self.estopped:
                return
            self.q[6] = target_rad
            self.qd[6] = 0.0

    def start_control_loop(self, fn: Any, rate: float = 100.0) -> None:
        self._running = True

        def _worker() -> None:
            dt = 1.0 / max(20.0, rate)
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
        with self._lock:
            self.disconnected_at_q = [float(x) for x in self.q[:6]]
        self.disable_all()
        self.connected = False


def test_b601_dm_adapter_zero_jump_min_jerk_fk_ik_cancel_park_and_estop(tmp_path: Path) -> None:
    """Verify ReBotB601Adapter with real Pinocchio DM URDF + fake motor bus."""
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "b601_adapter")

    # 1. Layer-1 unverified blocks physical connect!
    cfg.hardware.layer1_safety_record.verified = False
    blocked_adapter = ReBotB601Adapter(cfg, root_dir=REPO_ROOT)
    with pytest.raises(RuntimeError, match="Layer-1"):
        blocked_adapter.connect()

    # 2. With Layer-1 verified, connect locks target to ACTUAL non-zero initial posture (zero jump!)
    cfg.hardware.layer1_safety_record.verified = True
    cfg.hardware.transport["control_rate_hz"] = 100.0
    init_q = [0.25, -0.60, -0.80, 0.15, 0.10, 0.0]
    fake_sdk = _FakeRebotArmSDK(initial_joints=init_q, initial_gripper=0.8)
    adapter = ReBotB601Adapter(
        cfg,
        root_dir=REPO_ROOT,
        sdk_arm_factory=lambda _hw: fake_sdk,
        stream_hz=80.0,
    )

    adapter.connect()
    try:
        time.sleep(0.06)
        assert adapter.is_online() is True
        # First commanded positions MUST equal initial live posture (zero startup jump!)
        assert fake_sdk.commanded_positions
        assert np.allclose(fake_sdk.commanded_positions[0], init_q, atol=1e-4)

        # Real Pinocchio DM URDF FK populates accurate base_link EE coordinates
        st = adapter.read_arm_state()
        assert st.mode == "hardware"
        assert st.ee_pose.source == "b601_fk"
        assert st.ee_pose.z > 0.15

        # DM URDF joint limit guard rejects positive J3 (real DM J3 range is [-3.14, 0.0]!)
        with pytest.raises(ValueError, match="outside B601 limits"):
            adapter.move_joints([0.0, -0.45, +0.50, 0.0, 0.0, 0.0])

        # Smooth minimum-jerk joint move respects conservative velocity ceiling <= 0.90 rad/s
        res_j = adapter.move_joints([0.0, -0.45, -0.55, 0.20, 0.0, 0.0], speed_scale=1.0)
        assert res_j.ok is True
        assert fake_sdk.max_observed_vlim <= 0.50 + 1e-6

        # Real Pinocchio DM IK move_pose reaches a valid Cartesian target
        st_ready = adapter.read_arm_state()
        target_pose = Pose3D(
            x=round(st_ready.ee_pose.x + 0.03, 4),
            y=round(st_ready.ee_pose.y + 0.02, 4),
            z=round(st_ready.ee_pose.z + 0.02, 4),
            frame_id="base_link",
            unit="m",
        )
        res_p = adapter.move_pose(target_pose, speed_scale=0.8)
        assert res_p.ok is True
        time.sleep(0.05)
        st_after = adapter.read_arm_state()
        dist = math.sqrt(
            (st_after.ee_pose.x - target_pose.x) ** 2
            + (st_after.ee_pose.y - target_pose.y) ** 2
            + (st_after.ee_pose.z - target_pose.z) ** 2
        )
        assert dist < 0.015

        # Gripper open / close drives motor 0x07 cleanly
        r_g0 = adapter.set_gripper(0.0)
        assert r_g0.ok is True
        time.sleep(0.05)
        assert adapter.read_gripper_feedback().open_ratio <= 0.05

        r_g1 = adapter.set_gripper(1.0)
        assert r_g1.ok is True
        time.sleep(0.05)
        assert adapter.read_gripper_feedback().open_ratio >= 0.95

        # Mid-motion cancellation holds current pose without dropping
        cancel_ev = threading.Event()
        cancel_ev.set()
        res_cancel = adapter.move_joints([0.5, -0.8, -0.9, 0.0, 0.0, 0.0], cancel_event=cancel_ev)
        assert res_cancel.ok is False
        assert res_cancel.details.get("cancelled") is True

        # Peripheral sensor health reflects B601-DM actual kit (obstacle_sensor = not_installed)
        health = adapter.read_sensor_health()
        assert health["arm_controller"].status == "online"
        assert health["obstacle_sensor"].status == "not_installed"
        assert health["obstacle_sensor"].safety_critical is False
    finally:
        # 3. Drop-proof disconnect MUST smoothly park to [0,0,0,0,0,0] BEFORE disabling torque!
        adapter.disconnect(park_first=True)

    assert fake_sdk.disconnected_at_q is not None
    assert np.allclose(fake_sdk.disconnected_at_q, [0.0] * 6, atol=0.05)

    # 4. E-Stop latches immediately and calls sdk.estop()
    fake_sdk2 = _FakeRebotArmSDK(initial_joints=[0.0, -0.45, -0.55, 0.2, 0.0, 0.0])
    adapter2 = ReBotB601Adapter(
        cfg,
        root_dir=REPO_ROOT,
        sdk_arm_factory=lambda _hw: fake_sdk2,
        stream_hz=80.0,
    )
    adapter2.connect()
    try:
        adapter2.emergency_stop("test_estop")
        assert adapter2.is_estop_latched is True
        assert fake_sdk2.estopped is True
        r_blocked = adapter2.home()
        assert r_blocked.ok is False
    finally:
        adapter2.disconnect(park_first=False)


def test_b601_dm_fail_closed_on_missing_or_faulted_motor_feedback(tmp_path: Path) -> None:
    """Verify connect() refuses to enable motors if ANY motor has None feedback or fault status."""
    from types import SimpleNamespace

    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "b601_fail_closed")
    cfg.hardware.layer1_safety_record.verified = True

    class _FakeMotor:
        def __init__(self, state: Any | None) -> None:
            self._state = state

        def request_feedback(self) -> None:
            pass

        def get_state(self) -> Any | None:
            return self._state

    class _FakeCtrl:
        def poll_feedback_once(self) -> None:
            pass

    def _make_sdk_with_states(states: dict[str, Any | None]) -> _FakeRebotArmSDK:
        sdk = _FakeRebotArmSDK(initial_joints=[0.0] * 6)
        sdk._all_joints = [  # type: ignore[attr-defined]
            SimpleNamespace(name=f"joint{i}", motor_id=i, feedback_id=0x10 + i, model="4340P")
            for i in range(1, 7)
        ] + [SimpleNamespace(name="gripper", motor_id=7, feedback_id=0x17, model="4310")]
        sdk._motor_map = {name: _FakeMotor(states.get(name)) for name in [j.name for j in sdk._all_joints]}  # type: ignore[attr-defined]
        sdk._ctrl_map = {"damiao": _FakeCtrl()}  # type: ignore[attr-defined]
        return sdk

    # Case 1: Wrong serial port (e.g. USB camera on /dev/ttyACM0) -> all motors return None!
    silent_sdk = _make_sdk_with_states({})
    adapter_silent = ReBotB601Adapter(cfg, root_dir=REPO_ROOT, sdk_arm_factory=lambda _hw: silent_sdk)
    with pytest.raises(RuntimeError, match="no CAN response"):
        adapter_silent.connect()
    assert silent_sdk.arm.enabled is False
    assert silent_sdk.gripper.enabled is False
    assert silent_sdk.connected is False

    # Case 2: Under-voltage fault (0x09) on joint2 -> MUST refuse to enable motors!
    ok_state = SimpleNamespace(status_code=0, fault_code=0, pos=0.0, vel=0.0, torq=0.0, t_mos=25.0, t_rotor=24.0)
    fault_state = SimpleNamespace(status_code=0x09, fault_code=0x09, pos=0.0, vel=0.0, torq=0.0, t_mos=25.0, t_rotor=24.0)
    states_fault = {f"joint{i}": ok_state for i in range(1, 7)}
    states_fault["joint2"] = fault_state
    states_fault["gripper"] = ok_state
    fault_sdk = _make_sdk_with_states(states_fault)
    adapter_fault = ReBotB601Adapter(cfg, root_dir=REPO_ROOT, sdk_arm_factory=lambda _hw: fault_sdk)
    with pytest.raises(RuntimeError, match="FAULT_UNDER_VOLTAGE"):
        adapter_fault.connect()
    assert fault_sdk.arm.enabled is False
    assert fault_sdk.connected is False


def test_agent_runtime_init_with_hardware_b601_dm_config(tmp_path: Path) -> None:
    """Regression test: AgentRuntime(configs/hardware_b601_dm.yaml) initializes HardwareProfileManager cleanly."""
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "b601_init.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")

    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT)
    assert isinstance(rt.robot, ReBotB601Adapter)
    assert rt.robot.is_peripheral_installed("gripper") is True
    assert rt.robot.is_peripheral_installed("obstacle_sensor") is False

    # Hardware mode MUST expose ONLY hardware-compatible tools and ZERO simulation/fake tools!
    hw_tools = {s.name for s in rt.tool_registry.list_specs(enabled_only=True, mcp_only=True)}
    assert hw_tools >= {
        "wait_for",
        "landmark_manage",
        "grasp_object",
        "place_object",
        "arm_control",
        "gripper_control",
        "play_emotion",
        "interaction_control",
        "vision_inspect",
        "vision_detect",
        "vision_segment",
        "track_visual_target",
        "tracking_control",
        "replay_learned_skill",
        "teach_skill",
        "drag_mode",
        "robot_state",
        "camera_capture",
        "task_control",
        "plan_execute",
        "skill_manage",
        "memory_manage",
    }
    assert rt.tool_registry.get("grasp_object").spec.canonical_id == "manipulation.grasp_object"
    assert rt.tool_registry.get("place_object").spec.canonical_id == "manipulation.place_object"
    assert {"locate_object", "pick_object", "desk_greeting", "track_target"}.isdisjoint(hw_tools)
    # All builtin skills are hardware-unified (no simulation-only tidy-desk skill)
    hw_catalog = {s.name: s for s in rt.skill_manager.get_catalog()}
    assert "未注册所需工具" not in hw_catalog["b601-emotion"].unavailable_reason
    assert "未注册所需工具" not in hw_catalog["voice-control-demo"].unavailable_reason
    assert "未注册所需工具" not in hw_catalog["desk-inspection"].unavailable_reason
    assert "未注册所需工具" not in hw_catalog["visual-tracking"].unavailable_reason
    assert "未注册所需工具" not in hw_catalog["pick-and-place"].unavailable_reason
    assert "tidy-desk" not in hw_catalog

    # Hot-toggling a peripheral via HardwareProfileManager syncs cleanly to ReBotB601Adapter
    rt.hardware_profile.set_peripheral_installed("gripper", False)
    assert rt.robot.is_peripheral_installed("gripper") is False
    rt.hardware_profile.set_peripheral_installed("gripper", True)
    assert rt.robot.is_peripheral_installed("gripper") is True


def test_b601_dm_gripper_stall_protection_and_negative_stroke(tmp_path: Path) -> None:
    """Verify hard-stop stall relaxes target thermally & supports inverted/negative open stroke."""
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "stall_data")
    cfg.hardware.layer1_safety_record.verified = True
    cfg.hardware.transport["control_rate_hz"] = 100.0
    cfg.hardware.transport["gripper_closed_rad"] = 0.0
    cfg.hardware.transport["gripper_open_rad"] = 1.0

    class _StallingGripperSDK(_FakeRebotArmSDK):
        def apply_gripper_cmd(self, target_rad: float) -> None:
            with self._lock:
                if not self.gripper.enabled or self.estopped:
                    return
                # Simulate hard mechanical stop at +0.184 rad
                if target_rad > 0.184:
                    self.q[6] = 0.184
                    self.qd[6] = 0.0
                    self.tau[6] = 1.65
                else:
                    self.q[6] = target_rad
                    self.qd[6] = 0.0
                    self.tau[6] = 0.05

    sdk_stall = _StallingGripperSDK(initial_joints=[0.0] * 6, initial_gripper=0.184)
    adapter = ReBotB601Adapter(cfg, root_dir=REPO_ROOT, sdk_arm_factory=lambda _hw: sdk_stall, stream_hz=80.0)
    adapter.connect()
    try:
        res = adapter.set_gripper(1.0)
        assert res.ok is False
        assert "stalled" in res.message.lower()
        assert "--monitor" in res.message
        # Target MUST be relaxed back onto 0.184 rad to protect motor thermals!
        assert adapter._gripper_target_rad == pytest.approx(0.184, abs=0.01)
    finally:
        adapter.disconnect(park_first=False)

    # Inverted/negative open stroke (e.g. closed=0.0, open=-3.0 rad) works cleanly
    cfg2 = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg2.system.data_dir = str(tmp_path / "neg_stroke_data")
    cfg2.hardware.layer1_safety_record.verified = True
    cfg2.hardware.transport["control_rate_hz"] = 100.0
    cfg2.hardware.transport["gripper_closed_rad"] = 0.0
    cfg2.hardware.transport["gripper_open_rad"] = -3.0
    sdk_neg = _FakeRebotArmSDK(initial_joints=[0.0] * 6, initial_gripper=0.0)
    adapter2 = ReBotB601Adapter(cfg2, root_dir=REPO_ROOT, sdk_arm_factory=lambda _hw: sdk_neg, stream_hz=80.0)
    adapter2.connect()
    try:
        r_open = adapter2.set_gripper(1.0)
        assert r_open.ok is True
        time.sleep(0.05)
        assert adapter2.read_gripper_feedback().open_ratio >= 0.95
        assert sdk_neg.q[6] == pytest.approx(-3.0, abs=0.05)
    finally:
        adapter2.disconnect(park_first=False)


@pytest.mark.asyncio
async def test_stage1_p0_voice_tools_and_skills_end_to_end(tmp_path: Path) -> None:
    """Verify all 6 Stage-1 P0 voice tools & demo workflow end-to-end through AgentRuntime."""
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "stage1_voice.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")

    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.003)
    await rt.start()
    try:
        # Disable camera & calibration to prove Stage 1 voice control works completely camera-free!
        rt.hardware_profile.set_peripheral_installed("camera", False)
        rt.world.set_calibration(valid=False, version="uncalibrated_stage1")

        # 1. Verify all consolidated Stage-1 P0 tools are exposed in MCP ToolRegistry
        visible = {
            s.name
            for s in rt.tool_registry.list_specs(
                enabled_only=True, mcp_only=True, visibility_policy="hide_not_installed"
            )
        }
        assert {
            "arm_control",
            "gripper_control",
            "play_emotion",
            "interaction_control",
            "robot_state",
            "task_control",
            "plan_execute",
            "skill_manage",
            "memory_manage",
        }.issubset(visible)

        # 2. Voice command: relative jog ("往前移5厘米")
        pose_before = rt.robot.read_arm_state().ee_pose
        r_rel = await rt.handle_user_input("往前移5厘米", session_id="s1", wait_for_completion=True)
        assert r_rel["task"]["state"] == "SUCCEEDED"
        pose_after = rt.robot.read_arm_state().ee_pose
        assert pose_after.x == pytest.approx(pose_before.x + 0.05, abs=0.015)

        # 3. Voice command: standalone gripper ("合上夹爪" -> "张开夹爪")
        r_close = await rt.handle_user_input("合上夹爪", session_id="s1", wait_for_completion=True)
        assert r_close["task"]["state"] == "SUCCEEDED"
        assert rt.robot.read_gripper_feedback().open_ratio <= 0.1

        r_open = await rt.handle_user_input("张开夹爪", session_id="s1", wait_for_completion=True)
        assert r_open["task"]["state"] == "SUCCEEDED"
        assert rt.robot.read_gripper_feedback().open_ratio >= 0.9

        # 4. Voice command: single-joint turn ("底座向左转20度")
        j1_before = rt.robot.read_arm_state().joint_positions_rad[0]
        r_j1 = await rt.handle_user_input("底座向左转20度", session_id="s1", wait_for_completion=True)
        assert r_j1["task"]["state"] == "SUCCEEDED"
        j1_after = rt.robot.read_arm_state().joint_positions_rad[0]
        assert j1_after == pytest.approx(j1_before + math.radians(20.0), abs=0.05)

        # 5. Voice command: ReSpeaker DoA turn_to_speaker ("面向我这边")
        rt.world.record_utterance_doa(
            UtteranceDoaRecord(
                utterance_id="utt-doa-1",
                raw_doa_deg=35,
                adjusted_doa_deg=35,
                vad_active=True,
            )
        )
        r_doa = await rt.handle_user_input("面向我这边", session_id="s1", wait_for_completion=True)
        assert r_doa["task"]["state"] == "SUCCEEDED"
        assert rt.robot.read_arm_state().joint_positions_rad[0] == pytest.approx(
            math.radians(35.0), abs=0.05
        )

        # 6. Voice command: wave hello ("挥挥手打个招呼")
        r_wave = await rt.handle_user_input("挥挥手打个招呼", session_id="s1", wait_for_completion=True)
        assert r_wave["task"]["state"] == "SUCCEEDED"

        # 7. Voice command: look down at desk ("起来看桌面，夹爪朝下") & look forward ("起来看水平方向")
        r_desk = await rt.handle_user_input("起来看桌面，夹爪朝下", session_id="s1", wait_for_completion=True)
        assert r_desk["task"]["state"] == "SUCCEEDED"
        st_desk = rt.robot.read_arm_state()
        assert np.allclose(st_desk.joint_positions_rad, [0.0, -1.55, -1.45, 1.47, 0.0, 0.0], atol=0.05)
        assert st_desk.ee_pose.pitch == pytest.approx(math.pi / 2.0, abs=0.05)

        r_fwd = await rt.handle_user_input("起来看水平方向", session_id="s1", wait_for_completion=True)
        assert r_fwd["task"]["state"] == "SUCCEEDED"
        st_fwd = rt.robot.read_arm_state()
        assert np.allclose(st_fwd.joint_positions_rad, [0.0, -0.70, -1.00, 0.30, 0.0, 0.0], atol=0.05)
        assert st_fwd.ee_pose.pitch == pytest.approx(0.0, abs=0.05)
        assert st_fwd.ee_pose.z > 0.40

        # 8. Voice command: safe fold / park ("收起来休息吧")
        r_park = await rt.handle_user_input("收起来休息吧", session_id="s1", wait_for_completion=True)
        assert r_park["task"]["state"] == "SUCCEEDED"
        assert np.allclose(rt.robot.read_arm_state().joint_positions_rad, [0.0] * 6, atol=0.05)

        # 8. Built-in Stage 1 DAG workflow `voice-control-demo` runs cleanly with NO camera!
        wf_res = await rt.robot_runtime.call_tool(
            "skill_manage",
            {"action": "run_workflow", "skill_name": "voice-control-demo", "wait": True},
        )
        assert wf_res.ok is True
        assert wf_res.status == "success"

        # 9. Disabling gripper dynamically hides & blocks `gripper_control` with HARDWARE_UNAVAILABLE
        rt.hardware_profile.set_peripheral_installed("gripper", False)
        blocked_g = await rt.robot_runtime.call_tool("gripper_control", {"action": "open"})
        assert blocked_g.ok is False
        assert blocked_g.error_code == "HARDWARE_UNAVAILABLE"
    finally:
        await rt.stop()


def test_b601_dm_degraded_startup_and_web_api_motor_zeroing(tmp_path: Path) -> None:
    """Verify serve/Web API starts cleanly on Layer-1 unverified or serial failure, plus motor zero APIs."""
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from rebot_agent.api.app import create_app

    # Part A: Degraded startup with unverified configs/hardware_b601_dm.yaml MUST NOT crash FastAPI!
    cfg_hw = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg_hw.system.data_dir = str(tmp_path / "hw_data")
    cfg_hw.system.sqlite_path = str(tmp_path / "hw_data" / "hw.db")
    cfg_hw.skills.installed_dir = str(tmp_path / "hw_data" / "installed")
    assert not cfg_hw.hardware.layer1_safety_record.verified
    rt_hw = AgentRuntime(config=cfg_hw, root_dir=REPO_ROOT)
    # Prevent probing real host serial devices during isolated unit test
    rt_hw.robot.probe_read_only = lambda **_kw: rt_hw.robot.read_motor_diagnostics()  # type: ignore[method-assign]
    app_hw = create_app(runtime=rt_hw, root_dir=REPO_ROOT, start_mcp_http=False)
    with TestClient(app_hw) as client_hw:
        ov = client_hw.get("/api/v1/system/overview").json()
        assert ov["system"]["arm_online"] is False
        assert "Layer-1" in (ov["system"]["arm_connect_error"] or "")
        # SafetySupervisor MUST remain fail-closed (FAULT_STOP) while offline/unverified
        assert ov["safety"]["state"] == "FAULT_STOP"

        motors_resp = client_hw.get("/api/v1/hardware/arm/motors")
        assert motors_resp.status_code == 200
        diag = motors_resp.json()
        assert diag["connected"] is False
        assert len(diag["motors"]) == 7  # joint1..6 + gripper
        assert "Layer-1" in (diag["connect_error"] or "")

    # Part B: ReBotB601Adapter zero_joints + torque toggle + persisted gripper calibration on fake motor bus
    cfg_b = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg_b.system.data_dir = str(tmp_path / "b601_zero")
    cfg_b.hardware.layer1_safety_record.verified = True
    cfg_b.hardware.transport["control_rate_hz"] = 100.0

    class _ZeroableMotor:
        def __init__(self, idx: int, pos_ref: list[float], status_ref: list[int]) -> None:
            self._idx = idx
            self._pos_ref = pos_ref
            self._status_ref = status_ref
            self.zero_called = False

        def request_feedback(self) -> None:
            pass

        def get_state(self) -> Any:
            return SimpleNamespace(
                status_code=self._status_ref[0],
                fault_code=0,
                pos=self._pos_ref[self._idx],
                vel=0.0,
                torq=0.0,
                t_mos=29.0,
                t_rotor=27.0,
            )

        def set_zero_position(self) -> None:
            self.zero_called = True
            self._pos_ref[self._idx] = 0.0

    class _ZeroableCtrl:
        def poll_feedback_once(self) -> None:
            pass

    sdk_z = _FakeRebotArmSDK(initial_joints=[0.4, -0.5, -0.6, 0.2, 0.1, -0.1], initial_gripper=-2.4)
    pos_buf = [0.4, -0.5, -0.6, 0.2, 0.1, -0.1, -2.4]
    status_buf = [1]

    orig_disable_all = sdk_z.disable_all
    orig_enable_all = sdk_z.enable_all

    def _disable_all() -> None:
        status_buf[0] = 0
        orig_disable_all()

    def _enable_all() -> None:
        status_buf[0] = 1
        orig_enable_all()

    sdk_z.disable_all = _disable_all  # type: ignore[method-assign]
    sdk_z.enable_all = _enable_all  # type: ignore[method-assign]
    sdk_z._all_joints = [  # type: ignore[attr-defined]
        SimpleNamespace(name=f"joint{i}", motor_id=i, feedback_id=0x10 + i, model="4340P" if i <= 3 else "4310")
        for i in range(1, 7)
    ] + [SimpleNamespace(name="gripper", motor_id=7, feedback_id=0x17, model="4310")]
    sdk_z._motor_map = {  # type: ignore[attr-defined]
        j.name: _ZeroableMotor(idx, pos_buf, status_buf) for idx, j in enumerate(sdk_z._all_joints)  # type: ignore[attr-defined]
    }
    sdk_z._ctrl_map = {"damiao": _ZeroableCtrl()}  # type: ignore[attr-defined]

    adapter_z = ReBotB601Adapter(cfg_b, root_dir=REPO_ROOT, sdk_arm_factory=lambda _hw: sdk_z, stream_hz=60.0)
    adapter_z.connect()
    try:
        # Disable torque -> free-drive zero mode
        t_off = adapter_z.set_torque_enabled(False)
        assert t_off["ok"] is True
        assert t_off["torque_enabled"] is False
        assert t_off["zero_mode"] is True

        # Zero joint1 & joint2 only
        z_res = adapter_z.zero_joints(["joint1", "joint2"])
        assert z_res["ok"] is True
        assert z_res["zeroed_joints"] == ["joint1", "joint2"]
        assert sdk_z._motor_map["joint1"].zero_called is True  # type: ignore[attr-defined]
        assert sdk_z._motor_map["joint2"].zero_called is True  # type: ignore[attr-defined]
        assert sdk_z._motor_map["joint3"].zero_called is False  # type: ignore[attr-defined]

        # Calibrate gripper endpoints & verify persistence file inside tmp_path
        c_open = adapter_z.calibrate_gripper_endpoint("open", rad=-2.4)
        c_closed = adapter_z.calibrate_gripper_endpoint("closed", rad=0.05)
        assert c_open["ok"] is True
        assert c_closed["ok"] is True
        assert (tmp_path / "b601_zero" / "b601_gripper_calibration.json").exists()

        # Re-enable torque cleanly
        t_on = adapter_z.set_torque_enabled(True)
        assert t_on["ok"] is True
        assert t_on["torque_enabled"] is True
    finally:
        adapter_z.disconnect(park_first=False)

    # Part C: Web API confirmation gates & zeroing endpoints in simulation mode
    cfg_sim = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg_sim.system.data_dir = str(tmp_path / "sim_data")
    cfg_sim.system.sqlite_path = str(tmp_path / "sim_data" / "sim.db")
    cfg_sim.skills.installed_dir = str(tmp_path / "sim_data" / "installed")
    rt_sim = AgentRuntime(config=cfg_sim, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    app_sim = create_app(runtime=rt_sim, root_dir=REPO_ROOT, start_mcp_http=False)
    with TestClient(app_sim) as client_sim:
        # Must reject disabling torque without confirm_arm_supported=True
        r_bad_t = client_sim.post("/api/v1/hardware/arm/torque", json={"enabled": False, "confirm_arm_supported": False})
        assert r_bad_t.status_code == 400
        # Must reject zeroing without confirm_zero=True
        r_bad_z = client_sim.post("/api/v1/hardware/arm/zero", json={"confirm_zero": False})
        assert r_bad_z.status_code == 400

        # Confirmed torque off -> zero -> gripper calib -> torque on
        assert client_sim.post("/api/v1/hardware/arm/torque", json={"enabled": False, "confirm_arm_supported": True}).status_code == 200
        z_ok = client_sim.post("/api/v1/hardware/arm/zero", json={"joints": ["joint1", "joint2"], "confirm_zero": True})
        assert z_ok.status_code == 200
        assert z_ok.json()["ok"] is True
        g_ok = client_sim.post("/api/v1/hardware/arm/gripper-calibration", json={"endpoint": "open", "rad": -2.5})
        assert g_ok.status_code == 200
        assert g_ok.json()["gripper_open_rad"] == pytest.approx(-2.5, abs=1e-4)
        assert client_sim.post("/api/v1/hardware/arm/torque", json={"enabled": True, "confirm_arm_supported": True}).status_code == 200
        rec = client_sim.post("/api/v1/hardware/arm/reconnect", json={})
        assert rec.status_code == 200
        assert rec.json()["ok"] is True


@pytest.mark.asyncio
async def test_b601_dm_look_desk_and_look_forward_presets_fk_override_and_safety_guard(
    tmp_path: Path,
) -> None:
    """Verify B601-DM look_desk & look_forward presets on real Pinocchio DM URDF, config override & MotionGuard."""
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "b601_presets")
    cfg.hardware.layer1_safety_record.verified = True
    cfg.hardware.transport["control_rate_hz"] = 100.0

    # 1. Verify configured defaults in hardware_b601_dm.yaml match Pinocchio-verified angles
    assert cfg.hardware.transport["look_desk_joints_rad"] == [0.0, -1.55, -1.45, 1.47, 0.0, 0.0]
    assert cfg.hardware.transport["look_forward_joints_rad"] == [0.0, -0.70, -1.00, 0.30, 0.0, 0.0]

    fake_sdk = _FakeRebotArmSDK(initial_joints=[0.0] * 6, initial_gripper=0.0)
    adapter = ReBotB601Adapter(
        cfg,
        root_dir=REPO_ROOT,
        sdk_arm_factory=lambda _hw: fake_sdk,
        stream_hz=80.0,
    )
    adapter.connect()
    try:
        assert adapter.get_preset_joints("look_desk") == [0.0, -1.55, -1.45, 1.47, 0.0, 0.0]
        assert adapter.get_preset_joints("look_forward") == [0.0, -0.70, -1.00, 0.30, 0.0, 0.0]

        # look_desk -> gripper pointing straight down (pitch ≈ +90 deg) safely above desk
        res_desk = adapter.look_desk(speed_scale=0.8)
        assert res_desk.ok is True
        time.sleep(0.05)
        st_desk = adapter.read_arm_state()
        assert np.allclose(st_desk.joint_positions_rad, [0.0, -1.55, -1.45, 1.47, 0.0, 0.0], atol=0.02)
        assert st_desk.ee_pose.pitch == pytest.approx(math.pi / 2.0, abs=0.03)
        assert st_desk.ee_pose.z > 0.15
        assert 0.20 <= st_desk.ee_pose.x <= 0.35

        # look_forward -> elevated level posture (pitch ≈ 0 deg), within recommended 70% reach
        res_fwd = adapter.look_forward(speed_scale=0.8)
        assert res_fwd.ok is True
        time.sleep(0.05)
        st_fwd = adapter.read_arm_state()
        assert np.allclose(st_fwd.joint_positions_rad, [0.0, -0.70, -1.00, 0.30, 0.0, 0.0], atol=0.02)
        assert st_fwd.ee_pose.pitch == pytest.approx(0.0, abs=0.03)
        assert st_fwd.ee_pose.z > 0.40
        reach = math.sqrt(st_fwd.ee_pose.x**2 + st_fwd.ee_pose.y**2 + st_fwd.ee_pose.z**2)
        assert reach <= cfg.hardware.arm_limits.recommended_reach_m + 1e-3

        # Custom config override in hardware.transport is respected dynamically
        cfg.hardware.transport["look_forward_joints_rad"] = [0.0, -0.65, -0.95, 0.30, 0.0, 0.0]
        assert adapter.get_preset_joints("look_forward") == [0.0, -0.65, -0.95, 0.30, 0.0, 0.0]
        res_custom = adapter.look_forward(speed_scale=0.8)
        assert res_custom.ok is True
        time.sleep(0.05)
        assert np.allclose(
            adapter.read_arm_state().joint_positions_rad,
            [0.0, -0.65, -0.95, 0.30, 0.0, 0.0],
            atol=0.02,
        )
    finally:
        adapter.disconnect(park_first=True)

    # 2. End-to-end MCP tool + MotionGuard safety limit enforcement on bad preset override
    cfg_sim = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg_sim.system.data_dir = str(tmp_path / "sim_presets")
    cfg_sim.system.sqlite_path = str(tmp_path / "sim_presets" / "presets.db")
    cfg_sim.skills.installed_dir = str(tmp_path / "sim_presets" / "installed")
    rt = AgentRuntime(config=cfg_sim, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt.start()
    try:
        ok_desk = await rt.robot_runtime.call_tool(
            "arm_control", {"action": "look_desk", "speed_scale": 0.5, "wait": True}
        )
        assert ok_desk.ok is True
        assert ok_desk.data["preset"] == "look_desk"
        assert ok_desk.data["target_joints_rad"] == [0.0, -1.55, -1.45, 1.47, 0.0, 0.0]

        ok_fwd = await rt.robot_runtime.call_tool(
            "arm_control", {"action": "look_forward", "speed_scale": 0.5, "wait": True}
        )
        assert ok_fwd.ok is True
        assert ok_fwd.data["preset"] == "look_forward"
        assert ok_fwd.data["target_joints_rad"] == [0.0, -0.7, -1.0, 0.3, 0.0, 0.0]

        # Out-of-limits preset override MUST be synchronously rejected by MotionGuard before dispatch!
        dispatches_before = rt.robot.motion_dispatch_count
        cfg_sim.hardware.transport["look_desk_joints_rad"] = [0.0, -2.50, -1.45, 1.47, 0.0, 0.0]
        blocked = await rt.robot_runtime.call_tool(
            "arm_control", {"action": "look_desk", "speed_scale": 0.5, "wait": True}
        )
        assert blocked.ok is False
        assert blocked.error_code == "SAFETY_BLOCKED"
        assert rt.robot.motion_dispatch_count == dispatches_before
    finally:
        await rt.stop()


def test_b601_dm_probe_and_reconnect_release_motorbridge_handles_without_busy_leak(
    tmp_path: Path,
) -> None:
    """Regression test: probe_read_only() / disconnect() / partial connect MUST close ALL Motor &
    Controller handles (`motor.close()` + `ctrl.close_bus()` + `ctrl.close()`) so `/dev/ttyACM*`
    never leaks an exclusive flock (`Device or resource busy`) on subsequent reconnects.
    """
    from types import SimpleNamespace

    from rebot_agent.hardware.rebot_b601 import disconnect_sdk_cleanly

    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "b601_fd_leak")
    cfg.hardware.layer1_safety_record.verified = True
    cfg.hardware.transport["control_rate_hz"] = 100.0

    # Simulate Linux exclusive flock + Rust Arc<DmSerialBus> reference count on /dev/ttyACM0
    bus_state: dict[str, Any] = {
        "open_motor_handles": 0,
        "bus_open": False,
        "open_ctrl_handles": 0,
        "events": [],
        "transient_busy_remaining": 0,
    }

    class _NativeMotorHandle:
        def __init__(self, name: str) -> None:
            self._name = name
            self._closed = False
            bus_state["open_motor_handles"] += 1

        def request_feedback(self) -> None:
            pass

        def get_state(self) -> Any:
            return SimpleNamespace(status_code=0, fault_code=0, pos=0.0, vel=0.0, torq=0.0, t_mos=26.0, t_rotor=24.0)

        def close(self) -> None:
            if not self._closed:
                self._closed = True
                bus_state["open_motor_handles"] -= 1
                bus_state["events"].append(f"motor.close:{self._name}")

    class _NativeControllerHandle:
        def __init__(self) -> None:
            self._closed = False
            bus_state["bus_open"] = True
            bus_state["open_ctrl_handles"] += 1

        def poll_feedback_once(self) -> None:
            pass

        def shutdown(self) -> None:
            bus_state["events"].append("ctrl.shutdown")

        def close_bus(self) -> None:
            assert not self._closed, "close_bus() MUST be called before ctrl.close()!"
            bus_state["bus_open"] = False
            bus_state["events"].append("ctrl.close_bus")

        def close(self) -> None:
            if not self._closed:
                self._closed = True
                bus_state["open_ctrl_handles"] -= 1
                bus_state["events"].append("ctrl.close")

    class _ExclusiveBusSDK(_FakeRebotArmSDK):
        def __init__(self) -> None:
            super().__init__(initial_joints=[0.0] * 6, initial_gripper=0.0)
            self._connected = False
            self._all_joints = [
                SimpleNamespace(name=f"joint{i}", motor_id=i, feedback_id=0x10 + i, model="4340P")
                for i in range(1, 7)
            ] + [SimpleNamespace(name="gripper", motor_id=7, feedback_id=0x17, model="4310")]
            self._motor_map: dict[str, _NativeMotorHandle] = {}
            self._ctrl_map: dict[str, _NativeControllerHandle] = {}

        def connect(self) -> None:
            if bus_state["transient_busy_remaining"] > 0:
                bus_state["transient_busy_remaining"] -= 1
                raise RuntimeError("new_dm_serial failed: open serial port /dev/ttyACM0 failed: Device or resource busy")
            if bus_state["bus_open"] or bus_state["open_motor_handles"] > 0 or bus_state["open_ctrl_handles"] > 0:
                raise RuntimeError(
                    "new_dm_serial failed: open serial port /dev/ttyACM0 failed: Device or resource busy"
                )
            self._ctrl_map["damiao"] = _NativeControllerHandle()
            self._motor_map = {j.name: _NativeMotorHandle(j.name) for j in self._all_joints}
            self._connected = True
            self.connected = True

        def disconnect(self) -> None:
            # Intentionally mimic buggy upstream RebotArm.disconnect() (leaks motors & close_bus)
            # to prove ReBotB601Adapter NEVER relies on it when native handles exist!
            raise AssertionError("Buggy upstream RebotArm.disconnect() should be bypassed by disconnect_sdk_cleanly()")

    adapter = ReBotB601Adapter(
        cfg,
        root_dir=REPO_ROOT,
        sdk_arm_factory=lambda _hw: _ExclusiveBusSDK(),
        stream_hz=80.0,
    )

    # 1. Read-only probe while offline opens /dev/ttyACM0, reads 7 motors, and MUST release ALL handles
    diag = adapter.probe_read_only()
    assert len(diag["motors"]) == 7
    assert bus_state["bus_open"] is False
    assert bus_state["open_motor_handles"] == 0
    assert bus_state["open_ctrl_handles"] == 0
    # Verify motor.close() ran BEFORE ctrl.close_bus() BEFORE ctrl.close()
    close_bus_idx = bus_state["events"].index("ctrl.close_bus")
    ctrl_close_idx = bus_state["events"].index("ctrl.close")
    motor_close_indices = [i for i, e in enumerate(bus_state["events"]) if e.startswith("motor.close:")]
    assert len(motor_close_indices) == 7
    assert max(motor_close_indices) < close_bus_idx < ctrl_close_idx

    # 2. Immediate full connect() (even with 1 transient ModemManager EBUSY) MUST succeed!
    bus_state["transient_busy_remaining"] = 1
    adapter.connect()
    assert adapter.is_online() is True
    assert bus_state["bus_open"] is True
    assert bus_state["open_motor_handles"] == 7

    # 3. Disconnect MUST release ALL handles cleanly so a second reconnect() also succeeds!
    adapter.disconnect(park_first=False)
    assert adapter.is_online() is False
    assert bus_state["bus_open"] is False
    assert bus_state["open_motor_handles"] == 0
    assert bus_state["open_ctrl_handles"] == 0

    adapter.connect()
    assert adapter.is_online() is True
    adapter.disconnect(park_first=False)
    assert bus_state["bus_open"] is False
    assert bus_state["open_motor_handles"] == 0

    # 4. Partial connect failure (_connected=False while handles already open) MUST still clean up!
    partial_sdk = _ExclusiveBusSDK()
    partial_sdk._ctrl_map["damiao"] = _NativeControllerHandle()
    partial_sdk._motor_map["joint1"] = _NativeMotorHandle("joint1")
    partial_sdk._connected = False
    disconnect_sdk_cleanly(partial_sdk, disable_motors=False)
    assert bus_state["bus_open"] is False
    assert bus_state["open_motor_handles"] == 0
    assert bus_state["open_ctrl_handles"] == 0


def test_b601_reconnect_torque_safety_reset_and_arm_gripper_consistency(tmp_path: Path) -> None:
    """Regression: reconnect/torque-enable must reset RECOVERY_REQUIRED & clear zero-cal motion block,
    read_arm_state().gripper_open_ratio must match read_gripper_feedback().open_ratio, and DM4310
    0.022 rad/s idle quantization noise must not trigger false is_moving=True."""
    # 1. Gripper open_ratio consistency & DM4310 idle velocity noise tolerance
    cfg_hw = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg_hw.system.data_dir = str(tmp_path / "hw_consistency")
    cfg_hw.hardware.layer1_safety_record.verified = True
    cfg_hw.hardware.transport["control_rate_hz"] = 100.0
    cfg_hw.hardware.transport["gripper_closed_rad"] = 0.0
    cfg_hw.hardware.transport["gripper_open_rad"] = -2.0
    assert cfg_hw.hardware.settling.velocity_threshold_rad_s >= 0.03

    sdk = _FakeRebotArmSDK(initial_joints=[0.0] * 6, initial_gripper=0.25)
    adapter = ReBotB601Adapter(cfg_hw, root_dir=REPO_ROOT, sdk_arm_factory=lambda _hw: sdk, stream_hz=60.0)
    adapter.connect()
    try:
        # Inject DM4310 1-LSB idle velocity noise (0.022 rad/s) while stationary
        with adapter._lock:
            adapter._qd_meas = np.array([-0.0024, -0.0024, -0.0024, -0.0073, 0.0073, -0.022], dtype=np.float64)
            adapter._gripper_pos_rad = 0.25
        arm_st = adapter.read_arm_state()
        grip_fb = adapter.read_gripper_feedback()
        assert arm_st.gripper_open_ratio == grip_fb.open_ratio == 0.0
        assert arm_st.is_moving is False
        assert arm_st.controller_stopped is True

        # Half-open (-1.0 rad) -> both arm & gripper report 0.5
        with adapter._lock:
            adapter._gripper_pos_rad = -1.0
        assert adapter.read_arm_state().gripper_open_ratio == adapter.read_gripper_feedback().open_ratio == 0.5

        # Fully open (-2.0 rad) -> both arm & gripper report 1.0
        with adapter._lock:
            adapter._gripper_pos_rad = -2.0
        assert adapter.read_arm_state().gripper_open_ratio == adapter.read_gripper_feedback().open_ratio == 1.0
    finally:
        adapter.disconnect(park_first=False)

    # 2. Web API: zero_calibration + FAULT_STOP/RECOVERY_REQUIRED -> torque re-enable & reconnect MUST reset safety!
    from fastapi.testclient import TestClient

    from rebot_agent.api.app import create_app

    cfg_sim = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg_sim.system.data_dir = str(tmp_path / "sim_recovery")
    cfg_sim.system.sqlite_path = str(tmp_path / "sim_recovery" / "sim.db")
    cfg_sim.skills.installed_dir = str(tmp_path / "sim_recovery" / "installed")
    rt = AgentRuntime(config=cfg_sim, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    app = create_app(runtime=rt, root_dir=REPO_ROOT, start_mcp_http=False)
    with TestClient(app) as client:
        # Simulate startup fault + zero calibration block -> then torque re-enable MUST recover to SAFE_IDLE
        rt.safety.trigger_fault_stop("startup", "Robot adapter offline during self-check")
        assert client.post("/api/v1/hardware/arm/zero", json={"joints": ["joint1"], "confirm_zero": True}).status_code == 200
        assert rt.safety.status_snapshot()["motion_blocked"] is True

        res_t = client.post("/api/v1/hardware/arm/torque", json={"enabled": True, "confirm_arm_supported": True})
        assert res_t.status_code == 200
        body_t = res_t.json()
        assert body_t["ok"] is True
        assert body_t["safety_reset_ok"] is True
        assert body_t["safety_state"] == "SAFE_IDLE"
        snap_after_t = rt.safety.status_snapshot()
        assert snap_after_t["state"] == "SAFE_IDLE"
        assert snap_after_t["motion_blocked"] is False
        assert snap_after_t["motion_block_reason"] == ""

        # Simulate startup fault + zero calibration block -> then reconnect MUST recover to SAFE_IDLE
        rt.safety.trigger_fault_stop("startup", "Robot adapter offline during self-check")
        assert client.post("/api/v1/hardware/arm/zero", json={"joints": ["joint1"], "confirm_zero": True}).status_code == 200
        res_rec = client.post("/api/v1/hardware/arm/reconnect", json={})
        assert res_rec.status_code == 200
        body_rec = res_rec.json()
        assert body_rec["ok"] is True
        assert body_rec["safety_reset_ok"] is True
        assert body_rec["safety_state"] == "SAFE_IDLE"
        snap_after_rec = rt.safety.status_snapshot()
        assert snap_after_rec["state"] == "SAFE_IDLE"
        assert snap_after_rec["motion_blocked"] is False
        assert snap_after_rec["motion_block_reason"] == ""


def test_b601_dm_per_joint_collision_thresholds_debounce_and_estop_telemetry_recovery(tmp_path: Path) -> None:
    """Verify configurable per-joint collision torque thresholds (J1-J3=18Nm, J4-J6=6.5Nm),
    multi-tick debounce, and post-E-Stop read-only telemetry refresh -> RECOVERY_REQUIRED -> reset_safety."""
    from rebot_agent.core.event_bus import EventBus
    from rebot_agent.safety.states import SafetyState
    from rebot_agent.safety.supervisor import SafetySupervisor
    from rebot_agent.world.state_store import WorldStateStore

    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "b601_torque")
    cfg.hardware.layer1_safety_record.verified = True
    cfg.hardware.transport["control_rate_hz"] = 100.0
    cfg.safety.monitor_hz = 60.0

    # 1. Verify B601-DM config file specifies per-joint thresholds & debounce
    assert cfg.safety.collision_torque_thresholds_nm == [25.0, 25.0, 25.0, 6.8, 6.8, 6.8]
    assert cfg.safety.collision_torque_debounce_ticks == 5

    class _RealisticEstopSDK(_FakeRebotArmSDK):
        def estop(self) -> None:
            super().estop()
            with self._lock:
                # Physical motors drop to zero torque & settle to zero velocity once disabled
                self.tau[:] = 0.0
                self.qd[:] = 0.0

        def enable_all(self) -> None:
            with self._lock:
                self.estopped = False
            super().enable_all()

    sdk = _RealisticEstopSDK(initial_joints=[0.0, -0.1, -0.2, 0.05, 0.0, 0.0], initial_gripper=0.0)
    adapter = ReBotB601Adapter(cfg, root_dir=REPO_ROOT, sdk_arm_factory=lambda _hw: sdk, stream_hz=60.0)
    adapter.connect()
    bus = EventBus()
    world = WorldStateStore(cfg)
    sup = SafetySupervisor(cfg, adapter, world, bus)
    sup.start()
    try:
        assert sup.state == SafetyState.SAFE_IDLE
        snap0 = sup.status_snapshot()
        assert snap0["collision_torque_thresholds_nm"] == [25.0, 25.0, 25.0, 6.8, 6.8, 6.8]
        assert snap0["collision_torque_debounce_ticks"] == 5

        # 2. Full-reach unloaded J2 lifting torque (21.5 Nm) & elbow torque (-11.5 Nm on J3) MUST NOT trip 25.0 Nm!
        with sdk._lock:
            sdk.tau[1] = 21.5
            sdk.tau[2] = -11.5
        time.sleep(0.15)
        assert sup.state == SafetyState.SAFE_IDLE
        with sdk._lock:
            sdk.tau[1] = 0.0

        # 2b. Single transient 1-tick spike on J4 MUST NOT trip when debounce_ticks=3
        sup.stop()
        with sdk._lock:
            sdk.tau[3] = 7.2
        with adapter._lock:
            adapter._tau_meas[3] = 7.2
        sup._supervision_step(time.monotonic())
        assert sup.state == SafetyState.SAFE_IDLE
        sup._supervision_step(time.monotonic())
        assert sup.state == SafetyState.SAFE_IDLE
        # Clearing before 3rd tick resets the debounce counter
        with sdk._lock:
            sdk.tau[3] = 0.0
        with adapter._lock:
            adapter._tau_meas[3] = 0.0
        sup._supervision_step(time.monotonic())
        assert sup.state == SafetyState.SAFE_IDLE
        assert sup._collision_over_ticks == 0
        sup.start()

        # 3. Sustained wrist J4 torque exceeding 6.5 Nm (7.2 Nm) MUST trip FAULT_STOP after debounce
        with sdk._lock:
            sdk.tau[2] = -2.0
            sdk.tau[3] = 7.2

        # Wait for collision_detector -> FAULT_STOP -> post-E-Stop read-only poll -> RECOVERY_REQUIRED!
        deadline = time.monotonic() + 2.0
        saw_recovery = False
        while time.monotonic() < deadline:
            if sup.state == SafetyState.RECOVERY_REQUIRED:
                saw_recovery = True
                break
            time.sleep(0.03)
        assert saw_recovery is True, f"Expected RECOVERY_REQUIRED after estop torque decay, got {sup.state}"

        # Verify incident identifies exact joint J4 and its 6.5 Nm threshold
        incidents = sup.status_snapshot()["recent_incidents"]
        fault_inc = [i for i in incidents if i["new_state"] == "FAULT_STOP"]
        assert fault_inc
        assert "J4" in fault_inc[-1]["reason"]
        assert "6.50Nm" in fault_inc[-1]["reason"]

        # Verify adapter refreshed telemetry to ~0 Nm after estop and did NOT send motion commands while estopped
        assert adapter.is_estop_latched is True
        assert adapter.read_motor_diagnostics()["torque_enabled"] is False
        assert max(abs(t) for t in adapter.read_arm_state().joint_torques_nm) < 0.1
        cmds_before = len(sdk.commanded_positions)
        time.sleep(0.12)
        assert len(sdk.commanded_positions) == cmds_before

        # 4. Explicit operator safety reset MUST now succeed (no longer deadlocked on stale torque!)
        ok_reset, msg_reset = sup.reset_safety(operator="tester", reason="cleared_j4_fault")
        assert ok_reset is True, msg_reset
        assert sup.state == SafetyState.SAFE_IDLE
        assert adapter.is_estop_latched is False
        assert adapter.read_motor_diagnostics()["torque_enabled"] is True
    finally:
        sup.stop()
        adapter.disconnect(park_first=False)


def test_b601_dm_j3_first_unfold_and_j3_last_park_clearance(tmp_path: Path) -> None:
    """Verify B601-DM lifts ONLY J3 first when unfolding from park [0,0,0,0,0,0] (clearing J2 motor
    housing) and holds J3 lifted until J2 returns to 0 when parking back down."""
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "b601_unfold")
    cfg.hardware.layer1_safety_record.verified = True
    cfg.hardware.transport["control_rate_hz"] = 120.0
    assert cfg.hardware.transport["unfold_j3_clearance_rad"] == pytest.approx(-0.35, abs=1e-4)

    sdk = _FakeRebotArmSDK(initial_joints=[0.0] * 6, initial_gripper=0.0)
    adapter = ReBotB601Adapter(cfg, root_dir=REPO_ROOT, sdk_arm_factory=lambda _hw: sdk, stream_hz=80.0)
    adapter.connect()
    try:
        # 1. Unfold from park -> look_forward: J3 MUST clear -0.35 rad BEFORE J2 starts moving!
        sdk.commanded_positions.clear()
        res_fwd = adapter.look_forward(speed_scale=1.0)
        assert res_fwd.ok is True
        assert res_fwd.details.get("clearance_stage") == "j3_pre_lift"

        # Find first commanded pose where J2 moved away from 0 by > 0.02 rad
        j2_moved_idx = next(
            (i for i, q in enumerate(sdk.commanded_positions) if abs(q[1]) > 0.02),
            None,
        )
        assert j2_moved_idx is not None
        # At the instant J2 begins moving, J3 MUST already have lifted past -0.34 rad!
        assert sdk.commanded_positions[j2_moved_idx][2] <= -0.34
        # And while J3 was lifting before j2_moved_idx, J2 stayed flat near 0
        assert all(abs(q[1]) <= 0.02 for q in sdk.commanded_positions[:j2_moved_idx])

        # 2. Moving between two elevated poses (look_forward -> look_desk) needs NO clearance detour
        res_desk = adapter.look_desk(speed_scale=1.0)
        assert res_desk.ok is True
        assert res_desk.details.get("clearance_stage") is None

        # 3. Parking from look_desk -> [0,0,0,0,0,0]: J2 MUST reach ~0 while J3 is still lifted <= -0.34!
        sdk.commanded_positions.clear()
        res_park = adapter.park(speed_scale=1.0)
        assert res_park.ok is True
        assert res_park.details.get("clearance_stage") == "j3_post_lower"

        # Find first commanded pose where J3 lowered above -0.33 rad (descending toward 0)
        j3_lower_idx = next(
            (i for i, q in enumerate(sdk.commanded_positions) if q[2] > -0.33),
            None,
        )
        assert j3_lower_idx is not None
        # Before J3 starts its final descent to 0, J2 MUST already have returned near 0!
        assert abs(sdk.commanded_positions[j3_lower_idx][1]) <= 0.02
        assert np.allclose(adapter.read_arm_state().joint_positions_rad, [0.0] * 6, atol=0.03)
    finally:
        adapter.disconnect(park_first=False)


def test_b601_dm_motion_speed_config_clamp_and_persistence(tmp_path: Path) -> None:
    """Verify ReBotB601Adapter speed adjustment respects hard safety ceiling and persists in data_dir."""
    cfg1 = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg1.system.data_dir = str(tmp_path / "b601_speed")
    adapter1 = ReBotB601Adapter(cfg1, root_dir=REPO_ROOT)

    init_cfg = adapter1.get_motion_speed_config()
    assert init_cfg["default_joint_velocity_rad_s"] == pytest.approx(0.45, abs=1e-3)
    assert init_cfg["max_safe_joint_velocity_rad_s"] == pytest.approx(1.80, abs=1e-3)

    # Set to 1.25 rad/s -> persisted under isolated tmp_path
    res_set = adapter1.set_motion_speed_config(default_joint_velocity_rad_s=1.25)
    assert res_set["ok"] is True
    assert res_set["speed_config"]["default_joint_velocity_rad_s"] == pytest.approx(1.25, abs=1e-3)
    assert (tmp_path / "b601_speed" / "b601_motion_speed.json").exists()

    # Request above max_safe (1.80) -> clamped strictly to 1.80
    res_hi = adapter1.set_motion_speed_config(default_joint_velocity_rad_s=2.80)
    assert res_hi["ok"] is True
    assert res_hi["speed_config"]["default_joint_velocity_rad_s"] == pytest.approx(1.80, abs=1e-3)

    # Set back to 1.10 and verify reload in fresh adapter instance
    adapter1.set_motion_speed_config(default_joint_velocity_rad_s=1.10)
    cfg2 = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg2.system.data_dir = str(tmp_path / "b601_speed")
    adapter2 = ReBotB601Adapter(cfg2, root_dir=REPO_ROOT)
    assert adapter2.get_motion_speed_config()["default_joint_velocity_rad_s"] == pytest.approx(1.10, abs=1e-3)

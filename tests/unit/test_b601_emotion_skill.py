"""Comprehensive tests for the integrated B601 baked emotion skill (`emotion.play` -> `play_emotion`).

Covers:
1. Format-2 motion decoding & round-trip encoding for both B601-DM (`b601.json`) and B601-RS (`b601_rs.json`).
2. Coordinate/sign mapping (+1 DM, -1 RS), pan facing (±90°), gripper open_ratio mapping, and joint limits.
3. Math helpers (`band_deg`, `lead_directions`, `park_plan`, `Follower`, `PanLead`, `fit_friction`, pacing).
4. Removal of legacy `express_emotion` from `interaction.control` while preserving DoA actions.
5. End-to-end execution via `RobotRuntime` / `ToolRuntime`: single & sequence playback, DoA & explicit facing,
   unfold-before-turn & turn-before-fold safety ordering, gripper-holding & no-gripper safety gating,
   E-Stop blocking, cooperative cancellation, and `b601-emotion` SKILL.md catalog discovery.
6. Real-hardware `ReBotB601Adapter` (fake SDK) DM & RS playback with calibrated gripper streaming & thermal abort.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.hardware.mock_robot import MockRobotAdapter
from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.skills.builtin.emotion import (
    EMOTION_NAMES,
    Follower,
    PanLead,
    band_deg,
    compute_frame_pacing_dt,
    decode_frames,
    encode_frames,
    fit_friction,
    gripper_deg_to_open_ratio,
    lead_directions,
    lerobot_frame_to_motor_rad,
    load_baked_bank,
    motor_pan_to_face_deg,
    pan_velocity,
    park_plan,
    resolve_arm_build,
)
from rebot_agent.world.models import UtteranceDoaRecord

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_runtime(tmp_path: Path, *, delay: float = 0.002) -> RobotRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "emotion_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    return RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=delay)


def test_baked_motion_banks_decode_and_stay_within_build_limits() -> None:
    """Verify both DM and RS baked emotion banks decode all 8 clips cleanly and fit hardware limits."""
    dm_cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    rs_cfg = load_config("configs/hardware_b601_rs.yaml", root_dir=REPO_ROOT)
    sim_cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)

    for build, hw_cfg in (("dm", dm_cfg), ("rs", rs_cfg)):
        bank = load_baked_bank(build)
        assert bank.build == build
        assert bank.fps == pytest.approx(30.0)
        assert set(EMOTION_NAMES).issubset(set(bank.clips))
        assert {"unfold", "fold", "wake"}.issubset(set(bank.motions.keys()))

        # Round-trip encode/decode fidelity on happy clip
        happy = bank.motions["happy"]
        reencoded = encode_frames(happy.frames_deg)
        decoded = decode_frames(reencoded)
        assert np.allclose(decoded, happy.frames_deg, atol=1e-4)

        lim = hw_cfg.hardware.arm_limits
        for emo in EMOTION_NAMES:
            motion = bank.motions[emo]
            assert motion.kind == "clip"
            assert motion.passes is True
            assert len(motion.active_frames_deg) >= 250
            for face_deg in (-90.0, 0.0, 90.0):
                for fr in motion.active_frames_deg[::15]:
                    q_rad, g_ratio = lerobot_frame_to_motor_rad(fr, build, face_deg=face_deg)
                    assert len(q_rad) == 6
                    assert 0.0 <= g_ratio <= 1.0
                    for j_idx, val in enumerate(q_rad):
                        assert lim.joint_min_rad[j_idx] <= val <= lim.joint_max_rad[j_idx], (
                            f"{build}/{emo} face={face_deg} J{j_idx + 1}={val:.4f} outside "
                            f"[{lim.joint_min_rad[j_idx]}, {lim.joint_max_rad[j_idx]}]"
                        )

        # DM baked clips also fit mock simulation limits cleanly
        if build == "dm":
            sim_lim = sim_cfg.hardware.arm_limits
            for emo in EMOTION_NAMES:
                for fr in bank.motions[emo].active_frames_deg[::20]:
                    q_rad, _ = lerobot_frame_to_motor_rad(fr, "dm", face_deg=45.0)
                    for j_idx, val in enumerate(q_rad):
                        assert sim_lim.joint_min_rad[j_idx] <= val <= sim_lim.joint_max_rad[j_idx]

    # RS sign is strictly opposite to DM for neutral lift/elbow & pan facing
    dm_bank = load_baked_bank("dm")
    rs_bank = load_baked_bank("rs")
    q_dm, g_dm = lerobot_frame_to_motor_rad(dm_bank.neutral_deg, "dm", face_deg=30.0)
    q_rs, g_rs = lerobot_frame_to_motor_rad(rs_bank.neutral_deg, "rs", face_deg=30.0)
    assert q_dm[0] == pytest.approx(math.radians(30.0), abs=1e-4)
    assert q_rs[0] == pytest.approx(-math.radians(30.0), abs=1e-4)
    assert q_dm[1] < -1.0 and q_dm[2] < -1.5  # DM J2/J3 negative upright
    assert q_rs[1] > 1.0 and q_rs[2] > 1.5    # RS J2/J3 positive upright in ReBot_Arm_RS.urdf
    assert g_dm == pytest.approx(g_rs, abs=1e-3)
    assert motor_pan_to_face_deg(q_dm[0], "dm") == pytest.approx(30.0, abs=1e-3)
    assert motor_pan_to_face_deg(q_rs[0], "rs") == pytest.approx(30.0, abs=1e-3)
    assert gripper_deg_to_open_ratio(0.0) == 0.0
    assert gripper_deg_to_open_ratio(-270.0) == 1.0
    assert resolve_arm_build("rebot_b601_rs", "") == "rs"
    assert resolve_arm_build("mock_b601_desktop", "Seeed-reBot-Arm-B601-DM") == "dm"


def test_emotion_math_helpers_lead_follower_park_and_friction() -> None:
    """Verify preserved b601-emotion math utilities (lead, Follower, PanLead, park_plan, fit_friction)."""
    bank = load_baked_bank("dm")
    band = band_deg(bank.friction, bank.kp)
    assert band.shape == (6,)
    assert np.all(band > 0.0)

    plan = park_plan(bank.neutral_deg, bank.rest_deg, bank.fps, settle=0.5)
    assert plan.shape[1] == 7
    assert np.allclose(plan[-1], bank.rest_deg, atol=1e-5)

    lead = lead_directions(np.radians(plan[:, :6]), bank.fps, bank.lead_filter)
    assert lead.shape == (len(plan), 6)
    assert np.all(np.abs(lead) <= 1.0 + 1e-9)

    follower = Follower(bank.fps, facing_deg=0.0)
    # Within deadzone (<= 5 deg) does not start a turn
    for _ in range(15):
        follower.step(3.0)
    assert follower.turns == 0
    # Target at +30 deg triggers critically damped pursuit without overshoot
    xs = [follower.step(30.0) for _ in range(90)]
    assert follower.turns == 1
    assert max(xs) <= 30.5
    assert abs(xs[-1] - 30.0) <= 1.6

    vel = pan_velocity(bank.motions["happy"].frames_deg, bank.fps)
    pan_lead = PanLead(bank.fps, bank.lead_filter, warm=vel[:30])
    d_val = pan_lead.step(float(vel[30]), facing_deg=10.0, before_deg=9.0)
    assert -1.0 <= d_val <= 1.0

    # Synthetic steady up/down sweep recovers dry friction cleanly
    speed = bank.wake["speed"]
    n_half = 40
    q = np.vstack([np.linspace(-0.15, 0.15, n_half)[:, None] * np.ones((1, 6)),
                   np.linspace(0.15, -0.15, n_half)[:, None] * np.ones((1, 6))])
    qd = np.vstack([np.full((n_half, 6), speed), np.full((n_half, 6), -speed)])
    true_fric = np.array([0.6, 1.4, 1.1, 0.15, 0.1, 0.18])
    tau = np.where(qd > 0, true_fric, -true_fric) + qd * bank.damping + 0.5 * q
    fit = fit_friction(q, qd, tau, bank.wake, bank.damping)
    assert np.allclose(fit["friction"], true_fric, atol=1e-5)

    dt_paced = compute_frame_pacing_dt([0.0] * 6, [0.0, -0.1, 0.0, 0.0, 0.0, 0.0], nominal_dt=1 / 30.0, max_joint_vel_rad_s=0.5)
    assert dt_paced == pytest.approx(0.2, abs=1e-6)


@pytest.mark.asyncio
async def test_legacy_express_emotion_removed_from_interaction_control(tmp_path: Path) -> None:
    """Old `express_emotion` action must be removed from `interaction_control`; DoA actions remain."""
    rrt = _make_runtime(tmp_path)
    await rrt.start()
    try:
        bad = await rrt.call_tool(
            "interaction_control",
            {"action": "express_emotion", "emotion": "wave"},
            wait=True,
        )
        assert bad.ok is False

        doa_res = await rrt.call_tool("interaction_control", {"action": "get_sound_direction"}, wait=True)
        assert doa_res.ok is True
    finally:
        await rrt.stop()


@pytest.mark.asyncio
async def test_play_emotion_sequence_facing_doa_and_fold_order(tmp_path: Path) -> None:
    """Verify single/sequence playback, explicit & DoA facing, and unfold-before-turn / turn-before-fold order."""
    rrt = _make_runtime(tmp_path)
    await rrt.start()
    try:
        # 1. Start folded at [0,0,0,0,0,0] and record every move_joints call order
        robot = rrt.robot
        assert isinstance(robot, MockRobotAdapter)
        robot.park()
        recorded_moves: list[list[float]] = []
        orig_move_joints = robot.move_joints

        def _spy_move_joints(joints_rad: list[float], **kwargs: Any):
            recorded_moves.append(list(joints_rad))
            return orig_move_joints(joints_rad, **kwargs)

        robot.move_joints = _spy_move_joints  # type: ignore[method-assign]

        res = await rrt.call_tool(
            "play_emotion",
            {
                "emotions": ["surprised", "happy"],
                "face_deg": 35.0,
                "return_posture": "park",
                "speed_scale": 0.8,
            },
            wait=True,
        )
        assert res.ok is True
        assert res.data["build"] == "dm"
        assert res.data["emotions_played"] == ["surprised", "happy"]
        assert res.data["emotion"] == "happy"
        assert res.data["face_deg"] == pytest.approx(35.0, abs=0.1)
        assert res.data["frames_executed"] > 500
        assert res.data["gripper_animated"] is True
        assert res.data["return_posture"] == "park"

        # Safety invariant: first move from folded MUST unfold straight ahead (J1 ≈ 0) BEFORE turning J1 to +35°
        assert len(recorded_moves) >= 4
        assert abs(recorded_moves[0][0]) < 1e-3  # unfold straight ahead
        assert recorded_moves[0][1] < -1.0       # upright shoulder
        assert recorded_moves[1][0] == pytest.approx(math.radians(35.0), abs=0.02)  # then turn to face 35°
        # Before final park fold, must turn back to J1 ≈ 0 while still upright, then fold to [0..0]
        assert abs(recorded_moves[-2][0]) < 1e-3
        assert recorded_moves[-2][1] < -1.0
        assert np.allclose(recorded_moves[-1], [0.0] * 6, atol=1e-3)

        # 2. DoA facing (`use_doa=True`)
        rrt.world.record_utterance_doa(
            UtteranceDoaRecord(
                utterance_id="utt-emo-1",
                raw_doa_deg=-40,
                adjusted_doa_deg=-40,
                vad_active=True,
            )
        )
        res_doa = await rrt.call_tool(
            "play_emotion",
            {"emotion": "curious", "use_doa": True, "return_posture": "neutral"},
            wait=True,
        )
        assert res_doa.ok is True
        assert res_doa.data["face_deg"] == pytest.approx(-40.0, abs=0.1)
        assert rrt.robot.read_arm_state().joint_positions_rad[0] == pytest.approx(
            math.radians(-40.0), abs=0.05
        )
    finally:
        await rrt.stop()


@pytest.mark.asyncio
async def test_play_emotion_gripper_safety_estop_and_cancellation(tmp_path: Path) -> None:
    """Verify holding-object & missing-gripper skip gripper animation, E-Stop blocks, and cancel works."""
    rrt = _make_runtime(tmp_path)
    await rrt.start()
    try:
        robot = rrt.robot
        assert isinstance(robot, MockRobotAdapter)

        # 1. While holding an object, gripper animation MUST be skipped so object isn't dropped!
        robot._ee_pos = [0.31, 0.08, 0.04]  # align with block_1
        robot.set_gripper(0.1, target_object_id="block_1")
        rrt.world.update_gripper_feedback(robot.read_gripper_feedback())
        assert rrt.world.snapshot().gripper_feedback.is_holding_detected is True

        res_hold = await rrt.call_tool("play_emotion", {"emotion": "surprised"}, wait=True)
        assert res_hold.ok is True
        assert res_hold.data["gripper_animated"] is False
        assert any("夹持" in w or "持有" in w for w in res_hold.data["warnings"])
        # Gripper stayed closed holding the object!
        assert robot.read_gripper_feedback().open_ratio < 0.2

        # Release object & test no-gripper hardware profile
        robot.set_gripper(1.0)
        rrt.world.update_gripper_feedback(robot.read_gripper_feedback())
        rrt.hardware_profile.set_peripheral_installed("gripper", False)
        res_nogrip = await rrt.call_tool("play_emotion", {"emotion": "calm"}, wait=True)
        assert res_nogrip.ok is True
        assert res_nogrip.data["gripper_animated"] is False
        rrt.hardware_profile.set_peripheral_installed("gripper", True)

        # 2. E-Stop blocks motion with zero dispatches
        rrt.safety.trigger_estop("test", "Simulated E-Stop before emotion")
        before_cnt = robot.motion_dispatch_count
        res_estop = await rrt.call_tool("play_emotion", {"emotion": "happy"}, wait=True)
        assert res_estop.ok is False
        assert robot.motion_dispatch_count == before_cnt
        ok_reset, _ = rrt.safety.reset_safety(operator="tester", reason="clear")
        assert ok_reset is True

        # 3. Cooperative cancellation mid-clip settles cleanly and releases locks
        orig_stream = robot.stream_joint_target
        cancel_after = {"n": 0}
        task_ref: dict[str, str | None] = {"tid": None}

        def _slow_stream(joints_rad: list[float], **kwargs: Any):
            cancel_after["n"] += 1
            time.sleep(0.005)
            return orig_stream(joints_rad, **kwargs)

        robot.stream_joint_target = _slow_stream  # type: ignore[method-assign]
        accepted = await rrt.call_tool("play_emotion", {"emotion": "happy"}, wait=False)
        assert accepted.ok is True and accepted.task_id is not None
        task_ref["tid"] = accepted.task_id
        await asyncio.sleep(0.04)
        await rrt.soft_stop_all(reason="User interrupted emotion")
        final = await rrt.executor.wait_for_task(accepted.task_id)
        assert final.state.value in ("CANCELLED", "SUCCEEDED")
        assert all(v is None for v in rrt.executor.resource_locks_snapshot().values())
    finally:
        await rrt.stop()


@pytest.mark.asyncio
async def test_b601_emotion_skill_catalog_and_natural_language_dispatch(tmp_path: Path) -> None:
    """Verify `b601-emotion` SKILL.md catalog & natural language emotion commands via AgentRuntime."""
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "nl_emotion.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")

    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt.start()
    try:
        entry = rt.skill_manager.load_skill("b601-emotion")
        assert entry is not None
        assert entry.available is True
        assert "play_emotion" in entry.required_tools

        for utterance, expected_emo in (
            ("表现一下好奇", "curious"),
            ("你好像很惊讶", "surprised"),
            ("开心一点吧", "happy"),
            ("我今天心情不太好", "calm"),
        ):
            out = await rt.handle_user_input(utterance, session_id="emo_nl", wait_for_completion=True)
            assert out["task"] is not None
            assert out["task"]["state"] == "SUCCEEDED"
            tcalls = out.get("tool_calls") or []
            assert any(
                tc.get("tool_name") == "play_emotion" and (tc.get("args") or {}).get("emotion") == expected_emo
                for tc in tcalls
            ), f"Utterance {utterance!r} did not dispatch play_emotion({expected_emo}): {tcalls}"
    finally:
        await rt.stop()


class _FakeHardwareGroup:
    def __init__(self, sdk: _FakeEmotionHardwareSDK, is_gripper: bool = False) -> None:
        self._sdk = sdk
        self._is_gripper = is_gripper
        self.enabled = False

    def mode_pos_vel(self, vlim=None) -> bool:
        return True

    def mode_mit(self, kp=None, kd=None) -> bool:
        return True

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def send_pos_vel(self, pos, vlim=None) -> None:
        if not self._is_gripper:
            self._sdk.apply_arm(pos)

    def send_mit(self, pos, vel=None, kp=None, kd=None, tau=None) -> None:
        if self._is_gripper:
            self._sdk.apply_gripper(float(np.asarray(pos).reshape(-1)[0]))


class _FakeEmotionHardwareSDK:
    """Minimal fake RebotArm SDK for testing ReBotB601Adapter DM & RS emotion streaming + thermals."""

    def __init__(self, *, initial_q: list[float], initial_gripper: float = 0.0) -> None:
        self._lock = threading.Lock()
        self.q = np.array([*initial_q, initial_gripper], dtype=np.float64)
        self.qd = np.zeros(7, dtype=np.float64)
        self.tau = np.zeros(7, dtype=np.float64)
        self.has_gripper = True
        self.arm = _FakeHardwareGroup(self, is_gripper=False)
        self.gripper = _FakeHardwareGroup(self, is_gripper=True)
        self.arm_cmds: list[np.ndarray] = []
        self.gripper_cmds: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        self.stop_control_loop()

    def disable_all(self) -> None:
        self.arm.disable()
        self.gripper.disable()

    def enable_all(self) -> None:
        self.arm.enable()
        self.gripper.enable()

    def estop(self) -> None:
        self.disable_all()

    def get_state(self, request_feedback: bool = True):
        with self._lock:
            return self.q.copy(), self.qd.copy(), self.tau.copy()

    def apply_arm(self, pos) -> None:
        arr = np.asarray(pos, dtype=np.float64).reshape(6)
        with self._lock:
            self.q[:6] = arr
            self.qd[:6] = 0.0
            self.arm_cmds.append(arr.copy())

    def apply_gripper(self, pos_rad: float) -> None:
        with self._lock:
            self.q[6] = pos_rad
            self.qd[6] = 0.0
            self.gripper_cmds.append(pos_rad)

    def start_control_loop(self, cb, rate: float = 100.0) -> None:
        self._stop.clear()

        def _run() -> None:
            period = 1.0 / max(10.0, float(rate))
            while not self._stop.is_set():
                cb(self, period)
                self._stop.wait(period)

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

    def stop_control_loop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None


@pytest.mark.asyncio
async def test_rebot_b601_adapter_streaming_gripper_and_thermal_abort(tmp_path: Path) -> None:
    """Verify ReBotB601Adapter streams calibrated gripper targets and aborts on motor over-temperature."""
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "hw_data")
    cfg.system.sqlite_path = str(tmp_path / "hw_data" / "hw.db")
    cfg.skills.installed_dir = str(tmp_path / "hw_data" / "installed_skills")
    cfg.hardware.layer1_safety_record.verified = True
    cfg.hardware.transport["control_rate_hz"] = 100.0
    cfg.hardware.transport["gripper_closed_rad"] = 0.0
    cfg.hardware.transport["gripper_open_rad"] = -2.0

    fake_sdk = _FakeEmotionHardwareSDK(initial_q=[0.0] * 6, initial_gripper=0.0)
    adapter = ReBotB601Adapter(
        cfg,
        root_dir=REPO_ROOT,
        sdk_arm_factory=lambda _hw: fake_sdk,
        stream_hz=120.0,
    )
    rrt = RobotRuntime(config=cfg, root_dir=REPO_ROOT, robot_adapter=adapter)
    await rrt.start()
    try:
        # 1. Direct stream_joint_target updates calibrated gripper target atomically
        neutral_dm, grip_ratio = lerobot_frame_to_motor_rad(load_baked_bank("dm").neutral_deg, "dm")
        res_s = adapter.stream_joint_target(neutral_dm, speed_scale=0.8, gripper_open_ratio=grip_ratio)
        assert res_s.ok is True
        expected_grip_rad = -2.0 * grip_ratio
        assert adapter._gripper_target_rad == pytest.approx(expected_grip_rad, abs=1e-3)
        adapter.soft_stop()

        # 2. Thermal over-temp guard aborts emotion playback immediately on DM >= 61°C
        orig_diag = adapter.read_motor_diagnostics

        def _hot_diag() -> dict[str, Any]:
            d = orig_diag()
            if d["motors"]:
                d["motors"][0]["t_mos_c"] = 62.5
            return d

        adapter.read_motor_diagnostics = _hot_diag  # type: ignore[method-assign]
        res_hot = await rrt.call_tool("play_emotion", {"emotion": "calm"}, wait=True)
        assert res_hot.ok is False
        assert "62.5" in res_hot.message or "温度" in res_hot.message
    finally:
        # Fast teardown in unit test (fake SDK has no real arm gravity to park against)
        adapter.disconnect(park_first=False)
        await rrt.stop()

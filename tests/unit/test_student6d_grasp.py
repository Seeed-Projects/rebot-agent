"""Offline Student6D tests. The URDF and all runtime paths live under tmp_path."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from rebot_agent.api.app import create_app
from rebot_agent.core.config import GraspConfig, load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.executor.verifier import PostConditionVerifier
from rebot_agent.hardware.base import MotionCommand, MotionCommandType
from rebot_agent.hardware.mock_robot import MockRobotAdapter
from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter
from rebot_agent.manipulation.base import GraspBackendRegistry
from rebot_agent.manipulation.intent_helpers import parse_single_grasp_args as _single_grasp_args
from rebot_agent.manipulation.models import (
    ArmTelemetrySnapshot,
    GraspOutcome,
    GraspPhase,
    GraspRequest,
    GraspTarget,
)
from rebot_agent.manipulation.student6d import runner as runner_module
from rebot_agent.manipulation.student6d.heuristics import GripperContactGuard
from rebot_agent.manipulation.student6d.io_bridge import (
    GuardedRobotGraspIO,
    StereoCameraFrameSource,
    preprocess_bgr_to_rgb,
)
from rebot_agent.manipulation.student6d.kinematics import (
    B601KinematicsNP,
    JawCalibration,
    MotionLimitError,
    default_mock_profile,
    default_policy_config,
)
from rebot_agent.manipulation.student6d.policy import RKNNStudent6DPolicy, resolve_inference_backend
from rebot_agent.manipulation.student6d.runner import Student6DGraspRunner
from rebot_agent.manipulation.student6d.tracker import TrackResult, create_tracker
from rebot_agent.planner.plan_schema import PlanStep, TaskPlan
from rebot_agent.planner.validator import PlanValidator
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.safety.motion_guard import MotionGuard
from rebot_agent.safety.states import SafetyState
from rebot_agent.skills.sdk import SkillContext, SkillErrorCode
from rebot_agent.tools.builtin.grasp_wrist_rgb.tool import WristRgbGraspInput, WristRgbGraspSkill
from rebot_agent.world.models import WorldSnapshot

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def urdf(tmp_path: Path) -> Path:
    # J1 rotates in the XZ plane. Positive J1 raises the 300 mm lever.
    links = "".join(f'<link name="l{i}"/>' for i in range(8))
    joints = []
    for i in range(1, 7):
        rpy = "1.57079632679 0 0" if i == 1 else "0 0 0"
        xyz = "0 0 .12" if i == 1 else ".3 0 0" if i == 2 else "0 0 0"
        joints.append(f'<joint name="joint{i}" type="revolute"><parent link="l{i-1}"/>'
                      f'<child link="l{i}"/><origin xyz="{xyz}" rpy="{rpy}"/>'
                      '<axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="2" velocity="1"/></joint>')
    joints.append('<joint name="end_joint" type="fixed"><parent link="l6"/><child link="l7"/>'
                  '<origin xyz="0 0 0" rpy="0 0 -1.57079632679"/></joint>')
    path = tmp_path / "fixture.urdf"
    path.write_text(f'<robot name="test">{links}{"".join(joints)}</robot>')
    return path


def test_kinematics(urdf):
    profile = default_mock_profile()
    profile["model_joint_map"] = [{"sign": -1, "offset_rad": .2}] * 6
    kin = B601KinematicsNP(urdf, default_policy_config(), profile)
    q = kin.hw_to_model([.2] * 6)
    np.testing.assert_allclose(q, 0.)
    np.testing.assert_allclose(kin.model_to_hw(q), .2)
    np.testing.assert_allclose(kin.forward_kinematics(q)[0] - kin.base, [.3, 0, .13], atol=1e-6)
    jaw = JawCalibration(profile)
    assert jaw.opening(jaw.position(.031)) == pytest.approx(.031)


def test_frame_preprocessing_and_sequence():
    frame = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    result = preprocess_bgr_to_rgb(frame, width=2, height=2, crop_zoom=2, rotate_180=True)
    expected = cv2.resize(frame[2:6, 2:6], (2, 2), interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(result, expected[::-1, ::-1, ::-1])
    assert result.flags.c_contiguous
    seen = []

    def latest(*, last_seq, timeout):
        seen.append(last_seq)
        return frame, None, {"timestamp_monotonic": 12.0, "seq": 3}

    camera = SimpleNamespace(wait_latest_frame=latest, capture_frames=lambda: pytest.fail("wrong path"))
    source = StereoCameraFrameSource(camera, width=8, height=8)
    rgb, stamp, seq = source.read_rgb()
    assert (stamp, seq) == (12.0, 3)
    np.testing.assert_array_equal(rgb, frame[:, :, ::-1])
    assert source.read_rgb() is None
    assert seen == [-1, 3]
    fallback = StereoCameraFrameSource(SimpleNamespace(capture_frames=lambda: (frame, None, {})))
    assert fallback.read_rgb() is not None


class _Policy:
    manifest = default_policy_config()
    in_channels = 4
    closed = False
    enabled = True

    def infer(self, frame, state, hidden, mask):
        assert frame.shape == (180, 320, 3) and state.shape == (1, 28)
        assert mask.shape == frame.shape[:2]
        action = np.zeros(8, np.float32)
        action[6:] = [-1., float(self.enabled)]
        return action, hidden + 1, np.zeros(12, np.float32)

    def close(self):
        self.closed = True


class _Tracker:
    closed = False
    count = 0
    lose_at = 100
    reason = "target_lost"

    def init_box(self, frame, *box):
        assert box == (80, 45, 240, 135)
        mask = np.zeros(frame.shape[:2], np.float32)
        mask[80:100, 150:170] = 1
        self.result = TrackResult(mask, True, 1., 0., "fake", (150, 80, 169, 99), (160., 90.), 400)
        return self.result

    def track(self, frame, **kwargs):
        self.count += 1
        if self.count >= self.lose_at:
            return self.result.reject(self.reason)
        return self.result

    def close(self):
        self.closed = True


class _IO:
    def __init__(self, widths, torques, angles):
        self.widths, self.torques, self.angles = widths, torques, angles
        self.jaw = JawCalibration(default_mock_profile())
        self.i = 0
        self.streams, self.holds, self.moves = [], [], []
        self.cancel_after = None

    def read_frame_rgb(self, timeout_s=.05):
        return np.zeros((180, 320, 3), np.uint8), time.monotonic(), self.i

    def read_telemetry(self):
        def current(values):
            return values[min(self.i, len(values)-1)]

        width, tau, angle = current(self.widths), current(self.torques), current(self.angles)
        self.i += 1
        return ArmTelemetrySnapshot(
            np.r_[angle, np.zeros(5), self.jaw.position(width)], np.zeros(7), np.r_[np.zeros(6), tau],
            width, width / .08, 0., time.monotonic(), False,
        )

    def stream_target(self, goal_hw7, *, speed_scale, max_torque_nm=None):
        self.streams.append(goal_hw7)
        if self.cancel_after is not None:
            self.cancel_after.set()
        return True, "OK", "", time.monotonic()

    def hold_current(self, hold_hw7, *, max_torque_nm=None):
        self.holds.append(hold_hw7)
        return True, "OK", ""

    def move_to_joints(self, joints_hw6, **kwargs):
        self.moves.append((joints_hw6, kwargs))
        return True, "OK", "", time.monotonic()

    def home_joints(self):
        return [0.] * 6


def _setup(urdf, *, widths=(.02,), torques=(.31,), angles=(0., 0., .15), **settings):
    config = GraspConfig(**{"sync_tracker": True, "hold_confirm_ticks": 3, **settings})
    runner = Student6DGraspRunner(
        config, policy=_Policy(), tracker=_Tracker(), profile=default_mock_profile(),
        urdf_path=urdf, step_dt_override=0.,
    )
    req = GraspRequest(target=GraspTarget(bbox_norm=[.25, .25, .75, .75]), lift_height_m=.04, timeout_sec=.8)
    return runner, req, _IO(widths, torques, angles)


def test_lift_and_hold(urdf):
    runner, req, io = _setup(urdf)
    outcome = runner.execute(req, io, threading.Event())
    assert outcome.ok and outcome.phase == GraspPhase.SUCCEEDED, outcome
    assert outcome.reported_held and outcome.termination_reason == "lifted_and_held"
    assert outcome.lift_delta_m > .04
    assert len(io.streams) == 2 and len(io.holds) == 3 and not io.moves
    assert io.streams[-1][0] > 0
    tracker, policy = runner.tracker, runner.policy
    runner.close()
    assert tracker.closed and policy.closed


@pytest.mark.parametrize(("widths", "torques", "angles", "reason"), [
    ([.001], [.4], [0.], "empty_grasp_closed"),
    ([.02], [.4, .4, 0.], [0.], "slipped_during_lift"),
    ([.02, .02, .02, .016], [.4], [0., 0., .15], "hold_opening_collapsed"),
])
def test_empty_slip_and_collapse(urdf, widths, torques, angles, reason):
    runner, req, io = _setup(urdf, widths=widths, torques=torques, angles=angles, empty_close_confirm_ticks=3)
    outcome = runner.execute(req, io, threading.Event())
    assert outcome.error_code == "GRASP_EMPTY" and outcome.termination_reason == reason, outcome
    assert not outcome.reported_held and outcome.phase == GraspPhase.FAILED


@pytest.mark.parametrize("reason", ["target_lost_timeout", "fk_reproj_jump"])
@pytest.mark.parametrize("after_pinch", [False, True])
def test_tracker_loss_is_shielded_only_after_pinch(urdf, after_pinch, reason):
    runner, req, io = _setup(urdf, angles=[0, 0, 0, .15], max_lost_steps=0, max_reproj_jumps=1)
    runner.tracker.lose_at = 2 if after_pinch else 1
    runner.tracker.reason = reason
    result = runner.execute(req, io, threading.Event())
    assert result.ok == after_pinch, result
    assert result.termination_reason == ("lifted_and_held" if after_pinch else reason)


def test_cancel_async(urdf):
    runner, req, io = _setup(urdf, sync_tracker=False)
    io.cancel_after = threading.Event()
    result = runner.execute(req, io, io.cancel_after)
    assert result.phase == GraspPhase.CANCELLED
    assert len(io.streams) == 1
    assert not any(t.name == "student6d-tracker" for t in threading.enumerate())


def test_dry_trace(urdf, tmp_path):
    runner, req, io = _setup(urdf, trace_dir=str(tmp_path), angles=[0.])
    req.dry_run = req.move_to_obs_first = True
    req.post_action = "home"
    outcome = runner.execute(req, io, threading.Event())
    assert outcome.ok and outcome.metadata["dry_run"] is True and not outcome.reported_held, outcome
    assert outcome.termination_reason == "dry_run_completed"
    assert not (io.streams or io.moves or io.holds)
    folder = Path(outcome.trace_dir)
    assert len((folder / "trace.jsonl").read_text().splitlines()) == runner.config.dry_run_steps
    for name in ("first_frame.png", "last_frame.png"):
        assert cv2.imread(str(folder / name)).shape == (180, 320, 3)


@pytest.fixture
def config(tmp_path):
    cfg = load_config("configs/default.yaml", root_dir=ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "test.db")
    cfg.skills.installed_dir = str(tmp_path / "installed")
    cfg.vision.models_dir = str(tmp_path / "models")
    cfg.vision.fastsam_model_path = str(tmp_path / "models" / "test.onnx")
    cfg.vision.fastsam_auto_download = False
    return cfg


@pytest.mark.parametrize(("torque", "allowed"), [(1.01, False), (1.0, True), (.1, True), (.09, False)])
def test_streaming_torque(config, torque, allowed):
    config.hardware.transport["gripper_max_safe_torque_nm"] = 1.
    verdict = MotionGuard(config).validate(
        MotionCommand(command_type=MotionCommandType.TRACK_STEP, gripper_max_torque_nm=torque),
        safety_state=SafetyState.SAFE_IDLE, world=WorldSnapshot(), monitor_heartbeat_age_sec=0.,
        motion_blocked=False,
    )
    assert verdict.allowed is allowed


class _Backend:
    name = "student6d"
    request = None
    closed = False

    def execute(self, req, io, cancel_event):
        self.request = req
        return GraspOutcome(
            ok=True, phase=GraspPhase.SUCCEEDED, termination_reason="dry_run_completed",
            metadata={"dry_run": req.dry_run},
        )

    def close(self):
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize(("simulation", "enabled", "tool_name", "canonical"), [
    (True, True, "pick_object", "sim.pick_object"),
    (False, False, "grasp_wrist_rgb", None),
    (False, True, "grasp_wrist_rgb", "manipulation.grasp_wrist_rgb"),
])
async def test_runtime_registration(config, tmp_path, simulation, enabled, tool_name, canonical):
    assert not config.grasp.enabled
    config.grasp.enabled = enabled
    if not simulation:
        config.hardware.adapter = "rebot_b601_dm"
    # Registration must not open the device, load policy weights or require the vendor SDK.
    runtime = RobotRuntime(config, root_dir=tmp_path)
    backend = _Backend()
    try:
        entry = runtime.tool_registry.get(tool_name)
        assert (entry.spec.canonical_id if entry else None) == canonical
        if not simulation and enabled:
            assert isinstance(runtime.grasp_backends.get("student6d"), Student6DGraspRunner)
            assert entry.spec.required_hardware == ["arm", "gripper", "wrist_camera", "rgb_camera"]
        else:
            assert not runtime.grasp_backends.list_names()
        runtime.grasp_backends.register(backend)
    finally:
        await runtime.stop()
    assert backend.closed


@pytest.mark.asyncio
async def test_plan_and_tool_runtime(config, tmp_path, monkeypatch):
    runtime = RobotRuntime(config, root_dir=tmp_path)
    await runtime.start()
    try:
        assert isinstance(runtime.robot, MockRobotAdapter)
        runtime.skills.unregister("sim.pick_object")
        backends = GraspBackendRegistry()
        backend = _Backend()
        backends.register(backend)
        calls = []

        async def detect(frame, *, query):
            calls.append(query)
            return SimpleNamespace(best_match=SimpleNamespace(bbox_norm=(.2, .3, .4, .5)))

        monkeypatch.setattr(runtime.object_detector, "detect_async", detect)
        monkeypatch.setattr(runtime.calibration.camera, "capture_frames",
                            lambda: (np.zeros((180, 320, 3), np.uint8), None, {}))
        runtime.skills.register(WristRgbGraspSkill(
            runtime.calibration, config.grasp, backends, detector=runtime.object_detector,
        ))
        snapshot = runtime.world.snapshot()
        snapshot.calibration_valid = False
        step = PlanStep(step_id="one", skill_id="manipulation.grasp_wrist_rgb", params={"object_id": "cup_1"})
        validation = PlanValidator(config).validate(
            TaskPlan(goal="pick", steps=[step]), registry=runtime.skills, world=snapshot, safety=runtime.safety,
        )
        assert validation.valid and validation.requires_confirmation, validation
        params = {"target_query": "cup", "dry_run": True}
        reply = await runtime.call_tool("grasp_wrist_rgb", params, wait=True)
        assert reply.ok and reply.verification_outcome == "verified", reply
        assert calls == ["cup"] and backend.request.target.bbox_norm == [.2, .3, .4, .5]
        runtime.safety.trigger_estop("test", "test")
        blocked = await runtime.call_tool("grasp_wrist_rgb", {"point_norm": [.3, .5]}, wait=True)
        assert blocked.error_code == "SAFETY_BLOCKED"
        assert runtime.robot.motion_dispatch_count == 0
    finally:
        await runtime.stop()


def test_rk3576_grasp_config():
    grasp = load_config("configs/rk3576_grasp.yaml", root_dir=ROOT).grasp
    assert grasp.enabled and grasp.inference_backend == "rknn" and grasp.auto_download
    assert grasp.tracker_backend == "auto" and grasp.floor_z_m is None
    assert grasp.profile_path and grasp.z_cal_file


@pytest.fixture
def pc_config(config):
    pc = load_config("configs/hardware_b601_dm.yaml", root_dir=ROOT)
    pc.system.data_dir, pc.system.sqlite_path = config.system.data_dir, config.system.sqlite_path
    pc.skills.installed_dir = config.skills.installed_dir
    pc.vision = config.vision
    pc.hardware.layer1_safety_record.verified = False
    pc.workspace.safe_workspace_bounds.z_min = .02
    pc.calibration.valid = False
    return pc


def test_pc_dm_nominal_grasp(pc_config, tmp_path, urdf):
    pc = pc_config
    assert pc.grasp.enabled and pc.grasp.inference_backend == pc.grasp.tracker_backend == "onnx"
    assert pc.grasp.backend == "student6d" and pc.grasp.tracker_variant == "fastsam"
    assert not pc.grasp.auto_download and not pc.grasp.profile_path and not pc.grasp.z_cal_file
    t = pc.hardware.transport
    assert t["urdf_path"].endswith("ReBot_Arm_DM.urdf")
    runner = Student6DGraspRunner(
        pc, root_dir=tmp_path, urdf_path=urdf, policy=_Policy(), tracker=_Tracker(), step_dt_override=0.,
    )
    req = GraspRequest(target=GraspTarget(bbox_norm=[.25, .25, .75, .75]), dry_run=True)
    io = _IO([.04], [0.], [0.])
    try:
        outcome = runner.execute(req, io, threading.Event())
        assert outcome.ok and outcome.termination_reason == "dry_run_completed", outcome
        assert not (io.streams or io.holds or io.moves or outcome.reported_held)
        np.testing.assert_allclose(runner.kin.hw_to_model(t["home_joints_rad"]), t["home_joints_rad"])
        assert runner.jaw.opening(t["gripper_open_rad"]) == pytest.approx(.08)
        assert runner.jaw.opening(t["gripper_closed_rad"]) == 0.
        assert runner.jaw.position(.04) == pytest.approx(-2.25)
        np.testing.assert_allclose(runner.motion.lo[:6], pc.hardware.arm_limits.joint_min_rad)
        np.testing.assert_allclose(runner.motion.hi[:6], pc.hardware.arm_limits.joint_max_rad)
        assert len(runner.motion.keepouts) == len(pc.workspace.keep_out_zones)
        assert pc.grasp.floor_z_m == runner.kin.floor == runner.motion.floor == runner.motion.box_lo[2] == 0.
        assert pc.workspace.safe_workspace_bounds.z_min == .02
        assert runner.motion.transfer_floor == .04
        pc.workspace.safe_workspace_bounds.z_min = .05
        t["gripper_open_rad"] = -4.
        runner._initialize()
        assert runner.jaw.position(.04) == pytest.approx(-2.)
        assert runner.motion.floor == 0. and runner.motion.transfer_floor == .05
        pc.grasp.floor_z_m = None
        runner._initialize()
        assert runner.kin.floor == runner.motion.floor == runner.motion.box_lo[2] == .05
        pc.workspace.unit = "mm"
        with pytest.raises(ValueError, match="base_link"):
            runner._initialize()
    finally:
        runner.close()


@pytest.mark.parametrize("floor", [-.001, float("inf"), float("nan"), False])
def test_invalid_grasp_floor(floor):
    with pytest.raises(ValueError, match="floor_z_m"):
        GraspConfig(floor_z_m=floor)


@pytest.mark.parametrize(("configured", "calibrated"), [(0., .012), (.015, .005)])
def test_pc_dm_respects_stricter_floor(pc_config, tmp_path, urdf, configured, calibrated):
    pc_config.grasp.floor_z_m = configured
    pc_config.grasp.z_cal_file = "height.json"
    (tmp_path / "height.json").write_text(json.dumps({"table_z_m": 0., "floor_z_m": calibrated}))
    runner = Student6DGraspRunner(
        pc_config, root_dir=tmp_path, urdf_path=urdf, policy=_Policy(), tracker=_Tracker(),
    )
    try:
        runner._initialize()
        assert runner.kin.floor == runner.motion.floor == max(configured, calibrated)
    finally:
        runner.close()


def test_pc_dm_explicit_files_are_not_ignored(pc_config, tmp_path, urdf):
    pc_config.grasp.profile_path = "explicit.json"
    runner = Student6DGraspRunner(
        pc_config, root_dir=tmp_path, urdf_path=urdf, policy=_Policy(), tracker=_Tracker(),
    )
    with pytest.raises(FileNotFoundError, match="explicit.json"):
        runner._initialize()
    (tmp_path / "explicit.json").write_text(json.dumps(default_mock_profile()))
    pc_config.grasp.z_cal_file = "height.json"
    with pytest.raises(FileNotFoundError, match="height.json"):
        runner._initialize()
    pc_config.grasp.z_cal_file = ""
    runner._initialize()
    assert runner.jaw.position(.08) == .1
    assert runner.motion.floor == default_mock_profile()["workspace"]["floor_z_m"]
    runner.close()


def test_pc_dm_urdf_guarded_transfer(pc_config, tmp_path):
    t = pc_config.hardware.transport
    urdf = ROOT / t["urdf_path"]
    if not urdf.is_file():
        pytest.skip("B601-DM SDK submodule not installed")
    runner = Student6DGraspRunner(
        pc_config, root_dir=tmp_path, urdf_path=urdf, policy=_Policy(), tracker=_Tracker(),
    )
    runner._initialize()
    try:
        # Low wrist pose from the pen grasp. Check the whole tool, not just the TCP.
        low = np.array([-.0261, -1.60199, -.79587, .40568, .165, -.1505, -2.25])
        assert 0. < runner.motion.clearance(low) < .02
        runner.motion.check_path(low, low, policy=True)
        with pytest.raises(MotionLimitError, match="floor_guard"):
            runner.motion.check_path(low, np.r_[runner.obs, low[6]], transfer=True)
        below = low.copy()
        below[1] = -1.64
        assert runner.motion.clearance(below) < 0.
        with pytest.raises(MotionLimitError, match="floor_guard"):
            runner.motion.check_path(low, below, policy=True)
        pc_config.grasp.floor_z_m = None
        runner._initialize()
        with pytest.raises(MotionLimitError, match="floor_guard"):
            runner.motion.check_path(low, low, policy=True)

        for jaw, other in ((t["gripper_open_rad"], t["gripper_closed_rad"]),
                           (t["gripper_closed_rad"], t["gripper_open_rad"])):
            start = np.r_[t["look_desk_joints_rad"], jaw]
            runner.motion.check_path(start, np.r_[runner.obs, jaw], transfer=True)
            with pytest.raises(MotionLimitError, match="encoder_limits"):
                runner.motion.check_path(start, np.r_[runner.obs, t["gripper_open_rad"] - .1], transfer=True)
            with pytest.raises(MotionLimitError, match="encoder_limits"):
                runner.motion.check_path(start, np.r_[runner.obs, other], transfer=True)
            goal, ok, _ = runner.motion.policy_target(
                start[:6], runner.jaw.opening(jaw), np.r_[.1, np.zeros(5), 1., 1.],
                start, start, runner.jaw, False,
            )
            assert ok and runner.motion.lo[6] < goal[6] < runner.motion.hi[6]
        pc_config.workspace.safe_workspace_bounds.x_max = .32
        runner._initialize()
        with pytest.raises(MotionLimitError, match="workspace_box"):
            runner.motion.check_path(start, np.r_[runner.obs, jaw], transfer=True)
    finally:
        runner.close()


@pytest.mark.asyncio
async def test_pc_dm_registration_without_connecting(pc_config, tmp_path):
    runtime = RobotRuntime(pc_config, root_dir=tmp_path)
    try:
        tool = runtime.tool_registry.get("grasp_wrist_rgb").spec
        assert tool.canonical_id == "manipulation.grasp_wrist_rgb" and tool.mcp_exposed
        assert tool.required_hardware == ["arm", "gripper", "wrist_camera", "rgb_camera"]
        assert "target_query" in tool.input_schema["properties"]
        assert runtime.tool_registry.get("place_object") is None
        assert not runtime.world.snapshot().calibration_valid
        assert not runtime.grasp_backends.get("student6d")._initialized
        verdict = MotionGuard(pc_config).validate(
            MotionCommand(command_type=MotionCommandType.TRACK_STEP),
            safety_state=SafetyState.SAFE_IDLE, world=runtime.world.snapshot(),
            monitor_heartbeat_age_sec=0., motion_blocked=False, is_simulation=False,
        )
        assert not verdict.allowed and "Layer-1" in verdict.reason
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_single_grasp_dialogue_without_place_or_calibration(config, tmp_path, monkeypatch):
    app = AgentRuntime(config, root_dir=tmp_path)
    rt = app.robot_runtime
    await app.start()
    try:
        assert isinstance(rt.robot, MockRobotAdapter)
        assert not rt.skill_manager.load_skill("grasp-wrist-rgb").available
        rt.skills.unregister("sim.pick_object")
        rt.skills.unregister("sim.place_object")
        rt.skills.unregister("sim.locate_object")
        rt.world.set_calibration(valid=False)
        backend = _Backend()
        rt.grasp_backends.register(backend)
        calls = []

        async def detect(frame, *, query):
            calls.append(query)
            match = SimpleNamespace(label="cup", bbox_norm=(.2, .3, .4, .5))
            return SimpleNamespace(detector_used="yolo", best_match=match, detections=[match])

        monkeypatch.setattr(rt.calibration.camera, "capture_frames",
                            lambda: (np.zeros((180, 320, 3), np.uint8), None, {}))
        rt.skills.register(WristRgbGraspSkill(
            rt.calibration, config.grasp, rt.grasp_backends, detector=SimpleNamespace(detect_async=detect),
        ))
        assert rt.skill_manager.load_skill("grasp-wrist-rgb").available
        turn = await app.handle_user_input("试运行抓取白色水杯", wait_for_completion=True)
        assert calls == ["白色水杯"], turn
        assert backend.request.dry_run and backend.request.target.label == "白色水杯"
        assert not rt.world.snapshot().calibration_valid
        assert rt.robot.motion_dispatch_count == 0
        await app.handle_user_input("抓取杯子再放到左边", wait_for_completion=True)
        assert calls == ["白色水杯"]
        # An unknown class must not drive a pick from an unrelated YOLO detection.
        unrelated = await rt.call_tool("grasp_wrist_rgb", {"target_query": "魔方", "dry_run": True}, wait=True)
        assert not unrelated.ok and unrelated.error_code == "OBJECT_NOT_FOUND"
        assert backend.request.target.label == "白色水杯"
    finally:
        await app.stop()


@pytest.mark.parametrize(("text", "target", "dry"), [
    ("帮我抓起白色水杯", "白色水杯", False),
    ("请把红色积木夹起来", "红色积木", False),
    ("夹取蓝色小球，只试运行", "蓝色小球", True),
    ("dry run pick up a cup", "a cup", True),
])
def test_single_grasp_intent(text, target, dry):
    assert _single_grasp_args(text) == {"target_query": target, "dry_run": dry, "wait": True}


@pytest.mark.parametrize("text", [
    "不要夹起水杯", "抓拍", "抓取", "抓取杯子放在左侧", "夹爪打开", "怎么抓起杯子", "夹紧夹爪", "抓取摄像头画面",
])
def test_not_single_grasp(text):
    assert _single_grasp_args(text) is None


@pytest.mark.asyncio
async def test_pc_dm_nominal_without_hand_eye_calibration(pc_config, tmp_path):
    assert not pc_config.calibration.valid
    assert pc_config.hardware.layer1_safety_record.verified is False
    runtime = RobotRuntime(pc_config, root_dir=tmp_path)
    try:
        entry = runtime.tool_registry.get("grasp_wrist_rgb")
        assert entry is not None
        assert "camera_calibrated" not in entry.spec.required_hardware
    finally:
        # Runtime was never started and owns no hardware connection.
        await runtime.stop()


def test_generic_invocation(config, tmp_path):
    runtime = AgentRuntime(config, root_dir=tmp_path)
    with TestClient(create_app(runtime=runtime, root_dir=tmp_path)) as client:
        response = client.post("/api/v1/tools/robot_state/invoke", json={"arguments": {"scope": "robot"}})
        assert response.status_code == 200
        assert response.json()["ok"] and response.json()["tool_name"] == "robot_state"


def test_motor_contact_latch_and_release():
    profile = default_mock_profile()
    profile["gripper_policy"]["jaw_opening"]["points"] = [[0., 0.], [-4.5, .08]]
    jaw = JawCalibration(profile)
    jaw.backoff_step_rad = .02
    jaw.max_backoff_rad = .03
    guard = GripperContactGuard()
    pos, contact = guard.update(0., -1., -.5, jaw)
    assert contact and pos == pytest.approx(-1.02)
    pos, contact = guard.update(0., -1., .5, jaw)
    assert contact and pos == pytest.approx(-1.03)
    assert guard.is_contact(.01, jaw) and guard.guard_trips == 1
    assert guard.update(-4.5, -4., 0., jaw) == (-4.5, False)
    assert guard.contact_position is None and guard.backoff_accum == 0


def test_fallback_tracking():
    tracker = create_tracker("fallback")
    frame = np.zeros((180, 320, 3), np.uint8)
    frame[70:110, 135:185] = (255, 90, 25)
    assert tracker.init_point(frame, 160, 90).valid
    assert tracker.track(frame).valid
    tracker.close()


@pytest.mark.parametrize(("angle", "reason"), [(.1, "lifted_and_held"), (.01, "timeout")])
def test_lift_timeout_grace_requires_measured_progress(urdf, monkeypatch, angle, reason):
    runner, req, io = _setup(urdf, angles=[0., 0., angle])
    clock = SimpleNamespace(now=100.)
    monkeypatch.setattr(runner_module, "time", SimpleNamespace(monotonic=lambda: clock.now))
    read = io.read_telemetry

    def telemetry():
        sample = read()
        sample.sampled_at = clock.now
        return sample

    def frame(timeout_s):
        if io.i == 2:
            clock.now += 1.
        return np.zeros((180, 320, 3), np.uint8), clock.now, io.i

    io.read_frame_rgb, io.read_telemetry = frame, telemetry
    result = runner.execute(req, io, threading.Event())
    assert result.termination_reason == reason, result
    assert result.ok == (angle == .1)
    assert len(io.holds) == (3 if result.ok else 0)


def test_out_of_reach_stalls_without_motion(urdf, monkeypatch):
    runner, req, io = _setup(urdf, stalled_timeout_sec=.5)
    runner.policy.enabled = False
    clock = SimpleNamespace(now=100.)
    monkeypatch.setattr(runner_module, "time", SimpleNamespace(monotonic=lambda: clock.now))
    read = io.read_telemetry

    def telemetry():
        sample = read()
        sample.sampled_at = clock.now
        return sample

    def frame(timeout_s):
        clock.now += .1
        return np.zeros((180, 320, 3), np.uint8), clock.now, io.i

    io.read_frame_rgb, io.read_telemetry = frame, telemetry
    result = runner.execute(req, io, threading.Event())
    assert result.termination_reason == "out_of_reach_or_stalled" and not io.streams, result


@pytest.mark.parametrize("failure", ["stale_frame", "stale_telemetry", "invalid_target"])
def test_rejects_before_motion(urdf, failure):
    runner, req, io = _setup(urdf)
    if failure == "stale_frame":
        io.read_frame_rgb = lambda timeout_s: (np.zeros((1, 1, 3)), time.monotonic()-1., 0)
    elif failure == "stale_telemetry":
        old = io.read_telemetry()
        old.max_age_ms = 200.
        io.read_telemetry = lambda: old
    else:
        req.target = GraspTarget(point_norm=[1.1, .5])
        req.move_to_obs_first = True
    result = runner.execute(req, io, threading.Event())
    assert result.termination_reason == failure, result
    assert not (io.moves or io.streams or io.holds)


def test_observation_refresh_requires_valid_prompt(urdf):
    runner, req, io = _setup(urdf)
    runner._profile["observation_model_joints_rad"] = [0.] * 6
    req.move_to_obs_first = True
    req.target = GraspTarget(label="cup")
    io.refresh_target = lambda: True  # Simulate a transfer that leaves the prompt empty.
    result = runner.execute(req, io, threading.Event())
    assert result.error_code == "INVALID_PARAMS" and result.termination_reason == "invalid_target"
    assert len(io.moves) == 1 and not io.streams


def test_observation_transfer_and_post_action_preserve_grasp(urdf):
    # The observation transfer consumes one telemetry sample before the first policy tick.
    runner, req, io = _setup(urdf, angles=[0., 0., 0., .15])
    runner._profile["observation_model_joints_rad"] = [0.] * 6
    req.move_to_obs_first = True
    req.post_action = "home"
    result = runner.execute(req, io, threading.Event())
    assert result.ok and len(io.moves) == 2, result
    assert io.moves[0][1]["gripper_open_ratio"] == 1.
    assert io.moves[1][1]["gripper_open_ratio"] is None


def _skill_context(rt):
    return SkillContext(
        robot=rt.robot, safety=rt.safety, world=rt.world, observation=rt.observation, event_bus=rt.event_bus,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["found", "missing", "no_result", "no_detector", "no_label"])
async def test_detect_once_at_observation_pose(config, tmp_path, urdf, monkeypatch, case):
    runner, _, samples = _setup(urdf, angles=[0., 0., 0., .15])
    runner._profile["observation_model_joints_rad"] = [0.] * 6
    backends = GraspBackendRegistry()
    backends.register(runner)
    runtime = RobotRuntime(config, root_dir=tmp_path)
    await runtime.start()
    try:
        events = []
        move = runtime.robot.move_joints

        def move_joints(joints, **kwargs):
            reply = move(joints, **kwargs)
            assert reply.ok and np.allclose(joints, runner.obs)
            events.append("obs")
            return reply

        async def detect(frame, *, query):
            events.append(query)
            if case == "no_result":
                return None
            match = SimpleNamespace(bbox_norm=(.25, .25, .75, .75)) if case == "found" else None
            return SimpleNamespace(best_match=match)

        monkeypatch.setattr(runtime.robot, "move_joints", move_joints)
        monkeypatch.setattr(runtime.calibration.camera, "capture_frames",
                            lambda: (np.zeros((180, 320, 3), np.uint8), None, {}))
        monkeypatch.setattr(GuardedRobotGraspIO, "read_telemetry", samples.read_telemetry)
        monkeypatch.setattr(GuardedRobotGraspIO, "read_frame_rgb", samples.read_frame_rgb)
        detector = None if case == "no_detector" else SimpleNamespace(detect_async=detect)
        skill = WristRgbGraspSkill(runtime.calibration, runner.config, backends, detector=detector)
        result = await skill.execute(_skill_context(runtime), WristRgbGraspInput(
            target_query=" " if case == "no_label" else "cup", move_to_obs_first=True,
            post_action="obs", lift_height_m=.04,
        ))
        if case == "found":
            assert result.ok and result.output["reported_held"], result
            assert events == ["obs", "cup", "obs"]
        else:
            assert not result.ok and result.error_code == SkillErrorCode.OBJECT_NOT_FOUND, result
            if case in ("missing", "no_result"):
                assert events == ["obs", "cup"]
            else:
                assert not events and runtime.robot.motion_dispatch_count == 0
    finally:
        runner.close()
        await runtime.stop()


@pytest.mark.asyncio
async def test_guarded_bridge_negative_motor_span_and_ceiling(config, tmp_path, monkeypatch):
    config.hardware.transport.update(gripper_open_rad=-4.5, gripper_closed_rad=0., gripper_max_safe_torque_nm=.8)
    profile = default_mock_profile()
    profile["gripper_policy"]["jaw_opening"]["points"] = [[0., 0.], [-4.5, .08]]
    runtime = RobotRuntime(config, root_dir=tmp_path)
    await runtime.start()
    try:
        ctx = _skill_context(runtime)
        source = StereoCameraFrameSource(runtime.calibration.camera)
        io = GuardedRobotGraspIO(ctx, source, JawCalibration(profile))
        commands = []
        original = ctx.safety.execute_guarded_motion

        def guarded(command, dispatch):
            commands.append(command.command_type)
            return original(command, dispatch)

        monkeypatch.setattr(ctx.safety, "execute_guarded_motion", guarded)
        goal = io.read_telemetry().positions_hw
        goal[6] = -1.125
        assert io.stream_target(goal, speed_scale=.2, max_torque_nm=.9)[1] == "SAFETY_BLOCKED"
        assert ctx.robot.motion_dispatch_count == 0
        assert io.stream_target(goal, speed_scale=.2, max_torque_nm=.65)[0]
        assert io.read_telemetry().opening_m == pytest.approx(.02)
        assert ctx.robot.read_gripper_feedback().max_torque_nm == .65
        assert io.hold_current(goal, max_torque_nm=.65)[0]
        io.refresh_target = lambda: io.refresh_target is None
        assert io.move_to_joints(goal[:6].tolist(), speed_scale=.2, gripper_open_ratio=1.)[0]
        assert io.refresh_target is None
        assert commands == [
            MotionCommandType.TRACK_STEP, MotionCommandType.TRACK_STEP, MotionCommandType.TRACK_STEP,
            MotionCommandType.MOVE_JOINTS, MotionCommandType.SET_GRIPPER,
        ]
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_visual_rejection_and_receipt_is_not_proof(config, tmp_path, monkeypatch):
    runtime = RobotRuntime(config, root_dir=tmp_path)
    await runtime.start()
    try:
        runtime.skills.unregister("sim.pick_object")
        backends = GraspBackendRegistry()
        backend = _Backend()
        backends.register(backend)

        def report_hold(req, io, cancel_event):
            return GraspOutcome(
                ok=True, phase=GraspPhase.SUCCEEDED, termination_reason="lifted_and_held", reported_held=True,
            )

        async def reject(frame, prompt, reference):
            return {"verified": False}

        monkeypatch.setattr(backend, "execute", report_hold)
        monkeypatch.setattr(runtime.calibration.camera, "capture_frames",
                            lambda: (np.zeros((180, 320, 3), np.uint8), None, {}))
        skill = WristRgbGraspSkill(runtime.calibration, config.grasp, backends, vision_verifier=reject)
        runtime.skills.register(skill)
        result = await skill.execute(_skill_context(runtime), WristRgbGraspInput(
            point_norm=[.5, .5], post_verify_mode="proprioception_plus_vision",
        ))
        assert not result.ok and result.error_code == SkillErrorCode.GRASP_EMPTY
        observation = runtime.world.snapshot()
        failed = PostConditionVerifier().verify(
            PlanStep(step_id="pick", skill_id="manipulation.grasp_wrist_rgb"), skill.manifest(), result,
            pre_obs=observation, post_obs=observation,
        )
        assert not failed.passed and not failed.allow_replan
        reply = await runtime.call_tool("grasp_wrist_rgb", {"point_norm": [.5, .5]}, wait=True)
        assert not reply.ok and reply.verification_outcome == "empty_grasp_conflict", reply
        assert skill.dispatch_count == 2
    finally:
        await runtime.stop()


def test_b601_gripper_feedback_uses_raw_position_and_transport_thresholds(config, tmp_path):
    config.hardware.transport.update(gripper_open_rad=-4.5, gripper_closed_rad=0.)
    adapter = ReBotB601Adapter(config, root_dir=tmp_path)
    adapter._gripper_pos_rad = -1.123456
    adapter._gripper_torq_nm = -.12
    reading = adapter.read_gripper_feedback()
    assert reading.position_rad == -1.12346
    assert not reading.is_holding_detected
    config.hardware.transport["gripper_hold_min_torque_nm"] = .1
    assert adapter.read_gripper_feedback().is_holding_detected
    config.hardware.transport["gripper_hold_max_ratio"] = .2
    assert not adapter.read_gripper_feedback().is_holding_detected


def test_relative_paths_point_prompt_and_recurrent_reset(config, tmp_path, urdf):
    config.hardware.transport["urdf_path"] = urdf.name
    config.grasp = GraspConfig(profile_path="profile.json", z_cal_file="floor.json", dry_run_steps=2)
    (tmp_path / "profile.json").write_text(json.dumps(default_mock_profile()))
    (tmp_path / "floor.json").write_text(json.dumps({"table_z_m": 0., "floor_z_m": .001}))

    class PromptTracker(_Tracker):
        def init_point(self, frame, x, y, *, fg_points, bg_points):
            assert (x, y) == (160, 90)
            assert fg_points == [(160, 90), (319, 179)] and bg_points == [(0, 0)]
            return self.init_box(frame, 80, 45, 240, 135)

    class MemoryPolicy(_Policy):
        def infer(self, frame, state, hidden, mask):
            history.append(hidden[0, 0])
            return super().infer(frame, state, hidden, mask)

    history = []
    runner = Student6DGraspRunner(
        config, root_dir=tmp_path, tracker=PromptTracker(), policy=MemoryPolicy(), step_dt_override=0.,
    )
    req = GraspRequest(
        target=GraspTarget(point_norm=[.5, .5], fg_points_norm=[[1., 1.]], bg_points_norm=[[0., 0.]]),
        dry_run=True,
    )
    for _ in range(2):
        outcome = runner.execute(req, _IO([.02], [.2], [0.]), threading.Event())
        assert outcome.ok, outcome
    assert history == [0., 1., 0., 1.]
    assert runner.kin.floor == runner.motion.floor == .001
    assert not any(t.name == "student6d-tracker" for t in threading.enumerate())
    runner.close()


def test_crop_bias_rotation_and_raw_detection_coordinates():
    frame = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    camera = SimpleNamespace(capture_frames=lambda: (frame, None, {"seq": 1}))
    source = StereoCameraFrameSource(
        camera, width=4, height=4, crop_zoom=2, crop_y_bias=1, rotate_180=True, allow_repeat=True,
    )
    rgb, _, _ = source.read_rgb()
    np.testing.assert_array_equal(rgb, frame[4:, 2:6][::-1, ::-1, ::-1])
    assert source.policy_box(frame, [.25, .5, .5, .75]) == [.5, .5, 1., 1.]
    assert source.read_rgb() is not None


@pytest.mark.asyncio
async def test_skill_cancellation_waits_for_worker(config, tmp_path):
    runtime = RobotRuntime(config, root_dir=tmp_path)
    ctx = _skill_context(runtime)
    entered, exited = threading.Event(), threading.Event()

    class WaitingBackend(_Backend):
        def execute(self, req, io, cancel_event):
            entered.set()
            cancel_event.wait(2.0)
            exited.set()
            return GraspOutcome(
                ok=False, phase=GraspPhase.CANCELLED, error_code="CANCELLED", termination_reason="cancelled",
            )

    runtime.grasp_backends.register(WaitingBackend())
    skill = WristRgbGraspSkill(runtime.calibration, config.grasp, runtime.grasp_backends)
    task = asyncio.create_task(skill.execute(ctx, WristRgbGraspInput(point_norm=[.4, .6])))
    try:
        assert await asyncio.to_thread(entered.wait, 1.)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ctx.cancel_event.is_set() and exited.is_set()
    finally:
        await runtime.stop()


@pytest.mark.parametrize("backend", ["onnx", "rknn"])
def test_rgbm_runtime_layout_and_recurrent_self_test(tmp_path, monkeypatch, backend):
    manifest = dict(
        default_policy_config(), width=3, height=2, in_channels=4, state_dim=28, hidden_dim=512,
        action_dim=8, aux_dim=12, onnx_file="stub.onnx", rknn_file="stub.rknn",
        rknn_precision="fp16", rknn_platform="rk3576",
    )
    (tmp_path / "policy.json").write_text(json.dumps(manifest))
    rgbm = np.zeros((5, 1, 4, 2, 3), np.float32)
    rgbm[:, :, :, 0, 1] = [10., 20., 30., 1.]
    state = np.zeros((5, 1, 28), np.float32)
    hidden = np.zeros((1, 512), np.float32)
    np.savez(tmp_path / "test_inputs.npz", rgbm_seq=rgbm, state_seq=state, h0=hidden)
    np.savez(
        tmp_path / "test_reference.npz", actions_seq=np.zeros((5, 1, 8), np.float32),
        h_out_seq=np.stack([hidden + i for i in range(1, 6)]), aux_seq=np.zeros((5, 1, 12), np.float32),
    )
    history = []

    class Session:
        NPU_CORE_AUTO = 0
        released = False

        def __init__(self, *args, **kwargs):
            pass

        def load_rknn(self, path):
            return 0

        def init_runtime(self, core_mask):
            return 0

        def inference(self, inputs, data_format):
            assert data_format == ["nhwc", "nchw", "nchw"]
            image, features, memory = inputs
            return self.step(image.transpose(0, 3, 1, 2), features, memory)

        def run(self, names, inputs):
            assert names == ["actions", "h_out", "aux"]
            return self.step(inputs["rgbm"], inputs["state"], inputs["h_in"])

        def step(self, image, features, memory):
            np.testing.assert_array_equal(image, rgbm[0])
            np.testing.assert_array_equal(features, state[0])
            history.append(memory[0, 0])
            return np.zeros((1, 8)), memory + 1, np.zeros((1, 12))

        def release(self):
            self.released = True

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        SessionOptions=SimpleNamespace, InferenceSession=Session,
    ))
    api = SimpleNamespace(RKNNLite=Session) if backend == "rknn" else None
    monkeypatch.setitem(sys.modules, "rknnlite.api", api)
    assert resolve_inference_backend("auto") == backend
    policy = RKNNStudent6DPolicy(tmp_path, backend)
    assert history == [0., 1., 2., 3., 4.]
    session = policy.rknn
    policy.close()
    assert policy.session is None and (session is None or session.released)

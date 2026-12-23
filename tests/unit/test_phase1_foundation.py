"""Phase 1 unit tests: config, secrets/redaction, world state & calibration, hardware & safety."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pytest

from rebot_agent.core.config import load_config
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.logging import configure_logging
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.core.secrets import SecretStore, mask_secret
from rebot_agent.hardware.base import MotionCommand, MotionCommandType
from rebot_agent.hardware.mock_robot import MockRobotAdapter
from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter
from rebot_agent.safety.states import SafetyState
from rebot_agent.safety.supervisor import SafetySupervisor
from rebot_agent.world.models import PerceivedObject, Pose3D, SkillReceipt
from rebot_agent.world.state_store import WorldStateStore

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_config_extends_b601_dm_and_rs() -> None:
    dm_cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    rs_cfg = load_config("configs/hardware_b601_rs.yaml", root_dir=REPO_ROOT)
    assert dm_cfg.hardware.arm_limits.rated_payload_kg == 1.5
    assert dm_cfg.hardware.arm_limits.repeatability_mm == 0.2
    assert rs_cfg.hardware.arm_limits.rated_payload_kg == 2.5
    assert rs_cfg.hardware.arm_limits.repeatability_mm == 0.1
    assert "left_storage" in dm_cfg.workspace.desk_zones
    assert dm_cfg.hardware.layer1_safety_record.verified is False


def test_secret_store_encryption_and_log_redaction(tmp_path: Path) -> None:
    store = SecretStore(data_dir=tmp_path)
    raw_key = "sk-test-supersecret-9876543210"
    masked = store.set_secret("OPENAI_API_KEY", raw_key)
    assert raw_key not in masked
    assert masked == mask_secret(raw_key)
    assert store.get_secret("OPENAI_API_KEY") == raw_key

    # Reload from encrypted disk store
    store2 = SecretStore(data_dir=tmp_path)
    assert store2.get_secret("OPENAI_API_KEY") == raw_key
    raw_file_bytes = (tmp_path / ".secrets.enc").read_bytes()
    assert raw_key.encode() not in raw_file_bytes

    # Logging must redact secret values automatically
    buf = configure_logging(store2, level="INFO")
    log = logging.getLogger("rebot_agent.test_secret")
    log.info("Calling provider with key=%s and Bearer tokensecret12345678", raw_key)
    entries = buf.query(limit=5)
    assert entries
    assert raw_key not in entries[0].message
    assert "tokensecret12345678" not in entries[0].message


def test_world_state_calibration_validation_and_receipt_separation() -> None:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    world = WorldStateStore(cfg)

    valid_obj = PerceivedObject(
        object_id="block_1",
        category="block",
        label="蓝色积木",
        pose=Pose3D(
            x=0.30,
            y=0.25,
            z=0.05,
            frame_id=cfg.calibration.camera_frame,
            unit="m",
            source="rgbd_camera",
            calibration_version=cfg.calibration.camera_to_base_version,
        ),
    )
    stored = world.update_objects_from_observation([valid_obj])
    assert stored[0].pose.frame_id == "base_link"
    assert stored[0].zone == "left_storage"

    # Mismatched calibration version must be rejected
    bad_obj = valid_obj.model_copy(
        update={
            "pose": valid_obj.pose.model_copy(update={"calibration_version": "wrong-calib-v99"})
        }
    )
    with pytest.raises(ValueError, match="Calibration version"):
        world.update_objects_from_observation([bad_obj])

    # Skill receipts are recorded separately from physical sensor observations
    world.record_skill_receipt(
        SkillReceipt(
            receipt_id="rcpt_1",
            task_id="t1",
            step_id="s1",
            skill_id="arm.pick_object",
            reported_success=True,
            action_started_at=time.monotonic() - 0.1,
            action_finished_at=time.monotonic(),
        )
    )
    snap = world.snapshot()
    assert len(snap.recent_receipts) == 1
    assert snap.gripper_feedback.is_holding_detected is False  # Receipt does NOT mutate sensor truth!


def test_b601_adapter_blocks_unverified_layer1_hardware() -> None:
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=REPO_ROOT)
    assert not cfg.hardware.layer1_safety_record.verified
    adapter = ReBotB601Adapter(cfg, sdk_arm_factory=lambda _: pytest.fail("SDK must stay offline"))
    with pytest.raises(RuntimeError, match="Layer-1"):
        adapter.connect()


def test_safety_supervisor_motion_guard_estop_and_reset() -> None:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    robot = MockRobotAdapter(cfg, motion_step_delay_sec=0.005)
    robot.connect()
    world = WorldStateStore(cfg)
    bus = EventBus()
    metrics = MetricsCollector()
    sup = SafetySupervisor(cfg, robot, world, bus, metrics)
    preempted: list[tuple[SafetyState, str]] = []
    sup.register_preemption_callback(lambda st, reason: preempted.append((st, reason)))
    sup.start()
    try:
        assert sup.state == SafetyState.SAFE_IDLE

        # Valid target inside safe workspace passes
        ok_cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_POSE,
            target_pose=Pose3D(
                x=0.30,
                y=0.20,
                z=0.10,
                frame_id="base_link",
                unit="m",
                source="rgbd_camera",
                calibration_version=cfg.calibration.camera_to_base_version,
            ),
            requires_calibration_check=True,
        )
        assert sup.validate_motion(ok_cmd).allowed is True

        # Keep-out zone intrusion (monitor_screen) blocked
        bad_zone_cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_POSE,
            target_pose=Pose3D(x=0.56, y=0.0, z=0.20, frame_id="base_link", unit="m"),
        )
        verdict = sup.validate_motion(bad_zone_cmd)
        assert verdict.allowed is False
        assert "keep-out" in verdict.reason.lower()

        # Calibration version mismatch blocked at MotionGuard
        bad_calib_cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_POSE,
            target_pose=Pose3D(
                x=0.30,
                y=0.20,
                z=0.10,
                frame_id="base_link",
                unit="m",
                source="rgbd_camera",
                calibration_version="stale-v0",
            ),
            requires_calibration_check=True,
        )
        assert sup.validate_motion(bad_calib_cmd).allowed is False

        # Trigger E-Stop -> immediate latch + preemption + blocks motion
        sup.trigger_estop("test", "Operator pressed E-Stop")
        assert sup.state == SafetyState.ESTOP_LATCHED
        assert sup.is_motion_blocked is True
        assert preempted and preempted[-1][0] == SafetyState.ESTOP_LATCHED
        assert sup.validate_motion(ok_cmd).allowed is False

        # Hardware E-Stop engaged prevents reset
        robot.inject_hardware_estop(True)
        reset_ok, msg = sup.reset_safety(operator="tester")
        assert reset_ok is False
        assert "Hardware E-Stop" in msg

        # Release hardware E-Stop -> explicit reset returns to SAFE_IDLE
        robot.inject_hardware_estop(False)
        reset_ok, _ = sup.reset_safety(operator="tester")
        assert reset_ok is True
        assert sup.state == SafetyState.SAFE_IDLE
        assert sup.validate_motion(ok_cmd).allowed is True
    finally:
        sup.stop()
        robot.disconnect()


def test_safety_settling_confirmation_success_and_timeout() -> None:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.hardware.settling.hold_duration_sec = 0.05
    cfg.hardware.settling.confirm_timeout_sec = 0.25
    robot = MockRobotAdapter(cfg, motion_step_delay_sec=0.01)
    robot.connect()
    world = WorldStateStore(cfg)
    bus = EventBus()
    sup = SafetySupervisor(cfg, robot, world, bus)
    sup.start()
    try:
        # Case A: trailing deceleration completes before timeout
        robot.inject_early_sdk_return_with_trailing_motion(0.08)
        robot._is_moving = True
        stop_ts = robot.soft_stop()
        res = sup.wait_until_settled(stop_ts)
        assert res.settled is True
        assert res.fault_triggered is False

        # Case B: settling stalls -> timeout -> FAULT_STOP + motion stays blocked
        robot.inject_settling_stall(True)
        robot._is_moving = True
        stop_ts2 = robot.soft_stop()
        res2 = sup.wait_until_settled(stop_ts2, timeout_sec=0.15)
        assert res2.settled is False
        assert res2.fault_triggered is True
        assert sup.state == SafetyState.FAULT_STOP
        assert sup.is_motion_blocked is True
    finally:
        sup.stop()
        robot.disconnect()

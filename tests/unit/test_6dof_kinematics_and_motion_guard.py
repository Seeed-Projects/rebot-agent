"""Unit tests for B601 6-DoF kinematics, Cartesian SE(3) interpolation, and MotionGuard 6-DoF envelope."""

from __future__ import annotations

import ast
import math
import time
from pathlib import Path

import numpy as np
import pytest

from rebot_agent.core.config import load_config
from rebot_agent.hardware.base import MotionCommand, MotionCommandType
from rebot_agent.hardware.kinematics import (
    B601Kinematics,
    interpolate_cartesian_se3,
    joint_limit_margin_score,
    orientation_error_rad,
)
from rebot_agent.safety.motion_guard import MotionGuard
from rebot_agent.safety.states import SafetyState
from rebot_agent.vision.kinematics import rpy_to_matrix
from rebot_agent.world.models import ArmState, Pose3D, WorldSnapshot

ROOT = Path(__file__).resolve().parents[2]
URDF_DM = ROOT / "third_party/reBotArm_control_py/urdf/DM/urdf/ReBot_Arm_DM.urdf"


def _fresh_world() -> WorldSnapshot:
    now = time.monotonic()
    return WorldSnapshot(
        captured_at=now,
        calibration_version="cal-6d-v1",
        calibration_valid=True,
        arm=ArmState(sampled_at=now),
    )


def test_b601_6dof_ik_full_pitch_sweep_and_cartesian_corridor():
    if not URDF_DM.is_file():
        pytest.skip("B601 DM URDF submodule not present")
    kin = B601Kinematics(URDF_DM, ee_frame="end_link", dof=6, root_dir=ROOT)
    q_home = [0.0, -0.45, -0.55, 0.20, 0.0, 0.0]
    q_min = [-2.80, -3.14, -3.14, -1.52, -1.57, -3.14]
    q_max = [2.80, 0.0, 0.0, 1.57, 1.57, 3.14]

    # Verify side (0 deg), oblique (30, 45, 60 deg), and top-down (90 deg) 6-DoF IK convergence
    cases = [
        ("side_0deg", [0.36, 0.02, 0.14], [0.0, 0.0, 0.05]),
        ("oblique_30deg", [0.35, 0.05, 0.12], [0.0, math.radians(30.0), 0.14]),
        ("oblique_45deg", [0.34, -0.06, 0.10], [0.0, math.radians(45.0), -0.18]),
        ("oblique_60deg", [0.33, 0.04, 0.08], [0.0, math.radians(60.0), 0.12]),
        ("top_down_90deg", [0.34, 0.00, 0.06], [0.0, math.pi / 2.0, 0.0]),
    ]
    for name, xyz, rpy in cases:
        ok, q_sol, _err, qual = kin.ik_with_quality(
            xyz, rpy, q_home, require_orientation=True, joint_min=q_min, joint_max=q_max
        )
        assert ok, f"6-DoF IK failed for {name}: xyz={xyz}, rpy={rpy}"
        assert 0.0 < qual <= 1.0
        fk_xyz, fk_rpy = kin.fk(q_sol)
        pos_err = float(np.linalg.norm(np.asarray(fk_xyz) - np.asarray(xyz)))
        rot_err = orientation_error_rad(rpy_to_matrix(rpy), rpy_to_matrix(fk_rpy))
        assert pos_err <= 0.008, f"{name} pos_err={pos_err}"
        assert rot_err <= math.radians(5.0), f"{name} rot_err={math.degrees(rot_err)}deg"

    # Verify Cartesian SE(3) corridor along an oblique 45 deg 8 cm approach
    pitch = math.radians(45.0)
    yaw = 0.0
    x_app = np.array([math.cos(pitch), 0.0, -math.sin(pitch)], dtype=np.float64)
    p_grasp = np.array([0.36, 0.0, 0.07], dtype=np.float64)
    p_pre = p_grasp - 0.08 * x_app
    wps = interpolate_cartesian_se3(p_pre, [0.0, pitch, yaw], p_grasp, [0.0, pitch, yaw], max_step_m=0.018)
    assert len(wps) >= 5
    # Start warm-seeded from pre-grasp pose
    ok_pre, q_pre, _ = kin.ik(p_pre.tolist(), [0.0, pitch, yaw], q_home, require_orientation=True)
    assert ok_pre
    ok_path, q_path, reason = kin.solve_cartesian_path(
        wps, q_pre, require_orientation=True, joint_min=q_min, joint_max=q_max
    )
    assert ok_path, f"Cartesian oblique corridor failed: {reason}"
    assert len(q_path) == len(wps)

    # Verify joint_limit_margin_score penalizes near-limit J4/J5
    mid_score = joint_limit_margin_score([0.0, -1.5, -1.2, 0.0, 0.0, 0.0], q_min, q_max)
    edge_score = joint_limit_margin_score([0.0, -1.5, -1.2, -1.50, 1.55, 0.0], q_min, q_max)
    assert mid_score > edge_score + 0.25


def test_motion_guard_6dof_ee_envelope_blocks_inverted_wrist_camera_and_tilted_finger():
    cfg = load_config("configs/sim_mujoco_b601_dm.yaml", root_dir=ROOT)
    guard = MotionGuard(cfg)
    world = _fresh_world()

    # 1. Valid top-down grasp near desk floor -> ALLOWED
    cmd_top = MotionCommand(
        command_type=MotionCommandType.MOVE_POSE,
        target_pose=Pose3D(
            x=0.33, y=0.0, z=0.015, roll=0.0, pitch=math.pi / 2.0, yaw=0.0,
            calibration_version="cal-6d-v1", source="rgbd_camera",
        ),
        requires_calibration_check=True,
        metadata={"source": "rgbd_grasp", "allow_grasp_floor_z": True, "require_orientation": True},
    )
    v_top = guard.validate(cmd_top, safety_state=SafetyState.SAFE_IDLE, world=world, monitor_heartbeat_age_sec=0.05, motion_blocked=False)
    assert v_top.allowed, v_top.reason

    # 2. Valid horizontal side grasp with wrist camera ON TOP (roll=0, z=0.05) -> ALLOWED
    cmd_side_ok = MotionCommand(
        command_type=MotionCommandType.MOVE_POSE,
        target_pose=Pose3D(
            x=0.34, y=0.0, z=0.05, roll=0.0, pitch=0.0, yaw=0.0,
            calibration_version="cal-6d-v1", source="rgbd_camera",
        ),
        requires_calibration_check=True,
        metadata={"source": "rgbd_grasp", "allow_grasp_floor_z": True, "require_orientation": True},
    )
    v_side_ok = guard.validate(cmd_side_ok, safety_state=SafetyState.SAFE_IDLE, world=world, monitor_heartbeat_age_sec=0.05, motion_blocked=False)
    assert v_side_ok.allowed, v_side_ok.reason

    # 3. DANGEROUS inverted side grasp (roll=pi, z=0.05): wrist camera crashes to z=-0.07 -> BLOCKED!
    cmd_side_inv = MotionCommand(
        command_type=MotionCommandType.MOVE_POSE,
        target_pose=Pose3D(
            x=0.34, y=0.0, z=0.05, roll=math.pi, pitch=0.0, yaw=0.0,
            calibration_version="cal-6d-v1", source="rgbd_camera",
        ),
        requires_calibration_check=True,
        metadata={"source": "rgbd_grasp", "allow_grasp_floor_z": True, "require_orientation": True},
    )
    v_inv = guard.validate(cmd_side_inv, safety_state=SafetyState.SAFE_IDLE, world=world, monitor_heartbeat_age_sec=0.05, motion_blocked=False)
    assert not v_inv.allowed
    assert "wrist camera bracket" in v_inv.reason

    # 4. Same inverted roll when wrist camera is NOT mounted (global-only topology) -> ALLOWED!
    cmd_no_cam = cmd_side_inv.model_copy(
        update={"metadata": {**cmd_side_inv.metadata, "wrist_camera_mounted": False}}
    )
    v_no_cam = guard.validate(cmd_no_cam, safety_state=SafetyState.SAFE_IDLE, world=world, monitor_heartbeat_age_sec=0.05, motion_blocked=False)
    assert v_no_cam.allowed, v_no_cam.reason

    # 5. DANGEROUS rolled oblique pose (roll=pi/2, pitch=0.3, z=0.02): lower finger dips below desk -> BLOCKED!
    cmd_finger_hit = MotionCommand(
        command_type=MotionCommandType.MOVE_POSE,
        target_pose=Pose3D(
            x=0.34, y=0.0, z=0.02, roll=math.pi / 2.0, pitch=0.3, yaw=0.0,
            calibration_version="cal-6d-v1", source="rgbd_camera",
        ),
        requires_calibration_check=True,
        metadata={"source": "rgbd_grasp", "allow_grasp_floor_z": True, "require_orientation": True},
    )
    v_finger = guard.validate(cmd_finger_hit, safety_state=SafetyState.SAFE_IDLE, world=world, monitor_heartbeat_age_sec=0.05, motion_blocked=False)
    assert not v_finger.allowed
    assert "finger" in v_finger.reason


def test_safety_layer_hard_invariant_1_import_isolation():
    forbidden = (
        "rebot_agent.models",
        "rebot_agent.intent",
        "rebot_agent.planner",
        "rebot_agent.executor",
        "rebot_agent.voice",
        "rebot_agent.api",
        "rebot_agent.agent",
        "rebot_agent.manipulation",
        "rebot_agent.robot_runtime",
        "rebot_agent.mcp_server",
    )
    safety_dir = ROOT / "src/rebot_agent/safety"
    for py_file in safety_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden), f"{py_file} imports forbidden {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden), f"{py_file} imports forbidden {alias.name}"

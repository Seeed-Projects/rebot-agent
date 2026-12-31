"""Unit tests for Topology 5 Dual RGB-D coarse-to-fine handoff:
Global RGB-D (eye_to_hand) 3D coarse localization + Wrist RGB-D (eye_in_hand) 3D hover refinement
via 3D->2D reprojection.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rebot_agent.core.config import AppConfig, ArmLimitsConfig, PeripheralConfig
from rebot_agent.hardware.cameras import DepthCameraConfig, MockDepthCameraAdapter
from rebot_agent.hardware.mock_robot import _SimObject
from rebot_agent.manipulation import project_base_point_to_camera_uv
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.world.models import ArmState, CalibrationTransform, Pose3D

ROOT = Path(__file__).resolve().parents[2]


def _dual_rgbd_config(tmp_path: Path) -> AppConfig:
    cfg = AppConfig()
    cfg.system.mode = "simulation"
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.hardware.adapter = "mock"
    cfg.hardware.arm_limits = ArmLimitsConfig()
    cfg.vision.fastsam_auto_download = False
    cfg.calibration.valid = False
    cfg.grasp.enabled = True
    cfg.grasp.rgbd.enabled = True
    cfg.grasp.rgbd.mount_mode = "auto"
    cfg.grasp.rgbd.preferred_mount = "auto"
    cfg.grasp.rgbd.dual_rgbd_wrist_refine = True
    cfg.grasp.rgbd.min_depth_m = 0.06
    cfg.grasp.rgbd.max_depth_m = 1.50
    cfg.grasp.rgbd.approach_offset_z_m = 0.14
    cfg.grasp.rgbd.refine_max_xy_m = 0.035
    cfg.grasp.rgbd.refine_max_z_m = 0.025
    cfg.hardware.peripherals = [
        PeripheralConfig(
            peripheral_id="arm",
            kind="arm",
            installed=True,
            safety_critical=True,
            capabilities=["arm", "arm_motion"],
            sensor_id="arm_controller",
        ),
        PeripheralConfig(
            peripheral_id="gripper",
            kind="gripper",
            installed=True,
            capabilities=["gripper"],
        ),
        PeripheralConfig(
            peripheral_id="camera",
            kind="camera",
            label="腕部 D405",
            installed=True,
            capabilities=["camera", "rgb_camera", "depth_camera", "wrist_camera"],
            sensor_id="rgbd_camera",
            driver="mock_rgbd",
            metadata={"mount": "wrist", "min_depth_m": 0.06, "max_depth_m": 0.65},
        ),
        PeripheralConfig(
            peripheral_id="desk_rgbd_camera",
            kind="camera",
            label="全局 D435i",
            installed=True,
            capabilities=["camera", "rgb_camera", "depth_camera", "fixed_camera"],
            sensor_id="desk_rgbd_camera",
            driver="mock_rgbd",
            metadata={"mount": "fixed", "min_depth_m": 0.15, "max_depth_m": 1.80},
        ),
    ]
    return cfg


def test_project_base_point_to_camera_uv_accuracy_and_bounds():
    t_ee_cam = MockDepthCameraAdapter.DEFAULT_T_EE_CAM
    k = np.array([[440.0, 0.0, 320.0], [0.0, 440.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cal = CalibrationTransform(
        version="w-1",
        hand_eye_mode="eye_in_hand",
        hand_eye_matrix_4x4=t_ee_cam.tolist(),
        valid=True,
    )
    arm = ArmState(ee_pose=Pose3D(x=0.30, y=0.0, z=0.28, roll=0.0, pitch=math.pi / 2.0, yaw=0.0))
    # Point straight below wrist camera optical center:
    # camera origin in base_link when pitch=pi/2: x = 0.30 + 0.055 = 0.355, y = 0.0, z = 0.28 + 0.095 = 0.375
    uv = project_base_point_to_camera_uv(
        [0.355, 0.0, 0.04],
        arm_state=arm,
        calibration=cal,
        intrinsics_k=k,
        width=640,
        height=480,
    )
    assert uv is not None
    assert uv[0] == pytest.approx(0.5, abs=1e-3)
    assert uv[1] == pytest.approx(0.5, abs=1e-3)

    # Point behind camera returns None
    assert (
        project_base_point_to_camera_uv(
            [0.355, 0.0, 0.90],
            arm_state=arm,
            calibration=cal,
            intrinsics_k=k,
            width=640,
            height=480,
        )
        is None
    )


@pytest.mark.asyncio
async def test_dual_rgbd_global_coarse_plus_wrist_hover_refine_converges(tmp_path: Path):
    cfg = _dual_rgbd_config(tmp_path)
    rt = RobotRuntime(cfg, root_dir=ROOT, motion_step_delay_sec=0.0)
    await rt.start()
    try:
        # Place a clean single red block at ground truth (0.34, 0.02, 0.02)
        rt.robot._objects = {
            "red_block": _SimObject(
                object_id="red_block",
                category="block",
                label="红色木块",
                x=0.34,
                y=0.02,
                z=0.02,
                dimensions_m=[0.04, 0.04, 0.04],
                mass_kg=0.10,
            )
        }

        # Give GLOBAL camera a slight +12mm X / -8mm Y coarse calibration offset,
        # while WRIST camera has exact ground-truth eye-in-hand extrinsics (centered on end_link for clean hover FOV).
        t_global_biased = MockDepthCameraAdapter.DEFAULT_T_BASE_CAM.copy()
        t_global_biased[0, 3] += 0.012
        t_global_biased[1, 3] -= 0.008

        t_wrist_exact = np.array(
            [
                [0.0, 0.0, 1.0, -0.080],
                [-1.0, 0.0, 0.0, 0.000],
                [0.0, -1.0, 0.0, 0.000],
                [0.0, 0.0, 0.0, 1.000],
            ],
            dtype=np.float64,
        )
        # Attach exact wrist adapter so rendered wrist frames match t_wrist_exact identically
        wrist_adapter = MockDepthCameraAdapter(
            DepthCameraConfig(
                camera_id="camera",
                driver="mock_rgbd",
                mount_mode="eye_in_hand",
                min_depth_m=0.06,
                max_depth_m=0.65,
            ),
            robot=rt.robot,
            t_hand_eye_4x4=t_wrist_exact,
        )
        rt.depth_cameras.register_adapter("camera", wrist_adapter)
        rt.cameras.rebuild_from_config(rebuild_depth=False)

        rt.world.set_calibration(
            version="global-d435-cal",
            valid=True,
            hand_eye_mode="eye_to_hand",
            hand_eye_matrix_4x4=t_global_biased.tolist(),
            camera_id="desk_rgbd_camera",
            set_as_primary=True,
        )
        rt.world.set_calibration(
            version="wrist-d405-cal",
            valid=True,
            hand_eye_mode="eye_in_hand",
            hand_eye_matrix_4x4=t_wrist_exact.tolist(),
            camera_id="camera",
            set_as_primary=False,
        )
        snap = rt.hardware_profile.refresh_world_snapshot()
        assert snap.camera_topology.topology_id == "dual_rgbd"
        assert snap.camera_topology.routing_defaults["grasp_depth"] == "desk_rgbd_camera"
        assert snap.camera_topology.routing_defaults["grasp_depth_refine"] == "camera"

        # Execute grasp_object with camera_id="auto" -> global coarse (+12mm/-8mm error) -> wrist hover refine!
        res = await rt.call_tool("grasp_object", {"target_query": "红色木块"}, wait=True)
        assert res.ok, res.message
        assert res.data["coarse_camera_id"] == "desk_rgbd_camera"
        assert res.data["refine_camera_id"] == "camera"
        assert res.data["dual_rgbd_refined"] is True
        assert res.data["refine_delta_m"] is not None
        # Final refined grasp pose converged right back to true (0.34, 0.02)!
        gp = res.data["grasp_pose_base"]
        assert gp["x"] == pytest.approx(0.34, abs=0.005)
        assert gp["y"] == pytest.approx(0.02, abs=0.005)
        assert res.data["reported_held"] is True

        # Directed-axis yaw preservation check: release, put block back on desk, and re-test with explicit directed target_pose_base
        rt.robot.set_gripper(1.0)
        rt.robot.inject_object_shift("red_block", 0.34, 0.02, 0.02)
        rt.observation.observe_gripper()
        res_dir = await rt.call_tool(
            "grasp_object",
            {
                "target_query": "红色木块",
                "target_pose_base": {
                    "x": 0.348,
                    "y": 0.015,
                    "z": 0.02,
                    "roll": 0.0,
                    "pitch": math.pi / 2.0,
                    "yaw": 1.23,
                    "directed_axis": True,
                },
            },
            wait=True,
        )
        assert res_dir.ok, res_dir.message
        assert res_dir.data["dual_rgbd_refined"] is True
        # XYZ refined toward (0.34, 0.02), while directed yaw 1.23 is strictly preserved!
        assert res_dir.data["grasp_pose_base"]["x"] == pytest.approx(0.34, abs=0.005)
        assert res_dir.data["grasp_pose_base"]["yaw"] == pytest.approx(1.23, abs=1e-4)
    finally:
        await rt.stop()

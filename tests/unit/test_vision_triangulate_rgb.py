"""Unit tests for dual calibrated RGB 3D triangulation (`vision_triangulate_rgb`) & stacking handoff."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from rebot_agent.core.config import AppConfig, ArmLimitsConfig, PeripheralConfig
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.tools.builtin.vision_triangulate_rgb.geometry import (
    project_base_point_to_pixel,
    triangulate_dual_rgb_point,
)
from rebot_agent.world.models import ArmState, CalibrationTransform, Pose3D

ROOT = Path(__file__).resolve().parents[2]


def _make_dual_rgb_config(tmp_path: Path) -> AppConfig:
    cfg = AppConfig()
    cfg.system.mode = "simulation"
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    cfg.agent.sandbox_dir = str(tmp_path / "data" / "sandboxes")
    cfg.mcp.token_store_file = str(tmp_path / "data" / "mcp_tokens.yaml")
    cfg.hardware.adapter = "mock"
    cfg.hardware.arm_limits = ArmLimitsConfig()
    cfg.calibration.valid = False
    cfg.calibration.hand_eye_mode = ""
    cfg.hardware.peripherals = [
        PeripheralConfig(
            peripheral_id="arm",
            kind="arm",
            label="Mock Arm",
            installed=True,
            safety_critical=True,
            capabilities=["arm", "arm_motion"],
            sensor_id="arm_controller",
            driver="mock",
        ),
        PeripheralConfig(
            peripheral_id="gripper",
            kind="gripper",
            label="Mock Gripper",
            installed=True,
            capabilities=["gripper"],
            driver="mock",
        ),
        PeripheralConfig(
            peripheral_id="camera",
            kind="camera",
            label="Wrist RGB",
            installed=True,
            capabilities=["camera", "rgb_camera", "wrist_camera"],
            sensor_id="rgbd_camera",
            driver="mock_rgb",
            metadata={"mount": "wrist", "width": 640, "height": 480},
        ),
        PeripheralConfig(
            peripheral_id="desk_rgbd_camera",
            kind="camera",
            label="Global RGB",
            installed=True,
            capabilities=["camera", "rgb_camera", "fixed_camera"],
            sensor_id="desk_rgb_camera",
            driver="mock_rgb",
            metadata={"mount": "fixed", "width": 640, "height": 480},
        ),
    ]
    return cfg


def _sample_calibrations() -> tuple[CalibrationTransform, CalibrationTransform, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    k_g = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    k_w = np.array([[490.0, 0.0, 300.0], [0.0, 490.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    d_g = np.array([0.08, -0.10, 0.0, 0.0, 0.02], dtype=np.float64)
    d_w = np.array([0.04, -0.02, 0.0, 0.0, 0.01], dtype=np.float64)

    # Fixed global camera looking obliquely down at tabletop from (+0.55, -0.22, +0.58)
    t_bg = np.array(
        [
            [0.752903, 0.631354, -0.185820, 0.553402],
            [0.630025, -0.609794, 0.480854, -0.221287],
            [0.190278, -0.479108, -0.856884, 0.575728],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Wrist camera mounted on ee_link (eye_in_hand)
    t_ec = np.array(
        [
            [0.024608, -0.483589, 0.874949, -0.105339],
            [-0.999568, 0.002174, 0.029314, -0.001234],
            [-0.016078, -0.875293, -0.483326, 0.083831],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    global_calib = CalibrationTransform(
        version="global-rgb-v1",
        valid=True,
        hand_eye_mode="eye_to_hand",
        hand_eye_matrix_4x4=t_bg.tolist(),
        intrinsics_k=k_g.tolist(),
    )
    wrist_calib = CalibrationTransform(
        version="wrist-rgb-v1",
        valid=True,
        hand_eye_mode="eye_in_hand",
        hand_eye_matrix_4x4=t_ec.tolist(),
        intrinsics_k=k_w.tolist(),
    )
    return global_calib, wrist_calib, k_g, d_g, k_w, d_w


def test_triangulate_dual_rgb_point_exact_elevated_stack_and_fail_closed():
    global_calib, wrist_calib, k_g, d_g, k_w, d_w = _sample_calibrations()
    arm = ArmState(
        ee_pose=Pose3D(x=0.32, y=0.066, z=0.24, roll=0.0, pitch=math.pi / 2.0, yaw=0.204)
    )
    t_bg = global_calib.camera_to_base_matrix(ee_pose=arm.ee_pose)
    t_bw = wrist_calib.camera_to_base_matrix(ee_pose=arm.ee_pose)

    # Ground-truth top face of a 3-layer cube stack at z = 9.0 cm
    p_true = np.array([0.338, 0.074, 0.090], dtype=np.float64)
    uv_g = project_base_point_to_pixel(p_true, intrinsics_k=k_g, dist_coeffs=d_g, t_base_cam=t_bg)
    uv_w = project_base_point_to_pixel(p_true, intrinsics_k=k_w, dist_coeffs=d_w, t_base_cam=t_bw)
    assert uv_g is not None and uv_w is not None

    tri, _, _ = triangulate_dual_rgb_point(
        global_u_norm=uv_g[0] / 640.0,
        global_v_norm=uv_g[1] / 480.0,
        global_width=640,
        global_height=480,
        global_k=k_g,
        global_dist=d_g,
        global_calib=global_calib,
        global_camera_id="desk_rgbd_camera",
        wrist_u_norm=uv_w[0] / 640.0,
        wrist_v_norm=uv_w[1] / 480.0,
        wrist_width=640,
        wrist_height=480,
        wrist_k=k_w,
        wrist_dist=d_w,
        wrist_calib=wrist_calib,
        wrist_camera_id="camera",
        arm_state=arm,
        label="绿色木块顶面",
        wrist_bbox_norm=[
            (uv_w[0] - 28.0) / 640.0,
            (uv_w[1] - 28.0) / 480.0,
            (uv_w[0] + 28.0) / 640.0,
            (uv_w[1] + 28.0) / 480.0,
        ],
    )
    assert np.allclose(tri.point_base_m, p_true, atol=1e-3)
    assert tri.surface_z_m == pytest.approx(0.090, abs=1e-3)
    assert tri.height_above_desk_m == pytest.approx(0.090, abs=1e-3)
    assert tri.z_assumed is False
    assert tri.depth_source == "dual_rgb_triangulation"
    assert tri.ray_gap_m < 0.001
    assert tri.convergence_deg > 20.0
    assert tri.quality == "high"
    assert tri.place_top_pose_base["z_assumed"] is False
    assert tri.place_top_pose_base["calibration_version"] == "global-rgb-v1"
    assert tri.estimated_size_xy_m is not None and len(tri.estimated_size_xy_m) == 2

    # Fail-closed when the two clicks correspond to completely different objects (large ray gap)
    with pytest.raises(ValueError, match="TRIANGULATION_MISMATCH"):
        triangulate_dual_rgb_point(
            global_u_norm=uv_g[0] / 640.0,
            global_v_norm=uv_g[1] / 480.0,
            global_width=640,
            global_height=480,
            global_k=k_g,
            global_dist=d_g,
            global_calib=global_calib,
            global_camera_id="desk_rgbd_camera",
            wrist_u_norm=min(0.95, (uv_w[0] + 180.0) / 640.0),
            wrist_v_norm=min(0.95, (uv_w[1] + 180.0) / 480.0),
            wrist_width=640,
            wrist_height=480,
            wrist_k=k_w,
            wrist_dist=d_w,
            wrist_calib=wrist_calib,
            wrist_camera_id="camera",
            arm_state=arm,
            max_ray_gap_m=0.035,
        )


@pytest.mark.asyncio
async def test_vision_triangulate_rgb_tool_exposure_gating_and_place_handoff(tmp_path: Path):
    cfg = _make_dual_rgb_config(tmp_path)
    rt = RobotRuntime(cfg, root_dir=ROOT)
    await rt.start()
    try:
        # Uncalibrated dual RGB: hidden under hide_all_unavailable; calling directly fails closed with CALIBRATION_INVALID
        snap0 = rt.hardware_profile.refresh_world_snapshot()
        assert snap0.camera_topology.task_capabilities["rgb_3d_triangulation"].status == "needs_calibration"
        exposed0_avail = {
            s.name
            for s in rt.tool_registry.list_specs(
                enabled_only=True, mcp_only=True, visibility_policy="hide_all_unavailable"
            )
        }
        assert "vision_triangulate_rgb" not in exposed0_avail
        res_uncal = await rt.call_tool(
            "vision_triangulate_rgb",
            {"global_point_norm": [0.5, 0.5], "wrist_point_norm": [0.5, 0.5]},
        )
        assert not res_uncal.ok and res_uncal.error_code == "CALIBRATION_INVALID"

        # Calibrate both cameras -> unlocks rgb_3d_triangulation & exposes tool under hide_all_unavailable too
        global_calib, wrist_calib, k_g, _, k_w, _ = _sample_calibrations()
        rt.world.set_calibration(
            version=global_calib.version,
            valid=True,
            hand_eye_mode="eye_to_hand",
            hand_eye_matrix_4x4=global_calib.hand_eye_matrix_4x4,
            intrinsics_k=global_calib.intrinsics_k,
            camera_id="desk_rgbd_camera",
        )
        rt.world.set_calibration(
            version=wrist_calib.version,
            valid=True,
            hand_eye_mode="eye_in_hand",
            hand_eye_matrix_4x4=wrist_calib.hand_eye_matrix_4x4,
            intrinsics_k=wrist_calib.intrinsics_k,
            camera_id="camera",
        )
        snap1 = rt.hardware_profile.refresh_world_snapshot()
        assert snap1.camera_topology.task_capabilities["rgb_3d_triangulation"].status == "available"
        assert snap1.camera_topology.task_capabilities["pick_and_place_3d"].status == "unsupported"
        assert "vision_triangulate_rgb" in snap1.camera_topology.task_capabilities["pick_and_place_3d"].reason
        exposed1 = {
            s.name
            for s in rt.tool_registry.list_specs(
                enabled_only=True, mcp_only=True, visibility_policy="hide_all_unavailable"
            )
        }
        assert "vision_triangulate_rgb" in exposed1

        # Move mock arm to inspect pose and project ground-truth elevated point into both views
        inspect_pose = Pose3D(x=0.32, y=0.066, z=0.24, roll=0.0, pitch=math.pi / 2.0, yaw=0.204)
        rt.robot.move_pose(inspect_pose)
        arm_now = rt.robot.read_arm_state()
        t_bg = global_calib.camera_to_base_matrix(ee_pose=arm_now.ee_pose)
        t_bw = wrist_calib.camera_to_base_matrix(ee_pose=arm_now.ee_pose)

        p_true = np.array([0.335, 0.070, 0.088], dtype=np.float64)
        # Mock camera packets have zero distortion
        uv_g = project_base_point_to_pixel(p_true, intrinsics_k=k_g, dist_coeffs=None, t_base_cam=t_bg)
        uv_w = project_base_point_to_pixel(p_true, intrinsics_k=k_w, dist_coeffs=None, t_base_cam=t_bw)
        assert uv_g is not None and uv_w is not None

        # Save a clean pre-arm global image in isolated captures dir and verify path confinement
        cap_dir = tmp_path / "data" / "captures"
        cap_dir.mkdir(parents=True, exist_ok=True)
        clean_img = np.full((480, 640, 3), 40, dtype=np.uint8)
        cv2.imwrite(str(cap_dir / "cam_global_clean.jpg"), clean_img)

        res_escape = await rt.call_tool(
            "vision_triangulate_rgb",
            {
                "target_query": "绿色木块顶面",
                "global_point_norm": [uv_g[0] / 640.0, uv_g[1] / 480.0],
                "wrist_point_norm": [uv_w[0] / 640.0, uv_w[1] / 480.0],
                "global_image_path": "../../etc/passwd",
            },
        )
        assert not res_escape.ok and res_escape.error_code == "INVALID_PARAMS"

        res = await rt.call_tool(
            "vision_triangulate_rgb",
            {
                "target_query": "绿色木块顶面",
                "global_point_norm": [uv_g[0] / 640.0, uv_g[1] / 480.0],
                "wrist_point_norm": [uv_w[0] / 640.0, uv_w[1] / 480.0],
                "global_image_path": "cam_global_clean.jpg",
                "surface_mode": "place_top",
                "save_annotated": True,
                "return_image": True,
            },
        )
        assert res.ok, res.message
        assert res.data["z_assumed"] is False
        assert res.data["depth_source"] == "dual_rgb_triangulation"
        assert np.allclose(res.data["point_base_m"], p_true, atol=0.002)
        assert res.data["saved_path"] and Path(res.data["saved_path"]).is_file()
        assert len(res.media) == 1

        # Verify seamless dry-run + calibration_version handoff to place_at_target
        place_res = await rt.call_tool(
            "place_at_target",
            {
                "target_pose_base": res.data["place_top_pose_base"],
                "object_height_m": 0.04,
                "release_clearance_m": 0.012,
                "dry_run": True,
                "wait": True,
            },
        )
        assert place_res.ok, place_res.message
        placed_z = place_res.data["placed_pose"]["z"]
        # 0.088 + 0.5 * 0.04 + 0.012 = 0.120 m
        assert placed_z == pytest.approx(0.120, abs=0.003)

        # Also verify MotionGuard accepts place_top_pose_base calibration_version during real mock placement
        blk = rt.robot._objects["block_1"]
        rt.robot._ee_pos = [blk.x, blk.y, blk.z]
        rt.robot.set_gripper(0.0, target_object_id="block_1")
        rt.observation.observe_gripper()
        place_real = await rt.call_tool(
            "place_at_target",
            {
                "target_pose_base": res.data["place_top_pose_base"],
                "object_height_m": 0.04,
                "release_clearance_m": 0.012,
                "post_action": "retract",
            },
            wait=True,
        )
        assert place_real.ok, place_real.message
        assert place_real.data["released"] is True
        assert place_real.data["placed_pose"]["z"] == pytest.approx(0.120, abs=0.003)
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_single_wrist_rgb_only_multiview_triangulation_and_global_only_rejection(tmp_path: Path):
    """Topology 4 (wrist_rgb_only) supports calibrated multi-pose active triangulation; global_rgb_only rejects."""
    cfg = _make_dual_rgb_config(tmp_path / "wrist_only")
    # Remove global camera -> pure single wrist RGB topology
    cfg.hardware.peripherals = [p for p in cfg.hardware.peripherals if p.peripheral_id != "desk_rgbd_camera"]
    rt = RobotRuntime(cfg, root_dir=ROOT)
    await rt.start()
    try:
        snap_uncal = rt.hardware_profile.refresh_world_snapshot()
        assert snap_uncal.camera_topology.topology_id == "wrist_rgb_only"
        assert snap_uncal.camera_topology.task_capabilities["rgb_3d_triangulation"].status == "needs_calibration"

        _, wrist_calib, _, _, k_w, _ = _sample_calibrations()
        rt.world.set_calibration(
            version=wrist_calib.version,
            valid=True,
            hand_eye_mode="eye_in_hand",
            hand_eye_matrix_4x4=wrist_calib.hand_eye_matrix_4x4,
            intrinsics_k=wrist_calib.intrinsics_k,
            camera_id="camera",
        )
        snap_cal = rt.hardware_profile.refresh_world_snapshot()
        assert snap_cal.camera_topology.task_capabilities["rgb_3d_triangulation"].status == "available"
        exposed = {
            s.name
            for s in rt.tool_registry.list_specs(
                enabled_only=True, mcp_only=True, visibility_policy="hide_all_unavailable"
            )
        }
        assert "vision_triangulate_rgb" in exposed

        p_true = np.array([0.335, 0.040, 0.085], dtype=np.float64)

        # Capture Pose 1
        pose1 = Pose3D(x=0.30, y=-0.04, z=0.25, roll=0.0, pitch=math.pi / 2.0, yaw=0.0)
        rt.robot.move_pose(pose1)
        arm1 = rt.robot.read_arm_state()
        cap1 = await rt.call_tool("camera_capture", {"camera": "wrist", "save_snapshot": True})
        assert cap1.ok and cap1.data["filename"] and cap1.data["arm_ee_pose"] is not None
        t_bw1 = wrist_calib.camera_to_base_matrix(ee_pose=arm1.ee_pose)
        uv1 = project_base_point_to_pixel(p_true, intrinsics_k=k_w, dist_coeffs=None, t_base_cam=t_bw1)
        assert uv1 is not None

        # Duplicate pose -> zero baseline must fail closed!
        res_same = await rt.call_tool(
            "vision_triangulate_rgb",
            {
                "target_query": "绿色木块顶面",
                "views": [
                    {"image_path": cap1.data["filename"], "point_norm": [uv1[0] / 640.0, uv1[1] / 480.0]},
                    {"image_path": cap1.data["filename"], "point_norm": [uv1[0] / 640.0, uv1[1] / 480.0]},
                ],
            },
        )
        assert not res_same.ok and "基线过短" in res_same.message

        # Move laterally 14cm to Pose 2 and capture Pose 2
        pose2 = Pose3D(x=0.30, y=0.10, z=0.25, roll=0.0, pitch=math.pi / 2.0, yaw=0.0)
        rt.robot.move_pose(pose2)
        arm2 = rt.robot.read_arm_state()
        cap2 = await rt.call_tool("camera_capture", {"camera": "wrist", "save_snapshot": True})
        assert cap2.ok and cap2.data["filename"] and cap2.data["arm_ee_pose"] is not None
        t_bw2 = wrist_calib.camera_to_base_matrix(ee_pose=arm2.ee_pose)
        uv2 = project_base_point_to_pixel(p_true, intrinsics_k=k_w, dist_coeffs=None, t_base_cam=t_bw2)
        assert uv2 is not None

        # Move to Pose 3 for 3-view least-squares triangulation test too
        pose3 = Pose3D(x=0.36, y=0.03, z=0.28, roll=0.0, pitch=math.pi / 2.0, yaw=0.0)
        rt.robot.move_pose(pose3)
        arm3 = rt.robot.read_arm_state()
        cap3 = await rt.call_tool("camera_capture", {"camera": "wrist", "save_snapshot": True})
        assert cap3.ok and cap3.data["filename"]
        t_bw3 = wrist_calib.camera_to_base_matrix(ee_pose=arm3.ee_pose)
        uv3 = project_base_point_to_pixel(p_true, intrinsics_k=k_w, dist_coeffs=None, t_base_cam=t_bw3)
        assert uv3 is not None and 0.0 <= uv3[0] < 640.0 and 0.0 <= uv3[1] < 480.0

        # 2-view wrist multi-pose triangulation succeeds using auto-recorded arm_ee_pose
        res2 = await rt.call_tool(
            "vision_triangulate_rgb",
            {
                "target_query": "绿色木块顶面",
                "views": [
                    {"image_path": cap1.data["filename"], "point_norm": [uv1[0] / 640.0, uv1[1] / 480.0]},
                    {"image_path": cap2.data["filename"], "point_norm": [uv2[0] / 640.0, uv2[1] / 480.0]},
                ],
                "surface_mode": "place_top",
            },
        )
        assert res2.ok, res2.message
        assert res2.data["triangulation_mode"] == "wrist_multiview"
        assert res2.data["depth_source"] == "wrist_multiview_triangulation"
        assert res2.data["z_assumed"] is False
        assert np.allclose(res2.data["point_base_m"], p_true, atol=0.002)
        assert res2.data["place_top_pose_base"]["calibration_version"] == wrist_calib.version

        # 3-view wrist triangulation also succeeds
        res3 = await rt.call_tool(
            "vision_triangulate_rgb",
            {
                "target_query": "绿色木块顶面",
                "views": [
                    {"image_path": cap1.data["filename"], "point_norm": [uv1[0] / 640.0, uv1[1] / 480.0]},
                    {"image_path": cap2.data["filename"], "point_norm": [uv2[0] / 640.0, uv2[1] / 480.0]},
                    {"image_path": cap3.data["filename"], "point_norm": [uv3[0] / 640.0, uv3[1] / 480.0]},
                ],
            },
        )
        assert res3.ok, res3.message
        assert res3.data["num_views"] == 3
        assert np.allclose(res3.data["point_base_m"], p_true, atol=0.002)

        # Dual-camera shortcut without a global camera fails closed cleanly
        res_noglobal = await rt.call_tool(
            "vision_triangulate_rgb",
            {"global_point_norm": [0.5, 0.5], "wrist_point_norm": [0.5, 0.5]},
        )
        assert not res_noglobal.ok and res_noglobal.error_code == "CALIBRATION_INVALID"

        # Historical wrist file without recorded pose must fail closed (never reuse live pose)
        cap_dir = tmp_path / "wrist_only" / "data" / "captures"
        cv2.imwrite(str(cap_dir / "cam_untracked_wrist.jpg"), np.full((480, 640, 3), 20, dtype=np.uint8))
        res_nopose = await rt.call_tool(
            "vision_triangulate_rgb",
            {
                "views": [
                    {"image_path": "cam_untracked_wrist.jpg", "camera": "wrist", "point_norm": [0.5, 0.5]},
                    {"image_path": cap2.data["filename"], "point_norm": [uv2[0] / 640.0, uv2[1] / 480.0]},
                ],
            },
        )
        assert not res_nopose.ok and res_nopose.error_code == "INVALID_PARAMS"
    finally:
        await rt.stop()

    # Global RGB ONLY (no wrist camera): stationary camera cannot triangulate -> unsupported & hidden!
    cfg_g = _make_dual_rgb_config(tmp_path / "global_only")
    cfg_g.hardware.peripherals = [p for p in cfg_g.hardware.peripherals if p.peripheral_id != "camera"]
    rt_g = RobotRuntime(cfg_g, root_dir=ROOT)
    await rt_g.start()
    try:
        global_calib, _, _, _, _, _ = _sample_calibrations()
        rt_g.world.set_calibration(
            version=global_calib.version,
            valid=True,
            hand_eye_mode="eye_to_hand",
            hand_eye_matrix_4x4=global_calib.hand_eye_matrix_4x4,
            intrinsics_k=global_calib.intrinsics_k,
            camera_id="desk_rgbd_camera",
        )
        snap_g = rt_g.hardware_profile.refresh_world_snapshot()
        assert snap_g.camera_topology.topology_id == "global_rgb_only"
        assert snap_g.camera_topology.task_capabilities["rgb_3d_triangulation"].status == "unsupported"
        assert snap_g.camera_topology.task_capabilities["mono_table_plane_projection"].status == "available"
        exposed_g = {
            s.name
            for s in rt_g.tool_registry.list_specs(
                enabled_only=True, mcp_only=True, visibility_policy="hide_not_installed"
            )
        }
        assert "vision_triangulate_rgb" not in exposed_g
    finally:
        await rt_g.stop()

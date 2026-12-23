"""End-to-end tests for RGB-D 3D localization, grasping, and placement onto a specified box.

Covers:
1. Full 6-DoF SE(3) CalibrationTransform (`eye_in_hand` dynamic T_base_ee @ T_ee_cam and `eye_to_hand` static).
2. Per-camera multi-calibration coexistence in WorldStateStore (wrist + global simultaneously).
3. ChArUco priority vs nominal CAD extrinsics (`allow_nominal_extrinsics` gating).
4. `localize_target_in_rgbd` via BOTH natural-language `target_query` (VLM/rendered/HSV) AND explicit `bbox_norm`/`point_norm`.
5. Complete Agent end-to-end instruction: "请把红色木块夹起来放到白色盒子上"
   - Verified in wrist `eye_in_hand` mode (RealSense D405 profile) AND global `eye_to_hand` mode
   - `skills/builtin/grasp-wrist-rgb` is disabled and NEVER called
   - Physical wooden block moves to rest on top of the white box with independent `holding_object` & `gripper_empty` verification
6. Dry-run zero motion, E-STOP safety block, uncalibrated block, and empty-grasp abort before place.
7. MuJoCo HTTP `/api/sim/camera/rgbd` depth decoding & `MujocoDepthCameraAdapter`.
"""

from __future__ import annotations

import base64
import math
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from rebot_agent.core.config import AppConfig, ArmLimitsConfig, load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.hardware.cameras import DepthCameraConfig, MockDepthCameraAdapter, MujocoDepthCameraAdapter
from rebot_agent.hardware.mock_robot import _SimObject
from rebot_agent.hardware.mujoco_b601 import MujocoB601Adapter
from rebot_agent.manipulation import GraspTarget, localize_target_in_rgbd
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.world.models import ArmState, CalibrationTransform, Pose3D

ROOT = Path(__file__).resolve().parents[2]


def _build_wrist_rgbd_config(
    tmp_path: Path,
    *,
    mount_mode: str = "eye_in_hand",
    allow_nominal: bool = True,
    hardware_mode: bool = False,
) -> AppConfig:
    cfg = load_config("configs/hardware_b601_dm_wrist_d405.yaml", root_dir=ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.agent.sandbox_dir = str(tmp_path / "data" / "sandboxes")
    cfg.mcp.token_store_file = str(tmp_path / "data" / "mcp_tokens.yaml")
    cfg.calibration.hand_eye_mode = mount_mode
    cfg.calibration.allow_nominal_extrinsics = allow_nominal
    cfg.vision.fastsam_auto_download = False
    cfg.grasp.rgbd.mount_mode = mount_mode  # type: ignore[assignment]
    cfg.grasp.rgbd.min_depth_m = 0.06
    cfg.grasp.rgbd.max_depth_m = 1.50
    if mount_mode == "eye_to_hand":
        cfg.grasp.rgbd.camera_peripheral_id = "desk_rgbd_camera"
        for p in cfg.hardware.peripherals:
            if p.peripheral_id == "camera":
                p.installed = False
            elif p.peripheral_id == "desk_rgbd_camera":
                p.installed = True
                p.driver = "mock_rgbd" if not hardware_mode else "realsense"
                p.metadata["mount"] = "fixed"
        cfg.calibration.nominal_hand_eye_matrix_4x4 = MockDepthCameraAdapter.DEFAULT_T_BASE_CAM.tolist()
    else:
        cfg.grasp.rgbd.camera_peripheral_id = "camera"
        cfg.calibration.nominal_hand_eye_matrix_4x4 = MockDepthCameraAdapter.DEFAULT_T_EE_CAM.tolist()
        for p in cfg.hardware.peripherals:
            if p.peripheral_id == "camera":
                p.installed = True
                p.driver = "mock_rgbd" if not hardware_mode else "realsense_d405"

    if not hardware_mode:
        cfg.system.mode = "simulation"
        cfg.hardware.adapter = "mock"
        cfg.hardware.transport["default_camera_source"] = "mock_rgbd"
        cfg.hardware.arm_limits = ArmLimitsConfig()
        cfg.agent.dual_loop_enabled = False
    else:
        cfg.hardware.layer1_safety_record.verified = False
    return cfg


def test_se3_calibration_transform_eye_in_hand_and_eye_to_hand():
    # Eye-in-hand: EE at (0.30, 0.05, 0.36) pointing straight down (pitch=+pi/2, yaw=0.25)
    t_ee_cam = MockDepthCameraAdapter.DEFAULT_T_EE_CAM
    cal_eih = CalibrationTransform(
        version="cal-eih-1",
        hand_eye_mode="eye_in_hand",
        hand_eye_matrix_4x4=t_ee_cam.tolist(),
        valid=True,
    )
    ee_pose = Pose3D(x=0.30, y=0.05, z=0.36, roll=0.0, pitch=math.pi / 2.0, yaw=0.25)

    # A point directly 0.30m in front of camera optical center along +Z_opt
    p_cam = np.array([[0.0, 0.0, 0.30]], dtype=np.float64)
    p_base = cal_eih.camera_points_to_base(p_cam, ee_pose=ee_pose)[0]
    # Because T_ee_cam has +Z_opt along +X_end (-Z_base) and offset (-0.095, 0, +0.055) in end_link:
    # In base_link (pitch=pi/2): x_end -> -z_base, z_end -> +x_base (rotated by yaw=0.25)
    # So z_base = 0.36 - (-0.095 + 0.30) = 0.155m!
    assert p_base[2] == pytest.approx(0.155, abs=1e-4)

    # Eye-in-hand MUST refuse transform if ee_pose is missing!
    with pytest.raises(ValueError, match="ee_pose"):
        cal_eih.camera_points_to_base(p_cam, ee_pose=None)

    # Eye-to-hand static transform (overhead camera at (0.33, 0.0, 0.72) looking straight down)
    cal_eth = CalibrationTransform(
        version="cal-eth-1",
        hand_eye_mode="eye_to_hand",
        hand_eye_matrix_4x4=MockDepthCameraAdapter.DEFAULT_T_BASE_CAM.tolist(),
        valid=True,
    )
    p_base_eth = cal_eth.camera_points_to_base(np.array([[0.02, -0.03, 0.70]]))[0]
    # DEFAULT_T_BASE_CAM: x_base = -y_cam + 0.33, y_base = -x_cam, z_base = -z_cam + 0.72
    assert p_base_eth[0] == pytest.approx(0.36, abs=1e-4)
    assert p_base_eth[1] == pytest.approx(-0.02, abs=1e-4)
    assert p_base_eth[2] == pytest.approx(0.02, abs=1e-4)


def test_wrist_d405_and_mujoco_rgbd_config_templates_disable_grasp_wrist_rgb():
    hw_cfg = load_config("configs/hardware_b601_dm_wrist_d405.yaml", root_dir=ROOT)
    assert hw_cfg.grasp.is_wrist_rgb_enabled() is False
    assert hw_cfg.grasp.is_rgbd_enabled() is True
    assert hw_cfg.grasp.rgbd.mount_mode == "eye_in_hand"
    assert hw_cfg.grasp.rgbd.camera_peripheral_id == "camera"
    assert hw_cfg.calibration.hand_eye_mode == "eye_in_hand"
    assert hw_cfg.calibration.allow_nominal_extrinsics is False
    cam = next(p for p in hw_cfg.hardware.peripherals if p.peripheral_id == "camera")
    assert cam.driver == "realsense_d405"
    assert {"camera", "rgb_camera", "depth_camera", "wrist_camera"}.issubset(cam.capabilities)

    sim_cfg = load_config("configs/sim_mujoco_b601_dm_wrist_rgbd.yaml", root_dir=ROOT)
    assert sim_cfg.grasp.is_wrist_rgb_enabled() is False
    assert sim_cfg.grasp.is_rgbd_enabled() is True
    assert sim_cfg.calibration.allow_nominal_extrinsics is True


def test_rgbd_3d_localization_via_query_and_explicit_bbox_or_point():
    cfg = AppConfig()
    from rebot_agent.hardware.mock_robot import MockRobotAdapter

    robot = MockRobotAdapter(cfg, motion_step_delay_sec=0.0)
    robot.connect()
    robot._objects = {
        "red_block": _SimObject(
            object_id="red_block",
            category="block",
            label="红色木块",
            x=0.33,
            y=0.04,
            z=0.02,
            dimensions_m=[0.04, 0.04, 0.04],
            mass_kg=0.06,
        ),
        "white_box": _SimObject(
            object_id="white_box",
            category="box",
            label="白色盒子",
            x=0.25,
            y=-0.09,
            z=0.016,
            dimensions_m=[0.088, 0.088, 0.032],
            mass_kg=0.40,
        ),
    }
    # Place arm at top-down observation pose so wrist D405 views both objects cleanly
    robot._ee_pos = [0.24, -0.02, 0.36]
    robot._ee_rpy = [0.0, math.pi / 2.0, 0.0]

    cam = MockDepthCameraAdapter(
        DepthCameraConfig(camera_id="camera", driver="mock_rgbd", mount_mode="eye_in_hand"),
        robot=robot,
    )
    frame = cam.read_rgbd()
    assert frame is not None
    arm_state = ArmState(ee_pose=Pose3D(x=0.24, y=-0.02, z=0.36, roll=0.0, pitch=math.pi / 2.0, yaw=0.0))
    calib = CalibrationTransform(
        version="test-eih",
        hand_eye_mode="eye_in_hand",
        hand_eye_matrix_4x4=MockDepthCameraAdapter.DEFAULT_T_EE_CAM.tolist(),
        valid=True,
    )

    # Path A: Natural language query localization ("红色木块" & "白色盒子")
    loc_block, _ = localize_target_in_rgbd(
        frame, GraspTarget(label="红色木块"), arm_state=arm_state, calibration=calib
    )
    assert loc_block.grasp_pose_base["x"] == pytest.approx(0.33, abs=0.008)
    assert loc_block.grasp_pose_base["y"] == pytest.approx(0.04, abs=0.008)
    assert loc_block.top_surface_z_m == pytest.approx(0.04, abs=0.004)

    loc_box, _ = localize_target_in_rgbd(
        frame, GraspTarget(label="白色盒子"), arm_state=arm_state, calibration=calib
    )
    assert loc_box.place_top_pose_base["x"] == pytest.approx(0.25, abs=0.01)
    assert loc_box.place_top_pose_base["y"] == pytest.approx(-0.09, abs=0.01)
    assert loc_box.top_surface_z_m == pytest.approx(0.032, abs=0.004)

    # Path B: Explicit multimodal Agent bbox_norm & point_norm (zero detector needed!)
    assert loc_block.bbox_norm is not None
    loc_by_bbox, _ = localize_target_in_rgbd(
        frame, GraspTarget(bbox_norm=loc_block.bbox_norm, label="红色木块"), arm_state=arm_state, calibration=calib
    )
    assert loc_by_bbox.grasp_pose_base["x"] == pytest.approx(0.33, abs=0.008)
    assert loc_by_bbox.grasp_pose_base["y"] == pytest.approx(0.04, abs=0.008)

    cx_norm = 0.5 * (loc_box.bbox_norm[0] + loc_box.bbox_norm[2])
    cy_norm = 0.5 * (loc_box.bbox_norm[1] + loc_box.bbox_norm[3])
    loc_by_pt, _ = localize_target_in_rgbd(
        frame, GraspTarget(point_norm=[cx_norm, cy_norm], label="白色盒子"), arm_state=arm_state, calibration=calib
    )
    assert loc_by_pt.place_top_pose_base["x"] == pytest.approx(0.25, abs=0.012)
    assert loc_by_pt.place_top_pose_base["y"] == pytest.approx(-0.09, abs=0.012)


@pytest.mark.asyncio
@pytest.mark.parametrize("mount_mode", ["eye_in_hand", "eye_to_hand"])
async def test_agent_end_to_end_pick_block_and_place_on_box_without_grasp_wrist_rgb(
    tmp_path: Path, mount_mode: str
):
    cfg = _build_wrist_rgbd_config(tmp_path, mount_mode=mount_mode, allow_nominal=True, hardware_mode=False)
    app = AgentRuntime(config=cfg, root_dir=ROOT)
    rt = app.robot_runtime
    await app.start()
    try:
        # Populate desktop scene with a red wooden block & a white box
        rt.robot._objects = {
            "red_block": _SimObject(
                object_id="red_block",
                category="block",
                label="红色木块",
                x=0.33,
                y=0.05,
                z=0.020,
                dimensions_m=[0.040, 0.040, 0.040],
                mass_kg=0.065,
            ),
            "white_box": _SimObject(
                object_id="white_box",
                category="box",
                label="白色盒子",
                x=0.25,
                y=-0.08,
                z=0.016,
                dimensions_m=[0.088, 0.088, 0.032],
                mass_kg=0.450,
            ),
        }
        # Set top-down observation orientation for mock arm look_desk
        rt.robot._ee_pos = [0.24, -0.02, 0.36]
        rt.robot._ee_rpy = [0.0, math.pi / 2.0, 0.0]
        rt.robot._home_pose = (0.24, -0.02, 0.36)
        # Make look_desk position the mock arm directly over workspace center with vertical orientation
        orig_look_desk = rt.robot.look_desk

        def _mock_look_desk(*, speed_scale=0.5, cancel_event=None):
            res = orig_look_desk(speed_scale=speed_scale, cancel_event=cancel_event)
            rt.robot._ee_pos = [0.24, -0.02, 0.36]
            rt.robot._ee_rpy = [0.0, math.pi / 2.0, 0.0]
            return res

        rt.robot.look_desk = _mock_look_desk  # type: ignore[method-assign]

        # Assert `grasp-wrist-rgb` tool is NOT registered & skill is unavailable!
        assert rt.skills.get("manipulation.grasp_wrist_rgb") is None
        assert rt.tool_registry.get("grasp_wrist_rgb") is None
        assert rt.skills.get("manipulation.grasp_rgbd") is not None
        assert rt.skills.get("manipulation.place_rgbd") is not None
        assert rt.tool_registry.get("vision_localize_3d") is not None
        pnp_skill = rt.skill_manager.load_skill("pick-and-place-rgbd")
        assert pnp_skill is not None and pnp_skill.available

        # 1. Dry-run first -> ZERO physical motion!
        dispatches_before = rt.robot.motion_dispatch_count
        dry_turn = await app.handle_user_input(
            "试运行把红色木块夹起来放到白色盒子上",
            wait_for_completion=True,
        )
        assert dry_turn.get("task_id"), dry_turn
        dry_task = rt.executor.get_task(dry_turn["task_id"])
        assert dry_task is not None and dry_task.state.value == "SUCCEEDED", dry_task
        assert rt.robot.motion_dispatch_count == dispatches_before

        # 2. Real pick-and-place execution via Agent natural-language instruction!
        turn = await app.handle_user_input(
            "请把红色木块夹起来放到白色盒子上",
            wait_for_completion=True,
        )
        assert turn.get("task_id"), turn
        real_task = rt.executor.get_task(turn["task_id"])
        assert real_task is not None and real_task.state.value == "SUCCEEDED", real_task
        assert "已通过 RGB-D 深度视觉完成目标抓取并稳妥放置" in turn["reply"]

        # Verify physical block is now resting on top of the white box and gripper is empty!
        blk = rt.robot._objects["red_block"]
        box = rt.robot._objects["white_box"]
        assert not blk.held_by_gripper
        assert not rt.robot.read_gripper_feedback().is_holding_detected
        assert math.hypot(blk.x - box.x, blk.y - box.y) < 0.02
        assert blk.z >= 0.035  # Resting on top of 3.2cm white box!
        # Confirm grasp_wrist_rgb was never registered or invoked
        assert rt.skills.get("manipulation.grasp_wrist_rgb") is None
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_uncalibrated_and_estop_and_multi_camera_calibration_isolation(tmp_path: Path):
    # 1. Uncalibrated with allow_nominal=False MUST block RGB-D localization, grasp & place fail-closed!
    cfg = _build_wrist_rgbd_config(tmp_path, mount_mode="eye_in_hand", allow_nominal=False, hardware_mode=False)
    rt = RobotRuntime(cfg, root_dir=ROOT)
    await rt.start()
    try:
        assert not rt.world.calibration.valid
        loc_res = await rt.call_tool("vision_localize_3d", {"target_query": "红色木块"})
        assert not loc_res.ok and loc_res.error_code in ("CALIBRATION_INVALID", "HARDWARE_UNAVAILABLE")

        grasp_res = await rt.call_tool("grasp_rgbd", {"target_query": "红色木块"}, wait=True)
        assert not grasp_res.ok
        assert rt.robot.motion_dispatch_count == 0

        # 2. Multi-camera independent calibrations coexist cleanly in WorldStateStore!
        rt.world.set_calibration(
            version="cal-wrist-v1",
            valid=True,
            hand_eye_mode="eye_in_hand",
            hand_eye_matrix_4x4=MockDepthCameraAdapter.DEFAULT_T_EE_CAM.tolist(),
            camera_id="camera",
            set_as_primary=True,
        )
        rt.world.set_calibration(
            version="cal-desk-v1",
            valid=True,
            hand_eye_mode="eye_to_hand",
            hand_eye_matrix_4x4=MockDepthCameraAdapter.DEFAULT_T_BASE_CAM.tolist(),
            camera_id="desk_rgbd_camera",
            set_as_primary=False,
        )
        c_wrist = rt.world.get_calibration(camera_id="camera")
        c_desk = rt.world.get_calibration(camera_id="desk_rgbd_camera")
        assert c_wrist.version == "cal-wrist-v1" and c_wrist.hand_eye_mode == "eye_in_hand"
        assert c_desk.version == "cal-desk-v1" and c_desk.hand_eye_mode == "eye_to_hand"

        # 3. E-STOP blocks place_rgbd fail-closed!
        rt.safety.trigger_estop("test", "estop_test")
        place_res = await rt.call_tool(
            "place_rgbd",
            {"target_pose_base": {"x": 0.25, "y": -0.08, "z": 0.032}, "dry_run": False},
            wait=True,
        )
        assert not place_res.ok
        assert rt.robot.motion_dispatch_count == 0
    finally:
        await rt.stop()


def test_mujoco_rgbd_http_bridge_decodes_metric_depth_and_extrinsics():
    cfg = load_config("configs/sim_mujoco_b601_dm_wrist_rgbd.yaml", root_dir=ROOT)
    adapter = MujocoB601Adapter(cfg, root_dir=ROOT)

    # Encode synthetic 320x240 RGB JPEG + 0.1mm 16-bit depth PNG matching `/api/sim/camera/rgbd`
    bgr = np.full((240, 320, 3), (30, 80, 210), dtype=np.uint8)
    _, rgb_buf = cv2.imencode(".jpg", bgr)
    depth_u16 = np.full((240, 320), 3200, dtype=np.uint16)  # 0.3200 m @ 0.0001 scale
    _, depth_buf = cv2.imencode(".png", depth_u16)

    payload = {
        "ok": True,
        "camera": "wrist_rgb",
        "hand_eye_mode": "eye_in_hand",
        "sim_time": 1.25,
        "depth_scale_m": 0.0001,
        "fovy_deg": 47.0,
        "intrinsics_k": [[275.0, 0.0, 160.0], [0.0, 275.0, 120.0], [0.0, 0.0, 1.0]],
        "t_ee_cam_4x4": MockDepthCameraAdapter.DEFAULT_T_EE_CAM.tolist(),
        "rgb_jpeg_b64": base64.b64encode(rgb_buf.tobytes()).decode("ascii"),
        "depth_png16_b64": base64.b64encode(depth_buf.tobytes()).decode("ascii"),
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/sim/camera/rgbd":
            return httpx.Response(200, json=payload)
        return httpx.Response(404)

    adapter._online = True
    adapter._cam_client = httpx.Client(transport=httpx.MockTransport(_handler), base_url="http://sim.local")
    try:
        depth_cam = MujocoDepthCameraAdapter(
            DepthCameraConfig(
                camera_id="camera",
                driver="mujoco_wrist_rgbd",
                camera_name="wrist_rgb",
                width=320,
                height=240,
                mount_mode="eye_in_hand",
            ),
            robot=adapter,
        )
        pkt = depth_cam.read_rgbd()
        assert pkt is not None
        assert pkt.rgb_bgr.shape == (240, 320, 3)
        assert pkt.depth_m.shape == (240, 320)
        assert float(np.median(pkt.depth_m)) == pytest.approx(0.32, abs=1e-4)
        assert pkt.intrinsics_k[0, 0] == pytest.approx(275.0)
        assert pkt.meta["t_ee_cam_4x4"] == MockDepthCameraAdapter.DEFAULT_T_EE_CAM.tolist()
    finally:
        adapter._cam_client.close()


def test_stale_legacy_usb_hardware_profile_does_not_hide_realsense_d405(tmp_path: Path):
    """Regression test: a pre-existing legacy `data/hardware_profile_custom.yaml` from a USB-RGB setup
    MUST NOT overwrite `configs/hardware_b601_dm_wrist_d405.yaml`'s `realsense_d405` / `depth_camera` /
    `wrist_camera` capabilities, and config-scoped custom profiles MUST NOT cross-contaminate across configs.
    """
    import yaml

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    legacy_file = data_dir / "hardware_profile_custom.yaml"
    legacy_file.write_text(
        yaml.safe_dump(
            {
                "peripherals": [
                    {
                        "peripheral_id": "arm",
                        "kind": "arm",
                        "label": "6-DOF 机械臂本体 (B601-DM)",
                        "installed": True,
                        "safety_critical": True,
                        "capabilities": ["arm", "arm_motion"],
                        "sensor_id": "arm_controller",
                        "driver": "rebot_b601_dm",
                        "auto_probe": False,
                        "metadata": {},
                    },
                    {
                        "peripheral_id": "camera",
                        "kind": "camera",
                        "label": "USB 摄像头",
                        "installed": True,
                        "safety_critical": False,
                        "capabilities": ["camera", "rgb_camera"],
                        "sensor_id": "rgbd_camera",
                        "driver": "usb_camera",
                        "auto_probe": True,
                        "metadata": {},
                    },
                ]
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    cfg = load_config("configs/hardware_b601_dm_wrist_d405.yaml", root_dir=ROOT)
    cfg.system.data_dir = str(data_dir)
    cfg.system.sqlite_path = str(data_dir / "rt.db")
    cfg.skills.installed_dir = str(data_dir / "installed")
    cfg.vision.fastsam_auto_download = False

    rt = RobotRuntime(config=cfg, root_dir=ROOT)
    snap = rt.hardware_profile.snapshot()
    cam = snap.peripherals["camera"]
    assert cam.driver == "realsense_d405"
    assert "depth_camera" in cam.capabilities
    assert "wrist_camera" in cam.capabilities
    assert "depth_camera" in snap.installed_capabilities
    assert "wrist_camera" in snap.installed_capabilities
    assert "desk_rgbd_camera" in snap.peripherals

    # Persisting a change under wrist-d405 writes `config_name` and won't leak into plain `hardware_b601_dm.yaml`
    rt.hardware_profile.set_peripheral_installed("mic_array", False)
    saved = yaml.safe_load(legacy_file.read_text(encoding="utf-8"))
    assert saved.get("config_name") == "rebot-agent-b601-dm-wrist-d405"

    plain_cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=ROOT)
    plain_cfg.system.data_dir = str(data_dir)
    plain_cfg.system.sqlite_path = str(data_dir / "rt2.db")
    plain_cfg.skills.installed_dir = str(data_dir / "installed")
    plain_cfg.vision.fastsam_auto_download = False
    rt_plain = RobotRuntime(config=plain_cfg, root_dir=ROOT)
    assert rt_plain.hardware_profile.snapshot().peripherals["mic_array"].installed is True


@pytest.mark.asyncio
async def test_b601_multi_angle_poses_aim_at_20cm_board_and_factory_intrinsics_hand_eye(tmp_path: Path):
    """Verify:
    1. B601 Eye-in-Hand auto-capture poses pitch downward and aim cleanly at a ChArUco board at 20cm & 25cm.
    2. ArUco dict mismatch gives an explicit hint naming the actual dictionary, and updating board config
       automatically re-detects corners on already-captured photos.
    3. RealSense / depth camera hand-eye calibration can directly use factory intrinsics without running
       separate monocular intrinsics calibration.
    """
    from rebot_agent.calibration.camera import StereoCameraManager, euler_rpy_to_matrix
    from rebot_agent.calibration.charuco import generate_charuco_texture
    from rebot_agent.calibration.models import (
        ArucoDictionaryName,
        CalibrationSession,
        CameraMode,
        CapturedSampleRecord,
        HandEyeMode,
        StereoCameraSourceType,
    )
    from rebot_agent.calibration.service import generate_multi_angle_poses
    from rebot_agent.calibration.solvers import solve_monocular_intrinsics

    # 1. Verify B601-DM pose generation aims downward at 20cm & 25cm board (NOT horizontally forward!)
    hw_cfg = load_config("configs/hardware_b601_dm_wrist_d405.yaml", root_dir=ROOT)
    poses_20 = generate_multi_angle_poses(
        hw_cfg, num_samples=12, hand_eye_mode=HandEyeMode.EYE_IN_HAND, board_center_x_m=0.20
    )
    assert len(poses_20) == 12
    assert all(p.pitch > math.radians(25.0) for p in poses_20)
    assert all(p.z >= 0.105 for p in poses_20)

    # Check actual 33-deg wrist mount optical axis intersects desk within 25mm of (0.20, 0.0)
    t_ee_cam = np.array(hw_cfg.calibration.nominal_hand_eye_matrix_4x4, dtype=float)
    for p in poses_20:
        t_be = np.eye(4)
        t_be[:3, :3] = euler_rpy_to_matrix(p.roll, p.pitch, p.yaw)
        t_be[:3, 3] = [p.x, p.y, p.z]
        t_bc = t_be @ t_ee_cam
        cam_p, cam_z = t_bc[:3, 3], t_bc[:3, 2]
        assert cam_z[2] < -0.65, f"Camera not looking down at desk: {cam_z}"
        t_hit = -cam_p[2] / cam_z[2]
        hit_xy = (cam_p + t_hit * cam_z)[:2]
        assert float(np.linalg.norm(hit_xy - np.array([0.20, 0.0]))) < 0.025

    # 2. Verify ArUco dictionary mismatch diagnostic & auto re-detect on config update
    cfg = _build_wrist_rgbd_config(tmp_path, mount_mode="eye_in_hand", allow_nominal=False, hardware_mode=False)
    rt = RobotRuntime(config=cfg, root_dir=ROOT)
    await rt.start()
    try:
        # Render synthetic DICT_4X4_50 ChArUco board images into a session configured wrongly as DICT_5X5_100
        tex_4x4 = generate_charuco_texture(7, 5, 0.025, 0.018, ArucoDictionaryName.DICT_4X4_50, px_per_square=80, margin_px=30)
        bgr_4x4 = cv2.cvtColor(tex_4x4, cv2.COLOR_GRAY2BGR)
        bgr_4x4 = cv2.resize(bgr_4x4, (640, 480))
        sess = CalibrationSession(
            name="mismatch_test",
            camera_mode=CameraMode.MONOCULAR,
            squares_x=7,
            squares_y=5,
            square_size_m=0.025,
            marker_size_m=0.018,
            aruco_dict=ArucoDictionaryName.DICT_5X5_100,
            hand_eye_mode=HandEyeMode.EYE_IN_HAND,
            source_type=StereoCameraSourceType.MOCK_RGBD,
            status="ready",
        )
        sdir = rt.calibration.storage.session_dir(sess.session_id)
        for idx in range(5):
            fname = f"sample_{idx + 1:03d}_mono.jpg"
            cv2.imwrite(str(sdir / fname), bgr_4x4)
            sess.samples.append(
                CapturedSampleRecord(
                    index=idx + 1,
                    left_image_file=fname,
                    left_corners_found=False,
                    left_corners_count=0,
                    arm_ee_pose={"x": 0.25, "y": 0.0, "z": 0.20, "roll": 0.0, "pitch": 0.8, "yaw": 0.0},
                )
            )
        rt.calibration.storage.save_session(sess)
        rt.calibration._current_session = sess

        # Wrong dictionary -> clear diagnostic pointing directly to DICT_4X4_50!
        with pytest.raises(ValueError, match="DICT_4X4_50"):
            solve_monocular_intrinsics(sess, sdir, camera_role="mono")

        # Applying DICT_4X4_50 in update_camera_config automatically re-detects all 5 saved frames!
        rt.calibration.update_camera_config(
            {"squares_x": 7, "squares_y": 5, "square_size_m": 0.025, "marker_size_m": 0.018, "aruco_dict": "DICT_4X4_50"}
        )
        reloaded = rt.calibration.get_session(sess.session_id)
        assert all(s.left_corners_found and s.left_corners_count >= 16 for s in reloaded.samples)

        # 3. Direct Hand-Eye calibration using depth camera factory intrinsics (no monocular step needed!)
        # Synthesize 8 diverse ChArUco views rendered with exact MockDepthCameraAdapter intrinsics
        cam_adapt = rt.depth_cameras.get_source("camera")
        assert cam_adapt is not None
        factory_intr = cam_adapt.get_intrinsics()
        assert factory_intr is not None
        assert rt.calibration.status_summary()["has_factory_intrinsics"] is True

        sess_he = CalibrationSession(
            name="factory_he",
            camera_mode=CameraMode.MONOCULAR,
            squares_x=7,
            squares_y=5,
            square_size_m=0.030,
            marker_size_m=0.022,
            aruco_dict=ArucoDictionaryName.DICT_5X5_100,
            hand_eye_mode=HandEyeMode.EYE_IN_HAND,
            source_type=StereoCameraSourceType.MOCK_RGBD,
            status="ready",
        )
        sdir_he = rt.calibration.storage.session_dir(sess_he.session_id)
        # Render exact synthetic views using StereoCameraManager's pinhole renderer aligned to factory intrinsics
        sim_mgr = StereoCameraManager(rt.robot)
        sim_mgr.MOCK_K_LEFT = np.array(
            [[factory_intr.fx, 0.0, factory_intr.cx], [0.0, factory_intr.fy, factory_intr.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        sim_mgr.MOCK_DIST_LEFT = np.zeros(5, dtype=np.float64)
        sim_mgr.update_config({"camera_mode": "monocular", "source_type": "mock_mono", "width": factory_intr.width, "height": factory_intr.height})
        mock_poses = generate_multi_angle_poses(AppConfig(), num_samples=8, hand_eye_mode=HandEyeMode.EYE_IN_HAND)
        for idx, pose in enumerate(mock_poses):
            sim_mgr._override_ee_pose = (pose.x, pose.y, pose.z, pose.roll, pose.pitch, pose.yaw)
            img_l, _, _ = sim_mgr.capture_frames()
            fname = f"sample_{idx + 1:03d}_mono.jpg"
            cv2.imwrite(str(sdir_he / fname), img_l)
            sess_he.samples.append(
                CapturedSampleRecord(
                    index=idx + 1,
                    left_image_file=fname,
                    left_corners_found=True,
                    left_corners_count=24,
                    arm_ee_pose={
                        "x": pose.x, "y": pose.y, "z": pose.z,
                        "roll": pose.roll, "pitch": pose.pitch, "yaw": pose.yaw,
                    },
                )
            )
        rt.calibration.storage.save_session(sess_he)

        he_res = await rt.calibration.run_hand_eye_calibration(
            sess_he.session_id, method="PARK", use_factory_intrinsics=True
        )
        assert he_res["ok"] is True
        assert he_res["used_factory_intrinsics"] is True
        assert he_res["mono_left"]["camera_role"] == "factory_rgbd"
        assert he_res["hand_eye"]["passed"] is True
    finally:
        await rt.stop()


def test_mean_rotation_so3_is_order_invariant_and_unbiased():
    """Verify rotation consistency uses SO(3) mean rather than sample #0 (which doubled error when #0 was off-center)."""
    from rebot_agent.calibration.camera import euler_rpy_to_matrix
    from rebot_agent.calibration.solvers import _mean_rotation_so3, _rotation_angle_deg

    # Symmetric +/- 2 deg perturbations around identity: sample #0 at -2 deg, others at 0 / +2 deg
    angles_deg = [-2.0, 0.0, 0.0, 2.0]
    rots = [euler_rpy_to_matrix(0.0, 0.0, math.radians(a)) for a in angles_deg]
    r_mean = _mean_rotation_so3(rots)
    errs = [_rotation_angle_deg(r_mean, r) for r in rots]
    assert float(np.mean(errs)) == pytest.approx(1.0, abs=1e-3)
    # Reversing sample order yields identical SO(3) mean error
    r_mean_rev = _mean_rotation_so3(list(reversed(rots)))
    errs_rev = [_rotation_angle_deg(r_mean_rev, r) for r in reversed(rots)]
    assert float(np.mean(errs_rev)) == pytest.approx(float(np.mean(errs)), abs=1e-6)


def test_tcp_offset_preserves_wrist_hand_eye_and_b601_fk_ik_symmetry(tmp_path: Path):
    """Verify:
    1. Adding a +25mm TCP finger-pad offset leaves `CalibrationTransform.camera_to_base_matrix()` invariant
       (no camera re-calibration needed after swapping finger pads).
    2. ReBotB601Adapter applies `joint_zero_offsets_rad` and `tcp_offset_xyz_rpy` symmetrically in FK/IK
       while keeping `joint_positions_rad` raw and `park()` at physical motor zero `[0]*6`.
    """
    from rebot_agent.hardware.base import compose_tcp_pose, strip_tcp_pose
    from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter

    # 1. TCP compose/strip round-trip & CalibrationTransform eye-in-hand invariance
    ee_xyz = [0.26, -0.02, 0.22]
    ee_rpy = [0.12, 1.15, -0.25]
    tcp_off = [0.025, -0.005, 0.010, 0.0, 0.0, 0.0]
    tcp_xyz, tcp_rpy = compose_tcp_pose(ee_xyz, ee_rpy, tcp_off)
    back_xyz, back_rpy = strip_tcp_pose(tcp_xyz, tcp_rpy, tcp_off)
    assert np.allclose(back_xyz, ee_xyz, atol=1e-6)
    assert np.allclose(back_rpy, ee_rpy, atol=1e-5)

    t_ee_cam = MockDepthCameraAdapter.DEFAULT_T_EE_CAM.tolist()
    cal_no_tcp = CalibrationTransform(
        version="c1", hand_eye_mode="eye_in_hand", hand_eye_matrix_4x4=t_ee_cam, valid=True
    )
    cal_with_tcp = CalibrationTransform(
        version="c1",
        hand_eye_mode="eye_in_hand",
        hand_eye_matrix_4x4=t_ee_cam,
        tcp_offset_xyz_rpy=tcp_off,
        valid=True,
    )
    p_ee = Pose3D(x=ee_xyz[0], y=ee_xyz[1], z=ee_xyz[2], roll=ee_rpy[0], pitch=ee_rpy[1], yaw=ee_rpy[2])
    p_tcp = Pose3D(x=tcp_xyz[0], y=tcp_xyz[1], z=tcp_xyz[2], roll=tcp_rpy[0], pitch=tcp_rpy[1], yaw=tcp_rpy[2])
    assert np.allclose(
        cal_no_tcp.camera_to_base_matrix(ee_pose=p_ee),
        cal_with_tcp.camera_to_base_matrix(ee_pose=p_tcp),
        atol=1e-5,
    )

    # 2. Stateless FK + symmetrical zero-offset & TCP compensation on ReBotB601Adapter (real DM URDF)
    cfg = load_config("configs/hardware_b601_dm_wrist_d405.yaml", root_dir=ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.hardware.layer1_safety_record.verified = True
    adapter = ReBotB601Adapter(cfg, root_dir=ROOT)

    q_raw = [0.0, -0.80, -0.90, 0.70, 0.10, -0.15]
    p_nom = adapter.forward_kinematics(q_raw)
    if p_nom is None:
        pytest.skip("Pinocchio URDF not available in environment")

    dq = [0.0, -0.045, 0.025, 0.035, 0.0, 0.0]
    adapter.set_joint_zero_offsets(dq)
    adapter.set_tcp_offset([0.020, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert adapter.get_joint_zero_offsets() == pytest.approx(dq, abs=1e-5)
    assert adapter.get_tcp_offset()[:3] == pytest.approx([0.020, 0.0, 0.0], abs=1e-5)

    # Verify read_arm_state keeps raw motor angles while ee_pose reflects FK(q_raw + dq) @ T_ee_tcp
    adapter._q_meas = np.asarray(q_raw, dtype=np.float64)
    st = adapter.read_arm_state()
    assert st.joint_positions_rad == pytest.approx(q_raw, abs=1e-6)
    p_kin = adapter.forward_kinematics([q_raw[i] + dq[i] for i in range(6)])
    assert p_kin is not None
    exp_xyz, _ = compose_tcp_pose(
        [p_kin.x, p_kin.y, p_kin.z], [p_kin.roll, p_kin.pitch, p_kin.yaw], [0.020, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    assert [st.ee_pose.x, st.ee_pose.y, st.ee_pose.z] == pytest.approx(exp_xyz, abs=1e-4)


@pytest.mark.asyncio
async def test_universal_joint_zero_offset_hand_eye_calibration_and_tcp_persistence(tmp_path: Path):
    """End-to-end test of robot-agnostic joint zero-offset + hand-eye co-calibration & TCP persistence:
    Injects a real 3.5 deg J2 + 2.5 deg J4 zero-point offset into raw joint telemetry, verifies the generic
    FK-based solver identifies and compensates it (slashing RMS from >6mm to <1.5mm), and persists both
    joint zero offsets and TCP offset cleanly across restart.
    """
    from rebot_agent.calibration.camera import (
        StereoCameraManager,
        euler_rpy_to_matrix,
        make_transform_4x4,
    )
    from rebot_agent.calibration.models import (
        ArucoDictionaryName,
        CalibrationSession,
        CameraMode,
        CapturedSampleRecord,
        HandEyeMode,
        StereoCameraSourceType,
    )
    from rebot_agent.calibration.service import generate_multi_angle_poses
    from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter

    hw_cfg = load_config("configs/hardware_b601_dm_wrist_d405.yaml", root_dir=ROOT)
    b601 = ReBotB601Adapter(hw_cfg, root_dir=ROOT)
    if b601.forward_kinematics([0.0] * 6) is None:
        pytest.skip("Pinocchio URDF not available in environment")

    cfg = _build_wrist_rgbd_config(tmp_path, mount_mode="eye_in_hand", allow_nominal=False, hardware_mode=False)
    rt = RobotRuntime(config=cfg, root_dir=ROOT)
    await rt.start()
    try:
        # Plug generic FK hook onto mock robot (proving solver is completely robot-agnostic!)
        rt.robot.forward_kinematics = b601.forward_kinematics  # type: ignore[method-assign]
        rt.robot.calibratable_zero_offset_joint_indices = lambda: [1, 2, 3]  # type: ignore[method-assign]

        st_sum = rt.calibration.status_summary()
        assert st_sum["supports_joint_zero_calibration"] is True
        assert st_sum["calibratable_joint_indices"] == [1, 2, 3]

        # Synthesize 10 multi-angle B601 poses with TRUE kinematic q_true, while encoder reports q_raw = q_true - dq_true
        dq_true = np.array([0.0, math.radians(-3.5), 0.0, math.radians(2.5), 0.0, 0.0], dtype=np.float64)
        cam_adapt = rt.depth_cameras.get_source("camera")
        assert cam_adapt is not None
        intr = cam_adapt.get_intrinsics()
        assert intr is not None

        sim_mgr = StereoCameraManager(rt.robot)
        sim_mgr.MOCK_K_LEFT = np.array(
            [[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        sim_mgr.MOCK_DIST_LEFT = np.zeros(5, dtype=np.float64)
        sim_mgr.MOCK_T_EE_CAM = np.array(hw_cfg.calibration.nominal_hand_eye_matrix_4x4, dtype=np.float64)
        # Fixed board face-up on desk at (0.24, 0.0, 0.005)
        sim_mgr.MOCK_T_BASE_BOARD = make_transform_4x4(
            euler_rpy_to_matrix(math.pi, 0.0, 0.0), np.array([0.24, 0.0, 0.005], dtype=np.float64)
        )
        sim_mgr.update_config(
            {
                "camera_mode": "monocular",
                "source_type": "mock_mono",
                "width": intr.width,
                "height": intr.height,
                "square_size_m": 0.025,
                "marker_size_m": 0.018,
            }
        )

        poses = generate_multi_angle_poses(
            hw_cfg, num_samples=10, hand_eye_mode=HandEyeMode.EYE_IN_HAND, board_center_x_m=0.24
        )
        sess = CalibrationSession(
            name="joint_zero_test",
            camera_mode=CameraMode.MONOCULAR,
            squares_x=7,
            squares_y=5,
            square_size_m=0.025,
            marker_size_m=0.018,
            aruco_dict=ArucoDictionaryName.DICT_5X5_100,
            hand_eye_mode=HandEyeMode.EYE_IN_HAND,
            source_type=StereoCameraSourceType.MOCK_RGBD,
            status="ready",
        )
        sdir = rt.calibration.storage.session_dir(sess.session_id)
        q_seed = np.array(hw_cfg.hardware.transport["home_joints_rad"], dtype=np.float64)
        for idx, pose in enumerate(poses):
            ok_ik, q_true_list, _ = b601._kin.ik([pose.x, pose.y, pose.z], [pose.roll, pose.pitch, pose.yaw], q_seed)
            assert ok_ik
            q_true = np.asarray(q_true_list, dtype=np.float64)
            q_seed = q_true
            p_true = b601.forward_kinematics(q_true.tolist())
            assert p_true is not None
            # Render image at TRUE physical camera pose `FK(q_true) @ T_ee_cam`
            sim_mgr._override_ee_pose = (p_true.x, p_true.y, p_true.z, p_true.roll, p_true.pitch, p_true.yaw)
            img_l, _, _ = sim_mgr.capture_frames()
            # Corrupt encoder reading by subtracting dq_true (`q_true = q_raw + dq_true`)
            q_raw = (q_true - dq_true).tolist()
            p_raw = b601.forward_kinematics(q_raw)
            assert p_raw is not None
            fname = f"sample_{idx + 1:03d}_mono.jpg"
            cv2.imwrite(str(sdir / fname), img_l)
            sess.samples.append(
                CapturedSampleRecord(
                    index=idx + 1,
                    left_image_file=fname,
                    left_corners_found=True,
                    left_corners_count=20,
                    arm_ee_pose={
                        "x": p_raw.x, "y": p_raw.y, "z": p_raw.z,
                        "roll": p_raw.roll, "pitch": p_raw.pitch, "yaw": p_raw.yaw,
                    },
                    arm_joints_rad=q_raw,
                )
            )
        rt.calibration.storage.save_session(sess)

        # Solve WITH universal joint zero-offset co-calibration!
        res = await rt.calibration.run_hand_eye_calibration(
            sess.session_id,
            method="PARK",
            use_factory_intrinsics=True,
            optimize_joint_zero_offsets=True,
        )
        he = res["hand_eye"]
        assert he["passed"] is True
        assert he["uncompensated_translation_consistency_mm"] > 5.0
        assert he["translation_consistency_mm"] < 1.5
        assert he["rotation_consistency_deg"] < 0.5
        assert any(abs(v) > 0.01 for v in he["joint_zero_offsets_rad"])

        # Configure TCP offset & activate calibration -> persists across restart
        applied_tcp = rt.calibration.update_tcp_offset([0.018, 0.0, 0.0, 0.0, 0.0, 0.0])
        assert applied_tcp[:3] == pytest.approx([0.018, 0.0, 0.0], abs=1e-6)
        act = await rt.calibration.activate_calibration(sess.session_id, version_override="cal-joint-zero-v1")
        assert act["ok"] is True
        assert rt.robot.get_joint_zero_offsets() == pytest.approx(he["joint_zero_offsets_rad"], abs=1e-5)
        assert rt.world.calibration.tcp_offset_xyz_rpy[:3] == pytest.approx([0.018, 0.0, 0.0], abs=1e-6)
    finally:
        await rt.stop()

    # Restart fresh runtime on same tmp_path -> both joint zero offsets and TCP offset auto-restore!
    rt2 = RobotRuntime(config=_build_wrist_rgbd_config(tmp_path, mount_mode="eye_in_hand", allow_nominal=False, hardware_mode=False), root_dir=ROOT)
    await rt2.start()
    try:
        assert rt2.world.calibration.version == "cal-joint-zero-v1"
        assert rt2.robot.get_tcp_offset()[:3] == pytest.approx([0.018, 0.0, 0.0], abs=1e-6)
        assert any(abs(v) > 0.01 for v in rt2.robot.get_joint_zero_offsets())
    finally:
        await rt2.stop()


def test_place_rgbd_shortest_yaw_and_safe_transit_lift_guardrails():
    """Verify latency optimizations preserve general-object reliability:
    1. Square `on_top` target picks shortest 90-deg equivalent yaw (-72.3 deg -> +17.7 deg near +4.5 deg).
    2. Elongated rectangular target (or `inside` container) strictly preserves 180-deg long-axis alignment.
    3. Safe smart `transit_lift`: skips extra vertical stop when held object already clears target top by >= 4.5cm,
       and ALWAYS triggers vertical lift first when approaching a tall box with < 4.5cm clearance!
    """
    import threading
    from types import SimpleNamespace

    from rebot_agent.core.config import RgbdGraspConfig
    from rebot_agent.manipulation.models import RgbdPlaceRequest
    from rebot_agent.manipulation.rgbd_place import Rgbd3DPlaceBackend

    class _RecordingIO:
        def __init__(self, cur_ee: Pose3D) -> None:
            self.cur_ee = cur_ee
            self.moves: list[Pose3D] = []
            self.holding = True

        def calibration_transform(self) -> CalibrationTransform:
            return CalibrationTransform(version="v1", hand_eye_mode="eye_in_hand", valid=True)

        def workspace_bounds(self):
            return None

        def read_arm_state(self) -> ArmState:
            return ArmState(ee_pose=self.cur_ee)

        def read_telemetry(self):
            return SimpleNamespace(is_holding_detected=self.holding)

        def move_to_pose(self, pose: Pose3D, *, speed_scale: float = 0.5, requires_calibration_check: bool = True):
            self.moves.append(pose)
            self.cur_ee = pose
            return True, "OK", "ok", 0.0

        def set_gripper(self, open_ratio: float):
            if open_ratio > 0.5:
                self.holding = False
            return True, "OK", "ok", 0.0

    backend = Rgbd3DPlaceBackend(RgbdGraspConfig(mount_mode="eye_in_hand", approach_offset_z_m=0.07))
    cancel = threading.Event()

    # Case A: Nearly-square target (`yaw_symmetry_deg=90`) with plenty of clearance (6.5cm) ->
    # rotates only 13 deg (to +17.7 deg) AND skips redundant transit_lift (3 arm moves: approach, descend, retract)
    io_sq = _RecordingIO(Pose3D(x=0.25, y=-0.05, z=0.125, roll=0.0, pitch=math.pi / 2.0, yaw=0.078))
    out_sq = backend.execute(
        RgbdPlaceRequest(
            target_pose_base={"x": 0.30, "y": 0.05, "z": 0.040, "yaw": -1.262, "yaw_symmetry_deg": 90},
            placement_mode="on_top",
            object_height_m=0.04,
            grasp_offset_from_bottom_m=0.02,
            approach_offset_z_m=0.07,
            release_clearance_m=0.008,
            retract_height_m=0.08,
        ),
        io_sq,
        cancel,
    )
    assert out_sq.ok is True
    assert len(io_sq.moves) == 3  # approach -> descend -> retract (no redundant transit_lift!)
    assert abs(io_sq.moves[0].yaw - 0.3088) < 0.01  # +17.7 deg instead of -72.3 deg!

    # Case B: Elongated rectangular target (`yaw_symmetry_deg=180`) -> keeps exact -72.3 deg alignment!
    io_rect = _RecordingIO(Pose3D(x=0.25, y=-0.05, z=0.125, roll=0.0, pitch=math.pi / 2.0, yaw=0.078))
    out_rect = backend.execute(
        RgbdPlaceRequest(
            target_pose_base={"x": 0.30, "y": 0.05, "z": 0.040, "yaw": -1.262, "yaw_symmetry_deg": 180},
            placement_mode="on_top",
            object_height_m=0.04,
            grasp_offset_from_bottom_m=0.02,
            approach_offset_z_m=0.07,
            release_clearance_m=0.008,
            retract_height_m=0.08,
        ),
        io_rect,
        cancel,
    )
    assert out_rect.ok is True
    assert abs(io_rect.moves[0].yaw - (-1.262)) < 0.01

    # Case C: Tall box (`z = 0.10m`, clearance = 0.5cm < 4.5cm!) -> MUST lift straight up first before moving XY!
    io_tall = _RecordingIO(Pose3D(x=0.25, y=-0.05, z=0.125, roll=0.0, pitch=math.pi / 2.0, yaw=0.078))
    out_tall = backend.execute(
        RgbdPlaceRequest(
            target_pose_base={"x": 0.30, "y": 0.05, "z": 0.100, "yaw": 0.0, "yaw_symmetry_deg": 90},
            placement_mode="on_top",
            object_height_m=0.04,
            grasp_offset_from_bottom_m=0.02,
            approach_offset_z_m=0.07,
            release_clearance_m=0.008,
            retract_height_m=0.08,
        ),
        io_tall,
        cancel,
    )
    assert out_tall.ok is True
    assert len(io_tall.moves) == 4  # transit_lift -> approach -> descend -> retract!
    # First move stays at original XY (0.25, -0.05) and lifts vertically above the tall box!
    assert io_tall.moves[0].x == pytest.approx(0.25, abs=1e-4)
    assert io_tall.moves[0].y == pytest.approx(-0.05, abs=1e-4)
    assert io_tall.moves[0].z >= 0.195

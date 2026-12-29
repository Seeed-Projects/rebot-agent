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
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.agent.sandbox_dir = str(tmp_path / "data" / "sandboxes")
    cfg.mcp.token_store_file = str(tmp_path / "data" / "mcp_tokens.yaml")
    cfg.calibration.hand_eye_mode = mount_mode
    cfg.calibration.allow_nominal_extrinsics = allow_nominal
    cfg.vision.fastsam_auto_download = False
    cfg.grasp.wrist_rgb_enabled = False
    cfg.grasp.preferred_strategy = "manipulation.grasp_rgbd"
    cfg.grasp.strategy_priority = ["manipulation.grasp_rgbd"]
    cfg.grasp.rgbd.enabled = True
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
                p.capabilities = ["camera", "rgb_camera", "depth_camera", "fixed_camera"]
                p.metadata["mount"] = "fixed"
        cfg.calibration.nominal_hand_eye_matrix_4x4 = MockDepthCameraAdapter.DEFAULT_T_BASE_CAM.tolist()
    else:
        cfg.grasp.rgbd.camera_peripheral_id = "camera"
        cfg.calibration.nominal_hand_eye_matrix_4x4 = MockDepthCameraAdapter.DEFAULT_T_EE_CAM.tolist()
        for p in cfg.hardware.peripherals:
            if p.peripheral_id == "camera":
                p.installed = True
                p.driver = "mock_rgbd" if not hardware_mode else "realsense_d405"
                p.capabilities = ["camera", "rgb_camera", "depth_camera", "wrist_camera"]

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


def test_unified_b601_dm_and_mujoco_configs_support_dynamic_rgbd_preset():
    hw_cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=ROOT)
    assert hw_cfg.calibration.hand_eye_mode == "eye_in_hand"
    assert hw_cfg.calibration.allow_nominal_extrinsics is False
    assert hw_cfg.calibration.nominal_hand_eye_matrix_4x4 is not None
    assert hw_cfg.grasp.rgbd.floor_z_m == pytest.approx(0.005)
    assert hw_cfg.grasp.strategy_priority == ["manipulation.grasp_rgbd", "manipulation.grasp_wrist_rgb"]

    sim_cfg = load_config("configs/sim_mujoco_b601_dm.yaml", root_dir=ROOT)
    assert sim_cfg.calibration.allow_nominal_extrinsics is True
    assert sim_cfg.grasp.rgbd.floor_z_m == pytest.approx(0.008)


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

        # Verify physical block is now resting on top of the white box, arm returned home & empty gripper gently closed!
        blk = rt.robot._objects["red_block"]
        box = rt.robot._objects["white_box"]
        assert not blk.held_by_gripper
        assert not rt.robot.read_gripper_feedback().is_holding_detected
        assert rt.robot.read_gripper_feedback().open_ratio == pytest.approx(0.20, abs=0.02)
        ee_end = rt.robot.read_arm_state().ee_pose
        assert abs(ee_end.x - rt.robot._home_pose[0]) < 0.01 and abs(ee_end.z - rt.robot._home_pose[2]) < 0.01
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
    cfg = load_config("configs/sim_mujoco_b601_dm.yaml", root_dir=ROOT)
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
    MUST NOT overwrite a wrist-D405 profile's `realsense_d405` / `depth_camera` / `wrist_camera`
    capabilities, and config-scoped custom profiles MUST NOT cross-contaminate across configs.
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

    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=ROOT)
    cfg.system.name = "rebot-agent-b601-dm-wrist-d405"
    cfg.system.data_dir = str(data_dir)
    cfg.system.sqlite_path = str(data_dir / "rt.db")
    cfg.skills.installed_dir = str(data_dir / "installed")
    cfg.vision.fastsam_auto_download = False
    for p in cfg.hardware.peripherals:
        if p.peripheral_id == "camera":
            p.driver = "realsense_d405"
            p.capabilities = ["camera", "rgb_camera", "depth_camera", "wrist_camera"]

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
    hw_cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=ROOT)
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
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=ROOT)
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

    hw_cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=ROOT)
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


def test_vertical_insert_and_stand_upright_reorientation():
    """Verify vertical placement (`insert_vertical` and `stand_upright`):
    1. Lifts to safe high altitude BEFORE rotating pitch 90 -> 0 so hanging tube tip never sweeps rack.
    2. Rotates wrist to horizontal (`pitch=0`, strict `require_orientation=True`), descends purely vertically,
       opens jaws, then backs out HORIZONTALLY along `-X_end` before lifting up (never snags tube cap!).
    3. Automatically searches sideways approach yaw when radial yaw=0 is unreachable at low Z, and
       fails cleanly with `IK_UNREACHABLE` when NO yaw is 6-DoF reachable.
    """
    import threading
    from types import SimpleNamespace

    from rebot_agent.core.config import RgbdGraspConfig
    from rebot_agent.manipulation.models import RgbdPlaceRequest
    from rebot_agent.manipulation.rgbd_place import Rgbd3DPlaceBackend

    class _VerticalRecordingIO:
        def __init__(self, cur_ee: Pose3D, reachable_fn=None) -> None:
            self.cur_ee = cur_ee
            self.moves: list[tuple[Pose3D, bool]] = []
            self.holding = True
            self._reachable_fn = reachable_fn

        def calibration_transform(self) -> CalibrationTransform:
            return CalibrationTransform(version="v1", hand_eye_mode="eye_in_hand", valid=True)

        def workspace_bounds(self):
            return None

        def read_arm_state(self) -> ArmState:
            return ArmState(ee_pose=self.cur_ee)

        def read_telemetry(self):
            return SimpleNamespace(is_holding_detected=self.holding)

        def check_pose_reachable(self, pose: Pose3D, *, require_orientation: bool = False) -> bool:
            if self._reachable_fn is None:
                return True
            return bool(self._reachable_fn(pose, require_orientation))

        def move_to_pose(
            self,
            pose: Pose3D,
            *,
            speed_scale: float = 0.5,
            requires_calibration_check: bool = True,
            require_orientation: bool = False,
        ):
            self.moves.append((pose, require_orientation))
            self.cur_ee = pose
            return True, "OK", "ok", 0.0

        def set_gripper(self, open_ratio: float):
            if open_ratio > 0.5:
                self.holding = False
            return True, "OK", "ok", 0.0

    backend = Rgbd3DPlaceBackend(RgbdGraspConfig(mount_mode="eye_in_hand", approach_offset_z_m=0.07))
    cancel = threading.Event()

    # Case 1: Centrifuge tube (11.5cm long, grasped near blue cap -> lower overhang 8.6cm)
    # inserted 3.5cm into orange rack hole (rim z = 0.080m)
    io_ins = _VerticalRecordingIO(Pose3D(x=0.225, y=0.0, z=0.135, roll=0.0, pitch=math.pi / 2.0, yaw=1.1))
    out_ins = backend.execute(
        RgbdPlaceRequest(
            target_pose_base={"x": 0.371, "y": 0.0185, "z": 0.080},
            placement_mode="insert_vertical",
            object_height_m=0.024,
            object_length_m=0.115,
            upright_lower_overhang_m=0.086,
            insert_depth_m=0.035,
            retreat_backoff_m=0.07,
        ),
        io_ins,
        cancel,
    )
    assert out_ins.ok is True
    assert out_ins.metadata["vertical_reorientation"] is True
    # Moves: transit_lift (pitch=pi/2) -> approach (pitch=0, strict) -> N Cartesian vertical descent waypoints
    # (each <= 2.0 cm to eliminate joint-space lateral bulge!) -> horizontal backoff -> final lift
    assert len(io_ins.moves) >= 7
    p_lift, _req_lift = io_ins.moves[0]
    p_app, req_app = io_ins.moves[1]
    desc_moves = io_ins.moves[2:-2]
    p_ins, req_ins = desc_moves[-1]
    p_back, _ = io_ins.moves[-2]
    p_up, _ = io_ins.moves[-1]
    assert p_lift.pitch == pytest.approx(math.pi / 2.0, abs=1e-3)
    assert p_lift.z >= 0.205  # Clears rack rim + lower overhang before flipping!
    assert req_app is True and p_app.pitch == pytest.approx(0.0, abs=1e-6) and p_app.roll == pytest.approx(0.0, abs=1e-6)
    assert req_ins is True and p_ins.pitch == pytest.approx(0.0, abs=1e-6)
    prev_z = p_app.z
    for wp, wp_req in desc_moves:
        assert wp_req is True
        assert wp.x == pytest.approx(p_app.x, abs=1e-5) and wp.y == pytest.approx(p_app.y, abs=1e-5)
        assert wp.pitch == pytest.approx(0.0, abs=1e-6) and wp.roll == pytest.approx(0.0, abs=1e-6)
        assert 0.0 < (prev_z - wp.z) <= 0.0205
        prev_z = wp.z
    assert p_ins.z == pytest.approx(0.080 + 0.086 - 0.035, abs=1e-4)  # 0.131m -> tip 3.5cm inside hole!
    # Horizontal backoff pulls straight back along -X_end by 7cm at same Z before lifting
    backoff_dist = math.hypot(p_back.x - p_ins.x, p_back.y - p_ins.y)
    assert backoff_dist == pytest.approx(0.07, abs=1e-3)
    assert p_back.z == pytest.approx(p_ins.z, abs=1e-4)
    assert p_up.z > p_back.z + 0.04

    # Case 2: stand_upright on desk (z=0.0) with flip_vertical_end=True -> roll=3.10, z = overhang + clearance
    io_up = _VerticalRecordingIO(Pose3D(x=0.25, y=0.0, z=0.14, roll=0.0, pitch=math.pi / 2.0, yaw=0.0))
    out_up = backend.execute(
        RgbdPlaceRequest(
            target_pose_base={"x": 0.38, "y": 0.0, "z": 0.0},
            placement_mode="stand_upright",
            object_length_m=0.12,
            release_clearance_m=0.006,
            flip_vertical_end=True,
        ),
        io_up,
        cancel,
    )
    assert out_up.ok is True
    assert out_up.placed_pose["pitch"] == pytest.approx(0.0, abs=1e-6)
    assert out_up.placed_pose["roll"] == pytest.approx(3.10, abs=1e-4)
    assert out_up.placed_pose["z"] == pytest.approx(0.066, abs=1e-4)

    # Case 3: Radial yaw=0 blocked at low Z, sideways yaw (+60 deg) succeeds!
    io_side = _VerticalRecordingIO(
        Pose3D(x=0.225, y=0.0, z=0.14, roll=0.0, pitch=math.pi / 2.0, yaw=0.0),
        reachable_fn=lambda p, req_o: (not req_o) or abs(p.yaw) >= math.radians(50.0),
    )
    out_side = backend.execute(
        RgbdPlaceRequest(
            target_pose_base={"x": 0.371, "y": 0.0, "z": 0.080},
            placement_mode="insert_vertical",
            object_length_m=0.115,
            insert_depth_m=0.035,
        ),
        io_side,
        cancel,
    )
    assert out_side.ok is True
    assert abs(out_side.placed_pose["yaw"]) >= math.radians(55.0)

    # Case 4: Unreachable at every yaw -> fails closed with IK_UNREACHABLE (never silently tilts!)
    io_fail = _VerticalRecordingIO(
        Pose3D(x=0.225, y=0.0, z=0.14, roll=0.0, pitch=math.pi / 2.0, yaw=0.0),
        reachable_fn=lambda p, req_o: not req_o,
    )
    out_fail = backend.execute(
        RgbdPlaceRequest(
            target_pose_base={"x": 0.20, "y": 0.0, "z": 0.02},
            placement_mode="insert_vertical",
            object_length_m=0.115,
        ),
        io_fail,
        cancel,
    )
    assert out_fail.ok is False
    assert out_fail.error_code == "IK_UNREACHABLE"
    assert len(io_fail.moves) == 0


def test_directed_axis_and_grasp_along_axis_ratio_for_tube():
    """Verify `top_end_point_norm` locks +Z_end toward the cap end and `grasp_along_axis_ratio`
    shifts grasp toward the cap while `Rgbd3DGraspBackend` preserves the directed yaw without flipping 180 deg.
    """
    import threading

    from rebot_agent.core.config import RgbdGraspConfig
    from rebot_agent.hardware.cameras.base import RgbdFramePacket
    from rebot_agent.manipulation.models import GraspTarget, RgbdGraspRequest
    from rebot_agent.manipulation.rgbd_grasp import Rgbd3DGraspBackend
    from rebot_agent.manipulation.rgbd_perception import localize_target_in_rgbd

    w, h = 320, 240
    fx = fy = 300.0
    cx, cy = 160.0, 120.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Fixed top-down camera at (0.30, 0.0, 0.40) looking straight down:
    # +X_cam -> +X_base, +Y_cam -> -Y_base, +Z_cam -> -Z_base
    T_base_cam = np.array(
        [
            [1.0, 0.0, 0.0, 0.30],
            [0.0, -1.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.40],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    calib = CalibrationTransform(
        version="test-v1",
        hand_eye_mode="eye_to_hand",
        hand_eye_matrix_4x4=T_base_cam.tolist(),
        valid=True,
    )

    # Render a horizontal 12cm tube lying along Y_base (x in [0.288, 0.312], y in [-0.06, +0.06], z = 0.025)
    rgb = np.full((h, w, 3), 40, dtype=np.uint8)
    depth = np.full((h, w), 0.40, dtype=np.float32)  # desk at z=0
    # Tube pixel region: x_c in [-0.012, 0.012] -> u in [150, 170]; y_c in [-0.06, 0.06] -> v in [72, 168]
    # Note: +Y_cam = -Y_base, so v=75 is Y_base=+0.056 (top-of-image), v=165 is Y_base=-0.056 (bottom-of-image)
    depth[72:168, 150:170] = 0.375  # z = 0.40 - 0.375 = 0.025m
    rgb[72:168, 150:170] = (200, 180, 60)
    frame = RgbdFramePacket(
        rgb_bgr=rgb,
        depth_m=depth,
        intrinsics_k=K,
        dist_coeffs=np.zeros(5),
        timestamp_monotonic=1.0,
        camera_frame="camera_color_optical_frame",
    )
    bbox = [146 / w, 68 / h, 174 / w, 172 / h]
    arm_state = ArmState(ee_pose=Pose3D(x=0.25, y=0.0, z=0.20, roll=0.0, pitch=math.pi / 2.0, yaw=0.0))

    # Cap at +Y_base (v=75/240 -> 0.31) with ratio=+0.25 -> +Z_end = (0, +1, 0), yaw = +pi/2, grasp_y > 0.02
    loc_pos, _ = localize_target_in_rgbd(
        frame,
        GraspTarget(bbox_norm=bbox, top_end_point_norm=[160 / w, 75 / h], grasp_along_axis_ratio=0.25, label="离心管"),
        arm_state=arm_state,
        calibration=calib,
    )
    assert loc_pos.directed_axis is True
    assert math.cos(loc_pos.yaw_rad) == pytest.approx(0.0, abs=0.1)
    assert math.sin(loc_pos.yaw_rad) > 0.95  # +Z_end strictly toward +Y_base!
    assert loc_pos.grasp_pose_base["y"] > 0.020  # Shifted toward the +Y cap!
    assert loc_pos.upright_lower_overhang_m == pytest.approx(0.75 * loc_pos.length_m, abs=0.002)
    assert loc_pos.upright_lower_overhang_m > 0.060

    # Cap at -Y_base (v=165/240 -> 0.69) -> +Z_end strictly toward -Y_base (yaw = -pi/2), grasp_y < -0.02
    loc_neg, _ = localize_target_in_rgbd(
        frame,
        GraspTarget(bbox_norm=bbox, top_end_point_norm=[160 / w, 165 / h], grasp_along_axis_ratio=0.25, label="离心管"),
        arm_state=arm_state,
        calibration=calib,
    )
    assert loc_neg.directed_axis is True
    assert math.sin(loc_neg.yaw_rad) < -0.95  # +Z_end strictly toward -Y_base!
    assert loc_neg.grasp_pose_base["y"] < -0.020

    # Rgbd3DGraspBackend dry_run MUST NOT flip directed yaw by 180 deg even when cur_ee.yaw is opposite!
    class _DryIO:
        def calibration_transform(self):
            return calib

        def workspace_bounds(self):
            return None

        def read_arm_state(self):
            return ArmState(ee_pose=Pose3D(x=0.25, y=0.0, z=0.20, roll=0.0, pitch=math.pi / 2.0, yaw=-math.pi / 2.0))

    grasp_backend = Rgbd3DGraspBackend(RgbdGraspConfig(mount_mode="eye_to_hand"))
    out_g = grasp_backend.execute(
        RgbdGraspRequest(
            target=GraspTarget(label="离心管"),
            target_pose_base=loc_pos.grasp_pose_base,
            dry_run=True,
        ),
        _DryIO(),
        threading.Event(),
    )
    assert out_g.ok is True
    assert out_g.metadata["directed_axis"] is True
    assert math.sin(out_g.metadata["grasp_pose_base"]["yaw"]) > 0.95  # Kept +pi/2 instead of flipping to -pi/2!

    # Regression for task_3caa8a3735: LLM manually copies xyz/rpy dict WITHOUT `directed_axis` key,
    # while passing `top_end_point_norm` / `grasp_along_axis_ratio` -> MUST STILL preserve directed yaw!
    stripped_pose = {k: loc_pos.grasp_pose_base[k] for k in ("x", "y", "z", "roll", "pitch", "yaw")}
    out_g2 = grasp_backend.execute(
        RgbdGraspRequest(
            target=GraspTarget(
                label="离心管",
                top_end_point_norm=[160 / w, 75 / h],
                grasp_along_axis_ratio=0.25,
            ),
            target_pose_base=stripped_pose,
            dry_run=True,
        ),
        _DryIO(),
        threading.Event(),
    )
    assert out_g2.ok is True
    assert out_g2.metadata["directed_axis"] is True
    assert math.sin(out_g2.metadata["grasp_pose_base"]["yaw"]) > 0.95  # Never flipped 180 deg!

    # Regression for sub_cce272d765 (task_886f4005fb):
    # 1. At B601 `look_desk`, pitch crosses 90 deg -> gimbal-locked Euler `(roll=-3.122, pitch=1.503, yaw=-3.123)`
    #    whose true physical `+Z_end` heading is `0.0 rad`, NOT `-3.123 rad`!
    # 2. Even if LLM strips BOTH `directed_axis` AND `top_end_point_norm` and passes ONLY `{x,y,z,roll,pitch,yaw}`,
    #    `Rgbd3DGraspBackend` MUST preserve explicit `yaw=+0.4637` verbatim (never flipping to `-2.6779`)!
    class _GimbalLockLookDeskIO:
        def calibration_transform(self):
            return calib

        def workspace_bounds(self):
            return None

        def read_arm_state(self):
            return ArmState(
                ee_pose=Pose3D(
                    x=0.247, y=0.0, z=0.163, roll=-3.122248, pitch=1.502700, yaw=-3.122869
                )
            )

    from rebot_agent.manipulation.rgbd_grasp import _ee_top_down_heading_yaw

    assert abs(_ee_top_down_heading_yaw(_GimbalLockLookDeskIO().read_arm_state().ee_pose)) < 0.02
    out_g3 = grasp_backend.execute(
        RgbdGraspRequest(
            target=GraspTarget(label="离心管"),
            target_pose_base={
                "x": 0.27516,
                "y": 0.04643,
                "z": 0.01616,
                "roll": 0.0,
                "pitch": 1.570796,
                "yaw": 0.463715,
            },
            dry_run=True,
        ),
        _GimbalLockLookDeskIO(),
        threading.Event(),
    )
    assert out_g3.ok is True
    assert out_g3.metadata["grasp_pose_base"]["yaw"] == pytest.approx(0.463715, abs=1e-4)


def test_b601_kinematics_multiseed_strict_6dof_vertical_insertion():
    """Verify B601Kinematics multi-seed 6-DoF IK on real ReBot_Arm_DM.urdf for vertical insertion:
    - Reaches horizontal side-hold (`pitch=0`) at rack hole for both `roll=0` and `roll=3.10` from `look_desk` seed.
    - Reaches low insertion height (`z=0.10m`) with sideways approach yaw (`+60 deg`).
    - Rejects unreachable orientation cleanly when `require_orientation=True` instead of silently tilting.
    """
    from pathlib import Path

    from rebot_agent.hardware.kinematics import B601Kinematics
    from rebot_agent.vision.kinematics import rpy_to_matrix

    urdf = Path("third_party/reBotArm_control_py/urdf/DM/urdf/ReBot_Arm_DM.urdf")
    if not urdf.is_file():
        pytest.skip("ReBot_Arm_DM.urdf submodule not present")
    kin = B601Kinematics(urdf, ee_frame="end_link", dof=6)
    q_look = [0.0, -1.55, -1.45, 1.47, 0.0, 0.0]

    # 1. Straight radial vertical insertion at z=0.15m for both roll=0 (+Z up) and roll=3.10 (+Z down)
    yaw_rad = math.atan2(0.0185, 0.371)
    for roll_val, expected_z_sign in ((0.0, +1.0), (3.10, -1.0)):
        ok, q_sol, _ = kin.ik([0.371, 0.0185, 0.15], [roll_val, 0.0, yaw_rad], q_look, require_orientation=True)
        assert ok is True
        fk_xyz, fk_rpy = kin.fk(q_sol)
        assert np.linalg.norm(np.array(fk_xyz) - np.array([0.371, 0.0185, 0.15])) < 0.005
        R_fk = rpy_to_matrix(fk_rpy)
        assert R_fk[2, 2] * expected_z_sign > 0.99

    # 2. Low vertical insertion z=0.10m using sideways wrist yaw (+60 deg)
    ok_low, q_low, _ = kin.ik(
        [0.371, 0.0185, 0.10], [0.0, 0.0, yaw_rad + math.radians(60.0)], q_look, require_orientation=True
    )
    assert ok_low is True
    fk_xyz_low, fk_rpy_low = kin.fk(q_low)
    assert np.linalg.norm(np.array(fk_xyz_low) - np.array([0.371, 0.0185, 0.10])) < 0.005
    assert rpy_to_matrix(fk_rpy_low)[2, 2] > 0.99

    # 3. Unreachable close-to-base low horizontal pose MUST fail closed under require_orientation=True
    ok_bad, _, _ = kin.ik([0.22, 0.0, 0.08], [0.0, 0.0, 0.0], q_look, require_orientation=True)
    assert ok_bad is False


def test_place_rgbd_intent_parses_vertical_insertion_and_upright():
    from rebot_agent.tools.builtin.place_rgbd.intent import _parse_pick_and_place

    p_ins = _parse_pick_and_place("把蓝盖离心管垂直插入橙色管架孔里")
    assert p_ins is not None
    assert p_ins[0] == "蓝盖离心管"
    assert p_ins[1] == "橙色管架"
    assert p_ins[2] == "insert_vertical"

    p_up = _parse_pick_and_place("把绿色水笔竖直放到白色盒子上面")
    assert p_up is not None
    assert p_up[2] == "stand_upright"


def test_recessed_hole_cavity_rim_height_detection():
    """Regression for sub_628a1aecf2:
    When FastSAM segments ONLY the recessed inner pit of a tube-rack hole (z ~ 2.0cm) while the
    surrounding orange rack rim sits at z = 7.8cm, `localize_target_in_rgbd` MUST:
    1. Automatically detect `is_cavity=True` from the enclosing rim collar, keep dead-center hole XY,
       and report `place_top_pose_base.z ~= 0.078m` (rim height, NOT 2.0cm pit bottom!).
    2. NOT falsely trigger `is_cavity=True` for a solid 3cm wooden block sitting right next to an 8cm box!
    """
    from types import SimpleNamespace

    from rebot_agent.hardware.cameras.base import RgbdFramePacket
    from rebot_agent.manipulation.models import GraspTarget
    from rebot_agent.manipulation.rgbd_perception import localize_target_in_rgbd

    w, h = 320, 240
    fx = fy = 300.0
    cx, cy = 160.0, 120.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_base_cam = np.array(
        [
            [1.0, 0.0, 0.0, 0.35],
            [0.0, -1.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.40],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    calib = CalibrationTransform(
        version="test-v1",
        hand_eye_mode="eye_to_hand",
        hand_eye_matrix_4x4=T_base_cam.tolist(),
        valid=True,
    )
    arm_state = ArmState(ee_pose=Pose3D(x=0.25, y=0.0, z=0.20, roll=0.0, pitch=math.pi / 2.0, yaw=0.0))

    # Case 1: Tube-rack block (z=0.078m -> d=0.322m) with circular recessed hole pit (z=0.020m -> d=0.380m)
    rgb = np.full((h, w, 3), 40, dtype=np.uint8)
    depth = np.full((h, w), 0.40, dtype=np.float32)  # desk z=0
    depth[70:170, 110:210] = 0.322  # orange rack top z = 0.078m
    yy, xx = np.ogrid[:h, :w]
    hole_mask = (xx - 160) ** 2 + (yy - 120) ** 2 <= 16**2
    depth[hole_mask] = 0.380  # recessed hole pit z = 0.020m
    frame = RgbdFramePacket(
        rgb_bgr=rgb,
        depth_m=depth,
        intrinsics_k=K,
        dist_coeffs=np.zeros(5),
        timestamp_monotonic=1.0,
        camera_frame="camera_color_optical_frame",
    )

    class _PitFastSAM:
        def segment(self, _img, **_kw):
            return SimpleNamespace(ok=True), [hole_mask]

    loc_hole, _ = localize_target_in_rgbd(
        frame,
        GraspTarget(bbox_norm=[140 / w, 100 / h, 180 / w, 140 / h], label="管架空孔"),
        arm_state=arm_state,
        calibration=calib,
        segmenter=_PitFastSAM(),
    )
    assert loc_hole.is_cavity is True
    assert loc_hole.place_top_pose_base["is_cavity"] is True
    assert loc_hole.place_top_pose_base["z"] == pytest.approx(0.078, abs=0.004)
    assert loc_hole.top_surface_z_m == pytest.approx(0.078, abs=0.004)
    assert loc_hole.cavity_bottom_z_m == pytest.approx(0.020, abs=0.004)
    assert loc_hole.place_top_pose_base["x"] == pytest.approx(0.35, abs=0.005)
    assert loc_hole.place_top_pose_base["y"] == pytest.approx(0.0, abs=0.005)

    # Case 2: Solid 3cm block sitting right next to an 8cm tall box on its right -> MUST NOT trigger is_cavity!
    depth2 = np.full((h, w), 0.40, dtype=np.float32)  # desk z=0
    block_mask = np.zeros((h, w), dtype=bool)
    block_mask[105:135, 145:175] = True
    depth2[block_mask] = 0.370  # 3cm block
    depth2[90:150, 177:230] = 0.320  # 8cm tall box touching right side
    frame2 = RgbdFramePacket(
        rgb_bgr=rgb,
        depth_m=depth2,
        intrinsics_k=K,
        dist_coeffs=np.zeros(5),
        timestamp_monotonic=1.0,
        camera_frame="camera_color_optical_frame",
    )

    class _BlockFastSAM:
        def segment(self, _img, **_kw):
            return SimpleNamespace(ok=True), [block_mask]

    loc_blk, _ = localize_target_in_rgbd(
        frame2,
        GraspTarget(bbox_norm=[142 / w, 102 / h, 178 / w, 138 / h], label="绿色木块"),
        arm_state=arm_state,
        calibration=calib,
        segmenter=_BlockFastSAM(),
    )
    assert loc_blk.is_cavity is False
    assert loc_blk.place_top_pose_base["z"] == pytest.approx(0.030, abs=0.004)


def test_thin_pen_grasp_descends_below_workspace_z_min_to_floor_z_safely(tmp_path: Path):
    """Low-profile items like a ~10mm pen must descend to `grasp.rgbd.floor_z_m` (e.g. 5mm) instead
    of being clamped up to general `workspace.safe_workspace_bounds.z_min` (20mm), while plain
    `arm_control` poses without `allow_grasp_floor_z` and poses below `floor_z_m` stay blocked.
    """
    import threading
    import time

    from rebot_agent.core.config import AppConfig, RgbdGraspConfig
    from rebot_agent.hardware.base import MotionCommand, MotionCommandType
    from rebot_agent.manipulation.models import RgbdGraspRequest
    from rebot_agent.manipulation.rgbd_grasp import Rgbd3DGraspBackend, _clamp_pose_to_workspace
    from rebot_agent.safety.motion_guard import MotionGuard
    from rebot_agent.safety.states import SafetyState
    from rebot_agent.world.models import WorldSnapshot

    cfg = AppConfig()
    cfg.system.mode = "simulation"
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.workspace.safe_workspace_bounds.z_min = 0.020
    cfg.grasp.rgbd = RgbdGraspConfig(enabled=True, floor_z_m=0.005)

    guard = MotionGuard(cfg)
    snap = WorldSnapshot(
        arm=ArmState(sampled_at=time.monotonic()),
        calibration_valid=True,
        calibration_version="d405",
    )

    # 1. _clamp_pose_to_workspace respects floor_z_m (5mm) instead of lifting a 10mm pen grasp to 20mm
    pen_pose = Pose3D(
        x=0.205, y=0.023, z=0.008, roll=0.0, pitch=math.pi / 2.0, yaw=0.0,
        source="rgbd_camera", calibration_version="d405",
    )
    clamped = _clamp_pose_to_workspace(pen_pose, cfg.workspace.safe_workspace_bounds, floor_z_m=0.005)
    assert clamped.z == pytest.approx(0.008, abs=1e-5)

    too_low = pen_pose.model_copy(update={"z": 0.001})
    assert _clamp_pose_to_workspace(too_low, cfg.workspace.safe_workspace_bounds, floor_z_m=0.005).z == pytest.approx(0.005, abs=1e-5)

    # 2. MotionGuard allows calibrated rgbd_grasp / rgbd_place descent down to floor_z_m (5mm)
    cmd_grasp = MotionCommand(
        command_type=MotionCommandType.MOVE_POSE,
        target_pose=pen_pose,
        requires_calibration_check=True,
        metadata={"source": "rgbd_grasp", "allow_grasp_floor_z": True},
    )
    assert (
        guard.validate(
            cmd_grasp,
            safety_state=SafetyState.SAFE_IDLE,
            world=snap,
            monitor_heartbeat_age_sec=0.05,
            motion_blocked=False,
        ).allowed
        is True
    )

    # 3. MotionGuard STILL rejects below floor_z_m (e.g. 2mm < 5mm)
    cmd_below_floor = MotionCommand(
        command_type=MotionCommandType.MOVE_POSE,
        target_pose=pen_pose.model_copy(update={"z": 0.002}),
        requires_calibration_check=True,
        metadata={"source": "rgbd_grasp", "allow_grasp_floor_z": True},
    )
    assert (
        guard.validate(
            cmd_below_floor,
            safety_state=SafetyState.SAFE_IDLE,
            world=snap,
            monitor_heartbeat_age_sec=0.05,
            motion_blocked=False,
        ).allowed
        is False
    )

    # 4. Plain arm_control MOVE_POSE (no allow_grasp_floor_z) STILL enforces z_min = 20mm
    cmd_plain = MotionCommand(
        command_type=MotionCommandType.MOVE_POSE,
        target_pose=pen_pose.model_copy(update={"source": "arm_control"}),
        metadata={"source": "arm_control"},
    )
    assert (
        guard.validate(
            cmd_plain,
            safety_state=SafetyState.SAFE_IDLE,
            world=snap,
            monitor_heartbeat_age_sec=0.05,
            motion_blocked=False,
        ).allowed
        is False
    )

    # 5. Rgbd3DGraspBackend dry_run keeps z=0.01016m (not clamped to 0.020m!)
    calib = CalibrationTransform(valid=True, version="d405", hand_eye_mode="eye_in_hand")
    backend = Rgbd3DGraspBackend(cfg.grasp.rgbd)

    class _BoundsIO:
        mount_mode = "eye_in_hand"
        camera_id = "camera"

        def calibration_transform(self):
            return calib

        def workspace_bounds(self):
            return cfg.workspace.safe_workspace_bounds

        def read_arm_state(self):
            return ArmState(ee_pose=Pose3D(x=0.24, y=0.0, z=0.16, roll=0.0, pitch=math.pi / 2.0, yaw=0.0))

    out = backend.execute(
        RgbdGraspRequest(
            target=GraspTarget(label="中性笔"),
            target_pose_base={"x": 0.18741, "y": -0.00925, "z": 0.01016, "roll": 0.0, "pitch": math.pi / 2.0, "yaw": -2.068},
            dry_run=True,
        ),
        _BoundsIO(),
        threading.Event(),
    )
    assert out.ok is True
    assert out.metadata["grasp_pose_base"]["z"] == pytest.approx(0.01016, abs=1e-4)


def test_single_wrist_refine_reprojects_3d_instead_of_reusing_stale_bbox():
    """Regression for single-wrist `refine_at_approach=True` with explicit `bbox_norm`:
    1. After moving from `look_desk` to `approach_pose`, the old `bbox_norm` points at shifted pixels
       (empty desk!). Refinement MUST reproject the 3D target into the moved wrist frame instead of
       reusing the stale `bbox_norm`, and on ultra-thin pens without elevated depth contrast must
       keep the accurate initial FastSAM/bbox pose rather than drifting onto empty desk.
    2. When `grasp_along_axis_ratio != 0`, hover refinement MUST NOT re-center onto the object center
       and undo the caller's intentional off-center offset.
    """
    import threading
    import time
    from types import SimpleNamespace

    from rebot_agent.core.config import BoundingBox3D, RgbdGraspConfig
    from rebot_agent.hardware.cameras.base import RgbdFramePacket
    from rebot_agent.manipulation.models import RgbdGraspRequest
    from rebot_agent.manipulation.rgbd_grasp import Rgbd3DGraspBackend

    w, h = 320, 240
    K = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Eye-in-hand camera directly below EE optical axis pointing straight along +X_ee (down when pitch=+pi/2)
    # T_ee_cam: X_cam = +Y_ee, Y_cam = -Z_ee, Z_cam = +X_ee (zero translation for clean analytical projection)
    t_ee_cam = [
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    calib = CalibrationTransform(
        valid=True,
        version="d405",
        hand_eye_mode="eye_in_hand",
        hand_eye_matrix_4x4=t_ee_cam,
    )
    rgb = np.full((h, w, 3), 40, dtype=np.uint8)
    bounds = BoundingBox3D(x_min=0.10, x_max=0.55, y_min=-0.35, y_max=0.35, z_min=0.02, z_max=0.55)

    # Initial look_desk at (0.24, 0.0, 0.30); thin 10mm pen at (0.20, 0.02, z=0..0.010)
    # At ee=(0.24, 0.0, 0.30), pitch=+pi/2, yaw=0:
    #   R_base_ee: X_ee=(0,0,-1), Y_ee=(0,1,0), Z_ee=(1,0,0)
    #   R_base_cam = R_base_ee @ R_ee_cam: X_cam=(0,1,0), Y_cam=(-1,0,0), Z_cam=(0,0,-1)
    #   So u = 160 + 300 * (y - ee_y) / (ee_z - z), v = 120 - 300 * (x - ee_x) / (ee_z - z)
    def _render_pen_frame(ee: Pose3D, *, pen_xy=(0.20, 0.02), pen_z=0.010) -> RgbdFramePacket:
        depth = np.full((h, w), max(0.06, ee.z), dtype=np.float32)  # flat desk at z=0
        # Project pen rectangle (length 12cm along X, width 1cm along Y) into current camera frame
        t_bc = calib.camera_to_base_matrix(ee_pose=ee)
        r_bc, p_bc = t_bc[:3, :3], t_bc[:3, 3]
        for dx in np.linspace(-0.06, 0.06, 49):
            for dy in np.linspace(-0.005, 0.005, 7):
                pt_b = np.array([pen_xy[0] + dx, pen_xy[1] + dy, pen_z], dtype=np.float64)
                pt_c = r_bc.T @ (pt_b - p_bc)
                if pt_c[2] <= 0.05:
                    continue
                u = int(round(K[0, 0] * pt_c[0] / pt_c[2] + K[0, 2]))
                v = int(round(K[1, 1] * pt_c[1] / pt_c[2] + K[1, 2]))
                if 1 <= u < w - 1 and 1 <= v < h - 1:
                    depth[v - 1 : v + 2, u - 1 : u + 2] = float(pt_c[2])
        return RgbdFramePacket(
            rgb_bgr=rgb,
            depth_m=depth,
            intrinsics_k=K,
            dist_coeffs=np.zeros(5),
            timestamp_monotonic=time.monotonic(),
            camera_frame="camera_color_optical_frame",
            meta={"min_depth_m": 0.05, "max_depth_m": 0.60},
        )

    class _SimWristIO:
        mount_mode = "eye_in_hand"
        camera_id = "camera"

        def __init__(self) -> None:
            self.ee = Pose3D(x=0.24, y=0.0, z=0.30, roll=0.0, pitch=math.pi / 2.0, yaw=0.0)
            self.moved_poses: list[Pose3D] = []

        def calibration_transform(self):
            return calib

        def workspace_bounds(self):
            return bounds

        def read_arm_state(self):
            return ArmState(ee_pose=self.ee)

        def read_rgbd(self, timeout_s: float = 0.5):
            _ = timeout_s
            return _render_pen_frame(self.ee)

        def set_gripper(self, open_ratio: float, **_kw):
            _ = open_ratio
            return True, "OK", "ok", time.monotonic()

        def move_to_pose(self, pose: Pose3D, **_kw):
            self.ee = pose
            self.moved_poses.append(pose)
            return True, "OK", "ok", time.monotonic()

        def read_telemetry(self):
            return SimpleNamespace(
                is_holding_detected=True,
                opening_m=0.009,
                torques_nm=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7]),
            )

    cfg = RgbdGraspConfig(enabled=True, floor_z_m=0.005, refine_at_approach=True, min_depth_m=0.05, max_depth_m=0.60)
    backend = Rgbd3DGraspBackend(cfg)

    # At ee=(0.24, 0.0, 0.30), pen (0.20, 0.02, 0.01) projects to u≈181, v≈161 (off-center bottom-right!).
    # Once arm moves to approach above (0.20, 0.02), that old bbox [0.54, 0.48, 0.60, 0.85] would cover
    # EMPTY DESK shifted +4cm away in X/Y if reused!
    io1 = _SimWristIO()
    out1 = backend.execute(
        RgbdGraspRequest(
            target=GraspTarget(bbox_norm=[170 / w, 98 / h, 192 / w, 224 / h], label="中性笔"),
            move_to_obs_first=False,
            refine_at_approach=True,
            approach_offset_z_m=0.08,
            lift_height_m=0.10,
        ),
        io1,
        threading.Event(),
    )
    assert out1.ok is True
    # Final grasp pose must stay right on the pen (0.20, 0.02, ~0.005..0.007), NOT drifted onto stale bbox desk!
    gp = out1.metadata["grasp_pose_base"]
    assert abs(gp["x"] - 0.20) < 0.012
    assert abs(gp["y"] - 0.02) < 0.010
    assert 0.005 <= gp["z"] <= 0.010

    # Case 2: With grasp_along_axis_ratio=0.25, hover refine must NOT recenter and destroy the axis offset
    io2 = _SimWristIO()
    out2 = backend.execute(
        RgbdGraspRequest(
            target=GraspTarget(
                bbox_norm=[170 / w, 98 / h, 192 / w, 224 / h],
                top_end_point_norm=[181 / w, 102 / h],
                grasp_along_axis_ratio=0.25,
                label="中性笔",
            ),
            move_to_obs_first=False,
            refine_at_approach=True,
            approach_offset_z_m=0.08,
            lift_height_m=0.10,
        ),
        io2,
        threading.Event(),
    )
    assert out2.ok is True
    assert not out2.metadata.get("refined_at_approach")
    # Shifted ~0.25 * 0.12m = +0.03m along +X toward top_end_point_norm (0.20 + 0.03 = 0.23m)
    assert out2.metadata["grasp_pose_base"]["x"] == pytest.approx(0.23, abs=0.012)


def test_b601_gripper_thin_pen_hold_detection_threshold(tmp_path: Path):
    """Slim pen tips / compressed rubber pads (~2.3mm gap, ratio=0.04) with real clamping torque
    should report `is_holding_detected=True`, while an empty closed jaw (ratio=0.01) stays False.
    """
    from rebot_agent.core.config import AppConfig
    from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter

    cfg = AppConfig()
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.hardware.transport.update(gripper_open_rad=-4.5, gripper_closed_rad=0.0)
    adapter = ReBotB601Adapter(cfg, root_dir=tmp_path)

    # Empty closed jaw (ratio=0.01, < 0.03) -> MUST stay False even under closing torque
    adapter._gripper_pos_rad = -0.045
    adapter._gripper_torq_nm = 0.80
    assert adapter.read_gripper_feedback().is_holding_detected is False

    # Slim pen (~2.3mm gap, ratio=0.04, > 0.03) under real clamping torque -> True
    adapter._gripper_pos_rad = -0.18
    adapter._gripper_torq_nm = 0.80
    assert adapter.read_gripper_feedback().is_holding_detected is True

    # Slim gap without torque (no physical contact force) -> False
    adapter._gripper_torq_nm = 0.05
    assert adapter.read_gripper_feedback().is_holding_detected is False

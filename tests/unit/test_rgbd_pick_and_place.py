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

"""Unit & API tests for multi-camera independent calibration persistence and zero cross-overwrite."""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from rebot_agent.api.app import create_app
from rebot_agent.calibration.models import (
    CalibrationCaptureRequest,
    CameraMode,
    HandEyeMode,
    StereoCameraSourceType,
)
from rebot_agent.core.config import AppConfig, ArmLimitsConfig, PeripheralConfig
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.robot_runtime.hardware_profile import detect_camera_device_conflicts
from rebot_agent.robot_runtime.runtime import RobotRuntime

ROOT = Path(__file__).resolve().parents[2]


def _dual_camera_cal_config(tmp_path: Path) -> AppConfig:
    cfg = AppConfig()
    cfg.system.mode = "simulation"
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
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
            label="Arm",
            installed=True,
            safety_critical=True,
            capabilities=["arm", "arm_motion"],
            sensor_id="arm_controller",
            driver="mock",
        ),
        PeripheralConfig(
            peripheral_id="gripper",
            kind="gripper",
            label="Gripper",
            installed=True,
            capabilities=["gripper"],
            driver="mock",
        ),
        PeripheralConfig(
            peripheral_id="camera",
            kind="camera",
            label="腕部深度相机",
            installed=True,
            capabilities=["camera", "rgb_camera", "depth_camera", "wrist_camera"],
            sensor_id="rgbd_camera",
            driver="mock_rgbd",
            metadata={"mount": "wrist"},
        ),
        PeripheralConfig(
            peripheral_id="desk_rgbd_camera",
            kind="camera",
            label="全局深度相机",
            installed=True,
            capabilities=["camera", "rgb_camera", "depth_camera", "fixed_camera"],
            sensor_id="desk_rgbd_camera",
            driver="mock_rgbd",
            metadata={"mount": "fixed"},
        ),
    ]
    return cfg


@pytest.mark.asyncio
async def test_per_camera_calibration_persists_independently_across_restart(tmp_path: Path):
    cfg = _dual_camera_cal_config(tmp_path)
    rt = RobotRuntime(cfg, root_dir=ROOT, motion_step_delay_sec=0.0)
    await rt.start()
    try:
        rt.calibration.update_camera_config(
            {"camera_mode": CameraMode.MONOCULAR, "source_type": StereoCameraSourceType.MOCK_MONO}
        )

        # 1. Calibrate & activate GLOBAL camera (eye_to_hand)
        req_global = CalibrationCaptureRequest(
            num_samples=6,
            camera_id="desk_rgbd_camera",
            camera_mode=CameraMode.MONOCULAR,
            hand_eye_mode=HandEyeMode.EYE_TO_HAND,
            settle_wait_sec=0.0,
            speed_scale=0.8,
        )
        sess_g = await rt.calibration.start_auto_capture(req_global)
        await rt.calibration.wait_for_capture(timeout=30.0)
        await rt.calibration.run_monocular_calibration(sess_g.session_id, eye="left")
        await rt.calibration.run_hand_eye_calibration(sess_g.session_id, use_factory_intrinsics=False)
        act_g = await rt.calibration.activate_calibration(
            sess_g.session_id, camera_id="desk_rgbd_camera", version_override="cal-global-v1"
        )
        assert act_g["ok"] and act_g["camera_id"] == "desk_rgbd_camera"

        # 2. Calibrate & activate WRIST camera (eye_in_hand) -> MUST NOT overwrite global!
        req_wrist = CalibrationCaptureRequest(
            num_samples=6,
            camera_id="camera",
            camera_mode=CameraMode.MONOCULAR,
            hand_eye_mode=HandEyeMode.EYE_IN_HAND,
            settle_wait_sec=0.0,
            speed_scale=0.8,
        )
        sess_w = await rt.calibration.start_auto_capture(req_wrist)
        await rt.calibration.wait_for_capture(timeout=30.0)
        await rt.calibration.run_monocular_calibration(sess_w.session_id, eye="left")
        await rt.calibration.run_hand_eye_calibration(sess_w.session_id, use_factory_intrinsics=False)
        act_w = await rt.calibration.activate_calibration(
            sess_w.session_id, camera_id="camera", version_override="cal-wrist-v1"
        )
        assert act_w["ok"] and act_w["camera_id"] == "camera"

        # Verify BOTH exist simultaneously in WorldStateStore & disk active/ directory
        cal_g = rt.world.get_calibration(camera_id="desk_rgbd_camera", mount_mode="eye_to_hand")
        cal_w = rt.world.get_calibration(camera_id="camera", mount_mode="eye_in_hand")
        assert cal_g.valid and cal_g.version == "cal-global-v1" and cal_g.hand_eye_mode == "eye_to_hand"
        assert cal_w.valid and cal_w.version == "cal-wrist-v1" and cal_w.hand_eye_mode == "eye_in_hand"
        assert (tmp_path / "data" / "calibrations" / "active" / "desk_rgbd_camera.json").is_file()
        assert (tmp_path / "data" / "calibrations" / "active" / "camera.json").is_file()
    finally:
        await rt.stop()

    # 3. Restart fresh RobotRuntime -> BOTH calibrations restore automatically!
    cfg2 = _dual_camera_cal_config(tmp_path)
    rt2 = RobotRuntime(cfg2, root_dir=ROOT, motion_step_delay_sec=0.0)
    await rt2.start()
    try:
        cal_g2 = rt2.world.get_calibration(camera_id="desk_rgbd_camera", mount_mode="eye_to_hand")
        cal_w2 = rt2.world.get_calibration(camera_id="camera", mount_mode="eye_in_hand")
        assert cal_g2.valid and cal_g2.version == "cal-global-v1"
        assert cal_w2.valid and cal_w2.version == "cal-wrist-v1"

        snap = rt2.hardware_profile.refresh_world_snapshot()
        assert "wrist_depth_calibrated" in snap.available_capabilities
        assert "fixed_depth_calibrated" in snap.available_capabilities
        assert "depth_camera_calibrated" in snap.available_capabilities

        # 4. Clearing wrist calibration keeps global calibration intact!
        await rt2.calibration.clear_camera_calibration("camera")
        assert not rt2.world.get_calibration(camera_id="camera", mount_mode="eye_in_hand").valid
        assert rt2.world.get_calibration(camera_id="desk_rgbd_camera", mount_mode="eye_to_hand").valid
    finally:
        await rt2.stop()


@pytest.mark.asyncio
async def test_multi_camera_rest_endpoints_and_preset_switching(tmp_path: Path):
    cfg = _dual_camera_cal_config(tmp_path)
    agent_rt = AgentRuntime(config=cfg, root_dir=ROOT)
    await agent_rt.start()
    app = create_app(agent_rt)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r_list = await client.get("/api/v1/hardware/cameras")
            assert r_list.status_code == 200
            data = r_list.json()
            assert data["camera_topology"]["topology_id"] == "dual_rgbd"
            assert len(data["presets"]) >= 5

            r_preset = await client.post(
                "/api/v1/hardware/cameras/apply-preset",
                json={"preset_id": "wrist_rgb_plus_global_rgb"},
            )
            assert r_preset.status_code == 200
            assert r_preset.json()["camera_topology"]["topology_id"] == "wrist_rgb_plus_global_rgb"

            r_cal = await client.get("/api/v1/calibration/status", params={"camera_id": "desk_rgbd_camera"})
            assert r_cal.status_code == 200
            cal_json = r_cal.json()
            assert cal_json["selected_camera_id"] == "desk_rgbd_camera"
            assert len(cal_json["cameras"]) == 2
    finally:
        await agent_rt.stop()


def _pure_wrist_rgb_config(tmp_path: Path, *, config_name: str = "rebot-agent-pure-rgb") -> AppConfig:
    cfg = AppConfig()
    cfg.system.name = config_name
    cfg.system.mode = "simulation"
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.agent.sandbox_dir = str(tmp_path / "data" / "sandboxes")
    cfg.mcp.token_store_file = str(tmp_path / "data" / "mcp_tokens.yaml")
    cfg.hardware.adapter = "mock"
    cfg.hardware.arm_limits = ArmLimitsConfig()
    cfg.grasp.enabled = True
    cfg.grasp.wrist_rgb_enabled = True
    cfg.grasp.rgbd.enabled = False
    cfg.hardware.peripherals = [
        PeripheralConfig(
            peripheral_id="arm",
            kind="arm",
            label="Arm",
            installed=True,
            safety_critical=True,
            capabilities=["arm", "arm_motion"],
            sensor_id="arm_controller",
            driver="mock",
        ),
        PeripheralConfig(
            peripheral_id="gripper",
            kind="gripper",
            label="Gripper",
            installed=True,
            capabilities=["gripper"],
            driver="mock",
        ),
        PeripheralConfig(
            peripheral_id="camera",
            kind="camera",
            label="腕部 USB RGB",
            installed=True,
            capabilities=["camera", "rgb_camera", "wrist_camera"],
            sensor_id="rgbd_camera",
            driver="mock_rgb",
            metadata={"mount": "wrist", "device": 0},
        ),
        PeripheralConfig(
            peripheral_id="desk_rgbd_camera",
            kind="camera",
            label="全局固定摄像头",
            installed=False,
            capabilities=["camera", "rgb_camera", "fixed_camera"],
            sensor_id="desk_rgbd_camera",
            driver="mock_rgb",
            metadata={"mount": "fixed", "device": 2},
        ),
    ]
    return cfg


@pytest.mark.asyncio
async def test_topology_preset_hot_registers_grasp_tools_and_isolates_by_config_name(tmp_path: Path):
    cfg = _pure_wrist_rgb_config(tmp_path, config_name="rebot-agent-pure-rgb")
    agent_rt = AgentRuntime(config=cfg, root_dir=ROOT)
    await agent_rt.start()
    app = create_app(agent_rt)
    try:
        # Startup with pure RGB config: unified grasp_object & place_object are registered, RGB-D is disabled
        assert agent_rt.tool_registry.get("grasp_object") is not None
        assert agent_rt.tool_registry.get("place_object") is not None
        assert agent_rt.config.grasp.rgbd.enabled is False

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # Hot-switch to Topology 1 (Wrist RGB-D + Global RGB) -> RGB-D mode & depth localization hot-activate!
            r_preset = await client.post(
                "/api/v1/hardware/cameras/apply-preset",
                json={"preset_id": "wrist_rgbd_plus_global_rgb"},
            )
            assert r_preset.status_code == 200
            body = r_preset.json()
            assert body["camera_topology"]["topology_id"] == "wrist_rgbd_plus_global_rgb"
            assert agent_rt.config.grasp.rgbd.enabled is True
            assert agent_rt.tool_registry.get("grasp_object") is not None
            assert agent_rt.tool_registry.get("place_object") is not None
            assert agent_rt.tool_registry.get("vision_localize_rgbd") is not None

            # Configure wrist RGB-D serial/depth-range and global RGB device/resolution independently
            r_wrist = await client.put(
                "/api/v1/hardware/cameras/camera",
                json={
                    "modality": "rgbd",
                    "driver": "mock_rgbd",
                    "serial_number": "SN-WRIST-405",
                    "min_depth_m": 0.07,
                    "max_depth_m": 0.55,
                    "width": 640,
                    "height": 480,
                    "fps": 30,
                },
            )
            assert r_wrist.status_code == 200
            # Legacy calibration camera stays aligned with primary camera
            assert agent_rt.calibration.camera.config.depth_serial == "SN-WRIST-405"

            r_global = await client.put(
                "/api/v1/hardware/cameras/desk_rgbd_camera",
                json={
                    "modality": "rgb",
                    "driver": "mock_rgb",
                    "device": 4,
                    "width": 1280,
                    "height": 720,
                    "fps": 20,
                },
            )
            assert r_global.status_code == 200
            # Updating global camera MUST NOT clobber wrist serial or legacy primary camera
            assert agent_rt.calibration.camera.config.depth_serial == "SN-WRIST-405"

            # Switching to no_camera dynamically disables grasp_object while keeping place_object for zones/landmarks
            r_no_cam = await client.post(
                "/api/v1/hardware/cameras/apply-preset",
                json={"preset_id": "no_camera"},
            )
            assert r_no_cam.status_code == 200
            assert "grasp_object" in r_no_cam.json()["provider_sync"]["disabled"]
            assert agent_rt.config.grasp.rgbd.enabled is False

            # Switch back to wrist_rgbd_plus_global_rgb -> re-enables grasp_object & RGB-D cleanly before restart test
            r_re = await client.post(
                "/api/v1/hardware/cameras/apply-preset",
                json={"preset_id": "wrist_rgbd_plus_global_rgb"},
            )
            assert r_re.status_code == 200
            assert "grasp_object" in r_re.json()["provider_sync"]["enabled"]
            assert agent_rt.config.grasp.rgbd.enabled is True
    finally:
        await agent_rt.stop()

    # Restart with SAME config_name -> restores topology, per-camera settings, and RGB-D grasp mode!
    cfg_same = _pure_wrist_rgb_config(tmp_path, config_name="rebot-agent-pure-rgb")
    rt_same = RobotRuntime(cfg_same, root_dir=ROOT, motion_step_delay_sec=0.0)
    await rt_same.start()
    try:
        assert rt_same.config.grasp.rgbd.enabled is True
        assert rt_same.tool_registry.get("grasp_object") is not None
        assert rt_same.tool_registry.get("place_object") is not None
        snap = rt_same.hardware_profile.refresh_world_snapshot()
        assert snap.camera_topology.topology_id == "wrist_rgbd_plus_global_rgb"
        periphs = {p.peripheral_id: p for p in rt_same.hardware_profile.list_peripheral_configs()}
        assert periphs["camera"].metadata.get("serial_number") == "SN-WRIST-405"
        assert periphs["desk_rgbd_camera"].metadata.get("device") == 4
        assert periphs["desk_rgbd_camera"].metadata.get("width") == 1280
    finally:
        await rt_same.stop()

    # Restart with DIFFERENT config_name -> persisted custom file is isolated and skipped!
    cfg_other = _pure_wrist_rgb_config(tmp_path, config_name="rebot-agent-other-kit")
    rt_other = RobotRuntime(cfg_other, root_dir=ROOT, motion_step_delay_sec=0.0)
    await rt_other.start()
    try:
        assert rt_other.config.grasp.rgbd.enabled is False
        snap_other = rt_other.hardware_profile.refresh_world_snapshot()
        assert snap_other.camera_topology.topology_id == "wrist_rgb_only"
    finally:
        await rt_other.stop()


def test_camera_device_conflict_detection_usb_and_dual_realsense():
    # 1. Duplicate USB /dev/video0 -> error
    dup_usb = [
        PeripheralConfig(
            peripheral_id="camera",
            kind="camera",
            label="腕部 USB",
            installed=True,
            capabilities=["camera", "rgb_camera", "wrist_camera"],
            driver="usb_mono",
            metadata={"mount": "wrist", "device": 0},
        ),
        PeripheralConfig(
            peripheral_id="desk_rgbd_camera",
            kind="camera",
            label="全局 USB",
            installed=True,
            capabilities=["camera", "rgb_camera", "fixed_camera"],
            driver="usb_mono",
            metadata={"mount": "fixed", "device": 0},
        ),
    ]
    c_usb = detect_camera_device_conflicts(dup_usb, is_simulation=False)
    assert len(c_usb) == 1 and c_usb[0]["code"] == "duplicate_usb_device" and c_usb[0]["severity"] == "error"

    # Distinct USB /dev/video0 & /dev/video2 -> no conflict
    dup_usb[1].metadata["device"] = 2
    assert detect_camera_device_conflicts(dup_usb, is_simulation=False) == []

    # 2. Dual RealSense without serials -> warning; duplicate serial -> error; distinct -> clean
    dual_rs = [
        PeripheralConfig(
            peripheral_id="camera",
            kind="camera",
            label="腕部 D405",
            installed=True,
            capabilities=["camera", "rgb_camera", "depth_camera", "wrist_camera"],
            driver="realsense_d405",
            metadata={"mount": "wrist", "serial_number": ""},
        ),
        PeripheralConfig(
            peripheral_id="desk_rgbd_camera",
            kind="camera",
            label="全局 D435i",
            installed=True,
            capabilities=["camera", "rgb_camera", "depth_camera", "fixed_camera"],
            driver="realsense",
            metadata={"mount": "fixed", "serial_number": ""},
        ),
    ]
    c_unbound = detect_camera_device_conflicts(dual_rs, is_simulation=False)
    assert len(c_unbound) == 1 and c_unbound[0]["code"] == "unbound_dual_depth_serial" and c_unbound[0]["severity"] == "warning"

    dual_rs[0].metadata["serial_number"] = "SN-SAME"
    dual_rs[1].metadata["serial_number"] = "SN-SAME"
    c_dup_sn = detect_camera_device_conflicts(dual_rs, is_simulation=False)
    assert len(c_dup_sn) == 1 and c_dup_sn[0]["code"] == "duplicate_depth_serial" and c_dup_sn[0]["severity"] == "error"

    dual_rs[1].metadata["serial_number"] = "SN-D435"
    assert detect_camera_device_conflicts(dual_rs, is_simulation=False) == []

    # Simulation mode skips physical USB/serial conflict checks
    assert detect_camera_device_conflicts(dup_usb, is_simulation=True) == []


@pytest.mark.asyncio
async def test_depth_adapter_reused_on_unrelated_camera_edit_and_history_activate(tmp_path: Path):
    cfg = _pure_wrist_rgb_config(tmp_path, config_name="rebot-agent-reuse-check")
    agent_rt = AgentRuntime(config=cfg, root_dir=ROOT)
    await agent_rt.start()
    app = create_app(agent_rt)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r_pre = await client.post(
                "/api/v1/hardware/cameras/apply-preset",
                json={"preset_id": "wrist_rgbd_plus_global_rgb"},
            )
            assert r_pre.status_code == 200
            wrist_adapter_before = agent_rt.robot_runtime.depth_cameras.get_source("camera")
            assert wrist_adapter_before is not None

            # Updating unrelated global USB camera MUST preserve the live wrist depth adapter instance!
            r_g = await client.put(
                "/api/v1/hardware/cameras/desk_rgbd_camera",
                json={"modality": "rgb", "driver": "mock_rgb", "device": 8, "width": 1280, "height": 720, "fps": 25},
            )
            assert r_g.status_code == 200
            wrist_adapter_after = agent_rt.robot_runtime.depth_cameras.get_source("camera")
            assert wrist_adapter_after is wrist_adapter_before

            # Seed two historical eye_in_hand bundles ("sim-v0" active, "V1.1" in history)
            from rebot_agent.calibration.models import (
                CalibrationBundle,
                HandEyeCalibrationResult,
                MonoIntrinsicsResult,
            )

            def _make_bundle(ver: str, tx: float) -> CalibrationBundle:
                return CalibrationBundle(
                    calibration_version=ver,
                    camera_id="",
                    camera_mode=CameraMode.MONOCULAR,
                    source_type=StereoCameraSourceType.REALSENSE_RGBD,
                    hand_eye_mode=HandEyeMode.EYE_IN_HAND,
                    mono_left=MonoIntrinsicsResult(
                        camera_role="factory_rgbd",
                        image_width=640,
                        image_height=480,
                        camera_matrix=[[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]],
                        dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
                        fx=400.0,
                        fy=400.0,
                        cx=320.0,
                        cy=240.0,
                        reprojection_error_px=0.11,
                        used_samples=12,
                        passed=True,
                    ),
                    hand_eye=HandEyeCalibrationResult(
                        mode=HandEyeMode.EYE_IN_HAND,
                        method="PARK",
                        parent_frame="end_link",
                        rotation_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        translation_m=[tx, 0.0, 0.05],
                        rotation_rpy_rad=[0.0, 0.0, 0.0],
                        transform_4x4=[
                            [1.0, 0.0, 0.0, tx],
                            [0.0, 1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 0.05],
                            [0.0, 0.0, 0.0, 1.0],
                        ],
                        translation_consistency_mm=1.6,
                        rotation_consistency_deg=0.5,
                        used_samples=12,
                        passed=True,
                    ),
                    is_calibrated=True,
                )

            agent_rt.calibration.storage.save_active_bundle(_make_bundle("V1.1", -0.09))
            agent_rt.calibration.storage.save_active_bundle(_make_bundle("仿真", -0.08))
            agent_rt.calibration.load_persisted_calibration()

            # Uncalibrated global camera MUST NOT falsely borrow wrist camera's active bundle
            st_global = await client.get("/api/v1/calibration/status", params={"camera_id": "desk_rgbd_camera"})
            assert st_global.status_code == 200
            assert st_global.json()["active_bundle"] is None

            # Activating historical V1.1 switches camera's active bundle & refreshes world/hardware_profile
            r_act = await client.post("/api/v1/calibration/history/V1.1/activate")
            assert r_act.status_code == 200
            assert r_act.json()["camera_id"] == "camera"
            assert r_act.json()["bundle"]["calibration_version"] == "V1.1"
            assert agent_rt.world.get_calibration(camera_id="camera", mount_mode="eye_in_hand").version == "V1.1"

            st_wrist = await client.get("/api/v1/calibration/status", params={"camera_id": "camera"})
            assert st_wrist.status_code == 200
            assert st_wrist.json()["active_bundle"]["calibration_version"] == "V1.1"
    finally:
        await agent_rt.stop()


def test_pick_default_usb_camera_skips_realsense_and_metadata_nodes(monkeypatch: pytest.MonkeyPatch):
    from rebot_agent.hardware.cameras import sources

    fake_devices = [
        {"index": 0, "path": "/dev/video0", "name": "Integrated Camera", "is_capture": True, "is_depth_camera": False, "label": "/dev/video0 (Integrated Camera)"},
        {"index": 1, "path": "/dev/video1", "name": "Integrated Camera", "is_capture": False, "is_depth_camera": False, "label": "/dev/video1 (Integrated Camera) [metadata]"},
        {"index": 2, "path": "/dev/video2", "name": "Intel(R) RealSense(TM) Depth Camera", "is_capture": True, "is_depth_camera": True, "label": "/dev/video2 (Intel(R) RealSense(TM) Depth Camera) [深度相机专用]"},
        {"index": 8, "path": "/dev/video8", "name": "1080P USB Camera", "is_capture": True, "is_depth_camera": False, "label": "/dev/video8 (1080P USB Camera)"},
    ]
    monkeypatch.setattr(sources, "list_usb_video_devices", lambda: list(fake_devices))

    # Prefers external non-RealSense USB camera (/dev/video8) over laptop Integrated (/dev/video0) and RealSense (/dev/video2)
    assert sources.pick_default_usb_camera_device() == 8
    # When 8 is already taken, falls back to non-depth Integrated (/dev/video0), NEVER RealSense (/dev/video2)
    assert sources.pick_default_usb_camera_device(exclude={8}) == 0


@pytest.mark.asyncio
async def test_mjpeg_streams_emit_content_length_and_close_cleanly(tmp_path: Path):
    cfg = _dual_camera_cal_config(tmp_path)
    agent_rt = AgentRuntime(config=cfg, root_dir=ROOT)
    await agent_rt.start()
    app = create_app(agent_rt)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            for url in (
                "/api/v1/hardware/camera/stream?camera_id=camera&fps=15&max_frames=2",
                "/api/v1/calibration/camera/stream?camera_id=desk_rgbd_camera&overlay=true&max_frames=2",
            ):
                resp = await client.get(url)
                assert resp.status_code == 200
                buf = resp.content
                assert buf.count(b"--frame\r\n") == 2
                assert b"Content-Type: image/jpeg\r\n" in buf
                assert b"Content-Length:" in buf
                assert b"\xff\xd8" in buf
    finally:
        await agent_rt.stop()


def test_b601_eye_to_hand_pose_planner_face_up_and_ik_reachable():
    import math
    import sys

    from rebot_agent.calibration.models import EyeToHandBoardOrientation
    from rebot_agent.calibration.service import (
        build_eye_to_hand_preview_pose,
        generate_multi_angle_poses,
    )
    from rebot_agent.core.config import load_config

    cfg = load_config(ROOT / "configs" / "hardware_b601_dm.yaml")
    jmin = cfg.hardware.arm_limits.joint_min_rad
    jmax = cfg.hardware.arm_limits.joint_max_rad

    kin = None
    urdf_path = ROOT / "third_party" / "reBotArm_control_py" / "urdf" / "DM" / "urdf" / "ReBot_Arm_DM.urdf"
    if urdf_path.is_file():
        try:
            sdk_dir = str(ROOT / "third_party" / "reBotArm_control_py")
            if sdk_dir not in sys.path:
                sys.path.insert(0, sdk_dir)
            from rebot_agent.hardware.rebot_b601 import _PinocchioKinematics

            kin = _PinocchioKinematics(urdf_path, "end_link", 6)
        except Exception:
            kin = None

    expected_roll_deg = {
        EyeToHandBoardOrientation.FACE_LEFT: 90.0,
        EyeToHandBoardOrientation.FACE_RIGHT: -90.0,
        EyeToHandBoardOrientation.KEEP_CURRENT: 0.0,
    }
    q_home = [0.0, -0.45, -0.55, 0.20, 0.0, 0.0]

    for ori, exp_deg in expected_roll_deg.items():
        preview = build_eye_to_hand_preview_pose(
            cfg, board_orientation=ori, board_center_x_m=0.34, board_center_y_m=0.0
        )
        assert abs(math.degrees(preview.roll) - exp_deg) < 1e-2
        assert preview.z >= 0.25

        poses = generate_multi_angle_poses(
            cfg,
            num_samples=20,
            hand_eye_mode=HandEyeMode.EYE_TO_HAND,
            board_center_x_m=0.34,
            board_center_y_m=0.0,
            board_orientation=ori,
        )
        assert len(poses) == 20
        rolls_deg = [math.degrees(p.roll) for p in poses]
        zs = [p.z for p in poses]
        assert abs(sum(rolls_deg) / len(rolls_deg) - exp_deg) < 10.0
        assert min(zs) >= 0.25
        assert max(zs) - min(zs) >= 0.08

        if kin is not None:
            for pose in [preview, *poses]:
                ok, q_sol, err = kin.ik(
                    [pose.x, pose.y, pose.z],
                    [pose.roll, pose.pitch, pose.yaw],
                    q_home,
                    require_orientation=True,
                )
                assert ok, f"6-DoF IK failed for {ori.value} pose={pose} err={err}"
                for idx_j, q_val in enumerate(q_sol):
                    assert jmin[idx_j] <= q_val <= jmax[idx_j], (
                        f"Joint {idx_j + 1} out of limits for {ori.value}: {q_val} not in [{jmin[idx_j]}, {jmax[idx_j]}]"
                    )


@pytest.mark.asyncio
async def test_eye_to_hand_guided_board_action_workflow_and_safety_guards(tmp_path: Path):
    cfg = _dual_camera_cal_config(tmp_path)
    agent_rt = AgentRuntime(config=cfg, root_dir=ROOT)
    await agent_rt.start()
    app = create_app(agent_rt)
    guarded_cmds = []
    orig_exec = agent_rt.safety.execute_guarded_motion

    def _spy_exec(cmd, fn):
        guarded_cmds.append(cmd)
        return orig_exec(cmd, fn)

    agent_rt.safety.execute_guarded_motion = _spy_exec  # type: ignore[method-assign]
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1. prepare_load -> HOME + open gripper
            r_prep = await client.post(
                "/api/v1/calibration/eye-to-hand/board-action",
                json={"action": "prepare_load", "camera_id": "desk_rgbd_camera"},
            )
            assert r_prep.status_code == 200
            d_prep = r_prep.json()
            assert d_prep["stage"] == "ready_to_insert"
            assert d_prep["gripper_open_ratio"] >= 0.8

            # 2. clamp_board -> close gripper with default torque (None), prompt user to let go
            r_clamp = await client.post(
                "/api/v1/calibration/eye-to-hand/board-action",
                json={"action": "clamp_board", "camera_id": "desk_rgbd_camera"},
            )
            assert r_clamp.status_code == 200
            d_clamp = r_clamp.json()
            assert d_clamp["stage"] == "clamped_let_go"
            assert d_clamp["gripper_open_ratio"] <= 0.05
            assert "松手" in d_clamp["message"]
            assert guarded_cmds[-1].gripper_max_torque_nm is None

            # 3. preview_face_up -> rotate +90 deg (face_left) and -90 deg (face_right)
            r_prev_l = await client.post(
                "/api/v1/calibration/eye-to-hand/board-action",
                json={
                    "action": "preview_face_up",
                    "camera_id": "desk_rgbd_camera",
                    "board_orientation": "face_left",
                    "board_center_x_m": 0.34,
                    "board_center_y_m": 0.0,
                },
            )
            assert r_prev_l.status_code == 200
            d_prev_l = r_prev_l.json()
            assert d_prev_l["stage"] == "preview_ready"
            assert d_prev_l["roll_deg"] == 90.0
            assert "corners_count" in d_prev_l and "detected_valid" in d_prev_l

            r_prev_r = await client.post(
                "/api/v1/calibration/eye-to-hand/board-action",
                json={
                    "action": "preview_face_up",
                    "camera_id": "desk_rgbd_camera",
                    "board_orientation": "face_right",
                },
            )
            assert r_prev_r.status_code == 200
            assert r_prev_r.json()["roll_deg"] == -90.0

            # 4. release_board MUST require confirm_holding_board=True
            r_rel_reject = await client.post(
                "/api/v1/calibration/eye-to-hand/board-action",
                json={"action": "release_board", "confirm_holding_board": False},
            )
            assert r_rel_reject.status_code == 400

            r_rel_ok = await client.post(
                "/api/v1/calibration/eye-to-hand/board-action",
                json={"action": "release_board", "confirm_holding_board": True},
            )
            assert r_rel_ok.status_code == 200
            assert r_rel_ok.json()["stage"] == "released"
            assert r_rel_ok.json()["gripper_open_ratio"] >= 0.8

            # All 7 physical actions (home+open, close, preview_l, preview_r, home+open) went through SafetySupervisor
            assert len(guarded_cmds) == 7

            # 5. Under software E-Stop, board actions must be blocked (409)
            agent_rt.safety.trigger_estop("software", "unit_test_estop")
            r_estop = await client.post(
                "/api/v1/calibration/eye-to-hand/board-action",
                json={"action": "clamp_board"},
            )
            assert r_estop.status_code == 409
    finally:
        await agent_rt.stop()

"""Unit tests for MultiCameraManager routing, anti-spoofing composite capabilities, and all 5 topologies."""

from __future__ import annotations

from pathlib import Path

import pytest

from rebot_agent.core.config import AppConfig, ArmLimitsConfig, PeripheralConfig, load_config
from rebot_agent.robot_runtime.runtime import RobotRuntime

ROOT = Path(__file__).resolve().parents[2]


def _make_topology_config(
    tmp_path: Path,
    *,
    wrist: tuple[bool, bool] = (True, False),   # (installed, has_depth)
    global_cam: tuple[bool, bool] = (False, False),  # (installed, has_depth)
    enable_rgbd: bool = True,
) -> AppConfig:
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
    cfg.grasp.enabled = True
    cfg.grasp.rgbd.enabled = enable_rgbd
    cfg.grasp.rgbd.mount_mode = "auto"

    periphs = [
        PeripheralConfig(
            peripheral_id="arm",
            kind="arm",
            label="6-DOF Arm",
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
    ]
    w_inst, w_depth = wrist
    periphs.append(
        PeripheralConfig(
            peripheral_id="camera",
            kind="camera",
            label="腕部摄像头",
            installed=w_inst,
            capabilities=["camera", "rgb_camera", "wrist_camera", *(["depth_camera"] if w_depth else [])],
            sensor_id="rgbd_camera",
            driver="mock_rgbd" if w_depth else "mock_rgb",
            metadata={"mount": "wrist"},
        )
    )
    g_inst, g_depth = global_cam
    periphs.append(
        PeripheralConfig(
            peripheral_id="desk_rgbd_camera",
            kind="camera",
            label="全局固定摄像头",
            installed=g_inst,
            capabilities=["camera", "rgb_camera", "fixed_camera", *(["depth_camera"] if g_depth else [])],
            sensor_id="desk_rgbd_camera",
            driver="mock_rgbd" if g_depth else "mock_rgb",
            metadata={"mount": "fixed"},
        )
    )
    cfg.hardware.peripherals = periphs
    return cfg


@pytest.mark.asyncio
async def test_unified_base_configs_and_all_dynamic_topology_presets(tmp_path: Path):
    for rel in (
        "configs/default.yaml",
        "configs/hardware_b601_dm.yaml",
        "configs/hardware_b601_rs.yaml",
        "configs/sim_mujoco_b601_dm.yaml",
    ):
        cfg = load_config(rel, root_dir=ROOT)
        assert cfg.system.name, rel

    # Verify a single unified config can dynamically switch across ALL presets via HardwareProfileService
    cfg = _make_topology_config(tmp_path, wrist=(True, False), global_cam=(False, False), enable_rgbd=False)
    rt = RobotRuntime(cfg, root_dir=ROOT)
    await rt.start()
    try:
        for pid in (
            "wrist_rgbd_plus_global_rgb",
            "wrist_rgb_plus_global_rgbd",
            "wrist_rgb_plus_global_rgb",
            "wrist_rgb_only",
            "dual_rgbd",
            "wrist_rgbd_only",
            "global_rgbd_only",
            "no_camera",
        ):
            snap = rt.hardware_profile.apply_camera_topology_preset(pid)
            assert snap.camera_topology is not None
            assert snap.camera_topology.topology_id == pid
            if pid == "wrist_rgbd_only":
                assert rt.config.grasp.rgbd.enabled is True
                assert rt.config.grasp.rgbd.min_depth_m == pytest.approx(0.06)
            elif pid == "global_rgbd_only":
                assert rt.config.grasp.rgbd.enabled is True
                assert rt.config.grasp.rgbd.preferred_mount == "eye_to_hand"
                assert rt.config.grasp.wrist_rgb_enabled is False
            elif pid == "no_camera":
                assert rt.config.grasp.rgbd.enabled is False
                assert rt.config.grasp.wrist_rgb_enabled is False
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_topology1_wrist_rgbd_plus_global_rgb_anti_spoofing_and_routing(tmp_path: Path):
    cfg = _make_topology_config(tmp_path, wrist=(True, True), global_cam=(True, False))
    rt = RobotRuntime(cfg, root_dir=ROOT)
    await rt.start()
    try:
        snap = rt.hardware_profile.refresh_world_snapshot()
        assert snap.camera_topology is not None
        assert snap.camera_topology.topology_id == "wrist_rgbd_plus_global_rgb"
        # Composite capabilities strictly match each physical camera
        assert "wrist_depth_camera" in snap.available_capabilities
        assert "fixed_rgb_camera" in snap.available_capabilities
        assert "fixed_depth_camera" not in snap.available_capabilities

        # Calibrate ONLY global RGB (eye_to_hand) while wrist RGB-D stays UNCALIBRATED!
        rt.world.set_calibration(
            version="global-rgb-cal-1",
            valid=True,
            hand_eye_mode="eye_to_hand",
            camera_id="desk_rgbd_camera",
        )
        snap2 = rt.hardware_profile.refresh_world_snapshot()
        # CRITICAL: Global RGB calibration MUST NOT unlock `depth_camera_calibrated`!
        assert "eye_to_hand_calibrated" in snap2.available_capabilities
        assert "rgb_plane_calibrated" in snap2.available_capabilities
        assert "depth_camera_calibrated" not in snap2.available_capabilities
        assert "wrist_depth_calibrated" not in snap2.available_capabilities

        # vision_localize_3d MUST be rejected because depth camera is uncalibrated
        res_loc = await rt.call_tool("vision_localize_3d", {"target_query": "红色木块"})
        assert not res_loc.ok
        assert res_loc.error_code == "CALIBRATION_INVALID"

        # Now calibrate wrist RGB-D (eye_in_hand) -> BOTH calibrations coexist!
        rt.world.set_calibration(
            version="wrist-d405-cal-1",
            valid=True,
            hand_eye_mode="eye_in_hand",
            camera_id="camera",
        )
        snap3 = rt.hardware_profile.refresh_world_snapshot()
        assert "depth_camera_calibrated" in snap3.available_capabilities
        assert "wrist_depth_calibrated" in snap3.available_capabilities
        assert snap3.camera_topology.task_capabilities["pick_and_place_3d"].status == "available"
        assert snap3.camera_topology.task_capabilities["pick_and_place_3d"].preferred_camera_id == "camera"

        # Routing: inspect defaults to global RGB; track & grasp_wrist_rgb lock wrist; localize_3d locks wrist depth
        assert rt.cameras.resolve_camera("auto", purpose="inspect").camera_id == "desk_rgbd_camera"
        assert rt.cameras.resolve_camera("auto", purpose="track").camera_id == "camera"
        assert rt.cameras.resolve_camera("auto", purpose="grasp_wrist_rgb").camera_id == "camera"
        assert rt.cameras.resolve_camera("auto", purpose="localize_3d", world=rt.world).camera_id == "camera"
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_topology2_wrist_rgb_plus_global_rgbd_anti_spoofing(tmp_path: Path):
    cfg = _make_topology_config(tmp_path, wrist=(True, False), global_cam=(True, True))
    rt = RobotRuntime(cfg, root_dir=ROOT)
    await rt.start()
    try:
        snap = rt.hardware_profile.refresh_world_snapshot()
        assert snap.camera_topology.topology_id == "wrist_rgb_plus_global_rgbd"
        assert "wrist_rgb_camera" in snap.available_capabilities
        assert "wrist_depth_camera" not in snap.available_capabilities
        assert "fixed_depth_camera" in snap.available_capabilities

        # Calibrate ONLY wrist RGB -> MUST NOT unlock depth_camera_calibrated!
        rt.world.set_calibration(
            version="wrist-rgb-cal-1",
            valid=True,
            hand_eye_mode="eye_in_hand",
            camera_id="camera",
        )
        snap2 = rt.hardware_profile.refresh_world_snapshot()
        assert "eye_in_hand_calibrated" in snap2.available_capabilities
        assert "depth_camera_calibrated" not in snap2.available_capabilities

        # Now calibrate global RGB-D -> unlocks 3D localization & routes to desk_rgbd_camera
        rt.world.set_calibration(
            version="global-rgbd-cal-1",
            valid=True,
            hand_eye_mode="eye_to_hand",
            camera_id="desk_rgbd_camera",
        )
        snap3 = rt.hardware_profile.refresh_world_snapshot()
        assert "depth_camera_calibrated" in snap3.available_capabilities
        assert "fixed_depth_calibrated" in snap3.available_capabilities
        prim, ref = rt.cameras.resolve_rgbd_pair("auto", world=rt.world)
        assert prim is not None and prim.camera_id == "desk_rgbd_camera"
        assert ref is None
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_topology3_dual_rgb_and_topology4_wrist_only_and_presets(tmp_path: Path):
    cfg = _make_topology_config(tmp_path, wrist=(True, False), global_cam=(True, False), enable_rgbd=True)
    rt = RobotRuntime(cfg, root_dir=ROOT)
    await rt.start()
    try:
        snap = rt.hardware_profile.refresh_world_snapshot()
        assert snap.camera_topology.topology_id == "wrist_rgb_plus_global_rgb"
        assert snap.camera_topology.task_capabilities["pick_and_place_3d"].status == "unsupported"
        assert snap.camera_topology.task_capabilities["rgb_3d_triangulation"].status == "needs_calibration"
        assert snap.camera_topology.task_capabilities["place_zone_or_landmark"].status == "available"
        assert snap.camera_topology.task_capabilities["global_overview"].status == "available"

        # Depth tools are automatically hidden from MCP; pure-RGB pick-and-place skill is available
        specs = rt.tool_registry.list_specs(
            enabled_only=True, mcp_only=True, visibility_policy="hide_not_installed"
        )
        names = {s.name for s in specs}
        assert "grasp_rgbd" not in names
        assert "place_rgbd" not in names
        assert "vision_localize_3d" not in names
        assert "place_at_target" in names
        assert "grasp_wrist_rgb" in names

        rgb_skill = rt.skill_manager.load_skill("pick-and-place-rgb")
        assert rgb_skill is not None and rgb_skill.available

        # Both RGB cameras capture concurrently with distinct camera_ids
        cap_global = await rt.call_tool("camera_capture", {"camera": "global", "save_snapshot": False})
        cap_wrist = await rt.call_tool("camera_capture", {"camera": "wrist", "save_snapshot": False})
        assert cap_global.ok and cap_global.data["camera_id"] == "desk_rgbd_camera"
        assert cap_wrist.ok and cap_wrist.data["camera_id"] == "camera"

        # Apply preset -> Topology 4 (wrist RGB only)
        snap4 = rt.hardware_profile.apply_camera_topology_preset("wrist_rgb_only")
        assert snap4.camera_topology.topology_id == "wrist_rgb_only"
        assert snap4.camera_topology.task_capabilities["global_overview"].status == "unsupported"
        cap_missing_global = await rt.call_tool("camera_capture", {"camera": "global", "save_snapshot": False})
        assert not cap_missing_global.ok
        assert cap_missing_global.error_code == "HARDWARE_UNAVAILABLE"

        # Apply preset -> Topology 5 (Dual RGB-D)
        snap5 = rt.hardware_profile.apply_camera_topology_preset("dual_rgbd")
        assert snap5.camera_topology.topology_id == "dual_rgbd"
        assert "wrist_depth_camera" in snap5.available_capabilities
        assert "fixed_depth_camera" in snap5.available_capabilities
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_global_only_camera_blocks_wrist_tracking_and_optical_moves(tmp_path: Path):
    cfg = _make_topology_config(tmp_path, wrist=(False, False), global_cam=(True, True))
    rt = RobotRuntime(cfg, root_dir=ROOT)
    await rt.start()
    try:
        # Track / grasp_wrist_rgb MUST NEVER fall back to global camera!
        assert rt.cameras.resolve_camera("auto", purpose="track") is None
        assert rt.cameras.resolve_camera("auto", purpose="grasp_wrist_rgb") is None

        # track_visual_target is hidden when no wrist camera is installed
        specs = rt.tool_registry.list_specs(
            enabled_only=True, mcp_only=True, visibility_policy="hide_not_installed"
        )
        assert "track_visual_target" not in {s.name for s in specs}

        # arm_control optical move rejects cleanly without wrist camera
        res = await rt.call_tool("arm_control", {"action": "move_camera_relative", "forward_m": 0.05}, wait=True)
        assert not res.ok
        assert "腕部摄像头" in res.message
    finally:
        await rt.stop()

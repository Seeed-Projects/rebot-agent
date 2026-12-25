"""Unit tests for depth-free `place_at_target` skill (desk zone, landmark, plane pose, safety)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rebot_agent.core.config import AppConfig, ArmLimitsConfig, BoundingBox3D, DeskZone, PeripheralConfig
from rebot_agent.robot_runtime.landmarks import SpatialLandmark
from rebot_agent.robot_runtime.runtime import RobotRuntime

ROOT = Path(__file__).resolve().parents[2]


def _pure_rgb_config(tmp_path: Path) -> AppConfig:
    cfg = AppConfig()
    cfg.system.mode = "simulation"
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.hardware.adapter = "mock"
    cfg.hardware.arm_limits = ArmLimitsConfig()
    cfg.workspace.desk_zones["left_storage"] = DeskZone(
        label="左侧收纳区",
        center=[0.30, 0.16, 0.02],
        bounds=BoundingBox3D(x_min=0.22, x_max=0.38, y_min=0.08, y_max=0.24, z_min=0.0, z_max=0.20),
    )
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
            installed=True,
            capabilities=["camera", "rgb_camera", "wrist_camera"],
            sensor_id="rgbd_camera",
            driver="mock_rgb",
            metadata={"mount": "wrist"},
        ),
    ]
    return cfg


@pytest.mark.asyncio
async def test_place_at_target_zone_landmark_plane_and_safety(tmp_path: Path):
    cfg = _pure_rgb_config(tmp_path)
    rt = RobotRuntime(cfg, root_dir=ROOT, motion_step_delay_sec=0.0)
    await rt.start()
    try:
        # 1. Empty gripper -> refuses placement
        res_empty = await rt.call_tool("place_at_target", {"target_zone": "left_storage"}, wait=True)
        assert not res_empty.ok
        assert "未检测到夹持" in res_empty.message

        # 2. Dry-run succeeds with zero robot motion
        before_cnt = rt.robot.motion_dispatch_count
        res_dry = await rt.call_tool(
            "place_at_target", {"target_zone": "left_storage", "dry_run": True}, wait=True
        )
        assert res_dry.ok
        assert rt.robot.motion_dispatch_count == before_cnt

        def _hold_block() -> None:
            blk = rt.robot._objects["block_1"]
            rt.robot._ee_pos = [blk.x, blk.y, blk.z]
            rt.robot.set_gripper(0.0, target_object_id="block_1")
            rt.observation.observe_gripper()

        # 3. Simulate holding an object and place into desk_zone -> releases & passes gripper_empty verification!
        _hold_block()
        assert rt.world.snapshot().gripper_feedback.is_holding_detected

        res_zone = await rt.call_tool("place_at_target", {"target_zone": "left_storage"}, wait=True)
        assert res_zone.ok, res_zone.message
        assert res_zone.data["released"] is True
        assert res_zone.data["destination_kind"] == "desk_zone"
        assert res_zone.data["termination_reason"] == "placed_and_homed"
        assert not rt.world.snapshot().gripper_feedback.is_holding_detected
        # Default post_action="home" returns to home and gently closes empty gripper to ~20%
        assert rt.robot.read_gripper_feedback().open_ratio == pytest.approx(0.20, abs=0.02)
        home_x, home_y, home_z = rt.robot._home_pose
        ee_after = rt.robot.read_arm_state().ee_pose
        assert abs(ee_after.x - home_x) < 0.01 and abs(ee_after.z - home_z) < 0.01

        # 3b. arm_control(action="home", rest_gripper=True) tucks empty open gripper, never drops held object
        rt.robot.set_gripper(1.0)
        res_home_rest = await rt.call_tool("arm_control", {"action": "home", "rest_gripper": True}, wait=True)
        assert res_home_rest.ok and res_home_rest.data["gripper_rested"] is True
        assert rt.robot.read_gripper_feedback().open_ratio == pytest.approx(0.20, abs=0.02)

        _hold_block()
        res_home_held = await rt.call_tool("arm_control", {"action": "home", "rest_gripper": True}, wait=True)
        assert res_home_held.ok and res_home_held.data["gripper_rested"] is False
        assert rt.robot.read_gripper_feedback().is_holding_detected is True
        rt.robot.set_gripper(1.0)
        rt.observation.observe_gripper()

        # 4. Place at a recorded draft landmark (with safe approach_joints_rad)
        rt.landmarks.upsert_draft_landmark(
            SpatialLandmark(
                landmark_id="drop_tray",
                name="放置托盘",
                kind="place_zone",
                joints_rad=[0.15, -0.5, -0.5, 0.2, 0.0, 0.0],
                approach_joints_rad=[0.15, -0.35, -0.35, 0.15, 0.0, 0.0],
                ee_pose_base_link={"x": 0.30, "y": -0.10, "z": 0.08, "roll": 0.0, "pitch": 1.57, "yaw": 0.0},
                recorded_mode="simulation",
            )
        )
        _hold_block()
        res_lm = await rt.call_tool("place_at_target", {"landmark": "放置托盘"}, wait=True)
        assert res_lm.ok, res_lm.message
        assert res_lm.data["destination_kind"] == "landmark"
        assert not rt.world.snapshot().gripper_feedback.is_holding_detected

        # 5. Place at explicit plane pose (e.g., from vision_localize_plane)
        _hold_block()
        res_pose = await rt.call_tool(
            "place_at_target",
            {
                "target_pose_base": {
                    "x": 0.32,
                    "y": -0.08,
                    "z": 0.0,
                    "z_assumed": True,
                }
            },
            wait=True,
        )
        assert res_pose.ok, res_pose.message
        assert res_pose.data["destination_kind"] == "plane_pose"
        assert not rt.world.snapshot().gripper_feedback.is_holding_detected

        # 6. E-STOP blocks placement fail-closed
        _hold_block()
        rt.safety.trigger_estop("test", "estop check")
        res_estop = await rt.call_tool("place_at_target", {"target_zone": "left_storage"}, wait=True)
        assert not res_estop.ok
    finally:
        await rt.stop()

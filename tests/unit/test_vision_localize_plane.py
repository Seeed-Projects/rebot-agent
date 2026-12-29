"""Unit tests for monocular table-plane ray projection (`vision/plane_projection.py` & `vision_localize_plane`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rebot_agent.core.config import AppConfig, ArmLimitsConfig, PeripheralConfig
from rebot_agent.hardware.cameras.sources import MockRgbCameraSource
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.vision.plane_projection import project_pixel_to_plane
from rebot_agent.world.models import ArmState, CalibrationTransform

ROOT = Path(__file__).resolve().parents[2]


def test_ray_plane_projection_exact_geometry_and_degenerate_rejection():
    # Overhead eye-to-hand camera at (0.33, 0.0, 0.72) looking straight down
    t_base_cam = MockRgbCameraSource.DEFAULT_T_BASE_CAM
    k = np.array([[440.0, 0.0, 320.0], [0.0, 440.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cal = CalibrationTransform(
        version="cal-eth-exact",
        hand_eye_mode="eye_to_hand",
        hand_eye_matrix_4x4=t_base_cam.tolist(),
        intrinsics_k=k.tolist(),
        valid=True,
    )
    arm = ArmState()

    # Known target point on table z = 0.02m: (0.40, -0.06, 0.02)
    pt_base = np.array([0.40, -0.06, 0.02], dtype=np.float64)
    r_bc, p_bc = t_base_cam[:3, :3], t_base_cam[:3, 3]
    pt_cam = r_bc.T @ (pt_base - p_bc)
    u_px = k[0, 0] * (pt_cam[0] / pt_cam[2]) + k[0, 2]
    v_px = k[1, 1] * (pt_cam[1] / pt_cam[2]) + k[1, 2]

    loc = project_pixel_to_plane(
        u_norm=u_px / 640.0,
        v_norm=v_px / 480.0,
        width=640,
        height=480,
        intrinsics_k=k,
        calibration=cal,
        arm_state=arm,
        plane_z_m=0.02,
        camera_id="desk_rgbd_camera",
        mount_mode="eye_to_hand",
    )
    assert loc.point_base_m[0] == pytest.approx(0.40, abs=5e-4)
    assert loc.point_base_m[1] == pytest.approx(-0.06, abs=5e-4)
    assert loc.point_base_m[2] == pytest.approx(0.02, abs=1e-4)
    assert loc.z_assumed is True
    assert loc.depth_source == "plane_assumption"
    assert loc.ray_incidence_deg > 75.0
    assert loc.recommended_wrist_inspect_pose is not None

    # Horizontal grazing camera (+Z_cam parallel to desk XY) MUST fail closed!
    t_grazing = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.25],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    cal_grazing = CalibrationTransform(
        version="cal-grazing",
        hand_eye_mode="eye_to_hand",
        hand_eye_matrix_4x4=t_grazing.tolist(),
        valid=True,
    )
    with pytest.raises(ValueError, match="PLANE_INTERSECTION_DEGENERATE"):
        project_pixel_to_plane(
            u_norm=0.5,
            v_norm=0.5,
            width=640,
            height=480,
            intrinsics_k=k,
            calibration=cal_grazing,
            arm_state=arm,
            plane_z_m=0.0,
        )


@pytest.mark.asyncio
async def test_vision_localize_plane_tool_in_dual_rgb_topology(tmp_path: Path):
    cfg = AppConfig()
    cfg.system.mode = "simulation"
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.hardware.adapter = "mock"
    cfg.hardware.arm_limits = ArmLimitsConfig()
    cfg.calibration.valid = False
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
        PeripheralConfig(
            peripheral_id="desk_rgbd_camera",
            kind="camera",
            installed=True,
            capabilities=["camera", "rgb_camera", "fixed_camera"],
            sensor_id="desk_rgbd_camera",
            driver="mock_rgb",
            metadata={"mount": "fixed"},
        ),
    ]
    rt = RobotRuntime(cfg, root_dir=ROOT)
    await rt.start()
    try:
        # Uncalibrated -> rejected cleanly
        res_uncal = await rt.call_tool("vision_localize_plane", {"point_norm": [0.5, 0.5]})
        assert not res_uncal.ok
        assert res_uncal.error_code == "CALIBRATION_INVALID"

        # Calibrate global RGB (zero depth camera needed!)
        k = [[440.0, 0.0, 320.0], [0.0, 440.0, 240.0], [0.0, 0.0, 1.0]]
        rt.world.set_calibration(
            version="global-rgb-plane-v1",
            valid=True,
            hand_eye_mode="eye_to_hand",
            hand_eye_matrix_4x4=MockRgbCameraSource.DEFAULT_T_BASE_CAM.tolist(),
            intrinsics_k=k,
            camera_id="desk_rgbd_camera",
        )
        rt.hardware_profile.refresh_world_snapshot()

        res = await rt.call_tool(
            "vision_localize_plane",
            {"point_norm": [0.5, 0.5], "plane_z_m": 0.0, "camera": "global", "save_snapshot": False},
        )
        assert res.ok, res.message
        assert res.data["camera_id"] == "desk_rgbd_camera"
        assert res.data["z_assumed"] is True
        assert res.data["depth_source"] == "plane_assumption"
        # Optical center directly above (0.33, 0.0) -> image center projects straight to (0.33, 0.0, 0.0)
        assert res.data["point_base_m"][0] == pytest.approx(0.33, abs=2e-3)
        assert res.data["point_base_m"][1] == pytest.approx(0.0, abs=2e-3)
        inspect_pose = res.data["recommended_wrist_inspect_pose"]
        assert inspect_pose["frame_id"] == "base_link"
        assert inspect_pose["pitch"] == pytest.approx(1.5708, abs=1e-3)

        # Macro-to-micro direct aiming: pass `recommended_wrist_inspect_pose` straight to
        # `arm_control(action="move_to_pose", target_pose=...)` without calling `look_desk` first!
        move_res = await rt.call_tool(
            "arm_control",
            {"action": "move_to_pose", "target_pose": inspect_pose, "wait": True},
        )
        assert move_res.ok, move_res.message
        reached = move_res.data["reached_pose"]
        assert reached["x"] == pytest.approx(inspect_pose["x"], abs=1e-3)
        assert reached["y"] == pytest.approx(inspect_pose["y"], abs=1e-3)
        assert reached["z"] == pytest.approx(inspect_pose["z"], abs=1e-3)
        assert reached["pitch"] == pytest.approx(inspect_pose["pitch"], abs=1e-3)

        # Scalar roll/pitch/yaw override also works directly (e.g. midpoint above two targets)
        mid_res = await rt.call_tool(
            "arm_control",
            {
                "action": "move_to_pose",
                "x": 0.29,
                "y": -0.02,
                "z": 0.25,
                "roll": 0.0,
                "pitch": 1.5708,
                "yaw": -0.07,
                "wait": True,
            },
        )
        assert mid_res.ok, mid_res.message
        mid_reached = mid_res.data["reached_pose"]
        assert mid_reached["x"] == pytest.approx(0.29, abs=1e-3)
        assert mid_reached["y"] == pytest.approx(-0.02, abs=1e-3)
        assert mid_reached["z"] == pytest.approx(0.25, abs=1e-3)
        assert mid_reached["pitch"] == pytest.approx(1.5708, abs=1e-3)
        assert mid_reached["yaw"] == pytest.approx(-0.07, abs=1e-3)

        # Verify optimized builtin skills all load cleanly and guide global-camera direct aiming
        for slug in (
            "pick-and-place-rgbd",
            "grasp-rgbd",
            "pick-and-place-rgb",
            "grasp-wrist-rgb",
            "desk-inspection",
        ):
            sk = rt.skill_manager.load_skill(slug)
            assert sk is not None, f"Builtin skill '{slug}' failed to load"
            assert "vision_localize_plane" in sk.body
            assert "recommended_wrist_inspect_pose" in sk.body
    finally:
        await rt.stop()


def test_save_snapshot_and_label_map_concurrent_pruning_no_toctou(tmp_path: Path):
    """Concurrent parallel calls (e.g. parallel `vision_localize_plane` / `camera_capture`)
    must never fail with `FileNotFoundError` when auto-pruning oldest snapshots beyond
    `MAX_SAVED_CAPTURES`.
    """
    from concurrent.futures import ThreadPoolExecutor

    from rebot_agent.robot_runtime.services.captures import (
        MAX_SAVED_CAPTURES,
        _save_label_map_png,
        _save_snapshot_jpeg,
    )

    cap_dir = tmp_path / "captures"
    cap_dir.mkdir(parents=True, exist_ok=True)

    # Pre-populate directory right at MAX_SAVED_CAPTURES so every concurrent save triggers pruning
    for i in range(MAX_SAVED_CAPTURES):
        (cap_dir / f"cam_20260101_0000{i:02d}_aaaaaa.jpg").write_bytes(b"old-jpg")
        (cap_dir / f"seg_mask_20260101_0000{i:02d}_aaaaaa.png").write_bytes(b"old-png")

    def _worker_jpg(idx: int) -> str:
        path, fname = _save_snapshot_jpeg(cap_dir, f"jpg-{idx}".encode())
        assert path.name == fname
        return fname

    def _worker_png(idx: int) -> str:
        path, fname = _save_label_map_png(cap_dir, f"png-{idx}".encode())
        assert path.name == fname
        return fname

    with ThreadPoolExecutor(max_workers=12) as pool:
        jpg_results = list(pool.map(_worker_jpg, range(60)))
        png_results = list(pool.map(_worker_png, range(60)))

    assert len(jpg_results) == 60
    assert len(png_results) == 60
    assert len(list(cap_dir.glob("cam_*.jpg"))) <= MAX_SAVED_CAPTURES
    assert len(list(cap_dir.glob("seg_mask_*.png"))) <= MAX_SAVED_CAPTURES

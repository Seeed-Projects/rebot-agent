"""Unit & integration tests for Calibrated Dual-RGB / Active Wrist-Stereo Grasp (`calibrated_rgb`).

All paths are strictly isolated under `tmp_path` (Hard Invariant #7).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from rebot_agent.core.config import AppConfig, ArmLimitsConfig, PeripheralConfig, load_config
from rebot_agent.hardware.base import MotionCommand, MotionCommandType
from rebot_agent.hardware.cameras.base import CameraIntrinsicsModel
from rebot_agent.hardware.cameras.sources import CameraDescriptor, CameraSource, RgbFramePacket
from rebot_agent.manipulation.calibrated_rgb_grasp import (
    compute_lateral_stereo_candidates,
    compute_optimal_wrist_hover_pose,
    estimate_grasp_footprint_from_mask,
    match_epipolar_template_stereo,
)
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.safety.motion_guard import MotionGuard
from rebot_agent.safety.states import SafetyState
from rebot_agent.world.models import ArmState, CalibrationTransform, Pose3D, SensorHealth, WorldSnapshot

ROOT = Path(__file__).resolve().parents[2]

# Realistic B601-DM calibrated wrist (`eye_in_hand`) & global (`eye_to_hand`) parameters
WRIST_K = np.array(
    [[487.3065, 0.0, 296.4931], [0.0, 487.9322, 244.5661], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
WRIST_DIST = np.array([0.076, -0.009, -0.0004, -0.0025, 0.071], dtype=np.float64)
WRIST_T_EE_CAM = np.array(
    [
        [0.024608, -0.483589, 0.874949, -0.105339],
        [-0.999568, 0.002174, 0.029314, -0.001234],
        [-0.016078, -0.875293, -0.483326, 0.083831],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

GLOBAL_K = np.array(
    [[498.1730, 0.0, 314.8624], [0.0, 500.4527, 234.0843], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
GLOBAL_DIST = np.array([0.1626, -0.2396, -0.0017, 0.0069, 0.1349], dtype=np.float64)
GLOBAL_T_BASE_CAM = np.array(
    [
        [0.752903, 0.631354, -0.185820, 0.553402],
        [0.630025, -0.609794, 0.480854, -0.221287],
        [0.190278, -0.479108, -0.856884, 0.575728],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def _render_projected_box(
    *,
    center_xy: tuple[float, float],
    length_m: float,
    width_m: float,
    height_m: float,
    yaw_rad: float,
    t_base_cam: np.ndarray,
    k_mat: np.ndarray,
    dist_coeffs: np.ndarray,
    width: int = 640,
    height: int = 480,
    bgr_top: tuple[int, int, int] = (75, 220, 80),
    noise_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a 3D green rectangular block on a textured dark desk using exact pinhole + distortion."""
    rng = np.random.default_rng(noise_seed)
    img = rng.integers(24, 38, size=(height, width, 3), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=bool)

    cx, cy = center_xy
    hl, hw = 0.5 * length_m, 0.5 * width_m
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    # Local corners in base_link: length along +X_local (yaw_rad), width along +Y_local (yaw_rad + pi/2)
    local_corners = [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)]
    top_pts = np.array(
        [[cx + lx * c - ly * s, cy + lx * s + ly * c, height_m] for lx, ly in local_corners],
        dtype=np.float64,
    )
    bot_pts = np.array(
        [[cx + lx * c - ly * s, cy + lx * s + ly * c, 0.0] for lx, ly in local_corners],
        dtype=np.float64,
    )

    r_bc = t_base_cam[:3, :3]
    p_bc = t_base_cam[:3, 3]

    def _proj(pts_b: np.ndarray) -> np.ndarray | None:
        pts_c = (pts_b - p_bc[None, :]) @ r_bc
        if np.any(pts_c[:, 2] <= 0.04):
            return None
        uv, _ = cv2.projectPoints(
            pts_c.reshape(-1, 1, 3),
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
            k_mat,
            dist_coeffs,
        )
        return np.rint(uv.reshape(-1, 2)).astype(np.int32)

    uv_top = _proj(top_pts)
    uv_bot = _proj(bot_pts)
    if uv_top is None or uv_bot is None:
        return img, mask

    # Draw side faces slightly darker (painter's order: sides then top face)
    bgr_side = tuple(max(0, int(v * 0.72)) for v in bgr_top)
    for i in range(4):
        j = (i + 1) % 4
        quad = np.array([uv_bot[i], uv_bot[j], uv_top[j], uv_top[i]], dtype=np.int32)
        cv2.fillConvexPoly(img, quad, bgr_side, cv2.LINE_AA)
        cv2.fillConvexPoly(mask.view(np.uint8), quad, 1)

    cv2.fillConvexPoly(img, uv_top, bgr_top, cv2.LINE_AA)
    cv2.fillConvexPoly(mask.view(np.uint8), uv_top, 1)
    # Draw crisp inner top-face border so top surface has realistic edge contrast
    cv2.polylines(img, [uv_top], True, (110, 245, 115), 1, cv2.LINE_AA)
    return img, mask


class _SyntheticCalibratedRgbSource(CameraSource):
    """Test CameraSource that dynamically renders a 3D tabletop block from live robot FK."""

    def __init__(
        self,
        desc: CameraDescriptor,
        *,
        robot: Any,
        calibration: CalibrationTransform,
        k_mat: np.ndarray,
        dist_coeffs: np.ndarray,
        block_spec: dict[str, Any],
    ) -> None:
        super().__init__(desc)
        self._robot = robot
        self._calibration = calibration
        self._k = k_mat.copy()
        self._dist = dist_coeffs.copy()
        self._block = block_spec
        self._seq = 0
        self._online = True

    def connect(self) -> bool:
        self._online = True
        return True

    def close(self) -> None:
        self._online = False

    def is_online(self) -> bool:
        return self._online

    def get_intrinsics(self) -> CameraIntrinsicsModel:
        return CameraIntrinsicsModel(
            width=self.descriptor.width,
            height=self.descriptor.height,
            fx=float(self._k[0, 0]),
            fy=float(self._k[1, 1]),
            cx=float(self._k[0, 2]),
            cy=float(self._k[1, 2]),
            dist_coeffs=self._dist.tolist(),
            camera_frame=self.descriptor.camera_frame,
        )

    def read_rgb(self, timeout_s: float = 0.20) -> RgbFramePacket | None:
        arm = self._robot.read_arm_state()
        t_bc = self._calibration.camera_to_base_matrix(ee_pose=arm.ee_pose)
        self._seq += 1
        img, _mask = _render_projected_box(
            center_xy=self._block["center_xy"],
            length_m=self._block["length_m"],
            width_m=self._block["width_m"],
            height_m=self._block["height_m"],
            yaw_rad=self._block["yaw_rad"],
            t_base_cam=t_bc,
            k_mat=self._k,
            dist_coeffs=self._dist,
            width=self.descriptor.width,
            height=self.descriptor.height,
            noise_seed=100 + self._seq,
        )
        return RgbFramePacket(
            rgb_bgr=img,
            camera_id=self.camera_id,
            mount_mode=self.descriptor.mount_mode,
            timestamp_monotonic=time.monotonic(),
            seq=self._seq,
            intrinsics_k=self._k.copy(),
            dist_coeffs=self._dist.copy(),
            meta={"live": True, "source": "synthetic_calibrated_rgb"},
        )

    def read_sensor_health(self) -> SensorHealth:
        return SensorHealth(
            sensor_id=self.descriptor.sensor_id or self.camera_id,
            status="online" if self._online else "offline",
            safety_critical=False,
            fps=30.0,
        )


@pytest.mark.parametrize(
    ("center_xy", "length_m", "width_m", "height_m", "yaw_rad"),
    [
        ((0.285, -0.072), 0.036, 0.036, 0.035, 0.45),  # 3.5 cm green cube (like real desk!)
        ((0.320, 0.060), 0.075, 0.022, 0.014, -0.55),  # 1.4 cm low-profile rectangular bar
        ((0.270, 0.020), 0.045, 0.045, 0.075, 0.15),   # 7.5 cm tall cup/box
    ],
)
def test_epipolar_stereo_and_footprint_metric_accuracy(
    center_xy: tuple[float, float],
    length_m: float,
    width_m: float,
    height_m: float,
    yaw_rad: float,
):
    wrist_cal = CalibrationTransform(
        version="wrist-rgb-test",
        hand_eye_mode="eye_in_hand",
        hand_eye_matrix_4x4=WRIST_T_EE_CAM.tolist(),
        intrinsics_k=WRIST_K.tolist(),
        valid=True,
    )
    hover1 = compute_optimal_wrist_hover_pose(
        center_xy,
        z_est_m=0.015,
        hover_z_m=0.18,
        wrist_calib=wrist_cal,
        intrinsics_k=WRIST_K,
        width=640,
        height=480,
    )
    cands = compute_lateral_stereo_candidates(hover1, primary_shift_m=0.070)
    assert cands, "Expected at least one lateral stereo pose candidate"
    hover2 = cands[0]

    t_bc1 = wrist_cal.camera_to_base_matrix(ee_pose=hover1)
    t_bc2 = wrist_cal.camera_to_base_matrix(ee_pose=hover2)

    img1, mask1 = _render_projected_box(
        center_xy=center_xy,
        length_m=length_m,
        width_m=width_m,
        height_m=height_m,
        yaw_rad=yaw_rad,
        t_base_cam=t_bc1,
        k_mat=WRIST_K,
        dist_coeffs=WRIST_DIST,
        noise_seed=101,
    )
    img2, _mask2 = _render_projected_box(
        center_xy=center_xy,
        length_m=length_m,
        width_m=width_m,
        height_m=height_m,
        yaw_rad=yaw_rad,
        t_base_cam=t_bc2,
        k_mat=WRIST_K,
        dist_coeffs=WRIST_DIST,
        noise_seed=202,
    )

    ys, xs = np.nonzero(mask1)
    assert xs.size > 100
    uv1 = (float(np.median(xs)), float(np.median(ys)))
    bbox1 = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    epi = match_epipolar_template_stereo(
        img1,
        mask1,
        uv1,
        bbox1,
        t_bc1,
        img2,
        t_bc2,
        intrinsics_k=WRIST_K,
        dist_coeffs=WRIST_DIST,
    )
    assert epi is not None and epi.ok, f"Epipolar match failed: {epi}"
    assert epi.score >= 0.80
    assert epi.skew_m < 0.008

    # Metric 3D accuracy across flat, cube, and tall targets:
    # Effective stereo surface height lies on visible top+side surface in [0.40*H, H+8mm]
    # and the resulting grasp Z lands squarely on the physical body of the object!
    assert abs(float(epi.point_3d_m[0]) - center_xy[0]) < 0.010
    assert abs(float(epi.point_3d_m[1]) - center_xy[1]) < 0.010
    z_tri = float(epi.point_3d_m[2])
    assert 0.40 * height_m <= z_tri <= height_m + 0.008
    z_grasp = max(0.005, z_tri - min(0.014, 0.35 * z_tri))
    assert 0.005 <= z_grasp <= height_m - 0.004

    # Oriented footprint width & yaw estimation (side-wall projection elongates est_l on tall objects,
    # while shorter grasp axis `est_w` remains tightly faithful to true jaw width)
    _fp_xy, est_w, est_l, est_yaw = estimate_grasp_footprint_from_mask(
        mask1,
        t_base_cam=t_bc1,
        intrinsics_k=WRIST_K,
        dist_coeffs=WRIST_DIST,
        plane_z_m=float(epi.point_3d_m[2]),
    )
    assert abs(est_w - width_m) < 0.012
    assert est_l >= length_m - 0.012
    if length_m > width_m * 1.4:
        # Rectangular object yaw must match modulo pi
        diff = abs(math.atan2(math.sin(est_yaw - yaw_rad), math.cos(est_yaw - yaw_rad)))
        diff = min(diff, abs(math.pi - diff))
        assert math.degrees(diff) < 12.0


def test_dual_rgb_config_uses_calibrated_rgb_while_default_b601_keeps_student6d():
    dual_cfg = load_config("configs/hardware_b601_dm_dual_rgb.yaml", root_dir=ROOT)
    assert dual_cfg.grasp.enabled is True
    assert dual_cfg.grasp.is_wrist_rgb_enabled() is True
    assert dual_cfg.grasp.backend == "calibrated_rgb"

    single_cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=ROOT)
    assert single_cfg.grasp.backend == "student6d"


def test_motion_guard_allows_calibrated_rgb_floor_z_safely(tmp_path: Path):
    cfg = AppConfig()
    cfg.system.mode = "simulation"
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.workspace.safe_workspace_bounds.z_min = 0.020
    cfg.grasp.rgbd.floor_z_m = 0.005

    guard = MotionGuard(cfg)
    snap = WorldSnapshot(
        arm=ArmState(sampled_at=time.monotonic()),
        calibration_valid=True,
        calibration_version="wrist-rgb",
    )
    low_pose = Pose3D(
        x=0.28,
        y=-0.05,
        z=0.012,
        roll=0.0,
        pitch=math.pi / 2.0,
        yaw=0.0,
        source="calibrated_rgb_grasp",
        calibration_version="wrist-rgb",
    )

    ok_cmd = MotionCommand(
        command_type=MotionCommandType.MOVE_POSE,
        target_pose=low_pose,
        requires_calibration_check=True,
        metadata={"source": "calibrated_rgb_grasp", "allow_grasp_floor_z": True},
    )
    assert guard.validate(
        ok_cmd, safety_state=SafetyState.SAFE_IDLE, world=snap, monitor_heartbeat_age_sec=0.05, motion_blocked=False
    ).allowed is True

    too_low = MotionCommand(
        command_type=MotionCommandType.MOVE_POSE,
        target_pose=low_pose.model_copy(update={"z": 0.002}),
        requires_calibration_check=True,
        metadata={"source": "calibrated_rgb_grasp", "allow_grasp_floor_z": True},
    )
    assert guard.validate(
        too_low, safety_state=SafetyState.SAFE_IDLE, world=snap, monitor_heartbeat_age_sec=0.05, motion_blocked=False
    ).allowed is False


@pytest.mark.asyncio
async def test_calibrated_rgb_grasp_end_to_end_dual_rgb_runtime(tmp_path: Path):
    """End-to-end test inside isolated RobotRuntime:
    - Starts at horizontal home pose (target NOT visible in wrist camera)
    - Uses calibrated global RGB to locate the green cube & fly wrist to optimal hover
    - Uses active lateral wrist stereo to triangulate true 3D height & grasp pose
    - Executes guarded approach -> descent -> close -> lift -> holding verification
    - Also verifies dry_run (zero motion), uncalibrated rejection, and ESTOP blocking.
    """
    cfg = AppConfig()
    cfg.system.mode = "simulation"
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.hardware.adapter = "mock"
    cfg.hardware.arm_limits = ArmLimitsConfig()
    cfg.grasp.enabled = True
    cfg.grasp.wrist_rgb_enabled = True
    cfg.grasp.backend = "calibrated_rgb"
    cfg.grasp.rgbd.enabled = False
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
        # Disable local FastSAM/VLM in unit test to verify pure deterministic HSV + epipolar pipeline fast
        backend = rt.grasp_backends.get("calibrated_rgb")
        assert backend is not None
        backend.segmenter = None
        backend.detector = None

        block_spec = {
            "center_xy": (0.285, -0.070),
            "length_m": 0.036,
            "width_m": 0.036,
            "height_m": 0.035,
            "yaw_rad": 0.35,
        }

        # Register synthetic calibrated wrist & global RGB cameras
        wrist_cal = CalibrationTransform(
            version="wrist-rgb-v1",
            hand_eye_mode="eye_in_hand",
            hand_eye_matrix_4x4=WRIST_T_EE_CAM.tolist(),
            intrinsics_k=WRIST_K.tolist(),
            valid=True,
        )
        global_cal = CalibrationTransform(
            version="global-rgb-v1",
            hand_eye_mode="eye_to_hand",
            hand_eye_matrix_4x4=GLOBAL_T_BASE_CAM.tolist(),
            intrinsics_k=GLOBAL_K.tolist(),
            valid=True,
        )

        wrist_src = _SyntheticCalibratedRgbSource(
            CameraDescriptor(
                camera_id="camera",
                label="Wrist RGB",
                mount_mode="eye_in_hand",
                modality="rgb",
                driver="synthetic_rgb",
                width=640,
                height=480,
                is_simulation=True,
                capabilities=["camera", "rgb_camera", "wrist_camera"],
            ),
            robot=rt.robot,
            calibration=wrist_cal,
            k_mat=WRIST_K,
            dist_coeffs=WRIST_DIST,
            block_spec=block_spec,
        )
        global_src = _SyntheticCalibratedRgbSource(
            CameraDescriptor(
                camera_id="desk_rgbd_camera",
                label="Global RGB",
                mount_mode="eye_to_hand",
                modality="rgb",
                driver="synthetic_rgb",
                width=640,
                height=480,
                is_simulation=True,
                capabilities=["camera", "rgb_camera", "fixed_camera"],
            ),
            robot=rt.robot,
            calibration=global_cal,
            k_mat=GLOBAL_K,
            dist_coeffs=GLOBAL_DIST,
            block_spec=block_spec,
        )
        rt.cameras.register_source("camera", wrist_src)
        rt.cameras.register_source("desk_rgbd_camera", global_src)

        # 1. Uncalibrated -> rejected cleanly with CALIBRATION_INVALID
        res_uncal = await rt.call_tool("grasp_wrist_rgb", {"target_query": "绿色木块", "wait": True})
        assert not res_uncal.ok
        assert res_uncal.error_code == "CALIBRATION_INVALID"

        # Apply both per-camera calibrations
        rt.world.set_calibration(
            version=wrist_cal.version,
            valid=True,
            hand_eye_mode="eye_in_hand",
            hand_eye_matrix_4x4=WRIST_T_EE_CAM.tolist(),
            intrinsics_k=WRIST_K.tolist(),
            camera_id="camera",
            set_as_primary=False,
        )
        rt.world.set_calibration(
            version=global_cal.version,
            valid=True,
            hand_eye_mode="eye_to_hand",
            hand_eye_matrix_4x4=GLOBAL_T_BASE_CAM.tolist(),
            intrinsics_k=GLOBAL_K.tolist(),
            camera_id="desk_rgbd_camera",
            set_as_primary=True,
        )
        rt.hardware_profile.refresh_world_snapshot()

        # 2. Dry-run executes ZERO physical motion and returns global estimate
        pose_before_dry = rt.robot.read_arm_state().ee_pose
        res_dry = await rt.call_tool(
            "grasp_wrist_rgb", {"target_query": "绿色木块", "dry_run": True, "wait": True}
        )
        assert res_dry.ok, res_dry.message
        assert res_dry.data["backend_used"] == "calibrated_rgb"
        assert res_dry.data["termination_reason"] == "dry_run_completed"
        assert res_dry.data["steps_executed"] == 0
        assert res_dry.data["reported_held"] is False
        pose_after_dry = rt.robot.read_arm_state().ee_pose
        assert pose_before_dry.distance_to(pose_after_dry) < 1e-6

        # 3. Full calibrated dual-RGB grasp starting from horizontal home pose!
        # Simulate physical gripping resistance on close via a custom GripperFeedback hook
        rt.robot.set_gripper(1.0)
        holding_state = {"held": False, "open_ratio": 1.0}
        orig_set_gripper = rt.robot.set_gripper
        orig_read_grip = rt.robot.read_gripper_feedback

        def _sim_set_gripper(open_ratio: float, **kwargs: Any):
            res = orig_set_gripper(open_ratio, **kwargs)
            holding_state["open_ratio"] = float(open_ratio)
            holding_state["held"] = bool(open_ratio <= 0.1 and holding_state.get("object_present", True))
            return res

        def _sim_read_grip():
            fb = orig_read_grip()
            return fb.model_copy(
                update={
                    "open_ratio": 0.45 if holding_state["held"] else holding_state["open_ratio"],
                    "is_holding_detected": holding_state["held"],
                    "sampled_at": time.monotonic(),
                }
            )

        holding_state["object_present"] = True
        rt.robot.set_gripper = _sim_set_gripper  # type: ignore[method-assign]
        rt.robot.read_gripper_feedback = _sim_read_grip  # type: ignore[method-assign]

        res_grasp = await rt.call_tool(
            "grasp_wrist_rgb",
            {"target_query": "绿色木块", "post_action": "hold", "wait": True},
        )
        assert res_grasp.ok, res_grasp.message
        assert res_grasp.data["backend_used"] == "calibrated_rgb"
        assert res_grasp.data["reported_held"] is True
        assert res_grasp.data["steps_executed"] >= 6
        assert res_grasp.data["trace_dir"] is not None
        assert Path(res_grasp.data["trace_dir"]).is_file()
        assert Path(res_grasp.data["trace_dir"]).is_relative_to(tmp_path)

        # Final lifted arm pose XY must align with the real green cube center!
        final_ee = rt.robot.read_arm_state().ee_pose
        assert abs(final_ee.x - block_spec["center_xy"][0]) < 0.010
        assert abs(final_ee.y - block_spec["center_xy"][1]) < 0.010
        assert final_ee.z > 0.12

        # 4. Empty grasp returns GRASP_EMPTY cleanly without retrying
        holding_state["object_present"] = False
        holding_state["held"] = False
        rt.robot.set_gripper(1.0)
        rt.world.update_gripper_feedback(rt.robot.read_gripper_feedback())
        res_empty = await rt.call_tool(
            "grasp_wrist_rgb", {"target_query": "绿色木块", "post_action": "hold", "wait": True}
        )
        assert not res_empty.ok
        assert res_empty.error_code == "GRASP_EMPTY"

        # 5. E-Stop blocks calibrated_rgb grasp fail-closed
        holding_state["object_present"] = True
        holding_state["held"] = False
        rt.robot.set_gripper(1.0)
        rt.world.update_gripper_feedback(rt.robot.read_gripper_feedback())
        rt.safety.trigger_estop(source="test", reason="test estop")
        res_estop = await rt.call_tool(
            "grasp_wrist_rgb", {"target_query": "绿色木块", "wait": True}
        )
        assert not res_estop.ok
    finally:
        await rt.stop()

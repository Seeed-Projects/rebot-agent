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
    _mask_to_observation,
    compute_lateral_stereo_candidates,
    compute_optimal_wrist_hover_pose,
    estimate_grasp_footprint_from_mask,
    match_epipolar_template_stereo,
    pixel_to_base_ray,
    rank_stereo_pose2_candidates,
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
    base_z_m: float = 0.0,
    pedestal_spec: dict[str, Any] | None = None,
    width: int = 640,
    height: int = 480,
    bgr_top: tuple[int, int, int] = (75, 220, 80),
    noise_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a 3D rectangular block (optionally stacked on a textured pedestal/book) with pinhole+distortion."""
    rng = np.random.default_rng(noise_seed)
    img = rng.integers(24, 38, size=(height, width, 3), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=bool)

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

    # Optional elevated textured pedestal/notebook underneath the object (different depth!)
    if pedestal_spec is not None:
        pcx, pcy = pedestal_spec["center_xy"]
        phl, phw = 0.5 * pedestal_spec["length_m"], 0.5 * pedestal_spec["width_m"]
        pz = float(pedestal_spec["top_z_m"])
        p_corners = [(-phl, -phw), (phl, -phw), (phl, phw), (-phl, phw)]
        p_top = np.array([[pcx + lx, pcy + ly, pz] for lx, ly in p_corners], dtype=np.float64)
        uv_ptop = _proj(p_top)
        if uv_ptop is not None:
            cv2.fillConvexPoly(img, uv_ptop, (210, 222, 215), cv2.LINE_AA)
            # Draw high-contrast notebook ruling lines at pedestal depth pz (multi-depth clutter!)
            for frac in np.linspace(-0.85, 0.85, 11):
                line_3d = np.array(
                    [[pcx + frac * phl, pcy - phw, pz], [pcx + frac * phl, pcy + phw, pz]],
                    dtype=np.float64,
                )
                uv_ln = _proj(line_3d)
                if uv_ln is not None:
                    cv2.line(img, tuple(uv_ln[0]), tuple(uv_ln[1]), (140, 145, 140), 1, cv2.LINE_AA)
            # Dark spine line beside the object (like Gallery notebook)
            spine_3d = np.array(
                [[pcx - phl, pcy + 0.015, pz], [pcx + phl, pcy + 0.015, pz]], dtype=np.float64
            )
            uv_sp = _proj(spine_3d)
            if uv_sp is not None:
                cv2.line(img, tuple(uv_sp[0]), tuple(uv_sp[1]), (45, 45, 45), 3, cv2.LINE_AA)

    cx, cy = center_xy
    hl, hw = 0.5 * length_m, 0.5 * width_m
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    # Local corners in base_link: length along +X_local (yaw_rad), width along +Y_local (yaw_rad + pi/2)
    local_corners = [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)]
    top_pts = np.array(
        [[cx + lx * c - ly * s, cy + lx * s + ly * c, base_z_m + height_m] for lx, ly in local_corners],
        dtype=np.float64,
    )
    bot_pts = np.array(
        [[cx + lx * c - ly * s, cy + lx * s + ly * c, base_z_m] for lx, ly in local_corners],
        dtype=np.float64,
    )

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
            base_z_m=float(self._block.get("base_z_m", 0.0)),
            pedestal_spec=self._block.get("pedestal_spec"),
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
    assert epi.score >= 0.72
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


def test_b601_rgb_configs_default_to_calibrated_rgb_backend():
    for rel_path in (
        "configs/hardware_b601_dm_dual_rgb.yaml",
        "configs/hardware_b601_dm.yaml",
        "configs/sim_mujoco_b601_dm.yaml",
    ):
        cfg = load_config(rel_path, root_dir=ROOT)
        assert cfg.grasp.enabled is True, rel_path
        assert cfg.grasp.is_wrist_rgb_enabled() is True, rel_path
        assert cfg.grasp.backend == "calibrated_rgb", rel_path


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


def test_mask_to_observation_general_shapes_obb_and_concave_core():
    """Verify segmentation center selection adapts cleanly to diverse object geometries:
    - Convex / elongated straight tools (box, pen, screwdriver) -> OBB center
    - Stray mask noise -> automatically filtered to largest connected component
    - Concave L-shaped / curved tools (scissors, pliers) -> interior distance-transform core
      strictly inside solid object material (never empty air).
    """
    # 1. Rotated rectangular tool + stray disconnected noise speck
    mask_rect = np.zeros((480, 640), dtype=np.uint8)
    pts = cv2.boxPoints(((310.0, 220.0), (140.0, 28.0), 35.0)).astype(np.int32)
    cv2.fillConvexPoly(mask_rect, pts, 1)
    mask_rect[10:18, 10:18] = 1  # stray noise blob far away
    obs_rect = _mask_to_observation(mask_rect > 0, method="fastsam_mask")
    assert obs_rect.center_kind == "obb"
    assert abs(obs_rect.centroid_uv_px[0] - 310.0) < 2.5
    assert abs(obs_rect.centroid_uv_px[1] - 220.0) < 2.5

    # 2. Thin concave L-shaped / C-shaped tool whose OBB center & centroid lie OUTSIDE the mask
    mask_L = np.zeros((480, 640), dtype=np.uint8)
    mask_L[100:260, 200:224] = 1  # vertical leg
    mask_L[236:260, 200:360] = 1  # horizontal leg
    obs_L = _mask_to_observation(mask_L > 0, method="fastsam_mask")
    assert obs_L.center_kind == "dt_core"
    cu, cv_p = int(round(obs_L.centroid_uv_px[0])), int(round(obs_L.centroid_uv_px[1]))
    assert bool(mask_L[cv_p, cu]) is True, "Concave tool center must lie strictly inside solid object"


def test_elevated_stacked_object_inward_shift_and_masked_epipolar_accuracy():
    """Reproduce real `sub_cfdd68f015` scenario:
    - 3.5 cm green cube stacked on a 7.5 cm textured notebook pedestal (`z_top = 11.0 cm`)
    - Arm hovering at `look_desk` (`z = 16.3 cm`, `y = 0.0`), object off-center right (`y = -0.025 m`)
    Verifies:
    1. `rank_stereo_pose2_candidates` picks the INWARD lateral shift (NOT pushing out the right edge)
       and adapts baseline for close/large targets.
    2. Foreground-masked epipolar stereo rejects the printed notebook lines at `z = 7.5 cm` and
       recovers the true elevated surface height `z_top ~= 10-11 cm` + true width `~36 mm`.
    """
    wrist_cal = CalibrationTransform(
        version="wrist-rgb-elev",
        hand_eye_mode="eye_in_hand",
        hand_eye_matrix_4x4=WRIST_T_EE_CAM.tolist(),
        intrinsics_k=WRIST_K.tolist(),
        valid=True,
    )
    look_desk_pose = Pose3D(
        x=0.243, y=0.0, z=0.163, roll=0.0, pitch=math.pi / 2.0, yaw=0.0, calibration_version="wrist-rgb-elev"
    )
    pedestal = {"center_xy": (0.245, -0.01), "length_m": 0.16, "width_m": 0.22, "top_z_m": 0.075}
    obj_xy = (0.248, -0.024)  # off-center right in wrist camera!
    base_z = 0.075
    obj_h = 0.035

    t_bc1 = wrist_cal.camera_to_base_matrix(ee_pose=look_desk_pose)
    img1, mask1 = _render_projected_box(
        center_xy=obj_xy,
        length_m=0.036,
        width_m=0.036,
        height_m=obj_h,
        yaw_rad=0.30,
        base_z_m=base_z,
        pedestal_spec=pedestal,
        t_base_cam=t_bc1,
        k_mat=WRIST_K,
        dist_coeffs=WRIST_DIST,
        noise_seed=301,
    )
    obs1 = _mask_to_observation(mask1, method="fastsam_mask")
    assert obs1.centroid_uv_px[0] > 340.0  # confirm target starts off-center right like sub_cfdd68f015

    o1, d1 = pixel_to_base_ray(
        obs1.centroid_uv_px[0], obs1.centroid_uv_px[1], intrinsics_k=WRIST_K, dist_coeffs=WRIST_DIST, t_base_cam=t_bc1
    )
    z_max_search = min(0.22, max(0.14, look_desk_pose.z - 0.015))
    ranked = rank_stereo_pose2_candidates(
        look_desk_pose,
        o1=o1,
        d1=d1,
        obs1=obs1,
        wrist_calib=wrist_cal,
        intrinsics_k=WRIST_K,
        dist_coeffs=WRIST_DIST,
        width=640,
        height=480,
        z_max_m=z_max_search,
    )
    assert ranked, "Expected ranked stereo Pose 2 candidates"
    best_pose2, best_margin, _dir = ranked[0]
    # Moving arm toward -Y pulls the right-side target INWARD toward image center!
    assert best_pose2.y < look_desk_pose.y
    assert best_margin >= 0.14

    t_bc2 = wrist_cal.camera_to_base_matrix(ee_pose=best_pose2)
    img2, _mask2 = _render_projected_box(
        center_xy=obj_xy,
        length_m=0.036,
        width_m=0.036,
        height_m=obj_h,
        yaw_rad=0.30,
        base_z_m=base_z,
        pedestal_spec=pedestal,
        t_base_cam=t_bc2,
        k_mat=WRIST_K,
        dist_coeffs=WRIST_DIST,
        noise_seed=302,
    )

    epi = match_epipolar_template_stereo(
        img1,
        obs1.mask,
        obs1.centroid_uv_px,
        obs1.bbox_px,
        t_bc1,
        img2,
        t_bc2,
        intrinsics_k=WRIST_K,
        dist_coeffs=WRIST_DIST,
        z_min_m=-0.005,
        z_max_m=z_max_search,
    )
    assert epi is not None and epi.ok, f"Elevated stacked stereo failed: {epi}"
    assert epi.score >= 0.72
    z_est = float(epi.point_3d_m[2])
    # Must recover the elevated height (~9.5-11 cm), NEVER falling back to desk (1.5 cm)!
    assert base_z + 0.45 * obj_h <= z_est <= base_z + obj_h + 0.010

    # Width at recovered elevated height must stay faithful to true 36 mm (not inflated 66 mm)
    _fp, est_w, _est_l, _yaw = estimate_grasp_footprint_from_mask(
        obs1.mask, t_base_cam=t_bc1, intrinsics_k=WRIST_K, dist_coeffs=WRIST_DIST, plane_z_m=z_est
    )
    assert abs(est_w - 0.036) < 0.010

    z_grasp = max(0.005, z_est - min(0.008, 0.25 * min(z_est, max(0.012, est_w))))
    assert z_grasp > base_z + 0.008, f"Grasp Z {z_grasp:.4f}m would collide with pedestal at {base_z}m!"


@pytest.mark.asyncio
async def test_calibrated_rgb_fail_closed_on_uncertain_depth_and_elevated_bbox_only(tmp_path: Path):
    """Verify two critical real-world behaviors in isolated RobotRuntime:
    1. Elevated object grasped cleanly from `look_desk` with ONLY `bbox_norm` (no `target_query`),
       never descending into the 7.5 cm pedestal underneath.
    2. Fail-closed safety: when View 2 cannot match (occluded/corrupted frame, low NCC) and no
       global triangulation exists, backend retries opposite shift then ABORTS cleanly with
       `LOCALIZATION_FAILED` (`stereo_depth_uncertain`) instead of blindly ramming down to z=1.5cm!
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
        PeripheralConfig(peripheral_id="gripper", kind="gripper", installed=True, capabilities=["gripper"]),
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

    rt = RobotRuntime(cfg, root_dir=ROOT)
    await rt.start()
    try:
        backend = rt.grasp_backends.get("calibrated_rgb")
        assert backend is not None
        backend.segmenter = None
        backend.detector = None

        wrist_cal = CalibrationTransform(
            version="wrist-rgb-v2",
            hand_eye_mode="eye_in_hand",
            hand_eye_matrix_4x4=WRIST_T_EE_CAM.tolist(),
            intrinsics_k=WRIST_K.tolist(),
            valid=True,
        )
        pedestal = {"center_xy": (0.245, -0.01), "length_m": 0.16, "width_m": 0.22, "top_z_m": 0.075}
        block_spec = {
            "center_xy": (0.248, -0.024),
            "length_m": 0.036,
            "width_m": 0.036,
            "height_m": 0.035,
            "base_z_m": 0.075,
            "pedestal_spec": pedestal,
            "yaw_rad": 0.25,
        }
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
        rt.cameras.register_source("camera", wrist_src)
        rt.world.set_calibration(
            version=wrist_cal.version,
            valid=True,
            hand_eye_mode="eye_in_hand",
            hand_eye_matrix_4x4=WRIST_T_EE_CAM.tolist(),
            intrinsics_k=WRIST_K.tolist(),
            camera_id="camera",
            set_as_primary=True,
        )
        rt.hardware_profile.refresh_world_snapshot()

        # Position arm at look_desk (z=0.163m, y=0.0) just like sub_cfdd68f015
        rt.robot.move_pose(
            Pose3D(x=0.243, y=0.0, z=0.163, roll=0.0, pitch=math.pi / 2.0, yaw=0.0, calibration_version=wrist_cal.version)
        )
        # Render initial look_desk frame to compute exact wrist bbox_norm (no target_query!)
        t_bc_init = wrist_cal.camera_to_base_matrix(ee_pose=rt.robot.read_arm_state().ee_pose)
        _img0, mask0 = _render_projected_box(
            center_xy=block_spec["center_xy"],
            length_m=block_spec["length_m"],
            width_m=block_spec["width_m"],
            height_m=block_spec["height_m"],
            yaw_rad=block_spec["yaw_rad"],
            base_z_m=block_spec["base_z_m"],
            pedestal_spec=pedestal,
            t_base_cam=t_bc_init,
            k_mat=WRIST_K,
            dist_coeffs=WRIST_DIST,
        )
        obs0 = _mask_to_observation(mask0, method="exact")

        # Track lowest Z ever commanded to move_pose to prove we NEVER crash into the 7.5 cm pedestal!
        min_z_seen = {"z": 999.0}
        orig_move_pose = rt.robot.move_pose

        def _track_move_pose(pose: Pose3D, **kwargs: Any):
            min_z_seen["z"] = min(min_z_seen["z"], float(pose.z))
            return orig_move_pose(pose, **kwargs)

        holding_state = {"held": False, "open_ratio": 1.0}
        orig_set_grip = rt.robot.set_gripper
        orig_read_grip = rt.robot.read_gripper_feedback

        def _sim_set_grip(open_ratio: float, **kwargs: Any):
            res = orig_set_grip(open_ratio, **kwargs)
            holding_state["open_ratio"] = float(open_ratio)
            holding_state["held"] = bool(open_ratio <= 0.1)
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

        rt.robot.move_pose = _track_move_pose  # type: ignore[method-assign]
        rt.robot.set_gripper = _sim_set_grip  # type: ignore[method-assign]
        rt.robot.read_gripper_feedback = _sim_read_grip  # type: ignore[method-assign]

        # 1. Grasp elevated object with ONLY bbox_norm (no target_query)
        res_elev = await rt.call_tool(
            "grasp_wrist_rgb",
            {"bbox_norm": obs0.bbox_norm, "post_action": "hold", "wait": True},
        )
        assert res_elev.ok, res_elev.message
        assert res_elev.data["backend_used"] == "calibrated_rgb"
        assert res_elev.data["reported_held"] is True
        # Must NEVER descend into the 7.5 cm pedestal!
        assert min_z_seen["z"] > 0.080, f"Arm descended too low ({min_z_seen['z']:.4f}m) into 7.5cm pedestal!"

        # 2. Fail-closed test: corrupt View 2 frames (blank noise) -> must retry opposite side & abort safely!
        holding_state["held"] = False
        rt.robot.set_gripper(1.0)
        rt.world.update_gripper_feedback(rt.robot.read_gripper_feedback())
        rt.robot.move_pose(
            Pose3D(x=0.243, y=0.0, z=0.163, roll=0.0, pitch=math.pi / 2.0, yaw=0.0, calibration_version=wrist_cal.version)
        )
        min_z_seen["z"] = 999.0
        orig_read_rgb = wrist_src.read_rgb
        call_counter = {"n": 0}

        def _corrupt_after_view1(timeout_s: float = 0.20):
            call_counter["n"] += 1
            pkt = orig_read_rgb(timeout_s=timeout_s)
            if call_counter["n"] >= 2 and pkt is not None:
                # Replace View 2+ with blank uniform noise so NCC cannot match!
                rng = np.random.default_rng(777 + call_counter["n"])
                pkt.rgb_bgr = rng.integers(120, 140, size=pkt.rgb_bgr.shape, dtype=np.uint8)
            return pkt

        wrist_src.read_rgb = _corrupt_after_view1  # type: ignore[method-assign]
        res_uncertain = await rt.call_tool(
            "grasp_wrist_rgb",
            {"bbox_norm": obs0.bbox_norm, "post_action": "hold", "wait": True},
        )
        assert not res_uncertain.ok
        assert res_uncertain.error_code == "OBJECT_NOT_FOUND"
        assert "测高置信度不足" in res_uncertain.message
        # Must NEVER have descended below hover height (0.163 m) when depth was uncertain!
        assert min_z_seen["z"] >= 0.155, f"Fail-closed violated: arm descended to {min_z_seen['z']:.4f}m!"
    finally:
        await rt.stop()

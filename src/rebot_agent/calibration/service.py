"""CalibrationService: automated multi-angle stable arm data capture, monocular/stereo
ChArUco calibration orchestration, hand-eye solving, verification, persistence, and WorldState sync.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rebot_agent.calibration.camera import (
    StereoCameraManager,
    euler_rpy_to_matrix,
    list_usb_video_devices,
    matrix_to_euler_rpy,
)
from rebot_agent.calibration.charuco import (
    create_charuco_board,
    create_charuco_detector,
    detect_charuco_board,
    draw_charuco_overlay,
    generate_printable_charuco_png,
)
from rebot_agent.calibration.models import (
    DEPTH_SOURCE_TYPES,
    MUJOCO_SOURCE_TYPES,
    SIMULATION_SOURCE_TYPES,
    ArucoDictionaryName,
    CalibrationBundle,
    CalibrationCaptureRequest,
    CalibrationSession,
    CalibrationVerificationReport,
    CameraMode,
    CameraStreamConfig,
    CapturedSampleRecord,
    HandEyeCalibrationResult,
    HandEyeMode,
    MonoIntrinsicsResult,
    StereoCalibrationResult,
    StereoCameraSourceType,
    validate_charuco_spec,
)
from rebot_agent.calibration.solvers import (
    evaluate_factory_intrinsics,
    solve_hand_eye_calibration,
    solve_monocular_intrinsics,
    solve_stereo_calibration,
    verify_calibration_bundle,
)
from rebot_agent.calibration.storage import CalibrationStorage
from rebot_agent.core.config import AppConfig
from rebot_agent.core.event_bus import EventBus
from rebot_agent.hardware.base import MotionCommand, MotionCommandType, RobotAdapter
from rebot_agent.safety.states import SafetyState
from rebot_agent.safety.supervisor import SafetySupervisor
from rebot_agent.world.models import Pose3D
from rebot_agent.world.state_store import WorldStateStore

logger = logging.getLogger("rebot_agent.calibration.service")


def generate_multi_angle_poses(
    config: AppConfig,
    *,
    num_samples: int,
    hand_eye_mode: HandEyeMode,
    board_center_x_m: float = 0.32,
    board_center_y_m: float = 0.0,
    board_center_z_m: float = 0.005,
) -> list[Pose3D]:
    """Generate `num_samples` safe, diverse 6-DOF arm poses inside workspace bounds.

    Deliberately spans X/Y/Z translations and non-parallel Roll/Pitch/Yaw orientations so
    monocular focal length, stereo baseline, and AX=XB hand-eye calibration are well-conditioned
    while keeping the ChArUco board clearly visible in the camera(s).
    """
    bounds = config.workspace.safe_workspace_bounds
    keep_outs = config.workspace.keep_out_zones
    poses: list[Pose3D] = []

    golden_angle = 2.399963229728653  # ~137.5 deg for uniform multi-angle distribution
    n = max(4, num_samples)

    adapter_low = str(config.hardware.adapter or "").strip().lower()
    ee_frame = str((config.hardware.transport or {}).get("end_effector_frame") or "").strip().lower()
    use_b601_kinematics = adapter_low != "mock" and (
        adapter_low.startswith(("rebot_b601", "mujoco_b601")) or ee_frame == "end_link"
    )

    if use_b601_kinematics and hand_eye_mode == HandEyeMode.EYE_IN_HAND:
        # B601 end_link has +X along gripper axis and wrist camera tilted ~33 deg downward
        # (verified on ReBot_Arm_DM.urdf + real B601-DM wrist D405 & MuJoCo wrist_rgb).
        # Build a 3D look-at dome aimed directly at `(board_center_x_m, board_center_y_m, board_center_z_m)`
        # so the ChArUco board stays centered in frame across 20..35cm placement distances
        # with 100% 6-DoF IK reachability and rich 3-axis rotational diversity for AX=XB.
        tilt_rad = math.radians(33.0)
        r_ee_opt = euler_rpy_to_matrix(0.0, tilt_rad, 0.0)
        p_ee_cam = np.array([-0.105, 0.0, 0.100], dtype=np.float64)
        board_pt = np.array([float(board_center_x_m), float(board_center_y_m), float(board_center_z_m)], dtype=np.float64)
        layers = 3 if n >= 9 else 2

        for idx in range(n):
            layer = (idx * layers) // n
            layer_frac = layer / max(layers - 1, 1)
            # Interleave left/right azimuths behind & above the board
            az_deg = -52.0 + 104.0 * ((idx * 5) % n) / max(n - 1, 1)
            az = math.radians(az_deg)
            elev = math.radians(62.0 + 22.0 * ((idx % 4) / 3.0))
            dist = 0.25 + 0.11 * layer_frac
            horiz_d = dist * math.cos(elev)

            cx = max(0.175, float(board_center_x_m) + 0.03 - horiz_d * math.cos(az))
            cy = float(board_center_y_m) + horiz_d * math.sin(az)
            cz = max(0.22, float(board_center_z_m) + dist * math.sin(elev))
            cam_pt = np.array([cx, cy, cz], dtype=np.float64)

            ux_opt = board_pt - cam_pt
            norm_u = float(np.linalg.norm(ux_opt))
            ux_opt = ux_opt / max(norm_u, 1e-6)
            base_yaw = math.atan2(cy - float(board_center_y_m), max(cx, 0.08))
            spin = base_yaw + math.radians(30.0 * math.sin(idx * 1.55))
            horiz_ref = np.array([math.cos(spin), math.sin(spin), 0.0], dtype=np.float64)
            uz_opt = horiz_ref - float(np.dot(horiz_ref, ux_opt)) * ux_opt
            uz_norm = float(np.linalg.norm(uz_opt))
            if uz_norm < 1e-6:
                uz_opt = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                uz_opt = uz_opt / uz_norm
            uy_opt = np.cross(uz_opt, ux_opt)
            uy_opt = uy_opt / max(float(np.linalg.norm(uy_opt)), 1e-6)
            r_base_opt = np.column_stack([ux_opt, uy_opt, uz_opt])
            r_base_ee = r_base_opt @ r_ee_opt.T
            ee_pt = cam_pt - r_base_ee @ p_ee_cam

            x = max(bounds.x_min + 0.03, min(min(bounds.x_max - 0.06, 0.45), float(ee_pt[0])))
            y = max(bounds.y_min + 0.06, min(bounds.y_max - 0.06, float(ee_pt[1])))
            z = max(max(bounds.z_min + 0.06, 0.105), min(bounds.z_max - 0.05, float(ee_pt[2])))
            for kz in keep_outs:
                if kz.contains(x, y, z):
                    x = min(x, kz.x_min - 0.03) if x > 0.35 else max(x, kz.x_max + 0.03)
            roll, pitch, yaw = matrix_to_euler_rpy(r_base_ee)
            poses.append(
                Pose3D(
                    x=round(x, 4),
                    y=round(y, 4),
                    z=round(z, 4),
                    roll=round(roll, 4),
                    pitch=round(pitch, 4),
                    yaw=round(yaw, 4),
                    frame_id=config.workspace.frame_id,
                    unit="m",
                    source="calibration_planner",
                )
            )
        return poses

    for idx in range(n):
        frac = (idx + 0.5) / n
        angle = idx * golden_angle

        if hand_eye_mode == HandEyeMode.EYE_IN_HAND:
            # Legacy mock synthetic camera dome (MockRobotAdapter assumes +Z_ee up & MOCK_T_EE_CAM = Rx(pi))
            radius = 0.015 + 0.055 * math.sqrt(frac)
            x = 0.28 + radius * math.cos(angle)
            y = 0.01 + radius * math.sin(angle)
            z = 0.39 + 0.10 * ((idx % 4) / 3.0)  # 0.39m ~ 0.49m height variation
            # Point optical axis slightly inward toward board center while spanning 3D rotation axes
            pitch = 0.14 * math.cos(angle) + 0.05 * math.sin(idx * 1.1)
            roll = -0.14 * math.sin(angle) + 0.05 * math.cos(idx * 0.9)
            yaw = 0.28 * math.sin(idx * 0.75)
        else:
            # Eye-to-hand: hold board under overhead/global camera at varied heights & multi-axis tilts
            radius = 0.015 + (0.050 if use_b601_kinematics else 0.055) * math.sqrt(frac)
            cx0 = 0.26 if use_b601_kinematics else 0.33
            z0 = 0.17 if use_b601_kinematics else 0.14
            x = cx0 + radius * math.cos(angle)
            y = radius * math.sin(angle)
            z = z0 + 0.10 * ((idx % 4) / 3.0)
            roll = 0.26 * math.sin(angle) + 0.08 * math.cos(idx * 1.3)
            pitch = 0.22 * math.cos(angle) - 0.06 * math.sin(idx * 0.8)
            yaw = 0.32 * math.cos(idx * 0.7)

        # Clamp strictly into safe desktop workspace bounds (and away from monitor keep-out x >= 0.52)
        x = max(bounds.x_min + 0.04, min(min(bounds.x_max - 0.06, 0.48), x))
        y = max(bounds.y_min + 0.08, min(bounds.y_max - 0.08, y))
        z = max(bounds.z_min + 0.06, min(bounds.z_max - 0.05, z))

        # Verify against keep-out zones; nudge safely inward if needed
        for kz in keep_outs:
            if kz.contains(x, y, z):
                x = min(x, kz.x_min - 0.03) if x > 0.35 else max(x, kz.x_max + 0.03)

        poses.append(
            Pose3D(
                x=round(x, 4),
                y=round(y, 4),
                z=round(z, 4),
                roll=round(roll, 4),
                pitch=round(pitch, 4),
                yaw=round(yaw, 4),
                frame_id=config.workspace.frame_id,
                unit="m",
                source="calibration_planner",
            )
        )
    return poses


class CalibrationService:
    """High-level coordinator for camera streaming, automated arm capture, ChArUco solving, and activation."""

    def __init__(
        self,
        config: AppConfig,
        robot: RobotAdapter,
        world: WorldStateStore,
        safety: SafetySupervisor,
        event_bus: EventBus,
        *,
        root_dir: Path | None = None,
        depth_cameras: Any | None = None,
    ) -> None:
        self._config = config
        self._robot = robot
        self._world = world
        self._safety = safety
        self._event_bus = event_bus
        self._root_dir = root_dir or Path.cwd()
        self._depth_cameras = depth_cameras

        data_dir = Path(config.system.data_dir)
        if not data_dir.is_absolute():
            data_dir = self._root_dir / data_dir
        self._storage = CalibrationStorage(data_dir / "calibrations")
        saved_cam_cfg = self._storage.load_camera_config()
        default_src_raw = str((config.hardware.transport or {}).get("default_camera_source") or "").strip().lower()
        default_explicit_src: StereoCameraSourceType | None = None
        if default_src_raw:
            try:
                cand = StereoCameraSourceType(default_src_raw)
                if cand in MUJOCO_SOURCE_TYPES or cand in DEPTH_SOURCE_TYPES:
                    default_explicit_src = cand
            except ValueError:
                default_explicit_src = None

        rgbd_cam_id = str(config.grasp.rgbd.camera_peripheral_id or "camera")
        if default_explicit_src is not None:
            if default_explicit_src in DEPTH_SOURCE_TYPES:
                if saved_cam_cfg is None or saved_cam_cfg.source_type != default_explicit_src:
                    saved_cam_cfg = CameraStreamConfig(
                        camera_mode=CameraMode.MONOCULAR,
                        source_type=default_explicit_src,
                        depth_camera_id=rgbd_cam_id,
                    )
            elif saved_cam_cfg is None or saved_cam_cfg.source_type not in MUJOCO_SOURCE_TYPES:
                saved_cam_cfg = CameraStreamConfig(
                    camera_mode=CameraMode.MONOCULAR,
                    source_type=default_explicit_src,
                )
        elif not robot.is_simulation and saved_cam_cfg is not None and saved_cam_cfg.source_type in SIMULATION_SOURCE_TYPES:
            # Switching back from MuJoCo/Mock sim to physical hardware: restore USB monocular camera
            saved_cam_cfg = CameraStreamConfig(
                camera_mode=CameraMode.MONOCULAR,
                source_type=StereoCameraSourceType.USB_MONO,
                left_device=0,
                right_device=1,
            )
        elif saved_cam_cfg is None:
            if not robot.is_simulation:
                # Real hardware defaults to monocular USB camera instead of synthetic mock ChArUco
                saved_cam_cfg = CameraStreamConfig(
                    camera_mode=CameraMode.MONOCULAR,
                    source_type=StereoCameraSourceType.USB_MONO,
                    left_device=0,
                    right_device=1,
                )
            else:
                saved_cam_cfg = CameraStreamConfig()
        self._camera = StereoCameraManager(robot, saved_cam_cfg, depth_cameras=depth_cameras)
        if config.calibration.hand_eye_mode in ("eye_in_hand", "eye_to_hand"):
            self._camera.set_hand_eye_mode(HandEyeMode(config.calibration.hand_eye_mode))

        self._lock = threading.RLock()
        self._active_bundle: CalibrationBundle | None = None
        self._current_session: CalibrationSession | None = None
        self._capture_task: asyncio.Task[CalibrationSession] | None = None
        self._capture_cancel_event = threading.Event()

    @property
    def camera(self) -> StereoCameraManager:
        return self._camera

    @property
    def active_bundle(self) -> CalibrationBundle | None:
        with self._lock:
            return self._active_bundle.model_copy(deep=True) if self._active_bundle else None

    @property
    def storage(self) -> CalibrationStorage:
        return self._storage

    def _get_live_factory_intrinsics(self) -> Any | None:
        """Return active depth camera factory intrinsics (e.g. RealSense EEPROM) if connected."""
        if self._depth_cameras is None or self._camera.config.source_type not in DEPTH_SOURCE_TYPES:
            return None
        adapter = self._depth_cameras.get_source(self._camera.config.depth_camera_id or None)
        if adapter is None:
            return None
        try:
            intr = adapter.get_intrinsics()
        except Exception:
            return None
        if intr is None or float(getattr(intr, "fx", 0.0)) <= 0.0 or float(getattr(intr, "fy", 0.0)) <= 0.0:
            return None
        return intr

    def _redetect_session_samples(self, session: CalibrationSession, cfg: CameraStreamConfig) -> int:
        """Sync updated ChArUco board params onto an existing session and re-detect corners on saved photos."""
        sdir = self._storage.session_dir(session.session_id)
        session.squares_x = cfg.squares_x
        session.squares_y = cfg.squares_y
        session.square_size_m = cfg.square_size_m
        session.marker_size_m = cfg.marker_size_m
        session.aruco_dict = cfg.aruco_dict
        session.min_charuco_corners = cfg.min_charuco_corners
        if session.bundle is not None:
            session.bundle.squares_x = cfg.squares_x
            session.bundle.squares_y = cfg.squares_y
            session.bundle.square_size_m = cfg.square_size_m
            session.bundle.marker_size_m = cfg.marker_size_m
            session.bundle.aruco_dict = cfg.aruco_dict
            session.bundle.min_charuco_corners = cfg.min_charuco_corners

        board = create_charuco_board(
            session.squares_x,
            session.squares_y,
            session.square_size_m,
            session.marker_size_m,
            session.aruco_dict,
        )
        detector = create_charuco_detector(board)
        valid_cnt = 0
        is_mono = session.camera_mode == CameraMode.MONOCULAR
        for smp in session.samples:
            lp = sdir / smp.left_image_file if smp.left_image_file else None
            if lp is None or not lp.exists():
                continue
            left = cv2.imread(str(lp))
            if left is None:
                continue
            det_l = detect_charuco_board(
                left,
                squares_x=session.squares_x,
                squares_y=session.squares_y,
                square_size_m=session.square_size_m,
                marker_size_m=session.marker_size_m,
                aruco_dict=session.aruco_dict,
                min_corners=session.min_charuco_corners,
                board=board,
                detector=detector,
            )
            smp.left_corners_found = det_l.valid
            smp.left_corners_count = det_l.corners_count
            smp.left_markers_count = det_l.markers_count

            prev_l = left.copy()
            draw_charuco_overlay(prev_l, det_l)
            if is_mono:
                if det_l.valid:
                    valid_cnt += 1
                    smp.notes = ""
                thumb = cv2.resize(prev_l, (320, 240))
            else:
                rp = sdir / smp.right_image_file if smp.right_image_file else None
                right = cv2.imread(str(rp)) if rp is not None and rp.exists() else None
                if right is not None:
                    det_r = detect_charuco_board(
                        right,
                        squares_x=session.squares_x,
                        squares_y=session.squares_y,
                        square_size_m=session.square_size_m,
                        marker_size_m=session.marker_size_m,
                        aruco_dict=session.aruco_dict,
                        min_corners=session.min_charuco_corners,
                        board=board,
                        detector=detector,
                    )
                    smp.right_corners_found = det_r.valid
                    smp.right_corners_count = det_r.corners_count
                    smp.right_markers_count = det_r.markers_count
                    if det_l.valid and det_r.valid:
                        valid_cnt += 1
                        smp.notes = ""
                    prev_r = right.copy()
                    draw_charuco_overlay(prev_r, det_r)
                    if prev_l.shape != prev_r.shape:
                        prev_r = cv2.resize(prev_r, (prev_l.shape[1], prev_l.shape[0]))
                    thumb = cv2.resize(np.hstack([prev_l, prev_r]), (360, 135))
                else:
                    thumb = cv2.resize(prev_l, (320, 240))
            cv2.imwrite(str(sdir / f"{smp.sample_id}_preview.jpg"), thumb)

        if session.samples:
            session.message = (
                f"已按新 ChArUco 参数 ({session.squares_x}×{session.squares_y} {session.aruco_dict.value}) "
                f"重新检测已有 {len(session.samples)} 帧样本，有效 {valid_cnt} 帧。"
            )
        self._storage.save_session(session)
        return valid_cnt

    def update_camera_config(self, updates: dict[str, Any]) -> CameraStreamConfig:
        """Update camera mode/source/ChArUco parameters and persist to disk."""
        cfg = self._camera.update_config(updates)
        self._storage.save_camera_config(cfg)
        board_keys = {"squares_x", "squares_y", "square_size_m", "marker_size_m", "aruco_dict", "min_charuco_corners"}
        if board_keys.intersection(updates.keys()):
            with self._lock:
                cur_sess = self._current_session
                capturing = self._capture_task is not None and not self._capture_task.done()
            if cur_sess is not None and not capturing and cur_sess.samples:
                self._redetect_session_samples(cur_sess, cfg)
        return cfg

    def generate_board_png(self) -> bytes:
        """Generate printable ChArUco PNG matching the active camera config."""
        cfg = self._camera.config
        return generate_printable_charuco_png(
            cfg.squares_x,
            cfg.squares_y,
            cfg.square_size_m,
            cfg.marker_size_m,
            cfg.aruco_dict,
        )

    # --- Lifecycle & Persistence Sync ---

    def load_persisted_calibration(self) -> CalibrationBundle | None:
        """Restore persisted calibration bundle & TCP offset on startup and sync to RobotAdapter + WorldStateStore.

        Precedence:
        1. Active verified ChArUco calibration bundle on disk (`active_calibration.json`) ALWAYS wins.
        2. Only if no ChArUco bundle is active AND `config.calibration.allow_nominal_extrinsics` is
           explicitly True, populate nominal CAD / simulator hand-eye extrinsics tagged honestly as
           `calibration_source="nominal_cad"`.
        """
        saved_tcp = self._storage.load_tcp_offset()
        if saved_tcp is not None:
            applied_tcp = self._robot.set_tcp_offset(saved_tcp)
            self._config.calibration.tcp_offset_xyz_rpy = list(applied_tcp)
            self._world.set_calibration(tcp_offset_xyz_rpy=applied_tcp)

        bundle = self._storage.load_active_bundle()
        with self._lock:
            self._active_bundle = bundle
        if bundle is not None and bundle.is_calibrated:
            self._apply_bundle_to_world(bundle, preserve_explicit_tcp=(saved_tcp is not None))
            logger.info(
                "Loaded persisted active calibration '%s' (camera_mode=%s, hand_eye=%s, verified=%s)",
                bundle.calibration_version,
                bundle.camera_mode.value,
                bundle.hand_eye_mode.value,
                bundle.verification.passed if bundle.verification else False,
            )
            return bundle

        if self._config.calibration.allow_nominal_extrinsics:
            self._apply_nominal_extrinsics_to_world()
        return bundle

    def _apply_nominal_extrinsics_to_world(self) -> bool:
        """Apply explicit CAD / simulator nominal hand-eye extrinsics (never claims ChArUco verified)."""
        from rebot_agent.calibration.camera import (
            euler_rpy_to_matrix,
            make_transform_4x4,
            matrix_to_euler_rpy,
        )

        cal_cfg = self._config.calibration
        mode = cal_cfg.hand_eye_mode or self._config.grasp.rgbd.mount_mode or "eye_in_hand"
        mat_4x4: np.ndarray | None = None
        intr_k: list[list[float]] | None = None

        if cal_cfg.nominal_hand_eye_matrix_4x4 is not None:
            mat_4x4 = np.asarray(cal_cfg.nominal_hand_eye_matrix_4x4, dtype=np.float64).reshape(4, 4)
        elif cal_cfg.nominal_hand_eye_xyz_m is not None:
            xyz = np.asarray(cal_cfg.nominal_hand_eye_xyz_m[:3], dtype=np.float64)
            rpy = cal_cfg.nominal_hand_eye_rpy_rad or [0.0, 0.0, 0.0]
            mat_4x4 = make_transform_4x4(euler_rpy_to_matrix(rpy[0], rpy[1], rpy[2]), xyz)
        elif self._depth_cameras is not None:
            # Query nominal/analytical extrinsics from connected simulation depth camera (MuJoCo / Mock)
            cam_id = self._config.grasp.rgbd.camera_peripheral_id or "camera"
            src = self._depth_cameras.get_source(cam_id)
            if src is not None and src.is_simulation:
                pkt = src.read_rgbd(timeout_s=0.5)
                if pkt is not None:
                    raw_mat = pkt.meta.get("t_ee_cam_4x4") if mode == "eye_in_hand" else pkt.meta.get("t_base_cam_4x4")
                    if raw_mat is not None:
                        mat_4x4 = np.asarray(raw_mat, dtype=np.float64).reshape(4, 4)
                    if pkt.intrinsics_k is not None:
                        intr_k = [[round(float(v), 4) for v in row] for row in pkt.intrinsics_k]
                elif hasattr(src, "hand_eye_matrix"):
                    mat_4x4 = np.asarray(src.hand_eye_matrix(), dtype=np.float64).reshape(4, 4)

        if mat_4x4 is None:
            return False

        trans = [round(float(v), 6) for v in mat_4x4[:3, 3]]
        rr, rp, ry = matrix_to_euler_rpy(mat_4x4[:3, :3])
        rpy_list = [round(rr, 6), round(rp, 6), round(ry, 6)]
        mat_list = [[round(float(v), 6) for v in row] for row in mat_4x4]
        ver = f"nominal-cad-{mode}"
        cam_id = self._config.grasp.rgbd.camera_peripheral_id or "camera"
        self._world.set_calibration(
            version=ver,
            valid=True,
            translation_m=trans,
            rotation_rpy_rad=rpy_list,
            hand_eye_mode=mode,
            hand_eye_matrix_4x4=mat_list,
            calibration_source="nominal_cad",
            intrinsics_k=intr_k,
            camera_id=cam_id,
        )
        cal_cfg.camera_to_base_version = ver
        cal_cfg.translation_m = trans
        cal_cfg.rotation_rpy_rad = rpy_list
        cal_cfg.hand_eye_matrix_4x4 = mat_list
        cal_cfg.valid = True
        cal_cfg.hand_eye_mode = mode
        logger.warning(
            "Activated NOMINAL CAD/SIM hand-eye extrinsics '%s' (mode=%s, camera=%s) — NOT ChArUco calibrated.",
            ver,
            mode,
            cam_id,
        )
        return True

    def _supports_joint_zero_calibration(self) -> bool:
        """Return True iff the active RobotAdapter exposes a usable stateless FK model."""
        dof = int(self._config.hardware.arm_limits.dof)
        try:
            pose = self._robot.forward_kinematics([0.0] * dof)
            return pose is not None
        except Exception:
            return False

    def update_tcp_offset(self, tcp_offset_xyz_rpy: list[float]) -> list[float]:
        """Update and persist generic TCP offset `[x, y, z, roll, pitch, yaw]` (m / rad) onto RobotAdapter + WorldState."""
        applied = self._robot.set_tcp_offset(tcp_offset_xyz_rpy)
        self._storage.save_tcp_offset(applied)
        self._config.calibration.tcp_offset_xyz_rpy = list(applied)
        self._world.set_calibration(tcp_offset_xyz_rpy=applied)
        with self._lock:
            if self._active_bundle is not None:
                self._active_bundle.tcp_offset_xyz_rpy = list(applied)
        return applied

    def _apply_bundle_to_world(
        self,
        bundle: CalibrationBundle,
        *,
        preserve_explicit_tcp: bool = False,
    ) -> None:
        trans = [0.0, 0.0, 0.0]
        rpy = [0.0, 0.0, 0.0]
        mat_4x4: list[list[float]] | None = None
        intr_k: list[list[float]] | None = None
        dof = int(self._config.hardware.arm_limits.dof)
        joint_offsets = [0.0] * dof
        # Store full 6-DoF SE(3) hand-eye transform for BOTH eye_to_hand (T_base_cam) AND eye_in_hand (T_ee_cam)
        if bundle.hand_eye is not None:
            trans = list(bundle.hand_eye.translation_m)
            rpy = list(bundle.hand_eye.rotation_rpy_rad)
            if bundle.hand_eye.transform_4x4:
                mat_4x4 = [list(r) for r in bundle.hand_eye.transform_4x4]
            if bundle.hand_eye.joint_zero_offsets_rad:
                joint_offsets = list(bundle.hand_eye.joint_zero_offsets_rad)
        if bundle.mono_left is not None and bundle.mono_left.camera_matrix:
            intr_k = [list(r) for r in bundle.mono_left.camera_matrix]

        applied_offsets = self._robot.set_joint_zero_offsets(joint_offsets)
        if preserve_explicit_tcp:
            applied_tcp = self._robot.get_tcp_offset()
        elif bundle.tcp_offset_xyz_rpy and any(abs(v) > 1e-9 for v in bundle.tcp_offset_xyz_rpy):
            applied_tcp = self._robot.set_tcp_offset(bundle.tcp_offset_xyz_rpy)
        else:
            applied_tcp = self._robot.get_tcp_offset()

        cam_id = (
            self._camera.config.depth_camera_id
            if bundle.hand_eye_mode == HandEyeMode.EYE_IN_HAND
            else self._config.grasp.rgbd.camera_peripheral_id
        )
        self._world.set_calibration(
            version=bundle.calibration_version,
            valid=bundle.is_calibrated,
            translation_m=trans,
            rotation_rpy_rad=rpy,
            hand_eye_mode=bundle.hand_eye_mode.value,
            hand_eye_matrix_4x4=mat_4x4,
            calibration_source="charuco_calibrated",
            intrinsics_k=intr_k,
            joint_zero_offsets_rad=applied_offsets,
            tcp_offset_xyz_rpy=applied_tcp,
            camera_id=cam_id or None,
        )
        self._config.calibration.camera_to_base_version = bundle.calibration_version
        self._config.calibration.translation_m = trans
        self._config.calibration.rotation_rpy_rad = rpy
        self._config.calibration.hand_eye_matrix_4x4 = mat_4x4
        self._config.calibration.joint_zero_offsets_rad = list(applied_offsets)
        self._config.calibration.tcp_offset_xyz_rpy = list(applied_tcp)
        self._config.calibration.valid = bundle.is_calibrated
        self._config.calibration.hand_eye_mode = bundle.hand_eye_mode.value

    def close(self) -> None:
        self._capture_cancel_event.set()
        self._camera.close()

    # --- Status & Inspection ---

    def status_summary(self) -> dict[str, Any]:
        with self._lock:
            active = self._active_bundle
            cur_sess = self._current_session
            capturing = self._capture_task is not None and not self._capture_task.done()

        cam_cfg = self._camera.config
        stage_mode = cur_sess.camera_mode if cur_sess else cam_cfg.camera_mode
        factory_intr = self._get_live_factory_intrinsics()

        return {
            "is_calibrated": bool(active and active.is_calibrated),
            "camera_mode": cam_cfg.camera_mode.value,
            "board_type": "charuco",
            "has_factory_intrinsics": factory_intr is not None,
            "factory_intrinsics": factory_intr.model_dump() if factory_intr is not None else None,
            "supports_joint_zero_calibration": self._supports_joint_zero_calibration(),
            "calibratable_joint_indices": list(self._robot.calibratable_zero_offset_joint_indices()),
            "active_joint_zero_offsets_rad": list(self._robot.get_joint_zero_offsets()),
            "tcp_offset_xyz_rpy": list(self._robot.get_tcp_offset()),
            "active_bundle": active.model_dump() if active else None,
            "stages": {
                "camera_mode": stage_mode.value,
                "has_samples": bool(cur_sess and len(cur_sess.samples) >= 4),
                "mono_left_done": bool(
                    (cur_sess and cur_sess.bundle and cur_sess.bundle.mono_left and cur_sess.bundle.mono_left.passed)
                    or (active and active.mono_left and active.mono_left.passed)
                ),
                "mono_right_done": bool(
                    (cur_sess and cur_sess.bundle and cur_sess.bundle.mono_right and cur_sess.bundle.mono_right.passed)
                    or (active and active.mono_right and active.mono_right.passed)
                ),
                "stereo_done": bool(
                    (cur_sess and cur_sess.bundle and cur_sess.bundle.stereo and cur_sess.bundle.stereo.passed)
                    or (active and active.stereo and active.stereo.passed)
                ),
                "hand_eye_done": bool(
                    (cur_sess and cur_sess.bundle and cur_sess.bundle.hand_eye and cur_sess.bundle.hand_eye.passed)
                    or (active and active.hand_eye and active.hand_eye.passed)
                ),
                "verified": bool(
                    (cur_sess and cur_sess.bundle and cur_sess.bundle.verification and cur_sess.bundle.verification.passed)
                    or (active and active.verification and active.verification.passed)
                ),
            },
            "capturing": capturing,
            "current_session": cur_sess.model_dump() if cur_sess else None,
            "camera_config": cam_cfg.model_dump(),
            "aruco_dicts": [d.value for d in ArucoDictionaryName],
            "usb_devices": list_usb_video_devices(),
            "history": self._storage.list_history(limit=20),
            "sessions": [
                {
                    "session_id": s.session_id,
                    "name": s.name,
                    "created_at": s.created_at,
                    "samples_count": len(s.samples),
                    "camera_mode": s.camera_mode.value,
                    "hand_eye_mode": s.hand_eye_mode.value,
                    "status": s.status,
                }
                for s in self._storage.list_sessions(limit=15)
            ],
        }

    def get_session(self, session_id: str | None = None) -> CalibrationSession:
        with self._lock:
            if session_id is None and self._current_session is not None:
                return self._current_session
            if session_id and self._current_session and self._current_session.session_id == session_id:
                return self._current_session
        if session_id:
            loaded = self._storage.load_session(session_id)
            if loaded is not None:
                with self._lock:
                    self._current_session = loaded
                return loaded
        raise KeyError(f"Calibration session '{session_id or 'current'}' not found.")

    def _ensure_session_bundle(self, session: CalibrationSession) -> CalibrationBundle:
        if session.bundle is None:
            ver = f"calib-{time.strftime('%Y%m%d-%H%M%S')}-{session.session_id[-4:]}"
            session.bundle = CalibrationBundle(
                calibration_version=ver,
                session_id=session.session_id,
                camera_mode=session.camera_mode,
                source_type=session.source_type,
                is_simulation=self._robot.is_simulation or session.source_type in SIMULATION_SOURCE_TYPES,
                board_type="charuco",
                squares_x=session.squares_x,
                squares_y=session.squares_y,
                square_size_m=session.square_size_m,
                marker_size_m=session.marker_size_m,
                aruco_dict=session.aruco_dict,
                min_charuco_corners=session.min_charuco_corners,
                hand_eye_mode=session.hand_eye_mode,
            )
        return session.bundle

    # --- Stage 1: Automated Multi-Angle & Manual Capture ---

    async def start_auto_capture(self, req: CalibrationCaptureRequest) -> CalibrationSession:
        """Start automated multi-angle arm capture task with stability/settling wait at each pose."""
        with self._lock:
            if self._capture_task is not None and not self._capture_task.done():
                raise RuntimeError("已有自动采集任务正在运行，请先等待完成或取消。")

        if self._safety.state not in (SafetyState.SAFE_IDLE, SafetyState.SAFE_ACTIVE, SafetyState.WARNING):
            raise RuntimeError(f"当前安全状态为 {self._safety.state.value}，无法启动机械臂自动采集。")
        if self._safety.is_motion_blocked:
            raise RuntimeError("当前运动资源被安全封锁，请先完成安全复位。")

        # Sync ChArUco board & optional camera_mode onto camera manager and persist
        cam_updates: dict[str, Any] = {
            "squares_x": req.squares_x,
            "squares_y": req.squares_y,
            "square_size_m": req.square_size_m,
            "marker_size_m": req.marker_size_m,
            "aruco_dict": req.aruco_dict,
            "min_charuco_corners": req.min_charuco_corners,
        }
        if req.camera_mode is not None:
            cam_updates["camera_mode"] = req.camera_mode
        cam_cfg = self.update_camera_config(cam_updates)
        self._camera.set_hand_eye_mode(req.hand_eye_mode)

        mode_cn = "单目" if cam_cfg.camera_mode == CameraMode.MONOCULAR else "双目"
        session = CalibrationSession(
            name=req.session_name or f"自动采集 ({mode_cn} · {req.num_samples}张 · {req.hand_eye_mode.value})",
            camera_mode=cam_cfg.camera_mode,
            board_type="charuco",
            squares_x=req.squares_x,
            squares_y=req.squares_y,
            square_size_m=req.square_size_m,
            marker_size_m=req.marker_size_m,
            aruco_dict=req.aruco_dict,
            min_charuco_corners=req.min_charuco_corners,
            hand_eye_mode=req.hand_eye_mode,
            source_type=cam_cfg.source_type,
            target_samples=req.num_samples,
            status="capturing",
            progress=0.0,
            message=f"正在准备 {req.num_samples} 个{mode_cn} ChArUco 多角度采样位姿...",
        )
        self._storage.save_session(session)

        with self._lock:
            self._current_session = session
            self._capture_cancel_event.clear()
            self._capture_task = asyncio.create_task(self._run_auto_capture(session, req))

        await self._event_bus.publish(
            "calibration.capture_started",
            {
                "session_id": session.session_id,
                "camera_mode": cam_cfg.camera_mode.value,
                "target_samples": req.num_samples,
            },
            source="calibration_service",
        )
        return session.model_copy(deep=True)

    async def wait_for_capture(self, timeout: float | None = None) -> CalibrationSession:
        with self._lock:
            task = self._capture_task
            sess = self._current_session
        if task is not None:
            if timeout is not None:
                return await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
            return await asyncio.shield(task)
        if sess is None:
            raise RuntimeError("No calibration capture session active.")
        return sess

    async def cancel_capture(self) -> CalibrationSession | None:
        self._capture_cancel_event.set()
        with self._lock:
            task = self._capture_task
        if task is not None and not task.done():
            self._robot.soft_stop()
            await asyncio.shield(task)
        with self._lock:
            return self._current_session.model_copy(deep=True) if self._current_session else None

    async def _run_auto_capture(
        self, session: CalibrationSession, req: CalibrationCaptureRequest
    ) -> CalibrationSession:
        poses = generate_multi_angle_poses(
            self._config,
            num_samples=req.num_samples,
            hand_eye_mode=req.hand_eye_mode,
            board_center_x_m=req.board_center_x_m,
            board_center_y_m=req.board_center_y_m,
        )
        sdir = self._storage.session_dir(session.session_id)
        is_mono = session.camera_mode == CameraMode.MONOCULAR
        skipped_ik = 0

        try:
            for idx, pose in enumerate(poses):
                if self._capture_cancel_event.is_set():
                    session.status = "cancelled"
                    session.message = f"用户已取消采集（已采集 {len(session.samples)}/{len(poses)} 张）。"
                    self._storage.save_session(session)
                    return session

                if self._safety.state not in (SafetyState.SAFE_IDLE, SafetyState.SAFE_ACTIVE, SafetyState.WARNING):
                    session.status = "failed"
                    session.message = f"安全状态变为 {self._safety.state.value}，自动采集中止。"
                    self._storage.save_session(session)
                    return session

                session.message = f"移动至第 {idx + 1}/{len(poses)} 个采样角度..."
                cmd = MotionCommand(
                    command_type=MotionCommandType.MOVE_POSE,
                    target_pose=pose,
                    speed_scale=req.speed_scale,
                )
                verdict, motion_res = await asyncio.to_thread(
                    self._safety.execute_guarded_motion,
                    cmd,
                    lambda spd, p=pose: self._robot.move_pose(
                        p, speed_scale=spd, cancel_event=self._capture_cancel_event
                    ),
                )
                if not verdict.allowed or motion_res is None or not motion_res.ok:
                    err_msg = (
                        verdict.reason
                        if not verdict.allowed
                        else (motion_res.message if motion_res else "unknown")
                    )
                    # If only IK/joint-limit rejected a single viewpoint (not safety/cancel), skip cleanly
                    if (
                        verdict.allowed
                        and not self._capture_cancel_event.is_set()
                        and ("IK" in err_msg or "joint limits" in err_msg)
                    ):
                        skipped_ik += 1
                        logger.warning("Skipping unreachable calibration pose #%d: %s", idx + 1, err_msg)
                        session.progress = round((idx + 1) / len(poses), 3)
                        session.message = f"第 {idx + 1}/{len(poses)} 姿态超出可达角，已自动跳过..."
                        self._storage.save_session(session)
                        continue
                    session.status = "failed" if not self._capture_cancel_event.is_set() else "cancelled"
                    session.message = f"第 {idx + 1} 姿态移动失败: {err_msg}"
                    self._storage.save_session(session)
                    return session

                # Confirm arm is completely settled + wait vibration damping window before snapping photo!
                session.message = f"第 {idx + 1}/{len(poses)} 姿态到位，等待机械臂稳定..."
                settle_start = time.monotonic()
                settling = await asyncio.to_thread(self._safety.wait_until_settled, settle_start)
                if not settling.settled:
                    session.status = "failed"
                    session.message = f"第 {idx + 1} 姿态停稳确认失败: {settling.reason}"
                    self._storage.save_session(session)
                    return session

                if req.settle_wait_sec > 0:
                    elapsed_wait = 0.0
                    while elapsed_wait < req.settle_wait_sec:
                        if self._capture_cancel_event.is_set():
                            break
                        step_s = min(0.05, req.settle_wait_sec - elapsed_wait)
                        await asyncio.sleep(step_s)
                        elapsed_wait += step_s

                if self._capture_cancel_event.is_set():
                    session.status = "cancelled"
                    session.message = f"用户已取消采集（已采集 {len(session.samples)}/{len(poses)} 张）。"
                    self._storage.save_session(session)
                    return session

                sample = await asyncio.to_thread(
                    self._snap_and_save_sample,
                    session,
                    sdir,
                    len(session.samples) + 1,
                    settling.elapsed_ms + req.settle_wait_sec * 1000.0,
                )
                if is_mono:
                    if not sample.left_corners_found:
                        sample.notes = "未检出足够非共线 ChArUco 角点（已保留记录供检查）"
                    session.message = (
                        f"已稳定采集 {idx + 1}/{len(poses)} 张 "
                        f"(单目 ChArUco: {sample.left_corners_count}角点 / "
                        f"{'OK' if sample.left_corners_found else 'MISS'})"
                    )
                else:
                    if req.require_both_corners and not (
                        sample.left_corners_found and sample.right_corners_found
                    ):
                        sample.notes = "未同时检出左右 ChArUco 角点（已保留记录供检查）"
                    session.message = (
                        f"已稳定采集 {idx + 1}/{len(poses)} 张 "
                        f"(左:{sample.left_corners_count}pts/{'OK' if sample.left_corners_found else 'MISS'} · "
                        f"右:{sample.right_corners_count}pts/{'OK' if sample.right_corners_found else 'MISS'})"
                    )

                session.samples.append(sample)
                session.progress = round((idx + 1) / len(poses), 3)
                self._storage.save_session(session)
                await self._event_bus.publish(
                    "calibration.capture_progress",
                    {
                        "session_id": session.session_id,
                        "camera_mode": session.camera_mode.value,
                        "index": idx + 1,
                        "total": len(poses),
                        "progress": session.progress,
                        "left_ok": sample.left_corners_found,
                        "right_ok": sample.right_corners_found,
                        "left_corners": sample.left_corners_count,
                        "right_corners": sample.right_corners_count,
                    },
                    source="calibration_service",
                )

            # Return arm smoothly to home pose after capture finishes
            home_cmd = MotionCommand(command_type=MotionCommandType.HOME, speed_scale=req.speed_scale)
            await asyncio.to_thread(
                self._safety.execute_guarded_motion,
                home_cmd,
                lambda spd: self._robot.home(speed_scale=spd, cancel_event=self._capture_cancel_event),
            )

            skip_note = f"（已自动跳过 {skipped_ik} 个超可达角姿态）" if skipped_ik > 0 else ""
            if is_mono:
                valid_cnt = sum(1 for s in session.samples if s.left_corners_found)
                session.message = (
                    f"自动采集完成：共 {len(session.samples)} 帧，其中有效 ChArUco 帧 {valid_cnt} 帧。{skip_note}"
                )
            else:
                valid_cnt = sum(1 for s in session.samples if s.left_corners_found and s.right_corners_found)
                session.message = (
                    f"自动采集完成：共 {len(session.samples)} 组，其中双目 ChArUco 有效 {valid_cnt} 组。{skip_note}"
                )
            session.status = "ready"
            session.progress = 1.0
            self._storage.save_session(session)
            await self._event_bus.publish(
                "calibration.capture_completed",
                {
                    "session_id": session.session_id,
                    "camera_mode": session.camera_mode.value,
                    "valid_pairs": valid_cnt,
                    "total": len(session.samples),
                },
                source="calibration_service",
            )
            return session
        except Exception as exc:
            logger.exception("Auto calibration capture failed: %s", exc)
            session.status = "failed"
            session.message = f"采集异常: {exc}"
            self._storage.save_session(session)
            return session

    async def capture_single_sample(
        self,
        *,
        session_id: str | None = None,
        squares_x: int = 7,
        squares_y: int = 5,
        square_size_m: float = 0.030,
        marker_size_m: float = 0.022,
        aruco_dict: ArucoDictionaryName = ArucoDictionaryName.DICT_5X5_100,
        min_charuco_corners: int = 6,
        hand_eye_mode: HandEyeMode = HandEyeMode.EYE_IN_HAND,
        camera_mode: CameraMode | None = None,
    ) -> tuple[CalibrationSession, CapturedSampleRecord]:
        """Capture one manual ChArUco sample (mono or stereo) + current stationary arm 6-DOF pose."""
        validate_charuco_spec(squares_x, squares_y, square_size_m, marker_size_m, aruco_dict)

        cam_updates: dict[str, Any] = {
            "squares_x": squares_x,
            "squares_y": squares_y,
            "square_size_m": square_size_m,
            "marker_size_m": marker_size_m,
            "aruco_dict": aruco_dict,
            "min_charuco_corners": min_charuco_corners,
        }
        if camera_mode is not None:
            cam_updates["camera_mode"] = camera_mode
        cam_cfg = self.update_camera_config(cam_updates)
        self._camera.set_hand_eye_mode(hand_eye_mode)

        session: CalibrationSession | None = None
        if session_id:
            session = self.get_session(session_id)
        else:
            with self._lock:
                existing = self._current_session
            if (
                existing is not None
                and existing.camera_mode == cam_cfg.camera_mode
                and existing.squares_x == squares_x
                and existing.squares_y == squares_y
                and math.isclose(existing.square_size_m, square_size_m, abs_tol=1e-6)
                and math.isclose(existing.marker_size_m, marker_size_m, abs_tol=1e-6)
                and existing.aruco_dict == aruco_dict
            ):
                session = existing

        if session is None:
            mode_cn = "单目" if cam_cfg.camera_mode == CameraMode.MONOCULAR else "双目"
            session = CalibrationSession(
                name=f"手动采集 ({mode_cn} · {hand_eye_mode.value})",
                camera_mode=cam_cfg.camera_mode,
                board_type="charuco",
                squares_x=squares_x,
                squares_y=squares_y,
                square_size_m=square_size_m,
                marker_size_m=marker_size_m,
                aruco_dict=aruco_dict,
                min_charuco_corners=min_charuco_corners,
                hand_eye_mode=hand_eye_mode,
                source_type=cam_cfg.source_type,
                target_samples=12,
                status="ready",
            )
            with self._lock:
                self._current_session = session

        sdir = self._storage.session_dir(session.session_id)
        sample = await asyncio.to_thread(
            self._snap_and_save_sample, session, sdir, len(session.samples) + 1, 0.0
        )
        session.samples.append(sample)
        session.status = "ready"
        session.message = f"已手动采集第 {len(session.samples)} 组 ChArUco 图像。"
        self._storage.save_session(session)
        return session.model_copy(deep=True), sample

    def delete_sample(self, session_id: str, sample_id: str) -> CalibrationSession:
        session = self.get_session(session_id)
        sdir = self._storage.session_dir(session.session_id)
        kept = []
        for s in session.samples:
            if s.sample_id == sample_id:
                for fname in (s.left_image_file, s.right_image_file, f"{s.sample_id}_preview.jpg"):
                    if not fname:
                        continue
                    p = sdir / fname
                    if p.exists():
                        p.unlink()
            else:
                kept.append(s)
        session.samples = kept
        self._storage.save_session(session)
        return session.model_copy(deep=True)

    def _snap_and_save_sample(
        self,
        session: CalibrationSession,
        sdir: Path,
        index: int,
        settled_ms: float,
    ) -> CapturedSampleRecord:
        arm = self._robot.read_arm_state()
        left, right, _ = self._camera.capture_frames()
        is_mono = session.camera_mode == CameraMode.MONOCULAR or right is None

        board = create_charuco_board(
            session.squares_x,
            session.squares_y,
            session.square_size_m,
            session.marker_size_m,
            session.aruco_dict,
        )
        detector = create_charuco_detector(board)

        det_l = detect_charuco_board(
            left,
            squares_x=session.squares_x,
            squares_y=session.squares_y,
            square_size_m=session.square_size_m,
            marker_size_m=session.marker_size_m,
            aruco_dict=session.aruco_dict,
            min_corners=session.min_charuco_corners,
            board=board,
            detector=detector,
        )

        if is_mono:
            left_fname = f"sample_{index:03d}_mono.jpg"
            right_fname = ""
            ok_r = False
            r_corners_cnt = 0
            r_markers_cnt = 0
            det_r = None
        else:
            assert right is not None
            left_fname = f"sample_{index:03d}_left.jpg"
            right_fname = f"sample_{index:03d}_right.jpg"
            det_r = detect_charuco_board(
                right,
                squares_x=session.squares_x,
                squares_y=session.squares_y,
                square_size_m=session.square_size_m,
                marker_size_m=session.marker_size_m,
                aruco_dict=session.aruco_dict,
                min_corners=session.min_charuco_corners,
                board=board,
                detector=detector,
            )
            ok_r = det_r.valid
            r_corners_cnt = det_r.corners_count
            r_markers_cnt = det_r.markers_count

        sample = CapturedSampleRecord(
            index=index,
            left_image_file=left_fname,
            right_image_file=right_fname,
            left_corners_found=det_l.valid,
            right_corners_found=ok_r,
            left_corners_count=det_l.corners_count,
            right_corners_count=r_corners_cnt,
            left_markers_count=det_l.markers_count,
            right_markers_count=r_markers_cnt,
            arm_ee_pose={
                "x": arm.ee_pose.x,
                "y": arm.ee_pose.y,
                "z": arm.ee_pose.z,
                "roll": arm.ee_pose.roll,
                "pitch": arm.ee_pose.pitch,
                "yaw": arm.ee_pose.yaw,
            },
            arm_joints_rad=list(arm.joint_positions_rad),
            settled_elapsed_ms=round(settled_ms, 2),
        )

        cv2.imwrite(str(sdir / sample.left_image_file), left)
        if not is_mono and right is not None and sample.right_image_file:
            cv2.imwrite(str(sdir / sample.right_image_file), right)

        # Render preview thumbnail with ChArUco overlay for Web UI sample gallery
        prev_l = left.copy()
        draw_charuco_overlay(prev_l, det_l)
        if is_mono:
            thumb = cv2.resize(prev_l, (320, 240))
        else:
            assert right is not None and det_r is not None
            prev_r = right.copy()
            draw_charuco_overlay(prev_r, det_r)
            if prev_l.shape != prev_r.shape:
                prev_r = cv2.resize(prev_r, (prev_l.shape[1], prev_l.shape[0]))
            thumb = cv2.resize(np.hstack([prev_l, prev_r]), (360, 135))
        cv2.imwrite(str(sdir / f"{sample.sample_id}_preview.jpg"), thumb)
        return sample

    def get_sample_preview_jpeg(self, session_id: str, sample_id: str) -> bytes:
        sdir = self._storage.session_dir(session_id)
        p = sdir / f"{sample_id}_preview.jpg"
        if not p.exists():
            raise FileNotFoundError(f"Preview for sample '{sample_id}' not found.")
        return p.read_bytes()

    # --- Stage 2a: Monocular Intrinsics Calibration ---

    async def run_monocular_calibration(
        self, session_id: str | None = None, *, eye: str = "both"
    ) -> dict[str, Any]:
        session = self.get_session(session_id)
        sdir = self._storage.session_dir(session.session_id)
        bundle = self._ensure_session_bundle(session)

        res: dict[str, Any] = {}
        if session.camera_mode == CameraMode.MONOCULAR:
            if eye == "right":
                raise ValueError("当前会话为单目相机模式，不存在右目相机。")
            ml: MonoIntrinsicsResult = await asyncio.to_thread(
                solve_monocular_intrinsics, session, sdir, camera_role="mono"
            )
            bundle.mono_left = ml
            bundle.mono_right = None
            res["mono_left"] = ml.model_dump()
        else:
            if eye in ("left", "both"):
                ml = await asyncio.to_thread(
                    solve_monocular_intrinsics, session, sdir, camera_role="left"
                )
                bundle.mono_left = ml
                res["mono_left"] = ml.model_dump()
            if eye in ("right", "both"):
                mr: MonoIntrinsicsResult = await asyncio.to_thread(
                    solve_monocular_intrinsics, session, sdir, camera_role="right"
                )
                bundle.mono_right = mr
                res["mono_right"] = mr.model_dump()

        bundle.updated_at = time.time()
        self._storage.save_session(session)
        return {
            "ok": True,
            "session_id": session.session_id,
            "camera_mode": session.camera_mode.value,
            **res,
        }

    # --- Stage 2b: Stereo Calibration (Stereo Mode Only) ---

    async def run_stereo_calibration(self, session_id: str | None = None) -> dict[str, Any]:
        session = self.get_session(session_id)
        if session.camera_mode == CameraMode.MONOCULAR:
            raise ValueError("当前会话为单目相机模式，无需执行双目外参标定。")

        sdir = self._storage.session_dir(session.session_id)
        bundle = self._ensure_session_bundle(session)

        if bundle.mono_left is None or bundle.mono_right is None:
            await self.run_monocular_calibration(session.session_id, eye="both")
        assert bundle.mono_left is not None and bundle.mono_right is not None

        stereo: StereoCalibrationResult = await asyncio.to_thread(
            solve_stereo_calibration, session, sdir, bundle.mono_left, bundle.mono_right
        )
        bundle.stereo = stereo
        bundle.updated_at = time.time()
        self._storage.save_session(session)
        return {"ok": True, "session_id": session.session_id, "stereo": stereo.model_dump()}

    # --- Stage 2c: Hand-Eye Calibration ---

    async def run_hand_eye_calibration(
        self,
        session_id: str | None = None,
        *,
        method: str = "PARK",
        use_factory_intrinsics: bool = True,
        optimize_joint_zero_offsets: bool = False,
    ) -> dict[str, Any]:
        session = self.get_session(session_id)
        sdir = self._storage.session_dir(session.session_id)
        bundle = self._ensure_session_bundle(session)

        used_factory = False
        if bundle.mono_left is None or (
            use_factory_intrinsics
            and session.source_type in DEPTH_SOURCE_TYPES
            and bundle.mono_left.camera_role == "factory_rgbd"
        ):
            factory_intr = (
                self._get_live_factory_intrinsics()
                if (use_factory_intrinsics and session.source_type in DEPTH_SOURCE_TYPES)
                else None
            )
            if factory_intr is not None:
                bundle.mono_left = await asyncio.to_thread(
                    evaluate_factory_intrinsics,
                    session,
                    sdir,
                    width=int(factory_intr.width),
                    height=int(factory_intr.height),
                    fx=float(factory_intr.fx),
                    fy=float(factory_intr.fy),
                    cx=float(factory_intr.cx),
                    cy=float(factory_intr.cy),
                    dist_coeffs=[float(c) for c in (factory_intr.dist_coeffs or [])],
                )
                used_factory = True
            elif bundle.mono_left is None:
                await self.run_monocular_calibration(session.session_id, eye="left")
        else:
            used_factory = bundle.mono_left.camera_role == "factory_rgbd"
        assert bundle.mono_left is not None

        fk_fn = self._robot.forward_kinematics if optimize_joint_zero_offsets else None
        cand_indices = (
            self._robot.calibratable_zero_offset_joint_indices()
            if optimize_joint_zero_offsets
            else None
        )
        he: HandEyeCalibrationResult = await asyncio.to_thread(
            solve_hand_eye_calibration,
            session,
            sdir,
            bundle.mono_left,
            method=method,
            fk_fn=fk_fn,
            optimize_joint_zero_offsets=optimize_joint_zero_offsets,
            calibratable_joint_indices=cand_indices,
        )
        bundle.hand_eye = he
        bundle.tcp_offset_xyz_rpy = list(self._robot.get_tcp_offset())
        bundle.updated_at = time.time()
        self._storage.save_session(session)
        return {
            "ok": True,
            "session_id": session.session_id,
            "used_factory_intrinsics": used_factory,
            "mono_left": bundle.mono_left.model_dump(),
            "hand_eye": he.model_dump(),
        }

    # --- Stage 3: Test Verification & Save/Activate ---

    async def run_verification(self, session_id: str | None = None) -> dict[str, Any]:
        session = self.get_session(session_id)
        sdir = self._storage.session_dir(session.session_id)
        bundle = self._ensure_session_bundle(session)

        # Capture a fresh live frame for optional live 3D ChArUco projection check
        left_live, _, meta = await asyncio.to_thread(self._camera.capture_frames)
        arm = self._robot.read_arm_state()
        live_ee = {
            "x": arm.ee_pose.x,
            "y": arm.ee_pose.y,
            "z": arm.ee_pose.z,
            "roll": arm.ee_pose.roll,
            "pitch": arm.ee_pose.pitch,
            "yaw": arm.ee_pose.yaw,
        }
        report: CalibrationVerificationReport = await asyncio.to_thread(
            verify_calibration_bundle,
            bundle,
            session=session,
            session_dir=sdir,
            live_left_bgr=left_live if meta.get("live") else None,
            live_arm_ee_pose=live_ee,
        )
        bundle.verification = report
        bundle.updated_at = time.time()
        self._storage.save_session(session)
        return {"ok": True, "session_id": session.session_id, "verification": report.model_dump()}

    async def activate_calibration(
        self,
        session_id: str | None = None,
        *,
        version_override: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Persist calibrated data to disk and activate it in WorldStateStore immediately."""
        session = self.get_session(session_id)
        bundle = self._ensure_session_bundle(session)

        if bundle.camera_mode == CameraMode.MONOCULAR:
            if bundle.mono_left is None or bundle.hand_eye is None:
                raise ValueError("单目模式请先完成单目内参标定与手眼标定后再保存激活。")
        else:
            if (
                bundle.mono_left is None
                or bundle.mono_right is None
                or bundle.stereo is None
                or bundle.hand_eye is None
            ):
                raise ValueError("双目模式请先完成左右单目内参、双目外参与手眼标定后再保存激活。")

        if bundle.verification is None:
            await self.run_verification(session.session_id)

        if version_override and version_override.strip():
            bundle.calibration_version = version_override.strip()
        bundle.notes = notes
        bundle.tcp_offset_xyz_rpy = list(self._robot.get_tcp_offset())
        bundle.is_calibrated = True
        bundle.updated_at = time.time()
        session.status = "calibrated"
        self._storage.save_session(session)
        saved_path = self._storage.save_active_bundle(bundle)

        with self._lock:
            self._active_bundle = bundle
        self._apply_bundle_to_world(bundle)

        await self._event_bus.publish(
            "calibration.activated",
            {
                "calibration_version": bundle.calibration_version,
                "camera_mode": bundle.camera_mode.value,
                "hand_eye_mode": bundle.hand_eye_mode.value,
                "verified": bundle.verification.passed if bundle.verification else False,
            },
            source="calibration_service",
            priority=80,
        )
        return {
            "ok": True,
            "saved_path": str(saved_path),
            "bundle": bundle.model_dump(),
        }

    async def activate_history_version(self, version: str) -> dict[str, Any]:
        bundle = self._storage.load_history_bundle(version)
        if bundle is None:
            raise KeyError(f"Calibration version '{version}' not found in history.")
        bundle.is_calibrated = True
        bundle.updated_at = time.time()
        self._storage.save_active_bundle(bundle)
        with self._lock:
            self._active_bundle = bundle
        self._apply_bundle_to_world(bundle)
        await self._event_bus.publish(
            "calibration.activated",
            {
                "calibration_version": bundle.calibration_version,
                "camera_mode": bundle.camera_mode.value,
                "from_history": True,
            },
            source="calibration_service",
            priority=80,
        )
        return {"ok": True, "bundle": bundle.model_dump()}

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
    EyeToHandBoardOrientation,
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


def _eye_to_hand_roll_base_rad(board_orientation: EyeToHandBoardOrientation) -> float:
    """Base end-effector roll (rad) that flips a parallel-jaw-clamped ChArUco board face-up (+Z_base).

    On B601-DM (`ReBot_Arm_DM.urdf`), `finger_left` slides along `+Y_ee` (robot left at home).
    Thus a rigid board inserted between the parallel fingers has its printed surface normal along
    `+Y_ee` (`face_left`) or `-Y_ee` (`face_right`). Rotating `roll = +pi/2` maps `+Y_ee -> +Z_base`
    (straight UP toward an overhead global camera), while `roll = -pi/2` maps `-Y_ee -> +Z_base`.
    """
    if board_orientation == EyeToHandBoardOrientation.FACE_LEFT:
        return math.pi / 2.0
    if board_orientation == EyeToHandBoardOrientation.FACE_RIGHT:
        return -math.pi / 2.0
    return 0.0


def build_eye_to_hand_preview_pose(
    config: AppConfig,
    *,
    board_orientation: EyeToHandBoardOrientation = EyeToHandBoardOrientation.FACE_LEFT,
    board_center_x_m: float = 0.34,
    board_center_y_m: float = 0.0,
) -> Pose3D:
    """Build a safe, 6-DoF IK-reachable overhead center preview pose with the ChArUco board rotated face-up."""
    bounds = config.workspace.safe_workspace_bounds
    keep_outs = config.workspace.keep_out_zones
    cx = max(0.26, min(0.38, float(board_center_x_m)))
    cy = max(-0.14, min(0.14, float(board_center_y_m)))
    cz = 0.28

    x = max(bounds.x_min + 0.04, min(min(bounds.x_max - 0.06, 0.45), cx))
    y = max(bounds.y_min + 0.08, min(bounds.y_max - 0.08, cy))
    z = max(bounds.z_min + 0.06, min(bounds.z_max - 0.05, cz))
    for kz in keep_outs:
        if kz.contains(x, y, z):
            x = min(x, kz.x_min - 0.03) if x > 0.35 else max(x, kz.x_max + 0.03)

    roll = _eye_to_hand_roll_base_rad(board_orientation)
    pitch = math.radians(8.0)
    yaw = math.atan2(y, max(x, 0.15))
    return Pose3D(
        x=round(x, 4),
        y=round(y, 4),
        z=round(z, 4),
        roll=round(roll, 4),
        pitch=round(pitch, 4),
        yaw=round(yaw, 4),
        frame_id=config.workspace.frame_id,
        unit="m",
        source="calibration_eye_to_hand_preview",
    )


def generate_multi_angle_poses(
    config: AppConfig,
    *,
    num_samples: int,
    hand_eye_mode: HandEyeMode,
    board_center_x_m: float = 0.32,
    board_center_y_m: float = 0.0,
    board_center_z_m: float = 0.005,
    board_orientation: EyeToHandBoardOrientation = EyeToHandBoardOrientation.FACE_LEFT,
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

    if use_b601_kinematics and hand_eye_mode == HandEyeMode.EYE_TO_HAND:
        # B601-DM Eye-to-Hand overhead face-up pose dome (verified 20/20 strict 6-DoF Pinocchio IK
        # inside B601-DM joint limits for face_left (+90°), face_right (-90°), and keep_current (0°)).
        # Keeps >= 26cm Z clearance for rigid ChArUco boards while spanning 3 height layers and rich
        # non-coplanar Roll/Pitch/Yaw tilt angles for well-conditioned AX=XB hand-eye calibration.
        roll_base = _eye_to_hand_roll_base_rad(board_orientation)
        cx0 = max(0.26, min(0.38, float(board_center_x_m)))
        cy0 = max(-0.14, min(0.14, float(board_center_y_m)))
        layers = 3 if n >= 9 else 2

        for idx in range(n):
            frac = (idx + 0.5) / n
            angle = idx * golden_angle
            layer = (idx * layers) // n
            r = 0.015 + 0.065 * math.sqrt(frac)
            x = cx0 + r * math.cos(angle)
            y = cy0 + r * math.sin(angle)
            z = 0.26 + 0.055 * layer
            roll = roll_base + math.radians(24.0 * math.sin(angle))
            pitch = math.radians(8.0 + 18.0 * math.cos(angle))
            yaw = math.atan2(y, max(x, 0.15)) + math.radians(22.0 * math.sin(idx * 1.35))

            x = max(bounds.x_min + 0.04, min(min(bounds.x_max - 0.06, 0.45), x))
            y = max(bounds.y_min + 0.08, min(bounds.y_max - 0.08, y))
            z = max(bounds.z_min + 0.06, min(bounds.z_max - 0.05, z))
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
        cameras: Any | None = None,
    ) -> None:
        self._config = config
        self._robot = robot
        self._world = world
        self._safety = safety
        self._event_bus = event_bus
        self._root_dir = root_dir or Path.cwd()
        self._depth_cameras = depth_cameras
        self._cameras = cameras

        data_dir = Path(config.system.data_dir)
        if not data_dir.is_absolute():
            data_dir = self._root_dir / data_dir
        adapter_name = str(
            getattr(robot, "adapter_name", "") or config.hardware.adapter or ""
        ).strip()
        # Isolate MuJoCo simulation calibrations from real-hardware `data/calibrations/` (Hard Invariant #8)
        cal_subdir = f"calibrations_{adapter_name}" if adapter_name.startswith("mujoco_") else "calibrations"
        self._storage = CalibrationStorage(data_dir / cal_subdir)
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
        self._active_bundles: dict[str, CalibrationBundle] = {}
        self._selected_camera_id: str = rgbd_cam_id if default_explicit_src in DEPTH_SOURCE_TYPES else "camera"
        self._current_session: CalibrationSession | None = None
        self._capture_task: asyncio.Task[CalibrationSession] | None = None
        self._capture_cancel_event = threading.Event()
        self._charuco_cache_key: tuple[Any, ...] | None = None
        self._charuco_cache_pair: tuple[Any, Any] | None = None

    def set_cameras(self, cameras: Any | None) -> None:
        with self._lock:
            self._cameras = cameras

    @property
    def active_bundles(self) -> dict[str, CalibrationBundle]:
        with self._lock:
            return {k: v.model_copy(deep=True) for k, v in self._active_bundles.items()}

    def _resolve_camera_id(
        self,
        camera_id: str | None = None,
        *,
        hand_eye_mode: HandEyeMode | None = None,
    ) -> str:
        explicit = (camera_id or "").strip()
        if explicit:
            return explicit
        if hand_eye_mode is not None and self._cameras is not None:
            for src in self._cameras.list_sources():
                if src.mount_mode == hand_eye_mode.value:
                    return src.camera_id
        with self._lock:
            sel = self._selected_camera_id
        if self._cameras is not None:
            if sel and self._cameras.get(sel) is not None:
                return sel
            ids = self._cameras.list_camera_ids()
            if ids:
                return ids[0]
        return self._camera.config.depth_camera_id or "camera"

    def _capture_frames_for_camera(
        self,
        camera_id: str | None = None,
        *,
        hand_eye_mode: HandEyeMode | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
        """Capture frame(s) from a specific camera without disrupting other active camera streams."""
        if hand_eye_mode is not None:
            self._camera.set_hand_eye_mode(hand_eye_mode)
        if self._camera._capture_frames_is_overridden():
            return self._camera.capture_frames()
        cid = self._resolve_camera_id(camera_id, hand_eye_mode=hand_eye_mode)
        if self._cameras is not None:
            src = self._cameras.get(cid)
            if src is not None:
                # Keep synthetic ChArUco ray-traced mock rendering for offline calibration tests
                # when no real USB / MuJoCo / depth camera is backing this camera_id.
                if src.driver_name not in ("mock_rgb", "mock_rgbd"):
                    pkt = src.read_rgb(timeout_s=0.35)
                    if pkt is not None and pkt.rgb_bgr is not None and pkt.rgb_bgr.size > 0:
                        return pkt.rgb_bgr, pkt.right_bgr, {**pkt.meta, "camera_id": cid, "live": True}
                    h = src.read_sensor_health()
                    cfg = self._camera.config
                    err_frame = np.full((cfg.height, cfg.width, 3), 24, dtype=np.uint8)
                    return err_frame, None, {
                        "source": src.driver_name,
                        "camera_id": cid,
                        "camera_mode": CameraMode.MONOCULAR.value,
                        "live": False,
                        "error": h.error_message or f"摄像头 '{cid}' 离线或读取超时。",
                    }
        left, right, meta = self._camera.capture_frames()
        return left, right, {**meta, "camera_id": cid}

    def render_preview_jpeg(
        self,
        *,
        camera_id: str | None = None,
        draw_corners: bool | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Render calibration preview JPEG with optional ChArUco corner overlay for any camera_id."""
        cid = (camera_id or "").strip()
        if not cid or self._cameras is None or self._cameras.get(cid) is None:
            return self._camera.render_preview_jpeg(draw_corners=draw_corners)
        src = self._cameras.get(cid)
        assert src is not None
        if src.driver_name in ("mock_rgb", "mock_rgbd") and self._camera.config.source_type in (
            StereoCameraSourceType.MOCK_MONO,
            StereoCameraSourceType.MOCK_STEREO,
        ):
            self._camera.set_hand_eye_mode(
                HandEyeMode.EYE_TO_HAND if src.mount_mode == "eye_to_hand" else HandEyeMode.EYE_IN_HAND
            )
            return self._camera.render_preview_jpeg(draw_corners=draw_corners)
        cfg = self._camera.config
        left, right, meta = self._capture_frames_for_camera(cid)
        use_overlay = cfg.draw_corners_overlay if draw_corners is None else draw_corners
        l_found, l_corners_cnt, l_markers_cnt = False, 0, 0
        if use_overlay and meta.get("live", False):
            cache_key = (
                cfg.squares_x,
                cfg.squares_y,
                cfg.square_size_m,
                cfg.marker_size_m,
                cfg.aruco_dict,
            )
            with self._lock:
                cached = self._charuco_cache_pair if self._charuco_cache_key == cache_key else None
            if cached is not None:
                board, detector = cached
            else:
                board = create_charuco_board(
                    cfg.squares_x, cfg.squares_y, cfg.square_size_m, cfg.marker_size_m, cfg.aruco_dict
                )
                detector = create_charuco_detector(board)
                with self._lock:
                    self._charuco_cache_key = cache_key
                    self._charuco_cache_pair = (board, detector)
            det_l = detect_charuco_board(
                left,
                squares_x=cfg.squares_x,
                squares_y=cfg.squares_y,
                square_size_m=cfg.square_size_m,
                marker_size_m=cfg.marker_size_m,
                aruco_dict=cfg.aruco_dict,
                min_corners=cfg.min_charuco_corners,
                board=board,
                detector=detector,
            )
            l_found = det_l.valid
            l_corners_cnt = det_l.corners_count
            l_markers_cnt = det_l.markers_count
            draw_charuco_overlay(left, det_l)
        l_color = (80, 220, 120) if l_found else (160, 170, 190)
        badge = f"[{cid}] ChArUco: {l_corners_cnt} pts / {l_markers_cnt} mk ({'OK' if l_found else '--'})"
        cv2.putText(left, badge, (12, left.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.52, l_color, 2, cv2.LINE_AA)
        combined = np.hstack([left, right]) if right is not None else left
        ok, encoded = cv2.imencode(".jpg", combined, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return (encoded.tobytes() if ok else b""), {
            **meta,
            "camera_id": cid,
            "left_corners_found": l_found,
            "left_corners_count": l_corners_cnt,
            "left_markers_count": l_markers_cnt,
            "timestamp": time.time(),
        }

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

    def _get_live_factory_intrinsics(self, camera_id: str | None = None) -> Any | None:
        """Return active depth/camera factory intrinsics (e.g. RealSense EEPROM) if connected."""
        cid = (camera_id or "").strip()
        if self._cameras is not None and cid:
            src = self._cameras.get(cid)
            if src is not None and src.has_depth:
                try:
                    intr = src.get_intrinsics()
                except Exception:
                    intr = None
                if intr is not None and float(getattr(intr, "fx", 0.0)) > 0.0 and float(getattr(intr, "fy", 0.0)) > 0.0:
                    return intr
        if self._depth_cameras is None:
            return None
        target_id = cid or self._camera.config.depth_camera_id or None
        if not cid and self._camera.config.source_type not in DEPTH_SOURCE_TYPES:
            return None
        adapter = self._depth_cameras.get_source(target_id)
        if adapter is None:
            return None
        if cid and adapter.camera_id != cid:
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

    def update_camera_config(
        self, updates: dict[str, Any], *, reconfigure_depth: bool = True
    ) -> CameraStreamConfig:
        """Update camera mode/source/ChArUco parameters and persist to disk."""
        cfg = self._camera.update_config(updates, reconfigure_depth=reconfigure_depth)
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
        """Restore all persisted per-camera calibration bundles & TCP offset on startup.

        Precedence per camera:
        1. Active verified ChArUco calibration bundle on disk (`active/<camera_id>.json` or legacy
           `active_calibration.json`) ALWAYS wins for that camera.
        2. For any remaining camera without a ChArUco bundle, if `allow_nominal_extrinsics` is
           enabled globally or in `calibration.per_camera[camera_id]`, populate nominal CAD /
           simulator hand-eye extrinsics tagged honestly as `calibration_source="nominal_cad"`.
        """
        saved_tcp = self._storage.load_tcp_offset()
        if saved_tcp is not None:
            applied_tcp = self._robot.set_tcp_offset(saved_tcp)
            self._config.calibration.tcp_offset_xyz_rpy = list(applied_tcp)
            self._world.set_calibration(tcp_offset_xyz_rpy=applied_tcp)

        expected_sim = bool(self._robot.is_simulation)
        cal_cfg = self._config.calibration
        override_persisted = bool(getattr(cal_cfg, "override_persisted", False))
        override_cams: set[str] = set()
        if override_persisted:
            override_cams.update(str(k) for k in (cal_cfg.per_camera or {}).keys())
            if (
                not override_cams
                and (cal_cfg.nominal_hand_eye_matrix_4x4 is not None or cal_cfg.nominal_hand_eye_xyz_m is not None)
            ):
                if self._cameras is not None:
                    override_cams.update(self._cameras.list_camera_ids())
                override_cams.add(self._config.grasp.rgbd.camera_peripheral_id or "camera")

        bundles = self._storage.load_active_bundles()
        calibrated_bundles: dict[str, CalibrationBundle] = {}
        for cid, b in bundles.items():
            if not b.is_calibrated:
                continue
            if bool(b.is_simulation) != expected_sim:
                logger.info(
                    "Skipping persisted calibration '%s' for camera '%s' (bundle is_simulation=%s != runtime %s)",
                    b.calibration_version,
                    cid,
                    b.is_simulation,
                    expected_sim,
                )
                continue
            if override_persisted and cid in override_cams:
                logger.info(
                    "Skipping persisted calibration '%s' for camera '%s' due to explicit --calibration override",
                    b.calibration_version,
                    cid,
                )
                continue
            calibrated_bundles[cid] = b

        primary_bundle: CalibrationBundle | None = None
        if calibrated_bundles:
            # Order eye_to_hand before eye_in_hand (and oldest -> newest within each group) so a
            # high-precision wrist eye_in_hand calibration's joint zero offsets take precedence over
            # a fixed global camera's offsets on startup.
            ordered = sorted(
                calibrated_bundles.items(),
                key=lambda kv: (1 if kv[1].hand_eye_mode == HandEyeMode.EYE_IN_HAND else 0, kv[1].updated_at),
            )
            with self._lock:
                self._active_bundles = dict(calibrated_bundles)
                self._active_bundle = ordered[-1][1]
            for idx, (cid, bundle) in enumerate(ordered):
                is_last = idx == len(ordered) - 1
                self._apply_bundle_to_world(
                    bundle,
                    preserve_explicit_tcp=(saved_tcp is not None),
                    camera_id_override=cid,
                    set_as_primary=is_last,
                )
                logger.info(
                    "Loaded persisted active calibration '%s' for camera '%s' (camera_mode=%s, hand_eye=%s, verified=%s)",
                    bundle.calibration_version,
                    cid,
                    bundle.camera_mode.value,
                    bundle.hand_eye_mode.value,
                    bundle.verification.passed if bundle.verification else False,
                )
            primary_bundle = ordered[-1][1]
        else:
            legacy = self._storage.load_active_bundle()
            if legacy is not None and (
                bool(legacy.is_simulation) != expected_sim
                or (override_persisted and (legacy.camera_id or "camera") in override_cams)
            ):
                legacy = None
            with self._lock:
                self._active_bundle = legacy
                self._active_bundles = {}
            primary_bundle = legacy

        # Fill nominal CAD / simulator extrinsics for any camera lacking a persisted ChArUco bundle
        self._apply_nominal_extrinsics_to_world(calibrated_camera_ids=set(calibrated_bundles.keys()))
        return primary_bundle

    def _apply_nominal_extrinsics_to_world(
        self,
        *,
        calibrated_camera_ids: set[str] | None = None,
    ) -> bool:
        """Apply explicit CAD / simulator nominal hand-eye extrinsics (never claims ChArUco verified)."""
        from rebot_agent.calibration.camera import (
            euler_rpy_to_matrix,
            make_transform_4x4,
            matrix_to_euler_rpy,
        )

        cal_cfg = self._config.calibration
        skip_ids = set(calibrated_camera_ids or set())
        per_cam_cfg = dict(cal_cfg.per_camera or {})

        # Build candidate camera list from CameraManager (if present) + per_camera overrides + legacy primary
        target_ids: list[str] = []
        if self._cameras is not None:
            target_ids.extend(self._cameras.list_camera_ids())
        for cid in per_cam_cfg:
            if cid not in target_ids:
                target_ids.append(cid)
        if not target_ids:
            target_ids.append(self._config.grasp.rgbd.camera_peripheral_id or "camera")

        any_applied = False
        has_primary = bool(skip_ids)

        for cid in target_ids:
            if cid in skip_ids:
                continue
            cam_ov = dict(per_cam_cfg.get(cid) or {})
            allow_nom = bool(cam_ov.get("allow_nominal_extrinsics", cal_cfg.allow_nominal_extrinsics))
            if not allow_nom:
                continue

            src = self._cameras.get(cid) if self._cameras is not None else None
            depth_src = None
            if self._depth_cameras is not None:
                cand_d = self._depth_cameras.get_source(cid)
                if cand_d is not None and cand_d.camera_id == cid:
                    depth_src = cand_d

            mode = str(
                cam_ov.get("hand_eye_mode")
                or (src.mount_mode if src is not None and src.mount_mode in ("eye_in_hand", "eye_to_hand") else "")
                or (depth_src.mount_mode if depth_src is not None else "")
                or cal_cfg.hand_eye_mode
                or (self._config.grasp.rgbd.mount_mode if self._config.grasp.rgbd.mount_mode != "auto" else "eye_in_hand")
            )
            mat_4x4: np.ndarray | None = None
            intr_k: list[list[float]] | None = None

            raw_mat_cfg = cam_ov.get("nominal_hand_eye_matrix_4x4")
            raw_xyz_cfg = cam_ov.get("nominal_hand_eye_xyz_m")
            raw_rpy_cfg = cam_ov.get("nominal_hand_eye_rpy_rad")
            raw_k_cfg = cam_ov.get("nominal_intrinsics_k")
            override_persisted = bool(getattr(cal_cfg, "override_persisted", False))

            # Use top-level nominal matrix ONLY if this camera matches top-level hand_eye_mode (or single camera)
            is_top_match = (
                len(target_ids) == 1
                or (cal_cfg.hand_eye_mode and cal_cfg.hand_eye_mode == mode)
                or cid == (self._config.grasp.rgbd.camera_peripheral_id or "camera")
            )

            def _read_live_sim_geometry(
                _dsrc: Any = depth_src,
                _rsrc: Any = src,
                _mode: str = mode,
            ) -> tuple[np.ndarray | None, list[list[float]] | None]:
                if _dsrc is not None and _dsrc.is_simulation:
                    pkt = _dsrc.read_rgbd(timeout_s=0.5)
                    if pkt is not None:
                        raw_m = pkt.meta.get("t_ee_cam_4x4") if _mode == "eye_in_hand" else pkt.meta.get("t_base_cam_4x4")
                        m_out = np.asarray(raw_m, dtype=np.float64).reshape(4, 4) if raw_m is not None else None
                        k_out = (
                            [[round(float(v), 4) for v in row] for row in pkt.intrinsics_k]
                            if pkt.intrinsics_k is not None
                            else None
                        )
                        return m_out, k_out
                if _rsrc is not None and _rsrc.is_simulation:
                    pkt_rgb = _rsrc.read_rgb(timeout_s=0.5)
                    if pkt_rgb is not None:
                        raw_m = (
                            pkt_rgb.meta.get("t_ee_cam_4x4")
                            if _mode == "eye_in_hand"
                            else pkt_rgb.meta.get("t_base_cam_4x4")
                        )
                        m_out = np.asarray(raw_m, dtype=np.float64).reshape(4, 4) if raw_m is not None else None
                        k_out = (
                            [[round(float(v), 4) for v in row] for row in pkt_rgb.intrinsics_k]
                            if pkt_rgb.intrinsics_k is not None
                            else None
                        )
                        return m_out, k_out
                return None, None

            is_live_mujoco = (
                (
                    depth_src is not None
                    and depth_src.is_simulation
                    and "mujoco" in str(depth_src.driver_name or "").lower()
                    and depth_src.is_online()
                )
                or (
                    src is not None
                    and src.is_simulation
                    and "mujoco" in str(src.driver_name or "").lower()
                    and src.is_online()
                )
            )
            # For an already-online MuJoCo simulator without an explicit CLI `--calibration` override,
            # read exact analytical poses directly from the loaded MJCF scene first (so any XML camera
            # change stays auto-aligned); otherwise use explicit YAML calibration parameters seamlessly.
            if (not override_persisted) and is_live_mujoco:
                mat_4x4, intr_k = _read_live_sim_geometry()

            if mat_4x4 is None:
                if raw_mat_cfg is not None:
                    mat_4x4 = np.asarray(raw_mat_cfg, dtype=np.float64).reshape(4, 4)
                elif raw_xyz_cfg is not None:
                    xyz = np.asarray(raw_xyz_cfg[:3], dtype=np.float64)
                    rpy = raw_rpy_cfg or [0.0, 0.0, 0.0]
                    mat_4x4 = make_transform_4x4(euler_rpy_to_matrix(rpy[0], rpy[1], rpy[2]), xyz)
                elif is_top_match and cal_cfg.nominal_hand_eye_matrix_4x4 is not None:
                    mat_4x4 = np.asarray(cal_cfg.nominal_hand_eye_matrix_4x4, dtype=np.float64).reshape(4, 4)
                elif is_top_match and cal_cfg.nominal_hand_eye_xyz_m is not None:
                    xyz = np.asarray(cal_cfg.nominal_hand_eye_xyz_m[:3], dtype=np.float64)
                    rpy = cal_cfg.nominal_hand_eye_rpy_rad or [0.0, 0.0, 0.0]
                    mat_4x4 = make_transform_4x4(euler_rpy_to_matrix(rpy[0], rpy[1], rpy[2]), xyz)
                elif depth_src is not None and depth_src.is_simulation:
                    mat_4x4, intr_k = _read_live_sim_geometry()
                    if mat_4x4 is None and hasattr(depth_src, "hand_eye_matrix"):
                        mat_4x4 = np.asarray(depth_src.hand_eye_matrix(), dtype=np.float64).reshape(4, 4)
                elif src is not None and src.is_simulation:
                    mat_4x4, intr_k = _read_live_sim_geometry()
                    if mat_4x4 is None and hasattr(src, "hand_eye_matrix"):
                        mat_4x4 = np.asarray(src.hand_eye_matrix(), dtype=np.float64).reshape(4, 4)

            if mat_4x4 is None:
                continue

            if intr_k is None and raw_k_cfg is not None:
                intr_k = [[round(float(v), 4) for v in row] for row in np.asarray(raw_k_cfg, dtype=np.float64).reshape(3, 3)]
            if intr_k is None and is_top_match and cal_cfg.nominal_intrinsics_k is not None:
                intr_k = [
                    [round(float(v), 4) for v in row]
                    for row in np.asarray(cal_cfg.nominal_intrinsics_k, dtype=np.float64).reshape(3, 3)
                ]
            if intr_k is None and src is not None:
                intr_obj = src.get_intrinsics()
                if intr_obj is not None:
                    intr_k = [[round(float(v), 4) for v in row] for row in intr_obj.to_matrix_3x3()]

            trans = [round(float(v), 6) for v in mat_4x4[:3, 3]]
            rr, rp, ry = matrix_to_euler_rpy(mat_4x4[:3, :3])
            rpy_list = [round(rr, 6), round(rp, 6), round(ry, 6)]
            mat_list = [[round(float(v), 6) for v in row] for row in mat_4x4]
            ver = str(cam_ov.get("version") or f"nominal-cad-{cid}-{mode}")
            set_primary = not has_primary
            self._world.set_calibration(
                version=ver,
                valid=True,
                translation_m=trans,
                rotation_rpy_rad=rpy_list,
                hand_eye_mode=mode,
                hand_eye_matrix_4x4=mat_list,
                calibration_source="nominal_cad",
                intrinsics_k=intr_k,
                camera_id=cid,
                set_as_primary=set_primary,
            )
            if set_primary:
                cal_cfg.camera_to_base_version = ver
                cal_cfg.translation_m = trans
                cal_cfg.rotation_rpy_rad = rpy_list
                cal_cfg.hand_eye_matrix_4x4 = mat_list
                cal_cfg.valid = True
                cal_cfg.hand_eye_mode = mode
                has_primary = True
            any_applied = True
            logger.warning(
                "Activated NOMINAL CAD/SIM hand-eye extrinsics '%s' (mode=%s, camera=%s) — NOT ChArUco calibrated.",
                ver,
                mode,
                cid,
            )
        return any_applied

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

    def _authoritative_eye_in_hand_zero_offsets(
        self,
        *,
        exclude_camera_id: str | None = None,
    ) -> list[float] | None:
        """Return calibrated non-zero `joint_zero_offsets_rad` from an active `eye_in_hand` bundle, if any."""
        with self._lock:
            bundles = dict(self._active_bundles)
        cands = [
            b
            for cid, b in bundles.items()
            if cid != exclude_camera_id
            and b.is_calibrated
            and b.hand_eye_mode == HandEyeMode.EYE_IN_HAND
            and b.hand_eye is not None
            and b.hand_eye.joint_zero_offsets_rad
            and any(abs(float(v)) > 1e-6 for v in b.hand_eye.joint_zero_offsets_rad)
        ]
        if not cands:
            return None
        cands.sort(key=lambda b: b.updated_at)
        return [float(v) for v in cands[-1].hand_eye.joint_zero_offsets_rad]  # type: ignore[union-attr]

    def _apply_bundle_to_world(
        self,
        bundle: CalibrationBundle,
        *,
        preserve_explicit_tcp: bool = False,
        camera_id_override: str | None = None,
        set_as_primary: bool = True,
    ) -> None:
        trans = [0.0, 0.0, 0.0]
        rpy = [0.0, 0.0, 0.0]
        mat_4x4: list[list[float]] | None = None
        intr_k: list[list[float]] | None = None
        dof = int(self._config.hardware.arm_limits.dof)
        joint_offsets = [0.0] * dof
        if bundle.hand_eye is not None:
            trans = list(bundle.hand_eye.translation_m)
            rpy = list(bundle.hand_eye.rotation_rpy_rad)
            if bundle.hand_eye.transform_4x4:
                mat_4x4 = [list(r) for r in bundle.hand_eye.transform_4x4]
            if bundle.hand_eye.joint_zero_offsets_rad:
                joint_offsets = list(bundle.hand_eye.joint_zero_offsets_rad)
        if bundle.mono_left is not None and bundle.mono_left.camera_matrix:
            intr_k = [list(r) for r in bundle.mono_left.camera_matrix]

        cam_id = (
            (camera_id_override or "").strip()
            or (bundle.camera_id or "").strip()
            or self._resolve_camera_id(hand_eye_mode=bundle.hand_eye_mode)
        )
        # Never let a fixed global `eye_to_hand` bundle overwrite or zero out the authoritative
        # joint zero offsets already calibrated by a wrist `eye_in_hand` camera on the same arm!
        if bundle.hand_eye_mode == HandEyeMode.EYE_TO_HAND:
            eih_offsets = self._authoritative_eye_in_hand_zero_offsets(exclude_camera_id=cam_id)
            if eih_offsets is not None:
                logger.info(
                    "Preserving authoritative eye_in_hand joint_zero_offsets_rad %s while activating eye_to_hand '%s'",
                    [round(v, 5) for v in eih_offsets],
                    bundle.calibration_version,
                )
                joint_offsets = eih_offsets

        applied_offsets = self._robot.set_joint_zero_offsets(joint_offsets)
        if preserve_explicit_tcp:
            applied_tcp = self._robot.get_tcp_offset()
        elif bundle.tcp_offset_xyz_rpy and any(abs(v) > 1e-9 for v in bundle.tcp_offset_xyz_rpy):
            applied_tcp = self._robot.set_tcp_offset(bundle.tcp_offset_xyz_rpy)
        else:
            applied_tcp = self._robot.get_tcp_offset()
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
            set_as_primary=set_as_primary,
        )
        if set_as_primary:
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

    def status_summary(self, *, camera_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            active_bundles = dict(self._active_bundles)
            cur_sess = self._current_session
            capturing = self._capture_task is not None and not self._capture_task.done()
            selected_cid = self._resolve_camera_id(camera_id)
            if camera_id and camera_id.strip():
                self._selected_camera_id = selected_cid
            has_multi_cams = self._cameras is not None and len(self._cameras.list_camera_ids()) > 1
            if selected_cid in active_bundles:
                active = active_bundles[selected_cid]
            elif has_multi_cams:
                active = None
            else:
                active = self._active_bundle

        cam_cfg = self._camera.config
        stage_mode = cur_sess.camera_mode if cur_sess else cam_cfg.camera_mode
        factory_intr = self._get_live_factory_intrinsics(selected_cid)

        cameras_list: list[dict[str, Any]] = []
        if self._cameras is not None:
            for src in self._cameras.list_sources():
                cal = self._world.get_calibration(camera_id=src.camera_id, mount_mode=src.mount_mode)
                b = active_bundles.get(src.camera_id)
                cameras_list.append(
                    {
                        "camera_id": src.camera_id,
                        "label": src.descriptor.label,
                        "mount_mode": src.mount_mode,
                        "mount_role": src.descriptor.mount_role,
                        "modality": src.modality,
                        "driver": src.driver_name,
                        "has_depth": src.has_depth,
                        "online": src.is_online(),
                        "calibration_valid": bool(cal.valid and cal.hand_eye_mode in ("", src.mount_mode)),
                        "calibration_version": cal.version if cal.valid else "",
                        "calibration_source": cal.calibration_source if cal.valid else "",
                        "hand_eye_mode": cal.hand_eye_mode or src.mount_mode,
                        "has_charuco_bundle": bool(b and b.is_calibrated),
                    }
                )

        return {
            "is_calibrated": bool(active and active.is_calibrated),
            "selected_camera_id": selected_cid,
            "cameras": cameras_list,
            "active_bundles_by_camera": {
                cid: b.model_dump() for cid, b in active_bundles.items()
            },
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
                    "camera_id": s.camera_id,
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
            cam_tag = (session.camera_id or "camera").strip()
            ver = f"calib-{cam_tag}-{time.strftime('%Y%m%d-%H%M%S')}-{session.session_id[-4:]}"
            session.bundle = CalibrationBundle(
                calibration_version=ver,
                session_id=session.session_id,
                camera_id=cam_tag,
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
        target_camera_id = self._resolve_camera_id(req.camera_id, hand_eye_mode=req.hand_eye_mode)
        with self._lock:
            self._selected_camera_id = target_camera_id
        self._camera.set_hand_eye_mode(req.hand_eye_mode)

        mode_cn = "单目" if cam_cfg.camera_mode == CameraMode.MONOCULAR else "双目"
        session = CalibrationSession(
            name=req.session_name or f"自动采集 ({target_camera_id} · {mode_cn} · {req.num_samples}张 · {req.hand_eye_mode.value})",
            camera_id=target_camera_id,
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

    async def eye_to_hand_board_action(
        self,
        *,
        action: str,
        camera_id: str | None = None,
        board_orientation: EyeToHandBoardOrientation = EyeToHandBoardOrientation.FACE_LEFT,
        board_center_x_m: float = 0.34,
        board_center_y_m: float = 0.0,
        speed_scale: float = 0.35,
        confirm_holding_board: bool = False,
    ) -> dict[str, Any]:
        """Guided Eye-to-Hand physical ChArUco board workflow (all arm & gripper motions strictly guarded).

        Steps:
          1. `prepare_load`: Move to safe `home` load pose and open gripper (`0.88`).
          2. `clamp_board`: Close gripper (`0.0`) with default safe torque (`max_torque_nm=None`),
             then pause so the operator verifies no slip and steps clear before any wrist rotation.
          3. `preview_face_up`: Rotate wrist (`roll = +90° / -90° / 0°`) at overhead center preview pose
             and run 1 live ChArUco detection check on the target global camera.
          4. `release_board`: Requires `confirm_holding_board=True`; returns to `home` and opens gripper (`0.88`).
        """
        act = str(action or "").strip().lower()
        if act not in {"prepare_load", "clamp_board", "preview_face_up", "release_board"}:
            raise ValueError(
                f"不支持的眼在手外标定板操作 '{action}'，允许值: prepare_load / clamp_board / preview_face_up / release_board"
            )
        with self._lock:
            capturing = self._capture_task is not None and not self._capture_task.done()
        if capturing:
            raise RuntimeError("当前正在执行自动标定采集，请先中止或等待完成后再操作标定板。")
        if act == "release_board" and not confirm_holding_board:
            raise ValueError("松开夹爪前请先用手托稳标定板并确认已托稳（confirm_holding_board=true），防止标定板坠落损坏。")

        clamped_speed = max(0.15, min(0.6, float(speed_scale)))

        async def _guarded_home() -> None:
            cmd = MotionCommand(command_type=MotionCommandType.HOME, speed_scale=clamped_speed)
            verdict, res = await asyncio.to_thread(
                self._safety.execute_guarded_motion,
                cmd,
                lambda spd: self._robot.home(speed_scale=spd),
            )
            if not verdict.allowed:
                raise RuntimeError(f"安全门禁拒绝回装板位: {verdict.reason}")
            if res is None or not res.ok:
                raise RuntimeError(f"回到装板位失败: {res.message if res else 'unknown'}")
            settling = await asyncio.to_thread(self._safety.wait_until_settled, time.monotonic())
            if not settling.settled:
                raise RuntimeError(f"回位停稳确认失败: {settling.reason}")

        async def _guarded_gripper(open_ratio: float) -> None:
            cmd = MotionCommand(
                command_type=MotionCommandType.SET_GRIPPER,
                gripper_open_ratio=open_ratio,
                gripper_max_torque_nm=None,  # Default safe normal torque
                speed_scale=clamped_speed,
            )
            verdict, res = await asyncio.to_thread(
                self._safety.execute_guarded_motion,
                cmd,
                lambda _spd: self._robot.set_gripper(open_ratio, max_torque_nm=None),
            )
            if not verdict.allowed:
                raise RuntimeError(f"安全门禁拒绝夹爪动作: {verdict.reason}")
            if res is None or not res.ok:
                raise RuntimeError(f"夹爪控制失败: {res.message if res else 'unknown'}")
            settling = await asyncio.to_thread(self._safety.wait_until_settled, time.monotonic())
            if not settling.settled:
                raise RuntimeError(f"夹爪动作停稳确认失败: {settling.reason}")

        target_cam = self._resolve_camera_id(camera_id, hand_eye_mode=HandEyeMode.EYE_TO_HAND)

        if act == "prepare_load":
            await _guarded_home()
            await _guarded_gripper(0.88)
            grip = await asyncio.to_thread(self._robot.read_gripper_feedback)
            return {
                "ok": True,
                "action": act,
                "stage": "ready_to_insert",
                "camera_id": target_cam,
                "board_orientation": board_orientation.value,
                "gripper_open_ratio": round(float(grip.open_ratio), 3),
                "message": (
                    "机械臂已回到装板位并张开夹爪。请将硬质 ChArUco 标定板白边竖直放入两指之间"
                    "（图案朝机械臂左侧或右侧，避免夹住 ArUco 黑白图案），扶稳后点击「2. 夹紧标定板」。"
                ),
            }

        if act == "clamp_board":
            await _guarded_gripper(0.0)
            grip = await asyncio.to_thread(self._robot.read_gripper_feedback)
            return {
                "ok": True,
                "action": act,
                "stage": "clamped_let_go",
                "camera_id": target_cam,
                "board_orientation": board_orientation.value,
                "gripper_open_ratio": round(float(grip.open_ratio), 3),
                "gripper_torque_nm": grip.torque_nm,
                "gripper_max_torque_nm": grip.max_torque_nm,
                "is_holding_detected": bool(grip.is_holding_detected),
                "message": (
                    "夹爪已按默认安全力矩夹紧标定板！请轻拉确认标定板牢固不打滑后，【立即松手并撤离工作区】，"
                    "再点击「3. 已松手 · 转腕朝上预览」。"
                ),
            }

        if act == "preview_face_up":
            pose = build_eye_to_hand_preview_pose(
                self._config,
                board_orientation=board_orientation,
                board_center_x_m=board_center_x_m,
                board_center_y_m=board_center_y_m,
            )
            cmd = MotionCommand(
                command_type=MotionCommandType.MOVE_POSE,
                target_pose=pose,
                speed_scale=clamped_speed,
            )
            verdict, res = await asyncio.to_thread(
                self._safety.execute_guarded_motion,
                cmd,
                lambda spd, p=pose: self._robot.move_pose(
                    p, speed_scale=spd, require_orientation=True
                ),
            )
            if not verdict.allowed:
                raise RuntimeError(f"安全门禁拒绝转腕预览动作: {verdict.reason}")
            if res is None or not res.ok:
                raise RuntimeError(f"转腕朝上预览位姿失败: {res.message if res else 'unknown'}")
            settling = await asyncio.to_thread(self._safety.wait_until_settled, time.monotonic())
            if not settling.settled:
                raise RuntimeError(f"预览位停稳确认失败: {settling.reason}")

            await asyncio.sleep(0.15)
            cfg = self._camera.config
            left_img, _right_img, meta = await asyncio.to_thread(
                self._capture_frames_for_camera,
                target_cam,
                hand_eye_mode=HandEyeMode.EYE_TO_HAND,
            )
            det = await asyncio.to_thread(
                detect_charuco_board,
                left_img,
                squares_x=cfg.squares_x,
                squares_y=cfg.squares_y,
                square_size_m=cfg.square_size_m,
                marker_size_m=cfg.marker_size_m,
                aruco_dict=cfg.aruco_dict,
                min_corners=cfg.min_charuco_corners,
            )
            roll_deg = round(math.degrees(pose.roll), 1)
            if det.valid:
                msg = (
                    f"机械臂已转腕至上方预览位（roll={roll_deg:+.0f}°），全局相机「{target_cam}」成功检出 "
                    f"{det.corners_count} 个 ChArUco 角点（{det.markers_count} 个标记，OK），可直接开始自动多角度采集！"
                )
            else:
                msg = (
                    f"机械臂已转腕至上方预览位（roll={roll_deg:+.0f}°），当前仅检出 {det.corners_count} 个角点"
                    f"（{det.markers_count} 个标记）。若标定板背面朝上，请切换「图案朝左 / 朝右」后重新点击预览，"
                    "或微调采样中心 X/Y 与反光照明。"
                )
            return {
                "ok": True,
                "action": act,
                "stage": "preview_ready",
                "camera_id": target_cam,
                "board_orientation": board_orientation.value,
                "roll_deg": roll_deg,
                "preview_pose": pose.model_dump(),
                "detected_valid": bool(det.valid),
                "corners_count": int(det.corners_count),
                "markers_count": int(det.markers_count),
                "camera_live": bool(meta.get("live", False)),
                "message": msg,
            }

        # release_board (confirm_holding_board already verified True)
        await _guarded_home()
        await _guarded_gripper(0.88)
        grip = await asyncio.to_thread(self._robot.read_gripper_feedback)
        return {
            "ok": True,
            "action": act,
            "stage": "released",
            "camera_id": target_cam,
            "board_orientation": board_orientation.value,
            "gripper_open_ratio": round(float(grip.open_ratio), 3),
            "message": "机械臂已回到取板位并松开夹爪，请安全取下 ChArUco 标定板。",
        }

    async def _run_auto_capture(
        self, session: CalibrationSession, req: CalibrationCaptureRequest
    ) -> CalibrationSession:
        poses = generate_multi_angle_poses(
            self._config,
            num_samples=req.num_samples,
            hand_eye_mode=req.hand_eye_mode,
            board_center_x_m=req.board_center_x_m,
            board_center_y_m=req.board_center_y_m,
            board_orientation=req.board_orientation,
        )
        sdir = self._storage.session_dir(session.session_id)
        is_mono = session.camera_mode == CameraMode.MONOCULAR
        skipped_ik = 0
        require_ori = req.hand_eye_mode == HandEyeMode.EYE_TO_HAND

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
                        p,
                        speed_scale=spd,
                        cancel_event=self._capture_cancel_event,
                        require_orientation=require_ori,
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
            grip_note = (
                " 夹爪仍保持夹紧标定板未松开，请先用手托稳标定板，再点击「取出标定板」松爪。"
                if req.hand_eye_mode == HandEyeMode.EYE_TO_HAND
                else ""
            )
            if is_mono:
                valid_cnt = sum(1 for s in session.samples if s.left_corners_found)
                session.message = (
                    f"自动采集完成：共 {len(session.samples)} 帧，其中有效 ChArUco 帧 {valid_cnt} 帧。{skip_note}{grip_note}"
                )
            else:
                valid_cnt = sum(1 for s in session.samples if s.left_corners_found and s.right_corners_found)
                session.message = (
                    f"自动采集完成：共 {len(session.samples)} 组，其中双目 ChArUco 有效 {valid_cnt} 组。{skip_note}{grip_note}"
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
        camera_id: str | None = None,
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
        target_camera_id = self._resolve_camera_id(camera_id, hand_eye_mode=hand_eye_mode)
        with self._lock:
            self._selected_camera_id = target_camera_id
        self._camera.set_hand_eye_mode(hand_eye_mode)

        session: CalibrationSession | None = None
        if session_id:
            session = self.get_session(session_id)
        else:
            with self._lock:
                existing = self._current_session
            if (
                existing is not None
                and (not existing.camera_id or existing.camera_id == target_camera_id)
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
                name=f"手动采集 ({target_camera_id} · {mode_cn} · {hand_eye_mode.value})",
                camera_id=target_camera_id,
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
        left, right, _ = self._capture_frames_for_camera(
            session.camera_id or None, hand_eye_mode=session.hand_eye_mode
        )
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
        factory_intr_candidate = (
            self._get_live_factory_intrinsics(session.camera_id or None)
            if use_factory_intrinsics
            else None
        )
        if bundle.mono_left is None or (
            use_factory_intrinsics
            and (session.source_type in DEPTH_SOURCE_TYPES or factory_intr_candidate is not None)
            and bundle.mono_left.camera_role == "factory_rgbd"
        ):
            factory_intr = (
                factory_intr_candidate
                if (session.source_type in DEPTH_SOURCE_TYPES or factory_intr_candidate is not None)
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

        # When calibrating a global `eye_to_hand` camera on a robot that ALREADY has an active
        # `eye_in_hand` calibration with joint zero offsets, lock to those existing offsets so both
        # cameras solve into the exact same kinematic `base_link` frame instead of diverging!
        locked_eih_offsets: list[float] | None = None
        if session.hand_eye_mode == HandEyeMode.EYE_TO_HAND:
            locked_eih_offsets = self._authoritative_eye_in_hand_zero_offsets(
                exclude_camera_id=(session.camera_id or None)
            )
        eff_opt_zero = bool(optimize_joint_zero_offsets and locked_eih_offsets is None)
        fk_fn = self._robot.forward_kinematics if eff_opt_zero else None
        cand_indices = (
            self._robot.calibratable_zero_offset_joint_indices()
            if eff_opt_zero
            else None
        )
        he: HandEyeCalibrationResult = await asyncio.to_thread(
            solve_hand_eye_calibration,
            session,
            sdir,
            bundle.mono_left,
            method=method,
            fk_fn=fk_fn,
            optimize_joint_zero_offsets=eff_opt_zero,
            calibratable_joint_indices=cand_indices,
        )
        if locked_eih_offsets is not None:
            he.joint_zero_offsets_rad = list(locked_eih_offsets)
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

        # Capture a fresh live frame from the session's target camera for live 3D ChArUco check
        left_live, _, meta = await asyncio.to_thread(
            self._capture_frames_for_camera,
            session.camera_id or None,
            hand_eye_mode=session.hand_eye_mode,
        )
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
        camera_id: str | None = None,
        version_override: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Persist calibrated data per-camera to disk and activate it in WorldStateStore immediately."""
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

        target_cid = (
            (camera_id or "").strip()
            or (session.camera_id or "").strip()
            or (bundle.camera_id or "").strip()
            or self._resolve_camera_id(hand_eye_mode=bundle.hand_eye_mode)
        )
        bundle.camera_id = target_cid
        session.camera_id = target_cid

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
            self._active_bundles[target_cid] = bundle
            self._selected_camera_id = target_cid
        self._apply_bundle_to_world(bundle, camera_id_override=target_cid, set_as_primary=True)

        await self._event_bus.publish(
            "calibration.activated",
            {
                "camera_id": target_cid,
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
            "camera_id": target_cid,
            "saved_path": str(saved_path),
            "bundle": bundle.model_dump(),
        }

    async def clear_camera_calibration(self, camera_id: str) -> dict[str, Any]:
        """Remove active calibration for a single camera without disturbing other calibrated cameras."""
        cid = (camera_id or "").strip()
        if not cid:
            raise ValueError("camera_id is required.")
        removed = self._storage.delete_active_bundle(cid)
        with self._lock:
            self._active_bundles.pop(cid, None)
            if self._active_bundle is not None and (self._active_bundle.camera_id or "camera") == cid:
                remaining = sorted(self._active_bundles.values(), key=lambda b: b.updated_at)
                self._active_bundle = remaining[-1] if remaining else None
        self._world.clear_camera_calibration(cid)
        await self._event_bus.publish(
            "calibration.cleared",
            {"camera_id": cid},
            source="calibration_service",
            priority=75,
        )
        return {"ok": True, "camera_id": cid, "removed": removed}

    async def verify_cross_camera_consistency(
        self,
        camera_a_id: str,
        camera_b_id: str,
        *,
        max_translation_diff_mm: float = 8.0,
        max_rotation_diff_deg: float = 3.5,
    ) -> dict[str, Any]:
        """Verify two independently calibrated cameras agree on a shared ChArUco board in `base_link`."""
        cal_a = self._world.get_calibration(camera_id=camera_a_id)
        cal_b = self._world.get_calibration(camera_id=camera_b_id)
        if not cal_a.valid:
            raise ValueError(f"相机 '{camera_a_id}' 尚未完成有效标定。")
        if not cal_b.valid:
            raise ValueError(f"相机 '{camera_b_id}' 尚未完成有效标定。")

        arm = await asyncio.to_thread(self._robot.read_arm_state)
        cfg = self._camera.config
        board = create_charuco_board(
            cfg.squares_x, cfg.squares_y, cfg.square_size_m, cfg.marker_size_m, cfg.aruco_dict
        )
        detector = create_charuco_detector(board)

        def _estimate_board_in_base(cid: str, cal: Any) -> tuple[np.ndarray, int]:
            img, _, meta = self._capture_frames_for_camera(
                cid,
                hand_eye_mode=(
                    HandEyeMode(cal.hand_eye_mode)
                    if cal.hand_eye_mode in ("eye_in_hand", "eye_to_hand")
                    else None
                ),
            )
            if not meta.get("live"):
                raise RuntimeError(f"相机 '{cid}' 未获取到有效实时画面：{meta.get('error', '')}")
            det = detect_charuco_board(
                img,
                squares_x=cfg.squares_x,
                squares_y=cfg.squares_y,
                square_size_m=cfg.square_size_m,
                marker_size_m=cfg.marker_size_m,
                aruco_dict=cfg.aruco_dict,
                min_corners=cfg.min_charuco_corners,
                board=board,
                detector=detector,
            )
            if not det.valid or det.charuco_corners is None or det.charuco_ids is None:
                raise RuntimeError(f"相机 '{cid}' 当前画面未检出足够 ChArUco 角点（{det.corners_count}）。")
            k_mat: np.ndarray | None = None
            dist = np.zeros(5, dtype=np.float64)
            if cal.intrinsics_k is not None:
                k_mat = np.asarray(cal.intrinsics_k, dtype=np.float64).reshape(3, 3)
            elif self._cameras is not None and self._cameras.get(cid) is not None:
                intr = self._cameras.get(cid).get_intrinsics()
                if intr is not None:
                    k_mat = intr.to_matrix_3x3()
                    dist = np.asarray(intr.dist_coeffs or [0.0] * 5, dtype=np.float64)
            if k_mat is None:
                raise RuntimeError(f"相机 '{cid}' 缺少内参矩阵，无法估计标定板 3D 位姿。")
            obj_pts, img_pts = board.matchImagePoints(det.charuco_corners, det.charuco_ids)
            ok_pnp, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, k_mat, dist)
            if not ok_pnp:
                raise RuntimeError(f"相机 '{cid}' ChArUco PnP 位姿求解失败。")
            r_cb, _ = cv2.Rodrigues(rvec)
            t_cam_board = np.eye(4, dtype=np.float64)
            t_cam_board[:3, :3] = r_cb
            t_cam_board[:3, 3] = tvec.reshape(3)
            t_base_cam = cal.camera_to_base_matrix(ee_pose=arm.ee_pose)
            return t_base_cam @ t_cam_board, int(det.corners_count)

        t_a, corners_a = await asyncio.to_thread(_estimate_board_in_base, camera_a_id, cal_a)
        t_b, corners_b = await asyncio.to_thread(_estimate_board_in_base, camera_b_id, cal_b)

        diff_mm = float(np.linalg.norm(t_a[:3, 3] - t_b[:3, 3]) * 1000.0)
        r_rel = t_a[:3, :3].T @ t_b[:3, :3]
        cos_ang = max(-1.0, min(1.0, 0.5 * (float(np.trace(r_rel)) - 1.0)))
        rot_deg = float(math.degrees(math.acos(cos_ang)))
        passed = diff_mm <= max_translation_diff_mm and rot_deg <= max_rotation_diff_deg
        return {
            "ok": True,
            "passed": passed,
            "camera_a_id": camera_a_id,
            "camera_b_id": camera_b_id,
            "translation_diff_mm": round(diff_mm, 2),
            "rotation_diff_deg": round(rot_deg, 2),
            "thresholds": {
                "max_translation_diff_mm": max_translation_diff_mm,
                "max_rotation_diff_deg": max_rotation_diff_deg,
            },
            "board_pose_a_m": [round(float(v), 4) for v in t_a[:3, 3]],
            "board_pose_b_m": [round(float(v), 4) for v in t_b[:3, 3]],
            "corners_a": corners_a,
            "corners_b": corners_b,
            "summary": (
                f"双相机一致性校验{'通过' if passed else '未通过'}："
                f"平移偏差 {diff_mm:.2f} mm（阈值 {max_translation_diff_mm:.1f} mm），"
                f"姿态偏差 {rot_deg:.2f}°（阈值 {max_rotation_diff_deg:.1f}°）。"
            ),
        }

    async def activate_history_version(
        self, version: str, *, camera_id: str | None = None
    ) -> dict[str, Any]:
        bundle = self._storage.load_history_bundle(version)
        if bundle is None:
            raise KeyError(f"Calibration version '{version}' not found in history.")
        explicit_cid = (camera_id or "").strip()
        target_cid = ""
        if explicit_cid and self._cameras is not None:
            src = self._cameras.get(explicit_cid)
            if src is not None and src.mount_mode in ("", bundle.hand_eye_mode.value):
                target_cid = explicit_cid
        if not target_cid:
            target_cid = (bundle.camera_id or "").strip() or self._resolve_camera_id(
                hand_eye_mode=bundle.hand_eye_mode
            )
        bundle.camera_id = target_cid
        bundle.is_calibrated = True
        bundle.updated_at = time.time()
        self._storage.save_active_bundle(bundle)
        with self._lock:
            self._active_bundle = bundle
            self._active_bundles[target_cid] = bundle
            self._selected_camera_id = target_cid
        self._apply_bundle_to_world(bundle, camera_id_override=target_cid, set_as_primary=True)
        await self._event_bus.publish(
            "calibration.activated",
            {
                "camera_id": target_cid,
                "calibration_version": bundle.calibration_version,
                "camera_mode": bundle.camera_mode.value,
                "from_history": True,
            },
            source="calibration_service",
            priority=80,
        )
        return {"ok": True, "camera_id": target_cid, "bundle": bundle.model_dump()}

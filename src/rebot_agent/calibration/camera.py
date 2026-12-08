"""Stereo USB camera manager supporting:
- Side-by-side binocular USB cameras (`usb_sbs`, e.g. single /dev/videoX frame split L|R)
- Dual USB cameras (`usb_dual`, two separate /dev/videoX devices)
- High-fidelity 3D-projected synthetic stereo chessboard camera (`mock_stereo`) whose
  rendered stereo views accurately obey pinhole geometry, 60mm baseline, and the robot's
  actual 6-DOF end-effector pose so real OpenCV mono/stereo/hand-eye solvers converge cleanly!
"""

from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rebot_agent.calibration.models import CameraStreamConfig, HandEyeMode, StereoCameraSourceType
from rebot_agent.hardware.base import RobotAdapter

logger = logging.getLogger("rebot_agent.calibration.camera")


def euler_rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert ZYX Euler angles (roll, pitch, yaw in rad) to a 3x3 rotation matrix."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def matrix_to_euler_rpy(rot: np.ndarray) -> tuple[float, float, float]:
    """Extract (roll, pitch, yaw) in radians from a 3x3 rotation matrix (ZYX convention)."""
    sy = math.sqrt(float(rot[0, 0] ** 2 + rot[1, 0] ** 2))
    singular = sy < 1e-6
    if not singular:
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        pitch = math.atan2(float(-rot[2, 0]), sy)
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        roll = math.atan2(float(-rot[1, 2]), float(rot[1, 1]))
        pitch = math.atan2(float(-rot[2, 0]), sy)
        yaw = 0.0
    return roll, pitch, yaw


def make_transform_4x4(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans.reshape(3)
    return mat


def invert_transform_4x4(mat: np.ndarray) -> np.ndarray:
    rot = mat[:3, :3]
    trans = mat[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot.T
    inv[:3, 3] = -(rot.T @ trans)
    return inv


def list_usb_video_devices() -> list[dict[str, Any]]:
    """Enumerate available Linux /dev/video* devices without grabbing active streams."""
    devices: list[dict[str, Any]] = []
    dev_root = Path("/dev")
    if dev_root.exists():
        for p in sorted(dev_root.glob("video*")):
            suffix = p.name.removeprefix("video")
            if not suffix.isdigit():
                continue
            idx = int(suffix)
            sys_name_file = Path(f"/sys/class/video4linux/{p.name}/name")
            label = sys_name_file.read_text(encoding="utf-8").strip() if sys_name_file.exists() else p.name
            devices.append({"index": idx, "path": str(p), "label": f"{p} ({label})"})
    return devices


class StereoCameraManager:
    """Thread-safe stereo USB & synthetic chessboard camera provider."""

    # Ground-truth synthetic stereo camera rig parameters (used ONLY in mock_stereo mode)
    # Realistic ~72 deg HFOV desktop USB binocular camera at 640x480
    MOCK_K_LEFT = np.array(
        [[440.0, 0.0, 320.0], [0.0, 440.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    MOCK_K_RIGHT = np.array(
        [[441.5, 0.0, 318.5], [0.0, 441.5, 241.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    MOCK_DIST_LEFT = np.array([-0.04, 0.015, 0.0, 0.0, 0.0], dtype=np.float64)
    MOCK_DIST_RIGHT = np.array([-0.038, 0.012, 0.0, 0.0, 0.0], dtype=np.float64)
    MOCK_BASELINE_M = 0.060  # 60mm stereo baseline
    # Stereo right camera relative to left camera: X_right = R * X_left + T (T_x = -baseline)
    MOCK_R_LR = euler_rpy_to_matrix(0.002, -0.003, 0.001)
    MOCK_T_LR = np.array([-MOCK_BASELINE_M, 0.0005, -0.0004], dtype=np.float64)

    # Ground-truth synthetic hand-eye transforms
    # Eye-in-hand: camera mounted on wrist looking downward (+Z_cam along -Z_ee)
    MOCK_T_EE_CAM = make_transform_4x4(
        euler_rpy_to_matrix(math.pi, 0.0, 0.0),
        np.array([0.045, -0.015, 0.030], dtype=np.float64),
    )
    # Fixed board on desk for eye-in-hand
    MOCK_T_BASE_BOARD = make_transform_4x4(
        euler_rpy_to_matrix(0.0, 0.0, 0.0),
        np.array([0.33, 0.0, 0.02], dtype=np.float64),
    )
    # Eye-to-hand: fixed overhead camera watching desk workspace
    MOCK_T_BASE_CAM = make_transform_4x4(
        euler_rpy_to_matrix(math.pi, 0.08, 0.0),
        np.array([0.36, 0.0, 0.68], dtype=np.float64),
    )
    # Board attached to end-effector for eye-to-hand
    MOCK_T_EE_BOARD = make_transform_4x4(
        euler_rpy_to_matrix(0.0, 0.0, 0.0),
        np.array([0.0, 0.0, 0.03], dtype=np.float64),
    )

    def __init__(self, robot: RobotAdapter, config: CameraStreamConfig | None = None) -> None:
        self._robot = robot
        self._config = config or CameraStreamConfig()
        self._hand_eye_mode: HandEyeMode = HandEyeMode.EYE_IN_HAND
        self._lock = threading.RLock()
        self._cap_left: cv2.VideoCapture | None = None
        self._cap_right: cv2.VideoCapture | None = None
        self._override_ee_pose: tuple[float, float, float, float, float, float] | None = None

    @property
    def config(self) -> CameraStreamConfig:
        with self._lock:
            return self._config.model_copy(deep=True)

    def set_hand_eye_mode(self, mode: HandEyeMode) -> None:
        with self._lock:
            self._hand_eye_mode = mode

    def set_mock_ee_pose_override(
        self, pose_6d: tuple[float, float, float, float, float, float] | None
    ) -> None:
        """Allow automated calibration capture in simulation to drive full 6-DOF roll/pitch/yaw."""
        with self._lock:
            self._override_ee_pose = pose_6d

    def update_config(self, updates: dict[str, Any]) -> CameraStreamConfig:
        with self._lock:
            merged = {**self._config.model_dump(), **updates}
            new_cfg = CameraStreamConfig.model_validate(merged)
            need_reopen = (
                new_cfg.source_type != self._config.source_type
                or new_cfg.left_device != self._config.left_device
                or new_cfg.right_device != self._config.right_device
                or new_cfg.width != self._config.width
                or new_cfg.height != self._config.height
            )
            self._config = new_cfg
            if need_reopen:
                self._release_captures_locked()
            return self._config.model_copy(deep=True)

    def close(self) -> None:
        with self._lock:
            self._release_captures_locked()

    def _release_captures_locked(self) -> None:
        if self._cap_left is not None:
            self._cap_left.release()
            self._cap_left = None
        if self._cap_right is not None:
            self._cap_right.release()
            self._cap_right = None

    def _ensure_usb_open_locked(self) -> bool:
        cfg = self._config
        if cfg.source_type == StereoCameraSourceType.USB_SBS:
            if self._cap_left is None or not self._cap_left.isOpened():
                cap = cv2.VideoCapture(cfg.left_device)
                if not cap.isOpened():
                    return False
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width * 2)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
                cap.set(cv2.CAP_PROP_FPS, cfg.fps)
                self._cap_left = cap
            return True

        if cfg.source_type == StereoCameraSourceType.USB_DUAL:
            if self._cap_left is None or not self._cap_left.isOpened():
                cap_l = cv2.VideoCapture(cfg.left_device)
                if not cap_l.isOpened():
                    return False
                cap_l.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
                cap_l.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
                self._cap_left = cap_l
            if self._cap_right is None or not self._cap_right.isOpened():
                cap_r = cv2.VideoCapture(cfg.right_device)
                if not cap_r.isOpened():
                    return False
                cap_r.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
                cap_r.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
                self._cap_right = cap_r
            return True
        return False

    def capture_stereo_frames(self) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Capture synchronized (left_bgr, right_bgr, metadata) stereo pair."""
        with self._lock:
            cfg = self._config
            mode = self._hand_eye_mode
            if cfg.source_type == StereoCameraSourceType.USB_SBS:
                if self._ensure_usb_open_locked() and self._cap_left is not None:
                    ok, frame = self._cap_left.read()
                    if ok and frame is not None and frame.shape[1] >= 4:
                        mid = frame.shape[1] // 2
                        left = frame[:, :mid].copy()
                        right = frame[:, mid : mid * 2].copy()
                        return left, right, {"source": "usb_sbs", "live": True, "device": cfg.left_device}
                return self._error_frame_pair("USB 双目设备打开/读取失败", cfg)

            if cfg.source_type == StereoCameraSourceType.USB_DUAL:
                if (
                    self._ensure_usb_open_locked()
                    and self._cap_left is not None
                    and self._cap_right is not None
                ):
                    ok_l, left = self._cap_left.read()
                    ok_r, right = self._cap_right.read()
                    if ok_l and ok_r and left is not None and right is not None:
                        return left, right, {
                            "source": "usb_dual",
                            "live": True,
                            "devices": [cfg.left_device, cfg.right_device],
                        }
                return self._error_frame_pair("双 USB 摄像头读取失败", cfg)

            # High-fidelity synthetic 3D-projected stereo chessboard camera
            ee_6d = self._current_ee_pose_6d_locked()
            left, right = self._render_synthetic_stereo_chessboard(cfg, ee_6d, mode)
            return left, right, {
                "source": "mock_stereo",
                "live": True,
                "hand_eye_mode": mode.value,
                "ee_pose": ee_6d,
            }

    def _current_ee_pose_6d_locked(self) -> tuple[float, float, float, float, float, float]:
        if self._override_ee_pose is not None:
            return self._override_ee_pose
        arm = self._robot.read_arm_state()
        p = arm.ee_pose
        return (p.x, p.y, p.z, p.roll, p.pitch, p.yaw)

    def _error_frame_pair(self, msg: str, cfg: CameraStreamConfig) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        w, h = cfg.width, cfg.height
        left = np.full((h, w, 3), 24, dtype=np.uint8)
        right = np.full((h, w, 3), 24, dtype=np.uint8)
        cv2.putText(left, "USB LEFT OFFLINE", (40, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 90, 240), 2)
        cv2.putText(right, "USB RIGHT OFFLINE", (40, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 90, 240), 2)
        return left, right, {"source": cfg.source_type.value, "live": False, "error": msg}

    def _render_synthetic_stereo_chessboard(
        self,
        cfg: CameraStreamConfig,
        ee_6d: tuple[float, float, float, float, float, float],
        mode: HandEyeMode,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project a realistic 3D chessboard into Left & Right cameras using exact pinhole geometry."""
        w, h = cfg.width, cfg.height
        cols, rows, sq = cfg.board_cols, cfg.board_rows, cfg.square_size_m

        x, y, z, roll, pitch, yaw = ee_6d
        t_base_ee = make_transform_4x4(
            euler_rpy_to_matrix(roll, pitch, yaw), np.array([x, y, z], dtype=np.float64)
        )

        if mode == HandEyeMode.EYE_IN_HAND:
            # T_cam_board = inv(T_base_ee @ T_ee_cam) @ T_base_board
            t_base_cam_left = t_base_ee @ self.MOCK_T_EE_CAM
            t_cam_left_board = invert_transform_4x4(t_base_cam_left) @ self.MOCK_T_BASE_BOARD
        else:
            # Eye-to-hand: T_cam_board = inv(T_base_cam) @ (T_base_ee @ T_ee_board)
            t_base_board = t_base_ee @ self.MOCK_T_EE_BOARD
            t_cam_left_board = invert_transform_4x4(self.MOCK_T_BASE_CAM) @ t_base_board

        # Right camera pose of board: T_cam_right_board = T_right_left @ T_cam_left_board
        t_right_left = make_transform_4x4(self.MOCK_R_LR, self.MOCK_T_LR)
        t_cam_right_board = t_right_left @ t_cam_left_board

        # Scale intrinsics if resolution differs from 640x480
        sx, sy = w / 640.0, h / 480.0
        k_l = self.MOCK_K_LEFT.copy()
        k_l[0, :] *= sx
        k_l[1, :] *= sy
        k_r = self.MOCK_K_RIGHT.copy()
        k_r[0, :] *= sx
        k_r[1, :] *= sy

        left = self._render_single_chessboard_view(
            w, h, cols, rows, sq, t_cam_left_board, k_l, self.MOCK_DIST_LEFT, "SIM LEFT (60mm)"
        )
        right = self._render_single_chessboard_view(
            w, h, cols, rows, sq, t_cam_right_board, k_r, self.MOCK_DIST_RIGHT, "SIM RIGHT (60mm)"
        )
        return left, right

    def _render_single_chessboard_view(
        self,
        w: int,
        h: int,
        cols: int,
        rows: int,
        sq: float,
        t_cam_board: np.ndarray,
        k_mat: np.ndarray,
        dist: np.ndarray,
        tag: str,
    ) -> np.ndarray:
        # Render chessboard in board plane then warp via exact homography (distorted by cv2.projectPoints grid)
        img = np.full((h, w, 3), (38, 44, 54), dtype=np.uint8)
        rvec, _ = cv2.Rodrigues(t_cam_board[:3, :3])
        tvec = t_cam_board[:3, 3].reshape(3, 1)

        # Board spans squares i in [-1 .. cols], j in [-1 .. rows] centered around inner corner grid
        # Inner corners are at (c * sq, r * sq, 0) for c in [0..cols-1], r in [0..rows-1]
        # Shift center so inner corners are centered around board origin (0, 0, 0)
        cx_off = (cols - 1) * sq / 2.0
        cy_off = (rows - 1) * sq / 2.0

        # White paper backing margin
        margin = 1.6 * sq
        paper_3d = np.array(
            [
                [-cx_off - margin, -cy_off - margin, 0.0],
                [cx_off + margin, -cy_off - margin, 0.0],
                [cx_off + margin, cy_off + margin, 0.0],
                [-cx_off - margin, cy_off + margin, 0.0],
            ],
            dtype=np.float64,
        )
        paper_2d, _ = cv2.projectPoints(paper_3d, rvec, tvec, k_mat, dist)
        cv2.fillConvexPoly(
            img,
            np.int32(np.round(paper_2d.reshape(-1, 2) * 16)),
            (235, 238, 242),
            lineType=cv2.LINE_AA,
            shift=4,
        )

        # Draw each square using sub-pixel (1/16 px, shift=4) exact projected vertices (includes lens distortion!)
        # Squares span c_sq in [-1 .. cols-1], r_sq in [-1 .. rows-1] -> (cols+1) x (rows+1) squares
        for r_sq in range(-1, rows):
            for c_sq in range(-1, cols):
                if (r_sq + c_sq) % 2 != 0:
                    continue
                x0 = c_sq * sq - cx_off
                y0 = r_sq * sq - cy_off
                quad_3d = np.array(
                    [
                        [x0, y0, 0.0],
                        [x0 + sq, y0, 0.0],
                        [x0 + sq, y0 + sq, 0.0],
                        [x0, y0 + sq, 0.0],
                    ],
                    dtype=np.float64,
                )
                quad_2d, _ = cv2.projectPoints(quad_3d, rvec, tvec, k_mat, dist)
                pts = np.int32(np.round(quad_2d.reshape(-1, 2) * 16))
                cv2.fillConvexPoly(img, pts, (18, 20, 24), lineType=cv2.LINE_AA, shift=4)

        # Slight optical blur to mimic real sensor anti-aliasing for subpixel corner accuracy
        img = cv2.GaussianBlur(img, (3, 3), 0.5)
        cv2.putText(img, tag, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (56, 189, 248), 1, cv2.LINE_AA)
        return img

    def capture_single_frame_jpeg(
        self, *, max_width: int = 640, jpeg_quality: int = 80
    ) -> tuple[bytes, dict[str, Any]]:
        """Capture a single live RGB JPEG frame from the active USB camera (empty in mock_stereo)."""
        left, _, meta = self.capture_stereo_frames()
        if not meta.get("live") or meta.get("source") == "mock_stereo":
            return b"", meta
        frame = left
        if max_width > 0 and frame.shape[1] > max_width:
            scale = max_width / float(frame.shape[1])
            frame = cv2.resize(
                frame,
                (max_width, max(1, int(round(frame.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        return (encoded.tobytes() if ok else b""), meta

    def render_preview_jpeg(self, *, draw_corners: bool | None = None) -> tuple[bytes, dict[str, Any]]:
        """Capture side-by-side stereo preview frame with optional chessboard corner overlay."""
        cfg = self.config
        left, right, meta = self.capture_stereo_frames()
        use_overlay = cfg.draw_corners_overlay if draw_corners is None else draw_corners
        board_size = (cfg.board_cols, cfg.board_rows)
        l_found = False
        r_found = False

        if use_overlay and meta.get("live", False):
            gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
            flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
            l_found, corners_l = cv2.findChessboardCorners(gray_l, board_size, flags)
            r_found, corners_r = cv2.findChessboardCorners(gray_r, board_size, flags)
            if l_found and corners_l is not None:
                cv2.drawChessboardCorners(left, board_size, corners_l, l_found)
            if r_found and corners_r is not None:
                cv2.drawChessboardCorners(right, board_size, corners_r, r_found)

        # Resize to uniform preview height and stack side-by-side
        if left.shape != right.shape:
            right = cv2.resize(right, (left.shape[1], left.shape[0]))

        # Status badge on preview
        l_color = (80, 220, 120) if l_found else (160, 170, 190)
        r_color = (80, 220, 120) if r_found else (160, 170, 190)
        cv2.putText(
            left,
            f"L Corners: {'OK' if l_found else '--'}",
            (12, left.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            l_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            right,
            f"R Corners: {'OK' if r_found else '--'}",
            (12, right.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            r_color,
            2,
            cv2.LINE_AA,
        )

        combined = np.hstack([left, right])
        ok, encoded = cv2.imencode(".jpg", combined, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        jpeg_bytes = encoded.tobytes() if ok else b""
        return jpeg_bytes, {
            **meta,
            "left_corners_found": l_found,
            "right_corners_found": r_found,
            "timestamp": time.time(),
        }

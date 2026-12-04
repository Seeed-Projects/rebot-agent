"""Data models for stereo camera config, captured samples, calibration parameters, and verification."""

from __future__ import annotations

import time
import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class StereoCameraSourceType(StrEnum):
    MOCK_STEREO = "mock_stereo"  # 3D-projected synthetic stereo chessboard camera for simulation/testing
    USB_SBS = "usb_sbs"          # Single USB stereo camera outputting side-by-side (L|R) frames
    USB_DUAL = "usb_dual"        # Two separate USB camera indices (/dev/videoX + /dev/videoY)


class HandEyeMode(StrEnum):
    EYE_IN_HAND = "eye_in_hand"  # Camera mounted on arm end-effector, chessboard fixed on desk
    EYE_TO_HAND = "eye_to_hand"  # Camera fixed on stand/desk, chessboard held by arm end-effector


class CameraStreamConfig(BaseModel):
    source_type: StereoCameraSourceType = StereoCameraSourceType.MOCK_STEREO
    left_device: int = 0
    right_device: int = 1
    width: int = 640             # Per-eye width (USB_SBS captures 2*width or splits frame in half)
    height: int = 480
    fps: int = 15
    draw_corners_overlay: bool = True
    board_cols: int = 9          # Inner chessboard corners along width
    board_rows: int = 6          # Inner chessboard corners along height
    square_size_m: float = 0.025 # 25mm chessboard square


class CalibrationCaptureRequest(BaseModel):
    num_samples: int = Field(default=12, ge=4, le=50, description="自动采集拍摄张数")
    board_cols: int = Field(default=9, ge=3, le=20)
    board_rows: int = Field(default=6, ge=3, le=20)
    square_size_m: float = Field(default=0.025, gt=0.002, le=0.2)
    hand_eye_mode: HandEyeMode = HandEyeMode.EYE_IN_HAND
    settle_wait_sec: float = Field(default=0.25, ge=0.0, le=5.0, description="机械臂到位停稳后的额外防抖等待秒数")
    speed_scale: float = Field(default=0.45, ge=0.1, le=0.8)
    require_both_corners: bool = True
    session_name: str = ""


class CapturedSampleRecord(BaseModel):
    sample_id: str = Field(default_factory=lambda: f"smp_{uuid.uuid4().hex[:8]}")
    index: int
    captured_at: float = Field(default_factory=time.time)
    left_image_file: str
    right_image_file: str
    left_corners_found: bool
    right_corners_found: bool
    left_corners_count: int = 0
    right_corners_count: int = 0
    arm_ee_pose: dict[str, float] = Field(default_factory=dict)  # x, y, z, roll, pitch, yaw (base_link, m, rad)
    arm_joints_rad: list[float] = Field(default_factory=list)
    settled_elapsed_ms: float = 0.0
    notes: str = ""


class MonoIntrinsicsResult(BaseModel):
    camera_role: str  # left | right
    image_width: int
    image_height: int
    camera_matrix: list[list[float]]  # 3x3
    dist_coeffs: list[float]
    fx: float
    fy: float
    cx: float
    cy: float
    reprojection_error_px: float
    per_view_errors_px: list[float] = Field(default_factory=list)
    used_samples: int
    passed: bool
    calibrated_at: float = Field(default_factory=time.time)


class StereoCalibrationResult(BaseModel):
    rotation_matrix: list[list[float]]  # 3x3 R (left -> right)
    translation_m: list[float]          # 3x1 T in meters
    baseline_mm: float
    essential_matrix: list[list[float]] = Field(default_factory=list)
    fundamental_matrix: list[list[float]] = Field(default_factory=list)
    rectification_r1: list[list[float]] = Field(default_factory=list)
    rectification_r2: list[list[float]] = Field(default_factory=list)
    projection_p1: list[list[float]] = Field(default_factory=list)
    projection_p2: list[list[float]] = Field(default_factory=list)
    disparity_to_depth_q: list[list[float]] = Field(default_factory=list)
    reprojection_error_px: float
    used_samples: int
    passed: bool
    calibrated_at: float = Field(default_factory=time.time)


class HandEyeCalibrationResult(BaseModel):
    mode: HandEyeMode
    method: str = "PARK"  # TSAI | PARK | HORAUD | DANIILIDIS
    parent_frame: str     # base_link (eye_to_hand) or ee_link (eye_in_hand)
    child_frame: str = "camera_left_optical_frame"
    rotation_matrix: list[list[float]]  # 3x3
    translation_m: list[float]          # [x, y, z] in meters
    rotation_rpy_rad: list[float]       # [roll, pitch, yaw] in radians
    transform_4x4: list[list[float]]
    translation_consistency_mm: float
    rotation_consistency_deg: float
    used_samples: int
    passed: bool
    calibrated_at: float = Field(default_factory=time.time)


class CalibrationVerificationReport(BaseModel):
    verified_at: float = Field(default_factory=time.time)
    passed: bool
    checks: list[dict[str, Any]] = Field(default_factory=list)
    mono_left_error_px: float | None = None
    mono_right_error_px: float | None = None
    stereo_epipolar_error_px: float | None = None
    stereo_baseline_mm: float | None = None
    hand_eye_position_std_mm: float | None = None
    hand_eye_rotation_std_deg: float | None = None
    live_board_detected: bool = False
    live_board_pose_base_m: list[float] | None = None
    summary: str = ""


class CalibrationBundle(BaseModel):
    """Complete persisted calibration dataset for a stereo camera + robotic arm."""

    calibration_version: str
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    session_id: str = ""
    source_type: StereoCameraSourceType = StereoCameraSourceType.MOCK_STEREO
    is_simulation: bool = True
    board_cols: int = 9
    board_rows: int = 6
    square_size_m: float = 0.025
    hand_eye_mode: HandEyeMode = HandEyeMode.EYE_IN_HAND
    mono_left: MonoIntrinsicsResult | None = None
    mono_right: MonoIntrinsicsResult | None = None
    stereo: StereoCalibrationResult | None = None
    hand_eye: HandEyeCalibrationResult | None = None
    verification: CalibrationVerificationReport | None = None
    is_calibrated: bool = False
    notes: str = ""


class CalibrationSession(BaseModel):
    session_id: str = Field(default_factory=lambda: f"cal_{uuid.uuid4().hex[:10]}")
    name: str = ""
    created_at: float = Field(default_factory=time.time)
    board_cols: int = 9
    board_rows: int = 6
    square_size_m: float = 0.025
    hand_eye_mode: HandEyeMode = HandEyeMode.EYE_IN_HAND
    source_type: StereoCameraSourceType = StereoCameraSourceType.MOCK_STEREO
    target_samples: int = 12
    status: str = "idle"  # idle | capturing | ready | calibrated | failed | cancelled
    progress: float = 0.0
    message: str = ""
    samples: list[CapturedSampleRecord] = Field(default_factory=list)
    bundle: CalibrationBundle | None = None

"""Data models for monocular/stereo camera config, ChArUco targets, captured samples,
calibration parameters, and quantitative verification.
"""

from __future__ import annotations

import time
import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class CameraMode(StrEnum):
    MONOCULAR = "monocular"  # Single camera (intrinsics + hand-eye)
    STEREO = "stereo"        # Binocular stereo camera (L/R intrinsics + stereo extrinsics + hand-eye)


class StereoCameraSourceType(StrEnum):
    MOCK_STEREO = "mock_stereo"                  # 3D-projected synthetic stereo ChArUco camera for simulation/testing
    USB_SBS = "usb_sbs"                          # Single USB stereo camera outputting side-by-side (L|R) frames
    USB_DUAL = "usb_dual"                        # Two separate USB camera indices (/dev/videoX + /dev/videoY)
    MOCK_MONO = "mock_mono"                      # 3D-projected synthetic monocular ChArUco camera for simulation/testing
    USB_MONO = "usb_mono"                        # Single USB monocular camera (/dev/videoX)
    MUJOCO_WRIST = "mujoco_wrist"                # MuJoCo rendered wrist camera (eye_in_hand)
    MUJOCO_OVERHEAD = "mujoco_overhead"          # MuJoCo rendered overhead desk camera (eye_to_hand)
    MUJOCO_SIDE = "mujoco_side"                  # MuJoCo rendered third-person observer camera
    REALSENSE_RGBD = "realsense_rgbd"            # Intel RealSense depth camera (D405 / D415 / D435 / D455)
    DEPTH_CAMERA = "depth_camera"                # Generic registered depth camera driver (Orbbec / ROS 2 / custom)
    MUJOCO_WRIST_RGBD = "mujoco_wrist_rgbd"      # MuJoCo wrist RGB-D depth camera (eye_in_hand)
    MUJOCO_OVERHEAD_RGBD = "mujoco_overhead_rgbd"  # MuJoCo overhead RGB-D depth camera (eye_to_hand)
    MOCK_RGBD = "mock_rgbd"                      # Synthetic pinhole RGB-D camera for unit/integration testing


# Alias for clearer cross-mode usage while keeping StereoCameraSourceType backward-compatible
CameraSourceType = StereoCameraSourceType

MUJOCO_CAMERA_NAME_MAP: dict[StereoCameraSourceType, str] = {
    StereoCameraSourceType.MUJOCO_WRIST: "wrist_rgb",
    StereoCameraSourceType.MUJOCO_OVERHEAD: "overhead_rgb",
    StereoCameraSourceType.MUJOCO_SIDE: "third_person",
}
MUJOCO_SOURCE_TYPES: frozenset[StereoCameraSourceType] = frozenset(MUJOCO_CAMERA_NAME_MAP.keys())
DEPTH_SOURCE_TYPES: frozenset[StereoCameraSourceType] = frozenset(
    {
        StereoCameraSourceType.REALSENSE_RGBD,
        StereoCameraSourceType.DEPTH_CAMERA,
        StereoCameraSourceType.MUJOCO_WRIST_RGBD,
        StereoCameraSourceType.MUJOCO_OVERHEAD_RGBD,
        StereoCameraSourceType.MOCK_RGBD,
    }
)

MONO_SOURCE_TYPES: frozenset[StereoCameraSourceType] = frozenset(
    {
        StereoCameraSourceType.MOCK_MONO,
        StereoCameraSourceType.USB_MONO,
        *MUJOCO_SOURCE_TYPES,
        *DEPTH_SOURCE_TYPES,
    }
)
STEREO_SOURCE_TYPES: frozenset[StereoCameraSourceType] = frozenset(
    {
        StereoCameraSourceType.MOCK_STEREO,
        StereoCameraSourceType.USB_SBS,
        StereoCameraSourceType.USB_DUAL,
    }
)
SIMULATION_SOURCE_TYPES: frozenset[StereoCameraSourceType] = frozenset(
    {
        StereoCameraSourceType.MOCK_MONO,
        StereoCameraSourceType.MOCK_STEREO,
        *MUJOCO_SOURCE_TYPES,
        StereoCameraSourceType.MUJOCO_WRIST_RGBD,
        StereoCameraSourceType.MUJOCO_OVERHEAD_RGBD,
        StereoCameraSourceType.MOCK_RGBD,
    }
)


def source_type_to_camera_mode(source_type: StereoCameraSourceType) -> CameraMode:
    if source_type in MONO_SOURCE_TYPES:
        return CameraMode.MONOCULAR
    return CameraMode.STEREO


class ArucoDictionaryName(StrEnum):
    DICT_4X4_50 = "DICT_4X4_50"
    DICT_4X4_100 = "DICT_4X4_100"
    DICT_4X4_250 = "DICT_4X4_250"
    DICT_4X4_1000 = "DICT_4X4_1000"
    DICT_5X5_50 = "DICT_5X5_50"
    DICT_5X5_100 = "DICT_5X5_100"
    DICT_5X5_250 = "DICT_5X5_250"
    DICT_5X5_1000 = "DICT_5X5_1000"
    DICT_6X6_50 = "DICT_6X6_50"
    DICT_6X6_100 = "DICT_6X6_100"
    DICT_6X6_250 = "DICT_6X6_250"
    DICT_6X6_1000 = "DICT_6X6_1000"
    DICT_7X7_50 = "DICT_7X7_50"
    DICT_7X7_100 = "DICT_7X7_100"
    DICT_7X7_250 = "DICT_7X7_250"
    DICT_7X7_1000 = "DICT_7X7_1000"
    DICT_ARUCO_ORIGINAL = "DICT_ARUCO_ORIGINAL"


ARUCO_DICT_CAPACITY: dict[ArucoDictionaryName, int] = {
    ArucoDictionaryName.DICT_4X4_50: 50,
    ArucoDictionaryName.DICT_4X4_100: 100,
    ArucoDictionaryName.DICT_4X4_250: 250,
    ArucoDictionaryName.DICT_4X4_1000: 1000,
    ArucoDictionaryName.DICT_5X5_50: 50,
    ArucoDictionaryName.DICT_5X5_100: 100,
    ArucoDictionaryName.DICT_5X5_250: 250,
    ArucoDictionaryName.DICT_5X5_1000: 1000,
    ArucoDictionaryName.DICT_6X6_50: 50,
    ArucoDictionaryName.DICT_6X6_100: 100,
    ArucoDictionaryName.DICT_6X6_250: 250,
    ArucoDictionaryName.DICT_6X6_1000: 1000,
    ArucoDictionaryName.DICT_7X7_50: 50,
    ArucoDictionaryName.DICT_7X7_100: 100,
    ArucoDictionaryName.DICT_7X7_250: 250,
    ArucoDictionaryName.DICT_7X7_1000: 1000,
    ArucoDictionaryName.DICT_ARUCO_ORIGINAL: 1024,
}


def validate_charuco_spec(
    squares_x: int,
    squares_y: int,
    square_size_m: float,
    marker_size_m: float,
    aruco_dict: ArucoDictionaryName,
) -> None:
    """Validate physical and dictionary constraints for a ChArUco calibration board."""
    if marker_size_m >= square_size_m * 0.96:
        raise ValueError(
            f"ChArUco 标记边长 marker_size_m ({marker_size_m * 1000:.1f}mm) 必须小于方格边长 "
            f"square_size_m ({square_size_m * 1000:.1f}mm) 的 96%。"
        )
    if marker_size_m < square_size_m * 0.15:
        raise ValueError(
            f"ChArUco 标记边长 marker_size_m ({marker_size_m * 1000:.1f}mm) 过小，"
            f"需至少为方格边长 ({square_size_m * 1000:.1f}mm) 的 15%。"
        )
    needed_markers = (squares_x * squares_y) // 2
    capacity = ARUCO_DICT_CAPACITY[aruco_dict]
    if needed_markers > capacity:
        raise ValueError(
            f"当前 {squares_x}×{squares_y} ChArUco 板需要 {needed_markers} 个 ArUco 标记，"
            f"超出所选字典 {aruco_dict.value} 的最大容量 ({capacity})，请更换更大容量的字典。"
        )


class HandEyeMode(StrEnum):
    EYE_IN_HAND = "eye_in_hand"  # Camera mounted on arm end-effector, ChArUco board fixed on desk
    EYE_TO_HAND = "eye_to_hand"  # Camera fixed on stand/desk, ChArUco board held by arm end-effector


class EyeToHandBoardOrientation(StrEnum):
    """Direction the printed ChArUco pattern faces when inserted vertically between parallel jaws at home (roll=0)."""

    FACE_LEFT = "face_left"  # Pattern faces robot +Y (left) -> rotate wrist roll +90 deg so pattern faces UP (+Z)
    FACE_RIGHT = "face_right"  # Pattern faces robot -Y (right) -> rotate wrist roll -90 deg so pattern faces UP (+Z)
    KEEP_CURRENT = "keep_current"  # Keep roll near 0 deg (for angled/front-facing global camera or already face-up mount)


class CameraStreamConfig(BaseModel):
    camera_mode: CameraMode = CameraMode.STEREO
    source_type: StereoCameraSourceType = StereoCameraSourceType.MOCK_STEREO
    left_device: int = 0
    right_device: int = 1
    depth_camera_id: str = "camera"
    depth_driver: str = ""
    depth_serial: str = ""
    width: int = Field(default=640, ge=160, le=3840)  # Per-eye width (USB_SBS captures 2*width or splits frame in half)
    height: int = Field(default=480, ge=120, le=2160)
    fps: int = Field(default=30, ge=1, le=60)
    draw_corners_overlay: bool = True
    squares_x: int = Field(default=7, ge=3, le=20, description="ChArUco X方向方格数")
    squares_y: int = Field(default=5, ge=3, le=20, description="ChArUco Y方向方格数")
    square_size_m: float = Field(default=0.030, gt=0.004, le=0.25, description="ChArUco 方格边长 (m)")
    marker_size_m: float = Field(default=0.022, gt=0.002, le=0.24, description="ChArUco ArUco 标记边长 (m)")
    aruco_dict: ArucoDictionaryName = ArucoDictionaryName.DICT_5X5_100
    min_charuco_corners: int = Field(default=6, ge=4, le=100, description="单帧最少有效 ChArUco 角点数")

    @model_validator(mode="after")
    def _validate_mode_and_board(self) -> CameraStreamConfig:
        validate_charuco_spec(
            self.squares_x,
            self.squares_y,
            self.square_size_m,
            self.marker_size_m,
            self.aruco_dict,
        )
        expected_mode = source_type_to_camera_mode(self.source_type)
        fields_set = self.model_fields_set
        if "camera_mode" in fields_set and "source_type" in fields_set:
            if self.camera_mode != expected_mode:
                raise ValueError(
                    f"相机模式 '{self.camera_mode.value}' 与数据源 '{self.source_type.value}' 不匹配。"
                )
        elif "source_type" in fields_set:
            self.camera_mode = expected_mode
        elif "camera_mode" in fields_set and self.camera_mode != expected_mode:
            self.source_type = (
                StereoCameraSourceType.MOCK_MONO
                if self.camera_mode == CameraMode.MONOCULAR
                else StereoCameraSourceType.MOCK_STEREO
            )
        return self


class CalibrationCaptureRequest(BaseModel):
    num_samples: int = Field(default=12, ge=4, le=50, description="自动采集拍摄张数")
    squares_x: int = Field(default=7, ge=3, le=20)
    squares_y: int = Field(default=5, ge=3, le=20)
    square_size_m: float = Field(default=0.030, gt=0.004, le=0.25)
    marker_size_m: float = Field(default=0.022, gt=0.002, le=0.24)
    aruco_dict: ArucoDictionaryName = ArucoDictionaryName.DICT_5X5_100
    min_charuco_corners: int = Field(default=6, ge=4, le=100)
    camera_mode: CameraMode | None = None
    camera_id: str = ""
    hand_eye_mode: HandEyeMode = HandEyeMode.EYE_IN_HAND
    board_orientation: EyeToHandBoardOrientation = Field(
        default=EyeToHandBoardOrientation.FACE_LEFT,
        description=(
            "眼在手外模式下，ChArUco 标定板插入夹爪时图案朝向（face_left 朝左自动转 +90° 朝上，"
            "face_right 朝右自动转 -90° 朝上，keep_current 保持 0° 适合斜前方全局相机）"
        ),
    )
    board_center_x_m: float = Field(
        default=0.32,
        ge=0.14,
        le=0.45,
        description="标定采样中心相对机械臂基座的前向距离 X (m；眼在手上为桌面标定板中心，眼在手外为上方采样中心)",
    )
    board_center_y_m: float = Field(
        default=0.0,
        ge=-0.25,
        le=0.25,
        description="标定采样中心相对机械臂基座的左右偏移 Y (m，左正右负)",
    )
    settle_wait_sec: float = Field(default=0.25, ge=0.0, le=5.0, description="机械臂到位停稳后的额外防抖等待秒数")
    speed_scale: float = Field(default=0.45, ge=0.1, le=0.8)
    require_both_corners: bool = True
    session_name: str = ""

    @model_validator(mode="after")
    def _validate_board(self) -> CalibrationCaptureRequest:
        validate_charuco_spec(
            self.squares_x,
            self.squares_y,
            self.square_size_m,
            self.marker_size_m,
            self.aruco_dict,
        )
        return self


class CapturedSampleRecord(BaseModel):
    sample_id: str = Field(default_factory=lambda: f"smp_{uuid.uuid4().hex[:8]}")
    index: int
    captured_at: float = Field(default_factory=time.time)
    left_image_file: str
    right_image_file: str = ""
    left_corners_found: bool
    right_corners_found: bool = False
    left_corners_count: int = 0
    right_corners_count: int = 0
    left_markers_count: int = 0
    right_markers_count: int = 0
    arm_ee_pose: dict[str, float] = Field(default_factory=dict)  # x, y, z, roll, pitch, yaw (base_link, m, rad)
    arm_joints_rad: list[float] = Field(default_factory=list)
    settled_elapsed_ms: float = 0.0
    notes: str = ""


class MonoIntrinsicsResult(BaseModel):
    camera_role: str  # mono | left | right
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
    joint_zero_offsets_rad: list[float] = Field(default_factory=list)
    joint_zero_offset_indices: list[int] = Field(default_factory=list)
    uncompensated_translation_consistency_mm: float | None = None
    uncompensated_rotation_consistency_deg: float | None = None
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
    """Complete persisted calibration dataset for a monocular or stereo camera + robotic arm."""

    calibration_version: str
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    session_id: str = ""
    camera_id: str = ""
    camera_mode: CameraMode = CameraMode.STEREO
    source_type: StereoCameraSourceType = StereoCameraSourceType.MOCK_STEREO
    is_simulation: bool = True
    board_type: str = "charuco"
    squares_x: int = 7
    squares_y: int = 5
    square_size_m: float = 0.030
    marker_size_m: float = 0.022
    aruco_dict: ArucoDictionaryName = ArucoDictionaryName.DICT_5X5_100
    min_charuco_corners: int = 6
    hand_eye_mode: HandEyeMode = HandEyeMode.EYE_IN_HAND
    mono_left: MonoIntrinsicsResult | None = None
    mono_right: MonoIntrinsicsResult | None = None
    stereo: StereoCalibrationResult | None = None
    hand_eye: HandEyeCalibrationResult | None = None
    verification: CalibrationVerificationReport | None = None
    tcp_offset_xyz_rpy: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    is_calibrated: bool = False
    notes: str = ""


class CalibrationSession(BaseModel):
    session_id: str = Field(default_factory=lambda: f"cal_{uuid.uuid4().hex[:10]}")
    name: str = ""
    created_at: float = Field(default_factory=time.time)
    camera_id: str = ""
    camera_mode: CameraMode = CameraMode.STEREO
    board_type: str = "charuco"
    squares_x: int = 7
    squares_y: int = 5
    square_size_m: float = 0.030
    marker_size_m: float = 0.022
    aruco_dict: ArucoDictionaryName = ArucoDictionaryName.DICT_5X5_100
    min_charuco_corners: int = 6
    hand_eye_mode: HandEyeMode = HandEyeMode.EYE_IN_HAND
    source_type: StereoCameraSourceType = StereoCameraSourceType.MOCK_STEREO
    target_samples: int = 12
    status: str = "idle"  # idle | capturing | ready | calibrated | failed | cancelled
    progress: float = 0.0
    message: str = ""
    samples: list[CapturedSampleRecord] = Field(default_factory=list)
    bundle: CalibrationBundle | None = None

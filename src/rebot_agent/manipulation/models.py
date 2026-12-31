"""Data shared by manipulation skills, IO adapters and grasp algorithms."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from rebot_agent.hardware.cameras.base import RgbdFramePacket


class GraspPhase(StrEnum):
    INIT = "INIT"
    MOVE_TO_OBS = "MOVE_TO_OBS"
    INIT_TRACKER = "INIT_TRACKER"
    GRASPING = "GRASPING"
    LIFTING = "LIFTING"
    VERIFY_HOLD = "VERIFY_HOLD"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    SAFETY_BLOCKED = "SAFETY_BLOCKED"


class GraspTarget(BaseModel):
    bbox_norm: list[float] | None = None
    point_norm: list[float] | None = None
    fg_points_norm: list[list[float]] = Field(default_factory=list)
    bg_points_norm: list[list[float]] = Field(default_factory=list)
    top_end_point_norm: list[float] | None = None
    grasp_along_axis_ratio: float = Field(default=0.0, ge=-0.42, le=0.42)
    label: str | None = None
    object_id: str | None = None

    def validate_prompt(self) -> None:
        box = self.bbox_norm
        if box is not None:
            if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                raise ValueError("Expected a nonempty normalized xyxy box")
        elif self.point_norm is None and not self.fg_points_norm:
            raise ValueError("Expected a bounding box or foreground point")
        points = [*self.fg_points_norm, *self.bg_points_norm]
        if self.point_norm is not None:
            points.append(self.point_norm)
        if self.top_end_point_norm is not None:
            points.append(self.top_end_point_norm)
        if any(len(p) != 2 or not all(0 <= v <= 1 for v in p) for p in points):
            raise ValueError("Expected normalized [u, v] points")


class GraspRequest(BaseModel):
    target: GraspTarget
    move_to_obs_first: bool = False
    dry_run: bool = False
    speed_scale: float = Field(default=0.5, ge=0.05, le=1.0)
    max_torque_nm: float | None = None
    trip_torque_nm: float | None = Field(default=None, ge=0.10, le=2.20)
    lift_height_m: float = Field(default=0.14, ge=0.02, le=0.25)
    timeout_sec: float = Field(default=25.0, gt=0, le=120)
    post_action: Literal["hold", "obs", "home"] = "hold"
    task_id: str = "standalone"


class GraspOutcome(BaseModel):
    ok: bool
    phase: GraspPhase
    error_code: str = "OK"
    termination_reason: str
    message: str = ""
    backend_used: str = "calibrated_rgb"
    steps_executed: int = 0
    reported_held: bool = False
    final_jaw_mm: float = 0.0
    final_tau7_nm: float | None = None
    lift_delta_m: float | None = None
    first_motion_at: float | None = None
    trace_dir: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@dataclass
class ArmTelemetrySnapshot:
    """Seven encoder channels in hardware order. All timestamps use monotonic seconds."""

    positions_hw: np.ndarray
    velocities_hw: np.ndarray
    torques_nm: np.ndarray
    opening_m: float
    open_ratio: float
    max_age_ms: float
    sampled_at: float
    is_holding_detected: bool


class SurfaceFrame3D(BaseModel):
    """3D local surface or cavity frame in `base_link` (meters, unit vectors)."""

    center_base_m: list[float]
    normal_base: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0])
    tangent_x_base: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0])
    axis_base: list[float] | None = None
    tilt_deg: float = 0.0
    plane_rmse_m: float = 0.0
    is_tilted: bool = False
    is_cavity: bool = False
    cavity_bottom_z_m: float | None = None
    cavity_depth_m: float | None = None


class GraspCandidate6D(BaseModel):
    """Scored and physically validated 6-DoF grasp candidate in `base_link`."""

    pose_base: dict[str, Any]
    approach_axis_base: list[float] = Field(default_factory=lambda: [0.0, 0.0, -1.0])
    approach_distance_m: float = 0.08
    retreat_axis_base: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0])
    jaw_width_m: float = 0.04
    pitch_deg: float = 90.0
    strategy: Literal[
        "top_down",
        "oblique",
        "side",
        "antipodal",
        "surface_normal",
        "pose_6dof",
        "neural_plugin",
    ] = "top_down"
    score: float = 0.0
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    collision_free: bool = True
    ik_reachable: bool = True
    wrist_camera_up: bool = True
    object_frame_in_ee: list[list[float]] | None = None


class HeldObjectFrame(BaseModel):
    """Rigid SE(3) grasp-to-object coupling frame (`T_ee_obj`) for arbitrary 6-DoF placement."""

    object_id: str | None = None
    label: str = ""
    t_ee_obj_4x4: list[list[float]]
    t_base_obj_grasp_4x4: list[list[float]] | None = None
    grasp_pose_base: dict[str, Any] | None = None
    grasp_is_6dof: bool | None = None
    grasp_strategy: str | None = None
    object_dimensions_m: list[float] = Field(default_factory=lambda: [0.04, 0.04, 0.04])
    symmetry: Literal["none", "axial_continuous", "axial_180", "axial_90"] = "axial_180"
    grasp_offset_from_bottom_m: float = 0.02
    captured_at: float = 0.0


class RgbdGraspRequest(BaseModel):
    """Execution request for depth-based 3D / 6-DoF grasping backends."""

    target: GraspTarget
    target_pose_base: dict[str, Any] | None = None
    grasp_mode: Literal["auto", "top_down", "oblique", "side", "pose_6dof"] = "auto"
    approach_hint: Literal["auto", "top", "front", "left", "right", "oblique", "side"] = "auto"
    approach_distance_m: float | None = Field(default=None, ge=0.02, le=0.22)
    min_pitch_deg: float | None = Field(default=None, ge=0.0, le=90.0)
    max_pitch_deg: float | None = Field(default=None, ge=0.0, le=90.0)
    enable_multiview_scan: bool = False
    place_target_hint: dict[str, Any] | None = None
    grasp_generator: Literal["auto", "geometric", "neural_plugin"] = "auto"
    move_to_obs_first: bool = False
    refine_at_approach: bool | None = None
    approach_offset_z_m: float = Field(default=0.08, ge=0.02, le=0.25)
    dry_run: bool = False
    speed_scale: float = Field(default=0.45, ge=0.05, le=1.0)
    max_torque_nm: float | None = None
    lift_height_m: float = Field(default=0.12, ge=0.02, le=0.25)
    timeout_sec: float = Field(default=30.0, gt=0, le=120)
    post_action: Literal["hold", "obs", "home"] = "hold"
    task_id: str = "standalone"


class RgbdPlaceRequest(BaseModel):
    """Execution request for depth-based 3D / 6-DoF placement backends."""

    target: GraspTarget | None = None
    target_pose_base: dict[str, Any] | None = None
    target_zone: str | None = None
    placement_mode: Literal[
        "on_top",
        "inside",
        "insert_vertical",
        "stand_upright",
        "align_surface",
        "insert_along_axis",
        "side_place",
        "pose_6dof",
    ] = "on_top"
    held_object_frame: dict[str, Any] | None = None
    surface_normal_base: list[float] | None = None
    insertion_axis_base: list[float] | None = None
    approach_axis_base: list[float] | None = None
    retreat_axis_base: list[float] | None = None
    approach_distance_m: float | None = Field(default=None, ge=0.02, le=0.22)
    object_height_m: float = Field(default=0.04, ge=0.005, le=0.25)
    object_length_m: float | None = Field(default=None, ge=0.015, le=0.35)
    grasp_offset_from_bottom_m: float | None = Field(default=None, ge=0.0, le=0.25)
    upright_lower_overhang_m: float | None = Field(default=None, ge=0.005, le=0.30)
    insert_depth_m: float = Field(default=0.025, ge=0.0, le=0.15)
    flip_vertical_end: bool = False
    retreat_backoff_m: float = Field(default=0.07, ge=0.02, le=0.18)
    approach_offset_z_m: float = Field(default=0.08, ge=0.02, le=0.25)
    release_clearance_m: float = Field(default=0.008, ge=0.0, le=0.05)
    retract_height_m: float = Field(default=0.10, ge=0.02, le=0.25)
    move_to_obs_first: bool = False
    dry_run: bool = False
    speed_scale: float = Field(default=0.40, ge=0.05, le=1.0)
    timeout_sec: float = Field(default=30.0, gt=0, le=120)
    post_action: Literal["retract", "look_desk", "home"] = "retract"
    task_id: str = "standalone"


class PlaceOutcome(BaseModel):
    ok: bool
    error_code: str = "OK"
    termination_reason: str
    message: str = ""
    backend_used: str = "rgbd_place_3d"
    steps_executed: int = 0
    released: bool = False
    placed_pose: dict[str, Any] | None = None
    first_motion_at: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


__all__ = [
    "ArmTelemetrySnapshot",
    "GraspCandidate6D",
    "GraspOutcome",
    "GraspPhase",
    "GraspRequest",
    "GraspTarget",
    "HeldObjectFrame",
    "PlaceOutcome",
    "RgbdFramePacket",
    "RgbdGraspRequest",
    "RgbdPlaceRequest",
    "SurfaceFrame3D",
]

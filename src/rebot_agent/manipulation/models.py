"""Data shared by manipulation skills, IO adapters and grasp algorithms."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field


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
    backend_used: str = "student6d"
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


@dataclass
class RgbdFramePacket:
    """Aligned RGB + metric depth frame bundle with camera intrinsics."""

    rgb_bgr: np.ndarray
    depth_m: np.ndarray
    intrinsics_k: np.ndarray
    camera_frame: str
    timestamp_monotonic: float
    seq: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


class RgbdGraspRequest(BaseModel):
    """Execution request for depth-based 3D grasping backends."""

    target: GraspTarget
    target_pose_base: dict[str, Any] | None = None
    grasp_mode: Literal["auto", "top_down", "side"] = "auto"
    approach_offset_z_m: float = Field(default=0.08, ge=0.02, le=0.25)
    dry_run: bool = False
    speed_scale: float = Field(default=0.45, ge=0.05, le=1.0)
    max_torque_nm: float | None = None
    lift_height_m: float = Field(default=0.12, ge=0.02, le=0.25)
    timeout_sec: float = Field(default=30.0, gt=0, le=120)
    post_action: Literal["hold", "obs", "home"] = "hold"
    task_id: str = "standalone"

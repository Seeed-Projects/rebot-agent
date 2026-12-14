"""Shared Pydantic models and path helpers for vision detection, kinematics, and visual tracking."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.core.config import AppConfig

BUNDLED_TRACKING_ASSETS_DIR = (
    Path(__file__).resolve().parents[1] / "skills" / "builtin" / "tracking" / "assets"
)


def resolve_vision_models_dir(
    config: AppConfig,
    *,
    data_dir: Path,
    root_dir: Path,
) -> Path:
    """Resolve isolated vision models directory respecting test tmp_path data_dir redirection."""
    raw = str(config.vision.models_dir or "data/models").strip()
    p = Path(raw)
    if p.is_absolute():
        return p
    if raw == "data":
        return data_dir
    if raw.startswith("data/"):
        return data_dir / raw[len("data/") :]
    return root_dir / p


class DetectionItem(BaseModel):
    """Single detected face or object in normalized and pixel coordinates."""

    index: int = 0
    label: str
    label_zh: str = ""
    class_id: int | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_norm: tuple[float, float, float, float]
    bbox_px: tuple[int, int, int, int]
    center_norm: tuple[float, float]
    size_norm: tuple[float, float]
    area_ratio: float = 0.0
    detector: str = "yolo"
    landmarks_norm: list[tuple[float, float]] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class DetectionResponse(BaseModel):
    """Structured output returned by UnifiedObjectDetector and `vision_detect`."""

    ok: bool = True
    query: str = ""
    detector_requested: str = "auto"
    detector_used: str = ""
    backend_active: str = ""
    fallback_used: bool = False
    image_width: int = 0
    image_height: int = 0
    inference_ms: float = 0.0
    detections: list[DetectionItem] = Field(default_factory=list)
    best_match: DetectionItem | None = None
    message: str = ""
    warnings: list[str] = Field(default_factory=list)


class RotatedBoxInfo(BaseModel):
    """Minimum-area oriented bounding box derived from a segmentation mask contour."""

    center_norm: tuple[float, float]
    size_px: tuple[float, float] = (0.0, 0.0)
    size_norm: tuple[float, float]
    angle_deg: float = Field(ge=-90.0, le=90.0)
    major_axis_norm: float = 0.0
    minor_axis_norm: float = 0.0


class SegmentationItem(BaseModel):
    """Single FastSAM instance segmentation mask summary in normalized and pixel coordinates."""

    index: int = 0
    label: str = "object"
    label_zh: str = ""
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_norm: tuple[float, float, float, float]
    bbox_px: tuple[int, int, int, int]
    center_norm: tuple[float, float]
    centroid_norm: tuple[float, float]
    centroid_px: tuple[int, int]
    size_norm: tuple[float, float]
    area_px: int = 0
    area_ratio: float = 0.0
    prompt_iou: float | None = None
    rotated_box: RotatedBoxInfo | None = None
    polygon_norm: list[tuple[float, float]] = Field(default_factory=list)
    mask_path: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class SegmentationResponse(BaseModel):
    """Structured output returned by `FastSamSegmenter` and `vision_segment`."""

    ok: bool = True
    prompt_mode: str = "everything"
    query: str = ""
    backend_active: str = ""
    detector_used: str = ""
    fallback_used: bool = False
    image_width: int = 0
    image_height: int = 0
    input_size: int = 0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    total_candidates: int = 0
    segments: list[SegmentationItem] = Field(default_factory=list)
    best_match: SegmentationItem | None = None
    message: str = ""
    warnings: list[str] = Field(default_factory=list)


class CameraGeometryInfo(BaseModel):
    """Metadata describing how camera intrinsics and wrist extrinsics were resolved."""

    geometry_source: Literal["calibrated", "nominal_urdf", "mock_nominal"] = "nominal_urdf"
    arm_variant: str = "DM"
    calibration_version: str | None = None
    image_width: int = 640
    image_height: int = 480
    fx: float = 440.0
    fy: float = 440.0
    cx: float = 320.0
    cy: float = 240.0


class TrackingFramingTarget(BaseModel):
    """Desired target placement and apparent size in normalized camera image coordinates."""

    u_ref_norm: float = Field(default=0.5, ge=0.15, le=0.85)
    v_ref_norm: float = Field(default=0.5, ge=0.15, le=0.85)
    h_ref_norm: float = Field(default=0.25, ge=0.08, le=0.80)


class OpticalJogState(BaseModel):
    """Live progress of an active optical-axis distance/position adjustment during tracking."""

    active: bool = False
    requested_forward_m: float = 0.0
    traveled_forward_m: float = 0.0
    remaining_forward_m: float = 0.0
    reanchor_on_complete: bool = True


class TrackingLiveState(BaseModel):
    """Thread-safe live snapshot of the active visual tracking session."""

    active: bool = False
    state: Literal["idle", "starting", "tracking", "lost", "paused"] = "idle"
    task_id: str | None = None
    target_query: str | None = None
    target_label: str = ""
    tracker_backend: str = ""
    geometry_source: str = ""
    bbox_norm: tuple[float, float, float, float] | None = None
    confidence: float = 0.0
    frames_tracked: int = 0
    lost_duration_sec: float = 0.0
    framing: TrackingFramingTarget = Field(default_factory=TrackingFramingTarget)
    distance_keeping: bool = True
    speed_scale: float = 0.30
    appearance_thresh: float = 0.55
    optical_jog: OpticalJogState = Field(default_factory=OpticalJogState)
    camera_xyz_m: list[float] = Field(default_factory=list)
    error_u_deg: float = 0.0
    error_v_deg: float = 0.0
    error_scale_pct: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    updated_at: float = Field(default_factory=time.monotonic)

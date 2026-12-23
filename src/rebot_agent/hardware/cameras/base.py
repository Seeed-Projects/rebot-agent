"""Abstract multi-vendor depth / RGB-D camera hardware interface and shared frame models.

Static import invariant: `hardware/` MUST NEVER import `safety/`, `skills/`, `planner/`,
`executor/`, `api/`, `agent/`, `mcp_server/`, or `manipulation/`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from rebot_agent.world.models import SensorHealth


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
    dist_coeffs: np.ndarray | None = None
    depth_scale: float = 0.001
    device_serial: str = ""


class CameraIntrinsicsModel(BaseModel):
    """Serializable pinhole camera intrinsics & distortion parameters."""

    width: int = Field(ge=1)
    height: int = Field(ge=1)
    fx: float = Field(gt=0.0)
    fy: float = Field(gt=0.0)
    cx: float
    cy: float
    dist_coeffs: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    distortion_model: str = "plumb_bob"

    def to_matrix_3x3(self) -> np.ndarray:
        return np.array(
            [
                [float(self.fx), 0.0, float(self.cx)],
                [0.0, float(self.fy), float(self.cy)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_matrix(
        cls,
        k_mat: np.ndarray,
        width: int,
        height: int,
        *,
        dist_coeffs: list[float] | np.ndarray | None = None,
        distortion_model: str = "plumb_bob",
    ) -> CameraIntrinsicsModel:
        k = np.asarray(k_mat, dtype=np.float64).reshape(3, 3)
        dc = [0.0, 0.0, 0.0, 0.0, 0.0] if dist_coeffs is None else [float(x) for x in np.asarray(dist_coeffs).ravel()]
        return cls(
            width=int(width),
            height=int(height),
            fx=float(k[0, 0]),
            fy=float(k[1, 1]),
            cx=float(k[0, 2]),
            cy=float(k[1, 2]),
            dist_coeffs=dc,
            distortion_model=distortion_model,
        )


class DepthCameraDeviceInfo(BaseModel):
    """Discovery metadata for a connected or simulated depth camera."""

    driver: str
    model: str = ""
    serial_number: str = ""
    name: str = ""
    usb_port: str = ""
    firmware_version: str = ""
    min_depth_m: float = 0.06
    max_depth_m: float = 1.50
    sdk_available: bool = True
    capabilities: list[str] = Field(default_factory=lambda: ["camera", "rgb_camera", "depth_camera"])
    metadata: dict[str, Any] = Field(default_factory=dict)


class DepthCameraConfig(BaseModel):
    """Runtime configuration for instantiating a concrete `DepthCameraAdapter`."""

    camera_id: str = "camera"
    driver: str = "realsense"
    serial_number: str = ""
    camera_name: str = ""  # Optional simulator camera name (e.g. wrist_rgb / overhead_rgb)
    mount_mode: Literal["eye_in_hand", "eye_to_hand"] = "eye_in_hand"
    camera_frame: str = "camera_color_optical_frame"
    sensor_id: str = "rgbd_camera"
    width: int = Field(default=640, ge=160, le=3840)
    height: int = Field(default=480, ge=120, le=2160)
    fps: int = Field(default=30, ge=1, le=90)
    min_depth_m: float = Field(default=0.06, ge=0.01, le=2.0)
    max_depth_m: float = Field(default=1.50, ge=0.20, le=10.0)
    align_depth_to_color: bool = True
    enable_post_processing: bool = True
    extra: dict[str, Any] = Field(default_factory=dict)


def colorize_depth_m(
    depth_m: np.ndarray,
    *,
    min_depth_m: float = 0.06,
    max_depth_m: float = 1.50,
    annotate_center: bool = True,
) -> np.ndarray:
    """Render a metric depth map (meters, float32) into a BGR Turbo colormap preview image."""
    d = np.asarray(depth_m, dtype=np.float32)
    if d.ndim != 2 or d.size == 0:
        return np.zeros((240, 320, 3), dtype=np.uint8)
    lo = max(0.01, float(min_depth_m))
    hi = max(lo + 0.05, float(max_depth_m))
    valid = np.isfinite(d) & (d >= lo) & (d <= hi)
    norm = np.zeros(d.shape, dtype=np.uint8)
    if np.any(valid):
        scaled = np.clip((d[valid] - lo) / (hi - lo), 0.0, 1.0)
        # Near = warm/bright (high), far = cool/dark (low) for intuitive manipulation readability
        norm[valid] = np.round((1.0 - scaled) * 255.0).astype(np.uint8)
    colormap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    colored = cv2.applyColorMap(norm, colormap)
    colored[~valid] = (18, 22, 28)

    if annotate_center:
        h, w = d.shape
        cy, cx = h // 2, w // 2
        patch = d[max(0, cy - 4) : min(h, cy + 5), max(0, cx - 4) : min(w, cx + 5)]
        vp = patch[np.isfinite(patch) & (patch >= lo) & (patch <= hi)]
        cv2.drawMarker(colored, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
        valid_pct = float(np.mean(valid) * 100.0)
        if vp.size > 0:
            center_cm = float(np.median(vp)) * 100.0
            label = f"Center: {center_cm:.1f} cm | Valid: {valid_pct:.0f}% ({lo:.2f}-{hi:.2f}m)"
        else:
            label = f"Center: -- | Valid: {valid_pct:.0f}% ({lo:.2f}-{hi:.2f}m)"
        cv2.rectangle(colored, (8, 8), (min(w - 8, 390), 34), (15, 20, 28), -1)
        cv2.putText(colored, label, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 246, 252), 1, cv2.LINE_AA)
    return colored


def intrinsics_from_fovy(width: int, height: int, fovy_deg: float) -> np.ndarray:
    """Compute exact 3x3 pinhole intrinsics matrix from vertical FOV (degrees)."""
    fovy_rad = math.radians(max(5.0, min(170.0, float(fovy_deg))))
    fy = (0.5 * float(height)) / math.tan(0.5 * fovy_rad)
    fx = fy
    cx = float(width) * 0.5
    cy = float(height) * 0.5
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


class DepthCameraAdapter(ABC):
    """Unified synchronous RGB-D camera hardware abstraction for multi-vendor depth sensors."""

    def __init__(self, config: DepthCameraConfig) -> None:
        self._config = config.model_copy(deep=True)

    @property
    def config(self) -> DepthCameraConfig:
        return self._config.model_copy(deep=True)

    @property
    @abstractmethod
    def driver_name(self) -> str:
        ...

    @property
    def camera_id(self) -> str:
        return self._config.camera_id

    @property
    @abstractmethod
    def is_simulation(self) -> bool:
        ...

    @property
    def mount_mode(self) -> Literal["eye_in_hand", "eye_to_hand"]:
        return self._config.mount_mode

    @property
    def camera_frame(self) -> str:
        return self._config.camera_frame

    @property
    def depth_range_m(self) -> tuple[float, float]:
        return (float(self._config.min_depth_m), float(self._config.max_depth_m))

    @abstractmethod
    def connect(self) -> None:
        ...

    @abstractmethod
    def disconnect(self) -> None:
        ...

    @abstractmethod
    def is_online(self) -> bool:
        ...

    @abstractmethod
    def read_rgbd(self, timeout_s: float = 0.10) -> RgbdFramePacket | None:
        """Return latest aligned RGB-D frame packet (or None if unavailable/timeout)."""
        ...

    def wait_latest_rgbd(
        self,
        *,
        last_seq: int = -1,
        timeout_s: float = 0.10,
    ) -> RgbdFramePacket | None:
        """Wait for a newer aligned RGB-D frame than `last_seq` (override for zero-contention grabbers)."""
        pkt = self.read_rgbd(timeout_s=timeout_s)
        if pkt is not None and pkt.seq != last_seq:
            return pkt
        return pkt

    @abstractmethod
    def get_intrinsics(self) -> CameraIntrinsicsModel | None:
        ...

    @abstractmethod
    def get_device_info(self) -> DepthCameraDeviceInfo:
        ...

    @abstractmethod
    def read_sensor_health(self) -> SensorHealth:
        ...

    def get_live_stream_stats(self) -> dict[str, Any]:
        return {
            "driver": self.driver_name,
            "camera_id": self.camera_id,
            "online": self.is_online(),
            "configured_width": int(self._config.width),
            "configured_height": int(self._config.height),
            "configured_fps": int(self._config.fps),
            "min_depth_m": float(self._config.min_depth_m),
            "max_depth_m": float(self._config.max_depth_m),
        }

    def close(self) -> None:
        self.disconnect()

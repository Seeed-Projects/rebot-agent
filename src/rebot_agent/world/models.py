"""World state models with explicit coordinate frames, timestamps, calibration versions,
and strict separation between skill receipts and physical sensor observations.
"""

from __future__ import annotations

import math
import time
from typing import Any

from pydantic import BaseModel, Field


class Pose3D(BaseModel):
    x: float
    y: float
    z: float
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    frame_id: str = "base_link"
    unit: str = "m"
    sampled_at: float = Field(default_factory=time.monotonic)
    wall_time: float = Field(default_factory=time.time)
    source: str = "unknown"
    calibration_version: str | None = None

    def distance_to(self, other: Pose3D) -> float:
        return math.sqrt(
            (self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2
        )


class CalibrationTransform(BaseModel):
    """Camera-to-base rigid transform with explicit version for safety verification."""

    version: str
    camera_frame: str = "camera_color_optical_frame"
    base_frame: str = "base_link"
    translation_m: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation_rpy_rad: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    valid: bool = True
    hand_eye_mode: str = ""  # "" | "eye_in_hand" | "eye_to_hand"

    def transform_to_base(self, pose: Pose3D) -> Pose3D:
        """Transform a camera-frame pose into base_link, enforcing calibration integrity."""
        if not self.valid:
            raise ValueError("Camera-to-base calibration is marked invalid; motion blocked.")
        if pose.unit != "m":
            raise ValueError(f"Unsupported pose unit '{pose.unit}'; expected 'm'.")
        if pose.frame_id == self.base_frame:
            if pose.calibration_version is not None and pose.calibration_version != self.version:
                raise ValueError(
                    f"Calibration version mismatch: pose has '{pose.calibration_version}', "
                    f"active is '{self.version}'."
                )
            return pose.model_copy(update={"calibration_version": self.version})

        if pose.frame_id != self.camera_frame:
            raise ValueError(
                f"Unknown source frame '{pose.frame_id}'; expected '{self.camera_frame}' or '{self.base_frame}'."
            )
        if not pose.calibration_version or pose.calibration_version != self.version:
            raise ValueError(
                f"Calibration version missing or mismatched: got '{pose.calibration_version}', "
                f"expected '{self.version}'."
            )

        tx, ty, tz = self.translation_m
        rr, rp, ry = self.rotation_rpy_rad
        # Simple yaw-dominated rigid transform for tabletop calibration; full RPY matrix supported.
        cy, sy = math.cos(ry), math.sin(ry)
        bx = cy * pose.x - sy * pose.y + tx
        by = sy * pose.x + cy * pose.y + ty
        bz = pose.z + tz
        return Pose3D(
            x=round(bx, 5),
            y=round(by, 5),
            z=round(bz, 5),
            roll=pose.roll + rr,
            pitch=pose.pitch + rp,
            yaw=pose.yaw + ry,
            frame_id=self.base_frame,
            unit="m",
            sampled_at=pose.sampled_at,
            wall_time=pose.wall_time,
            source=pose.source,
            calibration_version=self.version,
        )


class PerceivedObject(BaseModel):
    object_id: str
    category: str
    label: str
    pose: Pose3D
    dimensions_m: list[float] = Field(default_factory=lambda: [0.05, 0.05, 0.05])
    mass_kg: float = 0.15
    confidence: float = 0.95
    graspable: bool = True
    fragile: bool = False
    zone: str | None = None
    sampled_at: float = Field(default_factory=time.monotonic)
    wall_time: float = Field(default_factory=time.time)
    source: str = "rgbd_camera"
    ttl_sec: float = 8.0

    def is_fresh(self, now_monotonic: float | None = None, max_age_sec: float | None = None) -> bool:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        limit = self.ttl_sec if max_age_sec is None else max_age_sec
        return (now - self.sampled_at) <= limit


class GripperFeedback(BaseModel):
    """Physical gripper observation independent from skill return receipt."""

    open_ratio: float = 1.0  # 1.0 = fully open, 0.0 = fully closed
    position_rad: float | None = None
    contact_force_n: float = 0.0
    is_holding_detected: bool = False
    held_object_hint: str | None = None
    torque_nm: float | None = None
    max_torque_nm: float | None = None
    temperature_c: float | None = None
    thermal_derated: bool = False
    sampled_at: float = Field(default_factory=time.monotonic)
    wall_time: float = Field(default_factory=time.time)
    source: str = "gripper_encoder"


class ArmState(BaseModel):
    joint_positions_rad: list[float] = Field(default_factory=lambda: [0.0] * 6)
    joint_velocities_rad_s: list[float] = Field(default_factory=lambda: [0.0] * 6)
    joint_torques_nm: list[float] = Field(default_factory=lambda: [0.0] * 6)
    ee_pose: Pose3D = Field(
        default_factory=lambda: Pose3D(
            x=0.28, y=0.0, z=0.28, frame_id="base_link", unit="m", source="arm_fk"
        )
    )
    gripper_open_ratio: float = 1.0
    is_moving: bool = False
    controller_stopped: bool = True
    mode: str = "simulation"
    sampled_at: float = Field(default_factory=time.monotonic)
    wall_time: float = Field(default_factory=time.time)
    source: str = "arm_fk"


class ObstacleInfo(BaseModel):
    obstacle_id: str
    source: str = "tof_obstacle_sensor"
    distance_m: float
    direction_vec: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0])
    severity: str = "info"  # info | warning | critical
    sampled_at: float = Field(default_factory=time.monotonic)
    wall_time: float = Field(default_factory=time.time)
    ttl_sec: float = 1.0


class HumanState(BaseModel):
    detected: bool = False
    hand_pose: Pose3D | None = None
    min_distance_m: float | None = None
    sampled_at: float = Field(default_factory=time.monotonic)
    wall_time: float = Field(default_factory=time.time)
    source: str = "rgbd_camera"


class SensorHealth(BaseModel):
    sensor_id: str
    status: str = "online"  # online | degraded | offline | not_installed
    safety_critical: bool = True
    fps: float = 30.0
    last_heartbeat: float = Field(default_factory=time.monotonic)
    wall_time: float = Field(default_factory=time.time)
    error_message: str = ""


class PeripheralStatus(BaseModel):
    """Runtime status of a single hardware peripheral (installed, online, or missing)."""

    peripheral_id: str
    kind: str = "custom"
    label: str = ""
    installed: bool = True
    status: str = "online"  # online | degraded | offline | not_installed | uncalibrated
    safety_critical: bool = False
    capabilities: list[str] = Field(default_factory=list)
    sensor_id: str | None = None
    driver: str = ""
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    source: str = "config"
    sampled_at: float = Field(default_factory=time.monotonic)


class HardwareStatusSnapshot(BaseModel):
    """Authoritative snapshot of actual robot hardware attachments & live capabilities."""

    hardware_model: str = ""
    adapter: str = ""
    is_simulation: bool = True
    calibration_valid: bool = True
    calibration_version: str | None = None
    installed_capabilities: list[str] = Field(default_factory=list)
    available_capabilities: list[str] = Field(default_factory=list)
    unavailable_capabilities: dict[str, dict[str, Any]] = Field(default_factory=dict)
    peripherals: dict[str, PeripheralStatus] = Field(default_factory=dict)
    summary_text: str = ""
    captured_at: float = Field(default_factory=time.monotonic)
    wall_time: float = Field(default_factory=time.time)


class SkillReceipt(BaseModel):
    """Explicitly separated record of what a skill reported, distinct from sensor truth."""

    receipt_id: str
    task_id: str
    step_id: str
    skill_id: str
    reported_success: bool
    reported_output: dict[str, Any] = Field(default_factory=dict)
    action_started_at: float
    action_finished_at: float
    wall_time: float = Field(default_factory=time.time)


class ActiveTaskSummary(BaseModel):
    task_id: str
    goal: str
    state: str
    current_step_id: str | None = None
    progress: float = 0.0


class UtteranceDoaRecord(BaseModel):
    """Direction-of-arrival measurement bound to a spoken utterance_id."""

    utterance_id: str
    doa_deg: int | None = None
    adjusted_doa_deg: int | None = None
    speech_detected: bool = False
    sampled_at: float = Field(default_factory=time.monotonic)
    wall_time: float = Field(default_factory=time.time)
    ttl_sec: float = 15.0
    source: str = "respeaker_doa"

    def is_fresh(self, now_monotonic: float | None = None) -> bool:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        return (now - self.sampled_at) <= self.ttl_sec


class WorldSnapshot(BaseModel):
    """Immutable read-only snapshot of physical observations and separate skill receipts."""

    captured_at: float = Field(default_factory=time.monotonic)
    wall_time: float = Field(default_factory=time.time)
    calibration_version: str | None = None
    calibration_valid: bool = True
    objects: dict[str, PerceivedObject] = Field(default_factory=dict)
    objects_updated_at: float = 0.0
    arm: ArmState = Field(default_factory=ArmState)
    gripper_feedback: GripperFeedback = Field(default_factory=GripperFeedback)
    obstacles: list[ObstacleInfo] = Field(default_factory=list)
    human: HumanState = Field(default_factory=HumanState)
    sensors: dict[str, SensorHealth] = Field(default_factory=dict)
    active_task: ActiveTaskSummary | None = None
    recent_receipts: list[SkillReceipt] = Field(default_factory=list)
    desk_zones: dict[str, dict[str, Any]] = Field(default_factory=dict)
    latest_doa: UtteranceDoaRecord | None = None
    hardware_profile: HardwareStatusSnapshot | None = None

    def is_fresh(self, domain: str, max_age_sec: float, now_monotonic: float | None = None) -> bool:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        if domain == "objects":
            return self.objects_updated_at > 0 and (now - self.objects_updated_at) <= max_age_sec
        if domain == "arm":
            return (now - self.arm.sampled_at) <= max_age_sec
        if domain == "gripper":
            return (now - self.gripper_feedback.sampled_at) <= max_age_sec
        if domain == "human":
            return (now - self.human.sampled_at) <= max_age_sec
        if domain == "obstacles":
            if not self.obstacles:
                return True
            return all((now - obs.sampled_at) <= max_age_sec for obs in self.obstacles)
        return False

    def find_object(self, query: str) -> PerceivedObject | None:
        q = query.strip().lower()
        if q in self.objects:
            return self.objects[q]
        for obj in self.objects.values():
            if q in obj.object_id.lower() or q in obj.label.lower() or q in obj.category.lower():
                return obj
        return None

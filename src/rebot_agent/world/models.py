"""World state models with explicit coordinate frames, timestamps, calibration versions,
and strict separation between skill receipts and physical sensor observations.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from pydantic import BaseModel, Field


def _rpy_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _rotmat_to_rpy(rot: np.ndarray) -> tuple[float, float, float]:
    sy = math.sqrt(float(rot[0, 0] ** 2 + rot[1, 0] ** 2))
    if sy >= 1e-6:
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        pitch = math.atan2(float(-rot[2, 0]), sy)
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        roll = math.atan2(float(-rot[1, 2]), float(rot[1, 1]))
        pitch = math.atan2(float(-rot[2, 0]), sy)
        yaw = 0.0
    return float(roll), float(pitch), float(yaw)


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
    """Camera-to-base or EE-to-camera rigid SE(3) transform with explicit version for safety verification."""

    version: str
    camera_frame: str = "camera_color_optical_frame"
    base_frame: str = "base_link"
    translation_m: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation_rpy_rad: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    valid: bool = True
    hand_eye_mode: str = ""  # "" | "eye_in_hand" | "eye_to_hand"
    hand_eye_matrix_4x4: list[list[float]] | None = None
    calibration_source: str = "config"  # charuco_calibrated | nominal_cad | config
    intrinsics_k: list[list[float]] | None = None
    joint_zero_offsets_rad: list[float] = Field(default_factory=list)
    tcp_offset_xyz_rpy: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def hand_eye_matrix(self) -> np.ndarray:
        """Return 4x4 rigid transform (`T_ee_cam` for eye_in_hand, `T_base_cam` for eye_to_hand)."""
        if self.hand_eye_matrix_4x4 is not None:
            mat = np.asarray(self.hand_eye_matrix_4x4, dtype=np.float64)
            if mat.shape == (4, 4) and np.isfinite(mat).all():
                return mat
        tx, ty, tz = [float(v) for v in (self.translation_m or [0.0, 0.0, 0.0])[:3]]
        rr, rp, ry = [float(v) for v in (self.rotation_rpy_rad or [0.0, 0.0, 0.0])[:3]]
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = _rpy_to_rotmat(rr, rp, ry)
        mat[:3, 3] = [tx, ty, tz]
        return mat

    def camera_to_base_matrix(self, *, ee_pose: Pose3D | None = None) -> np.ndarray:
        """Compute 4x4 `T_base_cam` (static for eye_to_hand; `T_base_ee @ T_ee_cam` for eye_in_hand)."""
        if not self.valid:
            raise ValueError("Camera-to-base calibration is marked invalid; motion blocked.")
        t_he = self.hand_eye_matrix()
        if self.hand_eye_mode == "eye_in_hand":
            if ee_pose is None:
                raise ValueError(
                    "eye_in_hand calibration requires synchronized arm end-effector pose `ee_pose`."
                )
            t_bt = np.eye(4, dtype=np.float64)
            t_bt[:3, :3] = _rpy_to_rotmat(ee_pose.roll, ee_pose.pitch, ee_pose.yaw)
            t_bt[:3, 3] = [ee_pose.x, ee_pose.y, ee_pose.z]
            # If a non-zero TCP offset is active on the arm (`T_base_tcp = T_base_ee @ T_ee_tcp`),
            # strip `T_ee_tcp` so wrist-mounted `T_ee_cam` stays invariant across finger-pad/tool swaps.
            off = self.tcp_offset_xyz_rpy or [0.0] * 6
            if len(off) >= 6 and any(abs(float(v)) > 1e-9 for v in off[:6]):
                r_et = _rpy_to_rotmat(float(off[3]), float(off[4]), float(off[5]))
                p_et = np.array([float(off[0]), float(off[1]), float(off[2])], dtype=np.float64)
                r_be = t_bt[:3, :3] @ r_et.T
                p_be = t_bt[:3, 3] - r_be @ p_et
                t_be = np.eye(4, dtype=np.float64)
                t_be[:3, :3] = r_be
                t_be[:3, 3] = p_be
            else:
                t_be = t_bt
            return t_be @ t_he
        return t_he

    def camera_points_to_base(
        self,
        points_cam: np.ndarray,
        *,
        ee_pose: Pose3D | None = None,
    ) -> np.ndarray:
        """Vectorized transform of Nx3 points from camera optical frame into `base_link` (meters)."""
        pts = np.asarray(points_cam, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            pts = pts.reshape(1, 3)
        if pts.shape[-1] != 3:
            raise ValueError(f"Expected Nx3 camera points, got shape {pts.shape}.")
        t_bc = self.camera_to_base_matrix(ee_pose=ee_pose)
        out = (pts @ t_bc[:3, :3].T) + t_bc[:3, 3]
        return out[0] if single else out

    def transform_to_base(self, pose: Pose3D, *, ee_pose: Pose3D | None = None) -> Pose3D:
        """Transform a camera-frame pose into base_link using full SE(3), enforcing calibration integrity."""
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

        t_bc = self.camera_to_base_matrix(ee_pose=ee_pose)
        p_cam = np.array([pose.x, pose.y, pose.z], dtype=np.float64)
        p_base = (t_bc[:3, :3] @ p_cam) + t_bc[:3, 3]
        r_obj_cam = _rpy_to_rotmat(pose.roll, pose.pitch, pose.yaw)
        r_obj_base = t_bc[:3, :3] @ r_obj_cam
        br, bp, by = _rotmat_to_rpy(r_obj_base)
        return Pose3D(
            x=round(float(p_base[0]), 5),
            y=round(float(p_base[1]), 5),
            z=round(float(p_base[2]), 5),
            roll=round(br, 6),
            pitch=round(bp, 6),
            yaw=round(by, 6),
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


class CameraNodeStatus(BaseModel):
    """Per-camera topology node fusing mount, modality, online status, and independent calibration."""

    camera_id: str
    label: str = ""
    mount: str = "wrist"  # wrist | global | observer
    mount_mode: str = "eye_in_hand"  # eye_in_hand | eye_to_hand | observer
    modality: str = "rgb"  # rgb | rgbd | stereo
    driver: str = ""
    status: str = "online"
    calibration_valid: bool = False
    calibration_version: str = ""
    calibration_source: str = ""
    hand_eye_mode: str = ""
    has_depth: bool = False
    reason: str = ""


class TaskCapabilityStatus(BaseModel):
    """Structured task feasibility verdict for the active camera topology."""

    status: str = "available"  # available | needs_calibration | unsupported
    reason: str = ""
    preferred_camera_id: str | None = None
    refine_camera_id: str | None = None


class CameraTopologySnapshot(BaseModel):
    """Structured multi-camera topology, default routing, and task capability matrix."""

    topology_id: str = "no_camera"
    topology_label: str = ""
    cameras: list[CameraNodeStatus] = Field(default_factory=list)
    routing_defaults: dict[str, str | None] = Field(default_factory=dict)
    task_capabilities: dict[str, TaskCapabilityStatus] = Field(default_factory=dict)
    summary_text: str = ""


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
    camera_topology: CameraTopologySnapshot | None = None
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
    calibrations: dict[str, dict[str, Any]] = Field(default_factory=dict)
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

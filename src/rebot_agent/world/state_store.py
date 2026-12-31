"""Thread-safe WorldStateStore with TTL validation, calibration transform enforcement,
and separation of sensor observations from skill receipts.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

from rebot_agent.core.config import AppConfig, DeskZone, WorkspaceConfig
from rebot_agent.world.models import (
    ActiveTaskSummary,
    ArmState,
    CalibrationTransform,
    GripperFeedback,
    HardwareStatusSnapshot,
    HumanState,
    ObstacleInfo,
    PerceivedObject,
    Pose3D,
    SensorHealth,
    SkillReceipt,
    UtteranceDoaRecord,
    WorldSnapshot,
)


class WorldStateStore:
    """Authoritative thread-safe store for physical world observations."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._lock = threading.RLock()
        self._calibration = CalibrationTransform(
            version=config.calibration.camera_to_base_version,
            camera_frame=config.calibration.camera_frame,
            base_frame=config.calibration.base_frame,
            translation_m=list(config.calibration.translation_m),
            rotation_rpy_rad=list(config.calibration.rotation_rpy_rad),
            valid=config.calibration.valid,
            hand_eye_mode=config.calibration.hand_eye_mode,
            hand_eye_matrix_4x4=(
                [list(r) for r in config.calibration.hand_eye_matrix_4x4]
                if config.calibration.hand_eye_matrix_4x4 is not None
                else None
            ),
            joint_zero_offsets_rad=[float(v) for v in (config.calibration.joint_zero_offsets_rad or [])],
            tcp_offset_xyz_rpy=[float(v) for v in (config.calibration.tcp_offset_xyz_rpy or [0.0] * 6)],
            calibration_source="config",
        )
        # Per-camera / per-mount calibration registry so wrist (eye_in_hand) and global (eye_to_hand)
        # depth cameras can coexist without overwriting each other.
        self._calibrations_by_camera: dict[str, CalibrationTransform] = {}
        if self._calibration.hand_eye_mode:
            self._calibrations_by_camera[self._calibration.hand_eye_mode] = self._calibration.model_copy(deep=True)
        self._desk_zones: dict[str, DeskZone] = dict(config.workspace.desk_zones)
        self._objects: dict[str, PerceivedObject] = {}
        self._objects_updated_at: float = 0.0
        self._arm = ArmState(mode=config.system.mode)
        self._gripper_feedback = GripperFeedback()
        self._obstacles: list[ObstacleInfo] = []
        self._human = HumanState()
        self._sensors: dict[str, SensorHealth] = {
            "rgbd_camera": SensorHealth(sensor_id="rgbd_camera", status="online", fps=30.0),
            "obstacle_sensor": SensorHealth(sensor_id="obstacle_sensor", status="online", fps=60.0),
            "arm_controller": SensorHealth(sensor_id="arm_controller", status="online", fps=100.0),
        }
        self._active_task: ActiveTaskSummary | None = None
        self._receipts: deque[SkillReceipt] = deque(maxlen=100)
        self._utterance_doas: deque[UtteranceDoaRecord] = deque(maxlen=50)
        self._latest_doa: UtteranceDoaRecord | None = None
        self._hardware_profile: HardwareStatusSnapshot | None = None
        # Cached 6-DoF grasp-to-object relative transform (geometry helper only; NEVER replaces physical gripper truth!)
        self._held_object_frame: dict[str, Any] | None = None

    @property
    def calibration(self) -> CalibrationTransform:
        with self._lock:
            return self._calibration.model_copy(deep=True)

    def get_calibration(
        self,
        *,
        camera_id: str | None = None,
        mount_mode: str | None = None,
    ) -> CalibrationTransform:
        """Resolve calibration transform for a specific camera_id or mount_mode without cross-mount spoofing."""
        with self._lock:
            cid = (camera_id or "").strip()
            mm = (mount_mode or "").strip()
            if cid and cid in self._calibrations_by_camera:
                cal = self._calibrations_by_camera[cid]
                if not mm or cal.hand_eye_mode in ("", mm):
                    return cal.model_copy(deep=True)
                return CalibrationTransform(
                    version=cal.version,
                    camera_frame=cal.camera_frame,
                    base_frame=cal.base_frame,
                    valid=False,
                    hand_eye_mode=cal.hand_eye_mode,
                    calibration_source=cal.calibration_source,
                )
            if mm:
                cached = self._calibrations_by_camera.get(mm)
                if cached is not None:
                    # Only reuse mount-mode cache if it is not exclusively owned by a different camera_id
                    if not cid or cid in self._calibrations_by_camera or not any(
                        k not in ("eye_in_hand", "eye_to_hand") and v.hand_eye_mode == mm and k != cid
                        for k, v in self._calibrations_by_camera.items()
                    ):
                        return cached.model_copy(deep=True)
                for key, cal in self._calibrations_by_camera.items():
                    if cal.hand_eye_mode == mm and cal.valid:
                        if not cid or key in (cid, mm):
                            return cal.model_copy(deep=True)
                if self._calibration.hand_eye_mode in ("", mm):
                    # Legacy single-camera fallback when no conflicting per-camera entry exists
                    if not cid or not any(
                        k not in ("eye_in_hand", "eye_to_hand") and k != cid
                        for k in self._calibrations_by_camera
                    ):
                        return self._calibration.model_copy(deep=True)
                return CalibrationTransform(
                    version=self._calibration.version,
                    camera_frame=self._calibration.camera_frame,
                    base_frame=self._calibration.base_frame,
                    valid=False,
                    hand_eye_mode=self._calibration.hand_eye_mode,
                    calibration_source=self._calibration.calibration_source,
                )
            return self._calibration.model_copy(deep=True)

    def clear_camera_calibration(self, camera_id: str) -> None:
        """Remove a specific camera's calibration entry from the store."""
        cid = (camera_id or "").strip()
        if not cid:
            return
        with self._lock:
            removed = self._calibrations_by_camera.pop(cid, None)
            if removed is not None and removed.hand_eye_mode:
                mm = removed.hand_eye_mode
                still_exists = any(
                    k not in ("eye_in_hand", "eye_to_hand") and v.hand_eye_mode == mm
                    for k, v in self._calibrations_by_camera.items()
                )
                if not still_exists:
                    self._calibrations_by_camera.pop(mm, None)
                    if self._calibration.hand_eye_mode == mm and self._calibration.version == removed.version:
                        self._calibration = self._calibration.model_copy(update={"valid": False})

    def list_calibrations(self) -> dict[str, CalibrationTransform]:
        with self._lock:
            return {k: v.model_copy(deep=True) for k, v in self._calibrations_by_camera.items()}

    def set_calibration(
        self,
        *,
        version: str | None = None,
        valid: bool | None = None,
        translation_m: list[float] | None = None,
        rotation_rpy_rad: list[float] | None = None,
        hand_eye_mode: str | None = None,
        hand_eye_matrix_4x4: list[list[float]] | None = None,
        calibration_source: str | None = None,
        intrinsics_k: list[list[float]] | None = None,
        joint_zero_offsets_rad: list[float] | None = None,
        tcp_offset_xyz_rpy: list[float] | None = None,
        camera_id: str | None = None,
        set_as_primary: bool = True,
    ) -> CalibrationTransform:
        with self._lock:
            base_cal = (
                self._calibrations_by_camera.get(camera_id, self._calibration)
                if (camera_id and not set_as_primary)
                else self._calibration
            )
            updates: dict[str, Any] = {}
            if version is not None:
                updates["version"] = version
            if valid is not None:
                updates["valid"] = valid
            if translation_m is not None:
                updates["translation_m"] = list(translation_m)
            if rotation_rpy_rad is not None:
                updates["rotation_rpy_rad"] = list(rotation_rpy_rad)
            if hand_eye_mode is not None:
                updates["hand_eye_mode"] = hand_eye_mode
            if hand_eye_matrix_4x4 is not None:
                updates["hand_eye_matrix_4x4"] = [list(r) for r in hand_eye_matrix_4x4]
            if calibration_source is not None:
                updates["calibration_source"] = calibration_source
            if intrinsics_k is not None:
                updates["intrinsics_k"] = [list(r) for r in intrinsics_k]
            if joint_zero_offsets_rad is not None:
                updates["joint_zero_offsets_rad"] = [float(v) for v in joint_zero_offsets_rad]
            if tcp_offset_xyz_rpy is not None:
                updates["tcp_offset_xyz_rpy"] = [float(v) for v in tcp_offset_xyz_rpy]
            updated = base_cal.model_copy(update=updates)
            if set_as_primary:
                self._calibration = updated
            if camera_id:
                self._calibrations_by_camera[camera_id] = updated.model_copy(deep=True)
            if updated.hand_eye_mode:
                self._calibrations_by_camera[updated.hand_eye_mode] = updated.model_copy(deep=True)
            return updated.model_copy(deep=True)

    def update_workspace(self, workspace: WorkspaceConfig) -> None:
        """Hot-update desk surface, arm base placement, safe bounds, and desk zones."""
        with self._lock:
            self._config.workspace = workspace.model_copy(deep=True)
            self._desk_zones = dict(workspace.desk_zones)
            # Re-resolve every currently tracked object's zone label against updated zones
            re_resolved: dict[str, PerceivedObject] = {}
            for oid, obj in self._objects.items():
                re_resolved[oid] = obj.model_copy(update={"zone": self.resolve_zone(obj.pose)})
            self._objects = re_resolved

    def resolve_zone(self, pose: Pose3D) -> str | None:
        for zone_id, zone in self._desk_zones.items():
            if zone.bounds.contains(pose.x, pose.y, pose.z):
                return zone_id
        return None

    def get_zone_center(self, zone_id: str) -> Pose3D | None:
        zone = self._desk_zones.get(zone_id)
        if not zone:
            for zid, z in self._desk_zones.items():
                if zone_id in (zid, z.label):
                    zone = z
                    break
        if not zone:
            return None
        cx, cy, cz = zone.center
        return Pose3D(
            x=cx,
            y=cy,
            z=cz,
            frame_id=self._config.workspace.frame_id,
            unit=self._config.workspace.unit,
            source="desk_zone_config",
            calibration_version=self.calibration.version,
        )

    def update_objects_from_observation(
        self,
        raw_objects: list[PerceivedObject],
        *,
        replace_all: bool = True,
    ) -> list[PerceivedObject]:
        """Validate & transform observed objects into base_link before storing."""
        with self._lock:
            calib = self._calibration
            transformed: dict[str, PerceivedObject] = {} if replace_all else dict(self._objects)
            now = time.monotonic()
            for obj in raw_objects:
                base_pose = calib.transform_to_base(obj.pose)
                zone = self.resolve_zone(base_pose)
                stored = obj.model_copy(
                    update={
                        "pose": base_pose,
                        "zone": zone,
                        "ttl_sec": self._config.world.object_ttl_sec,
                    }
                )
                transformed[stored.object_id] = stored
            self._objects = transformed
            self._objects_updated_at = now
            return list(transformed.values())

    def update_arm_state(self, arm_state: ArmState) -> None:
        with self._lock:
            self._arm = arm_state.model_copy(deep=True)
            self._sensors["arm_controller"] = SensorHealth(
                sensor_id="arm_controller",
                status="online",
                fps=100.0,
                last_heartbeat=arm_state.sampled_at,
            )

    def update_gripper_feedback(self, feedback: GripperFeedback) -> None:
        with self._lock:
            self._gripper_feedback = feedback.model_copy(deep=True)
            if not feedback.is_holding_detected:
                self._held_object_frame = None

    def set_held_object_frame(self, frame_dict: dict[str, Any] | None) -> None:
        """Cache SE(3) held-object geometry from the most recent grasp (never substitutes for GripperFeedback)."""
        with self._lock:
            self._held_object_frame = dict(frame_dict) if frame_dict is not None else None

    def get_held_object_frame(self) -> dict[str, Any] | None:
        """Return cached held-object 6-DoF frame only while gripper telemetry still reports holding."""
        with self._lock:
            if not self._gripper_feedback.is_holding_detected or self._held_object_frame is None:
                return None
            return dict(self._held_object_frame)

    def clear_held_object_frame(self) -> None:
        with self._lock:
            self._held_object_frame = None

    def update_obstacles(self, obstacles: list[ObstacleInfo]) -> None:
        with self._lock:
            self._obstacles = [o.model_copy(deep=True) for o in obstacles]
            self._sensors["obstacle_sensor"] = SensorHealth(
                sensor_id="obstacle_sensor",
                status="online",
                fps=60.0,
                last_heartbeat=time.monotonic(),
            )

    def update_human(self, human: HumanState) -> None:
        with self._lock:
            hand_pose = human.hand_pose
            if hand_pose is not None and hand_pose.frame_id != self._calibration.base_frame:
                hand_pose = self._calibration.transform_to_base(hand_pose)
            self._human = human.model_copy(update={"hand_pose": hand_pose})

    def update_sensor_health(self, health: SensorHealth) -> None:
        with self._lock:
            self._sensors[health.sensor_id] = health.model_copy(deep=True)

    def set_active_task(self, summary: ActiveTaskSummary | None) -> None:
        with self._lock:
            self._active_task = summary.model_copy(deep=True) if summary else None

    def record_skill_receipt(self, receipt: SkillReceipt) -> None:
        """Record skill execution receipt separately from physical sensor observations."""
        with self._lock:
            self._receipts.append(receipt.model_copy(deep=True))

    def record_utterance_doa(self, record: UtteranceDoaRecord) -> None:
        """Bind a ReSpeaker DoA measurement to an utterance_id."""
        with self._lock:
            copied = record.model_copy(deep=True)
            self._utterance_doas.append(copied)
            self._latest_doa = copied

    def record_live_doa(
        self, record: UtteranceDoaRecord, *, protect_utterance_sec: float = 3.0
    ) -> None:
        """Update latest_doa from continuous ReSpeaker polling without evicting utterance bindings.

        Preserves recent utterance-bound DoA measurements during active turns and prevents
        ambient silence (`speech_detected=False`) from overwriting a fresh spoken DoA.
        """
        with self._lock:
            copied = record.model_copy(deep=True)
            cur = self._latest_doa
            now = copied.sampled_at
            if cur is None:
                self._latest_doa = copied
                return
            cur_is_utterance = cur.utterance_id != "live_poll" and cur.source != "respeaker_live_poll"
            cur_age = max(0.0, now - cur.sampled_at)
            if copied.speech_detected:
                if cur_is_utterance and cur_age < protect_utterance_sec:
                    return
                self._latest_doa = copied
                return
            if (not cur.speech_detected and not cur_is_utterance) or not cur.is_fresh(now):
                self._latest_doa = copied

    def lookup_utterance_doa(self, utterance_id: str | None = None) -> UtteranceDoaRecord | None:
        """Look up a bound DoA measurement by utterance_id (or return latest if omitted)."""
        with self._lock:
            if not utterance_id:
                return self._latest_doa.model_copy(deep=True) if self._latest_doa else None
            for rec in reversed(self._utterance_doas):
                if rec.utterance_id == utterance_id:
                    return rec.model_copy(deep=True)
            return None

    def update_hardware_profile(self, profile: HardwareStatusSnapshot) -> None:
        """Update the authoritative hardware attachment & capability snapshot."""
        with self._lock:
            self._hardware_profile = profile.model_copy(deep=True)

    def motion_guard_snapshot(self) -> WorldSnapshot:
        """Lightweight snapshot containing only the fields read by `MotionGuard.validate()`.

        Avoids deep-copying objects, receipts, sensors, desk zones, and hardware profile on
        100 Hz streaming visual-servo ticks while preserving identical safety-gate semantics.
        """
        with self._lock:
            now = time.monotonic()
            return WorldSnapshot(
                captured_at=now,
                calibration_version=self._calibration.version,
                calibration_valid=self._calibration.valid,
                calibrations={
                    k: {"version": v.version, "valid": v.valid}
                    for k, v in self._calibrations_by_camera.items()
                    if k not in ("eye_in_hand", "eye_to_hand")
                },
                arm=self._arm.model_copy(),
                human=self._human.model_copy(),
            )

    def snapshot(self) -> WorldSnapshot:
        """Return an immutable snapshot safe for concurrent planner/verifier/UI readers."""
        with self._lock:
            now = time.monotonic()
            # Filter out expired obstacles on read while keeping objects with explicit TTL check
            active_obstacles = [
                o.model_copy(deep=True)
                for o in self._obstacles
                if (now - o.sampled_at) <= max(o.ttl_sec, self._config.world.obstacle_ttl_sec)
            ]
            return WorldSnapshot(
                captured_at=now,
                calibration_version=self._calibration.version,
                calibration_valid=self._calibration.valid,
                calibrations={
                    k: {
                        "version": v.version,
                        "valid": v.valid,
                        "hand_eye_mode": v.hand_eye_mode,
                        "calibration_source": v.calibration_source,
                        "camera_frame": v.camera_frame,
                    }
                    for k, v in self._calibrations_by_camera.items()
                    if k not in ("eye_in_hand", "eye_to_hand")
                },
                objects={k: v.model_copy(deep=True) for k, v in self._objects.items()},
                objects_updated_at=self._objects_updated_at,
                arm=self._arm.model_copy(deep=True),
                gripper_feedback=self._gripper_feedback.model_copy(deep=True),
                obstacles=active_obstacles,
                human=self._human.model_copy(deep=True),
                sensors={k: v.model_copy(deep=True) for k, v in self._sensors.items()},
                active_task=self._active_task.model_copy(deep=True) if self._active_task else None,
                recent_receipts=[r.model_copy(deep=True) for r in self._receipts],
                desk_zones={
                    zid: {
                        "label": z.label,
                        "center": list(z.center),
                        "bounds": z.bounds.model_dump(),
                    }
                    for zid, z in self._desk_zones.items()
                },
                latest_doa=self._latest_doa.model_copy(deep=True) if self._latest_doa else None,
                hardware_profile=(
                    self._hardware_profile.model_copy(deep=True)
                    if self._hardware_profile is not None
                    else None
                ),
            )

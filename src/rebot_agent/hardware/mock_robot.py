"""High-fidelity desktop mock robot adapter for Seeed reBot Arm B601 simulation,
fault injection, and deterministic contract/scenario testing.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Any

from rebot_agent.core.config import AppConfig, PeripheralConfig
from rebot_agent.hardware.base import (
    MotionResult,
    RobotAdapter,
    resolve_gripper_torque_limit_nm,
)
from rebot_agent.world.models import (
    ArmState,
    GripperFeedback,
    HumanState,
    ObstacleInfo,
    PerceivedObject,
    Pose3D,
    SensorHealth,
)


class _SimObject:
    def __init__(
        self,
        object_id: str,
        category: str,
        label: str,
        x: float,
        y: float,
        z: float,
        dimensions_m: list[float],
        mass_kg: float = 0.15,
        graspable: bool = True,
        fragile: bool = False,
    ) -> None:
        self.object_id = object_id
        self.category = category
        self.label = label
        self.x = x
        self.y = y
        self.z = z
        self.dimensions_m = dimensions_m
        self.mass_kg = mass_kg
        self.graspable = graspable
        self.fragile = fragile
        self.held_by_gripper = False


class MockRobotAdapter(RobotAdapter):
    """Desktop simulation adapter supporting realistic motion kinematics, separate sensor
    feedback, and deterministic fault injection for 2A & Phase 4 verification.
    """

    def __init__(
        self,
        config: AppConfig,
        *,
        motion_step_delay_sec: float = 0.01,
        root_dir: str | Path | None = None,
    ) -> None:
        self._config = config
        self._root_dir = Path(root_dir) if root_dir is not None else Path.cwd()
        data_path = Path(self._config.system.data_dir)
        self._data_dir = data_path if data_path.is_absolute() else (self._root_dir / data_path)
        self._motion_speed_file = self._data_dir / "b601_motion_speed.json"
        self._load_persisted_motion_speed()
        self._lock = threading.RLock()
        self._online = False
        self._motion_step_delay_sec = motion_step_delay_sec

        # Physical simulated arm state
        self._home_pose = (0.28, 0.0, 0.28)
        self._ee_pos = list(self._home_pose)
        self._ee_rpy = [0.0, 0.0, 0.0]
        self._joints = [0.0, -0.35, 0.70, 0.0, 0.45, 0.0]
        self._joint_vels = [0.0] * 6
        self._joint_torques = [0.5] * 6
        self._gripper_open_ratio = 1.0
        self._gripper_force_n = 0.0
        default_g_torque, _ = resolve_gripper_torque_limit_nm(config.hardware.transport)
        self._gripper_max_torque_nm = default_g_torque
        self._gripper_torque_nm = 0.0
        self._gripper_temp_c = 28.0
        self._is_moving = False
        self._controller_stopped = True
        self._last_state_sampled_at = time.monotonic()

        # Dispatch & safety instrumentation
        self._motion_dispatch_count = 0
        self._estop_latched = False
        self._hw_estop_active = False
        self._soft_stop_requested = False

        # Trailing motion / settling simulation hooks (for 2A Acceptance #3)
        self._decel_until_monotonic: float = 0.0
        self._early_return_decel_sec: float = 0.0
        self._stall_settling: bool = False
        self._freeze_arm_feedback: bool = False

        # Fault injection hooks
        self._empty_grasp_targets: set[str] = set()
        self._calibration_override_set: bool = False
        self._forced_calibration_version: str | None = None
        self._obstacles: list[ObstacleInfo] = []
        self._human = HumanState(
            detected=True,
            hand_pose=Pose3D(
                x=0.35,
                y=-0.12,
                z=0.22,
                frame_id="base_link",
                unit="m",
                source="rgbd_camera",
                calibration_version=config.calibration.camera_to_base_version,
            ),
            min_distance_m=0.45,
        )
        self._offline_sensors: set[str] = set()
        self._injected_torque_nm: float | None = None
        self._torque_enabled: bool = True
        self._zero_mode: bool = False
        self._gravity_comp_active: bool = False
        self._gc_payload_kg: float = 0.0
        self._gripper_closed_rad: float = 0.0
        self._gripper_open_rad: float = 1.0
        self._peripherals = [p.model_copy(deep=True) for p in config.hardware.peripherals]

        # Simulated tabletop objects (in base_link/camera frame)
        self._objects: dict[str, _SimObject] = {}
        self.reset_scene()

    def sync_peripherals(self, peripherals: list[PeripheralConfig]) -> None:
        """Hot-sync declared physical peripheral attachments with the simulated robot."""
        with self._lock:
            self._peripherals = [p.model_copy(deep=True) for p in peripherals]

    def _peripheral_by_sensor_id_locked(self, sensor_id: str) -> PeripheralConfig | None:
        for p in self._peripherals:
            if getattr(p, "sensor_id", None) == sensor_id:
                return p
        return None

    def is_peripheral_installed(self, peripheral_id_or_kind: str) -> bool:
        with self._lock:
            for p in self._peripherals:
                if p.peripheral_id == peripheral_id_or_kind or p.kind == peripheral_id_or_kind:
                    return bool(p.installed)
            return True

    @property
    def adapter_name(self) -> str:
        return "mock_b601_desktop"

    @property
    def is_simulation(self) -> bool:
        return True

    @property
    def motion_dispatch_count(self) -> int:
        with self._lock:
            return self._motion_dispatch_count

    def transport_config(self) -> dict[str, Any]:
        return dict(self._config.hardware.transport or {})

    def reset_motion_dispatch_count(self) -> None:
        with self._lock:
            self._motion_dispatch_count = 0

    def reset_scene(self) -> None:
        with self._lock:
            self._ee_pos = list(self._home_pose)
            self._ee_rpy = [0.0, 0.0, 0.0]
            self._joints = [0.0, -0.35, 0.70, 0.0, 0.45, 0.0]
            self._joint_vels = [0.0] * 6
            self._joint_torques = [0.5] * 6
            self._gripper_open_ratio = 1.0
            self._gripper_force_n = 0.0
            default_g_torque, _ = resolve_gripper_torque_limit_nm(self._config.hardware.transport)
            self._gripper_max_torque_nm = default_g_torque
            self._gripper_torque_nm = 0.0
            self._is_moving = False
            self._controller_stopped = True
            self._soft_stop_requested = False
            self._decel_until_monotonic = 0.0
            self._early_return_decel_sec = 0.0
            self._stall_settling = False
            self._freeze_arm_feedback = False
            self._empty_grasp_targets.clear()
            self._obstacles.clear()
            self._offline_sensors.clear()
            self._injected_torque_nm = None
            self._calibration_override_set = False
            self._forced_calibration_version = None
            self._torque_enabled = True
            self._zero_mode = False
            self._gravity_comp_active = False
            self._gc_payload_kg = 0.0
            self._objects = {
                "block_1": _SimObject(
                    "block_1", "block", "蓝色积木", 0.31, 0.08, 0.04, [0.04, 0.04, 0.04], mass_kg=0.08
                ),
                "pen_1": _SimObject(
                    "pen_1", "pen", "黑色签字笔", 0.35, -0.02, 0.03, [0.14, 0.015, 0.015], mass_kg=0.03
                ),
                "cup_1": _SimObject(
                    "cup_1",
                    "cup",
                    "陶瓷水杯",
                    0.33,
                    -0.10,
                    0.06,
                    [0.08, 0.08, 0.11],
                    mass_kg=0.35,
                    fragile=True,
                ),
                "notebook_1": _SimObject(
                    "notebook_1",
                    "notebook",
                    "笔记本",
                    0.28,
                    0.01,
                    0.03,
                    [0.18, 0.13, 0.02],
                    mass_kg=0.25,
                ),
            }

    # --- Fault / Scenario Injection APIs ---

    def inject_empty_grasp(self, object_id: str, enabled: bool = True) -> None:
        """Simulate a pick where the plugin reports success but object remains on table."""
        with self._lock:
            if enabled:
                self._empty_grasp_targets.add(object_id)
            else:
                self._empty_grasp_targets.discard(object_id)

    def inject_object_shift(self, object_id: str, x: float, y: float, z: float) -> None:
        with self._lock:
            if object_id in self._objects:
                obj = self._objects[object_id]
                obj.x, obj.y, obj.z = x, y, z
                obj.held_by_gripper = False

    def inject_early_sdk_return_with_trailing_motion(self, decel_duration_sec: float) -> None:
        """Configure soft_stop / cancelled motion to return early while arm keeps moving."""
        with self._lock:
            self._early_return_decel_sec = max(0.0, decel_duration_sec)

    def inject_settling_stall(self, stalled: bool = True) -> None:
        """Simulate controller failing to reach rest after stop request (triggers FAULT_STOP)."""
        with self._lock:
            self._stall_settling = stalled

    def inject_freeze_arm_feedback(self, frozen: bool = True) -> None:
        with self._lock:
            self._freeze_arm_feedback = frozen

    def inject_obstacle(self, distance_m: float, severity: str | None = None) -> ObstacleInfo:
        sev = severity
        if sev is None:
            if distance_m <= self._config.safety.obstacle_stop_distance_m:
                sev = "critical"
            elif distance_m <= self._config.safety.obstacle_warning_distance_m:
                sev = "warning"
            else:
                sev = "info"
        obs = ObstacleInfo(
            obstacle_id="sim_obstacle_1",
            source="tof_obstacle_sensor",
            distance_m=distance_m,
            severity=sev,
            sampled_at=time.monotonic(),
        )
        with self._lock:
            self._obstacles = [obs]
        return obs

    def clear_obstacles(self) -> None:
        with self._lock:
            self._obstacles = []

    def inject_hardware_estop(self, active: bool) -> None:
        with self._lock:
            self._hw_estop_active = active
            if active:
                self._estop_latched = True
                self._is_moving = False
                self._controller_stopped = True
                self._joint_vels = [0.0] * 6

    def inject_sensor_offline(self, sensor_id: str, offline: bool = True) -> None:
        with self._lock:
            if offline:
                self._offline_sensors.add(sensor_id)
            else:
                self._offline_sensors.discard(sensor_id)

    def inject_collision_torque(self, torque_nm: float | None) -> None:
        with self._lock:
            self._injected_torque_nm = torque_nm

    def inject_calibration_version(self, version: str | None) -> None:
        with self._lock:
            self._calibration_override_set = True
            self._forced_calibration_version = version

    def _active_calib_version_locked(self) -> str | None:
        if self._calibration_override_set:
            return self._forced_calibration_version
        return self._config.calibration.camera_to_base_version

    def set_human_hand_pose(self, x: float, y: float, z: float, min_distance_m: float = 0.45) -> None:
        with self._lock:
            self._human = HumanState(
                detected=True,
                hand_pose=Pose3D(
                    x=x,
                    y=y,
                    z=z,
                    frame_id="base_link",
                    unit="m",
                    source="rgbd_camera",
                    calibration_version=self._active_calib_version_locked(),
                ),
                min_distance_m=min_distance_m,
                sampled_at=time.monotonic(),
            )

    # --- RobotAdapter Implementation ---

    def connect(self) -> None:
        with self._lock:
            self._online = True

    def disconnect(self) -> None:
        with self._lock:
            self._online = False
            self._is_moving = False
            self._controller_stopped = True
            self._joint_vels = [0.0] * 6

    def is_online(self) -> bool:
        with self._lock:
            return self._online

    def _refresh_decel_state_locked(self) -> None:
        now = time.monotonic()
        if self._stall_settling and (self._is_moving or not self._controller_stopped):
            self._is_moving = True
            self._controller_stopped = False
            self._joint_vels = [0.25, 0.12, 0.0, 0.0, 0.0, 0.0]
            return
        if self._decel_until_monotonic > 0:
            if now < self._decel_until_monotonic:
                remaining = self._decel_until_monotonic - now
                vel = max(0.05, min(0.45, remaining * 1.5))
                self._is_moving = True
                self._controller_stopped = False
                self._joint_vels = [vel, vel * 0.5, 0.0, 0.0, 0.0, 0.0]
            else:
                self._decel_until_monotonic = 0.0
                self._is_moving = False
                self._controller_stopped = True
                self._joint_vels = [0.0] * 6

    def read_arm_state(self) -> ArmState:
        with self._lock:
            self._refresh_decel_state_locked()
            now = self._last_state_sampled_at if self._freeze_arm_feedback else time.monotonic()
            if not self._freeze_arm_feedback:
                self._last_state_sampled_at = now
            torques = list(self._joint_torques)
            if self._injected_torque_nm is not None:
                torques[0] = self._injected_torque_nm
            return ArmState(
                joint_positions_rad=list(self._joints),
                joint_velocities_rad_s=list(self._joint_vels),
                joint_torques_nm=torques,
                ee_pose=Pose3D(
                    x=round(self._ee_pos[0], 5),
                    y=round(self._ee_pos[1], 5),
                    z=round(self._ee_pos[2], 5),
                    roll=round(self._ee_rpy[0], 5),
                    pitch=round(self._ee_rpy[1], 5),
                    yaw=round(self._ee_rpy[2], 5),
                    frame_id="base_link",
                    unit="m",
                    sampled_at=now,
                    source="arm_fk",
                    calibration_version=self._config.calibration.camera_to_base_version,
                ),
                gripper_open_ratio=self._gripper_open_ratio,
                is_moving=self._is_moving,
                controller_stopped=self._controller_stopped,
                mode="simulation",
                sampled_at=now,
                source="arm_fk",
            )

    def read_gripper_feedback(self) -> GripperFeedback:
        with self._lock:
            held_id = next((o.object_id for o in self._objects.values() if o.held_by_gripper), None)
            is_holding = held_id is not None and self._gripper_open_ratio < 0.85
            return GripperFeedback(
                open_ratio=self._gripper_open_ratio,
                contact_force_n=self._gripper_force_n if is_holding else 0.0,
                is_holding_detected=is_holding,
                held_object_hint=held_id if is_holding else None,
                torque_nm=round(self._gripper_torque_nm if is_holding else 0.0, 3),
                max_torque_nm=round(self._gripper_max_torque_nm, 3),
                temperature_c=round(self._gripper_temp_c, 1),
                thermal_derated=False,
                sampled_at=time.monotonic(),
                source="gripper_encoder",
            )

    def read_obstacles(self) -> list[ObstacleInfo]:
        with self._lock:
            now = time.monotonic()
            return [
                o.model_copy(update={"sampled_at": now, "wall_time": time.time()})
                for o in self._obstacles
            ]

    def read_human_state(self) -> HumanState:
        with self._lock:
            now = time.monotonic()
            hand = self._human.hand_pose
            if hand is not None:
                hand = hand.model_copy(update={"sampled_at": now, "wall_time": time.time()})
            return self._human.model_copy(
                update={"hand_pose": hand, "sampled_at": now, "wall_time": time.time()}
            )

    def read_sensor_health(self) -> dict[str, SensorHealth]:
        with self._lock:
            now = time.monotonic()
            sensors: dict[str, SensorHealth] = {}
            for sid, fps in (("rgbd_camera", 30.0), ("obstacle_sensor", 60.0), ("arm_controller", 100.0)):
                periph = self._peripheral_by_sensor_id_locked(sid)
                installed = True if periph is None else bool(periph.installed)
                safety_critical = True if periph is None else bool(periph.safety_critical)
                if not installed:
                    sensors[sid] = SensorHealth(
                        sensor_id=sid,
                        status="not_installed",
                        safety_critical=False,
                        fps=0.0,
                        last_heartbeat=now,
                        error_message=f"Peripheral '{sid}' is not installed on this robot",
                    )
                elif sid in self._offline_sensors or not self._online:
                    sensors[sid] = SensorHealth(
                        sensor_id=sid,
                        status="offline",
                        safety_critical=safety_critical,
                        fps=0.0,
                        last_heartbeat=0.0,
                        error_message="Sensor offline or disconnected",
                    )
                else:
                    sensors[sid] = SensorHealth(
                        sensor_id=sid,
                        status="online",
                        safety_critical=safety_critical,
                        fps=fps,
                        last_heartbeat=now,
                    )
            for periph in self._peripherals:
                sid = getattr(periph, "sensor_id", None)
                if not sid or sid in sensors:
                    continue
                if not periph.installed:
                    sensors[sid] = SensorHealth(
                        sensor_id=sid,
                        status="not_installed",
                        safety_critical=False,
                        fps=0.0,
                        last_heartbeat=now,
                        error_message=f"Peripheral '{sid}' is not installed on this robot",
                    )
                elif sid in self._offline_sensors or not self._online:
                    sensors[sid] = SensorHealth(
                        sensor_id=sid,
                        status="offline",
                        safety_critical=bool(periph.safety_critical),
                        fps=0.0,
                        last_heartbeat=0.0,
                        error_message="Sensor offline or disconnected",
                    )
                else:
                    sensors[sid] = SensorHealth(
                        sensor_id=sid,
                        status="online",
                        safety_critical=bool(periph.safety_critical),
                        fps=30.0,
                        last_heartbeat=now,
                    )
            return sensors

    def capture_camera_objects(self) -> list[PerceivedObject]:
        with self._lock:
            cam_peripherals = [p for p in self._peripherals if p.kind == "camera"]
            if cam_peripherals:
                installed_cams = [p for p in cam_peripherals if p.installed]
                if not installed_cams:
                    raise RuntimeError("Camera is not installed on this robot")
                online_cams = [
                    p
                    for p in installed_cams
                    if (getattr(p, "sensor_id", None) or "rgbd_camera") not in self._offline_sensors
                ]
                if not online_cams:
                    raise RuntimeError("RGB-D camera is offline")
            elif "rgbd_camera" in self._offline_sensors:
                raise RuntimeError("RGB-D camera is offline")
            now = time.monotonic()
            res: list[PerceivedObject] = []
            for obj in self._objects.values():
                x, y, z = (self._ee_pos[0], self._ee_pos[1], self._ee_pos[2]) if obj.held_by_gripper else (obj.x, obj.y, obj.z)
                res.append(
                    PerceivedObject(
                        object_id=obj.object_id,
                        category=obj.category,
                        label=obj.label,
                        pose=Pose3D(
                            x=round(x, 5),
                            y=round(y, 5),
                            z=round(z, 5),
                            frame_id=self._config.calibration.base_frame,
                            unit="m",
                            sampled_at=now,
                            source="rgbd_camera",
                            calibration_version=self._active_calib_version_locked(),
                        ),
                        dimensions_m=list(obj.dimensions_m),
                        mass_kg=obj.mass_kg,
                        confidence=0.96,
                        graspable=obj.graspable,
                        fragile=obj.fragile,
                        sampled_at=now,
                        source="rgbd_camera",
                        ttl_sec=self._config.world.object_ttl_sec,
                    )
                )
            return res

    def _update_held_object_locked(self) -> None:
        for obj in self._objects.values():
            if obj.held_by_gripper:
                obj.x, obj.y, obj.z = self._ee_pos[0], self._ee_pos[1], self._ee_pos[2]

    def move_pose(
        self,
        pose: Pose3D,
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
        require_orientation: bool = False,
    ) -> MotionResult:
        _ = require_orientation
        with self._lock:
            if not self._online:
                return MotionResult(ok=False, message="Robot adapter offline")
            if not self.is_peripheral_installed("gripper"):
                return MotionResult(ok=False, message="Gripper is not installed on this robot")
            if self._estop_latched or self._hw_estop_active:
                return MotionResult(ok=False, message="E-Stop latched; motion rejected")
            self._motion_dispatch_count += 1
            self._soft_stop_requested = False
            self._is_moving = True
            self._controller_stopped = False
            start_pos = list(self._ee_pos)
            start_rpy = list(self._ee_rpy)
            first_motion_at = time.monotonic()

        target = [pose.x, pose.y, pose.z]
        target_rpy = [pose.roll, pose.pitch, pose.yaw]
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(start_pos, target, strict=True)))
        ang_dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(start_rpy, target_rpy, strict=True)))
        steps = max(4, int(max(dist, ang_dist * 0.2) / max(0.025 * max(speed_scale, 0.2), 0.008)))
        steps = min(steps, 25)

        for idx in range(1, steps + 1):
            with self._lock:
                if self._estop_latched or self._hw_estop_active:
                    self._is_moving = False
                    self._controller_stopped = True
                    self._joint_vels = [0.0] * 6
                    return MotionResult(
                        ok=False,
                        message="Motion preempted by E-Stop",
                        first_motion_at=first_motion_at,
                    )
                if self._soft_stop_requested or (cancel_event is not None and cancel_event.is_set()):
                    if self._early_return_decel_sec > 0 or self._stall_settling:
                        self._decel_until_monotonic = time.monotonic() + self._early_return_decel_sec
                        self._is_moving = True
                        self._controller_stopped = False
                        self._joint_vels = [0.30, 0.15, 0.0, 0.0, 0.0, 0.0]
                    else:
                        self._is_moving = False
                        self._controller_stopped = True
                        self._joint_vels = [0.0] * 6
                    return MotionResult(
                        ok=False,
                        message="Motion cancelled; soft stop accepted by controller",
                        first_motion_at=first_motion_at,
                        details={"cancelled": True},
                    )
                ratio = idx / steps
                self._ee_pos = [
                    start_pos[i] + (target[i] - start_pos[i]) * ratio for i in range(3)
                ]
                self._ee_rpy = [
                    start_rpy[i] + (target_rpy[i] - start_rpy[i]) * ratio for i in range(3)
                ]
                self._joints = [
                    math.atan2(self._ee_pos[1], max(self._ee_pos[0], 0.05)),
                    -0.35 + (self._ee_pos[2] - 0.25) * 0.8,
                    0.70 - (self._ee_pos[0] - 0.28) * 0.6,
                    0.0,
                    0.45,
                    0.0,
                ]
                vel = min(0.8, max(0.15, dist / max(steps * self._motion_step_delay_sec, 0.05)))
                self._joint_vels = [vel * 0.4, vel * 0.3, vel * 0.2, 0.0, 0.0, 0.0]
                self._update_held_object_locked()
            time.sleep(self._motion_step_delay_sec)

        with self._lock:
            self._is_moving = False
            self._controller_stopped = True
            self._joint_vels = [0.0] * 6
        return MotionResult(
            ok=True,
            message="Pose reached",
            first_motion_at=first_motion_at,
            details={"ee_pose": list(self._ee_pos)},
        )

    def move_joints(
        self,
        joints_rad: list[float],
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        with self._lock:
            if not self._online:
                return MotionResult(ok=False, message="Robot adapter offline")
            if self._estop_latched or self._hw_estop_active:
                return MotionResult(ok=False, message="E-Stop latched; motion rejected")
            self._motion_dispatch_count += 1
            self._soft_stop_requested = False
            self._is_moving = True
            self._controller_stopped = False
            start_joints = list(self._joints)
            first_motion_at = time.monotonic()

        steps = 6
        for idx in range(1, steps + 1):
            with self._lock:
                if self._estop_latched or self._hw_estop_active:
                    self._is_moving = False
                    self._controller_stopped = True
                    self._joint_vels = [0.0] * 6
                    return MotionResult(
                        ok=False,
                        message="Joint motion preempted by E-Stop",
                        first_motion_at=first_motion_at,
                    )
                if self._soft_stop_requested or (cancel_event is not None and cancel_event.is_set()):
                    if self._early_return_decel_sec > 0 or self._stall_settling:
                        self._decel_until_monotonic = time.monotonic() + self._early_return_decel_sec
                        self._is_moving = True
                        self._controller_stopped = False
                        self._joint_vels = [0.25, 0.15, 0.0, 0.0, 0.0, 0.0]
                    else:
                        self._is_moving = False
                        self._controller_stopped = True
                        self._joint_vels = [0.0] * 6
                    return MotionResult(
                        ok=False,
                        message="Joint motion cancelled",
                        first_motion_at=first_motion_at,
                        details={"cancelled": True},
                    )
                ratio = idx / steps
                self._joints = [
                    start_joints[i] + (joints_rad[i] - start_joints[i]) * ratio for i in range(6)
                ]
                self._joint_vels = [0.3 * speed_scale, 0.2 * speed_scale, 0.0, 0.0, 0.0, 0.0]
            time.sleep(self._motion_step_delay_sec)

        with self._lock:
            self._is_moving = False
            self._controller_stopped = True
            self._joint_vels = [0.0] * 6
        return MotionResult(
            ok=True,
            message="Joints reached",
            first_motion_at=first_motion_at,
            details={"joints": list(self._joints)},
        )

    def stream_joint_target(
        self,
        joints_rad: list[float],
        *,
        speed_scale: float = 1.0,
        joint_velocities_rad_s: list[float] | None = None,
        gripper_open_ratio: float | None = None,
        gripper_max_torque_nm: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        """Non-blocking single-step joint target update for simulated servoing & emotion playback."""
        first_motion_at = time.monotonic()
        with self._lock:
            if not self._online:
                return MotionResult(ok=False, message="Robot adapter offline")
            if self._estop_latched or self._hw_estop_active:
                return MotionResult(ok=False, message="E-Stop latched; motion rejected")
            if cancel_event is not None and cancel_event.is_set():
                return MotionResult(
                    ok=False,
                    message="Streaming joint motion cancelled",
                    first_motion_at=first_motion_at,
                    details={"cancelled": True},
                )
            self._motion_dispatch_count += 1
            self._soft_stop_requested = False
            prev = list(self._joints)
            self._joints = [float(v) for v in joints_rad[:6]]
            if gripper_max_torque_nm is not None:
                self._gripper_max_torque_nm, _ = resolve_gripper_torque_limit_nm(
                    self._config.hardware.transport, max_torque_nm=gripper_max_torque_nm, clamp_to_safe=True
                )
            if gripper_open_ratio is not None and self.is_peripheral_installed("gripper"):
                self._gripper_open_ratio = max(0.0, min(1.0, float(gripper_open_ratio)))
            diffs = [abs(self._joints[i] - prev[i]) for i in range(6)]
            moving = max(diffs, default=0.0) > 1e-5
            if joint_velocities_rad_s is not None and len(joint_velocities_rad_s) >= 6:
                qd_lim = max(0.05, 1.5 * speed_scale)
                self._joint_vels = [
                    max(-qd_lim, min(qd_lim, float(joint_velocities_rad_s[i])))
                    for i in range(6)
                ]
                moving = moving or max((abs(v) for v in self._joint_vels), default=0.0) > 1e-3
            else:
                self._joint_vels = [
                    min(0.6 * speed_scale, d / 0.03) if moving else 0.0 for d in diffs
                ]
            self._is_moving = moving
            self._controller_stopped = not moving
            self._last_state_sampled_at = first_motion_at
        details: dict[str, Any] = {
            "joints": list(self._joints),
            "gripper_open_ratio": self._gripper_open_ratio,
        }
        if joint_velocities_rad_s is not None:
            details["joint_velocities_rad_s"] = [round(float(v), 4) for v in self._joint_vels]
        return MotionResult(
            ok=True,
            message="Streaming joint target applied",
            first_motion_at=first_motion_at,
            details=details,
        )

    def set_gripper(
        self,
        open_ratio: float,
        *,
        target_object_id: str | None = None,
        max_torque_nm: float | None = None,
    ) -> MotionResult:
        with self._lock:
            if not self._online:
                return MotionResult(ok=False, message="Robot adapter offline")
            if not self.is_peripheral_installed("gripper"):
                return MotionResult(ok=False, message="Gripper is not installed on this robot")
            if self._estop_latched or self._hw_estop_active:
                return MotionResult(ok=False, message="E-Stop latched; gripper command rejected")
            self._motion_dispatch_count += 1
            first_motion_at = time.monotonic()
            clamped = max(0.0, min(1.0, float(open_ratio)))
            eff_torque_nm, _ = resolve_gripper_torque_limit_nm(
                self._config.hardware.transport,
                max_torque_nm=max_torque_nm,
                clamp_to_safe=True,
            )
            self._gripper_max_torque_nm = eff_torque_nm
            self._gripper_open_ratio = clamped

            if clamped < 0.5:
                # Closing gripper -> attempt grasp
                candidate: _SimObject | None = None
                if target_object_id and target_object_id in self._objects:
                    candidate = self._objects[target_object_id]
                else:
                    # Find nearest object within 6cm
                    for obj in self._objects.values():
                        dist = math.sqrt(
                            (obj.x - self._ee_pos[0]) ** 2
                            + (obj.y - self._ee_pos[1]) ** 2
                            + (obj.z - self._ee_pos[2]) ** 2
                        )
                        if dist <= 0.08:
                            candidate = obj
                            break

                if candidate is not None:
                    if candidate.object_id in self._empty_grasp_targets:
                        # Fault injection: plugin returns ok=True, but object stays on table!
                        candidate.held_by_gripper = False
                        self._gripper_force_n = 0.0
                        self._gripper_torque_nm = 0.0
                    else:
                        dist = math.sqrt(
                            (candidate.x - self._ee_pos[0]) ** 2
                            + (candidate.y - self._ee_pos[1]) ** 2
                            + (candidate.z - self._ee_pos[2]) ** 2
                        )
                        if dist <= 0.08:
                            candidate.held_by_gripper = True
                            self._gripper_torque_nm = round(eff_torque_nm, 3)
                            self._gripper_force_n = round(eff_torque_nm * 10.0, 3)
                        else:
                            self._gripper_force_n = 0.0
                            self._gripper_torque_nm = 0.0
                else:
                    self._gripper_force_n = 0.0
                    self._gripper_torque_nm = 0.0
            else:
                # Opening gripper -> release any held object at current EE position
                for obj in self._objects.values():
                    if obj.held_by_gripper:
                        obj.held_by_gripper = False
                        obj.x = self._ee_pos[0]
                        obj.y = self._ee_pos[1]
                        obj.z = max(0.03, min(self._ee_pos[2], 0.08))
                self._gripper_force_n = 0.0
                self._gripper_torque_nm = 0.0

            if self._gravity_comp_active:
                self._gripper_compliant = clamped >= 0.85
            if clamped >= 0.5 and self._gc_payload_kg > 0.0:
                # Anti-float safety: releasing object clears payload gravity compensation immediately
                self._gc_payload_kg = 0.0
            return MotionResult(
                ok=True,
                message=f"Gripper set to {clamped:.2f} (max_torque={eff_torque_nm:.2f} Nm)",
                first_motion_at=first_motion_at,
                details={"open_ratio": clamped, "max_torque_nm": eff_torque_nm},
            )

    def home(
        self,
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        home_pose = Pose3D(
            x=self._home_pose[0],
            y=self._home_pose[1],
            z=self._home_pose[2],
            frame_id="base_link",
            unit="m",
            source="home_config",
        )
        return self.move_pose(home_pose, speed_scale=speed_scale, cancel_event=cancel_event)

    def park(
        self,
        *,
        speed_scale: float = 0.5,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        q_park = self.get_preset_joints("park") or [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        res = self.move_joints(
            q_park,
            speed_scale=min(0.6, speed_scale),
            cancel_event=cancel_event,
        )
        if res.ok:
            with self._lock:
                self._ee_pos = [0.2603, 0.0, 0.1917]
                self._ee_rpy = [0.0, 0.0, 0.0]
        return res

    def look_desk(
        self,
        *,
        speed_scale: float = 0.5,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        q_desk = self.get_preset_joints("look_desk") or [0.0, -1.55, -1.45, 1.47, 0.0, 0.0]
        res = self.move_joints(
            q_desk,
            speed_scale=min(1.0, speed_scale),
            cancel_event=cancel_event,
        )
        if res.ok:
            with self._lock:
                self._ee_pos = [0.2590, 0.0, 0.1719]
                self._ee_rpy = [0.0, round(math.pi / 2.0, 4), 0.0]
        return res

    def look_forward(
        self,
        *,
        speed_scale: float = 0.5,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        q_fwd = self.get_preset_joints("look_forward") or [0.0, -0.70, -1.00, 0.30, 0.0, 0.0]
        res = self.move_joints(
            q_fwd,
            speed_scale=min(1.0, speed_scale),
            cancel_event=cancel_event,
        )
        if res.ok:
            with self._lock:
                self._ee_pos = [0.2956, 0.0, 0.4311]
                self._ee_rpy = [0.0, 0.0, 0.0]
        return res

    def soft_stop(self) -> float:
        with self._lock:
            now = time.monotonic()
            self._soft_stop_requested = True
            if self._is_moving:
                if self._early_return_decel_sec > 0 or self._stall_settling:
                    self._decel_until_monotonic = now + self._early_return_decel_sec
                    self._controller_stopped = False
                else:
                    self._is_moving = False
                    self._controller_stopped = True
                    self._joint_vels = [0.0] * 6
            return now

    def emergency_stop(self, reason: str) -> tuple[float, float]:
        with self._lock:
            issued_at = time.monotonic()
            vel_mag = math.sqrt(sum(v * v for v in self._joint_vels))
            stopping_distance_mm = round(vel_mag * 12.0, 2) if self._is_moving else 0.0
            self._estop_latched = True
            self._gravity_comp_active = False
            self._soft_stop_requested = True
            self._decel_until_monotonic = 0.0
            self._is_moving = False
            self._controller_stopped = True
            self._joint_vels = [0.0] * 6
            return issued_at, stopping_distance_mm

    def is_hardware_estop_active(self) -> bool:
        with self._lock:
            return self._hw_estop_active

    def clear_estop_latch(self) -> None:
        with self._lock:
            if self._hw_estop_active:
                raise RuntimeError("Physical/Hardware E-Stop is still active; release before clearing.")
            self._estop_latched = False
            self._soft_stop_requested = False
            self._stall_settling = False
            self._decel_until_monotonic = 0.0
            self._is_moving = False
            self._controller_stopped = True
            self._joint_vels = [0.0] * 6

    # --- Per-Motor Diagnostics, Free-Drive & Zero Calibration (Simulation) ---

    def read_motor_diagnostics(self) -> dict[str, Any]:
        joint_labels = [
            "J1 底座旋转",
            "J2 肩部俯仰",
            "J3 肘部俯仰",
            "J4 腕部俯仰",
            "J5 腕部偏航",
            "J6 末端滚转",
        ]
        arm = self.read_arm_state()
        grip = self.read_gripper_feedback()
        limits = self._config.hardware.arm_limits
        with self._lock:
            online = self._online
            torque_en = self._torque_enabled and online
            zero_mode = self._zero_mode
            g_closed = self._gripper_closed_rad
            g_open = self._gripper_open_rad
            g_rad = g_closed + grip.open_ratio * (g_open - g_closed)

        motors: list[dict[str, Any]] = []
        for idx, pos in enumerate(arm.joint_positions_rad):
            lo = limits.joint_min_rad[idx] if idx < len(limits.joint_min_rad) else -3.14
            hi = limits.joint_max_rad[idx] if idx < len(limits.joint_max_rad) else 3.14
            vel = arm.joint_velocities_rad_s[idx] if idx < len(arm.joint_velocities_rad_s) else 0.0
            tau = arm.joint_torques_nm[idx] if idx < len(arm.joint_torques_nm) else 0.0
            motors.append(
                {
                    "name": f"joint{idx + 1}",
                    "label": joint_labels[idx] if idx < len(joint_labels) else f"J{idx + 1}",
                    "motor_id": f"0x{idx + 1:02X}",
                    "model": "SIM-4340P" if idx < 3 else "SIM-4310",
                    "online": online,
                    "status_code": 1 if torque_en else 0,
                    "status_label": "ENABLED" if torque_en else ("DISABLED" if online else "OFFLINE"),
                    "pos_rad": round(float(pos), 5),
                    "pos_deg": round(math.degrees(float(pos)), 2),
                    "vel_rad_s": round(float(vel), 4),
                    "torque_nm": round(float(tau if torque_en else 0.0), 3),
                    "t_mos_c": 29.0 if online else None,
                    "t_rotor_c": 27.0 if online else None,
                    "min_rad": round(float(lo), 3),
                    "max_rad": round(float(hi), 3),
                    "within_limits": bool(lo - 0.06 <= float(pos) <= hi + 0.06),
                }
            )
        if self.is_peripheral_installed("gripper"):
            motors.append(
                {
                    "name": "gripper",
                    "label": "Gripper 夹爪",
                    "motor_id": "0x07",
                    "model": "SIM-4310",
                    "online": online,
                    "status_code": 1 if torque_en else 0,
                    "status_label": "ENABLED" if torque_en else ("DISABLED" if online else "OFFLINE"),
                    "pos_rad": round(float(g_rad), 5),
                    "pos_deg": round(math.degrees(float(g_rad)), 2),
                    "vel_rad_s": 0.0,
                    "torque_nm": round(float(grip.contact_force_n / 10.0), 3),
                    "t_mos_c": 28.0 if online else None,
                    "t_rotor_c": 26.0 if online else None,
                    "min_rad": round(float(min(g_closed, g_open)), 3),
                    "max_rad": round(float(max(g_closed, g_open)), 3),
                    "within_limits": True,
                }
            )
        return {
            "adapter": self.adapter_name,
            "is_simulation": True,
            "connected": online,
            "torque_enabled": torque_en,
            "zero_mode": zero_mode,
            "gravity_comp_active": self.is_gravity_comp_active,
            "connect_error": None,
            "serial_port": "mock://desktop-sim",
            "available_ports": [],
            "gripper_closed_rad": round(g_closed, 4),
            "gripper_open_rad": round(g_open, 4),
            "gripper_open_ratio": grip.open_ratio,
            "speed_config": self.get_motion_speed_config(),
            "ee_pose": arm.ee_pose.model_dump(),
            "motors": motors,
        }

    def _max_safe_joint_vel(self) -> float:
        t = dict(self._config.hardware.transport or {})
        lim = float(self._config.hardware.arm_limits.max_joint_velocity_rad_s)
        return max(0.10, min(lim, float(t.get("max_safe_joint_velocity_rad_s", min(lim, 2.20)))))

    def _default_safe_joint_vel(self) -> float:
        t = dict(self._config.hardware.transport or {})
        raw = float(t.get("default_joint_velocity_rad_s", 0.45))
        return max(0.10, min(self._max_safe_joint_vel(), raw))

    def _load_persisted_motion_speed(self) -> None:
        if not self._motion_speed_file.exists():
            return
        try:
            raw = json.loads(self._motion_speed_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "default_joint_velocity_rad_s" in raw:
                val = float(raw["default_joint_velocity_rad_s"])
                if math.isfinite(val):
                    clamped = max(0.10, min(self._max_safe_joint_vel(), val))
                    t = dict(self._config.hardware.transport or {})
                    t["default_joint_velocity_rad_s"] = round(clamped, 3)
                    self._config.hardware.transport = t
        except Exception:
            pass

    def _save_persisted_motion_speed(self) -> None:
        try:
            self._motion_speed_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "default_joint_velocity_rad_s": round(self._default_safe_joint_vel(), 3),
                "updated_at": time.time(),
            }
            self._motion_speed_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def get_motion_speed_config(self) -> dict[str, Any]:
        default_v = self._default_safe_joint_vel()
        max_v = self._max_safe_joint_vel()
        hard_lim = float(self._config.hardware.arm_limits.max_joint_velocity_rad_s)
        return {
            "default_joint_velocity_rad_s": round(default_v, 3),
            "default_joint_velocity_deg_s": round(math.degrees(default_v), 1),
            "min_joint_velocity_rad_s": 0.10,
            "max_safe_joint_velocity_rad_s": round(max_v, 3),
            "hard_limit_joint_velocity_rad_s": round(hard_lim, 3),
            "speed_percent": int(round(default_v / max(max_v, 0.01) * 100)),
        }

    def set_motion_speed_config(
        self,
        *,
        default_joint_velocity_rad_s: float,
    ) -> dict[str, Any]:
        req = float(default_joint_velocity_rad_s)
        if not math.isfinite(req):
            return {
                "ok": False,
                "message": "关节速度参数无效。",
                "speed_config": self.get_motion_speed_config(),
                "diagnostics": self.read_motor_diagnostics(),
            }
        max_v = self._max_safe_joint_vel()
        clamped = round(max(0.10, min(max_v, req)), 3)
        with self._lock:
            t = dict(self._config.hardware.transport or {})
            t["default_joint_velocity_rad_s"] = clamped
            self._config.hardware.transport = t
        self._save_persisted_motion_speed()
        cfg = self.get_motion_speed_config()
        clamp_note = f"（已按安全上限 {max_v:.2f} rad/s 自动限幅）" if abs(clamped - req) > 1e-3 else ""
        return {
            "ok": True,
            "speed_config": cfg,
            "message": (
                f"已更新仿真机械臂基准关节速度为 {clamped:.2f} rad/s（{cfg['default_joint_velocity_deg_s']:.1f}°/s）"
                f"并持久化保存{clamp_note}。"
            ),
            "diagnostics": self.read_motor_diagnostics(),
        }

    def set_torque_enabled(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            self._torque_enabled = bool(enabled)
            self._zero_mode = not bool(enabled)
            if not enabled:
                self._is_moving = False
                self._controller_stopped = True
                self._joint_vels = [0.0] * 6
        return {
            "ok": True,
            "torque_enabled": bool(enabled),
            "zero_mode": not bool(enabled),
            "message": "仿真电机已重新使能锁定。" if enabled else "仿真电机已释放力矩（自由校零模式）。",
            "diagnostics": self.read_motor_diagnostics(),
        }

    def zero_joints(
        self,
        joint_names: list[str] | None = None,
        *,
        serial_port: str | None = None,
    ) -> dict[str, Any]:
        targets = joint_names or [f"joint{i}" for i in range(1, 7)]
        zeroed: list[str] = []
        with self._lock:
            for name in targets:
                if name == "gripper":
                    self._gripper_open_ratio = 0.0
                    zeroed.append("gripper")
                elif name.startswith("joint"):
                    idx = int(name[5:]) - 1
                    if 0 <= idx < len(self._joints):
                        self._joints[idx] = 0.0
                        self._joint_vels[idx] = 0.0
                        zeroed.append(name)
            self._last_state_sampled_at = time.monotonic()
        return {
            "ok": True,
            "zeroed_joints": zeroed,
            "message": f"仿真校零完成，已将 {zeroed} 当前位置设为 0.000 rad。",
            "diagnostics": self.read_motor_diagnostics(),
        }

    def calibrate_gripper_endpoint(
        self,
        endpoint: str,
        *,
        rad: float | None = None,
    ) -> dict[str, Any]:
        if endpoint not in ("closed", "open"):
            return {"ok": False, "message": "endpoint 必须为 'closed' 或 'open'。"}
        with self._lock:
            cur_rad = (
                float(rad)
                if rad is not None
                else self._gripper_closed_rad + self._gripper_open_ratio * (self._gripper_open_rad - self._gripper_closed_rad)
            )
            if endpoint == "closed":
                self._gripper_closed_rad = cur_rad
            else:
                self._gripper_open_rad = cur_rad
        return {
            "ok": True,
            "endpoint": endpoint,
            "value_rad": round(cur_rad, 4),
            "gripper_closed_rad": round(self._gripper_closed_rad, 4),
            "gripper_open_rad": round(self._gripper_open_rad, 4),
            "message": f"仿真夹爪已标定 {endpoint} = {cur_rad:+.4f} rad。",
            "diagnostics": self.read_motor_diagnostics(),
        }

    @property
    def is_gravity_comp_active(self) -> bool:
        with self._lock:
            return self._gravity_comp_active

    @property
    def is_gripper_compliant(self) -> bool:
        with self._lock:
            return bool(getattr(self, "_gripper_compliant", False))

    @property
    def gravity_comp_payload_kg(self) -> float:
        with self._lock:
            return round(float(self._gc_payload_kg), 3)

    def enter_gravity_compensation(
        self,
        *,
        kp: float | None = None,
        kd: float | None = None,
        tau_scale: list[float] | None = None,
        transition_duration: float | None = None,
        park_first: bool = True,
        payload_kg: float = 0.0,
        keep_gripper_locked: bool = False,
    ) -> dict[str, Any]:
        _ = (kp, kd, tau_scale, transition_duration, park_first)
        with self._lock:
            if not self._online:
                return {"ok": False, "gravity_comp_active": False, "message": "仿真机械臂未连接。"}
            if self._estop_latched or self._hw_estop_active:
                return {"ok": False, "gravity_comp_active": False, "message": "急停已锁死，无法进入示教模式。"}
            self._is_moving = False
            self._controller_stopped = True
            self._joint_vels = [0.0] * 6
            self._gravity_comp_active = True
            self._gripper_compliant = not bool(keep_gripper_locked)
            req_kg = max(0.0, min(1.20, float(payload_kg)))
            self._gc_payload_kg = round(req_kg * 0.90, 3) if req_kg > 0.0 else 0.0
            self._last_state_sampled_at = time.monotonic()
        return {
            "ok": True,
            "gravity_comp_active": True,
            "gripper_compliant": self.is_gripper_compliant,
            "payload_kg": self.gravity_comp_payload_kg,
            "mode": "simulation_gravity_comp",
            "message": "仿真机械臂已进入重力补偿示教模式，可通过拖动接口或滑块示范动作。",
        }

    def set_gravity_comp_payload(
        self,
        payload_kg: float,
        *,
        ramp_duration: float = 0.40,
        apply_safety_scale: bool = True,
    ) -> dict[str, Any]:
        _ = ramp_duration
        max_kg = max(
            0.2,
            min(
                float(self._config.hardware.arm_limits.rated_payload_kg),
                float((self._config.hardware.transport or {}).get("gravity_comp_max_payload_kg", 1.20)),
            ),
        )
        req = float(payload_kg)
        if not math.isfinite(req) or req < 0.0 or req > max_kg + 1e-6:
            return {
                "ok": False,
                "payload_kg": self.gravity_comp_payload_kg,
                "message": f"负载重量 {req:.2f}kg 超出安全范围 [0.00, {max_kg:.2f}]kg。",
            }
        scale = 0.90 if (apply_safety_scale and req > 0.0) else 1.0
        eff = round(min(max_kg, req * scale), 3) if req > 0.0 else 0.0
        with self._lock:
            self._gc_payload_kg = eff
        return {
            "ok": True,
            "requested_payload_kg": round(req, 3),
            "payload_kg": eff,
            "message": (
                f"已设置末端负载重力补偿：申报 {req:.2f} kg，保守生效 {eff:.2f} kg（防空载上飘）。"
                if eff > 0.0
                else "已清零末端负载重力补偿。"
            ),
        }

    def estimate_payload_kg(
        self,
        *,
        sample_duration_sec: float = 0.45,
        apply_compensation: bool = True,
        resume_after: bool = True,
    ) -> dict[str, Any]:
        _ = (sample_duration_sec, resume_after)
        with self._lock:
            if not self._online:
                return {"ok": False, "estimated_payload_kg": 0.0, "applied_payload_kg": 0.0, "message": "仿真机械臂未连接。"}
            held = next((o for o in self._objects.values() if o.held_by_gripper), None)
            est = round(float(held.mass_kg), 3) if held is not None else 0.0
            applied = round(est * 0.85, 3) if est >= 0.08 else 0.0
            if apply_compensation:
                self._gc_payload_kg = applied
        return {
            "ok": True,
            "estimated_payload_kg": est,
            "applied_payload_kg": applied,
            "payload_kg": self.gravity_comp_payload_kg,
            "message": (
                f"称重完成：估测负载约 {est:.2f} kg，已按 85% 保守补偿 {applied:.2f} kg。"
                if applied > 0.0
                else f"称重完成：估测负载约 {est:.2f} kg（低于 0.08 kg 静摩擦阈值，无需额外负载补偿）。"
            ),
        }

    def pause_gravity_compensation(self) -> dict[str, Any]:
        with self._lock:
            self._gravity_comp_active = False
            self._is_moving = False
            self._controller_stopped = True
            self._joint_vels = [0.0] * 6
            self._last_state_sampled_at = time.monotonic()
        return {
            "ok": True,
            "gravity_comp_active": False,
            "paused_lock": True,
            "message": "仿真机械臂已原地锁稳当前姿态。",
        }

    def resume_gravity_compensation(self) -> dict[str, Any]:
        with self._lock:
            self._gravity_comp_active = True
            self._last_state_sampled_at = time.monotonic()
        return {
            "ok": True,
            "gravity_comp_active": True,
            "paused_lock": False,
            "message": "仿真机械臂已恢复重力补偿拖动。",
        }

    def release_gripper_compliant(self) -> dict[str, Any]:
        with self._lock:
            self._gripper_compliant = True
            self._gc_payload_kg = 0.0
            self._last_state_sampled_at = time.monotonic()
        return {
            "ok": True,
            "gripper_compliant": True,
            "payload_kg": 0.0,
            "message": "仿真夹爪已释放为手掰柔顺状态，并已清零负载补偿。",
        }

    def exit_gravity_compensation(self) -> dict[str, Any]:
        with self._lock:
            self._gravity_comp_active = False
            self._gripper_compliant = False
            self._gc_payload_kg = 0.0
            self._is_moving = False
            self._controller_stopped = True
            self._joint_vels = [0.0] * 6
            self._last_state_sampled_at = time.monotonic()
        return {
            "ok": True,
            "gravity_comp_active": False,
            "gripper_compliant": False,
            "payload_kg": 0.0,
            "message": "仿真机械臂已退出重力补偿并锁定当前姿态。",
        }

    def simulate_manual_drag(
        self,
        *,
        joints_rad: list[float] | None = None,
        pose_xyz: list[float] | None = None,
        gripper_open_ratio: float | None = None,
    ) -> ArmState:
        """Simulate a human physically dragging the arm while gravity compensation is active."""
        with self._lock:
            if not self._gravity_comp_active:
                raise RuntimeError("Simulation arm is not in gravity-compensation teaching mode.")
            limits = self._config.hardware.arm_limits
            if joints_rad is not None:
                if len(joints_rad) != len(self._joints):
                    raise ValueError(f"Expected {len(self._joints)} joint values, got {len(joints_rad)}.")
                clamped = [
                    max(float(limits.joint_min_rad[i]), min(float(limits.joint_max_rad[i]), float(v)))
                    for i, v in enumerate(joints_rad)
                ]
                prev = list(self._joints)
                self._joints = clamped
                self._joint_vels = [round((c - p) * 2.0, 4) for p, c in zip(prev, clamped, strict=True)]
                # Approximate EE pose smoothly from joints when pose_xyz not explicitly provided
                if pose_xyz is None:
                    j1, j2, j3 = clamped[0], clamped[1], clamped[2]
                    r = max(0.14, min(0.55, 0.28 + 0.14 * math.sin(-j2) + 0.08 * math.cos(j3)))
                    z = max(0.04, min(0.52, 0.28 + 0.12 * math.cos(j2) - 0.06 * math.sin(j3)))
                    self._ee_pos = [round(r * math.cos(j1), 4), round(r * math.sin(j1), 4), round(z, 4)]
            if pose_xyz is not None and len(pose_xyz) >= 3:
                self._ee_pos = [float(pose_xyz[0]), float(pose_xyz[1]), float(pose_xyz[2])]
                if joints_rad is None:
                    x, y, z = self._ee_pos
                    self._joints[0] = round(math.atan2(y, max(0.05, x)), 4)
                    self._joints[1] = round(max(-1.6, min(0.2, -0.35 - (z - 0.28) * 2.2)), 4)
                    self._joints[2] = round(max(-1.6, min(1.2, 0.70 + (x - 0.28) * 1.8)), 4)
            if gripper_open_ratio is not None:
                self._gripper_open_ratio = max(0.0, min(1.0, float(gripper_open_ratio)))
            self._last_state_sampled_at = time.monotonic()
        return self.read_arm_state()

"""High-fidelity desktop mock robot adapter for Seeed reBot Arm B601 simulation,
fault injection, and deterministic contract/scenario testing.
"""

from __future__ import annotations

import math
import threading
import time

from rebot_agent.core.config import AppConfig, PeripheralConfig
from rebot_agent.hardware.base import MotionResult, RobotAdapter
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

    def __init__(self, config: AppConfig, *, motion_step_delay_sec: float = 0.01) -> None:
        self._config = config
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
            return sensors

    def capture_camera_objects(self) -> list[PerceivedObject]:
        with self._lock:
            cam_p = self._peripheral_by_sensor_id_locked("rgbd_camera")
            if cam_p is not None and not cam_p.installed:
                raise RuntimeError("Camera is not installed on this robot")
            if "rgbd_camera" in self._offline_sensors:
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
    ) -> MotionResult:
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

    def set_gripper(
        self,
        open_ratio: float,
        *,
        target_object_id: str | None = None,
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
                    else:
                        dist = math.sqrt(
                            (candidate.x - self._ee_pos[0]) ** 2
                            + (candidate.y - self._ee_pos[1]) ** 2
                            + (candidate.z - self._ee_pos[2]) ** 2
                        )
                        if dist <= 0.08:
                            candidate.held_by_gripper = True
                            self._gripper_force_n = 6.5
                        else:
                            self._gripper_force_n = 0.0
            else:
                # Opening gripper -> release any held object at current EE position
                for obj in self._objects.values():
                    if obj.held_by_gripper:
                        obj.held_by_gripper = False
                        obj.x = self._ee_pos[0]
                        obj.y = self._ee_pos[1]
                        obj.z = max(0.03, min(self._ee_pos[2], 0.08))
                self._gripper_force_n = 0.0

            return MotionResult(
                ok=True,
                message=f"Gripper set to {clamped:.2f}",
                first_motion_at=first_motion_at,
                details={"open_ratio": clamped},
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
        return self.move_joints(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            speed_scale=min(0.6, speed_scale),
            cancel_event=cancel_event,
        )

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

"""Independent high-priority SafetySupervisor running in its own monitor thread.

Strictly decoupled from LLM, network, and ordinary task queues.
Implements:
- 50-100Hz continuous supervision loop (with separate interval / stop-cmd / rest timing)
- Direct bypass E-stop & Fault-stop preemption to RobotAdapter + TaskExecutor
- Synchronous MotionGuard validation gate
- Post-cancel settling confirmation (`wait_until_settled`) with fail-closed FAULT_STOP on timeout
- Explicit human-authorized recovery reset (`reset_safety`) with no auto-resume
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from rebot_agent.core.config import AppConfig
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.hardware.base import MotionCommand, MotionCommandType, MotionResult, RobotAdapter
from rebot_agent.safety.motion_guard import MotionGuard
from rebot_agent.safety.states import (
    SafetyIncident,
    SafetyState,
    SafetyVerdict,
    SettlingResult,
)
from rebot_agent.safety.watchdog import WatchdogMonitor
from rebot_agent.world.state_store import WorldStateStore

logger = logging.getLogger("rebot_agent.safety")

PreemptionCallback = Callable[[SafetyState, str], None]


class SafetySupervisor:
    """Highest-priority independent safety controller."""

    def __init__(
        self,
        config: AppConfig,
        robot: RobotAdapter,
        world: WorldStateStore,
        event_bus: EventBus,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self._config = config
        self._robot = robot
        self._world = world
        self._event_bus = event_bus
        self._metrics = metrics

        self._lock = threading.RLock()
        self._motion_exec_lock = threading.RLock()
        self._state: SafetyState = SafetyState.BOOTING
        self._state_reason: str = "System booting"
        self._estop_latched: bool = False
        self._fault_reason: str = ""
        self._motion_blocked: bool = False
        self._motion_block_reason: str = ""
        self._teach_mode: bool = False
        self._teach_mode_reason: str = ""
        self._active_motion_count: int = 0

        self._guard = MotionGuard(config)
        self._watchdog = WatchdogMonitor(default_timeout_sec=config.safety.watchdog_timeout_sec)
        self._incidents: deque[SafetyIncident] = deque(maxlen=200)
        self._preemption_callbacks: list[PreemptionCallback] = []

        self._stop_thread_event = threading.Event()
        self._monitor_thread: threading.Thread | None = None
        self._last_monitor_tick: float = time.monotonic()
        self._last_monitor_interval_ms: float = 0.0
        self._last_track_world_sync_at: float = 0.0
        self._collision_over_ticks: int = 0
        self._last_stop_metrics: dict[str, float | None] = {
            "event_to_stop_cmd_ms": None,
            "event_to_rest_ms": None,
            "stopping_distance_mm": None,
        }

    # --- Properties & Inspection ---

    @property
    def state(self) -> SafetyState:
        with self._lock:
            return self._state

    @property
    def is_estop_latched(self) -> bool:
        with self._lock:
            return self._estop_latched

    @property
    def is_motion_blocked(self) -> bool:
        with self._lock:
            return self._motion_blocked or self._state in (
                SafetyState.BOOTING,
                SafetyState.SELF_CHECK,
                SafetyState.FAULT_STOP,
                SafetyState.ESTOP_LATCHED,
                SafetyState.RECOVERY_REQUIRED,
            )

    @property
    def is_teach_mode(self) -> bool:
        with self._lock:
            return self._teach_mode

    def enter_teach_mode(
        self,
        *,
        reason: str = "kinesthetic_teaching",
        kp: float | None = None,
        kd: float | None = None,
        tau_scale: list[float] | None = None,
        transition_duration: float | None = None,
        park_first: bool = True,
        payload_kg: float = 0.0,
        keep_gripper_locked: bool = False,
    ) -> tuple[bool, str]:
        """Guarded transition into kinesthetic gravity-compensation teaching mode.

        Enforces SAFE_IDLE, online robot bus, Layer-1 verification on real hardware,
        and blocks all autonomous arm motion commands until `exit_teach_mode()` completes.
        """
        with self._motion_exec_lock:
            with self._lock:
                if self._teach_mode:
                    return True, "Already in kinesthetic teaching mode."
                if self._state != SafetyState.SAFE_IDLE:
                    return (
                        False,
                        f"Cannot enter teaching mode while safety state is '{self._state.value}' "
                        "(must be SAFE_IDLE).",
                    )
                if self._motion_blocked or self._estop_latched:
                    return (
                        False,
                        self._motion_block_reason or "Motion is blocked; cannot enter teaching mode.",
                    )
                if self._active_motion_count > 0:
                    return False, "Cannot enter teaching mode while another motion is executing."

            hw = self._config.hardware
            if (
                not self._robot.is_simulation
                and hw.simulation_only_unless_layer1_verified
                and not hw.layer1_safety_record.verified
            ):
                return (
                    False,
                    f"Layer-1 safety record for {hw.model_name} is unverified; "
                    "physical gravity-compensation teaching is blocked.",
                )

            if not self._robot.is_online():
                return False, "Robot adapter is offline; cannot enter teaching mode."
            if self._robot.is_hardware_estop_active():
                return False, "Hardware E-Stop is active; cannot enter teaching mode."
            max_gc_payload = max(
                0.2,
                min(
                    float(hw.arm_limits.rated_payload_kg),
                    float((hw.transport or {}).get("gravity_comp_max_payload_kg", 1.20)),
                ),
            )
            if not math.isfinite(float(payload_kg)) or float(payload_kg) < 0.0 or float(payload_kg) > max_gc_payload + 1e-6:
                return (
                    False,
                    f"Payload compensation {payload_kg:.2f}kg outside safe range [0.00, {max_gc_payload:.2f}]kg.",
                )

            # Engage safety teach latch BEFORE making motors compliant so no autonomous move can slip in
            with self._lock:
                self._teach_mode = True
                self._teach_mode_reason = reason

            try:
                res = self._robot.enter_gravity_compensation(
                    kp=kp,
                    kd=kd,
                    tau_scale=tau_scale,
                    transition_duration=transition_duration,
                    park_first=park_first,
                    payload_kg=float(payload_kg),
                    keep_gripper_locked=keep_gripper_locked,
                )
            except Exception as exc:
                with self._lock:
                    self._teach_mode = False
                    self._teach_mode_reason = ""
                return False, f"Failed to enter gravity compensation: {exc}"

            if not bool(res.get("ok")):
                with self._lock:
                    self._teach_mode = False
                    self._teach_mode_reason = ""
                return False, str(res.get("message") or "Gravity compensation rejected by robot adapter.")

            self._world.update_arm_state(self._robot.read_arm_state())
            self._world.update_gripper_feedback(self._robot.read_gripper_feedback())
            self._event_bus.publish_threadsafe(
                "safety.teach_mode_changed",
                {"active": True, "reason": reason, "state": self.state.value},
                source="safety_supervisor",
                priority=85,
            )
            return True, str(res.get("message") or "Entered kinesthetic teaching mode.")

    def exit_teach_mode(self, *, reason: str = "teaching_finished") -> tuple[bool, str]:
        """Safely lock arm posture and exit kinesthetic teaching mode."""
        with self._motion_exec_lock:
            with self._lock:
                was_active = self._teach_mode
            if not was_active and not self._robot.is_gravity_comp_active:
                return True, "Teaching mode is not active."

            res_msg = "Exited kinesthetic teaching mode."
            try:
                res = self._robot.exit_gravity_compensation()
                if isinstance(res, dict) and res.get("message"):
                    res_msg = str(res["message"])
            except Exception as exc:
                logger.warning("Robot exit_gravity_compensation raised error: %s", exc)
                res_msg = f"Exited teaching mode with warning: {exc}"

            with self._lock:
                self._teach_mode = False
                self._teach_mode_reason = ""

            try:
                self._world.update_arm_state(self._robot.read_arm_state())
                self._world.update_gripper_feedback(self._robot.read_gripper_feedback())
            except Exception:
                pass

            self._event_bus.publish_threadsafe(
                "safety.teach_mode_changed",
                {"active": False, "reason": reason, "state": self.state.value},
                source="safety_supervisor",
                priority=85,
            )
            return True, res_msg

    def register_preemption_callback(self, cb: PreemptionCallback) -> None:
        with self._lock:
            self._preemption_callbacks.append(cb)

    def feed_watchdog(self, source: str) -> None:
        self._watchdog.feed(source)

    def block_motion(self, reason: str) -> None:
        """Explicitly block new motion commands (e.g., during CANCELLING settling)."""
        with self._lock:
            self._motion_blocked = True
            self._motion_block_reason = reason

    def unblock_motion(self) -> None:
        """Release temporary motion block ONLY if safety state permits motion."""
        with self._lock:
            if self._state in (SafetyState.SAFE_IDLE, SafetyState.SAFE_ACTIVE, SafetyState.WARNING):
                self._motion_blocked = False
                self._motion_block_reason = ""

    # --- Lifecycle ---

    def start(self) -> None:
        """Initialize safety self-check and launch independent supervision thread."""
        self._stop_thread_event.clear()
        self._watchdog.register("arm_controller", self._config.safety.watchdog_timeout_sec)
        self._watchdog.register("obstacle_sensor", self._config.safety.watchdog_timeout_sec)
        self._run_self_check(source="startup")
        self._last_monitor_tick = time.monotonic()

        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            name="rebot-safety-supervisor",
            daemon=True,
        )
        self._monitor_thread.start()

    def stop(self) -> None:
        self._stop_thread_event.set()
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=1.5)
        self._monitor_thread = None

    def _run_self_check(self, *, source: str) -> bool:
        with self._lock:
            self._transition_locked(SafetyState.SELF_CHECK, source, "Running safety self-check")

        # Refresh telemetry directly from adapter
        sensors = self._robot.read_sensor_health()
        for health in sensors.values():
            self._world.update_sensor_health(health)
        arm = self._robot.read_arm_state()
        self._world.update_arm_state(arm)
        self._world.update_gripper_feedback(self._robot.read_gripper_feedback())
        obstacles = self._robot.read_obstacles()
        self._world.update_obstacles(obstacles)
        self._world.update_human(self._robot.read_human_state())

        now = time.monotonic()
        self._watchdog.feed("arm_controller", arm.sampled_at)
        obs_health = sensors.get("obstacle_sensor")
        if obs_health is not None and obs_health.status != "not_installed" and obs_health.safety_critical:
            self._watchdog.feed("obstacle_sensor", now)
        else:
            self._watchdog.unregister("obstacle_sensor")

        if not self._robot.is_online():
            self._enter_fault_locked(source, "Robot adapter offline during self-check", trigger_ts=now)
            return False

        if self._robot.is_hardware_estop_active():
            self._enter_estop_locked(source, "Hardware E-Stop active during self-check", trigger_ts=now)
            return False

        offline = [sid for sid, h in sensors.items() if h.status == "offline" and h.safety_critical]
        if offline:
            self._enter_fault_locked(
                source, f"Critical sensor(s) offline during self-check: {offline}", trigger_ts=now
            )
            return False

        for obs in obstacles:
            if obs.distance_m <= self._config.safety.obstacle_stop_distance_m:
                self._enter_fault_locked(
                    source,
                    f"Obstacle within stop zone ({obs.distance_m:.2f}m) during self-check",
                    trigger_ts=now,
                )
                return False

        with self._lock:
            self._estop_latched = False
            self._fault_reason = ""
            self._motion_blocked = False
            self._motion_block_reason = ""
            self._transition_locked(SafetyState.SAFE_IDLE, source, "Self-check passed")
        return True

    # --- Independent 50-100Hz Monitor Loop ---

    def _monitor_loop(self) -> None:
        period = 1.0 / max(10.0, min(200.0, self._config.safety.monitor_hz))
        prev_tick = time.monotonic()
        while not self._stop_thread_event.is_set():
            tick_start = time.monotonic()
            interval_ms = (tick_start - prev_tick) * 1000.0
            prev_tick = tick_start
            self._last_monitor_tick = tick_start
            self._last_monitor_interval_ms = interval_ms
            if self._metrics is not None:
                self._metrics.observe("safety_monitor_interval_ms", interval_ms, unit="ms")

            try:
                self._supervision_step(tick_start)
            except Exception as exc:
                self.trigger_fault_stop("safety_monitor", f"Monitor exception (fail-closed): {exc}")

            elapsed = time.monotonic() - tick_start
            sleep_for = max(0.001, period - elapsed)
            self._stop_thread_event.wait(sleep_for)

    def _supervision_step(self, now: float) -> None:
        # 1. Hardware E-Stop has absolute highest priority
        if self._robot.is_hardware_estop_active():
            if self.state != SafetyState.ESTOP_LATCHED:
                self.trigger_estop("hardware_estop", "Hardware E-Stop activated", trigger_ts=now)
            return

        # 2. Poll sensors & arm telemetry
        sensors = self._robot.read_sensor_health()
        for h in sensors.values():
            self._world.update_sensor_health(h)

        arm = self._robot.read_arm_state()
        self._world.update_arm_state(arm)
        self._world.update_gripper_feedback(self._robot.read_gripper_feedback())
        obstacles = self._robot.read_obstacles()
        self._world.update_obstacles(obstacles)
        self._world.update_human(self._robot.read_human_state())

        if self._robot.is_online() and sensors.get("arm_controller") and sensors["arm_controller"].status == "online":
            self._watchdog.feed("arm_controller", arm.sampled_at)
        obs_health = sensors.get("obstacle_sensor")
        if obs_health is None or obs_health.status == "not_installed" or not obs_health.safety_critical:
            self._watchdog.unregister("obstacle_sensor")
        elif obs_health.status == "online":
            self._watchdog.feed("obstacle_sensor", now)

        # Already halted? Check if fault source cleared -> move to RECOVERY_REQUIRED
        with self._lock:
            cur = self._state

        if cur in (SafetyState.FAULT_STOP, SafetyState.ESTOP_LATCHED, SafetyState.RECOVERY_REQUIRED):
            if cur in (SafetyState.FAULT_STOP, SafetyState.ESTOP_LATCHED):
                if self._can_enter_recovery(sensors, obstacles, arm):
                    with self._lock:
                        self._transition_locked(
                            SafetyState.RECOVERY_REQUIRED,
                            "safety_monitor",
                            "Fault source cleared; explicit operator reset required before motion.",
                        )
            return

        # 3. Critical installed sensor offline or watchdog expiry -> FAULT_STOP
        offline = [sid for sid, h in sensors.items() if h.status == "offline" and h.safety_critical]
        if not self._robot.is_online() or offline:
            self.trigger_fault_stop(
                "sensor_monitor",
                f"Device/sensor offline: {offline or ['robot_adapter']}",
                trigger_ts=now,
            )
            return

        expired = self._watchdog.expired(now)
        if expired:
            names = ", ".join(f"{n}({age:.2f}s)" for n, age in expired)
            self.trigger_fault_stop("watchdog", f"Watchdog timeout: {names}", trigger_ts=now)
            return

        # 4. Collision torque (per-joint configurable thresholds + short debounce) & joint limit check
        with self._lock:
            in_teach = self._teach_mode
        torque_scale = 1.35 if in_teach else 1.0
        violation = self._find_collision_torque_violation(arm.joint_torques_nm, scale=torque_scale)
        if violation is not None:
            j_idx, abs_t, thresh = violation
            self._collision_over_ticks += 1
            req_ticks = max(1, int(self._config.safety.collision_torque_debounce_ticks))
            if self._collision_over_ticks >= req_ticks:
                self._collision_over_ticks = 0
                self.trigger_fault_stop(
                    "collision_detector",
                    f"Collision torque threshold exceeded on J{j_idx + 1} ({abs_t:.2f}Nm >= {thresh:.2f}Nm)",
                    trigger_ts=now,
                )
                return
        else:
            self._collision_over_ticks = 0

        limits = self._config.hardware.arm_limits
        # Allow a small live-encoder deadband (0.06 rad ≈ 3.4°) for resting zero sag (e.g. B601-DM J2/J3 at 0.0);
        # MotionGuard still strictly enforces commanded targets within [joint_min_rad, joint_max_rad].
        for idx, pos in enumerate(arm.joint_positions_rad):
            if pos < limits.joint_min_rad[idx] - 0.06 or pos > limits.joint_max_rad[idx] + 0.06:
                self.trigger_fault_stop(
                    "joint_limit_monitor",
                    f"Joint J{idx + 1} exceeded safe angle limit ({pos:.3f}rad)",
                    trigger_ts=now,
                )
                return

        # 5. Obstacle distance zone evaluation (skipped during intentional close-contact kinesthetic teaching)
        if not in_teach:
            min_obs = min((o.distance_m for o in obstacles), default=None)
            if min_obs is not None:
                if min_obs <= self._config.safety.obstacle_stop_distance_m:
                    self.trigger_fault_stop(
                        "obstacle_sensor",
                        f"Obstacle intruded STOP zone ({min_obs:.2f}m <= {self._config.safety.obstacle_stop_distance_m:.2f}m)",
                        trigger_ts=now,
                    )
                    return
                if min_obs <= self._config.safety.obstacle_warning_distance_m:
                    with self._lock:
                        if self._state in (SafetyState.SAFE_IDLE, SafetyState.SAFE_ACTIVE):
                            self._transition_locked(
                                SafetyState.WARNING,
                                "obstacle_sensor",
                                f"Obstacle in WARNING zone ({min_obs:.2f}m); speed scaled to {self._config.safety.warning_speed_scale:.2f}x",
                            )
                    return

        # 6. Return WARNING -> SAFE_ACTIVE/SAFE_IDLE when cleared
        with self._lock:
            if self._state == SafetyState.WARNING:
                target = SafetyState.SAFE_ACTIVE if (arm.is_moving or self._active_motion_count > 0) else SafetyState.SAFE_IDLE
                self._transition_locked(target, "obstacle_sensor", "Warning condition cleared")
            elif self._state == SafetyState.SAFE_ACTIVE and not arm.is_moving and self._active_motion_count == 0:
                self._transition_locked(SafetyState.SAFE_IDLE, "safety_monitor", "Arm stationary")

    def _joint_collision_threshold(self, idx: int) -> float:
        per_joint = self._config.safety.collision_torque_thresholds_nm
        if per_joint and idx < len(per_joint):
            return float(per_joint[idx])
        return float(self._config.safety.collision_torque_threshold_nm)

    def _effective_collision_thresholds(self) -> list[float]:
        dof = max(1, int(self._config.hardware.arm_limits.dof))
        return [round(self._joint_collision_threshold(i), 3) for i in range(dof)]

    def _find_collision_torque_violation(
        self, torques_nm: list[float], *, scale: float = 1.0
    ) -> tuple[int, float, float] | None:
        worst: tuple[int, float, float] | None = None
        worst_excess = 0.0
        for idx, raw_t in enumerate(torques_nm):
            abs_t = abs(float(raw_t))
            thresh = self._joint_collision_threshold(idx) * max(1.0, float(scale))
            if abs_t >= thresh:
                excess = abs_t - thresh
                if worst is None or excess > worst_excess:
                    worst = (idx, abs_t, thresh)
                    worst_excess = excess
        return worst

    def _can_enter_recovery(self, sensors: dict[str, Any], obstacles: list[Any], arm: Any) -> bool:
        if self._robot.is_hardware_estop_active():
            return False
        if not self._robot.is_online():
            return False
        if any(h.status == "offline" and h.safety_critical for h in sensors.values()):
            return False
        if any(o.distance_m <= self._config.safety.obstacle_stop_distance_m for o in obstacles):
            return False
        if self._find_collision_torque_violation(arm.joint_torques_nm) is not None:
            return False
        if not arm.controller_stopped:
            return False
        return True

    # --- Direct Bypass Stop & Preemption ---

    def trigger_estop(self, source: str, reason: str, *, trigger_ts: float | None = None) -> SafetyIncident:
        t0 = time.monotonic() if trigger_ts is None else trigger_ts
        with self._lock:
            return self._enter_estop_locked(source, reason, trigger_ts=t0)

    def trigger_fault_stop(self, source: str, reason: str, *, trigger_ts: float | None = None) -> SafetyIncident:
        t0 = time.monotonic() if trigger_ts is None else trigger_ts
        with self._lock:
            return self._enter_fault_locked(source, reason, trigger_ts=t0)

    def _enter_estop_locked(self, source: str, reason: str, *, trigger_ts: float) -> SafetyIncident:
        # 1. Direct hardware/adapter emergency stop (bypasses EventBus and TaskExecutor queues)
        stop_cmd_ts, stop_dist_mm = self._robot.emergency_stop(reason)
        arm_after = self._robot.read_arm_state()
        rest_ts = time.monotonic() if arm_after.controller_stopped else stop_cmd_ts

        cmd_ms = max(0.0, (stop_cmd_ts - trigger_ts) * 1000.0)
        rest_ms = max(cmd_ms, (rest_ts - trigger_ts) * 1000.0)
        self._last_stop_metrics = {
            "event_to_stop_cmd_ms": round(cmd_ms, 3),
            "event_to_rest_ms": round(rest_ms, 3),
            "stopping_distance_mm": round(stop_dist_mm, 3),
        }
        if self._metrics is not None:
            self._metrics.observe("safety_event_to_stop_cmd_ms", cmd_ms, unit="ms")
            self._metrics.observe("safety_event_to_rest_ms", rest_ms, unit="ms")
            self._metrics.observe("safety_stopping_distance_mm", stop_dist_mm, unit="mm")

        prev = self._state
        self._estop_latched = True
        self._teach_mode = False
        self._teach_mode_reason = ""
        self._fault_reason = reason
        self._motion_blocked = True
        self._motion_block_reason = f"E-STOP latched: {reason}"
        self._state = SafetyState.ESTOP_LATCHED
        self._state_reason = reason

        incident = SafetyIncident(
            previous_state=prev,
            new_state=SafetyState.ESTOP_LATCHED,
            severity="estop",
            source=source,
            reason=reason,
            event_to_stop_cmd_ms=round(cmd_ms, 3),
            event_to_rest_ms=round(rest_ms, 3),
            stopping_distance_mm=round(stop_dist_mm, 3),
        )
        self._incidents.append(incident)
        self._notify_preemption_locked(SafetyState.ESTOP_LATCHED, reason)
        self._event_bus.publish_threadsafe(
            "safety.estop",
            incident.model_dump(),
            source="safety_supervisor",
            priority=100,
        )
        logger.error("SAFETY ESTOP [%s]: %s (cmd=%.2fms, rest=%.2fms)", source, reason, cmd_ms, rest_ms)
        return incident

    def _enter_fault_locked(self, source: str, reason: str, *, trigger_ts: float) -> SafetyIncident:
        stop_cmd_ts, stop_dist_mm = self._robot.emergency_stop(reason)
        arm_after = self._robot.read_arm_state()
        rest_ts = time.monotonic() if arm_after.controller_stopped else stop_cmd_ts

        cmd_ms = max(0.0, (stop_cmd_ts - trigger_ts) * 1000.0)
        rest_ms = max(cmd_ms, (rest_ts - trigger_ts) * 1000.0)
        self._last_stop_metrics = {
            "event_to_stop_cmd_ms": round(cmd_ms, 3),
            "event_to_rest_ms": round(rest_ms, 3),
            "stopping_distance_mm": round(stop_dist_mm, 3),
        }
        if self._metrics is not None:
            self._metrics.observe("safety_event_to_stop_cmd_ms", cmd_ms, unit="ms")
            self._metrics.observe("safety_event_to_rest_ms", rest_ms, unit="ms")

        prev = self._state
        self._fault_reason = reason
        self._teach_mode = False
        self._teach_mode_reason = ""
        self._motion_blocked = True
        self._motion_block_reason = f"FAULT_STOP: {reason}"
        self._state = SafetyState.FAULT_STOP
        self._state_reason = reason

        incident = SafetyIncident(
            previous_state=prev,
            new_state=SafetyState.FAULT_STOP,
            severity="fault",
            source=source,
            reason=reason,
            event_to_stop_cmd_ms=round(cmd_ms, 3),
            event_to_rest_ms=round(rest_ms, 3),
            stopping_distance_mm=round(stop_dist_mm, 3),
        )
        self._incidents.append(incident)
        self._notify_preemption_locked(SafetyState.FAULT_STOP, reason)
        self._event_bus.publish_threadsafe(
            "safety.fault_stop",
            incident.model_dump(),
            source="safety_supervisor",
            priority=100,
        )
        logger.error("SAFETY FAULT_STOP [%s]: %s (cmd=%.2fms)", source, reason, cmd_ms)
        return incident

    def _notify_preemption_locked(self, new_state: SafetyState, reason: str) -> None:
        callbacks = list(self._preemption_callbacks)
        for cb in callbacks:
            try:
                cb(new_state, reason)
            except Exception as exc:
                logger.warning("Preemption callback error: %s", exc)

    def _transition_locked(self, new_state: SafetyState, source: str, reason: str) -> None:
        prev = self._state
        if prev == new_state:
            return
        self._state = new_state
        self._state_reason = reason
        severity = "warning" if new_state == SafetyState.WARNING else "info"
        incident = SafetyIncident(
            previous_state=prev,
            new_state=new_state,
            severity=severity,
            source=source,
            reason=reason,
        )
        self._incidents.append(incident)
        self._event_bus.publish_threadsafe(
            "safety.state_changed",
            incident.model_dump(),
            source="safety_supervisor",
            priority=95,
        )

    # --- Recovery Reset (Explicit Human Authorization Required) ---

    def reset_safety(self, *, operator: str = "user", reason: str = "manual_reset") -> tuple[bool, str]:
        """Explicitly reset from FAULT_STOP / ESTOP_LATCHED / RECOVERY_REQUIRED -> SELF_CHECK -> SAFE_IDLE.
        Never auto-resumes any previously interrupted motion or task.
        """
        with self._lock:
            if self._state in (SafetyState.SAFE_IDLE, SafetyState.SAFE_ACTIVE):
                return True, f"Safety already in {self._state}."

        if self._robot.is_hardware_estop_active():
            return False, "Hardware E-Stop is still engaged; physically release E-Stop first."

        sensors = self._robot.read_sensor_health()
        obstacles = self._robot.read_obstacles()
        arm = self._robot.read_arm_state()
        if not self._robot.is_online():
            return False, "Robot adapter is offline; reconnect before reset."
        if any(h.status == "offline" and h.safety_critical for h in sensors.values()):
            offline = [sid for sid, h in sensors.items() if h.status == "offline" and h.safety_critical]
            return False, f"Cannot reset while sensor(s) offline: {offline}"
        if any(o.distance_m <= self._config.safety.obstacle_stop_distance_m for o in obstacles):
            return False, "Cannot reset while obstacle remains inside STOP zone."
        violation = self._find_collision_torque_violation(arm.joint_torques_nm)
        if violation is not None:
            j_idx, abs_t, thresh = violation
            return (
                False,
                f"Cannot reset while collision torque remains above threshold on J{j_idx + 1} "
                f"({abs_t:.2f}Nm >= {thresh:.2f}Nm).",
            )

        try:
            self._robot.clear_estop_latch()
        except Exception as exc:
            return False, str(exc)

        with self._lock:
            self._collision_over_ticks = 0
            self._transition_locked(
                SafetyState.RECOVERY_REQUIRED,
                operator,
                f"Operator {operator} initiated safety reset ({reason})",
            )

        ok = self._run_self_check(source=f"reset:{operator}")
        if not ok:
            return False, f"Safety self-check failed after reset: {self._fault_reason}"
        return True, "Safety reset complete; state is SAFE_IDLE (no prior motion auto-resumed)."

    # --- Post-Cancel Settling Confirmation ---

    def wait_until_settled(
        self,
        stop_requested_monotonic: float,
        *,
        timeout_sec: float | None = None,
    ) -> SettlingResult:
        """Confirm controller stopped AND joint velocities stay <= threshold for hold_duration
        using fresh samples taken AFTER stop_requested_monotonic.
        On timeout or stale/lost feedback -> FAULT_STOP while keeping motion blocked!
        """
        cfg = self._config.hardware.settling
        deadline = stop_requested_monotonic + (
            cfg.confirm_timeout_sec if timeout_sec is None else timeout_sec
        )
        vel_limit = cfg.velocity_threshold_rad_s
        hold_req = cfg.hold_duration_sec
        sensor_ttl = self._config.safety.sensor_ttl_sec

        below_since: float | None = None
        last_max_vel = 0.0

        while True:
            now = time.monotonic()
            if not self._robot.is_online():
                self.trigger_fault_stop(
                    "settling_confirm",
                    "Communication lost during post-cancel settling confirmation",
                    trigger_ts=now,
                )
                return SettlingResult(
                    settled=False,
                    reason="Communication lost during settling confirmation; entered FAULT_STOP.",
                    elapsed_ms=round((now - stop_requested_monotonic) * 1000.0, 3),
                    last_max_joint_vel_rad_s=last_max_vel,
                    fault_triggered=True,
                )

            arm = self._robot.read_arm_state()
            self._world.update_arm_state(arm)
            feedback_age = now - arm.sampled_at
            sample_after_stop = arm.sampled_at >= stop_requested_monotonic
            last_max_vel = max((abs(v) for v in arm.joint_velocities_rad_s), default=0.0)

            if feedback_age > sensor_ttl:
                self.trigger_fault_stop(
                    "settling_confirm",
                    f"Arm feedback stale ({feedback_age:.2f}s) during settling confirmation",
                    trigger_ts=now,
                )
                return SettlingResult(
                    settled=False,
                    reason="Stale arm feedback during settling confirmation; entered FAULT_STOP.",
                    elapsed_ms=round((now - stop_requested_monotonic) * 1000.0, 3),
                    last_max_joint_vel_rad_s=last_max_vel,
                    fault_triggered=True,
                )

            if sample_after_stop and arm.controller_stopped and last_max_vel <= vel_limit:
                if below_since is None:
                    below_since = now
                elif (now - below_since) >= hold_req:
                    return SettlingResult(
                        settled=True,
                        reason="Controller stopped and joint velocity remained within settling threshold.",
                        elapsed_ms=round((now - stop_requested_monotonic) * 1000.0, 3),
                        last_max_joint_vel_rad_s=last_max_vel,
                        fault_triggered=False,
                    )
            else:
                below_since = None

            if now >= deadline:
                self.trigger_fault_stop(
                    "settling_confirm",
                    f"Settling confirmation timed out (max_vel={last_max_vel:.3f}rad/s, stopped={arm.controller_stopped})",
                    trigger_ts=now,
                )
                return SettlingResult(
                    settled=False,
                    reason="Settling confirmation timed out; entered FAULT_STOP and kept motion locked.",
                    elapsed_ms=round((now - stop_requested_monotonic) * 1000.0, 3),
                    last_max_joint_vel_rad_s=last_max_vel,
                    fault_triggered=True,
                )

            time.sleep(0.01)

    # --- Guarded Motion Gate ---

    def validate_motion(self, cmd: MotionCommand) -> SafetyVerdict:
        with self._lock:
            state = self._state
            blocked = self._motion_blocked
            block_reason = self._motion_block_reason
            in_teach = self._teach_mode
            hb_age = time.monotonic() - self._last_monitor_tick
        world = self._world.motion_guard_snapshot()
        return self._guard.validate(
            cmd,
            safety_state=state,
            world=world,
            monitor_heartbeat_age_sec=hb_age,
            motion_blocked=blocked,
            motion_block_reason=block_reason,
            is_simulation=self._robot.is_simulation,
            teach_mode=in_teach,
        )

    def execute_guarded_motion(
        self,
        cmd: MotionCommand,
        dispatch_fn: Callable[[float], MotionResult],
    ) -> tuple[SafetyVerdict, MotionResult | None]:
        """Atomically validate via MotionGuard and execute a robot motion primitive."""
        is_track_step = cmd.command_type == MotionCommandType.TRACK_STEP
        with self._motion_exec_lock:
            verdict = self.validate_motion(cmd)
            if not verdict.allowed:
                return verdict, None

            with self._lock:
                self._active_motion_count += 1
                if self._state == SafetyState.SAFE_IDLE:
                    self._transition_locked(
                        SafetyState.SAFE_ACTIVE, "motion_guard", f"Executing {cmd.command_type}"
                    )

            try:
                result = dispatch_fn(verdict.effective_speed_scale)
                # Refresh arm & gripper telemetry immediately after dispatch returns;
                # for 100 Hz streaming TRACK_STEP, throttle redundant world-store writes to ~20 Hz
                # (the 60 Hz supervision loop + skill loop already keep telemetry fresh).
                now = time.monotonic()
                if not is_track_step:
                    self._world.update_arm_state(self._robot.read_arm_state())
                    self._world.update_gripper_feedback(self._robot.read_gripper_feedback())
                elif (now - self._last_track_world_sync_at) >= 0.05:
                    self._last_track_world_sync_at = now
                    self._world.update_arm_state(self._robot.read_arm_state())
                return verdict, result
            finally:
                with self._lock:
                    self._active_motion_count = max(0, self._active_motion_count - 1)
                    if (
                        not is_track_step
                        and self._active_motion_count == 0
                        and self._state == SafetyState.SAFE_ACTIVE
                    ):
                        arm = self._robot.read_arm_state()
                        if arm.controller_stopped and not arm.is_moving:
                            self._transition_locked(SafetyState.SAFE_IDLE, "motion_guard", "Motion finished")

    # --- Status Snapshot ---

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self._state.value,
                "reason": self._state_reason,
                "estop_latched": self._estop_latched,
                "motion_blocked": self.is_motion_blocked,
                "motion_block_reason": self._motion_block_reason,
                "teach_mode": self._teach_mode,
                "teach_mode_reason": self._teach_mode_reason,
                "hardware_estop_active": self._robot.is_hardware_estop_active(),
                "monitor_hz_target": self._config.safety.monitor_hz,
                "last_monitor_interval_ms": round(self._last_monitor_interval_ms, 3),
                "monitor_heartbeat_age_ms": round((time.monotonic() - self._last_monitor_tick) * 1000.0, 3),
                "last_stop_metrics": dict(self._last_stop_metrics),
                "collision_torque_thresholds_nm": self._effective_collision_thresholds(),
                "collision_torque_debounce_ticks": max(1, int(self._config.safety.collision_torque_debounce_ticks)),
                "watchdog_ages_sec": self._watchdog.snapshot(),
                "layer1_safety_record": self._config.hardware.layer1_safety_record.model_dump(),
                "simulation_mode": self._robot.is_simulation,
                "recent_incidents": [i.model_dump() for i in list(self._incidents)[-20:]],
            }

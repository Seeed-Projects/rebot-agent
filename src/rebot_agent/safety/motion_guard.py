"""Synchronous MotionGuard enforcing workspace, joint, payload, calibration,
human clearance, and Layer-1 verification gates on every motion command.
"""

from __future__ import annotations

import math
import time

from rebot_agent.core.config import AppConfig
from rebot_agent.hardware.base import MotionCommand, MotionCommandType
from rebot_agent.safety.states import SafetyState, SafetyVerdict
from rebot_agent.world.models import WorldSnapshot


class MotionGuard:
    """Fail-closed synchronous motion gatekeeper."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    @staticmethod
    def _transform_local_point(
        px: float,
        py: float,
        pz: float,
        roll: float,
        pitch: float,
        yaw: float,
        lx: float,
        ly: float,
        lz: float,
    ) -> tuple[float, float, float]:
        """Pure-math SE(3) local-to-base transform (zero external imports for Hard Invariant #1)."""
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        r00 = cy * cp
        r01 = cy * sp * sr - sy * cr
        r02 = cy * sp * cr + sy * sr
        r10 = sy * cp
        r11 = sy * sp * sr + cy * cr
        r12 = sy * sp * cr - cy * sr
        r20 = -sp
        r21 = cp * sr
        r22 = cp * cr
        return (
            px + r00 * lx + r01 * ly + r02 * lz,
            py + r10 * lx + r11 * ly + r12 * lz,
            pz + r20 * lx + r21 * ly + r22 * lz,
        )

    def _has_wrist_camera_installed(self, cmd: MotionCommand) -> bool:
        meta = cmd.metadata or {}
        if "wrist_camera_mounted" in meta and meta["wrist_camera_mounted"] is not None:
            return bool(meta["wrist_camera_mounted"])
        for periph in self._config.hardware.peripherals or []:
            if not periph.installed or periph.kind != "camera":
                continue
            caps = set(periph.capabilities or [])
            mount = str((periph.metadata or {}).get("mount") or (periph.metadata or {}).get("mount_mode") or "").lower()
            if "wrist_camera" in caps or mount in ("wrist", "eye_in_hand", "hand"):
                return True
        return False

    def _validate_ee_envelope(
        self,
        cmd: MotionCommand,
        *,
        safety_state: SafetyState,
    ) -> SafetyVerdict | None:
        """Verify tilted gripper fingers, palm, and wrist camera bracket do not smash into the desk."""
        scfg = self._config.safety
        if not scfg.check_ee_envelope or cmd.target_pose is None:
            return None
        pose = cmd.target_pose
        meta = cmd.metadata or {}
        req_ori = bool(meta.get("require_orientation", False))
        has_rpy = abs(pose.roll) > 1e-4 or abs(pose.pitch) > 1e-4 or abs(pose.yaw) > 1e-4
        if not (req_ori or has_rpy):
            return None

        allow_grasp_floor = (
            meta.get("allow_grasp_floor_z") is True
            and meta.get("source") in ("rgbd_grasp", "rgbd_place", "calibrated_rgb_grasp")
        )
        finger_floor_z = 0.0 if allow_grasp_floor else float(scfg.ee_envelope_floor_margin_m)
        hw = float(scfg.ee_finger_half_width_m)

        # 1. Left & right finger tips in end_link `(0, +-hw, 0)`
        for side_label, ly in (("left_finger", hw), ("right_finger", -hw)):
            fx, fy, fz = self._transform_local_point(
                pose.x, pose.y, pose.z, pose.roll, pose.pitch, pose.yaw, 0.0, ly, 0.0
            )
            if fz < finger_floor_z - 1e-4:
                return SafetyVerdict(
                    allowed=False,
                    state=safety_state,
                    reason=(
                        f"6-DoF envelope violation: {side_label} tip z={fz:.3f}m dips below "
                        f"desk clearance {finger_floor_z:.3f}m."
                    ),
                )
            if req_ori:
                for zone in self._config.workspace.keep_out_zones:
                    if zone.contains(fx, fy, fz):
                        return SafetyVerdict(
                            allowed=False,
                            state=safety_state,
                            reason=(
                                f"6-DoF envelope violation: {side_label} tip intrudes keep-out "
                                f"zone '{zone.zone_id}' ({zone.label})."
                            ),
                        )

        # 2. Gripper palm body `(-0.115, 0, 0)` must clear desk floor
        palm_off = scfg.ee_palm_offset_m or [-0.115, 0.0, 0.0]
        _, _, palm_z = self._transform_local_point(
            pose.x,
            pose.y,
            pose.z,
            pose.roll,
            pose.pitch,
            pose.yaw,
            float(palm_off[0]),
            float(palm_off[1]),
            float(palm_off[2]),
        )
        if palm_z < 0.015:
            return SafetyVerdict(
                allowed=False,
                state=safety_state,
                reason=(
                    f"6-DoF envelope violation: gripper palm z={palm_z:.3f}m dips below "
                    "minimum 0.015m desk floor clearance."
                ),
            )

        # 3. Asymmetric wrist camera bracket `(-0.122, 0, +0.095)` must clear desk when mounted
        if self._has_wrist_camera_installed(cmd):
            cam_off = scfg.ee_wrist_camera_offset_m or [-0.122, 0.0, 0.095]
            cam_rad = float(scfg.ee_wrist_camera_radius_m)
            _, _, cam_z = self._transform_local_point(
                pose.x,
                pose.y,
                pose.z,
                pose.roll,
                pose.pitch,
                pose.yaw,
                float(cam_off[0]),
                float(cam_off[1]),
                float(cam_off[2]),
            )
            if (cam_z - cam_rad) < 0.010:
                return SafetyVerdict(
                    allowed=False,
                    state=safety_state,
                    reason=(
                        f"6-DoF envelope violation: wrist camera bracket bottom z={cam_z - cam_rad:.3f}m "
                        "would collide with desk surface (keep +Z_end camera side facing upward)."
                    ),
                )
        return None

    def validate(
        self,
        cmd: MotionCommand,
        *,
        safety_state: SafetyState,
        world: WorldSnapshot,
        monitor_heartbeat_age_sec: float,
        motion_blocked: bool,
        motion_block_reason: str = "",
        is_simulation: bool = True,
        teach_mode: bool = False,
    ) -> SafetyVerdict:
        # 1. Fail-closed on unknown/fault/estop/booting state
        if safety_state not in (SafetyState.SAFE_IDLE, SafetyState.SAFE_ACTIVE, SafetyState.WARNING):
            return SafetyVerdict(
                allowed=False,
                state=safety_state,
                reason=f"Safety state '{safety_state}' prohibits motion (fail-closed).",
            )

        # 2. Explicit motion block (e.g. during CANCELLING settling confirmation)
        if motion_blocked:
            return SafetyVerdict(
                allowed=False,
                state=safety_state,
                reason=motion_block_reason or "Motion resource is blocked pending settling/recovery.",
            )

        # 2.5 Kinesthetic teaching mode gate: block ALL autonomous arm motion; allow explicit teach gripper toggle
        if teach_mode:
            allow_teach_gripper = (
                cmd.command_type == MotionCommandType.SET_GRIPPER
                and bool((cmd.metadata or {}).get("allow_in_teach_mode", False))
            )
            if not allow_teach_gripper:
                return SafetyVerdict(
                    allowed=False,
                    state=safety_state,
                    reason=(
                        "Robot is in kinesthetic teaching mode; autonomous arm motion is blocked "
                        "until teaching finishes or is cancelled."
                    ),
                )

        # 3. Safety monitor liveness check
        if monitor_heartbeat_age_sec > self._config.safety.watchdog_timeout_sec:
            return SafetyVerdict(
                allowed=False,
                state=safety_state,
                reason=f"SafetySupervisor heartbeat stale ({monitor_heartbeat_age_sec:.2f}s); motion blocked.",
            )

        # 4. Layer-1 physical hardware gate
        hw = self._config.hardware
        if not is_simulation and hw.simulation_only_unless_layer1_verified:
            if not hw.layer1_safety_record.verified:
                return SafetyVerdict(
                    allowed=False,
                    state=safety_state,
                    reason=(
                        f"Layer-1 safety record for {hw.model_name} is unverified; "
                        "physical motion is blocked (simulation only)."
                    ),
                )

        # 5. Arm feedback freshness check
        now = time.monotonic()
        if (now - world.arm.sampled_at) > max(self._config.safety.sensor_ttl_sec, 1.5):
            return SafetyVerdict(
                allowed=False,
                state=safety_state,
                reason="Arm telemetry is stale; motion blocked (fail-closed).",
            )

        # 6. Calibration check when targeting perceived poses (supports per-camera active calibrations)
        if cmd.requires_calibration_check or (
            cmd.target_pose is not None and cmd.target_pose.source == "rgbd_camera"
        ):
            valid_versions: set[str] = set()
            if world.calibration_valid and world.calibration_version:
                valid_versions.add(world.calibration_version)
            for cal_t in (world.calibrations or {}).values():
                if isinstance(cal_t, dict):
                    c_valid = bool(cal_t.get("valid"))
                    c_ver = str(cal_t.get("version") or "")
                else:
                    c_valid = bool(getattr(cal_t, "valid", False))
                    c_ver = str(getattr(cal_t, "version", "") or "")
                if c_valid and c_ver:
                    valid_versions.add(c_ver)
            if not valid_versions:
                return SafetyVerdict(
                    allowed=False,
                    state=safety_state,
                    reason="Camera-to-base calibration is invalid; motion blocked.",
                )
            if (
                cmd.target_pose is not None
                and cmd.target_pose.calibration_version not in valid_versions
            ):
                active_desc = (
                    world.calibration_version
                    if len(valid_versions) <= 1
                    else ", ".join(sorted(valid_versions))
                )
                return SafetyVerdict(
                    allowed=False,
                    state=safety_state,
                    reason=(
                        f"Calibration version mismatch: target has '{cmd.target_pose.calibration_version}', "
                        f"world active is '{active_desc}'."
                    ),
                )

        # 7. Payload check
        limits = hw.arm_limits
        if cmd.estimated_payload_kg > limits.rated_payload_kg:
            return SafetyVerdict(
                allowed=False,
                state=safety_state,
                reason=(
                    f"Estimated payload {cmd.estimated_payload_kg:.2f}kg exceeds "
                    f"{hw.model_name} rated limit {limits.rated_payload_kg:.2f}kg."
                ),
            )

        # 8. Target pose workspace, reach, and keep-out zone checks
        if cmd.target_pose is not None:
            pose = cmd.target_pose
            if pose.unit != "m":
                return SafetyVerdict(
                    allowed=False,
                    state=safety_state,
                    reason=f"Invalid pose unit '{pose.unit}'; expected 'm'.",
                )
            if pose.frame_id != self._config.workspace.frame_id:
                return SafetyVerdict(
                    allowed=False,
                    state=safety_state,
                    reason=f"Target pose frame '{pose.frame_id}' must be transformed to '{self._config.workspace.frame_id}'.",
                )
            reach = math.sqrt(pose.x**2 + pose.y**2 + pose.z**2)
            if reach > limits.max_reach_m:
                return SafetyVerdict(
                    allowed=False,
                    state=safety_state,
                    reason=f"Target reach {reach:.3f}m exceeds B601 max reach {limits.max_reach_m:.3f}m.",
                )
            bounds = self._config.workspace.safe_workspace_bounds
            eff_z_min = float(bounds.z_min)
            if (
                cmd.metadata.get("allow_grasp_floor_z") is True
                and cmd.metadata.get("source") in ("rgbd_grasp", "rgbd_place", "calibrated_rgb_grasp")
            ):
                eff_z_min = min(eff_z_min, max(0.0, float(self._config.grasp.rgbd.floor_z_m)))
            in_bounds = (
                bounds.x_min <= pose.x <= bounds.x_max
                and bounds.y_min <= pose.y <= bounds.y_max
                and eff_z_min <= pose.z <= bounds.z_max
            )
            if not in_bounds:
                return SafetyVerdict(
                    allowed=False,
                    state=safety_state,
                    reason=(
                        f"Target pose ({pose.x:.3f}, {pose.y:.3f}, {pose.z:.3f}) "
                        "is outside calibrated desktop safe workspace bounds."
                    ),
                )
            for zone in self._config.workspace.keep_out_zones:
                if zone.contains(pose.x, pose.y, pose.z):
                    return SafetyVerdict(
                        allowed=False,
                        state=safety_state,
                        reason=f"Target pose intrudes keep-out zone '{zone.zone_id}' ({zone.label}).",
                    )
            env_verdict = self._validate_ee_envelope(cmd, safety_state=safety_state)
            if env_verdict is not None:
                return env_verdict

        # 9. Joint angle limits check
        if cmd.target_joints_rad is not None:
            if len(cmd.target_joints_rad) != limits.dof:
                return SafetyVerdict(
                    allowed=False,
                    state=safety_state,
                    reason=f"Expected {limits.dof} joint values, got {len(cmd.target_joints_rad)}.",
                )
            for idx, angle in enumerate(cmd.target_joints_rad):
                if not (limits.joint_min_rad[idx] <= angle <= limits.joint_max_rad[idx]):
                    return SafetyVerdict(
                        allowed=False,
                        state=safety_state,
                        reason=(
                            f"Joint J{idx + 1} target {angle:.3f}rad outside limits "
                            f"[{limits.joint_min_rad[idx]}, {limits.joint_max_rad[idx]}]."
                        ),
                    )

        # 9.5 Gripper torque safety ceiling check
        if cmd.gripper_max_torque_nm is not None:
            raw_ceil = (self._config.hardware.transport or {}).get("gripper_max_safe_torque_nm", 2.20)
            max_safe_grip = max(0.15, float(raw_ceil))
            req_torque = float(cmd.gripper_max_torque_nm)
            if not math.isfinite(req_torque) or not 0.10 <= req_torque <= max_safe_grip:
                return SafetyVerdict(
                    allowed=False,
                    state=safety_state,
                    reason=(
                        f"Gripper max torque {req_torque:.2f}Nm outside safe range "
                        f"[0.10, {max_safe_grip:.2f}]Nm."
                    ),
                )

        # 10. Human minimum safety clearance check (skip for pure gripper open)
        if (
            cmd.command_type != MotionCommandType.SET_GRIPPER
            and world.human.detected
            and world.human.min_distance_m is not None
            and world.human.min_distance_m < self._config.safety.human_min_distance_m
        ):
            return SafetyVerdict(
                allowed=False,
                state=safety_state,
                reason=(
                    f"Human clearance {world.human.min_distance_m:.2f}m below minimum "
                    f"safe distance {self._config.safety.human_min_distance_m:.2f}m."
                ),
            )

        # 11. Effective speed scaling under WARNING state
        effective_speed = max(0.05, min(1.0, cmd.speed_scale))
        if safety_state == SafetyState.WARNING:
            effective_speed = min(effective_speed, self._config.safety.warning_speed_scale)

        requires_confirm = cmd.estimated_payload_kg >= self._config.safety.high_risk_payload_kg
        return SafetyVerdict(
            allowed=True,
            state=safety_state,
            reason="OK",
            effective_speed_scale=effective_speed,
            requires_user_confirmation=requires_confirm,
        )

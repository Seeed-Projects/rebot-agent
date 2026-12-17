"""3-channel IBVS visual servoing controller with dynamic voice-driven framing,
exact optical-axis jog + auto re-anchoring, and hardware-proven safety guardrails.

Extracted & enhanced from `/data/rebot_ws/camera_holder/backend/src/rebot_trackcam/control/ibvs.py`
and `control/safety.py`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from rebot_agent.vision.kinematics import ArmTrackingProfile, CameraIntrinsics, URDFKinematicChain
from rebot_agent.vision.models import OpticalJogState, TrackingFramingTarget


def deadband(x: float, threshold: float) -> float:
    if abs(x) <= threshold:
        return 0.0
    return x - math.copysign(threshold, x)


class AlphaBetaFilter:
    """Constant-velocity alpha-beta estimator for a single scalar error channel."""

    def __init__(self, alpha: float = 0.40, beta: float = 0.04) -> None:
        self.alpha = alpha
        self.beta = beta
        self.x = 0.0
        self.v = 0.0
        self.initialized = False

    def reset(self) -> None:
        self.x = 0.0
        self.v = 0.0
        self.initialized = False

    def zero_velocity(self) -> None:
        self.v = 0.0

    def configure(self, alpha: float, beta: float) -> None:
        self.alpha = alpha
        self.beta = beta

    def update(self, z: float, dt: float) -> None:
        if not self.initialized or dt <= 1e-5:
            self.x = z
            self.v = 0.0
            self.initialized = True
            return
        x_pred = self.x + self.v * dt
        residual = z - x_pred
        self.x = x_pred + self.alpha * residual
        self.v = self.v + (self.beta / dt) * residual


@dataclass
class IBVSParams:
    distance_keeping: bool = True
    k_yaw: float = 0.90
    k_pitch: float = 0.90
    k_scale: float = 0.45
    pred_s: float = 0.0
    ab_alpha: float = 0.40
    ab_beta: float = 0.04
    ff_gain: float = 0.0
    z_nom_m: float = 1.2
    deadband_deg: float = 1.0
    deadband_scale: float = 0.04
    cmd_tau_s: float = 0.14
    dls_lambda: float = 0.10
    nullspace_gain: float = 0.15
    nullspace_free_j1: bool = True
    integrator_leak_hz: float = 0.5

    @classmethod
    def for_speed_scale(
        cls,
        speed_scale: float,
        *,
        distance_keeping: bool = True,
    ) -> IBVSParams:
        """Build speed-scheduled IBVS parameters matching camera_holder's verified 3-tier presets.

        At `speed_scale=0.30` (default bring-up), matches exact conservative defaults
        (`k_yaw=0.90, k_pitch=0.90, k_scale=0.45, ff_gain=0.0, pred_s=0.0, cmd_tau_s=0.14`).
        Raising `speed_scale` smoothly increases gains, enables velocity feedforward & prediction,
        and shortens `cmd_tau_s` (at 0.55: k=1.30/ff=0.20/pred=0.01/tau=0.10; at 1.0: k=2.0/ff=0.45/pred=0.02/tau=0.07).
        """
        s = float(np.clip(speed_scale, 0.05, 1.0))
        knots = (0.10, 0.30, 0.55, 1.00)
        k_ang = float(np.interp(s, knots, (0.65, 0.90, 1.30, 2.00)))
        k_sc = float(np.interp(s, knots, (0.35, 0.45, 0.60, 0.80)))
        ff = float(np.interp(s, knots, (0.00, 0.00, 0.20, 0.45)))
        pred = float(np.interp(s, knots, (0.00, 0.00, 0.01, 0.02)))
        tau = float(np.interp(s, knots, (0.16, 0.14, 0.10, 0.07)))
        return cls(
            distance_keeping=bool(distance_keeping),
            k_yaw=round(k_ang, 3),
            k_pitch=round(k_ang, 3),
            k_scale=round(k_sc, 3),
            pred_s=round(pred, 4),
            ff_gain=round(ff, 3),
            cmd_tau_s=round(tau, 4),
        )


@dataclass
class IBVSOutput:
    qdot_full: np.ndarray
    e_u: float
    e_v: float
    e_s: float
    task_vec: np.ndarray
    jog_completed: bool = False


class IBVSServoController:
    """3-channel IBVS controller supporting 4/5-axis coordination, live framing adjustment,
    and exact optical-axis forward/backward jog with automatic scale re-anchoring.
    """

    def __init__(
        self,
        kinematics: URDFKinematicChain,
        params: IBVSParams | None = None,
        *,
        ready_pose: Sequence[float],
        servo_joint_indices: Sequence[int] = (0, 1, 2, 3, 4),
    ) -> None:
        self.kin = kinematics
        self.params = params or IBVSParams()
        self.ready_pose = np.asarray(ready_pose, dtype=np.float64).reshape(6)
        self.servo_joints = tuple(int(i) for i in servo_joint_indices)

        self.ab_u = AlphaBetaFilter(self.params.ab_alpha, self.params.ab_beta)
        self.ab_v = AlphaBetaFilter(self.params.ab_alpha, self.params.ab_beta)
        self.ab_s = AlphaBetaFilter(self.params.ab_alpha, self.params.ab_beta)

        self.u_ref_norm: float = 0.5
        self.v_ref_norm: float = 0.5
        self.h_ref_norm: float = 0.25

        self._q_last_meas: np.ndarray | None = None
        self._qd_meas_filt: np.ndarray = np.zeros(len(self.servo_joints), dtype=np.float64)
        self._qdot_cmd_filt: np.ndarray = np.zeros(len(self.servo_joints), dtype=np.float64)
        self._ff_beta_u: float = 0.0
        self._ff_beta_v: float = 0.0
        self._ff_z_dot: float = 0.0

        # Active optical-axis physical jog (e.g., "离我太远了，过来5cm")
        self._jog_active: bool = False
        self._jog_start_pos: np.ndarray | None = None
        self._jog_axis: np.ndarray | None = None
        self._jog_requested_m: float = 0.0
        self._jog_traveled_m: float = 0.0
        self._jog_started_at: float = 0.0
        self._jog_reanchor: bool = True

    def framing_snapshot(self) -> TrackingFramingTarget:
        return TrackingFramingTarget(
            u_ref_norm=round(self.u_ref_norm, 4),
            v_ref_norm=round(self.v_ref_norm, 4),
            h_ref_norm=round(self.h_ref_norm, 4),
        )

    def optical_jog_snapshot(self) -> OpticalJogState:
        rem = (self._jog_requested_m - self._jog_traveled_m) if self._jog_active else 0.0
        return OpticalJogState(
            active=self._jog_active,
            requested_forward_m=round(self._jog_requested_m, 4),
            traveled_forward_m=round(self._jog_traveled_m, 4),
            remaining_forward_m=round(rem, 4),
            reanchor_on_complete=self._jog_reanchor,
        )

    def reset_filters(self) -> None:
        self.ab_u.reset()
        self.ab_v.reset()
        self.ab_s.reset()
        self._q_last_meas = None
        self._qd_meas_filt = np.zeros(len(self.servo_joints), dtype=np.float64)
        self._qdot_cmd_filt = np.zeros(len(self.servo_joints), dtype=np.float64)
        self._ff_beta_u = 0.0
        self._ff_beta_v = 0.0
        self._ff_z_dot = 0.0

    def apply_speed_scale(self, speed_scale: float) -> IBVSParams:
        """Live-update IBVS gains, feedforward, prediction, and smoothing tau for a new speed tier."""
        scheduled = IBVSParams.for_speed_scale(
            speed_scale, distance_keeping=self.params.distance_keeping
        )
        self.params.k_yaw = scheduled.k_yaw
        self.params.k_pitch = scheduled.k_pitch
        self.params.k_scale = scheduled.k_scale
        self.params.pred_s = scheduled.pred_s
        self.params.ff_gain = scheduled.ff_gain
        self.params.cmd_tau_s = scheduled.cmd_tau_s
        if self.params.ff_gain <= 1e-4:
            self._ff_beta_u = 0.0
            self._ff_beta_v = 0.0
            self._ff_z_dot = 0.0
        return self.params

    def set_reference(
        self,
        bbox_norm: Sequence[float],
        *,
        anchor_uv: tuple[float, float] = (0.5, 0.5),
        target_height_ratio: float | None = None,
    ) -> None:
        """Lock desired target framing anchor and height ratio from normalized xyxy bbox."""
        _, y1, _, y2 = [float(v) for v in bbox_norm]
        init_h = max(y2 - y1, 0.03)
        h_val = init_h if target_height_ratio is None else float(target_height_ratio)
        self.u_ref_norm = float(np.clip(anchor_uv[0], 0.15, 0.85))
        self.v_ref_norm = float(np.clip(anchor_uv[1], 0.15, 0.85))
        self.h_ref_norm = float(np.clip(h_val, 0.08, 0.80))
        self._jog_active = False
        self.reset_filters()

    def adjust_framing(
        self,
        *,
        target_u: float | None = None,
        target_v: float | None = None,
        delta_u: float = 0.0,
        delta_v: float = 0.0,
        target_height_ratio: float | None = None,
        scale_factor: float | None = None,
        reset_framing: bool = False,
    ) -> TrackingFramingTarget:
        """Update desired framing position/size live without breaking tracking continuity."""
        if reset_framing:
            self.u_ref_norm = 0.5
            self.v_ref_norm = 0.5
            self.ab_u.zero_velocity()
            self.ab_v.zero_velocity()
        if target_u is not None:
            self.u_ref_norm = float(np.clip(target_u, 0.15, 0.85))
            self.ab_u.zero_velocity()
        elif abs(delta_u) > 1e-5:
            self.u_ref_norm = float(np.clip(self.u_ref_norm + delta_u, 0.15, 0.85))
            self.ab_u.zero_velocity()

        if target_v is not None:
            self.v_ref_norm = float(np.clip(target_v, 0.15, 0.85))
            self.ab_v.zero_velocity()
        elif abs(delta_v) > 1e-5:
            self.v_ref_norm = float(np.clip(self.v_ref_norm + delta_v, 0.15, 0.85))
            self.ab_v.zero_velocity()

        if target_height_ratio is not None:
            self.h_ref_norm = float(np.clip(target_height_ratio, 0.08, 0.80))
            self.ab_s.zero_velocity()
            self._jog_active = False
        elif scale_factor is not None and abs(scale_factor - 1.0) > 1e-4:
            self.h_ref_norm = float(np.clip(self.h_ref_norm * scale_factor, 0.08, 0.80))
            self.ab_s.zero_velocity()
            self._jog_active = False

        return self.framing_snapshot()

    def enqueue_optical_forward(
        self,
        forward_m: float,
        q_meas: Sequence[float],
        *,
        reanchor_on_complete: bool = True,
    ) -> OpticalJogState:
        """Overlay an exact optical-axis forward(+)/backward(-) displacement while keeping aim locked."""
        q6 = np.asarray(q_meas, dtype=np.float64).reshape(6)
        p_now, R_now = self.kin.camera_pose(q6)
        remaining_prev = (
            (self._jog_requested_m - self._jog_traveled_m) if self._jog_active else 0.0
        )
        total_req = float(np.clip(remaining_prev + float(forward_m), -0.25, 0.25))
        self._jog_start_pos = p_now.copy()
        self._jog_axis = R_now[:, 2].copy()
        self._jog_requested_m = total_req
        self._jog_traveled_m = 0.0
        self._jog_started_at = time.monotonic()
        self._jog_reanchor = bool(reanchor_on_complete)
        self._jog_active = abs(total_req) >= 0.004
        self.ab_s.zero_velocity()
        return self.optical_jog_snapshot()

    def abort_optical_jog(self, *, reanchor_h_norm: float | None = None) -> None:
        """Finalize an active optical jog early (e.g. workspace boundary reached) and re-anchor scale."""
        if not self._jog_active:
            return
        self._jog_active = False
        if self._jog_reanchor and reanchor_h_norm is not None and reanchor_h_norm >= 0.03:
            self.h_ref_norm = float(np.clip(reanchor_h_norm, 0.08, 0.80))
            self.ab_s.reset()

    def decay_command(self, dt: float) -> np.ndarray:
        """Smoothly decay joint velocity command to zero when paused or target lost."""
        qdot_full = np.zeros(self.kin.num_joints, dtype=np.float64)
        tau = max(self.params.cmd_tau_s, 1e-3)
        alpha = dt / (tau + dt)
        self._qdot_cmd_filt += (0.0 - self._qdot_cmd_filt) * alpha
        if float(np.max(np.abs(self._qdot_cmd_filt))) < 1e-3:
            self._qdot_cmd_filt[:] = 0.0
        for idx, j in enumerate(self.servo_joints):
            qdot_full[j] = self._qdot_cmd_filt[idx]
        return qdot_full

    def compute(
        self,
        bbox_norm: Sequence[float],
        intrinsics: CameraIntrinsics,
        q_meas: np.ndarray,
        dt: float,
        *,
        new_measurement: bool = True,
        measurement_dt: float | None = None,
        freeze_scale: bool = False,
        now_monotonic: float | None = None,
    ) -> IBVSOutput:
        """Compute 6-DOF joint velocities from normalized bbox and current joint angles."""
        q6 = np.asarray(q_meas, dtype=np.float64).reshape(6)
        x1, y1, x2, y2 = [float(v) for v in bbox_norm]
        uc = 0.5 * (x1 + x2) * intrinsics.width
        vc = 0.5 * (y1 + y2) * intrinsics.height
        h_norm = max(y2 - y1, 1e-3)

        u_ref_px = self.u_ref_norm * intrinsics.width
        v_ref_px = self.v_ref_norm * intrinsics.height

        e_u = (uc - u_ref_px) / max(intrinsics.fx, 1.0)
        e_v = (vc - v_ref_px) / max(intrinsics.fy, 1.0)
        e_s = math.log(h_norm / max(self.h_ref_norm, 1e-3))

        J = self.kin.task_jacobian(q6, joints=self.servo_joints)
        q_sub = np.array([q6[j] for j in self.servo_joints], dtype=np.float64)

        if new_measurement:
            m_dt = measurement_dt if (measurement_dt is not None and measurement_dt > 1e-4) else dt
            m_dt = float(np.clip(m_dt, 0.005, 0.25))
            self.ab_u.update(e_u, m_dt)
            self.ab_v.update(e_v, m_dt)
            self.ab_s.update(e_s, m_dt)

            if self._q_last_meas is not None:
                qd_frame = (q_sub - self._q_last_meas) / m_dt
                self._qd_meas_filt = 0.5 * self._qd_meas_filt + 0.5 * qd_frame
            self._q_last_meas = q_sub.copy()
            omega_meas = J[1:, :] @ self._qd_meas_filt

            ff = self.params.ff_gain
            self._ff_beta_u = float(np.clip(ff * (self.ab_u.v + float(omega_meas[1])), -0.8, 0.8))
            self._ff_beta_v = float(np.clip(ff * (self.ab_v.v - float(omega_meas[0])), -0.6, 0.6))
            self._ff_z_dot = (
                float(np.clip(ff * (-self.params.z_nom_m * self.ab_s.v), -0.25, 0.25))
                if (self.params.distance_keeping and not freeze_scale)
                else 0.0
            )

        ff_active = self.params.ff_gain > 1e-4
        beta_dot_u = self._ff_beta_u if ff_active else 0.0
        beta_dot_v = self._ff_beta_v if ff_active else 0.0
        z_dot = self._ff_z_dot if (ff_active and self.params.distance_keeping and not freeze_scale) else 0.0

        pred = self.params.pred_s
        u_pred = self.ab_u.x + self.ab_u.v * pred
        v_pred = self.ab_v.x + self.ab_v.v * pred
        s_pred = self.ab_s.x + self.ab_s.v * pred

        db_ang = math.tan(math.radians(self.params.deadband_deg))
        eu_ctrl = deadband(u_pred, db_ang)
        ev_ctrl = deadband(v_pred, db_ang)
        es_ctrl = deadband(s_pred, self.params.deadband_scale)

        jog_completed = False
        if self._jog_active and self._jog_start_pos is not None and self._jog_axis is not None:
            now = time.monotonic() if now_monotonic is None else now_monotonic
            p_now, _ = self.kin.camera_pose(q6)
            traveled = float(np.dot(p_now - self._jog_start_pos, self._jog_axis))
            self._jog_traveled_m = traveled
            remaining = self._jog_requested_m - traveled
            crossed = (remaining * self._jog_requested_m) <= 0.0
            timed_out = (now - self._jog_started_at) >= 4.0
            if abs(remaining) <= 0.004 or crossed or timed_out:
                self._jog_active = False
                jog_completed = True
                if self._jog_reanchor and h_norm >= 0.03:
                    self.h_ref_norm = float(np.clip(h_norm, 0.08, 0.80))
                    self.ab_s.reset()
                    e_s = 0.0
                v_ax = 0.0
            else:
                raw_v = 2.2 * remaining
                min_creep = 0.025
                if abs(raw_v) < min_creep:
                    raw_v = math.copysign(min_creep, remaining)
                v_ax = float(np.clip(raw_v, -0.14, 0.14))
        elif self.params.distance_keeping and not freeze_scale:
            v_ax = self.params.k_scale * (-es_ctrl) + z_dot
        else:
            v_ax = 0.0

        task = np.array(
            [
                v_ax,
                -self.params.k_pitch * math.atan(ev_ctrl) - beta_dot_v,
                +self.params.k_yaw * math.atan(eu_ctrl) + beta_dot_u,
            ],
            dtype=np.float64,
        )

        q_ready_sub = np.array([self.ready_pose[j] for j in self.servo_joints], dtype=np.float64)
        qdot_null = self.params.nullspace_gain * (q_ready_sub - q_sub)
        if self.params.nullspace_free_j1:
            # Keep base pan J1 free to face any azimuth (e.g. after DoA turn_to_speaker):
            # nullspace projection then unwinds wrist J5 toward 0 while naturally rotating J1 to hold aim!
            for idx, j in enumerate(self.servo_joints):
                if j == 0:
                    qdot_null[idx] = 0.0
        qdot_sub = self.kin.dls_solve(J, task, lam=self.params.dls_lambda, qdot_null=qdot_null)

        tau = self.params.cmd_tau_s
        if tau > 1e-5:
            alpha = dt / (tau + dt)
            self._qdot_cmd_filt += (qdot_sub - self._qdot_cmd_filt) * alpha
        else:
            self._qdot_cmd_filt = qdot_sub.copy()

        qdot_full = np.zeros(self.kin.num_joints, dtype=np.float64)
        for idx, j in enumerate(self.servo_joints):
            qdot_full[j] = self._qdot_cmd_filt[idx]

        return IBVSOutput(
            qdot_full=qdot_full,
            e_u=e_u,
            e_v=e_v,
            e_s=e_s,
            task_vec=task,
            jog_completed=jog_completed,
        )


@dataclass
class TrackingSafetyDecision:
    q_ref: np.ndarray
    qd_cmd: np.ndarray
    warnings: list[str] = field(default_factory=list)
    fault_reason: str | None = None
    workspace_blocked: bool = False


class TrackingSafetyFilter:
    """Real-time IBVS servo safety filter (anti-lunge, rate limits, soft limits, wrist lock, FK cylinder)."""

    def __init__(
        self,
        kinematics: URDFKinematicChain,
        profile: ArmTrackingProfile,
        *,
        q_min: Sequence[float] | None = None,
        q_max: Sequence[float] | None = None,
        wrist_hold_pose: tuple[float, float] = (0.0, 0.0),
        speed_scale: float = 0.30,
        hardware_velocity_cap_rad_s: float | None = None,
        integrator_leak_hz: float = 0.5,
        enforce_workspace: bool = True,
    ) -> None:
        self.kin = kinematics
        self.profile = profile
        self.servo_joints = profile.servo_joint_indices
        self.wrist_hold_pose = (float(wrist_hold_pose[0]), float(wrist_hold_pose[1]))
        self.integrator_leak_hz = float(integrator_leak_hz)
        self.enforce_workspace = bool(enforce_workspace)
        self._speed_scale = float(np.clip(speed_scale, 0.05, 1.0))
        self._hw_vel_cap: float | None = (
            max(0.05, float(hardware_velocity_cap_rad_s))
            if hardware_velocity_cap_rad_s is not None and hardware_velocity_cap_rad_s > 0.0
            else None
        )

        if q_min is not None and q_max is not None:
            self.q_min = np.asarray(q_min, dtype=np.float64).reshape(6)
            self.q_max = np.asarray(q_max, dtype=np.float64).reshape(6)
        else:
            margin = float(profile.joint_margin_rad)
            self.q_min = self.kin.q_min + margin
            self.q_max = self.kin.q_max - margin
            j1_lim = abs(float(profile.j1_soft_limit_rad))
            self.q_min[0] = max(self.q_min[0], -j1_lim)
            self.q_max[0] = min(self.q_max[0], +j1_lim)

        self._base_qdot_max = np.asarray(profile.qdot_max, dtype=np.float64).reshape(6)
        self._base_qddot_max = np.asarray(profile.qddot_max, dtype=np.float64).reshape(6)
        self.qdot_max = self._base_qdot_max * self._speed_scale
        self.qddot_max = self._base_qddot_max * self._speed_scale
        self._recompute_rate_limits()

        self._prev_qd: np.ndarray = np.zeros(6, dtype=np.float64)
        self._prev_box_norm: tuple[float, float, float, float] | None = None
        self._following_err_elapsed: float = 0.0

    def _recompute_rate_limits(self) -> None:
        scaled = self._base_qdot_max * self._speed_scale
        if self._hw_vel_cap is not None:
            self.qdot_max = np.minimum(scaled, self._hw_vel_cap)
        else:
            self.qdot_max = scaled
        self.qddot_max = self._base_qddot_max * self._speed_scale

    @property
    def speed_scale(self) -> float:
        return self._speed_scale

    def set_speed_scale(self, scale: float) -> None:
        self._speed_scale = float(np.clip(scale, 0.05, 1.0))
        self._recompute_rate_limits()

    def set_hardware_velocity_cap(self, cap_rad_s: float | None) -> None:
        """Align upper-layer IBVS joint velocity limits with actual motor vlim to avoid windup."""
        self._hw_vel_cap = (
            max(0.05, float(cap_rad_s))
            if cap_rad_s is not None and cap_rad_s > 0.0
            else None
        )
        self._recompute_rate_limits()

    def reset_runtime_state(self) -> None:
        self._prev_qd = np.zeros(6, dtype=np.float64)
        self._prev_box_norm = None
        self._following_err_elapsed = 0.0

    def clear_measurement_history(self) -> None:
        self._prev_box_norm = None

    def check_measurement(
        self,
        bbox_norm: Sequence[float],
        confidence: float,
        min_confidence: float,
    ) -> tuple[str, str | None]:
        """Tiered anti-lunge gate on incoming tracker bbox.

        Returns `(action, warning_message)` where `action` is:
          - `"ok"`           : pass all 3 channels
          - `"freeze_scale"` : scale spike only -> keep yaw/pitch tracking, freeze axial push/pull
          - `"reject"`       : low confidence or center jump -> treat frame as LOST
        """
        box = tuple(float(v) for v in bbox_norm)
        x1, y1, x2, y2 = box
        h = max(y2 - y1, 1e-4)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        if confidence < min_confidence:
            return "reject", f"低置信度({confidence:.2f})，冻结追踪动作"

        if self._prev_box_norm is not None:
            px1, py1, px2, py2 = self._prev_box_norm
            pw = max(px2 - px1, 1e-4)
            ph = max(py2 - py1, 1e-4)
            pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
            diag = max(math.hypot(pw, ph), 0.05)

            d_log_h = abs(math.log(h / ph))
            jump = math.hypot(cx - pcx, cy - pcy)

            if jump > self.profile.anti_lunge_jump_diag * diag:
                return "reject", f"防前冲门触发: 中心跳变 {jump / diag:.2f}x 对角线"
            if d_log_h > self.profile.anti_lunge_dlogh:
                self._prev_box_norm = tuple(0.7 * p + 0.3 * c for p, c in zip(self._prev_box_norm, box, strict=True))
                return "freeze_scale", f"防前冲门触发: |Δln h|={d_log_h:.2f}，仅冻结前后通道"

        self._prev_box_norm = box
        return "ok", None

    def filter_servo_step(
        self,
        q_ref_curr: np.ndarray,
        q_meas: np.ndarray,
        qdot_desired: np.ndarray,
        dt: float,
        *,
        lock_wrist: bool = True,
        check_following_error: bool = False,
        enable_anti_windup: bool = True,
    ) -> TrackingSafetyDecision:
        warnings: list[str] = []
        q_ref = np.asarray(q_ref_curr, dtype=np.float64).reshape(6).copy()
        q_m = np.asarray(q_meas, dtype=np.float64).reshape(6)
        qd = np.asarray(qdot_desired, dtype=np.float64).reshape(6).copy()

        # 1. Velocity saturation
        qd_clipped = np.clip(qd, -self.qdot_max, self.qdot_max)
        if not np.allclose(qd_clipped, qd, atol=1e-4):
            warnings.append("关节速度已限幅")
        qd = qd_clipped

        # 2. Acceleration limiting
        if dt > 1e-5:
            max_delta = self.qddot_max * dt
            qd = self._prev_qd + np.clip(qd - self._prev_qd, -max_delta, max_delta)

        # 3. Soft joint limit barrier
        for i in range(6):
            if q_ref[i] <= self.q_min[i] and qd[i] < 0.0:
                qd[i] = 0.0
                warnings.append(f"J{i + 1} 触及下软限位")
            elif q_ref[i] >= self.q_max[i] and qd[i] > 0.0:
                qd[i] = 0.0
                warnings.append(f"J{i + 1} 触及上软限位")

        # 4. Position integration + deadzone anti-windup
        # Keep lead_band strictly below max_following_error_rad so normal anti-windup clamping
        # never trips false following-error faults while real physical stalls still trip cleanly.
        q_next = q_ref + qd * dt
        q_next_before_windup = q_next.copy()
        if enable_anti_windup and self.integrator_leak_hz > 0.0 and dt > 1e-5:
            lead_band = min(0.12, 0.55 * self.profile.max_following_error_rad)
            for j in self.servo_joints:
                q_next[j] = float(np.clip(q_next[j], q_m[j] - lead_band, q_m[j] + lead_band))

        if lock_wrist:
            wrist_targets = {
                j: q_hold
                for j, q_hold in ((4, self.wrist_hold_pose[0]), (5, self.wrist_hold_pose[1]))
                if j not in self.servo_joints
            }
            for j, q_hold in wrist_targets.items():
                err = q_hold - q_ref[j]
                step = float(np.clip(err, -self.qdot_max[j] * dt, self.qdot_max[j] * dt))
                q_next[j] = q_ref[j] + step
                qd[j] = step / dt if dt > 1e-5 else 0.0

        q_next = np.clip(q_next, self.q_min, self.q_max)

        # 5. Cylindrical workspace & table-height collision fence via URDF FK
        workspace_blocked = False
        if self.enforce_workspace:
            p_curr, _ = self.kin.camera_pose(q_ref)
            p_next, _ = self.kin.camera_pose(q_next)
            r_curr = math.hypot(float(p_curr[0]), float(p_curr[1]))
            r_next = math.hypot(float(p_next[0]), float(p_next[1]))
            r_min, r_max = self.profile.workspace_radius_m
            z_min = self.profile.workspace_z_min_m

            violates_r_max = r_next > r_max and r_next > r_curr
            violates_r_min = r_next < r_min and r_next < r_curr
            violates_z_min = float(p_next[2]) < z_min and float(p_next[2]) < float(p_curr[2])

            if violates_r_max or violates_r_min or violates_z_min:
                workspace_blocked = True
                q_next[1:4] = q_ref[1:4]
                qd[1:4] = 0.0
                if 4 in self.servo_joints:
                    p_chk, _ = self.kin.camera_pose(q_next)
                    r_chk = math.hypot(float(p_chk[0]), float(p_chk[1]))
                    if (
                        (r_chk > r_max and r_chk > r_curr)
                        or (r_chk < r_min and r_chk < r_curr)
                        or (float(p_chk[2]) < z_min and float(p_chk[2]) < float(p_curr[2]))
                    ):
                        q_next[4] = q_ref[4]
                        qd[4] = 0.0
                if violates_z_min:
                    warnings.append(f"桌面高度护栏触发 (z={p_next[2]:.2f}m < {z_min:.2f}m)")
                else:
                    warnings.append(f"工作空间半径护栏触发 (r={r_next:.2f}m)")

        self._prev_qd = qd.copy()

        # 6. Following error fault monitor
        fault_reason = None
        if check_following_error:
            err = float(np.max(np.abs(q_next_before_windup - q_m)))
            if err > self.profile.max_following_error_rad:
                self._following_err_elapsed += dt
                if self._following_err_elapsed >= self.profile.following_error_grace_s:
                    fault_reason = (
                        f"关节跟随超差 ({math.degrees(err):.1f}° > "
                        f"{math.degrees(self.profile.max_following_error_rad):.1f}°)"
                    )
            else:
                self._following_err_elapsed = 0.0

        return TrackingSafetyDecision(
            q_ref=q_next,
            qd_cmd=qd,
            warnings=warnings,
            fault_reason=fault_reason,
            workspace_blocked=workspace_blocked,
        )

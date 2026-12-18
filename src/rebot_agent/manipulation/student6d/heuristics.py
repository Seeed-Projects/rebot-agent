"""Per-episode visual alignment, jaw contact and lift constraints."""

import math
from dataclasses import dataclass

import numpy as np

from .kinematics import ENCODER_MARGIN_RAD, B601KinematicsNP, HardwareMotion, JawCalibration, quat_matrix

YAW_MIN_DEPTH_M = 0.032


def estimate_mask_geometry(mask, *, min_minor_px=6.):
    """Return minor/major sizes in pixels, aspect ratio and clockwise yaw from image vertical."""
    ys, xs = np.nonzero(mask > .5)
    if len(xs) < 4:
        return None
    # A uniform strip of width W has variance W²/12 along its minor axis.
    evals, evecs = np.linalg.eigh(np.cov(xs, ys, ddof=0))
    lam_min, lam_max = max(0., float(evals[0])), max(0., float(evals[1]))
    minor_pca, major_pca = math.sqrt(12. * lam_min), math.sqrt(12. * lam_max)
    bbox_w = float(min(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
    minor_px = max(min_minor_px, min(minor_pca, bbox_w) if minor_pca > 0. else bbox_w)
    major_px = max(minor_px, major_pca)
    aspect = float(major_px / max(minor_px, 1e-6))
    # Choose the upward end of the axis, breaking an exact horizontal tie to the right.
    vx, vy = float(evecs[0, 1]), float(evecs[1, 1])
    if vy > 0. or (vy == 0. and vx < 0.):
        vx, vy = -vx, -vy
    angle_rad = float(math.atan2(vx, -vy))
    return minor_px, major_px, aspect, angle_rad


def estimate_mask_minor_width_px(mask):
    """Estimate the short side of a filled target, including when rotated."""
    geom = estimate_mask_geometry(mask)
    return None if geom is None else geom[0]


def localize_policy_mask(mask, cam_depth_m, fx):
    """Select a central grasp band for large or curved targets without changing the tracking mask."""
    m = np.asarray(mask) > .5
    scale = m.shape[1] / 320.
    area_scale = m.size / (180. * 320.)
    ys, xs = np.nonzero(m)
    area = len(xs)
    if area < 400 * area_scale:
        return mask, False
    geom = estimate_mask_geometry(m, min_minor_px=6. * scale)
    if geom is None:
        return mask, False
    minor_px, major_px, aspect, angle_rad = geom
    depth = float(cam_depth_m) if cam_depth_m is not None and .06 <= cam_depth_m <= 1.5 else .25
    fx_val = max(float(fx), 1.)
    major_m = (major_px / fx_val) * depth
    cx, cy = float(xs.mean()), float(ys.mean())
    icx, icy = int(round(cx)), int(round(cy))
    centroid_outside = not (0 <= icy < m.shape[0] and 0 <= icx < m.shape[1] and m[icy, icx])
    oversized_long = ((major_m > .090 or major_px > 95. * scale) and aspect >= 1.8
                      and minor_px >= 18. * scale and area >= 1600 * area_scale)
    concave_curved = centroid_outside and aspect >= 1.5 and area >= 1000 * area_scale
    if not (oversized_long or concave_curved):
        return mask, False

    # Limit the 65 mm band along the PCA major axis to 42% of the visible span.
    vx, vy = math.sin(angle_rad), -math.cos(angle_rad)
    s = (xs - cx) * vx + (ys - cy) * vy
    span_half = max(scale, .5 * float(s.max() - s.min()))
    half_len_px = min(.42 * span_half, max(16. * scale, .5 * (.065 * fx_val / depth)))
    keep = np.abs(s) <= half_len_px
    if int(keep.sum()) < 120 * area_scale:
        return mask, False
    out = np.zeros(m.shape, dtype=np.float32)
    out[ys[keep], xs[keep]] = 1.
    return out, True


def empty_inference(reason="no_target"):
    return dict(vis_prob=0., reach_prob=0., enable_val=0., enabled=False, reachable=False,
                reason=reason, action=[0.]*8, inf_ms=0., track_ms=0.)


def zero_policy_memory(hidden_dim=512):
    return np.zeros(8, np.float32), np.zeros((1, hidden_dim), np.float32)


@dataclass
class GripperContactGuard:
    contact_position: float | None = None
    backoff_accum: float = 0.0
    guard_trips: int = 0

    def clear(self) -> None:
        self.contact_position = None
        self.backoff_accum = 0.0

    def is_contact(self, torque_nm: float, jaw: JawCalibration) -> bool:
        return self.contact_position is not None or abs(torque_nm) >= jaw.trip

    def update(
        self, goal_j7: float, measured_j7: float, torque_nm: float, jaw: JawCalibration
    ) -> tuple[float, bool]:
        sign = jaw.open_sign
        closing = sign * (goal_j7 - measured_j7) < 0
        if closing and abs(torque_nm) >= jaw.trip:
            if self.contact_position is None:
                self.guard_trips += 1
                self.contact_position = measured_j7
            elif sign * (measured_j7 - self.contact_position) > 0:
                self.contact_position = measured_j7
        if self.contact_position is not None:
            if (not closing and jaw.opening(measured_j7) >= jaw.release_width
                    and sign * (measured_j7 - self.contact_position) > 0):
                self.clear()
                return goal_j7, False
            if abs(torque_nm) > jaw.backoff_torque_ratio * jaw.trip:
                step = min(jaw.backoff_step_rad, jaw.max_backoff_rad - self.backoff_accum)
                self.contact_position = float(np.clip(
                    self.contact_position + sign * step, jaw.motor.min(), jaw.motor.max()
                ))
                self.backoff_accum += step
            if sign * (goal_j7 - self.contact_position) < 0:
                goal_j7 = self.contact_position
        return float(goal_j7), self.contact_position is not None


@dataclass
class YawAlignState:
    aspect: float | None = None
    yaw: float = 0.0
    observed_j6: float = 0.0
    sign: int = 0

    def observe(self, mask: np.ndarray, j6: float) -> None:
        geom = estimate_mask_geometry(mask)
        if geom is not None:
            _, _, aspect, self.yaw = geom
            self.observed_j6 = j6
            self.aspect = aspect if self.aspect is None else 0.7 * self.aspect + 0.3 * aspect


def apply_yaw_alignment(
    state: YawAlignState, action: np.ndarray, j6: float, kin: B601KinematicsNP, depth: float
) -> np.ndarray:
    weight = float(np.clip(((state.aspect or 0) - 1.45) / 0.45, 0, 1))
    if not weight or action[6] <= 0 or depth < YAW_MIN_DEPTH_M:
        state.sign = 0
        return action
    raw = state.yaw - (j6 - state.observed_j6)
    err = (raw + math.pi / 2) % math.pi - math.pi / 2
    # Near horizontal, latch the turn toward joint center across ±90° mask flips.
    if abs(err) >= math.radians(72.):
        if not state.sign:
            state.sign = -1 if j6 > .05 else 1
        err = state.sign * abs(err)
    elif state.sign and abs(err) >= math.radians(55.):
        err = state.sign * abs(err)
    else:
        state.sign = 0

    # The opposite end of the major axis gives an equivalent grasp inside the J6 limits.
    lower, upper = kin.lower[5] + .15, kin.upper[5] - .15
    if j6 + err > upper and j6 + (err - math.pi) >= lower:
        err -= math.pi
        state.sign = -1
    elif j6 + err < lower and j6 + (err + math.pi) <= upper:
        err += math.pi
        state.sign = 1

    excess = max(0., abs(err) - math.radians(6.))
    rot_limit = float(kin.manifest["rot_limit_rad"])
    drx_align = 0. if excess <= 0. else float(np.clip(math.copysign(1.1 * excess / rot_limit, err), -.90, .90))
    cmd = action.copy()
    cmd[3] = float((1. - weight) * cmd[3] + weight * drx_align)
    if weight >= .5 and abs(err) > math.radians(40.) and cmd[0] > .35:
        cmd[0] = .35
    return cmd


def apply_close_settle(
    action: np.ndarray, opening_m: float, latched: bool, ticks: int
) -> tuple[np.ndarray, int]:
    if action[6] <= -0.5 and not latched and opening_m > 0.008 and action[0] < 0 and ticks < 10:
        cmd = action.copy()
        cmd[0] = 0.0
        return cmd, ticks + 1
    return action, 0


def is_active_pinch(
    contact_position: float | None, torque_nm: float, opening_m: float, *,
    hold_min_torque_nm: float, min_object_width_m: float, max_object_width_m: float,
) -> bool:
    return (contact_position is not None and abs(torque_nm) >= hold_min_torque_nm
            and min_object_width_m <= opening_m <= max_object_width_m)


@dataclass
class PinchLiftGuard:
    pinch_lift_z: float
    lift_height_m: float
    z_max_safe: float

    @property
    def target_z(self) -> float:
        return min(self.pinch_lift_z + self.lift_height_m, self.z_max_safe)

    def action(self, wrist: np.ndarray, tcp_z_m: float, step_m: float) -> np.ndarray:
        # The decoder accepts local deltas. Retract vertically even when the wrist is tilted.
        dz = float(np.clip((self.target_z - tcp_z_m) / step_m, 0.0, 0.55))
        return np.r_[quat_matrix(wrist)[2] * dz, 0., 0., 0., -1., 1.]


def regulate_gripper_hold(
    goal: np.ndarray, guard: GripperContactGuard, jaw: JawCalibration, motion: HardwareMotion,
    torque_nm: float, action6: float, active_pinch: bool,
) -> np.ndarray:
    if guard.contact_position is None or (action6 > -0.2 and not active_pinch):
        return goal
    position = guard.contact_position
    if action6 <= -0.5 and abs(torque_nm) < 0.45 * jaw.trip:
        position -= jaw.open_sign * 0.03
        guard.backoff_accum = max(0., guard.backoff_accum - 0.03)
    guard.contact_position = float(np.clip(
        position, max(jaw.motor.min(), motion.lo[6] + ENCODER_MARGIN_RAD),
        min(jaw.motor.max(), motion.hi[6] - ENCODER_MARGIN_RAD),
    ))
    goal = goal.copy()
    goal[6] = guard.contact_position
    return goal

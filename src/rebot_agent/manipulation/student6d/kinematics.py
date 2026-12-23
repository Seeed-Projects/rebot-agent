"""B601 encoder mapping, FK, damped IK and sampled path limits for Student6D."""

import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from numbers import Real
from typing import Any

import numpy as np

JOINT_SAG_TOL_RAD = 0.03
TRANSFER_SAG_TOL_RAD = 0.05
WORKSPACE_SAG_TOL_M = 0.025
ENCODER_MARGIN_RAD = 0.015
# One count of a 16-bit encoder over +/-12.5 rad can straddle a URDF stop.
ENCODER_RESOLUTION_RAD = 0.0004


def default_policy_config() -> dict[str, Any]:
    """B601 geometry for deployment before a policy bundle has been copied."""
    return dict(format="student6d_rgbm_gru", width=320, height=180, policy_hz=10,
                components=["dx", "dy", "dz", "drx", "dry", "drz", "gripper", "enable_motion"],
                trans_limit_m=.015, rot_limit_rad=.20943951, max_tilt_deg=85, jaw_limits_m=[0., .08],
                enable_threshold=0., ik_damping=.03, floor_base_z_m=-.01, r_ws_max_m=.64, z_max_base_m=.58,
                ws_min=[-.24, -.08, .762], ws_max=[.055, .24, 1.07], robot_base_origin_m=[-.43, .08, .772],
                tcp_offset_m=[-.01, 0., 0.], observation_model_joints_rad=[0., -1.83999, -1.73017, 1.19918, 0., .0001],
                model_joint_min_rad=[-3.12659, -2.0794, -2.60299, -3.12659, -2.0794, -6.26818],
                model_joint_max_rad=[3.12659, 2.0794, 2.60299, 3.12659, 2.0794, 6.26818],
                tool_points_end_m=[[x, sy*y, z] for x, y, zs in [
                    (0., .045, (-.016, .016)), (-.1, .055, (-.028, .028)),
                    (-.165, .038, (.06,)), (-.105, .038, (.14,))] for sy in (-1, 1) for z in zs])


def default_mock_profile() -> dict[str, Any]:
    return dict(model_offsets_rad=[0.]*6, home_positions=[0.]*7,
                limits=[dict(min_position=-6.5, max_position=6.5, max_velocity=.55) for _ in range(7)],
                workspace=dict(floor_z_m=-.006, box_min_m=[-.8]*3, box_max_m=[.8]*3, check_points_end_m=[]),
                gripper_policy=dict(jaw_opening=dict(points=[[-.1, 0.], [.1, .08]]),
                                    closing_guard=dict(trip_torque_nm=.23, release_opening_m=.063)))


def array(value, shape, dtype=np.float64):
    result = np.asarray(value, dtype=dtype)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"Expected finite array of shape {shape}, got {result.shape}")
    return result


def outside_bounds(q, lower, upper):
    return np.any(q < lower) or np.any(q > upper)


def unit(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q)


def quat_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = unit(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def matrix_quat(rotation: np.ndarray) -> np.ndarray:
    a, b, c, d, e, f, g, h, i = rotation.ravel()
    candidates = np.array([[1+a+e+i, h-f, c-g, d-b], [h-f, 1+a-e-i, b+d, c+g],
                           [c-g, b+d, 1-a+e-i, f+h], [d-b, c+g, f+h, 1-a-e+i]])
    return unit(candidates[np.argmax(candidates.diagonal())])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w, v = a[0], a[1:]
    s, u = b[0], b[1:]
    return np.r_[w*s - v @ u, w*u + s*v + np.cross(v, u)]


def quat_inverse(q: np.ndarray) -> np.ndarray:
    return np.r_[q[0], -q[1:]]


def rotvec_quat(v: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(v)
    return np.r_[np.cos(angle / 2), 0.5 * np.sinc(angle / (2 * np.pi)) * v]


def rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    dq = quat_mul(target, quat_inverse(current))
    if dq[0] < 0:
        dq = -dq
    n = np.linalg.norm(dq[1:])
    return dq[1:] * (2 * np.arctan2(n, dq[0]) / n if n > 1e-7 else 2.)


def apply_se3_action(cur_pos, cur_quat, action_6d, trans_limit_m, rot_limit_rad, ws_min, ws_max, max_tilt_rad):
    delta, rot = np.split(action_6d, 2)
    delta = delta * min(1., trans_limit_m / max(1e-12, np.linalg.norm(delta)))
    rot = rot * min(1., rot_limit_rad / max(1e-12, np.linalg.norm(rot)))
    pos = np.clip(cur_pos + quat_matrix(cur_quat) @ delta, ws_min, ws_max)
    wrist = quat_mul(cur_quat, rotvec_quat(rot))
    approach = quat_matrix(wrist)[:, 0]
    axis = np.cross(approach, [0., 0., -1.])
    sine = np.linalg.norm(axis)
    excess = max(0., np.arctan2(sine, -approach[2]) - max_tilt_rad)
    direction = axis / sine if sine > 1e-7 else np.array([0., 1., 0.])
    return pos, unit(quat_mul(rotvec_quat(direction * excess), wrist))


def apply_se3_action_cylindrical_np(cur_pos, cur_quat, action_6d, trans_limit_m, rot_limit_rad,
                                    base_origin_m, r_ws_max_m, floor_base_z_m, z_max_base_m, max_tilt_rad):
    # The TCP-local step and tilt cone are shared with the rectangular decoder.
    pos, wrist = apply_se3_action(cur_pos, cur_quat, action_6d, trans_limit_m, rot_limit_rad,
                                 -np.inf, np.inf, max_tilt_rad)
    rel = pos - base_origin_m
    rel[:2] *= min(1., r_ws_max_m / max(1e-12, np.linalg.norm(rel[:2])))
    rel[2] = np.clip(rel[2], floor_base_z_m, z_max_base_m)
    return base_origin_m + rel, wrist


def normalized_intrinsics_from_hfov_np(hfov_deg, width=320, height=180):
    if not 0 < hfov_deg < 180 or width <= 0 or height <= 0:
        raise ValueError("Invalid wrist camera intrinsics")
    fx = .5 / math.tan(math.radians(hfov_deg) / 2)
    return np.float32(fx), np.float32(fx * (width / height))


def build_j1_canonical28_state(q_model6, opening_m, tcp_world, wrist_quat_wxyz, prev_action8, base_origin_m,
                               q1_limits=(-2.80, 2.80), prompt_valid=0., fx_norm=None, fy_norm=None,
                               hfov_deg=60., width=320, height=180):
    q = array(q_model6, (6,))
    q_inv = np.array([math.cos(-q[0]/2), 0., 0., math.sin(-q[0]/2)])
    tcp = quat_matrix(q_inv) @ (array(tcp_world, (3,)) - base_origin_m)
    rot6 = quat_matrix(quat_mul(q_inv, array(wrist_quat_wxyz, (4,))))[:, :2].T.ravel()
    if fx_norm is None or fy_norm is None:
        fx_norm, fy_norm = normalized_intrinsics_from_hfov_np(hfov_deg, width, height)
    state = np.r_[q[1:], q1_limits[1] - q[0], q[0] - q1_limits[0], opening_m, tcp, rot6,
                  prev_action8, float(prompt_valid), fx_norm, fy_norm]
    return array(state, (28,), np.float32)[None]


def reachable_r_bounds_np(z_base):
    # Keep in sync with grasping.clutter_workspace. np.interp clamps at both endpoints.
    heights = (-.12, -.06, 0., .06, .12, .18, .24)
    return (np.interp(z_base, heights, (.15, .15, .15, .15, .16, .17, .18)),
            np.interp(z_base, heights, (.25, .34, .42, .48, .54, .58, .55)))


def check_target_reachability(kin, tcp_world, wrist_quat_wxyz, aux, enable_action, *,
                              enable_threshold=0., reach_threshold=.5, r_margin_m=.03):
    aux = array(aux, (len(aux),))
    array([enable_action, enable_threshold, reach_threshold, r_margin_m], (4,))
    vis = math.exp(-np.logaddexp(0., -aux[10]))
    reach = math.exp(-np.logaddexp(0., -aux[11])) if len(aux) >= 12 else 1.
    grasp = array(tcp_world + quat_matrix(wrist_quat_wxyz) @ aux[:3] - kin.base, (3,))
    r, z = math.hypot(*grasp[:2]), float(grasp[2])
    lo, hi = reachable_r_bounds_np(z)
    if reach < reach_threshold:
        reason = "out_of_reach_neural"
    elif not (-.14 <= z <= .30 and lo - r_margin_m <= r <= hi + r_margin_m):
        reason = "out_of_reach_kinematic"
    elif enable_action <= enable_threshold:
        reason = "policy_disabled"
    else:
        reason = "ok"
    return dict(reachable=reason in ("ok", "policy_disabled"), reason=reason, vis_prob=vis, reach_prob=reach,
                grasp_base_m=grasp.tolist(), r_xy_m=r, r_bounds_m=[float(lo), float(hi)], z_base_m=z)


def build_student_state(q_model6, opening_m, tcp_world, wrist_quat_wxyz, prev_action8, prev_tcp, prev_wrist, is_fresh):
    tcp = np.asarray(tcp_world, dtype=np.float32)
    wrist = np.asarray(wrist_quat_wxyz, dtype=np.float32)
    half = np.float32(opening_m) / np.float32(2)
    if is_fresh:
        delta, rotation = np.zeros(3), [1, 0, 0, 0, 1, 0]
    else:
        inverse = quat_inverse(np.asarray(prev_wrist, dtype=np.float32))
        delta = quat_matrix(inverse) @ (tcp - np.asarray(prev_tcp, dtype=np.float32))
        rotation = quat_matrix(quat_mul(inverse, wrist))[:, :2].T.ravel()
    state = np.r_[q_model6, half, -half, half+half, tcp, quat_matrix(wrist)[:, :2].T.ravel(),
                  prev_action8, delta, rotation]
    return array(state, (35,), np.float32)[None]


def build_compact_student_state(q_model6, opening_m, tcp_world, wrist_quat_wxyz, prev_action8):
    wrist = np.asarray(wrist_quat_wxyz, dtype=np.float32)
    state = np.r_[q_model6, np.float32(opening_m), tcp_world, quat_matrix(wrist)[:, :2].T.ravel(), prev_action8]
    return array(state, (24,), np.float32)[None]


def rpy_matrix(angles):
    cr, cp, cy = np.cos(angles)
    sr, sp, sy = np.sin(angles)
    return [[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
            [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]]


class B601KinematicsNP:
    build_student_state = staticmethod(build_student_state)
    build_compact_student_state = staticmethod(build_compact_student_state)
    build_j1_canonical28_state = staticmethod(build_j1_canonical28_state)

    def __init__(self, urdf_path, manifest, profile=None):
        self.manifest = manifest
        self.base = array(manifest["robot_base_origin_m"], (3,))
        self.offset = array(manifest["tcp_offset_m"], (3,))
        self.floor = float(manifest["floor_base_z_m"])
        self.tool_points = np.array([[0., 0., 0.], *manifest["tool_points_end_m"]])
        array(self.tool_points, (len(self.tool_points), 3))
        self.lower = array(manifest["model_joint_min_rad"], (6,)).copy()
        self.upper = array(manifest["model_joint_max_rad"], (6,)).copy()
        self.static = np.tile(np.eye(4), (7, 1, 1))
        self.axis_sign = np.empty(6)
        tree = ET.parse(urdf_path)
        for i, name in enumerate([*(f"joint{k}" for k in range(1, 7)), "end_joint"]):
            joint = tree.find(f".//joint[@name='{name}']")
            if joint is None:
                raise ValueError(f"Missing URDF joint {name}")
            origin = joint.find("origin").attrib
            self.static[i, :3, 3] = array(origin["xyz"].split(), (3,))
            self.static[i, :3, :3] = rpy_matrix(array(origin["rpy"].split(), (3,)))
            if i < 6:
                x, y, z = array(joint.find("axis").get("xyz").split(), (3,))
                if x or y or abs(z) != 1 or joint.get("type") != "revolute":
                    raise ValueError(f"Expected revolute Z axis for {name}")
                self.axis_sign[i] = z
                limits = joint.find("limit").attrib
                self.lower[i] = max(self.lower[i], float(limits["lower"]))
                self.upper[i] = min(self.upper[i], float(limits["upper"]))
        self.sign, self.encoder_offset = np.ones(6), np.zeros(6)
        if profile is not None:
            if "model_joint_map" in profile:
                mapping = profile["model_joint_map"][:6]
                self.sign = array([entry["sign"] for entry in mapping], (6,))
                self.encoder_offset = array([entry["offset_rad"] for entry in mapping], (6,))
            else:
                self.encoder_offset = array(profile["model_offsets_rad"][:6], (6,))
        if not np.all(abs(self.sign) == 1) or np.any(self.lower >= self.upper) or not math.isfinite(self.floor):
            raise ValueError("Invalid B601 encoder mapping or model limits")

    def hw_to_model(self, q_hw: Sequence[float] | np.ndarray) -> np.ndarray:
        return self.sign * array(q_hw, (6,)) + self.encoder_offset

    def model_to_hw(self, q_model: Sequence[float] | np.ndarray) -> np.ndarray:
        return (array(q_model, (6,)) - self.encoder_offset) / self.sign

    def forward_kinematics(self, q_model: np.ndarray) -> tuple[np.ndarray, ...]:
        angles = self.axis_sign * array(q_model, (6,))
        rz = np.tile(np.eye(4), (6, 1, 1))
        rz[:, 0, 0] = rz[:, 1, 1] = np.cos(angles)
        rz[:, 1, 0] = np.sin(angles)
        rz[:, 0, 1] = -rz[:, 1, 0]
        poses = self.static[:6] @ rz
        for i in range(1, 6):
            poses[i] = poses[i-1] @ poses[i]
        end = poses[-1] @ self.static[6]
        end_pos = self.base + end[:3, 3]
        tcp = end_pos + end[:3, :3] @ self.offset
        return (tcp, matrix_quat(end[:3, :3]), end_pos, self.base + poses[:, :3, 3],
                poses[:, :3, 2] * self.axis_sign[:, None])

    def tool_height(self, end_pos_world, wrist_quat_wxyz):
        return float(end_pos_world[2] - self.base[2] + (quat_matrix(wrist_quat_wxyz)[2] @ self.tool_points.T).min())

    def solve_ik(self, q, target, orientation, damping, iters=1):
        if iters < 1 or not math.isfinite(damping) or damping <= 0:
            raise ValueError("Invalid DLS iteration count or damping")
        for _ in range(iters):
            tcp, wrist, _, origins, axes = self.forward_kinematics(q)
            jac = np.vstack((np.cross(axes, tcp - origins).T, axes.T))
            error = np.r_[target - tcp, rotation_error(orientation, wrist)]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(6), error)
            q = np.clip(q + dq, self.lower, self.upper)
        return q

    def decode_6dof_action(self, q_model6, cur_opening_m, raw_action8, manifest=None, ik_iters=1,
                           *, check_target=None):
        cfg = self.manifest if manifest is None else manifest
        q = array(q_model6, (6,))
        action = array(raw_action8, (8,))
        if action[7] <= cfg["enable_threshold"]:
            return q, cur_opening_m, False, "disabled"
        if outside_bounds(q, self.lower - JOINT_SAG_TOL_RAD, self.upper + JOINT_SAG_TOL_RAD):
            return q, cur_opening_m, False, "joint_limits"
        q_clamped = np.clip(q, self.lower, self.upper)
        cmd = np.clip(action, -1., 1.)
        tcp, wrist, *_ = self.forward_kinematics(q)
        trans, rot = cfg["trans_limit_m"], cfg["rot_limit_rad"]
        delta = np.r_[cmd[:3] * trans, cmd[3:6] * rot]
        tilt = math.radians(cfg["max_tilt_deg"])
        rgbm = cfg.get("format") == "student6d_rgbm_gru"
        if rgbm:
            target, orient = apply_se3_action_cylindrical_np(
                tcp, wrist, delta, trans, rot, self.base, cfg["r_ws_max_m"], self.floor, cfg["z_max_base_m"], tilt)
        else:
            target, orient = apply_se3_action(tcp, wrist, delta, trans, rot, cfg["ws_min"], cfg["ws_max"], tilt)
        jaw_min, jaw_max = cfg["jaw_limits_m"]
        desired = jaw_min + (jaw_max - jaw_min) * (cmd[6] + 1.) / 2
        step = cfg.get("max_aperture_speed_m_s", 0.06) / cfg["policy_hz"]
        opening = float(cur_opening_m + np.clip(desired - cur_opening_m, -step, step))
        alphas = (1.,)
        if target[2] < tcp[2]:
            alphas = (1., .75, .5, .25, .125, 0.) if rgbm else (1., 0.)
        for alpha in alphas:
            # Reduce only the downward component, preserving the lateral step and wrist target.
            cand_target = target.copy()
            if alpha != 1.:
                cand_target[2] = tcp[2] + alpha * (target[2] - tcp[2])
            candidate = self.solve_ik(q_clamped, cand_target, orient, cfg["ik_damping"], ik_iters)
            _, quat, end, *_ = self.forward_kinematics(candidate)
            if self.tool_height(end, quat) >= self.floor:
                try:
                    if check_target is not None:
                        check_target(candidate, opening)
                    return candidate, opening, True, "ok" if alpha == 1. else "floor_slide"
                except MotionLimitError as exc:
                    if str(exc) != "floor_guard":
                        return q, cur_opening_m, False, str(exc)
        return q, cur_opening_m, False, "floor_guard"


def _gripper_value(config, key, low, high, default=None):
    value = config.get(key, default)
    if value is None and default is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not low <= value <= high:
        raise ValueError(f"{key} must be a finite number in [{low}, {high}]")
    return float(value)


def _close_max_velocity(policy):
    velocity = _gripper_value(policy, "close_max_velocity", 0., 10.)
    if velocity == 0.:
        raise ValueError("close_max_velocity must be positive")
    return velocity


class JawCalibration:
    def __init__(self, profile: dict[str, Any]):
        policy = profile["gripper_policy"]
        points = np.asarray(sorted(policy["jaw_opening"]["points"], key=lambda p: p[1]), dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("Invalid jaw calibration points")
        self.motor, self.width = points.T
        self.open_sign = np.sign(self.motor[-1] - self.motor[0])
        if np.any(np.diff(self.width) <= 0) or np.any(np.diff(self.motor * self.open_sign) <= 0):
            raise ValueError("Jaw calibration must be strictly monotonic")
        guard = policy["closing_guard"]
        self.close_max_velocity = _close_max_velocity(policy)
        self.backoff_step_rad = _gripper_value(guard, "backoff_step_rad", 0., .1, 0.)
        self.max_backoff_rad = _gripper_value(guard, "max_backoff_rad", 0., .5, 0.)
        self.backoff_torque_ratio = _gripper_value(guard, "backoff_torque_ratio", 1., 3., 1.15)
        self.trip = float(guard["trip_torque_nm"])
        self.release_width = float(guard.get("release_opening_m", self.width[-1]))
        if not self.trip > 0 or not math.isfinite(self.trip) or not self.width[0] <= self.release_width <= self.width[-1]:
            raise ValueError("Invalid gripper torque guard")

    def opening(self, motor: float) -> float:
        return float(np.interp(motor * self.open_sign, self.motor * self.open_sign, self.width))

    def position(self, opening: float) -> float:
        return float(np.interp(opening, self.width, self.motor))


class MotionLimitError(ValueError):
    """An otherwise valid command crosses a calibrated motion limit."""


class HardwareMotion:
    """Limit targets in encoder coordinates and validate the interpolated tool path."""
    def __init__(self, kin: B601KinematicsNP, profile: dict[str, Any]):
        self.kin = kin
        self.cfg = kin.manifest
        limits = profile["limits"]
        self.lo = array([lim["min_position"] for lim in limits], (7,))
        self.hi = array([lim["max_position"] for lim in limits], (7,))
        self.speeds = array([lim["max_velocity"] for lim in limits], (7,))
        servo_v = profile.get("servo_max_velocity", [None] * 7)
        self.servo_speeds = array([self.speeds[i] if v is None else v for i, v in enumerate(servo_v)], (7,))
        self.servo_speeds[:6] = np.minimum(self.servo_speeds[:6], [1.0]*3 + [1.5, 1.5, 2.2])
        self.max_lead = min(float(profile.get("servo_max_lead_rad", 0.16)), 0.25)
        if (np.any(self.hi - self.lo <= 2 * ENCODER_MARGIN_RAD) or np.any(self.speeds <= 0)
                or np.any(self.servo_speeds <= 0) or not self.max_lead > 0):
            raise ValueError("Invalid encoder limits or velocities")
        arm_lead = profile.get("arm_pos_lead_s", [0.0] * 6)
        if (not isinstance(arm_lead, Sequence) or isinstance(arm_lead, (str, bytes)) or len(arm_lead) != 6
                or any(isinstance(v, bool) or not isinstance(v, Real) or not 0.0 <= v <= 0.8 for v in arm_lead)):
            raise ValueError("arm_pos_lead_s must contain six finite numbers in [0.0, 0.8]")
        self.arm_lead_s = array(arm_lead, (6,))
        gripper_policy = profile.get("gripper_policy") or {}
        self.jaw_lead_s = _gripper_value(gripper_policy, "pos_lead_s", 0., .5, 0.)
        self.jaw_close_lead_max_rad = _gripper_value(gripper_policy, "close_lead_max_rad", 0., 2.)
        self.jaw_close_max_velocity = _close_max_velocity(gripper_policy)
        self.max_jaw_opening_m = None
        self.approach_gate_dist_m = self.approach_gate_min_opening_m = None
        gate = gripper_policy.get("approach_gate")
        if gate is not None:
            if not isinstance(gate, dict):
                raise ValueError("gripper_policy.approach_gate must be a dict")
            dist = gate.get("min_approach_m")
            opening = gate.get("min_opening_m")
            jaw_min, jaw_max = self.cfg["jaw_limits_m"]
            if isinstance(dist, bool) or not isinstance(dist, Real) or not 0.0 < dist <= 0.25:
                raise ValueError("approach_gate.min_approach_m must be a finite number in (0.0, 0.25]")
            if isinstance(opening, bool) or not isinstance(opening, Real) or not jaw_min <= opening <= jaw_max:
                raise ValueError(f"approach_gate.min_opening_m must be a finite number in [{jaw_min}, {jaw_max}]")
            self.approach_gate_dist_m = float(dist)
            self.approach_gate_min_opening_m = float(opening)
        self.dt = 1 / self.cfg["policy_hz"]
        ws = profile["workspace"]
        self.points = np.vstack((kin.tool_points, np.asarray(ws["check_points_end_m"]).reshape(-1, 3)))
        camera = (profile.get("camera_mount") or {}).get("offset_m")
        if camera is not None:
            self.points = np.vstack((self.points, array(camera, (3,))))
        array(self.points, (len(self.points), 3))
        self.floor = max(kin.floor, array(ws["floor_z_m"], ()).item())
        self.transfer_floor = max(.040, array(ws.get("transfer_floor_z_m", .040), ()).item())
        self.box_lo, self.box_hi = array(ws["box_min_m"], (3,)), array(ws["box_max_m"], (3,))
        self.keepouts = [(array(box["min_m"], (3,)), array(box["max_m"], (3,)))
                         for box in ws.get("keepout_boxes", ())]
        self.reach = ws.get("max_reach_m")
        if self.reach is not None and not 0 < self.reach < math.inf:
            raise ValueError("Invalid shoulder reach")
        if np.any(self.box_lo >= self.box_hi) or any(np.any(lo > hi) for lo, hi in self.keepouts):
            raise ValueError("Invalid workspace bounds")
        self.home = array(profile["home_positions"][:6], (6,))

    def clearance(self, hw: np.ndarray) -> float:
        _, wrist, end, *_ = self.kin.forward_kinematics(self.kin.hw_to_model(hw[:6]))
        return float(end[2] - self.kin.base[2] + (self.points @ quat_matrix(wrist)[2]).min())

    def check_path(self, start: np.ndarray, goal: np.ndarray, *, transfer=False, policy=False) -> None:
        start, goal = array(start, (7,)), array(goal, (7,))
        start_model = self.kin.hw_to_model(start[:6])
        goal_model = self.kin.hw_to_model(goal[:6])
        sag_tol = TRANSFER_SAG_TOL_RAD if transfer else JOINT_SAG_TOL_RAD
        if outside_bounds(start_model, self.kin.lower - sag_tol, self.kin.upper + sag_tol):
            raise MotionLimitError("joint_limits")

        tol = ENCODER_RESOLUTION_RAD
        if not np.allclose(start[:6], goal[:6], atol=1e-9, rtol=0):
            # A held encoder reading can straddle a stop. A new joint target must land inside it.
            goal_tol = np.where(goal[:6] == start[:6], tol, 0.)
            if outside_bounds(goal_model, self.kin.lower - goal_tol, self.kin.upper + goal_tol):
                raise MotionLimitError("joint_limits")
        # Include the measured start in the sampled segment, even when holding at a stop.
        seg_lo = np.minimum(self.kin.lower, start_model) - tol
        seg_hi = np.maximum(self.kin.upper, start_model) + tol

        enc_lo, enc_hi = self.lo, self.hi
        if not np.array_equal(start, goal):
            margin_lo, margin_hi = self.lo + ENCODER_MARGIN_RAD, self.hi - ENCODER_MARGIN_RAD
            # During an arm-only transfer J7 is a measurement, not a new command.
            # A stationary open/closed jaw still has to lie inside the hard limits.
            if transfer and start[6] == goal[6]:
                margin_lo[6], margin_hi[6] = self.lo[6], self.hi[6]
            if outside_bounds(goal, margin_lo, margin_hi):
                raise MotionLimitError("encoder_limits")
            enc_lo = np.maximum(self.lo, np.minimum(margin_lo, start - tol))
            enc_hi = np.minimum(self.hi, np.maximum(margin_hi, start + tol))

        if policy:
            if self.cfg.get("format") == "student6d_rgbm_gru":
                def workspace_coords(tcp):
                    x, y, z = tcp - self.kin.base
                    return np.array([math.hypot(x, y), z])

                ws_min = np.array([0., self.floor])
                ws_max = array([self.cfg["r_ws_max_m"], self.cfg["z_max_base_m"]], (2,))
            else:
                def workspace_coords(tcp):
                    return tcp

                ws_min = array(self.cfg["ws_min"], (3,))
                ws_max = array(self.cfg["ws_max"], (3,))
            start_fk = self.kin.forward_kinematics(start_model)
            start_tcp = workspace_coords(start_fk[0])
            if outside_bounds(start_tcp, ws_min - WORKSPACE_SAG_TOL_M, ws_max + WORKSPACE_SAG_TOL_M):
                raise MotionLimitError("tcp_workspace")
            # Allow holding or recovering from overshoot, but cap the entire path at the measured start.
            ws_lo = np.minimum(ws_min, start_tcp) - 1e-4
            ws_hi = np.maximum(ws_max, start_tcp) + 1e-4

        floor = max(self.transfer_floor, self.floor) if transfer else self.floor
        steps = max(1, math.ceil(np.abs(goal[:6] - start[:6]).max() / .02))
        for i, q in enumerate(np.linspace(start, goal, steps + 1)):
            if outside_bounds(q, enc_lo, enc_hi):
                raise MotionLimitError("encoder_limits")
            model = self.kin.hw_to_model(q[:6])
            if outside_bounds(model, seg_lo, seg_hi):
                raise MotionLimitError("joint_limits")
            tcp, wrist, end, *_ = start_fk if policy and i == 0 else self.kin.forward_kinematics(model)
            pos = end - self.kin.base
            rotation = quat_matrix(wrist)
            points = pos + self.points @ rotation.T
            if points[:, 2].min() < floor:
                raise MotionLimitError("floor_guard")
            if np.any(points < self.box_lo) or np.any(points > self.box_hi):
                raise MotionLimitError("workspace_box")
            if self.reach is not None and math.hypot(np.linalg.norm(pos[:2]) - .0200, pos[2] - .1402) > self.reach:
                raise MotionLimitError("shoulder_reach")
            for lower, upper in self.keepouts:
                if np.any(np.all((points >= lower) & (points <= upper), axis=1)):
                    raise MotionLimitError("keepout_box")
            if policy:
                if outside_bounds(workspace_coords(tcp), ws_lo, ws_hi):
                    raise MotionLimitError("tcp_workspace")
                if -rotation[2, 0] < math.cos(math.radians(self.cfg["max_tilt_deg"])):
                    raise MotionLimitError("tilt_guard")

    def _rate_limited_step(self, start, desired):
        step = self.servo_speeds * self.dt
        dq = desired - start
        # Scale the coupled IK step together so wrist compensation cannot outrun the arm.
        scale = min(1.0, float(np.min(step[:6] / np.maximum(np.abs(dq[:6]), 1e-12))))
        goal = start.copy()
        goal[:6] = start[:6] + scale * dq[:6]
        goal[6] = start[6] + float(np.clip(dq[6], -step[6], step[6]))
        return goal

    def limit_step(self, measured: np.ndarray, commanded: np.ndarray, desired: np.ndarray) -> np.ndarray:
        goal = self._rate_limited_step(commanded, desired)
        goal[:6] = np.clip(goal[:6], measured[:6] - self.max_lead, measured[:6] + self.max_lead)
        return goal

    def policy_target(
        self, q_model: np.ndarray, opening: float, action: np.ndarray, measured: np.ndarray,
        commanded: np.ndarray, jaw: JawCalibration, closing_blocked: bool,
        approach_distance_m: float | None = None, *, max_opening_m: float | None = None,
    ) -> tuple[np.ndarray, bool, str]:
        """Validate the actual limited encoder segment on each attempt of the decoder."""
        caps = [v for v in (self.max_jaw_opening_m, max_opening_m) if v is not None]
        cap_m = None
        if caps:
            if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v <= 0 for v in caps):
                raise ValueError("max_opening_m must be a finite positive number")
            jaw_min, jaw_max = self.cfg["jaw_limits_m"]
            cap_m = float(np.clip(min(caps), jaw_min, jaw_max))
        goal = measured.copy()
        guard_jaw = False
        use_arm_lead = np.any(self.arm_lead_s > 0.0)

        def check_paths(target):
            self.check_path(measured, target, policy=True)
            self.check_path(commanded, target, policy=True)

        def check_target(candidate, jaw_goal):
            nonlocal goal, guard_jaw
            current_width = jaw.opening(measured[6])
            # Narrowing to the ceiling is a closing move even if the policy requested full opening.
            if cap_m is not None:
                jaw_goal = min(jaw_goal, cap_m)
            guard_jaw = closing_blocked and jaw_goal < current_width
            approach_floor_m = None
            if (self.approach_gate_dist_m is not None and approach_distance_m is not None
                    and math.isfinite(approach_distance_m) and approach_distance_m > self.approach_gate_dist_m):
                # A distance spike during lift must never open a grasped jaw.
                approach_floor_m = min(current_width, self.approach_gate_min_opening_m)
                if cap_m is not None:
                    approach_floor_m = min(approach_floor_m, cap_m)
                jaw_goal = max(jaw_goal, approach_floor_m)
            j7_ref = measured[6] if guard_jaw else jaw.position(jaw_goal)
            if not guard_jaw:
                # The nominal DM opening curve spans the full configured motor stroke.
                j7_ref = np.clip(j7_ref, self.lo[6] + ENCODER_MARGIN_RAD, self.hi[6] - ENCODER_MARGIN_RAD)
            desired = np.r_[self.kin.model_to_hw(candidate), j7_ref]
            if use_arm_lead:
                # The previous arm command already includes lead. J7 still steps from its command.
                goal = self._rate_limited_step(np.r_[measured[:6], commanded[6]], desired)
            else:
                goal = self.limit_step(measured, commanded, desired)
            if guard_jaw:
                goal[6] = measured[6]
            elif self.jaw_lead_s > 0.0:
                jaw_min, jaw_max = self.cfg["jaw_limits_m"]
                cmd6 = float(np.clip(action[6], -1.0, 1.0))
                jaw_des = jaw_min + (jaw_max - jaw_min) * (cmd6 + 1.0) / 2.0
                if approach_floor_m is not None:
                    jaw_des = max(jaw_des, approach_floor_m)
                if cap_m is not None:
                    jaw_des = min(jaw_des, cap_m)
                j7_des = jaw.position(jaw_des)
                closing_j7 = jaw.open_sign * (j7_ref - measured[6]) < 0
                vmax = self.servo_speeds[6]
                if closing_j7 and self.jaw_close_max_velocity is not None:
                    vmax = min(vmax, self.jaw_close_max_velocity)
                v7_des = float(np.clip((j7_ref - measured[6]) / self.dt, -vmax, vmax))
                lead_rad = v7_des * self.jaw_lead_s
                if closing_j7 and self.jaw_close_lead_max_rad is not None:
                    cap = self.jaw_close_lead_max_rad
                    lead_rad = float(np.clip(lead_rad, -cap, cap))
                j7_ff = j7_ref + lead_rad
                j7_ff = np.clip(j7_ff, min(j7_ref, j7_des), max(j7_ref, j7_des))
                # POS_VEL limits J7 speed. Reapplying the command step limit would remove the lead.
                goal[6] = np.clip(j7_ff, self.lo[6] + ENCODER_MARGIN_RAD, self.hi[6] - ENCODER_MARGIN_RAD)
            # A failed reference must reach the decoder's floor-slide retry before adding lead.
            check_paths(goal)
            if not use_arm_lead:
                return

            ref6, goal_j7 = goal[:6], goal[6]
            delta6 = ref6 - measured[:6]
            raw_lead6 = (delta6 / self.dt) * self.arm_lead_s
            total6 = delta6 + raw_lead6
            lead_cap = min(1.0, float(np.min(self.max_lead / np.maximum(np.abs(total6), 1e-12))))
            # Scale from feedback to preserve the relative joint gains during backoff.
            scaled_total6 = lead_cap * total6
            for beta in (1.0, 0.75, 0.5, 0.25, 0.125, 0.0):
                cand_goal = np.r_[measured[:6] + beta * scaled_total6, goal_j7]
                try:
                    check_paths(cand_goal)
                except MotionLimitError:
                    if beta == 0.0:
                        raise
                    continue
                goal = cand_goal
                break

        _, _, ok, reason = self.kin.decode_6dof_action(q_model, opening, action, check_target=check_target)
        return goal if ok else measured.copy(), ok, "gripper_torque" if ok and guard_jaw else reason


def validate_motion_config(cfg: dict[str, Any], jaw: JawCalibration) -> None:
    expected_components = ["dx", "dy", "dz", "drx", "dry", "drz", "gripper", "enable_motion"]
    if cfg["components"] != expected_components:
        raise ValueError("Unexpected policy action ordering")
    limits = array([cfg["policy_hz"], cfg["trans_limit_m"], cfg["rot_limit_rad"], cfg["ik_damping"],
                    cfg.get("max_aperture_speed_m_s", .06)], (5,))
    if np.any(limits <= 0) or not 0 < cfg["max_tilt_deg"] <= 180 or not math.isfinite(cfg["enable_threshold"]):
        raise ValueError("Invalid action limits")
    if np.any(array(cfg["ws_min"], (3,)) >= array(cfg["ws_max"], (3,))):
        raise ValueError("Invalid policy workspace")
    if cfg.get("format") == "student6d_rgbm_gru":
        radius, height = array([cfg["r_ws_max_m"], cfg["z_max_base_m"]], (2,))
        if radius <= 0 or height <= cfg["floor_base_z_m"]:
            raise ValueError("Invalid cylindrical workspace")
    closed, opened = array(cfg["jaw_limits_m"], (2,))
    if not 0 <= closed < opened or not jaw.width[0] <= closed < opened <= jaw.width[-1]:
        raise ValueError("Jaw calibration must cover the trained aperture range")

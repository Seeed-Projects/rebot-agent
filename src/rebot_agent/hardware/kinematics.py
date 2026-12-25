"""Shared B601 FK/IK kinematics and minimum-jerk trajectory helpers.

Uses Pinocchio when available (exact match with `ReBotB601Adapter`), and falls back
cleanly to the zero-extra-dependency pure-NumPy `URDFKinematicChain` damped-least-squares
solver so `MujocoB601Adapter` never requires optional hardware or simulator packages.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from rebot_agent.vision.kinematics import URDFKinematicChain, rpy_to_matrix


def _rotmat_to_rpy(rot: np.ndarray) -> list[float]:
    sy = math.sqrt(float(rot[0, 0] ** 2 + rot[1, 0] ** 2))
    if sy >= 1e-6:
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        pitch = math.atan2(float(-rot[2, 0]), sy)
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        roll = math.atan2(float(-rot[1, 2]), float(rot[1, 1]))
        pitch = math.atan2(float(-rot[2, 0]), sy)
        yaw = 0.0
    return [float(roll), float(pitch), float(yaw)]


def _rotation_error_vec(r_target: np.ndarray, r_cur: np.ndarray) -> np.ndarray:
    """Axis-angle orientation error in base_link frame from `r_cur` to `r_target`."""
    r_err = r_target @ r_cur.T
    trace = float(np.clip(np.trace(r_err), -1.0, 3.0))
    cos_a = float(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
    angle = math.acos(cos_a)
    skew = np.array(
        [
            r_err[2, 1] - r_err[1, 2],
            r_err[0, 2] - r_err[2, 0],
            r_err[1, 0] - r_err[0, 1],
        ],
        dtype=np.float64,
    )
    if angle < 1e-5:
        return 0.5 * skew
    sin_a = math.sin(angle)
    if abs(sin_a) < 1e-5:
        return 0.5 * skew
    return (angle / (2.0 * sin_a)) * skew


def build_6dof_ik_seeds(
    xyz_m: list[float] | np.ndarray,
    rpy_rad: list[float] | np.ndarray,
    q_seed: list[float] | np.ndarray,
    *,
    dof: int = 6,
) -> list[np.ndarray]:
    """Generate ordered multi-branch IK seeds starting from `q_seed` (minimum-motion first).

    Helps 6-DoF damped-least-squares solvers escape local minima when transitioning between
    top-down (`pitch=+pi/2`) and horizontal side-hold (`pitch=0`) or near the `J6 = ±pi` seam.
    """
    q0 = np.asarray(q_seed, dtype=np.float64).reshape(-1)[:dof]
    seeds: list[np.ndarray] = [q0.copy()]
    if dof < 6:
        return seeds

    x, y = float(xyz_m[0]), float(xyz_m[1])
    roll, pitch, yaw = float(rpy_rad[0]), float(rpy_rad[1]), float(rpy_rad[2])
    radial = math.atan2(y, x) if (abs(x) + abs(y)) > 1e-4 else 0.0
    # Wrap (radial - yaw) to [-pi, pi] and clamp into J5's [-1.5, 1.5] range
    d_yaw = math.atan2(math.sin(radial - yaw), math.cos(radial - yaw))
    j5_hint = max(-1.50, min(1.50, d_yaw))
    j1_side = max(-2.70, min(2.70, radial - 0.5 * j5_hint))

    j6_cands: list[float] = [max(-3.05, min(3.05, roll))]
    if abs(roll) > 2.3:
        j6_cands.extend([3.05, -3.05])
    elif abs(roll) > 0.25:
        j6_cands.append(0.0)

    if abs(pitch) < 0.75:
        # Horizontal / side-hold postures (pitch ~ 0): try elbow-down & elbow-neutral branches
        arm_templates = [
            (radial, -1.65, -0.15, -1.50, j5_hint),
            (j1_side, -2.15, -0.55, -1.55, j5_hint),
            (radial, -1.15, -0.35, -0.85, j5_hint),
            (j1_side, -1.85, -0.25, -1.55, -j5_hint),
            (radial, -0.85, -1.10, 0.25, 0.0),
        ]
    else:
        # Top-down / steep pitch postures (pitch ~ +pi/2)
        arm_templates = [
            (radial, -1.50, -1.35, 1.35, 0.0),
            (radial, -1.10, -1.20, 1.05, j5_hint),
            (radial, -1.80, -0.90, 1.20, 0.0),
        ]

    for j6 in j6_cands:
        for j1, j2, j3, j4, j5 in arm_templates:
            seeds.append(np.array([j1, j2, j3, j4, j5, j6], dtype=np.float64))
    return seeds


def orientation_error_rad(r_target: np.ndarray, r_actual: np.ndarray) -> float:
    """Return geodesic SO(3) angle error in radians between two 3x3 rotation matrices."""
    trace = float(np.clip(np.trace(r_target.T @ r_actual), -1.0, 3.0))
    return math.acos(float(np.clip((trace - 1.0) * 0.5, -1.0, 1.0)))


def minimum_jerk_points(
    q_start: np.ndarray,
    q_end: np.ndarray,
    *,
    max_joint_vel_rad_s: float,
    step_hz: float = 50.0,
    min_duration_sec: float = 0.25,
) -> tuple[np.ndarray, float]:
    """Generate smooth zero-endpoint-velocity minimum-jerk joint waypoints."""
    delta = q_end - q_start
    max_delta = float(np.max(np.abs(delta))) if delta.size else 0.0
    if max_delta < 1e-4:
        return np.vstack([q_end]), 0.0

    duration = max(min_duration_sec, (1.875 * max_delta) / max(0.05, max_joint_vel_rad_s))
    steps = max(2, int(math.ceil(duration * step_hz)) + 1)
    u = np.linspace(0.0, 1.0, steps)
    s = 10.0 * (u**3) - 15.0 * (u**4) + 6.0 * (u**5)
    traj = q_start[None, :] + s[:, None] * delta[None, :]
    return traj, duration


class B601Kinematics:
    """B601-DM/RS FK/IK wrapper (Pinocchio preferred, pure-NumPy URDF DLS fallback)."""

    def __init__(
        self,
        urdf_path: Path,
        *,
        ee_frame: str = "end_link",
        dof: int = 6,
        root_dir: Path | None = None,
    ) -> None:
        if not urdf_path.is_file():
            raise FileNotFoundError(f"B601 URDF not found: {urdf_path}")
        self._urdf_path = urdf_path
        self._ee_frame = ee_frame
        self._dof = dof
        self._pin_impl: Any = None
        self._urdf_chain: URDFKinematicChain | None = None

        # Prefer Pinocchio + reBotArm_control_py when available (identical to real B601 driver)
        try:
            sdk_root = (root_dir or Path.cwd()) / "third_party" / "reBotArm_control_py"
            if sdk_root.is_dir() and str(sdk_root.resolve()) not in sys.path:
                sys.path.insert(0, str(sdk_root.resolve()))
            import pinocchio as pin
            from reBotArm_control_py.kinematics import compute_fk, pad_q_for_model
            from reBotArm_control_py.kinematics.inverse_kinematics import (
                IKParams,
                pos_rot_to_se3,
                solve_ik,
            )

            model = pin.buildModelFromUrdf(str(urdf_path))
            ee_id = model.getFrameId(ee_frame)
            if ee_id < model.nframes:
                self._pin_impl = (
                    pin,
                    model,
                    model.createData(),
                    ee_id,
                    compute_fk,
                    pad_q_for_model,
                    pos_rot_to_se3,
                    solve_ik,
                    IKParams(max_iter=250, tolerance=1e-4, step_size=0.5, damping=1e-5),
                )
        except Exception:
            self._pin_impl = None

        if self._pin_impl is None:
            self._urdf_chain = URDFKinematicChain(
                urdf_path=urdf_path,
                base_link="base_link",
                camera_mount_link="link6",
            )

    @property
    def backend_name(self) -> str:
        return "pinocchio" if self._pin_impl is not None else "urdf_numpy"

    def fk(self, q_arm: list[float] | np.ndarray) -> tuple[list[float], list[float]]:
        q_arr = np.asarray(q_arm, dtype=np.float64).reshape(-1)[: self._dof]
        if self._pin_impl is not None:
            pin, model, _data, _ee_id, compute_fk, pad_q, *_ = self._pin_impl
            q_pad = pad_q(model, q_arr, self._dof)
            pos, rot, _ = compute_fk(model, q_pad, frame_name=self._ee_frame)
            rpy = pin.rpy.matrixToRpy(rot)
            return (
                [float(pos[0]), float(pos[1]), float(pos[2])],
                [float(rpy[0]), float(rpy[1]), float(rpy[2])],
            )
        assert self._urdf_chain is not None
        T_ee = self._urdf_chain.ee_pose(q_arr)
        return (
            [float(T_ee[0, 3]), float(T_ee[1, 3]), float(T_ee[2, 3])],
            _rotmat_to_rpy(T_ee[:3, :3]),
        )

    def ik(
        self,
        xyz_m: list[float],
        rpy_rad: list[float] | None,
        q_seed: list[float] | np.ndarray,
        *,
        require_orientation: bool = False,
    ) -> tuple[bool, list[float], float]:
        q_arr = np.asarray(q_seed, dtype=np.float64).reshape(-1)[: self._dof]
        pos = np.asarray(xyz_m, dtype=np.float64).reshape(3)

        if self._pin_impl is not None:
            _pin, model, data, ee_id, _fk, pad_q, pos_rot_to_se3, solve_ik, params = self._pin_impl
            if rpy_rad is not None:
                target = pos_rot_to_se3(pos, roll=rpy_rad[0], pitch=rpy_rad[1], yaw=rpy_rad[2])
                r_tgt = rpy_to_matrix(rpy_rad)
                best_sol: tuple[float, list[float], float] | None = None
                seeds = build_6dof_ik_seeds(pos, rpy_rad, q_arr, dof=self._dof)
                for idx, seed in enumerate(seeds):
                    q_pad = pad_q(model, seed, self._dof)
                    res = solve_ik(
                        model, data, ee_id, target, q_pad, params,
                        controlled_joints=self._dof, position_only=False,
                    )
                    if res.success:
                        q_cand = [float(v) for v in res.q[: self._dof]]
                        fk_xyz, fk_rpy = self.fk(q_cand)
                        pos_err = float(np.linalg.norm(np.asarray(fk_xyz) - pos))
                        rot_err = orientation_error_rad(r_tgt, rpy_to_matrix(fk_rpy))
                        if pos_err <= 0.008 and rot_err <= math.radians(5.0):
                            if idx == 0:
                                return True, q_cand, float(res.error)
                            cost = float(np.linalg.norm(np.asarray(q_cand) - q_arr))
                            if best_sol is None or cost < best_sol[0]:
                                best_sol = (cost, q_cand, float(res.error))
                if best_sol is not None:
                    return True, best_sol[1], best_sol[2]
                if require_orientation:
                    return False, [float(v) for v in q_arr], float("inf")
            q_pad = pad_q(model, q_arr, self._dof)
            target_pos = pos_rot_to_se3(pos)
            res_pos = solve_ik(
                model, data, ee_id, target_pos, q_pad, params,
                controlled_joints=self._dof, position_only=True,
            )
            return bool(res_pos.success), [float(v) for v in res_pos.q[: self._dof]], float(res_pos.error)

        # Pure-NumPy damped-least-squares fallback
        assert self._urdf_chain is not None
        chain = self._urdf_chain
        if rpy_rad is not None:
            r_tgt = rpy_to_matrix(rpy_rad)
            seeds = build_6dof_ik_seeds(pos, rpy_rad, q_arr, dof=self._dof)
            for seed in seeds:
                ok, q_sol, err = self._solve_numpy_ik(
                    chain, pos, r_tgt, seed, require_orientation=require_orientation
                )
                if ok:
                    return True, q_sol, err
            if require_orientation:
                return False, [float(v) for v in q_arr], float("inf")
        return self._solve_numpy_ik(chain, pos, None, q_arr)

    @staticmethod
    def _solve_numpy_ik(
        chain: URDFKinematicChain,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None,
        q_seed: np.ndarray,
        *,
        max_iter: int = 200,
        tol: float = 1.5e-3,
        lam: float = 0.04,
        require_orientation: bool = False,
    ) -> tuple[bool, list[float], float]:
        q = np.clip(q_seed.copy(), chain.q_min, chain.q_max)
        err_norm = float("inf")
        for _ in range(max_iter):
            T = chain.ee_pose(q)
            e_pos = target_pos - T[:3, 3]
            if target_rot is not None:
                e_rot = _rotation_error_vec(target_rot, T[:3, :3])
                err = np.concatenate([e_pos, e_rot])
                J = chain.ee_geometric_jacobian(q)
            else:
                err = e_pos
                J = chain.ee_geometric_jacobian(q)[:3, :]
            err_norm = float(np.linalg.norm(err))
            if err_norm <= tol:
                return True, [float(v) for v in q], err_norm
            dq = chain.dls_solve(J, err, lam=lam)
            peak = float(np.max(np.abs(dq)))
            if peak > 0.20:
                dq *= 0.20 / peak
            q = np.clip(q + 0.6 * dq, chain.q_min, chain.q_max)
        T_end = chain.ee_pose(q)
        pos_err = float(np.linalg.norm(target_pos - T_end[:3, 3]))
        if target_rot is not None and require_orientation:
            rot_err = orientation_error_rad(target_rot, T_end[:3, :3])
            return (pos_err <= 0.008 and rot_err <= math.radians(5.0)), [float(v) for v in q], err_norm
        return pos_err <= 0.008, [float(v) for v in q], err_norm

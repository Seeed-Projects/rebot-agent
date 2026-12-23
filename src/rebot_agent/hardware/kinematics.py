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
    ) -> tuple[bool, list[float], float]:
        q_arr = np.asarray(q_seed, dtype=np.float64).reshape(-1)[: self._dof]
        pos = np.asarray(xyz_m, dtype=np.float64).reshape(3)

        if self._pin_impl is not None:
            _pin, model, data, ee_id, _fk, pad_q, pos_rot_to_se3, solve_ik, params = self._pin_impl
            q_pad = pad_q(model, q_arr, self._dof)
            if rpy_rad is not None:
                target = pos_rot_to_se3(pos, roll=rpy_rad[0], pitch=rpy_rad[1], yaw=rpy_rad[2])
                res = solve_ik(
                    model, data, ee_id, target, q_pad, params,
                    controlled_joints=self._dof, position_only=False,
                )
                if res.success:
                    return True, [float(v) for v in res.q[: self._dof]], float(res.error)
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
            ok, q_sol, err = self._solve_numpy_ik(chain, pos, rpy_to_matrix(rpy_rad), q_arr)
            if ok:
                return True, q_sol, err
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
        pos_err = float(np.linalg.norm(target_pos - chain.ee_pose(q)[:3, 3]))
        return pos_err <= 0.008, [float(v) for v in q], err_norm

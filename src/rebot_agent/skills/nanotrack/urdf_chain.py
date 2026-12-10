"""Pure-Python URDF forward kinematics and geometric Jacobian.

Parses any serial revolute-joint chain from a URDF file so switching between
reBot Arm B601-DM, B601-RS, or future 6-DOF arms requires zero hardcoded signs
or link lengths and avoids heavyweight Pinocchio runtime dependencies on ARM.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    """Convert fixed-axis XYZ roll-pitch-yaw (URDF convention) to 3x3 matrix."""
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def make_transform(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    """Build 4x4 homogeneous transform from translation xyz and URDF rpy."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rpy_to_matrix(rpy)
    T[:3, 3] = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
    return T


def axis_angle_transform(axis: np.ndarray, angle: float) -> np.ndarray:
    """Build 4x4 rotation matrix about a unit 3D axis using Rodrigues' formula."""
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    c = math.cos(angle)
    s = math.sin(angle)
    C = 1.0 - c
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
        ],
        dtype=np.float64,
    )
    return T


@dataclass(frozen=True)
class JointSpec:
    name: str
    joint_type: str  # revolute | continuous | fixed
    parent: str
    child: str
    origin_T: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    effort: float
    velocity: float


class URDFKinematicChain:
    """Serial kinematic chain parsed directly from a URDF XML file."""

    def __init__(
        self,
        urdf_path: Path | str,
        base_link: str = "base_link",
        camera_mount_link: str = "link6",
        camera_xyz: Sequence[float] = (0.0, 0.0, 0.18),
        camera_rpy: Sequence[float] = (0.0, 0.0, math.pi / 2.0),
    ) -> None:
        self.urdf_path = Path(urdf_path)
        self.base_link = base_link
        self.camera_mount_link = camera_mount_link
        self.T_cam_mount = make_transform(camera_xyz, camera_rpy)

        self._chain_joints: list[JointSpec] = self._parse_chain(self.urdf_path, base_link, camera_mount_link)
        self._actuated_indices: list[int] = [
            idx for idx, j in enumerate(self._chain_joints) if j.joint_type in ("revolute", "continuous")
        ]
        self.actuated_joints: list[JointSpec] = [self._chain_joints[idx] for idx in self._actuated_indices]
        self.num_joints: int = len(self.actuated_joints)
        self.q_min = np.array([j.lower for j in self.actuated_joints], dtype=np.float64)
        self.q_max = np.array([j.upper for j in self.actuated_joints], dtype=np.float64)

    @staticmethod
    def _parse_chain(urdf_path: Path, base_link: str, tip_link: str) -> list[JointSpec]:
        root = ET.parse(urdf_path).getroot()
        by_child: dict[str, JointSpec] = {}
        for j_elem in root.findall("joint"):
            j_type = j_elem.attrib.get("type", "fixed")
            parent = j_elem.find("parent").attrib["link"]
            child = j_elem.find("child").attrib["link"]
            origin_el = j_elem.find("origin")
            xyz = (
                [float(v) for v in origin_el.attrib.get("xyz", "0 0 0").split()]
                if origin_el is not None
                else [0.0, 0.0, 0.0]
            )
            rpy = (
                [float(v) for v in origin_el.attrib.get("rpy", "0 0 0").split()]
                if origin_el is not None
                else [0.0, 0.0, 0.0]
            )
            axis_el = j_elem.find("axis")
            axis_raw = np.array(
                [float(v) for v in axis_el.attrib.get("xyz", "0 0 1").split()]
                if axis_el is not None
                else [0.0, 0.0, 1.0],
                dtype=np.float64,
            )
            norm = float(np.linalg.norm(axis_raw))
            axis = axis_raw / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

            lim_el = j_elem.find("limit")
            if lim_el is not None:
                lower = float(lim_el.attrib.get("lower", -math.pi))
                upper = float(lim_el.attrib.get("upper", math.pi))
                effort = float(lim_el.attrib.get("effort", 20.0))
                velocity = float(lim_el.attrib.get("velocity", 10.0))
            else:
                lower, upper, effort, velocity = -math.pi, math.pi, 20.0, 10.0

            by_child[child] = JointSpec(
                name=j_elem.attrib["name"],
                joint_type=j_type,
                parent=parent,
                child=child,
                origin_T=make_transform(xyz, rpy),
                axis=axis,
                lower=lower,
                upper=upper,
                effort=effort,
                velocity=velocity,
            )

        chain_rev: list[JointSpec] = []
        cursor = tip_link
        visited: set[str] = set()
        while cursor != base_link:
            if cursor in visited or cursor not in by_child:
                raise ValueError(f"Cannot find URDF path from {base_link!r} to {tip_link!r} in {urdf_path}")
            visited.add(cursor)
            spec = by_child[cursor]
            chain_rev.append(spec)
            cursor = spec.parent
        chain_rev.reverse()
        return chain_rev

    def fk_joints(self, q: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """Compute world transforms for each actuated joint frame and the tip link.

        Returns:
            (actuated_transforms, T_tip)
        """
        q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
        if q_arr.size != self.num_joints:
            raise ValueError(f"Expected {self.num_joints} joint values, got {q_arr.size}")

        T = np.eye(4, dtype=np.float64)
        actuated_T: list[np.ndarray] = []
        act_idx = 0
        for spec in self._chain_joints:
            T = T @ spec.origin_T
            if spec.joint_type in ("revolute", "continuous"):
                T = T @ axis_angle_transform(spec.axis, float(q_arr[act_idx]))
                actuated_T.append(T.copy())
                act_idx += 1
        return actuated_T, T

    def mount_link_pose(self, q: np.ndarray) -> np.ndarray:
        """4x4 world transform of `camera_mount_link` (e.g. link6)."""
        _, T_tip = self.fk_joints(q)
        return T_tip

    def camera_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World pose `(p_cam, R_opt)` of the OpenCV optical camera frame.

        Columns of `R_opt` are optical axes in world coords:
            col 0 = image right (+x_opt)
            col 1 = image down  (+y_opt)
            col 2 = optical fwd (+z_opt)
        """
        T_cam = self.mount_link_pose(q) @ self.T_cam_mount
        return T_cam[:3, 3].copy(), T_cam[:3, :3].copy()

    def geometric_jacobian(
        self,
        q: np.ndarray,
        joints: Sequence[int] | None = None,
    ) -> np.ndarray:
        """6 x k geometric Jacobian in the optical camera frame: [v_opt; omega_opt]."""
        actuated_T, T_tip = self.fk_joints(q)
        T_cam = T_tip @ self.T_cam_mount
        p_cam = T_cam[:3, 3]
        R_opt = T_cam[:3, :3]

        indices = list(range(self.num_joints)) if joints is None else list(joints)
        cols: list[np.ndarray] = []
        for idx in indices:
            spec = self.actuated_joints[idx]
            A_i = actuated_T[idx]
            z_world = A_i[:3, :3] @ spec.axis
            p_i = A_i[:3, 3]
            Jv_world = np.cross(z_world, p_cam - p_i)
            Jw_world = z_world
            cols.append(np.concatenate([R_opt.T @ Jv_world, R_opt.T @ Jw_world]))
        return np.array(cols, dtype=np.float64).T  # 6 x k

    def task_jacobian(
        self,
        q: np.ndarray,
        joints: Sequence[int] = (0, 1, 2, 3),
    ) -> np.ndarray:
        """3 x k IBVS task Jacobian in optical frame for `[v_z, omega_x, omega_y]`."""
        J6 = self.geometric_jacobian(q, joints=joints)
        return J6[[2, 3, 4], :]

    @staticmethod
    def dls_solve(
        J: np.ndarray,
        task: np.ndarray,
        lam: float = 0.08,
        qdot_null: np.ndarray | None = None,
    ) -> np.ndarray:
        """Damped least-squares solver with optional nullspace posture objective."""
        m, n = J.shape
        JJt = J @ J.T + (lam * lam) * np.eye(m, dtype=np.float64)
        J_pinv = J.T @ np.linalg.inv(JJt)
        qdot = J_pinv @ task
        if qdot_null is not None:
            null_proj = np.eye(n, dtype=np.float64) - J_pinv @ J
            qdot = qdot + null_proj @ np.asarray(qdot_null, dtype=np.float64)
        return qdot

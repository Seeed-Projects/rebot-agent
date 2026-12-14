"""Pure-Python URDF kinematics, optical-frame Jacobians, camera geometry resolution,
and reusable single-shot camera displacement / pixel-aim inverse kinematics solvers.

Extracted and generalized from `/data/rebot_ws/camera_holder/backend/src/rebot_trackcam/kinematics/urdf_chain.py`.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from rebot_agent.vision.models import BUNDLED_TRACKING_ASSETS_DIR, CameraGeometryInfo

if TYPE_CHECKING:
    from rebot_agent.calibration.service import CalibrationService
    from rebot_agent.hardware.base import RobotAdapter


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
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_hfov(cls, width: int, height: int, hfov_deg: float = 78.0) -> CameraIntrinsics:
        w = max(int(width), 1)
        h = max(int(height), 1)
        half_rad = math.radians(max(min(hfov_deg, 150.0), 20.0)) * 0.5
        fx = (w * 0.5) / math.tan(half_rad)
        return cls(width=w, height=h, fx=fx, fy=fx, cx=w * 0.5, cy=h * 0.5)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.fx, self.fy, self.cx, self.cy)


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


@dataclass(frozen=True)
class ArmTrackingProfile:
    """Hardware-calibrated kinematics & safety profile for B601-DM or B601-RS visual servoing."""

    variant: str  # "DM" | "RS"
    urdf_filename: str
    base_link: str
    camera_mount_link: str
    camera_xyz: tuple[float, float, float]
    camera_rpy: tuple[float, float, float]
    servo_joint_indices: tuple[int, ...]
    ready_pose: tuple[float, float, float, float, float, float]
    joint_margin_rad: float
    j1_soft_limit_rad: float
    qdot_max: tuple[float, float, float, float, float, float]
    qddot_max: tuple[float, float, float, float, float, float]
    workspace_radius_m: tuple[float, float]
    workspace_z_min_m: float
    max_following_error_rad: float
    following_error_grace_s: float
    anti_lunge_dlogh: float
    anti_lunge_jump_diag: float


B601_DM_PROFILE = ArmTrackingProfile(
    variant="DM",
    urdf_filename="ReBot_Arm_DM.urdf",
    base_link="base_link",
    camera_mount_link="link6",
    camera_xyz=(0.0, 0.0, 0.18),
    camera_rpy=(0.0, 0.0, math.pi / 2.0),
    servo_joint_indices=(0, 1, 2, 3, 4),  # J1..J5 5-axis coordination, J6 locked level
    ready_pose=(0.0, -0.70, -1.00, 0.30, 0.0, 0.0),
    joint_margin_rad=0.087,
    j1_soft_limit_rad=2.650,
    qdot_max=(1.2, 0.7, 0.7, 0.8, 0.8, 0.5),
    qddot_max=(4.5, 2.5, 2.5, 3.0, 3.0, 2.0),
    workspace_radius_m=(0.15, 0.65),
    workspace_z_min_m=0.14,
    max_following_error_rad=0.24,
    following_error_grace_s=0.60,
    anti_lunge_dlogh=0.15,
    anti_lunge_jump_diag=0.50,
)

B601_RS_PROFILE = ArmTrackingProfile(
    variant="RS",
    urdf_filename="ReBot_Arm_RS.urdf",
    base_link="base_link",
    camera_mount_link="link6",
    camera_xyz=(0.0, 0.0, 0.19),
    camera_rpy=(0.0, 0.0, math.pi / 2.0),
    servo_joint_indices=(0, 1, 2, 3),  # J1..J4 4-axis coordination, J5/J6 locked
    ready_pose=(0.0, 1.17, 1.20, 0.0, 0.0, 0.0),
    joint_margin_rad=0.087,
    j1_soft_limit_rad=2.094,
    qdot_max=(1.5, 0.8, 0.8, 0.8, 0.5, 0.5),
    qddot_max=(5.0, 2.5, 2.5, 3.0, 2.0, 2.0),
    workspace_radius_m=(0.18, 0.68),
    workspace_z_min_m=0.14,
    max_following_error_rad=0.24,
    following_error_grace_s=0.60,
    anti_lunge_dlogh=0.15,
    anti_lunge_jump_diag=0.50,
)


def detect_arm_variant(model_name: str) -> str:
    """Resolve B601 variant ('DM' or 'RS') from hardware model string."""
    upper = str(model_name or "").upper()
    if upper.endswith("-RS") or "_RS" in upper or "B601-RS" in upper or upper == "RS":
        return "RS"
    if upper.endswith("-DM") or "_DM" in upper or "B601-DM" in upper or upper == "DM":
        return "DM"
    raise ValueError(f"Unsupported B601 model variant for URDF kinematics: {model_name!r} (expected DM or RS)")


def get_arm_tracking_profile(model_name: str, *, ready_pose: Sequence[float] | None = None) -> ArmTrackingProfile:
    """Return the calibrated tracking profile for B601-DM or B601-RS."""
    variant = detect_arm_variant(model_name)
    base = B601_RS_PROFILE if variant == "RS" else B601_DM_PROFILE
    if ready_pose is not None and len(ready_pose) == 6:
        rp = tuple(float(v) for v in ready_pose)
        return ArmTrackingProfile(
            variant=base.variant,
            urdf_filename=base.urdf_filename,
            base_link=base.base_link,
            camera_mount_link=base.camera_mount_link,
            camera_xyz=base.camera_xyz,
            camera_rpy=base.camera_rpy,
            servo_joint_indices=base.servo_joint_indices,
            ready_pose=rp,
            joint_margin_rad=base.joint_margin_rad,
            j1_soft_limit_rad=base.j1_soft_limit_rad,
            qdot_max=base.qdot_max,
            qddot_max=base.qddot_max,
            workspace_radius_m=base.workspace_radius_m,
            workspace_z_min_m=base.workspace_z_min_m,
            max_following_error_rad=base.max_following_error_rad,
            following_error_grace_s=base.following_error_grace_s,
            anti_lunge_dlogh=base.anti_lunge_dlogh,
            anti_lunge_jump_diag=base.anti_lunge_jump_diag,
        )
    return base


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
            parent_el = j_elem.find("parent")
            child_el = j_elem.find("child")
            if parent_el is None or child_el is None:
                continue
            parent = parent_el.attrib["link"]
            child = child_el.attrib["link"]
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
        """Compute world transforms for each actuated joint frame and the tip link."""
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


def build_urdf_chain(
    model_name: str,
    *,
    camera_xyz: Sequence[float] | None = None,
    camera_rpy: Sequence[float] | None = None,
    urdf_dir: Path | None = None,
) -> tuple[URDFKinematicChain, ArmTrackingProfile]:
    """Build URDFKinematicChain for B601-DM or B601-RS from bundled URDF assets."""
    profile = get_arm_tracking_profile(model_name)
    base_dir = urdf_dir or BUNDLED_TRACKING_ASSETS_DIR
    urdf_path = base_dir / profile.urdf_filename
    if not urdf_path.is_file():
        raise FileNotFoundError(f"URDF asset not found: {urdf_path}")
    chain = URDFKinematicChain(
        urdf_path=urdf_path,
        base_link=profile.base_link,
        camera_mount_link=profile.camera_mount_link,
        camera_xyz=camera_xyz if camera_xyz is not None else profile.camera_xyz,
        camera_rpy=camera_rpy if camera_rpy is not None else profile.camera_rpy,
    )
    return chain, profile


def resolve_camera_geometry(
    *,
    calibration: CalibrationService | None,
    robot: RobotAdapter,
    model_name: str,
    width: int,
    height: int,
    source: str = "",
    world_calibration_version: str | None = None,
    default_hfov_deg: float = 78.0,
    allow_nominal_urdf_fallback: bool = True,
) -> tuple[URDFKinematicChain, ArmTrackingProfile, CameraIntrinsics, CameraGeometryInfo]:
    """Resolve camera intrinsics and wrist extrinsic with strict calibration priority
    and honest nominal URDF fallback when eye-in-hand calibration is not yet performed.
    """
    ready_preset = robot.get_preset_joints("look_forward")
    chain, profile = build_urdf_chain(model_name)
    profile = get_arm_tracking_profile(model_name, ready_pose=ready_preset)

    # 1. Prefer verified active eye-in-hand calibration bundle when present & matching
    bundle = calibration.active_bundle if calibration is not None else None
    if (
        bundle is not None
        and bundle.is_calibrated
        and (bundle.is_simulation == robot.is_simulation)
        and (
            world_calibration_version is None
            or bundle.calibration_version == world_calibration_version
        )
        and (not source or bundle.source_type.value == source)
        and bundle.hand_eye_mode.value == "eye_in_hand"
        and bundle.verification is not None
        and bundle.verification.passed
        and bundle.hand_eye is not None
        and bundle.hand_eye.passed
        and bundle.mono_left is not None
        and bundle.mono_left.passed
    ):
        mono = bundle.mono_left
        scale_x = width / max(mono.image_width, 1)
        scale_y = height / max(mono.image_height, 1)
        intr = CameraIntrinsics(
            width=width,
            height=height,
            fx=float(mono.fx) * scale_x,
            fy=float(mono.fy) * scale_y,
            cx=float(mono.cx) * scale_x,
            cy=float(mono.cy) * scale_y,
        )
        transform = np.asarray(bundle.hand_eye.transform_4x4, dtype=np.float64)
        if (
            np.isfinite(intr.as_tuple()).all()
            and min(intr.fx, intr.fy) > 0.0
            and transform.shape == (4, 4)
            and np.isfinite(transform).all()
        ):
            chain.T_cam_mount = transform
            info = CameraGeometryInfo(
                geometry_source="calibrated",
                arm_variant=profile.variant,
                calibration_version=bundle.calibration_version,
                image_width=width,
                image_height=height,
                fx=round(intr.fx, 3),
                fy=round(intr.fy, 3),
                cx=round(intr.cx, 3),
                cy=round(intr.cy, 3),
            )
            return chain, profile, intr, info

    # 2. Simulation mock camera geometry (keep consistent with StereoCameraManager mock rig)
    if robot.is_simulation and (not source or source.startswith("mock_")):
        if calibration is not None:
            k = calibration.camera.MOCK_K_LEFT
            intr = CameraIntrinsics(
                width=width,
                height=height,
                fx=float(k[0, 0]) * width / 640.0,
                fy=float(k[1, 1]) * height / 480.0,
                cx=float(k[0, 2]) * width / 640.0,
                cy=float(k[1, 2]) * height / 480.0,
            )
            if source.startswith("mock_"):
                # Keep URDF nominal wrist orientation unless explicit calibrated bundle was present;
                # note MOCK_T_EE_CAM looks downward while look_forward/tracking uses wrist-forward nominal mount.
                pass
        else:
            intr = CameraIntrinsics.from_hfov(width, height, default_hfov_deg)
        info = CameraGeometryInfo(
            geometry_source="mock_nominal",
            arm_variant=profile.variant,
            calibration_version=world_calibration_version,
            image_width=width,
            image_height=height,
            fx=round(intr.fx, 3),
            fy=round(intr.fy, 3),
            cx=round(intr.cx, 3),
            cy=round(intr.cy, 3),
        )
        return chain, profile, intr, info

    # 3. Real hardware uncalibrated fallback (explicitly permitted & honestly tagged nominal_urdf)
    if not allow_nominal_urdf_fallback:
        raise ValueError("需要当前相机已核验的眼在手上标定（allow_nominal_urdf_fallback=false）")

    intr = CameraIntrinsics.from_hfov(width, height, default_hfov_deg)
    info = CameraGeometryInfo(
        geometry_source="nominal_urdf",
        arm_variant=profile.variant,
        calibration_version=None,
        image_width=width,
        image_height=height,
        fx=round(intr.fx, 3),
        fy=round(intr.fy, 3),
        cx=round(intr.cx, 3),
        cy=round(intr.cy, 3),
    )
    return chain, profile, intr, info


@dataclass
class OpticalIKSolution:
    ok: bool
    q_target: list[float]
    achieved_optical_delta_m: tuple[float, float, float]  # (right_m, down_m, forward_m)
    achieved_yaw_deg: float
    achieved_pitch_deg: float
    clamped_by_workspace: bool = False
    clamped_by_joint_limits: bool = False
    warnings: list[str] | None = None


def solve_optical_displacement(
    chain: URDFKinematicChain,
    q_start: Sequence[float],
    *,
    forward_m: float = 0.0,
    right_m: float = 0.0,
    up_m: float = 0.0,
    yaw_rad: float = 0.0,
    pitch_rad: float = 0.0,
    servo_joints: Sequence[int] = (0, 1, 2, 3, 4),
    q_min: Sequence[float] | None = None,
    q_max: Sequence[float] | None = None,
    ready_pose: Sequence[float] | None = None,
    workspace_radius_m: tuple[float, float] = (0.15, 0.65),
    workspace_z_min_m: float = 0.14,
    steps: int = 24,
    dls_lambda: float = 0.08,
    enforce_workspace: bool = True,
) -> OpticalIKSolution:
    """Solve incremental joint target for a camera-optical-frame displacement & orientation delta.

    Optical frame convention:
      - `forward_m > 0` moves along `+z_opt` (closer to scene / along optical axis)
      - `right_m > 0`   moves along `+x_opt` (camera right)
      - `up_m > 0`      moves along `-y_opt` (camera up)
      - `pitch_rad > 0` pitches camera UP   (`+omega_x`)
      - `yaw_rad > 0`   yaws camera RIGHT   (`+omega_y`)
    """
    q = np.asarray(q_start, dtype=np.float64).reshape(chain.num_joints).copy()
    p0, R0 = chain.camera_pose(q)

    lim_lo = np.asarray(q_min, dtype=np.float64) if q_min is not None else (chain.q_min + 0.05)
    lim_hi = np.asarray(q_max, dtype=np.float64) if q_max is not None else (chain.q_max - 0.05)
    lim_lo = np.maximum(lim_lo, chain.q_min)
    lim_hi = np.minimum(lim_hi, chain.q_max)

    joints = tuple(int(i) for i in servo_joints)
    q_ready = (
        np.asarray(ready_pose, dtype=np.float64).reshape(chain.num_joints)
        if ready_pose is not None
        else q.copy()
    )
    q_ready_sub = np.array([q_ready[j] for j in joints], dtype=np.float64)

    use_lateral = abs(right_m) > 1e-5 or abs(up_m) > 1e-5
    n_steps = max(4, int(steps))
    clamped_ws = False
    clamped_lim = False
    warnings: list[str] = []

    # Target optical twist integrated in small sub-steps for nonlinear accuracy
    dx_step = float(right_m) / n_steps
    dy_step = -float(up_m) / n_steps  # +y_opt is image down
    dz_step = float(forward_m) / n_steps
    wx_step = float(pitch_rad) / n_steps
    wy_step = float(yaw_rad) / n_steps

    r_min, r_max = workspace_radius_m
    for _ in range(n_steps):
        J6 = chain.geometric_jacobian(q, joints=joints)
        if use_lateral:
            J = J6[[0, 1, 2, 3, 4], :]
            delta_task = np.array([dx_step, dy_step, dz_step, wx_step, wy_step], dtype=np.float64)
        else:
            J = J6[[2, 3, 4], :]
            delta_task = np.array([dz_step, wx_step, wy_step], dtype=np.float64)

        q_sub = np.array([q[j] for j in joints], dtype=np.float64)
        dq_null = 0.02 * (q_ready_sub - q_sub) / n_steps
        dq_sub = chain.dls_solve(J, delta_task, lam=dls_lambda, qdot_null=dq_null)

        # Bound per-substep joint jump for stability near singularities
        max_step_rad = 0.08
        peak = float(np.max(np.abs(dq_sub)))
        if peak > max_step_rad:
            dq_sub *= max_step_rad / peak

        q_cand = q.copy()
        for k, j_idx in enumerate(joints):
            q_cand[j_idx] += dq_sub[k]

        q_clipped = np.clip(q_cand, lim_lo, lim_hi)
        if not np.allclose(q_clipped, q_cand, atol=1e-5):
            clamped_lim = True
        q_cand = q_clipped

        if enforce_workspace:
            p_cur, _ = chain.camera_pose(q)
            p_nxt, _ = chain.camera_pose(q_cand)
            r_cur = math.hypot(float(p_cur[0]), float(p_cur[1]))
            r_nxt = math.hypot(float(p_nxt[0]), float(p_nxt[1]))
            viol_r_max = r_nxt > r_max and r_nxt > r_cur
            viol_r_min = r_nxt < r_min and r_nxt < r_cur
            viol_z = float(p_nxt[2]) < workspace_z_min_m and float(p_nxt[2]) < float(p_cur[2])
            if viol_r_max or viol_r_min or viol_z:
                clamped_ws = True
                # Allow pure J1 yaw rotation if requested, freeze planar reach joints
                q_cand[1:4] = q[1:4]
                if 4 in joints:
                    p_chk, _ = chain.camera_pose(q_cand)
                    r_chk = math.hypot(float(p_chk[0]), float(p_chk[1]))
                    if (
                        (r_chk > r_max and r_chk > r_cur)
                        or (r_chk < r_min and r_chk < r_cur)
                        or (float(p_chk[2]) < workspace_z_min_m and float(p_chk[2]) < float(p_cur[2]))
                    ):
                        q_cand[4] = q[4]

        q = q_cand

    p1, R1 = chain.camera_pose(q)
    delta_opt = R0.T @ (p1 - p0)
    fwd_in_0 = R0.T @ R1[:, 2]
    ach_yaw = math.degrees(math.atan2(float(fwd_in_0[0]), max(float(fwd_in_0[2]), 1e-6)))
    ach_pitch = math.degrees(math.atan2(float(-fwd_in_0[1]), max(float(fwd_in_0[2]), 1e-6)))

    if clamped_ws:
        warnings.append("已触及圆柱/桌面安全工作空间边界，位移已自动限幅。")
    if clamped_lim:
        warnings.append("已触及机械臂关节软限位，位移已自动限幅。")

    return OpticalIKSolution(
        ok=True,
        q_target=[float(v) for v in q],
        achieved_optical_delta_m=(
            round(float(delta_opt[0]), 4),
            round(float(delta_opt[1]), 4),
            round(float(delta_opt[2]), 4),
        ),
        achieved_yaw_deg=round(ach_yaw, 2),
        achieved_pitch_deg=round(ach_pitch, 2),
        clamped_by_workspace=clamped_ws,
        clamped_by_joint_limits=clamped_lim,
        warnings=warnings,
    )


def solve_pixel_aim(
    chain: URDFKinematicChain,
    q_start: Sequence[float],
    target_uv: tuple[float, float],
    *,
    anchor_uv: tuple[float, float] = (0.5, 0.5),
    intrinsics: CameraIntrinsics,
    servo_joints: Sequence[int] = (0, 1, 2, 3, 4),
    q_min: Sequence[float] | None = None,
    q_max: Sequence[float] | None = None,
    ready_pose: Sequence[float] | None = None,
    workspace_radius_m: tuple[float, float] = (0.15, 0.65),
    workspace_z_min_m: float = 0.14,
    max_step_deg: float = 35.0,
    enforce_workspace: bool = True,
) -> OpticalIKSolution:
    """Solve joint target to aim the camera optical axis from `anchor_uv` toward normalized `target_uv`."""
    u_px = float(target_uv[0]) * intrinsics.width
    v_px = float(target_uv[1]) * intrinsics.height
    u_ref = float(anchor_uv[0]) * intrinsics.width
    v_ref = float(anchor_uv[1]) * intrinsics.height

    e_u = (u_px - u_ref) / max(intrinsics.fx, 1.0)
    e_v = (v_px - v_ref) / max(intrinsics.fy, 1.0)

    max_rad = math.radians(max(1.0, min(60.0, float(max_step_deg))))
    yaw_rad = float(np.clip(math.atan(e_u), -max_rad, max_rad))
    pitch_rad = float(np.clip(-math.atan(e_v), -max_rad, max_rad))

    return solve_optical_displacement(
        chain,
        q_start,
        yaw_rad=yaw_rad,
        pitch_rad=pitch_rad,
        servo_joints=servo_joints,
        q_min=q_min,
        q_max=q_max,
        ready_pose=ready_pose,
        workspace_radius_m=workspace_radius_m,
        workspace_z_min_m=workspace_z_min_m,
        enforce_workspace=enforce_workspace,
    )


def effective_joint_limits_from_config(
    chain: URDFKinematicChain,
    profile: ArmTrackingProfile,
    config_ref: Any | None = None,
    *,
    is_simulation: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve safe soft joint limits matching URDF and AppConfig hardware.arm_limits."""
    hw_lim = getattr(getattr(config_ref, "hardware", None), "arm_limits", None) if config_ref is not None else None
    if is_simulation and hw_lim is not None and len(hw_lim.joint_min_rad) == chain.num_joints:
        q_min = np.asarray(hw_lim.joint_min_rad, dtype=np.float64) + 0.02
        q_max = np.asarray(hw_lim.joint_max_rad, dtype=np.float64) - 0.02
        j1_lim = abs(float(profile.j1_soft_limit_rad))
        q_min[0] = max(q_min[0], -j1_lim)
        q_max[0] = min(q_max[0], +j1_lim)
        return q_min, q_max

    q_min = chain.q_min + profile.joint_margin_rad
    q_max = chain.q_max - profile.joint_margin_rad
    j1_lim = abs(float(profile.j1_soft_limit_rad))
    q_min[0] = max(q_min[0], -j1_lim)
    q_max[0] = min(q_max[0], +j1_lim)

    if hw_lim is not None and len(hw_lim.joint_min_rad) == chain.num_joints:
        cfg_min = np.asarray(hw_lim.joint_min_rad, dtype=np.float64)
        cfg_max = np.asarray(hw_lim.joint_max_rad, dtype=np.float64)
        q_min = np.maximum(q_min, cfg_min + 0.01)
        q_max = np.minimum(q_max, cfg_max - 0.01)
        bad = q_min >= q_max
        if np.any(bad):
            q_min[bad] = cfg_min[bad]
            q_max[bad] = cfg_max[bad]
    return q_min, q_max

"""Zero-GPU geometric 6-DoF grasp synthesis, B601 gripper & wrist-camera bracket 3D collision
model, pluggable `Grasp6DPoseGenerator` protocol, and three-stage fast-path candidate ranker.

Design highlights:
- **Stage-0 Fast-Path (< 5 ms CPU, zero extra arm motion)**: For uncluttered tabletop targets in
  `grasp_mode="auto"`, checks a single standard top-down grasp first (width, tilt, 3D collision,
  and 1 IK call) and immediately short-circuits if valid.
- **Stage-1 Full 6-DoF Synthesis (~15–50 ms CPU)**: Combines antipodal surface-pair sampling with
  canonical 3D OBB / surface-normal / oblique / side grasp candidates, vectorized B601 5-box
  collision filtering (fingers + palm + asymmetric `wrist_camera_bracket_v2` + approach corridor),
  and top-K 6-DoF IK + optional coupled placement feasibility screening.
- **Pluggable Generator Protocol**: Future GPU neural 6-DoF microservices (Contact-GraspNet /
  AnyGrasp / EconomicGrasp) implement `Grasp6DPoseGenerator` and share the exact same B601
  collision filter, wrist-camera-up symmetry breaker, and IK ranker.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from rebot_agent.hardware.kinematics import rotmat_to_rpy
from rebot_agent.manipulation.models import GraspCandidate6D
from rebot_agent.manipulation.scene_3d import Scene3DModel, compute_top_down_fingertip_grasp_z
from rebot_agent.world.models import Pose3D, _rpy_to_rotmat

SolveIkFn = Callable[[Pose3D], tuple[bool, list[float], float]]
CoupledPlaceCheckFn = Callable[[GraspCandidate6D, np.ndarray], tuple[bool, float]]


class Grasp6DPoseGenerator(Protocol):
    """Unified pluggable protocol for geometric or neural 6-DoF grasp candidate generators."""

    name: str

    def generate(
        self,
        scene: Scene3DModel,
        *,
        grasp_mode: str,
        approach_hint: str,
        max_jaw_width_m: float,
        min_pitch_deg: float,
        max_pitch_deg: float,
        approach_distance_m: float,
        calibration_version: str | None,
    ) -> list[GraspCandidate6D]: ...


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(arr))
    if n < 1e-9 or not np.isfinite(arr).all():
        return np.asarray(fallback, dtype=np.float64).copy()
    return arr / n


def build_end_link_rotmat(x_approach: np.ndarray, y_jaw: np.ndarray) -> np.ndarray:
    """Build a right-handed B601 `end_link` rotation matrix `[+X_end, +Y_end, +Z_end]`.

    - `+X_end`: finger pointing / approach direction
    - `+Y_end`: parallel jaw opening axis
    - `+Z_end`: `+X_end x +Y_end` (wrist camera bracket side)
    """
    x_u = _unit(x_approach, np.array([0.0, 0.0, -1.0]))
    y_proj = np.asarray(y_jaw, dtype=np.float64).reshape(3) - float(np.dot(y_jaw, x_u)) * x_u
    if float(np.linalg.norm(y_proj)) < 1e-6:
        ref = np.array([0.0, 1.0, 0.0]) if abs(float(x_u[1])) < 0.85 else np.array([1.0, 0.0, 0.0])
        y_proj = ref - float(np.dot(ref, x_u)) * x_u
    y_u = y_proj / float(np.linalg.norm(y_proj))
    z_u = np.cross(x_u, y_u)
    z_u = z_u / max(float(np.linalg.norm(z_u)), 1e-9)
    return np.column_stack([x_u, y_u, z_u])


def orient_rotmat_camera_up(
    rot: np.ndarray,
    *,
    allow_flip: bool = True,
) -> tuple[np.ndarray, bool]:
    """Break 180-deg parallel-jaw symmetry around `+X_end` so `+Z_end` (wrist camera) faces upward."""
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    if allow_flip and float(r[2, 2]) < -1e-6:
        # Rotating 180 deg about +X_end negates +Y_end and +Z_end while keeping +X_end identical
        r_flip = np.column_stack([r[:, 0], -r[:, 1], -r[:, 2]])
        return r_flip, float(r_flip[2, 2]) >= -0.05
    return r, float(r[2, 2]) >= -0.05


def pose_pitch_deg_from_rotmat(rot: np.ndarray) -> float:
    """Return physical grasp tilt angle in `[0, 90]` deg (`0°` = horizontal side, `90°` = top-down)."""
    # +X_end pointing straight down is [0, 0, -1] => -rot[2, 0] == 1.0 => pitch = +90 deg
    sin_p = float(np.clip(-rot[2, 0], -1.0, 1.0))
    return float(math.degrees(math.asin(sin_p)))


def compute_t_ee_obj(
    pose_pos: np.ndarray,
    pose_rot: np.ndarray,
    t_base_obj: np.ndarray,
) -> np.ndarray:
    """Compute rigid 4x4 transform `T_ee_obj = inv(T_base_ee) @ T_base_obj`."""
    r_be = np.asarray(pose_rot, dtype=np.float64).reshape(3, 3)
    p_be = np.asarray(pose_pos, dtype=np.float64).reshape(3)
    t_eb = np.eye(4, dtype=np.float64)
    t_eb[:3, :3] = r_be.T
    t_eb[:3, 3] = -(r_be.T @ p_be)
    return t_eb @ np.asarray(t_base_obj, dtype=np.float64).reshape(4, 4)


@dataclass(frozen=True)
class B601GripperCollisionModel:
    """Fast 5-box B601 gripper + `wrist_camera_bracket_v2` 3D collision & floor-clearance model.

    All boxes are calibrated directly to the real STL collision meshes in `end_link` frame
    (`assets/mujoco/b601_dm_desk.xml` & `b601_dm_complex_6dof.xml`):
    - Finger tips at `x_end ∈ [-0.068, +0.001] m`, front half-Z `±0.011 m`
    - Jaws slide along `±Y_end` up to `±0.042 m`
    - Gripper palm housing spans `x ∈ [-0.115, -0.068] m`, `y ∈ [-0.088, +0.088] m`, `z ∈ [-0.033, +0.033] m`
    - Wrist camera bracket protrudes at `x ∈ [-0.145, -0.098] m`, `y ∈ [-0.024, +0.024] m`, `z ∈ [+0.068, +0.120] m`
    """

    finger_x_min_m: float = -0.068
    finger_x_max_m: float = 0.001
    finger_thick_y_m: float = 0.015
    finger_half_z_m: float = 0.011
    palm_x_min_m: float = -0.115
    palm_x_max_m: float = -0.068
    palm_half_y_m: float = 0.086
    palm_half_z_m: float = 0.026
    cam_x_min_m: float = -0.145
    cam_x_max_m: float = -0.098
    cam_half_y_m: float = 0.024
    cam_z_min_m: float = 0.024
    cam_z_max_m: float = 0.120

    @staticmethod
    def _box_corners(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> np.ndarray:
        return np.array(
            [
                [lo[0], lo[1], lo[2]],
                [lo[0], lo[1], hi[2]],
                [lo[0], hi[1], lo[2]],
                [lo[0], hi[1], hi[2]],
                [hi[0], lo[1], lo[2]],
                [hi[0], lo[1], hi[2]],
                [hi[0], hi[1], lo[2]],
                [hi[0], hi[1], hi[2]],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _count_in_box(
        pts_local: np.ndarray,
        lo: tuple[float, float, float],
        hi: tuple[float, float, float],
        margin: float,
    ) -> int:
        if pts_local.shape[0] == 0:
            return 0
        inside = (
            (pts_local[:, 0] >= lo[0] - margin)
            & (pts_local[:, 0] <= hi[0] + margin)
            & (pts_local[:, 1] >= lo[1] - margin)
            & (pts_local[:, 1] <= hi[1] + margin)
            & (pts_local[:, 2] >= lo[2] - margin)
            & (pts_local[:, 2] <= hi[2] + margin)
        )
        return int(np.count_nonzero(inside))

    def check_candidate(
        self,
        pose_pos: np.ndarray,
        pose_rot: np.ndarray,
        *,
        jaw_width_m: float,
        approach_distance_m: float = 0.08,
        pts_env: np.ndarray | None = None,
        floor_z_m: float = 0.005,
        keep_out_zones: list[Any] | None = None,
        wrist_camera_mounted: bool = True,
        clearance_margin_m: float = 0.006,
        max_env_hits: int = 2,
    ) -> tuple[bool, float, str]:
        """Validate floor clearance, keep-out zones, and environment point-cloud collision.

        Returns `(collision_free, clearance_score_in_0_1, reason)`.
        """
        pos = np.asarray(pose_pos, dtype=np.float64).reshape(3)
        rot = np.asarray(pose_rot, dtype=np.float64).reshape(3, 3)
        half_open = min(0.042, max(0.012, 0.5 * float(jaw_width_m) + 0.009))

        left_lo = (self.finger_x_min_m, half_open, -self.finger_half_z_m)
        left_hi = (self.finger_x_max_m, half_open + self.finger_thick_y_m, self.finger_half_z_m)
        right_lo = (self.finger_x_min_m, -(half_open + self.finger_thick_y_m), -self.finger_half_z_m)
        right_hi = (self.finger_x_max_m, -half_open, self.finger_half_z_m)
        palm_lo = (self.palm_x_min_m, -self.palm_half_y_m, -self.palm_half_z_m)
        palm_hi = (self.palm_x_max_m, self.palm_half_y_m, self.palm_half_z_m)
        cam_lo = (self.cam_x_min_m, -self.cam_half_y_m, self.cam_z_min_m)
        cam_hi = (self.cam_x_max_m, self.cam_half_y_m, self.cam_z_max_m)

        # 1. Floor clearance on fingers, palm, and asymmetric wrist camera bracket.
        #    Note: the physical desk surface sits at z = 0.000 m (`floor_z_m` is the TCP-center clamp,
        #    not the tabletop plane), so allow finger tips down to -2.5 mm for thin 1.5-2.0 cm tubes/pens
        #    while strictly blocking palm or inverted wrist-camera hits against the desk!
        def _min_z(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> float:
            corners = self._box_corners(lo, hi)
            world_z = pos[2] + corners @ rot[2, :]
            return float(np.min(world_z))

        desk_plane_z = min(0.0, float(floor_z_m))
        min_finger_z = min(_min_z(left_lo, left_hi), _min_z(right_lo, right_hi))
        if min_finger_z < desk_plane_z - 0.0025:
            return False, 0.0, f"finger_hits_desk(z={min_finger_z:.3f}m)"

        min_palm_z = _min_z(palm_lo, palm_hi)
        if min_palm_z < desk_plane_z + 0.004:
            return False, 0.0, f"palm_hits_desk(z={min_palm_z:.3f}m)"

        min_cam_z = 0.25
        if wrist_camera_mounted:
            min_cam_z = _min_z(cam_lo, cam_hi)
            if min_cam_z < desk_plane_z + 0.008:
                return False, 0.0, f"wrist_camera_hits_desk(z={min_cam_z:.3f}m)"

        # 2. Keep-out zone check on TCP & finger/palm/camera centers
        if keep_out_zones:
            check_local = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, half_open + 0.007, 0.0],
                    [0.0, -(half_open + 0.007), 0.0],
                    [-0.105, 0.0, 0.0],
                ],
                dtype=np.float64,
            )
            world_pts = pos[None, :] + check_local @ rot.T
            for zone in keep_out_zones:
                for wp in world_pts:
                    if zone.contains(float(wp[0]), float(wp[1]), float(wp[2])):
                        return False, 0.0, f"intrudes_keep_out_zone({zone.zone_id})"

        # 3. Environment obstacle point-cloud collision check (single vectorized transform!)
        min_env_dist = 0.15
        if pts_env is not None and len(pts_env) > 0:
            env = np.asarray(pts_env, dtype=np.float64).reshape(-1, 3)
            pts_local = (env - pos[None, :]) @ rot  # transform into end_link frame
            m = float(clearance_margin_m)

            if self._count_in_box(pts_local, left_lo, left_hi, m) > max_env_hits:
                return False, 0.0, "left_finger_collision"
            if self._count_in_box(pts_local, right_lo, right_hi, m) > max_env_hits:
                return False, 0.0, "right_finger_collision"
            if self._count_in_box(pts_local, palm_lo, palm_hi, m) > max_env_hits:
                return False, 0.0, "palm_collision"
            if wrist_camera_mounted and self._count_in_box(pts_local, cam_lo, cam_hi, m) > max_env_hits:
                return False, 0.0, "wrist_camera_collision"

            # Swept approach corridor along -X_end:
            # 1) Swept palm body above the fingers (`x <= palm_x_max_m`): catches overhead shelves & overhanging walls
            #    without falsely colliding with target-object border pixels sitting inside the open finger pocket.
            # 2) Swept left/right finger entry rails (`|y| >= half_open`): catches side walls / neighbor obstacles.
            app_d = max(0.03, float(approach_distance_m))
            palm_corr_lo = (self.palm_x_max_m - app_d, -(half_open + self.finger_thick_y_m), -self.palm_half_z_m)
            palm_corr_hi = (self.palm_x_max_m, half_open + self.finger_thick_y_m, self.palm_half_z_m)
            left_corr_lo = (self.finger_x_min_m - app_d, half_open, -self.finger_half_z_m)
            left_corr_hi = (-0.015, half_open + self.finger_thick_y_m, self.finger_half_z_m)
            right_corr_lo = (self.finger_x_min_m - app_d, -(half_open + self.finger_thick_y_m), -self.finger_half_z_m)
            right_corr_hi = (-0.015, -half_open, self.finger_half_z_m)
            if (
                self._count_in_box(pts_local, palm_corr_lo, palm_corr_hi, m) > max_env_hits + 2
                or self._count_in_box(pts_local, left_corr_lo, left_corr_hi, m) > max_env_hits + 2
                or self._count_in_box(pts_local, right_corr_lo, right_corr_hi, m) > max_env_hits + 2
            ):
                return False, 0.0, "approach_corridor_blocked"

            # Estimate continuous nearest clearance outside the grasp pocket for ranking
            in_pocket = (
                (pts_local[:, 0] >= self.finger_x_min_m)
                & (pts_local[:, 0] <= self.finger_x_max_m)
                & (np.abs(pts_local[:, 1]) <= half_open)
                & (np.abs(pts_local[:, 2]) <= self.finger_half_z_m)
            )
            outside = pts_local[~in_pocket]
            if outside.shape[0] > 0:
                dists = np.linalg.norm(outside, axis=1)
                min_env_dist = float(np.min(dists))

        floor_score = min(1.0, max(0.0, min(min_palm_z, min_cam_z) / 0.08))
        env_score = min(1.0, max(0.0, min_env_dist / 0.08))
        return True, float(0.45 * floor_score + 0.55 * env_score), "OK"


class Geometric6DGraspGenerator:
    """Zero-GPU geometric 6-DoF grasp candidate synthesizer (antipodal + OBB/normal/oblique/side)."""

    name = "geometric_6d"

    @staticmethod
    def _make_candidate(
        pos: np.ndarray,
        rot: np.ndarray,
        *,
        jaw_width_m: float,
        approach_distance_m: float,
        strategy: str,
        geom_score: float,
        scene: Scene3DModel,
        calibration_version: str | None,
        allow_camera_flip: bool = True,
    ) -> GraspCandidate6D:
        rot_opt, cam_up = orient_rotmat_camera_up(rot, allow_flip=allow_camera_flip)
        rpy = rotmat_to_rpy(rot_opt)
        pitch_deg = pose_pitch_deg_from_rotmat(rot_opt)
        x_end = rot_opt[:, 0]
        # Safe retreat axis: lift upward for steep grasps; blend -X_end backoff + upward lift for side/oblique
        if pitch_deg >= 65.0:
            retreat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        elif pitch_deg <= 25.0:
            retreat = _unit(0.45 * (-x_end) + 0.85 * np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]))
        else:
            retreat = _unit(0.55 * (-x_end) + 0.65 * np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]))

        t_ee_obj = compute_t_ee_obj(pos, rot_opt, scene.t_base_obj)
        pose_dict: dict[str, Any] = {
            "x": round(float(pos[0]), 5),
            "y": round(float(pos[1]), 5),
            "z": round(float(pos[2]), 5),
            "roll": round(float(rpy[0]), 6),
            "pitch": round(float(rpy[1]), 6),
            "yaw": round(float(rpy[2]), 6),
            "frame_id": "base_link",
            "unit": "m",
            "source": "rgbd_camera",
            "calibration_version": calibration_version,
        }
        return GraspCandidate6D(
            pose_base=pose_dict,
            approach_axis_base=[round(float(v), 5) for v in x_end],
            approach_distance_m=round(float(approach_distance_m), 4),
            retreat_axis_base=[round(float(v), 5) for v in retreat],
            jaw_width_m=round(float(jaw_width_m), 4),
            pitch_deg=round(pitch_deg, 2),
            strategy=strategy,  # type: ignore[arg-type]
            score=round(float(geom_score), 4),
            score_breakdown={"geom": round(float(geom_score), 4)},
            collision_free=True,
            ik_reachable=True,
            wrist_camera_up=cam_up,
            object_frame_in_ee=[[round(float(v), 6) for v in row] for row in t_ee_obj.tolist()],
        )

    def build_top_down_fast_candidate(
        self,
        scene: Scene3DModel,
        *,
        max_jaw_width_m: float,
        approach_distance_m: float,
        floor_z_m: float,
        calibration_version: str | None,
        override_xy: tuple[float, float] | None = None,
        override_yaw: float | None = None,
        directed_axis: bool = False,
    ) -> GraspCandidate6D | None:
        """Build the single Stage-0 fast-path top-down grasp candidate (< 0.5 ms)."""
        dims = scene.dimensions_m
        width_y = float(dims[1]) if len(dims) >= 2 else 0.04
        if width_y > float(max_jaw_width_m) + 0.006:
            return None

        cx = float(override_xy[0]) if override_xy is not None else float(scene.centroid_base_m[0])
        cy = float(override_xy[1]) if override_xy is not None else float(scene.centroid_base_m[1])
        cz = compute_top_down_fingertip_grasp_z(
            top_z_m=float(scene.top_z_m),
            bottom_z_m=float(scene.bottom_z_m),
            floor_z_m=float(floor_z_m),
        )

        if override_yaw is not None:
            rot = _rpy_to_rotmat(0.0, math.pi / 2.0, float(override_yaw))
        else:
            x_obj = scene.t_base_obj[:3, 0]
            yaw = math.atan2(float(x_obj[1]), float(x_obj[0]))
            rot = _rpy_to_rotmat(0.0, math.pi / 2.0, yaw)

        return self._make_candidate(
            np.array([cx, cy, cz], dtype=np.float64),
            rot,
            jaw_width_m=width_y,
            approach_distance_m=approach_distance_m,
            strategy="top_down",
            geom_score=0.88,
            scene=scene,
            calibration_version=calibration_version,
            allow_camera_flip=not directed_axis,
        )

    def _sample_antipodal_candidates(
        self,
        scene: Scene3DModel,
        *,
        max_jaw_width_m: float,
        min_pitch_deg: float,
        max_pitch_deg: float,
        approach_distance_m: float,
        calibration_version: str | None,
        floor_z_m: float = 0.005,
    ) -> list[GraspCandidate6D]:
        pts = scene.pts_obj
        norms = scene.normals_obj
        if pts.shape[0] < 10:
            return []

        # Deterministic uniform subsample of anchors for fast O(A * N) antipodal check
        n_anchors = min(32, pts.shape[0])
        idx_a = np.linspace(0, pts.shape[0] - 1, n_anchors, dtype=int)
        p_a = pts[idx_a]
        n_a = norms[idx_a]

        candidates: list[GraspCandidate6D] = []
        max_w = float(max_jaw_width_m) - 0.004
        base_to_obj = _unit(
            np.array([float(scene.centroid_base_m[0]), float(scene.centroid_base_m[1]), 0.0]),
            np.array([1.0, 0.0, 0.0]),
        )

        for i in range(n_anchors):
            diff = pts - p_a[i][None, :]
            dists = np.linalg.norm(diff, axis=1)
            mask_d = (dists >= 0.008) & (dists <= max_w)
            if not np.any(mask_d):
                continue
            cand_idx = np.nonzero(mask_d)[0]
            u_vec = diff[cand_idx] / dists[cand_idx, None]  # unit vector p_a -> p_b
            # Antipodal friction-cone check: n_a opposes +u_vec, n_b aligns with +u_vec
            dot_a = -(u_vec @ n_a[i])
            dot_b = np.sum(u_vec * norms[cand_idx], axis=1)
            anti_mask = (dot_a >= 0.45) & (dot_b >= 0.45)
            if not np.any(anti_mask):
                continue
            good = cand_idx[anti_mask]
            anti_scores = 0.5 * (dot_a[anti_mask] + dot_b[anti_mask])
            best_local = int(np.argmax(anti_scores))
            j = int(good[best_local])
            antipodal_q = float(anti_scores[best_local])

            mid = 0.5 * (p_a[i] + pts[j])
            y_jaw = _unit(pts[j] - p_a[i], np.array([0.0, 1.0, 0.0]))
            jaw_w = float(dists[j])

            # Build orthonormal basis in the plane perpendicular to y_jaw and sweep approach angles
            ref_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            e1 = ref_down - float(np.dot(ref_down, y_jaw)) * y_jaw
            if float(np.linalg.norm(e1)) < 0.15:
                e1 = base_to_obj - float(np.dot(base_to_obj, y_jaw)) * y_jaw
            e1 = _unit(e1, base_to_obj)
            e2 = _unit(np.cross(y_jaw, e1), np.array([1.0, 0.0, 0.0]))
            # Prefer forward approach (aligned with base_to_obj) so robot doesn't reach behind object
            if float(np.dot(e2, base_to_obj)) < 0.0:
                e2 = -e2

            wrap_z = compute_top_down_fingertip_grasp_z(
                top_z_m=float(scene.top_z_m),
                bottom_z_m=float(scene.bottom_z_m),
                floor_z_m=float(floor_z_m),
            )
            for ang_deg in (0.0, 25.0, -25.0, 50.0, -50.0, 75.0, 90.0):
                ar = math.radians(ang_deg)
                x_app = math.cos(ar) * e1 + math.sin(ar) * e2
                if float(x_app[2]) > 0.18:  # avoid approaching from underneath the desk
                    continue
                rot = build_end_link_rotmat(x_app, y_jaw)
                p_deg = pose_pitch_deg_from_rotmat(rot)
                if not (float(min_pitch_deg) - 2.0 <= p_deg <= float(max_pitch_deg) + 2.0):
                    continue
                cand_pos = mid.copy()
                # For steep top-down antipodal grasps, `mid` lies on the visible top surface;
                # advance `end_link` (distal fingertip) along `x_app` to wrap around the object body.
                if p_deg >= 70.0 and float(cand_pos[2]) > wrap_z and float(x_app[2]) < -0.5:
                    adv = min(0.045, (float(cand_pos[2]) - wrap_z) / (-float(x_app[2])))
                    cand_pos = cand_pos + adv * x_app
                # Slight bonus for approaching from robot side (front-facing)
                front_align = 0.5 * (1.0 + float(np.dot(_unit(np.array([x_app[0], x_app[1], 0.0]), base_to_obj), base_to_obj)))
                g_score = 0.65 * antipodal_q + 0.20 * front_align + 0.15 * max(0.0, 1.0 - jaw_w / max(max_jaw_width_m, 0.02))
                candidates.append(
                    self._make_candidate(
                        cand_pos,
                        rot,
                        jaw_width_m=jaw_w,
                        approach_distance_m=approach_distance_m,
                        strategy="antipodal",
                        geom_score=g_score,
                        scene=scene,
                        calibration_version=calibration_version,
                    )
                )
        return candidates

    def _sample_canonical_6d_candidates(
        self,
        scene: Scene3DModel,
        *,
        max_jaw_width_m: float,
        min_pitch_deg: float,
        max_pitch_deg: float,
        approach_distance_m: float,
        calibration_version: str | None,
        override_xy: tuple[float, float] | None = None,
        floor_z_m: float = 0.005,
    ) -> list[GraspCandidate6D]:
        """Generate structured surface-normal, oblique, and horizontal side grasps from 3D OBB."""
        candidates: list[GraspCandidate6D] = []
        rot_obj = scene.t_base_obj[:3, :3]
        x_obj, y_obj, z_obj = rot_obj[:, 0], rot_obj[:, 1], rot_obj[:, 2]
        len_x, wid_y, h_z = scene.dimensions_m
        cx, cy, cz = scene.centroid_base_m
        anchor_x = float(override_xy[0]) if override_xy is not None else float(cx)
        anchor_y = float(override_xy[1]) if override_xy is not None else float(cy)
        radial_xy = _unit(np.array([anchor_x, anchor_y, 0.0]), np.array([1.0, 0.0, 0.0]))
        radial_yaw = math.atan2(float(radial_xy[1]), float(radial_xy[0]))

        # A. Surface-normal, top-down (both ±Y_jaw to swing asymmetric wrist camera away from obstacles),
        #    and oblique cone grasps (ideal for tilted surfaces, thin tubes, & obstacle-adjacent blocks)
        jaw_pairs: list[tuple[np.ndarray, float]] = []
        if wid_y <= max_jaw_width_m + 0.004:
            jaw_pairs.append((y_obj, wid_y))
        if len_x <= max_jaw_width_m + 0.004 and (len_x <= wid_y * 1.35 or not jaw_pairs):
            jaw_pairs.append((x_obj, len_x))

        floor_z = float(floor_z_m)
        eff_bot_z = max(0.0, float(scene.bottom_z_m))
        eff_top_z = max(eff_bot_z + 0.010, float(scene.top_z_m))
        eff_h_z = max(0.012, eff_top_z - eff_bot_z)

        is_elevated_short_tip = (
            eff_bot_z >= 0.035
            and h_z < 0.030
            and min(len_x, wid_y) <= 0.050
        )
        if is_elevated_short_tip:
            # Small protruding tip (e.g. rod sticking out of a tilted holder or small elevated item):
            # bite deeper along the exposed shaft instead of grazing 3-5 mm below a rounded cap.
            # B601GripperCollisionModel checks jaw/palm clearance against `scene.pts_env`.
            top_bite = min(0.018, max(0.010, 0.72 * h_z))
            mid_bite = min(0.020, max(0.013, 0.85 * h_z))
            top_z = max(floor_z, eff_top_z - top_bite)
            mid_z = max(floor_z, eff_top_z - mid_bite)
        else:
            top_z = compute_top_down_fingertip_grasp_z(
                top_z_m=eff_top_z,
                bottom_z_m=eff_bot_z,
                floor_z_m=floor_z,
            )
            mid_z = max(floor_z + 0.003, eff_bot_z + min(0.016, 0.40 * eff_h_z), eff_top_z - 0.045)

        # Build anchor XY list: primary anchor plus ±30% along long axis for elongated objects
        # (so tubes/pens whose middle is blocked by a neighbor can still be grasped cleanly at the open end!)
        anchor_xys: list[tuple[float, float, float]] = [(anchor_x, anchor_y, 0.0)]
        if override_xy is None and len_x >= 0.075 and len_x >= 2.0 * max(wid_y, 0.012):
            x_xy = _unit(np.array([float(x_obj[0]), float(x_obj[1]), 0.0]), np.array([1.0, 0.0, 0.0]))
            shift = min(0.045, 0.32 * len_x)
            for sgn in (-1.0, 1.0):
                anchor_xys.append((anchor_x + sgn * shift * float(x_xy[0]), anchor_y + sgn * shift * float(x_xy[1]), -0.04))

        for ax, ay, offset_pen in anchor_xys:
            top_anchor = np.array([ax, ay, top_z], dtype=np.float64)
            mid_anchor = np.array([ax, ay, mid_z], dtype=np.float64)
            rad_xy = _unit(np.array([ax, ay, 0.0]), np.array([1.0, 0.0, 0.0]))
            rad_yaw = math.atan2(float(rad_xy[1]), float(rad_xy[0]))

            for y_jaw, j_w in jaw_pairs:
                # Pure surface-normal + vertical top-down approaches with BOTH ±y_jaw (flips wrist camera +Z_end
                # by 180 deg around approach axis so camera clears adjacent shelves / walls!)
                for x_try, strat_name, base_sc in (
                    (-z_obj, "surface_normal" if scene.surface_frame.is_tilted else "top_down", 0.90 if scene.surface_frame.is_tilted else 0.85),
                    (np.array([0.0, 0.0, -1.0], dtype=np.float64), "top_down", 0.84),
                ):
                    p_try = pose_pitch_deg_from_rotmat(build_end_link_rotmat(x_try, y_jaw))
                    if not (float(min_pitch_deg) - 2.0 <= p_try <= float(max_pitch_deg) + 2.0):
                        continue
                    for y_sign in (1.0, -1.0):
                        rot_try = build_end_link_rotmat(x_try, y_sign * y_jaw)
                        candidates.append(
                            self._make_candidate(
                                top_anchor,
                                rot_try,
                                jaw_width_m=j_w,
                                approach_distance_m=approach_distance_m,
                                strategy=strat_name,
                                geom_score=base_sc + offset_pen,
                                scene=scene,
                                calibration_version=calibration_version,
                            )
                        )

                # Oblique tilted approaches around the object across multiple azimuths & tilt angles
                pitch_grid = (55.0, 75.0, 82.0) if offset_pen < 0.0 else (25.0, 40.0, 55.0, 70.0, 80.0)
                az_grid = (0.0, 45.0, -45.0, 90.0, -90.0) if offset_pen < 0.0 else (0.0, 35.0, -35.0, 70.0, -70.0, 110.0, -110.0)
                for pitch_target_deg in pitch_grid:
                    if not (float(min_pitch_deg) - 2.0 <= pitch_target_deg <= float(max_pitch_deg) + 2.0):
                        continue
                    pr = math.radians(pitch_target_deg)
                    for az_off_deg in az_grid:
                        az = rad_yaw + math.radians(az_off_deg)
                        x_app = np.array(
                            [math.cos(pr) * math.cos(az), math.cos(pr) * math.sin(az), -math.sin(pr)],
                            dtype=np.float64,
                        )
                        # Prefer keeping jaw axis horizontal perpendicular to approach for clean straddling
                        y_horiz = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64)
                        # Compute projected object width along y_horiz
                        proj_w = abs(float(np.dot(y_horiz, x_obj))) * len_x + abs(float(np.dot(y_horiz, y_obj))) * wid_y
                        eff_w = min(proj_w, max(len_x, wid_y))
                        if eff_w > max_jaw_width_m + 0.004:
                            # Fall back to exact object minor axis y_jaw
                            y_use = y_jaw
                            eff_w = j_w
                        else:
                            y_use = y_horiz
                        # Interpolate anchor height between mid_anchor (shallow) and top_anchor (steep)
                        t_h = max(0.0, min(1.0, (pitch_target_deg - 20.0) / 60.0))
                        anchor = (1.0 - t_h) * mid_anchor + t_h * top_anchor
                        front_bonus = math.cos(math.radians(az_off_deg))
                        tip_pitch_adj = 0.0
                        if is_elevated_short_tip:
                            if 50.0 <= pitch_target_deg <= 78.0:
                                tip_pitch_adj = 0.07
                            elif pitch_target_deg < 42.0:
                                tip_pitch_adj = -0.06
                        g_score = (
                            0.72
                            + offset_pen
                            + tip_pitch_adj
                            + 0.12 * max(0.0, front_bonus)
                            + 0.06 * max(0.0, 1.0 - eff_w / max(max_jaw_width_m, 0.02))
                        )
                        # For steep oblique grasps (pitch >= 70 deg), also evaluate -y_use to let the
                        # asymmetric wrist camera swing away from adjacent shelves / holders!
                        signs = (1.0, -1.0) if pitch_target_deg >= 70.0 else (1.0,)
                        for y_s in signs:
                            rot_ob = build_end_link_rotmat(x_app, y_s * y_use)
                            candidates.append(
                                self._make_candidate(
                                    anchor,
                                    rot_ob,
                                    jaw_width_m=eff_w,
                                    approach_distance_m=approach_distance_m,
                                    strategy="oblique",
                                    geom_score=g_score,
                                    scene=scene,
                                    calibration_version=calibration_version,
                                )
                            )

        # B. Horizontal & low-angle side grasps (pitch 0..20 deg: cups, bottles, under-shelf blocks)
        if float(min_pitch_deg) <= 22.0 and float(max_pitch_deg) >= 0.0 and h_z >= 0.020:
            side_z = max(0.022, float(scene.bottom_z_m) + min(0.60 * h_z, max(0.020, h_z - 0.015)))
            side_anchor = np.array([float(cx), float(cy), side_z], dtype=np.float64)
            for pitch_target_deg in (0.0, 12.0, 20.0):
                if not (float(min_pitch_deg) - 2.0 <= pitch_target_deg <= float(max_pitch_deg) + 2.0):
                    continue
                pr = math.radians(pitch_target_deg)
                for az_off_deg in (0.0, 25.0, -25.0, 50.0, -50.0, 80.0, -80.0):
                    az = radial_yaw + math.radians(az_off_deg)
                    x_app = np.array(
                        [math.cos(pr) * math.cos(az), math.cos(pr) * math.sin(az), -math.sin(pr)],
                        dtype=np.float64,
                    )
                    y_horiz = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64)
                    proj_w = abs(float(np.dot(y_horiz, x_obj))) * len_x + abs(float(np.dot(y_horiz, y_obj))) * wid_y
                    if proj_w > max_jaw_width_m + 0.004:
                        continue
                    rot_side = build_end_link_rotmat(x_app, y_horiz)
                    front_bonus = max(0.0, math.cos(math.radians(az_off_deg)))
                    tall_bonus = min(0.15, 0.15 * (h_z / 0.07))
                    g_score = 0.70 + 0.12 * front_bonus + tall_bonus
                    candidates.append(
                        self._make_candidate(
                            side_anchor,
                            rot_side,
                            jaw_width_m=proj_w,
                            approach_distance_m=approach_distance_m,
                            strategy="side",
                            geom_score=g_score,
                            scene=scene,
                            calibration_version=calibration_version,
                        )
                    )

        return candidates

    def generate(
        self,
        scene: Scene3DModel,
        *,
        grasp_mode: str = "auto",
        approach_hint: str = "auto",
        max_jaw_width_m: float = 0.080,
        min_pitch_deg: float = 0.0,
        max_pitch_deg: float = 90.0,
        approach_distance_m: float = 0.08,
        calibration_version: str | None = None,
        override_xy: tuple[float, float] | None = None,
        floor_z_m: float = 0.005,
    ) -> list[GraspCandidate6D]:
        lo_p, hi_p = float(min_pitch_deg), float(max_pitch_deg)
        if grasp_mode == "top_down":
            lo_p = max(lo_p, 70.0)
        elif grasp_mode == "oblique":
            lo_p, hi_p = max(lo_p, 15.0), min(hi_p, 72.0)
        elif grasp_mode == "side":
            hi_p = min(hi_p, 30.0)
        if lo_p > hi_p:
            lo_p, hi_p = float(min_pitch_deg), float(max_pitch_deg)

        cands: list[GraspCandidate6D] = []
        cands.extend(
            self._sample_canonical_6d_candidates(
                scene,
                max_jaw_width_m=max_jaw_width_m,
                min_pitch_deg=lo_p,
                max_pitch_deg=hi_p,
                approach_distance_m=approach_distance_m,
                calibration_version=calibration_version,
                override_xy=override_xy,
                floor_z_m=floor_z_m,
            )
        )
        if override_xy is not None:
            # Also sample around object centroid in case the requested off-center point is blocked by obstacles
            cands.extend(
                self._sample_canonical_6d_candidates(
                    scene,
                    max_jaw_width_m=max_jaw_width_m,
                    min_pitch_deg=lo_p,
                    max_pitch_deg=hi_p,
                    approach_distance_m=approach_distance_m,
                    calibration_version=calibration_version,
                    override_xy=None,
                    floor_z_m=floor_z_m,
                )
            )
        cands.extend(
            self._sample_antipodal_candidates(
                scene,
                max_jaw_width_m=max_jaw_width_m,
                min_pitch_deg=lo_p,
                max_pitch_deg=hi_p,
                approach_distance_m=approach_distance_m,
                calibration_version=calibration_version,
                floor_z_m=floor_z_m,
            )
        )

        # Apply semantic approach_hint bonus
        hint = (approach_hint or "auto").strip().lower()
        hint_dir_map = {
            "top": np.array([0.0, 0.0, -1.0]),
            "front": np.array([1.0, 0.0, 0.0]),
            "left": np.array([0.0, -1.0, 0.0]),  # approaching FROM left (+Y) moves toward -Y
            "right": np.array([0.0, 1.0, 0.0]),  # approaching FROM right (-Y) moves toward +Y
        }
        for c in cands:
            bonus = 0.0
            if hint in hint_dir_map:
                x_app = np.asarray(c.approach_axis_base, dtype=np.float64)
                bonus += 0.18 * max(0.0, float(np.dot(x_app, hint_dir_map[hint])))
            elif hint == "side" and c.pitch_deg <= 28.0:
                bonus += 0.18
            elif hint == "oblique" and 20.0 <= c.pitch_deg <= 68.0:
                bonus += 0.18
            if grasp_mode == "auto" and c.strategy in ("top_down", "surface_normal"):
                bonus += 0.06
            c.score = round(float(c.score + bonus), 4)
            c.score_breakdown["hint_prior"] = round(float(bonus), 4)

        # Deduplicate near-identical candidates (preserve distinct ±Z_end wrist-camera orientations!)
        cands.sort(key=lambda item: item.score, reverse=True)
        unique: list[GraspCandidate6D] = []
        for cand in cands:
            p = np.array([cand.pose_base["x"], cand.pose_base["y"], cand.pose_base["z"]], dtype=np.float64)
            a = np.asarray(cand.approach_axis_base, dtype=np.float64)
            r_c = _rpy_to_rotmat(
                float(cand.pose_base["roll"]),
                float(cand.pose_base["pitch"]),
                float(cand.pose_base["yaw"]),
            )
            z_cam = r_c[:, 2]
            dup = False
            for kept in unique:
                kp = np.array([kept.pose_base["x"], kept.pose_base["y"], kept.pose_base["z"]], dtype=np.float64)
                ka = np.asarray(kept.approach_axis_base, dtype=np.float64)
                rk = _rpy_to_rotmat(
                    float(kept.pose_base["roll"]),
                    float(kept.pose_base["pitch"]),
                    float(kept.pose_base["yaw"]),
                )
                if (
                    float(np.linalg.norm(p - kp)) < 0.012
                    and float(np.dot(a, ka)) > 0.965
                    and float(np.dot(z_cam, rk[:, 2])) > 0.85
                ):
                    dup = True
                    break
            if not dup:
                unique.append(cand)
            if len(unique) >= 240:
                break
        return unique


def rank_and_filter_6d_grasps(
    scene: Scene3DModel,
    *,
    generator: Grasp6DPoseGenerator | None = None,
    collision_model: B601GripperCollisionModel | None = None,
    grasp_mode: str = "auto",
    approach_hint: str = "auto",
    max_jaw_width_m: float = 0.080,
    min_pitch_deg: float = 0.0,
    max_pitch_deg: float = 90.0,
    approach_distance_m: float = 0.08,
    floor_z_m: float = 0.005,
    fast_path_max_tilt_deg: float = 15.0,
    wrist_camera_mounted: bool = True,
    keep_out_zones: list[Any] | None = None,
    workspace_bounds: Any | None = None,
    calibration_version: str | None = None,
    solve_ik_fn: SolveIkFn | None = None,
    coupled_place_check_fn: CoupledPlaceCheckFn | None = None,
    top_k_ik: int = 16,
    override_fast_xy: tuple[float, float] | None = None,
    override_fast_yaw: float | None = None,
    directed_axis: bool = False,
) -> tuple[GraspCandidate6D | None, list[GraspCandidate6D], dict[str, Any]]:
    """Three-stage fast-path 6-DoF grasp ranker & B601 physical constraint filter.

    - Stage 0 (< 5 ms): In `grasp_mode="auto"` with level surface & no `approach_hint`, validates
      1 standard top-down grasp first and short-circuits immediately if collision-free & IK-reachable.
    - Stage 1 (~15–50 ms): Generates full 6-DoF candidates, filters collisions vectorized first,
      then runs 6-DoF IK + approach-corridor check ONLY on the top-K collision-free candidates.
    """
    gen = generator or Geometric6DGraspGenerator()
    col = collision_model or B601GripperCollisionModel()
    diag: dict[str, Any] = {
        "stage_used": "stage1_6dof",
        "generator": gen.name,
        "candidates_generated": 0,
        "collision_free_count": 0,
        "ik_valid_count": 0,
        "rejection_counts": {},
    }

    def _bump_reject(reason: str) -> None:
        key = reason.split("(")[0]
        diag["rejection_counts"][key] = int(diag["rejection_counts"].get(key, 0)) + 1

    def _in_bounds(p_xyz: np.ndarray) -> bool:
        if workspace_bounds is None:
            return True
        eff_z = min(float(workspace_bounds.z_min), float(floor_z_m))
        return (
            float(workspace_bounds.x_min) <= float(p_xyz[0]) <= float(workspace_bounds.x_max)
            and float(workspace_bounds.y_min) <= float(p_xyz[1]) <= float(workspace_bounds.y_max)
            and eff_z <= float(p_xyz[2]) <= float(workspace_bounds.z_max)
        )

    def _eval_ik_and_place(cand: GraspCandidate6D) -> tuple[bool, float, float]:
        p_d = cand.pose_base
        g_pose = Pose3D(
            x=float(p_d["x"]),
            y=float(p_d["y"]),
            z=float(p_d["z"]),
            roll=float(p_d["roll"]),
            pitch=float(p_d["pitch"]),
            yaw=float(p_d["yaw"]),
            frame_id="base_link",
            unit="m",
            source="rgbd_camera",
            calibration_version=calibration_version,
        )
        app_vec = np.asarray(cand.approach_axis_base, dtype=np.float64)
        app_d = float(cand.approach_distance_m)
        a_pose = g_pose.model_copy(
            update={
                "x": round(g_pose.x - app_d * float(app_vec[0]), 5),
                "y": round(g_pose.y - app_d * float(app_vec[1]), 5),
                "z": round(g_pose.z - app_d * float(app_vec[2]), 5),
            }
        )
        if not _in_bounds(np.array([g_pose.x, g_pose.y, g_pose.z])) or not _in_bounds(
            np.array([a_pose.x, a_pose.y, a_pose.z])
        ):
            _bump_reject("out_of_workspace")
            return False, 0.0, 0.0

        ik_q = 0.85
        if solve_ik_fn is not None:
            ok_g, _qg, q_g = solve_ik_fn(g_pose)
            if not ok_g:
                _bump_reject("grasp_ik_unreachable")
                return False, 0.0, 0.0
            ok_a, _qa, q_a = solve_ik_fn(a_pose)
            if not ok_a:
                _bump_reject("approach_ik_unreachable")
                return False, 0.0, 0.0
            ik_q = 0.6 * float(q_g) + 0.4 * float(q_a)

        place_q = 0.0
        if coupled_place_check_fn is not None and cand.object_frame_in_ee is not None:
            t_ee_obj = np.asarray(cand.object_frame_in_ee, dtype=np.float64).reshape(4, 4)
            ok_p, pq = coupled_place_check_fn(cand, t_ee_obj)
            if not ok_p:
                _bump_reject("coupled_place_unreachable")
                return False, 0.0, 0.0
            place_q = float(pq)

        return True, ik_q, place_q

    # Stage 0: Fast-path top-down short-circuit for uncluttered level tabletop blocks (< 5 ms!)
    can_fast_path = (
        grasp_mode in ("auto", "top_down")
        and approach_hint in ("auto", "top")
        and float(max_pitch_deg) >= 85.0
        and scene.surface_frame.tilt_deg <= float(fast_path_max_tilt_deg)
        and isinstance(gen, Geometric6DGraspGenerator)
        and coupled_place_check_fn is None
    )
    if can_fast_path:
        # Try preferred top-down yaw first; if wrist camera / palm collides on an undirected grasp,
        # also try yaw + pi (< 1 ms) to swing the asymmetric wrist camera bracket to the clear side!
        yaw_trials: list[float | None] = [override_fast_yaw]
        if not directed_axis:
            if override_fast_yaw is not None:
                yaw_trials.append(override_fast_yaw + math.pi)
            else:
                yaw_trials.append(float("nan"))

        for trial_idx, yaw_try in enumerate(yaw_trials):
            eff_yaw = yaw_try
            if eff_yaw is not None and math.isnan(eff_yaw):
                rot_o = scene.t_base_obj[:3, :3]
                base_y = math.atan2(float(rot_o[1, 0]), float(rot_o[0, 0]))
                eff_yaw = base_y + math.pi
            fast_cand = gen.build_top_down_fast_candidate(
                scene,
                max_jaw_width_m=max_jaw_width_m,
                approach_distance_m=approach_distance_m,
                floor_z_m=floor_z_m,
                calibration_version=calibration_version,
                override_xy=override_fast_xy,
                override_yaw=eff_yaw,
                directed_axis=directed_axis or (trial_idx > 0),
            )
            if fast_cand is None:
                continue
            diag["candidates_generated"] = int(diag.get("candidates_generated", 0)) + 1
            p_f = np.array([fast_cand.pose_base["x"], fast_cand.pose_base["y"], fast_cand.pose_base["z"]])
            r_f = _rpy_to_rotmat(
                float(fast_cand.pose_base["roll"]),
                float(fast_cand.pose_base["pitch"]),
                float(fast_cand.pose_base["yaw"]),
            )
            ok_col, clear_s, col_reason = col.check_candidate(
                p_f,
                r_f,
                jaw_width_m=fast_cand.jaw_width_m,
                approach_distance_m=fast_cand.approach_distance_m,
                pts_env=scene.pts_env,
                floor_z_m=floor_z_m,
                keep_out_zones=keep_out_zones,
                wrist_camera_mounted=wrist_camera_mounted,
            )
            if ok_col:
                ok_ik, ik_q, _ = _eval_ik_and_place(fast_cand)
                if ok_ik:
                    fast_cand.score = round(0.45 * fast_cand.score + 0.30 * clear_s + 0.25 * ik_q, 4)
                    fast_cand.score_breakdown.update(
                        {"clearance": round(clear_s, 4), "ik_quality": round(ik_q, 4)}
                    )
                    diag["stage_used"] = "stage0_fast_path"
                    diag["collision_free_count"] = 1
                    diag["ik_valid_count"] = 1
                    return fast_cand, [fast_cand], diag
            else:
                _bump_reject(f"fast_path_{col_reason}")

    # Stage 1: Full 6-DoF candidate generation + vectorized collision filtering + top-K IK
    gen_kwargs: dict[str, Any] = {
        "grasp_mode": grasp_mode,
        "approach_hint": approach_hint,
        "max_jaw_width_m": max_jaw_width_m,
        "min_pitch_deg": min_pitch_deg,
        "max_pitch_deg": max_pitch_deg,
        "approach_distance_m": approach_distance_m,
        "calibration_version": calibration_version,
    }
    if isinstance(gen, Geometric6DGraspGenerator):
        gen_kwargs["floor_z_m"] = floor_z_m
        if override_fast_xy is not None:
            gen_kwargs["override_xy"] = override_fast_xy
    raw_cands = gen.generate(scene, **gen_kwargs)
    diag["candidates_generated"] = len(raw_cands)

    col_free: list[tuple[float, float, GraspCandidate6D]] = []
    for cand in raw_cands:
        p = np.array([cand.pose_base["x"], cand.pose_base["y"], cand.pose_base["z"]], dtype=np.float64)
        r = _rpy_to_rotmat(
            float(cand.pose_base["roll"]),
            float(cand.pose_base["pitch"]),
            float(cand.pose_base["yaw"]),
        )
        ok_col, clear_s, col_reason = col.check_candidate(
            p,
            r,
            jaw_width_m=cand.jaw_width_m,
            approach_distance_m=cand.approach_distance_m,
            pts_env=scene.pts_env,
            floor_z_m=floor_z_m,
            keep_out_zones=keep_out_zones,
            wrist_camera_mounted=wrist_camera_mounted,
        )
        if not ok_col:
            _bump_reject(col_reason)
            continue
        pre_score = 0.55 * float(cand.score) + 0.45 * clear_s
        col_free.append((pre_score, clear_s, cand))

    diag["collision_free_count"] = len(col_free)
    col_free.sort(key=lambda item: item[0], reverse=True)

    # Interleave steep / oblique / side pitch zones so abundant steep candidates never starve
    # oblique/side candidates out of the IK budget when steep grasps fail IK or coupled placement!
    buckets: list[list[tuple[float, float, GraspCandidate6D]]] = [[], [], []]
    for item in col_free:
        p_deg = float(item[2].pitch_deg)
        if p_deg >= 60.0:
            buckets[0].append(item)
        elif p_deg >= 25.0:
            buckets[1].append(item)
        else:
            buckets[2].append(item)
    ordered_eval: list[tuple[float, float, GraspCandidate6D]] = []
    max_b = max((len(b) for b in buckets), default=0)
    for idx in range(max_b):
        for b in buckets:
            if idx < len(b):
                ordered_eval.append(b[idx])

    valid_ranked: list[GraspCandidate6D] = []
    max_ik_evals = max(int(top_k_ik) * 3, 36)
    for _pre_s, clear_s, cand in ordered_eval[:max_ik_evals]:
        ok_ik, ik_q, place_q = _eval_ik_and_place(cand)
        if not ok_ik:
            continue
        cam_bonus = 0.06 if cand.wrist_camera_up else -0.10
        total = (
            0.38 * float(cand.score)
            + 0.27 * clear_s
            + 0.25 * ik_q
            + 0.10 * place_q
            + cam_bonus
        )
        cand.score = round(total, 4)
        cand.score_breakdown.update(
            {
                "clearance": round(clear_s, 4),
                "ik_quality": round(ik_q, 4),
                "place_coupled": round(place_q, 4),
            }
        )
        valid_ranked.append(cand)
        if len(valid_ranked) >= max(1, int(top_k_ik)):
            break

    valid_ranked.sort(key=lambda item: item.score, reverse=True)
    diag["ik_valid_count"] = len(valid_ranked)
    best = valid_ranked[0] if valid_ranked else None
    return best, valid_ranked, diag


__all__ = [
    "B601GripperCollisionModel",
    "Geometric6DGraspGenerator",
    "Grasp6DPoseGenerator",
    "build_end_link_rotmat",
    "compute_t_ee_obj",
    "orient_rotmat_camera_up",
    "pose_pitch_deg_from_rotmat",
    "rank_and_filter_6d_grasps",
]

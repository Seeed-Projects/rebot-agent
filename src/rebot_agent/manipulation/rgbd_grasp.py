"""Concrete RGB-D 3D grasping backend (`rgbd_3d`) for wrist (`eye_in_hand`, e.g. RealSense D405)
and global fixed (`eye_to_hand`, e.g. RealSense D435i/D455, Orbbec) depth cameras.

Every physical arm/gripper motion passes strictly through `GuardedRgbdGraspIO` ->
`SafetySupervisor.execute_guarded_motion()` (Hard Invariant #2).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any

import numpy as np

from rebot_agent.core.config import RgbdGraspConfig
from rebot_agent.hardware.kinematics import interpolate_cartesian_se3
from rebot_agent.manipulation.grasp_6d import (
    B601GripperCollisionModel,
    Geometric6DGraspGenerator,
    Grasp6DPoseGenerator,
    compute_t_ee_obj,
    pose_pitch_deg_from_rotmat,
    rank_and_filter_6d_grasps,
)
from rebot_agent.manipulation.models import (
    GraspCandidate6D,
    GraspOutcome,
    GraspPhase,
    HeldObjectFrame,
    RgbdGraspRequest,
)
from rebot_agent.manipulation.place_6d import make_coupled_place_checker
from rebot_agent.manipulation.rgbd_perception import (
    LocalizedObject3D,
    localize_foreground_near_point_in_rgbd,
    localize_target_in_rgbd,
    project_base_point_to_camera_uv,
)
from rebot_agent.manipulation.scene_3d import (
    Scene3DModel,
    build_scene_3d_from_rgbd,
    fuse_multiview_scene_3d,
)
from rebot_agent.world.models import Pose3D, _rpy_to_rotmat

logger = logging.getLogger("rebot_agent.manipulation.rgbd_grasp")


def _pose_from_dict(raw: dict[str, Any], *, calibration_version: str | None) -> Pose3D:
    return Pose3D(
        x=float(raw["x"]),
        y=float(raw["y"]),
        z=float(raw["z"]),
        roll=float(raw.get("roll", 0.0)),
        pitch=float(raw.get("pitch", math.pi / 2.0)),
        yaw=float(raw.get("yaw", 0.0)),
        frame_id=str(raw.get("frame_id") or "base_link"),
        unit=str(raw.get("unit") or "m"),
        source=str(raw.get("source") or "rgbd_camera"),
        calibration_version=raw.get("calibration_version") or calibration_version,
    )


def _ee_top_down_heading_yaw(pose: Pose3D) -> float:
    """Return gimbal-lock-free horizontal heading (rad) of `+Z_end` in base_link XY.

    Near top-down `pitch ~= +pi/2` (e.g. B601 `look_desk`), `matrixToRpy` flips `(roll, yaw)`
    by `±pi` when pitch crosses 90 deg (`roll=-3.12, yaw=-3.12` while physical `+Z_end` still
    points along `+X_base` at `0 rad`). Computing `R[:, 2]` directly eliminates 180-deg flips.
    """
    cr, sr = math.cos(float(pose.roll)), math.sin(float(pose.roll))
    sp = math.sin(float(pose.pitch))
    cy, sy = math.cos(float(pose.yaw)), math.sin(float(pose.yaw))
    zx = cy * sp * cr + sy * sr
    zy = sy * sp * cr - cy * sr
    if math.hypot(zx, zy) >= 0.20:
        return float(math.atan2(zy, zx))
    return float(pose.yaw)


def _nearest_equivalent_yaw(
    target_yaw: float,
    reference_yaw: float,
    *,
    symmetry_step_rad: float = math.pi,
) -> float:
    """Wrap `target_yaw` by multiples of `symmetry_step_rad` to the equivalent angle closest to `reference_yaw`."""
    step = max(0.1, float(symmetry_step_rad))
    k = round((reference_yaw - target_yaw) / step)
    cand = target_yaw + k * step
    while cand > math.pi:
        cand -= 2.0 * math.pi
    while cand < -math.pi:
        cand += 2.0 * math.pi
    return float(cand)


def _clamp_pose_to_workspace(pose: Pose3D, bounds: Any | None, *, floor_z_m: float) -> Pose3D:
    z = max(float(floor_z_m), float(pose.z))
    if bounds is None:
        return pose.model_copy(update={"z": round(z, 5)})
    eff_z_min = min(float(bounds.z_min), float(floor_z_m))
    return pose.model_copy(
        update={
            "x": round(max(float(bounds.x_min), min(float(bounds.x_max), float(pose.x))), 5),
            "y": round(max(float(bounds.y_min), min(float(bounds.y_max), float(pose.y))), 5),
            "z": round(max(eff_z_min, min(float(bounds.z_max), z)), 5),
        }
    )


class Rgbd3DGraspBackend:
    """Metric 3D RGB-D grasp execution engine supporting both eye-in-hand and eye-to-hand setups."""

    name = "rgbd_3d"

    def __init__(
        self,
        config: RgbdGraspConfig,
        *,
        detector: Any = None,
        segmenter: Any = None,
        grasp_6d_generator: Grasp6DPoseGenerator | None = None,
    ) -> None:
        self.config = config
        self.detector = detector
        self.segmenter = segmenter
        self.grasp_6d_generator = grasp_6d_generator or Geometric6DGraspGenerator()
        self.collision_model = B601GripperCollisionModel()

    def _fail(
        self,
        phase: GraspPhase,
        error_code: str,
        reason: str,
        message: str,
        *,
        steps: int = 0,
        first_motion_at: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> GraspOutcome:
        return GraspOutcome(
            ok=False,
            phase=phase,
            error_code=error_code,
            termination_reason=reason,
            message=message,
            backend_used=self.name,
            steps_executed=steps,
            reported_held=False,
            first_motion_at=first_motion_at,
            metadata=dict(metadata or {}),
        )

    def _localize_live_detailed(
        self,
        req: RgbdGraspRequest,
        io: Any,
        *,
        timeout_s: float = 0.5,
    ) -> tuple[LocalizedObject3D | None, np.ndarray | None, Any | None, Any | None, Any | None, str]:
        frame = io.read_rgbd(timeout_s=timeout_s)
        if frame is None:
            return None, None, None, None, None, "未能从深度相机获取到有效 RGB-D 帧，请检查深度相机连接与供电。"
        arm_state = io.read_arm_state()
        calib = io.calibration_transform()
        try:
            d_min = float(frame.meta.get("min_depth_m", self.config.min_depth_m))
            d_max = float(frame.meta.get("max_depth_m", self.config.max_depth_m))
            loc, mask = localize_target_in_rgbd(
                frame,
                req.target,
                arm_state=arm_state,
                calibration=calib,
                detector=self.detector,
                segmenter=self.segmenter,
                min_depth_m=min(d_min, self.config.min_depth_m),
                max_depth_m=max(d_max, self.config.max_depth_m),
                floor_z_m=self.config.floor_z_m,
            )
            return loc, mask, frame, arm_state, calib, ""
        except Exception as exc:
            return None, None, frame, arm_state, calib, str(exc)

    def _localize_live(
        self,
        req: RgbdGraspRequest,
        io: Any,
        *,
        timeout_s: float = 0.5,
    ) -> tuple[LocalizedObject3D | None, str]:
        loc, _mask, _frame, _arm, _cal, err = self._localize_live_detailed(
            req, io, timeout_s=timeout_s
        )
        return loc, err

    def _capture_multiview_wrist_scene(
        self,
        base_views: list[tuple[Any, np.ndarray, Any, Any]],
        target_centroid: np.ndarray,
        req: RgbdGraspRequest,
        io: Any,
        cancel_event: threading.Event,
        *,
        bounds: Any | None,
    ) -> tuple[Scene3DModel | None, int]:
        """Stage-2 active multi-view wrist RGB-D scan (only triggered on demand for occluded scenes)."""
        steps_added = 0
        calib = io.calibration_transform()
        cur_pose = io.read_arm_state().ee_pose
        views = list(base_views)
        cx, cy, cz = float(target_centroid[0]), float(target_centroid[1]), float(target_centroid[2])
        # Capture up to 2 tilted side-looking wrist perspectives around target centroid
        offsets = ((0.0, 0.10, 0.0), (0.0, -0.10, 0.0))
        for dx, dy, dz in offsets:
            if cancel_event.is_set():
                break
            cand_pos = np.array([cur_pose.x + dx, cur_pose.y + dy, max(0.22, cur_pose.z + dz)], dtype=np.float64)
            aim_vec = np.array([cx - cand_pos[0], cy - cand_pos[1], cz - cand_pos[2]], dtype=np.float64)
            aim_norm = float(np.linalg.norm(aim_vec))
            if aim_norm < 0.08:
                continue
            aim_u = aim_vec / aim_norm
            pitch = math.asin(float(np.clip(-aim_u[2], 0.35, 1.0)))
            yaw = math.atan2(float(aim_u[1]), float(aim_u[0])) if math.hypot(aim_u[0], aim_u[1]) > 0.05 else cur_pose.yaw
            scan_pose = _clamp_pose_to_workspace(
                Pose3D(
                    x=round(float(cand_pos[0]), 5),
                    y=round(float(cand_pos[1]), 5),
                    z=round(float(cand_pos[2]), 5),
                    roll=0.0,
                    pitch=round(pitch, 6),
                    yaw=round(yaw, 6),
                    frame_id="base_link",
                    unit="m",
                    source="multiview_scan",
                    calibration_version=calib.version,
                ),
                bounds,
                floor_z_m=self.config.floor_z_m,
            )
            ok_m, _code, _msg, _fts = io.move_to_pose(
                scan_pose,
                speed_scale=min(float(req.speed_scale), 0.45),
                requires_calibration_check=self.config.require_calibration,
            )
            steps_added += 1
            if not ok_m:
                continue
            if cancel_event.wait(0.10):
                break
            frame = io.read_rgbd(timeout_s=0.4)
            if frame is None or frame.rgb_bgr is None or frame.rgb_bgr.size == 0:
                continue
            arm_now = io.read_arm_state()
            h, w = int(frame.rgb_bgr.shape[0]), int(frame.rgb_bgr.shape[1])
            proj_uv = project_base_point_to_camera_uv(
                [cx, cy, cz],
                arm_state=arm_now,
                calibration=calib,
                intrinsics_k=frame.intrinsics_k,
                width=w,
                height=h,
                dist_coeffs=frame.dist_coeffs,
                margin_norm=0.04,
            )
            if proj_uv is None:
                continue
            try:
                _loc_v, mask_v = localize_foreground_near_point_in_rgbd(
                    frame,
                    proj_uv,
                    arm_state=arm_now,
                    calibration=calib,
                    segmenter=self.segmenter,
                    label=req.target.label or req.target.object_id or "",
                    min_depth_m=self.config.min_depth_m,
                    max_depth_m=self.config.max_depth_m,
                    floor_z_m=self.config.floor_z_m,
                )
                views.append((frame, mask_v, arm_now, calib))
            except Exception:
                continue
        if len(views) <= len(base_views):
            return None, steps_added
        try:
            fused = fuse_multiview_scene_3d(
                views,
                min_depth_m=self.config.min_depth_m,
                max_depth_m=self.config.max_depth_m,
                floor_z_m=self.config.floor_z_m,
            )
            return fused, steps_added
        except Exception as exc:
            logger.debug("Multi-view point-cloud fusion failed: %s", exc)
            return None, steps_added

    def _localize_reprojected_wrist(
        self,
        coarse_pose: Pose3D,
        req: RgbdGraspRequest,
        io: Any,
        *,
        use_refine_camera: bool,
        allow_point_fallback: bool = True,
        timeout_s: float = 0.35,
    ) -> tuple[LocalizedObject3D | None, tuple[float, float] | None]:
        """Reproject a 3D `base_link` target into the current wrist RGB-D view and refine its 3D pose.

        Prevents reusing stale observation-pose pixel prompts (`bbox_norm` / `point_norm`) after the
        wrist arm has moved and rotated to approach hover.
        """
        if use_refine_camera:
            if not hasattr(io, "read_refine_rgbd") or not hasattr(io, "refine_calibration_transform"):
                return None, None
            frame = io.read_refine_rgbd(timeout_s=timeout_s)
            refine_calib = io.refine_calibration_transform()
        else:
            frame = io.read_rgbd(timeout_s=timeout_s)
            refine_calib = io.calibration_transform()

        if frame is None or frame.rgb_bgr is None or frame.rgb_bgr.size == 0:
            return None, None
        if refine_calib is None or not refine_calib.valid:
            return None, None
        arm_state = io.read_arm_state()
        h, w = int(frame.rgb_bgr.shape[0]), int(frame.rgb_bgr.shape[1])
        proj_uv = project_base_point_to_camera_uv(
            [coarse_pose.x, coarse_pose.y, coarse_pose.z],
            arm_state=arm_state,
            calibration=refine_calib,
            intrinsics_k=frame.intrinsics_k,
            width=w,
            height=h,
            dist_coeffs=frame.dist_coeffs,
            margin_norm=0.04,
        )
        if proj_uv is None:
            return None, None
        # Foreground-segmented wrist localization seeded at projected 3D point guarantees
        # unambiguous target association even in clutter and converges onto the true object centroid!
        try:
            d_min = float(frame.meta.get("min_depth_m", 0.06))
            d_max = float(frame.meta.get("max_depth_m", 0.65))
            loc, _mask = localize_foreground_near_point_in_rgbd(
                frame,
                proj_uv,
                arm_state=arm_state,
                calibration=refine_calib,
                segmenter=self.segmenter,
                label=req.target.label or req.target.object_id or "",
                min_depth_m=min(d_min, self.config.min_depth_m),
                max_depth_m=max(d_max, self.config.max_depth_m),
                floor_z_m=self.config.floor_z_m,
            )
            if not allow_point_fallback and loc.method == "explicit_point+point_neighborhood":
                # Single-wrist hover over an ultra-thin/translucent item (e.g. clear pen on black desk):
                # don't overwrite the full initial FastSAM/bbox mask with a blind 9x9 desk patch.
                return None, proj_uv
            return loc, proj_uv
        except Exception as exc:
            logger.debug("Wrist hover refinement skipped: %s", exc)
            return None, proj_uv

    def _localize_wrist_refine(
        self,
        coarse_pose: Pose3D,
        req: RgbdGraspRequest,
        io: Any,
        *,
        timeout_s: float = 0.35,
    ) -> tuple[LocalizedObject3D | None, tuple[float, float] | None]:
        """Dual RGB-D handoff: reproject global coarse 3D target into wrist D405 image & refine 3D pose."""
        return self._localize_reprojected_wrist(
            coarse_pose,
            req,
            io,
            use_refine_camera=True,
            allow_point_fallback=True,
            timeout_s=timeout_s,
        )

    def execute(
        self,
        req: RgbdGraspRequest,
        io: Any,
        cancel_event: threading.Event,
    ) -> GraspOutcome:
        steps = 0
        first_motion_at: float | None = None
        calib = io.calibration_transform()
        bounds = io.workspace_bounds() if hasattr(io, "workspace_bounds") else None
        active_mount_mode = str(
            getattr(io, "mount_mode", None) or calib.hand_eye_mode or self.config.mount_mode or "eye_to_hand"
        )
        if active_mount_mode == "auto":
            active_mount_mode = calib.hand_eye_mode or "eye_to_hand"
        is_eye_in_hand = active_mount_mode == "eye_in_hand"
        has_dual_wrist_refine = bool(
            getattr(self.config, "dual_rgbd_wrist_refine", True)
            and callable(getattr(io, "has_refine_camera", None))
            and io.has_refine_camera()
        )

        if cancel_event.is_set():
            return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已在开始前取消。")

        # 1. Optional mount-aware move to observation posture before perceiving
        if req.move_to_obs_first and not req.dry_run and req.target_pose_base is None:
            preset = (
                self.config.obs_preset_eye_in_hand
                if is_eye_in_hand
                else self.config.obs_preset_eye_to_hand
            )
            ok, code, msg, f_ts = io.move_to_preset(preset, speed_scale=req.speed_scale)
            first_motion_at = first_motion_at or f_ts
            steps += 1
            if not ok:
                phase = GraspPhase.CANCELLED if code == "CANCELLED" else (
                    GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED
                )
                return self._fail(phase, code, code.lower(), f"移动至观察姿态 '{preset}' 失败：{msg}", steps=steps, first_motion_at=first_motion_at)
            if cancel_event.wait(0.15):
                return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已取消。", steps=steps, first_motion_at=first_motion_at)

        # 2. Resolve 3D / 6-DoF grasp pose (either pre-localized target_pose_base OR live RGB-D localization)
        localized: LocalizedObject3D | None = None
        scene_3d: Scene3DModel | None = None
        selected_cand_6d: GraspCandidate6D | None = None
        grasp_6d_diag: dict[str, Any] = {}
        pre_locked_pose = req.target_pose_base is not None
        directed_axis = False
        obj_length_m: float | None = None
        upright_lower_overhang_m: float | None = None
        obj_symmetry: str = "axial_180"
        t_base_obj_4x4: np.ndarray | None = None
        approach_dist_m = float(
            req.approach_distance_m if req.approach_distance_m is not None else req.approach_offset_z_m
        )
        max_jaw_m = float(self.config.max_jaw_opening_mm) / 1000.0
        wrist_cam_mounted = (
            bool(io.has_wrist_camera_mounted())
            if hasattr(io, "has_wrist_camera_mounted")
            else is_eye_in_hand
        )
        keep_out = io.keep_out_zones() if hasattr(io, "keep_out_zones") else []

        def _solve_ik_for_ranker(pose_cand: Pose3D) -> tuple[bool, list[float], float]:
            if hasattr(io, "solve_pose_ik"):
                return io.solve_pose_ik(pose_cand, require_orientation=True)
            if hasattr(io, "check_pose_reachable"):
                ok_r = bool(io.check_pose_reachable(pose_cand, require_orientation=True))
                return ok_r, [], (0.85 if ok_r else 0.0)
            return True, [], 0.85

        if req.target_pose_base is not None:
            grasp_pose = _pose_from_dict(req.target_pose_base, calibration_version=calib.version)
            obj_dims = list(req.target_pose_base.get("object_dimensions_m") or [0.04, 0.04, 0.04])
            obj_height_m = float(req.target_pose_base.get("object_height_m") or (obj_dims[2] if len(obj_dims) >= 3 else 0.04))
            width_along_jaw_m = float(req.target_pose_base.get("width_along_jaw_m") or (obj_dims[1] if len(obj_dims) >= 2 else 0.04))
            grasp_offset_from_bottom_m = float(
                req.target_pose_base.get("grasp_offset_from_bottom_m") or max(0.01, grasp_pose.z)
            )
            obj_symmetry = str(req.target_pose_base.get("symmetry") or "axial_180")
            raw_t_bo = req.target_pose_base.get("object_frame_base_4x4")
            if isinstance(raw_t_bo, list) and len(raw_t_bo) == 4:
                t_base_obj_4x4 = np.asarray(raw_t_bo, dtype=np.float64).reshape(4, 4)
            # Treat yaw as directed whenever explicitly flagged OR caller supplied top-end / axis-offset cues
            # (prevents 180-deg flip when an LLM manually copies xyz/rpy without copying `directed_axis`).
            directed_axis = bool(
                req.target_pose_base.get("directed_axis", False)
                or req.target.top_end_point_norm is not None
                or abs(float(req.target.grasp_along_axis_ratio)) > 1e-4
            )
            if req.target_pose_base.get("object_length_m") is not None:
                obj_length_m = max(0.012, float(req.target_pose_base["object_length_m"]))
                obj_dims[0] = obj_length_m
            if req.target_pose_base.get("upright_lower_overhang_m") is not None:
                upright_lower_overhang_m = max(0.01, float(req.target_pose_base["upright_lower_overhang_m"]))
            elif obj_length_m is not None:
                ratio = max(-0.42, min(0.42, float(req.target.grasp_along_axis_ratio)))
                upright_lower_overhang_m = max(0.01, (0.5 + ratio) * obj_length_m)
        else:
            localized, mask, frame_live, arm_live, calib_live, loc_err = self._localize_live_detailed(
                req, io, timeout_s=0.6
            )
            if localized is None:
                return self._fail(
                    GraspPhase.FAILED,
                    "OBJECT_NOT_FOUND",
                    "object_not_found",
                    loc_err or "RGB-D 目标 3D 定位失败。",
                    steps=steps,
                    first_motion_at=first_motion_at,
                )
            grasp_pose = _pose_from_dict(localized.grasp_pose_base, calibration_version=calib.version)
            obj_dims = list(localized.dimensions_m)
            obj_height_m = float(localized.height_m)
            obj_length_m = float(localized.length_m or (obj_dims[0] if obj_dims else 0.04))
            width_along_jaw_m = float(localized.width_along_jaw_m)
            grasp_offset_from_bottom_m = float(localized.grasp_offset_from_bottom_m)
            upright_lower_overhang_m = float(localized.upright_lower_overhang_m or 0.5 * obj_length_m)
            directed_axis = bool(localized.directed_axis)

            # Build 3D scene & run three-stage fast-path 6-DoF grasp planner when enabled
            use_6d_planner = bool(getattr(self.config, "enable_6dof", True)) and (
                frame_live is not None and mask is not None and arm_live is not None and calib_live is not None
            )
            planner_6d_ran = False
            if use_6d_planner:
                try:
                    d_min_live = float(frame_live.meta.get("min_depth_m", self.config.min_depth_m))
                    d_max_live = float(frame_live.meta.get("max_depth_m", self.config.max_depth_m))
                    scene_3d = build_scene_3d_from_rgbd(
                        frame_live,
                        mask,
                        arm_state=arm_live,
                        calibration=calib_live,
                        min_depth_m=min(d_min_live, self.config.min_depth_m),
                        max_depth_m=max(d_max_live, self.config.max_depth_m),
                        floor_z_m=self.config.floor_z_m,
                    )
                    t_base_obj_4x4 = scene_3d.t_base_obj.copy()
                    obj_symmetry = scene_3d.symmetry
                    min_p = float(
                        req.min_pitch_deg
                        if req.min_pitch_deg is not None
                        else getattr(self.config, "grasp_6d_min_pitch_deg", 0.0)
                    )
                    max_p = float(
                        req.max_pitch_deg
                        if req.max_pitch_deg is not None
                        else getattr(self.config, "grasp_6d_max_pitch_deg", 90.0)
                    )
                    coupled_cb = (
                        make_coupled_place_checker(
                            req.place_target_hint,
                            object_dimensions_m=scene_3d.dimensions_m,
                            symmetry=scene_3d.symmetry,
                            solve_ik_fn=_solve_ik_for_ranker,
                            bounds=bounds,
                            keep_out_zones=keep_out,
                            wrist_camera_mounted=wrist_cam_mounted,
                            floor_z_m=self.config.floor_z_m,
                            calibration_version=calib.version,
                        )
                        if req.place_target_hint is not None
                        and all(k in req.place_target_hint for k in ("x", "y", "z"))
                        else None
                    )
                    # Stage-2 active multi-view wrist RGB-D scan if explicitly requested
                    if is_eye_in_hand and req.enable_multiview_scan and not req.dry_run:
                        fused, scan_steps = self._capture_multiview_wrist_scene(
                            [(frame_live, mask, arm_live, calib_live)],
                            scene_3d.centroid_base_m,
                            req,
                            io,
                            cancel_event,
                            bounds=bounds,
                        )
                        steps += scan_steps
                        if fused is not None:
                            scene_3d = fused
                            t_base_obj_4x4 = scene_3d.t_base_obj.copy()
                            obj_symmetry = scene_3d.symmetry

                    selected_cand_6d, _valid_cands, grasp_6d_diag = rank_and_filter_6d_grasps(
                        scene_3d,
                        generator=self.grasp_6d_generator,
                        collision_model=self.collision_model,
                        grasp_mode=req.grasp_mode,
                        approach_hint=req.approach_hint,
                        max_jaw_width_m=max_jaw_m,
                        min_pitch_deg=min_p,
                        max_pitch_deg=max_p,
                        approach_distance_m=approach_dist_m,
                        floor_z_m=self.config.floor_z_m,
                        fast_path_max_tilt_deg=float(getattr(self.config, "fast_path_max_tilt_deg", 15.0)),
                        wrist_camera_mounted=wrist_cam_mounted,
                        keep_out_zones=keep_out,
                        workspace_bounds=bounds,
                        calibration_version=calib.version,
                        solve_ik_fn=_solve_ik_for_ranker,
                        coupled_place_check_fn=coupled_cb,
                        override_fast_xy=(grasp_pose.x, grasp_pose.y),
                        override_fast_yaw=grasp_pose.yaw,
                        directed_axis=directed_axis,
                    )
                    planner_6d_ran = True

                    # On-demand Stage-2 fallback when single wrist view found zero valid 6-DoF grasps
                    if (
                        selected_cand_6d is None
                        and is_eye_in_hand
                        and not req.dry_run
                        and not req.enable_multiview_scan
                        and bool(getattr(self.config, "multiview_scan_enabled", False))
                    ):
                        fused, scan_steps = self._capture_multiview_wrist_scene(
                            [(frame_live, mask, arm_live, calib_live)],
                            scene_3d.centroid_base_m,
                            req,
                            io,
                            cancel_event,
                            bounds=bounds,
                        )
                        steps += scan_steps
                        if fused is not None:
                            scene_3d = fused
                            t_base_obj_4x4 = scene_3d.t_base_obj.copy()
                            selected_cand_6d, _valid_cands, grasp_6d_diag = rank_and_filter_6d_grasps(
                                scene_3d,
                                generator=self.grasp_6d_generator,
                                collision_model=self.collision_model,
                                grasp_mode=req.grasp_mode,
                                approach_hint=req.approach_hint,
                                max_jaw_width_m=max_jaw_m,
                                min_pitch_deg=min_p,
                                max_pitch_deg=max_p,
                                approach_distance_m=approach_dist_m,
                                floor_z_m=self.config.floor_z_m,
                                fast_path_max_tilt_deg=float(getattr(self.config, "fast_path_max_tilt_deg", 15.0)),
                                wrist_camera_mounted=wrist_cam_mounted,
                                keep_out_zones=keep_out,
                                workspace_bounds=bounds,
                                calibration_version=calib.version,
                                solve_ik_fn=_solve_ik_for_ranker,
                                coupled_place_check_fn=coupled_cb,
                            )
                            grasp_6d_diag["stage_used"] = "stage2_multiview_6dof"
                except Exception as exc:
                    logger.debug("6-DoF scene planner fell back to localized pose: %s", exc)
                    selected_cand_6d = None

            if selected_cand_6d is not None:
                if grasp_6d_diag.get("stage_used") == "stage0_fast_path":
                    # Preserve Stage-0's collision-free yaw (including yaw + pi wrist-camera flip!)
                    grasp_pose = grasp_pose.model_copy(
                        update={"yaw": round(float(selected_cand_6d.pose_base["yaw"]), 6)}
                    )
                else:
                    grasp_pose = _pose_from_dict(selected_cand_6d.pose_base, calibration_version=calib.version)
                    width_along_jaw_m = float(selected_cand_6d.jaw_width_m)
                    eff_scene_bot = (
                        float(scene_3d.bottom_z_m) if scene_3d is not None else float(localized.bottom_z_m)
                    )
                    grasp_offset_from_bottom_m = max(0.005, grasp_pose.z - eff_scene_bot)
            elif req.grasp_mode in ("oblique", "side") or (
                planner_6d_ran and int(grasp_6d_diag.get("candidates_generated", 0)) > 0
            ):
                rej_counts = dict(grasp_6d_diag.get("rejection_counts") or {})
                top_reasons = ", ".join(
                    f"{k}={v}" for k, v in sorted(rej_counts.items(), key=lambda kv: kv[1], reverse=True)[:4]
                )
                col_free_cnt = int(grasp_6d_diag.get("collision_free_count", 0))
                err_code = "IK_UNREACHABLE" if col_free_cnt > 0 else "SAFETY_BLOCKED"
                term_reason = "no_valid_6dof_grasp" if col_free_cnt > 0 else "collision_blocked"
                return self._fail(
                    GraspPhase.FAILED,
                    err_code,
                    term_reason,
                    (
                        f"在 {req.grasp_mode} 模式下未找到无碰撞且姿态 IK 可达的安全抓取位姿，已拦截以防止撞击周边障碍物"
                        f"（已评估 {grasp_6d_diag.get('candidates_generated', 0)} 组候选，无碰撞 {col_free_cnt} 组；"
                        f"主要拦截原因：{top_reasons or 'unknown'}）。"
                    ),
                    steps=steps,
                    first_motion_at=first_motion_at,
                    metadata={"grasp_6d_diagnostics": grasp_6d_diag},
                )

        if width_along_jaw_m > max_jaw_m + 0.008:
            return self._fail(
                GraspPhase.FAILED,
                "PRECONDITION_FAILED",
                "object_too_wide",
                f"目标宽度 {width_along_jaw_m * 1000:.1f} mm 超出夹爪最大张开行程 {self.config.max_jaw_opening_mm:.0f} mm。",
                steps=steps,
                first_motion_at=first_motion_at,
            )

        # Determine whether this execution uses non-vertical 6-DoF orientation & approach corridor
        r_grasp_init = _rpy_to_rotmat(grasp_pose.roll, grasp_pose.pitch, grasp_pose.yaw)
        grasp_pitch_deg = pose_pitch_deg_from_rotmat(r_grasp_init)
        is_6dof_oblique_or_side = bool(
            req.grasp_mode in ("oblique", "side", "pose_6dof")
            or grasp_pitch_deg < 75.0
            or abs(grasp_pose.roll) > 0.25
            or (selected_cand_6d is not None and grasp_6d_diag.get("stage_used") != "stage0_fast_path" and selected_cand_6d.pitch_deg < 75.0)
        )

        # Parallel gripper jaws are 180-deg symmetric around vertical Z ONLY for undirected top-down grasps
        # where the 6-DoF collision checker did NOT already select a specific camera-safe yaw.
        cur_ee_grasp = io.read_arm_state().ee_pose
        explicit_yaw_provided = (
            req.target_pose_base is not None and req.target_pose_base.get("yaw") is not None
        )
        if not is_6dof_oblique_or_side:
            if selected_cand_6d is None:
                cur_heading_yaw = _ee_top_down_heading_yaw(cur_ee_grasp)
                yaw_step = 2.0 * math.pi if (directed_axis or explicit_yaw_provided) else math.pi
                opt_grasp_yaw = _nearest_equivalent_yaw(grasp_pose.yaw, cur_heading_yaw, symmetry_step_rad=yaw_step)
                grasp_pose = _clamp_pose_to_workspace(
                    grasp_pose.model_copy(update={"yaw": round(opt_grasp_yaw, 6)}),
                    bounds,
                    floor_z_m=self.config.floor_z_m,
                )
            else:
                grasp_pose = _clamp_pose_to_workspace(grasp_pose, bounds, floor_z_m=self.config.floor_z_m)

            # Lightweight obstacle pre-check for explicit `target_pose_base` calls (which skipped 6-DoF scene planning):
            # catches obvious wrist-camera/palm crashes into nearby shelves/holders before commanding physical motion!
            if (
                req.target_pose_base is not None
                and bool(getattr(self.config, "enable_6dof", True))
                and not req.dry_run
            ):
                try:
                    env_pkt = io.read_rgbd(timeout_s=0.30)
                    env_arm = io.read_arm_state()
                    env_cal = io.calibration_transform()
                    if env_pkt is not None and env_cal.valid:
                        h_e, w_e = env_pkt.depth_m.shape[:2]
                        d_sub = env_pkt.depth_m[::4, ::4]
                        vv, uu = np.meshgrid(np.arange(0, h_e, 4), np.arange(0, w_e, 4), indexing="ij")
                        d_lo = float(env_pkt.meta.get("min_depth_m", self.config.min_depth_m))
                        d_hi = float(env_pkt.meta.get("max_depth_m", self.config.max_depth_m))
                        m_ok = np.isfinite(d_sub) & (d_sub >= d_lo) & (d_sub <= d_hi)
                        if int(np.count_nonzero(m_ok)) >= 20:
                            k_m = np.asarray(env_pkt.intrinsics_k, dtype=np.float64)
                            z_hw = np.where(m_ok, d_sub.astype(np.float64), 0.0)
                            x_hw = (uu.astype(np.float64) - k_m[0, 2]) * z_hw / max(k_m[0, 0], 1e-6)
                            y_hw = (vv.astype(np.float64) - k_m[1, 2]) * z_hw / max(k_m[1, 1], 1e-6)
                            pts_cam_hw = np.stack([x_hw, y_hw, z_hw], axis=-1)
                            pts_hw3 = env_cal.camera_points_to_base(
                                pts_cam_hw.reshape(-1, 3), ee_pose=env_arm.ee_pose
                            ).reshape(pts_cam_hw.shape)

                            # Exclude capture-time self-EE gripper/wrist silhouette (dilated in 2D image space
                            # to strip D405 stereo skirts around visible fingers in close-range wrist views).
                            ee_c = env_arm.ee_pose
                            p_ee_c = np.array([float(ee_c.x), float(ee_c.y), float(ee_c.z)], dtype=np.float64)
                            if float(np.linalg.norm(p_ee_c)) > 0.05:
                                r_ee_c = _rpy_to_rotmat(float(ee_c.roll), float(ee_c.pitch), float(ee_c.yaw))
                                p_in_ee = np.einsum("hwj,jk->hwk", pts_hw3 - p_ee_c[None, None, :], r_ee_c)
                                self_ee = (
                                    m_ok
                                    & (p_in_ee[..., 0] >= -0.24)
                                    & (p_in_ee[..., 0] <= 0.025)
                                    & (np.abs(p_in_ee[..., 1]) <= 0.105)
                                    & (p_in_ee[..., 2] >= -0.050)
                                    & (p_in_ee[..., 2] <= 0.135)
                                )
                                if np.any(self_ee):
                                    import cv2

                                    kern_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                                    self_ee = cv2.dilate(self_ee.astype(np.uint8), kern_s) > 0
                                    m_ok = m_ok & (~self_ee)

                            pts_b = pts_hw3[m_ok]
                            explicit_w_supplied = bool(
                                req.target_pose_base.get("width_along_jaw_m") is not None
                                or req.target_pose_base.get("object_dimensions_m") is not None
                            )
                            precheck_jaw_w = width_along_jaw_m if explicit_w_supplied else 0.022
                            p_chk = np.array([grasp_pose.x, grasp_pose.y, grasp_pose.z], dtype=np.float64)
                            r_chk = _rpy_to_rotmat(grasp_pose.roll, grasp_pose.pitch, grasp_pose.yaw)
                            pts_in_grasp = (pts_b - p_chk[None, :]) @ r_chk
                            # Exclude points belonging to the target object itself inside the jaw-opening pocket
                            # along its principal axis (+Z_end under top-down grasp), while keeping all side walls,
                            # box rims, shelves, and neighbors outside the jaw pocket.
                            half_target_len = 0.5 * max(0.065, float(obj_length_m or 0.065)) + 0.010
                            in_target_strip = (
                                (np.abs(pts_in_grasp[:, 1]) <= (0.5 * precheck_jaw_w + 0.008))
                                & (np.abs(pts_in_grasp[:, 2]) <= half_target_len)
                                & (pts_in_grasp[:, 0] >= -0.055)
                                & (pts_in_grasp[:, 0] <= 0.015)
                            )
                            d_xy = np.hypot(pts_b[:, 0] - grasp_pose.x, pts_b[:, 1] - grasp_pose.y)
                            pts_obs = pts_b[
                                (~in_target_strip)
                                & (d_xy <= 0.28)
                                & (pts_b[:, 2] >= self.config.floor_z_m + 0.014)
                            ]
                            if pts_obs.shape[0] >= 12:
                                ok_c, _, col_rsn = self.collision_model.check_candidate(
                                    p_chk,
                                    r_chk,
                                    jaw_width_m=precheck_jaw_w,
                                    approach_distance_m=approach_dist_m,
                                    pts_env=pts_obs,
                                    floor_z_m=self.config.floor_z_m,
                                    keep_out_zones=keep_out,
                                    wrist_camera_mounted=wrist_cam_mounted,
                                )
                                if not ok_c and not directed_axis:
                                    # Try flipping wrist camera 180 deg around Z to clear adjacent shelf/holder
                                    alt_yaw = round(
                                        math.atan2(
                                            math.sin(grasp_pose.yaw + math.pi),
                                            math.cos(grasp_pose.yaw + math.pi),
                                        ),
                                        6,
                                    )
                                    r_alt = _rpy_to_rotmat(grasp_pose.roll, grasp_pose.pitch, alt_yaw)
                                    ok_alt, _, _ = self.collision_model.check_candidate(
                                        p_chk,
                                        r_alt,
                                        jaw_width_m=precheck_jaw_w,
                                        approach_distance_m=approach_dist_m,
                                        pts_env=pts_obs,
                                        floor_z_m=self.config.floor_z_m,
                                        keep_out_zones=keep_out,
                                        wrist_camera_mounted=wrist_cam_mounted,
                                    )
                                    if ok_alt:
                                        grasp_pose = grasp_pose.model_copy(update={"yaw": alt_yaw})
                                        ok_c = True
                                if not ok_c:
                                    return self._fail(
                                        GraspPhase.FAILED,
                                        "SAFETY_BLOCKED",
                                        "collision_blocked",
                                        (
                                            f"显式目标位姿 ({grasp_pose.x:.3f}, {grasp_pose.y:.3f}, {grasp_pose.z:.3f})m "
                                            f"检测到周边障碍物碰撞（{col_rsn}），已提前拦截；"
                                            "请改传 bbox_norm/target_query 让 6-DoF 规划器自动避障，或调整抓取方向。"
                                        ),
                                        steps=steps,
                                        first_motion_at=first_motion_at,
                                    )
                except Exception as exc:
                    logger.debug("Explicit target_pose_base obstacle pre-check skipped: %s", exc)

            approach_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            retreat_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            approach_pose = _clamp_pose_to_workspace(
                grasp_pose.model_copy(update={"z": grasp_pose.z + approach_dist_m}),
                bounds,
                floor_z_m=self.config.floor_z_m,
            )
            lift_pose = _clamp_pose_to_workspace(
                grasp_pose.model_copy(update={"z": grasp_pose.z + float(req.lift_height_m)}),
                bounds,
                floor_z_m=self.config.floor_z_m,
            )
        else:
            grasp_pose = _clamp_pose_to_workspace(grasp_pose, bounds, floor_z_m=self.config.floor_z_m)
            r_g = _rpy_to_rotmat(grasp_pose.roll, grasp_pose.pitch, grasp_pose.yaw)
            approach_axis = (
                np.asarray(selected_cand_6d.approach_axis_base, dtype=np.float64)
                if selected_cand_6d is not None
                else r_g[:, 0]
            )
            approach_axis = approach_axis / max(float(np.linalg.norm(approach_axis)), 1e-9)
            retreat_axis = (
                np.asarray(selected_cand_6d.retreat_axis_base, dtype=np.float64)
                if selected_cand_6d is not None
                else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
            retreat_axis = retreat_axis / max(float(np.linalg.norm(retreat_axis)), 1e-9)
            approach_pose = _clamp_pose_to_workspace(
                grasp_pose.model_copy(
                    update={
                        "x": round(grasp_pose.x - approach_dist_m * float(approach_axis[0]), 5),
                        "y": round(grasp_pose.y - approach_dist_m * float(approach_axis[1]), 5),
                        "z": round(grasp_pose.z - approach_dist_m * float(approach_axis[2]), 5),
                    }
                ),
                bounds,
                floor_z_m=self.config.floor_z_m,
            )
            lift_pose = _clamp_pose_to_workspace(
                grasp_pose.model_copy(
                    update={
                        "x": round(grasp_pose.x + float(req.lift_height_m) * float(retreat_axis[0]), 5),
                        "y": round(grasp_pose.y + float(req.lift_height_m) * float(retreat_axis[1]), 5),
                        "z": round(grasp_pose.z + float(req.lift_height_m) * float(retreat_axis[2]), 5),
                    }
                ),
                bounds,
                floor_z_m=self.config.floor_z_m,
            )

        # Enforce orientation-strict IK continuity between `approach_pose` and `grasp_pose`:
        # prevents `approach_pose` from silently degrading orientation by ~100 deg when unreachable
        # at far reach (x ~ 0.47m) and violently flipping J3/J4/J6 during the short descent!
        strict_orient_approach = bool(is_6dof_oblique_or_side)
        strict_orient_grasp = bool(is_6dof_oblique_or_side)
        strict_orient_lift = bool(is_6dof_oblique_or_side)
        if not req.dry_run and hasattr(io, "solve_pose_ik"):
            ok_g_ori, _, _ = _solve_ik_for_ranker(grasp_pose)
            ok_a_ori, _, _ = _solve_ik_for_ranker(approach_pose)
            if ok_g_ori and not ok_a_ori:
                # Try shorter clean approach clearance before rejecting
                for short_d in (min(approach_dist_m, 0.055), 0.040):
                    if short_d >= approach_dist_m - 1e-4:
                        continue
                    cand_app = _clamp_pose_to_workspace(
                        grasp_pose.model_copy(
                            update={
                                "x": round(grasp_pose.x - short_d * float(approach_axis[0]), 5),
                                "y": round(grasp_pose.y - short_d * float(approach_axis[1]), 5),
                                "z": round(grasp_pose.z - short_d * float(approach_axis[2]), 5),
                            }
                        ),
                        bounds,
                        floor_z_m=self.config.floor_z_m,
                    )
                    if _solve_ik_for_ranker(cand_app)[0]:
                        approach_pose = cand_app
                        approach_dist_m = short_d
                        ok_a_ori = True
                        break
            if ok_g_ori and ok_a_ori:
                strict_orient_approach = True
                strict_orient_grasp = True
                strict_orient_lift = bool(_solve_ik_for_ranker(lift_pose)[0])
            elif not ok_g_ori or not ok_a_ori:
                which = "抓取位" if not ok_g_ori else "预抓取悬停位"
                return self._fail(
                    GraspPhase.FAILED,
                    "IK_UNREACHABLE",
                    "approach_ik_unreachable" if ok_g_ori else "grasp_ik_unreachable",
                    (
                        f"{which}姿态 IK 不可达（grasp=({grasp_pose.x:.3f}, {grasp_pose.y:.3f}, {grasp_pose.z:.3f})m，"
                        f"approach=({approach_pose.x:.3f}, {approach_pose.y:.3f}, {approach_pose.z:.3f})m），"
                        "已中止以防止下降段大幅甩腕撞击障碍物；建议改用 6-DoF 斜抓或调整目标点。"
                    ),
                    steps=steps,
                    first_motion_at=first_motion_at,
                )

        # Compute SE(3) grasp-to-object coupling frame (`T_ee_obj`) for downstream 6-DoF placement
        r_be_final = _rpy_to_rotmat(grasp_pose.roll, grasp_pose.pitch, grasp_pose.yaw)
        p_be_final = np.array([grasp_pose.x, grasp_pose.y, grasp_pose.z], dtype=np.float64)
        grasp_strategy_final = (
            selected_cand_6d.strategy
            if selected_cand_6d is not None
            else ("pose_6dof" if is_6dof_oblique_or_side else "top_down")
        )
        grasp_pitch_final_deg = pose_pitch_deg_from_rotmat(r_be_final)
        # For standard vertical top-down grasps on non-tilted objects, keep canonical +Z_obj strictly
        # upright so noisy single-view normals never inject a phantom tilt into `T_ee_obj`.
        if t_base_obj_4x4 is None or (
            not is_6dof_oblique_or_side
            and grasp_pitch_final_deg >= 82.0
            and (scene_3d is None or not scene_3d.surface_frame.is_tilted)
        ):
            t_base_obj_4x4 = np.eye(4, dtype=np.float64)
            t_base_obj_4x4[:3, :3] = _rpy_to_rotmat(0.0, 0.0, grasp_pose.yaw)
            t_base_obj_4x4[:3, 3] = [
                grasp_pose.x,
                grasp_pose.y,
                max(0.0, grasp_pose.z - grasp_offset_from_bottom_m),
            ]
        t_ee_obj_mat = compute_t_ee_obj(p_be_final, r_be_final, t_base_obj_4x4)
        held_frame_obj = HeldObjectFrame(
            object_id=req.target.object_id,
            label=req.target.label or (localized.label if localized else ""),
            t_ee_obj_4x4=[[round(float(v), 6) for v in row] for row in t_ee_obj_mat.tolist()],
            t_base_obj_grasp_4x4=[[round(float(v), 6) for v in row] for row in t_base_obj_4x4.tolist()],
            grasp_pose_base=grasp_pose.model_dump(),
            grasp_is_6dof=bool(is_6dof_oblique_or_side),
            grasp_strategy=grasp_strategy_final,
            object_dimensions_m=[round(float(v), 4) for v in obj_dims[:3]],
            symmetry=obj_symmetry,  # type: ignore[arg-type]
            grasp_offset_from_bottom_m=round(float(grasp_offset_from_bottom_m), 4),
            captured_at=time.monotonic(),
        )

        grasp_pose_meta = grasp_pose.model_dump()
        grasp_pose_meta["directed_axis"] = directed_axis
        if obj_length_m is not None:
            grasp_pose_meta["object_length_m"] = round(obj_length_m, 4)
        if upright_lower_overhang_m is not None:
            grasp_pose_meta["upright_lower_overhang_m"] = round(upright_lower_overhang_m, 4)

        plan_meta: dict[str, Any] = {
            "grasp_pose_base": grasp_pose_meta,
            "approach_pose_base": approach_pose.model_dump(),
            "lift_pose_base": lift_pose.model_dump(),
            "approach_axis_base": [round(float(v), 5) for v in approach_axis],
            "retreat_axis_base": [round(float(v), 5) for v in retreat_axis],
            "grasp_pitch_deg": round(grasp_pitch_final_deg, 2),
            "is_6dof_grasp": bool(is_6dof_oblique_or_side),
            "grasp_strategy": grasp_strategy_final,
            "grasp_6d_diagnostics": grasp_6d_diag,
            "held_object_frame": held_frame_obj.model_dump(),
            "object_dimensions_m": obj_dims,
            "object_height_m": round(obj_height_m, 4),
            "object_length_m": round(obj_length_m, 4) if obj_length_m is not None else None,
            "width_along_jaw_m": round(width_along_jaw_m, 4),
            "grasp_offset_from_bottom_m": round(grasp_offset_from_bottom_m, 4),
            "upright_lower_overhang_m": round(upright_lower_overhang_m, 4) if upright_lower_overhang_m is not None else None,
            "directed_axis": directed_axis,
            "mount_mode": active_mount_mode,
            "camera_id": getattr(io, "camera_id", None) or self.config.camera_peripheral_id,
            "refine_camera_id": getattr(io, "refine_camera_id", None) if has_dual_wrist_refine else None,
            "dual_rgbd_enabled": has_dual_wrist_refine,
            "calibration_version": calib.version,
            "calibration_source": calib.calibration_source,
        }
        if scene_3d is not None:
            plan_meta["surface_frame_3d"] = scene_3d.surface_frame.model_dump()
            plan_meta["multiview_count"] = scene_3d.num_views
        if localized is not None:
            plan_meta["depth_stats"] = localized.depth_stats
            plan_meta["localization_method"] = localized.method

        # 3. Dry-run returns planned 3D grasp geometry with ZERO physical motion
        if req.dry_run:
            return GraspOutcome(
                ok=True,
                phase=GraspPhase.SUCCEEDED,
                error_code="OK",
                termination_reason="dry_run_completed",
                message=(
                    f"RGB-D 3D 抓取试运行完成（目标位姿 base_link=({grasp_pose.x:.3f}, {grasp_pose.y:.3f}, {grasp_pose.z:.3f})m，"
                    f"未下发机械臂物理运动）。"
                ),
                backend_used=self.name,
                steps_executed=0,
                reported_held=False,
                metadata=plan_meta,
            )

        # 4. Pre-open gripper slightly wider than target block
        pre_open = min(1.0, max(0.55, (width_along_jaw_m + 0.028) / max(0.03, max_jaw_m)))
        ok, code, msg, f_ts = io.set_gripper(pre_open)
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            return self._fail(
                GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED,
                code,
                "pre_open_failed",
                f"抓取前预张开夹爪失败：{msg}",
                steps=steps,
                first_motion_at=first_motion_at,
                metadata=plan_meta,
            )

        if cancel_event.is_set():
            return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已取消。", steps=steps, first_motion_at=first_motion_at)

        # 5. Move to pre-grasp approach pose (preserve exact orientation when validated to eliminate descent flip)
        app_move_kwargs: dict[str, Any] = {
            "speed_scale": req.speed_scale,
            "requires_calibration_check": self.config.require_calibration,
        }
        if strict_orient_approach:
            app_move_kwargs["require_orientation"] = True
        ok, code, msg, f_ts = io.move_to_pose(approach_pose, **app_move_kwargs)
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            phase = GraspPhase.CANCELLED if code == "CANCELLED" else (
                GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED
            )
            return self._fail(phase, code, "approach_failed", f"移动至预抓取位失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        # 6. Optional Close-Range Wrist 3D Refinement at Approach Hover (~8-12cm above object):
        #    Skipped when executing low-angle oblique/side 6-DoF grasps (where top-down mask re-centering
        #    would distort the calibrated angled contact pose) or intentional axis-offset grasps.
        refine_flag = self.config.refine_at_approach if req.refine_at_approach is None else bool(req.refine_at_approach)
        has_axis_offset = abs(float(req.target.grasp_along_axis_ratio)) > 1e-4
        has_pixel_prompt = any(
            (
                req.target.bbox_norm is not None,
                req.target.point_norm is not None,
                bool(req.target.fg_points_norm),
                req.target.top_end_point_norm is not None,
            )
        )
        allow_hover_refine = not (is_6dof_oblique_or_side and pose_pitch_deg_from_rotmat(r_be_final) < 45.0)
        should_single_wrist_refine = (
            allow_hover_refine and is_eye_in_hand and not pre_locked_pose and refine_flag and not has_axis_offset
        )
        should_dual_wrist_refine = allow_hover_refine and has_dual_wrist_refine and refine_flag and not has_axis_offset
        if (should_dual_wrist_refine or should_single_wrist_refine) and not cancel_event.is_set():
            cancel_event.wait(0.08)
            refined: LocalizedObject3D | None = None
            proj_uv: tuple[float, float] | None = None
            refine_cal_ver = calib.version
            if should_dual_wrist_refine:
                refined, proj_uv = self._localize_wrist_refine(grasp_pose, req, io, timeout_s=0.35)
                rc = io.refine_calibration_transform()
                if rc is not None and rc.version:
                    refine_cal_ver = rc.version
            else:
                refined, proj_uv = self._localize_reprojected_wrist(
                    grasp_pose,
                    req,
                    io,
                    use_refine_camera=False,
                    allow_point_fallback=False,
                    timeout_s=0.30,
                )
                if refined is None and not has_pixel_prompt:
                    refined, _ = self._localize_live(req, io, timeout_s=0.30)

            if refined is not None:
                cand = _pose_from_dict(refined.grasp_pose_base, calibration_version=refine_cal_ver)
                d_xy = math.hypot(cand.x - grasp_pose.x, cand.y - grasp_pose.y)
                d_z = abs(cand.z - grasp_pose.z)
                if d_xy <= self.config.refine_max_xy_m and d_z <= self.config.refine_max_z_m:
                    prev_x, prev_y, prev_z = grasp_pose.x, grasp_pose.y, grasp_pose.z
                    # Preserve 6-DoF orientation, directed long-axis, or explicit caller yaw
                    if is_6dof_oblique_or_side or directed_axis or explicit_yaw_provided:
                        cand = cand.model_copy(
                            update={"roll": grasp_pose.roll, "pitch": grasp_pose.pitch, "yaw": grasp_pose.yaw}
                        )
                    else:
                        cand = cand.model_copy(
                            update={
                                "yaw": round(
                                    _nearest_equivalent_yaw(cand.yaw, grasp_pose.yaw, symmetry_step_rad=math.pi),
                                    6,
                                )
                            }
                        )
                    cand_clamped = _clamp_pose_to_workspace(cand, bounds, floor_z_m=self.config.floor_z_m)
                    refine_ik_ok = True
                    if strict_orient_grasp and hasattr(io, "solve_pose_ik"):
                        refine_ik_ok = bool(_solve_ik_for_ranker(cand_clamped)[0])
                    if refine_ik_ok:
                        grasp_pose = cand_clamped
                        lift_pose = _clamp_pose_to_workspace(
                            grasp_pose.model_copy(
                                update={
                                    "x": round(grasp_pose.x + float(req.lift_height_m) * float(retreat_axis[0]), 5),
                                    "y": round(grasp_pose.y + float(req.lift_height_m) * float(retreat_axis[1]), 5),
                                    "z": round(grasp_pose.z + float(req.lift_height_m) * float(retreat_axis[2]), 5),
                                }
                            ),
                            bounds,
                            floor_z_m=self.config.floor_z_m,
                        )
                        plan_meta["refined_at_approach"] = True
                        plan_meta["dual_rgbd_refined"] = bool(should_dual_wrist_refine)
                        plan_meta["grasp_pose_base"] = grasp_pose.model_dump()
                        plan_meta["refine_delta_m"] = [
                            round(grasp_pose.x - prev_x, 4),
                            round(grasp_pose.y - prev_y, 4),
                            round(grasp_pose.z - prev_z, 4),
                        ]
                        # Keep `held_object_frame` synchronized with the refined executed grasp pose
                        t_base_obj_ref = t_base_obj_4x4.copy()
                        t_base_obj_ref[0, 3] += grasp_pose.x - prev_x
                        t_base_obj_ref[1, 3] += grasp_pose.y - prev_y
                        t_base_obj_ref[2, 3] = max(0.0, t_base_obj_ref[2, 3] + (grasp_pose.z - prev_z))
                        r_be_ref = _rpy_to_rotmat(grasp_pose.roll, grasp_pose.pitch, grasp_pose.yaw)
                        p_be_ref = np.array([grasp_pose.x, grasp_pose.y, grasp_pose.z], dtype=np.float64)
                        t_ee_obj_ref = compute_t_ee_obj(p_be_ref, r_be_ref, t_base_obj_ref)
                        held_frame_obj = held_frame_obj.model_copy(
                            update={
                                "t_ee_obj_4x4": [[round(float(v), 6) for v in row] for row in t_ee_obj_ref.tolist()],
                                "t_base_obj_grasp_4x4": [[round(float(v), 6) for v in row] for row in t_base_obj_ref.tolist()],
                                "grasp_pose_base": grasp_pose.model_dump(),
                                "captured_at": time.monotonic(),
                            }
                        )
                        plan_meta["held_object_frame"] = held_frame_obj.model_dump()
                        if hasattr(io, "solve_pose_ik"):
                            strict_orient_lift = bool(_solve_ik_for_ranker(lift_pose)[0])
                        if proj_uv is not None:
                            plan_meta["refine_projected_uv"] = [round(proj_uv[0], 4), round(proj_uv[1], 4)]
                        # Re-center slightly above the refined pose before descent when shifted > 3mm
                        if math.hypot(grasp_pose.x - approach_pose.x, grasp_pose.y - approach_pose.y) > 0.003:
                            aligned_hover = _clamp_pose_to_workspace(
                                grasp_pose.model_copy(
                                    update={
                                        "x": round(grasp_pose.x - approach_dist_m * float(approach_axis[0]), 5),
                                        "y": round(grasp_pose.y - approach_dist_m * float(approach_axis[1]), 5),
                                        "z": round(grasp_pose.z - approach_dist_m * float(approach_axis[2]), 5),
                                    }
                                )
                                if is_6dof_oblique_or_side
                                else grasp_pose.model_copy(update={"z": approach_pose.z}),
                                bounds,
                                floor_z_m=self.config.floor_z_m,
                            )
                            ok_align, _, _, _ = io.move_to_pose(aligned_hover, **app_move_kwargs)
                            if ok_align:
                                approach_pose = aligned_hover
                            steps += 1

        if cancel_event.is_set():
            return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已取消。", steps=steps, first_motion_at=first_motion_at)

        # 7. Conservative approach descent to grasp pose:
        #    - Stage-0 fast top-down: single direct move_to_pose (zero extra stop-start overhead!)
        #    - 6-DoF oblique/side: smooth continuous Cartesian SE(3) corridor along +X_end (`require_orientation=True`)
        descend_speed = min(float(req.speed_scale), 0.35 if is_6dof_oblique_or_side else 0.40)
        if is_6dof_oblique_or_side and hasattr(io, "move_cartesian_corridor"):
            raw_wps = interpolate_cartesian_se3(
                [approach_pose.x, approach_pose.y, approach_pose.z],
                [approach_pose.roll, approach_pose.pitch, approach_pose.yaw],
                [grasp_pose.x, grasp_pose.y, grasp_pose.z],
                [grasp_pose.roll, grasp_pose.pitch, grasp_pose.yaw],
                max_step_m=float(getattr(self.config, "cartesian_step_m", 0.018)),
                include_start=False,
            )
            corridor_wps = [
                grasp_pose.model_copy(
                    update={
                        "x": round(xyz[0], 5),
                        "y": round(xyz[1], 5),
                        "z": round(xyz[2], 5),
                        "roll": round(rpy[0], 6),
                        "pitch": round(rpy[1], 6),
                        "yaw": round(rpy[2], 6),
                    }
                )
                for xyz, rpy in raw_wps
            ]
            ok, code, msg, f_ts = io.move_cartesian_corridor(
                corridor_wps,
                speed_scale=descend_speed,
                requires_calibration_check=self.config.require_calibration,
                require_orientation=True,
            )
        else:
            desc_kwargs: dict[str, Any] = {
                "speed_scale": descend_speed,
                "requires_calibration_check": self.config.require_calibration,
            }
            if strict_orient_grasp:
                desc_kwargs["require_orientation"] = True
            ok, code, msg, f_ts = io.move_to_pose(grasp_pose, **desc_kwargs)
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            phase = GraspPhase.CANCELLED if code == "CANCELLED" else (
                GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED
            )
            return self._fail(phase, code, "descent_failed", f"进给至抓取位失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        # 8. Close parallel gripper with configured safe torque limit
        ok, code, msg, f_ts = io.set_gripper(
            0.0,
            max_torque_nm=req.max_torque_nm,
            target_object_id=req.target.object_id,
        )
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            return self._fail(
                GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED,
                code,
                "gripper_close_failed",
                f"闭合夹爪失败：{msg}",
                steps=steps,
                first_motion_at=first_motion_at,
                metadata=plan_meta,
            )

        if cancel_event.wait(0.08):
            return self._fail(GraspPhase.CANCELLED, "CANCELLED", "cancelled", "抓取已取消。", steps=steps, first_motion_at=first_motion_at)

        # 9. Lift / retreat along validated safe retreat vector to clearance height
        z_before_lift = io.read_arm_state().ee_pose.z
        lift_kwargs: dict[str, Any] = {
            "speed_scale": req.speed_scale,
            "requires_calibration_check": self.config.require_calibration,
        }
        if strict_orient_lift:
            lift_kwargs["require_orientation"] = True
        ok, code, msg, f_ts = io.move_to_pose(lift_pose, **lift_kwargs)
        first_motion_at = first_motion_at or f_ts
        steps += 1
        if not ok:
            phase = GraspPhase.CANCELLED if code == "CANCELLED" else (
                GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED
            )
            return self._fail(phase, code, "lift_failed", f"抬升目标失败：{msg}", steps=steps, first_motion_at=first_motion_at, metadata=plan_meta)

        z_after_lift = io.read_arm_state().ee_pose.z
        lift_delta_m = round(float(z_after_lift - z_before_lift), 4)

        # 10. Optional post_action
        if req.post_action == "home":
            io.move_to_preset("home", speed_scale=req.speed_scale)
            steps += 1
        elif req.post_action == "obs":
            preset = (
                self.config.obs_preset_eye_in_hand
                if is_eye_in_hand
                else self.config.obs_preset_eye_to_hand
            )
            io.move_to_preset(preset, speed_scale=req.speed_scale)
            steps += 1

        # 11. Read fresh proprioceptive telemetry (PostConditionVerifier will independently re-verify!)
        time.sleep(0.03)
        tel = io.read_telemetry()
        held = bool(tel.is_holding_detected)
        jaw_mm = round(float(tel.opening_m) * 1000.0, 2)
        tau7 = round(float(tel.torques_nm[6]), 3) if tel.torques_nm.size >= 7 else None

        if not held:
            if hasattr(io, "clear_held_object_frame"):
                io.clear_held_object_frame()
            return GraspOutcome(
                ok=False,
                phase=GraspPhase.FAILED,
                error_code="GRASP_EMPTY",
                termination_reason="empty_grasp",
                message="抬升后夹爪传感器未检测到夹持物体（空抓），已中止且禁止自动重试。",
                backend_used=self.name,
                steps_executed=steps,
                reported_held=False,
                final_jaw_mm=jaw_mm,
                final_tau7_nm=tau7,
                lift_delta_m=lift_delta_m,
                first_motion_at=first_motion_at,
                metadata=plan_meta,
            )

        # Record SE(3) held-object coupling transform for downstream 6-DoF placement
        if hasattr(io, "record_held_object_frame"):
            io.record_held_object_frame(held_frame_obj.model_dump())

        strat_tag = f"（{plan_meta['grasp_strategy']}, pitch={plan_meta['grasp_pitch_deg']:.0f}°）" if is_6dof_oblique_or_side else ""
        return GraspOutcome(
            ok=True,
            phase=GraspPhase.SUCCEEDED,
            error_code="OK",
            termination_reason="lifted_and_held",
            message=(
                f"已通过 RGB-D {'6-DoF' if is_6dof_oblique_or_side else '3D'} 抓取「{req.target.label or '目标物体'}」"
                f"{strat_tag}并抬升 {lift_delta_m * 100:.1f} cm（夹爪开度 {jaw_mm:.1f} mm）。"
            ),
            backend_used=self.name,
            steps_executed=steps,
            reported_held=True,
            final_jaw_mm=jaw_mm,
            final_tau7_nm=tau7,
            lift_delta_m=lift_delta_m,
            first_motion_at=first_motion_at,
            metadata=plan_meta,
        )

    def close(self) -> None:
        return

"""10 Hz wrist RGBM loop. Only the control thread can submit guarded targets."""

from __future__ import annotations

import json
import logging
import math
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rebot_agent.core.config import AppConfig, BoundingBox3D, GraspConfig
from rebot_agent.manipulation.base import MotionReply, RobotGraspIO
from rebot_agent.manipulation.models import (
    ArmTelemetrySnapshot,
    GraspOutcome,
    GraspPhase,
    GraspRequest,
    GraspTarget,
)

from .downloader import (
    DownloadCancelledError,
    default_policy_dir,
    default_tracker_dir,
    ensure_student6d_assets,
    is_policy_dir_ready,
    is_tracker_dir_ready,
)
from .heuristics import (
    YAW_MIN_DEPTH_M,
    GripperContactGuard,
    PinchLiftGuard,
    YawAlignState,
    apply_close_settle,
    apply_yaw_alignment,
    estimate_mask_minor_width_px,
    is_active_pinch,
    localize_policy_mask,
    regulate_gripper_hold,
    zero_policy_memory,
)
from .kinematics import (
    B601KinematicsNP,
    HardwareMotion,
    JawCalibration,
    MotionLimitError,
    array,
    build_j1_canonical28_state,
    check_target_reachability,
    quat_matrix,
    validate_motion_config,
)
from .policy import PolicyProtocol, RKNNStudent6DPolicy, resolve_inference_backend
from .tracker import (
    FKReprojectionGate,
    TrackResult,
    WristCameraProjector,
    _shift_mask,
    create_tracker,
    discover_trackers,
)

logger = logging.getLogger(__name__)


class _Abort(Exception):
    def __init__(self, code: str, reason: str, message: str = ""):
        super().__init__(message or reason)
        self.code, self.reason = code, reason


@dataclass
class _Image:
    frame: np.ndarray
    stamp: float
    end: np.ndarray
    wrist: np.ndarray
    depth: float
    pred: tuple[float, float] | None
    exclude: np.ndarray


def _track(tracker: Any, image: _Image) -> TrackResult:
    return tracker.track(image.frame, fk_pred_uv=image.pred, exclude_mask=image.exclude)


class _TrackerWorker(threading.Thread):
    """One replaceable pending image and one completed result with its capture pose."""

    def __init__(self, tracker: Any):
        super().__init__(name="student6d-tracker", daemon=True)
        self.tracker = tracker
        self.condition = threading.Condition()
        self.pending: _Image | None = None
        self.ready: tuple[int, _Image, TrackResult | Exception] | None = None
        self.generation = 0
        self.stopping = False

    def submit(self, image: _Image) -> tuple[int, _Image, TrackResult | Exception] | None:
        with self.condition:
            ready, self.ready = self.ready, None
            self.generation += 1
            self.pending = image
            self.condition.notify()
            return ready

    def run(self) -> None:
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending is not None or self.stopping)
                if self.stopping:
                    return
                image, self.pending = self.pending, None
                generation = self.generation
            try:
                result = _track(self.tracker, image)
            except Exception as exc:
                result = exc
            with self.condition:
                self.ready = generation, image, result
                if isinstance(result, Exception):
                    return

    def shutdown(self) -> None:
        with self.condition:
            self.stopping = True
            self.pending = None
            self.condition.notify()
        self.join(timeout=2.0)


def _b601_dm_profile(app: AppConfig) -> dict[str, Any]:
    """Use the adapter's URDF joint coordinates and linear jaw travel, without a calibration file."""
    hw, ws = app.hardware, app.workspace
    if hw.adapter not in ("rebot_b601_dm", "mujoco_b601_dm") or hw.arm_limits.dof != 6:
        raise ValueError("A Student6D profile_path is required outside B601-DM")
    if ws.frame_id != "base_link" or ws.unit != "m":
        raise ValueError("B601-DM grasp workspace must be in base_link metres")

    def box(bounds: BoundingBox3D) -> dict[str, list[float]]:
        return {"min_m": [bounds.x_min, bounds.y_min, bounds.z_min],
                "max_m": [bounds.x_max, bounds.y_max, bounds.z_max]}

    t, arm = hw.transport, hw.arm_limits
    closed, opened = float(t["gripper_closed_rad"]), float(t["gripper_open_rad"])
    speed = min(arm.max_joint_velocity_rad_s, float(t["max_safe_joint_velocity_rad_s"]),
                float(t["default_joint_velocity_rad_s"]))
    limits = [
        dict(min_position=lo, max_position=hi, max_velocity=speed)
        for lo, hi in zip(arm.joint_min_rad, arm.joint_max_rad, strict=True)
    ]
    limits.append(dict(min_position=min(closed, opened), max_position=max(closed, opened),
                       max_velocity=min(float(t["gripper_max_speed_rad_s"]), app.grasp.jaw_close_speed)))
    bounds = box(ws.safe_workspace_bounds)
    # The path guard checks both the tool floor and the enclosing box. Only
    # change the local copy, never the shared workspace or its keep-out boxes.
    if app.grasp.floor_z_m is not None:
        bounds["min_m"][2] = app.grasp.floor_z_m
    return {
        "model_offsets_rad": [0.] * 6,
        "home_positions": [*t["home_joints_rad"], opened],
        "limits": limits,
        "workspace": {
            "floor_z_m": bounds["min_m"][2],
            "transfer_floor_z_m": ws.safe_workspace_bounds.z_min,
            "box_min_m": bounds["min_m"], "box_max_m": bounds["max_m"],
            "check_points_end_m": [], "max_reach_m": arm.max_reach_m,
            "keepout_boxes": [box(zone) for zone in ws.keep_out_zones],
        },
        "gripper_policy": {
            # Same 80 mm nominal full stroke as the B601 telemetry bridge. The configured
            # max_jaw_opening_mm caps commands independently of the position mapping.
            "jaw_opening": {"points": [[closed, 0.], [opened, .08]]},
            "closing_guard": {"trip_torque_nm": app.grasp.trip_torque_nm},
        },
    }


class Student6DGraspRunner:
    name = "student6d"

    def __init__(
        self, config: GraspConfig | AppConfig | None = None, *, root_dir: str | Path = ".",
        transport: dict[str, Any] | None = None, policy: PolicyProtocol | None = None,
        tracker: Any = None, cfg: dict[str, Any] | None = None, profile: dict[str, Any] | None = None,
        urdf_path: str | Path | None = None, step_dt_override: float | None = None,
    ):
        self._app = config if isinstance(config, AppConfig) else None
        self._nominal_profile: dict[str, Any] | None = None
        self._vision_models_dir = config.vision.models_dir if isinstance(config, AppConfig) else ""
        if isinstance(config, AppConfig):
            transport = config.hardware.transport
            config = config.grasp
        self.config = config or GraspConfig()
        self.root = Path(root_dir)
        self.urdf = urdf_path or self.config.urdf_path or (transport or {}).get("urdf_path")
        self.dt = 0.1 if step_dt_override is None else max(0., step_dt_override)
        self.policy, self.tracker = policy, tracker
        self._manifest, self._profile = cfg, profile
        self._lock = threading.Lock()
        self._initialized = False
        self._worker: _TrackerWorker | None = None
        self.jaw: JawCalibration | None = None

    def _path(self, path: str | Path) -> Path:
        if not path:
            raise ValueError("Student6D asset path missing")
        return self.root / path

    def _models_root(self) -> Path:
        return self._path(self.config.models_dir or self._vision_models_dir or "data/models")

    def _initialize(self, *, cancel_event: threading.Event | None = None) -> None:
        c = self.config
        # Workspace and motor endpoints may have changed between grasp requests.
        nominal = None
        if self._profile is None and not c.profile_path and self._app is not None:
            nominal = _b601_dm_profile(self._app)
        if self._initialized and nominal == self._nominal_profile:
            return
        self._initialized = False
        runtime = resolve_inference_backend(c.inference_backend)
        model_dir = self._path(c.model_dir) if c.model_dir else None
        directory = self._path(c.tracker_dir) if c.tracker_dir else None
        needs_tracker = self.tracker is None and c.tracker_backend != "fallback" and c.tracker_variant != "none"
        if c.auto_download and (self.policy is None or needs_tracker):
            model_dir, directory, _ = ensure_student6d_assets(
                models_root=self._models_root(), runtime=runtime, include_policy=self.policy is None,
                model_dir=model_dir, tracker_dir=directory, model_variant=c.model_variant,
                tracker_variant=c.tracker_variant if needs_tracker else "none",
                repo=c.model_repo, tag=c.model_release_tag, mirror_base_url=c.download_mirror_url,
                skip_self_test=c.skip_policy_self_test, timeout_sec=c.download_timeout_sec,
                cancel_event=cancel_event,
            )
        elif not c.auto_download:
            if self.policy is None and model_dir is None:
                model_dir = default_policy_dir(
                    self._models_root(), tag=c.model_release_tag, variant=c.model_variant, runtime=runtime,
                )
                if not is_policy_dir_ready(model_dir, runtime, skip_self_test=c.skip_policy_self_test):
                    raise ValueError(
                        "Student6D model directory missing; run `uv run python scripts/sync_vision_models.py "
                        "--download-student6d` or set `grasp.model_dir`."
                    )
            if needs_tracker and directory is None and not c.trackers_root:
                candidate = default_tracker_dir(
                    self._models_root(), tag=c.model_release_tag, variant=c.tracker_variant, runtime=runtime,
                )
                if is_tracker_dir_ready(candidate, runtime):
                    directory = candidate
        profile = self._profile if self._profile is not None else nominal
        if profile is None:
            profile = json.loads(self._path(c.profile_path).read_text(encoding="utf-8"))
        if self.tracker is None:
            if directory is None and c.trackers_root:
                bundles = discover_trackers(self._path(c.trackers_root))
                directory = next((b["dir"] for b in bundles if b["dir"]), None)
            self.tracker = create_tracker(
                c.tracker_backend, directory, core_mask="core1" if runtime == "rknn" else None,
            )
        if self.policy is None:
            backend = getattr(self.tracker, "backend", "")
            local = backend == "rknn" or (backend == "rk1820" and not self.tracker.endpoint)
            self.policy = RKNNStudent6DPolicy(
                model_dir, runtime, core_mask="core0" if local else "auto",
                skip_self_test=c.skip_policy_self_test,
            )
        cfg = self.cfg = dict(self._manifest if self._manifest is not None else self.policy.manifest)
        if self.policy.in_channels != 4 or cfg["policy_hz"] != 10 or cfg["format"] != "student6d_rgbm_gru":
            raise ValueError("Expected a 10 Hz Student6D RGBM policy")
        if c.enable_threshold is not None:
            cfg["enable_threshold"] = c.enable_threshold
        if hasattr(self.tracker, "set_min_visible_pixels"):
            self.tracker.set_min_visible_pixels(cfg.get("min_visible_pixels", 24))
        self.kin = B601KinematicsNP(self._path(self.urdf), cfg, profile)
        self.jaw = JawCalibration(profile)
        validate_motion_config(cfg, self.jaw)
        self.release_width = self.jaw.release_width
        self.motion = HardwareMotion(self.kin, profile)
        self.motion.approach_gate_dist_m = None  # RGBM decides when to close.
        self.motion.jaw_close_max_velocity = self.jaw.close_max_velocity = c.jaw_close_speed
        self.motion.servo_speeds[6] = min(self.motion.servo_speeds[6], c.jaw_close_speed)
        if self.motion.jaw_close_lead_max_rad is None:
            self.motion.jaw_close_lead_max_rad = .18
        self.table_z = 0.
        if c.z_cal_file:
            cal = json.loads(self._path(c.z_cal_file).read_text(encoding="utf-8"))
            self.table_z, floor = float(cal["table_z_m"]), float(cal["floor_z_m"])
            if not (-.12 <= self.table_z <= .25 and -.12 <= floor <= .25):
                raise ValueError("Invalid table or floor calibration")
            self.motion.floor = max(floor, self.motion.floor) if nominal is not None else floor
        if nominal is not None or c.z_cal_file:
            # Use the same lower bound for IK candidates and the sampled path.
            self.kin.floor = self.motion.floor
        obs = profile.get("observation_model_joints_rad") or cfg["observation_model_joints_rad"]
        self.obs = self.kin.model_to_hw(obs)
        self.camera = WristCameraProjector(
            cfg["width"], cfg["height"], c.hfov_deg, cfg.get("camera_mount_tilt_deg", 34.46),
            cfg.get("optical_center_in_end_m", [-.136, .0018, .110]),
        )
        self._nominal_profile = nominal
        self._initialized = True

    def execute(self, req: GraspRequest, io: RobotGraspIO, cancel_event: threading.Event) -> GraspOutcome:
        with self._lock:
            episode = _Episode(self, req, io, cancel_event)
            try:
                episode.check_cancel()
                if not (req.move_to_obs_first and not req.dry_run and callable(getattr(io, "refresh_target", None))):
                    episode.validate_target()
                if self._worker is not None and self._worker.is_alive():
                    raise _Abort("RESOURCE_BUSY", "tracker_still_running")
                self._initialize(cancel_event=cancel_event)
                episode.check_cancel()
                return episode.run()
            except DownloadCancelledError:
                return episode.outcome("cancelled", "CANCELLED")
            except _Abort as exc:
                return episode.outcome(exc.reason, exc.code, str(exc))
            except MotionLimitError as exc:
                return episode.outcome(str(exc), "SAFETY_BLOCKED")
            except Exception as exc:
                logger.exception("Student6D failed during %s", episode.phase)
                return episode.outcome("execution_error", "INTERNAL_ERROR", str(exc))
            finally:
                if episode.worker is not None:
                    episode.worker.shutdown()
                    if not episode.worker.is_alive():
                        self._worker = None
                episode.finish_trace()

    def close(self) -> None:
        with self._lock:
            if self._worker and self._worker.is_alive():
                self._worker.shutdown()
                if self._worker.is_alive():
                    raise RuntimeError("Tracker has not stopped")
            self._initialized = False
            tracker, self.tracker = self.tracker, None
            policy, self.policy = self.policy, None
            self._worker = None
            try:
                if tracker is not None:
                    tracker.close()
            finally:
                if policy is not None:
                    policy.close()


class _Episode:
    """Mutable evidence belongs to one request, including all debounce windows and GRU state."""

    def __init__(self, runner: Student6DGraspRunner, req: GraspRequest, io: RobotGraspIO, cancel: threading.Event):
        self.r, self.req, self.io, self.cancel = runner, req, io, cancel
        self.c = runner.config
        self.phase = GraspPhase.INIT
        self.steps = self.pinch = self.slip = self.empty = self.lost = self.jumps = self.settle = 0
        self.window: list[float] = []
        self.lift: PinchLiftGuard | None = None
        self.guard = GripperContactGuard()
        self.yaw = YawAlignState()
        self.worker: _TrackerWorker | None = None
        self.generation = 0
        self.first_motion: float | None = None
        self.stalled: float | None = None
        self.z = self.opening = 0.
        self.tau: float | None = None
        self.commanded: np.ndarray | None = None
        self.width_estimate: float | None = None
        self.cam_depth = .32
        self.trace: Path | None = None
        self.last_frame: np.ndarray | None = None
        self.deadline = time.monotonic() + req.timeout_sec

    def outcome(self, reason: str, code: str = "OK", message: str = "") -> GraspOutcome:
        phase = {
            "OK": GraspPhase.SUCCEEDED, "CANCELLED": GraspPhase.CANCELLED,
            "SAFETY_BLOCKED": GraspPhase.SAFETY_BLOCKED,
        }.get(code, GraspPhase.FAILED)
        return GraspOutcome(
            ok=code == "OK", phase=phase, error_code=code, termination_reason=reason,
            message=message or reason, first_motion_at=self.first_motion, steps_executed=self.steps,
            reported_held=code == "OK" and not self.req.dry_run,
            final_jaw_mm=self.opening * 1000., final_tau7_nm=self.tau,
            lift_delta_m=self.z - self.lift.pinch_lift_z if self.lift else None,
            trace_dir=str(self.trace) if self.trace else None,
            metadata={"dry_run": True} if self.req.dry_run else {},
        )

    def validate_target(self) -> None:
        try:
            self.req.target.validate_prompt()
        except ValueError as exc:
            raise _Abort("INVALID_PARAMS", "invalid_target", str(exc)) from exc

    def check_cancel(self) -> None:
        if self.cancel.is_set():
            raise _Abort("CANCELLED", "cancelled")

    def _accepted(self, reply: MotionReply | tuple[bool, str, str]) -> None:
        if len(reply) == 4 and self.first_motion is None:
            self.first_motion = reply[3]
        self.check_cancel()
        if not reply[0]:
            code = reply[1] if reply[1] and reply[1] != "OK" else "HARDWARE_ERROR"
            raise _Abort(code, "motion_rejected", reply[2])

    def _telemetry(self) -> ArmTelemetrySnapshot:
        sample = self.io.read_telemetry()
        if (not 0 <= sample.max_age_ms <= self.c.max_telemetry_age_ms
                or not 0 <= (time.monotonic() - sample.sampled_at) * 1000 <= self.c.max_telemetry_age_ms):
            raise _Abort("HARDWARE_ERROR", "stale_telemetry")
        array(sample.positions_hw, (7,))
        array(sample.torques_nm, (7,))
        if not math.isfinite(sample.opening_m):
            raise _Abort("HARDWARE_ERROR", "invalid_opening")
        return sample

    def _transfer(self, destination: str, *, open_jaw: bool = False) -> None:
        target = self.r.obs if destination == "obs" else self.io.home_joints()
        if target is None:
            target = self.r.motion.home
        hw = self._telemetry().positions_hw
        self.r.motion.check_path(hw, np.r_[target, hw[6]], transfer=True)
        self.check_cancel()
        if time.monotonic() >= self.deadline:
            raise _Abort("TIMEOUT", "timeout")
        self._accepted(self.io.move_to_joints(
            np.asarray(target).tolist(), speed_scale=min(self.c.move_speed, self.req.speed_scale),
            gripper_open_ratio=1.0 if open_jaw else None,
        ))

    def _init_tracker(self, frame: np.ndarray, target: GraspTarget) -> TrackResult:
        h, w = frame.shape[:2]

        def point(p: list[float]) -> tuple[int, int]:
            return min(int(p[0] * w), w - 1), min(int(p[1] * h), h - 1)

        tracker = self.r.tracker
        if hasattr(tracker, "reset"):
            tracker.reset()
        if target.bbox_norm is not None:
            a, b = point(target.bbox_norm[:2]), point(target.bbox_norm[2:])
            if a[0] >= b[0] or a[1] >= b[1]:
                raise _Abort("INVALID_PARAMS", "empty_bbox")
            return tracker.init_box(frame, *a, *b)
        fg = [point(p) for p in target.fg_points_norm]
        if target.point_norm is not None:
            fg.insert(0, point(target.point_norm))
        bg = [point(p) for p in target.bg_points_norm]
        return tracker.init_point(frame, *fg[0], fg_points=fg, bg_points=bg)

    def _track_image(self, image: _Image) -> TrackResult:
        if self.phase == GraspPhase.INIT_TRACKER:
            raw = self._init_tracker(image.frame, self.req.target)
            if not raw.valid:
                raise _Abort("OBJECT_NOT_FOUND", raw.rejected_reason or "tracker_init_failed")
            self.cam_depth = image.depth = self.r.camera.plane_depth(
                raw.centroid_uv, self.r.kin.base[2] + self.r.table_z + .02, image.end, image.wrist,
            ) or .32
            ready = (0, image, raw)
            if not self.c.sync_tracker:
                self.worker = self.r._worker = _TrackerWorker(self.r.tracker)
                self.worker.start()
            self.phase = GraspPhase.GRASPING
        elif self.worker is not None:
            ready = self.worker.submit(image)
        else:
            ready = (self.steps, image, _track(self.r.tracker, image))

        if ready is not None:
            self.generation, source, raw = ready
            if isinstance(raw, Exception):
                raise raw
            self.source = source
            self.result = self.gate.update(
                raw, source.end, source.wrist, source.depth, allow_motion=self.lift is not None,
            )
        result = self.result
        if time.monotonic() - self.source.stamp > .5:
            result = result.reject("target_lost_timeout")
        elif self.source is not image and result.valid and self.lift is None:
            pred = self.gate.predict(image.end, image.wrist)
            if pred is None:
                result = result.reject("fk_reproj_jump")
            else:
                dx, dy = np.rint(np.subtract(pred, result.centroid_uv)).astype(int)
                mask = _shift_mask(result.mask, dx, dy)
                if np.count_nonzero(mask) < self.r.cfg.get("min_visible_pixels", 24):
                    result = result.reject("target_lost")
                else:
                    result = replace(result, mask=mask)
        if self.lift is None:
            if result.valid:
                self.lost = self.jumps = 0
            else:
                self.lost += 1
                self.jumps = self.jumps + 1 if result.rejected_reason == "fk_reproj_jump" else 0
                if self.jumps >= self.c.max_reproj_jumps:
                    raise _Abort("OBJECT_NOT_FOUND", "fk_reproj_jump")
                if result.rejected_reason == "target_lost_timeout" or self.lost > self.c.max_lost_steps:
                    raise _Abort("OBJECT_NOT_FOUND", "target_lost_timeout")
        return result

    def _infer(
        self, image: _Image, result: TrackResult, q: np.ndarray, tcp: np.ndarray,
    ) -> tuple[np.ndarray, float, bool]:
        r = self.r
        state = build_j1_canonical28_state(
            q, self.opening, tcp, image.wrist, self.previous, r.kin.base,
            (r.kin.lower[0], r.kin.upper[0]), prompt_valid=float(result.valid),
            hfov_deg=self.c.hfov_deg, width=r.camera.width, height=r.camera.height,
        )
        mask = np.zeros(image.frame.shape[:2], np.float32)
        if result.valid:
            mask, _ = localize_policy_mask(result.mask, self.cam_depth, r.camera.fx)
        action, self.hidden, aux = r.policy.infer(image.frame, state, self.hidden, mask)
        action = array(action, (8,), np.float32)
        self.previous = np.clip(action, -1., 1.)
        depth = float(np.linalg.norm(aux[:3]))
        world = tcp + quat_matrix(image.wrist) @ aux[:3]
        cam_depth = r.camera.depth_of(world, image.end, image.wrist)
        if cam_depth is not None and .06 <= cam_depth <= 1.5:
            self.cam_depth = cam_depth
        if result.valid and self.guard.contact_position is None and action[6] > 0:
            if depth >= YAW_MIN_DEPTH_M and self.c.auto_jaw_yaw:
                self.yaw.observe(result.mask, float(q[5]))
            if self.c.auto_jaw_width:
                px = estimate_mask_minor_width_px(mask)
                if px is not None:
                    estimate = float(np.clip(px * self.cam_depth / r.camera.fx, .008, .080))
                    self.width_estimate = .75 * (self.width_estimate or estimate) + .25 * estimate
        reach = check_target_reachability(
            r.kin, tcp, image.wrist, aux, action[7], enable_threshold=r.cfg["enable_threshold"],
            reach_threshold=self.c.reach_threshold,
        )
        return action, depth, reach["reason"] == "ok"

    def _evidence(self, hw: np.ndarray, action: np.ndarray, now: float, enabled: bool) -> bool:
        r, c = self.r, self.c
        closing = enabled and action[6] <= -0.2
        target = r.jaw.position(0.) if closing or self.lift else r.jaw.position(self.cap)
        self.guard.update(target, hw[6], self.tau, r.jaw)
        active = is_active_pinch(
            self.guard.contact_position, self.tau, self.opening,
            hold_min_torque_nm=c.hold_min_torque_ratio * r.jaw.trip,
            min_object_width_m=c.min_object_width_m, max_object_width_m=c.max_jaw_opening_mm / 1000.,
        )
        if now >= self.deadline:
            if (self.phase == GraspPhase.LIFTING and active
                    and self.z - self.lift.pinch_lift_z >= .02):
                self.phase = GraspPhase.VERIFY_HOLD
                self.deadline = now + c.hold_confirm_ticks * r.dt + .5
            else:
                raise _Abort("TIMEOUT", "timeout")
        if self.phase == GraspPhase.GRASPING:
            self.empty = self.empty + 1 if closing else 0
            self.pinch = self.pinch + 1 if closing and active else 0
            if self.empty >= c.empty_close_confirm_ticks and self.opening < c.min_object_width_m:
                raise _Abort("GRASP_EMPTY", "empty_grasp_closed")
            if self.pinch >= c.pinch_confirm_ticks:
                ceiling = float(r.kin.base[2]) + float(r.cfg.get("z_max_base_m", .58)) - .02
                if self.z >= ceiling:
                    raise _Abort("SAFETY_BLOCKED", "no_lift_clearance")
                self.lift = PinchLiftGuard(self.z, self.req.lift_height_m, ceiling)
                self.phase = GraspPhase.LIFTING
        if self.lift:
            self.slip = 0 if active else self.slip + 1
            if self.slip >= c.slip_confirm_ticks:
                raise _Abort("GRASP_EMPTY", "slipped_during_lift")
            if self.z >= self.lift.target_z:
                self.phase = GraspPhase.VERIFY_HOLD
        return active

    def _dispatch(self, hw: np.ndarray, q: np.ndarray, image: _Image, action: np.ndarray,
                  depth: float, enabled: bool, active: bool) -> bool:
        r, req = self.r, self.req
        now = time.monotonic()
        if self.lift is None and not enabled:
            if self.stalled is None:
                self.stalled = now
            if now - self.stalled >= self.c.stalled_timeout_sec:
                raise _Abort("INTERNAL_ERROR", "out_of_reach_or_stalled")
            if self.commanded is not None:
                self._hold(hw)
            return False
        self.stalled = None
        if self.phase == GraspPhase.VERIFY_HOLD or (self.lift and not active):
            self._hold(hw)
            if self.phase == GraspPhase.VERIFY_HOLD:
                self.window.append(self.opening)
                if max(self.window) - min(self.window) > self.c.max_hold_opening_drop_m:
                    raise _Abort("GRASP_EMPTY", "hold_opening_collapsed")
            if not active:
                self.window.clear()
                return False
            return len(self.window) >= self.c.hold_confirm_ticks

        if self.lift:
            cmd = self.lift.action(image.wrist, self.z, r.cfg["trans_limit_m"])
        else:
            cmd = apply_yaw_alignment(self.yaw, action, q[5], r.kin, depth)
            cmd, self.settle = apply_close_settle(
                cmd, self.opening, self.guard.contact_position is not None, self.settle,
            )
        previous = self.commanded if self.commanded is not None else hw
        goal, ok, reason = r.motion.policy_target(
            q, self.opening, cmd, hw, previous, r.jaw, self.guard.is_contact(self.tau, r.jaw),
            approach_distance_m=depth, max_opening_m=self.cap,
        )
        if not ok:
            raise _Abort("SAFETY_BLOCKED", reason)
        goal = regulate_gripper_hold(goal, self.guard, r.jaw, r.motion, self.tau, cmd[6], active)
        r.motion.check_path(hw, goal, policy=True)
        self.check_cancel()
        self._accepted(self.io.stream_target(goal, speed_scale=req.speed_scale, max_torque_nm=req.max_torque_nm))
        self.commanded = goal
        return False

    def _hold(self, hw: np.ndarray) -> None:
        hold = hw.copy()
        if self.guard.contact_position is not None:
            hold[6] = self.guard.contact_position
        self.r.motion.check_path(hw, hold, policy=True)
        self.check_cancel()
        self._accepted(self.io.hold_current(hold, max_torque_nm=self.req.max_torque_nm))
        self.commanded = hold

    def _record(self, frame: np.ndarray, action: np.ndarray, valid: bool, enabled: bool) -> None:
        if self.trace is None:
            return
        self.last_frame = frame
        if self.steps == 1:
            cv2.imwrite(str(self.trace / "first_frame.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        with (self.trace / "trace.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(
                step=self.steps, phase=self.phase, tcp_z_m=self.z, opening_m=self.opening,
                tau7_nm=self.tau, action=action.tolist(), tracking=valid, enabled=enabled,
                track_generation=self.generation, guard_trips=self.guard.guard_trips,
            )) + "\n")

    def finish_trace(self) -> None:
        if self.trace is not None and self.last_frame is not None:
            try:
                cv2.imwrite(str(self.trace / "last_frame.png"), cv2.cvtColor(self.last_frame, cv2.COLOR_RGB2BGR))
            except cv2.error:
                logger.warning("Could not save last Student6D frame", exc_info=True)

    def run(self) -> GraspOutcome:
        r, c, req = self.r, self.c, self.req
        self.gate = FKReprojectionGate(r.camera, c.max_reproj_jump_px)
        self.previous, self.hidden = zero_policy_memory(int(r.cfg.get("hidden_dim", 512)))
        r.jaw.trip = req.trip_torque_nm or c.trip_torque_nm
        if c.trace_dir:
            root = r._path(c.trace_dir)
            root.mkdir(parents=True, exist_ok=True)
            self.trace = Path(tempfile.mkdtemp(prefix="grasp-", dir=root))
        if req.move_to_obs_first and not req.dry_run:
            self.phase = GraspPhase.MOVE_TO_OBS
            self._transfer("obs", open_jaw=True)
            self.validate_target()
        self.phase = GraspPhase.INIT_TRACKER
        last_frame_at = time.monotonic()
        while True:
            self.check_cancel()
            tick = time.monotonic()
            packet = self.io.read_frame_rgb(timeout_s=0.05)
            self.check_cancel()
            if packet is None:
                if time.monotonic() >= self.deadline:
                    raise _Abort("TIMEOUT", "timeout")
                if time.monotonic() - last_frame_at > c.max_frame_age_sec:
                    raise _Abort("HARDWARE_ERROR", "stale_frame")
                self.cancel.wait(.002)
                continue
            frame, stamp, _ = packet
            if not 0 <= time.monotonic() - stamp <= c.max_frame_age_sec:
                raise _Abort("HARDWARE_ERROR", "stale_frame")
            last_frame_at = stamp
            if frame.shape[:2] != (r.camera.height, r.camera.width):
                frame = cv2.resize(frame, (r.camera.width, r.camera.height), interpolation=cv2.INTER_AREA)
            sample = self._telemetry()
            hw = sample.positions_hw
            self.opening, self.tau = float(sample.opening_m), float(sample.torques_nm[6])
            q = r.kin.hw_to_model(hw[:6])
            tcp, wrist, end, *_ = r.kin.forward_kinematics(q)
            self.z = float(tcp[2])
            image = _Image(
                frame, stamp, end, wrist, self.cam_depth, self.gate.predict(end, wrist),
                r.camera.gripper_mask(self.opening),
            )
            result = self._track_image(image)
            self.check_cancel()
            action, depth, enabled = self._infer(image, result, q, tcp)
            self.check_cancel()
            now = time.monotonic()
            if now - stamp > c.max_frame_age_sec:
                raise _Abort("HARDWARE_ERROR", "stale_frame")
            if (now - sample.sampled_at) * 1000. > c.max_telemetry_age_ms:
                raise _Abort("HARDWARE_ERROR", "stale_telemetry")
            self.steps += 1
            if req.dry_run:
                self._record(frame, action, result.valid, enabled)
                if now >= self.deadline:
                    raise _Abort("TIMEOUT", "timeout")
                if self.steps >= c.dry_run_steps:
                    return self.outcome("dry_run_completed")
            else:
                self.cap = c.max_jaw_opening_mm / 1000.
                if self.width_estimate is not None:
                    self.cap = min(self.cap, max(.042, self.width_estimate + .024))
                r.jaw.release_width = min(r.release_width, max(r.jaw.width[0] + .008, self.cap - .004))
                active = self._evidence(hw, action, now, enabled)
                done = self._dispatch(hw, q, image, action, depth, enabled, active)
                self._record(frame, action, result.valid, enabled)
                if done:
                    if req.post_action != "hold":
                        self._transfer(req.post_action)
                    return self.outcome("lifted_and_held")
            self.cancel.wait(max(0., tick + r.dt - time.monotonic()))

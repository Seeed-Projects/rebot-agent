"""CalibrationService: automated multi-angle stable arm data capture, mono/stereo/hand-eye
calibration orchestration, verification, persistence, and WorldState synchronization.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rebot_agent.calibration.camera import StereoCameraManager, list_usb_video_devices
from rebot_agent.calibration.models import (
    CalibrationBundle,
    CalibrationCaptureRequest,
    CalibrationSession,
    CalibrationVerificationReport,
    CameraStreamConfig,
    CapturedSampleRecord,
    HandEyeCalibrationResult,
    HandEyeMode,
    MonoIntrinsicsResult,
    StereoCalibrationResult,
)
from rebot_agent.calibration.solvers import (
    detect_chessboard_subpix,
    solve_hand_eye_calibration,
    solve_monocular_intrinsics,
    solve_stereo_calibration,
    verify_calibration_bundle,
)
from rebot_agent.calibration.storage import CalibrationStorage
from rebot_agent.core.config import AppConfig
from rebot_agent.core.event_bus import EventBus
from rebot_agent.hardware.base import MotionCommand, MotionCommandType, RobotAdapter
from rebot_agent.safety.states import SafetyState
from rebot_agent.safety.supervisor import SafetySupervisor
from rebot_agent.world.models import Pose3D
from rebot_agent.world.state_store import WorldStateStore

logger = logging.getLogger("rebot_agent.calibration.service")


def generate_multi_angle_poses(
    config: AppConfig,
    *,
    num_samples: int,
    hand_eye_mode: HandEyeMode,
) -> list[Pose3D]:
    """Generate `num_samples` safe, diverse 6-DOF arm poses inside workspace bounds.

    Deliberately spans X/Y/Z translations and non-parallel Roll/Pitch/Yaw orientations so
    monocular focal length, stereo baseline, and AX=XB hand-eye calibration are well-conditioned
    while keeping the chessboard visible in both stereo cameras.
    """
    bounds = config.workspace.safe_workspace_bounds
    keep_outs = config.workspace.keep_out_zones
    poses: list[Pose3D] = []

    golden_angle = 2.399963229728653  # ~137.5 deg for uniform multi-angle distribution
    n = max(4, num_samples)

    for idx in range(n):
        frac = (idx + 0.5) / n
        angle = idx * golden_angle

        if hand_eye_mode == HandEyeMode.EYE_IN_HAND:
            # Hover above desk board center (0.33, 0.0, 0.02) at safe heights with inward multi-axis tilts
            radius = 0.015 + 0.055 * math.sqrt(frac)
            x = 0.28 + radius * math.cos(angle)
            y = 0.01 + radius * math.sin(angle)
            z = 0.39 + 0.10 * ((idx % 4) / 3.0)  # 0.39m ~ 0.49m height variation
            # Point optical axis slightly inward toward board center while spanning 3D rotation axes
            pitch = 0.14 * math.cos(angle) + 0.05 * math.sin(idx * 1.1)
            roll = -0.14 * math.sin(angle) + 0.05 * math.cos(idx * 0.9)
            yaw = 0.28 * math.sin(idx * 0.75)
        else:
            # Eye-to-hand: hold board under overhead camera at varied heights & multi-axis tilts
            radius = 0.015 + 0.055 * math.sqrt(frac)
            x = 0.33 + radius * math.cos(angle)
            y = radius * math.sin(angle)
            z = 0.10 + 0.11 * ((idx % 4) / 3.0)  # 0.10m ~ 0.21m
            roll = 0.22 * math.sin(angle) + 0.06 * math.cos(idx * 1.3)
            pitch = 0.20 * math.cos(angle) - 0.05 * math.sin(idx * 0.8)
            yaw = 0.32 * math.cos(idx * 0.7)

        # Clamp strictly into safe desktop workspace bounds (and away from monitor keep-out x >= 0.52)
        x = max(bounds.x_min + 0.04, min(min(bounds.x_max - 0.06, 0.48), x))
        y = max(bounds.y_min + 0.08, min(bounds.y_max - 0.08, y))
        z = max(bounds.z_min + 0.06, min(bounds.z_max - 0.05, z))

        # Verify against keep-out zones; nudge safely inward if needed
        for kz in keep_outs:
            if kz.contains(x, y, z):
                x = min(x, kz.x_min - 0.03) if x > 0.35 else max(x, kz.x_max + 0.03)

        poses.append(
            Pose3D(
                x=round(x, 4),
                y=round(y, 4),
                z=round(z, 4),
                roll=round(roll, 4),
                pitch=round(pitch, 4),
                yaw=round(yaw, 4),
                frame_id=config.workspace.frame_id,
                unit="m",
                source="calibration_planner",
            )
        )
    return poses


class CalibrationService:
    """High-level coordinator for camera streaming, automated arm capture, solving, and activation."""

    def __init__(
        self,
        config: AppConfig,
        robot: RobotAdapter,
        world: WorldStateStore,
        safety: SafetySupervisor,
        event_bus: EventBus,
        *,
        root_dir: Path | None = None,
    ) -> None:
        self._config = config
        self._robot = robot
        self._world = world
        self._safety = safety
        self._event_bus = event_bus
        self._root_dir = root_dir or Path.cwd()

        data_dir = Path(config.system.data_dir)
        if not data_dir.is_absolute():
            data_dir = self._root_dir / data_dir
        self._storage = CalibrationStorage(data_dir / "calibrations")
        self._camera = StereoCameraManager(robot, CameraStreamConfig())

        self._lock = threading.RLock()
        self._active_bundle: CalibrationBundle | None = None
        self._current_session: CalibrationSession | None = None
        self._capture_task: asyncio.Task[CalibrationSession] | None = None
        self._capture_cancel_event = threading.Event()

    @property
    def camera(self) -> StereoCameraManager:
        return self._camera

    @property
    def storage(self) -> CalibrationStorage:
        return self._storage

    # --- Lifecycle & Persistence Sync ---

    def load_persisted_calibration(self) -> CalibrationBundle | None:
        """Restore persisted calibration bundle on startup and sync to WorldStateStore."""
        bundle = self._storage.load_active_bundle()
        with self._lock:
            self._active_bundle = bundle
        if bundle is not None and bundle.is_calibrated:
            self._apply_bundle_to_world(bundle)
            logger.info(
                "Loaded persisted active calibration '%s' (mode=%s, verified=%s)",
                bundle.calibration_version,
                bundle.hand_eye_mode.value,
                bundle.verification.passed if bundle.verification else False,
            )
        return bundle

    def _apply_bundle_to_world(self, bundle: CalibrationBundle) -> None:
        trans = [0.0, 0.0, 0.0]
        rpy = [0.0, 0.0, 0.0]
        # Only Eye-to-Hand directly defines static camera->base extrinsics;
        # Eye-in-Hand defines ee->camera (dynamic T_base_cam(t) = T_base_ee(t) @ T_ee_cam).
        if bundle.hand_eye is not None and bundle.hand_eye.mode == HandEyeMode.EYE_TO_HAND:
            trans = list(bundle.hand_eye.translation_m)
            rpy = list(bundle.hand_eye.rotation_rpy_rad)
        self._world.set_calibration(
            version=bundle.calibration_version,
            valid=bundle.is_calibrated,
            translation_m=trans,
            rotation_rpy_rad=rpy,
        )
        self._config.calibration.camera_to_base_version = bundle.calibration_version
        self._config.calibration.translation_m = trans
        self._config.calibration.rotation_rpy_rad = rpy
        self._config.calibration.valid = bundle.is_calibrated

    def close(self) -> None:
        self._capture_cancel_event.set()
        self._camera.close()

    # --- Status & Inspection ---

    def status_summary(self) -> dict[str, Any]:
        with self._lock:
            active = self._active_bundle
            cur_sess = self._current_session
            capturing = self._capture_task is not None and not self._capture_task.done()

        return {
            "is_calibrated": bool(active and active.is_calibrated),
            "active_bundle": active.model_dump() if active else None,
            "stages": {
                "has_samples": bool(cur_sess and len(cur_sess.samples) >= 4),
                "mono_left_done": bool(
                    (cur_sess and cur_sess.bundle and cur_sess.bundle.mono_left and cur_sess.bundle.mono_left.passed)
                    or (active and active.mono_left and active.mono_left.passed)
                ),
                "mono_right_done": bool(
                    (cur_sess and cur_sess.bundle and cur_sess.bundle.mono_right and cur_sess.bundle.mono_right.passed)
                    or (active and active.mono_right and active.mono_right.passed)
                ),
                "stereo_done": bool(
                    (cur_sess and cur_sess.bundle and cur_sess.bundle.stereo and cur_sess.bundle.stereo.passed)
                    or (active and active.stereo and active.stereo.passed)
                ),
                "hand_eye_done": bool(
                    (cur_sess and cur_sess.bundle and cur_sess.bundle.hand_eye and cur_sess.bundle.hand_eye.passed)
                    or (active and active.hand_eye and active.hand_eye.passed)
                ),
                "verified": bool(
                    (cur_sess and cur_sess.bundle and cur_sess.bundle.verification and cur_sess.bundle.verification.passed)
                    or (active and active.verification and active.verification.passed)
                ),
            },
            "capturing": capturing,
            "current_session": cur_sess.model_dump() if cur_sess else None,
            "camera_config": self._camera.config.model_dump(),
            "usb_devices": list_usb_video_devices(),
            "history": self._storage.list_history(limit=20),
            "sessions": [
                {
                    "session_id": s.session_id,
                    "name": s.name,
                    "created_at": s.created_at,
                    "samples_count": len(s.samples),
                    "hand_eye_mode": s.hand_eye_mode.value,
                    "status": s.status,
                }
                for s in self._storage.list_sessions(limit=15)
            ],
        }

    def get_session(self, session_id: str | None = None) -> CalibrationSession:
        with self._lock:
            if session_id is None and self._current_session is not None:
                return self._current_session
            if session_id and self._current_session and self._current_session.session_id == session_id:
                return self._current_session
        if session_id:
            loaded = self._storage.load_session(session_id)
            if loaded is not None:
                with self._lock:
                    self._current_session = loaded
                return loaded
        raise KeyError(f"Calibration session '{session_id or 'current'}' not found.")

    def _ensure_session_bundle(self, session: CalibrationSession) -> CalibrationBundle:
        if session.bundle is None:
            ver = f"calib-{time.strftime('%Y%m%d-%H%M%S')}-{session.session_id[-4:]}"
            session.bundle = CalibrationBundle(
                calibration_version=ver,
                session_id=session.session_id,
                source_type=session.source_type,
                is_simulation=self._robot.is_simulation or session.source_type.value == "mock_stereo",
                board_cols=session.board_cols,
                board_rows=session.board_rows,
                square_size_m=session.square_size_m,
                hand_eye_mode=session.hand_eye_mode,
            )
        return session.bundle

    # --- Stage 1: Automated Multi-Angle & Manual Capture ---

    async def start_auto_capture(self, req: CalibrationCaptureRequest) -> CalibrationSession:
        """Start automated multi-angle arm capture task with stability/settling wait at each pose."""
        with self._lock:
            if self._capture_task is not None and not self._capture_task.done():
                raise RuntimeError("已有自动采集任务正在运行，请先等待完成或取消。")

        if self._safety.state not in (SafetyState.SAFE_IDLE, SafetyState.SAFE_ACTIVE, SafetyState.WARNING):
            raise RuntimeError(f"当前安全状态为 {self._safety.state.value}，无法启动机械臂自动采集。")
        if self._safety.is_motion_blocked:
            raise RuntimeError("当前运动资源被安全封锁，请先完成安全复位。")

        # Sync board & mode settings onto camera manager
        self._camera.update_config(
            {
                "board_cols": req.board_cols,
                "board_rows": req.board_rows,
                "square_size_m": req.square_size_m,
            }
        )
        self._camera.set_hand_eye_mode(req.hand_eye_mode)

        session = CalibrationSession(
            name=req.session_name or f"自动采集 ({req.num_samples}张 · {req.hand_eye_mode.value})",
            board_cols=req.board_cols,
            board_rows=req.board_rows,
            square_size_m=req.square_size_m,
            hand_eye_mode=req.hand_eye_mode,
            source_type=self._camera.config.source_type,
            target_samples=req.num_samples,
            status="capturing",
            progress=0.0,
            message=f"正在准备 {req.num_samples} 个多角度采样位姿...",
        )
        self._storage.save_session(session)

        with self._lock:
            self._current_session = session
            self._capture_cancel_event.clear()
            self._capture_task = asyncio.create_task(self._run_auto_capture(session, req))

        await self._event_bus.publish(
            "calibration.capture_started",
            {"session_id": session.session_id, "target_samples": req.num_samples},
            source="calibration_service",
        )
        return session.model_copy(deep=True)

    async def wait_for_capture(self, timeout: float | None = None) -> CalibrationSession:
        with self._lock:
            task = self._capture_task
            sess = self._current_session
        if task is not None:
            if timeout is not None:
                return await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
            return await asyncio.shield(task)
        if sess is None:
            raise RuntimeError("No calibration capture session active.")
        return sess

    async def cancel_capture(self) -> CalibrationSession | None:
        self._capture_cancel_event.set()
        with self._lock:
            task = self._capture_task
        if task is not None and not task.done():
            self._robot.soft_stop()
            await asyncio.shield(task)
        with self._lock:
            return self._current_session.model_copy(deep=True) if self._current_session else None

    async def _run_auto_capture(
        self, session: CalibrationSession, req: CalibrationCaptureRequest
    ) -> CalibrationSession:
        poses = generate_multi_angle_poses(
            self._config, num_samples=req.num_samples, hand_eye_mode=req.hand_eye_mode
        )
        sdir = self._storage.session_dir(session.session_id)

        try:
            for idx, pose in enumerate(poses):
                if self._capture_cancel_event.is_set():
                    session.status = "cancelled"
                    session.message = f"用户已取消采集（已采集 {len(session.samples)}/{len(poses)} 张）。"
                    self._storage.save_session(session)
                    return session

                if self._safety.state not in (SafetyState.SAFE_IDLE, SafetyState.SAFE_ACTIVE, SafetyState.WARNING):
                    session.status = "failed"
                    session.message = f"安全状态变为 {self._safety.state.value}，自动采集中止。"
                    self._storage.save_session(session)
                    return session

                session.message = f"移动至第 {idx + 1}/{len(poses)} 个采样角度..."
                cmd = MotionCommand(
                    command_type=MotionCommandType.MOVE_POSE,
                    target_pose=pose,
                    speed_scale=req.speed_scale,
                )
                verdict, motion_res = await asyncio.to_thread(
                    self._safety.execute_guarded_motion,
                    cmd,
                    lambda spd, p=pose: self._robot.move_pose(
                        p, speed_scale=spd, cancel_event=self._capture_cancel_event
                    ),
                )
                if not verdict.allowed or motion_res is None or not motion_res.ok:
                    session.status = "failed" if not self._capture_cancel_event.is_set() else "cancelled"
                    session.message = (
                        f"第 {idx + 1} 姿态移动失败: "
                        f"{verdict.reason if not verdict.allowed else (motion_res.message if motion_res else 'unknown')}"
                    )
                    self._storage.save_session(session)
                    return session

                # Confirm arm is completely settled + wait vibration damping window before snapping photo!
                session.message = f"第 {idx + 1}/{len(poses)} 姿态到位，等待机械臂稳定..."
                settle_start = time.monotonic()
                settling = await asyncio.to_thread(self._safety.wait_until_settled, settle_start)
                if not settling.settled:
                    session.status = "failed"
                    session.message = f"第 {idx + 1} 姿态停稳确认失败: {settling.reason}"
                    self._storage.save_session(session)
                    return session

                if req.settle_wait_sec > 0:
                    elapsed_wait = 0.0
                    while elapsed_wait < req.settle_wait_sec:
                        if self._capture_cancel_event.is_set():
                            break
                        step_s = min(0.05, req.settle_wait_sec - elapsed_wait)
                        await asyncio.sleep(step_s)
                        elapsed_wait += step_s

                if self._capture_cancel_event.is_set():
                    session.status = "cancelled"
                    session.message = f"用户已取消采集（已采集 {len(session.samples)}/{len(poses)} 张）。"
                    self._storage.save_session(session)
                    return session

                sample = await asyncio.to_thread(
                    self._snap_and_save_sample,
                    session,
                    sdir,
                    len(session.samples) + 1,
                    settling.elapsed_ms + req.settle_wait_sec * 1000.0,
                )
                if req.require_both_corners and not (sample.left_corners_found and sample.right_corners_found):
                    sample.notes = "未同时检出左右棋盘格角点（已保留记录供检查）"
                session.samples.append(sample)
                session.progress = round((idx + 1) / len(poses), 3)
                session.message = (
                    f"已稳定采集 {idx + 1}/{len(poses)} 张 "
                    f"(左:{'OK' if sample.left_corners_found else 'MISS'} / "
                    f"右:{'OK' if sample.right_corners_found else 'MISS'})"
                )
                self._storage.save_session(session)
                await self._event_bus.publish(
                    "calibration.capture_progress",
                    {
                        "session_id": session.session_id,
                        "index": idx + 1,
                        "total": len(poses),
                        "progress": session.progress,
                        "left_ok": sample.left_corners_found,
                        "right_ok": sample.right_corners_found,
                    },
                    source="calibration_service",
                )

            # Return arm smoothly to home pose after capture finishes
            home_cmd = MotionCommand(command_type=MotionCommandType.HOME, speed_scale=req.speed_scale)
            await asyncio.to_thread(
                self._safety.execute_guarded_motion,
                home_cmd,
                lambda spd: self._robot.home(speed_scale=spd, cancel_event=self._capture_cancel_event),
            )

            valid_pairs = sum(1 for s in session.samples if s.left_corners_found and s.right_corners_found)
            session.status = "ready"
            session.progress = 1.0
            session.message = f"自动采集完成：共 {len(session.samples)} 组，其中双目角点有效 {valid_pairs} 组。"
            self._storage.save_session(session)
            await self._event_bus.publish(
                "calibration.capture_completed",
                {"session_id": session.session_id, "valid_pairs": valid_pairs, "total": len(session.samples)},
                source="calibration_service",
            )
            return session
        except Exception as exc:
            logger.exception("Auto calibration capture failed: %s", exc)
            session.status = "failed"
            session.message = f"采集异常: {exc}"
            self._storage.save_session(session)
            return session

    async def capture_single_sample(
        self,
        *,
        session_id: str | None = None,
        board_cols: int = 9,
        board_rows: int = 6,
        square_size_m: float = 0.025,
        hand_eye_mode: HandEyeMode = HandEyeMode.EYE_IN_HAND,
    ) -> tuple[CalibrationSession, CapturedSampleRecord]:
        """Capture one manual stereo sample + current stationary arm 6-DOF pose."""
        session: CalibrationSession | None = None
        if session_id:
            session = self.get_session(session_id)
        else:
            with self._lock:
                session = self._current_session

        if session is None:
            self._camera.update_config(
                {"board_cols": board_cols, "board_rows": board_rows, "square_size_m": square_size_m}
            )
            self._camera.set_hand_eye_mode(hand_eye_mode)
            session = CalibrationSession(
                name=f"手动采集 ({hand_eye_mode.value})",
                board_cols=board_cols,
                board_rows=board_rows,
                square_size_m=square_size_m,
                hand_eye_mode=hand_eye_mode,
                source_type=self._camera.config.source_type,
                target_samples=12,
                status="ready",
            )
            with self._lock:
                self._current_session = session

        sdir = self._storage.session_dir(session.session_id)
        sample = await asyncio.to_thread(
            self._snap_and_save_sample, session, sdir, len(session.samples) + 1, 0.0
        )
        session.samples.append(sample)
        session.status = "ready"
        session.message = f"已手动采集第 {len(session.samples)} 组图像。"
        self._storage.save_session(session)
        return session.model_copy(deep=True), sample

    def delete_sample(self, session_id: str, sample_id: str) -> CalibrationSession:
        session = self.get_session(session_id)
        sdir = self._storage.session_dir(session.session_id)
        kept = []
        for s in session.samples:
            if s.sample_id == sample_id:
                for fname in (s.left_image_file, s.right_image_file, f"{s.sample_id}_preview.jpg"):
                    p = sdir / fname
                    if p.exists():
                        p.unlink()
            else:
                kept.append(s)
        session.samples = kept
        self._storage.save_session(session)
        return session.model_copy(deep=True)

    def _snap_and_save_sample(
        self,
        session: CalibrationSession,
        sdir: Path,
        index: int,
        settled_ms: float,
    ) -> CapturedSampleRecord:
        arm = self._robot.read_arm_state()
        left, right, _ = self._camera.capture_stereo_frames()

        ok_l, c_l = detect_chessboard_subpix(left, session.board_cols, session.board_rows)
        ok_r, c_r = detect_chessboard_subpix(right, session.board_cols, session.board_rows)

        sample = CapturedSampleRecord(
            index=index,
            left_image_file=f"sample_{index:03d}_left.jpg",
            right_image_file=f"sample_{index:03d}_right.jpg",
            left_corners_found=ok_l,
            right_corners_found=ok_r,
            left_corners_count=len(c_l) if c_l is not None else 0,
            right_corners_count=len(c_r) if c_r is not None else 0,
            arm_ee_pose={
                "x": arm.ee_pose.x,
                "y": arm.ee_pose.y,
                "z": arm.ee_pose.z,
                "roll": arm.ee_pose.roll,
                "pitch": arm.ee_pose.pitch,
                "yaw": arm.ee_pose.yaw,
            },
            arm_joints_rad=list(arm.joint_positions_rad),
            settled_elapsed_ms=round(settled_ms, 2),
        )

        cv2.imwrite(str(sdir / sample.left_image_file), left)
        cv2.imwrite(str(sdir / sample.right_image_file), right)

        # Render small side-by-side thumbnail with corners for Web UI sample gallery
        prev_l = left.copy()
        prev_r = right.copy()
        if ok_l and c_l is not None:
            cv2.drawChessboardCorners(prev_l, (session.board_cols, session.board_rows), c_l, True)
        if ok_r and c_r is not None:
            cv2.drawChessboardCorners(prev_r, (session.board_cols, session.board_rows), c_r, True)
        if prev_l.shape != prev_r.shape:
            prev_r = cv2.resize(prev_r, (prev_l.shape[1], prev_l.shape[0]))
        thumb = cv2.resize(np.hstack([prev_l, prev_r]), (360, 135))
        cv2.imwrite(str(sdir / f"{sample.sample_id}_preview.jpg"), thumb)
        return sample

    def get_sample_preview_jpeg(self, session_id: str, sample_id: str) -> bytes:
        sdir = self._storage.session_dir(session_id)
        p = sdir / f"{sample_id}_preview.jpg"
        if not p.exists():
            raise FileNotFoundError(f"Preview for sample '{sample_id}' not found.")
        return p.read_bytes()

    # --- Stage 2a: Monocular Intrinsics Calibration ---

    async def run_monocular_calibration(
        self, session_id: str | None = None, *, eye: str = "both"
    ) -> dict[str, Any]:
        session = self.get_session(session_id)
        sdir = self._storage.session_dir(session.session_id)
        bundle = self._ensure_session_bundle(session)

        res: dict[str, Any] = {}
        if eye in ("left", "both"):
            ml: MonoIntrinsicsResult = await asyncio.to_thread(
                solve_monocular_intrinsics, session, sdir, camera_role="left"
            )
            bundle.mono_left = ml
            res["mono_left"] = ml.model_dump()
        if eye in ("right", "both"):
            mr: MonoIntrinsicsResult = await asyncio.to_thread(
                solve_monocular_intrinsics, session, sdir, camera_role="right"
            )
            bundle.mono_right = mr
            res["mono_right"] = mr.model_dump()

        bundle.updated_at = time.time()
        self._storage.save_session(session)
        return {"ok": True, "session_id": session.session_id, **res}

    # --- Stage 2b: Stereo Calibration ---

    async def run_stereo_calibration(self, session_id: str | None = None) -> dict[str, Any]:
        session = self.get_session(session_id)
        sdir = self._storage.session_dir(session.session_id)
        bundle = self._ensure_session_bundle(session)

        if bundle.mono_left is None or bundle.mono_right is None:
            await self.run_monocular_calibration(session.session_id, eye="both")
        assert bundle.mono_left is not None and bundle.mono_right is not None

        stereo: StereoCalibrationResult = await asyncio.to_thread(
            solve_stereo_calibration, session, sdir, bundle.mono_left, bundle.mono_right
        )
        bundle.stereo = stereo
        bundle.updated_at = time.time()
        self._storage.save_session(session)
        return {"ok": True, "session_id": session.session_id, "stereo": stereo.model_dump()}

    # --- Stage 2c: Hand-Eye Calibration ---

    async def run_hand_eye_calibration(
        self, session_id: str | None = None, *, method: str = "PARK"
    ) -> dict[str, Any]:
        session = self.get_session(session_id)
        sdir = self._storage.session_dir(session.session_id)
        bundle = self._ensure_session_bundle(session)

        if bundle.mono_left is None:
            await self.run_monocular_calibration(session.session_id, eye="left")
        assert bundle.mono_left is not None

        he: HandEyeCalibrationResult = await asyncio.to_thread(
            solve_hand_eye_calibration, session, sdir, bundle.mono_left, method=method
        )
        bundle.hand_eye = he
        bundle.updated_at = time.time()
        self._storage.save_session(session)
        return {"ok": True, "session_id": session.session_id, "hand_eye": he.model_dump()}

    # --- Stage 3: Test Verification & Save/Activate ---

    async def run_verification(self, session_id: str | None = None) -> dict[str, Any]:
        session = self.get_session(session_id)
        sdir = self._storage.session_dir(session.session_id)
        bundle = self._ensure_session_bundle(session)

        # Capture a fresh live frame for optional live 3D projection check
        left_live, _, meta = await asyncio.to_thread(self._camera.capture_stereo_frames)
        arm = self._robot.read_arm_state()
        live_ee = {
            "x": arm.ee_pose.x,
            "y": arm.ee_pose.y,
            "z": arm.ee_pose.z,
            "roll": arm.ee_pose.roll,
            "pitch": arm.ee_pose.pitch,
            "yaw": arm.ee_pose.yaw,
        }
        report: CalibrationVerificationReport = await asyncio.to_thread(
            verify_calibration_bundle,
            bundle,
            session=session,
            session_dir=sdir,
            live_left_bgr=left_live if meta.get("live") else None,
            live_arm_ee_pose=live_ee,
        )
        bundle.verification = report
        bundle.updated_at = time.time()
        self._storage.save_session(session)
        return {"ok": True, "session_id": session.session_id, "verification": report.model_dump()}

    async def activate_calibration(
        self,
        session_id: str | None = None,
        *,
        version_override: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Persist calibrated data to disk and activate it in WorldStateStore immediately."""
        session = self.get_session(session_id)
        bundle = self._ensure_session_bundle(session)
        if bundle.mono_left is None or bundle.mono_right is None or bundle.stereo is None or bundle.hand_eye is None:
            raise ValueError("请先完成单目内参、双目标定与手眼标定后再保存激活。")

        if bundle.verification is None:
            await self.run_verification(session.session_id)

        if version_override and version_override.strip():
            bundle.calibration_version = version_override.strip()
        bundle.notes = notes
        bundle.is_calibrated = True
        bundle.updated_at = time.time()
        session.status = "calibrated"
        self._storage.save_session(session)
        saved_path = self._storage.save_active_bundle(bundle)

        with self._lock:
            self._active_bundle = bundle
        self._apply_bundle_to_world(bundle)

        await self._event_bus.publish(
            "calibration.activated",
            {
                "calibration_version": bundle.calibration_version,
                "hand_eye_mode": bundle.hand_eye_mode.value,
                "verified": bundle.verification.passed if bundle.verification else False,
            },
            source="calibration_service",
            priority=80,
        )
        return {
            "ok": True,
            "saved_path": str(saved_path),
            "bundle": bundle.model_dump(),
        }

    async def activate_history_version(self, version: str) -> dict[str, Any]:
        bundle = self._storage.load_history_bundle(version)
        if bundle is None:
            raise KeyError(f"Calibration version '{version}' not found in history.")
        bundle.is_calibrated = True
        bundle.updated_at = time.time()
        self._storage.save_active_bundle(bundle)
        with self._lock:
            self._active_bundle = bundle
        self._apply_bundle_to_world(bundle)
        await self._event_bus.publish(
            "calibration.activated",
            {"calibration_version": bundle.calibration_version, "from_history": True},
            source="calibration_service",
            priority=80,
        )
        return {"ok": True, "bundle": bundle.model_dump()}

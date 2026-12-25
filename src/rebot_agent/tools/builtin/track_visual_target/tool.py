"""Headless real-time visual tracking skill (`tracking.nanotrack` -> MCP `track_visual_target`).

Decoupled multi-threaded visual servoing runtime (aligned with `camera_holder` / `rebot_trackcam`):
- Background USB camera grabber (`StereoCameraManager.wait_latest_frame`) keeps V4L2 frames fresh
  with zero contention against Web MJPEG previews
- Dedicated Vision thread runs NanoTrack Siamese SOT (RKNN NPU / ONNX CPU / OpenCV DNN) with
  core-region HSV anti-drift, Global Re-ID, and non-blocking detector-assisted re-acquisition
- Dedicated 100 Hz IBVS Servo loop runs 3-channel URDF DLS control (5-axis J1..J5 on B601-DM,
  4-axis J1..J4 on B601-RS) with frame-aligned alpha-beta filtering, speed-scheduled gains/feedforward,
  J1-free nullspace wrist unwinding, tiered anti-lunge gate, smooth LOST/PAUSED braking, and
  per-joint velocity streaming through `SafetySupervisor.execute_guarded_motion()`
- Lock-free live voice adjustment channel (`TrackingSessionController`) for framing `(u_ref, v_ref)`,
  apparent size (`h_ref`), exact optical-axis forward/backward jog (`forward_m`) with automatic scale
  re-anchoring, hot target retargeting, and pause/resume.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, model_validator

from rebot_agent.calibration.service import CalibrationService
from rebot_agent.hardware.base import MotionCommand, MotionCommandType
from rebot_agent.skills.sdk import (
    BaseSkill,
    HardwareResource,
    SafetyLevel,
    SideEffectLevel,
    SkillContext,
    SkillErrorCode,
    SkillManifest,
    SkillResult,
)
from rebot_agent.vision.detectors import UnifiedObjectDetector
from rebot_agent.vision.ibvs import IBVSParams, IBVSServoController, TrackingSafetyFilter
from rebot_agent.vision.kinematics import (
    effective_joint_limits_from_config,
    resolve_camera_geometry,
)
from rebot_agent.vision.models import BUNDLED_TRACKING_ASSETS_DIR
from rebot_agent.vision.nanotrack import NanoTrackEngine
from rebot_agent.vision.tracking_session import TrackingCommand, TrackingSessionController

logger = logging.getLogger("rebot_agent.skills.tracking")

ASSETS = BUNDLED_TRACKING_ASSETS_DIR
_DEFAULT_CENTER_BBOX: tuple[float, float, float, float] = (0.375, 0.375, 0.625, 0.625)
_SERVO_RATE_HZ: float = 100.0
_STALE_BBOX_REFRESH_SEC: float = 0.35


@dataclass
class _VisionSnapshot:
    """Latest tracker output published atomically from the Vision thread to the 100 Hz Servo loop."""

    seq: int = 0
    ok: bool = False
    bbox_norm: tuple[float, float, float, float] | None = None
    rect_px: tuple[int, int, int, int] = (0, 0, 0, 0)
    confidence: float = 0.0
    timestamp_monotonic: float = 0.0
    retarget_seq: int = 0
    retarget_bbox_norm: tuple[float, float, float, float] | None = None
    label: str = ""
    query: str | None = None
    warning: str | None = None
    fatal_error: tuple[SkillErrorCode, str] | None = None


def _pick_closest_bbox(
    candidates: list[Any],
    ref_bbox: tuple[float, float, float, float],
) -> Any | None:
    if not candidates:
        return None
    rcx = 0.5 * (ref_bbox[0] + ref_bbox[2])
    rcy = 0.5 * (ref_bbox[1] + ref_bbox[3])

    def _dist(item: Any) -> float:
        bx1, by1, bx2, by2 = item.bbox_norm
        return math.hypot(0.5 * (bx1 + bx2) - rcx, 0.5 * (by1 + by2) - rcy)

    return min(candidates, key=_dist)


class TrackInput(BaseModel):
    bbox: tuple[float, float, float, float] | None = Field(
        default=None,
        description=(
            "首帧归一化目标框 [x1, y1, x2, y2] ∈ [0,1]。"
            "传入时优先使用该框；省略但提供 target_query 时自动检测目标；两者均省略时默认取画面中央区域。"
        ),
    )
    target_query: str | None = Field(
        default=None,
        description="可选追踪目标语义（如 'face' / '人脸' / '水杯' / 'cup' / '红色魔方'），用于自动取框与丢失辅助重检。",
    )
    detector: Literal["auto", "face", "yolo", "vlm"] = Field(
        default="auto",
        description="自动取框使用的检测后端：auto | face | yolo | vlm。",
    )
    duration_sec: float = Field(
        default=120.0,
        gt=0,
        le=600.0,
        allow_inf_nan=False,
        description="持续跟拍最长时间（秒，默认 120s，可随时通过 tracking_control(stop) 或 task_control(cancel) 停止）。",
    )
    keep_scale: bool = Field(
        default=True,
        description="是否开启沿光轴距离保持（保持目标在画面中的相对大小）。",
    )
    anchor_uv: tuple[float, float] = Field(
        default=(0.5, 0.5),
        description="目标在画面中的期望构图位置 [u, v] ∈ [0.15, 0.85]（默认居中 [0.5, 0.5]）。",
    )
    target_height_ratio: float | None = Field(
        default=None,
        ge=0.08,
        le=0.80,
        description="可选期望目标框高度占比（0.08~0.80）；留空则锚定首帧检测框高度。",
    )
    speed_scale: float = Field(
        default=0.30,
        ge=0.05,
        le=1.0,
        description="伺服速度安全倍率（0.05~1.0，真机安全起步默认 0.30）。",
    )
    lost_timeout_sec: float = Field(
        default=8.0,
        ge=0.5,
        le=60.0,
        description="目标遮挡/丢失后的等待重捕获超时时间（秒，期间平滑刹停并运行全局 Re-ID）。",
    )
    score_thresh: float = Field(default=0.60, ge=0.10, le=0.95, description="NanoTrack 得分门限。")
    appearance_thresh: float = Field(
        default=0.55,
        ge=0.0,
        le=0.90,
        description="核心区 HSV 外观防漂移阈值（0.0 关闭，推荐 0.55）。",
    )
    auto_redetect: bool = Field(
        default=True,
        description="当目标长时间丢失且提供了 target_query 时，是否周期性调用本地检测器辅助重捕。",
    )

    @model_validator(mode="after")
    def validate_geometry(self) -> TrackInput:
        if self.bbox is not None:
            left, top, right, bottom = self.bbox
            if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
                raise ValueError("bbox must be an ordered normalized xyxy rectangle")
        u, v = self.anchor_uv
        if not (0.15 <= u <= 0.85 and 0.15 <= v <= 0.85):
            raise ValueError("anchor_uv must be within [0.15, 0.85]")
        return self


class TrackOutput(BaseModel):
    frames: int
    bbox_px: tuple[int, int, int, int] = Field(description="Last observed pixel rectangle (x,y,w,h)")
    bbox_norm: tuple[float, float, float, float] | None = None
    confidence: float
    target_label: str = ""
    tracker_backend: str = ""
    geometry_source: str = ""
    final_framing: dict[str, float] = Field(default_factory=dict)


class _WristCameraAdapter:
    """Thin adapter letting `NanoTrackSkill` consume a wrist `CameraSource` with the `StereoCameraManager` interface."""

    def __init__(self, source: Any) -> None:
        self._src = source

    def capture_frames(self) -> tuple[np.ndarray, None, dict[str, Any]]:
        pkt = self._src.read_rgb(timeout_s=0.35)
        if pkt is None or pkt.rgb_bgr is None or pkt.rgb_bgr.size == 0:
            h = self._src.read_sensor_health()
            return np.zeros((480, 640, 3), dtype=np.uint8), None, {
                "live": False,
                "source": self._src.driver_name,
                "camera_id": self._src.camera_id,
                "hand_eye_mode": self._src.mount_mode,
                "error": h.error_message or "腕部相机离线",
            }
        return pkt.rgb_bgr, None, {
            **pkt.meta,
            "live": True,
            "camera_id": self._src.camera_id,
            "hand_eye_mode": self._src.mount_mode,
            "seq": pkt.seq,
            "timestamp_monotonic": pkt.timestamp_monotonic,
        }

    def wait_latest_frame(
        self, *, last_seq: int = -1, timeout: float = 0.05
    ) -> tuple[np.ndarray, None, dict[str, Any]] | None:
        pkt = self._src.wait_latest_rgb(last_seq=last_seq, timeout_s=timeout)
        if pkt is None:
            return None
        return pkt.rgb_bgr, None, {
            **pkt.meta,
            "live": True,
            "camera_id": self._src.camera_id,
            "hand_eye_mode": self._src.mount_mode,
            "seq": pkt.seq,
            "timestamp_monotonic": pkt.timestamp_monotonic,
        }


class NanoTrackSkill(BaseSkill[TrackInput, TrackOutput]):
    input_model = TrackInput
    output_model = TrackOutput

    def __init__(
        self,
        calibration: CalibrationService,
        model_name: str,
        *,
        models_dir: Path | None = None,
        detector: UnifiedObjectDetector | None = None,
        session: TrackingSessionController | None = None,
        default_hfov_deg: float = 78.0,
        allow_nominal_urdf_fallback: bool = True,
        cameras: Any | None = None,
    ) -> None:
        super().__init__()
        self.calibration = calibration
        self.model_name = model_name.upper()
        self.models_dir = Path(models_dir) if models_dir is not None else ASSETS
        self.detector = detector
        self.session = session
        self.default_hfov_deg = float(default_hfov_deg)
        self.allow_nominal_urdf_fallback = bool(allow_nominal_urdf_fallback)
        self.cameras = cameras

    def _resolve_wrist_camera(self) -> Any:
        if not self.calibration.camera._capture_frames_is_overridden() and self.cameras is not None:
            src = self.cameras.resolve_camera("wrist", purpose="track")
            if src is not None and src.driver_name not in ("mock_rgb",):
                return _WristCameraAdapter(src)
        return self.calibration.camera

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            guidance='- `track_visual_target(bbox=..., target_query=..., anchor_uv=..., keep_scale=true, ...)`：NanoTrack（含 HSV 防漂移与全局 Re-ID）+ URDF 5 轴 IBVS 实时视觉跟拍（后台持久服务）',
            skill_id="tracking.nanotrack",
            tool_name="track_visual_target",
            name="通用目标视觉跟拍 (NanoTrack + IBVS)",
            description=(
                "使用 NanoTrack（含 HSV 防漂移与全局 Re-ID）与 URDF 光学逆运动学 IBVS 持续实时跟拍人脸或任意物体。"
                "可直接传入 vision_detect 返回的 bbox，或直接传 target_query 自动检测锁框；"
                "运行中随时支持通过 tracking_control 语音调节构图位置、远近（如前进 5cm）、换目标、暂停与停止。"
            ),
            version="2.0.0",
            category="tracking",
            implementation_mode="hybrid",
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            required_resources=[HardwareResource.ARM_MOTION, HardwareResource.RGBD_CAMERA],
            required_hardware=["arm", "camera", "wrist_rgb_camera"],
            timeout_sec=615.0,
        )

    async def execute(self, ctx: SkillContext, params: TrackInput) -> SkillResult:
        self._dispatch_count += 1
        self._last_status = "running"
        start = time.monotonic()

        # Optional async auto-detection & stale-bbox alignment:
        # 1. If bbox omitted with target_query -> detect on live frame (zero staleness).
        # 2. If bbox supplied after an earlier vision_detect (1-4s LLM latency):
        #    - For fast local queries (face / COCO YOLO) older than _STALE_BBOX_REFRESH_SEC,
        #      refresh bbox on the live frame so both template and starting pose are fresh;
        #    - Otherwise (e.g. VLM open-vocab grounding), initialize NanoTrack's exemplar &
        #      HSV signature on the EXACT cached detection frame to avoid background pollution.
        init_bbox: tuple[float, float, float, float] | None = params.bbox
        init_label = (params.target_query or "target").strip() or "target"
        init_frame: np.ndarray | None = None
        init_meta: dict[str, Any] | None = None
        template_frame: np.ndarray | None = None
        template_meta: dict[str, Any] | None = None

        wrist_cam = self._resolve_wrist_camera()
        if init_bbox is None and params.target_query:
            if self.detector is None:
                self._last_status = "error"
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.PRECONDITION_FAILED,
                    message="未初始化视觉检测器，请先调用 vision_detect 获取 bbox 后传入 track_visual_target。",
                    started_at=start,
                    finished_at=time.monotonic(),
                )
            frame, _, meta = await asyncio.to_thread(wrist_cam.capture_frames)
            source = str(meta.get("source", ""))
            if not meta.get("live") or (source.startswith("mock_") and not ctx.robot.is_simulation):
                self._last_status = "error"
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.HARDWARE_ERROR,
                    message="缺少可用的目标相机画面",
                    started_at=start,
                    finished_at=time.monotonic(),
                )
            det_res = await self.detector.detect_async(
                frame,
                query=params.target_query,
                detector=params.detector,
            )
            if det_res.best_match is None:
                self._last_status = "idle"
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.OBJECT_NOT_FOUND,
                    message=det_res.message or f"当前画面未检测到目标「{params.target_query}」。",
                    started_at=start,
                    finished_at=time.monotonic(),
                )
            init_bbox = det_res.best_match.bbox_norm
            init_label = det_res.best_match.label_zh or det_res.best_match.label
            init_frame = frame
            init_meta = meta
            template_frame = frame
            template_meta = meta
        elif init_bbox is not None and self.detector is not None:
            cached = self.detector.get_cached_detection_for_bbox(init_bbox, max_age_sec=10.0)
            if cached is not None and str((cached[1] or {}).get("mount_mode") or "eye_in_hand") == "eye_in_hand":
                template_frame, template_meta, cached_age = cached
            else:
                cached_age = 999.0

            if (
                params.target_query
                and cached_age > _STALE_BBOX_REFRESH_SEC
                and self.detector.supports_fast_local_query(params.target_query, params.detector)
            ):
                frame, _, meta = await asyncio.to_thread(wrist_cam.capture_frames)
                source = str(meta.get("source", ""))
                if meta.get("live") and not (source.startswith("mock_") and not ctx.robot.is_simulation):
                    init_frame = frame
                    init_meta = meta
                    det_res = await self.detector.detect_async(
                        frame,
                        query=params.target_query,
                        detector=params.detector,
                    )
                    matched = _pick_closest_bbox(det_res.detections, init_bbox) or det_res.best_match
                    if matched is not None:
                        init_bbox = matched.bbox_norm
                        init_label = matched.label_zh or matched.label or init_label
                        template_frame = frame
                        template_meta = meta
        elif init_bbox is None:
            init_bbox = _DEFAULT_CENTER_BBOX

        worker = asyncio.create_task(
            asyncio.to_thread(
                self._track,
                ctx,
                params,
                init_bbox,
                init_label,
                init_frame,
                init_meta,
                template_frame,
                template_meta,
            )
        )
        try:
            res = await asyncio.shield(worker)
            self._last_status = "idle" if res.ok else (
                "cancelled" if res.error_code == SkillErrorCode.CANCELLED else "error"
            )
            self._last_error = "" if res.ok else res.message
            return res
        except asyncio.CancelledError:
            ctx.cancel_event.set()
            await worker
            self._last_status = "cancelled"
            raise

    def _track(
        self,
        ctx: SkillContext,
        params: TrackInput,
        init_bbox: tuple[float, float, float, float],
        init_label: str,
        init_frame: np.ndarray | None,
        init_meta: dict[str, Any] | None,
        template_frame: np.ndarray | None = None,
        template_meta: dict[str, Any] | None = None,
    ) -> SkillResult:
        start = time.monotonic()
        session_token: str | None = None
        tracker: NanoTrackEngine | None = None
        vision_thread: threading.Thread | None = None
        stop_workers = threading.Event()
        vision_wakeup = threading.Event()
        dispatched_motion = False

        def fail(code: SkillErrorCode, message: str) -> SkillResult:
            return SkillResult(
                ok=False,
                error_code=code,
                message=message,
                started_at=start,
                finished_at=time.monotonic(),
            )

        try:
            if (
                not ctx.robot.is_simulation
                and not ctx.safety.status_snapshot()["layer1_safety_record"]["verified"]
            ):
                return fail(SkillErrorCode.SAFETY_BLOCKED, "实机 Layer-1 核验未完成")

            camera = self._resolve_wrist_camera()
            if init_frame is not None and init_meta is not None:
                frame, meta = init_frame, init_meta
            else:
                frame, _, meta = camera.capture_frames()
            source = str(meta.get("source", ""))
            if not meta.get("live") or (source.startswith("mock_") and not ctx.robot.is_simulation):
                return fail(SkillErrorCode.HARDWARE_ERROR, "缺少可用的目标相机画面")
            if meta.get("hand_eye_mode", "eye_in_hand") != "eye_in_hand":
                return fail(SkillErrorCode.CALIBRATION_INVALID, "跟拍需要腕部相机")

            height, width = frame.shape[:2]
            cfg_ref = getattr(ctx.world, "_config", None)
            hfov_deg = float(
                getattr(getattr(cfg_ref, "vision", None), "default_hfov_deg", self.default_hfov_deg)
            )
            allow_nom = bool(
                getattr(
                    getattr(cfg_ref, "vision", None),
                    "allow_nominal_urdf_fallback",
                    self.allow_nominal_urdf_fallback,
                )
            )
            try:
                chain, profile, intrinsics, geom_info = resolve_camera_geometry(
                    calibration=self.calibration,
                    robot=ctx.robot,
                    model_name=self.model_name,
                    width=width,
                    height=height,
                    source=source,
                    world_calibration_version=ctx.world.calibration.version,
                    default_hfov_deg=hfov_deg,
                    allow_nominal_urdf_fallback=allow_nom,
                )
            except (ValueError, FileNotFoundError) as exc:
                return fail(SkillErrorCode.CALIBRATION_INVALID, str(exc))

            px_x1, px_y1, px_x2, px_y2 = (
                init_bbox[0] * width,
                init_bbox[1] * height,
                init_bbox[2] * width,
                init_bbox[3] * height,
            )
            if min(px_x2 - px_x1, px_y2 - px_y1) < 8.0:
                return fail(SkillErrorCode.INVALID_PARAMS, "首帧目标框太小")

            # Use cached detection frame for template/HSV extraction when dimensions & source match
            # so 1-4s LLM latency never contaminates the initial target appearance signature.
            init_template_img = frame
            if (
                template_frame is not None
                and template_meta is not None
                and template_frame.shape[:2] == (height, width)
                and str(template_meta.get("source", source)) == source
            ):
                init_template_img = template_frame

            tracker = NanoTrackEngine(
                models_dir=self.models_dir,
                score_thresh=params.score_thresh,
                appearance_thresh=params.appearance_thresh,
            )
            tracker.init(init_template_img, (px_x1, px_y1, px_x2, px_y2))

            arm0 = ctx.observation.observe_arm()
            q0 = np.asarray(arm0.joint_positions_rad, dtype=np.float64)
            if q0.shape != (6,) or not np.isfinite(q0).all():
                return fail(SkillErrorCode.HARDWARE_ERROR, "无效的关节反馈")

            q_min, q_max = effective_joint_limits_from_config(
                chain, profile, cfg_ref, is_simulation=not ctx.robot.uses_realtime_dynamics
            )
            ibvs = IBVSServoController(
                chain,
                IBVSParams.for_speed_scale(params.speed_scale, distance_keeping=params.keep_scale),
                ready_pose=profile.ready_pose,
                servo_joint_indices=profile.servo_joint_indices,
            )
            ibvs.set_reference(
                init_bbox,
                anchor_uv=params.anchor_uv,
                target_height_ratio=params.target_height_ratio,
            )

            def _current_hw_base_vel() -> float | None:
                if not ctx.robot.uses_realtime_dynamics:
                    return None
                getter = getattr(ctx.robot, "get_motion_speed_config", None)
                if not callable(getter):
                    return None
                try:
                    scfg = getter()
                    val = float(scfg.get("default_joint_velocity_rad_s", 0.0))
                    return val if val > 0.0 else None
                except Exception:
                    return None

            init_hw_vel = _current_hw_base_vel()
            safety_filter = TrackingSafetyFilter(
                chain,
                profile,
                q_min=q_min,
                q_max=q_max,
                wrist_hold_pose=(float(q0[4]), float(q0[5])),
                speed_scale=params.speed_scale,
                hardware_velocity_cap_rad_s=(init_hw_vel * 0.90) if init_hw_vel is not None else None,
                enforce_workspace=ctx.robot.uses_realtime_dynamics,
            )

            init_rect_px: tuple[int, int, int, int] = (
                int(round(px_x1)),
                int(round(px_y1)),
                int(round(px_x2 - px_x1)),
                int(round(px_y2 - px_y1)),
            )

            if self.session is not None:
                session_token = self.session.register_active(
                    task_id=ctx.task_id,
                    target_query=params.target_query,
                    target_label=init_label,
                    tracker_backend=tracker.active_backend,
                    geometry_source=geom_info.geometry_source,
                    bbox_norm=init_bbox,
                    speed_scale=params.speed_scale,
                    distance_keeping=params.keep_scale,
                    appearance_thresh=params.appearance_thresh,
                )
                self.session.update_live_state(
                    session_token,
                    state="tracking",
                    framing=ibvs.framing_snapshot(),
                )

            # Shared thread-safe state between Vision thread (camera FPS) and 100 Hz Servo loop
            vision_started_at = time.monotonic()
            track_lock = threading.Lock()
            vision_state = _VisionSnapshot(
                seq=0,
                ok=False,
                bbox_norm=init_bbox,
                rect_px=init_rect_px,
                confidence=1.0,
                timestamp_monotonic=vision_started_at,
                label=init_label,
                query=params.target_query,
            )
            last_cam_rx_at: list[float] = [vision_started_at]
            vision_cmd_lock = threading.Lock()
            vision_cmds: deque[tuple[TrackingCommand, int]] = deque(maxlen=16)
            servo_paused_flag = threading.Event()
            shared_lost_since: list[float | None] = [None]
            shared_appearance_thresh: list[float] = [float(tracker.appearance_thresh)]

            is_sim_or_patched = ctx.robot.is_simulation or (
                hasattr(camera, "_capture_frames_is_overridden")
                and bool(camera._capture_frames_is_overridden())
            )

            def _vision_worker() -> None:
                assert tracker is not None
                last_cam_seq = -1
                vision_seq = 0
                last_redetect_at = 0.0
                v_label = init_label
                v_query = params.target_query
                v_last_bbox = init_bbox
                v_last_rect = init_rect_px
                v_retarget_seq = 0
                v_retarget_bbox: tuple[float, float, float, float] | None = None

                while not stop_workers.is_set() and not ctx.cancel_event.is_set():
                    try:
                        if hasattr(camera, "wait_latest_frame"):
                            got = camera.wait_latest_frame(last_seq=last_cam_seq, timeout=0.04)
                            if got is None:
                                # Still drain any pending tracker parameter updates even if no new frame yet
                                with vision_cmd_lock:
                                    has_pending = bool(vision_cmds)
                                if not has_pending:
                                    continue
                                v_frame, _, current = camera.capture_frames()
                            else:
                                v_frame, _, current = got
                        else:
                            v_frame, _, current = camera.capture_frames()

                        capture_ts = float(current.get("timestamp_monotonic") or time.monotonic())
                        cam_seq = int(current.get("seq") or 0)
                        if cam_seq > 0:
                            last_cam_seq = cam_seq
                        with track_lock:
                            last_cam_rx_at[0] = capture_ts

                        if (
                            not current.get("live")
                            or any(
                                current.get(k) != meta.get(k)
                                for k in ("source", "device", "devices", "hand_eye_mode")
                            )
                            or v_frame.shape[:2] != (height, width)
                        ):
                            with track_lock:
                                vision_state.fatal_error = (
                                    SkillErrorCode.HARDWARE_ERROR,
                                    "相机读取失败或相机配置已改变",
                                )
                            stop_workers.set()
                            return

                        # Drain tracker-side live commands (retarget / threshold tweaks)
                        pending_cmds: list[tuple[TrackingCommand, int]] = []
                        with vision_cmd_lock:
                            if vision_cmds:
                                pending_cmds = list(vision_cmds)
                                vision_cmds.clear()

                        for tcmd, retarget_id in pending_cmds:
                            if tcmd.kind == "retarget":
                                new_box = tcmd.payload.get("bbox_norm")
                                if isinstance(new_box, (list, tuple)) and len(new_box) == 4:
                                    nb = tuple(float(np.clip(v, 0.0, 1.0)) for v in new_box)
                                    if (nb[2] - nb[0]) >= 0.015 and (nb[3] - nb[1]) >= 0.015:
                                        tracker.init(
                                            v_frame,
                                            (
                                                nb[0] * width,
                                                nb[1] * height,
                                                nb[2] * width,
                                                nb[3] * height,
                                            ),
                                        )
                                        v_last_bbox = (nb[0], nb[1], nb[2], nb[3])
                                        v_last_rect = (
                                            int(round(nb[0] * width)),
                                            int(round(nb[1] * height)),
                                            int(round((nb[2] - nb[0]) * width)),
                                            int(round((nb[3] - nb[1]) * height)),
                                        )
                                        v_label = str(tcmd.payload.get("label") or v_label)
                                        if tcmd.payload.get("target_query") is not None:
                                            v_query = str(tcmd.payload["target_query"])
                                        v_retarget_seq = retarget_id
                                        v_retarget_bbox = v_last_bbox
                            elif tcmd.kind == "adjust":
                                p = tcmd.payload
                                if p.get("appearance_thresh") is not None:
                                    tracker.update_params(
                                        appearance_thresh=float(p["appearance_thresh"])
                                    )
                                    shared_appearance_thresh[0] = float(tracker.appearance_thresh)
                                if p.get("score_thresh") is not None:
                                    tracker.update_params(score_thresh=float(p["score_thresh"]))

                        # Run NanoTrack update (with HSV anti-drift & Global Re-ID)
                        step_res = tracker.update(v_frame)
                        v_warn: str | None = None
                        box_ok = False
                        bbox_norm = v_last_bbox
                        rect_px = v_last_rect
                        conf = (
                            float(step_res.confidence)
                            if np.isfinite(step_res.confidence)
                            else 0.0
                        )

                        if step_res.ok and step_res.bbox_xyxy is not None:
                            bx1, by1, bx2, by2 = step_res.bbox_xyxy
                            if (
                                (bx2 - bx1) > 4.0
                                and (by2 - by1) > 4.0
                                and bx1 >= 0.0
                                and by1 >= 0.0
                                and bx2 <= width + 1.0
                                and by2 <= height + 1.0
                            ):
                                bbox_norm = (
                                    float(np.clip(bx1 / width, 0.0, 1.0)),
                                    float(np.clip(by1 / height, 0.0, 1.0)),
                                    float(np.clip(bx2 / width, 0.0, 1.0)),
                                    float(np.clip(by2 / height, 0.0, 1.0)),
                                )
                                rect_px = (
                                    int(round(bx1)),
                                    int(round(by1)),
                                    int(round(bx2 - bx1)),
                                    int(round(by2 - by1)),
                                )
                                v_last_bbox = bbox_norm
                                v_last_rect = rect_px
                                box_ok = True

                        # Optional periodic detector-assisted re-lock purely in Vision thread
                        now_v = time.monotonic()
                        with track_lock:
                            lost_since_v = shared_lost_since[0]
                        if (
                            not box_ok
                            and not servo_paused_flag.is_set()
                            and params.auto_redetect
                            and v_query
                            and self.detector is not None
                            and lost_since_v is not None
                            and (now_v - lost_since_v) >= 1.5
                            and (now_v - last_redetect_at) >= 1.2
                        ):
                            last_redetect_at = now_v
                            redet = self.detector.detect_sync(
                                v_frame, query=v_query, detector=params.detector
                            )
                            if redet.best_match is not None:
                                rb = redet.best_match.bbox_norm
                                tracker.init(
                                    v_frame,
                                    (rb[0] * width, rb[1] * height, rb[2] * width, rb[3] * height),
                                )
                                bbox_norm = rb
                                rect_px = (
                                    int(round(rb[0] * width)),
                                    int(round(rb[1] * height)),
                                    int(round((rb[2] - rb[0]) * width)),
                                    int(round((rb[3] - rb[1]) * height)),
                                )
                                v_last_bbox = bbox_norm
                                v_last_rect = rect_px
                                conf = redet.best_match.confidence
                                box_ok = True
                                v_warn = f"已通过检测器自动重新锁定「{v_label}」"

                        vision_seq += 1
                        with track_lock:
                            vision_state.seq = vision_seq
                            vision_state.ok = box_ok
                            vision_state.bbox_norm = bbox_norm
                            vision_state.rect_px = rect_px
                            vision_state.confidence = conf
                            vision_state.timestamp_monotonic = capture_ts
                            vision_state.retarget_seq = v_retarget_seq
                            vision_state.retarget_bbox_norm = v_retarget_bbox
                            vision_state.label = v_label
                            vision_state.query = v_query
                            vision_state.warning = v_warn

                        if is_sim_or_patched:
                            # Lightly pace zero-delay mock/test frames (~60 Hz) without slowing real UVC
                            vision_wakeup.wait(0.015)
                            vision_wakeup.clear()
                    except (cv2.error, RuntimeError, OSError, ValueError, AttributeError) as exc:
                        with track_lock:
                            vision_state.fatal_error = (
                                SkillErrorCode.HARDWARE_ERROR,
                                f"NanoTrack: {exc}",
                            )
                        stop_workers.set()
                        return

            vision_thread = threading.Thread(
                target=_vision_worker,
                name="rebot-tracking-vision",
                daemon=True,
            )
            vision_thread.start()

            # ── Dedicated 100 Hz IBVS Servo Loop ─────────────────────────────────
            q_ref = q0.copy()
            current_label = init_label
            current_query = params.target_query
            paused = False
            lost_since: float | None = None
            last_bbox_norm: tuple[float, float, float, float] = init_bbox
            last_rect_px: tuple[int, int, int, int] = init_rect_px
            last_confidence: float = 1.0
            frames = 0

            servo_dt_nom = 1.0 / _SERVO_RATE_HZ
            prev_t = time.perf_counter()
            deadline = time.monotonic() + params.duration_sec
            last_servo_vision_seq = 0
            last_servo_track_ts = 0.0
            last_retarget_applied_seq = 0
            pending_retarget_id = 0
            gate_action = "ok"
            gate_warn: str | None = None
            last_session_pub_at = 0.0
            prev_published_state = ""

            while not ctx.cancel_event.is_set() and not stop_workers.is_set():
                t0 = time.perf_counter()
                dt = float(np.clip(t0 - prev_t, 1e-4, 0.05))
                prev_t = t0
                now = time.monotonic()

                # 1. Check duration completion
                if now >= deadline:
                    if frames == 0:
                        return fail(SkillErrorCode.OBJECT_NOT_FOUND, "跟踪目标丢失")
                    return SkillResult(
                        ok=True,
                        error_code=SkillErrorCode.OK,
                        message=f"视觉跟拍已完成（共追踪 {frames} 帧，目标：{current_label}）。",
                        output=TrackOutput(
                            frames=frames,
                            bbox_px=last_rect_px,
                            bbox_norm=tuple(round(v, 4) for v in last_bbox_norm),
                            confidence=round(last_confidence, 4),
                            target_label=current_label,
                            tracker_backend=tracker.active_backend,
                            geometry_source=geom_info.geometry_source,
                            final_framing=ibvs.framing_snapshot().model_dump(),
                        ).model_dump(),
                        started_at=start,
                        finished_at=time.monotonic(),
                    )

                # 2. Read live arm joints (uses cached FK on B601 adapter)
                arm = ctx.robot.read_arm_state()
                if now - arm.sampled_at > 0.6:
                    return fail(SkillErrorCode.HARDWARE_ERROR, "相机或关节反馈过期")
                q_meas = np.asarray(arm.joint_positions_rad, dtype=np.float64)
                if q_meas.shape != (6,) or not np.isfinite(q_meas).all():
                    return fail(SkillErrorCode.HARDWARE_ERROR, "无效的关节反馈")

                # 3. Drain lock-free live voice adjustments (processed within 10 ms!)
                commands_drained = False
                if self.session is not None and session_token is not None:
                    drained = self.session.drain_commands(session_token)
                    commands_drained = bool(drained)
                    for tcmd in drained:
                        if tcmd.kind == "pause":
                            paused = True
                            servo_paused_flag.set()
                            lost_since = None
                        elif tcmd.kind == "resume":
                            paused = False
                            servo_paused_flag.clear()
                            ibvs.reset_filters()
                            safety_filter.clear_measurement_history()
                            gate_action = "ok"
                            gate_warn = None
                            q_ref = q_meas.copy()
                        elif tcmd.kind == "retarget":
                            pending_retarget_id += 1
                            if tcmd.payload.get("label"):
                                current_label = str(tcmd.payload["label"])
                            if tcmd.payload.get("target_query") is not None:
                                current_query = str(tcmd.payload["target_query"])
                            paused = False
                            servo_paused_flag.clear()
                            lost_since = None
                            with vision_cmd_lock:
                                vision_cmds.append((tcmd, pending_retarget_id))
                            vision_wakeup.set()
                        elif tcmd.kind == "adjust":
                            p = tcmd.payload
                            if p.get("distance_keeping") is not None:
                                ibvs.params.distance_keeping = bool(p["distance_keeping"])
                            if p.get("speed_scale") is not None:
                                new_spd = float(p["speed_scale"])
                                safety_filter.set_speed_scale(new_spd)
                                ibvs.apply_speed_scale(new_spd)
                            if (
                                p.get("appearance_thresh") is not None
                                or p.get("score_thresh") is not None
                            ):
                                with vision_cmd_lock:
                                    vision_cmds.append((tcmd, pending_retarget_id))
                                vision_wakeup.set()
                            ibvs.adjust_framing(
                                target_u=p.get("target_u"),
                                target_v=p.get("target_v"),
                                delta_u=float(p.get("delta_u") or 0.0),
                                delta_v=float(p.get("delta_v") or 0.0),
                                target_height_ratio=p.get("target_height_ratio"),
                                scale_factor=p.get("scale_factor"),
                                reset_framing=bool(p.get("reset_framing", False)),
                            )
                            fwd_m = float(p.get("forward_m") or 0.0)
                            if abs(fwd_m) >= 0.004:
                                ibvs.enqueue_optical_forward(
                                    fwd_m,
                                    q_meas,
                                    reanchor_on_complete=bool(p.get("reanchor_on_complete", True)),
                                )

                # 4. Snapshot latest tracker measurement from Vision thread
                with track_lock:
                    tr_seq = vision_state.seq
                    tr_ok = vision_state.ok
                    tr_bbox = vision_state.bbox_norm
                    tr_rect = vision_state.rect_px
                    tr_conf = vision_state.confidence
                    tr_ts = vision_state.timestamp_monotonic
                    tr_retarget_seq = vision_state.retarget_seq
                    tr_retarget_bbox = vision_state.retarget_bbox_norm
                    tr_label = vision_state.label
                    tr_query = vision_state.query
                    tr_warn = vision_state.warning
                    tr_fatal = vision_state.fatal_error
                    cam_rx_ts = last_cam_rx_at[0]

                if tr_fatal is not None:
                    return fail(tr_fatal[0], tr_fatal[1])

                if tr_retarget_seq >= pending_retarget_id:
                    current_label = tr_label
                    current_query = tr_query

                if (
                    tr_retarget_seq != last_retarget_applied_seq
                    and tr_retarget_bbox is not None
                ):
                    last_retarget_applied_seq = tr_retarget_seq
                    ibvs.set_reference(
                        tr_retarget_bbox,
                        anchor_uv=(ibvs.u_ref_norm, ibvs.v_ref_norm),
                    )
                    safety_filter.clear_measurement_history()
                    gate_action = "ok"
                    gate_warn = None
                    last_bbox_norm = tr_retarget_bbox
                    last_servo_vision_seq = 0

                if tr_seq == 0:
                    if now - vision_started_at > 2.0:
                        return fail(SkillErrorCode.HARDWARE_ERROR, "相机或关节反馈过期")
                    ctx.cancel_event.wait(0.004)
                    continue

                cam_age = now - cam_rx_ts
                if cam_age > 2.0:
                    return fail(SkillErrorCode.HARDWARE_ERROR, "相机或关节反馈过期")

                # 5. Frame-aligned anti-lunge gate & 100 Hz IBVS computation
                new_meas = tr_seq != last_servo_vision_seq
                meas_dt = (
                    (tr_ts - last_servo_track_ts)
                    if (new_meas and last_servo_track_ts > 0.0)
                    else dt
                )

                warnings: list[str] = []
                if tr_warn:
                    warnings.append(tr_warn)

                cam_stalled = cam_age > 0.6
                if cam_stalled:
                    warnings.append(f"视频流暂缓 ({cam_age:.2f}s)，平滑减速保持姿态")
                elif tr_ok and tr_bbox is not None:
                    if new_meas:
                        gate_action, gate_warn = safety_filter.check_measurement(
                            tr_bbox,
                            tr_conf,
                            min_confidence=min(params.score_thresh * 0.5, 0.25),
                        )
                        last_servo_vision_seq = tr_seq
                        last_servo_track_ts = tr_ts
                        if gate_action != "reject":
                            frames += 1
                            last_bbox_norm = tr_bbox
                            last_rect_px = tr_rect
                            last_confidence = tr_conf
                    if gate_warn:
                        warnings.append(gate_warn)
                else:
                    gate_action = "reject"
                    gate_warn = None
                    if new_meas:
                        last_servo_vision_seq = tr_seq
                        last_servo_track_ts = tr_ts
                    safety_filter.clear_measurement_history()

                target_valid = (not cam_stalled) and tr_ok and tr_bbox is not None and gate_action != "reject"
                freeze_scale = gate_action == "freeze_scale"

                if paused or cam_stalled:
                    live_state_str: Literal["tracking", "lost", "paused"] = "paused" if paused else "lost"
                    qdot_cmd = ibvs.decay_command(dt)
                    ibvs_eu, ibvs_ev, ibvs_es = 0.0, 0.0, 0.0
                elif target_valid and tr_bbox is not None:
                    lost_since = None
                    live_state_str = "tracking"
                    ibvs_out = ibvs.compute(
                        tr_bbox,
                        intrinsics,
                        q_meas,
                        dt,
                        new_measurement=new_meas,
                        measurement_dt=meas_dt,
                        freeze_scale=freeze_scale,
                        now_monotonic=now,
                    )
                    qdot_cmd = ibvs_out.qdot_full
                    ibvs_eu, ibvs_ev, ibvs_es = ibvs_out.e_u, ibvs_out.e_v, ibvs_out.e_s
                else:
                    if lost_since is None:
                        lost_since = now
                    live_state_str = "lost"
                    qdot_cmd = ibvs.decay_command(dt)
                    ibvs_eu, ibvs_ev, ibvs_es = 0.0, 0.0, 0.0
                    if (now - lost_since) >= params.lost_timeout_sec:
                        return fail(SkillErrorCode.OBJECT_NOT_FOUND, "跟踪目标丢失超时")

                with track_lock:
                    shared_lost_since[0] = lost_since

                # 6. Safety filter (rate limits, soft limits, J6 lock, FK cylinder fence)
                if not np.isfinite(qdot_cmd).all():
                    return fail(SkillErrorCode.HARDWARE_ERROR, "无效的关节反馈或伺服解")

                hw_base_vel = _current_hw_base_vel()
                if hw_base_vel is not None:
                    # Keep IBVS reference velocity <= 90% of hardware baseline vlim so motors
                    # always have headroom to track q_ref smoothly while obeying operator speed slider.
                    safety_filter.set_hardware_velocity_cap(hw_base_vel * 0.90)

                if ctx.robot.is_simulation:
                    q_ref = q_meas.copy()

                sec = safety_filter.filter_servo_step(
                    q_ref,
                    q_meas,
                    qdot_cmd,
                    dt,
                    lock_wrist=not ctx.robot.is_simulation,
                    check_following_error=not ctx.robot.is_simulation,
                    enable_anti_windup=(live_state_str == "tracking"),
                )
                warnings.extend(sec.warnings)
                if sec.fault_reason:
                    return fail(SkillErrorCode.SAFETY_BLOCKED, sec.fault_reason)
                if sec.workspace_blocked and ibvs.optical_jog_snapshot().active:
                    cur_h = max(last_bbox_norm[3] - last_bbox_norm[1], 0.03)
                    ibvs.abort_optical_jog(reanchor_h_norm=cur_h)
                    warnings.append("光轴微调触及工作空间边界，已按当前距离自动重锚定。")

                target = sec.q_ref
                if not np.isfinite(target).all():
                    return fail(SkillErrorCode.HARDWARE_ERROR, "无效的关节反馈或伺服解")

                # 7. Dispatch guarded streaming joint target + per-joint velocities (Hard Invariant #2)
                # Also dispatch smooth exponential braking steps on LOST/PAUSED once motion has started!
                if ctx.cancel_event.is_set():
                    break
                need_tracking_dispatch = live_state_str == "tracking" and (
                    float(np.max(np.abs(target - q_meas))) > 1e-5
                    or float(np.max(np.abs(sec.qd_cmd))) > 1e-4
                )
                need_braking_dispatch = (
                    dispatched_motion
                    and live_state_str in ("lost", "paused")
                    and (
                        float(np.max(np.abs(sec.qd_cmd))) > 1e-4
                        or float(np.max(np.abs(target - q_ref))) > 1e-5
                    )
                )
                if need_tracking_dispatch or need_braking_dispatch:
                    dispatch_speed_scale = safety_filter.speed_scale
                    if hw_base_vel is not None:
                        peak_servo_vel = float(np.max(safety_filter.qdot_max))
                        # Ensure motor vlim headroom stays >= 1.2x upper-layer IBVS rate limit
                        # without ever exceeding hw_base_vel (scale <= 1.0).
                        dispatch_speed_scale = min(
                            1.0,
                            max(
                                safety_filter.speed_scale,
                                (peak_servo_vel * 1.20) / max(hw_base_vel, 0.05),
                            ),
                        )
                    cmd = MotionCommand(
                        command_type=MotionCommandType.TRACK_STEP,
                        target_joints_rad=target.tolist(),
                        speed_scale=dispatch_speed_scale,
                        requires_calibration_check=(geom_info.geometry_source == "calibrated"),
                        metadata={
                            "geometry_source": geom_info.geometry_source,
                            "tracker_backend": tracker.active_backend,
                        },
                    )
                    qd_list = sec.qd_cmd.tolist()
                    verdict, result = ctx.safety.execute_guarded_motion(
                        cmd,
                        lambda speed, joints=target, qd=qd_list: ctx.robot.stream_joint_target(
                            joints.tolist(),
                            speed_scale=speed,
                            joint_velocities_rad_s=qd,
                            cancel_event=ctx.cancel_event,
                        ),
                    )
                    if not verdict.allowed:
                        return fail(SkillErrorCode.SAFETY_BLOCKED, verdict.reason)
                    if not result or not result.ok:
                        if ctx.cancel_event.is_set():
                            break
                        return fail(
                            SkillErrorCode.HARDWARE_ERROR,
                            result.message if result else "运动失败",
                        )
                    dispatched_motion = True
                    q_ref = target.copy()
                elif not dispatched_motion:
                    q_ref = q_meas.copy()
                else:
                    # Keep q_ref continuous during deadband/hold (never yank back to gravity-sagged q_meas)
                    q_ref = target.copy()

                # 8. Publish live tracking telemetry snapshot (~25 Hz steady-state, immediate on state/cmd)
                if self.session is not None and session_token is not None:
                    should_pub = (
                        commands_drained
                        or live_state_str != prev_published_state
                        or frames == 1
                        or (now - last_session_pub_at) >= 0.04
                    )
                    if should_pub:
                        p_cam, _ = chain.camera_pose(q_meas)
                        self.session.update_live_state(
                            session_token,
                            state=live_state_str,
                            target_query=current_query,
                            target_label=current_label,
                            bbox_norm=tuple(round(v, 4) for v in last_bbox_norm),
                            confidence=round(tr_conf if target_valid else last_confidence, 3),
                            frames_tracked=frames,
                            lost_duration_sec=round(now - lost_since, 2)
                            if lost_since is not None
                            else 0.0,
                            framing=ibvs.framing_snapshot(),
                            distance_keeping=ibvs.params.distance_keeping,
                            speed_scale=round(safety_filter.speed_scale, 2),
                            appearance_thresh=round(shared_appearance_thresh[0], 2),
                            optical_jog=ibvs.optical_jog_snapshot(),
                            camera_xyz_m=[round(float(v), 3) for v in p_cam],
                            error_u_deg=round(math.degrees(math.atan(ibvs_eu)), 2),
                            error_v_deg=round(math.degrees(math.atan(ibvs_ev)), 2),
                            error_scale_pct=round(ibvs_es * 100.0, 2),
                            warnings=warnings[-5:],
                        )
                        last_session_pub_at = now
                        prev_published_state = live_state_str

                # Pace cleanly at 100 Hz while waking instantaneously on cancel
                sleep_s = servo_dt_nom - (time.perf_counter() - t0)
                if sleep_s > 0.0:
                    ctx.cancel_event.wait(sleep_s)

            # Check whether loop exited due to fatal vision error vs external cancellation
            with track_lock:
                final_fatal = vision_state.fatal_error
            if final_fatal is not None and not ctx.cancel_event.is_set():
                return fail(final_fatal[0], final_fatal[1])
            return fail(SkillErrorCode.CANCELLED, "已取消跟拍")
        except (cv2.error, RuntimeError, OSError, ValueError, AttributeError) as exc:
            return fail(SkillErrorCode.HARDWARE_ERROR, f"NanoTrack: {exc}")
        finally:
            stop_workers.set()
            vision_wakeup.set()
            if vision_thread is not None and vision_thread.is_alive():
                vision_thread.join(timeout=2.0)
            if dispatched_motion:
                try:
                    ctx.robot.soft_stop()
                except Exception:
                    pass
            if tracker is not None:
                try:
                    tracker.close()
                except Exception:
                    pass
            if self.session is not None and session_token is not None:
                self.session.unregister(session_token)

"""Headless real-time visual tracking skill (`tracking.nanotrack` -> MCP `track_visual_target`).

Combines:
- NanoTrack Siamese SOT (RKNN NPU / ONNX CPU / OpenCV Nano) with core-region HSV anti-drift & Global Re-ID
- 3-channel IBVS (5-axis J1..J5 on B601-DM, 4-axis J1..J4 on B601-RS) with alpha-beta filtering,
  nullspace posture centering, tiered anti-lunge gate, cylindrical workspace fence, and zero-velocity soft start
- Lock-free live voice adjustment channel (`TrackingSessionController`) for framing `(u_ref, v_ref)`,
  apparent size (`h_ref`), exact optical-axis forward/backward jog (`forward_m`) with automatic scale
  re-anchoring, hot target retargeting, and pause/resume.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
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
from rebot_agent.vision.tracking_session import TrackingSessionController

logger = logging.getLogger("rebot_agent.skills.tracking")

ASSETS = BUNDLED_TRACKING_ASSETS_DIR
_DEFAULT_CENTER_BBOX: tuple[float, float, float, float] = (0.375, 0.375, 0.625, 0.625)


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
    ) -> None:
        super().__init__()
        self.calibration = calibration
        self.model_name = model_name.upper()
        self.models_dir = Path(models_dir) if models_dir is not None else ASSETS
        self.detector = detector
        self.session = session
        self.default_hfov_deg = float(default_hfov_deg)
        self.allow_nominal_urdf_fallback = bool(allow_nominal_urdf_fallback)

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="tracking.nanotrack",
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
            required_hardware=["arm", "camera"],
            timeout_sec=615.0,
        )

    async def execute(self, ctx: SkillContext, params: TrackInput) -> SkillResult:
        self._dispatch_count += 1
        self._last_status = "running"
        start = time.monotonic()

        # Optional async auto-detection (supports Tier 1 YuNet, Tier 2 YOLO, and Tier 3 VLM!)
        init_bbox: tuple[float, float, float, float] | None = params.bbox
        init_label = (params.target_query or "target").strip() or "target"
        init_frame: np.ndarray | None = None
        init_meta: dict[str, Any] | None = None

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
            frame, _, meta = await asyncio.to_thread(self.calibration.camera.capture_frames)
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
    ) -> SkillResult:
        start = time.monotonic()
        session_token: str | None = None
        tracker: NanoTrackEngine | None = None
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

            camera = self.calibration.camera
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

            tracker = NanoTrackEngine(
                models_dir=self.models_dir,
                score_thresh=params.score_thresh,
                appearance_thresh=params.appearance_thresh,
            )
            tracker.init(frame, (px_x1, px_y1, px_x2, px_y2))

            arm0 = ctx.observation.observe_arm()
            q0 = np.asarray(arm0.joint_positions_rad, dtype=np.float64)
            if q0.shape != (6,) or not np.isfinite(q0).all():
                return fail(SkillErrorCode.HARDWARE_ERROR, "无效的关节反馈")

            q_min, q_max = effective_joint_limits_from_config(
                chain, profile, cfg_ref, is_simulation=ctx.robot.is_simulation
            )
            ibvs = IBVSServoController(
                chain,
                IBVSParams(distance_keeping=params.keep_scale),
                ready_pose=profile.ready_pose,
                servo_joint_indices=profile.servo_joint_indices,
            )
            ibvs.set_reference(
                init_bbox,
                anchor_uv=params.anchor_uv,
                target_height_ratio=params.target_height_ratio,
            )
            def _current_hw_base_vel() -> float | None:
                if ctx.robot.is_simulation:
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
                hardware_velocity_cap_rad_s=(init_hw_vel * 0.85) if init_hw_vel is not None else None,
                enforce_workspace=not ctx.robot.is_simulation,
            )

            q_ref = q0.copy()
            current_label = init_label
            current_query = params.target_query
            paused = False
            lost_since: float | None = None
            last_redetect_at: float = 0.0
            last_bbox_norm: tuple[float, float, float, float] = init_bbox
            last_rect_px: tuple[int, int, int, int] = (
                int(round(px_x1)),
                int(round(px_y1)),
                int(round(px_x2 - px_x1)),
                int(round(px_y2 - px_y1)),
            )
            last_confidence: float = 1.0
            frames = 0

            if self.session is not None:
                session_token = self.session.register_active(
                    task_id=ctx.task_id,
                    target_query=current_query,
                    target_label=current_label,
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

            previous = time.monotonic()
            deadline = previous + params.duration_sec

            while not ctx.cancel_event.is_set():
                # 1. Capture live camera frame
                captured = time.monotonic()
                frame, _, current = camera.capture_frames()
                if (
                    not current.get("live")
                    or any(
                        current.get(k) != meta.get(k)
                        for k in ("source", "device", "devices", "hand_eye_mode")
                    )
                    or frame.shape[:2] != (height, width)
                ):
                    return fail(SkillErrorCode.HARDWARE_ERROR, "相机读取失败或相机配置已改变")

                # 2. Observe live arm joints
                arm = ctx.observation.observe_arm()
                now = time.monotonic()
                if now - captured > 0.6 or now - arm.sampled_at > 0.6:
                    return fail(SkillErrorCode.HARDWARE_ERROR, "相机或关节反馈过期")
                q_meas = np.asarray(arm.joint_positions_rad, dtype=np.float64)
                if q_meas.shape != (6,) or not np.isfinite(q_meas).all():
                    return fail(SkillErrorCode.HARDWARE_ERROR, "无效的关节反馈")

                dt = float(np.clip(now - previous, 0.005, 0.12))
                previous = now

                # 3. Drain lock-free live voice adjustments from TrackingSessionController
                if self.session is not None and session_token is not None:
                    for tcmd in self.session.drain_commands(session_token):
                        if tcmd.kind == "pause":
                            paused = True
                            lost_since = None
                        elif tcmd.kind == "resume":
                            paused = False
                            ibvs.reset_filters()
                            safety_filter.clear_measurement_history()
                            q_ref = q_meas.copy()
                        elif tcmd.kind == "retarget":
                            new_box = tcmd.payload.get("bbox_norm")
                            if isinstance(new_box, (list, tuple)) and len(new_box) == 4:
                                nb = tuple(float(np.clip(v, 0.0, 1.0)) for v in new_box)
                                if (nb[2] - nb[0]) >= 0.015 and (nb[3] - nb[1]) >= 0.015:
                                    tracker.init(
                                        frame,
                                        (nb[0] * width, nb[1] * height, nb[2] * width, nb[3] * height),
                                    )
                                    ibvs.set_reference(
                                        nb,
                                        anchor_uv=(ibvs.u_ref_norm, ibvs.v_ref_norm),
                                    )
                                    safety_filter.clear_measurement_history()
                                    last_bbox_norm = (nb[0], nb[1], nb[2], nb[3])
                                    current_label = str(tcmd.payload.get("label") or current_label)
                                    if tcmd.payload.get("target_query") is not None:
                                        current_query = str(tcmd.payload["target_query"])
                                    lost_since = None
                                    paused = False
                        elif tcmd.kind == "adjust":
                            p = tcmd.payload
                            if p.get("distance_keeping") is not None:
                                ibvs.params.distance_keeping = bool(p["distance_keeping"])
                            if p.get("speed_scale") is not None:
                                safety_filter.set_speed_scale(float(p["speed_scale"]))
                            if p.get("appearance_thresh") is not None:
                                tracker.update_params(appearance_thresh=float(p["appearance_thresh"]))
                            if p.get("score_thresh") is not None:
                                tracker.update_params(score_thresh=float(p["score_thresh"]))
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

                # 4. Run NanoTrack update (with HSV anti-drift & Global Re-ID)
                step_res = tracker.update(frame)
                warnings: list[str] = []
                box_ok = False
                bbox_norm = last_bbox_norm
                confidence = float(step_res.confidence) if np.isfinite(step_res.confidence) else 0.0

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
                        last_bbox_norm = bbox_norm
                        last_rect_px = (
                            int(round(bx1)),
                            int(round(by1)),
                            int(round(bx2 - bx1)),
                            int(round(by2 - by1)),
                        )
                        last_confidence = confidence
                        box_ok = True

                # Optional periodic detector-assisted re-lock when lost for >= 1.5s
                if (
                    not box_ok
                    and not paused
                    and params.auto_redetect
                    and current_query
                    and self.detector is not None
                    and lost_since is not None
                    and (now - lost_since) >= 1.5
                    and (now - last_redetect_at) >= 1.2
                ):
                    last_redetect_at = now
                    redet = self.detector.detect_sync(
                        frame, query=current_query, detector=params.detector
                    )
                    if redet.best_match is not None:
                        rb = redet.best_match.bbox_norm
                        tracker.init(
                            frame,
                            (rb[0] * width, rb[1] * height, rb[2] * width, rb[3] * height),
                        )
                        safety_filter.clear_measurement_history()
                        bbox_norm = rb
                        last_bbox_norm = rb
                        last_rect_px = (
                            int(round(rb[0] * width)),
                            int(round(rb[1] * height)),
                            int(round((rb[2] - rb[0]) * width)),
                            int(round((rb[3] - rb[1]) * height)),
                        )
                        confidence = redet.best_match.confidence
                        last_confidence = confidence
                        box_ok = True
                        warnings.append(f"已通过检测器自动重新锁定「{current_label}」")

                # 5. Anti-lunge gate & IBVS velocity computation
                freeze_scale = False
                if paused:
                    live_state_str: Literal["tracking", "lost", "paused"] = "paused"
                    qdot_cmd = ibvs.decay_command(dt)
                    ibvs_eu, ibvs_ev, ibvs_es = 0.0, 0.0, 0.0
                elif box_ok:
                    gate_action, gate_warn = safety_filter.check_measurement(
                        bbox_norm, confidence, min_confidence=min(params.score_thresh * 0.5, 0.25)
                    )
                    if gate_warn:
                        warnings.append(gate_warn)
                    if gate_action == "reject":
                        box_ok = False
                    elif gate_action == "freeze_scale":
                        freeze_scale = True

                if not paused:
                    if box_ok:
                        frames += 1
                        lost_since = None
                        live_state_str = "tracking"
                        ibvs_out = ibvs.compute(
                            bbox_norm,
                            intrinsics,
                            q_meas,
                            dt,
                            new_measurement=True,
                            measurement_dt=dt,
                            freeze_scale=freeze_scale,
                            now_monotonic=now,
                        )
                        qdot_cmd = ibvs_out.qdot_full
                        ibvs_eu, ibvs_ev, ibvs_es = ibvs_out.e_u, ibvs_out.e_v, ibvs_out.e_s
                    else:
                        if lost_since is None:
                            lost_since = now
                            safety_filter.clear_measurement_history()
                        live_state_str = "lost"
                        qdot_cmd = ibvs.decay_command(dt)
                        ibvs_eu, ibvs_ev, ibvs_es = 0.0, 0.0, 0.0
                        if (now - lost_since) >= params.lost_timeout_sec:
                            return fail(SkillErrorCode.OBJECT_NOT_FOUND, "跟踪目标丢失超时")

                # Check duration completion before dispatching another motion step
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

                # 6. Safety filter (rate limits, soft limits, J6 lock, FK cylinder fence)
                if not np.isfinite(qdot_cmd).all():
                    return fail(SkillErrorCode.HARDWARE_ERROR, "无效的关节反馈或伺服解")

                hw_base_vel = _current_hw_base_vel()
                if hw_base_vel is not None:
                    # Keep IBVS reference velocity <= 85% of hardware baseline vlim so motors
                    # always have headroom to track q_ref smoothly while obeying operator speed slider.
                    safety_filter.set_hardware_velocity_cap(hw_base_vel * 0.85)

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

                # 7. Dispatch guarded streaming joint target (Hard Invariant #2)
                if ctx.cancel_event.is_set():
                    break
                if live_state_str == "tracking" and float(np.max(np.abs(target - q_meas))) > 1e-5:
                    dispatch_speed_scale = safety_filter.speed_scale
                    if hw_base_vel is not None:
                        peak_servo_vel = float(np.max(safety_filter.qdot_max))
                        # Ensure motor vlim (= hw_base_vel * dispatch_speed_scale) stays >= 1.2x
                        # upper-layer IBVS rate limit without ever exceeding hw_base_vel (scale <= 1.0).
                        dispatch_speed_scale = min(
                            1.0,
                            max(safety_filter.speed_scale, (peak_servo_vel * 1.20) / max(hw_base_vel, 0.05)),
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
                    verdict, result = ctx.safety.execute_guarded_motion(
                        cmd,
                        lambda speed, joints=target: ctx.robot.stream_joint_target(
                            joints.tolist(), speed_scale=speed, cancel_event=ctx.cancel_event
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
                else:
                    q_ref = q_meas.copy()

                # 8. Publish live tracking telemetry snapshot for Agent context & tracking_control
                if self.session is not None and session_token is not None:
                    p_cam, _ = chain.camera_pose(q_meas)
                    self.session.update_live_state(
                        session_token,
                        state=live_state_str,
                        target_query=current_query,
                        target_label=current_label,
                        bbox_norm=tuple(round(v, 4) for v in last_bbox_norm),
                        confidence=round(confidence, 3),
                        frames_tracked=frames,
                        lost_duration_sec=round(now - lost_since, 2) if lost_since is not None else 0.0,
                        framing=ibvs.framing_snapshot(),
                        distance_keeping=ibvs.params.distance_keeping,
                        speed_scale=round(safety_filter.speed_scale, 2),
                        appearance_thresh=round(tracker.appearance_thresh, 2),
                        optical_jog=ibvs.optical_jog_snapshot(),
                        camera_xyz_m=[round(float(v), 3) for v in p_cam],
                        error_u_deg=round(math.degrees(math.atan(ibvs_eu)), 2),
                        error_v_deg=round(math.degrees(math.atan(ibvs_ev)), 2),
                        error_scale_pct=round(ibvs_es * 100.0, 2),
                        warnings=warnings[-5:],
                    )

                ctx.cancel_event.wait(0.02)

            return fail(SkillErrorCode.CANCELLED, "已取消跟拍")
        except (cv2.error, RuntimeError, OSError, ValueError, AttributeError) as exc:
            return fail(SkillErrorCode.HARDWARE_ERROR, f"NanoTrack: {exc}")
        finally:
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

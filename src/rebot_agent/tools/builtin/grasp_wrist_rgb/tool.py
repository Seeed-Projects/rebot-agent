"""Hardware-only wrist monocular RGB visual grasp skill, shared by plans and direct tool calls."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.core.config import GraspConfig
from rebot_agent.manipulation import GraspBackendRegistry, GraspRequest, GraspTarget, GuardedRgbdGraspIO
from rebot_agent.manipulation.shared import (
    build_grasp_skill_result,
    check_grasp_gripper_empty,
    resolve_grasp_torque_nm,
    run_cancellable_worker,
    wait_fresh_gripper_telemetry,
)
from rebot_agent.manipulation.student6d.io_bridge import GuardedRobotGraspIO, StereoCameraFrameSource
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
from rebot_agent.vision.detectors import match_coco_classes


class WristRgbGraspInput(BaseModel):
    target_query: str | None = Field(
        default=None, description="目标文本描述，如 '白色水杯'（调用内部视觉检测器转换为边界框）。"
    )
    bbox_norm: list[float] | None = Field(
        default=None, min_length=4, max_length=4, description="归一化目标边界框 [x1, y1, x2, y2]（0~1）。"
    )
    point_norm: list[float] | None = Field(
        default=None, min_length=2, max_length=2, description="归一化目标点击点 [u, v]（0~1）。"
    )
    fg_points_norm: list[list[float]] = Field(default_factory=list, description="可选前景提示点列表。")
    bg_points_norm: list[list[float]] = Field(default_factory=list, description="可选背景提示点列表。")
    object_id: str | None = Field(default=None, description="可选 WorldState 物体 ID（用于后置核验关联）。")
    move_to_obs_first: bool = Field(default=False, description="抓取前是否先移动到观察姿态。")
    dry_run: bool = Field(default=False, description="仅推理不下发物理运动，用于安全联调。")
    speed_scale: float | None = Field(default=None, ge=0.05, le=1.0)
    grip_force: Literal["soft", "normal", "firm"] | None = None
    max_torque_nm: float | None = Field(default=None, ge=0.15, le=2.20)
    lift_height_m: float | None = Field(default=None, ge=0.02, le=0.25)
    timeout_sec: float | None = Field(default=None, ge=3.0, le=120.0)
    post_action: Literal["hold", "obs", "home"] = "hold"
    post_verify_mode: Literal["proprioception", "proprioception_plus_vision"] | None = None
    backend: str | None = None


class WristRgbGraspOutput(BaseModel):
    object_id: str | None = None
    target_label: str | None = None
    backend_used: str = "student6d"
    termination_reason: str
    steps_executed: int = 0
    reported_held: bool = False
    final_jaw_mm: float = 0.0
    final_tau7_nm: float | None = None
    lift_delta_m: float | None = None
    trace_dir: str | None = None


class WristRgbGraspSkill(BaseSkill[WristRgbGraspInput, WristRgbGraspOutput]):
    input_model = WristRgbGraspInput
    output_model = WristRgbGraspOutput

    def __init__(
        self,
        calibration: Any,
        config: GraspConfig,
        backends: GraspBackendRegistry,
        *,
        detector: Any = None,
        vision_verifier: Callable[[Any, str, Any | None], Awaitable[dict[str, Any] | None]] | None = None,
        cameras: Any | None = None,
    ):
        super().__init__()
        self.calibration, self.config, self.backends = calibration, config, backends
        self.detector, self.vision_verifier = detector, vision_verifier
        self.cameras = cameras

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            guidance=(
                "使用腕部单目 RGB 图像免标定抓起单个目标并保持时，直接调用 "
                "grasp_wrist_rgb(target_query=物体描述, wait=true)，无需先做手眼标定。"
                "用户要求试运行或仅推理时必须传 dry_run=true，禁止追加实抓。"
                "若用户还要求放置而没有放置工具，先说明限制，不要开始抓取。"
            ),
            skill_id="manipulation.grasp_wrist_rgb",
            tool_name="grasp_wrist_rgb",
            category="manipulation",
            implementation_mode="hardware",
            name="腕部单目视觉抓取",
            description=(
                "使用腕部单目 RGB 闭环抓起单个物体并保持夹持，支持 target_query、bbox_norm 或 point_norm，"
                "无需相机手眼外参或放置工具。试运行用 dry_run=true，等待结果用 wait=true。"
            ),
            required_resources=[HardwareResource.ARM_MOTION, HardwareResource.GRIPPER],
            required_hardware=["arm", "gripper", "wrist_camera", "rgb_camera", "wrist_rgb_camera"],
            preconditions=["safety_ready", "gripper_empty"],
            expected_postconditions=["holding_object"],
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.PHYSICAL_STATE_CHANGE,
            cancellable=True,
            concurrent_allowed=False,
            tags=["manipulation", "grasp", "wrist_rgb"],
            timeout_sec=135.0,  # Includes the maximum episode, verification and tracker shutdown.
        )

    async def check_preconditions(self, ctx: SkillContext, params: WristRgbGraspInput) -> tuple[bool, str]:
        if not any(
            (
                (params.target_query or "").strip(),
                params.bbox_norm,
                params.point_norm,
                params.fg_points_norm,
                params.object_id,
            )
        ):
            return False, "需要提供抓取目标。"
        return check_grasp_gripper_empty(ctx, dry_run=params.dry_run)

    async def _detect(self, source: StereoCameraFrameSource, target: GraspTarget) -> bool:
        if not target.label or self.detector is None:
            return False
        packet = await asyncio.to_thread(source.read_bgr_raw)
        if packet is None or not 0 <= time.monotonic() - packet[1] <= self.config.max_frame_age_sec:
            raise RuntimeError("缺少新鲜的腕部相机画面。")
        detection = await self.detector.detect_async(packet[0], query=target.label)
        match = detection.best_match if detection is not None else None
        if match is None:
            return False
        # Generic YOLO queries can return an unrelated top detection when the
        # requested class is unknown. Never use that fallback to drive the arm.
        if getattr(detection, "detector_used", "") == "yolo":
            classes = match_coco_classes(target.label)
            matches = [item for item in detection.detections if item.label in classes]
            if len(matches) != 1:
                return False
            match = matches[0]
        target.bbox_norm = source.policy_box(packet[0], match.bbox_norm)
        target.validate_prompt()
        return True

    async def execute(self, ctx: SkillContext, params: WristRgbGraspInput) -> SkillResult:
        start = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"
        c = self.config
        cam_backend: Any = self.calibration.camera
        if (
            self.cameras is not None
            and not getattr(self.calibration.camera, "_capture_frames_is_overridden", lambda: False)()
        ):
            wrist_src = self.cameras.resolve_camera("wrist", purpose="grasp_wrist_rgb")
            if wrist_src is not None and wrist_src.driver_name not in ("mock_rgb",):
                cam_backend = wrist_src
        source = StereoCameraFrameSource(
            cam_backend,
            crop_zoom=c.crop_zoom,
            crop_y_bias=c.crop_y_bias,
            rotate_180=c.rotate_180,
            require_live=not ctx.robot.is_simulation,
        )

        def failure(code: SkillErrorCode, message: str) -> SkillResult:
            self._last_status, self._last_error = "error", message
            return SkillResult(ok=False, error_code=code, message=message, started_at=start)

        try:
            backend = self.backends.get(params.backend or c.backend)
            if backend is None:
                return failure(SkillErrorCode.INVALID_PARAMS, "未注册的腕部抓取后端。")
            obj = ctx.world.snapshot().find_object(params.object_id) if params.object_id else None
            label = (params.target_query or "").strip() or (obj.label if obj else None)
            target = GraspTarget(
                bbox_norm=params.bbox_norm,
                point_norm=params.point_norm,
                fg_points_norm=params.fg_points_norm,
                bg_points_norm=params.bg_points_norm,
                label=label,
                object_id=params.object_id,
            )
            use_calibrated_pose = bool(getattr(backend, "uses_calibrated_pose_io", False))
            if use_calibrated_pose:
                if any((target.bbox_norm, target.point_norm, target.fg_points_norm, target.bg_points_norm)):
                    target.validate_prompt()
                torque = resolve_grasp_torque_nm(
                    ctx,
                    grip_force=params.grip_force,
                    max_torque_nm=params.max_torque_nm,
                    default_grip_force=c.default_grip_force,
                )
                req = GraspRequest(
                    target=target,
                    move_to_obs_first=params.move_to_obs_first,
                    dry_run=params.dry_run,
                    speed_scale=params.speed_scale or c.default_speed_scale,
                    max_torque_nm=torque,
                    trip_torque_nm=c.trip_torque_nm,
                    lift_height_m=params.lift_height_m or c.default_lift_height_m,
                    timeout_sec=params.timeout_sec or c.default_timeout_sec,
                    post_action=params.post_action,
                    task_id=ctx.task_id,
                )
                wrist_src = (
                    self.cameras.resolve_camera("wrist", purpose="grasp_wrist_rgb")
                    if self.cameras is not None
                    else None
                )
                wrist_cid = wrist_src.camera_id if wrist_src is not None else "camera"
                cal_io = GuardedRgbdGraspIO(
                    ctx,
                    camera_id=wrist_cid,
                    mount_mode="eye_in_hand",
                    max_torque_nm=torque,
                    dry_run=params.dry_run,
                    source_tag="calibrated_rgb_grasp",
                )
                loop = asyncio.get_running_loop()

                def _detect_sync(frame_bgr: Any, query: str) -> Any:
                    if self.detector is None or not query:
                        return None
                    if hasattr(self.detector, "detect_async"):
                        pending = asyncio.run_coroutine_threadsafe(
                            self.detector.detect_async(frame_bgr, query=query), loop
                        )
                        deadline = time.monotonic() + min(20.0, req.timeout_sec)
                        while not pending.done():
                            if ctx.cancel_event.wait(0.02) or time.monotonic() >= deadline:
                                pending.cancel()
                                return None
                        return pending.result()
                    if hasattr(self.detector, "detect"):
                        return self.detector.detect(frame_bgr, query=query)
                    return None

                outcome = await run_cancellable_worker(
                    lambda: backend.execute(req, cal_io, ctx.cancel_event, detect_fn=_detect_sync),
                    cancel_event=ctx.cancel_event,
                )
            else:
                use_detector = not (target.bbox_norm or target.point_norm or target.fg_points_norm)
                defer_detect = use_detector and params.move_to_obs_first and not params.dry_run
                if defer_detect:
                    if not target.label or self.detector is None:
                        return failure(
                            SkillErrorCode.OBJECT_NOT_FOUND,
                            "无法定位抓取目标，请提供目标描述或在腕部画面中指定点或框。",
                        )
                else:
                    if use_detector and not await self._detect(source, target):
                        return failure(
                            SkillErrorCode.OBJECT_NOT_FOUND,
                            "未能唯一定位目标，请在腕部画面中指定点或框。",
                        )
                    target.validate_prompt()
                torque = resolve_grasp_torque_nm(
                    ctx,
                    grip_force=params.grip_force,
                    max_torque_nm=params.max_torque_nm,
                    default_grip_force=c.default_grip_force,
                )
                req = GraspRequest(
                    target=target,
                    move_to_obs_first=params.move_to_obs_first,
                    dry_run=params.dry_run,
                    speed_scale=params.speed_scale or c.default_speed_scale,
                    max_torque_nm=torque,
                    trip_torque_nm=c.trip_torque_nm,
                    lift_height_m=params.lift_height_m or c.default_lift_height_m,
                    timeout_sec=params.timeout_sec or c.default_timeout_sec,
                    post_action=params.post_action,
                    task_id=ctx.task_id,
                )
                io = GuardedRobotGraspIO(
                    ctx,
                    source,
                    lambda: getattr(backend, "jaw", None),
                    max_torque_nm=torque,
                    dry_run=params.dry_run,
                )
                if defer_detect:
                    # Detect only after the wrist camera reaches the observation pose.
                    loop = asyncio.get_running_loop()

                    def refresh() -> bool:
                        pending = asyncio.run_coroutine_threadsafe(self._detect(source, req.target), loop)
                        deadline = time.monotonic() + req.timeout_sec
                        while not pending.done():
                            if ctx.cancel_event.wait(0.02) or time.monotonic() >= deadline:
                                pending.cancel()
                                return False
                        return pending.result()

                    io.refresh_target = refresh

                outcome = await run_cancellable_worker(
                    backend.execute, req, io, ctx.cancel_event, cancel_event=ctx.cancel_event
                )
            action_end = time.monotonic()
            mode = params.post_verify_mode or c.post_verify_mode
            if (
                outcome.ok
                and not req.dry_run
                and mode == "proprioception_plus_vision"
                and self.vision_verifier is not None
            ):
                packet = await asyncio.to_thread(source.read_bgr_raw)
                if packet is not None and packet[1] < action_end:
                    packet = await asyncio.to_thread(source.read_bgr_raw)
                if (
                    packet is not None
                    and packet[1] >= action_end
                    and 0 <= time.monotonic() - packet[1] <= c.max_frame_age_sec
                ):
                    prompt = f"夹爪是否已经夹住并抬起{label or '目标物体'}？"
                    verdict = await self.vision_verifier(packet[0], prompt, None)
                    if verdict and verdict.get("verified", verdict.get("passed")) is False:
                        outcome.ok = outcome.reported_held = False
                        outcome.error_code = "GRASP_EMPTY"
                        outcome.message = "抬升后视觉核验未确认夹持。"
                        outcome.termination_reason = "vision_verification_failed"
            if outcome.ok and not req.dry_run:
                await wait_fresh_gripper_telemetry(
                    ctx, action_end=action_end, max_age_ms=c.max_telemetry_age_ms
                )
            output = WristRgbGraspOutput(
                object_id=params.object_id,
                target_label=label,
                backend_used=outcome.backend_used,
                termination_reason=outcome.termination_reason,
                steps_executed=outcome.steps_executed,
                reported_held=outcome.reported_held,
                final_jaw_mm=outcome.final_jaw_mm,
                final_tau7_nm=outcome.final_tau7_nm,
                lift_delta_m=outcome.lift_delta_m,
                trace_dir=outcome.trace_dir,
            )
            self._last_status = "success" if outcome.ok else "error"
            self._last_error = "" if outcome.ok else outcome.message
            return build_grasp_skill_result(
                outcome,
                output=output.model_dump(),
                started_at=start,
                action_end=action_end,
                dry_run=params.dry_run,
            )
        except asyncio.CancelledError:
            ctx.cancel_event.set()
            raise
        except ValueError as exc:
            return failure(SkillErrorCode.INVALID_PARAMS, str(exc))
        except Exception as exc:
            return failure(SkillErrorCode.INTERNAL_ERROR, str(exc))
        finally:
            source.close()

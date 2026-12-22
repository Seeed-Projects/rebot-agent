"""Hardware-only visual grasp skill, shared by plans and direct tool calls."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.core.config import GraspConfig
from rebot_agent.hardware.base import resolve_gripper_torque_limit_nm
from rebot_agent.manipulation import GraspBackendRegistry, GraspRequest, GraspTarget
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


class PickObjectInput(BaseModel):
    target_query: str | None = Field(default=None, description="目标文本描述，如 '白色水杯'（调用内部视觉检测器转换为边界框）。")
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


class PickObjectOutput(BaseModel):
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


class PickObjectSkill(BaseSkill[PickObjectInput, PickObjectOutput]):
    input_model = PickObjectInput
    output_model = PickObjectOutput

    def __init__(
        self, calibration: Any, config: GraspConfig, backends: GraspBackendRegistry, *,
        detector: Any = None,
        vision_verifier: Callable[[Any, str, Any | None], Awaitable[dict[str, Any] | None]] | None = None,
    ):
        super().__init__()
        self.calibration, self.config, self.backends = calibration, config, backends
        self.detector, self.vision_verifier = detector, vision_verifier

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            guidance='单独夹取并保持时，直接调用 pick_object(target_query=物体描述, wait=true)，无需先做手眼标定。用户要求试运行或仅推理时必须传 dry_run=true，禁止追加实抓。若用户还要求放置而没有放置工具，先说明限制，不要开始抓取。',
            skill_id="manipulation.pick_object",
            tool_name="pick_object", category="manipulation", implementation_mode="hardware",
            name="腕部视觉抓取",
            description="单独抓起物体并保持夹持。腕部 RGB 闭环，支持 target_query、bbox_norm 或 point_norm，"
                        "无需相机外参或放置工具。试运行用 dry_run=true，等待结果用 wait=true。",
            required_resources=[HardwareResource.ARM_MOTION, HardwareResource.GRIPPER],
            required_hardware=["arm", "gripper", "camera"],
            preconditions=["safety_ready", "gripper_empty"], expected_postconditions=["holding_object"],
            safety_level=SafetyLevel.MEDIUM_RISK, side_effect_level=SideEffectLevel.PHYSICAL_STATE_CHANGE,
            cancellable=True, concurrent_allowed=False, tags=["manipulation", "grasp"],
            timeout_sec=135.,  # Includes the maximum episode, verification and tracker shutdown.
        )

    async def check_preconditions(self, ctx: SkillContext, params: PickObjectInput) -> tuple[bool, str]:
        if not any(((params.target_query or "").strip(), params.bbox_norm, params.point_norm,
                    params.fg_points_norm, params.object_id)):
            return False, "需要提供抓取目标。"
        if not params.dry_run and ctx.world.snapshot().gripper_feedback.is_holding_detected:
            return False, "夹爪当前已夹持物体，禁止重复抓取。"
        return True, "OK"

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

    async def execute(self, ctx: SkillContext, params: PickObjectInput) -> SkillResult:
        start = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"
        c = self.config
        source = StereoCameraFrameSource(
            self.calibration.camera, crop_zoom=c.crop_zoom, crop_y_bias=c.crop_y_bias,
            rotate_180=c.rotate_180, require_live=not ctx.robot.is_simulation,
        )

        def failure(code: SkillErrorCode, message: str) -> SkillResult:
            self._last_status, self._last_error = "error", message
            return SkillResult(ok=False, error_code=code, message=message, started_at=start)

        try:
            backend = self.backends.get(params.backend or c.backend)
            if backend is None:
                return failure(SkillErrorCode.INVALID_PARAMS, "未注册的抓取后端。")
            obj = ctx.world.snapshot().find_object(params.object_id) if params.object_id else None
            label = (params.target_query or "").strip() or (obj.label if obj else None)
            target = GraspTarget(
                bbox_norm=params.bbox_norm, point_norm=params.point_norm,
                fg_points_norm=params.fg_points_norm, bg_points_norm=params.bg_points_norm,
                label=label, object_id=params.object_id,
            )
            use_detector = not (target.bbox_norm or target.point_norm or target.fg_points_norm)
            defer_detect = use_detector and params.move_to_obs_first and not params.dry_run
            if defer_detect:
                if not target.label or self.detector is None:
                    return failure(SkillErrorCode.OBJECT_NOT_FOUND, "无法定位抓取目标，请提供目标描述或在腕部画面中指定点或框。")
            else:
                if use_detector and not await self._detect(source, target):
                    return failure(SkillErrorCode.OBJECT_NOT_FOUND, "未能唯一定位目标，请在腕部画面中指定点或框。")
                target.validate_prompt()
            torque, _ = resolve_gripper_torque_limit_nm(
                ctx.robot.transport_config(), grip_force=params.grip_force or c.default_grip_force,
                max_torque_nm=params.max_torque_nm, clamp_to_safe=False,
            )
            req = GraspRequest(
                target=target, move_to_obs_first=params.move_to_obs_first, dry_run=params.dry_run,
                speed_scale=params.speed_scale or c.default_speed_scale, max_torque_nm=torque,
                trip_torque_nm=c.trip_torque_nm, lift_height_m=params.lift_height_m or c.default_lift_height_m,
                timeout_sec=params.timeout_sec or c.default_timeout_sec, post_action=params.post_action,
                task_id=ctx.task_id,
            )
            io = GuardedRobotGraspIO(
                ctx, source, lambda: getattr(backend, "jaw", None), max_torque_nm=torque, dry_run=params.dry_run,
            )
            if defer_detect:
                # Detect only after the wrist camera reaches the observation pose.
                loop = asyncio.get_running_loop()

                def refresh() -> bool:
                    pending = asyncio.run_coroutine_threadsafe(self._detect(source, req.target), loop)
                    deadline = time.monotonic() + req.timeout_sec
                    while not pending.done():
                        if ctx.cancel_event.wait(.02) or time.monotonic() >= deadline:
                            pending.cancel()
                            return False
                    return pending.result()

                io.refresh_target = refresh
            worker = asyncio.create_task(asyncio.to_thread(backend.execute, req, io, ctx.cancel_event))
            try:
                outcome = await asyncio.shield(worker)
            except asyncio.CancelledError:
                # A cancelled to_thread await does not stop the underlying thread.
                ctx.cancel_event.set()
                await worker
                raise
            action_end = time.monotonic()
            mode = params.post_verify_mode or c.post_verify_mode
            if (outcome.ok and not req.dry_run and mode == "proprioception_plus_vision"
                    and self.vision_verifier is not None):
                packet = await asyncio.to_thread(source.read_bgr_raw)
                if packet is not None and packet[1] < action_end:
                    packet = await asyncio.to_thread(source.read_bgr_raw)
                if (packet is not None and packet[1] >= action_end
                        and 0 <= time.monotonic() - packet[1] <= c.max_frame_age_sec):
                    prompt = f"夹爪是否已经夹住并抬起{label or '目标物体'}？"
                    verdict = await self.vision_verifier(packet[0], prompt, None)
                    if verdict and verdict.get("verified", verdict.get("passed")) is False:
                        outcome.ok = outcome.reported_held = False
                        outcome.error_code = "GRASP_EMPTY"
                        outcome.message = "抬升后视觉核验未确认夹持。"
                        outcome.termination_reason = "vision_verification_failed"
            if outcome.ok and not req.dry_run:
                # B601 feedback is cached between controller ticks. Allow a newer sample to
                # arrive before the executor obtains its own independent post-action observation.
                while time.monotonic() - action_end < c.max_telemetry_age_ms / 1000:
                    feedback = await asyncio.to_thread(ctx.robot.read_gripper_feedback)
                    if ctx.cancel_event.is_set() or feedback.sampled_at >= action_end:
                        break
                    await asyncio.sleep(.005)
            output = PickObjectOutput(
                object_id=params.object_id, target_label=label, backend_used=outcome.backend_used,
                termination_reason=outcome.termination_reason, steps_executed=outcome.steps_executed,
                reported_held=outcome.reported_held, final_jaw_mm=outcome.final_jaw_mm,
                final_tau7_nm=outcome.final_tau7_nm, lift_delta_m=outcome.lift_delta_m,
                trace_dir=outcome.trace_dir,
            )
            code = SkillErrorCode.__members__.get(outcome.error_code, SkillErrorCode.INTERNAL_ERROR)
            if not outcome.ok and code == SkillErrorCode.OK:
                code = SkillErrorCode.INTERNAL_ERROR
            self._last_status = "success" if outcome.ok else "error"
            self._last_error = "" if outcome.ok else outcome.message
            # Only a caller-requested dry run may bypass post-action sensor verification.
            metadata = dict(outcome.metadata)
            metadata["dry_run"] = params.dry_run
            return SkillResult(
                ok=outcome.ok, error_code=code, message=outcome.message or outcome.termination_reason,
                started_at=start, finished_at=action_end, first_motion_at=outcome.first_motion_at,
                output=output.model_dump(), metadata=metadata,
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

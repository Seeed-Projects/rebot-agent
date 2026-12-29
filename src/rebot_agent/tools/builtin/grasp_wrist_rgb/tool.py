"""Calibrated wrist RGB multi-view / active-stereo visual grasp skill (`manipulation.grasp_wrist_rgb`)."""

from __future__ import annotations

import asyncio
import inspect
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
    backend_used: str = "calibrated_rgb"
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
                "使用已标定腕部 RGB 相机通过多视角主动双目几何定位抓起单个目标并保持时，调用 "
                "grasp_wrist_rgb(target_query=物体描述, wait=true)（需腕部相机完成 eye_in_hand 手眼标定；"
                "同时装配已标定全局 RGB 时可自动协同导引）。"
                "用户要求试运行或仅推理时必须传 dry_run=true，禁止追加实抓。"
                "若用户还要求放置而没有放置工具，先说明限制，不要开始抓取。"
            ),
            skill_id="manipulation.grasp_wrist_rgb",
            tool_name="grasp_wrist_rgb",
            category="manipulation",
            implementation_mode="hardware",
            name="腕部 RGB 多视角几何抓取",
            description=(
                "使用已完成 eye_in_hand 手眼标定的腕部 RGB 相机（支持单腕部多角度主动双目或与已标定全局 RGB 协同）"
                "测量物体 3D 位置与高度并安全抓取保持，支持 target_query、bbox_norm 或 point_norm。"
                "试运行用 dry_run=true，等待结果用 wait=true。"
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
            timeout_sec=135.0,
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

    def _read_fresh_wrist_bgr(self, wrist_src: Any | None) -> tuple[Any, float] | None:
        if wrist_src is not None and hasattr(wrist_src, "read_rgb"):
            pkt = wrist_src.read_rgb(timeout_s=0.35)
            if pkt is not None and pkt.rgb_bgr is not None and pkt.rgb_bgr.size > 0:
                return pkt.rgb_bgr, float(pkt.captured_at or time.monotonic())
        cam = getattr(self.calibration, "camera", None)
        if cam is not None and hasattr(cam, "capture_frames"):
            left, _, _ = cam.capture_frames()
            if left is not None and left.size > 0:
                return left, time.monotonic()
        return None

    async def execute(self, ctx: SkillContext, params: WristRgbGraspInput) -> SkillResult:
        start = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"
        c = self.config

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

            exec_params = inspect.signature(backend.execute).parameters
            if "detect_fn" in exec_params:
                outcome = await run_cancellable_worker(
                    lambda: backend.execute(req, cal_io, ctx.cancel_event, detect_fn=_detect_sync),
                    cancel_event=ctx.cancel_event,
                )
            else:
                outcome = await run_cancellable_worker(
                    lambda: backend.execute(req, cal_io, ctx.cancel_event),
                    cancel_event=ctx.cancel_event,
                )

            action_end = time.monotonic()
            mode = params.post_verify_mode or c.post_verify_mode
            if (
                outcome.ok
                and not req.dry_run
                and mode == "proprioception_plus_vision"
                and self.vision_verifier is not None
            ):
                packet = await asyncio.to_thread(self._read_fresh_wrist_bgr, wrist_src)
                if packet is not None and packet[1] < action_end:
                    packet = await asyncio.to_thread(self._read_fresh_wrist_bgr, wrist_src)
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

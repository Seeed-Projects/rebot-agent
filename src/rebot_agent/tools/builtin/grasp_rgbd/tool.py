"""Hardware-only RGB-D depth 3D visual grasp skill (Phase 1 extensible foundation).

Routes all physical arm/gripper motions strictly through SafetySupervisor via
GuardedRgbdGraspIO, enforces depth-camera and hand-eye calibration gating, and fails
closed when no concrete Phase 2 RGB-D grasp backend is registered.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.core.config import RgbdGraspConfig
from rebot_agent.manipulation import (
    GraspBackendRegistry,
    GraspTarget,
    GuardedRgbdGraspIO,
    RgbdCameraSource,
    RgbdGraspRequest,
)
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


class RgbdGraspInput(BaseModel):
    target_query: str | None = Field(
        default=None, description="目标文本描述，如 '白色水杯'（供 RGB-D 感知/抓取后端定位目标）。"
    )
    bbox_norm: list[float] | None = Field(
        default=None, min_length=4, max_length=4, description="可选归一化目标边界框 [x1, y1, x2, y2]（0~1）。"
    )
    point_norm: list[float] | None = Field(
        default=None, min_length=2, max_length=2, description="可选归一化目标点 [u, v]（0~1）。"
    )
    fg_points_norm: list[list[float]] = Field(default_factory=list, description="可选前景提示点列表。")
    bg_points_norm: list[list[float]] = Field(default_factory=list, description="可选背景提示点列表。")
    top_end_point_norm: list[float] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="可选细长物体朝上端（如离心管蓝盖）归一化点 [u, v]，锁定有向抓取朝向以便后续垂直插入时盖子朝上。",
    )
    grasp_along_axis_ratio: float = Field(
        default=0.0,
        ge=-0.42,
        le=0.42,
        description="沿长轴偏移抓点比例（-0.42~+0.42，如 0.25 靠近朝上端抓握）。",
    )
    object_id: str | None = Field(default=None, description="可选 WorldState 物体 ID（用于后置核验关联）。")
    target_pose_base: dict[str, Any] | None = Field(
        default=None,
        description="可选已解析的 base_link 目标 3D 位姿字典 {x, y, z, roll?, pitch?, yaw?}（单位 m / rad）。",
    )
    camera_id: str | None = Field(
        default=None,
        description="可选指定深度相机：auto（默认，双深度自动用全局粗定位+腕部悬停精修）| wrist（腕部深度）| global（全局深度）| 或具体 camera_id。",
    )
    grasp_mode: Literal["auto", "top_down", "side"] = Field(
        default="auto", description="期望抓取姿态策略：auto | top_down（俯抓）| side（侧抓）。"
    )
    move_to_obs_first: bool = Field(
        default=False,
        description="抓取定位前是否先移动到观察姿态（腕部为 look_desk，全局固定相机为 home）。",
    )
    refine_at_approach: bool | None = Field(
        default=None,
        description="腕部 eye_in_hand 到达预抓取悬停位后是否执行二次近距精修（全局相机自动忽略）。",
    )
    approach_offset_z_m: float | None = Field(default=None, ge=0.02, le=0.25)
    dry_run: bool = Field(default=False, description="仅计算抓取位姿不下发物理运动，用于安全联调。")
    speed_scale: float | None = Field(default=None, ge=0.05, le=1.0)
    grip_force: Literal["soft", "normal", "firm"] | None = None
    max_torque_nm: float | None = Field(default=None, ge=0.15, le=2.20)
    lift_height_m: float | None = Field(default=None, ge=0.02, le=0.25)
    timeout_sec: float | None = Field(default=None, ge=3.0, le=120.0)
    post_action: Literal["hold", "obs", "home"] = "hold"
    post_verify_mode: Literal["proprioception", "proprioception_plus_vision"] | None = None
    backend: str | None = None


class RgbdGraspOutput(BaseModel):
    object_id: str | None = None
    target_label: str | None = None
    backend_used: str = "rgbd_3d"
    mount_mode: str = "eye_to_hand"
    grasp_mode: str = "auto"
    termination_reason: str
    steps_executed: int = 0
    reported_held: bool = False
    final_jaw_mm: float = 0.0
    final_tau7_nm: float | None = None
    lift_delta_m: float | None = None
    grasp_pose_base: dict[str, Any] | None = None
    object_dimensions_m: list[float] | None = None
    object_height_m: float | None = None
    object_length_m: float | None = None
    grasp_offset_from_bottom_m: float | None = None
    upright_lower_overhang_m: float | None = None
    directed_axis: bool = False
    dual_rgbd_refined: bool = False
    coarse_camera_id: str | None = None
    refine_camera_id: str | None = None
    refine_delta_m: list[float] | None = None
    trace_dir: str | None = None


def _validate_target_pose_base(pose: dict[str, Any]) -> None:
    for axis in ("x", "y", "z"):
        if axis not in pose:
            raise ValueError(f"target_pose_base 缺少坐标轴 '{axis}'。")
        val = float(pose[axis])
        if not math.isfinite(val):
            raise ValueError(f"target_pose_base.{axis} 必须为有限数值。")


class RgbdGraspSkill(BaseSkill[RgbdGraspInput, RgbdGraspOutput]):
    input_model = RgbdGraspInput
    output_model = RgbdGraspOutput

    def __init__(
        self,
        calibration: Any,
        config: RgbdGraspConfig,
        backends: GraspBackendRegistry,
        *,
        camera_source: RgbdCameraSource | None = None,
        camera_source_resolver: Callable[[], RgbdCameraSource | None] | None = None,
        detector: Any = None,
        cameras: Any | None = None,
    ):
        super().__init__()
        self.calibration = calibration
        self.config = config
        self.backends = backends
        self.camera_source = camera_source
        self.camera_source_resolver = camera_source_resolver
        self.detector = detector
        self.cameras = cameras

    def _resolve_camera_pair(
        self,
        ctx: SkillContext,
        requested_camera: str | None = None,
        *,
        require_calibrated: bool = True,
    ) -> tuple[Any | None, Any | None, str, str]:
        """Resolve `(primary_source, refine_wrist_source, primary_camera_id, primary_mount_mode)`."""
        req_cam = (requested_camera or "").strip() or "auto"
        if self.cameras is not None and self.camera_source is None:
            prim_src, ref_src = self.cameras.resolve_rgbd_pair(
                req_cam,
                world=ctx.world,
                require_calibrated=require_calibrated,
            )
            if prim_src is None and require_calibrated:
                prim_src, ref_src = self.cameras.resolve_rgbd_pair(
                    req_cam,
                    world=ctx.world,
                    require_calibrated=False,
                )
            if prim_src is not None and prim_src.depth_adapter is not None:
                return (
                    prim_src.depth_adapter,
                    ref_src.depth_adapter if (ref_src is not None and ref_src.depth_adapter is not None) else None,
                    prim_src.camera_id,
                    prim_src.mount_mode,
                )
        fallback_src = self.camera_source or (
            self.camera_source_resolver() if self.camera_source_resolver is not None else None
        )
        fb_cid = (
            getattr(fallback_src, "camera_id", None)
            or (req_cam if req_cam.lower() not in ("", "auto", "wrist", "global") else self.config.camera_peripheral_id)
        )
        fb_mount = (
            getattr(fallback_src, "mount_mode", None)
            or (self.config.mount_mode if self.config.mount_mode != "auto" else "eye_to_hand")
        )
        return fallback_src, None, str(fb_cid), str(fb_mount)

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            guidance=(
                "使用已标定的 RGB-D 深度相机执行 3D 抓取时，调用 "
                "grasp_rgbd(target_query=物体描述, wait=true) 或传入 target_pose_base。"
                "须确认深度相机在线且对应手眼标定有效；用户要求试运行或仅推理时必须传 dry_run=true，禁止追加实抓。"
            ),
            skill_id="manipulation.grasp_rgbd",
            tool_name="grasp_rgbd",
            category="manipulation",
            implementation_mode="hardware",
            name="RGB-D 深度视觉抓取",
            description=(
                "基于 RGB-D 深度图像与已核验手眼标定计算目标 3D 抓取位姿并执行抓取，"
                "支持 target_query、bbox_norm、point_norm 或 target_pose_base。"
                "试运行用 dry_run=true，等待结果用 wait=true。"
            ),
            required_resources=[HardwareResource.ARM_MOTION, HardwareResource.GRIPPER],
            required_hardware=self.config.required_hardware(),
            preconditions=["safety_ready", "gripper_empty", "calibration_valid"],
            expected_postconditions=["holding_object"],
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.PHYSICAL_STATE_CHANGE,
            cancellable=True,
            concurrent_allowed=False,
            tags=["manipulation", "grasp", "rgbd"],
            timeout_sec=135.0,
        )

    async def check_preconditions(self, ctx: SkillContext, params: RgbdGraspInput) -> tuple[bool, str]:
        if not any(
            (
                (params.target_query or "").strip(),
                params.bbox_norm,
                params.point_norm,
                params.fg_points_norm,
                params.object_id,
                params.target_pose_base,
            )
        ):
            return False, "需要提供 RGB-D 抓取目标描述、画面提示或 target_pose_base。"
        ok_grip, grip_msg = check_grasp_gripper_empty(ctx, dry_run=params.dry_run)
        if not ok_grip:
            return False, grip_msg
        if self.config.require_calibration:
            _, _, active_cid, active_mount = self._resolve_camera_pair(
                ctx, params.camera_id, require_calibrated=True
            )
            expected_mount = (
                active_mount
                if (params.camera_id or self.config.mount_mode == "auto")
                else self.config.mount_mode
            )
            get_cal = getattr(ctx.world, "get_calibration", None)
            calib = (
                get_cal(camera_id=active_cid, mount_mode=expected_mount)
                if callable(get_cal)
                else ctx.world.calibration
            )
            if not calib.valid:
                return False, "相机-机械臂手眼标定无效或尚未完成，禁止执行 RGB-D 抓取。"
            if calib.hand_eye_mode and expected_mount != "auto" and calib.hand_eye_mode != expected_mount:
                return (
                    False,
                    f"当前仅完成 {calib.hand_eye_mode} 标定，与 RGB-D 安装模式 "
                    f"{expected_mount} 不匹配。",
                )
        return True, "OK"

    async def execute(self, ctx: SkillContext, params: RgbdGraspInput) -> SkillResult:
        start = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"
        c = self.config

        def failure(code: SkillErrorCode, message: str) -> SkillResult:
            self._last_status, self._last_error = "error", message
            return SkillResult(ok=False, error_code=code, message=message, started_at=start)

        try:
            backend_name = params.backend or c.backend
            backend = self.backends.get(backend_name)
            if backend is None:
                return failure(
                    SkillErrorCode.PRECONDITION_FAILED,
                    f"未注册 RGB-D 抓取后端 '{backend_name}'（当前为 Phase 1 预留接口，请接入具体 RGB-D 相机驱动与抓取算法后端后再执行）。",
                )

            if params.target_pose_base is not None:
                _validate_target_pose_base(params.target_pose_base)

            obj = ctx.world.snapshot().find_object(params.object_id) if params.object_id else None
            label = (params.target_query or "").strip() or (obj.label if obj else None)
            target = GraspTarget(
                bbox_norm=params.bbox_norm,
                point_norm=params.point_norm,
                fg_points_norm=params.fg_points_norm,
                bg_points_norm=params.bg_points_norm,
                top_end_point_norm=params.top_end_point_norm,
                grasp_along_axis_ratio=params.grasp_along_axis_ratio,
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
            req = RgbdGraspRequest(
                target=target,
                target_pose_base=dict(params.target_pose_base) if params.target_pose_base is not None else None,
                grasp_mode=params.grasp_mode,
                move_to_obs_first=params.move_to_obs_first,
                refine_at_approach=params.refine_at_approach,
                approach_offset_z_m=params.approach_offset_z_m or c.approach_offset_z_m,
                dry_run=params.dry_run,
                speed_scale=params.speed_scale or c.default_speed_scale,
                max_torque_nm=torque,
                lift_height_m=params.lift_height_m or c.default_lift_height_m,
                timeout_sec=params.timeout_sec or c.default_timeout_sec,
                post_action=params.post_action,
                task_id=ctx.task_id,
            )
            prim_src, refine_src, active_cid, active_mount = self._resolve_camera_pair(
                ctx, params.camera_id, require_calibrated=self.config.require_calibration
            )
            io = GuardedRgbdGraspIO(
                ctx,
                camera_source=prim_src,
                camera_source_resolver=self.camera_source_resolver if prim_src is None else None,
                camera_id=active_cid,
                mount_mode=active_mount,
                refine_camera_source=refine_src,
                refine_camera_id=getattr(refine_src, "camera_id", None) if refine_src is not None else None,
                refine_mount_mode="eye_in_hand" if refine_src is not None else None,
                max_torque_nm=torque,
                dry_run=params.dry_run,
            )
            outcome = await run_cancellable_worker(
                backend.execute, req, io, ctx.cancel_event, cancel_event=ctx.cancel_event
            )
            action_end = time.monotonic()
            if outcome.ok and not req.dry_run:
                await wait_fresh_gripper_telemetry(
                    ctx, action_end=action_end, max_age_ms=c.max_telemetry_age_ms
                )
            meta_out = outcome.metadata or {}
            output = RgbdGraspOutput(
                object_id=params.object_id,
                target_label=label,
                backend_used=outcome.backend_used or backend_name,
                mount_mode=str(meta_out.get("mount_mode") or active_mount),
                grasp_mode=params.grasp_mode,
                termination_reason=outcome.termination_reason,
                steps_executed=outcome.steps_executed,
                reported_held=outcome.reported_held,
                final_jaw_mm=outcome.final_jaw_mm,
                final_tau7_nm=outcome.final_tau7_nm,
                lift_delta_m=outcome.lift_delta_m,
                grasp_pose_base=meta_out.get("grasp_pose_base"),
                object_dimensions_m=meta_out.get("object_dimensions_m"),
                object_height_m=meta_out.get("object_height_m"),
                object_length_m=meta_out.get("object_length_m"),
                grasp_offset_from_bottom_m=meta_out.get("grasp_offset_from_bottom_m"),
                upright_lower_overhang_m=meta_out.get("upright_lower_overhang_m"),
                directed_axis=bool(meta_out.get("directed_axis", False)),
                dual_rgbd_refined=bool(meta_out.get("dual_rgbd_refined", False)),
                coarse_camera_id=meta_out.get("camera_id") or active_cid,
                refine_camera_id=meta_out.get("refine_camera_id"),
                refine_delta_m=meta_out.get("refine_delta_m"),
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

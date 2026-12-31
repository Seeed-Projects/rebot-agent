"""Unified task-oriented visual object grasp skill (`manipulation.grasp_object` -> MCP `grasp_object`).

Automatically routes across all calibrated camera topologies via live `camera_topology`:
- Priority 1 (`mode="auto"` when calibrated RGB-D is available, or explicit `mode="rgbd"`):
  `Rgbd3DGraspBackend` (supports wrist eye-in-hand D405, global eye-to-hand RGB-D, and dual RGB-D coarse-to-fine).
- Priority 2 (`mode="auto"` when no calibrated RGB-D is available, or explicit `mode="rgb"`):
  `CalibratedRgbGraspBackend` (supports calibrated dual RGB and single calibrated wrist RGB active stereo).

Every arm/gripper motion passes strictly through `SafetySupervisor.execute_guarded_motion()`
(Hard Invariant #2) with independent post-action `holding_object` sensor verification.
"""

from __future__ import annotations

import asyncio
import inspect
import math
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.core.config import GraspConfig
from rebot_agent.manipulation import (
    GraspBackendRegistry,
    GraspRequest,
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


class GraspObjectInput(BaseModel):
    target_query: str | None = Field(
        default=None, description="目标文本描述，如 '红色木块'、'白色水杯'。"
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
        description="可选已解析的 base_link 目标 3D 位姿字典 {x, y, z, roll?, pitch?, yaw?}（单位 m / rad，可承接 vision_localize_rgbd 输出）。",
    )
    mode: Literal["auto", "rgbd", "rgb"] = Field(
        default="auto",
        description=(
            "抓取传感模式：auto（默认，按当前摄像头拓扑自动选择：优先已标定 RGB-D，其次已标定纯 RGB 多视角几何抓取）"
            "| rgbd（强制 RGB-D 深度抓取）| rgb（强制已标定纯 RGB 腕部多视角抓取）。"
        ),
    )
    camera_id: str | None = Field(
        default=None,
        description="可选指定相机：auto（默认）| wrist | global | 或具体 camera_id。",
    )
    grasp_mode: Literal["auto", "top_down", "oblique", "side", "pose_6dof"] = Field(
        default="auto",
        description=(
            "期望抓取姿态策略：auto（默认三级快路径：简单木块直接垂直俯抓零降速；遇障碍/倾斜自动升至 6-DoF 斜抓/侧抓）"
            "| top_down（俯抓）| oblique（6-DoF 斜抓，需已标定 RGB-D）| side（6-DoF 侧抓，需已标定 RGB-D）"
            "| pose_6dof（按显式 6-DoF target_pose_base 执行，需已标定 RGB-D）。"
        ),
    )
    approach_hint: Literal["auto", "top", "front", "left", "right", "oblique", "side"] = Field(
        default="auto",
        description="可选 6-DoF 进给方向偏好（auto | top | front | left | right | oblique | side），仅 RGB-D 6-DoF 有效。",
    )
    approach_distance_m: float | None = Field(
        default=None, ge=0.02, le=0.22, description="可选沿抓取进给轴的预抓取回退距离（米，默认复用 approach_offset_z_m）。"
    )
    min_pitch_deg: float | None = Field(default=None, ge=0.0, le=90.0, description="可选 6-DoF 抓取最小俯仰角（度，0°=水平侧抓）。")
    max_pitch_deg: float | None = Field(default=None, ge=0.0, le=90.0, description="可选 6-DoF 抓取最大俯仰角（度，90°=垂直俯抓）。")
    enable_multiview_scan: bool = Field(
        default=False,
        description="腕部 RGB-D 是否主动补拍 1–2 个斜视角融合点云（默认 false，仅严重侧面遮挡时按需开启）。",
    )
    place_target_hint: dict[str, Any] | None = Field(
        default=None,
        description="可选下游放置目标提示 {x, y, z, placement_mode?, surface_normal_base?}，用于在抓点阶段联合筛除导致放不下去的抓姿。",
    )
    move_to_obs_first: bool = Field(
        default=False,
        description="抓取定位前是否先移动到观察姿态（腕部为 look_desk，全局固定相机为 home）。",
    )
    refine_at_approach: bool | None = Field(
        default=None,
        description="RGB-D 到达预抓取悬停位后是否执行近距精修。",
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


class GraspObjectOutput(BaseModel):
    object_id: str | None = None
    target_label: str | None = None
    mode_used: str = "rgb"
    backend_used: str = "calibrated_rgb"
    mount_mode: str = "eye_in_hand"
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
    is_6dof_grasp: bool = False
    grasp_strategy: str | None = None
    grasp_pitch_deg: float | None = None
    approach_axis_base: list[float] | None = None
    held_object_frame: dict[str, Any] | None = None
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


class GraspObjectSkill(BaseSkill[GraspObjectInput, GraspObjectOutput]):
    input_model = GraspObjectInput
    output_model = GraspObjectOutput

    def __init__(
        self,
        calibration: Any,
        config: GraspConfig,
        backends: GraspBackendRegistry,
        *,
        camera_source: RgbdCameraSource | None = None,
        camera_source_resolver: Callable[[], RgbdCameraSource | None] | None = None,
        detector: Any = None,
        vision_verifier: Callable[[Any, str, Any | None], Awaitable[dict[str, Any] | None]] | None = None,
        cameras: Any | None = None,
    ):
        super().__init__()
        self.calibration = calibration
        self.config = config
        self.backends = backends
        self.camera_source = camera_source
        self.camera_source_resolver = camera_source_resolver
        self.detector = detector
        self.vision_verifier = vision_verifier
        self.cameras = cameras

    def build_manifest(self) -> SkillManifest:
        req_hw = (
            self.config.rgbd.required_hardware()
            if (self.config.wrist_rgb_enabled is False and self.config.is_rgbd_enabled())
            else ["arm", "gripper", "camera"]
        )
        return SkillManifest(
            guidance=(
                "抓取桌面目标物体并保持夹持时统一调用 `grasp_object(target_query=物体描述, wait=true)`"
                "（可传 `bbox_norm`/`point_norm` 或上游 `vision_localize_rgbd` 输出的 `target_pose_base`）。"
                "`mode='auto'`（默认）会自动按当前已标定摄像头拓扑路由：优先 RGB-D 深度 3D 抓取，无深度相机时自动走已标定纯 RGB 多视角几何抓取。"
                "用户要求试运行或仅推理时必须传 `dry_run=true`，禁止追加实抓。"
            ),
            skill_id="manipulation.grasp_object",
            tool_name="grasp_object",
            category="manipulation",
            implementation_mode="hardware",
            name="通用视觉抓取（自动适配 RGB-D / 纯 RGB）",
            description=(
                "统一的目标抓取工具，按当前摄像头拓扑自动路由后端：已标定 RGB-D 拓扑走深度点云 3D 抓取（含双深度悬停精修与细长物定向抓握），"
                "纯 RGB 拓扑（全局+腕部双 RGB 或仅腕部 RGB，需完成手眼标定）走多视角主动双目几何测距抓取。"
                "支持 target_query、bbox_norm、point_norm 或 target_pose_base，试运行传 dry_run=true。"
            ),
            required_resources=[HardwareResource.ARM_MOTION, HardwareResource.GRIPPER],
            required_hardware=req_hw,
            preconditions=["safety_ready", "gripper_empty"],
            expected_postconditions=["holding_object"],
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.PHYSICAL_STATE_CHANGE,
            cancellable=True,
            concurrent_allowed=False,
            tags=["manipulation", "grasp", "rgbd", "rgb"],
            timeout_sec=135.0,
        )

    def _resolve_rgbd_camera_pair(
        self,
        ctx: SkillContext,
        requested_camera: str | None = None,
        *,
        require_calibrated: bool = True,
    ) -> tuple[Any | None, Any | None, str, str]:
        req_cam = (requested_camera or "").strip() or "auto"
        rgbd_cfg = self.config.rgbd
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
            or (req_cam if req_cam.lower() not in ("", "auto", "wrist", "global") else rgbd_cfg.camera_peripheral_id)
        )
        fb_mount = (
            getattr(fallback_src, "mount_mode", None)
            or (rgbd_cfg.mount_mode if rgbd_cfg.mount_mode != "auto" else "eye_to_hand")
        )
        return fallback_src, None, str(fb_cid), str(fb_mount)

    def _check_rgbd_ready(
        self,
        ctx: SkillContext,
        requested_camera: str | None,
    ) -> tuple[bool, str, Any | None, Any | None, str, str]:
        rgbd_cfg = self.config.rgbd
        if not self.config.is_rgbd_enabled() and self.camera_source is None:
            return False, "当前配置未启用 RGB-D 抓取（grasp.rgbd.enabled=false）。", None, None, "", ""

        if self.camera_source is None:
            hw = ctx.world.snapshot().hardware_profile
            if hw is not None and "depth_camera" not in (hw.available_capabilities or []):
                return False, "当前未装配或在线的 RGB-D 深度相机。", None, None, "", ""

        prim_src, ref_src, active_cid, active_mount = self._resolve_rgbd_camera_pair(
            ctx, requested_camera, require_calibrated=rgbd_cfg.require_calibration
        )

        if rgbd_cfg.require_calibration:
            expected_mount = (
                active_mount
                if (requested_camera or rgbd_cfg.mount_mode == "auto")
                else rgbd_cfg.mount_mode
            )
            get_cal = getattr(ctx.world, "get_calibration", None)
            calib = (
                get_cal(camera_id=active_cid, mount_mode=expected_mount)
                if callable(get_cal)
                else ctx.world.calibration
            )
            if not calib.valid:
                return False, "深度相机-机械臂手眼标定无效或尚未完成，禁止执行 RGB-D 抓取。", prim_src, ref_src, active_cid, active_mount
            if calib.hand_eye_mode and expected_mount != "auto" and calib.hand_eye_mode != expected_mount:
                return (
                    False,
                    f"当前仅完成 {calib.hand_eye_mode} 标定，与 RGB-D 安装模式 {expected_mount} 不匹配。",
                    prim_src,
                    ref_src,
                    active_cid,
                    active_mount,
                )
        return True, "OK", prim_src, ref_src, active_cid, active_mount

    def _resolve_execution_mode(
        self,
        ctx: SkillContext,
        params: GraspObjectInput,
    ) -> tuple[Literal["rgbd", "rgb"], str]:
        """Choose `'rgbd'` or `'rgb'` mode (and optional rejection reason if forced mode unavailable)."""
        if params.backend:
            b_low = params.backend.strip().lower()
            if b_low == self.config.rgbd.backend.lower() or "rgbd" in b_low:
                return "rgbd", ""
            if b_low == self.config.backend.lower() or "rgb" in b_low:
                return "rgb", ""
            # Explicit custom/unregistered backend name: respect mode hint (default rgbd if enabled else rgb)
            return ("rgbd" if (params.mode == "rgbd" or (params.mode == "auto" and self.config.is_rgbd_enabled())) else "rgb"), ""

        if params.mode == "rgbd":
            return "rgbd", ""
        if params.mode == "rgb":
            if params.grasp_mode in ("oblique", "side", "pose_6dof"):
                return (
                    "rgb",
                    f"grasp_mode='{params.grasp_mode}' 复杂 6-DoF 斜抓/侧抓需要已标定 RGB-D 深度相机（推荐双 RGB-D 或腕部 RGB-D + 全局 RGB），不支持纯 RGB 拓扑。",
                )
            return "rgb", ""

        # Explicit 6-DoF modes require calibrated RGB-D (honest capability gating)
        if params.grasp_mode in ("oblique", "side", "pose_6dof"):
            rgbd_ok, rgbd_reason, _, _, _, _ = self._check_rgbd_ready(ctx, params.camera_id)
            if rgbd_ok:
                return "rgbd", ""
            return (
                "rgbd",
                rgbd_reason
                or f"grasp_mode='{params.grasp_mode}' 复杂 6-DoF 抓取需要已标定 RGB-D 深度相机（推荐双 RGB-D 或腕部 RGB-D + 全局 RGB）。",
            )

        # mode == "auto": if RGB-D target_pose_base or top_end_point_norm is passed, prefer RGB-D
        rgbd_ok, rgbd_reason, _, _, _, _ = self._check_rgbd_ready(ctx, params.camera_id)
        allow_rgb = self.config.wrist_rgb_enabled is not False
        has_wrist = True
        hw = ctx.world.snapshot().hardware_profile
        if hw is not None:
            has_wrist = "wrist_camera" in (hw.available_capabilities or []) or "wrist_rgb_camera" in (
                hw.available_capabilities or []
            )
            if "depth_camera" not in (hw.available_capabilities or []) and self.camera_source is None:
                rgbd_ok = False

        # Respect preferred_strategy / strategy_priority when both could be enabled
        pref = str(self.config.preferred_strategy or "auto").strip().lower()
        prefer_rgb = pref in ("rgb", "calibrated_rgb")
        if prefer_rgb and allow_rgb and has_wrist:
            return "rgb", ""
        if rgbd_ok:
            return "rgbd", ""
        if allow_rgb and has_wrist:
            return "rgb", ""
        # Neither RGB-D ready nor wrist RGB fallback allowed -> report exact RGB-D reason if RGB-D was enabled
        if self.config.is_rgbd_enabled():
            return "rgbd", rgbd_reason
        return "rgb", "当前未检测到可用的已标定腕部 RGB 或 RGB-D 深度相机。"

    async def check_preconditions(self, ctx: SkillContext, params: GraspObjectInput) -> tuple[bool, str]:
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
            return False, "需要提供抓取目标描述、画面提示或 target_pose_base。"
        ok_grip, grip_msg = check_grasp_gripper_empty(ctx, dry_run=params.dry_run)
        if not ok_grip:
            return False, grip_msg

        chosen_mode, reason = self._resolve_execution_mode(ctx, params)
        if chosen_mode == "rgbd":
            if params.backend and self.backends.get(params.backend) is None:
                # Let execute() return exact PRECONDITION_FAILED message for unregistered backend
                return True, "OK"
            rgbd_ok, rgbd_msg, _, _, _, _ = self._check_rgbd_ready(ctx, params.camera_id)
            if not rgbd_ok:
                return False, rgbd_msg
        elif reason:
            return False, reason
        return True, "OK"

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

    async def execute(self, ctx: SkillContext, params: GraspObjectInput) -> SkillResult:
        start = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

        def failure(code: SkillErrorCode, message: str) -> SkillResult:
            self._last_status, self._last_error = "error", message
            return SkillResult(ok=False, error_code=code, message=message, started_at=start)

        try:
            chosen_mode, mode_err = self._resolve_execution_mode(ctx, params)
            if mode_err and not params.backend:
                return failure(SkillErrorCode.PRECONDITION_FAILED, mode_err)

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

            if chosen_mode == "rgbd":
                c_rgbd = self.config.rgbd
                backend_name = params.backend or c_rgbd.backend
                backend = self.backends.get(backend_name)
                if backend is None:
                    return failure(
                        SkillErrorCode.PRECONDITION_FAILED,
                        f"未注册 RGB-D 抓取后端 '{backend_name}'。",
                    )
                torque = resolve_grasp_torque_nm(
                    ctx,
                    grip_force=params.grip_force,
                    max_torque_nm=params.max_torque_nm,
                    default_grip_force=c_rgbd.default_grip_force,
                )
                req = RgbdGraspRequest(
                    target=target,
                    target_pose_base=dict(params.target_pose_base) if params.target_pose_base is not None else None,
                    grasp_mode=params.grasp_mode,
                    approach_hint=params.approach_hint,
                    approach_distance_m=params.approach_distance_m,
                    min_pitch_deg=params.min_pitch_deg,
                    max_pitch_deg=params.max_pitch_deg,
                    enable_multiview_scan=params.enable_multiview_scan,
                    place_target_hint=dict(params.place_target_hint) if params.place_target_hint is not None else None,
                    move_to_obs_first=params.move_to_obs_first,
                    refine_at_approach=params.refine_at_approach,
                    approach_offset_z_m=params.approach_offset_z_m or c_rgbd.approach_offset_z_m,
                    dry_run=params.dry_run,
                    speed_scale=params.speed_scale or c_rgbd.default_speed_scale,
                    max_torque_nm=torque,
                    lift_height_m=params.lift_height_m or c_rgbd.default_lift_height_m,
                    timeout_sec=params.timeout_sec or c_rgbd.default_timeout_sec,
                    post_action=params.post_action,
                    task_id=ctx.task_id,
                )
                prim_src, refine_src, active_cid, active_mount = self._resolve_rgbd_camera_pair(
                    ctx, params.camera_id, require_calibrated=c_rgbd.require_calibration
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
                        ctx, action_end=action_end, max_age_ms=c_rgbd.max_telemetry_age_ms
                    )
                meta_out = outcome.metadata or {}
                output = GraspObjectOutput(
                    object_id=params.object_id,
                    target_label=label,
                    mode_used="rgbd",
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
                    is_6dof_grasp=bool(meta_out.get("is_6dof_grasp", False)),
                    grasp_strategy=meta_out.get("grasp_strategy"),
                    grasp_pitch_deg=meta_out.get("grasp_pitch_deg"),
                    approach_axis_base=meta_out.get("approach_axis_base"),
                    held_object_frame=meta_out.get("held_object_frame"),
                    dual_rgbd_refined=bool(meta_out.get("dual_rgbd_refined", False)),
                    coarse_camera_id=meta_out.get("camera_id") or active_cid,
                    refine_camera_id=meta_out.get("refine_camera_id"),
                    refine_delta_m=meta_out.get("refine_delta_m"),
                    trace_dir=outcome.trace_dir,
                )
            else:
                # Calibrated RGB multi-view / active-stereo grasp branch
                c = self.config
                backend_name = params.backend or c.backend
                backend = self.backends.get(backend_name)
                if backend is None:
                    return failure(SkillErrorCode.PRECONDITION_FAILED, f"未注册 RGB 抓取后端 '{backend_name}'。")
                torque = resolve_grasp_torque_nm(
                    ctx,
                    grip_force=params.grip_force,
                    max_torque_nm=params.max_torque_nm,
                    default_grip_force=c.default_grip_force,
                )
                req_rgb = GraspRequest(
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
                    self.cameras.resolve_camera("wrist", purpose="grasp_rgb")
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
                        deadline = time.monotonic() + min(20.0, req_rgb.timeout_sec)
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
                        lambda: backend.execute(req_rgb, cal_io, ctx.cancel_event, detect_fn=_detect_sync),
                        cancel_event=ctx.cancel_event,
                    )
                else:
                    outcome = await run_cancellable_worker(
                        lambda: backend.execute(req_rgb, cal_io, ctx.cancel_event),
                        cancel_event=ctx.cancel_event,
                    )

                action_end = time.monotonic()
                verify_mode = params.post_verify_mode or c.post_verify_mode
                if (
                    outcome.ok
                    and not req_rgb.dry_run
                    and verify_mode == "proprioception_plus_vision"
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
                if outcome.ok and not req_rgb.dry_run:
                    await wait_fresh_gripper_telemetry(
                        ctx, action_end=action_end, max_age_ms=c.max_telemetry_age_ms
                    )
                meta_out = outcome.metadata or {}
                output = GraspObjectOutput(
                    object_id=params.object_id,
                    target_label=label,
                    mode_used="rgb",
                    backend_used=outcome.backend_used or backend_name,
                    mount_mode="eye_in_hand",
                    grasp_mode=params.grasp_mode,
                    termination_reason=outcome.termination_reason,
                    steps_executed=outcome.steps_executed,
                    reported_held=outcome.reported_held,
                    final_jaw_mm=outcome.final_jaw_mm,
                    final_tau7_nm=outcome.final_tau7_nm,
                    lift_delta_m=outcome.lift_delta_m,
                    grasp_pose_base=meta_out.get("grasp_pose_base"),
                    object_height_m=meta_out.get("estimated_surface_z_m"),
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

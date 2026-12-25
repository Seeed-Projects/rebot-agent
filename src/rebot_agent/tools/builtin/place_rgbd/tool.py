"""RGB-D 3D visual placement skill (`manipulation.place_rgbd` -> MCP `place_rgbd`).

Places a currently held object smoothly onto (`on_top`) or inside (`inside`) a specified box,
container, or workspace zone using metric RGB-D 3D coordinates and SafetySupervisor gating.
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
    RgbdPlaceRequest,
)
from rebot_agent.manipulation.shared import (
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


class PlaceRgbdInput(BaseModel):
    target_query: str | None = Field(
        default=None,
        description="目标放置位置/盒子描述，如 '白色盒子'、'蓝色收纳盒'（供 RGB-D 实时定位）。",
    )
    bbox_norm: list[float] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description="可选归一化目标盒子边界框 [x1, y1, x2, y2]（0~1）。",
    )
    point_norm: list[float] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="可选归一化目标点 [u, v]（0~1）。",
    )
    fg_points_norm: list[list[float]] = Field(default_factory=list, description="可选前景提示点列表。")
    target_pose_base: dict[str, Any] | None = Field(
        default=None,
        description=(
            "可选预先定位好的盒子顶面 base_link 3D 坐标 {x, y, z, roll?, pitch?, yaw?}（单位 m / rad）。"
            "腕部相机推荐空爪时先调 vision_localize_3d 定位盒子，再通过此字段或 $ref 传入，彻底规避抓物遮挡。"
        ),
    )
    camera_id: str | None = Field(
        default=None,
        description="可选指定深度相机：auto（默认，双深度优先全局防持物遮挡）| wrist | global | 或具体 camera_id。",
    )
    target_zone: str | None = Field(
        default=None,
        description="可选桌面命名区域 ID（如 left_storage / stationery_zone）。",
    )
    placement_mode: Literal["on_top", "inside", "insert_vertical", "stand_upright"] = Field(
        default="on_top",
        description=(
            "放置方式：on_top（平放在盒子/物体顶面，默认）| inside（放入开口容器内部）| "
            "insert_vertical（自动高空翻腕至水平侧握 pitch=0°，将横抓的离心管/笔等细长物体垂直插入孔位，松爪后水平后撤）| "
            "stand_upright（自动翻腕至 pitch=0°，将横抓物体竖直立放在桌面/盒面上，松爪后水平后撤）。"
        ),
    )
    object_height_m: float = Field(
        default=0.04,
        ge=0.005,
        le=0.25,
        description="当前所夹物体的高度（米，默认 0.04m，可由上游 vision_localize_3d / grasp_rgbd 透传）。",
    )
    object_length_m: float | None = Field(
        default=None,
        ge=0.015,
        le=0.35,
        description="细长物体竖直放置/插孔时的实际全长（米，如 50mL 离心管约 0.115m，可由 vision_localize_3d.length_m 透传）。",
    )
    grasp_offset_from_bottom_m: float | None = Field(
        default=None,
        ge=0.0,
        le=0.25,
        description="平放时夹爪指尖到底面的垂直距离（米）；留空时默认取 object_height_m / 2。",
    )
    upright_lower_overhang_m: float | None = Field(
        default=None,
        ge=0.005,
        le=0.30,
        description=(
            "竖直放置/插孔（insert_vertical / stand_upright）时，指尖中心向下的悬垂管长（米）。"
            "可由 vision_localize_3d.upright_lower_overhang_m 透传；留空则取 object_length_m / 2。"
        ),
    )
    insert_depth_m: float = Field(
        default=0.025,
        ge=0.0,
        le=0.15,
        description="insert_vertical 模式下管底伸入孔口下方的垂直插入深度（米，默认 0.025m，稳入漏斗口并保持 J4 充裕余量）。",
    )
    flip_vertical_end: bool = Field(
        default=False,
        description="insert_vertical / stand_upright 模式下是否将物体沿手腕轴翻转 180°（上下颠倒，默认 false 保持 +Z_end 朝上）。",
    )
    retreat_backoff_m: float = Field(
        default=0.07,
        ge=0.02,
        le=0.18,
        description="insert_vertical / stand_upright 松爪后沿 -X_end 水平后撤距离（米，默认 0.07m，避免勾倒管盖）。",
    )
    approach_offset_z_m: float | None = Field(default=None, ge=0.02, le=0.25)
    release_clearance_m: float | None = Field(default=None, ge=0.0, le=0.05)
    retract_height_m: float | None = Field(default=None, ge=0.02, le=0.25)
    move_to_obs_first: bool = Field(default=False, description="若需实时重新定位盒子，是否先回观察姿态。")
    dry_run: bool = Field(default=False, description="仅规划放置位姿，不下发物理运动。")
    speed_scale: float | None = Field(default=None, ge=0.05, le=1.0)
    timeout_sec: float | None = Field(default=None, ge=3.0, le=120.0)
    post_action: Literal["retract", "look_desk", "home"] = Field(
        default="home",
        description="松爪撤退后的收尾姿态：home（默认安全撤退后回 home 待机位并将空夹爪轻度闭合至约 20%）| retract（原地安全撤退）| look_desk（回俯视桌面位）。",
    )
    backend: str | None = None


class PlaceRgbdOutput(BaseModel):
    destination_label: str | None = None
    placement_mode: str = "on_top"
    backend_used: str = "rgbd_place_3d"
    mount_mode: str = "eye_in_hand"
    termination_reason: str
    steps_executed: int = 0
    released: bool = False
    placed_pose: dict[str, Any] | None = None


def _validate_target_pose_base(pose: dict[str, Any]) -> None:
    for axis in ("x", "y", "z"):
        if axis not in pose:
            raise ValueError(f"target_pose_base 缺少坐标轴 '{axis}'。")
        val = float(pose[axis])
        if not math.isfinite(val):
            raise ValueError(f"target_pose_base.{axis} 必须为有限数值。")


class PlaceRgbdSkill(BaseSkill[PlaceRgbdInput, PlaceRgbdOutput]):
    input_model = PlaceRgbdInput
    output_model = PlaceRgbdOutput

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

    def _resolve_camera(
        self,
        ctx: SkillContext,
        requested_camera: str | None = None,
        *,
        require_calibrated: bool = True,
    ) -> tuple[Any | None, str, str]:
        req_cam = (requested_camera or "").strip() or "auto"
        if self.cameras is not None and self.camera_source is None:
            src = self.cameras.resolve_camera(
                req_cam,
                purpose="place_rgbd",
                require_depth=True,
                require_calibrated=require_calibrated,
                world=ctx.world,
            )
            if src is None and require_calibrated:
                src = self.cameras.resolve_camera(
                    req_cam,
                    purpose="place_rgbd",
                    require_depth=True,
                    require_calibrated=False,
                )
            if src is not None and src.depth_adapter is not None:
                return src.depth_adapter, src.camera_id, src.mount_mode
        fb = self.camera_source or (
            self.camera_source_resolver() if self.camera_source_resolver is not None else None
        )
        fb_cid = (
            getattr(fb, "camera_id", None)
            or (req_cam if req_cam.lower() not in ("", "auto", "wrist", "global") else self.config.camera_peripheral_id)
        )
        fb_mount = (
            getattr(fb, "mount_mode", None)
            or (self.config.mount_mode if self.config.mount_mode != "auto" else "eye_to_hand")
        )
        return fb, str(fb_cid), str(fb_mount)

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            guidance=(
                "将已夹起的物体放置到目标位置时调用 place_rgbd：\n"
                "- 常规平放/入盒：placement_mode='on_top' 或 'inside'；\n"
                "- 将桌面横躺抓取的离心管/笔等细长物体**垂直插入管架孔**或**竖直立放**：务必传 "
                "placement_mode='insert_vertical'（插孔）或 'stand_upright'（立放），并传入 "
                "object_length_m / upright_lower_overhang_m（且定位/抓取该物体时传 top_end_point_norm 指向盖子端、"
                "grasp_along_axis_ratio=0.25 靠上端抓握），后端会自动高空翻腕 90°（pitch=0°）严格 6-DoF 垂直插入并水平后撤。"
            ),
            skill_id="manipulation.place_rgbd",
            tool_name="place_rgbd",
            category="manipulation",
            implementation_mode="hardware",
            name="RGB-D 3D 视觉放置",
            description=(
                "将机械臂当前夹持的物体安全放置到目标位置：支持 on_top（平放顶面）、inside（放入容器）、"
                "insert_vertical（自动 90° 翻腕垂直插入管架孔并水平后撤）及 stand_upright（竖直立放），"
                "支持预先定位的 target_pose_base、target_query、bbox_norm/point_norm 或 target_zone。"
            ),
            required_resources=[HardwareResource.ARM_MOTION, HardwareResource.GRIPPER],
            required_hardware=self.config.required_hardware(),
            preconditions=["safety_ready", "holding_object", "calibration_valid"],
            expected_postconditions=["gripper_empty"],
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.PHYSICAL_STATE_CHANGE,
            cancellable=True,
            concurrent_allowed=False,
            tags=["manipulation", "place", "rgbd"],
            timeout_sec=135.0,
        )

    async def check_preconditions(self, ctx: SkillContext, params: PlaceRgbdInput) -> tuple[bool, str]:
        if not any(
            (
                (params.target_query or "").strip(),
                params.bbox_norm,
                params.point_norm,
                params.fg_points_norm,
                params.target_pose_base,
                (params.target_zone or "").strip(),
            )
        ):
            return False, "需要提供放置目标盒子描述、画面提示、target_pose_base 或 target_zone。"
        if not params.dry_run and not ctx.world.snapshot().gripper_feedback.is_holding_detected:
            return False, "夹爪当前未夹持物体，无法执行放置动作。"
        if self.config.require_calibration and not (params.target_zone and not params.target_pose_base and not params.target_query):
            _, active_cid, active_mount = self._resolve_camera(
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
                return False, "相机-机械臂手眼标定无效或尚未完成，禁止执行 RGB-D 放置。"
            if calib.hand_eye_mode and expected_mount != "auto" and calib.hand_eye_mode != expected_mount:
                return (
                    False,
                    f"当前仅完成 {calib.hand_eye_mode} 标定，与 RGB-D 安装模式 {expected_mount} 不匹配。",
                )
        return True, "OK"

    async def execute(self, ctx: SkillContext, params: PlaceRgbdInput) -> SkillResult:
        start = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"
        c = self.config

        def failure(code: SkillErrorCode, message: str) -> SkillResult:
            self._last_status, self._last_error = "error", message
            return SkillResult(ok=False, error_code=code, message=message, started_at=start)

        try:
            backend_name = params.backend or c.place_backend
            backend = self.backends.get(backend_name)
            if backend is None:
                return failure(
                    SkillErrorCode.PRECONDITION_FAILED,
                    f"未注册 RGB-D 放置后端 '{backend_name}'。",
                )

            if params.target_pose_base is not None:
                _validate_target_pose_base(params.target_pose_base)

            target: GraspTarget | None = None
            label = (params.target_query or "").strip() or None
            if any((label, params.bbox_norm, params.point_norm, params.fg_points_norm)):
                target = GraspTarget(
                    bbox_norm=params.bbox_norm,
                    point_norm=params.point_norm,
                    fg_points_norm=params.fg_points_norm,
                    label=label,
                )
                if any((target.bbox_norm, target.point_norm, target.fg_points_norm)):
                    target.validate_prompt()

            req = RgbdPlaceRequest(
                target=target,
                target_pose_base=dict(params.target_pose_base) if params.target_pose_base is not None else None,
                target_zone=(params.target_zone or "").strip() or None,
                placement_mode=params.placement_mode,
                object_height_m=float(params.object_height_m),
                object_length_m=params.object_length_m,
                grasp_offset_from_bottom_m=params.grasp_offset_from_bottom_m,
                upright_lower_overhang_m=params.upright_lower_overhang_m,
                insert_depth_m=float(params.insert_depth_m),
                flip_vertical_end=bool(params.flip_vertical_end),
                retreat_backoff_m=float(params.retreat_backoff_m),
                approach_offset_z_m=params.approach_offset_z_m or c.approach_offset_z_m,
                release_clearance_m=(
                    params.release_clearance_m
                    if params.release_clearance_m is not None
                    else c.default_release_clearance_m
                ),
                retract_height_m=params.retract_height_m or c.default_retract_height_m,
                move_to_obs_first=params.move_to_obs_first,
                dry_run=params.dry_run,
                speed_scale=params.speed_scale or c.default_speed_scale,
                timeout_sec=params.timeout_sec or c.default_timeout_sec,
                post_action=params.post_action,
                task_id=ctx.task_id,
            )
            prim_src, active_cid, active_mount = self._resolve_camera(
                ctx, params.camera_id, require_calibrated=self.config.require_calibration
            )
            io = GuardedRgbdGraspIO(
                ctx,
                camera_source=prim_src,
                camera_source_resolver=self.camera_source_resolver if prim_src is None else None,
                camera_id=active_cid,
                mount_mode=active_mount,
                dry_run=params.dry_run,
                source_tag="rgbd_place",
            )
            outcome = await run_cancellable_worker(
                backend.execute, req, io, ctx.cancel_event, cancel_event=ctx.cancel_event
            )
            action_end = time.monotonic()
            if outcome.ok and not req.dry_run:
                await wait_fresh_gripper_telemetry(
                    ctx, action_end=action_end, max_age_ms=c.max_telemetry_age_ms
                )

            dest_label = (outcome.metadata or {}).get("destination_label") or label or params.target_zone
            output = PlaceRgbdOutput(
                destination_label=dest_label,
                placement_mode=params.placement_mode,
                backend_used=outcome.backend_used or backend_name,
                mount_mode=active_mount,
                termination_reason=outcome.termination_reason,
                steps_executed=outcome.steps_executed,
                released=outcome.released,
                placed_pose=outcome.placed_pose,
            )
            self._last_status = "success" if outcome.ok else "error"
            self._last_error = "" if outcome.ok else outcome.message
            code = SkillErrorCode.__members__.get(outcome.error_code, SkillErrorCode.INTERNAL_ERROR)
            if not outcome.ok and code == SkillErrorCode.OK:
                code = SkillErrorCode.INTERNAL_ERROR
            meta = dict(outcome.metadata or {})
            meta["dry_run"] = bool(params.dry_run)
            return SkillResult(
                ok=outcome.ok,
                error_code=code,
                message=outcome.message or outcome.termination_reason,
                started_at=start,
                finished_at=action_end,
                first_motion_at=outcome.first_motion_at,
                output=output.model_dump(),
                metadata=meta,
            )
        except asyncio.CancelledError:
            ctx.cancel_event.set()
            raise
        except ValueError as exc:
            return failure(SkillErrorCode.INVALID_PARAMS, str(exc))
        except Exception as exc:
            return failure(SkillErrorCode.INTERNAL_ERROR, str(exc))

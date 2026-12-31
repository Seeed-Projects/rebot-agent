"""Unified task-oriented visual & depth-free object placement skill (`manipulation.place_object` -> MCP `place_object`).

Unifies RGB-D 3D placement and depth-free generic safe placement under a single capability:
- **RGB-D 3D placement** (`Rgbd3DPlaceBackend`): supports `on_top`, `inside`, `insert_vertical`
  (90 deg wrist-flip vertical tube insertion + horizontal backoff), and `stand_upright`, as well
  as real-time visual destination localization (`target_query` / `bbox_norm` / `point_norm`) or
  pre-localized RGB-D `target_pose_base`.
- **Generic depth-free safe placement** (`generic_place`): works across ALL topologies (pure RGB,
  dual RGB, RGB-D, and no-camera) to place safely onto a configured `target_zone`, a recorded
  6-DoF `landmark`, a calibrated monocular plane coordinate (`vision_localize_plane`), or a
  triangulated 3D top-surface coordinate (`vision_triangulate_rgb`).

Every arm and gripper motion passes strictly through `SafetySupervisor.execute_guarded_motion()`
(Hard Invariant #2) and undergoes independent post-action `gripper_empty` sensor verification.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.core.config import GraspConfig
from rebot_agent.hardware.base import MotionCommand, MotionCommandType
from rebot_agent.manipulation import (
    GraspBackendRegistry,
    GraspTarget,
    GuardedRgbdGraspIO,
    RgbdCameraSource,
    RgbdPlaceRequest,
)
from rebot_agent.manipulation.shared import (
    map_manipulation_error_code,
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
from rebot_agent.world.models import Pose3D

_GENERIC_POSE_SOURCES = frozenset(
    {
        "mono_plane_projection",
        "dual_rgb_triangulation",
        "wrist_multiview_triangulation",
        "place_object_generic",
        "landmark",
    }
)


class PlaceObjectInput(BaseModel):
    target_query: str | None = Field(
        default=None,
        description="目标放置位置/盒子描述，如 '白色盒子'、'蓝色收纳盒'（供 RGB-D 实时定位或日志标注）。",
    )
    bbox_norm: list[float] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description="可选归一化目标盒子边界框 [x1, y1, x2, y2]（0~1，RGB-D 实时定位用）。",
    )
    point_norm: list[float] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="可选归一化目标点 [u, v]（0~1，RGB-D 实时定位用）。",
    )
    fg_points_norm: list[list[float]] = Field(default_factory=list, description="可选前景提示点列表。")
    target_pose_base: dict[str, Any] | None = Field(
        default=None,
        description=(
            "可选预先定位好的 base_link 3D 放置位姿 {x, y, z, roll?, pitch?, yaw?}（单位 m / rad）。"
            "可承接 vision_localize_rgbd.place_top_pose_base、vision_triangulate_rgb.place_top_pose_base "
            "或 vision_localize_plane.target_pose_base（或通过 $ref 透传）。"
        ),
    )
    target_zone: str | None = Field(
        default=None,
        description="可选预配置桌面命名区域 ID 或中文标签（如 'left_storage'、'左侧收纳区'），无需深度相机。",
    )
    landmark: str | None = Field(
        default=None,
        description="可选已记录的 6-DoF 空间地标名/别名/ID（优先使用录制的无碰撞进出预备位），无需深度相机。",
    )
    skill_name: str | None = Field(
        default=None,
        description="与 landmark 配合指定的技能名；留空时按全局/草稿地标查找。",
    )
    mode: Literal["auto", "rgbd", "generic"] = Field(
        default="auto",
        description=(
            "放置路由模式：auto（默认自动分流：landmark/桌面分区/纯RGB测高或平面坐标走通用安全放置；"
            "已标定 RGB-D 目标或 insert_vertical/stand_upright 走 RGB-D 3D 放置）"
            "| rgbd（强制 RGB-D 放置）| generic（强制免深度通用安全放置）。"
        ),
    )
    camera_id: str | None = Field(
        default=None,
        description="可选指定深度相机（RGB-D 模式有效）：auto（默认，双深度优先全局防持物遮挡）| wrist | global | 或具体 camera_id。",
    )
    placement_mode: Literal[
        "on_top",
        "inside",
        "insert_vertical",
        "stand_upright",
        "align_surface",
        "insert_along_axis",
        "side_place",
        "pose_6dof",
    ] = Field(
        default="on_top",
        description=(
            "放置方式：on_top（平放在盒子/物体顶面，若上游为 6-DoF 斜抓/侧抓或目标面倾斜将自动 SE(3) 耦合校正）| inside（放入开口容器内部）| "
            "insert_vertical（90° 翻腕垂直插孔，需已标定 RGB-D）| stand_upright（90° 翻腕竖直立放，需已标定 RGB-D）| "
            "align_surface（6-DoF 沿倾斜表面法向贴合放置，需已标定 RGB-D）| insert_along_axis（6-DoF 沿任意倾角孔/槽轴同轴插入，需已标定 RGB-D）| "
            "side_place（6-DoF 避障侧向放置与水平后撤，需已标定 RGB-D）| pose_6dof（显式 6-DoF 目标位姿放置，需已标定 RGB-D）。"
        ),
    )
    held_object_frame: dict[str, Any] | None = Field(
        default=None,
        description="可选上游 grasp_object 输出的 6-DoF 持物相对变换 held_object_frame（T_ee_obj，可通过 $ref 透传；留空时自动读取最近一次抓取缓存）。",
    )
    surface_normal_base: list[float] | None = Field(
        default=None,
        min_length=3,
        max_length=3,
        description="可选目标放置面在 base_link 下的单位法向量 [nx, ny, nz]（用于 align_surface / 斜面放置）。",
    )
    insertion_axis_base: list[float] | None = Field(
        default=None,
        min_length=3,
        max_length=3,
        description="可选目标斜孔/斜槽在 base_link 下的插入单位轴向量 [ax, ay, az]（用于 insert_along_axis）。",
    )
    approach_axis_base: list[float] | None = Field(
        default=None, min_length=3, max_length=3, description="可选自定义 6-DoF 进给单位向量 [ax, ay, az]。"
    )
    retreat_axis_base: list[float] | None = Field(
        default=None, min_length=3, max_length=3, description="可选自定义 6-DoF 释放后撤退单位向量 [rx, ry, rz]。"
    )
    approach_distance_m: float | None = Field(
        default=None, ge=0.02, le=0.22, description="可选沿 6-DoF 进给轴的预放置距离（米）。"
    )
    object_height_m: float = Field(
        default=0.04,
        ge=0.005,
        le=0.25,
        description="当前所夹物体的高度（米，默认 0.04m，可由上游 vision_localize_rgbd / grasp_object / vision_triangulate_rgb 透传）。",
    )
    object_length_m: float | None = Field(
        default=None,
        ge=0.015,
        le=0.35,
        description="细长物体竖直放置/插孔时的实际全长（米，如 50mL 离心管约 0.115m，可由 vision_localize_rgbd.length_m 透传）。",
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
            "可由 vision_localize_rgbd.upright_lower_overhang_m 透传；留空则取 object_length_m / 2。"
        ),
    )
    insert_depth_m: float = Field(
        default=0.025,
        ge=0.0,
        le=0.15,
        description="insert_vertical 模式下管底伸入孔口下方的垂直插入深度（米，默认 0.025m）。",
    )
    flip_vertical_end: bool = Field(
        default=False,
        description="insert_vertical / stand_upright 模式下是否将物体沿手腕轴翻转 180°（默认 false 保持 +Z_end 朝上）。",
    )
    retreat_backoff_m: float = Field(
        default=0.07,
        ge=0.02,
        le=0.18,
        description="insert_vertical / stand_upright 松爪后沿 -X_end 水平后撤距离（米，默认 0.07m）。",
    )
    approach_offset_z_m: float | None = Field(default=None, ge=0.02, le=0.25)
    release_clearance_m: float | None = Field(default=None, ge=0.0, le=0.05)
    retract_height_m: float | None = Field(default=None, ge=0.02, le=0.25)
    move_to_obs_first: bool = Field(default=False, description="若需 RGB-D 实时重新定位盒子，是否先回观察姿态。")
    dry_run: bool = Field(default=False, description="仅规划放置位姿并校验工作区，不下发物理运动。")
    speed_scale: float | None = Field(default=None, ge=0.05, le=1.0)
    timeout_sec: float | None = Field(default=None, ge=3.0, le=120.0)
    post_action: Literal["retract", "look_desk", "home"] = Field(
        default="home",
        description="松爪撤退后的收尾姿态：home（默认安全撤退后回 home 待机位并将空夹爪轻度闭合至约 20%）| retract（原地安全撤退）| look_desk。",
    )
    backend: str | None = None


class PlaceObjectOutput(BaseModel):
    mode_used: str = "generic"
    destination_kind: str = ""
    destination_label: str | None = None
    placement_mode: str = "on_top"
    backend_used: str = "generic_place"
    mount_mode: str | None = None
    termination_reason: str
    steps_executed: int = 0
    released: bool = False
    placed_pose: dict[str, Any] | None = None
    is_6dof_place: bool = False
    used_t_ee_obj: bool = False
    surface_normal_base: list[float] | None = None


def _validate_target_pose_base(pose: dict[str, Any]) -> None:
    for axis in ("x", "y", "z"):
        if axis not in pose:
            raise ValueError(f"target_pose_base 缺少坐标轴 '{axis}'。")
        val = float(pose[axis])
        if not math.isfinite(val):
            raise ValueError(f"target_pose_base.{axis} 必须为有限数值。")


def _clamp_pose(pose: Pose3D, bounds: Any | None, *, floor_z_m: float = 0.015) -> Pose3D:
    z = max(float(floor_z_m), float(pose.z))
    if bounds is None:
        return pose.model_copy(update={"z": round(z, 5)})
    return pose.model_copy(
        update={
            "x": round(max(float(bounds.x_min), min(float(bounds.x_max), float(pose.x))), 5),
            "y": round(max(float(bounds.y_min), min(float(bounds.y_max), float(pose.y))), 5),
            "z": round(max(float(bounds.z_min), min(float(bounds.z_max), z)), 5),
        }
    )


class PlaceObjectSkill(BaseSkill[PlaceObjectInput, PlaceObjectOutput]):
    input_model = PlaceObjectInput
    output_model = PlaceObjectOutput

    def __init__(
        self,
        calibration: Any,
        config: GraspConfig,
        backends: GraspBackendRegistry,
        *,
        camera_source: RgbdCameraSource | None = None,
        camera_source_resolver: Callable[[], RgbdCameraSource | None] | None = None,
        detector: Any = None,
        landmarks: Any | None = None,
        cameras: Any | None = None,
    ) -> None:
        super().__init__()
        self.calibration = calibration
        self.config = config
        self.backends = backends
        self.camera_source = camera_source
        self.camera_source_resolver = camera_source_resolver
        self.detector = detector
        self._landmarks = landmarks
        self.cameras = cameras

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            guidance=(
                "将机械臂当前已夹持的物体安全放置到目标位置时统一调用 `place_object(...)`：\n"
                "- 支持桌面命名分区（`target_zone`）、示教地标（`landmark`）、`vision_localize_plane` 桌面平面坐标、"
                "`vision_triangulate_rgb` 实测 3D 顶面坐标（`z_assumed=false`），以及 RGB-D 实时定位/预定位坐标（`target_pose_base` / `target_query`）；\n"
                "- 常规平放/入盒：`placement_mode='on_top'` 或 `'inside'`；细长物体 90° 翻腕垂直插孔/立放（需已标定 RGB-D）："
                "`placement_mode='insert_vertical'` 或 `'stand_upright'`，并透传 `object_length_m` / `upright_lower_overhang_m`；\n"
                "- 严禁把未测高的 `z_assumed=true` 桌面平面坐标用于未知高度物体的顶面叠放（叠放必须先用 `vision_localize_rgbd` 或 `vision_triangulate_rgb` 实测顶面高度）。"
            ),
            skill_id="manipulation.place_object",
            tool_name="place_object",
            category="manipulation",
            implementation_mode="hybrid",
            name="通用安全放置（自动适配 RGB-D / 分区 / 地标 / 3D坐标）",
            description=(
                "统一的目标放置工具，按摄像头拓扑与目标参数自动路由：在所有拓扑（含纯 RGB 与无摄像头）支持安全放到桌面命名分区（target_zone）、"
                "示教地标（landmark）、单目平面坐标或 RGB 多视角三角测高 3D 顶面坐标（target_pose_base）；在已标定 RGB-D 拓扑额外支持实时视觉盒子定位、"
                "on_top / inside / insert_vertical（90° 翻腕插孔与水平后撤）及 stand_upright，均含独立夹爪空爪传感器后置核验。"
            ),
            required_resources=[HardwareResource.ARM_MOTION, HardwareResource.GRIPPER],
            required_hardware=["arm", "gripper"],
            preconditions=["safety_ready", "holding_object"],
            expected_postconditions=["gripper_empty"],
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.PHYSICAL_STATE_CHANGE,
            cancellable=True,
            concurrent_allowed=False,
            tags=["manipulation", "place", "rgbd", "depth_free"],
            timeout_sec=135.0,
        )

    def _resolve_camera(
        self,
        ctx: SkillContext,
        requested_camera: str | None = None,
        *,
        require_calibrated: bool = True,
    ) -> tuple[Any | None, str, str]:
        req_cam = (requested_camera or "").strip() or "auto"
        rgbd_cfg = self.config.rgbd
        if self.cameras is not None and self.camera_source is None:
            src = self.cameras.resolve_camera(
                req_cam,
                purpose="place_depth",
                require_depth=True,
                require_calibrated=require_calibrated,
                world=ctx.world,
            )
            if src is None and require_calibrated:
                src = self.cameras.resolve_camera(
                    req_cam,
                    purpose="place_depth",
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
            or (
                req_cam
                if req_cam.lower() not in ("", "auto", "wrist", "global")
                else rgbd_cfg.camera_peripheral_id
            )
        )
        fb_mount = (
            getattr(fb, "mount_mode", None)
            or (rgbd_cfg.mount_mode if rgbd_cfg.mount_mode != "auto" else "eye_to_hand")
        )
        return fb, str(fb_cid), str(fb_mount)

    def _check_rgbd_ready(
        self,
        ctx: SkillContext,
        params: PlaceObjectInput,
    ) -> tuple[bool, str, Any | None, str, str]:
        rgbd_cfg = self.config.rgbd
        if not self.config.is_rgbd_enabled() and self.camera_source is None:
            return (
                False,
                "当前未启用 RGB-D 深度放置（需要已标定深度相机）；纯 RGB 场景请先用 vision_triangulate_rgb / vision_localize_plane 获取坐标，或改用 target_zone / landmark。",
                None,
                "",
                "",
            )
        if self.camera_source is None:
            hw = ctx.world.snapshot().hardware_profile
            if hw is not None and "depth_camera" not in (hw.available_capabilities or []):
                return (
                    False,
                    "当前未检测到在线的 RGB-D 深度相机，无法执行 RGB-D 深度放置。",
                    None,
                    "",
                    "",
                )
        prim_src, active_cid, active_mount = self._resolve_camera(
            ctx, params.camera_id, require_calibrated=rgbd_cfg.require_calibration
        )
        if rgbd_cfg.require_calibration and not (
            params.target_zone and not params.target_pose_base and not params.target_query
        ):
            expected_mount = (
                active_mount
                if (params.camera_id or rgbd_cfg.mount_mode == "auto")
                else rgbd_cfg.mount_mode
            )
            get_cal = getattr(ctx.world, "get_calibration", None)
            calib = (
                get_cal(camera_id=active_cid, mount_mode=expected_mount)
                if callable(get_cal)
                else ctx.world.calibration
            )
            if not calib.valid:
                return (
                    False,
                    "深度相机-机械臂手眼标定无效或尚未完成，禁止执行 RGB-D 放置。",
                    prim_src,
                    active_cid,
                    active_mount,
                )
            if calib.hand_eye_mode and expected_mount != "auto" and calib.hand_eye_mode != expected_mount:
                return (
                    False,
                    f"当前仅完成 {calib.hand_eye_mode} 标定，与 RGB-D 安装模式 {expected_mount} 不匹配。",
                    prim_src,
                    active_cid,
                    active_mount,
                )
        return True, "OK", prim_src, active_cid, active_mount

    def _resolve_execution_mode(
        self,
        ctx: SkillContext,
        params: PlaceObjectInput,
    ) -> tuple[Literal["rgbd", "generic"], str]:
        has_landmark = bool((params.landmark or "").strip())
        has_zone = bool((params.target_zone or "").strip())
        has_pose = params.target_pose_base is not None
        has_visual_prompt = any(
            (
                (params.target_query or "").strip(),
                params.bbox_norm,
                params.point_norm,
                params.fg_points_norm,
            )
        )

        if has_landmark:
            if params.mode == "rgbd":
                return "generic", "landmark 示教地标放置请使用 mode='auto' 或 'generic'。"
            return "generic", ""

        if params.backend:
            if "generic" in params.backend.strip().lower():
                return "generic", ""
            return "rgbd", ""

        if params.mode == "generic":
            if params.placement_mode in (
                "insert_vertical",
                "stand_upright",
                "align_surface",
                "insert_along_axis",
                "side_place",
                "pose_6dof",
            ):
                return (
                    "generic",
                    f"placement_mode='{params.placement_mode}' 复杂 6-DoF 放置需要已标定的 RGB-D 深度相机，不支持纯通用放置模式。",
                )
            if not (has_zone or has_pose):
                return (
                    "generic",
                    "通用放置模式需要提供 target_zone、landmark 或 target_pose_base。",
                )
            return "generic", ""

        if params.mode == "rgbd":
            return "rgbd", ""

        # mode == "auto"
        if params.placement_mode in (
            "insert_vertical",
            "stand_upright",
            "align_surface",
            "insert_along_axis",
            "side_place",
            "pose_6dof",
        ):
            return "rgbd", ""

        if has_visual_prompt and not (has_pose or has_zone):
            return "rgbd", ""

        if has_pose:
            raw = params.target_pose_base or {}
            src_tag = str(raw.get("source") or "").strip().lower()
            if raw.get("z_assumed") is True or src_tag in _GENERIC_POSE_SOURCES:
                return "generic", ""

        if has_zone and not has_pose and not has_visual_prompt:
            return "generic", ""

        # Remaining case: explicit target_pose_base without RGB-only source tag
        if self.camera_source is not None:
            return "rgbd", ""
        if self.config.is_rgbd_enabled():
            hw = ctx.world.snapshot().hardware_profile
            if hw is None or "depth_camera" in (hw.installed_capabilities or []) or "depth_camera" in (
                hw.available_capabilities or []
            ):
                return "rgbd", ""
        return "generic", ""

    async def check_preconditions(
        self, ctx: SkillContext, params: PlaceObjectInput
    ) -> tuple[bool, str]:
        if not any(
            (
                (params.target_query or "").strip(),
                params.bbox_norm,
                params.point_norm,
                params.fg_points_norm,
                params.target_pose_base is not None,
                (params.target_zone or "").strip(),
                (params.landmark or "").strip(),
            )
        ):
            return False, "place_object 需要提供放置目标描述、画面提示、target_pose_base、target_zone 或 landmark。"
        if not params.dry_run and not ctx.world.snapshot().gripper_feedback.is_holding_detected:
            return False, "夹爪当前未检测到夹持物体，无法执行放置动作。"

        chosen_mode, mode_err = self._resolve_execution_mode(ctx, params)
        if mode_err:
            return False, mode_err
        if chosen_mode == "rgbd":
            if params.backend and self.backends.get(params.backend) is None:
                return True, "OK"
            rgbd_ok, rgbd_msg, _, _, _ = self._check_rgbd_ready(ctx, params)
            if not rgbd_ok:
                return False, rgbd_msg
        return True, "OK"

    async def _execute_rgbd(
        self,
        ctx: SkillContext,
        params: PlaceObjectInput,
        started: float,
    ) -> SkillResult:
        c = self.config.rgbd

        def failure(code: SkillErrorCode, message: str) -> SkillResult:
            self._last_status, self._last_error = "error", message
            return SkillResult(ok=False, error_code=code, message=message, started_at=started)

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
            held_object_frame=dict(params.held_object_frame) if params.held_object_frame is not None else None,
            surface_normal_base=list(params.surface_normal_base) if params.surface_normal_base is not None else None,
            insertion_axis_base=list(params.insertion_axis_base) if params.insertion_axis_base is not None else None,
            approach_axis_base=list(params.approach_axis_base) if params.approach_axis_base is not None else None,
            retreat_axis_base=list(params.retreat_axis_base) if params.retreat_axis_base is not None else None,
            approach_distance_m=params.approach_distance_m,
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
            ctx, params.camera_id, require_calibrated=c.require_calibration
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
        dest_kind = "desk_zone" if (params.target_zone and not params.target_pose_base) else "rgbd_target"
        output = PlaceObjectOutput(
            mode_used="rgbd",
            destination_kind=dest_kind,
            destination_label=dest_label,
            placement_mode=params.placement_mode,
            backend_used=outcome.backend_used or backend_name,
            mount_mode=active_mount,
            termination_reason=outcome.termination_reason,
            steps_executed=outcome.steps_executed,
            released=outcome.released,
            placed_pose=outcome.placed_pose,
            is_6dof_place=bool((outcome.metadata or {}).get("is_6dof_place", False)),
            used_t_ee_obj=bool((outcome.metadata or {}).get("used_t_ee_obj", False)),
            surface_normal_base=(outcome.metadata or {}).get("surface_normal_base"),
        )
        self._last_status = "success" if outcome.ok else "error"
        self._last_error = "" if outcome.ok else outcome.message
        code = map_manipulation_error_code(outcome.error_code, ok=outcome.ok)
        meta = dict(outcome.metadata or {})
        if not outcome.ok and outcome.error_code:
            meta.setdefault("backend_error_code", str(outcome.error_code))
        meta["dry_run"] = bool(params.dry_run)
        return SkillResult(
            ok=outcome.ok,
            error_code=code,
            message=outcome.message or outcome.termination_reason,
            started_at=started,
            finished_at=action_end,
            first_motion_at=outcome.first_motion_at,
            output=output.model_dump(),
            metadata=meta,
        )

    async def _execute_generic(
        self,
        ctx: SkillContext,
        params: PlaceObjectInput,
        started: float,
    ) -> SkillResult:
        def _fail(code: SkillErrorCode, msg: str, *, steps: int = 0) -> SkillResult:
            self._last_status = "error"
            self._last_error = msg
            return SkillResult(
                ok=False,
                error_code=code,
                message=msg,
                started_at=started,
                finished_at=time.monotonic(),
                output={"mode_used": "generic", "steps_executed": steps},
            )

        cfg_ref = getattr(ctx.world, "_config", None)
        bounds = getattr(getattr(cfg_ref, "workspace", None), "safe_workspace_bounds", None)
        floor_z = float(getattr(bounds, "z_min", 0.015))
        approach_offset_z_m = (
            float(params.approach_offset_z_m) if params.approach_offset_z_m is not None else 0.08
        )
        release_clearance_m = (
            float(params.release_clearance_m) if params.release_clearance_m is not None else 0.010
        )
        retract_height_m = (
            float(params.retract_height_m) if params.retract_height_m is not None else 0.08
        )
        speed_scale = float(params.speed_scale) if params.speed_scale is not None else 0.45
        grasp_offset = (
            float(params.grasp_offset_from_bottom_m)
            if params.grasp_offset_from_bottom_m is not None
            else 0.5 * float(params.object_height_m)
        )

        dest_kind = ""
        dest_label = ""
        place_pose: Pose3D | None = None
        landmark_joints: list[float] | None = None
        landmark_approach_joints: list[float] | None = None
        needs_cal_check = False

        # 1. Resolve destination geometry (landmark -> target_zone -> target_pose_base)
        if (params.landmark or "").strip():
            if self._landmarks is None:
                return _fail(SkillErrorCode.PRECONDITION_FAILED, "地标管理器未初始化。")
            lm, _lm_scope = self._landmarks.resolve(
                params.landmark.strip(),
                skill_name=(params.skill_name or "").strip() or None,
            )
            if lm is None:
                return _fail(
                    SkillErrorCode.INVALID_PARAMS,
                    f"未找到空间地标 '{params.landmark}'（skill={params.skill_name or 'any'}）。",
                )
            cur_mode = "simulation" if ctx.robot.is_simulation else "hardware"
            if lm.recorded_mode and lm.recorded_mode != cur_mode:
                return _fail(
                    SkillErrorCode.PRECONDITION_FAILED,
                    f"地标 '{lm.name}' 录制于 {lm.recorded_mode} 模式，与当前 {cur_mode} 模式不匹配（Hard Invariant #8）。",
                )
            dest_kind = "landmark"
            dest_label = lm.name or lm.landmark_id
            ee = lm.ee_pose_base_link or {}
            place_pose = Pose3D(
                x=float(ee.get("x", 0.28)),
                y=float(ee.get("y", 0.0)),
                z=float(ee.get("z", 0.10)),
                roll=float(ee.get("roll", 0.0)),
                pitch=float(ee.get("pitch", math.pi / 2.0)),
                yaw=float(ee.get("yaw", 0.0)),
                frame_id="base_link",
                unit="m",
                source="landmark",
            )
            if lm.joints_rad:
                landmark_joints = [float(v) for v in lm.joints_rad]
            if lm.approach_joints_rad:
                landmark_approach_joints = [float(v) for v in lm.approach_joints_rad]
        elif (params.target_zone or "").strip():
            z_query = params.target_zone.strip()
            zc = ctx.world.get_zone_center(z_query)
            if zc is None:
                return _fail(SkillErrorCode.INVALID_PARAMS, f"未找到桌面命名分区 '{z_query}'。")
            dest_kind = "desk_zone"
            dest_label = z_query
            z_release = max(floor_z, float(zc.z) + grasp_offset + release_clearance_m)
            place_pose = _clamp_pose(
                zc.model_copy(update={"z": z_release, "roll": 0.0, "pitch": math.pi / 2.0, "yaw": 0.0}),
                bounds,
                floor_z_m=floor_z,
            )
        elif params.target_pose_base is not None:
            raw = params.target_pose_base
            for ax in ("x", "y", "z"):
                if ax not in raw or not math.isfinite(float(raw[ax])):
                    return _fail(SkillErrorCode.INVALID_PARAMS, f"target_pose_base 缺少有效坐标 '{ax}'。")
            dest_kind = "plane_pose" if raw.get("z_assumed") else "pose"
            dest_label = (
                (params.target_query or "").strip()
                or f"({float(raw['x']):.3f}, {float(raw['y']):.3f}, {float(raw['z']):.3f})m"
            )
            z_release = max(floor_z, float(raw["z"]) + grasp_offset + release_clearance_m)
            cal_ver = raw.get("calibration_version")
            needs_cal_check = bool(cal_ver)
            place_pose = _clamp_pose(
                Pose3D(
                    x=float(raw["x"]),
                    y=float(raw["y"]),
                    z=z_release,
                    roll=float(raw.get("roll", 0.0)),
                    pitch=float(raw.get("pitch", math.pi / 2.0)),
                    yaw=float(raw.get("yaw", 0.0)),
                    frame_id=str(raw.get("frame_id") or "base_link"),
                    unit=str(raw.get("unit") or "m"),
                    source=str(raw.get("source") or "place_object_generic"),
                    calibration_version=cal_ver,
                ),
                bounds,
                floor_z_m=floor_z,
            )
        else:
            return _fail(SkillErrorCode.INVALID_PARAMS, "缺少放置目标。")

        assert place_pose is not None
        approach_pose = _clamp_pose(
            place_pose.model_copy(update={"z": place_pose.z + approach_offset_z_m}),
            bounds,
            floor_z_m=floor_z,
        )
        retract_pose = _clamp_pose(
            place_pose.model_copy(update={"z": place_pose.z + retract_height_m}),
            bounds,
            floor_z_m=floor_z,
        )

        if params.dry_run:
            self._last_status = "idle"
            return SkillResult(
                ok=True,
                error_code=SkillErrorCode.OK,
                message=f"通用放置试运行完成（目标={dest_label}，未下发物理运动）。",
                output=PlaceObjectOutput(
                    mode_used="generic",
                    destination_kind=dest_kind,
                    destination_label=dest_label,
                    placement_mode=params.placement_mode,
                    backend_used="generic_place",
                    placed_pose=place_pose.model_dump(),
                    released=False,
                    steps_executed=0,
                    termination_reason="dry_run_completed",
                ).model_dump(),
                started_at=started,
                finished_at=time.monotonic(),
                metadata={"dry_run": True},
            )

        steps = 0
        first_motion_at: float | None = None

        async def _run_guarded(cmd: MotionCommand, dispatch_fn: Any) -> tuple[bool, SkillErrorCode, str]:
            nonlocal steps, first_motion_at
            if ctx.cancel_event.is_set():
                return False, SkillErrorCode.CANCELLED, "放置任务已取消。"
            verdict, mres = await asyncio.to_thread(
                ctx.safety.execute_guarded_motion, cmd, dispatch_fn
            )
            steps += 1
            if not verdict.allowed:
                return False, SkillErrorCode.SAFETY_BLOCKED, verdict.reason
            if mres is None or not mres.ok:
                return (
                    False,
                    SkillErrorCode.CANCELLED if ctx.cancel_event.is_set() else SkillErrorCode.HARDWARE_ERROR,
                    mres.message if mres else "运动指令执行失败",
                )
            first_motion_at = first_motion_at or mres.first_motion_at
            return True, SkillErrorCode.OK, ""

        # Step 1: Approach hover (prefer recorded landmark approach joints when present)
        if landmark_approach_joints is not None:
            ok, code, msg = await _run_guarded(
                MotionCommand(
                    command_type=MotionCommandType.MOVE_JOINTS,
                    target_joints_rad=landmark_approach_joints,
                    speed_scale=speed_scale,
                    metadata={"source": "place_object", "phase": "approach_landmark"},
                ),
                lambda spd: ctx.robot.move_joints(
                    landmark_approach_joints, speed_scale=spd, cancel_event=ctx.cancel_event
                ),
            )
        else:
            ok, code, msg = await _run_guarded(
                MotionCommand(
                    command_type=MotionCommandType.MOVE_POSE,
                    target_pose=approach_pose,
                    speed_scale=speed_scale,
                    requires_calibration_check=needs_cal_check,
                    metadata={"source": "place_object", "phase": "approach"},
                ),
                lambda spd: ctx.robot.move_pose(
                    approach_pose, speed_scale=spd, cancel_event=ctx.cancel_event
                ),
            )
        if not ok:
            return _fail(code, f"移动至放置预备位失败：{msg}", steps=steps)

        # Step 2: Conservative descent to release pose / landmark joints
        descend_spd = min(speed_scale, 0.35)
        if landmark_joints is not None:
            ok, code, msg = await _run_guarded(
                MotionCommand(
                    command_type=MotionCommandType.MOVE_JOINTS,
                    target_joints_rad=landmark_joints,
                    speed_scale=descend_spd,
                    metadata={"source": "place_object", "phase": "descend_landmark"},
                ),
                lambda spd: ctx.robot.move_joints(
                    landmark_joints, speed_scale=spd, cancel_event=ctx.cancel_event
                ),
            )
        else:
            ok, code, msg = await _run_guarded(
                MotionCommand(
                    command_type=MotionCommandType.MOVE_POSE,
                    target_pose=place_pose,
                    speed_scale=descend_spd,
                    requires_calibration_check=needs_cal_check,
                    metadata={"source": "place_object", "phase": "descend"},
                ),
                lambda spd: ctx.robot.move_pose(
                    place_pose, speed_scale=spd, cancel_event=ctx.cancel_event
                ),
            )
        if not ok:
            return _fail(code, f"下放至放置位失败：{msg}", steps=steps)

        # Step 3: Release gripper
        ok, code, msg = await _run_guarded(
            MotionCommand(
                command_type=MotionCommandType.SET_GRIPPER,
                gripper_open_ratio=1.0,
                metadata={"source": "place_object", "phase": "release"},
            ),
            lambda _spd: ctx.robot.set_gripper(1.0),
        )
        if not ok:
            return _fail(code, f"松爪释放失败：{msg}", steps=steps)

        await asyncio.sleep(0.06)

        # Step 4: Safe retract
        if landmark_approach_joints is not None:
            ok, code, msg = await _run_guarded(
                MotionCommand(
                    command_type=MotionCommandType.MOVE_JOINTS,
                    target_joints_rad=landmark_approach_joints,
                    speed_scale=speed_scale,
                    metadata={"source": "place_object", "phase": "retract_landmark"},
                ),
                lambda spd: ctx.robot.move_joints(
                    landmark_approach_joints, speed_scale=spd, cancel_event=ctx.cancel_event
                ),
            )
        else:
            ok, code, msg = await _run_guarded(
                MotionCommand(
                    command_type=MotionCommandType.MOVE_POSE,
                    target_pose=retract_pose,
                    speed_scale=speed_scale,
                    requires_calibration_check=needs_cal_check,
                    metadata={"source": "place_object", "phase": "retract"},
                ),
                lambda spd: ctx.robot.move_pose(
                    retract_pose, speed_scale=spd, cancel_event=ctx.cancel_event
                ),
            )
        if not ok:
            return _fail(code, f"放置后安全撤退失败：{msg}", steps=steps)

        # Step 5: Optional post_action
        homed_with_rest_gripper = False
        if params.post_action == "home":
            ok_home, _, _ = await _run_guarded(
                MotionCommand(
                    command_type=MotionCommandType.HOME,
                    speed_scale=speed_scale,
                    metadata={"source": "place_object", "phase": "post_home"},
                ),
                lambda spd: ctx.robot.home(speed_scale=spd, cancel_event=ctx.cancel_event),
            )
            if ok_home and not ctx.cancel_event.is_set():
                grip_after = await asyncio.to_thread(ctx.robot.read_gripper_feedback)
                if not grip_after.is_holding_detected:
                    ok_g, _, _ = await _run_guarded(
                        MotionCommand(
                            command_type=MotionCommandType.SET_GRIPPER,
                            gripper_open_ratio=0.20,
                            gripper_max_torque_nm=0.40,
                            metadata={"source": "place_object", "phase": "post_home_rest_gripper"},
                        ),
                        lambda _spd: ctx.robot.set_gripper(0.20, max_torque_nm=0.40),
                    )
                    homed_with_rest_gripper = bool(ok_g)
        elif params.post_action == "look_desk":
            q_desk = ctx.robot.get_preset_joints("look_desk")
            if q_desk is not None:
                await _run_guarded(
                    MotionCommand(
                        command_type=MotionCommandType.MOVE_JOINTS,
                        target_joints_rad=q_desk,
                        speed_scale=speed_scale,
                        metadata={"source": "place_object", "phase": "post_look_desk"},
                    ),
                    lambda spd: ctx.robot.look_desk(speed_scale=spd, cancel_event=ctx.cancel_event),
                )

        action_end = time.monotonic()
        await wait_fresh_gripper_telemetry(
            ctx, action_end=action_end, max_age_ms=self.config.max_telemetry_age_ms
        )
        self._last_status = "idle"
        self._last_error = ""
        tail_msg = (
            "，已回到 home 待机位并轻闭夹爪。"
            if params.post_action == "home" and homed_with_rest_gripper
            else ("并已回到 home 待机位。" if params.post_action == "home" else "并完成撤退。")
        )
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"已将物体安全放置到「{dest_label}」{tail_msg}",
            started_at=started,
            finished_at=action_end,
            first_motion_at=first_motion_at,
            output=PlaceObjectOutput(
                mode_used="generic",
                destination_kind=dest_kind,
                destination_label=dest_label,
                placement_mode=params.placement_mode,
                backend_used="generic_place",
                placed_pose=place_pose.model_dump(),
                released=True,
                steps_executed=steps,
                termination_reason=(
                    "placed_and_homed" if params.post_action == "home" else "placed_and_retracted"
                ),
            ).model_dump(),
        )

    async def execute(self, ctx: SkillContext, params: PlaceObjectInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

        def failure(code: SkillErrorCode, message: str) -> SkillResult:
            self._last_status, self._last_error = "error", message
            return SkillResult(ok=False, error_code=code, message=message, started_at=started)

        try:
            chosen_mode, mode_err = self._resolve_execution_mode(ctx, params)
            if mode_err:
                return failure(SkillErrorCode.PRECONDITION_FAILED, mode_err)
            if chosen_mode == "rgbd":
                return await self._execute_rgbd(ctx, params, started)
            return await self._execute_generic(ctx, params, started)
        except asyncio.CancelledError:
            ctx.cancel_event.set()
            raise
        except ValueError as exc:
            return failure(SkillErrorCode.INVALID_PARAMS, str(exc))
        except Exception as exc:
            return failure(SkillErrorCode.INTERNAL_ERROR, str(exc))

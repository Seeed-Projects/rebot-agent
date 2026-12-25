"""Read-only RGB-D 3D object localization MCP Tool (`vision_localize_3d`).

Computes metric 3D `base_link` coordinates, top-surface height, dimensions, and parallel-jaw
orientation for a specified object (e.g. a wooden block or placement box) from an aligned
RGB-D depth camera frame (`eye_in_hand` wrist D405 or `eye_to_hand` fixed RGB-D).

Supports BOTH:
- Natural-language `target_query` (routed via VLM/detector + FastSAM mask)
- Explicit normalized `bbox_norm` / `point_norm` from a multimodal Agent inspecting `camera_capture`
"""

from __future__ import annotations

import asyncio
import base64
import time
from typing import TYPE_CHECKING, Any, Literal

import cv2
from pydantic import BaseModel, Field

from rebot_agent.manipulation import (
    GraspTarget,
    draw_localized_rgbd_preview,
    localize_target_in_rgbd_async,
)
from rebot_agent.robot_runtime.services.captures import _save_snapshot_jpeg, resolve_captures_dir
from rebot_agent.robot_runtime.tools.models import (
    ToolCallResult,
    ToolExecutionMode,
    ToolMediaAttachment,
    ToolSpec,
)
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import HardwareResource, SafetyLevel, SideEffectLevel

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


class VisionLocalize3DInput(BaseModel):
    target_query: str | None = Field(
        default=None,
        description="要 3D 定位的目标自然语言描述（如 '红色木块'、'蓝色积木'、'白色盒子'）。",
    )
    bbox_norm: list[float] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description="可选归一化目标边界框 [x1, y1, x2, y2]（0~1，可由多模态 Agent 看图或 vision_detect 直接提供）。",
    )
    point_norm: list[float] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="可选归一化目标点击点 [u, v]（0~1）。",
    )
    fg_points_norm: list[list[float]] = Field(default_factory=list, description="可选前景提示点列表。")
    top_end_point_norm: list[float] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description=(
            "可选细长物体“朝上端/盖子端”的归一化点 [u, v]（0~1，如离心管蓝盖位置）。"
            "提供后会固定长轴有向朝向（+Z_end 指向该端），使后续 insert_vertical / stand_upright 自动保证盖子朝上、底部朝下。"
        ),
    )
    grasp_along_axis_ratio: float = Field(
        default=0.0,
        ge=-0.42,
        le=0.42,
        description=(
            "沿物体长轴（+Z_end）偏移抓取点的比例（-0.42~+0.42，默认 0=中心）。"
            "如插深孔离心管配合 top_end_point_norm 传 0.25，会靠近蓝盖上 1/4 处抓取，使锥底悬垂更长、插入更深且夹爪不碰孔口。"
        ),
    )
    camera_id: str | None = Field(
        default=None,
        description="可选指定深度相机：auto（自动选已标定在线深度相机，双深度默认优先全局）| wrist（腕部深度）| global（全局深度）| 或具体 camera_id。",
    )
    surface_mode: Literal["auto", "grasp", "place_top"] = Field(
        default="auto",
        description="返回侧重点：auto（同时返回抓取位姿与顶面放置位姿）| grasp | place_top。",
    )
    save_annotated: bool = Field(
        default=True,
        description="是否保存 RGB + 深度伪彩标注预览图到 captures 目录。",
    )
    return_image: bool = Field(
        default=False,
        description="是否通过 MCP ImageContent 返回 RGB + 深度伪彩标注图供多模态 Agent 复核。",
    )


def register(rt: RobotRuntime, registry: ToolRegistry) -> None:
    """Register `vision_localize_3d` read-only perception tool into `ToolRegistry`."""

    async def _vision_localize_3d(args: dict[str, Any], _caller: Any) -> ToolCallResult:
        params = VisionLocalize3DInput.model_validate(args)
        if not any(((params.target_query or "").strip(), params.bbox_norm, params.point_norm, params.fg_points_norm)):
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="INVALID_PARAMS",
                message="vision_localize_3d 需要提供 target_query、bbox_norm、point_norm 或 fg_points_norm。",
            )

        requested_cam = (params.camera_id or "").strip() or "auto"
        cameras_hub = getattr(rt, "cameras", None)
        depth_src = None
        cam_id = ""
        if cameras_hub is not None:
            resolved_src = cameras_hub.resolve_camera(
                requested_cam,
                purpose="localize_3d",
                require_depth=True,
                require_calibrated=True,
                world=rt.world,
            )
            if resolved_src is None:
                # Check if an uncalibrated depth camera exists so we return exact CALIBRATION_INVALID
                resolved_src = cameras_hub.resolve_camera(
                    requested_cam,
                    purpose="localize_3d",
                    require_depth=True,
                    require_calibrated=False,
                )
            if resolved_src is not None and resolved_src.depth_adapter is not None:
                depth_src = resolved_src.depth_adapter
                cam_id = resolved_src.camera_id
        if depth_src is None:
            fallback_id = (
                requested_cam
                if requested_cam.lower() not in ("", "auto", "wrist", "global")
                else (rt.config.grasp.rgbd.camera_peripheral_id or "camera")
            )
            depth_src = rt.depth_cameras.get_source(fallback_id)
            cam_id = depth_src.camera_id if depth_src is not None else fallback_id
        if depth_src is None:
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="HARDWARE_UNAVAILABLE",
                message=f"未找到可用的深度相机驱动（camera_id='{requested_cam}'）。请确认深度相机已装配并在线。",
            )

        mount_mode = depth_src.mount_mode
        calib = rt.world.get_calibration(camera_id=cam_id, mount_mode=mount_mode)
        if not calib.valid:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="CALIBRATION_INVALID",
                message=(
                    f"深度相机 '{cam_id}' ({mount_mode}) 尚未完成有效手眼标定，禁止输出 3D 物理坐标。"
                    "请先完成对应模式的 ChArUco 手眼标定。"
                ),
            )
        if calib.hand_eye_mode and calib.hand_eye_mode != mount_mode:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="CALIBRATION_INVALID",
                message=(
                    f"当前标定模式为 {calib.hand_eye_mode}，与深度相机安装模式 {mount_mode} 不匹配。"
                ),
            )

        frame = await asyncio.to_thread(depth_src.read_rgbd, 0.5)
        if frame is None:
            health = depth_src.read_sensor_health()
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="CAMERA_CAPTURE_FAILED",
                message=health.error_message or f"无法从深度相机 '{cam_id}' 获取对齐 RGB-D 帧。",
            )

        arm_state = await asyncio.to_thread(rt.robot.read_arm_state)
        target = GraspTarget(
            bbox_norm=params.bbox_norm,
            point_norm=params.point_norm,
            fg_points_norm=params.fg_points_norm,
            top_end_point_norm=params.top_end_point_norm,
            grasp_along_axis_ratio=params.grasp_along_axis_ratio,
            label=(params.target_query or "").strip() or None,
        )
        if any((target.bbox_norm, target.point_norm, target.fg_points_norm)):
            target.validate_prompt()

        d_min, d_max = depth_src.depth_range_m
        try:
            localized, mask = await localize_target_in_rgbd_async(
                frame,
                target,
                arm_state=arm_state,
                calibration=calib,
                detector=rt.object_detector,
                segmenter=rt.segmenter,
                min_depth_m=min(d_min, rt.config.grasp.rgbd.min_depth_m),
                max_depth_m=max(d_max, rt.config.grasp.rgbd.max_depth_m),
                floor_z_m=rt.config.grasp.rgbd.floor_z_m,
            )
        except LookupError as exc:
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="OBJECT_NOT_FOUND",
                message=str(exc),
            )
        except Exception as exc:
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="LOCALIZATION_FAILED",
                message=f"RGB-D 3D 定位失败：{exc}",
            )

        saved_path: str | None = None
        filename: str | None = None
        preview_url: str | None = None
        media: list[ToolMediaAttachment] = []
        if params.save_annotated or params.return_image:
            vis = await asyncio.to_thread(
                draw_localized_rgbd_preview,
                frame,
                localized,
                mask,
                min_depth_m=d_min,
                max_depth_m=d_max,
            )
            ok_enc, buf = await asyncio.to_thread(
                cv2.imencode, ".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
            )
            if ok_enc:
                jpeg_bytes = buf.tobytes()
                if params.save_annotated:
                    captures_dir = resolve_captures_dir(rt)
                    p_obj, filename = await asyncio.to_thread(_save_snapshot_jpeg, captures_dir, jpeg_bytes)
                    saved_path = str(p_obj)
                    preview_url = f"/api/v1/hardware/camera/captures/{filename}"
                if params.return_image:
                    media.append(
                        ToolMediaAttachment(
                            mime_type="image/jpeg",
                            data_base64=base64.b64encode(jpeg_bytes).decode("ascii"),
                            label="vision_localize_3d_preview",
                        )
                    )

        payload = localized.model_dump()
        payload.update(
            {
                "camera_id": cam_id,
                "driver": depth_src.driver_name,
                "mount_mode": mount_mode,
                "surface_mode": params.surface_mode,
                "captured_at": round(time.time(), 3),
                "saved_path": saved_path,
                "filename": filename,
                "preview_url": preview_url,
            }
        )
        cx, cy, cz = localized.centroid_base_m
        return ToolCallResult(
            ok=True,
            status="success",
            error_code="OK",
            message=(
                f"已通过 RGB-D 3D 定位「{localized.label or '目标'}」："
                f"base_link 中心 ({cx:.3f}, {cy:.3f}, {cz:.3f})m，"
                f"顶面高度 {localized.top_surface_z_m * 100:.1f}cm，"
                f"尺寸 {localized.dimensions_m[0] * 100:.1f}×{localized.dimensions_m[1] * 100:.1f}×{localized.height_m * 100:.1f}cm。"
            ),
            data=payload,
            media=media,
        )

    registry.register_native(
        ToolSpec(
            guidance=(
                '- `vision_localize_3d(target_query=..., bbox_norm=..., point_norm=...)`：'
                "基于对齐 RGB-D 深度相机与 6-DoF 手眼标定计算目标的精确 `base_link` 3D 抓取位姿（`grasp_pose_base`）、"
                "顶面放置位姿（`place_top_pose_base`）、高度（`height_m`）与尺寸，适用于腕部 D405 与全局固定深度相机"
            ),
            workflow_allowed=True,
            name="vision_localize_3d",
            canonical_id="runtime.vision_localize_3d",
            title="RGB-D 3D 目标空间定位",
            description=(
                "使用已标定的 RGB-D 深度相机（支持腕部 eye_in_hand 与全局固定 eye_to_hand）结合目标文本描述或画面归一化框/点，"
                "反投影深度点云并输出 base_link 坐标系下的精确 3D 抓取位姿 grasp_pose_base、盒子顶面放置位姿 place_top_pose_base、"
                "高度与尺寸。腕部相机执行抓放任务时建议空爪先同时定位木块与盒子，再将输出通过 $ref 传入 grasp_rgbd 与 place_rgbd。"
            ),
            category="vision",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
            required_resources=[HardwareResource.RGBD_CAMERA],
            required_hardware=["depth_camera", "depth_camera_calibrated"],
            timeout_sec=15.0,
            tags=["vision", "rgbd", "depth", "localize", "3d"],
        ),
        _vision_localize_3d,
        input_model=VisionLocalize3DInput,
    )

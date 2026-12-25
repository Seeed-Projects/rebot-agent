"""Read-only monocular table-plane localization MCP Tool (`vision_localize_plane`).

Projects an image point or detected object's desk-contact anchor from any calibrated camera
(preferring global `eye_to_hand` RGB, falling back to calibrated wrist `eye_in_hand`) onto a
known horizontal plane `z = plane_z_m` in `base_link`.

Empowers:
- Topology 1 (Wrist RGB-D + Global RGB): Global RGB macro rough-localization ->
  `recommended_wrist_inspect_pose` guides wrist D405 over distant/out-of-view targets!
- Topology 3 (Wrist RGB + Global RGB): Global RGB calibrated table-plane coordinates ->
  `place_at_target(target_pose_base=...)` to place grasped objects at visual empty spots.

Honesty invariant: ALWAYS returns `depth_source="plane_assumption"` and `z_assumed=True`.
"""

from __future__ import annotations

import asyncio
import base64
import time
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from rebot_agent.robot_runtime.services.captures import _save_snapshot_jpeg, resolve_captures_dir
from rebot_agent.robot_runtime.tools.models import (
    ToolCallResult,
    ToolExecutionMode,
    ToolMediaAttachment,
    ToolSpec,
)
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import HardwareResource, SafetyLevel, SideEffectLevel
from rebot_agent.vision.detectors import match_coco_classes
from rebot_agent.vision.plane_projection import (
    draw_plane_projection_preview,
    project_pixel_to_plane,
    resolve_anchor_uv_norm,
)

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


class VisionLocalizePlaneInput(BaseModel):
    target_query: str | None = Field(
        default=None,
        description="可选目标语义描述（如 '红色木块'、'白色盒子'、'水杯'）；不传时须提供 point_norm 或 bbox_norm。",
    )
    bbox_norm: list[float] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description="可选归一化目标边界框 [x1, y1, x2, y2]（0~1）。",
    )
    point_norm: list[float] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="可选归一化桌面点击点 [u, v]（0~1），直接投射该像素至 plane_z_m 平面。",
    )
    plane_z_m: float = Field(
        default=0.0,
        ge=-0.05,
        le=0.45,
        description="已知目标水平平面的 base_link 高度（米，默认 0.0 表示办公桌面平面）。",
    )
    anchor_mode: Literal["auto", "bottom_center", "center"] = Field(
        default="auto",
        description="目标框投射锚点模式：auto（框默认取底边中心以减小物体高度透视偏移，点提示取精确点）| bottom_center | center。",
    )
    camera: str = Field(
        default="auto",
        description="所用已标定摄像头：auto（优先已标定全局相机，其次已标定腕部相机）| global | wrist | 或具体 camera_id。",
    )
    wrist_inspect_height_m: float = Field(
        default=0.24,
        ge=0.14,
        le=0.38,
        description="为腕部相机生成的推荐俯视观测高度（相对 plane_z_m 的米数，用于全局→腕部宏微导引）。",
    )
    save_annotated: bool = Field(
        default=True,
        description="是否保存带投影交叉点与平面坐标标注的预览图到 captures 目录。",
    )
    return_image: bool = Field(
        default=False,
        description="是否通过 MCP ImageContent 返回标注预览图。",
    )


def _match_rendered_bbox(meta: dict[str, Any], query: str) -> tuple[list[float], str] | None:
    rendered = meta.get("rendered_objects")
    if not isinstance(rendered, list) or not rendered:
        return None
    q = (query or "").strip().lower()
    if not q:
        return None
    for item in rendered:
        if not isinstance(item, dict) or not item.get("bbox_norm"):
            continue
        oid = str(item.get("object_id") or "").lower()
        lbl = str(item.get("label") or "").lower()
        if q == oid or q == lbl or (lbl and (lbl in q or q in lbl)) or (oid and oid in q):
            return [float(v) for v in item["bbox_norm"]], str(item.get("label") or query)
    return None


def register(rt: RobotRuntime, registry: ToolRegistry) -> None:
    """Register `vision_localize_plane` read-only monocular ray-plane tool."""

    async def _vision_localize_plane(args: dict[str, Any], _caller: Any) -> ToolCallResult:
        params = VisionLocalizePlaneInput.model_validate(args)
        if not any(((params.target_query or "").strip(), params.bbox_norm, params.point_norm)):
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="INVALID_PARAMS",
                message="vision_localize_plane 需要提供 target_query、bbox_norm 或 point_norm。",
            )

        cameras_hub = getattr(rt, "cameras", None)
        if cameras_hub is None:
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="HARDWARE_UNAVAILABLE",
                message="多相机管理器未初始化。",
            )

        src = cameras_hub.resolve_camera(
            params.camera,
            purpose="localize_plane",
            require_depth=False,
            require_calibrated=True,
            world=rt.world,
        )
        if src is None:
            uncal_src = cameras_hub.resolve_camera(
                params.camera,
                purpose="localize_plane",
                require_depth=False,
                require_calibrated=False,
            )
            if uncal_src is not None:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="CALIBRATION_INVALID",
                    message=(
                        f"摄像头 '{uncal_src.camera_id}' ({uncal_src.mount_mode}) 尚未完成有效手眼标定，"
                        "无法执行单目桌面平面投影定位。请先完成对应手眼标定。"
                    ),
                )
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="HARDWARE_UNAVAILABLE",
                message=f"未找到可用摄像头 '{params.camera}'。",
            )

        calib = rt.world.get_calibration(camera_id=src.camera_id, mount_mode=src.mount_mode)
        if not calib.valid or (calib.hand_eye_mode and calib.hand_eye_mode != src.mount_mode):
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="CALIBRATION_INVALID",
                message=f"摄像头 '{src.camera_id}' ({src.mount_mode}) 标定无效或模式不匹配。",
            )

        pkt = await asyncio.to_thread(src.read_rgb, timeout_s=0.4)
        if pkt is None or pkt.rgb_bgr is None or pkt.rgb_bgr.size == 0:
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="CAMERA_CAPTURE_FAILED",
                message=src.read_sensor_health().error_message or f"无法获取摄像头 '{src.camera_id}' 实时画面。",
            )

        # Resolve camera intrinsics K (priority: calibration bundle K -> live packet K -> source intrinsics)
        k_mat: np.ndarray | None = None
        dist = pkt.dist_coeffs
        if calib.intrinsics_k is not None:
            k_mat = np.asarray(calib.intrinsics_k, dtype=np.float64).reshape(3, 3)
        elif pkt.intrinsics_k is not None:
            k_mat = np.asarray(pkt.intrinsics_k, dtype=np.float64).reshape(3, 3)
        else:
            intr = src.get_intrinsics()
            if intr is not None:
                k_mat = intr.to_matrix_3x3()
                dist = np.asarray(intr.dist_coeffs or [0.0] * 5, dtype=np.float64)
        if k_mat is None:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="CALIBRATION_INVALID",
                message=f"摄像头 '{src.camera_id}' 缺少相机内参矩阵 K，请先完成单目内参标定。",
            )

        # Resolve 2D target prompt
        label = (params.target_query or "").strip()
        bbox_used = [float(v) for v in params.bbox_norm] if params.bbox_norm is not None else None
        pt_used = [float(v) for v in params.point_norm] if params.point_norm is not None else None
        method = "explicit_point" if pt_used is not None else ("explicit_bbox" if bbox_used is not None else "detector")

        if pt_used is None and bbox_used is None and label:
            det_res = await rt.object_detector.detect_async(pkt.rgb_bgr, query=label)
            match = det_res.best_match if det_res is not None else None
            if match is not None and getattr(det_res, "detector_used", "") == "yolo":
                classes = match_coco_classes(label)
                matches = [d for d in det_res.detections if d.label in classes]
                match = matches[0] if len(matches) == 1 else None
            if match is not None:
                bbox_used = [float(v) for v in match.bbox_norm]
                method = f"detector_{det_res.detector_used or 'auto'}"
            else:
                rendered = _match_rendered_bbox(pkt.meta, label)
                if rendered is not None:
                    bbox_used, label = rendered
                    method = "rendered_bbox"
                else:
                    return ToolCallResult(
                        ok=False,
                        status="failed",
                        error_code="OBJECT_NOT_FOUND",
                        message=f"未能在摄像头 '{src.camera_id}' 画面中定位到「{label}」，请改传 point_norm 或 bbox_norm。",
                    )

        u_norm, v_norm = resolve_anchor_uv_norm(
            point_norm=pt_used,
            bbox_norm=bbox_used,
            anchor_mode=params.anchor_mode,
        )
        arm_state = await asyncio.to_thread(rt.robot.read_arm_state)
        h, w = int(pkt.rgb_bgr.shape[0]), int(pkt.rgb_bgr.shape[1])

        try:
            localized = project_pixel_to_plane(
                u_norm=u_norm,
                v_norm=v_norm,
                width=w,
                height=h,
                intrinsics_k=k_mat,
                dist_coeffs=dist,
                calibration=calib,
                arm_state=arm_state,
                plane_z_m=float(params.plane_z_m),
                camera_id=src.camera_id,
                mount_mode=src.mount_mode,
                label=label,
                bbox_norm=bbox_used,
                method=method,
                wrist_inspect_height_m=float(params.wrist_inspect_height_m),
                workspace_bounds=rt.config.workspace.safe_workspace_bounds,
            )
        except ValueError as exc:
            err_txt = str(exc)
            code = "PLANE_INTERSECTION_DEGENERATE" if "PLANE_INTERSECTION_DEGENERATE" in err_txt else "LOCALIZATION_FAILED"
            return ToolCallResult(ok=False, status="failed", error_code=code, message=err_txt)

        saved_path: str | None = None
        filename: str | None = None
        preview_url: str | None = None
        media: list[ToolMediaAttachment] = []
        if params.save_annotated or params.return_image:
            vis = await asyncio.to_thread(draw_plane_projection_preview, pkt.rgb_bgr, localized)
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
                            label="vision_localize_plane_preview",
                        )
                    )

        payload = localized.model_dump()
        payload.update(
            {
                "captured_at": round(time.time(), 3),
                "saved_path": saved_path,
                "filename": filename,
                "preview_url": preview_url,
            }
        )
        px, py, pz = localized.point_base_m
        return ToolCallResult(
            ok=True,
            status="success",
            error_code="OK",
            message=(
                f"已通过单目平面投影（{src.camera_id}/{src.mount_mode}，假设平面 z={pz*100:.1f}cm）"
                f"估算「{localized.label or '目标点'}」base_link 坐标 ({px:.3f}, {py:.3f}, {pz:.3f})m"
                f"（入射角 {localized.ray_incidence_deg:.1f}°，保守平面误差 ±{localized.estimated_xy_uncertainty_m*100:.1f}cm；"
                "注意：z 为平面假设，非真实深度测量）。"
            ),
            data=payload,
            media=media,
        )

    registry.register_native(
        ToolSpec(
            guidance=(
                '- `vision_localize_plane(point_norm=...|bbox_norm=...|target_query=..., plane_z_m=0.0, camera="auto|global|wrist")`：'
                "免深度单目射线-平面交点粗定位（需相机完成标定），基于已知水平面高度估算 `base_link` `(x, y)` 并生成腕部观测导引位姿 `recommended_wrist_inspect_pose`（诚实标注 `z_assumed=true`，不能测未知物体高度）"
            ),
            workflow_allowed=True,
            name="vision_localize_plane",
            canonical_id="runtime.vision_localize_plane",
            title="单目桌面平面射线投影粗定位",
            description=(
                "使用已完成手眼标定的单目相机（优先全局 RGB，也支持腕部 RGB）将画面点或目标框底边反投影并与已知水平平面 z=plane_z_m 求交，"
                "输出 base_link 坐标 target_pose_base（诚实标注 z_assumed=true，非真深度测量）以及用于全局→腕部宏微协同的 recommended_wrist_inspect_pose。"
                "适用于：1) 腕部 RGB-D + 全局 RGB 场景由全局发现远端目标后导引腕部移动过去；2) 双 RGB 场景将物体放到桌面指定空位。"
            ),
            category="vision",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
            required_resources=[HardwareResource.RGBD_CAMERA],
            required_hardware=["rgb_camera", "rgb_plane_calibrated"],
            timeout_sec=15.0,
            tags=["vision", "rgb", "plane", "localize", "guidance"],
        ),
        _vision_localize_plane,
        input_model=VisionLocalizePlaneInput,
    )

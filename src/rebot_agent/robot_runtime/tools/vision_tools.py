"""Reusable visual perception MCP Tools (`vision_detect` & `vision_segment`).

1. `vision_detect` — 3-tier multi-backend visual detection:
   - Tier 1 (`face`): OpenCV YuNet (~230KB ONNX) -> YOLOv8n `person` upper-head fallback
   - Tier 2 (`yolo`): YOLOv8n-320 (RKNN NPU -> ONNX CPU) with ZH/EN COCO-80 alias matching
   - Tier 3 (`vlm`):  Optional multimodal VLM open-vocabulary bounding-box grounding

2. `vision_segment` — Offline/edge FastSAM instance segmentation (`fastsam_s.onnx` / `.rknn`):
   - `everything`: Set-of-Mark whole-scene segmentation with numbered translucent mask overlay
   - `point`:      foreground (`1`) / background (`0`) normalized point-prompt segmentation
   - `box`:        bounding-box prompt segmentation (chains directly from `vision_detect`)
   - `text`:       semantic query segmentation (routes `query` through `UnifiedObjectDetector` -> FastSAM box mask)
   - Returns tight `bbox_norm`, pixel-mass `centroid_norm`, oriented `rotated_box` (grasp angle), and `polygon_norm`.

Both tools are strictly read-only (`SafetyLevel.READ_ONLY`, `SideEffectLevel.NONE`): they never acquire
the exclusive `ARM_MOTION` lock, so they can run standalone or concurrently with active visual tracking.
"""

from __future__ import annotations

import asyncio
import base64
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, field_validator

from rebot_agent.robot_runtime.tools.camera_tools import (
    MAX_SAVED_CAPTURES,
    _save_snapshot_jpeg,
    resolve_captures_dir,
)
from rebot_agent.robot_runtime.tools.models import (
    ToolCallResult,
    ToolExecutionMode,
    ToolMediaAttachment,
    ToolSpec,
)
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import HardwareResource, SafetyLevel, SideEffectLevel
from rebot_agent.vision.detectors import draw_detections_overlay
from rebot_agent.vision.fastsam import draw_segments_overlay, encode_label_map_png

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


class VisionDetectInput(BaseModel):
    query: str = Field(
        default="",
        description=(
            "要检测的目标名称或语义，支持："
            "人脸（'face' / '人脸' / '我的脸'）、常见物体（'水杯' / 'cup' / '瓶子' / '手机' / '人' / '猫' 等 COCO 80 类）、"
            "或任意自定义描述（如 '红色魔方' / '左边白色杯子'）。留空返回画面中全部可见目标。"
        ),
    )
    detector: Literal["auto", "face", "yolo", "vlm"] = Field(
        default="auto",
        description=(
            "检测后端选择：auto（默认智能路由：人脸用 YuNet、常见物体用 YOLOv8n、非 COCO 用 VLM 兜底）| "
            "face（强制人脸检测）| yolo（强制 YOLOv8n）| vlm（强制多模态 VLM 开放词表框选）。"
        ),
    )
    conf_thresh: float | None = Field(
        default=None,
        ge=0.05,
        le=0.95,
        description="可选置信度阈值覆盖（默认按检测器配置：YOLO 0.30 / 人脸 0.65）。",
    )
    max_results: int = Field(default=10, ge=1, le=30, description="最多返回的检测目标数量。")
    save_annotated: bool = Field(
        default=True,
        description="是否保存带编号目标框的标注快照到 captures 目录并返回预览 URL。",
    )
    return_image: bool = Field(
        default=False,
        description="是否通过 MCP ImageContent 返回带框标注图像（便于多模态 Agent 直接查看或复核定框）。",
    )


class VisionSegmentInput(BaseModel):
    mode: Literal["auto", "everything", "point", "box", "text"] = Field(
        default="auto",
        description=(
            "FastSAM 分割提示模式："
            "auto（自动推导：有 points->point，有 bbox->box，有 query->text，均无->everything）| "
            "everything（全图实例分割，生成带编号 [0],[1]... 的 Set-of-Mark 分割掩码）| "
            "point（点提示分割，配合归一化 points 与可选 point_labels）| "
            "box（框提示分割，配合归一化 bbox=[x1,y1,x2,y2]，可直接串联 vision_detect 输出）| "
            "text（文本语义分割，先用检测器定位 query 再经 FastSAM 精确抠出像素级掩码）。"
        ),
    )
    query: str = Field(
        default="",
        description="[text/auto] 要分割的目标名称或语义描述（如 '水杯' / 'bottle' / 'face' / '红色胶带'）。",
    )
    points: list[tuple[float, float]] | None = Field(
        default=None,
        description="[point/auto] 归一化点提示坐标列表 [[x, y], ...]，每个坐标均在 [0.0, 1.0] 范围内。",
    )
    point_labels: list[int] | None = Field(
        default=None,
        description="[point/auto] 与 points 一一对应的点标签：1=前景目标点，0=背景排除点（省略时默认全为 1）。",
    )
    bbox: tuple[float, float, float, float] | None = Field(
        default=None,
        description="[box/auto] 归一化提示框 [x1, y1, x2, y2]（范围 [0.0, 1.0]），可直接传入 vision_detect 返回的 bbox_norm。",
    )
    detector: Literal["auto", "face", "yolo", "vlm"] = Field(
        default="auto",
        description="[text] 文本引导模式下前置检测器的后端选择（auto | face | yolo | vlm）。",
    )
    image_path: str | None = Field(
        default=None,
        description="可选：复用 captures 目录中已保存快照的文件名或路径；留空则抓取当前实时摄像头画面。",
    )
    conf_thresh: float | None = Field(
        default=None,
        ge=0.05,
        le=0.95,
        description="可选 FastSAM 置信度阈值（默认 0.40）。",
    )
    iou_thresh: float | None = Field(
        default=None,
        ge=0.10,
        le=0.95,
        description="可选 FastSAM NMS IoU 阈值（默认 0.70）。",
    )
    min_area_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=0.50,
        description="可选最小掩码面积占比过滤（默认 0.002，过滤极小噪点）。",
    )
    max_masks: int = Field(
        default=15,
        ge=1,
        le=50,
        description="最多返回的分割实例数量（默认 15）。",
    )
    include_polygon: bool = Field(
        default=True,
        description="是否在结果中附带简化后的归一化外轮廓多边形 polygon_norm。",
    )
    save_annotated: bool = Field(
        default=True,
        description="是否保存半透明彩色掩码与编号标注图到 captures 目录并返回预览 URL。",
    )
    save_label_map: bool = Field(
        default=False,
        description="是否保存 8-bit 索引掩码 PNG（0=背景，i+1=第 i 个分割实例）到 captures 目录。",
    )
    return_image: bool = Field(
        default=False,
        description="是否通过 MCP ImageContent 返回彩色掩码标注图像（便于多模态 Agent 直接查看并按编号挑选目标）。",
    )

    @field_validator("points")
    @classmethod
    def _validate_points(cls, value: list[tuple[float, float]] | None) -> list[tuple[float, float]] | None:
        if value is None:
            return None
        if len(value) == 0:
            return None
        if len(value) > 16:
            raise ValueError("points 最多支持 16 个点提示。")
        for x, y in value:
            if not (0.0 <= float(x) <= 1.0 and 0.0 <= float(y) <= 1.0):
                raise ValueError(f"点提示坐标 ({x}, {y}) 超出归一化范围 [0.0, 1.0]。")
        return value

    @field_validator("point_labels")
    @classmethod
    def _validate_point_labels(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        for lbl in value:
            if int(lbl) not in (0, 1):
                raise ValueError(f"point_labels 仅支持 0（背景）或 1（前景），收到 {lbl}。")
        return [int(v) for v in value]

    @field_validator("bbox")
    @classmethod
    def _validate_bbox(
        cls, value: tuple[float, float, float, float] | None
    ) -> tuple[float, float, float, float] | None:
        if value is None:
            return None
        x1, y1, x2, y2 = [float(v) for v in value]
        if not all(0.0 <= v <= 1.0 for v in (x1, y1, x2, y2)):
            raise ValueError(f"bbox 坐标 {value} 超出归一化范围 [0.0, 1.0]。")
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"bbox 必须满足 x2 > x1 且 y2 > y1，收到 {value}。")
        return (x1, y1, x2, y2)


def _encode_mcp_preview_jpeg(vis_bgr: np.ndarray, *, max_width: int = 960, quality: int = 80) -> bytes | None:
    """Encode a compact aspect-preserving JPEG suitable for MCP ImageContent attachments."""
    h, w = vis_bgr.shape[:2]
    img = vis_bgr
    if w > max_width > 0:
        scale = max_width / float(w)
        img = cv2.resize(vis_bgr, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok_enc, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok_enc else None


def _save_label_map_png(captures_dir: Path, png_bytes: bytes) -> tuple[Path, str]:
    ts = time.strftime("%Y%m%d_%H%M%S")
    fname = f"seg_mask_{ts}_{uuid.uuid4().hex[:6]}.png"
    out_path = captures_dir / fname
    out_path.write_bytes(png_bytes)

    existing = sorted(captures_dir.glob("seg_mask_*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in existing[MAX_SAVED_CAPTURES:]:
        try:
            stale.unlink(missing_ok=True)
        except OSError:
            pass
    return out_path, fname


def _load_capture_frame(rt: RobotRuntime, image_path: str) -> tuple[np.ndarray | None, str, str]:
    """Load an image file strictly confined to the runtime's isolated captures directory."""
    captures_dir = resolve_captures_dir(rt).resolve()
    raw = image_path.strip()
    candidate = Path(raw)
    if not candidate.is_absolute():
        by_name = (captures_dir / candidate.name).resolve() if candidate.parent == Path(".") else None
        if by_name is not None and by_name.is_file():
            target = by_name
        else:
            target = (rt.root_dir / candidate).resolve()
    else:
        target = candidate.resolve()

    if not target.is_relative_to(captures_dir):
        return None, "", f"安全限制：image_path 仅允许读取 captures 目录内文件（收到 {image_path}）。"
    if not target.is_file():
        return None, "", f"未找到指定快照文件：{image_path}。"
    frame = cv2.imread(str(target), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        return None, "", f"无法解码快照图像：{image_path}。"
    return frame, f"capture:{target.name}", ""


def register_vision_tools(rt: RobotRuntime, registry: ToolRegistry) -> None:
    """Register reusable `vision_detect` and `vision_segment` tools into `ToolRegistry`."""

    async def _vision_detect(args: dict[str, Any], _caller: Any) -> ToolCallResult:
        params = VisionDetectInput.model_validate(args)
        frame, _, meta = await asyncio.to_thread(rt.calibration.camera.capture_frames)
        source = str(meta.get("source", ""))
        if not meta.get("live") or (source.startswith("mock_") and not rt.robot.is_simulation):
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="CAMERA_CAPTURE_FAILED",
                message=str(meta.get("error") or "无法获取实时摄像头画面，请检查 USB 摄像头连接。"),
                data={"camera_meta": meta},
            )

        det_res = await rt.object_detector.detect_async(
            frame,
            query=params.query,
            detector=params.detector,
            conf_thresh=params.conf_thresh,
            max_results=params.max_results,
        )
        rt.object_detector.cache_detection_frame(frame, meta, det_res)

        saved_path: str | None = None
        filename: str | None = None
        preview_url: str | None = None
        media: list[ToolMediaAttachment] = []

        if params.save_annotated or params.return_image:
            vis = await asyncio.to_thread(
                draw_detections_overlay,
                frame,
                det_res.detections,
                best_index=0 if det_res.best_match is not None else None,
            )
            ok_enc, buf = await asyncio.to_thread(
                cv2.imencode, ".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
            )
            if ok_enc:
                jpeg_bytes = buf.tobytes()
                if params.save_annotated:
                    captures_dir = resolve_captures_dir(rt)
                    path_obj, filename = await asyncio.to_thread(
                        _save_snapshot_jpeg, captures_dir, jpeg_bytes
                    )
                    saved_path = str(path_obj)
                    preview_url = f"/api/v1/hardware/camera/captures/{filename}"
                if params.return_image:
                    media.append(
                        ToolMediaAttachment(
                            mime_type="image/jpeg",
                            data_base64=base64.b64encode(jpeg_bytes).decode("ascii"),
                            label="vision_detect_annotated",
                        )
                    )

        payload = det_res.model_dump()
        payload.update(
            {
                "camera_source": source,
                "captured_at": round(time.time(), 3),
                "saved_path": saved_path,
                "filename": filename,
                "preview_url": preview_url,
                "count": len(det_res.detections),
            }
        )
        return ToolCallResult(
            ok=True,
            status="success",
            error_code="OK",
            message=det_res.message,
            data=payload,
            media=media,
        )

    async def _vision_segment(args: dict[str, Any], _caller: Any) -> ToolCallResult:
        params = VisionSegmentInput.model_validate(args)

        # 1. Acquire image frame (existing capture snapshot OR live camera)
        if params.image_path:
            frame, source, path_err = await asyncio.to_thread(_load_capture_frame, rt, params.image_path)
            if frame is None:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="INVALID_IMAGE_PATH",
                    message=path_err,
                )
        else:
            frame, _, meta = await asyncio.to_thread(rt.calibration.camera.capture_frames)
            source = str(meta.get("source", ""))
            if not meta.get("live") or (source.startswith("mock_") and not rt.robot.is_simulation):
                return ToolCallResult(
                    ok=False,
                    status="failed",
                    error_code="CAMERA_CAPTURE_FAILED",
                    message=str(meta.get("error") or "无法获取实时摄像头画面，请检查 USB 摄像头连接。"),
                    data={"camera_meta": meta},
                )

        # 2. Resolve prompt mode & validate required prompt fields
        q_clean = params.query.strip()
        resolved_mode = params.mode
        if resolved_mode == "auto":
            if params.points:
                resolved_mode = "point"
            elif params.bbox is not None:
                resolved_mode = "box"
            elif q_clean:
                resolved_mode = "text"
            else:
                resolved_mode = "everything"

        if resolved_mode == "point" and not params.points:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="INVALID_PARAMS",
                message="mode='point' 时必须提供至少一个归一化点提示 points=[[x, y], ...]。",
            )
        if resolved_mode == "box" and params.bbox is None:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="INVALID_PARAMS",
                message="mode='box' 时必须提供归一化提示框 bbox=[x1, y1, x2, y2]。",
            )
        if resolved_mode == "text" and not q_clean:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="INVALID_PARAMS",
                message="mode='text' 时必须提供目标语义 query（如 '水杯' / 'face'）。",
            )

        # 3. Optional text-guided detector grounding -> box prompts for FastSAM
        prompt_boxes: list[tuple[float, float, float, float]] | None = None
        box_labels: list[tuple[str, str]] | None = None
        detector_used = ""
        extra_warnings: list[str] = []
        seg_mode = resolved_mode

        if resolved_mode == "text":
            det_res = await rt.object_detector.detect_async(
                frame,
                query=q_clean,
                detector=params.detector,
                max_results=params.max_masks,
            )
            detector_used = det_res.detector_used
            extra_warnings.extend(det_res.warnings)
            if det_res.detections:
                prompt_boxes = [d.bbox_norm for d in det_res.detections]
                box_labels = [(d.label, d.label_zh or d.label) for d in det_res.detections]
            else:
                seg_mode = "text_fallback_everything"
                extra_warnings.append(
                    f"前置检测器未定位到「{q_clean}」，已自动回退为 FastSAM 全图分割供编号挑选。"
                )
        elif resolved_mode == "box" and params.bbox is not None:
            prompt_boxes = [params.bbox]

        # 4. Run FastSAM ONNX/RKNN segmentation in worker thread (never block asyncio loop)
        seg_res, masks = await asyncio.to_thread(
            rt.segmenter.segment,
            frame,
            prompt_mode=seg_mode,
            points=params.points,
            point_labels=params.point_labels,
            bbox=params.bbox,
            boxes=prompt_boxes if resolved_mode == "text" else None,
            box_labels=box_labels,
            query=q_clean,
            detector_used=detector_used,
            conf_thresh=params.conf_thresh,
            iou_thresh=params.iou_thresh,
            max_masks=params.max_masks,
            min_area_ratio=params.min_area_ratio,
            include_polygon=params.include_polygon,
        )
        if extra_warnings:
            seg_res = seg_res.model_copy(update={"warnings": [*extra_warnings, *seg_res.warnings]})

        if not seg_res.ok:
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="FASTSAM_UNAVAILABLE",
                message=seg_res.message or "FastSAM 模型未就绪或推理失败。",
                data={
                    **seg_res.model_dump(),
                    "camera_source": source,
                    "fastsam_status": rt.segmenter.status_summary(),
                },
            )

        # 5. Optional Set-of-Mark annotated overlay JPEG + optional 8-bit label map PNG
        saved_path: str | None = None
        filename: str | None = None
        preview_url: str | None = None
        label_map_path: str | None = None
        label_map_url: str | None = None
        media: list[ToolMediaAttachment] = []

        if params.save_annotated or params.return_image:
            vis = await asyncio.to_thread(
                draw_segments_overlay,
                frame,
                seg_res.segments,
                masks,
                best_index=0 if seg_res.best_match is not None else None,
                prompt_points=params.points if resolved_mode == "point" else None,
                prompt_point_labels=params.point_labels if resolved_mode == "point" else None,
                prompt_boxes=prompt_boxes,
            )
            ok_enc, buf = await asyncio.to_thread(
                cv2.imencode, ".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 84]
            )
            if ok_enc:
                jpeg_bytes = buf.tobytes()
                if params.save_annotated:
                    captures_dir = resolve_captures_dir(rt)
                    path_obj, filename = await asyncio.to_thread(
                        _save_snapshot_jpeg, captures_dir, jpeg_bytes
                    )
                    saved_path = str(path_obj)
                    preview_url = f"/api/v1/hardware/camera/captures/{filename}"
                if params.return_image:
                    mcp_jpeg = await asyncio.to_thread(_encode_mcp_preview_jpeg, vis)
                    if mcp_jpeg:
                        media.append(
                            ToolMediaAttachment(
                                mime_type="image/jpeg",
                                data_base64=base64.b64encode(mcp_jpeg).decode("ascii"),
                                label="vision_segment_annotated",
                            )
                        )

        if params.save_label_map and masks:
            img_h, img_w = frame.shape[:2]
            png_bytes = await asyncio.to_thread(encode_label_map_png, masks, img_h, img_w)
            if png_bytes:
                captures_dir = resolve_captures_dir(rt)
                lm_path, lm_name = await asyncio.to_thread(_save_label_map_png, captures_dir, png_bytes)
                label_map_path = str(lm_path)
                label_map_url = f"/api/v1/hardware/camera/captures/{lm_name}"

        payload = seg_res.model_dump()
        payload.update(
            {
                "camera_source": source,
                "captured_at": round(time.time(), 3),
                "saved_path": saved_path,
                "filename": filename,
                "preview_url": preview_url,
                "label_map_path": label_map_path,
                "label_map_url": label_map_url,
                "count": len(seg_res.segments),
            }
        )
        return ToolCallResult(
            ok=True,
            status="success",
            error_code="OK",
            message=seg_res.message,
            data=payload,
            media=media,
        )

    registry.register_native(
        ToolSpec(
            name="vision_detect",
            canonical_id="runtime.vision_detect",
            title="通用视觉目标与人脸检测",
            description=(
                "对当前实时摄像头画面执行快速目标/人脸检测，返回结构化归一化目标框 bbox_norm ([x1,y1,x2,y2])、中心点与类别。"
                "支持三级融合：人脸（YuNet 离线检测）、常见 80 类物体（YOLOv8n RKNN/ONNX）与任意非 COCO 物体（VLM 开放词表兜底）。"
                "可复用于视觉跟拍初始锁框、桌面物体识别与单步镜头对准。"
            ),
            category="vision",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
            required_resources=[HardwareResource.RGBD_CAMERA],
            required_hardware=["camera"],
            timeout_sec=15.0,
            tags=["vision", "detect", "yolo", "face", "bbox", "grounding"],
        ),
        _vision_detect,
        input_model=VisionDetectInput,
    )

    registry.register_native(
        ToolSpec(
            name="vision_segment",
            canonical_id="runtime.vision_segment",
            title="FastSAM 通用图像实例分割",
            description=(
                "使用本地 FastSAM-s（ONNX/RKNN）模型对当前摄像头画面或 captures 快照执行像素级实例分割，"
                "支持全图 Set-of-Mark 分割（everything）、点提示（point）、框提示（box，可直接串联 vision_detect）与文本语义分割（text）。"
                "返回每个分割实例的精确紧致框 bbox_norm、像素质心 centroid_norm、最小外接旋转框朝向 rotated_box（抓取角度）与归一化轮廓多边形 polygon_norm；"
                "传 return_image=true 可通过 MCP ImageContent 直接查看带彩色掩码与 [0],[1]... 编号的标注图。"
            ),
            category="vision",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
            required_resources=[HardwareResource.RGBD_CAMERA],
            required_hardware=["camera"],
            timeout_sec=30.0,
            tags=["vision", "segment", "fastsam", "sam", "mask", "polygon", "grasp"],
        ),
        _vision_segment,
        input_model=VisionSegmentInput,
    )

"""Reusable multi-backend visual detection MCP Tool (`vision_detect`).

Supports 3-tier fusion:
- Tier 1 (`face`): OpenCV YuNet (~230KB ONNX) -> YOLOv8n `person` upper-head fallback
- Tier 2 (`yolo`): YOLOv8n-320 (RKNN NPU -> ONNX CPU) with ZH/EN COCO-80 alias matching
- Tier 3 (`vlm`):  Optional multimodal VLM open-vocabulary bounding-box grounding

Read-only (`SafetyLevel.READ_ONLY`, `SideEffectLevel.NONE`): never acquires exclusive
`ARM_MOTION` lock, so it can run standalone or even while background visual tracking is active.
"""

from __future__ import annotations

import asyncio
import base64
import time
from typing import TYPE_CHECKING, Any, Literal

import cv2
from pydantic import BaseModel, Field

from rebot_agent.robot_runtime.tools.camera_tools import _save_snapshot_jpeg, resolve_captures_dir
from rebot_agent.robot_runtime.tools.models import (
    ToolCallResult,
    ToolExecutionMode,
    ToolMediaAttachment,
    ToolSpec,
)
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import HardwareResource, SafetyLevel, SideEffectLevel
from rebot_agent.vision.detectors import draw_detections_overlay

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


def register_vision_tools(rt: RobotRuntime, registry: ToolRegistry) -> None:
    """Register reusable `vision_detect` tool into `ToolRegistry`."""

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

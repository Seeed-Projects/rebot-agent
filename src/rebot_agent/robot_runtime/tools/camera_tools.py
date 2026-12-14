"""Camera frame capture MCP Tool (`camera_capture`).

Provides fast, read-only access to the live USB (or simulation) camera image frame:
- Emits native MCP `ImageContent` (`image/jpeg`) so multimodal Agent Harnesses
  (Pydantic AI, Claude Code, Codex, external MCP clients) can inspect the frame directly.
- Saves a timestamped JPEG snapshot under `<data_dir>/captures/` (auto-pruned) and returns
  both local file path and Web preview URL `/api/v1/hardware/camera/captures/<filename>`.
"""

from __future__ import annotations

import asyncio
import base64
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.calibration.camera import list_usb_video_devices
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

MAX_SAVED_CAPTURES = 20


class CameraCaptureInput(BaseModel):
    view: Literal["primary", "left", "right", "stereo"] = Field(
        default="primary",
        description="画面视角：primary（主/左目）、left（左目）、right（右目，仅双目）、stereo（左右并排双目）。",
    )
    device: int | None = Field(
        default=None,
        ge=0,
        le=64,
        description="可选单次指定 USB 设备号（对应 /dev/videoN）；不填则使用当前已配置的摄像头设备。",
    )
    max_width: int = Field(
        default=640,
        ge=160,
        le=1920,
        description="输出 JPEG 最大宽度（像素），等比缩放以控制传输体积。",
    )
    jpeg_quality: int = Field(
        default=80,
        ge=30,
        le=95,
        description="JPEG 压缩质量（30~95）。",
    )
    save_snapshot: bool = Field(
        default=True,
        description="是否将抓拍帧保存到本地 captures 目录并返回文件路径与预览 URL。",
    )
    include_base64: bool = Field(
        default=False,
        description="是否在 JSON data 中额外附带 image_base64/data_url（MCP 通道默认已通过原生 ImageContent 返回图像，一般无需开启）。",
    )
    draw_corners_overlay: bool = Field(
        default=False,
        description="是否在画面上叠加 ChArUco 标定角点检测标注。",
    )


def resolve_captures_dir(rt: RobotRuntime) -> Path:
    """Resolve isolated captures directory under the active runtime data_dir."""
    data_dir = Path(rt.config.system.data_dir)
    if not data_dir.is_absolute():
        data_dir = rt.root_dir / data_dir
    captures_dir = data_dir / "captures"
    captures_dir.mkdir(parents=True, exist_ok=True)
    return captures_dir


def _save_snapshot_jpeg(captures_dir: Path, jpeg_bytes: bytes) -> tuple[Path, str]:
    ts = time.strftime("%Y%m%d_%H%M%S")
    fname = f"cam_{ts}_{uuid.uuid4().hex[:6]}.jpg"
    out_path = captures_dir / fname
    out_path.write_bytes(jpeg_bytes)

    # Auto-prune oldest snapshots to avoid unbounded disk growth
    existing = sorted(captures_dir.glob("cam_*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in existing[MAX_SAVED_CAPTURES:]:
        try:
            stale.unlink(missing_ok=True)
        except OSError:
            pass
    return out_path, fname


def register_camera_tools(rt: RobotRuntime, registry: ToolRegistry) -> None:
    """Register `camera_capture` tool into `ToolRegistry`."""

    async def _camera_capture(args: dict[str, Any], _caller: Any) -> ToolCallResult:
        params = CameraCaptureInput.model_validate(args)
        allow_mock = bool(rt.robot.is_simulation)
        jpeg_bytes, width, height, meta = await asyncio.to_thread(
            rt.calibration.camera.capture_frame_jpeg,
            view=params.view,
            max_width=params.max_width,
            jpeg_quality=params.jpeg_quality,
            device=params.device,
            draw_corners=params.draw_corners_overlay,
            allow_mock=allow_mock,
        )
        usb_devices = await asyncio.to_thread(list_usb_video_devices)
        cam_cfg = rt.calibration.camera.config

        if not jpeg_bytes:
            err_msg = str(meta.get("error") or "摄像头抓拍失败，请检查 USB 摄像头连接或设备号配置。")
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="CAMERA_CAPTURE_FAILED",
                message=err_msg,
                data={
                    "source": meta.get("source", cam_cfg.source_type.value),
                    "camera_mode": meta.get("camera_mode", cam_cfg.camera_mode.value),
                    "configured_device": cam_cfg.left_device,
                    "requested_device": params.device,
                    "usb_devices": usb_devices,
                    "meta": meta,
                },
            )

        b64_data = base64.b64encode(jpeg_bytes).decode("ascii")
        saved_path: str | None = None
        filename: str | None = None
        preview_url: str | None = None
        if params.save_snapshot:
            captures_dir = resolve_captures_dir(rt)
            path_obj, filename = await asyncio.to_thread(_save_snapshot_jpeg, captures_dir, jpeg_bytes)
            saved_path = str(path_obj)
            preview_url = f"/api/v1/hardware/camera/captures/{filename}"

        used_device = meta.get("device")
        if used_device is None and cam_cfg.source_type.value.startswith("usb"):
            used_device = cam_cfg.left_device

        data: dict[str, Any] = {
            "source": meta.get("source", cam_cfg.source_type.value),
            "camera_mode": meta.get("camera_mode", cam_cfg.camera_mode.value),
            "view": meta.get("view", params.view),
            "device": used_device,
            "configured_left_device": cam_cfg.left_device,
            "configured_right_device": cam_cfg.right_device,
            "width": width,
            "height": height,
            "capture_width": int(meta.get("actual_width") or width),
            "capture_height": int(meta.get("actual_height") or height),
            "reported_fps": meta.get("reported_fps", float(cam_cfg.fps)),
            "measured_fps": meta.get("measured_fps", 0.0),
            "fourcc": meta.get("fourcc", ""),
            "mime_type": "image/jpeg",
            "bytes_size": len(jpeg_bytes),
            "live": bool(meta.get("live", True)),
            "captured_at": round(time.time(), 3),
            "saved_path": saved_path,
            "filename": filename,
            "preview_url": preview_url,
            "has_mcp_image": True,
        }
        if "charuco_valid" in meta:
            data["charuco_valid"] = meta["charuco_valid"]
            data["charuco_corners"] = meta["charuco_corners"]
            data["charuco_markers"] = meta["charuco_markers"]
        if params.include_base64:
            data["image_base64"] = b64_data
            data["data_url"] = f"data:image/jpeg;base64,{b64_data}"

        dev_desc = f"/dev/video{used_device}" if isinstance(used_device, int) else str(data["source"])
        return ToolCallResult(
            ok=True,
            status="success",
            message=f"已获取摄像头实时画面（{width}×{height}, {dev_desc}, {len(jpeg_bytes)} bytes）。",
            data=data,
            media=[
                ToolMediaAttachment(
                    mime_type="image/jpeg",
                    data_base64=b64_data,
                    label=f"camera_{params.view}",
                )
            ],
        )

    registry.register_native(
        ToolSpec(
            name="camera_capture",
            canonical_id="runtime.camera_capture",
            title="获取摄像头实时画面",
            description=(
                "直接抓取当前 USB 摄像头实时画面并返回图像（通过 MCP ImageContent 原生传给多模态 Agent，"
                "同时保存快照文件并返回尺寸、设备号与预览 URL）。"
                "支持 view=primary|left|right|stereo，也可通过 device 参数临时指定 /dev/videoN 设备号。"
            ),
            category="vision",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
            required_resources=[HardwareResource.RGBD_CAMERA],
            required_hardware=["camera"],
            timeout_sec=10.0,
            tags=["camera", "image", "capture", "snapshot", "vision"],
        ),
        _camera_capture,
        input_model=CameraCaptureInput,
    )

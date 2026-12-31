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

from rebot_agent.robot_runtime.services.captures import (
    _save_snapshot_jpeg,
    record_capture_metadata,
    resolve_captures_dir,
)


class CameraCaptureInput(BaseModel):
    camera: str = Field(
        default="auto",
        description=(
            "要抓拍的摄像头：auto（自动路由，有全局摄像头时优先全局视角，无全局时用腕部）| "
            "wrist（强制腕部摄像头）| global（强制全局固定摄像头）| 或具体外设 camera_id。"
        ),
    )
    view: Literal["primary", "left", "right", "stereo"] = Field(
        default="primary",
        description="画面视角：primary（主/左目）、left（左目）、right（右目，仅双目）、stereo（左右并排双目）。",
    )
    include_depth_preview: bool = Field(
        default=False,
        description="若目标摄像头具备深度能力（RGB-D），是否同时附带一张深度伪彩预览图。",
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


def register(rt: RobotRuntime, registry: ToolRegistry) -> None:
    """Register `camera_capture` tool into `ToolRegistry`."""

    async def _camera_capture(args: dict[str, Any], _caller: Any) -> ToolCallResult:
        params = CameraCaptureInput.model_validate(args)
        allow_mock = bool(rt.robot.is_simulation)
        cam_cfg = rt.calibration.camera.config
        cameras_hub = getattr(rt, "cameras", None)
        explicit_cam = (params.camera or "auto").strip()
        cam_override = rt.calibration.camera._capture_frames_is_overridden()
        use_hub = (
            params.device is None
            and cameras_hub is not None
            and not cam_override
            and (
                explicit_cam.lower() not in ("", "auto")
                or (
                    len(cameras_hub.list_camera_ids()) > 1
                    and not params.draw_corners_overlay
                )
            )
        )

        selected_src = None
        if use_hub and cameras_hub is not None:
            selected_src = cameras_hub.resolve_camera(explicit_cam, purpose="inspect")
            if selected_src is None:
                avail = cameras_hub.list_camera_ids()
                return ToolCallResult(
                    ok=False,
                    status="failed",
                    error_code="HARDWARE_UNAVAILABLE",
                    message=f"未找到匹配的摄像头 '{params.camera}'（当前已装配：{', '.join(avail) if avail else '无'}）。",
                    data={"requested_camera": params.camera, "available_cameras": avail},
                )
            if params.draw_corners_overlay:
                jpeg_bytes, meta = await asyncio.to_thread(
                    rt.calibration.render_preview_jpeg,
                    camera_id=selected_src.camera_id,
                    draw_corners=True,
                )
                width, height = int(meta.get("actual_width") or 640), int(meta.get("actual_height") or 480)
            else:
                jpeg_bytes, width, height, meta = await asyncio.to_thread(
                    selected_src.capture_jpeg,
                    view=params.view,
                    max_width=params.max_width,
                    jpeg_quality=params.jpeg_quality,
                )
                if not allow_mock and str(meta.get("source", "")).startswith("mock_"):
                    jpeg_bytes = b""
                    meta["live"] = False
                    meta["error"] = "当前摄像头仍为仿真模式（mock），请先切换到真实设备。"
        else:
            jpeg_bytes, width, height, meta = await asyncio.to_thread(
                rt.calibration.camera.capture_frame_jpeg,
                view=params.view,
                max_width=params.max_width,
                jpeg_quality=params.jpeg_quality,
                device=params.device,
                draw_corners=params.draw_corners_overlay,
                allow_mock=allow_mock,
            )
            if cameras_hub is not None:
                selected_src = cameras_hub.resolve_camera(explicit_cam, purpose="inspect")
        usb_devices = await asyncio.to_thread(list_usb_video_devices)

        if not jpeg_bytes:
            err_msg = str(meta.get("error") or "摄像头抓拍失败，请检查 USB 摄像头连接或设备号配置。")
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="CAMERA_CAPTURE_FAILED",
                message=err_msg,
                data={
                    "camera_id": selected_src.camera_id if selected_src else None,
                    "requested_camera": params.camera,
                    "source": meta.get("source", cam_cfg.source_type.value),
                    "camera_mode": meta.get("camera_mode", cam_cfg.camera_mode.value),
                    "configured_device": cam_cfg.left_device,
                    "requested_device": params.device,
                    "usb_devices": usb_devices,
                    "meta": meta,
                },
            )

        b64_data = base64.b64encode(jpeg_bytes).decode("ascii")
        arm_ee_pose_dict: dict[str, Any] | None = None
        if rt.robot.is_online():
            try:
                arm_st = await asyncio.to_thread(rt.robot.read_arm_state)
                arm_ee_pose_dict = {
                    "x": round(float(arm_st.ee_pose.x), 5),
                    "y": round(float(arm_st.ee_pose.y), 5),
                    "z": round(float(arm_st.ee_pose.z), 5),
                    "roll": round(float(arm_st.ee_pose.roll), 5),
                    "pitch": round(float(arm_st.ee_pose.pitch), 5),
                    "yaw": round(float(arm_st.ee_pose.yaw), 5),
                    "frame_id": str(arm_st.ee_pose.frame_id or "base_link"),
                    "unit": str(arm_st.ee_pose.unit or "m"),
                }
            except Exception:
                arm_ee_pose_dict = None

        used_device = meta.get("device")
        if used_device is None and cam_cfg.source_type.value.startswith("usb"):
            used_device = cam_cfg.left_device

        cam_id_used = str(
            meta.get("camera_id") or (selected_src.camera_id if selected_src else "camera")
        )
        mount_used = str(
            meta.get("mount_mode") or (selected_src.mount_mode if selected_src else "eye_in_hand")
        )
        modality_used = str(
            meta.get("modality") or (selected_src.modality if selected_src else "rgb")
        )

        saved_path: str | None = None
        filename: str | None = None
        preview_url: str | None = None
        captured_wall = round(time.time(), 3)
        if params.save_snapshot:
            captures_dir = resolve_captures_dir(rt)
            path_obj, filename = await asyncio.to_thread(_save_snapshot_jpeg, captures_dir, jpeg_bytes)
            saved_path = str(path_obj)
            preview_url = f"/api/v1/hardware/camera/captures/{filename}"
            record_capture_metadata(
                path_obj,
                {
                    "camera_id": cam_id_used,
                    "mount_mode": mount_used,
                    "modality": modality_used,
                    "width": int(width),
                    "height": int(height),
                    "captured_at": captured_wall,
                    "arm_ee_pose": arm_ee_pose_dict,
                },
            )
        media_list = [
            ToolMediaAttachment(
                mime_type="image/jpeg",
                data_base64=b64_data,
                label=f"camera_{cam_id_used}_{params.view}",
            )
        ]
        depth_preview_url: str | None = None
        if params.include_depth_preview and selected_src is not None and selected_src.has_depth:
            d_bytes, _d_meta = await asyncio.to_thread(
                selected_src.render_depth_preview_jpeg,
                max_width=params.max_width,
                jpeg_quality=params.jpeg_quality,
            )
            if d_bytes:
                if params.save_snapshot:
                    captures_dir = resolve_captures_dir(rt)
                    _, d_fname = await asyncio.to_thread(_save_snapshot_jpeg, captures_dir, d_bytes)
                    depth_preview_url = f"/api/v1/hardware/camera/captures/{d_fname}"
                media_list.append(
                    ToolMediaAttachment(
                        mime_type="image/jpeg",
                        data_base64=base64.b64encode(d_bytes).decode("ascii"),
                        label=f"camera_{cam_id_used}_depth",
                    )
                )

        data: dict[str, Any] = {
            "camera_id": cam_id_used,
            "mount_mode": mount_used,
            "modality": modality_used,
            "available_cameras": cameras_hub.list_camera_ids() if cameras_hub is not None else [cam_id_used],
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
            "captured_at": captured_wall,
            "saved_path": saved_path,
            "filename": filename,
            "preview_url": preview_url,
            "depth_preview_url": depth_preview_url,
            "arm_ee_pose": arm_ee_pose_dict,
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
            message=f"已获取摄像头 [{cam_id_used}/{mount_used}] 实时画面（{width}×{height}, {dev_desc}, {len(jpeg_bytes)} bytes）。",
            data=data,
            media=media_list,
        )

    registry.register_native(
        ToolSpec(
            guidance='- `camera_capture(camera="auto|wrist|global|<id>", view="primary|left|right|stereo", ...)`：直接抓取实时摄像头画面（支持指定腕部或全局视角，通过 MCP ImageContent 原生返回图像）',
            workflow_allowed=True,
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

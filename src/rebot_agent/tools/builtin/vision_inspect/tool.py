"""Camera scene inspection & desk object observation skill (`vision.inspect` -> MCP `vision_inspect`).

Uses real USB camera + multimodal VLM when configured (`vision_inspector`), and also refreshes
desk object observations from `ObservationAdapter`.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from pydantic import BaseModel, Field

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


class VisionInspectInput(BaseModel):
    camera: str = Field(
        default="auto",
        description="巡检所用摄像头：auto（优先全局全景视角，无全局时用腕部）| wrist（腕部）| global（全局）| 或具体 camera_id。",
    )
    query: str = Field(
        default="",
        description="可选视觉提问，如“桌面上有什么东西？”或“帮我看看前面是什么”；启用 VLM 时用于画面语义描述。",
    )
    analyze_with_vlm: bool = Field(
        default=True,
        description="是否调用已配置的摄像头视觉 VLM 对当前实时画面进行自然语言描述。",
    )
    filter_category: str | None = Field(default=None, description="可选类别或关键词过滤，如 block / cup / pen。")


class VisionInspectOutput(BaseModel):
    objects: list[dict[str, Any]]
    calibration_version: str | None
    sampled_at: float
    vlm_description: str | None = None
    vlm_model: str | None = None
    vision_source: str = "world_observation"


class VisionInspectSkill(BaseSkill[VisionInspectInput, VisionInspectOutput]):
    input_model = VisionInspectInput
    output_model = VisionInspectOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            guidance='- `vision_inspect(query=..., analyze_with_vlm=true)`：USB 摄像头画面语义描述与桌面感知',
            skill_id="vision.inspect",
            tool_name="vision_inspect",
            name="视觉画面识别与桌面感知",
            description="读取 USB 摄像头实时画面进行多模态 VLM 场景描述，并同步刷新桌面物体感知状态。",
            version="1.0.0",
            implementation_mode="hybrid",
            category="vision",
            preconditions=["rgbd_camera_online"],
            expected_postconditions=["world.objects_fresh"],
            required_resources=[HardwareResource.RGBD_CAMERA],
            required_hardware=["camera"],
            optional_hardware=["camera_calibrated"],
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
            timeout_sec=10.0,
            cancellable=True,
            concurrent_allowed=True,
        )

    async def execute(self, ctx: SkillContext, params: VisionInspectInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"
        try:
            objects, sampled_at = await asyncio.to_thread(ctx.observation.observe_objects, replace_all=True)
            if params.filter_category:
                q = params.filter_category.lower()
                objects = [
                    o for o in objects if q in o.category.lower() or q in o.label.lower() or q in o.object_id.lower()
                ]

            vlm_description: str | None = None
            vlm_model: str | None = None
            vision_source = "world_observation"
            used_camera_id: str | None = None
            used_mount_mode: str | None = None
            if params.analyze_with_vlm and ctx.vision_inspector is not None:
                try:
                    try:
                        vlm_info = await ctx.vision_inspector(
                            params.query or "桌面上有什么东西？",
                            camera=params.camera,
                        )
                    except TypeError:
                        vlm_info = await ctx.vision_inspector(params.query or "桌面上有什么东西？")
                    if isinstance(vlm_info, dict) and str(vlm_info.get("description") or "").strip():
                        vlm_description = str(vlm_info["description"]).strip()
                        vlm_model = str(vlm_info.get("model_name") or "") or None
                        vision_source = str(vlm_info.get("source") or "camera_vlm")
                        used_camera_id = vlm_info.get("camera_id")
                        used_mount_mode = vlm_info.get("mount_mode")
                except Exception:
                    vlm_description = None

            self._last_status = "idle"
            self._last_error = ""
            return SkillResult(
                ok=True,
                error_code=SkillErrorCode.OK,
                message=vlm_description or f"Detected {len(objects)} object(s) on desk.",
                output={
                    "objects": [o.model_dump() for o in objects],
                    "calibration_version": ctx.world.calibration.version,
                    "sampled_at": sampled_at,
                    "vlm_description": vlm_description,
                    "vlm_model": vlm_model,
                    "vision_source": vision_source,
                    "camera_id": used_camera_id,
                    "mount_mode": used_mount_mode,
                },
                started_at=started,
                finished_at=time.monotonic(),
            )
        except ValueError as exc:
            self._last_status = "error"
            self._last_error = str(exc)
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.CALIBRATION_INVALID,
                message=str(exc),
                started_at=started,
                finished_at=time.monotonic(),
            )
        except Exception as exc:
            self._last_status = "error"
            self._last_error = str(exc)
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.HARDWARE_ERROR,
                message=f"Vision inspection failed: {exc}",
                started_at=started,
                finished_at=time.monotonic(),
            )

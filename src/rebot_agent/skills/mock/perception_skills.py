"""Perception skills: desktop object detection and 3D spatial localization."""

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


class DetectObjectsInput(BaseModel):
    filter_category: str | None = Field(default=None, description="可选类别过滤，如 cup/pen/block")
    analyze_with_vlm: bool = Field(
        default=False,
        description="是否结合实时摄像头画面调用视觉大模型生成桌面物品描述",
    )
    query: str = Field(default="", description="用户关于桌面的视觉查询问题")


class DetectObjectsOutput(BaseModel):
    objects: list[dict[str, Any]]
    calibration_version: str | None
    sampled_at: float
    vlm_description: str | None = None
    vlm_model: str | None = None
    vision_source: str = "world_observation"


class DetectObjectsSkill(BaseSkill[DetectObjectsInput, DetectObjectsOutput]):
    input_model = DetectObjectsInput
    output_model = DetectObjectsOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="perception.detect_objects",
            name="桌面物体检测",
            description="使用 RGB-D 深度相机检测桌面上的物体并经标定矩阵转换至基座坐标系。",
            version="0.1.0",
            category="perception",
            preconditions=["rgbd_camera_online", "calibration_valid"],
            expected_postconditions=["world.objects_fresh"],
            required_resources=[HardwareResource.RGBD_CAMERA],
            required_hardware=["camera"],
            optional_hardware=["camera_calibrated"],
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
            timeout_sec=8.0,
            cancellable=True,
            concurrent_allowed=True,
        )

    async def execute(self, ctx: SkillContext, params: DetectObjectsInput) -> SkillResult:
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
            if params.analyze_with_vlm and ctx.vision_inspector is not None:
                try:
                    vlm_info = await ctx.vision_inspector(params.query or "桌面上有什么东西？")
                    if isinstance(vlm_info, dict) and str(vlm_info.get("description") or "").strip():
                        vlm_description = str(vlm_info["description"]).strip()
                        vlm_model = str(vlm_info.get("model_name") or "") or None
                        vision_source = str(vlm_info.get("source") or "camera_vlm")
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
                message=f"Object detection failed: {exc}",
                started_at=started,
                finished_at=time.monotonic(),
            )


class LocateObjectInput(BaseModel):
    target: str = Field(..., description="物体 ID、名称或类别，如 block_1 / 积木 / 水杯 / 笔")
    refresh_vision: bool = Field(default=True, description="是否触发一次实时视觉刷新")


class LocateObjectOutput(BaseModel):
    object_id: str
    label: str
    category: str
    pose: dict[str, Any]
    zone: str | None
    fragile: bool
    mass_kg: float


class LocateObjectSkill(BaseSkill[LocateObjectInput, LocateObjectOutput]):
    input_model = LocateObjectInput
    output_model = LocateObjectOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="perception.locate_object",
            name="目标空间定位",
            description="获取指定桌面目标在 base_link 下的精确 3D 坐标与所在区域。",
            version="0.1.0",
            category="perception",
            preconditions=["rgbd_camera_online", "calibration_valid"],
            expected_postconditions=["target_located"],
            required_resources=[HardwareResource.RGBD_CAMERA],
            required_hardware=["camera", "camera_calibrated"],
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
            timeout_sec=8.0,
            cancellable=True,
            concurrent_allowed=True,
        )

    async def execute(self, ctx: SkillContext, params: LocateObjectInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"
        try:
            if params.refresh_vision:
                await asyncio.to_thread(ctx.observation.observe_objects, replace_all=True)
            snap = ctx.world.snapshot()
            obj = snap.find_object(params.target)
            if obj is None:
                self._last_status = "idle"
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.OBJECT_NOT_FOUND,
                    message=f"Object '{params.target}' not found on desk.",
                    started_at=started,
                    finished_at=time.monotonic(),
                )
            self._last_status = "idle"
            self._last_error = ""
            return SkillResult(
                ok=True,
                error_code=SkillErrorCode.OK,
                message=f"Located {obj.label} ({obj.object_id}) at ({obj.pose.x:.3f}, {obj.pose.y:.3f}, {obj.pose.z:.3f}).",
                output={
                    "object_id": obj.object_id,
                    "label": obj.label,
                    "category": obj.category,
                    "pose": obj.pose.model_dump(),
                    "zone": obj.zone,
                    "fragile": obj.fragile,
                    "mass_kg": obj.mass_kg,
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
                message=str(exc),
                started_at=started,
                finished_at=time.monotonic(),
            )

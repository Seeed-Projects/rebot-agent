"""Simulation-only 3D object locate, pick, and place skills.

Honest simulation-vs-hardware isolation (Hard Invariant #8):
These skills rely on simulated/mock 3D object coordinates and are ONLY registered
when `robot.is_simulation` is True. They are NOT exposed to LLMs on real B601 hardware
until Stage-3 real 3D perception & grasp planning is implemented.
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
            skill_id="sim.locate_object",
            tool_name="locate_object",
            name="目标空间定位（仿真）",
            description="[仅仿真模式] 获取指定桌面目标在 base_link 下的 3D 坐标与所在区域。",
            version="0.1.0",
            implementation_mode="mock",
            category="simulation",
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
                message=f"Object localization failed: {exc}",
                started_at=started,
                finished_at=time.monotonic(),
            )



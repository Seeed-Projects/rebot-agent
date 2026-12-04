"""HTTP / JSON-RPC skill bridge for wrapping out-of-process Python/C++ capability services."""

from __future__ import annotations

import time
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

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


class DynamicDictModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class HttpRpcSkill(BaseSkill[DynamicDictModel, DynamicDictModel]):
    """Wraps an external HTTP JSON endpoint (e.g., C++ inference/control sidecar) as a BaseSkill."""

    input_model = DynamicDictModel
    output_model = DynamicDictModel

    def __init__(
        self,
        *,
        skill_id: str,
        name: str,
        description: str,
        endpoint_url: str,
        category: str = "external",
        version: str = "0.1.0",
        required_resources: list[HardwareResource] | None = None,
        safety_level: SafetyLevel = SafetyLevel.READ_ONLY,
        side_effect_level: SideEffectLevel = SideEffectLevel.NONE,
        timeout_sec: float = 10.0,
        input_schema_override: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self._endpoint_url = endpoint_url
        self._input_schema_override = input_schema_override
        self._manifest = SkillManifest(
            skill_id=skill_id,
            name=name,
            description=description,
            version=version,
            category=category,
            required_resources=required_resources or [],
            safety_level=safety_level,
            side_effect_level=side_effect_level,
            timeout_sec=timeout_sec,
            cancellable=True,
            concurrent_allowed=safety_level == SafetyLevel.READ_ONLY,
            transport="http_rpc",
        )

    def build_manifest(self) -> SkillManifest:
        return self._manifest

    def manifest(self) -> SkillManifest:
        m = super().manifest()
        if self._input_schema_override:
            return m.model_copy(update={"input_schema": self._input_schema_override})
        return m

    async def execute(self, ctx: SkillContext, params: DynamicDictModel) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"
        payload = params.model_dump()
        try:
            async with httpx.AsyncClient(timeout=self._manifest.timeout_sec) as client:
                resp = await client.post(
                    self._endpoint_url,
                    json={
                        "skill_id": self._manifest.skill_id,
                        "task_id": ctx.task_id,
                        "step_id": ctx.step_id,
                        "params": payload,
                    },
                )
                resp.raise_for_status()
                body = resp.json()
            self._last_status = "idle"
            ok = bool(body.get("ok", True))
            return SkillResult(
                ok=ok,
                error_code=SkillErrorCode.OK if ok else SkillErrorCode.HARDWARE_ERROR,
                message=str(body.get("message", "HTTP RPC skill completed.")),
                output=body.get("output", body) if isinstance(body, dict) else {"result": body},
                started_at=started,
                finished_at=time.monotonic(),
            )
        except Exception as exc:
            self._last_status = "error"
            self._last_error = str(exc)
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.HARDWARE_ERROR,
                message=f"HTTP RPC call failed: {exc}",
                started_at=started,
                finished_at=time.monotonic(),
            )

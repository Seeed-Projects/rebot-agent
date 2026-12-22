"""Standardized Skill SDK for pluggable embodied robotic arm capabilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Generic

from .context import SkillContext
from .models import InputT, OutputT, SkillManifest, SkillResult


class BaseSkill(ABC, Generic[InputT, OutputT]):
    """Base class for all embodied robotic arm skills."""

    input_model: type[InputT]
    output_model: type[OutputT]

    def __init__(self) -> None:
        self._dispatch_count: int = 0
        self._last_status: str = "idle"
        self._last_error: str = ""

    @property
    def dispatch_count(self) -> int:
        return self._dispatch_count

    def reset_dispatch_count(self) -> None:
        self._dispatch_count = 0

    @property
    def runtime_status(self) -> dict[str, Any]:
        return {
            "status": self._last_status,
            "dispatch_count": self._dispatch_count,
            "last_error": self._last_error,
        }

    @abstractmethod
    def build_manifest(self) -> SkillManifest: ...

    def manifest(self) -> SkillManifest:
        m = self.build_manifest()
        return m.model_copy(
            update={
                "input_schema": self.input_model.model_json_schema(),
                "output_schema": self.output_model.model_json_schema(),
            }
        )

    def validate_params(self, raw_params: dict[str, Any]) -> InputT:
        return self.input_model.model_validate(raw_params)

    async def check_preconditions(self, ctx: SkillContext, params: InputT) -> tuple[bool, str]:
        return True, "OK"

    @abstractmethod
    async def execute(self, ctx: SkillContext, params: InputT) -> SkillResult: ...

    async def on_cancel(self, ctx: SkillContext) -> None:
        ctx.cancel_event.set()

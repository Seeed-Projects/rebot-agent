"""Cancellable workflow wait primitive skill (`timing.wait` -> MCP `wait_for`).

Allows hybrid DAG workflows (`workflow.json`) to express timed waits (e.g. waiting 60s for
coffee extraction) with 50ms cancellation responsiveness and zero hardware side effects.
"""

from __future__ import annotations

import asyncio
import time

from pydantic import BaseModel, Field

from rebot_agent.skills.sdk import (
    BaseSkill,
    SafetyLevel,
    SideEffectLevel,
    SkillContext,
    SkillErrorCode,
    SkillManifest,
    SkillResult,
)


class WaitForInput(BaseModel):
    seconds: float = Field(
        default=3.0,
        ge=0.05,
        le=600.0,
        description="等待时长（秒，0.05 ~ 600.0；支持随时语音/软停/急停毫秒级中断）。",
    )
    reason: str = Field(
        default="",
        description="可选等待说明（如「等待咖啡萃取完成」）。",
    )


class WaitForOutput(BaseModel):
    requested_sec: float
    elapsed_sec: float
    reason: str = ""
    cancelled: bool = False


class WaitForSkill(BaseSkill[WaitForInput, WaitForOutput]):
    """Safe, cancellable wait primitive for multi-step hybrid workflows."""

    input_model = WaitForInput
    output_model = WaitForOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            guidance='- `wait_for(seconds=..., reason=...)`：精准可取消等待原语（供混合工作流 DAG 使用，急停/软停毫秒级退出）',
            skill_id="timing.wait",
            tool_name="wait_for",
            name="安全定时等待",
            description=(
                "在混合工作流中等待指定时长（秒），每 50ms 检查取消与急停状态，支持随时安全中断。"
            ),
            version="1.0.0",
            implementation_mode="hybrid",
            category="workflow",
            preconditions=[],
            expected_postconditions=[],
            required_resources=[],
            required_hardware=[],
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
            timeout_sec=630.0,
            cancellable=True,
            concurrent_allowed=True,
            tags=["wait", "timing", "workflow"],
        )

    async def execute(self, ctx: SkillContext, params: WaitForInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"

        target = float(params.seconds)
        deadline = started + target
        cancelled = False

        try:
            while True:
                if ctx.cancel_event.is_set() or ctx.safety.is_motion_blocked:
                    cancelled = True
                    break
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                await asyncio.sleep(min(0.05, rem))
        except asyncio.CancelledError:
            cancelled = True
            self._last_status = "cancelled"
            raise

        elapsed = round(max(0.0, time.monotonic() - started), 3)
        if cancelled:
            self._last_status = "cancelled"
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.CANCELLED,
                message=f"等待已在 {elapsed:.1f}s 时安全中止。",
                output=WaitForOutput(
                    requested_sec=target,
                    elapsed_sec=elapsed,
                    reason=params.reason,
                    cancelled=True,
                ).model_dump(),
                started_at=started,
                finished_at=time.monotonic(),
            )

        self._last_status = "idle"
        self._last_error = ""
        note = f"（{params.reason}）" if params.reason else ""
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=f"已完成等待 {elapsed:.1f} 秒{note}。",
            output=WaitForOutput(
                requested_sec=target,
                elapsed_sec=elapsed,
                reason=params.reason,
                cancelled=False,
            ).model_dump(),
            started_at=started,
            finished_at=time.monotonic(),
        )

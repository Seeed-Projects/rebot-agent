from __future__ import annotations

from typing import Any

from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ToolCallPart,
)

from rebot_agent.agent.intent_context import IntentContext
from rebot_agent.manipulation.intent_helpers import (
    parse_single_grasp_args,
    resolve_grasp_intent_priority,
)

canonical_id = "manipulation.grasp_wrist_rgb"
priority = 50


def effective_priority(ctx: IntentContext) -> int:
    decision = resolve_grasp_intent_priority(
        ctx,
        canonical_id=canonical_id,
        tool_name="grasp_wrist_rgb",
        channel="wrist_rgb",
        default_priority=priority,
    )
    return decision[0] if decision is not None else priority


def match(ctx: IntentContext) -> ModelResponse | None:
    decision = resolve_grasp_intent_priority(
        ctx,
        canonical_id=canonical_id,
        tool_name="grasp_wrist_rgb",
        channel="wrist_rgb",
        default_priority=priority,
    )
    if decision is None:
        return None
    grasp_args = parse_single_grasp_args(ctx.user_text)
    if grasp_args is None:
        return None
    miss_msg = ctx.hw_missing_reply(["wrist_camera", "rgb_camera", "gripper", "arm"], "腕部单目视觉抓取")
    if miss_msg:
        return ModelResponse(parts=[TextPart(content=miss_msg)])
    return ModelResponse(
        parts=[
            ToolCallPart(
                tool_name="grasp_wrist_rgb",
                args=grasp_args,
                tool_call_id="call_grasp_wrist_rgb",
            )
        ]
    )


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    status = str(payload.get("status") or "")
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    if call_id == "call_grasp_wrist_rgb" and status == "success":
        if data.get("termination_reason") == "dry_run_completed":
            return ModelResponse(parts=[TextPart(content="腕部单目视觉抓取试运行完成，仅跟踪和推理，未执行夹取。")])
        if payload.get("verification_outcome") == "verified" and data.get("reported_held"):
            return ModelResponse(parts=[TextPart(content="已通过腕部单目视觉抓起目标，抬升后传感器核验通过。")])
    return None

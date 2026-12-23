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

canonical_id = "manipulation.grasp_rgbd"
priority = 45


def _required_hardware(ctx: IntentContext) -> list[str]:
    for bucket in (ctx.context.tool_definitions, ctx.context.unavailable_tools):
        for item in bucket:
            if item.get("canonical_id") == canonical_id:
                req = item.get("required_hardware")
                if isinstance(req, list) and req:
                    return [str(x) for x in req]
    return ["arm", "gripper", "fixed_camera", "depth_camera", "eye_to_hand_calibrated"]


def effective_priority(ctx: IntentContext) -> int:
    decision = resolve_grasp_intent_priority(
        ctx,
        canonical_id=canonical_id,
        tool_name="grasp_rgbd",
        channel="rgbd",
        default_priority=priority,
    )
    return decision[0] if decision is not None else priority


def match(ctx: IntentContext) -> ModelResponse | None:
    decision = resolve_grasp_intent_priority(
        ctx,
        canonical_id=canonical_id,
        tool_name="grasp_rgbd",
        channel="rgbd",
        default_priority=priority,
    )
    if decision is None:
        return None
    grasp_args = parse_single_grasp_args(ctx.user_text)
    if grasp_args is None:
        return None
    miss_msg = ctx.hw_missing_reply(_required_hardware(ctx), "RGB-D 深度视觉抓取")
    if miss_msg:
        return ModelResponse(parts=[TextPart(content=miss_msg)])
    return ModelResponse(
        parts=[
            ToolCallPart(
                tool_name="grasp_rgbd",
                args=grasp_args,
                tool_call_id="call_grasp_rgbd",
            )
        ]
    )


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    status = str(payload.get("status") or "")
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    if call_id == "call_grasp_rgbd" and status == "success":
        if data.get("termination_reason") == "dry_run_completed":
            return ModelResponse(parts=[TextPart(content="RGB-D 深度视觉抓取试运行完成，仅推理规划，未执行夹取。")])
        if payload.get("verification_outcome") == "verified" and data.get("reported_held"):
            return ModelResponse(parts=[TextPart(content="已通过 RGB-D 深度视觉抓起目标，抬升后传感器核验通过。")])
    return None

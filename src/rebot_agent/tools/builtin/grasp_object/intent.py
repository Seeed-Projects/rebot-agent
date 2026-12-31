"""Unified offline intent hook for single-object grasp requests (`grasp_object`)."""

from __future__ import annotations

from typing import Any

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart

from rebot_agent.agent.intent_context import IntentContext
from rebot_agent.manipulation.intent_helpers import (
    detect_explicit_grasp_channel,
    parse_single_grasp_args,
)

canonical_id = "manipulation.grasp_object"
priority = 45


def match(ctx: IntentContext) -> ModelResponse | None:
    grasp_args = parse_single_grasp_args(ctx.user_text)
    if grasp_args is None:
        return None
    if "grasp_object" not in ctx.available_names:
        return None

    explicit_channel = detect_explicit_grasp_channel(ctx.user_text)
    if explicit_channel == "rgbd":
        miss_msg = ctx.hw_missing_reply(
            ["arm", "gripper", "depth_camera", "depth_camera_calibrated"], "RGB-D 3D 抓取"
        )
        if miss_msg:
            return ModelResponse(parts=[TextPart(content=miss_msg)])
        grasp_args["mode"] = "rgbd"
    elif explicit_channel == "rgb":
        miss_msg = ctx.hw_missing_reply(["arm", "gripper", "wrist_rgb_camera"], "腕部 RGB 抓取")
        if miss_msg:
            return ModelResponse(parts=[TextPart(content=miss_msg)])
        grasp_args["mode"] = "rgb"
    else:
        miss_msg = ctx.hw_missing_reply(["arm", "gripper", "camera"], "视觉抓取")
        if miss_msg:
            return ModelResponse(parts=[TextPart(content=miss_msg)])
        grasp_args["mode"] = "auto"

    return ModelResponse(
        parts=[
            ToolCallPart(
                tool_name="grasp_object",
                args=grasp_args,
                tool_call_id="call_grasp_object",
            )
        ]
    )


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    status = str(payload.get("status") or "")
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    if call_id == "call_grasp_object" and status == "success":
        mode_used = str(data.get("mode_used") or "")
        label = "RGB-D 深度视觉" if mode_used == "rgbd" else "已标定腕部 RGB 视觉"
        if data.get("termination_reason") == "dry_run_completed":
            return ModelResponse(parts=[TextPart(content=f"{label}抓取试运行完成，仅执行定位与规划，未下发物理运动。")])
        if payload.get("verification_outcome") == "verified" and data.get("reported_held"):
            return ModelResponse(parts=[TextPart(content=f"已通过{label}抓起目标，抬升后传感器核验通过。")])
    return None

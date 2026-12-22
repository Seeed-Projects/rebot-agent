from __future__ import annotations

from typing import Any

from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ToolCallPart,
)

from rebot_agent.agent.intent_context import (
    IntentContext,
)

canonical_id = "gripper.control"
priority = 50


def match(ctx: IntentContext) -> ModelResponse | None:
    low = ctx.low
    available_names = ctx.available_names
    wait_for_completion = ctx.wait_for_completion
    _hw_missing_reply = ctx.hw_missing_reply
    # Standalone Gripper Open / Close / Half -> gripper_control
    if any(k in low for k in ("夹爪", "爪子", "gripper")):
        if "gripper_control" in available_names:
            if any(k in low for k in ("半开", "一半", "half")):
                g_act = "half"
            elif any(k in low for k in ("闭", "合", "夹紧", "关", "close")):
                g_act = "close"
            elif any(k in low for k in ("开", "松", "释放", "open", "release")):
                g_act = "open"
            else:
                return None
            g_args: dict[str, Any] = {"action": g_act, "wait": wait_for_completion}
            if g_act == "close":
                if any(k in low for k in ("轻柔", "轻一点", "轻轻", "纸杯", "易碎", "soft", "gentle")):
                    g_args["grip_force"] = "soft"
                elif any(
                    k in low for k in ("用力", "大力", "牢固", "重物", "抓紧点", "夹紧点", "firm", "strong")
                ):
                    g_args["grip_force"] = "firm"
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="gripper_control",
                        args=g_args,
                        tool_call_id="call_grip_1",
                    )
                ]
            )
        miss_msg = _hw_missing_reply(["gripper", "arm"], "夹爪控制")
        if miss_msg:
            return ModelResponse(parts=[TextPart(content=miss_msg)])

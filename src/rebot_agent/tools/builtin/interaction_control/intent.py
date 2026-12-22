from __future__ import annotations

from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ToolCallPart,
)

from rebot_agent.agent.intent_context import (
    IntentContext,
)

canonical_id = "interaction.control"
priority = 50


def match(ctx: IntentContext) -> ModelResponse | None:
    low = ctx.low
    available_names = ctx.available_names
    wait_for_completion = ctx.wait_for_completion
    _hw_missing_reply = ctx.hw_missing_reply
    # Turn toward speaker using ReSpeaker DoA -> interaction_control(action='turn_to_speaker')
    if any(k in low for k in ("面向我", "看我这边", "转向我", "朝向我", "看着我", "turn to me", "face me")):
        if "interaction_control" in available_names:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="interaction_control",
                        args={"action": "turn_to_speaker", "speed_scale": 0.5, "wait": wait_for_completion},
                        tool_call_id="call_doa_turn_1",
                    )
                ]
            )
        miss_msg = _hw_missing_reply(["mic_array_doa", "arm"], "声源转向")
        if miss_msg:
            return ModelResponse(parts=[TextPart(content=miss_msg)])

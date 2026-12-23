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

canonical_id = "runtime.robot_state"
priority = 50


def match(ctx: IntentContext) -> ModelResponse | None:
    low = ctx.low
    available_names = ctx.available_names
    # Robot status query -> robot_state
    if any(k in low for k in ("机械臂状态", "当前状态", "设备状态", "安全状态", "robot state")):
        if "robot_state" in available_names:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="robot_state",
                        args={"scope": "robot"},
                        tool_call_id="call_state_1",
                    )
                ]
            )


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    if tname == foreground_name:
        return respond_foreground(payload)
    return None


foreground_name = "robot_state"


def match_foreground(ctx: IntentContext) -> ModelResponse | None:
    low = ctx.low
    available_names = ctx.available_names
    # 3. Pure read-only robot/safety state queries
    if "robot_state" in available_names and any(
        k in low for k in ("当前状态", "安全状态", "机械臂状态", "状态如何", "硬件状态", "有哪些硬件")
    ):
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="robot_state",
                    args={"scope": "robot"},
                    tool_call_id="call_fg_robot_state",
                )
            ]
        )


def respond_foreground(payload: dict[str, Any]) -> ModelResponse:
    msg_text = str(payload.get("message") or "").strip()
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    safety_st = (data.get("safety") or {}).get("state", "UNKNOWN")
    pose = (data.get("arm") or {}).get("ee_pose") or {}
    if pose:
        return ModelResponse(
            parts=[
                TextPart(
                    content=(
                        f"机械臂当前安全状态为 {safety_st}，"
                        f"末端位置 ({pose.get('x', 0):.2f}, {pose.get('y', 0):.2f}, {pose.get('z', 0):.2f})m。"
                    )
                )
            ]
        )
    return ModelResponse(parts=[TextPart(content=msg_text or f"当前安全状态为 {safety_st}。")])

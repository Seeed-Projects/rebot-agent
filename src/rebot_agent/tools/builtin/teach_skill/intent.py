from __future__ import annotations

from typing import Any

from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ToolCallPart,
)

from rebot_agent.agent.intent_context import (
    _TEACH_START_TRIGGERS,
    IntentContext,
    _extract_teach_goal_for_sim,
)

canonical_id = "runtime.teach_skill"
priority = 10


def match(ctx: IntentContext) -> ModelResponse | None:
    user_text = ctx.user_text
    low = ctx.low
    pending = ctx.pending
    available_names = ctx.available_names
    # 2a. Explicit teaching start in single-loop / subagent mode
    if "teach_skill" in available_names and any(k in low for k in _TEACH_START_TRIGGERS):
        t_goal = _extract_teach_goal_for_sim(user_text, pending if isinstance(pending, dict) else None)
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="teach_skill",
                    args={"action": "start", "goal": t_goal},
                    tool_call_id="call_teach_start_1",
                )
            ]
        )


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    msg_text = str(payload.get("message") or "")
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    if tname == "teach_skill":
        if payload.get("ok") and "session_id" in data:
            return ModelResponse(parts=[TextPart(content="请开始。")])
        return ModelResponse(parts=[TextPart(content=msg_text or "示教状态已更新。")])


foreground_name = "teach_control"
before_dispatch = True


def match_foreground(ctx: IntentContext) -> ModelResponse | None:
    low = ctx.low
    available_names = ctx.available_names
    user_text = ctx.user_text
    pending = ctx.pending
    # 0. Kinesthetic teaching start (explicit request or accepting a pending teach_offer)
    is_teach_accept = (
        isinstance(pending, dict)
        and pending.get("missing_slot") == "teach_offer"
        and any(k in low for k in ("示教", "教你", "来教", "好的", "好", "可以", "来吧", "开始"))
    )
    if "teach_control" in available_names and (
        is_teach_accept or any(k in low for k in _TEACH_START_TRIGGERS)
    ):
        t_goal = _extract_teach_goal_for_sim(user_text, pending if isinstance(pending, dict) else None)
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="teach_control",
                    args={"action": "start", "goal": t_goal},
                    tool_call_id="call_fg_teach_start",
                )
            ]
        )


def respond_foreground(payload: dict[str, Any]) -> ModelResponse:
    msg_text = str(payload.get("message") or "").strip()
    if payload.get("ok") and payload.get("session_id"):
        return ModelResponse(parts=[TextPart(content="请开始。")])
    return ModelResponse(parts=[TextPart(content=msg_text or "已更新示教状态。")])

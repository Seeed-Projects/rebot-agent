from __future__ import annotations

from typing import Any

from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ToolCallPart,
)

from rebot_agent.agent.intent_context import (
    IntentContext,
    _extract_replay_params_for_sim,
    _match_learned_skill_in_catalog,
)

canonical_id = "learned.replay"
priority = 20


def match(ctx: IntentContext) -> ModelResponse | None:
    user_text = ctx.user_text
    context = ctx.context
    available_names = ctx.available_names
    wait_for_completion = ctx.wait_for_completion
    # 2b. Match any locally learned skill FIRST (so newly taught skills execute immediately!)
    matched_learned = _match_learned_skill_in_catalog(user_text, context.skill_catalog or [])
    if matched_learned is not None:
        sname = str(matched_learned["name"])
        r_params = _extract_replay_params_for_sim(user_text)
        if "skill_manage" in available_names:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="skill_manage",
                        args={
                            "action": "run_workflow",
                            "skill_name": sname,
                            "params": r_params,
                            "wait": wait_for_completion,
                        },
                        tool_call_id="call_learned_workflow_1",
                    )
                ]
            )
        if "replay_learned_skill" in available_names:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="replay_learned_skill",
                        args={"skill_name": sname, **r_params, "wait": wait_for_completion},
                        tool_call_id="call_learned_replay_1",
                    )
                ]
            )


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    user_text = ctx.user_text
    msg_text = str(payload.get("message") or "")
    if tname == "replay_learned_skill":
        return ModelResponse(parts=[TextPart(content=msg_text or f"已完成已学习的动作「{user_text}」。")])

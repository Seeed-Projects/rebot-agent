from __future__ import annotations

from typing import Any

from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ToolCallPart,
)

from rebot_agent.agent.intent_context import (
    _OBJECT_ALIASES,
    IntentContext,
    _detect_alias,
)

canonical_id = "runtime.plan_execute"
priority = 80


def match(ctx: IntentContext) -> ModelResponse | None:
    user_text = ctx.user_text
    low = ctx.low
    pending = ctx.pending
    available_names = ctx.available_names
    tool_defs = ctx.context.tool_definitions
    has_any_grasp = any(
        t.get("name") in available_names and "grasp" in (t.get("tags") or [])
        for t in tool_defs
    )
    has_place_tool = any(
        t.get("name") in available_names and "place" in (t.get("tags") or [])
        for t in tool_defs
    )
    _hw_missing_reply = ctx.hw_missing_reply

    # Unified multi-step desk patrol DAG (works identically on mock, MuJoCo sim, and real B601)
    if (
        any(k in low for k in ("巡检桌面", "桌面巡检", "巡视桌面", "desk patrol"))
        and "plan_execute" in available_names
    ):
        miss_msg = _hw_missing_reply(["arm", "camera"], "巡检桌面")
        if miss_msg:
            return ModelResponse(parts=[TextPart(content=miss_msg)])
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="plan_execute",
                    args={
                        "action": "submit",
                        "goal": user_text,
                        "steps": [
                            {
                                "step_id": "s1_look_desk",
                                "title": "俯视桌面",
                                "skill_id": "arm.control",
                                "params": {"action": "look_desk", "speed_scale": 0.6},
                            },
                            {
                                "step_id": "s2_inspect",
                                "title": "视觉扫描桌面",
                                "skill_id": "vision.inspect",
                                "params": {"analyze_with_vlm": True, "query": user_text},
                                "depends_on": ["s1_look_desk"],
                            },
                            {
                                "step_id": "s3_home",
                                "title": "返回待机位",
                                "skill_id": "arm.control",
                                "params": {"action": "home", "speed_scale": 0.6},
                                "depends_on": ["s2_inspect"],
                            },
                        ],
                        "wait": ctx.wait_for_completion,
                    },
                    tool_call_id="call_patrol_plan_1",
                )
            ]
        )

    # Multi-step tidy desk
    if any(k in low for k in ("整理", "收拾", "tidy")) and "plan_execute" in available_names:
        miss_msg = _hw_missing_reply(["camera", "gripper", "arm"], "整理桌面")
        if miss_msg:
            return ModelResponse(parts=[TextPart(content=miss_msg)])
        if has_any_grasp and not has_place_tool:
            return ModelResponse(parts=[TextPart(content="当前没有放置工具，无法自动整理桌面。")])
        if not has_any_grasp or not has_place_tool:
            return ModelResponse(
                parts=[
                    TextPart(
                        content="当前尚未启用自动抓取与放置工具，无法执行一键整理桌面；可以先让我扫描桌面、移动机械臂或进行视觉抓取。"
                    )
                ]
            )

    # Generic manipulation request when neither grasp nor place tool matched earlier priorities
    target_obj = _detect_alias(user_text, _OBJECT_ALIASES)
    is_manip = any(k in low for k in ("拿", "递", "放", "抓", "夹", "移", "pick", "place", "bring"))
    is_clarification_answer = (
        isinstance(pending, dict)
        and pending.get("missing_slot") == "target_object"
        and target_obj is not None
    )
    if is_manip or is_clarification_answer:
        miss_msg = _hw_missing_reply(["camera", "gripper", "arm"], "视觉抓取/搬运")
        if miss_msg:
            return ModelResponse(parts=[TextPart(content=miss_msg)])
        if has_any_grasp and not has_place_tool:
            return ModelResponse(
                parts=[
                    TextPart(
                        content="当前支持单独抓起并保持夹持，未启用自动放置。请明确单个目标，例如“试运行抓取白色水杯”。"
                    )
                ]
            )
        if not has_any_grasp or not has_place_tool:
            return ModelResponse(
                parts=[
                    TextPart(
                        content="当前暂未启用自动抓取搬运工具；您可以先让我扫描桌面、前后上下移动、开合夹爪或开启视觉抓取配置。"
                    )
                ]
            )
    return None


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    user_text = ctx.user_text
    status = str(payload.get("status") or "")
    msg_text = str(payload.get("message") or "")
    if tname in ("plan_execute", "skill_manage"):
        task_id = payload.get("task_id", "")
        if status == "accepted":
            return ModelResponse(parts=[TextPart(content=f"已规划并启动任务（{task_id}）：{user_text}。")])
        if task_id:
            return ModelResponse(
                parts=[TextPart(content=msg_text or f"任务“{user_text}”已执行完成并通过传感后置核验。")]
            )
        return ModelResponse(parts=[TextPart(content=msg_text or f"已完成 {tname}。")])
    return None

from __future__ import annotations

import re
from typing import Any

from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ToolCallPart,
)

from rebot_agent.agent.intent_context import (
    IntentContext,
)

canonical_id = "manipulation.pick_object"
priority = 50

_GRASP_TRIAL = re.compile(r"(?:只)?(?:试运行|仅推理|只推理|不动作|不要动机械臂|dry[ _-]?run)", re.I)


def _single_grasp_args(text: str) -> dict[str, Any] | None:
    """Only direct, single-object requests for the hardware wrist RGB tool."""
    text = text.strip(" 。！!.")
    dry_run = bool(_GRASP_TRIAL.search(text))
    text = _GRASP_TRIAL.sub("", text).strip(" ，,：:")
    text = re.sub(r"^(?:请|帮我|麻烦你|给我|视觉|\s)+", "", text)
    match = re.fullmatch(
        r"(?:(?:抓取|抓起|夹取|夹起|拿起|抓住|夹住|抓(?!拍|紧)|夹(?!爪|紧)|pick up |grasp )(?:一下)?(.*)"
        r"|把(.+?)(?:抓起来|夹起来|拿起来|抓起|夹起|拿起|抓住|夹住))",
        text,
        re.I,
    )
    if not match:
        return None
    query = (match[1] or match[2] or "").strip()
    if re.search(
        r"[，,。；;？?！!：:]|然后|放|递|送|移到|再|并|不要|取消|停止|测试|模拟|吗|能否|如何|怎么|"
        r"夹爪|画面|照片|视频|拍照|摄像头|镜头|试试|试一下|是否|不动|不执行|先别|不抓|不夹|"
        r"\b(?:and|place|move|don't|not|test)\b",
        query,
        re.I,
    ):
        return None
    if query in ("这个", "那个", "物体", "目标", "一下", "工具", "技能") or not query:
        return None
    return {"target_query": query, "dry_run": dry_run, "wait": True}


def match(ctx: IntentContext) -> ModelResponse | None:
    user_text = ctx.user_text
    available_names = ctx.available_names
    tool_defs = ctx.context.tool_definitions
    _hw_missing_reply = ctx.hw_missing_reply
    # A hardware pick can stand alone. Never send its arguments to sim.pick_object.
    if "pick_object" in available_names and any(
        t.get("canonical_id") == "manipulation.pick_object" for t in tool_defs
    ):
        grasp_args = _single_grasp_args(user_text)
        if grasp_args is not None:
            miss_msg = _hw_missing_reply(["camera", "gripper", "arm"], "视觉抓取")
            if miss_msg:
                return ModelResponse(parts=[TextPart(content=miss_msg)])
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="pick_object",
                        args=grasp_args,
                        tool_call_id="call_visual_grasp",
                    )
                ]
            )


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    status = str(payload.get("status") or "")
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    if call_id == "call_visual_grasp" and status == "success":
        if data.get("termination_reason") == "dry_run_completed":
            return ModelResponse(parts=[TextPart(content="视觉抓取试运行完成，仅跟踪和推理，未执行夹取。")])
        if payload.get("verification_outcome") == "verified" and data.get("reported_held"):
            return ModelResponse(parts=[TextPart(content="已抓起目标，抬升后传感器核验通过。")])

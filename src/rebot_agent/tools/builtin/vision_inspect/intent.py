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

canonical_id = "vision.inspect"
priority = 55


def match(ctx: IntentContext) -> ModelResponse | None:
    user_text = ctx.user_text
    low = ctx.low
    available_names = ctx.available_names
    wait_for_completion = ctx.wait_for_completion
    _hw_missing_reply = ctx.hw_missing_reply
    # Perception: locate specific object (sim) OR inspect desk via camera/VLM -> vision_inspect
    if any(
        k in low
        for k in (
            "找到",
            "找一下",
            "在哪",
            "扫描桌面",
            "看看桌上",
            "看一下桌面",
            "看下桌面",
            "看看桌面",
            "查看桌面",
            "桌面上有什么",
            "桌面有什么",
            "桌上有什么",
        )
    ):
        target = _detect_alias(user_text, _OBJECT_ALIASES)
        if target and "locate_object" in available_names:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="locate_object",
                        args={"target": target, "refresh_vision": True},
                        tool_call_id="call_loc_1",
                    )
                ]
            )
        if "vision_inspect" in available_names:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="vision_inspect",
                        args={"analyze_with_vlm": True, "query": user_text, "wait": wait_for_completion},
                        tool_call_id="call_det_1",
                    )
                ]
            )
        miss_msg = _hw_missing_reply(["camera"], "桌面视觉扫描/定位")
        if miss_msg:
            return ModelResponse(parts=[TextPart(content=miss_msg)])


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    _zone_label = ctx.zone_label
    status = str(payload.get("status") or "")
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    if tname == "vision_inspect":
        if status == "accepted":
            return ModelResponse(parts=[TextPart(content="好的，正在扫描桌面物体，请稍候。")])
        vlm_desc = str(data.get("vlm_description") or "").strip()
        if vlm_desc:
            return ModelResponse(parts=[TextPart(content=vlm_desc)])
        objs = data.get("objects") or []
        if not objs:
            return ModelResponse(parts=[TextPart(content="扫描完成，当前桌面上没有检测到明显物体。")])
        labels = [
            f"{o.get('label', o.get('object_id'))}（{_zone_label(o.get('zone'))}）"
            if len(objs) <= 3 and o.get("zone")
            else str(o.get("label") or o.get("object_id"))
            for o in objs
            if isinstance(o, dict)
        ]
        return ModelResponse(
            parts=[TextPart(content=f"扫描完成，当前桌面上共有 {len(labels)} 件物品：{'、'.join(labels)}。")]
        )

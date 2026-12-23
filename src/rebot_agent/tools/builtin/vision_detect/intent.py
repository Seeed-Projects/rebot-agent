from __future__ import annotations

from typing import Any

from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ToolCallPart,
)

from rebot_agent.agent.intent_context import (
    IntentContext,
    _extract_track_target_query,
)

canonical_id = "runtime.vision_detect"
priority = 50


def match(ctx: IntentContext) -> ModelResponse | None:
    user_text = ctx.user_text
    low = ctx.low
    available_names = ctx.available_names
    _hw_missing_reply = ctx.hw_missing_reply
    # Standalone visual detection -> vision_detect
    if any(
        k in low
        for k in ("检测人脸", "识别人脸", "检测目标", "检测物体", "yolo检测", "detect face", "detect object")
    ):
        if "vision_detect" in available_names:
            _, det_q = _extract_track_target_query(user_text)
            if not det_q and any(k in low for k in ("脸", "face")):
                det_q = "face"
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="vision_detect",
                        args={"query": det_q, "detector": "auto"},
                        tool_call_id="call_vdetect_1",
                    )
                ]
            )
        miss_msg = _hw_missing_reply(["camera"], "视觉目标检测")
        if miss_msg:
            return ModelResponse(parts=[TextPart(content=miss_msg)])


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    msg_text = str(payload.get("message") or "")
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    if tname == "vision_detect":
        best = data.get("best_match") if isinstance(data.get("best_match"), dict) else None
        if best is not None:
            return ModelResponse(
                parts=[
                    TextPart(
                        content=msg_text
                        or f"检测到 {best.get('label_zh') or best.get('label')}（置信度 {best.get('confidence', 0):.2f}）。"
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content=msg_text or "当前画面未检测到目标。")])

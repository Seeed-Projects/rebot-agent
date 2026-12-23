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

canonical_id = "runtime.vision_segment"
priority = 50


def match(ctx: IntentContext) -> ModelResponse | None:
    user_text = ctx.user_text
    low = ctx.low
    available_names = ctx.available_names
    _hw_missing_reply = ctx.hw_missing_reply
    # Standalone FastSAM instance segmentation -> vision_segment
    if any(
        k in low
        for k in (
            "fastsam",
            "fast sam",
            "实例分割",
            "语义分割",
            "图像分割",
            "画面分割",
            "分割一下",
            "分割画面",
            "分割桌面",
            "分割物体",
            "分割目标",
            "抠图",
            "vision_segment",
            "segment image",
            "segment object",
        )
    ):
        if "vision_segment" in available_names:
            _, seg_q = _extract_track_target_query(user_text)
            seg_args: dict[str, Any] = {"mode": "text" if seg_q else "everything"}
            if seg_q:
                seg_args["query"] = seg_q
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="vision_segment",
                        args=seg_args,
                        tool_call_id="call_vsegment_1",
                    )
                ]
            )
        miss_msg = _hw_missing_reply(["camera"], "FastSAM 图像分割")
        if miss_msg:
            return ModelResponse(parts=[TextPart(content=miss_msg)])


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    msg_text = str(payload.get("message") or "")
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    if tname == "vision_segment":
        count = int(data.get("count") or len(data.get("segments") or []))
        saved = data.get("saved_path")
        if msg_text:
            suffix = f"（标注图已保存至 {saved}）" if saved else ""
            return ModelResponse(parts=[TextPart(content=f"{msg_text}{suffix}")])
        return ModelResponse(parts=[TextPart(content=f"FastSAM 分割完成，共提取 {count} 个目标掩码。")])

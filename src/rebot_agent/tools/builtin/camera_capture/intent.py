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

canonical_id = "runtime.camera_capture"
priority = 50


def match(ctx: IntentContext) -> ModelResponse | None:
    low = ctx.low
    available_names = ctx.available_names
    _hw_missing_reply = ctx.hw_missing_reply
    # Direct camera frame capture -> camera_capture
    if any(
        k in low
        for k in (
            "获取摄像头画面",
            "摄像头画面",
            "拍张照",
            "拍一张照",
            "拍照",
            "抓拍",
            "截取画面",
            "capture camera",
            "camera frame",
            "take a photo",
        )
    ):
        if "camera_capture" in available_names:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="camera_capture",
                        args={"view": "primary"},
                        tool_call_id="call_cam_cap_1",
                    )
                ]
            )
        miss_msg = _hw_missing_reply(["camera"], "获取摄像头画面")
        if miss_msg:
            return ModelResponse(parts=[TextPart(content=miss_msg)])


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    msg_text = str(payload.get("message") or "")
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    if tname == "camera_capture":
        w = data.get("width")
        h = data.get("height")
        dev = data.get("device")
        dev_label = f"/dev/video{dev}" if isinstance(dev, int) else str(data.get("source") or "camera")
        saved = data.get("saved_path")
        if saved:
            return ModelResponse(
                parts=[TextPart(content=f"已获取摄像头画面（{w}×{h}，{dev_label}），快照已保存至 {saved}。")]
            )
        return ModelResponse(
            parts=[TextPart(content=msg_text or f"已获取摄像头实时画面（{w}×{h}，{dev_label}）。")]
        )

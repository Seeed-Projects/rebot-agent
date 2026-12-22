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

canonical_id = "tracking.nanotrack"
priority = 45


def match(ctx: IntentContext) -> ModelResponse | None:
    user_text = ctx.user_text
    low = ctx.low
    context = ctx.context
    available_names = ctx.available_names
    wait_for_completion = ctx.wait_for_completion
    _hw_missing_reply = ctx.hw_missing_reply
    # Multi-step Face / Any-Object Visual Tracking (DoA -> Vision Detect -> NanoTrack IBVS)
    is_follow_req = any(
        k in low
        for k in (
            "对着我拍",
            "跟随我的脸",
            "跟拍我的脸",
            "追踪人脸",
            "跟踪人脸",
            "实时跟随",
            "跟着我的手",
            "跟着手",
            "跟拍",
            "追踪",
            "跟踪",
            "track_visual_target",
            "track face",
            "track hand",
            "follow my face",
        )
    )
    if is_follow_req:
        if "track_visual_target" in available_names:
            if any(
                k in low
                for k in (
                    "已居中",
                    "已放在画面中央",
                    "跟拍中央",
                    "跟拍画面中央",
                    "跟着我的手",
                    "跟着手",
                    "track hand",
                )
            ):
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="track_visual_target",
                            args={"duration_sec": 5.0, "wait": wait_for_completion},
                            tool_call_id="call_visual_follow",
                        )
                    ]
                )
            needs_doa, q_str = _extract_track_target_query(user_text)
            if q_str and "vision_detect" in available_names:
                latest_doa = (
                    context.world_state.get("latest_doa") if isinstance(context.world_state, dict) else None
                )
                if needs_doa and latest_doa and "interaction_control" in available_names:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="interaction_control",
                                args={
                                    "action": "turn_to_speaker",
                                    "posture": "look_forward",
                                    "speed_scale": 0.5,
                                    "wait": True,
                                },
                                tool_call_id="call_track_orient_1",
                            )
                        ]
                    )
                if "arm_control" in available_names and needs_doa:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="arm_control",
                                args={"action": "look_forward", "speed_scale": 0.5, "wait": True},
                                tool_call_id="call_track_orient_1",
                            )
                        ]
                    )
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="vision_detect",
                            args={"query": q_str, "detector": "auto"},
                            tool_call_id="call_track_detect_2",
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    TextPart(
                        content="请把目标放在画面中央，准备好后说「跟拍中央目标」，或告诉我需要追踪的物体名称（如人脸、水杯）。"
                    )
                ]
            )
        miss_msg = _hw_missing_reply(["camera", "arm"], "视觉跟拍")
        if miss_msg:
            return ModelResponse(parts=[TextPart(content=miss_msg)])


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    user_text = ctx.user_text
    available_names = ctx.available_names
    msg_text = str(payload.get("message") or "")
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    # Multi-step visual tracking pipeline:
    # Step 1 (turn_to_speaker / look_forward) -> Step 2 (vision_detect) -> Step 3 (track_visual_target)
    if call_id.startswith("call_track_orient_") and "vision_detect" in available_names:
        _, q_str = _extract_track_target_query(user_text)
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="vision_detect",
                    args={"query": q_str or "face", "detector": "auto"},
                    tool_call_id="call_track_detect_2",
                )
            ]
        )

    if call_id == "call_track_detect_2" and tname == "vision_detect":
        best = data.get("best_match") if isinstance(data.get("best_match"), dict) else None
        bbox = best.get("bbox_norm") if isinstance(best, dict) else None
        if isinstance(bbox, list) and len(bbox) == 4 and "track_visual_target" in available_names:
            _, q_str = _extract_track_target_query(user_text)
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="track_visual_target",
                        args={
                            "bbox": bbox,
                            "target_query": q_str or str(best.get("label") or "target"),
                            "keep_scale": True,
                            "speed_scale": 0.30,
                            "duration_sec": 120.0,
                        },
                        tool_call_id="call_track_start_3",
                    )
                ]
            )
        return ModelResponse(
            parts=[
                TextPart(
                    content=msg_text or "已转向目标方向，但当前画面未检测到目标，请将目标置于镜头前再试。"
                )
            ]
        )

    if tname == "track_visual_target":
        return ModelResponse(parts=[TextPart(content="好的，已开始视觉跟拍目标，随时说“停止”可中止。")])

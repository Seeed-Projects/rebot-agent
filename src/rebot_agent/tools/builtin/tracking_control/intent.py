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
    _extract_track_target_query,
)

canonical_id = "runtime.tracking_control"
priority = 15


def match(ctx: IntentContext) -> ModelResponse | None:
    user_text = ctx.user_text
    low = ctx.low
    available_names = ctx.available_names
    tracking_active = ctx.tracking_active
    # Live tracking voice adjustments when a tracking session is actively running
    if tracking_active and "tracking_control" in available_names:
        if any(k in low for k in ("别跟了", "不用拍了", "结束跟拍", "停止跟拍", "stop tracking")):
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="tracking_control",
                        args={"action": "stop", "reason": user_text},
                        tool_call_id="call_track_stop_1",
                    )
                ]
            )
        if any(k in low for k in ("暂停跟拍", "暂停追踪", "pause tracking")):
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="tracking_control",
                        args={"action": "pause"},
                        tool_call_id="call_track_pause_1",
                    )
                ]
            )
        if any(k in low for k in ("继续跟拍", "继续追踪", "继续跟着", "恢复跟拍", "resume tracking")):
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="tracking_control",
                        args={"action": "resume"},
                        tool_call_id="call_track_resume_1",
                    )
                ]
            )
        if any(k in low for k in ("改追", "换追", "换个目标", "切换追踪", "retarget")):
            _, new_q = _extract_track_target_query(user_text)
            if new_q:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="tracking_control",
                            args={"action": "retarget", "target_query": new_q},
                            tool_call_id="call_track_retarget_1",
                        )
                    ]
                )

        adj_args: dict[str, Any] = {"action": "adjust"}
        m_cm = re.search(r"(\d+(?:\.\d+)?)\s*(?:厘米|公分|cm)", low)
        step_m = min(0.20, max(0.01, float(m_cm.group(1)) / 100.0)) if m_cm else 0.05
        if any(
            k in low
            for k in ("太远", "过来一些", "过来一点", "靠近", "前进", "往前", "向前", "move closer", "closer")
        ):
            adj_args["forward_m"] = round(step_m, 4)
        elif any(k in low for k in ("太近", "退后", "后退", "离远", "往后", "向后", "move back", "farther")):
            adj_args["forward_m"] = round(-step_m, 4)
        if any(k in low for k in ("居中", "回到中间", "放中间", "正中间", "center")):
            adj_args["reset_framing"] = True
        else:
            if any(k in low for k in ("左边", "往左", "向左", "左一点", "left")):
                adj_args["delta_u"] = -0.10
            elif any(k in low for k in ("右边", "往右", "向右", "右一点", "right")):
                adj_args["delta_u"] = 0.10
            if any(k in low for k in ("上面", "上方", "往上", "向上", "高一点", "up")):
                adj_args["delta_v"] = -0.10
            elif any(k in low for k in ("下面", "下方", "往下", "向下", "低一点", "down")):
                adj_args["delta_v"] = 0.10
        if any(k in low for k in ("放大", "拍大一点", "大一点", "zoom in")):
            adj_args["scale_factor"] = 1.20
        elif any(k in low for k in ("缩小", "拍小一点", "小一点", "zoom out")):
            adj_args["scale_factor"] = 0.80
        if any(k in low for k in ("不要前后动", "别前后动", "只转动", "关闭跟距")):
            adj_args["distance_keeping"] = False
        elif any(k in low for k in ("开启跟距", "保持距离")):
            adj_args["distance_keeping"] = True
        if len(adj_args) > 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="tracking_control",
                        args=adj_args,
                        tool_call_id="call_track_adjust_1",
                    )
                ]
            )


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    msg_text = str(payload.get("message") or "")
    if tname == "tracking_control":
        return ModelResponse(parts=[TextPart(content=msg_text or "已更新视觉跟拍设置。")])

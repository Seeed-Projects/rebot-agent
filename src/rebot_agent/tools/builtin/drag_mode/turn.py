from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Any

from rebot_agent.agent.models import AgentStreamEvent, AgentTurnResult
from rebot_agent.agent.teaching_language import (
    _TEACH_GRIPPER_RELEASE,
    _TEACH_RESUME_EXACT,
    _classify_teach_gripper_intent,
    _match_teach_kw,
)

priority = 3
tool_name = "drag_mode"
during_teaching = False

_DRAG_ENTER_PHRASES = (
    "进入拖拽模式",
    "开启拖拽模式",
    "打开拖拽模式",
    "进入拖动模式",
    "开启拖动模式",
    "打开拖动模式",
    "进入零重力模式",
    "开启零重力模式",
    "打开零重力模式",
    "进入零重力",
    "开启零重力",
    "打开零重力",
    "自由拖拽模式",
    "自由拖动模式",
    "开启自由拖拽",
    "进入自由拖拽",
    "开启自由拖动",
    "进入自由拖动",
    "enter drag mode",
    "start drag mode",
    "zero gravity mode",
)
_DRAG_EXIT_PHRASES = (
    "退出拖拽模式",
    "关闭拖拽模式",
    "结束拖拽模式",
    "退出拖拽",
    "结束拖拽",
    "退出拖动模式",
    "关闭拖动模式",
    "退出零重力模式",
    "关闭零重力模式",
    "结束零重力模式",
    "退出零重力",
    "关闭零重力",
    "结束零重力",
    "exit drag mode",
    "stop drag mode",
    "exit zero gravity",
)
_DRAG_PAUSE_PHRASES = ("暂停拖拽", "锁定拖拽", "暂停零重力", "先锁住", "锁稳", "pause drag")
_DRAG_RESUME_PHRASES = ("继续拖拽", "恢复拖拽", "恢复零重力", "继续零重力", "resume drag")
_DRAG_WEIGH_PHRASES = (
    "称重",
    "自动称重",
    "测重",
    "测一下重量",
    "补偿重量",
    "估重",
    "weigh payload",
    "auto weigh",
)
_DRAG_CLEAR_PAYLOAD_PHRASES = ("清零负载", "取消负载补偿", "重置负载", "清除负载", "clear payload")
_DRAG_HEAVY_HINT_RE = re.compile(r"(?:重物|带负载|负载|拿着重|抓着重|挂着重|配重)", flags=re.IGNORECASE)
_DRAG_WEIGHT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(kg|千克|公斤|g|克|斤)",
    flags=re.IGNORECASE,
)


def _extract_payload_kg_from_text(text: str) -> float | None:
    m = _DRAG_WEIGHT_RE.search(text or "")
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit in ("g", "克"):
        kg = val / 1000.0
    elif unit == "斤":
        kg = val * 0.5
    else:
        kg = val
    if 0.0 <= kg <= 1.20:
        return round(kg, 3)
    return None


async def handle(
    self,
    clean: str,
    *,
    teaching_snap: dict[str, Any],
    drag_snap: dict[str, Any],
    session_id: str,
    channel: str,
    started_mono: float,
    emit_fn: Callable[[AgentStreamEvent], Awaitable[None]],
) -> AgentTurnResult | None:
    """Zero-LLM fast-path router for unlimited free-drag / zero-gravity voice & text commands."""
    low = clean.lower()
    compact = re.sub(r"[\s。，、！？!?,.;:：；'\"“”‘’]+", "", low)
    compact_trimmed = re.sub(r"(?:啊|呀|吧|啦|呢|嘛|哦|哈|咯)+$", "", compact)
    drag_active = bool(drag_snap.get("active"))
    drag_paused = bool(drag_snap.get("paused"))

    async def _finish_drag(action_payload: dict[str, Any]) -> AgentTurnResult:
        res = await self.invoke_drag_mode_action(action_payload, session_id=session_id)
        reply_text = str(res.get("message") or ("操作完成。" if res.get("ok") else "拖拽模式操作失败。"))
        await emit_fn(
            AgentStreamEvent(
                event_type="text_delta",
                harness_id="drag_mode_fast_path",
                session_id=session_id,
                text=reply_text,
            )
        )
        return self._finalize_turn(
            session_id=session_id,
            channel=channel,
            user_text=clean,
            harness_id="drag_mode_fast_path",
            reply=reply_text,
            reply_streamed=True,
            control_mode="drag_mode",
            tool_calls=[
                {
                    "tool_call_id": f"drag_fast_{action_payload.get('action', 'op')}",
                    "tool_name": "drag_mode",
                    "args": action_payload,
                    "result": res,
                }
            ],
            intent={"intent_type": "DRAG_MODE", "route_source": "drag_mode_fast_path"},
            started_mono=started_mono,
        )

    # 1. Explicit exit drag / zero-gravity mode
    if any(_match_teach_kw(p, low, compact) for p in _DRAG_EXIT_PHRASES):
        return await _finish_drag({"action": "exit"})

    # 2. Explicit enter free-drag / zero-gravity mode (guard against skill-teaching phrases)
    if not any(k in compact for k in ("示教", "教你", "录制技能")):
        has_enter_phrase = any(_match_teach_kw(p, low, compact) for p in _DRAG_ENTER_PHRASES) or (
            bool(_DRAG_HEAVY_HINT_RE.search(clean))
            and any(k in compact for k in ("进拖拽", "进零重力", "拖拽模式", "零重力模式", "拖拽"))
        )
        if has_enter_phrase:
            enter_payload: dict[str, Any] = {"action": "enter"}
            parsed_kg = _extract_payload_kg_from_text(clean)
            if parsed_kg is not None and parsed_kg > 0.0:
                enter_payload["payload_kg"] = parsed_kg
                enter_payload["keep_gripper_locked"] = True
            elif _DRAG_HEAVY_HINT_RE.search(clean):
                enter_payload["auto_weigh"] = True
                enter_payload["keep_gripper_locked"] = True
            return await _finish_drag(enter_payload)

    if not drag_active:
        return None

    # 3. Active free-drag controls: weigh / payload / pause / resume / release_gripper
    if any(_match_teach_kw(p, low, compact) for p in _DRAG_CLEAR_PAYLOAD_PHRASES):
        return await _finish_drag({"action": "clear_payload"})
    if any(_match_teach_kw(p, low, compact) for p in _DRAG_WEIGH_PHRASES):
        return await _finish_drag({"action": "weigh_payload"})
    parsed_kg_active = _extract_payload_kg_from_text(clean)
    if parsed_kg_active is not None and any(k in compact for k in ("负载", "重", "配重", "payload", "重量")):
        return await _finish_drag({"action": "set_payload", "payload_kg": parsed_kg_active})
    if any(_match_teach_kw(p, low, compact) for p in _DRAG_PAUSE_PHRASES):
        return await _finish_drag({"action": "pause"})
    if any(_match_teach_kw(p, low, compact) for p in _DRAG_RESUME_PHRASES) or (
        drag_paused and (compact_trimmed in _TEACH_RESUME_EXACT or "继续" in compact)
    ):
        return await _finish_drag({"action": "resume"})
    if any(_match_teach_kw(p, low, compact) for p in _TEACH_GRIPPER_RELEASE):
        return await _finish_drag({"action": "release_gripper"})

    # 4. Motorized gripper open/close/half during free-drag (never misroute "打开夹爪" to release_gripper!)
    grip_intent = _classify_teach_gripper_intent(clean, compact, compact_trimmed)
    if grip_intent == "release":
        return await _finish_drag({"action": "release_gripper"})
    if grip_intent in ("open", "close", "half"):
        g_args: dict[str, Any] = {"action": grip_intent}
        if grip_intent == "close":
            if any(k in low for k in ("轻柔", "轻一点", "轻轻", "纸杯", "易碎", "soft", "gentle")):
                g_args["grip_force"] = "soft"
            elif any(
                k in low for k in ("用力", "大力", "牢固", "重物", "抓紧点", "夹紧点", "firm", "strong")
            ):
                g_args["grip_force"] = "firm"
        if self._robot_runtime is not None:
            t_res = await self._robot_runtime.call_tool("gripper_control", dict(g_args), wait=True)
            res_dict: dict[str, Any] = dict(t_res.data) if isinstance(t_res.data, dict) else {}
            res_dict.setdefault("ok", t_res.ok)
            res_dict.setdefault("message", t_res.message)
        elif self._mcp_client is not None:
            out = await self._mcp_client.call_tool("gripper_control", {**g_args, "wait": True})
            res_dict = (
                dict(out.get("data")) if isinstance(out, dict) and isinstance(out.get("data"), dict) else {}
            )
            res_dict.setdefault("ok", bool(out.get("ok")) if isinstance(out, dict) else False)
            res_dict.setdefault("message", str(out.get("message") or "") if isinstance(out, dict) else "")
        else:
            res_dict = {"ok": False, "message": "未连接机械臂运行时，无法控制夹爪。"}
        reply_text = str(
            res_dict.get("message") or ("夹爪操作完成。" if res_dict.get("ok") else "夹爪操作失败。")
        )
        await emit_fn(
            AgentStreamEvent(
                event_type="text_delta",
                harness_id="drag_mode_fast_path",
                session_id=session_id,
                text=reply_text,
            )
        )
        return self._finalize_turn(
            session_id=session_id,
            channel=channel,
            user_text=clean,
            harness_id="drag_mode_fast_path",
            reply=reply_text,
            reply_streamed=True,
            control_mode="drag_mode",
            tool_calls=[
                {
                    "tool_call_id": f"drag_grip_{grip_intent}",
                    "tool_name": "gripper_control",
                    "args": g_args,
                    "result": res_dict,
                }
            ],
            intent={"intent_type": "DRAG_GRIPPER", "route_source": "drag_mode_fast_path"},
            started_mono=started_mono,
        )
    return None

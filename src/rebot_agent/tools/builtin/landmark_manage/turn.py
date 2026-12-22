from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Any

from rebot_agent.agent.models import AgentStreamEvent, AgentTurnResult
from rebot_agent.agent.teaching_language import (
    _LANDMARK_STAGE_APPROACH_PHRASES,
    _infer_teach_goal_from_utterance,
    _match_teach_kw,
    _parse_named_landmark_utterance,
)

priority = 2
tool_name = "landmark_manage"
during_teaching = False

# Skill-scoped spatial landmark & Mode-2 hybrid Tool placeholder fast-path patterns
_WAYPOINT_TEACH_START_RE = re.compile(
    r"(?:开启|打开|进入|开始)(?:打点示教|打点编排示教|编排示教|打点模式)(?:[，,：:\s]*(?:教(?:我)?|做|学)?(.{1,24}))?$",
    flags=re.IGNORECASE,
)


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
    """Zero-LLM fast-path for `stage_approach`, named landmark marking, and waypoint teaching entry."""
    teach_active = bool(teaching_snap.get("active"))
    low = clean.lower()
    compact = re.sub(r"[\s。，、！？!?,.;:：；'\"“”‘’]+", "", low)

    async def _emit_landmark(payload: dict[str, Any]) -> AgentTurnResult:
        res = await self.invoke_landmark_action(payload, session_id=session_id)
        reply_text = str(res.get("message") or ("地标操作完成。" if res.get("ok") else "地标操作失败。"))
        await emit_fn(
            AgentStreamEvent(
                event_type="text_delta",
                harness_id="landmark_fast_path",
                session_id=session_id,
                text=reply_text,
            )
        )
        return self._finalize_turn(
            session_id=session_id,
            channel=channel,
            user_text=clean,
            harness_id="landmark_fast_path",
            reply=reply_text,
            reply_streamed=True,
            control_mode="teaching" if teach_active else "landmark",
            tool_calls=[
                {
                    "tool_call_id": f"lm_fast_{payload.get('action', 'op')}",
                    "tool_name": "landmark_manage",
                    "args": payload,
                    "result": res,
                }
            ],
            intent={"intent_type": "LANDMARK", "route_source": "landmark_fast_path"},
            started_mono=started_mono,
        )

    # 1. Explicit waypoint-mode teaching entry ("开启打点示教，教泡咖啡")
    if not teach_active:
        m_wp = _WAYPOINT_TEACH_START_RE.search(clean)
        if m_wp or "start waypoint teaching" in low:
            raw_goal = (m_wp.group(1) if m_wp and m_wp.group(1) else "").strip()
            goal_txt = _infer_teach_goal_from_utterance(raw_goal) if raw_goal else "自定义打点编排"
            action_payload = {"action": "start", "goal": goal_txt, "teach_mode": "waypoint"}
            res = await self.invoke_teaching_action(action_payload, session_id=session_id)
            reply_text = str(res.get("message") or "已进入打点编排示教模式，请开始打点。")
            await emit_fn(
                AgentStreamEvent(
                    event_type="text_delta",
                    harness_id="teaching_fast_path",
                    session_id=session_id,
                    text=reply_text,
                )
            )
            return self._finalize_turn(
                session_id=session_id,
                channel=channel,
                user_text=clean,
                harness_id="teaching_fast_path",
                reply=reply_text,
                reply_streamed=True,
                control_mode="teaching",
                tool_calls=[
                    {
                        "tool_call_id": "teach_fast_start_waypoint",
                        "tool_name": "teach_skill",
                        "args": action_payload,
                        "result": res,
                    }
                ],
                intent={"intent_type": "TEACHING", "route_source": "teaching_fast_path"},
                started_mono=started_mono,
            )

    # 2. Two-point safe approach staging ("记进出预备点" / "记预备点")
    if any(_match_teach_kw(p, low, compact) for p in _LANDMARK_STAGE_APPROACH_PHRASES):
        return await _emit_landmark({"action": "stage_approach"})

    # 3. Named 6-DoF landmark marking ("记住这里叫咖啡机出水口" / "打点美式按钮")
    parsed_lm = _parse_named_landmark_utterance(clean)
    if parsed_lm is not None:
        lm_name, lm_kind = parsed_lm
        return await _emit_landmark({"action": "mark", "name": lm_name, "kind": lm_kind})

    return None

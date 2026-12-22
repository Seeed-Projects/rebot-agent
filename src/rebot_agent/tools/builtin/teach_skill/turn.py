from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Any

from rebot_agent.agent.models import AgentStreamEvent, AgentTurnResult
from rebot_agent.agent.teaching_language import (
    _LANDMARK_STAGE_APPROACH_PHRASES,
    _TEACH_RESUME_EXACT,
    _classify_teach_gripper_intent,
    _match_teach_kw,
    _parse_named_landmark_utterance,
)

priority = 1
tool_name = "teach_skill"
during_teaching = True

_TEACH_FINISH_PHRASES = (
    "教完了",
    "学完了",
    "录完了",
    "结束示教",
    "停止示教",
    "结束录制",
    "停止录制",
    "停止教学",
    "结束教学",
    "保存技能",
    "保存下来",
    "学会了吗",
    "教好了",
    "录好了",
    "finish teaching",
    "done teaching",
    "save skill",
    "stop teaching",
)
_TEACH_FINISH_EXACT = frozenset(
    {"好了", "好啦", "可以了", "完成", "完成了", "搞定", "搞定了", "保存", "done", "finish"}
)
_TEACH_CANCEL_PHRASES = (
    "取消示教",
    "放弃示教",
    "不教了",
    "别教了",
    "退出示教",
    "取消录制",
    "cancel teaching",
)
_TEACH_ANCHOR_PHRASES = (
    "记录锚点",
    "记个锚点",
    "视觉锚点",
    "打锚点",
    "记锚点",
    "记住这个位置",
    "记住目标",
    "mark anchor",
    "set anchor",
)
_TOOL_BLOCK_END_PHRASES = (
    "工具步骤结束",
    "结束工具步骤",
    "结束工具占位",
    "结束占位",
    "占位结束",
    "夹好了",
    "抓好了",
    "放好了",
    "工具好了",
    "好了继续",
    "继续下一步",
    "继续录制",
    "end tool step",
    "tool done",
)
_TOOL_BLOCK_BEGIN_ASCII_RE = re.compile(
    r"(?:准备|这一步|接下来|这里|现在)?(?:调用|使用|用)\s*([a-zA-Z][a-zA-Z0-9_.-]{2,40})(?:\s*(?:来|去)?(.{0,24}))?$",
    flags=re.IGNORECASE,
)
_TOOL_BLOCK_BEGIN_ZH_MAP: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"(?:准备|这一步|接下来|这里|现在).{0,5}(?:抓取工具|抓物工具|夹取工具|自动抓取|用抓取)(.{0,18})"
        ),
        "pick_object",
    ),
    (
        re.compile(r"(?:准备|这一步|接下来|这里|现在).{0,5}(?:放置工具|放物工具|自动放置|用放置)(.{0,18})"),
        "place_object",
    ),
    (
        re.compile(r"(?:准备|这一步|接下来|这里|现在).{0,5}(?:视觉检测|检测工具|识别工具|找物品)(.{0,18})"),
        "vision_detect",
    ),
]


def _parse_begin_tool_step_utterance(clean: str) -> tuple[str, dict[str, Any]] | None:
    """Parse Mode-2 tool placeholder start phrases during active teaching."""
    text = (clean or "").strip()
    if not text:
        return None
    m_ascii = _TOOL_BLOCK_BEGIN_ASCII_RE.search(text)
    if m_ascii:
        tool_name = m_ascii.group(1).strip()
        tail = re.sub(r"[。！？!?.,，\s]+$", "", (m_ascii.group(2) or "").strip())
        params: dict[str, Any] = {}
        if tail:
            m_obj = re.search(r"(?:抓|夹|拿|放|找|检测|识别)(?:起|住|一下|取)?(.{1,16})$", tail)
            target_txt = (m_obj.group(1) if m_obj else tail).strip()
            if target_txt:
                params["target"] = target_txt
        return tool_name, params
    for pat, tool_name in _TOOL_BLOCK_BEGIN_ZH_MAP:
        m = pat.search(text)
        if m:
            tail = re.sub(r"[。！？!?.,，\s]+$", "", (m.group(1) or "").strip())
            params = {}
            if tail:
                m_obj = re.search(r"(?:抓|夹|拿|放|找|检测|识别)(?:起|住|一下|取)?(.{1,16})$", tail)
                target_txt = (m_obj.group(1) if m_obj else tail).strip()
                if target_txt:
                    params["target"] = target_txt
            return tool_name, params
    return None


_TEACH_WAIT_RE = re.compile(
    r"(?:等|等待|停顿|停一下?|稍等)\s*([0-9]+(?:\.[0-9]+)?|[一二两三四五六七八九十]+)\s*秒",
    flags=re.IGNORECASE,
)
_ZH_DIGIT_MAP = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


def _parse_zh_or_num_seconds(raw: str) -> float | None:
    s = (raw or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    if s in _ZH_DIGIT_MAP:
        return float(_ZH_DIGIT_MAP[s])
    if len(s) == 2 and s[0] == "十" and s[1] in _ZH_DIGIT_MAP:
        return float(10 + _ZH_DIGIT_MAP[s[1]])
    if len(s) == 2 and s[1] == "十" and s[0] in _ZH_DIGIT_MAP:
        return float(_ZH_DIGIT_MAP[s[0]] * 10)
    if len(s) == 3 and s[1] == "十" and s[0] in _ZH_DIGIT_MAP and s[2] in _ZH_DIGIT_MAP:
        return float(_ZH_DIGIT_MAP[s[0]] * 10 + _ZH_DIGIT_MAP[s[2]])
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
    """Zero-LLM fast-path router for natural voice/text commands during active kinesthetic teaching."""
    low = clean.lower()
    compact = re.sub(r"[\s。，、！？!?,.;:：；'\"“”‘’]+", "", low)
    compact_trimmed = re.sub(r"(?:啊|呀|吧|啦|呢|嘛|哦|哈|咯)+$", "", compact)
    t_state = str(teaching_snap.get("state") or "RECORDING").upper()

    async def _finish_fast(
        action_payload: dict[str, Any],
        *,
        reply_override: str | None = None,
    ) -> AgentTurnResult:
        res = await self.invoke_teaching_action(action_payload, session_id=session_id)
        reply_text = reply_override if (reply_override and res.get("ok")) else str(res.get("message") or "")
        if not reply_text:
            reply_text = "操作完成。" if res.get("ok") else "示教操作未成功。"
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
                    "tool_call_id": f"teach_fast_{action_payload.get('action', 'op')}",
                    "tool_name": "teach_skill",
                    "args": action_payload,
                    "result": res,
                }
            ],
            intent={"intent_type": "TEACHING", "route_source": "teaching_fast_path"},
            started_mono=started_mono,
        )

    # 1. Cancel teaching
    if any(p in low or p in compact for p in _TEACH_CANCEL_PHRASES):
        return await _finish_fast({"action": "cancel"})

    # 1.2 End active Mode-2 Tool placeholder block (MUST precede _TEACH_FINISH_EXACT & gripper!)
    active_tool_blk = teaching_snap.get("active_tool_block")
    if active_tool_blk and any(_match_teach_kw(p, low, compact) for p in _TOOL_BLOCK_END_PHRASES):
        return await _finish_fast({"action": "end_tool_step", "step_label": clean})

    # 1.4 Begin Mode-2 Tool placeholder block ("准备用抓取工具抓杯子" / "准备调用 pick_object 抓白色杯子")
    parsed_tool = _parse_begin_tool_step_utterance(clean)
    if parsed_tool is not None:
        t_name, t_params = parsed_tool
        return await _finish_fast(
            {
                "action": "begin_tool_step",
                "tool_name": t_name,
                "tool_params": t_params,
                "step_label": clean,
            }
        )

    # 1.6 Zero-motion two-point approach staging & named skill-scoped landmark marking
    if any(_match_teach_kw(p, low, compact) for p in _LANDMARK_STAGE_APPROACH_PHRASES):
        return await _finish_fast({"action": "stage_approach"})
    parsed_lm = _parse_named_landmark_utterance(clean)
    if parsed_lm is not None:
        lm_name, lm_kind = parsed_lm
        return await _finish_fast(
            {
                "action": "mark_landmark",
                "landmark_name": lm_name,
                "landmark_kind": lm_kind,
                "step_label": clean,
            }
        )

    # 2. Finish & compile into local learned skill
    if any(p in low or p in compact for p in _TEACH_FINISH_PHRASES) or compact_trimmed in _TEACH_FINISH_EXACT:
        return await _finish_fast({"action": "finish"})

    # 3. Resume from paused posture lock
    if t_state == "PAUSED" and (compact_trimmed in _TEACH_RESUME_EXACT or "继续" in compact):
        return await _finish_fast({"action": "resume"})

    # 4. Live guarded gripper control during drag-teaching (handles "关闭夹爪/打开夹爪/夹爪打开/释放夹爪" etc.)
    grip_intent = _classify_teach_gripper_intent(clean, compact, compact_trimmed)
    if grip_intent is not None:
        reply_map = {
            "half": "半开了。",
            "close": "夹紧了。",
            "open": "松开了。",
            "release": "夹爪已释放，可以直接用手掰动开合。",
        }
        return await _finish_fast(
            {"action": "gripper", "gripper_action": grip_intent, "step_label": clean},
            reply_override=reply_map[grip_intent],
        )

    # 5. Explicit parameterized wait marker ("这里等5秒" / "等待十秒")
    m_wait = _TEACH_WAIT_RE.search(clean)
    if m_wait:
        secs = _parse_zh_or_num_seconds(m_wait.group(1))
        if secs is not None and secs >= 0.3:
            return await _finish_fast(
                {"action": "add_wait", "wait_sec": secs, "step_label": clean},
                reply_override=f"记下了，这里等待 {secs:g} 秒。",
            )

    # 5.5 Explicit L2 visual anchor snapshot ("记录锚点" / "记个锚点" / "记住这个位置")
    if any(p in low or p in compact for p in _TEACH_ANCHOR_PHRASES):
        return await _finish_fast(
            {"action": "mark_anchor", "step_label": clean},
            reply_override="好的，已记录这里的视觉锚点，继续示范抓取或按键即可。",
        )

    # 6. Status question falls through to foreground read-only handling
    if any(k in low for k in ("状态", "几帧", "进度", "多久", "status")):
        return None

    # 7. Concise step narration ("现在拿杯子", "这一步按按钮", "端出来") -> attach semantic annotation + keyframe
    if 2 <= len(clean) <= 28 and not clean.endswith(("?", "？", "吗")):
        return await _finish_fast(
            {"action": "mark_step", "step_label": clean},
            reply_override=f"记下了：{clean}。",
        )
    return None

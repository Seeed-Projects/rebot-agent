from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from rebot_agent.context.models import AgentContextBundle

_OBJECT_ALIASES = {
    "积木": "block_1",
    "block": "block_1",
    "水杯": "cup_1",
    "杯子": "cup_1",
    "cup": "cup_1",
    "签字笔": "pen_1",
    "笔": "pen_1",
    "pen": "pen_1",
    "笔记本": "notebook_1",
    "本子": "notebook_1",
    "notebook": "notebook_1",
}

_ZONE_ALIASES = {
    "左侧收纳区": "left_storage",
    "左边收纳区": "left_storage",
    "收纳区": "left_storage",
    "左侧": "left_storage",
    "left_storage": "left_storage",
    "文具区": "stationery_zone",
    "右侧杯垫区": "drink_zone",
    "杯垫区": "drink_zone",
    "右边": "drink_zone",
    "drink_zone": "drink_zone",
    "递送区": "user_handover",
    "拿过来": "user_handover",
    "递给我": "user_handover",
    "工作区": "work_center",
}


def _detect_alias(text: str, mapping: dict[str, str]) -> str | None:
    low = text.lower()
    for alias, val in mapping.items():
        if alias in low:
            return val
    return None


def _extract_tool_return_dict(content: Any) -> dict[str, Any]:
    """Normalize a pydantic_ai ToolReturnPart / FunctionToolResultEvent payload into JSON-safe dict.

    When an MCP tool returns `[TextContent(json), ImageContent(...)]`, `pydantic_ai` maps
    `content` to `list[str | BinaryContent]`. This helper extracts the JSON metadata dict
    without attempting to JSON-serialize raw `BinaryContent` bytes.
    """
    if isinstance(content, dict):
        return dict(content)
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
            return dict(parsed) if isinstance(parsed, dict) else {"message": content, "value": parsed}
        except json.JSONDecodeError:
            return {"message": content}
    if isinstance(content, list):
        extracted: dict[str, Any] = {}
        image_meta: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, dict) and not extracted:
                extracted = dict(item)
            elif isinstance(item, str) and not extracted:
                try:
                    parsed = json.loads(item)
                    if isinstance(parsed, dict):
                        extracted = dict(parsed)
                    else:
                        extracted = {"message": item}
                except json.JSONDecodeError:
                    extracted = {"message": item}
            elif hasattr(item, "data") and hasattr(item, "media_type"):
                raw_bytes = getattr(item, "data", b"")
                image_meta.append(
                    {
                        "media_type": str(getattr(item, "media_type", "image/jpeg")),
                        "bytes_size": len(raw_bytes) if isinstance(raw_bytes, (bytes, bytearray)) else 0,
                    }
                )
        if image_meta:
            extracted.setdefault("media_blocks", image_meta)
        if extracted:
            return extracted
    return {"value": str(content)}


def _normalize_match_text(text: str) -> str:
    s = re.sub(r"[\s。，、！？!?,.;:：；'\"“”‘’]+", "", (text or "").strip().lower())
    return re.sub(r"(?:一个|一杯|一下|一次|个|杯|张)", "", s)


def _match_learned_skill_in_catalog(
    user_text: str,
    catalog: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Match an active learned skill in `context.skill_catalog` via name or trigger phrases."""
    raw_low = (user_text or "").strip().lower()
    norm_text = _normalize_match_text(user_text)
    if not raw_low:
        return None
    best: tuple[int, dict[str, Any]] | None = None
    for item in catalog:
        if not isinstance(item, dict):
            continue
        if item.get("origin") != "learned" and item.get("execution_type") != "learned_trajectory":
            continue
        if item.get("available") is False:
            continue
        score = 0
        sname = str(item.get("name") or "").strip().lower()
        if sname and sname in raw_low:
            score = max(score, len(sname) + 10)
        for p in item.get("trigger_phrases") or []:
            p_raw = str(p or "").strip().lower()
            p_norm = _normalize_match_text(p_raw)
            if p_raw and len(p_raw) >= 2 and p_raw in raw_low:
                score = max(score, len(p_raw) + 8)
            elif p_norm and len(p_norm) >= 2 and p_norm in norm_text:
                score = max(score, len(p_norm) + 6)
        if score > 0 and (best is None or score > best[0]):
            best = (score, item)
    return best[1] if best is not None else None


_TEACH_START_TRIGGERS = (
    "打开示教",
    "开启示教",
    "进入示教",
    "开始示教",
    "打开教学",
    "开启教学",
    "我来教你",
    "我教你",
    "教你做",
    "教你一次",
    "教一下你",
    "start teaching",
    "open teaching",
    "teach you",
)

_UNKNOWN_CUSTOM_TASK_KWS = (
    "泡咖啡",
    "泡个咖啡",
    "泡杯咖啡",
    "冲咖啡",
    "做咖啡",
    "煮咖啡",
    "泡茶",
    "冲茶",
    "倒水",
    "倒杯水",
    "接水",
    "递纸巾",
    "拿纸巾",
    "抽纸巾",
    "按开关",
    "按按钮",
    "按下开关",
    "按下按钮",
    "开灯",
    "关灯",
    "开咖啡机",
    "削苹果",
    "开瓶盖",
    "擦桌子",
    "make coffee",
    "brew coffee",
    "pour water",
    "press button",
    "press switch",
    "hand tissue",
)


def _extract_teach_goal_for_sim(user_text: str, pending: dict[str, Any] | None) -> str:
    m = re.search(
        r"(?:教你|教一下你|示教|学习)(?:做|一下|怎么)?([^\s，,。！？!?.]{2,18})",
        user_text,
    )
    if m:
        cand = m.group(1).strip("的吧啊呢咯了")
        if cand and not any(k in cand for k in ("功能", "模式", "一次", "好了")):
            return cand
    if isinstance(pending, dict) and pending.get("missing_slot") == "teach_offer":
        partial = pending.get("partial_intent") or {}
        if isinstance(partial, dict) and partial.get("goal"):
            return str(partial["goal"])
        if pending.get("original_text"):
            cleaned = re.sub(r"^(?:请|帮我|给我|麻烦|你能|可以)+", "", str(pending["original_text"]).strip())
            cleaned = re.sub(r"[。！？!?.,，\s]+$", "", cleaned)
            if cleaned:
                return cleaned
    return "自定义示教动作"


def _extract_replay_params_for_sim(user_text: str) -> dict[str, Any]:
    low = (user_text or "").lower()
    params: dict[str, Any] = {}
    if any(k in low for k in ("慢一点", "慢点", "轻一点", "稳一点", "slower")):
        params["speed_scale"] = 0.45
    elif any(k in low for k in ("快一点", "快点", "faster")):
        params["speed_scale"] = 0.85
    m_wait = re.search(r"(?:多等|等|等待)\s*([0-9]+(?:\.[0-9]+)?)\s*秒", user_text)
    if m_wait:
        try:
            params["wait_overrides"] = {"wait_1_sec": float(m_wait.group(1))}
        except ValueError:
            pass
    return params


def _extract_track_target_query(text_raw: str) -> tuple[bool, str]:
    """Extract tracking target query and whether speaker DoA orientation should run first."""
    low_s = text_raw.lower()
    if any(k in low_s for k in ("我的脸", "人脸", "对着我拍", "对着我", "拍我", "跟我", "跟随我", "face")):
        return True, "face"
    for kw, q in (
        ("水杯", "水杯"),
        ("杯子", "水杯"),
        ("瓶子", "瓶子"),
        ("手机", "手机"),
        ("笔记本", "笔记本电脑"),
        ("键盘", "键盘"),
        ("鼠标", "鼠标"),
        ("猫", "猫"),
        ("狗", "狗"),
        ("书", "书"),
        ("玩偶", "玩偶"),
        ("魔方", "魔方"),
        ("cup", "cup"),
        ("bottle", "bottle"),
        ("phone", "cell phone"),
        ("person", "person"),
    ):
        if kw in low_s:
            return False, q
    # Generic pattern: "跟随/追踪/跟拍(一下|那个|这个)?<物体>"
    m_obj = re.search(r"(?:跟随|追踪|跟踪|跟拍|盯着)(?:一下|这个|那个)?([^\s，,。！？!?.]{1,12})", text_raw)
    if m_obj:
        cand = m_obj.group(1).strip("的吧啊呢")
        if cand and cand not in ("目标", "中央目标", "画面中央", "手持物"):
            return False, cand
    return False, ""


@dataclass
class IntentContext:
    context: AgentContextBundle
    available_names: set[str]
    wait_for_completion: bool
    user_text: str

    @property
    def low(self):
        return self.user_text.lower()

    @property
    def pending(self):
        return self.context.user_instruction.get("pending_state") or {}

    @property
    def tracking_active(self):
        return bool((self.context.robot_state.get("tracking") or {}).get("active"))

    def hw_missing_reply(self, required: list[str], action_label: str) -> str | None:
        hw_profile = (self.context.robot_state or {}).get("hardware_profile") or {}
        installed_caps = set(hw_profile.get("installed_capabilities") or [])
        unavail_caps = hw_profile.get("unavailable_capabilities") or {}
        if not hw_profile:
            return None
        missing_reasons: list[str] = []
        for cap in required:
            info = unavail_caps.get(cap)
            if info and info.get("status") in ("not_installed", "offline"):
                missing_reasons.append(str(info.get("reason") or f"缺少 {cap}"))
            elif installed_caps and cap not in installed_caps:
                missing_reasons.append(f"未装配 {cap}")
        if not missing_reasons:
            return None
        return (
            f"当前机械臂无法执行「{action_label}」：{'；'.join(missing_reasons)}。"
            "您仍可使用机械臂复位、互动动作或已知坐标移动等不依赖该外设的功能。"
        )

    def zone_label(self, zid: str | None) -> str:
        desk_zones = self.context.world_state.get("desk_zones") or {}
        if not zid:
            return "桌面"
        z = desk_zones.get(zid)
        if isinstance(z, dict) and z.get("label"):
            return str(z["label"])
        return zid

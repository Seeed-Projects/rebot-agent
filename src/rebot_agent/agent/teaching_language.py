"""Shared phrases for human-guided interaction during teaching and free drag."""

import re

_TEACH_RESUME_EXACT = frozenset({"继续", "继续吧", "继续示教", "继续拖动", "恢复示教", "恢复拖动", "resume"})
_TEACH_GRIPPER_HALF = ("半开", "夹爪半开", "开一半", "半合", "half gripper", "half open")
_TEACH_GRIPPER_RELEASE = (
    "释放夹爪",
    "手掰夹爪",
    "夹爪手掰",
    "夹爪零重力",
    "夹爪松力",
    "free gripper",
    "release torque",
)
_TEACH_GRIPPER_CLOSE_DIRECT = (
    "夹紧",
    "抓紧",
    "闭合",
    "合拢",
    "夹住",
    "抓住",
    "捏紧",
    "捏住",
    "收紧",
    "闭爪",
    "关爪",
    "合爪",
    "close gripper",
    "close claw",
    "close hand",
    "grip",
    "grasp",
)
_TEACH_GRIPPER_OPEN_DIRECT = (
    "松开",
    "张开",
    "放开",
    "松手",
    "放下",
    "放手",
    "开爪",
    "张爪",
    "open gripper",
    "open claw",
    "open hand",
    "release",
    "let go",
)
_TEACH_GRIPPER_CLOSE_EXACT = frozenset(
    {"关闭", "关上", "关", "闭上", "闭合", "合上", "合", "夹", "抓", "close", "grip", "grasp"}
)
_TEACH_GRIPPER_OPEN_EXACT = frozenset({"打开", "开", "张开", "松开", "放开", "open", "release"})
_TEACH_GRIPPER_NOUN_RE = re.compile(r"(?:夹爪|爪子|机械爪|手爪|夹子|gripper|claw)", flags=re.IGNORECASE)
_TEACH_GRIPPER_CLOSE_PAIR_RE = re.compile(
    r"(?:(?:夹爪|爪子|机械爪|手爪|夹子).{0,5}(?:关|闭|合|夹|抓|收|捏)"
    r"|(?:关闭|关上|关掉|关一下|关一点|关|闭合|闭上|合上|合拢|合一下|夹紧|夹住|夹一下|抓紧|抓住|收紧|收起|捏紧).{0,5}(?:夹爪|爪子|机械爪|手爪|夹子))",
    flags=re.IGNORECASE,
)
_TEACH_GRIPPER_OPEN_PAIR_RE = re.compile(
    r"(?:(?:夹爪|爪子|机械爪|手爪|夹子).{0,5}(?:开|松|放|张)"
    r"|(?:打开|张开|放开|松开|开启|开一下|开一点|张大|松一点|开).{0,5}(?:夹爪|爪子|机械爪|手爪|夹子))",
    flags=re.IGNORECASE,
)
_TEACH_NON_GRIPPER_TARGET_RE = re.compile(
    r"(?:示教|教学|录制|抽屉|咖啡机|开关|按钮|按键|灯光|台灯|电灯|灯|门|盖子|瓶盖|盒盖|电源|水龙头|冰箱|箱子|盒子)",
    flags=re.IGNORECASE,
)

# Unlimited free-drag / zero-gravity mode fast-path phrases (distinct from skill teaching)
_LANDMARK_STAGE_APPROACH_PHRASES = (
    "记进出预备点",
    "记录进出预备点",
    "记预备点",
    "记录预备点",
    "记安全预备点",
    "打预备点",
    "记外侧预备点",
    "设为预备点",
    "stage approach",
)
_LANDMARK_MARK_NAMED_RES = (
    re.compile(
        r"(?:记住|记下|记录|把)(?:这里|这儿|当前位置|这个位置|这个点|这点)(?:叫做?|设为|记为|标记为|命名为|为)\s*([^，。！？!?,\s]{1,20})",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"(?:打个?地?标?点|空间打点|标记地标|记个?地标)(?:叫做?|为|：|:|\s)*([^，。！？!?,\s]{1,20})",
        flags=re.IGNORECASE,
    ),
)


def _infer_landmark_kind_from_name(name: str) -> str:
    s = (name or "").strip().lower()
    if any(k in s for k in ("出水口", "凹槽", "杯槽", "槽", "洞", "口", "spout", "recess", "slot")):
        return "recess_target"
    if any(k in s for k in ("按钮", "按键", "开关", "键", "button", "switch", "press")):
        return "press_target"
    if any(k in s for k in ("放置", "上菜", "放杯", "杯垫", "桌面", "区", "place", "serve", "zone")):
        return "place_zone"
    if any(k in s for k in ("抓取", "取物", "取杯", "拿", "grasp", "pick")):
        return "grasp_point"
    return "pose"


def _parse_named_landmark_utterance(clean: str) -> tuple[str, str] | None:
    """Return `(landmark_name, inferred_kind)` if utterance explicitly names a spatial landmark."""
    text = (clean or "").strip()
    if not text or any(k in text for k in ("视觉锚点", "记锚点", "打锚点", "记录锚点", "记个锚点")):
        return None
    for pat in _LANDMARK_MARK_NAMED_RES:
        m = pat.search(text)
        if m:
            raw_name = re.sub(r"[。！？!?.,，\s]+$", "", m.group(1).strip())
            if raw_name and raw_name not in ("锚点", "视觉锚点", "预备点"):
                return raw_name, _infer_landmark_kind_from_name(raw_name)
    return None


def _match_teach_kw(kw: str, low: str, compact: str) -> bool:
    if kw.isascii():
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", low))
    return kw in low or kw in compact


def _classify_teach_gripper_intent(
    clean: str,
    compact: str,
    compact_trimmed: str,
) -> str | None:
    """Classify natural Chinese/English gripper commands during kinesthetic teaching without false triggers."""
    low = clean.lower()
    if any(_match_teach_kw(p, low, compact) for p in _TEACH_GRIPPER_RELEASE):
        return "release"
    if any(_match_teach_kw(p, low, compact) for p in _TEACH_GRIPPER_HALF):
        return "half"

    has_gripper_noun = bool(_TEACH_GRIPPER_NOUN_RE.search(compact))
    has_other_target = bool(_TEACH_NON_GRIPPER_TARGET_RE.search(compact))

    # 1. Explicit noun + verb pairing in either word order ("关闭夹爪", "夹爪关闭", "把夹爪打开", "打开一下夹爪")
    if has_gripper_noun:
        if _TEACH_GRIPPER_CLOSE_PAIR_RE.search(compact):
            return "close"
        if _TEACH_GRIPPER_OPEN_PAIR_RE.search(compact):
            return "open"

    # 2. Unambiguous direct gripper/grasp verbs ("夹紧", "夹住抽屉把手", "闭合", "松开", "张开", "close gripper")
    if any(_match_teach_kw(p, low, compact) for p in _TEACH_GRIPPER_CLOSE_DIRECT):
        return "close"
    if any(_match_teach_kw(p, low, compact) for p in _TEACH_GRIPPER_OPEN_DIRECT):
        return "open"

    # 3. Short standalone open/close commands ("关闭", "打开", "合上", "关上") when no other target is mentioned
    if not has_other_target:
        short_cmd = re.sub(r"^(?:请|帮我|给我|把|现在|先|再|去)?(?:一下)?", "", compact_trimmed)
        short_cmd = re.sub(r"(?:一下|一点|吧|了|呀|啊|哦)+$", "", short_cmd)
        if compact_trimmed in _TEACH_GRIPPER_CLOSE_EXACT or short_cmd in _TEACH_GRIPPER_CLOSE_EXACT:
            return "close"
        if compact_trimmed in _TEACH_GRIPPER_OPEN_EXACT or short_cmd in _TEACH_GRIPPER_OPEN_EXACT:
            return "open"

    return None


def _infer_teach_goal_from_utterance(text: str) -> str:
    clean = re.sub(
        r"^(?:请|麻烦|你能|你可以|帮我|给我|我想让你|能不能|可以|现在|再去|去)+", "", (text or "").strip()
    )
    clean = re.sub(r"[。！？!?.,，\s]+$", "", clean).strip()
    clean = re.sub(r"^(?:一下|个|一个)", "", clean).strip()
    return clean or (text or "").strip() or "自定义示教动作"

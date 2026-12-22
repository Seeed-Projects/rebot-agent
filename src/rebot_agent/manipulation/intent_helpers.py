"""Shared natural-language grasp intent parsing and multi-strategy priority resolution.

Used by independent grasp tool `intent.py` hooks without any cross-tool imports.
"""

from __future__ import annotations

import re
from typing import Any, Literal

GraspChannel = Literal["wrist_rgb", "rgbd"]

_GRASP_TRIAL = re.compile(r"(?:只)?(?:试运行|仅推理|只推理|不动作|不要动机械臂|dry[ _-]?run)", re.I)

_EXPLICIT_RGBD_RE = re.compile(
    r"(?:(?:请|帮我|麻烦你|给我)?(?:使用|用|通过))?"
    r"(?:桌面(?:固定)?(?:RGB[- ]?D|深度|摄像头|相机)|RGB[- ]?D|深度(?:视觉|摄像头|相机)?(?=(?:摄像头|相机|抓|夹|拿|把|\s|$))|3D(?:视觉|深度)?)"
    r"(?:摄像头|相机)?",
    re.I,
)
_EXPLICIT_WRIST_RGB_RE = re.compile(
    r"(?:(?:请|帮我|麻烦你|给我)?(?:使用|用|通过))?"
    r"(?:腕部(?:单目)?(?:RGB)?|单目(?:RGB)?|眼在手上)"
    r"(?:摄像头|相机)?",
    re.I,
)

_CHANNEL_ALIASES: dict[GraspChannel, frozenset[str]] = {
    "wrist_rgb": frozenset(
        {"wrist_rgb", "grasp_wrist_rgb", "grasp-wrist-rgb", "manipulation.grasp_wrist_rgb"}
    ),
    "rgbd": frozenset({"rgbd", "grasp_rgbd", "grasp-rgbd", "manipulation.grasp_rgbd"}),
}


def detect_explicit_grasp_channel(text: str) -> GraspChannel | None:
    """Detect whether the user explicitly named wrist monocular RGB or RGB-D depth grasping."""
    if _EXPLICIT_RGBD_RE.search(text):
        return "rgbd"
    if _EXPLICIT_WRIST_RGB_RE.search(text):
        return "wrist_rgb"
    return None


def parse_single_grasp_args(text: str) -> dict[str, Any] | None:
    """Parse a direct, single-object grasp request into `{target_query, dry_run, wait}`."""
    raw = text.strip(" 。！!.")
    dry_run = bool(_GRASP_TRIAL.search(raw))
    cleaned = _GRASP_TRIAL.sub("", raw).strip(" ，,：:")
    cleaned = _EXPLICIT_RGBD_RE.sub("", cleaned).strip(" ，,：:")
    cleaned = _EXPLICIT_WRIST_RGB_RE.sub("", cleaned).strip(" ，,：:")
    cleaned = re.sub(r"^(?:请|帮我|麻烦你|给我|视觉|使用|用|通过|\s)+", "", cleaned)
    match = re.fullmatch(
        r"(?:(?:抓取|抓起|夹取|夹起|拿起|抓住|夹住|抓(?!拍|紧)|夹(?!爪|紧)|pick up |grasp )(?:一下)?(.*)"
        r"|把(.+?)(?:抓起来|夹起来|拿起来|抓起|夹起|拿起|抓住|夹住))",
        cleaned,
        re.I,
    )
    if not match:
        return None
    query = (match[1] or match[2] or "").strip()
    if re.search(
        r"[，,。；;？?！!：:]|然后|放|递|送|移到|再|并|不要|取消|停止|测试|模拟|吗|能否|如何|怎么|"
        r"夹爪|画面|照片|视频|拍照|摄像头|镜头|试试|试一下|是否|不动|不执行|先别|不抓|不夹|"
        r"\b(?:and|place|move|don't|not|test)\b",
        query,
        re.I,
    ):
        return None
    if query in ("这个", "那个", "物体", "目标", "一下", "工具", "技能") or not query:
        return None
    return {"target_query": query, "dry_run": dry_run, "wait": True}


def _matches_strategy(token: str, *, canonical_id: str, tool_name: str, channel: GraspChannel) -> bool:
    norm = token.strip().lower()
    if not norm:
        return False
    return norm in {canonical_id.lower(), tool_name.lower(), *_CHANNEL_ALIASES[channel]}


def resolve_grasp_intent_priority(
    ctx: Any,
    *,
    canonical_id: str,
    tool_name: str,
    channel: GraspChannel,
    default_priority: int = 50,
) -> tuple[int, bool] | None:
    """Compute `(priority, explicit)` for a grasp intent hook, or `None` if it should yield.

    Guarantees deterministic tie-breaking when multiple grasp tools coexist and graceful
    degradation when a higher-priority grasp tool is currently unavailable (e.g. uncalibrated).
    """
    explicit_channel = detect_explicit_grasp_channel(ctx.user_text)
    if explicit_channel is not None and explicit_channel != channel:
        return None

    tool_defs = ctx.context.tool_definitions
    unavailable_tools = ctx.context.unavailable_tools
    unavail_ids = {str(u.get("canonical_id") or "") for u in unavailable_tools}
    tool_exposed = tool_name in ctx.available_names and any(
        t.get("canonical_id") == canonical_id for t in tool_defs
    )
    self_unavailable = canonical_id in unavail_ids or not tool_exposed

    # Explicit user mention of this camera/grasp channel wins with highest priority,
    # even when unavailable so the user receives an exact hardware/calibration diagnostic.
    if explicit_channel == channel:
        if tool_exposed or canonical_id in unavail_ids:
            return 30, True
        return None

    # Generic grasp request: if this tool is unavailable while another grasp tool is ready, yield!
    other_ready_grasp = any(
        t.get("canonical_id") != canonical_id
        and t.get("name") in ctx.available_names
        and "grasp" in (t.get("tags") or [])
        and str(t.get("canonical_id") or "") not in unavail_ids
        for t in tool_defs
    )
    if self_unavailable and other_ready_grasp:
        return None
    if not tool_exposed and canonical_id not in unavail_ids:
        return None

    policy = (ctx.context.robot_state or {}).get("grasp_policy") or {}
    preferred = str(policy.get("preferred_strategy") or "auto").strip()
    if preferred and preferred.lower() != "auto":
        if _matches_strategy(preferred, canonical_id=canonical_id, tool_name=tool_name, channel=channel):
            return 35, False

    raw_order = policy.get("strategy_priority") or []
    for idx, token in enumerate(raw_order):
        if _matches_strategy(str(token), canonical_id=canonical_id, tool_name=tool_name, channel=channel):
            return 40 + idx, False

    return default_priority, False

"""Shared zero-LLM deterministic stop-keyword classifier (Tier-1 E-Stop & Tier-2 Soft-Stop).

Lives in `core/` so `voice/`, `channels/`, and `agent/` all share identical normalization,
punctuation stripping, and false-positive guards without violating module import layering.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal

StopIntent = Literal["estop", "soft_stop"] | None

ESTOP_KEYWORDS: tuple[str, ...] = (
    "紧急停止",
    "急停",
    "emergency stop",
    "e-stop",
    "estop",
)

DEFAULT_SOFT_STOP_PHRASES: tuple[str, ...] = (
    "停止",
    "停下",
    "别动",
    "取消任务",
    "取消当前",
    "停住",
    "stop",
    "cancel",
    "halt",
)

_STANDALONE_SHORT_STOPS: frozenset[str] = frozenset(
    {
        "停",
        "停下",
        "停下来",
        "停止",
        "停住",
        "别动",
        "别动了",
        "不要动",
        "停一下",
        "stop",
        "cancel",
        "halt",
        "abort",
    }
)

# Phrases that legitimately contain "停" / "stop" in non-stop meanings
_NON_STOP_CONTEXT_RE = re.compile(
    r"(停靠|停放|停机坪|停留|停在|不要停|别停|不用停|别停止|不要停止|don'?t\s+stop|do\s+not\s+stop)",
    flags=re.IGNORECASE,
)

# Phrases during kinesthetic teaching that mean "finish and save the teaching session" rather than aborting
_TEACH_FINISH_STOP_RE = re.compile(
    r"(停止示教|结束示教|停止录制|结束录制|停止教学|结束教学|stop\s+teach(?:ing)?|stop\s+record(?:ing)?|finish\s+teach(?:ing)?)",
    flags=re.IGNORECASE,
)

_PUNCT_RE = re.compile(r"[\s。，、！？!?,.;:：；'\"“”‘’()（）\[\]【】~～\-—…]+")
_TRAILING_PARTICLES_RE = re.compile(r"(?:啊|呀|吧|啦|呢|嘛|哦|哈|咯)+$")


def normalize_stop_text(text: str) -> str:
    """Normalize ASR/user text by lowercasing and stripping edge punctuation/particles."""
    raw = text.strip().lower()
    # Collapse outer punctuation while preserving inner spaces for English word boundaries
    cleaned = re.sub(r"[。，、！？!?,.;:：；'\"“”‘’()（）\[\]【】~～…]+", " ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = _TRAILING_PARTICLES_RE.sub("", cleaned).strip()
    return cleaned


def _compact_cjk(text: str) -> str:
    return _PUNCT_RE.sub("", text.strip().lower())


def classify_stop_intent(
    text: str,
    *,
    extra_soft_stop_keywords: Iterable[str] | None = None,
    pending_confirm: bool = False,
    teach_mode: bool = False,
) -> StopIntent:
    """Classify deterministic zero-LLM stop intents while avoiding false positives like '回到停靠位'."""
    if not text or not text.strip():
        return None

    low = text.strip().lower()
    norm = normalize_stop_text(text)
    compact = _TRAILING_PARTICLES_RE.sub("", _compact_cjk(text))

    # Tier-1: Emergency stop (fail-safe; always highest priority, even during kinesthetic teaching!)
    for kw in ESTOP_KEYWORDS:
        if kw.isascii():
            if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", low):
                return "estop"
        elif kw in low or kw in compact:
            return "estop"

    # Guard: during active teaching, "停止示教 / 结束录制" finishes & compiles the skill instead of soft-stopping
    if teach_mode and (_TEACH_FINISH_STOP_RE.search(low) or _TEACH_FINISH_STOP_RE.search(compact)):
        return None

    # Guard: if user is answering a high-risk confirmation prompt with just "取消", let confirmation flow handle it
    if pending_confirm and compact in ("取消", "cancel"):
        return None

    # Guard: reject negated stop or posture/location phrases like "回到停靠位" / "不要停止"
    if _NON_STOP_CONTEXT_RE.search(low) or _NON_STOP_CONTEXT_RE.search(compact):
        return None

    # Tier-2a: Exact normalized short stop command (handles "停。", "停！", "停一下", "Stop.", etc.)
    if norm in _STANDALONE_SHORT_STOPS or compact in _STANDALONE_SHORT_STOPS:
        return "soft_stop"

    # Tier-2b: Explicit stop phrases inside a sentence (respect ASCII word boundaries so 'desktop' != 'stop')
    phrases: list[str] = list(DEFAULT_SOFT_STOP_PHRASES)
    if extra_soft_stop_keywords is not None:
        for item in extra_soft_stop_keywords:
            k = str(item or "").strip().lower()
            if not k or k == "停":
                # Single char "停" is handled strictly by Tier-2a standalone check to avoid false positives
                continue
            if k not in phrases:
                phrases.append(k)

    for kw in phrases:
        if kw.isascii():
            if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", norm):
                return "soft_stop"
        elif kw in norm or kw in compact:
            return "soft_stop"

    return None

"""IntentRouter: Fast-path rule matching + local SLM classification + ambiguity clarification."""

from __future__ import annotations

import time

from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.intent.schemas import IntentResult, IntentType, PendingClarification
from rebot_agent.models.base import ChatMessage, ModelCapability, ModelRequest
from rebot_agent.models.router import ModelRouter
from rebot_agent.skills.registry import SkillRegistry
from rebot_agent.world.models import WorldSnapshot

_STOP_KEYWORDS = ("停止", "停下", "别动", "取消任务", "取消当前", "stop", "cancel", "halt")
_CONFIRM_YES = ("确认", "好的", "可以", "执行", "是的", "行", "ok", "yes", "confirm")
_CONFIRM_NO = ("不要", "算了", "拒绝", "不执行", "取消", "no", "deny")

_OBJECT_ALIASES = {
    "积木": "block_1",
    "block": "block_1",
    "水杯": "cup_1",
    "杯子": "cup_1",
    "cup": "cup_1",
    "笔": "pen_1",
    "签字笔": "pen_1",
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


class IntentRouter:
    """Routes user instructions to fast-path rules, dynamic installed skills, local SLM, or complex planning."""

    def __init__(
        self,
        model_router: ModelRouter,
        metrics: MetricsCollector | None = None,
        registry: SkillRegistry | None = None,
    ) -> None:
        self._model_router = model_router
        self._metrics = metrics
        self._registry = registry

    def _detect_object(self, text: str) -> str | None:
        low = text.lower()
        for alias, oid in _OBJECT_ALIASES.items():
            if alias in low:
                return oid
        return None

    def _detect_zone(self, text: str) -> str | None:
        low = text.lower()
        for alias, zid in _ZONE_ALIASES.items():
            if alias in low:
                return zid
        return None

    def classify_fast_rules(
        self,
        text: str,
        *,
        world: WorldSnapshot,
        pending: PendingClarification | None = None,
        started_mono: float | None = None,
    ) -> IntentResult | None:
        """Zero-LLM deterministic rule classification (<1ms). Returns None if open/ambiguous."""
        t0 = time.monotonic() if started_mono is None else started_mono
        clean = text.strip()
        low = clean.lower()

        # 1. Highest priority: user stop / cancel command (never waits for LLM!)
        if any(k in low for k in _STOP_KEYWORDS) and not (
            pending and pending.missing_slot == "confirm_task" and low in ("取消",)
        ):
            res = IntentResult(
                intent_type=IntentType.STOP_CANCEL,
                confidence=0.99,
                fast_path=True,
                goal=clean,
                action="soft_stop",
                priority=100,
                route_source="rule",
                latency_ms=self._record_latency(t0),
            )
            return res

        # 2. Pending confirmation or clarification slot resolution
        if pending is not None:
            if pending.missing_slot == "confirm_task":
                if any(k in low for k in _CONFIRM_YES):
                    return IntentResult(
                        intent_type=IntentType.CONFIRMATION_REPLY,
                        confidence=0.98,
                        fast_path=True,
                        goal=pending.original_text,
                        confirmed=True,
                        route_source="rule",
                        latency_ms=self._record_latency(t0),
                    )
                if any(k in low for k in _CONFIRM_NO):
                    return IntentResult(
                        intent_type=IntentType.CONFIRMATION_REPLY,
                        confidence=0.98,
                        fast_path=True,
                        goal=pending.original_text,
                        confirmed=False,
                        route_source="rule",
                        latency_ms=self._record_latency(t0),
                    )
            elif pending.missing_slot == "target_object":
                obj = self._detect_object(clean)
                if obj:
                    merged_goal = f"{pending.original_text}（目标：{clean}）"
                    return IntentResult(
                        intent_type=IntentType.COMPLEX_TASK,
                        confidence=0.95,
                        fast_path=False,
                        goal=merged_goal,
                        target_object=obj,
                        target_zone=pending.partial_intent.get("target_zone"),
                        route_source="rule",
                        latency_ms=self._record_latency(t0),
                    )

        # 2.5 Dynamically installed / custom skills matched by trigger_keywords or skill name
        if self._registry is not None:
            matched_skill = self._registry.match_installed_skill_by_text(clean)
            if matched_skill is not None:
                return IntentResult(
                    intent_type=IntentType.SIMPLE_CONTROL,
                    confidence=0.95,
                    fast_path=True,
                    goal=clean,
                    action="invoke_skill",
                    constraints={
                        "skill_id": matched_skill.skill_id,
                        "skill_name": matched_skill.name,
                    },
                    priority=70,
                    route_source="dynamic_skill_registry",
                    latency_ms=self._record_latency(t0),
                )

        # 3. Fast-path deterministic rules for simple controls & emotions (still validated by PlanValidator!)
        if any(k in low for k in ("复位", "回零", "归位", "回到初始", "home")):
            return IntentResult(
                intent_type=IntentType.SIMPLE_CONTROL,
                confidence=0.98,
                fast_path=True,
                goal=clean,
                action="home",
                priority=80,
                route_source="rule",
                latency_ms=self._record_latency(t0),
            )

        if any(k in low for k in ("跟着我的手", "跟着手", "追踪手", "手部追踪", "track hand")):
            return IntentResult(
                intent_type=IntentType.SIMPLE_CONTROL,
                confidence=0.96,
                fast_path=True,
                goal=clean,
                action="track_hand",
                priority=75,
                route_source="rule",
                latency_ms=self._record_latency(t0),
            )

        if any(k in low for k in ("点个头", "点头", "nod")):
            return IntentResult(
                intent_type=IntentType.EMOTION,
                confidence=0.97,
                fast_path=True,
                goal=clean,
                emotion="nod",
                priority=65,
                route_source="rule",
                latency_ms=self._record_latency(t0),
            )
        if any(k in low for k in ("摇个头", "摇头", "shake")):
            return IntentResult(
                intent_type=IntentType.EMOTION,
                confidence=0.97,
                fast_path=True,
                goal=clean,
                emotion="shake",
                priority=65,
                route_source="rule",
                latency_ms=self._record_latency(t0),
            )
        if any(k in low for k in ("心情不太好", "不开心", "难过", "有点累", "安慰")):
            return IntentResult(
                intent_type=IntentType.EMOTION,
                confidence=0.95,
                fast_path=True,
                goal=clean,
                emotion="comfort",
                priority=60,
                route_source="rule",
                latency_ms=self._record_latency(t0),
            )

        if any(
            k in low
            for k in (
                "找到",
                "找一下",
                "在哪",
                "扫描桌面",
                "看看桌上",
                "看一下桌面",
                "看下桌面",
                "看看桌面",
                "查看桌面",
                "桌面上有什么",
                "桌面有什么",
                "桌上有什么",
            )
        ):
            target = self._detect_object(clean)
            if target:
                return IntentResult(
                    intent_type=IntentType.SIMPLE_CONTROL,
                    confidence=0.95,
                    fast_path=True,
                    goal=clean,
                    action="locate_object",
                    target_object=target,
                    priority=70,
                    route_source="rule",
                    latency_ms=self._record_latency(t0),
                )
            return IntentResult(
                intent_type=IntentType.SIMPLE_CONTROL,
                confidence=0.94,
                fast_path=True,
                goal=clean,
                action="detect_objects",
                priority=70,
                route_source="rule",
                latency_ms=self._record_latency(t0),
            )

        # 4. Complex manipulation / desktop organization tasks
        if any(k in low for k in ("整理", "收拾", "tidy")):
            return IntentResult(
                intent_type=IntentType.COMPLEX_TASK,
                confidence=0.96,
                fast_path=False,
                goal=clean,
                action="tidy_desk",
                priority=50,
                route_source="rule",
                latency_ms=self._record_latency(t0),
            )

        target_obj = self._detect_object(clean)
        target_zone = self._detect_zone(clean)
        if any(k in low for k in ("拿", "递", "放", "抓", "夹", "移", "pick", "place", "bring")):
            if target_obj is None:
                known = "、".join(o.label for o in world.objects.values()) or "蓝色积木、黑色签字笔、陶瓷水杯、笔记本"
                return IntentResult(
                    intent_type=IntentType.CLARIFICATION_NEEDED,
                    confidence=0.90,
                    fast_path=True,
                    goal=clean,
                    target_zone=target_zone,
                    clarification_question=f"请问您具体想让我操作哪件物品？当前桌面可见：{known}。",
                    route_source="rule",
                    latency_ms=self._record_latency(t0),
                )
            return IntentResult(
                intent_type=IntentType.COMPLEX_TASK,
                confidence=0.95,
                fast_path=False,
                goal=clean,
                action="pick_and_place",
                target_object=target_obj,
                target_zone=target_zone,
                priority=55,
                route_source="rule",
                latency_ms=self._record_latency(t0),
            )

        return None

    async def classify(
        self,
        text: str,
        *,
        world: WorldSnapshot,
        pending: PendingClarification | None = None,
    ) -> IntentResult:
        t0 = time.monotonic()
        fast = self.classify_fast_rules(text, world=world, pending=pending, started_mono=t0)
        if fast is not None:
            return fast

        clean = text.strip()
        # 5. Local SLM intent classification fallback for open utterances
        try:
            resp = await self._model_router.complete(
                ModelRequest(
                    capability=ModelCapability.INTENT_FAST,
                    messages=[
                        ChatMessage(
                            role="system",
                            content=(
                                "分类用户输入为 STOP_CANCEL/SIMPLE_CONTROL/EMOTION/COMPLEX_TASK/CHAT，"
                                '只输出紧凑JSON，如 {"intent_type":"CHAT","confidence":0.9}。'
                            ),
                        ),
                        ChatMessage(role="user", content=clean),
                    ],
                    max_tokens=96,
                    temperature=0.0,
                    json_mode=True,
                ),
                prefer_local=True,
            )
            parsed = resp.parsed_json or {}
            raw_type = str(parsed.get("intent_type", "CHAT")).upper()
            intent_type = IntentType(raw_type) if raw_type in IntentType.__members__ else IntentType.CHAT
            return IntentResult(
                intent_type=intent_type,
                confidence=float(parsed.get("confidence", 0.85)),
                fast_path=intent_type in (IntentType.STOP_CANCEL, IntentType.SIMPLE_CONTROL, IntentType.EMOTION),
                goal=str(parsed.get("goal") or clean),
                action=parsed.get("action"),
                target_object=parsed.get("target"),
                emotion=parsed.get("emotion"),
                route_source="local_slm" if resp.is_local else "cloud_llm",
                latency_ms=self._record_latency(t0),
            )
        except Exception:
            return IntentResult(
                intent_type=IntentType.CHAT,
                confidence=0.7,
                fast_path=True,
                goal=clean,
                route_source="rule_fallback",
                latency_ms=self._record_latency(t0),
            )

    def _record_latency(self, start_mono: float) -> float:
        ms = round((time.monotonic() - start_mono) * 1000.0, 3)
        if self._metrics is not None:
            self._metrics.observe("intent_latency_ms", ms, unit="ms")
        return ms

"""Deterministic MockModelProvider for zero-API-key offline demos, planning, and fault tests."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from rebot_agent.core.config import ModelProviderConfig
from rebot_agent.models.base import (
    BaseModelProvider,
    ModelCapability,
    ModelRequest,
    ModelResponse,
)


class MockModelProvider(BaseModelProvider):
    """Deterministic simulated LLM/SLM supporting structured planning and fault injection."""

    def __init__(self, config: ModelProviderConfig, *, simulated_latency_sec: float = 0.005) -> None:
        super().__init__(config)
        self._simulated_latency_sec = simulated_latency_sec
        self.force_error: str | None = None
        self.force_timeout: bool = False
        self.call_count: int = 0

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.call_count += 1
        t0 = time.monotonic()

        if self.force_timeout:
            await asyncio.sleep(self.config.timeout_sec + 0.05)
            raise TimeoutError(f"Mock provider '{self.provider_id}' simulated timeout.")
        if self.force_error:
            raise RuntimeError(self.force_error)

        if self._simulated_latency_sec > 0:
            await asyncio.sleep(self._simulated_latency_sec)

        user_text = ""
        for m in reversed(request.messages):
            if m.role == "user":
                user_text = m.content
                break

        parsed: dict[str, Any] | None = None
        if request.capability == ModelCapability.INTENT_FAST:
            parsed = self._mock_intent(user_text)
            content = json.dumps(parsed, ensure_ascii=False)
        elif request.capability in (ModelCapability.PLANNING, ModelCapability.REPLANNING):
            parsed = self._mock_plan(user_text, request.context)
            content = json.dumps(parsed, ensure_ascii=False)
        else:
            content = self._mock_chat(user_text)

        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return ModelResponse(
            provider_id=self.provider_id,
            model_name=self.config.model_name,
            content=content,
            parsed_json=parsed,
            latency_ms=latency_ms,
            prompt_tokens=max(10, len(user_text)),
            completion_tokens=max(10, len(content) // 2),
            is_local=self.config.is_local,
        )

    async def test_connection(self) -> tuple[bool, str, float]:
        if self.force_error:
            return False, f"模拟故障: {self.force_error}", 1.0
        if self.force_timeout:
            return False, "模拟超时不可用", 1.0
        return True, f"Mock Provider '{self.config.model_name}' 就绪", 0.5

    def _mock_intent(self, text: str) -> dict[str, Any]:
        t = text.strip().lower()
        if any(k in t for k in ("停止", "停下", "别动", "取消", "stop", "cancel")):
            return {"intent_type": "STOP_CANCEL", "confidence": 0.99, "goal": text}
        if any(k in t for k in ("整理", "收拾", "tidy")):
            return {"intent_type": "COMPLEX_TASK", "confidence": 0.95, "goal": "tidy_desk"}
        if any(k in t for k in ("积木", "放到", "拿过来", "递给我", "水杯", "放回")):
            return {"intent_type": "COMPLEX_TASK", "confidence": 0.93, "goal": text}
        if any(k in t for k in ("找到", "找一下", "在哪里", "笔")):
            return {"intent_type": "SIMPLE_CONTROL", "confidence": 0.92, "action": "locate", "target": "pen"}
        if any(k in t for k in ("跟着", "追踪", "track")):
            return {"intent_type": "SIMPLE_CONTROL", "confidence": 0.94, "action": "track_hand"}
        if any(k in t for k in ("复位", "回零", "归位", "home")):
            return {"intent_type": "SIMPLE_CONTROL", "confidence": 0.96, "action": "home"}
        if any(k in t for k in ("点头", "摇头", "开心", "疑惑")):
            return {"intent_type": "EMOTION", "confidence": 0.94, "goal": text}
        if any(k in t for k in ("心情不太好", "难过", "累", "不开心", "安慰")):
            return {"intent_type": "EMOTION", "confidence": 0.93, "emotion": "comfort"}
        return {"intent_type": "CHAT", "confidence": 0.85, "goal": text}

    def _mock_chat(self, text: str) -> str:
        if any(k in text for k in ("心情不太好", "难过", "不开心", "累")):
            return "抱抱你，工作辛苦了！我陪着你，先深呼吸休息一下，需要我帮你递水杯或整理下桌面吗？"
        return f"我收到了你的消息：“{text}”。你可以让我整理桌面、拿水杯、找笔、跟着你的手移动，或者随时让我停下来。"

    def _mock_plan(self, goal: str, context: dict[str, Any]) -> dict[str, Any]:
        del context
        t = goal.lower()

        # Desk inspection + arm home sequence
        if any(k in t for k in ("整理", "tidy", "巡检", "检查", "演示", "demo")):
            return {
                "goal": goal,
                "steps": [
                    {
                        "step_id": "s1_scan_desk",
                        "title": "全桌面物体检测与语义扫描",
                        "skill_id": "vision.inspect",
                        "params": {},
                        "depends_on": [],
                        "expected_postconditions": ["world.objects_fresh"],
                        "on_failure": "retry_safe_only",
                        "max_retries": 1,
                    },
                    {
                        "step_id": "s2_move_inspect",
                        "title": "移动到桌面观察位",
                        "skill_id": "arm.control",
                        "params": {"action": "look_desk", "speed_scale": 0.5},
                        "depends_on": ["s1_scan_desk"],
                    },
                    {
                        "step_id": "s3_final_home",
                        "title": "巡检完成机械臂复位",
                        "skill_id": "arm.control",
                        "params": {"action": "home", "speed_scale": 0.5},
                        "depends_on": ["s2_move_inspect"],
                        "expected_postconditions": ["arm_homed"],
                    },
                ],
            }

        # Default fallback single scan
        return {
            "goal": goal,
            "steps": [
                {
                    "step_id": "s1_detect",
                    "title": "扫描桌面环境",
                    "skill_id": "vision.inspect",
                    "params": {},
                    "depends_on": [],
                    "expected_postconditions": ["world.objects_fresh"],
                }
            ],
        }

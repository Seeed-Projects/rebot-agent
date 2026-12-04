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
        objects = context.get("objects") or {}
        t = goal.lower()

        # 2A Single-object pick-and-place: "把桌上的积木放到左侧收纳区"
        if "积木" in t or "block" in t:
            target_zone = "left_storage" if ("左" in t or "收纳" in t or "left" in t) else "left_storage"
            return {
                "goal": goal,
                "steps": [
                    {
                        "step_id": "s1_locate_block",
                        "title": "定位蓝色积木",
                        "skill_id": "perception.locate_object",
                        "params": {"target": "block_1", "refresh_vision": True},
                        "depends_on": [],
                        "on_failure": "retry_safe_only",
                        "max_retries": 1,
                    },
                    {
                        "step_id": "s2_pick_block",
                        "title": "夹取蓝色积木",
                        "skill_id": "arm.pick_object",
                        "params": {"object_id": "block_1"},
                        "depends_on": ["s1_locate_block"],
                        "expected_postconditions": ["holding_object"],
                        "on_failure": "reperceive_and_replan",
                        "max_retries": 0,
                    },
                    {
                        "step_id": "s3_place_block",
                        "title": "将积木放入左侧收纳区",
                        "skill_id": "arm.place_object",
                        "params": {"object_id": "block_1", "target_zone": target_zone},
                        "depends_on": ["s2_pick_block"],
                        "expected_postconditions": ["object_in_target_zone", "gripper_empty"],
                        "on_failure": "abort",
                        "max_retries": 0,
                    },
                ],
            }

        # Bring cup: "帮我把水杯拿过来"
        if "水杯" in t or "cup" in t:
            return {
                "goal": goal,
                "requires_user_confirmation": False,
                "steps": [
                    {
                        "step_id": "s1_locate_cup",
                        "title": "定位桌面水杯",
                        "skill_id": "perception.locate_object",
                        "params": {"target": "cup_1", "refresh_vision": True},
                        "depends_on": [],
                    },
                    {
                        "step_id": "s2_pick_cup",
                        "title": "平稳夹取水杯",
                        "skill_id": "arm.pick_object",
                        "params": {"object_id": "cup_1", "speed_scale": 0.45},
                        "depends_on": ["s1_locate_cup"],
                        "expected_postconditions": ["holding_object"],
                        "on_failure": "reperceive_and_replan",
                    },
                    {
                        "step_id": "s3_deliver_cup",
                        "title": "将水杯递送至用户递送区",
                        "skill_id": "arm.place_object",
                        "params": {"object_id": "cup_1", "target_zone": "user_handover", "speed_scale": 0.45},
                        "depends_on": ["s2_pick_cup"],
                        "expected_postconditions": ["object_in_target_zone", "gripper_empty"],
                        "on_failure": "abort",
                    },
                ],
            }

        # Tidy desk: "帮我整理一下桌面"
        if "整理" in t or "tidy" in t:
            steps: list[dict[str, Any]] = [
                {
                    "step_id": "s1_scan_desk",
                    "title": "全桌面物体检测与定位",
                    "skill_id": "perception.detect_objects",
                    "params": {},
                    "depends_on": [],
                    "expected_postconditions": ["world.objects_fresh"],
                    "on_failure": "retry_safe_only",
                    "max_retries": 1,
                }
            ]
            prev = "s1_scan_desk"
            plan_items = [
                ("pen_1", "stationery_zone", "笔", "文具区"),
                ("block_1", "left_storage", "积木", "左侧收纳区"),
                ("cup_1", "drink_zone", "水杯", "右侧杯垫区"),
            ]
            for obj_id, zone_id, label, zone_label in plan_items:
                obj_info = objects.get(obj_id)
                if obj_info and obj_info.get("zone") == zone_id:
                    continue
                if objects and obj_id not in objects:
                    continue
                pick_id = f"pick_{obj_id}"
                place_id = f"place_{obj_id}"
                steps.append(
                    {
                        "step_id": pick_id,
                        "title": f"夹取{label}",
                        "skill_id": "arm.pick_object",
                        "params": {"object_id": obj_id, "speed_scale": 0.55},
                        "depends_on": [prev],
                        "expected_postconditions": ["holding_object"],
                        "on_failure": "reperceive_and_replan",
                    }
                )
                steps.append(
                    {
                        "step_id": place_id,
                        "title": f"将{label}放到{zone_label}",
                        "skill_id": "arm.place_object",
                        "params": {"object_id": obj_id, "target_zone": zone_id, "speed_scale": 0.55},
                        "depends_on": [pick_id],
                        "expected_postconditions": ["object_in_target_zone", "gripper_empty"],
                        "on_failure": "abort",
                    }
                )
                prev = place_id

            steps.append(
                {
                    "step_id": "s_final_home",
                    "title": "整理完成机械臂复位",
                    "skill_id": "arm.home",
                    "params": {},
                    "depends_on": [prev],
                    "expected_postconditions": ["arm_homed"],
                }
            )
            return {"goal": goal, "steps": steps}

        # Default fallback single scan
        return {
            "goal": goal,
            "steps": [
                {
                    "step_id": "s1_detect",
                    "title": "扫描桌面环境",
                    "skill_id": "perception.detect_objects",
                    "params": {},
                    "depends_on": [],
                }
            ],
        }

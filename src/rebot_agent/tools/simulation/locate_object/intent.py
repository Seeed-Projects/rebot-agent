from __future__ import annotations

from typing import Any

from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
)

from rebot_agent.agent.intent_context import (
    IntentContext,
)

canonical_id = "sim.locate_object"
priority = 55


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    _zone_label = ctx.zone_label
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    if tname == "locate_object" and isinstance(data.get("pose"), dict):
        p = data["pose"]
        return ModelResponse(
            parts=[
                TextPart(
                    content=(
                        f"已找到 {data.get('label', data.get('object_id'))}，"
                        f"位于 ({p['x']:.2f}m, {p['y']:.2f}m, {p['z']:.2f}m)，"
                        f"区域：{_zone_label(data.get('zone'))}。"
                    )
                )
            ]
        )

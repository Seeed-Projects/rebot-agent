from __future__ import annotations

from typing import Any

from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ToolCallPart,
)

from rebot_agent.agent.intent_context import (
    IntentContext,
)

canonical_id = "runtime.memory_manage"
priority = 35


def match(ctx: IntentContext) -> ModelResponse | None:
    user_text = ctx.user_text
    low = ctx.low
    available_names = ctx.available_names
    # Persistent memory commands (MEMORY.md) -> memory_manage
    if any(
        k in low
        for k in ("查看记忆", "我的记忆", "你记得", "记住什么", "读记忆", "read memory", "my preferences")
    ):
        if "memory_manage" in available_names:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="memory_manage",
                        args={"action": "read"},
                        tool_call_id="call_mem_read_1",
                    )
                ]
            )

    for prefix in ("请记住", "帮我记住", "记住：", "记住:", "记住", "remember that ", "remember "):
        if low.startswith(prefix) and len(user_text.strip()) > len(prefix):
            fact = user_text.strip()[len(prefix) :].strip(" ：:，,。")
            if fact and "memory_manage" in available_names:
                cat = (
                    "workspace"
                    if any(k in fact.lower() for k in ("桌面", "杯", "笔", "积木", "易碎", "区"))
                    else "preferences"
                )
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="memory_manage",
                            args={"action": "save", "content": fact, "category": cat},
                            tool_call_id="call_mem_save_1",
                        )
                    ]
                )

    for prefix in ("删除记忆", "忘掉", "忘记", "清除记忆", "forget "):
        if low.startswith(prefix) and len(user_text.strip()) > len(prefix):
            target_q = user_text.strip()[len(prefix) :].strip(" ：:，,。")
            if target_q and "memory_manage" in available_names:
                args: dict[str, Any] = {"action": "delete"}
                if target_q.startswith("mem-"):
                    args["memory_id"] = target_q
                else:
                    args["query"] = target_q
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="memory_manage",
                            args=args,
                            tool_call_id="call_mem_del_1",
                        )
                    ]
                )


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    msg_text = str(payload.get("message") or "")
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    if tname == "memory_manage":
        if "entries" in data:
            entries = data.get("entries") or []
            if not entries:
                return ModelResponse(parts=[TextPart(content="当前 MEMORY.md 中还没有保存长期记忆。")])
            lines = [
                f"- [{e.get('memory_id')}] ({e.get('category')}) {e.get('content')}" for e in entries[:10]
            ]
            return ModelResponse(
                parts=[
                    TextPart(
                        content=f"已从 MEMORY.md 读取到 {len(entries)} 条持久化记忆：\n" + "\n".join(lines)
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content=msg_text or "已更新持久化记忆 MEMORY.md。")])

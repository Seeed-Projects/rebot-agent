from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from rebot_agent.agent.intent_context import (
    _TEACH_START_TRIGGERS,
    _UNKNOWN_CUSTOM_TASK_KWS,
    IntentContext,
    _extract_teach_goal_for_sim,
    _extract_tool_return_dict,
    _match_learned_skill_in_catalog,
)
from rebot_agent.context.models import AgentContextBundle
from rebot_agent.robot_runtime.capabilities.discovery import extensions


def _route(ctx: IntentContext, hooks) -> ModelResponse | None:
    matches = []
    for hook in hooks:
        if hasattr(hook, "match") and (response := hook.match(ctx)):
            matches.append((hook.priority, response))
    for tool in ctx.context.tool_definitions:
        name = tool.get("name")
        if name not in ctx.available_names:
            continue
        examples = tool.get("intent_examples") or {}
        keyword = max((k for k in examples if k and k.lower() in ctx.low), key=len, default=None)
        triggers = list(tool.get("trigger_keywords") or [])
        if tool.get("origin") == "skill_plugin":
            triggers.extend([name, tool.get("title"), tool.get("canonical_id"), *(tool.get("tags") or [])])
        if keyword or (not examples and any(k and k.lower() in ctx.low for k in triggers)):
            args = dict(examples.get(keyword, {}))
            if "wait" in (tool.get("input_schema") or {}).get("properties", {}):
                args.setdefault("wait", ctx.wait_for_completion)
            matches.append(
                (
                    50,
                    ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name=name,
                                args=args,
                                tool_call_id="call_plugin_1",
                            )
                        ]
                    ),
                )
            )
    if not matches:
        return None
    priority = min(rank for rank, _ in matches)
    winners = [response for rank, response in matches if rank == priority]
    if len(winners) != 1:
        return ModelResponse(parts=[TextPart(content="指令可能对应多个操作，请明确要执行哪一个。")])
    return winners[0]


def _build_simulation_mcp_model(
    context: AgentContextBundle,
    *,
    wait_for_completion: bool,
) -> FunctionModel:
    """Deterministic Pydantic AI FunctionModel used ONLY when no real LLM provider is configured.

    Runs inside the genuine `pydantic_ai.Agent` loop and issues real MCP tool calls
    (supporting both Direct Tool Calling and DAG Plan-and-Execute `plan_execute`).
    """
    user_text = str(context.user_instruction.get("text") or "").strip()
    ids = {item.get("canonical_id") for item in context.tool_definitions + context.unavailable_tools}
    hooks = sorted((h for h in extensions("intent") if h.canonical_id in ids), key=lambda h: h.priority)

    def _find_tool_return(messages: list[ModelMessage]) -> tuple[str, dict[str, Any], str] | None:
        for msg in reversed(messages):
            if isinstance(msg, ModelRequest):
                for part in reversed(msg.parts):
                    if isinstance(part, ToolReturnPart):
                        return (
                            part.tool_name,
                            _extract_tool_return_dict(part.content),
                            str(getattr(part, "tool_call_id", "") or ""),
                        )
        return None

    def _decide(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        available_names = {td.name for td in info.function_tools}
        low = user_text.lower()
        ctx = IntentContext(context, available_names, wait_for_completion, user_text)
        # 1. If an MCP tool already returned in this Agent loop, continue chain or summarize output!
        returned = _find_tool_return(messages)
        if returned is not None:
            tname, payload, call_id = returned
            status = str(payload.get("status") or "")
            msg_text = str(payload.get("message") or "")

            if status == "awaiting_confirmation":
                prompt = str(payload.get("confirmation_prompt") or msg_text)
                return ModelResponse(parts=[TextPart(content=prompt)])

            if not payload.get("ok", True):
                return ModelResponse(
                    parts=[
                        TextPart(content=f"执行未能完成：{msg_text or payload.get('error_code', 'FAILED')}")
                    ]
                )

            for hook in hooks:
                if hasattr(hook, "respond") and (response := hook.respond(ctx, tname, payload, call_id)):
                    return response

            return ModelResponse(parts=[TextPart(content=msg_text or f"已完成工具调用 {tname}。")])
        # Check system wakeup event (e.g., replan_required)
        sys_evt = context.user_instruction.get("system_event")
        if isinstance(sys_evt, dict) and sys_evt.get("topic") == "task.replan_required":
            return ModelResponse(parts=[TextPart(content=f"已收到重规划事件：{sys_evt.get('reason', '')}。")])

        if response := _route(ctx, hooks):
            return response
        # 2c. Unknown custom domain action without a learned skill -> honestly offer kinesthetic teaching!
        if any(k in low for k in _UNKNOWN_CUSTOM_TASK_KWS):
            return ModelResponse(parts=[TextPart(content="这个动作我不会，你可以尝试教我一次。")])

        # Default conversational response
        return ModelResponse(
            parts=[TextPart(content=f"收到：{user_text}。我已就绪，可以通过工具或任务计划协助您控制机械臂。")]
        )

    async def _stream_decide(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        resp = _decide(messages, info)
        for idx, part in enumerate(resp.parts):
            if isinstance(part, ToolCallPart):
                args_json = (
                    part.args
                    if isinstance(part.args, str)
                    else json.dumps(part.args or {}, ensure_ascii=False)
                )
                yield {
                    idx: DeltaToolCall(
                        name=part.tool_name,
                        json_args=args_json,
                        tool_call_id=part.tool_call_id,
                    )
                }
            elif isinstance(part, TextPart) and part.content:
                yield part.content

    return FunctionModel(_decide, stream_function=_stream_decide, model_name="pydantic-ai-sim-mcp")


def _build_foreground_simulation_model(context: AgentContextBundle) -> FunctionModel:
    """Deterministic zero-API-key Layer-1 Foreground Agent model (read-only + subagent_control)."""
    user_text = str(context.user_instruction.get("text") or "").strip()
    pending = context.user_instruction.get("pending_state") or {}
    subagent_ctx = (context.task_context or {}).get("subagent") or {}
    has_active_subagent = bool(subagent_ctx.get("has_active"))
    active_sub = subagent_ctx.get("active_job") if isinstance(subagent_ctx.get("active_job"), dict) else None

    def _find_tool_return(messages: list[ModelMessage]) -> tuple[str, dict[str, Any]] | None:
        for msg in reversed(messages):
            if isinstance(msg, ModelRequest):
                for part in reversed(msg.parts):
                    if isinstance(part, ToolReturnPart):
                        return part.tool_name, _extract_tool_return_dict(part.content)
        return None

    def _decide(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        available_names = {td.name for td in info.function_tools}
        low = user_text.lower()

        returned = _find_tool_return(messages)
        if returned is not None:
            tname, payload = returned
            data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
            msg_text = str(payload.get("message") or "").strip()

            if tname == "teach_control":
                if payload.get("ok") and payload.get("session_id"):
                    return ModelResponse(parts=[TextPart(content="请开始。")])
                return ModelResponse(parts=[TextPart(content=msg_text or "已更新示教状态。")])

            if tname == "subagent_control":
                if "active_job" in data or "has_active" in data:
                    aj = data.get("active_job") if isinstance(data.get("active_job"), dict) else None
                    if aj:
                        step_n = aj.get("step_count", 0)
                        step_hint = f"，跑到第 {step_n} 步了" if step_n else ""
                        return ModelResponse(
                            parts=[
                                TextPart(
                                    content=f"正在「{aj.get('goal')}」，目前在{aj.get('current_phase')}{step_hint}。"
                                )
                            ]
                        )
                    last_fin = (
                        data.get("last_finished_job")
                        if isinstance(data.get("last_finished_job"), dict)
                        else None
                    )
                    if last_fin:
                        return ModelResponse(
                            parts=[
                                TextPart(
                                    content=f"现在空闲着呢，上一个任务「{last_fin.get('goal')}」已经结束了。"
                                )
                            ]
                        )
                    return ModelResponse(parts=[TextPart(content="机械臂现在空闲待机，有需要随时吩咐。")])
                return ModelResponse(parts=[TextPart(content=msg_text or f"好的，这就去{user_text}。")])

            if tname == "robot_state":
                safety_st = (data.get("safety") or {}).get("state", "UNKNOWN")
                pose = (data.get("arm") or {}).get("ee_pose") or {}
                if pose:
                    return ModelResponse(
                        parts=[
                            TextPart(
                                content=(
                                    f"机械臂当前安全状态为 {safety_st}，"
                                    f"末端位置 ({pose.get('x', 0):.2f}, {pose.get('y', 0):.2f}, {pose.get('z', 0):.2f})m。"
                                )
                            )
                        ]
                    )
                return ModelResponse(parts=[TextPart(content=msg_text or f"当前安全状态为 {safety_st}。")])

            if tname == "memory_manage":
                if "entries" in data:
                    entries = data.get("entries") or []
                    if not entries:
                        return ModelResponse(
                            parts=[TextPart(content="当前 MEMORY.md 中还没有保存长期记忆。")]
                        )
                    lines = [
                        f"- [{e.get('memory_id')}] ({e.get('category')}) {e.get('content')}"
                        for e in entries[:10]
                    ]
                    return ModelResponse(
                        parts=[TextPart(content="已从 MEMORY.md 读取到持久化记忆：\n" + "\n".join(lines))]
                    )
                return ModelResponse(parts=[TextPart(content=msg_text or "已更新持久化记忆 MEMORY.md。")])

            return ModelResponse(parts=[TextPart(content=msg_text or f"已完成 {tname}。")])

        # 0. Kinesthetic teaching start (explicit request or accepting a pending teach_offer)
        is_teach_accept = (
            isinstance(pending, dict)
            and pending.get("missing_slot") == "teach_offer"
            and any(k in low for k in ("示教", "教你", "来教", "好的", "好", "可以", "来吧", "开始"))
        )
        if "teach_control" in available_names and (
            is_teach_accept or any(k in low for k in _TEACH_START_TRIGGERS)
        ):
            t_goal = _extract_teach_goal_for_sim(user_text, pending if isinstance(pending, dict) else None)
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="teach_control",
                        args={"action": "start", "goal": t_goal},
                        tool_call_id="call_fg_teach_start",
                    )
                ]
            )

        # 0.5 Matched an already-learned skill -> dispatch straight to Layer-2 Subagent!
        matched_fg_learned = _match_learned_skill_in_catalog(user_text, context.skill_catalog or [])
        if matched_fg_learned is not None and "subagent_control" in available_names:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="subagent_control",
                        args={"action": "dispatch", "goal": user_text, "replace_active": True},
                        tool_call_id="call_fg_dispatch_learned",
                    )
                ]
            )

        # 0.6 Unknown custom domain task (not yet learned in Skill Catalog) -> honestly offer teaching!
        if any(k in low for k in _UNKNOWN_CUSTOM_TASK_KWS):
            return ModelResponse(parts=[TextPart(content="这个动作我不会，你可以尝试教我一次。")])

        # 1. Active subagent status / steering / soft-cancel inquiries (never disrupt running robot!)
        if has_active_subagent and "subagent_control" in available_names:
            if any(
                k in low
                for k in ("哪一步", "什么阶段", "进度", "做到哪", "执行状态", "在干嘛", "progress", "status")
            ):
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="subagent_control",
                            args={"action": "status"},
                            tool_call_id="call_fg_sub_status",
                        )
                    ]
                )
            if any(
                k in low
                for k in (
                    "往左",
                    "往右",
                    "偏左",
                    "偏右",
                    "再低",
                    "再高",
                    "靠左",
                    "靠右",
                    "纠偏",
                    "提示",
                    "steer",
                )
            ):
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="subagent_control",
                            args={"action": "steer", "hint": user_text},
                            tool_call_id="call_fg_sub_steer",
                        )
                    ]
                )
            if any(k in low for k in ("算了", "不用夹", "不用抓", "别夹", "别抓", "不用做", "先别弄")):
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="subagent_control",
                            args={"action": "cancel", "reason": user_text},
                            tool_call_id="call_fg_sub_cancel",
                        )
                    ]
                )

        # 2. Persistent memory operations (read/save/delete MEMORY.md directly on Layer 1)
        if "memory_manage" in available_names:
            if any(k in low for k in ("记住", "记一下", "别忘了", "remember")):
                content = re.sub(
                    r"^(?:请)?(?:帮我)?(?:记住|记一下|别忘了|remember)\s*[:：,，]?\s*",
                    "",
                    user_text,
                    flags=re.IGNORECASE,
                ).strip()
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="memory_manage",
                            args={
                                "action": "save",
                                "content": content or user_text,
                                "category": "preferences",
                            },
                            tool_call_id="call_fg_mem_save",
                        )
                    ]
                )
            if any(k in low for k in ("查看记忆", "你记得什么", "长期记忆", "memory", "有什么记忆")):
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="memory_manage",
                            args={"action": "read"},
                            tool_call_id="call_fg_mem_read",
                        )
                    ]
                )
            if any(k in low for k in ("忘掉", "忘记", "删除记忆", "清除记忆", "forget")):
                q = re.sub(
                    r"^(?:请)?(?:帮我)?(?:忘掉|忘记|删除记忆|清除记忆|forget)\s*",
                    "",
                    user_text,
                    flags=re.IGNORECASE,
                ).strip()
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="memory_manage",
                            args={"action": "delete", "query": q or user_text},
                            tool_call_id="call_fg_mem_del",
                        )
                    ]
                )

        # 3. Pure read-only robot/safety state queries
        if "robot_state" in available_names and any(
            k in low for k in ("当前状态", "安全状态", "机械臂状态", "状态如何", "硬件状态", "有哪些硬件")
        ):
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="robot_state",
                        args={"scope": "robot"},
                        tool_call_id="call_fg_robot_state",
                    )
                ]
            )

        # 4. Clarification answer -> combine original instruction + clarified slot & dispatch to Subagent!
        if isinstance(pending, dict) and pending.get("missing_slot") == "target_object":
            if "subagent_control" in available_names:
                orig = str(pending.get("original_text") or "").strip()
                combined_goal = f"{orig}（目标：{user_text}）" if orig else user_text
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="subagent_control",
                            args={"action": "dispatch", "goal": combined_goal, "replace_active": True},
                            tool_call_id="call_fg_dispatch_clarify",
                        )
                    ]
                )

        # 5. Pure conversational chat (no physical robot action requested)
        chat_only = (
            bool(re.search(r"你好(?!像)", low))
            or any(
                k in low
                for k in (
                    "在忙吗",
                    "忙吗",
                    "谢谢",
                    "你是谁",
                    "你能干",
                    "你能做",
                    "能做什么",
                )
            )
            or bool(re.search(r"\b(?:hi|hello)\b", low))
        )
        has_action_verb = any(
            k in low
            for k in (
                "整理",
                "拿",
                "递",
                "放",
                "抓",
                "夹",
                "移",
                "找",
                "扫描",
                "桌面",
                "复位",
                "初始",
                "折叠",
                "停靠",
                "点头",
                "点个头",
                "摇头",
                "挥手",
                "打招呼",
                "开心",
                "难过",
                "伤心",
                "心情",
                "好奇",
                "惊讶",
                "吃惊",
                "惊喜",
                "生气",
                "愤怒",
                "害怕",
                "紧张",
                "安慰",
                "安抚",
                "平静",
                "表现",
                "情绪",
                "面向",
                "跟",
                "拍",
                "夹爪",
                "转",
                "抬",
                "看",
                "行礼",
                "检测",
                "识别",
                "追踪",
                "分割",
                "抠图",
                "fastsam",
                "segment",
            )
        )
        if chat_only and not has_action_verb:
            if active_sub:
                return ModelResponse(
                    parts=[
                        TextPart(
                            content=f"在呢，正忙着「{active_sub.get('goal')}」，现在在{active_sub.get('current_phase')}。"
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart(content="在呢！机械臂待机中，有什么需要帮忙的？")])

        # 6. All robot actions, visual tasks, emotions, tracking, and custom skills -> Layer-2 Subagent!
        if "subagent_control" in available_names:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="subagent_control",
                        args={"action": "dispatch", "goal": user_text, "replace_active": True},
                        tool_call_id="call_fg_dispatch",
                    )
                ]
            )

        return ModelResponse(
            parts=[TextPart(content=f"收到：{user_text}。我已就绪，可以通过后台机械臂执行器协助您。")]
        )

    async def _stream_decide(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        resp = _decide(messages, info)
        for idx, part in enumerate(resp.parts):
            if isinstance(part, ToolCallPart):
                args_json = (
                    part.args
                    if isinstance(part.args, str)
                    else json.dumps(part.args or {}, ensure_ascii=False)
                )
                yield {
                    idx: DeltaToolCall(
                        name=part.tool_name,
                        json_args=args_json,
                        tool_call_id=part.tool_call_id,
                    )
                }
            elif isinstance(part, TextPart) and part.content:
                yield part.content

    return FunctionModel(_decide, stream_function=_stream_decide, model_name="pydantic-ai-fg-sim")

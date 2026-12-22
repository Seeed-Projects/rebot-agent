"""Default Pluggable Agent Harness: Pydantic AI + Robot MCP Server.

Features:
- Connects strictly via MCP (`MCPToolset` over Streamable HTTP when standalone MCP HTTP is running,
  or `InProcessMcpToolset` over real MCP JSON-RPC memory streams when running in-process without a port).
- Reuses existing user-configured LLM providers from `ModelRouter` (OpenAI-compatible / DeepSeek /
  Qwen / Gemini / SiliconFlow / Ollama / Anthropic) with encrypted `SecretStore` keys.
- In zero-API-key simulation/test environments where only mock providers are configured, uses a
  deterministic `FunctionModel` INSIDE the real `pydantic_ai.Agent` loop that issues genuine MCP
  `ToolCallPart`s (both Direct Tool Calling and DAG `plan_execute`) against `RobotMcpServer`.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx2
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from pydantic_ai import Agent, CancellationToken, RunContext
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.mcp import MCPToolset, StreamableHttpTransport
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.run import AgentRunResultEvent
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool
from pydantic_ai.usage import UsageLimits
from pydantic_core import SchemaValidator

from rebot_agent.agent.base_adapter import AgentAdapter
from rebot_agent.agent.models import AgentStreamEvent, HarnessHealth
from rebot_agent.context.models import AgentContextBundle
from rebot_agent.core.config import HarnessProfileConfig
from rebot_agent.core.secrets import SecretStore
from rebot_agent.mcp_server.server import RobotMcpServer
from rebot_agent.models.anthropic_provider import AnthropicProvider as RebotAnthropicProvider
from rebot_agent.models.base import (
    BaseModelProvider,
    ChatMessage,
    ModelCapability,
)
from rebot_agent.models.base import (
    ModelRequest as RebotModelRequest,
)
from rebot_agent.models.mock_provider import MockModelProvider
from rebot_agent.models.openai_compat import OpenAICompatibleProvider
from rebot_agent.models.router import ModelRouter
from rebot_agent.robot_runtime.lease import CallerContext, LeaseScope

logger = logging.getLogger("rebot_agent.agent.pydantic_ai")

_PASSTHROUGH_VALIDATOR = SchemaValidator({"type": "any"})


class _InProcessMcpToolset(AbstractToolset[Any]):
    """Pydantic AI Toolset speaking genuine MCP JSON-RPC over in-memory streams (zero ports)."""

    def __init__(self, mcp_server: RobotMcpServer, caller: CallerContext) -> None:
        self._mcp_server = mcp_server
        self._caller = caller

    @property
    def id(self) -> str:
        return "rebot-mcp-in-memory"

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        async with self._mcp_server.open_in_memory_client(caller=self._caller) as session:
            listed = await session.list_tools()
        tools: dict[str, ToolsetTool[Any]] = {}
        for t in listed.tools:
            schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {
                "type": "object",
                "properties": {},
            }
            tool_def = ToolDefinition(
                name=t.name,
                description=t.description or "",
                parameters_json_schema=dict(schema),
            )
            tools[t.name] = ToolsetTool(
                toolset=self,
                tool_def=tool_def,
                max_retries=0,
                args_validator=_PASSTHROUGH_VALIDATOR,
            )
        return tools

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
    ) -> Any:
        async with self._mcp_server.open_in_memory_client(caller=self._caller) as session:
            res = await session.call_tool(name, tool_args or {})
            structured = getattr(res, "structured_content", None)
            if structured is not None:
                return structured
            texts = [getattr(c, "text", "") for c in res.content if getattr(c, "text", "")]
            joined = "\n".join(texts)
            try:
                return json.loads(joined)
            except json.JSONDecodeError:
                return {"ok": not res.is_error, "message": joined}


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


_GRASP_TRIAL = re.compile(r"(?:只)?(?:试运行|仅推理|只推理|不动作|不要动机械臂|dry[ _-]?run)", re.I)


def _single_grasp_args(text: str) -> dict[str, Any] | None:
    """Only direct, single-object requests for the hardware wrist RGB tool."""
    text = text.strip(" 。！!.")
    dry_run = bool(_GRASP_TRIAL.search(text))
    text = _GRASP_TRIAL.sub("", text).strip(" ，,：:")
    text = re.sub(r"^(?:请|帮我|麻烦你|给我|视觉|\s)+", "", text)
    match = re.fullmatch(
        r"(?:(?:抓取|抓起|夹取|夹起|拿起|抓住|夹住|抓(?!拍|紧)|夹(?!爪|紧)|pick up |grasp )(?:一下)?(.*)"
        r"|把(.+?)(?:抓起来|夹起来|拿起来|抓起|夹起|拿起|抓住|夹住))", text, re.I,
    )
    if not match:
        return None
    query = (match[1] or match[2] or "").strip()
    if re.search(r"[，,。；;？?！!：:]|然后|放|递|送|移到|再|并|不要|取消|停止|测试|模拟|吗|能否|如何|怎么|"
                 r"夹爪|画面|照片|视频|拍照|摄像头|镜头|试试|试一下|是否|不动|不执行|先别|不抓|不夹|"
                 r"\b(?:and|place|move|don't|not|test)\b", query, re.I):
        return None
    if query in ("这个", "那个", "物体", "目标", "一下", "工具", "技能") or not query:
        return None
    return {"target_query": query, "dry_run": dry_run, "wait": True}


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
    pending = context.user_instruction.get("pending_state") or {}
    world_objects = context.world_state.get("objects") or {}
    desk_zones = context.world_state.get("desk_zones") or {}
    tool_defs = context.tool_definitions or []
    hw_profile = (context.robot_state or {}).get("hardware_profile") or {}
    installed_caps = set(hw_profile.get("installed_capabilities") or [])
    unavail_caps = hw_profile.get("unavailable_capabilities") or {}

    def _hw_missing_reply(required: list[str], action_label: str) -> str | None:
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

    def _zone_label(zid: str | None) -> str:
        if not zid:
            return "桌面"
        z = desk_zones.get(zid)
        if isinstance(z, dict) and z.get("label"):
            return str(z["label"])
        return zid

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

    def _decide(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        available_names = {td.name for td in info.function_tools}
        low = user_text.lower()
        tracking_snap = context.robot_state.get("tracking") if isinstance(context.robot_state, dict) else None
        tracking_active = isinstance(tracking_snap, dict) and bool(tracking_snap.get("active"))

        # 1. If an MCP tool already returned in this Agent loop, continue chain or summarize output!
        returned = _find_tool_return(messages)
        if returned is not None:
            tname, payload, call_id = returned
            status = str(payload.get("status") or "")
            msg_text = str(payload.get("message") or "")
            data = payload.get("data") if isinstance(payload.get("data"), dict) else {}

            if status == "awaiting_confirmation":
                prompt = str(payload.get("confirmation_prompt") or msg_text)
                return ModelResponse(parts=[TextPart(content=prompt)])

            if not payload.get("ok", True):
                return ModelResponse(
                    parts=[TextPart(content=f"执行未能完成：{msg_text or payload.get('error_code', 'FAILED')}")]
                )

            if call_id == "call_visual_grasp" and status == "success":
                if data.get("termination_reason") == "dry_run_completed":
                    return ModelResponse(parts=[TextPart(content="视觉抓取试运行完成，仅跟踪和推理，未执行夹取。")])
                if payload.get("verification_outcome") == "verified" and data.get("reported_held"):
                    return ModelResponse(parts=[TextPart(content="已抓起目标，抬升后传感器核验通过。")])

            # Multi-step visual tracking pipeline:
            # Step 1 (turn_to_speaker / look_forward) -> Step 2 (vision_detect) -> Step 3 (track_visual_target)
            if call_id.startswith("call_track_orient_") and "vision_detect" in available_names:
                _, q_str = _extract_track_target_query(user_text)
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="vision_detect",
                            args={"query": q_str or "face", "detector": "auto"},
                            tool_call_id="call_track_detect_2",
                        )
                    ]
                )

            if call_id == "call_track_detect_2" and tname == "vision_detect":
                best = data.get("best_match") if isinstance(data.get("best_match"), dict) else None
                bbox = best.get("bbox_norm") if isinstance(best, dict) else None
                if isinstance(bbox, list) and len(bbox) == 4 and "track_visual_target" in available_names:
                    _, q_str = _extract_track_target_query(user_text)
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="track_visual_target",
                                args={
                                    "bbox": bbox,
                                    "target_query": q_str or str(best.get("label") or "target"),
                                    "keep_scale": True,
                                    "speed_scale": 0.30,
                                    "duration_sec": 120.0,
                                },
                                tool_call_id="call_track_start_3",
                            )
                        ]
                    )
                return ModelResponse(
                    parts=[
                        TextPart(
                            content=msg_text or "已转向目标方向，但当前画面未检测到目标，请将目标置于镜头前再试。"
                        )
                    ]
                )

            if tname == "vision_detect":
                best = data.get("best_match") if isinstance(data.get("best_match"), dict) else None
                if best is not None:
                    return ModelResponse(
                        parts=[
                            TextPart(
                                content=msg_text
                                or f"检测到 {best.get('label_zh') or best.get('label')}（置信度 {best.get('confidence', 0):.2f}）。"
                            )
                        ]
                    )
                return ModelResponse(parts=[TextPart(content=msg_text or "当前画面未检测到目标。")])

            if tname == "vision_segment":
                count = int(data.get("count") or len(data.get("segments") or []))
                saved = data.get("saved_path")
                if msg_text:
                    suffix = f"（标注图已保存至 {saved}）" if saved else ""
                    return ModelResponse(parts=[TextPart(content=f"{msg_text}{suffix}")])
                return ModelResponse(
                    parts=[TextPart(content=f"FastSAM 分割完成，共提取 {count} 个目标掩码。")]
                )

            if tname == "tracking_control":
                return ModelResponse(parts=[TextPart(content=msg_text or "已更新视觉跟拍设置。")])

            if tname == "camera_capture":
                w = data.get("width")
                h = data.get("height")
                dev = data.get("device")
                dev_label = f"/dev/video{dev}" if isinstance(dev, int) else str(data.get("source") or "camera")
                saved = data.get("saved_path")
                if saved:
                    return ModelResponse(
                        parts=[
                            TextPart(
                                content=f"已获取摄像头画面（{w}×{h}，{dev_label}），快照已保存至 {saved}。"
                            )
                        ]
                    )
                return ModelResponse(
                    parts=[TextPart(content=msg_text or f"已获取摄像头实时画面（{w}×{h}，{dev_label}）。")]
                )

            if tname == "vision_inspect":
                if status == "accepted":
                    return ModelResponse(parts=[TextPart(content="好的，正在扫描桌面物体，请稍候。")])
                vlm_desc = str(data.get("vlm_description") or "").strip()
                if vlm_desc:
                    return ModelResponse(parts=[TextPart(content=vlm_desc)])
                objs = data.get("objects") or []
                if not objs:
                    return ModelResponse(parts=[TextPart(content="扫描完成，当前桌面上没有检测到明显物体。")])
                labels = [
                    f"{o.get('label', o.get('object_id'))}（{_zone_label(o.get('zone'))}）"
                    if len(objs) <= 3 and o.get("zone")
                    else str(o.get("label") or o.get("object_id"))
                    for o in objs
                    if isinstance(o, dict)
                ]
                return ModelResponse(
                    parts=[TextPart(content=f"扫描完成，当前桌面上共有 {len(labels)} 件物品：{'、'.join(labels)}。")]
                )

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

            if tname in ("arm_control", "gripper_control", "play_emotion", "interaction_control"):
                return ModelResponse(parts=[TextPart(content=msg_text or f"动作 {tname} 已完成。")])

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
                        return ModelResponse(parts=[TextPart(content="当前 MEMORY.md 中还没有保存长期记忆。")])
                    lines = [f"- [{e.get('memory_id')}] ({e.get('category')}) {e.get('content')}" for e in entries[:10]]
                    return ModelResponse(
                        parts=[
                            TextPart(
                                content=f"已从 MEMORY.md 读取到 {len(entries)} 条持久化记忆：\n" + "\n".join(lines)
                            )
                        ]
                    )
                return ModelResponse(parts=[TextPart(content=msg_text or "已更新持久化记忆 MEMORY.md。")])

            if tname == "teach_skill":
                if payload.get("ok") and "session_id" in data:
                    return ModelResponse(parts=[TextPart(content="请开始。")])
                return ModelResponse(parts=[TextPart(content=msg_text or "示教状态已更新。")])

            if tname == "replay_learned_skill":
                return ModelResponse(parts=[TextPart(content=msg_text or f"已完成已学习的动作「{user_text}」。")])

            if tname in ("plan_execute", "skill_manage"):
                task_id = payload.get("task_id", "")
                if status == "accepted":
                    return ModelResponse(parts=[TextPart(content=f"已规划并启动任务（{task_id}）：{user_text}。")])
                if task_id:
                    return ModelResponse(
                        parts=[TextPart(content=msg_text or f"任务“{user_text}”已执行完成并通过传感后置核验。")]
                    )
                return ModelResponse(parts=[TextPart(content=msg_text or f"已完成 {tname}。")])

            if tname == "track_visual_target":
                return ModelResponse(
                    parts=[TextPart(content="好的，已开始视觉跟拍目标，随时说“停止”可中止。")]
                )

            return ModelResponse(parts=[TextPart(content=msg_text or f"已完成工具调用 {tname}。")])

        # 2. First model step: analyze user instruction and pick Direct Tool Call vs Plan-and-Execute DAG

        # 2a. Explicit teaching start in single-loop / subagent mode
        if "teach_skill" in available_names and any(k in low for k in _TEACH_START_TRIGGERS):
            t_goal = _extract_teach_goal_for_sim(user_text, pending if isinstance(pending, dict) else None)
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="teach_skill",
                        args={"action": "start", "goal": t_goal},
                        tool_call_id="call_teach_start_1",
                    )
                ]
            )

        # 2b. Match any locally learned skill FIRST (so newly taught skills execute immediately!)
        matched_learned = _match_learned_skill_in_catalog(user_text, context.skill_catalog or [])
        if matched_learned is not None:
            sname = str(matched_learned["name"])
            r_params = _extract_replay_params_for_sim(user_text)
            if "skill_manage" in available_names:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="skill_manage",
                            args={
                                "action": "run_workflow",
                                "skill_name": sname,
                                "params": r_params,
                                "wait": wait_for_completion,
                            },
                            tool_call_id="call_learned_workflow_1",
                        )
                    ]
                )
            if "replay_learned_skill" in available_names:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="replay_learned_skill",
                            args={"skill_name": sname, **r_params, "wait": wait_for_completion},
                            tool_call_id="call_learned_replay_1",
                        )
                    ]
                )

        # 2c. Unknown custom domain action without a learned skill -> honestly offer kinesthetic teaching!
        if any(k in low for k in _UNKNOWN_CUSTOM_TASK_KWS):
            return ModelResponse(
                parts=[TextPart(content="这个动作我不会，你可以尝试教我一次。")]
            )

        # Live tracking voice adjustments when a tracking session is actively running
        if tracking_active and "tracking_control" in available_names:
            if any(k in low for k in ("别跟了", "不用拍了", "结束跟拍", "停止跟拍", "stop tracking")):
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="tracking_control",
                            args={"action": "stop", "reason": user_text},
                            tool_call_id="call_track_stop_1",
                        )
                    ]
                )
            if any(k in low for k in ("暂停跟拍", "暂停追踪", "pause tracking")):
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="tracking_control",
                            args={"action": "pause"},
                            tool_call_id="call_track_pause_1",
                        )
                    ]
                )
            if any(k in low for k in ("继续跟拍", "继续追踪", "继续跟着", "恢复跟拍", "resume tracking")):
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="tracking_control",
                            args={"action": "resume"},
                            tool_call_id="call_track_resume_1",
                        )
                    ]
                )
            if any(k in low for k in ("改追", "换追", "换个目标", "切换追踪", "retarget")):
                _, new_q = _extract_track_target_query(user_text)
                if new_q:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="tracking_control",
                                args={"action": "retarget", "target_query": new_q},
                                tool_call_id="call_track_retarget_1",
                            )
                        ]
                    )

            adj_args: dict[str, Any] = {"action": "adjust"}
            m_cm = re.search(r"(\d+(?:\.\d+)?)\s*(?:厘米|公分|cm)", low)
            step_m = min(0.20, max(0.01, float(m_cm.group(1)) / 100.0)) if m_cm else 0.05
            if any(k in low for k in ("太远", "过来一些", "过来一点", "靠近", "前进", "往前", "向前", "move closer", "closer")):
                adj_args["forward_m"] = round(step_m, 4)
            elif any(k in low for k in ("太近", "退后", "后退", "离远", "往后", "向后", "move back", "farther")):
                adj_args["forward_m"] = round(-step_m, 4)
            if any(k in low for k in ("居中", "回到中间", "放中间", "正中间", "center")):
                adj_args["reset_framing"] = True
            else:
                if any(k in low for k in ("左边", "往左", "向左", "左一点", "left")):
                    adj_args["delta_u"] = -0.10
                elif any(k in low for k in ("右边", "往右", "向右", "右一点", "right")):
                    adj_args["delta_u"] = 0.10
                if any(k in low for k in ("上面", "上方", "往上", "向上", "高一点", "up")):
                    adj_args["delta_v"] = -0.10
                elif any(k in low for k in ("下面", "下方", "往下", "向下", "低一点", "down")):
                    adj_args["delta_v"] = 0.10
            if any(k in low for k in ("放大", "拍大一点", "大一点", "zoom in")):
                adj_args["scale_factor"] = 1.20
            elif any(k in low for k in ("缩小", "拍小一点", "小一点", "zoom out")):
                adj_args["scale_factor"] = 0.80
            if any(k in low for k in ("不要前后动", "别前后动", "只转动", "关闭跟距")):
                adj_args["distance_keeping"] = False
            elif any(k in low for k in ("开启跟距", "保持距离")):
                adj_args["distance_keeping"] = True
            if len(adj_args) > 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="tracking_control",
                            args=adj_args,
                            tool_call_id="call_track_adjust_1",
                        )
                    ]
                )

        # Check system wakeup event (e.g., replan_required)
        sys_evt = context.user_instruction.get("system_event")
        if isinstance(sys_evt, dict) and sys_evt.get("topic") == "task.replan_required":
            return ModelResponse(
                parts=[TextPart(content=f"已收到重规划事件：{sys_evt.get('reason', '')}。")]
            )

        # Match dynamically installed custom skill plugin tools by trigger_keywords/title/name
        for td in tool_defs:
            if td.get("origin") == "skill_plugin":
                tname = str(td.get("name", ""))
                if tname not in available_names:
                    continue
                title_l = str(td.get("title", "")).lower()
                canon_l = str(td.get("canonical_id", "")).lower()
                tags = [str(x).lower() for x in (td.get("tags") or [])]
                kws = [str(x).lower() for x in (td.get("trigger_keywords") or [])]
                if (
                    any(kw and kw in low for kw in kws)
                    or (title_l and title_l in low)
                    or (canon_l and canon_l in low)
                    or (tname.lower() in low)
                    or any(tag and tag in low for tag in tags)
                ):
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name=tname,
                                args={"wait": wait_for_completion},
                                tool_call_id="call_plugin_1",
                            )
                        ]
                    )

        # Persistent memory commands (MEMORY.md) -> memory_manage
        if any(k in low for k in ("查看记忆", "我的记忆", "你记得", "记住什么", "读记忆", "read memory", "my preferences")):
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
                    cat = "workspace" if any(k in fact.lower() for k in ("桌面", "杯", "笔", "积木", "易碎", "区")) else "preferences"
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

        # A hardware pick can stand alone. Never send its arguments to sim.pick_object.
        if "pick_object" in available_names and any(
            t.get("canonical_id") == "manipulation.pick_object" for t in tool_defs
        ):
            grasp_args = _single_grasp_args(user_text)
            if grasp_args is not None:
                miss_msg = _hw_missing_reply(["camera", "gripper", "arm"], "视觉抓取")
                if miss_msg:
                    return ModelResponse(parts=[TextPart(content=miss_msg)])
                return ModelResponse(parts=[ToolCallPart(
                    tool_name="pick_object", args=grasp_args, tool_call_id="call_visual_grasp",
                )])

        # Direct camera frame capture -> camera_capture
        if any(
            k in low
            for k in (
                "获取摄像头画面",
                "摄像头画面",
                "拍张照",
                "拍一张照",
                "拍照",
                "抓拍",
                "截取画面",
                "capture camera",
                "camera frame",
                "take a photo",
            )
        ):
            if "camera_capture" in available_names:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="camera_capture",
                            args={"view": "primary"},
                            tool_call_id="call_cam_cap_1",
                        )
                    ]
                )
            miss_msg = _hw_missing_reply(["camera"], "获取摄像头画面")
            if miss_msg:
                return ModelResponse(parts=[TextPart(content=miss_msg)])

        # Robot status query -> robot_state
        if any(k in low for k in ("机械臂状态", "当前状态", "设备状态", "安全状态", "robot state")):
            if "robot_state" in available_names:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="robot_state",
                            args={"scope": "robot"},
                            tool_call_id="call_state_1",
                        )
                    ]
                )

        # Park / fold arm safely -> arm_control(action='park')
        if any(k in low for k in ("收起来", "收臂", "休息吧", "停靠", "准备关机", "park arm", "fold arm")):
            if "arm_control" in available_names:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="arm_control",
                            args={"action": "park", "speed_scale": 0.5, "wait": wait_for_completion},
                            tool_call_id="call_park_1",
                        )
                    ]
                )

        # Look down at desk (gripper facing straight down) -> arm_control(action='look_desk')
        if any(
            k in low
            for k in (
                "起来看桌面",
                "起身看桌面",
                "抬起来看桌面",
                "俯视桌面",
                "低头看桌面",
                "夹爪朝下",
                "朝下看桌面",
                "看桌面姿态",
                "看桌面位置",
                "look_desk",
                "look down at desk",
                "look at desk",
            )
        ):
            if "arm_control" in available_names:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="arm_control",
                            args={"action": "look_desk", "speed_scale": 0.5, "wait": wait_for_completion},
                            tool_call_id="call_look_desk_1",
                        )
                    ]
                )

        # Look forward horizontally (elevated level posture) -> arm_control(action='look_forward')
        if any(
            k in low
            for k in (
                "起来看水平",
                "看水平方向",
                "起来平视",
                "平视前方",
                "平视水平",
                "水平看前面",
                "水平看前方",
                "抬头平视",
                "平视姿态",
                "看水平姿态",
                "look_forward",
                "look forward",
                "look horizontally",
            )
        ):
            if "arm_control" in available_names:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="arm_control",
                            args={"action": "look_forward", "speed_scale": 0.5, "wait": wait_for_completion},
                            tool_call_id="call_look_forward_1",
                        )
                    ]
                )

        # Standalone Gripper Open / Close / Half -> gripper_control
        if any(k in low for k in ("夹爪", "爪子", "gripper")):
            if "gripper_control" in available_names:
                if any(k in low for k in ("半开", "一半", "half")):
                    g_act = "half"
                elif any(k in low for k in ("闭", "合", "夹紧", "关", "close")):
                    g_act = "close"
                else:
                    g_act = "open"
                g_args: dict[str, Any] = {"action": g_act, "wait": wait_for_completion}
                if g_act == "close":
                    if any(k in low for k in ("轻柔", "轻一点", "轻轻", "纸杯", "易碎", "soft", "gentle")):
                        g_args["grip_force"] = "soft"
                    elif any(k in low for k in ("用力", "大力", "牢固", "重物", "抓紧点", "夹紧点", "firm", "strong")):
                        g_args["grip_force"] = "firm"
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="gripper_control",
                            args=g_args,
                            tool_call_id="call_grip_1",
                        )
                    ]
                )
            miss_msg = _hw_missing_reply(["gripper", "arm"], "夹爪控制")
            if miss_msg:
                return ModelResponse(parts=[TextPart(content=miss_msg)])

        # Turn toward speaker using ReSpeaker DoA -> interaction_control(action='turn_to_speaker')
        if any(k in low for k in ("面向我", "看我这边", "转向我", "朝向我", "看着我", "turn to me", "face me")):
            if "interaction_control" in available_names:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="interaction_control",
                            args={"action": "turn_to_speaker", "speed_scale": 0.5, "wait": wait_for_completion},
                            tool_call_id="call_doa_turn_1",
                        )
                    ]
                )
            miss_msg = _hw_missing_reply(["mic_array_doa", "arm"], "声源转向")
            if miss_msg:
                return ModelResponse(parts=[TextPart(content=miss_msg)])

        # Incremental Cartesian relative jog -> arm_control(action='move_relative')
        if "arm_control" in available_names and any(
            k in low
            for k in (
                "往前", "向前", "往后", "向后", "往左", "向左", "往右", "向右",
                "抬高", "往上", "向上", "降低", "往下", "向下",
                "move forward", "move back", "move left", "move right", "move up", "move down",
            )
        ) and not any(k in low for k in ("底座", "关节", "转")):
            m_cm = re.search(r"(\d+(?:\.\d+)?)\s*(?:厘米|公分|cm)", low)
            m_mm = re.search(r"(\d+(?:\.\d+)?)\s*(?:毫米|mm)", low)
            step_m = 0.05
            if m_cm:
                step_m = min(0.20, max(0.01, float(m_cm.group(1)) / 100.0))
            elif m_mm:
                step_m = min(0.20, max(0.005, float(m_mm.group(1)) / 1000.0))
            dx, dy, dz = 0.0, 0.0, 0.0
            if any(k in low for k in ("往前", "向前", "forward")):
                dx += step_m
            if any(k in low for k in ("往后", "向后", "back")):
                dx -= step_m
            if any(k in low for k in ("往左", "向左", "left")):
                dy += step_m
            if any(k in low for k in ("往右", "向右", "right")):
                dy -= step_m
            if any(k in low for k in ("抬高", "往上", "向上", "up")):
                dz += step_m
            if any(k in low for k in ("降低", "往下", "向下", "down")):
                dz -= step_m
            if dx != 0.0 or dy != 0.0 or dz != 0.0:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="arm_control",
                            args={
                                "action": "move_relative",
                                "dx_m": round(dx, 4),
                                "dy_m": round(dy, 4),
                                "dz_m": round(dz, 4),
                                "speed_scale": 0.5,
                                "wait": wait_for_completion,
                            },
                            tool_call_id="call_rel_1",
                        )
                    ]
                )

        # Single-joint voice turn ("底座向左转20度") -> arm_control(action='move_joints')
        if "arm_control" in available_names and any(k in low for k in ("底座", "一号关节", "j1", "关节")):
            m_deg = re.search(r"(\d+(?:\.\d+)?)\s*(?:度|deg|°)", low)
            deg = min(45.0, max(5.0, float(m_deg.group(1)))) if m_deg else 20.0
            sign = -1.0 if any(k in low for k in ("右", "顺时针", "right")) else 1.0
            j_idx = 1
            m_j = re.search(r"(?:第|j)\s*([1-6])", low)
            if m_j:
                j_idx = int(m_j.group(1))
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="arm_control",
                        args={
                            "action": "move_joints",
                            "joint_index": j_idx,
                            "delta_deg": round(sign * deg, 1),
                            "speed_scale": 0.5,
                            "wait": wait_for_completion,
                        },
                        tool_call_id="call_joint_1",
                    )
                ]
            )

        # Home arm -> arm_control(action='home')
        if any(k in low for k in ("复位", "回零", "归位", "回到初始", "待机位", "home")):
            if "arm_control" in available_names:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="arm_control",
                            args={"action": "home", "wait": wait_for_completion},
                            tool_call_id="call_home_1",
                        )
                    ]
                )

        # Standalone FastSAM instance segmentation -> vision_segment
        if any(
            k in low
            for k in (
                "fastsam",
                "fast sam",
                "实例分割",
                "语义分割",
                "图像分割",
                "画面分割",
                "分割一下",
                "分割画面",
                "分割桌面",
                "分割物体",
                "分割目标",
                "抠图",
                "vision_segment",
                "segment image",
                "segment object",
            )
        ):
            if "vision_segment" in available_names:
                _, seg_q = _extract_track_target_query(user_text)
                seg_args: dict[str, Any] = {"mode": "text" if seg_q else "everything"}
                if seg_q:
                    seg_args["query"] = seg_q
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="vision_segment",
                            args=seg_args,
                            tool_call_id="call_vsegment_1",
                        )
                    ]
                )
            miss_msg = _hw_missing_reply(["camera"], "FastSAM 图像分割")
            if miss_msg:
                return ModelResponse(parts=[TextPart(content=miss_msg)])

        # Standalone visual detection -> vision_detect
        if any(k in low for k in ("检测人脸", "识别人脸", "检测目标", "检测物体", "yolo检测", "detect face", "detect object")):
            if "vision_detect" in available_names:
                _, det_q = _extract_track_target_query(user_text)
                if not det_q and any(k in low for k in ("脸", "face")):
                    det_q = "face"
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="vision_detect",
                            args={"query": det_q, "detector": "auto"},
                            tool_call_id="call_vdetect_1",
                        )
                    ]
                )
            miss_msg = _hw_missing_reply(["camera"], "视觉目标检测")
            if miss_msg:
                return ModelResponse(parts=[TextPart(content=miss_msg)])

        # Multi-step Face / Any-Object Visual Tracking (DoA -> Vision Detect -> NanoTrack IBVS)
        is_follow_req = any(
            k in low
            for k in (
                "对着我拍",
                "跟随我的脸",
                "跟拍我的脸",
                "追踪人脸",
                "跟踪人脸",
                "实时跟随",
                "跟着我的手",
                "跟着手",
                "跟拍",
                "追踪",
                "跟踪",
                "track_visual_target",
                "track face",
                "track hand",
                "follow my face",
            )
        )
        if is_follow_req:
            if "track_visual_target" in available_names:
                if any(k in low for k in ("已居中", "已放在画面中央", "跟拍中央", "跟拍画面中央", "跟着我的手", "跟着手", "track hand")):
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="track_visual_target",
                                args={"duration_sec": 5.0, "wait": wait_for_completion},
                                tool_call_id="call_visual_follow",
                            )
                        ]
                    )
                needs_doa, q_str = _extract_track_target_query(user_text)
                if q_str and "vision_detect" in available_names:
                    latest_doa = context.world_state.get("latest_doa") if isinstance(context.world_state, dict) else None
                    if needs_doa and latest_doa and "interaction_control" in available_names:
                        return ModelResponse(
                            parts=[
                                ToolCallPart(
                                    tool_name="interaction_control",
                                    args={
                                        "action": "turn_to_speaker",
                                        "posture": "look_forward",
                                        "speed_scale": 0.5,
                                        "wait": True,
                                    },
                                    tool_call_id="call_track_orient_1",
                                )
                            ]
                        )
                    if "arm_control" in available_names and needs_doa:
                        return ModelResponse(
                            parts=[
                                ToolCallPart(
                                    tool_name="arm_control",
                                    args={"action": "look_forward", "speed_scale": 0.5, "wait": True},
                                    tool_call_id="call_track_orient_1",
                                )
                            ]
                        )
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="vision_detect",
                                args={"query": q_str, "detector": "auto"},
                                tool_call_id="call_track_detect_2",
                            )
                        ]
                    )
                return ModelResponse(parts=[TextPart(content="请把目标放在画面中央，准备好后说「跟拍中央目标」，或告诉我需要追踪的物体名称（如人脸、水杯）。")])
            miss_msg = _hw_missing_reply(["camera", "arm"], "视觉跟拍")
            if miss_msg:
                return ModelResponse(parts=[TextPart(content=miss_msg)])

        # B601 Baked Emotions -> play_emotion(emotion=...)
        for kws, emo in (
            (("心情不太好", "不开心", "有点累", "安慰", "安抚", "平静", "冷静", "放松", "calm", "comfort"), "calm"),
            (("难过", "伤心", "委屈", "沮丧", "sad"), "sad"),
            (("害怕", "紧张", "退缩", "胆小", "吓坏", "afraid", "scared", "fear"), "afraid"),
            (("生气", "愤怒", "不满", "气愤", "摇个头", "摇头", "angry", "shake"), "angry"),
            (("惊讶", "吃惊", "吓一跳", "惊喜", "surprised", "surprise"), "surprised"),
            (("好奇", "张望", "curious"), "curious"),
            (
                ("开心", "高兴", "快乐", "愉悦", "挥挥手", "挥手", "打招呼", "打个招呼", "点个头", "点头", "happy", "wave", "nod", "say hello"),
                "happy",
            ),
            (("中性情绪", "中性姿态", "情绪待机", "neutral"), "neutral"),
        ):
            if any(k in low for k in kws) and "play_emotion" in available_names:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="play_emotion",
                            args={"emotion": emo, "wait": wait_for_completion},
                            tool_call_id="call_emo_1",
                        )
                    ]
                )

        # Perception: locate specific object (sim) OR inspect desk via camera/VLM -> vision_inspect
        if any(
            k in low
            for k in (
                "找到", "找一下", "在哪", "扫描桌面", "看看桌上", "看一下桌面",
                "看下桌面", "看看桌面", "查看桌面", "桌面上有什么", "桌面有什么", "桌上有什么",
            )
        ):
            target = _detect_alias(user_text, _OBJECT_ALIASES)
            if target and "locate_object" in available_names:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="locate_object",
                            args={"target": target, "refresh_vision": True},
                            tool_call_id="call_loc_1",
                        )
                    ]
                )
            if "vision_inspect" in available_names:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="vision_inspect",
                            args={"analyze_with_vlm": True, "query": user_text, "wait": wait_for_completion},
                            tool_call_id="call_det_1",
                        )
                    ]
                )
            miss_msg = _hw_missing_reply(["camera"], "桌面视觉扫描/定位")
            if miss_msg:
                return ModelResponse(parts=[TextPart(content=miss_msg)])

        # Multi-step tidy desk -> Plan-and-Execute DAG via plan_execute (requires sim pick/place tools)
        if any(k in low for k in ("整理", "收拾", "tidy")) and "plan_execute" in available_names:
            miss_msg = _hw_missing_reply(["camera", "gripper", "arm"], "整理桌面")
            if miss_msg:
                return ModelResponse(parts=[TextPart(content=miss_msg)])
            if "pick_object" in available_names and "place_object" not in available_names:
                return ModelResponse(parts=[TextPart(content="当前没有放置工具，无法自动整理桌面。")])
            if "pick_object" not in available_names or "place_object" not in available_names:
                return ModelResponse(
                    parts=[
                        TextPart(content="当前实机模式尚未启用 3D 自动抓取与整理技能（待阶段 3 接入真机视觉定位）。")
                    ]
                )
            steps: list[dict[str, Any]] = [
                {
                    "step_id": "s1_scan",
                    "title": "扫描桌面物体",
                    "skill_id": "vision.inspect",
                    "params": {},
                    "depends_on": [],
                    "expected_postconditions": ["world.objects_fresh"],
                }
            ]
            prev = "s1_scan"
            for oid, zid, label in (
                ("pen_1", "stationery_zone", "笔"),
                ("block_1", "left_storage", "积木"),
                ("cup_1", "drink_zone", "水杯"),
            ):
                existing = world_objects.get(oid)
                if isinstance(existing, dict) and existing.get("zone") == zid:
                    continue
                if world_objects and oid not in world_objects:
                    continue
                pid, plid = f"pick_{oid}", f"place_{oid}"
                steps.append(
                    {
                        "step_id": pid,
                        "title": f"夹取{label}",
                        "skill_id": "sim.pick_object",
                        "params": {"object_id": oid, "speed_scale": 0.55},
                        "depends_on": [prev],
                        "expected_postconditions": ["holding_object"],
                    }
                )
                steps.append(
                    {
                        "step_id": plid,
                        "title": f"放置{label}",
                        "skill_id": "sim.place_object",
                        "params": {"object_id": oid, "target_zone": zid, "speed_scale": 0.55},
                        "depends_on": [pid],
                        "expected_postconditions": ["object_in_target_zone", "gripper_empty"],
                    }
                )
                prev = plid
            steps.append(
                {
                    "step_id": "s_home",
                    "title": "机械臂复位",
                    "skill_id": "arm.control",
                    "params": {"action": "home"},
                    "depends_on": [prev],
                    "expected_postconditions": ["arm_homed"],
                }
            )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="plan_execute",
                        args={"action": "submit", "goal": user_text, "steps": steps, "wait": wait_for_completion},
                        tool_call_id="call_plan_tidy",
                    )
                ]
            )

        # Pick-and-place (simulation 3D DAG) -> plan_execute
        target_obj = _detect_alias(user_text, _OBJECT_ALIASES)
        target_zone = _detect_alias(user_text, _ZONE_ALIASES)
        if not target_zone and isinstance(pending, dict) and pending.get("missing_slot") == "target_object":
            partial = pending.get("partial_intent") or {}
            target_zone = partial.get("target_zone")

        is_manip = any(k in low for k in ("拿", "递", "放", "抓", "夹", "移", "pick", "place", "bring"))
        is_clarification_answer = (
            isinstance(pending, dict)
            and pending.get("missing_slot") == "target_object"
            and target_obj is not None
        )
        if is_manip or is_clarification_answer:
            miss_msg = _hw_missing_reply(["camera", "gripper", "arm"], "视觉抓取/搬运")
            if miss_msg:
                return ModelResponse(parts=[TextPart(content=miss_msg)])
            if "pick_object" in available_names and "place_object" not in available_names:
                return ModelResponse(parts=[TextPart(
                    content="当前支持单独抓起并保持夹持，未启用自动放置。请明确单个目标，例如“试运行抓取白色水杯”。"
                )])
            if "pick_object" not in available_names or "place_object" not in available_names:
                return ModelResponse(
                    parts=[
                        TextPart(content="当前实机模式暂未启用 3D 自动抓取搬运技能；您可以先让我前后上下移动或开合夹爪。")
                    ]
                )
            if target_obj is None:
                known = (
                    "、".join(
                        str(o.get("label") or oid)
                        for oid, o in world_objects.items()
                        if isinstance(o, dict)
                    )
                    or "蓝色积木、黑色签字笔、陶瓷水杯、笔记本"
                )
                return ModelResponse(
                    parts=[
                        TextPart(content=f"请问您具体想让我操作哪件物品？当前桌面可见：{known}。")
                    ]
                )

            if target_obj == "cup_1":
                zid = target_zone or "user_handover"
                speed = 0.45
                steps = [
                    {
                        "step_id": "s1_locate_cup",
                        "title": "定位水杯",
                        "skill_id": "sim.locate_object",
                        "params": {"target": "cup_1", "refresh_vision": True},
                        "depends_on": [],
                    },
                    {
                        "step_id": "s2_pick_cup",
                        "title": "平稳夹取水杯",
                        "skill_id": "sim.pick_object",
                        "params": {"object_id": "cup_1", "speed_scale": speed},
                        "depends_on": ["s1_locate_cup"],
                        "expected_postconditions": ["holding_object"],
                    },
                    {
                        "step_id": "s3_place_cup",
                        "title": "递送水杯",
                        "skill_id": "sim.place_object",
                        "params": {"object_id": "cup_1", "target_zone": zid, "speed_scale": speed},
                        "depends_on": ["s2_pick_cup"],
                        "expected_postconditions": ["object_in_target_zone", "gripper_empty"],
                    },
                ]
            else:
                zid = target_zone or "left_storage"
                steps = [
                    {
                        "step_id": "s1_locate_block",
                        "title": f"定位 {target_obj}",
                        "skill_id": "sim.locate_object",
                        "params": {"target": target_obj, "refresh_vision": True},
                        "depends_on": [],
                    },
                    {
                        "step_id": "s2_pick_block",
                        "title": f"夹取 {target_obj}",
                        "skill_id": "sim.pick_object",
                        "params": {"object_id": target_obj},
                        "depends_on": ["s1_locate_block"],
                        "expected_postconditions": ["holding_object"],
                        "on_failure": "reperceive_and_replan",
                    },
                    {
                        "step_id": "s3_place_block",
                        "title": f"放到 {_zone_label(zid)}",
                        "skill_id": "sim.place_object",
                        "params": {"object_id": target_obj, "target_zone": zid},
                        "depends_on": ["s2_pick_block"],
                        "expected_postconditions": ["object_in_target_zone", "gripper_empty"],
                        "on_failure": "abort",
                    },
                ]
            if "plan_execute" in available_names:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="plan_execute",
                            args={"action": "submit", "goal": user_text, "steps": steps, "wait": wait_for_completion},
                            tool_call_id="call_plan_pnp",
                        )
                    ]
                )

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
                    part.args if isinstance(part.args, str) else json.dumps(part.args or {}, ensure_ascii=False)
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


def _build_custom_provider_streaming_model(
    provider: BaseModelProvider,
    context: AgentContextBundle,
) -> FunctionModel:
    """Wrap a custom Python BaseModelProvider subclass inside Pydantic AI FunctionModel."""
    sys_prompt = context.render_system_instructions(include_full_tool_schemas=False)
    user_text = str(context.user_instruction.get("text") or "").strip()

    def _build_req() -> RebotModelRequest:
        return RebotModelRequest(
            capability=ModelCapability.CHAT,
            messages=[
                ChatMessage(role="system", content=sys_prompt),
                ChatMessage(role="user", content=user_text),
            ],
            max_tokens=256,
            temperature=0.3,
        )

    async def _call(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        resp = await provider.complete(_build_req())
        return ModelResponse(parts=[TextPart(content=resp.content)])

    async def _stream(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        async for chunk in provider.stream_complete(_build_req()):
            if chunk:
                yield chunk

    return FunctionModel(_call, stream_function=_stream, model_name=provider.config.model_name)


def _should_use_openai_responses_model(
    model_name: str,
    *,
    base_url: str = "",
    vendor: str = "",
) -> bool:
    """Use OpenAIResponsesModel for official OpenAI reasoning/GPT-5/6/o-series models.

    OpenAI rejects Chat Completions with tools when reasoning is enabled on GPT-5/6/o-series
    models; third-party OpenAI-compatible gateways (DeepSeek, Qwen, Ollama, SiliconFlow) keep
    OpenAIChatModel.
    """
    url_low = (base_url or "").strip().lower()
    ven_low = (vendor or "").strip().lower()
    is_openai_endpoint = ven_low == "openai" or not url_low or "api.openai.com" in url_low
    if not is_openai_endpoint:
        return False
    m = (model_name or "").strip().lower()
    return m.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4", "codex")) or "reasoning" in m


def _build_openai_model(
    model_name: str,
    *,
    api_key: str,
    base_url: str | None = None,
    vendor: str = "",
    http_client: httpx2.AsyncClient | None = None,
) -> Model:
    # Disable hidden SDK retries (default max_retries=2 in AsyncOpenAI burns 13-17s on 429/ConnectionError
    # before PydanticAIAdapter's outer multi-provider failover can switch to a healthy fallback!).
    openai_client = AsyncOpenAI(
        api_key=api_key or "not-needed",
        base_url=base_url or None,
        max_retries=0,
        http_client=http_client,
    )
    provider = OpenAIProvider(openai_client=openai_client)
    if _should_use_openai_responses_model(model_name, base_url=base_url or "", vendor=vendor):
        return OpenAIResponsesModel(model_name, provider=provider)
    return OpenAIChatModel(model_name, provider=provider)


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
                        return ModelResponse(parts=[TextPart(content="当前 MEMORY.md 中还没有保存长期记忆。")])
                    lines = [f"- [{e.get('memory_id')}] ({e.get('category')}) {e.get('content')}" for e in entries[:10]]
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
            return ModelResponse(
                parts=[TextPart(content="这个动作我不会，你可以尝试教我一次。")]
            )

        # 1. Active subagent status / steering / soft-cancel inquiries (never disrupt running robot!)
        if has_active_subagent and "subagent_control" in available_names:
            if any(k in low for k in ("哪一步", "什么阶段", "进度", "做到哪", "执行状态", "在干嘛", "progress", "status")):
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="subagent_control",
                            args={"action": "status"},
                            tool_call_id="call_fg_sub_status",
                        )
                    ]
                )
            if any(k in low for k in ("往左", "往右", "偏左", "偏右", "再低", "再高", "靠左", "靠右", "纠偏", "提示", "steer")):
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
                content = re.sub(r"^(?:请)?(?:帮我)?(?:记住|记一下|别忘了|remember)\s*[:：,，]?\s*", "", user_text, flags=re.IGNORECASE).strip()
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="memory_manage",
                            args={"action": "save", "content": content or user_text, "category": "preferences"},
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
                q = re.sub(r"^(?:请)?(?:帮我)?(?:忘掉|忘记|删除记忆|清除记忆|forget)\s*", "", user_text, flags=re.IGNORECASE).strip()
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
                "整理", "拿", "递", "放", "抓", "夹", "移", "找", "扫描", "桌面",
                "复位", "初始", "折叠", "停靠", "点头", "点个头", "摇头", "挥手", "打招呼",
                "开心", "难过", "伤心", "心情", "好奇", "惊讶", "吃惊", "惊喜", "生气", "愤怒",
                "害怕", "紧张", "安慰", "安抚", "平静", "表现", "情绪",
                "面向", "跟", "拍", "夹爪", "转", "抬", "看", "行礼", "检测", "识别", "追踪",
                "分割", "抠图", "fastsam", "segment",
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
            return ModelResponse(
                parts=[TextPart(content="在呢！机械臂待机中，有什么需要帮忙的？")]
            )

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
                    part.args if isinstance(part.args, str) else json.dumps(part.args or {}, ensure_ascii=False)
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


class PydanticAIAdapter(AgentAdapter):
    """Default Pluggable Harness powered by Pydantic AI + Robot MCP Server."""

    harness_id = "pydantic_ai"
    display_name = "Pydantic AI"
    description = "默认 Python 原生 Agent Harness，复用「模型管理」多厂商配置并经 MCP 驱动机械臂。"

    def __init__(
        self,
        *,
        model_router: ModelRouter | None = None,
        secrets: SecretStore | None = None,
        in_process_mcp_server: RobotMcpServer | None = None,
    ) -> None:
        self._model_router = model_router
        self._secrets = secrets
        self._in_process_mcp_server = in_process_mcp_server
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}
        self._cancel_tokens: dict[str, CancellationToken] = {}

    def is_simulation_mode(
        self,
        profile: HarnessProfileConfig | None = None,
        *,
        capability_preference: str = "planning",
    ) -> bool:
        """Return True when no real LLM provider will be selected (zero-API-key simulation mode)."""
        if profile is not None:
            explicit = profile.model.strip()
            if explicit and self._secrets is not None and profile.api_key_ref:
                if self._secrets.get_secret(profile.api_key_ref):
                    return False
        if self._model_router is None:
            return True
        caps = (
            (ModelCapability.CHAT, ModelCapability.INTENT_FAST, ModelCapability.PLANNING)
            if capability_preference == "chat"
            else (ModelCapability.PLANNING, ModelCapability.CHAT)
        )
        for cap in caps:
            for prov in self._model_router._candidate_chain(cap, prefer_local=False):
                health = self._model_router._health.get(prov.provider_id)
                if health is not None and not health.is_available():
                    continue
                if isinstance(prov, MockModelProvider) or prov.config.kind == "mock":
                    if not isinstance(prov, MockModelProvider) or not prov.force_error:
                        break
                    continue
                return False
        return True

    def _resolve_model_candidates(
        self,
        profile: HarnessProfileConfig,
        context: AgentContextBundle,
        *,
        wait_for_completion: bool,
        owned_clients: list[httpx2.AsyncClient],
        capability_preference: str = "planning",
        model_override: str = "",
    ) -> list[tuple[Model, str, str, bool, bool]]:
        """Resolve ordered candidate list: (pydantic_model, label, provider_id, is_real_llm, fallback_used)."""
        candidates: list[tuple[Model, str, str, bool, bool]] = []

        # 1. Explicit profile API key / model override
        explicit_model = (model_override or profile.model).strip()
        if explicit_model and self._secrets is not None and profile.api_key_ref:
            key = self._secrets.get_secret(profile.api_key_ref)
            if key:
                if "claude" in explicit_model.lower():
                    client = httpx2.AsyncClient(
                        timeout=httpx2.Timeout(connect=5.0, read=profile.timeout_sec, write=10.0, pool=4.0)
                    )
                    owned_clients.append(client)
                    anth_client = AsyncAnthropic(api_key=key, max_retries=0, http_client=client)
                    candidates.append(
                        (
                            AnthropicModel(explicit_model, provider=AnthropicProvider(anthropic_client=anth_client)),
                            explicit_model,
                            "profile_override",
                            True,
                            False,
                        )
                    )
                else:
                    client = httpx2.AsyncClient(
                        timeout=httpx2.Timeout(connect=5.0, read=profile.timeout_sec, write=10.0, pool=4.0)
                    )
                    owned_clients.append(client)
                    candidates.append(
                        (
                            _build_openai_model(
                                explicit_model,
                                api_key=key,
                                vendor="openai",
                                http_client=client,
                            ),
                            explicit_model,
                            "profile_override",
                            True,
                            False,
                        )
                    )
                return candidates

        # 2. Reuse healthy active LLM providers from ModelRouter (BYOM, respecting network_online & circuit breaker)
        if self._model_router is not None:
            seen_pids: set[str] = set()
            mock_candidates: list[MockModelProvider] = []
            caps = (
                (ModelCapability.CHAT, ModelCapability.INTENT_FAST, ModelCapability.PLANNING)
                if capability_preference == "chat"
                else (ModelCapability.PLANNING, ModelCapability.CHAT)
            )
            for cap in caps:
                chain = self._model_router._candidate_chain(cap, prefer_local=False)
                # Respect routing priority: stop collecting real providers for this capability
                # once a healthy mock provider has higher routing priority (avoids hijacking a VLM-only provider).
                for prov in chain:
                    health = self._model_router._health.get(prov.provider_id)
                    if health is not None and not health.is_available():
                        continue
                    if isinstance(prov, MockModelProvider) or prov.config.kind == "mock":
                        if isinstance(prov, MockModelProvider) and prov.provider_id not in seen_pids:
                            seen_pids.add(prov.provider_id)
                            mock_candidates.append(prov)
                        if not isinstance(prov, MockModelProvider) or not prov.force_error:
                            break
                        continue
                    if prov.provider_id in seen_pids:
                        continue
                    seen_pids.add(prov.provider_id)
                    pcfg = prov.config
                    model_name = explicit_model or pcfg.model_name
                    api_key = (
                        self._secrets.get_secret(pcfg.api_key_ref)
                        if (self._secrets and pcfg.api_key_ref)
                        else None
                    )
                    if isinstance(prov, RebotAnthropicProvider) and api_key:
                        client = httpx2.AsyncClient(
                            timeout=httpx2.Timeout(connect=3.5, read=pcfg.timeout_sec, write=10.0, pool=4.0)
                        )
                        owned_clients.append(client)
                        anth_client = AsyncAnthropic(
                            api_key=api_key,
                            base_url=pcfg.base_url or None,
                            max_retries=0,
                            http_client=client,
                        )
                        candidates.append(
                            (
                                AnthropicModel(
                                    model_name,
                                    provider=AnthropicProvider(anthropic_client=anth_client),
                                ),
                                f"{pcfg.provider_id}/{model_name}",
                                pcfg.provider_id,
                                True,
                                len(candidates) > 0,
                            )
                        )
                    elif isinstance(prov, OpenAICompatibleProvider):
                        # Short connect timeout (3.5s) ensures dead proxies/endpoints fail fast
                        # and hand over immediately to healthy fallback providers.
                        client = httpx2.AsyncClient(
                            timeout=httpx2.Timeout(connect=3.5, read=pcfg.timeout_sec, write=10.0, pool=4.0)
                        )
                        owned_clients.append(client)
                        candidates.append(
                            (
                                _build_openai_model(
                                    model_name,
                                    api_key=api_key or "not-needed",
                                    base_url=pcfg.base_url or None,
                                    vendor=pcfg.vendor,
                                    http_client=client,
                                ),
                                f"{pcfg.provider_id}/{model_name}",
                                pcfg.provider_id,
                                True,
                                len(candidates) > 0,
                            )
                        )
                    else:
                        # Custom Python BaseModelProvider subclass (e.g., streaming test provider or plugin)
                        candidates.append(
                            (
                                _build_custom_provider_streaming_model(prov, context),
                                f"{pcfg.provider_id}/{model_name}",
                                pcfg.provider_id,
                                True,
                                len(candidates) > 0,
                            )
                        )

            if candidates:
                return candidates

            # 3. Zero-API-key simulation mode: respect mock provider failover & offline degradation
            sim_pid = "offline_deterministic_fallback"
            sim_fallback = False
            for idx, mprov in enumerate(mock_candidates):
                if mprov.force_error:
                    health = self._model_router._health.get(mprov.provider_id)
                    if health is not None:
                        health.record_failure(mprov.force_error)
                    sim_fallback = True
                    continue
                sim_pid = mprov.provider_id
                sim_fallback = sim_fallback or idx > 0
                break
            sim_model = (
                _build_foreground_simulation_model(context)
                if context.role == "foreground"
                else _build_simulation_mcp_model(context, wait_for_completion=wait_for_completion)
            )
            return [
                (
                    sim_model,
                    f"pydantic-ai-sim-mcp/{sim_pid}",
                    sim_pid,
                    False,
                    sim_fallback,
                )
            ]

        # 4. Headless / no ModelRouter simulation fallback running INSIDE real pydantic_ai.Agent + real MCP!
        sim_model = (
            _build_foreground_simulation_model(context)
            if context.role == "foreground"
            else _build_simulation_mcp_model(context, wait_for_completion=wait_for_completion)
        )
        return [
            (
                sim_model,
                "pydantic-ai-sim-mcp",
                "simulation",
                False,
                False,
            )
        ]

    async def health_check(self, profile: HarnessProfileConfig) -> HarnessHealth:
        import pydantic_ai

        real_model = ""
        if self._model_router is not None:
            for cap in (ModelCapability.PLANNING, ModelCapability.CHAT):
                prov = self._model_router.primary_provider(cap, prefer_local=False)
                if prov is not None and prov.config.kind != "mock":
                    real_model = f"{prov.config.provider_id}/{profile.model or prov.config.model_name}"
                    break
        return HarnessHealth(
            harness_id=self.harness_id,
            display_name=self.display_name,
            available=True,
            ready=profile.enabled,
            version=getattr(pydantic_ai, "__version__", "2.x"),
            model=real_model or profile.model or "simulation-mcp-model",
            message=(
                f"就绪（使用已配置模型 {real_model}）"
                if real_model
                else "就绪（当前为仿真零 Key MCP 模式，在「模型管理」启用真实模型即可自动接入）"
            ),
            details={"using_real_llm": bool(real_model)},
        )

    async def stream_turn(
        self,
        *,
        session_id: str,
        context: AgentContextBundle,
        profile: HarnessProfileConfig,
        mcp_url: str,
        mcp_token: str,
        wait_for_completion: bool = False,
        auto_confirm: bool = False,
        max_steps: int | None = None,
        timeout_sec: float | None = None,
        allowed_tools: set[str] | frozenset[str] | None = None,
        extra_toolsets: list[Any] | None = None,
        capability_preference: str = "planning",
        model_override: str = "",
    ) -> AsyncIterator[AgentStreamEvent]:
        t0 = time.monotonic()
        owned_clients: list[httpx2.AsyncClient] = []
        cancel_token = CancellationToken()
        self._cancel_tokens[session_id] = cancel_token
        eff_timeout = max(5.0, float(timeout_sec if timeout_sec is not None else profile.timeout_sec))
        eff_max_steps = max(1, int(max_steps)) if max_steps is not None else 25
        usage_limits = UsageLimits(request_limit=eff_max_steps)

        try:
            candidates = self._resolve_model_candidates(
                profile,
                context,
                wait_for_completion=wait_for_completion,
                owned_clients=owned_clients,
                capability_preference=capability_preference,
                model_override=model_override,
            )
            # Prefer live HTTP MCP when server is bound; fall back to in-memory MCP streams in portless tests
            use_http = bool(mcp_url) and (
                self._in_process_mcp_server is None or self._in_process_mcp_server.running_http
            )
            mcp_toolset: AbstractToolset[Any]
            if use_http:
                transport = StreamableHttpTransport(
                    url=mcp_url,
                    headers={"Authorization": f"Bearer {mcp_token}"} if mcp_token else None,
                )
                mcp_toolset = MCPToolset(transport, cache_tools=False)
            else:
                assert self._in_process_mcp_server is not None
                caller = self._in_process_mcp_server.tokens.authenticate_bearer(f"Bearer {mcp_token}")
                if caller is None:
                    caller = CallerContext(
                        caller_id="pydantic_ai",
                        caller_type="harness",
                        scope=LeaseScope.FULL_MOTION,
                        session_id=session_id,
                        trusted_internal=True,
                    )
                mcp_toolset = _InProcessMcpToolset(self._in_process_mcp_server, caller)

            if allowed_tools is not None:
                allow_set = set(allowed_tools)
                mcp_toolset = mcp_toolset.filtered(
                    lambda _ctx, td, _allow=allow_set: td.name in _allow
                )

            all_toolsets: list[AbstractToolset[Any]] = [mcp_toolset]
            if extra_toolsets:
                all_toolsets.extend(extra_toolsets)

            instructions = context.render_system_instructions(include_full_tool_schemas=False)
            user_prompt = context.render_dynamic_turn_context(include_history=True)

            last_err = ""
            last_model_label = candidates[0][1]
            for idx, (model, model_label, provider_id, is_real_llm, initial_fallback) in enumerate(candidates):
                if cancel_token.cancelled:
                    return
                remaining_turn_timeout = max(2.0, eff_timeout - (time.monotonic() - t0))
                has_fallback_next = idx + 1 < len(candidates)
                # Don't let a stalling primary candidate consume the entire turn budget before trying fallback.
                attempt_timeout = (
                    min(remaining_turn_timeout, max(6.0, eff_timeout * 0.45))
                    if has_fallback_next
                    else remaining_turn_timeout
                )
                last_model_label = model_label
                agent = Agent(
                    model=model,
                    instructions=instructions,
                    toolsets=all_toolsets,
                    name="rebot-pydantic-ai",
                )

                emitted_text = ""
                final_text = ""
                emitted_any = False
                ev_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

                async def _producer(
                    _agent: Agent[Any, Any] = agent,
                    _q: asyncio.Queue[tuple[str, Any]] = ev_queue,
                    _timeout: float = attempt_timeout,
                ) -> None:
                    try:
                        async with asyncio.timeout(_timeout):
                            async with _agent.run_stream_events(
                                user_prompt,
                                usage_limits=usage_limits,
                                cancellation_token=cancel_token,
                                timeout=_timeout,
                            ) as event_stream:
                                async for ev in event_stream:
                                    await _q.put(("ev", ev))
                        await _q.put(("done", None))
                    except asyncio.CancelledError:
                        await _q.put(("cancelled", None))
                        raise
                    except BaseException as exc:
                        await _q.put(("err", exc))

                # Isolate producer task in a clean ContextVar context so an outer Agent's
                # deadline can never prematurely cut short this turn's own `attempt_timeout`.
                prod_task = asyncio.create_task(
                    _producer(),
                    name=f"pydantic-ai-{session_id}",
                    context=contextvars.Context(),
                )
                self._active_tasks[session_id] = prod_task
                try:
                    while True:
                        kind, payload = await ev_queue.get()
                        if kind == "done":
                            break
                        if kind == "cancelled":
                            raise asyncio.CancelledError()
                        if kind == "err":
                            raise payload

                        ev = payload
                        if isinstance(ev, PartStartEvent) and isinstance(ev.part, TextPart):
                            first_chunk = ev.part.content
                            if first_chunk:
                                emitted_any = True
                                emitted_text += first_chunk
                                yield AgentStreamEvent(
                                    event_type="text_delta",
                                    harness_id=self.harness_id,
                                    session_id=session_id,
                                    text=first_chunk,
                                )
                        elif isinstance(ev, PartDeltaEvent) and isinstance(ev.delta, TextPartDelta):
                            delta = ev.delta.content_delta
                            if delta:
                                emitted_any = True
                                emitted_text += delta
                                yield AgentStreamEvent(
                                    event_type="text_delta",
                                    harness_id=self.harness_id,
                                    session_id=session_id,
                                    text=delta,
                                )
                        elif isinstance(ev, FunctionToolCallEvent):
                            emitted_any = True
                            args_dict = ev.part.args_as_dict() if hasattr(ev.part, "args_as_dict") else {}
                            yield AgentStreamEvent(
                                event_type="tool_call",
                                harness_id=self.harness_id,
                                session_id=session_id,
                                tool_name=ev.part.tool_name,
                                tool_call_id=ev.part.tool_call_id,
                                tool_args=args_dict if isinstance(args_dict, dict) else {},
                            )
                        elif isinstance(ev, FunctionToolResultEvent):
                            emitted_any = True
                            part = ev.part
                            raw_content = getattr(part, "content", ev.content)
                            content = _extract_tool_return_dict(raw_content)
                            yield AgentStreamEvent(
                                event_type="tool_result",
                                harness_id=self.harness_id,
                                session_id=session_id,
                                tool_name=getattr(part, "tool_name", None),
                                tool_call_id=getattr(part, "tool_call_id", None),
                                tool_result=content,
                            )
                        elif isinstance(ev, AgentRunResultEvent):
                            final_text = str(ev.result.output or "")
                            if final_text and not emitted_text:
                                emitted_any = True
                                emitted_text = final_text
                                yield AgentStreamEvent(
                                    event_type="text_delta",
                                    harness_id=self.harness_id,
                                    session_id=session_id,
                                    text=final_text,
                                )

                    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    if self._model_router is not None and provider_id in self._model_router._health:
                        self._model_router._health[provider_id].record_success(latency_ms)

                    yield AgentStreamEvent(
                        event_type="turn_complete",
                        harness_id=self.harness_id,
                        session_id=session_id,
                        text=final_text or emitted_text,
                        metadata={
                            "model": model_label,
                            "provider_id": provider_id,
                            "fallback_used": initial_fallback or idx > 0,
                            "is_real_llm": is_real_llm,
                            "mcp_transport": "streamable_http" if use_http else "in_memory",
                            "latency_ms": latency_ms,
                        },
                    )
                    return
                except asyncio.CancelledError:
                    if cancel_token.cancelled:
                        return
                    raise
                except TimeoutError as exc:
                    elapsed_s = round(time.monotonic() - t0, 1)
                    last_err = (
                        f"响应超时（已耗时 {elapsed_s:.1f}s / 上限 {attempt_timeout:.0f}s），已自动停止。"
                    )
                    if self._model_router is not None and provider_id in self._model_router._health:
                        self._model_router._health[provider_id].record_failure(last_err)
                    logger.warning(
                        "PydanticAIAdapter candidate '%s' timed out after %.1fs (limit=%.1fs, exc=%s: %s)",
                        model_label,
                        elapsed_s,
                        attempt_timeout,
                        type(exc).__name__,
                        exc,
                    )
                    if emitted_any or idx + 1 >= len(candidates) or (time.monotonic() - t0) >= eff_timeout:
                        break
                except UsageLimitExceeded:
                    last_err = f"执行达到单轮步数上限（{eff_max_steps} 步），已自动停止。"
                    logger.warning(
                        "PydanticAIAdapter candidate '%s' hit request_limit=%d", model_label, eff_max_steps
                    )
                    break
                except Exception as exc:
                    if cancel_token.cancelled:
                        return
                    safe_err = self._secrets.redact_text(str(exc)) if self._secrets else str(exc)
                    last_err = safe_err
                    if self._model_router is not None and provider_id in self._model_router._health:
                        self._model_router._health[provider_id].record_failure(safe_err)
                    logger.warning("PydanticAIAdapter candidate '%s' failed: %s", model_label, safe_err)
                    # Never blindly fail over if physical tool calls or text already started streaming
                    if emitted_any or idx + 1 >= len(candidates):
                        break
                finally:
                    if self._active_tasks.get(session_id) is prod_task:
                        self._active_tasks.pop(session_id, None)
                    if not prod_task.done():
                        cancel_token.cancel()
                        prod_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await prod_task

            yield AgentStreamEvent(
                event_type="error",
                harness_id=self.harness_id,
                session_id=session_id,
                text=f"Pydantic AI 执行失败：{last_err}",
                metadata={"model": last_model_label, "error": last_err},
            )
        finally:
            if self._cancel_tokens.get(session_id) is cancel_token:
                self._cancel_tokens.pop(session_id, None)
            for client in owned_clients:
                with contextlib.suppress(Exception):
                    await client.aclose()

    async def interrupt(self, session_id: str) -> None:
        tok = self._cancel_tokens.pop(session_id, None)
        if tok is not None:
            with contextlib.suppress(Exception):
                tok.cancel()
        task = self._active_tasks.pop(session_id, None)
        if task is not None and not task.done():
            task.cancel()

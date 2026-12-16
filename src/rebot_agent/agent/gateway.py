"""AgentGateway: session routing, pluggable Harness switching, ControlLease handoff,
local fast soft-stop/E-stop interception, and whitelisted EventWakeupDispatcher.

Works identically in TWO decoupled topologies:
1. In-process: directly wired to local `(RobotRuntime, RobotMcpServer)` (for `run`, `serve`, tests)
2. Cross-process: connected ONLY via `RobotMcpClient` to a standalone `rebot-agent mcp-server` process!
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import re
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import yaml

from rebot_agent.agent.adapters.claude_code_adapter import ClaudeCodeAdapter
from rebot_agent.agent.adapters.codex_adapter import CodexAdapter
from rebot_agent.agent.adapters.external_bridge_adapter import ExternalBridgeAdapter
from rebot_agent.agent.adapters.pydantic_ai_adapter import PydanticAIAdapter
from rebot_agent.agent.base_adapter import HarnessRegistry
from rebot_agent.agent.models import AgentStreamEvent, AgentTurnResult
from rebot_agent.agent.subagent import ForegroundSubagentToolset, ForegroundTeachToolset, SubagentManager
from rebot_agent.context.builder import ContextBuilder
from rebot_agent.context.models import AgentContextBundle
from rebot_agent.core.config import AgentConfig, HarnessProfileConfig
from rebot_agent.core.event_bus import Event, EventBus
from rebot_agent.core.secrets import SecretStore
from rebot_agent.core.stop_keywords import classify_stop_intent
from rebot_agent.executor.engine import TaskState
from rebot_agent.intent.conversation import ConversationManager
from rebot_agent.intent.schemas import ConversationTurn, PendingClarification
from rebot_agent.mcp_server.client import RobotMcpClient
from rebot_agent.mcp_server.server import RobotMcpServer
from rebot_agent.models.router import ModelRouter
from rebot_agent.robot_runtime.lease import LeaseScope
from rebot_agent.robot_runtime.runtime import RobotRuntime

logger = logging.getLogger("rebot_agent.agent.gateway")

# Strict Layer-1 read-only MCP tool whitelist (NO physical motion / vision write tools!)
FOREGROUND_READONLY_MCP_TOOLS: frozenset[str] = frozenset(
    {"robot_state", "task_control", "memory_manage", "landmark_manage"}
)

_CONFIRM_YES = ("确认", "好的", "可以", "执行", "是的", "行", "ok", "yes", "confirm")
_CONFIRM_NO = ("不要", "算了", "拒绝", "不执行", "取消", "no", "deny")

_TEACH_FINISH_PHRASES = (
    "教完了",
    "学完了",
    "录完了",
    "结束示教",
    "停止示教",
    "结束录制",
    "停止录制",
    "停止教学",
    "结束教学",
    "保存技能",
    "保存下来",
    "学会了吗",
    "教好了",
    "录好了",
    "finish teaching",
    "done teaching",
    "save skill",
    "stop teaching",
)
_TEACH_FINISH_EXACT = frozenset({"好了", "好啦", "可以了", "完成", "完成了", "搞定", "搞定了", "保存", "done", "finish"})
_TEACH_CANCEL_PHRASES = ("取消示教", "放弃示教", "不教了", "别教了", "退出示教", "取消录制", "cancel teaching")
_TEACH_ANCHOR_PHRASES = (
    "记录锚点",
    "记个锚点",
    "视觉锚点",
    "打锚点",
    "记锚点",
    "记住这个位置",
    "记住目标",
    "mark anchor",
    "set anchor",
)
_TEACH_RESUME_EXACT = frozenset({"继续", "继续吧", "继续示教", "继续拖动", "恢复示教", "恢复拖动", "resume"})
_TEACH_GRIPPER_HALF = ("半开", "夹爪半开", "开一半", "半合", "half gripper", "half open")
_TEACH_GRIPPER_RELEASE = ("释放夹爪", "手掰夹爪", "夹爪手掰", "夹爪零重力", "夹爪松力", "free gripper", "release torque")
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
_TEACH_GRIPPER_CLOSE_EXACT = frozenset({"关闭", "关上", "关", "闭上", "闭合", "合上", "合", "夹", "抓", "close", "grip", "grasp"})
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
_DRAG_ENTER_PHRASES = (
    "进入拖拽模式",
    "开启拖拽模式",
    "打开拖拽模式",
    "进入拖动模式",
    "开启拖动模式",
    "打开拖动模式",
    "进入零重力模式",
    "开启零重力模式",
    "打开零重力模式",
    "进入零重力",
    "开启零重力",
    "打开零重力",
    "自由拖拽模式",
    "自由拖动模式",
    "开启自由拖拽",
    "进入自由拖拽",
    "开启自由拖动",
    "进入自由拖动",
    "enter drag mode",
    "start drag mode",
    "zero gravity mode",
)
_DRAG_EXIT_PHRASES = (
    "退出拖拽模式",
    "关闭拖拽模式",
    "结束拖拽模式",
    "退出拖拽",
    "结束拖拽",
    "退出拖动模式",
    "关闭拖动模式",
    "退出零重力模式",
    "关闭零重力模式",
    "结束零重力模式",
    "退出零重力",
    "关闭零重力",
    "结束零重力",
    "exit drag mode",
    "stop drag mode",
    "exit zero gravity",
)
_DRAG_PAUSE_PHRASES = ("暂停拖拽", "锁定拖拽", "暂停零重力", "先锁住", "锁稳", "pause drag")
_DRAG_RESUME_PHRASES = ("继续拖拽", "恢复拖拽", "恢复零重力", "继续零重力", "resume drag")
_DRAG_WEIGH_PHRASES = ("称重", "自动称重", "测重", "测一下重量", "补偿重量", "估重", "weigh payload", "auto weigh")
_DRAG_CLEAR_PAYLOAD_PHRASES = ("清零负载", "取消负载补偿", "重置负载", "清除负载", "clear payload")
_DRAG_HEAVY_HINT_RE = re.compile(r"(?:重物|带负载|负载|拿着重|抓着重|挂着重|配重)", flags=re.IGNORECASE)
_DRAG_WEIGHT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(kg|千克|公斤|g|克|斤)",
    flags=re.IGNORECASE,
)

# Skill-scoped spatial landmark & Mode-2 hybrid Tool placeholder fast-path patterns
_WAYPOINT_TEACH_START_RE = re.compile(
    r"(?:开启|打开|进入|开始)(?:打点示教|打点编排示教|编排示教|打点模式)(?:[，,：:\s]*(?:教(?:我)?|做|学)?(.{1,24}))?$",
    flags=re.IGNORECASE,
)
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
_TOOL_BLOCK_END_PHRASES = (
    "工具步骤结束",
    "结束工具步骤",
    "结束工具占位",
    "结束占位",
    "占位结束",
    "夹好了",
    "抓好了",
    "放好了",
    "工具好了",
    "好了继续",
    "继续下一步",
    "继续录制",
    "end tool step",
    "tool done",
)
_TOOL_BLOCK_BEGIN_ASCII_RE = re.compile(
    r"(?:准备|这一步|接下来|这里|现在)?(?:调用|使用|用)\s*([a-zA-Z][a-zA-Z0-9_.-]{2,40})(?:\s*(?:来|去)?(.{0,24}))?$",
    flags=re.IGNORECASE,
)
_TOOL_BLOCK_BEGIN_ZH_MAP: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"(?:准备|这一步|接下来|这里|现在).{0,5}(?:抓取工具|抓物工具|夹取工具|自动抓取|用抓取)(.{0,18})"),
        "pick_object",
    ),
    (
        re.compile(r"(?:准备|这一步|接下来|这里|现在).{0,5}(?:放置工具|放物工具|自动放置|用放置)(.{0,18})"),
        "place_object",
    ),
    (
        re.compile(r"(?:准备|这一步|接下来|这里|现在).{0,5}(?:视觉检测|检测工具|识别工具|找物品)(.{0,18})"),
        "vision_detect",
    ),
]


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


def _parse_begin_tool_step_utterance(clean: str) -> tuple[str, dict[str, Any]] | None:
    """Parse Mode-2 tool placeholder start phrases during active teaching."""
    text = (clean or "").strip()
    if not text:
        return None
    m_ascii = _TOOL_BLOCK_BEGIN_ASCII_RE.search(text)
    if m_ascii:
        tool_name = m_ascii.group(1).strip()
        tail = re.sub(r"[。！？!?.,，\s]+$", "", (m_ascii.group(2) or "").strip())
        params: dict[str, Any] = {}
        if tail:
            m_obj = re.search(r"(?:抓|夹|拿|放|找|检测|识别)(?:起|住|一下|取)?(.{1,16})$", tail)
            target_txt = (m_obj.group(1) if m_obj else tail).strip()
            if target_txt:
                params["target"] = target_txt
        return tool_name, params
    for pat, tool_name in _TOOL_BLOCK_BEGIN_ZH_MAP:
        m = pat.search(text)
        if m:
            tail = re.sub(r"[。！？!?.,，\s]+$", "", (m.group(1) or "").strip())
            params = {}
            if tail:
                m_obj = re.search(r"(?:抓|夹|拿|放|找|检测|识别)(?:起|住|一下|取)?(.{1,16})$", tail)
                target_txt = (m_obj.group(1) if m_obj else tail).strip()
                if target_txt:
                    params["target"] = target_txt
            return tool_name, params
    return None


def _extract_payload_kg_from_text(text: str) -> float | None:
    m = _DRAG_WEIGHT_RE.search(text or "")
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit in ("g", "克"):
        kg = val / 1000.0
    elif unit == "斤":
        kg = val * 0.5
    else:
        kg = val
    if 0.0 <= kg <= 1.20:
        return round(kg, 3)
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
_TEACH_WAIT_RE = re.compile(
    r"(?:等|等待|停顿|停一下?|稍等)\s*([0-9]+(?:\.[0-9]+)?|[一二两三四五六七八九十]+)\s*秒",
    flags=re.IGNORECASE,
)
_ZH_DIGIT_MAP = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _parse_zh_or_num_seconds(raw: str) -> float | None:
    s = (raw or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    if s in _ZH_DIGIT_MAP:
        return float(_ZH_DIGIT_MAP[s])
    if len(s) == 2 and s[0] == "十" and s[1] in _ZH_DIGIT_MAP:
        return float(10 + _ZH_DIGIT_MAP[s[1]])
    if len(s) == 2 and s[1] == "十" and s[0] in _ZH_DIGIT_MAP:
        return float(_ZH_DIGIT_MAP[s[0]] * 10)
    if len(s) == 3 and s[1] == "十" and s[0] in _ZH_DIGIT_MAP and s[2] in _ZH_DIGIT_MAP:
        return float(_ZH_DIGIT_MAP[s[0]] * 10 + _ZH_DIGIT_MAP[s[2]])
    return None


def _infer_teach_goal_from_utterance(text: str) -> str:
    clean = re.sub(r"^(?:请|麻烦|你能|你可以|帮我|给我|我想让你|能不能|可以|现在|再去|去)+", "", (text or "").strip())
    clean = re.sub(r"[。！？!?.,，\s]+$", "", clean).strip()
    clean = re.sub(r"^(?:一下|个|一个)", "", clean).strip()
    return clean or (text or "").strip() or "自定义示教动作"

StreamEventCallback = Callable[[AgentStreamEvent], Awaitable[None] | None]


class AgentGateway:
    """Central Harness-agnostic gateway uniting Channels, ContextBuilder, Harnesses & Robot MCP."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        context_builder: ContextBuilder,
        conversations: ConversationManager,
        data_dir: Path,
        secrets: SecretStore | None = None,
        event_bus: EventBus | None = None,
        model_router: ModelRouter | None = None,
        robot_runtime: RobotRuntime | None = None,
        mcp_server: RobotMcpServer | None = None,
        mcp_client: RobotMcpClient | None = None,
        registry: HarnessRegistry | None = None,
    ) -> None:
        self._config = config.model_copy(deep=True)
        self._context_builder = context_builder
        self._conversations = conversations
        self._data_dir = data_dir
        self._custom_agent_file = data_dir / "agent_custom.yaml"
        self._secrets = secrets
        self._event_bus = event_bus
        self._model_router = model_router
        self._robot_runtime = robot_runtime
        self._mcp_server = mcp_server
        self._mcp_client = mcp_client

        sandbox_root = Path(config.sandbox_dir)
        if not sandbox_root.is_absolute():
            if config.sandbox_dir.startswith("data/"):
                sandbox_root = data_dir / config.sandbox_dir[len("data/") :]
            else:
                sandbox_root = data_dir / "agent_sandboxes"
        self._sandbox_root = sandbox_root
        self._sandbox_root.mkdir(parents=True, exist_ok=True)

        self.registry = registry or HarnessRegistry()
        if not self.registry.list_ids():
            self._register_default_adapters()

        self._session_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._session_generations: dict[str, int] = defaultdict(int)
        self._loaded_skills_by_session: dict[str, list[str]] = defaultdict(list)

        # Layer-2 single-active Execution Subagent manager
        self.subagents = SubagentManager(self)

        # Active Harness lease + MCP session token
        self._active_lease_epoch: int | None = None
        self._active_mcp_token: str = ""
        self._wakeup_unsub: Callable[[], None] | None = None
        self._remote_event_task: asyncio.Task[None] | None = None
        self._started = False

    def is_worker_simulation_mode(self) -> bool:
        """Return True when Layer-2 worker harness uses zero-API-key deterministic simulation."""
        if self._config.active_harness != "pydantic_ai":
            return False
        adapter = self.registry.get("pydantic_ai")
        if not isinstance(adapter, PydanticAIAdapter):
            return False
        return adapter.is_simulation_mode(
            self._get_profile("pydantic_ai"), capability_preference="planning"
        )

    def _register_default_adapters(self) -> None:
        self.registry.register(
            PydanticAIAdapter(
                model_router=self._model_router,
                secrets=self._secrets,
                in_process_mcp_server=self._mcp_server,
            )
        )
        self.registry.register(
            ClaudeCodeAdapter(sandbox_root=self._sandbox_root, secrets=self._secrets)
        )
        self.registry.register(
            CodexAdapter(sandbox_root=self._sandbox_root, secrets=self._secrets)
        )
        self.registry.register(ExternalBridgeAdapter(secrets=self._secrets))

    @property
    def config(self) -> AgentConfig:
        return self._config.model_copy(deep=True)

    @property
    def active_harness_id(self) -> str:
        return self._config.active_harness

    @property
    def active_mcp_token(self) -> str:
        return self._active_mcp_token

    @property
    def active_lease_epoch(self) -> int | None:
        return self._active_lease_epoch

    def current_mcp_url(self) -> str:
        if self._mcp_client is not None:
            return self._mcp_client.mcp_url
        if self._mcp_server is not None:
            return self._mcp_server.mcp_url
        return ""

    # --- Lifecycle & Persistence ---

    async def start(self) -> None:
        if self._started:
            return
        self.load_persisted_config()
        await self._acquire_lease_for_active_harness(reason="gateway_startup")
        if self._event_bus is not None:
            self._wakeup_unsub = self._event_bus.subscribe("task.*", self._on_local_event)
        elif self._mcp_client is not None:
            self._remote_event_task = asyncio.create_task(
                self._remote_event_wakeup_loop(), name="gateway-remote-events"
            )
        self._started = True

    async def stop(self) -> None:
        if not self._started:
            return
        if self._wakeup_unsub is not None:
            with contextlib.suppress(Exception):
                self._wakeup_unsub()
            self._wakeup_unsub = None
        if self._remote_event_task is not None:
            self._remote_event_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._remote_event_task
            self._remote_event_task = None
        for sid in list(self._session_locks.keys()):
            await self.interrupt_session(sid, reason="gateway_stopping")
        await self.subagents.cancel(reason="gateway_stopping", stop_robot=False)
        self._started = False

    def load_persisted_config(self) -> AgentConfig | None:
        if not self._custom_agent_file.exists():
            return None
        try:
            raw = yaml.safe_load(self._custom_agent_file.read_text(encoding="utf-8")) or {}
            loaded = AgentConfig.model_validate(raw)
            if self.registry.get(loaded.active_harness) is not None:
                self._config = loaded
                logger.info("Loaded persisted agent config (active_harness=%s)", loaded.active_harness)
                return loaded
        except Exception as exc:
            logger.warning("Failed to load persisted agent config: %s", exc)
        return None

    def save_config(self) -> None:
        self._custom_agent_file.parent.mkdir(parents=True, exist_ok=True)
        self._custom_agent_file.write_text(
            yaml.safe_dump(self._config.model_dump(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def _get_profile(self, harness_id: str) -> HarnessProfileConfig:
        return self._config.harnesses.get(harness_id) or HarnessProfileConfig()

    async def _acquire_lease_for_active_harness(self, *, reason: str) -> None:
        hid = self._config.active_harness
        holder_type = "external_mcp" if hid == "external_mcp" else "harness"
        if self._robot_runtime is not None and self._mcp_server is not None:
            # Revoke previous internal tokens for old holders
            lease = self._robot_runtime.leases.acquire(
                hid,
                holder_type=holder_type,
                scope=LeaseScope.FULL_MOTION,
                reason=reason,
            )
            raw_tok, _ = self._mcp_server.tokens.issue_ephemeral_token(
                caller_id=hid,
                caller_type=holder_type,
                scope=LeaseScope.FULL_MOTION,
                lease_epoch=lease.epoch,
                trusted_internal=False,
            )
            self._active_lease_epoch = lease.epoch
            self._active_mcp_token = raw_tok
        elif self._mcp_client is not None:
            try:
                res = await self._mcp_client.acquire_lease(
                    holder_id=hid,
                    holder_type=holder_type,
                    scope=LeaseScope.FULL_MOTION.value,
                    reason=reason,
                )
                self._active_lease_epoch = int((res.get("lease") or {}).get("epoch", 0)) or None
                self._active_mcp_token = str(res.get("mcp_token") or "")
            except Exception as exc:
                logger.warning("Failed to acquire remote control lease: %s", exc)

    # --- Safe 5-Step Harness Hot-Switching ---

    async def switch_harness(
        self,
        harness_id: str,
        *,
        task_policy: str = "cancel_active",  # cancel_active | keep_running
        reason: str = "operator_switch",
    ) -> dict[str, Any]:
        """Safely switch active Agent Harness with ControlLease epoch fencing and task handoff."""
        adapter = self.registry.get(harness_id)
        if adapter is None:
            raise ValueError(
                f"Unknown harness '{harness_id}'. Available: {self.registry.list_ids()}"
            )
        profile = self._get_profile(harness_id)
        if not profile.enabled:
            raise ValueError(f"Harness '{harness_id}' is disabled.")

        prev_id = self._config.active_harness
        prev_adapter = self.registry.get(prev_id)

        # Step 1: Interrupt in-flight LLM turns & advance all session generations
        for sid in list(self._session_generations.keys()):
            self._session_generations[sid] += 1
            if prev_adapter is not None:
                with contextlib.suppress(Exception):
                    await prev_adapter.interrupt(sid)

        # Step 2: Handle running Subagent & robot tasks deterministically (never blindly replay!)
        stopped_tasks: list[str] = []
        if task_policy == "cancel_active":
            await self.subagents.cancel(
                reason=f"Agent harness switched ({prev_id} -> {harness_id})",
                stop_robot=False,
            )
            stop_res = await self.trigger_local_soft_stop(
                reason=f"Agent harness switched ({prev_id} -> {harness_id})"
            )
            stopped_tasks = list(stop_res.get("stopped_task_ids") or [])

        # Step 3: Switch active harness & acquire new exclusive ControlLease (revokes old epoch!)
        self._config.active_harness = harness_id
        await self._acquire_lease_for_active_harness(reason=f"{reason}: {prev_id}->{harness_id}")

        # Step 4: Persist config (metadata only; zero plaintext secrets)
        self.save_config()

        if self._event_bus is not None:
            await self._event_bus.publish(
                "agent.harness_switched",
                {
                    "previous_harness": prev_id,
                    "active_harness": harness_id,
                    "lease_epoch": self._active_lease_epoch,
                    "stopped_tasks": stopped_tasks,
                    "task_policy": task_policy,
                },
                source="agent_gateway",
                priority=70,
            )

        return {
            "ok": True,
            "previous_harness": prev_id,
            "active_harness": harness_id,
            "lease_epoch": self._active_lease_epoch,
            "stopped_tasks": stopped_tasks,
            "health": (await adapter.health_check(profile)).model_dump(),
        }

    def update_config(
        self,
        *,
        updates: dict[str, Any] | None = None,
        harness_updates: dict[str, dict[str, Any]] | None = None,
        harness_api_keys: dict[str, str] | None = None,
    ) -> AgentConfig:
        """Update AgentGateway & per-Harness profiles (encrypting any API keys via SecretStore)."""
        merged = self._config.model_dump()
        if updates:
            for key in (
                "dual_loop_enabled",
                "foreground_model",
                "foreground_max_steps",
                "foreground_timeout_sec",
                "subagent_default_max_steps",
                "subagent_default_timeout_sec",
                "prefer_plan_for_multi_step",
                "local_fast_stop_enabled",
                "wakeup_on_replan",
                "wakeup_on_task_failure",
                "max_history_turns",
            ):
                if key in updates and updates[key] is not None:
                    merged[key] = updates[key]

        harnesses = dict(merged.get("harnesses") or {})
        for hid, patch in (harness_updates or {}).items():
            cur = dict(harnesses.get(hid) or HarnessProfileConfig().model_dump())
            for k, v in patch.items():
                if v is not None and k != "api_key":
                    cur[k] = v
            harnesses[hid] = cur

        for hid, raw_key in (harness_api_keys or {}).items():
            if raw_key and raw_key.strip() and self._secrets is not None:
                cur = dict(harnesses.get(hid) or HarnessProfileConfig().model_dump())
                key_ref = str(cur.get("api_key_ref") or f"HARNESS_KEY_{hid.upper()}")
                self._secrets.set_secret(key_ref, raw_key.strip())
                cur["api_key_ref"] = key_ref
                harnesses[hid] = cur

        merged["harnesses"] = harnesses
        self._config = AgentConfig.model_validate(merged)
        self.save_config()
        return self.config

    async def status_snapshot(self) -> dict[str, Any]:
        harnesses_info: list[dict[str, Any]] = []
        for adapter in self.registry.list_adapters():
            prof = self._get_profile(adapter.harness_id)
            health = await adapter.health_check(prof)
            key_ref = prof.api_key_ref
            harnesses_info.append(
                {
                    "harness_id": adapter.harness_id,
                    "display_name": adapter.display_name,
                    "description": adapter.description,
                    "active": adapter.harness_id == self._config.active_harness,
                    "profile": prof.model_dump(),
                    "has_api_key": bool(self._secrets and key_ref and self._secrets.has_secret(key_ref)),
                    "api_key_masked": (
                        self._secrets.get_masked(key_ref) if (self._secrets and key_ref) else ""
                    ),
                    "health": health.model_dump(),
                    "capabilities": adapter.capabilities(),
                }
            )
        lease_snap = (
            self._robot_runtime.leases.snapshot()
            if self._robot_runtime is not None
            else {"current_epoch": self._active_lease_epoch, "active_lease": None}
        )
        return {
            "active_harness": self._config.active_harness,
            "dual_loop_enabled": self._config.dual_loop_enabled,
            "foreground_model": self._config.foreground_model,
            "config": self._config.model_dump(),
            "mcp_url": self.current_mcp_url(),
            "lease": lease_snap,
            "harnesses": harnesses_info,
            "subagent": self.subagents.status_snapshot(),
        }

    async def preview_context(
        self,
        *,
        session_id: str = "default",
        channel: str = "web",
        user_text: str = "",
    ) -> dict[str, Any]:
        use_dual = self._config.dual_loop_enabled
        bundle = await self._context_builder.build(
            session_id=session_id,
            user_text=user_text,
            channel=channel,
            loaded_skills=self._loaded_skills_by_session.get(session_id, []),
            exclude_latest_user_turn=False,
            role="foreground" if use_dual else "default",
            subagent_snapshot=self.subagents.context_snapshot() if use_dual else None,
            allowed_tool_names=FOREGROUND_READONLY_MCP_TOOLS if use_dual else None,
        )
        return bundle.to_preview_dict()

    # --- Local Fast-Path Stops & Interruption (Zero LLM Latency) ---

    async def interrupt_session(
        self,
        session_id: str,
        *,
        reason: str = "",
        include_subagent: bool = True,
    ) -> None:
        self._session_generations[session_id] += 1
        for hid in {self._config.active_harness, "pydantic_ai"}:
            adapter = self.registry.get(hid)
            if adapter is not None:
                with contextlib.suppress(Exception):
                    await adapter.interrupt(session_id)
        if include_subagent:
            with contextlib.suppress(Exception):
                await self.subagents.cancel(reason=reason or "session_interrupted", stop_robot=False)

    async def trigger_local_soft_stop(self, *, reason: str = "User soft stop") -> dict[str, Any]:
        if self._robot_runtime is not None:
            stopped = await self._robot_runtime.soft_stop_all(reason=reason)
            return {
                "ok": True,
                "stopped_task_ids": [t.task_id for t in stopped],
                "stopped_tasks": [t.model_dump() for t in stopped],
                "safety": self._robot_runtime.safety.status_snapshot(),
            }
        if self._mcp_client is not None:
            return await self._mcp_client.soft_stop_all(reason=reason)
        return {"ok": True, "stopped_task_ids": []}

    async def trigger_emergency_stop(self, *, source: str, reason: str) -> dict[str, Any]:
        if self._robot_runtime is not None:
            incident = self._robot_runtime.safety.trigger_estop(source, reason)
            return {
                "ok": True,
                "incident": incident.model_dump(),
                "safety": self._robot_runtime.safety.status_snapshot(),
            }
        if self._mcp_client is not None:
            return await self._mcp_client.trigger_estop(source=source, reason=reason)
        return {"ok": False, "error": "No robot runtime connected."}

    async def get_teaching_status(self) -> dict[str, Any]:
        if self._robot_runtime is not None:
            return self._robot_runtime.teaching.status_snapshot()
        if self._mcp_client is not None:
            try:
                return await self._mcp_client.get_teaching_status()
            except Exception as exc:
                logger.debug("Failed to fetch remote teaching status: %s", exc)
        return {"active": False, "state": "IDLE"}

    async def invoke_teaching_action(
        self,
        payload: dict[str, Any],
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute a kinesthetic teaching control action locally or via cross-process MCP control plane."""
        action = str(payload.get("action") or "status").strip().lower()
        if action == "start":
            # Ensure no autonomous background Subagent competes with human drag-teaching
            await self.subagents.cancel(reason="entering_teach_mode", stop_robot=True)
            if session_id:
                self._conversations.set_pending(session_id, None)
        if self._robot_runtime is not None:
            res = await self._robot_runtime.call_tool("teach_skill", dict(payload))
            data = dict(res.data) if isinstance(res.data, dict) else {}
            data.setdefault("ok", res.ok)
            data.setdefault("message", res.message)
            return data
        if self._mcp_client is not None:
            return await self._mcp_client.invoke_teaching_action(dict(payload))
        return {"ok": False, "message": "未连接机械臂运行时，无法控制示教模式。"}

    async def get_drag_mode_status(self) -> dict[str, Any]:
        if self._robot_runtime is not None:
            res = await self._robot_runtime.call_tool("drag_mode", {"action": "status"})
            if isinstance(res.data, dict):
                return dict(res.data)
            return {"active": False, "paused": False, "timeout_sec": None}
        if self._mcp_client is not None:
            try:
                out = await self._mcp_client.call_tool("drag_mode", {"action": "status"})
                data = out.get("data") if isinstance(out, dict) else None
                if isinstance(data, dict):
                    return dict(data)
            except Exception as exc:
                logger.debug("Failed to fetch remote drag_mode status: %s", exc)
        return {"active": False, "paused": False, "timeout_sec": None}

    async def invoke_drag_mode_action(
        self,
        payload: dict[str, Any],
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute an unlimited free-drag / zero-gravity mode action locally or over MCP."""
        action = str(payload.get("action") or "status").strip().lower()
        if action == "enter":
            await self.subagents.cancel(reason="entering_free_drag_mode", stop_robot=True)
            if session_id:
                self._conversations.set_pending(session_id, None)
        if self._robot_runtime is not None:
            res = await self._robot_runtime.call_tool("drag_mode", dict(payload))
            data = dict(res.data) if isinstance(res.data, dict) else {}
            data.setdefault("ok", res.ok)
            data.setdefault("message", res.message)
            return data
        if self._mcp_client is not None:
            out = await self._mcp_client.call_tool("drag_mode", dict(payload))
            data = dict(out.get("data")) if isinstance(out, dict) and isinstance(out.get("data"), dict) else {}
            data.setdefault("ok", bool(out.get("ok")) if isinstance(out, dict) else False)
            data.setdefault("message", str(out.get("message") or "") if isinstance(out, dict) else "")
            return data
        return {"ok": False, "message": "未连接机械臂运行时，无法控制自由拖拽/零重力模式。"}

    async def invoke_landmark_action(
        self,
        payload: dict[str, Any],
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute a zero-motion skill-scoped spatial landmark action locally or over MCP."""
        _ = session_id
        if self._robot_runtime is not None:
            res = await self._robot_runtime.call_tool("landmark_manage", dict(payload))
            data = dict(res.data) if isinstance(res.data, dict) else {}
            data.setdefault("ok", res.ok)
            data.setdefault("message", res.message)
            return data
        if self._mcp_client is not None:
            out = await self._mcp_client.call_tool("landmark_manage", dict(payload))
            data = dict(out.get("data")) if isinstance(out, dict) and isinstance(out.get("data"), dict) else {}
            data.setdefault("ok", bool(out.get("ok")) if isinstance(out, dict) else False)
            data.setdefault("message", str(out.get("message") or "") if isinstance(out, dict) else "")
            return data
        return {"ok": False, "message": "未连接机械臂运行时，无法记录空间地标。"}

    async def _try_handle_landmark_or_waypoint_turn(
        self,
        clean: str,
        *,
        session_id: str,
        channel: str,
        teach_active: bool,
        started_mono: float,
        emit_fn: Callable[[AgentStreamEvent], Awaitable[None]],
    ) -> AgentTurnResult | None:
        """Zero-LLM fast-path for `stage_approach`, named landmark marking, and waypoint teaching entry."""
        low = clean.lower()
        compact = re.sub(r"[\s。，、！？!?,.;:：；'\"“”‘’]+", "", low)

        async def _emit_landmark(payload: dict[str, Any]) -> AgentTurnResult:
            res = await self.invoke_landmark_action(payload, session_id=session_id)
            reply_text = str(res.get("message") or ("地标操作完成。" if res.get("ok") else "地标操作失败。"))
            await emit_fn(
                AgentStreamEvent(
                    event_type="text_delta",
                    harness_id="landmark_fast_path",
                    session_id=session_id,
                    text=reply_text,
                )
            )
            return self._finalize_turn(
                session_id=session_id,
                channel=channel,
                user_text=clean,
                harness_id="landmark_fast_path",
                reply=reply_text,
                reply_streamed=True,
                control_mode="teaching" if teach_active else "landmark",
                tool_calls=[
                    {
                        "tool_call_id": f"lm_fast_{payload.get('action', 'op')}",
                        "tool_name": "landmark_manage",
                        "args": payload,
                        "result": res,
                    }
                ],
                intent={"intent_type": "LANDMARK", "route_source": "landmark_fast_path"},
                started_mono=started_mono,
            )

        # 1. Explicit waypoint-mode teaching entry ("开启打点示教，教泡咖啡")
        if not teach_active:
            m_wp = _WAYPOINT_TEACH_START_RE.search(clean)
            if m_wp or "start waypoint teaching" in low:
                raw_goal = (m_wp.group(1) if m_wp and m_wp.group(1) else "").strip()
                goal_txt = _infer_teach_goal_from_utterance(raw_goal) if raw_goal else "自定义打点编排"
                action_payload = {"action": "start", "goal": goal_txt, "teach_mode": "waypoint"}
                res = await self.invoke_teaching_action(action_payload, session_id=session_id)
                reply_text = str(res.get("message") or "已进入打点编排示教模式，请开始打点。")
                await emit_fn(
                    AgentStreamEvent(
                        event_type="text_delta",
                        harness_id="teaching_fast_path",
                        session_id=session_id,
                        text=reply_text,
                    )
                )
                return self._finalize_turn(
                    session_id=session_id,
                    channel=channel,
                    user_text=clean,
                    harness_id="teaching_fast_path",
                    reply=reply_text,
                    reply_streamed=True,
                    control_mode="teaching",
                    tool_calls=[
                        {
                            "tool_call_id": "teach_fast_start_waypoint",
                            "tool_name": "teach_skill",
                            "args": action_payload,
                            "result": res,
                        }
                    ],
                    intent={"intent_type": "TEACHING", "route_source": "teaching_fast_path"},
                    started_mono=started_mono,
                )

        # 2. Two-point safe approach staging ("记进出预备点" / "记预备点")
        if any(_match_teach_kw(p, low, compact) for p in _LANDMARK_STAGE_APPROACH_PHRASES):
            return await _emit_landmark({"action": "stage_approach"})

        # 3. Named 6-DoF landmark marking ("记住这里叫咖啡机出水口" / "打点美式按钮")
        parsed_lm = _parse_named_landmark_utterance(clean)
        if parsed_lm is not None:
            lm_name, lm_kind = parsed_lm
            return await _emit_landmark({"action": "mark", "name": lm_name, "kind": lm_kind})

        return None

    async def _try_handle_drag_mode_turn(
        self,
        clean: str,
        *,
        session_id: str,
        channel: str,
        drag_snap: dict[str, Any],
        started_mono: float,
        emit_fn: Callable[[AgentStreamEvent], Awaitable[None]],
    ) -> AgentTurnResult | None:
        """Zero-LLM fast-path router for unlimited free-drag / zero-gravity voice & text commands."""
        low = clean.lower()
        compact = re.sub(r"[\s。，、！？!?,.;:：；'\"“”‘’]+", "", low)
        compact_trimmed = re.sub(r"(?:啊|呀|吧|啦|呢|嘛|哦|哈|咯)+$", "", compact)
        drag_active = bool(drag_snap.get("active"))
        drag_paused = bool(drag_snap.get("paused"))

        async def _finish_drag(action_payload: dict[str, Any]) -> AgentTurnResult:
            res = await self.invoke_drag_mode_action(action_payload, session_id=session_id)
            reply_text = str(res.get("message") or ("操作完成。" if res.get("ok") else "拖拽模式操作失败。"))
            await emit_fn(
                AgentStreamEvent(
                    event_type="text_delta",
                    harness_id="drag_mode_fast_path",
                    session_id=session_id,
                    text=reply_text,
                )
            )
            return self._finalize_turn(
                session_id=session_id,
                channel=channel,
                user_text=clean,
                harness_id="drag_mode_fast_path",
                reply=reply_text,
                reply_streamed=True,
                control_mode="drag_mode",
                tool_calls=[
                    {
                        "tool_call_id": f"drag_fast_{action_payload.get('action', 'op')}",
                        "tool_name": "drag_mode",
                        "args": action_payload,
                        "result": res,
                    }
                ],
                intent={"intent_type": "DRAG_MODE", "route_source": "drag_mode_fast_path"},
                started_mono=started_mono,
            )

        # 1. Explicit exit drag / zero-gravity mode
        if any(_match_teach_kw(p, low, compact) for p in _DRAG_EXIT_PHRASES):
            return await _finish_drag({"action": "exit"})

        # 2. Explicit enter free-drag / zero-gravity mode (guard against skill-teaching phrases)
        if not any(k in compact for k in ("示教", "教你", "录制技能")):
            has_enter_phrase = any(_match_teach_kw(p, low, compact) for p in _DRAG_ENTER_PHRASES) or (
                bool(_DRAG_HEAVY_HINT_RE.search(clean))
                and any(k in compact for k in ("进拖拽", "进零重力", "拖拽模式", "零重力模式", "拖拽"))
            )
            if has_enter_phrase:
                enter_payload: dict[str, Any] = {"action": "enter"}
                parsed_kg = _extract_payload_kg_from_text(clean)
                if parsed_kg is not None and parsed_kg > 0.0:
                    enter_payload["payload_kg"] = parsed_kg
                    enter_payload["keep_gripper_locked"] = True
                elif _DRAG_HEAVY_HINT_RE.search(clean):
                    enter_payload["auto_weigh"] = True
                    enter_payload["keep_gripper_locked"] = True
                return await _finish_drag(enter_payload)

        if not drag_active:
            return None

        # 3. Active free-drag controls: weigh / payload / pause / resume / release_gripper
        if any(_match_teach_kw(p, low, compact) for p in _DRAG_CLEAR_PAYLOAD_PHRASES):
            return await _finish_drag({"action": "clear_payload"})
        if any(_match_teach_kw(p, low, compact) for p in _DRAG_WEIGH_PHRASES):
            return await _finish_drag({"action": "weigh_payload"})
        parsed_kg_active = _extract_payload_kg_from_text(clean)
        if parsed_kg_active is not None and any(k in compact for k in ("负载", "重", "配重", "payload", "重量")):
            return await _finish_drag({"action": "set_payload", "payload_kg": parsed_kg_active})
        if any(_match_teach_kw(p, low, compact) for p in _DRAG_PAUSE_PHRASES):
            return await _finish_drag({"action": "pause"})
        if any(_match_teach_kw(p, low, compact) for p in _DRAG_RESUME_PHRASES) or (
            drag_paused and (compact_trimmed in _TEACH_RESUME_EXACT or "继续" in compact)
        ):
            return await _finish_drag({"action": "resume"})
        if any(_match_teach_kw(p, low, compact) for p in _TEACH_GRIPPER_RELEASE):
            return await _finish_drag({"action": "release_gripper"})

        # 4. Motorized gripper open/close/half during free-drag (never misroute "打开夹爪" to release_gripper!)
        grip_intent = _classify_teach_gripper_intent(clean, compact, compact_trimmed)
        if grip_intent == "release":
            return await _finish_drag({"action": "release_gripper"})
        if grip_intent in ("open", "close", "half"):
            g_args: dict[str, Any] = {"action": grip_intent}
            if grip_intent == "close":
                if any(k in low for k in ("轻柔", "轻一点", "轻轻", "纸杯", "易碎", "soft", "gentle")):
                    g_args["grip_force"] = "soft"
                elif any(k in low for k in ("用力", "大力", "牢固", "重物", "抓紧点", "夹紧点", "firm", "strong")):
                    g_args["grip_force"] = "firm"
            if self._robot_runtime is not None:
                t_res = await self._robot_runtime.call_tool("gripper_control", dict(g_args), wait=True)
                res_dict: dict[str, Any] = dict(t_res.data) if isinstance(t_res.data, dict) else {}
                res_dict.setdefault("ok", t_res.ok)
                res_dict.setdefault("message", t_res.message)
            elif self._mcp_client is not None:
                out = await self._mcp_client.call_tool("gripper_control", {**g_args, "wait": True})
                res_dict = dict(out.get("data")) if isinstance(out, dict) and isinstance(out.get("data"), dict) else {}
                res_dict.setdefault("ok", bool(out.get("ok")) if isinstance(out, dict) else False)
                res_dict.setdefault("message", str(out.get("message") or "") if isinstance(out, dict) else "")
            else:
                res_dict = {"ok": False, "message": "未连接机械臂运行时，无法控制夹爪。"}
            reply_text = str(res_dict.get("message") or ("夹爪操作完成。" if res_dict.get("ok") else "夹爪操作失败。"))
            await emit_fn(
                AgentStreamEvent(
                    event_type="text_delta",
                    harness_id="drag_mode_fast_path",
                    session_id=session_id,
                    text=reply_text,
                )
            )
            return self._finalize_turn(
                session_id=session_id,
                channel=channel,
                user_text=clean,
                harness_id="drag_mode_fast_path",
                reply=reply_text,
                reply_streamed=True,
                control_mode="drag_mode",
                tool_calls=[
                    {
                        "tool_call_id": f"drag_grip_{grip_intent}",
                        "tool_name": "gripper_control",
                        "args": g_args,
                        "result": res_dict,
                    }
                ],
                intent={"intent_type": "DRAG_GRIPPER", "route_source": "drag_mode_fast_path"},
                started_mono=started_mono,
            )
        return None

    async def _try_handle_active_teaching_turn(
        self,
        clean: str,
        *,
        session_id: str,
        channel: str,
        teaching_snap: dict[str, Any],
        started_mono: float,
        emit_fn: Callable[[AgentStreamEvent], Awaitable[None]],
    ) -> AgentTurnResult | None:
        """Zero-LLM fast-path router for natural voice/text commands during active kinesthetic teaching."""
        low = clean.lower()
        compact = re.sub(r"[\s。，、！？!?,.;:：；'\"“”‘’]+", "", low)
        compact_trimmed = re.sub(r"(?:啊|呀|吧|啦|呢|嘛|哦|哈|咯)+$", "", compact)
        t_state = str(teaching_snap.get("state") or "RECORDING").upper()

        async def _finish_fast(
            action_payload: dict[str, Any],
            *,
            reply_override: str | None = None,
        ) -> AgentTurnResult:
            res = await self.invoke_teaching_action(action_payload, session_id=session_id)
            reply_text = reply_override if (reply_override and res.get("ok")) else str(res.get("message") or "")
            if not reply_text:
                reply_text = "操作完成。" if res.get("ok") else "示教操作未成功。"
            await emit_fn(
                AgentStreamEvent(
                    event_type="text_delta",
                    harness_id="teaching_fast_path",
                    session_id=session_id,
                    text=reply_text,
                )
            )
            return self._finalize_turn(
                session_id=session_id,
                channel=channel,
                user_text=clean,
                harness_id="teaching_fast_path",
                reply=reply_text,
                reply_streamed=True,
                control_mode="teaching",
                tool_calls=[
                    {
                        "tool_call_id": f"teach_fast_{action_payload.get('action', 'op')}",
                        "tool_name": "teach_skill",
                        "args": action_payload,
                        "result": res,
                    }
                ],
                intent={"intent_type": "TEACHING", "route_source": "teaching_fast_path"},
                started_mono=started_mono,
            )

        # 1. Cancel teaching
        if any(p in low or p in compact for p in _TEACH_CANCEL_PHRASES):
            return await _finish_fast({"action": "cancel"})

        # 1.2 End active Mode-2 Tool placeholder block (MUST precede _TEACH_FINISH_EXACT & gripper!)
        active_tool_blk = teaching_snap.get("active_tool_block")
        if active_tool_blk and any(_match_teach_kw(p, low, compact) for p in _TOOL_BLOCK_END_PHRASES):
            return await _finish_fast({"action": "end_tool_step", "step_label": clean})

        # 1.4 Begin Mode-2 Tool placeholder block ("准备用抓取工具抓杯子" / "准备调用 pick_object 抓白色杯子")
        parsed_tool = _parse_begin_tool_step_utterance(clean)
        if parsed_tool is not None:
            t_name, t_params = parsed_tool
            return await _finish_fast(
                {
                    "action": "begin_tool_step",
                    "tool_name": t_name,
                    "tool_params": t_params,
                    "step_label": clean,
                }
            )

        # 1.6 Zero-motion two-point approach staging & named skill-scoped landmark marking
        if any(_match_teach_kw(p, low, compact) for p in _LANDMARK_STAGE_APPROACH_PHRASES):
            return await _finish_fast({"action": "stage_approach"})
        parsed_lm = _parse_named_landmark_utterance(clean)
        if parsed_lm is not None:
            lm_name, lm_kind = parsed_lm
            return await _finish_fast(
                {
                    "action": "mark_landmark",
                    "landmark_name": lm_name,
                    "landmark_kind": lm_kind,
                    "step_label": clean,
                }
            )

        # 2. Finish & compile into local learned skill
        if any(p in low or p in compact for p in _TEACH_FINISH_PHRASES) or compact_trimmed in _TEACH_FINISH_EXACT:
            return await _finish_fast({"action": "finish"})

        # 3. Resume from paused posture lock
        if t_state == "PAUSED" and (compact_trimmed in _TEACH_RESUME_EXACT or "继续" in compact):
            return await _finish_fast({"action": "resume"})

        # 4. Live guarded gripper control during drag-teaching (handles "关闭夹爪/打开夹爪/夹爪打开/释放夹爪" etc.)
        grip_intent = _classify_teach_gripper_intent(clean, compact, compact_trimmed)
        if grip_intent is not None:
            reply_map = {
                "half": "半开了。",
                "close": "夹紧了。",
                "open": "松开了。",
                "release": "夹爪已释放，可以直接用手掰动开合。",
            }
            return await _finish_fast(
                {"action": "gripper", "gripper_action": grip_intent, "step_label": clean},
                reply_override=reply_map[grip_intent],
            )

        # 5. Explicit parameterized wait marker ("这里等5秒" / "等待十秒")
        m_wait = _TEACH_WAIT_RE.search(clean)
        if m_wait:
            secs = _parse_zh_or_num_seconds(m_wait.group(1))
            if secs is not None and secs >= 0.3:
                return await _finish_fast(
                    {"action": "add_wait", "wait_sec": secs, "step_label": clean},
                    reply_override=f"记下了，这里等待 {secs:g} 秒。",
                )

        # 5.5 Explicit L2 visual anchor snapshot ("记录锚点" / "记个锚点" / "记住这个位置")
        if any(p in low or p in compact for p in _TEACH_ANCHOR_PHRASES):
            return await _finish_fast(
                {"action": "mark_anchor", "step_label": clean},
                reply_override="好的，已记录这里的视觉锚点，继续示范抓取或按键即可。",
            )

        # 6. Status question falls through to foreground read-only handling
        if any(k in low for k in ("状态", "几帧", "进度", "多久", "status")):
            return None

        # 7. Concise step narration ("现在拿杯子", "这一步按按钮", "端出来") -> attach semantic annotation + keyframe
        if 2 <= len(clean) <= 28 and not clean.endswith(("?", "？", "吗")):
            return await _finish_fast(
                {"action": "mark_step", "step_label": clean},
                reply_override=f"记下了：{clean}。",
            )
        return None

    # --- Main Unified Turn Processing (AgentChannelTarget compatible) ---

    async def handle_turn(
        self,
        text: str,
        *,
        session_id: str = "default",
        channel: str = "web",
        utterance_id: str | None = None,
        doa_deg: int | None = None,
        auto_confirm: bool = False,
        wait_for_completion: bool = False,
        system_event: dict[str, Any] | None = None,
        on_event: StreamEventCallback | None = None,
        on_reply_delta: Callable[[str], Any] | None = None,
    ) -> AgentTurnResult:
        """Process a user instruction (or system wakeup event) through ContextBuilder + active Harness."""
        t0 = time.monotonic()
        clean = text.strip()
        low = clean.lower()

        async def _emit(ev: AgentStreamEvent) -> None:
            if on_event is not None:
                res = on_event(ev)
                if inspect.isawaitable(res):
                    await res
            if ev.event_type == "text_delta" and ev.text and on_reply_delta is not None:
                res2 = on_reply_delta(ev.text)
                if inspect.isawaitable(res2):
                    await res2

        if clean and system_event is None:
            self._conversations.add_turn(
                session_id,
                ConversationTurn(role="user", text=clean, modality=channel),
            )

        # 1. Highest-priority local bypass: Emergency Stop & Soft Stop (NEVER wait for LLM!)
        pending = self._conversations.get_pending(session_id)
        teaching_snap = await self.get_teaching_status() if system_event is None else {"active": False}
        teach_active = bool(teaching_snap.get("active"))
        drag_snap = (
            await self.get_drag_mode_status()
            if (system_event is None and not teach_active)
            else {"active": False, "paused": False}
        )
        drag_active = bool(drag_snap.get("active"))
        if self._config.local_fast_stop_enabled and system_event is None and clean:
            stop_kind = classify_stop_intent(
                clean,
                pending_confirm=bool(pending and pending.missing_slot == "confirm_task"),
                teach_mode=teach_active or drag_active,
            )
            if stop_kind == "estop":
                await self.interrupt_session(session_id, reason="emergency_stop", include_subagent=True)
                await self.trigger_emergency_stop(source=f"{channel}_stop", reason=f"用户急停指令: {clean}")
                self._conversations.set_pending(session_id, None)
                reply = "已立即触发紧急停止并锁定运动，请现场检查安全后由人工复位。"
                await _emit(AgentStreamEvent(event_type="text_delta", harness_id="local_safety", session_id=session_id, text=reply))
                return self._finalize_turn(
                    session_id=session_id,
                    channel=channel,
                    user_text=clean,
                    harness_id="local_safety",
                    reply=reply,
                    control_mode="local_stop",
                    intent={"intent_type": "STOP_CANCEL", "route_source": "local_estop"},
                    started_mono=t0,
                )

            if stop_kind == "soft_stop":
                if teach_active:
                    # During kinesthetic teaching, standalone "停/别动" safely locks current pose instead of discarding
                    pause_res = await self.invoke_teaching_action({"action": "pause"}, session_id=session_id)
                    reply = str(
                        pause_res.get("message")
                        or "已帮你先锁住当前位置，说「继续」可恢复拖动，或说「教完了」保存技能。"
                    )
                    await _emit(AgentStreamEvent(event_type="text_delta", harness_id="local_safety", session_id=session_id, text=reply))
                    return self._finalize_turn(
                        session_id=session_id,
                        channel=channel,
                        user_text=clean,
                        harness_id="local_safety",
                        reply=reply,
                        control_mode="teaching",
                        intent={"intent_type": "TEACHING_PAUSE", "route_source": "local_teach_pause"},
                        started_mono=t0,
                    )
                if drag_active:
                    pause_res = await self.invoke_drag_mode_action({"action": "pause"}, session_id=session_id)
                    reply = str(
                        pause_res.get("message")
                        or "已原地锁稳当前姿态，说「继续拖拽」恢复零重力，或「退出拖拽模式」恢复正常控制。"
                    )
                    await _emit(AgentStreamEvent(event_type="text_delta", harness_id="local_safety", session_id=session_id, text=reply))
                    return self._finalize_turn(
                        session_id=session_id,
                        channel=channel,
                        user_text=clean,
                        harness_id="local_safety",
                        reply=reply,
                        control_mode="drag_mode",
                        intent={"intent_type": "DRAG_PAUSE", "route_source": "local_drag_pause"},
                        started_mono=t0,
                    )
                sub_res = await self.subagents.cancel(
                    reason=f"用户指令中断: {clean}",
                    stop_robot=False,
                )
                await self.interrupt_session(session_id, reason="user_soft_stop", include_subagent=False)
                self._conversations.set_pending(session_id, None)
                stop_res = await self.trigger_local_soft_stop(reason=f"用户指令中断: {clean}")
                stopped_ids = stop_res.get("stopped_task_ids") or []
                stopped_tasks = stop_res.get("stopped_tasks") or []
                cancelled_sub = bool(sub_res.get("cancelled"))
                if stopped_ids:
                    reply = f"已停止当前 {len(stopped_ids)} 个运行中的任务并完成停稳确认。"
                elif cancelled_sub:
                    reply = "已中止当前后台执行任务并完成停稳确认。"
                else:
                    reply = "当前没有正在执行的任务，机械臂处于待机状态。"
                await _emit(AgentStreamEvent(event_type="text_delta", harness_id="local_safety", session_id=session_id, text=reply))
                return self._finalize_turn(
                    session_id=session_id,
                    channel=channel,
                    user_text=clean,
                    harness_id="local_safety",
                    reply=reply,
                    control_mode="local_stop",
                    task_id=stopped_ids[0] if stopped_ids else None,
                    task=stopped_tasks[0] if stopped_tasks else None,
                    subagent_job_id=sub_res.get("job_id") if cancelled_sub else None,
                    subagent=sub_res.get("job") if cancelled_sub else None,
                    intent={"intent_type": "STOP_CANCEL", "route_source": "local_soft_stop"},
                    started_mono=t0,
                )

        # 1.5 Active kinesthetic teaching fast-path (tool placeholders / landmarks / gripper / wait / finish / cancel)
        if teach_active and system_event is None and clean:
            fast_teach = await self._try_handle_active_teaching_turn(
                clean,
                session_id=session_id,
                channel=channel,
                teaching_snap=teaching_snap,
                started_mono=t0,
                emit_fn=_emit,
            )
            if fast_teach is not None:
                return fast_teach

        # 1.55 Spatial landmark marking / stage_approach / waypoint teaching entry (works in drag_mode or idle)
        if not teach_active and system_event is None and clean:
            fast_lm = await self._try_handle_landmark_or_waypoint_turn(
                clean,
                session_id=session_id,
                channel=channel,
                teach_active=False,
                started_mono=t0,
                emit_fn=_emit,
            )
            if fast_lm is not None:
                return fast_lm

        # 1.6 Unlimited free-drag / zero-gravity mode fast-path (enter / pause / resume / exit)
        if not teach_active and system_event is None and clean:
            fast_drag = await self._try_handle_drag_mode_turn(
                clean,
                session_id=session_id,
                channel=channel,
                drag_snap=drag_snap,
                started_mono=t0,
                emit_fn=_emit,
            )
            if fast_drag is not None:
                return fast_drag

        # 2. Fast confirmation resolution for pending high-risk task
        if pending is not None and pending.missing_slot == "confirm_task" and pending.task_id and system_event is None:
            approved: bool | None = None
            if any(k in low for k in _CONFIRM_YES):
                approved = True
            elif any(k in low for k in _CONFIRM_NO):
                approved = False
            if approved is not None:
                self._conversations.set_pending(session_id, None)
                task_dump = await self._confirm_pending_task(
                    pending.task_id, approved=approved, wait_for_completion=wait_for_completion
                )
                goal = str((task_dump or {}).get("goal") or pending.original_text)
                reply = (
                    f"已确认并完成任务：{goal}。"
                    if approved and (task_dump or {}).get("state") == TaskState.SUCCEEDED.value
                    else (
                        f"已确认并开始执行任务：{goal}。"
                        if approved
                        else f"已取消该高风险任务：{goal}。"
                    )
                )
                await _emit(AgentStreamEvent(event_type="text_delta", harness_id=self._config.active_harness, session_id=session_id, text=reply))
                return self._finalize_turn(
                    session_id=session_id,
                    channel=channel,
                    user_text=clean,
                    harness_id=self._config.active_harness,
                    reply=reply,
                    control_mode="confirmation",
                    task_id=pending.task_id,
                    task=task_dump,
                    intent={"intent_type": "CONFIRMATION_REPLY", "confirmed": approved},
                    started_mono=t0,
                )

        # 3. Serialize per-session foreground turns with generation fencing & active preemption
        my_gen = self._session_generations[session_id] + 1
        self._session_generations[session_id] = my_gen
        sess_lock = self._session_locks[session_id]
        if sess_lock.locked():
            # Actively interrupt a stalled previous foreground turn (never killing background Subagent!)
            for hid in {self._config.active_harness, "pydantic_ai"}:
                adp = self.registry.get(hid)
                if adp is not None:
                    with contextlib.suppress(Exception):
                        await adp.interrupt(session_id)

        async with sess_lock:
            if self._session_generations[session_id] != my_gen:
                return AgentTurnResult(
                    session_id=session_id,
                    harness_id=self._config.active_harness,
                    reply="",
                    trace={"superseded": True},
                )

            if not self._active_mcp_token:
                await self._acquire_lease_for_active_harness(reason="turn_bootstrap")

            use_dual = bool(
                self._config.dual_loop_enabled
                and system_event is None
                and self.registry.get("pydantic_ai") is not None
            )

            if use_dual:
                harness_id = "pydantic_ai"
                adapter = self.registry.get("pydantic_ai")
                assert adapter is not None
                profile = self._get_profile("pydantic_ai")
                fg_tracker: dict[str, Any] = {}
                fg_toolset = ForegroundSubagentToolset(
                    self.subagents,
                    parent_session_id=session_id,
                    channel=channel,
                    utterance_id=utterance_id,
                    doa_deg=doa_deg,
                    auto_confirm=auto_confirm,
                    wait_for_completion=wait_for_completion,
                    tracker=fg_tracker,
                )
                fg_teach_toolset = ForegroundTeachToolset(
                    self,
                    session_id=session_id,
                    tracker=fg_tracker,
                )
                context: AgentContextBundle = await self._context_builder.build(
                    session_id=session_id,
                    user_text=clean,
                    channel=channel,
                    utterance_id=utterance_id,
                    doa_deg=doa_deg,
                    system_event=system_event,
                    loaded_skills=self._loaded_skills_by_session.get(session_id, []),
                    exclude_latest_user_turn=True,
                    role="foreground",
                    subagent_snapshot=self.subagents.context_snapshot(),
                    allowed_tool_names=FOREGROUND_READONLY_MCP_TOOLS,
                )
                stream_iter = adapter.stream_turn(
                    session_id=session_id,
                    context=context,
                    profile=profile,
                    mcp_url=self.current_mcp_url(),
                    mcp_token=self._active_mcp_token,
                    wait_for_completion=wait_for_completion,
                    auto_confirm=auto_confirm,
                    max_steps=self._config.foreground_max_steps,
                    timeout_sec=self._config.foreground_timeout_sec,
                    allowed_tools=FOREGROUND_READONLY_MCP_TOOLS,
                    extra_toolsets=[fg_toolset, fg_teach_toolset],
                    capability_preference="chat",
                    model_override=self._config.foreground_model,
                )
            else:
                fg_tracker = {}
                harness_id = self._config.active_harness
                adapter = self.registry.get(harness_id)
                if adapter is None:
                    raise RuntimeError(f"Active harness '{harness_id}' is not registered.")
                profile = self._get_profile(harness_id)

                # Build fresh 6-section AgentContextBundle
                context = await self._context_builder.build(
                    session_id=session_id,
                    user_text=clean,
                    channel=channel,
                    utterance_id=utterance_id,
                    doa_deg=doa_deg,
                    system_event=system_event,
                    loaded_skills=self._loaded_skills_by_session.get(session_id, []),
                    exclude_latest_user_turn=True,
                )
                stream_iter = adapter.stream_turn(
                    session_id=session_id,
                    context=context,
                    profile=profile,
                    mcp_url=self.current_mcp_url(),
                    mcp_token=self._active_mcp_token,
                    wait_for_completion=wait_for_completion,
                    auto_confirm=auto_confirm,
                    max_steps=self._config.subagent_default_max_steps,
                    timeout_sec=profile.timeout_sec,
                    capability_preference="planning",
                )

            reply_parts: list[str] = []
            reply_streamed = False
            tool_calls: list[dict[str, Any]] = []
            last_task_id: str | None = None
            subagent_job_id: str | None = None
            subagent_dump: dict[str, Any] | None = None
            needs_confirmation = False
            confirmation_prompt = ""
            needs_clarification = False
            control_mode = "chat"
            adapter_meta: dict[str, Any] = {}
            first_token_ms: float | None = None

            async for ev in stream_iter:
                if self._session_generations[session_id] != my_gen:
                    break

                if ev.event_type == "text_delta" and ev.text:
                    if first_token_ms is None:
                        first_token_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    reply_parts.append(ev.text)
                    reply_streamed = True
                elif ev.event_type == "tool_call":
                    tool_calls.append(
                        {
                            "tool_call_id": ev.tool_call_id,
                            "tool_name": ev.tool_name,
                            "args": ev.tool_args,
                            "result": None,
                        }
                    )
                    if ev.tool_name == "subagent_control":
                        control_mode = "subagent"
                    elif ev.tool_name in ("teach_control", "teach_skill"):
                        control_mode = "teaching"
                    elif ev.tool_name == "drag_mode":
                        control_mode = "drag_mode"
                    elif ev.tool_name == "plan_execute" or (
                        ev.tool_name == "skill_manage"
                        and str((ev.tool_args or {}).get("action") or "") == "run_workflow"
                    ):
                        control_mode = "plan_and_execute"
                    elif control_mode == "chat":
                        control_mode = "direct_tool"
                elif ev.event_type == "tool_result":
                    res_dict = ev.tool_result or {}
                    matched_tc: dict[str, Any] | None = None
                    for tc in reversed(tool_calls):
                        if (ev.tool_call_id and tc["tool_call_id"] == ev.tool_call_id) or tc["result"] is None:
                            tc["result"] = res_dict
                            matched_tc = tc
                            break
                    if (
                        ev.tool_name == "skill_manage"
                        and str(((matched_tc or {}).get("args") or {}).get("action") or "") == "load"
                        and res_dict.get("ok")
                    ):
                        sname = str((res_dict.get("data") or {}).get("name") or "")
                        if sname and sname not in self._loaded_skills_by_session[session_id]:
                            self._loaded_skills_by_session[session_id].append(sname)
                    if res_dict.get("task_id"):
                        last_task_id = str(res_dict["task_id"])
                    if res_dict.get("status") == "awaiting_confirmation":
                        needs_confirmation = True
                        confirmation_prompt = str(
                            res_dict.get("confirmation_prompt") or res_dict.get("message") or ""
                        )
                elif ev.event_type == "turn_complete":
                    adapter_meta = dict(ev.metadata or {})
                    if ev.text and not reply_parts:
                        reply_parts.append(ev.text)
                elif ev.event_type == "error":
                    if ev.text:
                        reply_parts.append(ev.text)
                    adapter_meta = dict(ev.metadata or {})

                await _emit(ev)

            # Merge Layer-2 Subagent job status (awaiting completion ONLY when wait_for_completion=True)
            dispatched_job_id = fg_tracker.get("dispatched_job_id")
            if dispatched_job_id:
                subagent_job_id = str(dispatched_job_id)
                job = (
                    await self.subagents.wait_for_job(subagent_job_id)
                    if wait_for_completion
                    else self.subagents.get_job(subagent_job_id)
                )
                if job is not None:
                    subagent_dump = job.model_dump()
                    if job.active_robot_task_id:
                        last_task_id = job.active_robot_task_id
                    if wait_for_completion or (job.is_terminal() and self.is_worker_simulation_mode()):
                        if job.steps:
                            for st in job.steps:
                                tool_calls.append(
                                    {
                                        "tool_call_id": st.tool_call_id,
                                        "tool_name": st.tool_name,
                                        "args": st.args,
                                        "result": st.result,
                                    }
                                )
                        if job.control_mode:
                            control_mode = job.control_mode
                        if job.adapter_meta:
                            adapter_meta = dict(job.adapter_meta)
                        if job.needs_confirmation and not auto_confirm:
                            needs_confirmation = True
                            confirmation_prompt = job.confirmation_prompt or confirmation_prompt
                        if job.needs_clarification:
                            needs_clarification = True
                        if job.final_summary and (wait_for_completion or job.needs_confirmation or job.needs_clarification):
                            reply_parts = [job.final_summary]

            # Auto-confirm handling (for automated tests / --auto-confirm)
            if needs_confirmation and auto_confirm and last_task_id:
                needs_confirmation = False
                await self._confirm_pending_task(
                    last_task_id, approved=True, wait_for_completion=wait_for_completion
                )

            # Fetch authoritative task snapshot (and wait if caller requested wait_for_completion)
            task_dump: dict[str, Any] | None = None
            if last_task_id:
                task_dump = await self._fetch_task_snapshot(
                    last_task_id, wait_for_completion=wait_for_completion and not needs_confirmation
                )
                if task_dump and task_dump.get("state") == TaskState.AWAITING_CONFIRM.value and not auto_confirm:
                    needs_confirmation = True
                    confirmation_prompt = str(task_dump.get("confirmation_prompt") or confirmation_prompt)

            # Manage pending confirmation / clarification session state
            reply = "".join(reply_parts).strip()
            if needs_confirmation and last_task_id:
                self._conversations.set_pending(
                    session_id,
                    PendingClarification(
                        original_text=clean,
                        missing_slot="confirm_task",
                        task_id=last_task_id,
                    ),
                )
                if not reply:
                    reply = confirmation_prompt or "该操作包含高风险步骤，请回复“确认”继续或“取消”中止。"
            elif "哪件物品" in reply and not last_task_id:
                needs_clarification = True
                self._conversations.set_pending(
                    session_id,
                    PendingClarification(
                        original_text=clean,
                        missing_slot="target_object",
                        partial_intent={},
                    ),
                )
            elif (
                not last_task_id
                and not subagent_job_id
                and control_mode != "teaching"
                and ("教我" in reply or "示教" in reply)
                and any(k in reply for k in ("不会", "还没学", "没有学", "暂不支持"))
            ):
                self._conversations.set_pending(
                    session_id,
                    PendingClarification(
                        original_text=clean,
                        missing_slot="teach_offer",
                        partial_intent={"goal": _infer_teach_goal_from_utterance(clean)},
                    ),
                )
            else:
                self._conversations.set_pending(session_id, None)

            if not reply and task_dump is not None:
                reply = f"任务“{task_dump.get('goal', clean)}”状态：{task_dump.get('state')}。"
            elif not reply:
                reply = f"已收到：{clean}"

            return self._finalize_turn(
                session_id=session_id,
                channel=channel,
                user_text=clean,
                harness_id=harness_id,
                reply=reply,
                reply_streamed=reply_streamed,
                control_mode=control_mode,
                tool_calls=tool_calls,
                task_id=last_task_id,
                task=task_dump,
                subagent_job_id=subagent_job_id,
                subagent=subagent_dump,
                needs_confirmation=needs_confirmation,
                needs_clarification=needs_clarification,
                context_snapshot_id=context.snapshot_id,
                adapter_meta=adapter_meta,
                first_token_ms=first_token_ms,
                started_mono=t0,
            )

    async def _confirm_pending_task(
        self, task_id: str, *, approved: bool, wait_for_completion: bool
    ) -> dict[str, Any] | None:
        if self._robot_runtime is not None:
            rec = await self._robot_runtime.executor.confirm_task(task_id, approved=approved)
            if approved and wait_for_completion:
                rec = await self._robot_runtime.executor.wait_for_task(task_id)
            return rec.model_dump()
        if self._mcp_client is not None:
            await self._mcp_client.call_tool(
                "task_control", {"action": "confirm", "task_id": task_id, "approved": approved}
            )
            return await self._fetch_task_snapshot(task_id, wait_for_completion=approved and wait_for_completion)
        return None

    async def _fetch_task_snapshot(
        self, task_id: str, *, wait_for_completion: bool
    ) -> dict[str, Any] | None:
        if self._robot_runtime is not None:
            rec = self._robot_runtime.executor.get_task(task_id)
            if rec is None:
                return None
            if wait_for_completion and rec.state not in (
                TaskState.SUCCEEDED,
                TaskState.FAILED,
                TaskState.CANCELLED,
                TaskState.PREEMPTED_BY_SAFETY,
                TaskState.AWAITING_CONFIRM,
            ):
                rec = await self._robot_runtime.executor.wait_for_task(task_id)
            return rec.model_dump()
        if self._mcp_client is not None:
            deadline = time.monotonic() + 30.0
            while True:
                res = await self._mcp_client.call_tool(
                    "task_control", {"action": "status", "task_id": task_id}
                )
                data = res.get("data") if isinstance(res.get("data"), dict) else None
                if not data or not wait_for_completion:
                    return data
                if data.get("state") in (
                    "SUCCEEDED",
                    "FAILED",
                    "CANCELLED",
                    "PREEMPTED_BY_SAFETY",
                    "AWAITING_CONFIRM",
                ):
                    return data
                if time.monotonic() >= deadline:
                    return data
                await asyncio.sleep(0.05)
        return None

    def _finalize_turn(
        self,
        *,
        session_id: str,
        channel: str,
        user_text: str,
        harness_id: str,
        reply: str,
        control_mode: str,
        started_mono: float,
        reply_streamed: bool = False,
        tool_calls: list[dict[str, Any]] | None = None,
        task_id: str | None = None,
        task: dict[str, Any] | None = None,
        subagent_job_id: str | None = None,
        subagent: dict[str, Any] | None = None,
        needs_confirmation: bool = False,
        needs_clarification: bool = False,
        context_snapshot_id: str = "",
        intent: dict[str, Any] | None = None,
        adapter_meta: dict[str, Any] | None = None,
        first_token_ms: float | None = None,
    ) -> AgentTurnResult:
        total_ms = round((time.monotonic() - started_mono) * 1000.0, 2)
        latencies: dict[str, Any] = {"total_ms": total_ms}
        if first_token_ms is not None:
            latencies["llm_first_token_ms"] = first_token_ms
        meta = adapter_meta or {}
        trace: dict[str, Any] = {
            "timestamp": time.time(),
            "user_text": user_text,
            "modality": channel,
            "harness_id": harness_id,
            "control_mode": control_mode,
            "context_snapshot_id": context_snapshot_id,
            "tool_calls": tool_calls or [],
            "task_id": task_id,
            "subagent_job_id": subagent_job_id,
            "reply": reply,
            "adapter_meta": meta,
            "latencies_ms": latencies,
            "intent": intent or {"intent_type": control_mode.upper(), "route_source": harness_id},
        }
        if meta.get("provider_id"):
            trace["planning"] = {
                "provider_id": meta["provider_id"],
                "model": meta.get("model", ""),
                "fallback_used": bool(meta.get("fallback_used", False)),
            }
        self._conversations.add_turn(
            session_id,
            ConversationTurn(
                role="assistant",
                text=reply,
                modality=channel,
                intent_type=control_mode.upper(),
                task_id=task_id,
            ),
        )
        self._conversations.add_trace(session_id, trace)
        return AgentTurnResult(
            session_id=session_id,
            harness_id=harness_id,
            reply=reply,
            reply_streamed=reply_streamed,
            control_mode=control_mode,
            tool_calls=tool_calls or [],
            task_id=task_id,
            task=task,
            subagent_job_id=subagent_job_id,
            subagent=subagent,
            needs_confirmation=needs_confirmation,
            needs_clarification=needs_clarification,
            context_snapshot_id=context_snapshot_id,
            intent=trace["intent"],
            trace=trace,
        )

    # --- Whitelisted EventWakeupDispatcher (Anti-Storm) ---

    async def _on_local_event(self, event: Event) -> None:
        await self._maybe_wakeup_on_event(event.topic, event.payload)

    async def _remote_event_wakeup_loop(self) -> None:
        assert self._mcp_client is not None
        while True:
            try:
                async for evt in self._mcp_client.stream_events():
                    await self._maybe_wakeup_on_event(
                        str(evt.get("topic") or ""),
                        dict(evt.get("payload") or {}),
                    )
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.debug("Remote event stream disconnected (%s); retrying in 2s", exc)
                await asyncio.sleep(2.0)

    async def _maybe_wakeup_on_event(self, topic: str, payload: dict[str, Any]) -> None:
        should_wake = (
            (topic == "task.replan_required" and self._config.wakeup_on_replan)
            or (topic == "task.failed" and self._config.wakeup_on_task_failure)
        )
        if not should_wake:
            return
        if self._config.active_harness == "external_mcp" and not self._get_profile("external_mcp").endpoint:
            return
        # If TaskExecutor already has an inline sync replan_callback running, don't double-replan
        if topic == "task.replan_required" and self._robot_runtime is not None:
            if getattr(self._robot_runtime.executor, "_replan_callback", None) is not None:
                return

        session_id = str(payload.get("session_id") or "default")
        asyncio.create_task(
            self.handle_turn(
                f"系统事件通知：{topic}（task_id={payload.get('task_id')}，原因={payload.get('reason') or payload.get('failure_reason')}），请结合最新状态决定是否修订剩余计划或向用户说明。",
                session_id=session_id,
                channel="system",
                system_event={"topic": topic, **payload},
            ),
            name=f"gateway-wakeup-{topic}",
        )

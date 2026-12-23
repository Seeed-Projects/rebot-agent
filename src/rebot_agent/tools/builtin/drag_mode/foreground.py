from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from pydantic_ai import RunContext
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool
from pydantic_core import SchemaValidator

if TYPE_CHECKING:
    from rebot_agent.agent.gateway import AgentGateway

logger = logging.getLogger("rebot_agent.agent.subagent")

_PASSTHROUGH_VALIDATOR = SchemaValidator({"type": "any"})

public_name = "drag_mode"


class Toolset(AbstractToolset[Any]):
    """Scoped teaching toolset injected ONLY into Layer-1 Foreground Agent (`PydanticAIAdapter`).

    Permits synchronous start/control/finish of kinesthetic gravity-compensation teaching
    (which locks out autonomous motion via `SafetySupervisor.enter_teach_mode`), without
    ever exposing arbitrary arm motion write tools to Layer 1.
    """

    def __init__(
        self, gateway: AgentGateway, *, session_id: str, tracker: dict[str, Any] | None = None
    ) -> None:
        self._gateway = gateway
        self._session_id = session_id
        self._tracker = tracker if tracker is not None else {}

    @property
    def id(self) -> str:
        return "rebot-foreground-drag_mode"

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        drag_schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "enter",
                        "exit",
                        "pause",
                        "resume",
                        "set_payload",
                        "weigh_payload",
                        "clear_payload",
                        "release_gripper",
                        "status",
                    ],
                    "description": (
                        "自由拖拽/零重力模式（无超时限制，不录制技能，支持带重物补偿）："
                        "enter（进入零重力自由拖拽；带重物时传 payload_kg 或 auto_weigh=true，自动保持夹爪夹紧）| "
                        "exit（安全退出并清零负载补偿）| pause（原地锁稳暂停）| resume（恢复零重力拖拽）| "
                        "weigh_payload（松手 0.5s 自动称重并补偿）| set_payload（手动设 payload_kg 负载）| "
                        "clear_payload（清零负载补偿）| release_gripper（仅释放夹爪为无阻力手掰态，非电动张开；"
                        "电动打开/张开/关闭夹爪应使用 gripper_control）| status（查状态）。"
                    ),
                },
                "park_first": {
                    "type": "boolean",
                    "default": True,
                    "description": "[enter] 进入前是否先回停靠位 park（默认 true）。",
                },
                "payload_kg": {
                    "type": "number",
                    "description": "[enter/set_payload] 夹爪所携重物重量（kg，0.0~1.20，保守防上飘补偿，松爪自动清零）。",
                },
                "auto_weigh": {
                    "type": "boolean",
                    "default": False,
                    "description": "[enter] 是否启用 0.5s 静止自动称重补偿重物。",
                },
                "keep_gripper_locked": {
                    "type": "boolean",
                    "description": "[enter] 是否保持夹爪夹紧防掉重物（夹持物体或带负载时默认 true）。",
                },
                "kp": {"type": "number", "description": "[enter] 可选柔顺刚度 kp。"},
                "kd": {"type": "number", "description": "[enter] 可选柔顺阻尼 kd。"},
            },
            "required": ["action"],
        }
        tool_def = ToolDefinition(
            name="drag_mode",
            description=(
                "控制机械臂进入、暂停、恢复或退出自由拖拽/零重力模式（MIT 重力补偿），"
                "无超时时间限制且不录制技能。当用户只想手动拖动/摆姿或开启零重力模式（而非录制示教技能）时调用。"
            ),
            parameters_json_schema=drag_schema,
        )
        return {
            public_name: ToolsetTool(
                toolset=self, tool_def=tool_def, max_retries=0, args_validator=_PASSTHROUGH_VALIDATOR
            )
        }

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
    ) -> Any:
        payload = dict(tool_args or {})
        res = await self._gateway.invoke_drag_mode_action(payload, session_id=self._session_id)
        self._tracker["drag_mode_action"] = str(payload.get("action") or "status")
        self._tracker["drag_mode_result"] = res
        return res

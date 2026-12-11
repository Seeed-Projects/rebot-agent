"""ContextBuilder: assembles the explicit 6-section AgentContextBundle for every Agent turn.

Sections:
1. System Prompt   — identity, responsibilities, behavioral & safety rules
2. Tool Definitions — capabilities, parameters, execution modes & usage conditions
3. Robot State     — arm pose, gripper, safety state, device/sensor health, locks & lease
4. World State     — desk zones, perceived objects with freshness, obstacles, human & DoA
5. Task Context    — active/recent tasks, completed/failed steps, verification feedback & loaded skills
6. User Instruction — current instruction (or wakeup event) & bounded conversation history
"""

from __future__ import annotations

from typing import Any

from rebot_agent.context.models import AgentContextBundle
from rebot_agent.context.prompts import build_system_prompt, build_tool_usage_guide
from rebot_agent.context.state_source import RobotStateSource
from rebot_agent.core.config import ContextConfig
from rebot_agent.intent.conversation import ConversationManager


class ContextBuilder:
    """Stateless-per-turn 6-section context assembler decoupled from specific Agent Harnesses."""

    def __init__(
        self,
        state_source: RobotStateSource,
        conversations: ConversationManager,
        config: ContextConfig | None = None,
    ) -> None:
        self._state_source = state_source
        self._conversations = conversations
        self._config = config or ContextConfig()

    def update_config(self, config: ContextConfig) -> None:
        self._config = config.model_copy(deep=True)

    async def build(
        self,
        *,
        session_id: str,
        user_text: str,
        channel: str = "web",
        utterance_id: str | None = None,
        doa_deg: int | None = None,
        system_event: dict[str, Any] | None = None,
        loaded_skills: list[str] | None = None,
        exclude_latest_user_turn: bool = True,
    ) -> AgentContextBundle:
        """Assemble a complete, timestamped 6-section AgentContextBundle."""
        inputs = await self._state_source.fetch_context_inputs(
            include_disabled_tools=self._config.include_disabled_tools,
            include_safety_sim_tools=self._config.include_safety_sim_tools,
            max_recent_tasks=self._config.max_recent_tasks,
            max_recent_receipts=self._config.max_recent_receipts,
            memory_query=user_text,
        )

        # 1. System Prompt
        system_prompt = build_system_prompt(
            channel=channel,
            custom_override=self._config.system_prompt_override,
        )

        # 2. Tool Definitions (hardware-aware)
        tool_defs: list[dict[str, Any]] = list(inputs.get("tool_definitions") or [])
        unavailable_tools: list[dict[str, Any]] = list(inputs.get("unavailable_tools") or [])
        tool_guide = build_tool_usage_guide(tool_defs, unavailable_tools)

        # 3 & 4. Robot State & World State
        robot_state: dict[str, Any] = dict(inputs.get("robot_state") or {})
        world_state: dict[str, Any] = dict(inputs.get("world_state") or {})

        # 5. Task Context
        task_context: dict[str, Any] = dict(inputs.get("task_context") or {})
        task_context["loaded_skills"] = list(loaded_skills or [])

        # 6. User Instruction + bounded history
        raw_history = self._conversations.get_history(
            session_id, limit=self._config.max_history_turns + 1
        )
        if (
            exclude_latest_user_turn
            and raw_history
            and raw_history[-1].role == "user"
            and raw_history[-1].text == user_text
        ):
            raw_history = raw_history[:-1]
        history_items = [
            {
                "role": t.role,
                "text": t.text,
                "modality": t.modality,
                "task_id": t.task_id,
                "timestamp": t.timestamp,
            }
            for t in raw_history[-self._config.max_history_turns :]
        ]
        pending = self._conversations.get_pending(session_id)
        user_instruction: dict[str, Any] = {
            "text": user_text,
            "channel": channel,
            "utterance_id": utterance_id,
            "doa_deg": doa_deg,
            "system_event": system_event,
            "pending_state": pending.model_dump() if pending is not None else None,
            "history": history_items,
        }

        return AgentContextBundle(
            channel=channel,
            session_id=session_id,
            system_prompt=system_prompt,
            tool_definitions=tool_defs,
            unavailable_tools=unavailable_tools,
            tool_usage_guide=tool_guide,
            robot_state=robot_state,
            world_state=world_state,
            task_context=task_context,
            user_instruction=user_instruction,
            skill_catalog=list(inputs.get("skill_catalog") or []),
            persistent_memory=dict(inputs.get("persistent_memory") or {}),
        )

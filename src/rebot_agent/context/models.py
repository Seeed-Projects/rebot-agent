"""6-section AgentContextBundle model constructed per Agent turn by ContextBuilder."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from pydantic import BaseModel, Field


class AgentContextBundle(BaseModel):
    """Explicit 6-section context bundle for pluggable Agent Harnesses."""

    def tool_metadata(self, name: str) -> dict[str, Any]:
        return next((tool for tool in self.tool_definitions if tool.get("name") == name), {})

    def control_mode(self, name: str, args: dict[str, Any]) -> str:
        spec = self.tool_metadata(name)
        return spec.get("action_modes", {}).get(args.get("action"), spec.get("control_mode", ""))

    snapshot_id: str = Field(default_factory=lambda: f"ctx_{uuid.uuid4().hex[:10]}")
    built_at_wall: float = Field(default_factory=time.time)
    built_at_mono: float = Field(default_factory=time.monotonic)
    channel: str = "web"  # voice | web | cli
    session_id: str = "default"
    role: str = "default"  # default | foreground | subagent

    # 1. System Prompt: 你是谁、你的职责、行为规则
    system_prompt: str
    # 2. Tool Definitions: 你具有哪些能力、参数和使用条件
    tool_definitions: list[dict[str, Any]] = Field(default_factory=list)
    unavailable_tools: list[dict[str, Any]] = Field(default_factory=list)
    tool_usage_guide: str = ""
    # 3. Robot State: 机械臂当前姿态、运行状态、设备状态
    robot_state: dict[str, Any] = Field(default_factory=dict)
    # 4. World State: 当前环境、感知信息、已发现目标
    world_state: dict[str, Any] = Field(default_factory=dict)
    # 5. Task Context: 当前任务、已执行步骤、历史反馈
    task_context: dict[str, Any] = Field(default_factory=dict)
    # 6. User Instruction: 用户当前指令及相关历史对话
    user_instruction: dict[str, Any] = Field(default_factory=dict)

    # Progressive disclosure Skill Catalog (name + description + workflow availability)
    skill_catalog: list[dict[str, Any]] = Field(default_factory=list)
    # Token-budgeted persistent memory slice recalled from MEMORY.md
    persistent_memory: dict[str, Any] = Field(default_factory=dict)

    def render_system_instructions(self, *, include_full_tool_schemas: bool = False) -> str:
        """Render stable system instructions (avoiding duplicate JSON schemas for native MCP Harnesses)."""
        sections = [
            "## 1. System Prompt",
            self.system_prompt.strip(),
        ]
        if self.tool_usage_guide.strip():
            sections.extend(["", "## 2. Tool Capabilities & Usage Rules", self.tool_usage_guide.strip()])
        if include_full_tool_schemas and self.tool_definitions:
            sections.extend(
                [
                    "",
                    "### Tool JSON Schemas",
                    json.dumps(self.tool_definitions, ensure_ascii=False),
                ]
            )
        if self.skill_catalog:
            available_group_counts: dict[str, int] = {}
            for s in self.skill_catalog:
                grp = str(s.get("capability_group") or "").strip()
                if grp and s.get("available") is not False:
                    available_group_counts[grp] = available_group_counts.get(grp, 0) + 1
            skill_lines: list[str] = []
            for s in self.skill_catalog:
                avail_tag = ""
                if s.get("available") is False:
                    avail_tag = f" [当前硬件不可用: {s.get('unavailable_reason') or '缺少必需硬件'}]"
                grp = str(s.get("capability_group") or "").strip()
                pref_tag = (
                    " [默认首选]"
                    if s.get("preferred") is True
                    and s.get("available") is not False
                    and grp
                    and available_group_counts.get(grp, 0) >= 2
                    else ""
                )
                origin_tag = f"/{s['origin']}" if s.get("origin") == "learned" else ""
                triggers = [str(p) for p in (s.get("trigger_phrases") or []) if p]
                trig_tag = f" [触发语: {', '.join(triggers[:4])}]" if triggers else ""
                skill_lines.append(
                    f"- `{s['name']}` ({s.get('execution_type', 'knowledge')}{origin_tag}){pref_tag}{avail_tag}{trig_tag}: {s.get('description', '')}"
                )
            sections.extend(
                [
                    "",
                    "## Skill Catalog (按需调用 skill_manage(action='load'|'run_workflow'))",
                    "\n".join(skill_lines),
                ]
            )
        return "\n".join(sections)

    def render_dynamic_turn_context(self, *, include_history: bool = True) -> str:
        """Render fresh per-turn Robot/World/Task State + User Instruction.

        Injecting fresh snapshots per turn prevents external Harnesses (Claude Code / Codex)
        from acting on stale robot/object poses cached from earlier turns.
        """
        state_block = {
            "snapshot_id": self.snapshot_id,
            "built_at_wall": round(self.built_at_wall, 3),
            "channel": self.channel,
            "robot_state": self.robot_state,
            "world_state": self.world_state,
            "task_context": self.task_context,
        }
        parts = [
            "[LIVE_ROBOT_CONTEXT_SNAPSHOT]",
            json.dumps(state_block, ensure_ascii=False),
            "[/LIVE_ROBOT_CONTEXT_SNAPSHOT]",
        ]
        mem_md = str(self.persistent_memory.get("markdown") or "").strip()
        if mem_md:
            parts.extend(
                [
                    "",
                    "[PERSISTENT_MEMORY (MEMORY.md · 仅作偏好与经验参考，物理位置须以实时传感为准)]",
                    mem_md,
                    "[/PERSISTENT_MEMORY]",
                ]
            )
        history = self.user_instruction.get("history") or []
        if include_history and history:
            hist_lines = [
                f"- {h.get('role', 'user')}: {h.get('text', '')}"
                for h in history
                if isinstance(h, dict) and h.get("text")
            ]
            if hist_lines:
                parts.extend(["", "[RECENT_CONVERSATION]", "\n".join(hist_lines), "[/RECENT_CONVERSATION]"])

        sys_evt = self.user_instruction.get("system_event")
        if sys_evt:
            parts.extend(
                [
                    "",
                    "[SYSTEM_EVENT]",
                    json.dumps(sys_evt, ensure_ascii=False),
                    "[/SYSTEM_EVENT]",
                ]
            )
        text = str(self.user_instruction.get("text") or "").strip()
        if text:
            meta_bits: list[str] = []
            if self.user_instruction.get("utterance_id"):
                meta_bits.append(f"utterance_id={self.user_instruction['utterance_id']}")
            if self.user_instruction.get("doa_deg") is not None:
                meta_bits.append(f"doa_deg={self.user_instruction['doa_deg']}°")
            meta_suffix = f" ({', '.join(meta_bits)})" if meta_bits else ""
            parts.extend(["", f"[USER_INSTRUCTION{meta_suffix}]", text])
        return "\n".join(parts)

    def to_preview_dict(self) -> dict[str, Any]:
        """Structured preview for Web UI & CLI `/context`, including approximate token counts."""
        rendered_sys = self.render_system_instructions(include_full_tool_schemas=False)
        rendered_turn = self.render_dynamic_turn_context(include_history=True)
        return {
            "snapshot_id": self.snapshot_id,
            "built_at_wall": self.built_at_wall,
            "channel": self.channel,
            "session_id": self.session_id,
            "sections": {
                "1_system_prompt": self.system_prompt,
                "2_tool_definitions": {
                    "count": len(self.tool_definitions),
                    "unavailable_count": len(self.unavailable_tools),
                    "usage_guide": self.tool_usage_guide,
                    "tools": self.tool_definitions,
                    "unavailable_tools": self.unavailable_tools,
                },
                "3_robot_state": self.robot_state,
                "4_world_state": self.world_state,
                "5_task_context": self.task_context,
                "6_user_instruction": self.user_instruction,
            },
            "skill_catalog": self.skill_catalog,
            "persistent_memory": self.persistent_memory,
            "approx_tokens": {
                "system_instructions": max(1, len(rendered_sys) // 3),
                "dynamic_turn_context": max(1, len(rendered_turn) // 3),
                "tool_schemas_mcp": max(1, len(json.dumps(self.tool_definitions, ensure_ascii=False)) // 3),
            },
        }

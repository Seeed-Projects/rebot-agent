"""Optional MCP (Model Context Protocol) tool bridge strictly restricted to non-motion,
information/external services.

Architecture rule: MCP MUST NEVER be used for real-time arm kinematics or safety-critical control.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from rebot_agent.skills.sdk import (
    BaseSkill,
    SafetyLevel,
    SideEffectLevel,
    SkillContext,
    SkillErrorCode,
    SkillManifest,
    SkillResult,
)


class McpToolInput(BaseModel):
    model_config = ConfigDict(extra="allow")


class McpToolOutput(BaseModel):
    model_config = ConfigDict(extra="allow")


class McpReadOnlyToolSkill(BaseSkill[McpToolInput, McpToolOutput]):
    """Exposes an external MCP JSON-RPC tool as a sandboxed READ_ONLY, zero-motion Skill."""

    input_model = McpToolInput
    output_model = McpToolOutput

    def __init__(
        self,
        *,
        server_url: str,
        tool_name: str,
        description: str,
        skill_id: str | None = None,
        input_schema: dict[str, Any] | None = None,
        timeout_sec: float = 8.0,
    ) -> None:
        super().__init__()
        self._server_url = server_url
        self._tool_name = tool_name
        self._schema_override = input_schema
        self._manifest = SkillManifest(
            skill_id=skill_id or f"mcp.{tool_name}",
            name=f"MCP 工具: {tool_name}",
            description=description,
            version="0.1.0",
            category="external",
            required_resources=[],  # Strictly NO hardware motion/gripper resources permitted
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
            timeout_sec=timeout_sec,
            cancellable=True,
            concurrent_allowed=True,
            transport="mcp",
        )

    def build_manifest(self) -> SkillManifest:
        return self._manifest

    def manifest(self) -> SkillManifest:
        m = super().manifest()
        if self._schema_override:
            return m.model_copy(update={"input_schema": self._schema_override})
        return m

    async def execute(self, ctx: SkillContext, params: McpToolInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        self._last_status = "running"
        rpc_req = {
            "jsonrpc": "2.0",
            "id": uuid.uuid4().hex[:8],
            "method": "tools/call",
            "params": {"name": self._tool_name, "arguments": params.model_dump()},
        }
        try:
            async with httpx.AsyncClient(timeout=self._manifest.timeout_sec) as client:
                resp = await client.post(self._server_url, json=rpc_req)
                resp.raise_for_status()
                body = resp.json()
            if "error" in body:
                self._last_status = "error"
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.INTERNAL_ERROR,
                    message=f"MCP error: {body['error']}",
                    started_at=started,
                    finished_at=time.monotonic(),
                )
            self._last_status = "idle"
            return SkillResult(
                ok=True,
                error_code=SkillErrorCode.OK,
                message=f"MCP tool '{self._tool_name}' succeeded.",
                output={"result": body.get("result", {})},
                started_at=started,
                finished_at=time.monotonic(),
            )
        except Exception as exc:
            self._last_status = "error"
            self._last_error = str(exc)
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.INTERNAL_ERROR,
                message=f"MCP transport error: {exc}",
                started_at=started,
                finished_at=time.monotonic(),
            )

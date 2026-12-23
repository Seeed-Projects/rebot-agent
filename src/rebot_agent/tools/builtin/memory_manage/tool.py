"""Unified persistent Markdown memory management tool (`memory_manage` -> MEMORY.md)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.robot_runtime.lease import CallerContext
from rebot_agent.robot_runtime.tools.models import ToolCallResult, ToolExecutionMode, ToolSpec
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import SafetyLevel, SideEffectLevel

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


class MemoryManageInput(BaseModel):
    action: Literal["read", "save", "delete"] = Field(
        default="read",
        description="持久化记忆操作：read（读取/关键词检索）| save（写入/更新去重）| delete（按 ID 或关键词删除）。",
    )
    # read / delete query
    query: str = Field(default="", description="[read / delete] 检索或删除匹配关键词（支持中英文）。")
    category: str = Field(
        default="",
        description="[read / save] 记忆分类：preferences（用户偏好）| workspace（桌面与物品）| lessons（经验教训）| notes（通用备注）。",
    )
    limit: int = Field(default=30, ge=1, le=200, description="[read] 最多返回条数。")
    # save fields
    content: str = Field(
        default="",
        max_length=500,
        description="[save] 要长期记住的简洁事实、偏好或操作教训（严禁保存密钥或瞬时物理坐标）。",
    )
    pinned: bool = Field(default=False, description="[save] 是否置顶固定注入到每轮上下文。")
    memory_id: str | None = Field(default=None, description="[save / delete] 指定已有 memory_id（如 mem-a1b2c3d4）。")


def register(rt: RobotRuntime, registry: ToolRegistry) -> None:
    async def _memory_manage(args: dict[str, Any], caller: CallerContext) -> ToolCallResult:
        action = str(args.get("action") or "read")

        if action == "read":
            query = str(args.get("query") or "")
            category = str(args.get("category") or "")
            limit = int(args.get("limit", 30))
            snap = rt.memory.snapshot()
            entries = rt.memory.search(query=query, category=category, limit=limit)
            return ToolCallResult(
                ok=True,
                status="success",
                message=(
                    f"从 MEMORY.md 读取到 {len(entries)}/{snap.total_entries} 条持久化记忆。"
                    if entries
                    else "当前 MEMORY.md 中暂无匹配的持久化记忆。"
                ),
                data={
                    "path": snap.path,
                    "total_entries": snap.total_entries,
                    "matched_count": len(entries),
                    "entries": [e.model_dump() for e in entries],
                    "raw_markdown": snap.raw_markdown if not query and not category else "",
                },
            )

        if action == "save":
            try:
                res = rt.memory.save_entry(
                    content=str(args.get("content") or ""),
                    category=str(args.get("category") or "preferences"),
                    source=caller.caller_id or "agent",
                    pinned=bool(args.get("pinned", False)),
                    memory_id=args.get("memory_id"),
                )
                action_zh = "更新" if res["action"] == "updated" else "记住"
                return ToolCallResult(
                    ok=True,
                    status="success",
                    message=f"已{action_zh}并持久化到 MEMORY.md：[{res['entry']['memory_id']}] {res['entry']['content']}",
                    data=res,
                )
            except ValueError as exc:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="INVALID_MEMORY",
                    message=str(exc),
                )

        if action == "delete":
            try:
                res = rt.memory.delete_entry(
                    memory_id=str(args.get("memory_id") or ""),
                    query=str(args.get("query") or ""),
                )
                if not res["deleted"]:
                    return ToolCallResult(
                        ok=False,
                        status="not_found",
                        error_code="MEMORY_NOT_FOUND",
                        message="未在 MEMORY.md 中找到要删除的记忆条目。",
                        data=res,
                    )
                return ToolCallResult(
                    ok=True,
                    status="success",
                    message=f"已从 MEMORY.md 删除 {res['removed_count']} 条记忆。",
                    data=res,
                )
            except ValueError as exc:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="INVALID_MEMORY",
                    message=str(exc),
                )

        return ToolCallResult(
            ok=False,
            status="rejected",
            error_code="INVALID_ACTION",
            message=f"Unsupported memory_manage action: {action}",
        )

    registry.register_native(
        ToolSpec(
            foreground_allowed=True,
            stationary_actions=("*",),
            guidance='- `memory_manage(action="read|save|delete", ...)`：长期持久化记忆 `MEMORY.md` 管理',
            read_only_actions=('read',),
            name="memory_manage",
            canonical_id="runtime.memory_manage",
            title="持久化记忆管理 (MEMORY.md)",
            description=(
                "统一管理长期持久化记忆 MEMORY.md：按关键词读取检索 (read)、写入/更新偏好与经验教训 (save)、"
                "删除过时条目 (delete)。严禁写入密钥或瞬时物理坐标。"
            ),
            category="memory",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
        ),
        _memory_manage,
        input_model=MemoryManageInput,
    )

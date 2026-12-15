"""CliChannel: headless interactive REPL & one-shot command control for ReBot Agent.

Allows running & controlling the entire system from the terminal with ZERO Web frontend!
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from rebot_agent.agent.models import AgentStreamEvent, AgentTurnResult
from rebot_agent.channels.base import (
    AgentChannelTarget,
    ChannelKind,
    ChannelMessage,
    HttpGatewayChannelTarget,
    LocalGatewayChannelTarget,
)

CLI_HELP = """可用终端控制命令：
  /harness [id]    查看当前 Harness 或热切换 (pydantic_ai | claude_code | codex | external_mcp)
  /context [text]  预览 6 段式 Context Builder 上下文与估算 Token
  /hardware [cmd]  查看或切换外设装配状态 (/hardware | /hardware disable camera | /hardware enable camera | /hardware probe)
  /memory [cmd]    管理持久化记忆 MEMORY.md (/memory | /memory add <内容> | /memory search <词> | /memory delete <id>)
  /state           查询机械臂与安全状态
  /tools           列出已注册原子工具
  /skills          列出 SKILL.md 技能目录
  /teach [cmd]     控制拖动示教 (/teach | /teach start <目标> | /teach gripper open|close | /teach mark <标注> | /teach wait <秒> | /teach drag <j1..j6> | /teach finish | /teach cancel)
  /tasks           查看近期任务
  /stop            本地软停（零 LLM 延迟停稳确认）
  /estop           触发紧急停止（需人工复位）
  /help            显示此帮助
  /quit            退出终端
直接输入自然语言即可与当前 Agent 交互。"""


class CliChannel:
    """Headless command-line control channel (both single-shot `cmd` and interactive `chat`/`run`)."""

    def __init__(
        self,
        target: AgentChannelTarget,
        *,
        session_id: str = "cli_default",
    ) -> None:
        self._target = target
        self._session_id = session_id

    async def execute_command(
        self,
        text: str,
        *,
        auto_confirm: bool = False,
        wait_for_completion: bool = True,
        stream_to_stdout: bool = True,
    ) -> AgentTurnResult:
        """Execute a single natural-language instruction via the bound Agent target."""
        streamed_any = False

        def _on_event(ev: AgentStreamEvent) -> None:
            nonlocal streamed_any
            if not stream_to_stdout:
                return
            if ev.event_type == "tool_call":
                args_s = json.dumps(ev.tool_args, ensure_ascii=False)
                print(f"\n  [Tool Call] {ev.tool_name}({args_s})", flush=True)
            elif ev.event_type == "tool_result":
                st = ev.tool_result.get("status", "ok")
                tid = ev.tool_result.get("task_id")
                extra = f" task_id={tid}" if tid else ""
                print(f"  [Tool Result] {ev.tool_name or ''} -> {st}{extra}", flush=True)
            elif ev.event_type == "text_delta" and ev.text:
                if not streamed_any:
                    print("ReBot> ", end="", flush=True)
                    streamed_any = True
                print(ev.text, end="", flush=True)

        msg = ChannelMessage(
            channel=ChannelKind.CLI,
            session_id=self._session_id,
            text=text,
            auto_confirm=auto_confirm,
            wait_for_completion=wait_for_completion,
        )
        res = await self._target.submit_turn(msg, on_event=_on_event if stream_to_stdout else None)
        if stream_to_stdout:
            if streamed_any:
                print("", flush=True)
            elif res.reply:
                print(f"ReBot> {res.reply}", flush=True)
        return res

    async def handle_slash_command(self, line: str) -> tuple[bool, str]:
        """Handle local CLI slash commands. Returns `(should_exit, output_text)`."""
        parts = line.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/quit", "/exit", "/q"):
            return True, "再见！"

        if cmd in ("/help", "/?"):
            return False, CLI_HELP

        if cmd == "/stop":
            await self._target.interrupt_session(self._session_id, reason="cli_stop")
            res = await self._target.trigger_local_soft_stop(reason="CLI /stop command")
            ids = res.get("stopped_task_ids") or []
            return False, f"软停完成，已停止任务：{ids}" if ids else "当前无运行任务，机械臂已待机。"

        if cmd == "/estop":
            await self._target.interrupt_session(self._session_id, reason="cli_estop")
            await self._target.trigger_emergency_stop(source="cli_channel", reason=arg or "CLI /estop")
            return False, "已触发紧急停止 (ESTOP_LATCHED)！请检查现场安全后由人工复位。"

        if cmd == "/harness":
            if isinstance(self._target, LocalGatewayChannelTarget):
                gw = self._target.gateway
                if not arg:
                    snap = await gw.status_snapshot()
                    lines = [f"当前活跃 Harness: {snap['active_harness']} (MCP: {snap['mcp_url']})"]
                    for h in snap["harnesses"]:
                        mark = "*" if h["active"] else " "
                        lines.append(
                            f"  {mark} {h['harness_id']:14s} ready={h['health']['ready']} | {h['health']['message']}"
                        )
                    return False, "\n".join(lines)
                res = await gw.switch_harness(arg, reason="cli_switch")
                return False, f"已切换 Harness: {res['previous_harness']} -> {res['active_harness']} (epoch={res['lease_epoch']})"
            if isinstance(self._target, HttpGatewayChannelTarget):
                if not arg:
                    return False, "请指定要切换的 Harness 名称，如：/harness claude_code"
                res = await self._target.switch_harness(arg)
                return False, f"已切换 Harness: {res.get('previous_harness')} -> {res.get('active_harness')} (epoch={res.get('lease_epoch')})"
            return False, "当前目标不支持 Harness 切换。"

        if cmd == "/context":
            preview: dict[str, Any] | None = None
            if isinstance(self._target, LocalGatewayChannelTarget):
                preview = await self._target.gateway.preview_context(
                    session_id=self._session_id, channel="cli", user_text=arg
                )
            elif isinstance(self._target, HttpGatewayChannelTarget):
                preview = await self._target.preview_context(
                    session_id=self._session_id, channel="cli", text=arg
                )
            if preview is None:
                return False, "无法获取 Context 预览。"
            return False, json.dumps(preview, ensure_ascii=False, indent=2)

        if cmd == "/hardware":
            if isinstance(self._target, LocalGatewayChannelTarget):
                rt = getattr(self._target.gateway, "_robot_runtime", None)
                mcp_cli = getattr(self._target.gateway, "_mcp_client", None)
                subparts = arg.split()
                if rt is not None:
                    if not subparts:
                        snap = rt.hardware_profile.refresh_world_snapshot()
                        lines = [snap.summary_text]
                        for pid, p in snap.peripherals.items():
                            lines.append(
                                f"  - {pid:16s} [{p.status:13s}] installed={str(p.installed):5s} "
                                f"caps={','.join(p.capabilities)} {p.reason}"
                            )
                        unavail = rt.tool_registry.list_unavailable_for_hardware()
                        if unavail:
                            lines.append(
                                "  受限工具：" + ", ".join(f"{u['name']}({','.join(u['missing_hardware'])})" for u in unavail)
                            )
                        return False, "\n".join(lines)
                    action = subparts[0].lower()
                    if action == "probe":
                        res = rt.hardware_profile.probe_peripherals(camera_manager=rt.calibration.camera)
                        return False, json.dumps(res, ensure_ascii=False, indent=2)
                    if action in ("enable", "disable") and len(subparts) >= 2:
                        pid = subparts[1]
                        snap = rt.hardware_profile.set_peripheral_installed(pid, action == "enable")
                        return False, f"已更新外设 '{pid}' installed={action == 'enable'}。{snap.summary_text}"
                    if action == "reset":
                        snap = rt.hardware_profile.reset_to_default()
                        return False, f"已恢复默认硬件装配配置。{snap.summary_text}"
                    return False, "用法：/hardware | /hardware enable <id> | /hardware disable <id> | /hardware probe | /hardware reset"
                if mcp_cli is not None:
                    if not subparts:
                        res = await mcp_cli.get_hardware_profile()
                        return False, json.dumps(res, ensure_ascii=False, indent=2)
                    action = subparts[0].lower()
                    if action == "probe":
                        res = await mcp_cli.probe_hardware()
                        return False, json.dumps(res, ensure_ascii=False, indent=2)
                    if action in ("enable", "disable") and len(subparts) >= 2:
                        res = await mcp_cli.update_hardware_profile(
                            [{"peripheral_id": subparts[1], "installed": action == "enable"}]
                        )
                        return False, json.dumps(res, ensure_ascii=False, indent=2)
            return False, "在远程网关模式下请直接向 Agent 询问硬件配置，或连接本机运行时使用 /hardware。"

        if cmd == "/memory":
            if isinstance(self._target, LocalGatewayChannelTarget):
                rt = getattr(self._target.gateway, "_robot_runtime", None)
                mcp_cli = getattr(self._target.gateway, "_mcp_client", None)
                subparts = arg.split(maxsplit=1) if arg else []
                if rt is not None:
                    if not subparts:
                        snap = rt.memory.snapshot()
                        lines = [f"MEMORY.md ({snap.path}) — 共 {snap.total_entries} 条持久化记忆："]
                        for e in snap.entries:
                            pin = "[pin] " if e.pinned else ""
                            lines.append(f"  - [{e.memory_id}] {pin}({e.category}) {e.content}")
                        if not snap.entries:
                            lines.append("  （暂无记忆条目；可用 /memory add <内容> 添加）")
                        return False, "\n".join(lines)
                    action = subparts[0].lower()
                    rest = subparts[1].strip() if len(subparts) > 1 else ""
                    if action == "add" and rest:
                        cat = "preferences"
                        content = rest
                        first_tok = rest.split(maxsplit=1)
                        if len(first_tok) == 2 and first_tok[0].lower() in (
                            "preferences", "workspace", "lessons", "notes", "偏好", "桌面", "经验", "备注"
                        ):
                            cat, content = first_tok[0], first_tok[1]
                        res = rt.memory.save_entry(content, category=cat, source="cli")
                        return False, f"已保存记忆 [{res['entry']['memory_id']}] ({res['entry']['category']}): {res['entry']['content']}"
                    if action == "search" and rest:
                        hits = rt.memory.search(query=rest)
                        if not hits:
                            return False, f"未在 MEMORY.md 中找到匹配 '{rest}' 的记忆。"
                        return False, "\n".join(f"  - [{e.memory_id}] ({e.category}) {e.content}" for e in hits)
                    if action in ("delete", "del", "rm") and rest:
                        res = rt.memory.delete_entry(
                            memory_id=rest if rest.startswith(("mem-", "manual-")) else "",
                            query="" if rest.startswith(("mem-", "manual-")) else rest,
                        )
                        return False, f"已删除 {res['removed_count']} 条记忆。" if res["deleted"] else "未找到匹配记忆。"
                    if action == "clear":
                        rt.memory.clear_all()
                        return False, "已清空 MEMORY.md 并恢复默认模板。"
                    return False, "用法：/memory | /memory add [category] <内容> | /memory search <关键词> | /memory delete <id或关键词> | /memory clear"
                if mcp_cli is not None:
                    if not subparts:
                        res = await mcp_cli.get_memory()
                        return False, json.dumps(res, ensure_ascii=False, indent=2)
                    action = subparts[0].lower()
                    rest = subparts[1].strip() if len(subparts) > 1 else ""
                    if action == "add" and rest:
                        res = await mcp_cli.save_memory(rest)
                        return False, json.dumps(res, ensure_ascii=False, indent=2)
                    if action == "search" and rest:
                        res = await mcp_cli.get_memory(query=rest)
                        return False, json.dumps(res, ensure_ascii=False, indent=2)
                    if action in ("delete", "del", "rm") and rest:
                        res = await mcp_cli.delete_memory(
                            memory_id=rest if rest.startswith(("mem-", "manual-")) else "",
                            query="" if rest.startswith(("mem-", "manual-")) else rest,
                        )
                        return False, json.dumps(res, ensure_ascii=False, indent=2)
                    if action == "clear":
                        res = await mcp_cli.delete_memory(clear_all=True)
                        return False, json.dumps(res, ensure_ascii=False, indent=2)
            return False, "在远程网关模式下请直接向 Agent 说“查看记忆/记住...”来管理 MEMORY.md。"

        if cmd == "/teach":
            if isinstance(self._target, LocalGatewayChannelTarget):
                gw = self._target.gateway
                rt = getattr(gw, "_robot_runtime", None)
                subparts = arg.split(maxsplit=1) if arg else []
                if not subparts or subparts[0].lower() == "status":
                    snap = await gw.get_teaching_status()
                    return False, json.dumps(snap, ensure_ascii=False, indent=2)
                action = subparts[0].lower()
                rest = subparts[1].strip() if len(subparts) > 1 else ""
                if action == "start":
                    res = await gw.invoke_teaching_action(
                        {"action": "start", "goal": rest or "自定义示教动作"},
                        session_id=self._session_id,
                    )
                    return False, str(res.get("message") or json.dumps(res, ensure_ascii=False))
                if action == "gripper":
                    g_act = rest.lower() if rest.lower() in ("open", "close", "half") else "close"
                    res = await gw.invoke_teaching_action(
                        {"action": "gripper", "gripper_action": g_act},
                        session_id=self._session_id,
                    )
                    return False, str(res.get("message") or json.dumps(res, ensure_ascii=False))
                if action == "mark" and rest:
                    res = await gw.invoke_teaching_action(
                        {"action": "mark_step", "step_label": rest},
                        session_id=self._session_id,
                    )
                    return False, str(res.get("message") or json.dumps(res, ensure_ascii=False))
                if action == "wait":
                    try:
                        sec = float(rest or "3.0")
                    except ValueError:
                        return False, "用法：/teach wait <秒数>，例如 /teach wait 5"
                    res = await gw.invoke_teaching_action(
                        {"action": "add_wait", "wait_sec": sec},
                        session_id=self._session_id,
                    )
                    return False, str(res.get("message") or json.dumps(res, ensure_ascii=False))
                if action in ("pause", "resume", "finish", "cancel"):
                    payload: dict[str, Any] = {"action": action}
                    if action == "finish" and rest:
                        payload["skill_name"] = rest
                    res = await gw.invoke_teaching_action(payload, session_id=self._session_id)
                    return False, str(res.get("message") or json.dumps(res, ensure_ascii=False))
                if action == "drag" and rt is not None:
                    try:
                        vals = [float(x) for x in rest.replace(",", " ").split()]
                        if len(vals) != 6:
                            raise ValueError("need 6 joint values")
                    except ValueError:
                        return False, "用法（仅仿真）：/teach drag <j1> <j2> <j3> <j4> <j5> <j6>"
                    res = await rt.teaching.record_mock_drag(joints_rad=vals)
                    return False, json.dumps(res, ensure_ascii=False, indent=2)
                return False, "用法：/teach [status | start <目标> | gripper open|close|half | mark <标注> | wait <秒> | pause | resume | finish [slug] | cancel | drag <j1..j6>]"
            return False, "远程网关模式下请直接输入自然语言（如「打开示教功能」「夹紧」「好了教完了」）。"

        if cmd in ("/state", "/tools", "/skills", "/tasks"):
            if isinstance(self._target, LocalGatewayChannelTarget):
                rt = getattr(self._target.gateway, "_robot_runtime", None)
                if rt is not None:
                    tool_map = {
                        "/state": ("robot_state", {"scope": "robot"}),
                        "/tools": ("robot_state", {"scope": "capabilities"}),
                        "/skills": ("skill_manage", {"action": "list"}),
                        "/tasks": ("task_control", {"action": "list", "limit": 10}),
                    }
                    tname, targs = tool_map[cmd]
                    res = await rt.call_tool(tname, targs)
                    return False, json.dumps(res.data, ensure_ascii=False, indent=2)
            return False, f"在纯远程模式下可直接输入自然语言查询 {cmd}。"

        return False, f"未知命令 '{cmd}'，输入 /help 查看可用命令。"

    async def run_repl(self, *, auto_confirm: bool = False, wait_for_completion: bool = True) -> None:
        """Run an interactive headless terminal REPL loop."""
        print("ReBot Agent Headless CLI 已就绪（输入 /help 查看命令，/quit 退出）。", flush=True)
        loop = asyncio.get_running_loop()
        while True:
            try:
                line = await loop.run_in_executor(None, lambda: input("You> "))
            except (EOFError, KeyboardInterrupt):
                print("\n已退出 ReBot CLI。", flush=True)
                return
            clean = line.strip()
            if not clean:
                continue
            if clean.startswith("/"):
                try:
                    should_exit, msg = await self.handle_slash_command(clean)
                    print(msg, flush=True)
                    if should_exit:
                        return
                except Exception as exc:
                    print(f"[Error] {exc}", file=sys.stderr, flush=True)
                continue
            try:
                await self.execute_command(
                    clean,
                    auto_confirm=auto_confirm,
                    wait_for_completion=wait_for_completion,
                    stream_to_stdout=True,
                )
            except Exception as exc:
                print(f"[Error] {exc}", file=sys.stderr, flush=True)

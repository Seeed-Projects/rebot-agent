"""Pluggable Agent Harness: Claude Code CLI Adapter (sandboxed, MCP-only, stream-json).

Security design:
- Spawns `claude` inside an isolated empty directory (`<sandbox_dir>/claude_<session_id>/`),
  NEVER in the repository root or `data/` directory.
- Disables ALL built-in shell/file/web tools via `--tools ""`.
- Restricts MCP strictly to our Robot MCP Server via `--strict-mcp-config --mcp-config <file>`
  and `--allowedTools "mcp__rebot__*"`.
- Reuses host CLI authentication by default, with optional encrypted `SecretStore` API key
  override passed strictly via subprocess environment (never CLI arguments).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import signal
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from rebot_agent.agent.base_adapter import AgentAdapter
from rebot_agent.agent.models import AgentStreamEvent, HarnessHealth
from rebot_agent.context.models import AgentContextBundle
from rebot_agent.core.config import HarnessProfileConfig
from rebot_agent.core.secrets import SecretStore

logger = logging.getLogger("rebot_agent.agent.claude_code")

_SUBPROCESS_STREAM_LIMIT = 16 * 1024 * 1024


async def _iter_stdout_lines(
    stream: asyncio.StreamReader, *, chunk_size: int = 65536
) -> AsyncIterator[bytes]:
    """Read newline-delimited lines of arbitrary length without 64 KiB StreamReader LimitOverrunError."""
    buf = bytearray()
    while True:
        chunk = await stream.read(chunk_size)
        if not chunk:
            if buf:
                yield bytes(buf)
            break
        buf.extend(chunk)
        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                break
            yield bytes(buf[: nl + 1])
            del buf[: nl + 1]


class ClaudeCodeAdapter(AgentAdapter):
    """Managed subprocess adapter for local Claude Code CLI over Robot MCP Server."""

    harness_id = "claude_code"
    display_name = "Claude Code"
    description = "外部 Claude Code CLI Harness（空沙箱隔离、禁用内置 Shell/写文件、纯 MCP 控制机械臂）。"

    def __init__(
        self,
        *,
        sandbox_root: Path,
        secrets: SecretStore | None = None,
    ) -> None:
        self._sandbox_root = sandbox_root
        self._secrets = secrets
        self._session_uuids: dict[str, tuple[str, bool]] = {}  # session_id -> (uuid, started)
        self._active_procs: dict[str, asyncio.subprocess.Process] = {}

    def _resolve_binary(self, profile: HarnessProfileConfig) -> str | None:
        cand = (profile.cli_path or "claude").strip()
        if Path(cand).is_absolute() and Path(cand).exists():
            return cand
        return shutil.which(cand)

    async def health_check(self, profile: HarnessProfileConfig) -> HarnessHealth:
        binary = self._resolve_binary(profile)
        if not binary:
            return HarnessHealth(
                harness_id=self.harness_id,
                display_name=self.display_name,
                available=False,
                ready=False,
                message=f"未找到 Claude Code CLI 可执行文件（{profile.cli_path or 'claude'}）。",
            )
        try:
            proc = await asyncio.create_subprocess_exec(
                binary,
                "--version",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, err = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            ver = (out or err).decode(errors="replace").strip().splitlines()[0]
            ok = proc.returncode == 0
            return HarnessHealth(
                harness_id=self.harness_id,
                display_name=self.display_name,
                available=ok,
                ready=ok and profile.enabled,
                version=ver,
                model=profile.model or "cli-default",
                message=f"已检测到本机 {ver}（复用本机 CLI 认证）" if ok else f"版本检测失败：{ver}",
                details={"binary": binary},
            )
        except Exception as exc:
            return HarnessHealth(
                harness_id=self.harness_id,
                display_name=self.display_name,
                available=False,
                ready=False,
                message=f"检测 Claude Code 失败：{exc}",
            )

    def _prepare_sandbox(
        self,
        session_id: str,
        *,
        mcp_url: str,
        mcp_token: str,
        system_prompt_text: str,
    ) -> tuple[Path, Path, Path]:
        safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in session_id)[:48]
        sdir = self._sandbox_root / f"claude_{safe_id}"
        sdir.mkdir(parents=True, exist_ok=True)
        mcp_cfg_path = sdir / "mcp_config.json"
        mcp_cfg = {
            "mcpServers": {
                "rebot": {
                    "type": "http",
                    "url": mcp_url,
                    "headers": {"Authorization": f"Bearer {mcp_token}"} if mcp_token else {},
                }
            }
        }
        mcp_cfg_path.write_text(json.dumps(mcp_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(mcp_cfg_path, 0o600)

        sys_file = sdir / "system_prompt.txt"
        sys_file.write_text(system_prompt_text, encoding="utf-8")
        return sdir, mcp_cfg_path, sys_file

    def build_command(
        self,
        *,
        binary: str,
        session_id: str,
        profile: HarnessProfileConfig,
        mcp_cfg_path: Path,
        sys_file: Path,
        prompt_text: str,
    ) -> list[str]:
        claude_uuid, already_started = self._session_uuids.get(session_id, (str(uuid.uuid4()), False))
        self._session_uuids[session_id] = (claude_uuid, True)

        cmd = [
            binary,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--tools",
            "",
            "--strict-mcp-config",
            "--mcp-config",
            str(mcp_cfg_path),
            "--allowedTools",
            "mcp__rebot__*",
            "--permission-mode",
            "bypassPermissions",
            "--system-prompt-file",
            str(sys_file),
        ]
        if already_started:
            cmd.extend(["--resume", claude_uuid])
        else:
            cmd.extend(["--session-id", claude_uuid])
        if profile.model.strip():
            cmd.extend(["--model", profile.model.strip()])
        if profile.extra_args:
            cmd.extend(profile.extra_args)
        cmd.append(prompt_text)
        return cmd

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
        binary = self._resolve_binary(profile)
        if not binary:
            yield AgentStreamEvent(
                event_type="error",
                harness_id=self.harness_id,
                session_id=session_id,
                text="Claude Code CLI 未安装或不可执行。",
            )
            return
        if not mcp_url:
            yield AgentStreamEvent(
                event_type="error",
                harness_id=self.harness_id,
                session_id=session_id,
                text="Robot MCP HTTP Server 未运行，Claude Code 无法连接机器人工具。",
            )
            return

        sys_text = context.render_system_instructions(include_full_tool_schemas=False)
        prompt_text = context.render_dynamic_turn_context(include_history=False)
        sdir, mcp_cfg_path, sys_file = self._prepare_sandbox(
            session_id,
            mcp_url=mcp_url,
            mcp_token=mcp_token,
            system_prompt_text=sys_text,
        )
        cmd = self.build_command(
            binary=binary,
            session_id=session_id,
            profile=profile,
            mcp_cfg_path=mcp_cfg_path,
            sys_file=sys_file,
            prompt_text=prompt_text,
        )

        env = dict(os.environ)
        if self._secrets is not None and profile.api_key_ref:
            key = self._secrets.get_secret(profile.api_key_ref)
            if key:
                env["ANTHROPIC_API_KEY"] = key

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(sdir),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_SUBPROCESS_STREAM_LIMIT,
        )
        self._active_procs[session_id] = proc
        emitted_parts: list[str] = []
        final_result_text = ""

        eff_timeout = max(10.0, float(timeout_sec if timeout_sec is not None else profile.timeout_sec))
        try:
            assert proc.stdout is not None
            async with asyncio.timeout(eff_timeout):
                async for raw_line in _iter_stdout_lines(proc.stdout):
                    line = raw_line.decode(errors="replace").strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    for ev in self._parse_stream_json_line(session_id, obj, emitted_parts):
                        if ev.event_type == "turn_complete" and ev.text:
                            final_result_text = ev.text
                        else:
                            yield ev

            await proc.wait()
            stderr_txt = ""
            if proc.stderr is not None:
                stderr_txt = (await proc.stderr.read()).decode(errors="replace").strip()

            if proc.returncode and not emitted_parts and not final_result_text:
                safe_err = self._secrets.redact_text(stderr_txt) if self._secrets else stderr_txt
                yield AgentStreamEvent(
                    event_type="error",
                    harness_id=self.harness_id,
                    session_id=session_id,
                    text=f"Claude Code 返回非零状态 ({proc.returncode})：{safe_err[:300]}",
                )
                return

            full_text = final_result_text or "".join(emitted_parts)
            if full_text and not emitted_parts:
                yield AgentStreamEvent(
                    event_type="text_delta",
                    harness_id=self.harness_id,
                    session_id=session_id,
                    text=full_text,
                )
            yield AgentStreamEvent(
                event_type="turn_complete",
                harness_id=self.harness_id,
                session_id=session_id,
                text=full_text,
                metadata={
                    "model": profile.model or "cli-default",
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
                },
            )
        except TimeoutError:
            await self.interrupt(session_id)
            yield AgentStreamEvent(
                event_type="error",
                harness_id=self.harness_id,
                session_id=session_id,
                text=f"Claude Code 响应超时（>{profile.timeout_sec}s）。",
            )
        finally:
            if self._active_procs.get(session_id) is proc:
                self._active_procs.pop(session_id, None)
            if proc.returncode is None:
                with contextlib.suppress(Exception):
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=2.0)

    def _parse_stream_json_line(
        self,
        session_id: str,
        obj: dict[str, Any],
        emitted_parts: list[str],
    ) -> list[AgentStreamEvent]:
        out: list[AgentStreamEvent] = []
        etype = str(obj.get("type") or "")

        if etype == "stream_event":
            inner = obj.get("event") or {}
            if inner.get("type") == "content_block_delta":
                delta = inner.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    txt = str(delta["text"])
                    emitted_parts.append(txt)
                    out.append(
                        AgentStreamEvent(
                            event_type="text_delta",
                            harness_id=self.harness_id,
                            session_id=session_id,
                            text=txt,
                        )
                    )
            return out

        if etype == "assistant":
            msg = obj.get("message") or {}
            for block in msg.get("content") or []:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "tool_use":
                    raw_name = str(block.get("name") or "")
                    clean_name = raw_name.removeprefix("mcp__rebot__")
                    out.append(
                        AgentStreamEvent(
                            event_type="tool_call",
                            harness_id=self.harness_id,
                            session_id=session_id,
                            tool_name=clean_name,
                            tool_call_id=str(block.get("id") or ""),
                            tool_args=dict(block.get("input") or {}),
                        )
                    )
                elif btype == "text" and block.get("text") and not emitted_parts:
                    txt = str(block["text"])
                    emitted_parts.append(txt)
                    out.append(
                        AgentStreamEvent(
                            event_type="text_delta",
                            harness_id=self.harness_id,
                            session_id=session_id,
                            text=txt,
                        )
                    )
            return out

        if etype == "user":
            msg = obj.get("message") or {}
            for block in msg.get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    raw_c = block.get("content")
                    parsed: dict[str, Any] = {}
                    if isinstance(raw_c, str):
                        try:
                            parsed = json.loads(raw_c)
                        except json.JSONDecodeError:
                            parsed = {"message": raw_c}
                    elif isinstance(raw_c, list) and raw_c:
                        first_txt = raw_c[0].get("text", "") if isinstance(raw_c[0], dict) else str(raw_c[0])
                        try:
                            parsed = json.loads(first_txt)
                        except json.JSONDecodeError:
                            parsed = {"message": first_txt}
                    out.append(
                        AgentStreamEvent(
                            event_type="tool_result",
                            harness_id=self.harness_id,
                            session_id=session_id,
                            tool_call_id=str(block.get("tool_use_id") or ""),
                            tool_result=parsed if isinstance(parsed, dict) else {"value": parsed},
                        )
                    )
            return out

        if etype == "result":
            res_txt = str(obj.get("result") or "")
            out.append(
                AgentStreamEvent(
                    event_type="turn_complete",
                    harness_id=self.harness_id,
                    session_id=session_id,
                    text=res_txt,
                )
            )
        return out

    async def interrupt(self, session_id: str) -> None:
        proc = self._active_procs.pop(session_id, None)
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.send_signal(signal.SIGINT)
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError, OSError):
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=1.0)

    async def close_session(self, session_id: str) -> None:
        await self.interrupt(session_id)
        self._session_uuids.pop(session_id, None)

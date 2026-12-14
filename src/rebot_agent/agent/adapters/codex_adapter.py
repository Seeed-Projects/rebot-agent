"""Pluggable Agent Harness: OpenAI Codex CLI Adapter (read-only sandbox, MCP via env token, JSONL).

Security design:
- Spawns `codex exec` in an isolated empty directory (`<sandbox_dir>/codex_<session_id>/`)
  with `--sandbox read-only --skip-git-repo-check --disable shell_tool`.
- Pre-authorizes headless MCP calls (`approval_policy="never"` +
  `mcp_servers.rebot.default_tools_approval_mode="approve"`) so non-interactive `codex exec`
  does not reject ReBot MCP tools, while robot motion safety and high-risk confirmation
  remain enforced inside `SafetySupervisor` and `TaskExecutor`.
- Passes MCP Bearer token STRICTLY via subprocess environment (`REBOT_MCP_TOKEN`) +
  `-c 'mcp_servers.rebot.bearer_token_env_var="REBOT_MCP_TOKEN"'` (never on command line!).
- Reuses host Codex CLI auth by default, with optional encrypted `SecretStore` API key override.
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
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from rebot_agent.agent.base_adapter import AgentAdapter
from rebot_agent.agent.models import AgentStreamEvent, HarnessHealth
from rebot_agent.context.models import AgentContextBundle
from rebot_agent.core.config import HarnessProfileConfig
from rebot_agent.core.secrets import SecretStore

logger = logging.getLogger("rebot_agent.agent.codex")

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


def _sanitize_codex_tool_result(res: Any) -> dict[str, Any]:
    """Strip oversized base64 image payloads from Codex MCP tool_result events while preserving metadata."""
    if not isinstance(res, dict):
        return {"value": res}
    cleaned: dict[str, Any] = {}
    for k, v in res.items():
        if k == "content" and isinstance(v, list):
            new_blocks: list[Any] = []
            for blk in v:
                if isinstance(blk, dict) and blk.get("type") == "image" and isinstance(blk.get("data"), str):
                    mime = str(blk.get("mimeType") or blk.get("mime_type") or "image/jpeg")
                    new_blocks.append(
                        {
                            "type": "image",
                            "mimeType": mime,
                            "omitted_base64_chars": len(blk["data"]),
                        }
                    )
                else:
                    new_blocks.append(blk)
            cleaned[k] = new_blocks
        else:
            cleaned[k] = v
    return cleaned


class CodexAdapter(AgentAdapter):
    """Managed subprocess adapter for local Codex CLI over Robot MCP Server."""

    harness_id = "codex"
    display_name = "Codex"
    description = "外部 OpenAI Codex CLI Harness（read-only 空沙箱隔离、环境变量注入 MCP 令牌、JSONL 事件流）。"

    def __init__(
        self,
        *,
        sandbox_root: Path,
        secrets: SecretStore | None = None,
    ) -> None:
        self._sandbox_root = sandbox_root
        self._secrets = secrets
        self._thread_ids: dict[str, str] = {}
        self._active_procs: dict[str, asyncio.subprocess.Process] = {}

    def _resolve_binary(self, profile: HarnessProfileConfig) -> str | None:
        cand = (profile.cli_path or "codex").strip()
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
                message=f"未找到 Codex CLI 可执行文件（{profile.cli_path or 'codex'}）。",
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
                message=f"检测 Codex 失败：{exc}",
            )

    def build_command(
        self,
        *,
        binary: str,
        session_id: str,
        profile: HarnessProfileConfig,
        sandbox_dir: Path,
        mcp_url: str,
        prompt_text: str,
    ) -> list[str]:
        existing_thread = self._thread_ids.get(session_id)
        mcp_url_toml = json.dumps(mcp_url)
        common_opts = [
            "--json",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "--disable",
            "shell_tool",
            "-C",
            str(sandbox_dir),
            "-c",
            'approval_policy="never"',
            "-c",
            f"mcp_servers.rebot.url={mcp_url_toml}",
            "-c",
            'mcp_servers.rebot.bearer_token_env_var="REBOT_MCP_TOKEN"',
            "-c",
            'mcp_servers.rebot.default_tools_approval_mode="approve"',
        ]
        if profile.model.strip():
            common_opts.extend(["--model", profile.model.strip()])
        if profile.extra_args:
            common_opts.extend(profile.extra_args)

        # `codex exec [OPTIONS] <COMMAND> [ARGS]`: parent-only flags such as
        # `--sandbox` and `-C` must precede the `resume` subcommand.
        if existing_thread:
            return [binary, "exec", *common_opts, "resume", existing_thread, "--", prompt_text]
        return [binary, "exec", *common_opts, "--", prompt_text]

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
                text="Codex CLI 未安装或不可执行。",
            )
            return
        if not mcp_url:
            yield AgentStreamEvent(
                event_type="error",
                harness_id=self.harness_id,
                session_id=session_id,
                text="Robot MCP HTTP Server 未运行，Codex 无法连接机器人工具。",
            )
            return

        safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in session_id)[:48]
        sdir = self._sandbox_root / f"codex_{safe_id}"
        sdir.mkdir(parents=True, exist_ok=True)

        # Combine system instructions (on first turn) + fresh dynamic context snapshot
        if session_id not in self._thread_ids:
            prompt_text = (
                context.render_system_instructions(include_full_tool_schemas=False)
                + "\n\n"
                + context.render_dynamic_turn_context(include_history=True)
            )
        else:
            prompt_text = context.render_dynamic_turn_context(include_history=False)

        cmd = self.build_command(
            binary=binary,
            session_id=session_id,
            profile=profile,
            sandbox_dir=sdir,
            mcp_url=mcp_url,
            prompt_text=prompt_text,
        )

        env = dict(os.environ)
        env["REBOT_MCP_TOKEN"] = mcp_token
        if self._secrets is not None and profile.api_key_ref:
            key = self._secrets.get_secret(profile.api_key_ref)
            if key:
                env["OPENAI_API_KEY"] = key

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
                    for ev in self._parse_jsonl_event(session_id, obj, emitted_parts):
                        yield ev

            await proc.wait()
            stderr_txt = ""
            if proc.stderr is not None:
                stderr_txt = (await proc.stderr.read()).decode(errors="replace").strip()

            if proc.returncode and not emitted_parts:
                safe_err = self._secrets.redact_text(stderr_txt) if self._secrets else stderr_txt
                yield AgentStreamEvent(
                    event_type="error",
                    harness_id=self.harness_id,
                    session_id=session_id,
                    text=f"Codex 返回非零状态 ({proc.returncode})：{safe_err[:300]}",
                )
                return

            yield AgentStreamEvent(
                event_type="turn_complete",
                harness_id=self.harness_id,
                session_id=session_id,
                text="".join(emitted_parts),
                metadata={
                    "model": profile.model or "cli-default",
                    "thread_id": self._thread_ids.get(session_id, ""),
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
                },
            )
        except TimeoutError:
            await self.interrupt(session_id)
            yield AgentStreamEvent(
                event_type="error",
                harness_id=self.harness_id,
                session_id=session_id,
                text=f"Codex 响应超时（>{profile.timeout_sec}s）。",
            )
        finally:
            if self._active_procs.get(session_id) is proc:
                self._active_procs.pop(session_id, None)
            if proc.returncode is None:
                with contextlib.suppress(Exception):
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=2.0)

    def _parse_jsonl_event(
        self,
        session_id: str,
        obj: dict[str, Any],
        emitted_parts: list[str],
    ) -> list[AgentStreamEvent]:
        out: list[AgentStreamEvent] = []
        etype = str(obj.get("type") or "")

        if etype == "thread.started" and obj.get("thread_id"):
            self._thread_ids[session_id] = str(obj["thread_id"])
            return out

        item = obj.get("item") if isinstance(obj.get("item"), dict) else {}
        itype = str(item.get("type") or "")

        if etype in ("item.started", "item.updated") and itype == "mcp_tool_call":
            if etype == "item.started":
                out.append(
                    AgentStreamEvent(
                        event_type="tool_call",
                        harness_id=self.harness_id,
                        session_id=session_id,
                        tool_name=str(item.get("tool") or item.get("name") or ""),
                        tool_call_id=str(item.get("id") or ""),
                        tool_args=dict(item.get("arguments") or {}),
                    )
                )
            return out

        if etype == "item.completed":
            if itype == "mcp_tool_call":
                res = _sanitize_codex_tool_result(item.get("result") or {})
                out.append(
                    AgentStreamEvent(
                        event_type="tool_result",
                        harness_id=self.harness_id,
                        session_id=session_id,
                        tool_name=str(item.get("tool") or item.get("name") or ""),
                        tool_call_id=str(item.get("id") or ""),
                        tool_result=res,
                    )
                )
            elif itype in ("agent_message", "message"):
                txt = str(item.get("text") or "")
                if txt:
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

        if etype == "agent_message_delta" and obj.get("delta"):
            txt = str(obj["delta"])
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
        self._thread_ids.pop(session_id, None)

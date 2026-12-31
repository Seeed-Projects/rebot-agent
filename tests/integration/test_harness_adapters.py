"""Integration & protocol tests for all 4 Pluggable Agent Harness Adapters:
- PydanticAIAdapter over real live Streamable HTTP MCP
- ClaudeCodeAdapter (sandboxed CLI, --tools "", --strict-mcp-config, 0600 mcp_config.json, stream-json, --resume)
- CodexAdapter (read-only sandbox, REBOT_MCP_TOKEN strictly via env not CLI args, JSONL, exec resume)
- ExternalBridgeAdapter (passive BYOA MCP mode + active HTTP+SSE Bridge forwarding)
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from pathlib import Path

import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from rebot_agent.agent.adapters.claude_code_adapter import ClaudeCodeAdapter
from rebot_agent.agent.adapters.codex_adapter import CodexAdapter
from rebot_agent.agent.adapters.external_bridge_adapter import ExternalBridgeAdapter
from rebot_agent.agent.adapters.pydantic_ai_adapter import PydanticAIAdapter
from rebot_agent.context.builder import ContextBuilder
from rebot_agent.context.state_source import LocalRobotStateSource
from rebot_agent.core.config import HarnessProfileConfig, load_config
from rebot_agent.core.secrets import SecretStore
from rebot_agent.intent.conversation import ConversationManager
from rebot_agent.mcp_server.server import RobotMcpServer
from rebot_agent.robot_runtime.lease import LeaseScope
from rebot_agent.robot_runtime.runtime import RobotRuntime

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_stub_script(path: Path, code: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{code}\n", encoding="utf-8")
    os.chmod(path, 0o755)
    return path


@pytest.mark.asyncio
async def test_pydantic_ai_adapter_over_live_http_mcp(tmp_path: Path) -> None:
    """PydanticAIAdapter uses real MCPToolset(StreamableHttpTransport) against live RobotMcpServer."""
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "pai_http.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")

    rrt = RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)
    await rrt.start()
    mcp_srv = RobotMcpServer(rrt, host="127.0.0.1", port=0)
    await mcp_srv.start_background_http()

    try:
        lease = rrt.leases.acquire("pydantic_ai", holder_type="harness", scope=LeaseScope.FULL_MOTION)
        tok, _ = mcp_srv.tokens.issue_ephemeral_token(
            caller_id="pydantic_ai",
            caller_type="harness",
            scope=LeaseScope.FULL_MOTION,
            lease_epoch=lease.epoch,
        )
        builder = ContextBuilder(LocalRobotStateSource(rrt), ConversationManager())
        ctx = await builder.build(session_id="s_http", user_text="回到初始位置", channel="cli")

        adapter = PydanticAIAdapter(secrets=rrt.secrets)
        events = [
            ev
            async for ev in adapter.stream_turn(
                session_id="s_http",
                context=ctx,
                profile=HarnessProfileConfig(),
                mcp_url=mcp_srv.mcp_url,
                mcp_token=tok,
                wait_for_completion=True,
                auto_confirm=True,
            )
        ]
        types = [e.event_type for e in events]
        assert "tool_call" in types
        assert "tool_result" in types
        assert "turn_complete" in types
        done = [e for e in events if e.event_type == "turn_complete"][-1]
        assert done.metadata["mcp_transport"] == "streamable_http"
        assert "待机" in done.text or "复位" in done.text
    finally:
        await mcp_srv.stop_background_http()
        await rrt.stop()


@pytest.mark.asyncio
async def test_pydantic_ai_http_mcp_survives_repeated_tool_errors_without_retry_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression for sub_8386e045e4 & sub_b5093fdc7f:
    Over live Streamable HTTP MCP, calling the SAME tool 3 consecutive times with business-level
    failures (`isError=True`, `ok=False`) MUST return each structured error cleanly to the LLM
    via `tool_error_behavior='failed'` instead of crashing with `exceeded max retries count of 1`.
    """
    from pydantic_ai.models.function import DeltaToolCall, FunctionModel

    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "pai_http_err.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")

    rrt = RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)
    await rrt.start()
    mcp_srv = RobotMcpServer(rrt, host="127.0.0.1", port=0)
    await mcp_srv.start_background_http()

    try:
        lease = rrt.leases.acquire("pydantic_ai", holder_type="harness", scope=LeaseScope.FULL_MOTION)
        tok, _ = mcp_srv.tokens.issue_ephemeral_token(
            caller_id="pydantic_ai",
            caller_type="harness",
            scope=LeaseScope.FULL_MOTION,
            lease_epoch=lease.epoch,
        )
        builder = ContextBuilder(LocalRobotStateSource(rrt), ConversationManager())
        ctx = await builder.build(session_id="s_http_err", user_text="测试重复失败恢复", channel="cli")

        call_num = 0

        async def _stream_three_errors_then_recover(messages, _info):
            nonlocal call_num
            call_num += 1
            if call_num <= 3:
                # `task_control(action="status", task_id="nonexistent_...")` returns ok=False (isError=True)
                yield {
                    0: DeltaToolCall(
                        name="task_control",
                        json_args=json.dumps({"action": "status", "task_id": f"missing_task_{call_num}"}),
                        tool_call_id=f"tc_miss_{call_num}",
                    )
                }
            else:
                yield "三次工具失败均已正常捕获并继续完成恢复。"

        adapter = PydanticAIAdapter(secrets=rrt.secrets)
        monkeypatch.setattr(
            adapter,
            "_resolve_model_candidates",
            lambda *a, **kw: [
                (
                    FunctionModel(stream_function=_stream_three_errors_then_recover, model_name="test-recover"),
                    "test/recover",
                    "test",
                    True,
                    False,
                )
            ],
        )
        events = [
            ev
            async for ev in adapter.stream_turn(
                session_id="s_http_err",
                context=ctx,
                profile=HarnessProfileConfig(),
                mcp_url=mcp_srv.mcp_url,
                mcp_token=tok,
                wait_for_completion=True,
                auto_confirm=True,
            )
        ]
        types = [e.event_type for e in events]
        assert "error" not in types, [e.text for e in events if e.event_type == "error"]
        assert "turn_complete" in types
        tool_results = [e for e in events if e.event_type == "tool_result"]
        assert len(tool_results) == 3
        assert all((r.tool_result or {}).get("ok") is False for r in tool_results)
        done = [e for e in events if e.event_type == "turn_complete"][-1]
        assert "三次工具失败均已正常捕获" in done.text
    finally:
        await mcp_srv.stop_background_http()
        await rrt.stop()


@pytest.mark.asyncio
async def test_claude_code_adapter_sandbox_flags_and_stream_json(tmp_path: Path) -> None:
    """ClaudeCodeAdapter enforces empty sandbox, --tools '', --strict-mcp-config, 0600 file & --resume."""
    record_file = tmp_path / "claude_calls.jsonl"
    stub = _make_stub_script(
        tmp_path / "fake_claude.py",
        f"""
import json, os, sys
if "--version" in sys.argv:
    print("2.99.0 (Claude Code Stub)")
    sys.exit(0)
rec = {{
    "cwd": os.getcwd(),
    "argv": sys.argv[1:],
    "env_api_key": os.environ.get("ANTHROPIC_API_KEY", ""),
}}
with open({str(record_file)!r}, "a", encoding="utf-8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\\n")

events = [
    {{"type": "stream_event", "event": {{"type": "content_block_delta", "delta": {{"type": "text_delta", "text": "正在查询机械臂"}}}}}},
    {{"type": "assistant", "message": {{"content": [{{"type": "tool_use", "id": "tu_1", "name": "mcp__rebot__get_robot_state", "input": {{}}}}]}}}},
    {{"type": "user", "message": {{"content": [{{"type": "tool_result", "tool_use_id": "tu_1", "content": '{{"ok": true, "status": "success"}}'}}]}}}},
    {{"type": "stream_event", "event": {{"type": "content_block_delta", "delta": {{"type": "text_delta", "text": "，当前安全待机。"}}}}}},
    {{"type": "result", "subtype": "success", "result": "正在查询机械臂，当前安全待机。"}},
]
for ev in events:
    print(json.dumps(ev, ensure_ascii=False), flush=True)
""",
    )

    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "cc.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    rrt = RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)
    await rrt.start()
    try:
        secrets = SecretStore(data_dir=tmp_path / "data")
        secrets.set_secret("cc_override_key", "sk-ant-stub-secret-12345")
        adapter = ClaudeCodeAdapter(sandbox_root=tmp_path / "sandboxes", secrets=secrets)
        profile = HarnessProfileConfig(
            enabled=True,
            cli_path=str(stub),
            model="claude-sonnet-test",
            api_key_ref="cc_override_key",
        )

        health = await adapter.health_check(profile)
        assert health.available is True
        assert health.ready is True
        assert "2.99.0" in health.version

        builder = ContextBuilder(LocalRobotStateSource(rrt), ConversationManager())
        ctx = await builder.build(session_id="cc_sess", user_text="查询状态", channel="cli")

        # Turn 1: should pass --session-id
        evs1 = [
            ev
            async for ev in adapter.stream_turn(
                session_id="cc_sess",
                context=ctx,
                profile=profile,
                mcp_url="http://127.0.0.1:8001/mcp",
                mcp_token="rbt_ses_secret_token_abc",
            )
        ]
        # Turn 2: should pass --resume with same UUID
        evs2 = [
            ev
            async for ev in adapter.stream_turn(
                session_id="cc_sess",
                context=ctx,
                profile=profile,
                mcp_url="http://127.0.0.1:8001/mcp",
                mcp_token="rbt_ses_secret_token_abc",
            )
        ]

        assert any(e.event_type == "tool_call" and e.tool_name == "get_robot_state" for e in evs1)
        assert any(e.event_type == "tool_result" for e in evs1)
        assert any(e.event_type == "text_delta" for e in evs1)
        assert any(e.event_type == "turn_complete" and "安全待机" in e.text for e in evs1)
        assert any(e.event_type == "turn_complete" for e in evs2)

        calls = [json.loads(line) for line in record_file.read_text(encoding="utf-8").splitlines()]
        assert len(calls) == 2

        # Verify strict sandbox & CLI security flags
        c1, c2 = calls[0], calls[1]
        assert Path(c1["cwd"]) == tmp_path / "sandboxes" / "claude_cc_sess"
        assert str(REPO_ROOT) not in c1["cwd"]
        argv1 = c1["argv"]
        assert "--tools" in argv1 and argv1[argv1.index("--tools") + 1] == ""
        assert "--strict-mcp-config" in argv1
        assert "--allowedTools" in argv1 and argv1[argv1.index("--allowedTools") + 1] == "mcp__rebot__*"
        assert "--session-id" in argv1
        assert "--resume" in c2["argv"]
        assert c2["argv"][c2["argv"].index("--resume") + 1] == argv1[argv1.index("--session-id") + 1]

        # API key passed via env ONLY, never on CLI args!
        assert c1["env_api_key"] == "sk-ant-stub-secret-12345"
        assert "sk-ant-stub-secret-12345" not in " ".join(argv1)
        assert "rbt_ses_secret_token_abc" not in " ".join(argv1)

        # Verify mcp_config.json permissions are 0600
        mcp_cfg_path = tmp_path / "sandboxes" / "claude_cc_sess" / "mcp_config.json"
        assert stat.S_IMODE(mcp_cfg_path.stat().st_mode) == 0o600
    finally:
        await rrt.stop()


@pytest.mark.asyncio
async def test_codex_adapter_sandbox_env_token_and_jsonl_resume(tmp_path: Path) -> None:
    """CodexAdapter enforces read-only sandbox, env-only REBOT_MCP_TOKEN, JSONL parsing & resume."""
    record_file = tmp_path / "codex_calls.jsonl"
    stub = _make_stub_script(
        tmp_path / "fake_codex.py",
        f"""
import json, os, sys
if "--version" in sys.argv:
    print("codex-cli 0.99.0-stub")
    sys.exit(0)
argv = sys.argv[1:]
if "resume" in argv:
    resume_pos = argv.index("resume")
    post_resume = argv[resume_pos + 1 :]
    if "--" in post_resume:
        post_resume = post_resume[: post_resume.index("--")]
    for bad in ("--sandbox", "-s", "-C", "--cd"):
        if bad in post_resume:
            print(f"error: unexpected argument '{{bad}}' found", file=sys.stderr)
            sys.exit(2)
rec = {{
    "cwd": os.getcwd(),
    "argv": argv,
    "rebot_mcp_token": os.environ.get("REBOT_MCP_TOKEN", ""),
    "openai_api_key": os.environ.get("OPENAI_API_KEY", ""),
}}
with open({str(record_file)!r}, "a", encoding="utf-8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\\n")

events = [
    {{"type": "thread.started", "thread_id": "thr_codex_001"}},
    {{"type": "item.started", "item": {{"id": "it_1", "type": "mcp_tool_call", "server": "rebot", "tool": "home_arm", "arguments": {{"wait": True}}}}}},
    {{"type": "item.completed", "item": {{"id": "it_1", "type": "mcp_tool_call", "server": "rebot", "tool": "home_arm", "result": {{"ok": True, "status": "success"}}}}}},
    {{"type": "item.completed", "item": {{"id": "it_2", "type": "agent_message", "text": "机械臂已完成复位。"}}}},
    {{"type": "turn.completed", "usage": {{"input_tokens": 120, "output_tokens": 20}}}},
]
for ev in events:
    print(json.dumps(ev, ensure_ascii=False), flush=True)
""",
    )

    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "cx.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    rrt = RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)
    await rrt.start()
    try:
        secrets = SecretStore(data_dir=tmp_path / "data")
        secrets.set_secret("cx_override_key", "sk-openai-stub-99999")
        adapter = CodexAdapter(sandbox_root=tmp_path / "sandboxes", secrets=secrets)
        profile = HarnessProfileConfig(
            enabled=True,
            cli_path=str(stub),
            model="gpt-5-codex-stub",
            api_key_ref="cx_override_key",
        )

        health = await adapter.health_check(profile)
        assert health.available is True
        assert "0.99.0-stub" in health.version

        builder = ContextBuilder(LocalRobotStateSource(rrt), ConversationManager())
        ctx = await builder.build(session_id="cx_sess", user_text="回到初始位置", channel="cli")

        # Turn 1
        evs1 = [
            ev
            async for ev in adapter.stream_turn(
                session_id="cx_sess",
                context=ctx,
                profile=profile,
                mcp_url="http://127.0.0.1:8001/mcp",
                mcp_token="rbt_ses_codex_secret_xyz",
            )
        ]
        # Turn 2 -> must resume thr_codex_001
        evs2 = [
            ev
            async for ev in adapter.stream_turn(
                session_id="cx_sess",
                context=ctx,
                profile=profile,
                mcp_url="http://127.0.0.1:8001/mcp",
                mcp_token="rbt_ses_codex_secret_xyz",
            )
        ]

        assert any(e.event_type == "tool_call" and e.tool_name == "home_arm" for e in evs1)
        assert any(e.event_type == "tool_result" and e.tool_name == "home_arm" for e in evs1)
        assert any(e.event_type == "turn_complete" and "已完成复位" in e.text for e in evs1)
        assert any(e.event_type == "turn_complete" for e in evs2)

        calls = [json.loads(line) for line in record_file.read_text(encoding="utf-8").splitlines()]
        assert len(calls) == 2
        c1, c2 = calls[0], calls[1]
        assert Path(c1["cwd"]) == tmp_path / "sandboxes" / "codex_cx_sess"
        assert "--sandbox" in c1["argv"] and c1["argv"][c1["argv"].index("--sandbox") + 1] == "read-only"
        assert "--disable" in c1["argv"] and c1["argv"][c1["argv"].index("--disable") + 1] == "shell_tool"
        assert 'approval_policy="never"' in c1["argv"]
        assert 'mcp_servers.rebot.default_tools_approval_mode="approve"' in c1["argv"]
        assert c1["argv"][:1] == ["exec"]
        assert c1["argv"][-2] == "--"
        assert c2["argv"][:1] == ["exec"]
        assert "resume" in c2["argv"]
        resume_idx = c2["argv"].index("resume")
        assert c2["argv"].index("--sandbox") < resume_idx
        assert c2["argv"][c2["argv"].index("--sandbox") + 1] == "read-only"
        assert c2["argv"].index("--disable") < resume_idx
        assert c2["argv"][c2["argv"].index("--disable") + 1] == "shell_tool"
        assert c2["argv"].index('approval_policy="never"') < resume_idx
        assert c2["argv"].index('mcp_servers.rebot.default_tools_approval_mode="approve"') < resume_idx
        assert c2["argv"].index("-C") < resume_idx
        assert c2["argv"][resume_idx : resume_idx + 3] == ["resume", "thr_codex_001", "--"]
        assert len(c2["argv"]) == resume_idx + 4

        # Token & API key strictly via env, NEVER in CLI argv!
        assert c1["rebot_mcp_token"] == "rbt_ses_codex_secret_xyz"
        assert c1["openai_api_key"] == "sk-openai-stub-99999"
        assert "rbt_ses_codex_secret_xyz" not in " ".join(c1["argv"])
        assert "sk-openai-stub-99999" not in " ".join(c1["argv"])
    finally:
        await rrt.stop()


@pytest.mark.asyncio
async def test_external_bridge_adapter_passive_and_active_sse(tmp_path: Path) -> None:
    """ExternalBridgeAdapter handles both passive BYOA mode and active HTTP+SSE Bridge forwarding."""
    import socket

    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "ext.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    rrt = RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)
    await rrt.start()

    # Build a tiny local mock External Agent Bridge HTTP+SSE server
    async def _health(_request: Request) -> JSONResponse:
        return JSONResponse({"ok": True})

    async def _turn(request: Request) -> StreamingResponse:
        body = await request.json()
        assert body["session_id"] == "ext_sess"
        assert "system_prompt" in body["context"]

        async def _gen():
            yield 'data: {"event_type": "text_delta", "text": "外部 Agent 已接管，"}\n\n'
            yield 'data: {"event_type": "text_delta", "text": "一切正常。"}\n\n'
            yield 'data: {"event_type": "turn_complete", "text": "外部 Agent 已接管，一切正常。"}\n\n'

        return StreamingResponse(_gen(), media_type="text/event-stream")

    bridge_app = Starlette(
        routes=[Route("/health", _health, methods=["GET"]), Route("/turn", _turn, methods=["POST"])]
    )
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    port = sock.getsockname()[1]
    uv_srv = uvicorn.Server(uvicorn.Config(bridge_app, host="127.0.0.1", port=port, log_level="warning"))
    uv_task = asyncio.create_task(uv_srv.serve(sockets=[sock]))
    for _ in range(100):
        if uv_srv.started:
            break
        await asyncio.sleep(0.02)

    try:
        builder = ContextBuilder(LocalRobotStateSource(rrt), ConversationManager())
        ctx = await builder.build(session_id="ext_sess", user_text="汇报状态", channel="web")
        adapter = ExternalBridgeAdapter()

        # 1. Passive BYOA mode (no endpoint)
        passive_prof = HarnessProfileConfig(enabled=True, endpoint="")
        h_passive = await adapter.health_check(passive_prof)
        assert h_passive.ready is True
        p_evs = [
            ev
            async for ev in adapter.stream_turn(
                session_id="ext_sess",
                context=ctx,
                profile=passive_prof,
                mcp_url="http://127.0.0.1:8001/mcp",
                mcp_token="",
            )
        ]
        assert any(e.event_type == "turn_complete" and "BYOA" in e.text for e in p_evs)

        # 2. Active Bridge HTTP+SSE forwarding mode
        active_prof = HarnessProfileConfig(enabled=True, endpoint=f"http://127.0.0.1:{port}")
        h_active = await adapter.health_check(active_prof)
        assert h_active.ready is True
        a_evs = [
            ev
            async for ev in adapter.stream_turn(
                session_id="ext_sess",
                context=ctx,
                profile=active_prof,
                mcp_url="http://127.0.0.1:8001/mcp",
                mcp_token="",
            )
        ]
        deltas = "".join(e.text for e in a_evs if e.event_type == "text_delta")
        assert deltas == "外部 Agent 已接管，一切正常。"
        assert any(e.event_type == "turn_complete" for e in a_evs)
    finally:
        uv_srv.should_exit = True
        await uv_task
        await rrt.stop()


@pytest.mark.asyncio
async def test_codex_and_claude_adapters_handle_large_jsonl_image_results(tmp_path: Path) -> None:
    """Regression: MCP tools returning ImageContent (>64 KiB JSONL line, e.g. vision_segment / camera_capture)
    MUST NOT trigger asyncio StreamReader LimitOverrunError in CodexAdapter or ClaudeCodeAdapter, and
    CodexAdapter strips giant base64 image payloads from emitted tool_result events.
    """
    codex_stub = _make_stub_script(
        tmp_path / "fake_codex_large.py",
        """
import json, sys
if "--version" in sys.argv:
    print("codex-cli 0.99.0-large")
    sys.exit(0)
big_b64 = "A" * 240_000  # > 64 KiB default StreamReader limit
events = [
    {"type": "thread.started", "thread_id": "thr_big_1"},
    {"type": "item.started", "item": {"id": "it_seg", "type": "mcp_tool_call", "server": "rebot", "tool": "vision_segment", "arguments": {"return_image": True}}},
    {"type": "item.completed", "item": {"id": "it_seg", "type": "mcp_tool_call", "server": "rebot", "tool": "vision_segment", "result": {"content": [{"type": "text", "text": json.dumps({"ok": True, "count": 3})}, {"type": "image", "mimeType": "image/jpeg", "data": big_b64}], "structured_content": {"ok": True, "count": 3}}}},
    {"type": "item.completed", "item": {"id": "it_msg", "type": "agent_message", "text": "已完成 FastSAM 分割，共 3 个目标。"}},
]
for ev in events:
    print(json.dumps(ev, ensure_ascii=False), flush=True)
""",
    )
    claude_stub = _make_stub_script(
        tmp_path / "fake_claude_large.py",
        """
import json, sys
if "--version" in sys.argv:
    print("2.99.0 (Claude Large Stub)")
    sys.exit(0)
big_b64 = "B" * 240_000
events = [
    {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "tu_seg", "name": "mcp__rebot__vision_segment", "input": {"return_image": True}}]}},
    {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "tu_seg", "content": [{"type": "text", "text": json.dumps({"ok": True, "count": 3})}, {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": big_b64}}]}]}},
    {"type": "result", "subtype": "success", "result": "Claude 已完成 FastSAM 分割。"},
]
for ev in events:
    print(json.dumps(ev, ensure_ascii=False), flush=True)
""",
    )

    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "large_jsonl.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    rrt = RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)
    await rrt.start()
    try:
        builder = ContextBuilder(LocalRobotStateSource(rrt), ConversationManager())
        ctx = await builder.build(session_id="big_sess", user_text="用 FastSAM 分割画面", channel="web")

        cx_adapter = CodexAdapter(sandbox_root=tmp_path / "sandboxes")
        cx_evs = [
            ev
            async for ev in cx_adapter.stream_turn(
                session_id="big_cx",
                context=ctx,
                profile=HarnessProfileConfig(enabled=True, cli_path=str(codex_stub)),
                mcp_url="http://127.0.0.1:8001/mcp",
                mcp_token="rbt_ses_test",
            )
        ]
        cx_tr = [e for e in cx_evs if e.event_type == "tool_result"]
        assert len(cx_tr) == 1
        assert cx_tr[0].tool_name == "vision_segment"
        # Giant base64 blob MUST be stripped cleanly from emitted event payload
        serialized_tr = json.dumps(cx_tr[0].model_dump(), ensure_ascii=False)
        assert "AAAA" not in serialized_tr
        assert "omitted_base64_chars" in serialized_tr
        assert any(e.event_type == "turn_complete" and "FastSAM" in e.text for e in cx_evs)

        cc_adapter = ClaudeCodeAdapter(sandbox_root=tmp_path / "sandboxes")
        cc_evs = [
            ev
            async for ev in cc_adapter.stream_turn(
                session_id="big_cc",
                context=ctx,
                profile=HarnessProfileConfig(enabled=True, cli_path=str(claude_stub)),
                mcp_url="http://127.0.0.1:8001/mcp",
                mcp_token="rbt_ses_test",
            )
        ]
        assert any(e.event_type == "tool_result" and (e.tool_result or {}).get("ok") is True for e in cc_evs)
        assert any(e.event_type == "turn_complete" and "FastSAM" in e.text for e in cc_evs)
    finally:
        await rrt.stop()

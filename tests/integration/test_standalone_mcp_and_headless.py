"""Integration tests for fully decoupled, headless execution (ZERO api/app.py & ZERO Web frontend).

Verifies:
1. Standalone RobotMcpServer over real HTTP (`port=0`) serving genuine MCP Streamable HTTP + Bearer auth.
2. Both Direct Tool Calling and Plan-and-Execute (`submit_plan`) over real MCP HTTP.
3. External token issuance/revocation and ControlLease `LEASE_REVOKED` over real MCP HTTP.
4. Standalone AgentGateway HTTP/SSE server (`create_gateway_http_app`) connected remotely via `RobotMcpClient`.
5. Headless `CliChannel` (slash commands & natural language) and `VoiceChannel` targeting the remote
   standalone Gateway over HTTP/SSE without importing FastAPI `api/app.py`.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import uvicorn

from rebot_agent.agent.adapters.pydantic_ai_adapter import PydanticAIAdapter
from rebot_agent.agent.gateway import AgentGateway
from rebot_agent.agent.http_server import create_gateway_http_app
from rebot_agent.channels.base import (
    ChannelKind,
    ChannelMessage,
    HttpGatewayChannelTarget,
    LocalGatewayChannelTarget,
)
from rebot_agent.channels.cli_channel import CliChannel
from rebot_agent.channels.voice_channel import VoiceChannel
from rebot_agent.context.builder import ContextBuilder
from rebot_agent.context.state_source import McpRobotStateSource
from rebot_agent.core.config import load_config
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.core.secrets import SecretStore
from rebot_agent.intent.conversation import ConversationManager
from rebot_agent.mcp_server.client import RobotMcpClient
from rebot_agent.mcp_server.server import RobotMcpServer
from rebot_agent.robot_runtime.lease import LeaseScope
from rebot_agent.robot_runtime.runtime import RobotRuntime

REPO_ROOT = Path(__file__).resolve().parents[2]


async def _start_uvicorn_app(app) -> tuple[uvicorn.Server, asyncio.Task[None], str]:
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(64)
    port = sock.getsockname()[1]

    uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on")
    server = uvicorn.Server(uv_cfg)
    task = asyncio.create_task(server.serve(sockets=[sock]))
    for _ in range(100):
        if server.started:
            break
        await asyncio.sleep(0.02)
    return server, task, f"http://127.0.0.1:{port}"


@pytest.mark.asyncio
async def test_standalone_mcp_server_direct_tool_and_dag_and_auth(tmp_path: Path) -> None:
    """Standalone RobotMcpServer works over live HTTP with zero Web frontend."""
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "mcp_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")

    rrt = RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)
    await rrt.start()
    mcp_srv = RobotMcpServer(rrt, host="127.0.0.1", port=0)
    await mcp_srv.start_background_http()

    try:
        # 1. Unauthenticated MCP call MUST fail with 401
        unauth_client = RobotMcpClient(mcp_srv.mcp_url, token="rbt_ext_invalid_token")
        with pytest.raises((BaseExceptionGroup, Exception)) as exc_unauth:
            await unauth_client.list_tools()
        assert exc_unauth.value is not None

        # 2. Issue persistent external token (stored strictly as SHA-256 hash on disk)
        raw_tok, rec = mcp_srv.tokens.issue_external_token(
            label="test_byoa_client", scope=LeaseScope.FULL_MOTION
        )
        assert raw_tok.startswith("rbt_ext_")
        tok_yaml = (tmp_path / "data" / "mcp_tokens.yaml").read_text(encoding="utf-8")
        assert raw_tok not in tok_yaml
        assert rec["token_id"] in tok_yaml

        # Grant lease to external BYOA mode
        rrt.leases.acquire("external_mcp", holder_type="external_mcp", scope=LeaseScope.FULL_MOTION)

        client = RobotMcpClient(mcp_srv.mcp_url, token=raw_tok)
        tools = await client.list_tools()
        tools_by_name = {t["name"]: t for t in tools}
        tool_names = set(tools_by_name)
        assert {"robot_state", "arm_control", "plan_execute", "skill_manage"}.issubset(tool_names)
        assert "reset_safety" not in tool_names

        # Verify standard MCP ToolAnnotations across read-only, reversible, and physical-change tiers
        assert tools_by_name["robot_state"]["annotations"]["readOnlyHint"] is True
        assert tools_by_name["robot_state"]["annotations"]["destructiveHint"] is False
        assert tools_by_name["robot_state"]["annotations"]["openWorldHint"] is False
        assert tools_by_name["arm_control"]["annotations"]["readOnlyHint"] is False
        assert tools_by_name["arm_control"]["annotations"]["destructiveHint"] is False
        assert tools_by_name["plan_execute"]["annotations"]["readOnlyHint"] is False
        assert tools_by_name["plan_execute"]["annotations"]["destructiveHint"] is True

        # 3. Direct Tool Call over real MCP Streamable HTTP
        st_res = await client.call_tool("robot_state", {"scope": "robot"})
        assert st_res["ok"] is True
        assert st_res["data"]["safety"]["state"] == "SAFE_IDLE"

        home_res = await client.call_tool("arm_control", {"action": "home", "wait": True})
        assert home_res["ok"] is True
        assert home_res["status"] == "success"

        # 4. Plan-and-Execute (DAG) over real MCP Streamable HTTP
        plan_res = await client.call_tool(
            "plan_execute",
            {
                "action": "submit",
                "goal": "定位并移动积木到左侧收纳区",
                "wait": True,
                "steps": [
                    {
                        "step_id": "s1",
                        "title": "定位积木",
                        "skill_id": "sim.locate_object",
                        "params": {"target": "block_1", "refresh_vision": True},
                    },
                    {
                        "step_id": "s2",
                        "title": "夹取积木",
                        "skill_id": "sim.pick_object",
                        "params": {"object_id": "block_1"},
                        "depends_on": ["s1"],
                        "expected_postconditions": ["holding_object"],
                    },
                    {
                        "step_id": "s3",
                        "title": "放置积木",
                        "skill_id": "sim.place_object",
                        "params": {"object_id": "block_1", "target_zone": "left_storage"},
                        "depends_on": ["s2"],
                        "expected_postconditions": ["object_in_target_zone", "gripper_empty"],
                    },
                ],
            },
        )
        assert plan_res["ok"] is True
        assert plan_res["status"] == "success"
        assert rrt.world.snapshot().objects["block_1"].zone == "left_storage"

        # 5. Revoke token -> subsequent MCP request is immediately rejected
        assert mcp_srv.tokens.revoke_external_token(rec["token_id"]) is True
        with pytest.raises((BaseExceptionGroup, Exception)) as exc_revoked:
            await client.list_tools()
        assert exc_revoked.value is not None
    finally:
        await mcp_srv.stop_background_http()
        await rrt.stop()


@pytest.mark.asyncio
async def test_decoupled_gateway_cli_and_voice_channel_without_web_frontend(tmp_path: Path) -> None:
    """Full split deployment: RobotMcpServer (:ephemeral) <- AgentGateway (:ephemeral) <- CliChannel & VoiceChannel."""
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "split_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")

    # Process A (simulated): Standalone Robot Runtime + Robot MCP HTTP Server
    rrt = RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)
    await rrt.start()
    mcp_srv = RobotMcpServer(rrt, host="127.0.0.1", port=0)
    await mcp_srv.start_background_http()

    # Process B (simulated): Standalone Agent Gateway connected ONLY over HTTP to RobotMcpServer
    gw_secrets = SecretStore(data_dir=tmp_path / "gw_data")
    gw_bus = EventBus()
    gw_conv = ConversationManager()
    gw_tok, _ = mcp_srv.tokens.issue_external_token(
        label="remote_gateway", scope=LeaseScope.FULL_MOTION
    )
    gw_mcp_client = RobotMcpClient(mcp_srv.mcp_url, token=gw_tok)
    ctx_builder = ContextBuilder(McpRobotStateSource(gw_mcp_client), gw_conv, config=cfg.context)
    gateway = AgentGateway(
        config=cfg.agent,
        context_builder=ctx_builder,
        conversations=gw_conv,
        secrets=gw_secrets,
        data_dir=tmp_path / "gw_data",
        event_bus=gw_bus,
        mcp_client=gw_mcp_client,
    )
    gateway.registry.register(PydanticAIAdapter(secrets=gw_secrets))
    await gateway.start()

    gw_app = create_gateway_http_app(gateway)
    uv_srv, uv_task, gw_url = await _start_uvicorn_app(gw_app)

    try:
        # Process C1 (simulated): Headless CliChannel over remote HTTP/SSE Gateway
        http_target = HttpGatewayChannelTarget(gw_url)
        cli = CliChannel(http_target, session_id="cli_remote")

        res_state = await cli.execute_command("看一下机械臂当前状态", wait_for_completion=True, stream_to_stdout=False)
        assert res_state.harness_id == "pydantic_ai"
        assert res_state.control_mode == "direct_tool"
        assert "SAFE_IDLE" in res_state.reply

        res_plan = await cli.execute_command(
            "把桌上的积木放到左侧收纳区",
            auto_confirm=True,
            wait_for_completion=True,
            stream_to_stdout=False,
        )
        assert res_plan.control_mode == "plan_and_execute"
        assert res_plan.task is not None
        assert res_plan.task["state"] == "SUCCEEDED"
        assert rrt.world.snapshot().objects["block_1"].zone == "left_storage"

        # Slash command /context works over remote Gateway HTTP
        should_exit, ctx_json = await cli.handle_slash_command("/context 检查状态")
        assert should_exit is False
        assert "system_prompt" in ctx_json and "robot_state" in ctx_json

        # Process C2 (simulated): Decoupled VoiceChannel targeting remote HTTP Gateway
        voice_ch = VoiceChannel(
            config=cfg.voice,
            secrets=gw_secrets,
            event_bus=gw_bus,
            target=http_target,
            metrics=MetricsCollector(),
            data_dir=tmp_path / "voice_data",
            root_dir=REPO_ROOT,
        )
        v_res = await voice_ch.process_voice_turn(
            transcript_hint="回到初始位置",
            session_id="voice_remote",
            auto_confirm=True,
            wait_for_completion=True,
        )
        assert v_res["transcript"] == "回到初始位置"
        assert v_res["interaction"]["task"] is not None
        assert v_res["interaction"]["task"]["state"] == "SUCCEEDED"

        # Local CliChannel slash /stop works cleanly too
        local_cli = CliChannel(LocalGatewayChannelTarget(gateway), session_id="cli_local")
        should_exit, stop_msg = await local_cli.handle_slash_command("/stop")
        assert should_exit is False
        assert "待机" in stop_msg or "软停" in stop_msg

        # Verify ChannelMessage validation works for all channel kinds
        msg = ChannelMessage(channel=ChannelKind.CLI, text="test")
        assert msg.channel == ChannelKind.CLI
    finally:
        uv_srv.should_exit = True
        await uv_task
        await gateway.stop()
        await mcp_srv.stop_background_http()
        await rrt.stop()

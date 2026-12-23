"""Integration tests for hardware-aware standalone MCP Server, Web REST API persistence,
and headless CliChannel `/hardware` management.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx2
import pytest
from fastapi.testclient import TestClient
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from rebot_agent.api.app import create_app
from rebot_agent.channels.base import LocalGatewayChannelTarget
from rebot_agent.channels.cli_channel import CliChannel
from rebot_agent.context.builder import ContextBuilder
from rebot_agent.context.state_source import McpRobotStateSource
from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.intent.conversation import ConversationManager
from rebot_agent.mcp_server.client import RobotMcpClient
from rebot_agent.mcp_server.server import RobotMcpServer
from rebot_agent.robot_runtime.lease import LeaseScope
from rebot_agent.robot_runtime.runtime import RobotRuntime

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_robot_runtime(tmp_path: Path) -> RobotRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "mcp_hw_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    return RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)


def _make_agent_runtime(tmp_path: Path) -> AgentRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "api_hw_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    return AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)


@pytest.mark.asyncio
async def test_standalone_mcp_server_dynamic_hardware_tool_hiding_resource_and_gating(
    tmp_path: Path,
) -> None:
    """Over real Streamable HTTP MCP:
    1. Disabling camera immediately hides vision tools from MCP `list_tools()`;
    2. MCP resource `robot://hardware` exposes live hardware profile;
    3. Direct MCP `call_tool('detect_objects')` rejects with HARDWARE_UNAVAILABLE;
    4. Remote `McpRobotStateSource` + `ContextBuilder` stays in sync.
    """
    rrt = _make_robot_runtime(tmp_path)
    await rrt.start()
    mcp_srv = RobotMcpServer(rrt, host="127.0.0.1", port=0)
    await mcp_srv.start_background_http()

    try:
        raw_tok, _rec = mcp_srv.tokens.issue_external_token(
            label="hw_test_client", scope=LeaseScope.FULL_MOTION
        )
        rrt.leases.acquire("external_mcp", holder_type="external_mcp", scope=LeaseScope.FULL_MOTION)
        client = RobotMcpClient(mcp_srv.mcp_url, token=raw_tok)

        # Before disabling camera: vision_inspect & robot_state are exposed
        tools_before = {t["name"] for t in await client.list_tools()}
        assert {"vision_inspect", "camera_capture", "vision_detect", "robot_state", "arm_control"}.issubset(
            tools_before
        )

        # Dynamically disable camera via control-plane HTTP endpoint
        upd = await client.update_hardware_profile([{"peripheral_id": "camera", "installed": False}])
        assert upd["hardware_profile"]["peripherals"]["camera"]["status"] == "not_installed"

        # MCP list_tools() immediately hides camera-dependent tools
        tools_after = {t["name"] for t in await client.list_tools()}
        assert {"vision_inspect", "camera_capture", "vision_detect", "track_visual_target"}.isdisjoint(tools_after)
        assert {"arm_control", "gripper_control", "robot_state", "plan_execute"}.issubset(tools_after)

        # Read MCP resource robot://hardware directly over Streamable HTTP
        async with httpx2.AsyncClient(
            headers={"Authorization": f"Bearer {raw_tok}"}, timeout=10.0
        ) as hclient:
            async with streamable_http_client(mcp_srv.mcp_url, http_client=hclient) as streams:
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res_list = await session.list_resources()
                    uris = {str(r.uri) for r in res_list.resources}
                    assert "robot://hardware" in uris

                    hw_read = await session.read_resource("robot://hardware")  # type: ignore[arg-type]
                    assert hw_read.contents
                    hw_payload = json.loads(hw_read.contents[0].text)  # type: ignore[union-attr]
                    assert hw_payload["peripherals"]["camera"]["status"] == "not_installed"

        # Direct MCP call_tool on hidden camera tool is rejected cleanly with HARDWARE_UNAVAILABLE
        bad_call = await client.call_tool("vision_inspect", {})
        assert bad_call["ok"] is False
        assert bad_call["error_code"] == "HARDWARE_UNAVAILABLE"

        # Non-camera tool still succeeds over MCP
        ok_home = await client.call_tool("arm_control", {"action": "home", "wait": True})
        assert ok_home["ok"] is True

        # Remote ContextBuilder via McpRobotStateSource reflects the exact same hardware state
        remote_ctx = await ContextBuilder(
            McpRobotStateSource(client), ConversationManager()
        ).build(session_id="remote-s1", user_text="测试上下文", channel="cli")
        assert remote_ctx.robot_state["hardware_profile"]["peripherals"]["camera"]["status"] == "not_installed"
        assert "vision_inspect" not in {t["name"] for t in remote_ctx.tool_definitions}
        assert any(u["name"] == "vision_inspect" for u in remote_ctx.unavailable_tools)
    finally:
        await mcp_srv.stop_background_http()
        await rrt.stop()


def test_web_api_hardware_profile_crud_persistence_probe_and_cli_commands(tmp_path: Path) -> None:
    """Verify /api/v1/hardware/* CRUD, persistence across restart, /api/v1/tools visibility flags,
    overview integration, and headless CliChannel `/hardware` slash commands.
    """
    rt1 = _make_agent_runtime(tmp_path)
    app1 = create_app(runtime=rt1, root_dir=REPO_ROOT)

    with TestClient(app1) as client:
        # 1. Overview includes hardware_profile
        r_ov = client.get("/api/v1/system/overview")
        assert r_ov.status_code == 200
        assert "hardware_profile" in r_ov.json()
        assert r_ov.json()["hardware_profile"]["peripherals"]["camera"]["installed"] is True

        # 2. GET /api/v1/hardware/profile
        r_hw = client.get("/api/v1/hardware/profile")
        assert r_hw.status_code == 200
        body = r_hw.json()
        assert body["tool_visibility_policy"] == "hide_not_installed"
        assert "camera" in body["hardware_profile"]["peripherals"]

        # 3. PUT /api/v1/hardware/profile: disable camera & add custom suction_cup peripheral
        r_put = client.put(
            "/api/v1/hardware/profile",
            json={
                "peripherals": [
                    {"peripheral_id": "camera", "installed": False},
                    {
                        "peripheral_id": "suction_cup",
                        "kind": "custom",
                        "display_name": "真空吸盘",
                        "installed": True,
                        "safety_critical": False,
                        "capabilities": ["suction"],
                        "notes": "气泵吸附末端",
                    },
                ]
            },
        )
        assert r_put.status_code == 200
        put_data = r_put.json()
        assert put_data["hardware_profile"]["peripherals"]["camera"]["status"] == "not_installed"
        assert put_data["hardware_profile"]["peripherals"]["suction_cup"]["installed"] is True
        assert "suction" in put_data["hardware_profile"]["available_capabilities"]
        assert any(u["name"] == "vision_inspect" for u in put_data["unavailable_tools"])

        # Persisted file exists inside tmp_path/data/
        persisted_file = tmp_path / "data" / "hardware_profile_custom.yaml"
        assert persisted_file.exists()
        assert "suction_cup" in persisted_file.read_text(encoding="utf-8")

        # 4. /api/v1/tools exposes hardware availability & MCP exposure flags
        r_tools = client.get("/api/v1/tools")
        assert r_tools.status_code == 200
        tools_map = {t["name"]: t for t in r_tools.json()["tools"]}
        assert tools_map["vision_inspect"]["hardware_available"] is False
        assert tools_map["vision_inspect"]["mcp_currently_exposed"] is False
        assert "camera" in tools_map["vision_inspect"]["missing_hardware"]
        assert tools_map["arm_control"]["hardware_available"] is True
        assert tools_map["arm_control"]["mcp_currently_exposed"] is True

        # 5. POST /api/v1/hardware/probe
        r_probe = client.post("/api/v1/hardware/probe")
        assert r_probe.status_code == 200
        assert r_probe.json()["ok"] is True
        assert isinstance(r_probe.json()["probe_results"], dict)

    # 6. Restart runtime -> persisted custom hardware profile & camera=False survive restart!
    rt2 = _make_agent_runtime(tmp_path)
    app2 = create_app(runtime=rt2, root_dir=REPO_ROOT)
    with TestClient(app2) as client2:
        r_hw2 = client2.get("/api/v1/hardware/profile")
        assert r_hw2.status_code == 200
        hw2 = r_hw2.json()["hardware_profile"]
        assert hw2["peripherals"]["camera"]["installed"] is False
        assert "suction_cup" in hw2["peripherals"]

        # Delete custom peripheral
        r_del = client2.delete("/api/v1/hardware/profile/suction_cup")
        assert r_del.status_code == 200
        assert "suction_cup" not in r_del.json()["hardware_profile"]["peripherals"]

        # Reset restores default camera=True
        r_reset = client2.post("/api/v1/hardware/profile/reset")
        assert r_reset.status_code == 200
        assert r_reset.json()["hardware_profile"]["peripherals"]["camera"]["installed"] is True


@pytest.mark.asyncio
async def test_headless_cli_hardware_slash_commands(tmp_path: Path) -> None:
    """Headless CliChannel supports /hardware, /hardware disable, /hardware probe, enable, reset."""
    rt = _make_agent_runtime(tmp_path)
    await rt.start()
    try:
        cli = CliChannel(LocalGatewayChannelTarget(rt.agent_gateway))

        _, out_show = await cli.handle_slash_command("/hardware")
        assert "camera" in out_show
        assert "gripper" in out_show

        _, out_dis = await cli.handle_slash_command("/hardware disable camera")
        assert "installed=False" in out_dis
        assert rt.hardware_profile.snapshot().peripherals["camera"].installed is False

        _, out_show2 = await cli.handle_slash_command("/hardware")
        assert "受限工具" in out_show2
        assert "vision_inspect" in out_show2

        _, out_probe = await cli.handle_slash_command("/hardware probe")
        assert "probed" in out_probe

        _, out_en = await cli.handle_slash_command("/hardware enable camera")
        assert "installed=True" in out_en
        assert rt.hardware_profile.snapshot().peripherals["camera"].installed is True

        _, out_rst = await cli.handle_slash_command("/hardware reset")
        assert "恢复默认" in out_rst
    finally:
        await rt.stop()

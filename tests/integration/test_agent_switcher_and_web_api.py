"""Integration tests for Web API: Agent Harness hot-switching, persistence, MCP Tokens,
Tools/SKILL.md CRUD, 6-section Context Preview, SSE `/api/v1/interact/stream`, and `/ws/agent`.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from rebot_agent.api.app import create_app
from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_runtime(tmp_path: Path) -> AgentRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "web_agent_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    return AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)


def test_agent_switcher_persistence_and_secret_zero_leakage(tmp_path: Path) -> None:
    """Web API hot-switches Harnesses, persists active choice, and never leaks secrets."""
    rt1 = _make_runtime(tmp_path)
    app1 = create_app(runtime=rt1, root_dir=REPO_ROOT)

    with TestClient(app1) as client:
        # 1. Initial harness status
        r_cfg = client.get("/api/v1/agent/config")
        assert r_cfg.status_code == 200
        cfg_data = r_cfg.json()
        assert cfg_data["active_harness"] == "pydantic_ai"
        harness_ids = {h["harness_id"] for h in cfg_data["harnesses"]}
        assert {"pydantic_ai", "claude_code", "codex", "external_mcp"}.issubset(harness_ids)

        # 2. Save a Harness API key override via PUT /api/v1/agent/config -> zero plaintext on disk/API/logs
        r_upd = client.put(
            "/api/v1/agent/config",
            json={
                "harnesses": {"codex": {"model": "gpt-5-codex"}},
                "harness_api_keys": {"codex": "sk-codex-ultra-secret-88888"},
            },
        )
        assert r_upd.status_code == 200
        assert "sk-codex-ultra-secret-88888" not in r_upd.text

        # 3. Hot switch harness pydantic_ai -> external_mcp -> persists in data/agent_custom.yaml
        r_sw = client.put(
            "/api/v1/agent/harness",
            json={"harness_id": "external_mcp", "task_policy": "cancel_active"},
        )
        assert r_sw.status_code == 200
        sw_data = r_sw.json()
        assert sw_data["previous_harness"] == "pydantic_ai"
        assert sw_data["active_harness"] == "external_mcp"
        assert sw_data["lease_epoch"] >= 2

        custom_yaml = (tmp_path / "data" / "agent_custom.yaml").read_text(encoding="utf-8")
        assert "active_harness: external_mcp" in custom_yaml
        assert "sk-codex-ultra-secret-88888" not in custom_yaml

        # Verify logs also never contain raw secret
        r_logs = client.get("/api/v1/logs")
        assert "sk-codex-ultra-secret-88888" not in r_logs.text

    # 4. Restart runtime -> persisted active_harness == external_mcp!
    rt2 = _make_runtime(tmp_path)
    app2 = create_app(runtime=rt2, root_dir=REPO_ROOT)
    with TestClient(app2) as client2:
        r_cfg2 = client2.get("/api/v1/agent/config")
        assert r_cfg2.status_code == 200
        assert r_cfg2.json()["active_harness"] == "external_mcp"


def test_mcp_tokens_tools_skills_docs_context_sse_and_ws_agent(tmp_path: Path) -> None:
    """Verify MCP Tokens, Atomic Tools, SKILL.md Docs, 6-Section Context Preview, SSE & WS /ws/agent."""
    rt = _make_runtime(tmp_path)
    app = create_app(runtime=rt, root_dir=REPO_ROOT)

    with TestClient(app) as client:
        # 1. MCP Token lifecycle + zero plaintext on disk/list/logs
        r_tok = client.post(
            "/api/v1/mcp/tokens",
            json={"label": "my-claude-desktop", "scope": "standard"},
        )
        assert r_tok.status_code == 200
        tok_body = r_tok.json()
        raw_token = tok_body["token"]
        tok_id = tok_body["record"]["token_id"]
        assert raw_token.startswith("rbt_ext_")

        r_list = client.get("/api/v1/mcp/tokens")
        assert r_list.status_code == 200
        assert raw_token not in r_list.text
        assert any(t["token_id"] == tok_id for t in r_list.json()["tokens"])

        tok_file = (tmp_path / "data" / "mcp_tokens.yaml").read_text(encoding="utf-8")
        assert raw_token not in tok_file

        r_del = client.delete(f"/api/v1/mcp/tokens/{tok_id}")
        assert r_del.status_code == 200

        # 2. Atomic Tools listing, toggle & sandbox test
        r_tools = client.get("/api/v1/tools")
        assert r_tools.status_code == 200
        tool_names = {t["name"] for t in r_tools.json()["tools"]}
        assert {"robot_state", "plan_execute", "arm_control", "gripper_control"}.issubset(tool_names)
        assert "reset_safety" not in tool_names

        r_test_tool = client.post(
            "/api/v1/tools/robot_state/test",
            json={"arguments": {"scope": "robot"}, "wait": True},
        )
        assert r_test_tool.status_code == 200
        assert r_test_tool.json()["ok"] is True
        assert r_test_tool.json()["data"]["safety"]["state"] == "SAFE_IDLE"

        # 3. SKILL.md Catalog & CRUD (never shadowed by wildcard /api/v1/skills/{skill_id:path})
        r_cat = client.get("/api/v1/skills/catalog")
        assert r_cat.status_code == 200
        cat_names = {s["name"] for s in r_cat.json()["skills"]}
        assert "b601-emotion" in cat_names
        assert {"pick-and-place", "tidy-desk"}.isdisjoint(cat_names)

        r_upsert = client.post(
            "/api/v1/skills/docs",
            json={
                "name": "web-custom-skill",
                "description": "Web 控制台新建测试技能",
                "body": "## 步骤\n先调用 `robot_state`。",
                "tags": ["web", "test"],
                "required_tools": ["robot_state"],
            },
        )
        assert r_upsert.status_code == 200
        assert r_upsert.json()["skill"]["name"] == "web-custom-skill"

        r_doc = client.get("/api/v1/skills/docs/web-custom-skill")
        assert r_doc.status_code == 200
        assert "robot_state" in r_doc.json()["skill"]["body"]

        r_del_doc = client.delete("/api/v1/skills/docs/web-custom-skill")
        assert r_del_doc.status_code == 200

        # 4. 6-Section Context Preview
        r_ctx = client.get(
            "/api/v1/context/preview",
            params={"session_id": "web_s1", "channel": "web", "text": "整理桌面"},
        )
        assert r_ctx.status_code == 200
        ctx_json = r_ctx.json()
        assert set(ctx_json["sections"].keys()) == {
            "1_system_prompt",
            "2_tool_definitions",
            "3_robot_state",
            "4_world_state",
            "5_task_context",
            "6_user_instruction",
        }
        assert ctx_json["approx_tokens"]["system_instructions"] > 50
        assert ctx_json["approx_tokens"]["dynamic_turn_context"] > 20

        # 5. SSE Streaming endpoint `/api/v1/interact/stream`
        r_sse = client.post(
            "/api/v1/interact/stream",
            json={
                "text": "回到初始位置",
                "session_id": "web_sse",
                "auto_confirm": True,
                "wait_for_completion": True,
            },
        )
        assert r_sse.status_code == 200
        assert "text/event-stream" in r_sse.headers["content-type"]
        sse_events = [
            json.loads(line[5:].strip())
            for line in r_sse.text.splitlines()
            if line.startswith("data:") and line[5:].strip()
        ]
        ev_types = [e.get("event_type") for e in sse_events]
        assert "tool_call" in ev_types
        assert "tool_result" in ev_types
        assert "turn_complete" in ev_types
        assert "result" in ev_types

        # 6. WebSocket `/ws/agent`
        with client.websocket_connect("/ws/agent") as ws:
            ws.send_json(
                {
                    "type": "turn",
                    "text": "看一下机械臂当前状态",
                    "session_id": "web_ws",
                    "wait_for_completion": True,
                }
            )
            ws_msgs = []
            while True:
                msg = ws.receive_json()
                ws_msgs.append(msg)
                if msg.get("type") in ("turn_result", "error"):
                    break
            assert any(m.get("type") == "stream_event" for m in ws_msgs)
            final = ws_msgs[-1]
            assert final["type"] == "turn_result"
            assert final["result"]["harness_id"] == "pydantic_ai"
            assert "SAFE_IDLE" in final["result"]["reply"]

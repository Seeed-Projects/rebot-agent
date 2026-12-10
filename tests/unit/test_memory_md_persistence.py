"""Tests for MEMORY.md persistent memory:
- Human-editable Markdown CRUD, hot-reload of manual edits, lossless custom section preservation
- Smart CJK+English near-duplicate upsert, token-budgeted relevance recall, and secret redaction
- Standalone MCP Server (`read_memory`/`save_memory`/`delete_memory` + `robot://memory` + scope auth)
- ContextBuilder Local & MCP state-source parity + Pydantic AI end-to-end memory flow
- Web REST API (`/api/v1/memory*`), restart persistence, and headless CLI `/memory` commands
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
from rebot_agent.context.state_source import LocalRobotStateSource, McpRobotStateSource
from rebot_agent.core.config import ContextConfig, MemoryConfig, load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.core.secrets import SecretStore
from rebot_agent.intent.conversation import ConversationManager
from rebot_agent.mcp_server.client import RobotMcpClient
from rebot_agent.mcp_server.server import RobotMcpServer
from rebot_agent.memory.store import MemoryStore
from rebot_agent.robot_runtime.lease import LeaseScope
from rebot_agent.robot_runtime.runtime import RobotRuntime

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_robot_runtime(tmp_path: Path) -> RobotRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "mem_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    return RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)


def _make_agent_runtime(tmp_path: Path) -> AgentRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "mem_agent_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    return AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)


def test_memory_store_crud_dedup_human_edit_hot_reload_and_secret_redaction(
    tmp_path: Path,
) -> None:
    """Verify pure MEMORY.md persistence, dedup, manual edit hot-reload, secret scrubbing & budget recall."""
    data_dir = tmp_path / "data"
    secrets = SecretStore(data_dir=data_dir)
    secrets.set_secret("MY_LLM_KEY", "sk-live-super-secret-value-987654321")

    store = MemoryStore(
        MemoryConfig(max_prompt_chars=420, max_prompt_lines=30),
        data_dir=data_dir,
        secrets=secrets,
    )
    assert store.path == data_dir / "memory" / "MEMORY.md"
    assert store.path.exists()

    # 1. Save entries & verify Markdown on disk
    r1 = store.save_entry("用户习惯把陶瓷水杯放在桌面右侧休息区", category="preferences", pinned=True)
    assert r1["action"] == "created"
    r2 = store.save_entry("抓细长黑色签字笔前先刷新一次视觉定位", category="lessons")
    assert r2["action"] == "created"

    raw_on_disk = store.path.read_text(encoding="utf-8")
    assert "## User Preferences" in raw_on_disk
    assert "[pin]" in raw_on_disk
    assert "用户习惯把陶瓷水杯放在桌面右侧休息区" in raw_on_disk

    # 2. Near-duplicate in same category updates in-place instead of duplicating
    r1_dup = store.save_entry("用户习惯把陶瓷水杯放在桌面右侧休息区域", category="preferences")
    assert r1_dup["action"] == "updated"
    assert r1_dup["deduplicated"] is True
    assert r1_dup["entry"]["memory_id"] == r1["entry"]["memory_id"]
    assert store.snapshot().total_entries == 2

    # 3. Secret redaction (Hard Invariant #6): pure secret rejected, inline secret redacted
    with pytest.raises(ValueError, match="Refusing to store secrets"):
        store.save_entry("sk-live-super-secret-value-987654321")

    r_scrub = store.save_entry("模型调试备注 sk-live-super-secret-value-987654321 请勿外传", category="notes")
    assert r_scrub["redacted_secret"] is True
    assert "sk-live-super-secret-value-987654321" not in store.path.read_text(encoding="utf-8")

    # 4. Human directly edits MEMORY.md externally -> hot-reloaded & custom section preserved on next save!
    current = store.path.read_text(encoding="utf-8")
    store.path.write_text(
        current + "\n## Custom Morning Rules\n- 早上不要移动左侧的咖啡壶\n",
        encoding="utf-8",
    )
    snap_hot = store.snapshot()
    assert any("咖啡壶" in e.content for e in snap_hot.entries)

    # Saving another managed entry preserves the human custom section losslessly
    store.save_entry("蓝色积木优先收纳到左侧收纳区", category="workspace")
    after_save = store.path.read_text(encoding="utf-8")
    assert "## Custom Morning Rules" in after_save
    assert "早上不要移动左侧的咖啡壶" in after_save

    # 5. Token-budgeted CJK query recall prioritizes pinned + query-relevant entries when over budget
    distinct_notes = [
        "周一下午需要整理文件架上的合同文件夹并按日期归档",
        "周二例会前请检查麦克风阵列电源线是否连接稳固",
        "周三实验室展示时将演示样品摆放到中央展示台",
        "周四下午清理键盘周围的便利贴和散落回形针",
        "周五下班前执行机械臂自动回位并关闭照明补光灯",
        "充电线和转接头统一收纳在桌面最右侧抽屉格子里",
        "遥控器和激光翻页笔使用完后放回显示器下方托盘",
        "笔记本电脑散热支架边缘属于禁碰区域避免机械臂触碰",
        "临时快递包裹先放在门口地上不要直接堆到机械臂工作区",
        "打印出来的标定板图纸平整夹在透明文件夹中防止褶皱",
    ]
    for note in distinct_notes:
        store.save_entry(note, category="notes")

    slice_cup = store.build_prompt_slice(query="帮我找咖啡壶和水杯")
    assert slice_cup["truncated"] is True
    assert slice_cup["included_entries"] < slice_cup["total_entries"]
    assert "陶瓷水杯" in slice_cup["markdown"]
    assert "咖啡壶" in slice_cup["markdown"]
    assert "memory_manage" in slice_cup["markdown"]

    # 6. Fresh MemoryStore reload reads exact persisted MEMORY.md
    store2 = MemoryStore(MemoryConfig(), data_dir=data_dir, secrets=secrets)
    assert store2.snapshot().total_entries == store.snapshot().total_entries


@pytest.mark.asyncio
async def test_memory_mcp_tools_resource_context_builder_and_pydantic_ai_end_to_end(
    tmp_path: Path,
) -> None:
    """Verify MCP memory tools, robot://memory resource, READ_ONLY scope block,
    ContextBuilder Local/MCP parity, and Pydantic AI end-to-end save/read/delete flow.
    """
    rrt = _make_robot_runtime(tmp_path)
    await rrt.start()
    mcp_srv = RobotMcpServer(rrt, host="127.0.0.1", port=0)
    await mcp_srv.start_background_http()

    try:
        full_tok, _ = mcp_srv.tokens.issue_external_token(label="mem_full", scope=LeaseScope.FULL_MOTION)
        ro_tok, _ = mcp_srv.tokens.issue_external_token(label="mem_ro", scope=LeaseScope.READ_ONLY)
        rrt.leases.acquire("external_mcp", holder_type="external_mcp", scope=LeaseScope.FULL_MOTION)

        client = RobotMcpClient(mcp_srv.mcp_url, token=full_tok)
        tools = {t["name"] for t in await client.list_tools()}
        assert "memory_manage" in tools

        # Save via real Streamable HTTP MCP tool
        sv = await client.call_tool(
            "memory_manage",
            {
                "action": "save",
                "content": "机械臂递水杯时速度请保持温和",
                "category": "preferences",
                "pinned": True,
            },
        )
        assert sv["ok"] is True
        mem_id = sv["data"]["entry"]["memory_id"]

        # Read via MCP resource robot://memory
        async with httpx2.AsyncClient(
            headers={"Authorization": f"Bearer {full_tok}"}, timeout=10.0
        ) as hclient:
            async with streamable_http_client(mcp_srv.mcp_url, http_client=hclient) as streams:
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    uris = {str(r.uri) for r in (await session.list_resources()).resources}
                    assert "robot://memory" in uris
                    m_res = await session.read_resource("robot://memory")  # type: ignore[arg-type]
                    payload = json.loads(m_res.contents[0].text)  # type: ignore[union-attr]
                    assert any(e["memory_id"] == mem_id for e in payload["entries"])

        # READ_ONLY token can read memory, CANNOT mutate via save
        ro_client = RobotMcpClient(mcp_srv.mcp_url, token=ro_tok)
        ro_read = await ro_client.call_tool("memory_manage", {"action": "read"})
        assert ro_read["ok"] is True
        assert ro_read["data"]["total_entries"] == 1
        ro_write = await ro_client.call_tool("memory_manage", {"action": "save", "content": "should fail"})
        assert ro_write["ok"] is False

        # Local & MCP ContextBuilder both inject the exact same persistent_memory slice
        conv = ConversationManager()
        local_ctx = await ContextBuilder(
            LocalRobotStateSource(rrt), conv, config=ContextConfig()
        ).build(session_id="s-mem", user_text="把水杯递给我", channel="cli")
        remote_ctx = await ContextBuilder(
            McpRobotStateSource(client), conv, config=ContextConfig()
        ).build(session_id="s-mem", user_text="把水杯递给我", channel="cli")

        assert "温和" in local_ctx.persistent_memory["markdown"]
        assert local_ctx.persistent_memory["markdown"] == remote_ctx.persistent_memory["markdown"]
        assert "[PERSISTENT_MEMORY" in local_ctx.render_dynamic_turn_context()
        assert "MEMORY.md" in local_ctx.system_prompt

        # Delete via MCP
        dl = await client.call_tool("memory_manage", {"action": "delete", "memory_id": mem_id})
        assert dl["ok"] is True
        assert rrt.memory.snapshot().total_entries == 0
    finally:
        await mcp_srv.stop_background_http()
        await rrt.stop()

    # End-to-end Pydantic AI simulation memory conversation
    rt = _make_agent_runtime(tmp_path)
    await rt.start()
    try:
        r_save = await rt.handle_user_input("记住我喜欢把水杯放在桌面右侧", session_id="mem-ai")
        assert "MEMORY.md" in r_save["reply"] or "记住" in r_save["reply"]
        assert rt.memory.snapshot().total_entries == 1

        r_read = await rt.handle_user_input("查看记忆", session_id="mem-ai")
        assert "水杯" in r_read["reply"]

        r_del = await rt.handle_user_input("忘掉水杯", session_id="mem-ai")
        assert "删除" in r_del["reply"]
        assert rt.memory.snapshot().total_entries == 0
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_memory_web_api_and_headless_cli_persistence_across_restart(tmp_path: Path) -> None:
    """Verify /api/v1/memory* REST CRUD, raw Markdown save, restart survival, and CLI `/memory`."""
    rt1 = _make_agent_runtime(tmp_path)
    app1 = create_app(runtime=rt1, root_dir=REPO_ROOT)

    with TestClient(app1) as client:
        r_get0 = client.get("/api/v1/memory")
        assert r_get0.status_code == 200
        assert r_get0.json()["total_entries"] == 0

        r_add = client.post(
            "/api/v1/memory/entries",
            json={"content": "左侧收纳区专门放蓝色积木", "category": "workspace", "pinned": True},
        )
        assert r_add.status_code == 200
        mid = r_add.json()["entry"]["memory_id"]

        r_search = client.get("/api/v1/memory", params={"query": "蓝色积木"})
        assert r_search.status_code == 200
        assert len(r_search.json()["entries"]) == 1

        # Raw edit adds a manual bullet and strips secrets
        raw_md = r_add.json()["memory"]["raw_markdown"] + "\n## User Preferences\n- 播报语速保持自然简短\n"
        r_raw = client.put("/api/v1/memory/raw", json={"raw_markdown": raw_md})
        assert r_raw.status_code == 200
        assert r_raw.json()["memory"]["total_entries"] == 2

        # Context preview includes persistent_memory
        r_ctx = client.get("/api/v1/context/preview", params={"text": "把蓝色积木放好"})
        assert r_ctx.status_code == 200
        assert "蓝色积木" in r_ctx.json()["persistent_memory"]["markdown"]

    # Restart runtime on same tmp_path -> MEMORY.md persists cleanly
    rt2 = _make_agent_runtime(tmp_path)
    app2 = create_app(runtime=rt2, root_dir=REPO_ROOT)
    with TestClient(app2) as client2:
        r_after = client2.get("/api/v1/memory")
        assert r_after.status_code == 200
        assert r_after.json()["total_entries"] == 2

        r_del = client2.delete(f"/api/v1/memory/entries/{mid}")
        assert r_del.status_code == 200
        assert r_del.json()["memory"]["total_entries"] == 1

        r_clr = client2.delete("/api/v1/memory")
        assert r_clr.status_code == 200
        assert r_clr.json()["memory"]["total_entries"] == 0

    # Headless CLI `/memory` slash commands
    rt3 = _make_agent_runtime(tmp_path)
    await rt3.start()
    try:
        cli = CliChannel(LocalGatewayChannelTarget(rt3.agent_gateway))
        _, out_add = await cli.handle_slash_command("/memory add preferences 我习惯轻拿轻放")
        assert "已保存记忆" in out_add

        _, out_list = await cli.handle_slash_command("/memory")
        assert "轻拿轻放" in out_list

        _, out_find = await cli.handle_slash_command("/memory search 轻放")
        assert "轻拿轻放" in out_find

        _, out_del = await cli.handle_slash_command("/memory delete 轻放")
        assert "已删除 1 条" in out_del

        _, out_clr = await cli.handle_slash_command("/memory clear")
        assert "已清空" in out_clr
    finally:
        await rt3.stop()

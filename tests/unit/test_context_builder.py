"""Unit tests for the explicit 6-section Context Builder (Local & MCP state sources)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rebot_agent.context.builder import ContextBuilder
from rebot_agent.context.state_source import LocalRobotStateSource, McpRobotStateSource
from rebot_agent.core.config import ContextConfig, load_config
from rebot_agent.intent.conversation import ConversationManager, ConversationTurn
from rebot_agent.mcp_server.client import RobotMcpClient
from rebot_agent.mcp_server.server import RobotMcpServer
from rebot_agent.robot_runtime.lease import LeaseScope
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.world.models import UtteranceDoaRecord

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_robot_runtime(tmp_path: Path) -> RobotRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "ctx_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    return RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)


@pytest.mark.asyncio
async def test_context_builder_all_six_sections_and_channel_style(tmp_path: Path) -> None:
    rrt = _make_robot_runtime(tmp_path)
    await rrt.start()
    try:
        # Store a fake secret to verify zero leakage into Context Bundle
        rrt.secrets.set_secret("test_secret_ref", "sk-super-secret-context-test-99999")
        rrt.world.record_utterance_doa(
            UtteranceDoaRecord(
                utterance_id="utt-001",
                raw_doa_deg=110,
                adjusted_doa_deg=115,
                vad_active=True,
            )
        )

        conv = ConversationManager()
        conv.add_turn("s1", ConversationTurn(role="user", text="你好", modality="voice"))
        conv.add_turn("s1", ConversationTurn(role="assistant", text="你好，我已就绪。", modality="voice"))

        builder = ContextBuilder(
            LocalRobotStateSource(rrt),
            conv,
            config=ContextConfig(max_history_turns=6),
        )

        # Voice channel context
        voice_ctx = await builder.build(
            session_id="s1",
            user_text="帮我把桌上的积木放到左侧收纳区",
            channel="voice",
            utterance_id="utt-001",
            doa_deg=115,
            loaded_skills=["grasp-wrist-rgb"],
        )

        # Verify all 6 required sections exist and are populated
        assert voice_ctx.system_prompt
        assert "1 到 3 句短话" in voice_ctx.system_prompt
        assert "Direct Tool Calling" in voice_ctx.system_prompt
        assert "Plan-and-Execute" in voice_ctx.system_prompt

        assert len(voice_ctx.tool_definitions) >= 10
        tool_names = {t["name"] for t in voice_ctx.tool_definitions}
        assert {
            "robot_state",
            "plan_execute",
            "arm_control",
            "gripper_control",
            "play_emotion",
            "interaction_control",
            "vision_inspect",
            "task_control",
            "skill_manage",
            "memory_manage",
        }.issubset(tool_names)
        assert "reset_safety" not in tool_names

        assert voice_ctx.robot_state["safety"]["state"] == "SAFE_IDLE"
        assert "ee_pose" in voice_ctx.robot_state["arm"]
        assert "age_sec" in voice_ctx.robot_state["arm"]
        assert "calibration" in voice_ctx.robot_state

        assert "objects" in voice_ctx.world_state
        assert "objects_is_fresh" in voice_ctx.world_state
        assert voice_ctx.world_state["latest_doa"]["utterance_id"] == "utt-001"

        assert voice_ctx.task_context["loaded_skills"] == ["grasp-wrist-rgb"]
        assert isinstance(voice_ctx.task_context["recent_tasks"], list)
        assert isinstance(voice_ctx.skill_catalog, list)
        assert any(s["name"] == "grasp-wrist-rgb" for s in voice_ctx.skill_catalog)
        assert any(s["name"] == "b601-emotion" for s in voice_ctx.skill_catalog)

        assert voice_ctx.user_instruction["text"] == "帮我把桌上的积木放到左侧收纳区"
        assert voice_ctx.user_instruction["channel"] == "voice"
        assert voice_ctx.user_instruction["doa_deg"] == 115
        assert len(voice_ctx.user_instruction["history"]) == 2

        # Preview & rendered prompt sanity + zero secret leakage
        preview = voice_ctx.to_preview_dict()
        assert set(preview["sections"].keys()) == {
            "1_system_prompt",
            "2_tool_definitions",
            "3_robot_state",
            "4_world_state",
            "5_task_context",
            "6_user_instruction",
        }
        assert preview["approx_tokens"]["system_instructions"] > 50
        assert preview["approx_tokens"]["dynamic_turn_context"] > 20

        rendered = (
            voice_ctx.render_system_instructions()
            + "\n"
            + voice_ctx.render_dynamic_turn_context(include_history=True)
        )
        assert "sk-super-secret-context-test-99999" not in rendered
        assert "LIVE_ROBOT_CONTEXT_SNAPSHOT" in rendered
        assert '"robot_state"' in rendered
        assert '"world_state"' in rendered
        assert '"task_context"' in rendered

        # Text/CLI channel switches away from TTS-only style
        cli_ctx = await builder.build(session_id="s1", user_text="查看状态", channel="cli")
        assert "1 到 3 句短话" not in cli_ctx.system_prompt
        assert "文本 / 命令行通道" in cli_ctx.system_prompt
    finally:
        await rrt.stop()


@pytest.mark.asyncio
async def test_mcp_state_source_matches_local_state_source(tmp_path: Path) -> None:
    """Remote McpRobotStateSource over standalone HTTP produces the same 6-section context."""
    rrt = _make_robot_runtime(tmp_path)
    await rrt.start()
    mcp_srv = RobotMcpServer(rrt, host="127.0.0.1", port=0)
    await mcp_srv.start_background_http()
    try:
        lease = rrt.leases.acquire("remote_ctx", holder_type="harness", scope=LeaseScope.FULL_MOTION)
        token, _ = mcp_srv.tokens.issue_ephemeral_token(
            caller_id="remote_ctx",
            caller_type="harness",
            scope=LeaseScope.FULL_MOTION,
            lease_epoch=lease.epoch,
        )
        client = RobotMcpClient(mcp_srv.mcp_url, token=token)
        conv = ConversationManager()

        local_builder = ContextBuilder(LocalRobotStateSource(rrt), conv)
        remote_builder = ContextBuilder(McpRobotStateSource(client), conv)

        local_ctx = await local_builder.build(session_id="cmp", user_text="检查机械臂", channel="cli")
        remote_ctx = await remote_builder.build(session_id="cmp", user_text="检查机械臂", channel="cli")

        assert remote_ctx.robot_state["safety"]["state"] == local_ctx.robot_state["safety"]["state"]
        assert set(remote_ctx.world_state["objects"].keys()) == set(local_ctx.world_state["objects"].keys())
        assert {t["name"] for t in remote_ctx.tool_definitions} == {
            t["name"] for t in local_ctx.tool_definitions
        }
        assert {s["name"] for s in remote_ctx.skill_catalog} == {
            s["name"] for s in local_ctx.skill_catalog
        }
    finally:
        await mcp_srv.stop_background_http()
        await rrt.stop()

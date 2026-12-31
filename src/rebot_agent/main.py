"""CLI entry point for rebot-agent.

Supports FULLY DECOUPLED HEADLESS operation (no Web frontend required!) as well as
the optional Web Management Console:
- `rebot-agent mcp-server`    : Standalone Robot Runtime + Safety + Robot MCP Server (:8001/mcp or stdio)
- `rebot-agent gateway`       : Standalone Agent Gateway + 6-section Context Builder (:8002)
- `rebot-agent voice-channel` : Standalone Voice Channel (ReSpeaker -> local or external Agent)
- `rebot-agent run`           : Headless all-in-one CLI (RobotRuntime + MCP + Gateway + optional Voice + REPL, NO Web!)
- `rebot-agent chat`          : Interactive CLI REPL connecting to Gateway/MCP or standalone
- `rebot-agent cmd "..."`     : Single-shot CLI command control
- `rebot-agent serve`         : Full-stack convenience mode (independent MCP Server :8001 + Web Console :8000)
- `rebot-agent skill ...`     : Skill package developer toolchain
- `rebot-agent voice ...`     : ReSpeaker DoA & openWakeWord utilities
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import httpx
import uvicorn

from rebot_agent.agent.gateway import AgentGateway
from rebot_agent.agent.http_server import create_gateway_http_app
from rebot_agent.api.app import create_app
from rebot_agent.channels.base import HttpGatewayChannelTarget, LocalGatewayChannelTarget
from rebot_agent.channels.cli_channel import CliChannel
from rebot_agent.channels.voice_channel import VoiceChannel
from rebot_agent.context.builder import ContextBuilder
from rebot_agent.context.state_source import McpRobotStateSource
from rebot_agent.core.config import load_config
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.core.secrets import SecretStore
from rebot_agent.intent.conversation import ConversationManager
from rebot_agent.mcp_server.client import RobotMcpClient
from rebot_agent.mcp_server.server import RobotMcpServer
from rebot_agent.models.router import ModelRouter
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.skills.package_manager import SkillPackageManager
from rebot_agent.skills.registry import SkillRegistry
from rebot_agent.skills.sdk.scaffold import scaffold_tool
from rebot_agent.voice.respeaker_doa import DEFAULT_VID, ReSpeakerDoaReader
from rebot_agent.voice.sherpa_kws import download_sherpa_kws_model
from rebot_agent.voice.wakeword import download_openwakeword_models


def _handle_skill_cmd(args: argparse.Namespace) -> int:
    root = Path.cwd()
    cfg = load_config(args.config, root_dir=root)

    if args.skill_cmd == "init":
        out_dir = Path(args.dir) if args.dir else (root / "my_skills" / args.skill_id.replace(".", "_"))
        keywords = [k.strip() for k in args.keywords.split(",") if k.strip()] if args.keywords else None
        created = SkillPackageManager.scaffold_skill(
            out_dir,
            skill_id=args.skill_id,
            name=args.name or args.skill_id,
            description=args.description,
            author=args.author,
            category=args.category,
            implementation_mode=args.mode,
            trigger_keywords=keywords,
        )
        print(f"Created skill scaffold at: {created}")
        print(f"Next: uv run rebot-agent skill validate {created}")
        return 0

    if args.skill_cmd == "validate":
        pm = SkillPackageManager(cfg, SkillRegistry(), EventBus(), root_dir=root)
        report = pm.validate_directory(Path(args.path), ignore_dev_tests=True)
        if not report.valid:
            print("VALIDATION FAILED:")
            for err in report.errors:
                print(f"  - {err}")
            return 1
        assert report.meta is not None and report.manifest is not None
        print(
            f"VALIDATION PASSED: {report.meta.skill_id} v{report.meta.version} "
            f"(mode={report.meta.implementation_mode}, safety={report.manifest.safety_level.value})"
        )
        for warn in report.warnings:
            print(f"  [WARN] {warn}")
        return 0

    if args.skill_cmd == "pack":
        src = Path(args.path)
        out = Path(args.output) if args.output else None
        zip_path, sha, meta = SkillPackageManager.pack_directory(src, out)
        print(f"Packed skill '{meta.skill_id}' v{meta.version}:")
        print(f"  Archive : {zip_path}")
        print(f"  SHA-256 : {sha}")
        return 0

    if args.skill_cmd == "install":
        pm = SkillPackageManager(cfg, SkillRegistry(), EventBus(), root_dir=root)
        target = Path(args.source)
        if target.is_dir():
            res = pm.install_from_directory(target, origin="local_dir", allow_override=True)
        else:
            res = pm.install_from_zip_bytes(target.read_bytes(), origin="uploaded", allow_override=True)
        sk = res["skill"]
        print(f"Installed skill '{sk['skill_id']}' v{sk['version']} -> {res['install_path']}")
        return 0

    if args.skill_cmd == "uninstall":
        reg = SkillRegistry()
        pm = SkillPackageManager(cfg, reg, EventBus(), root_dir=root)
        pm.load_installed_skills()
        res = pm.uninstall(args.skill_id)
        print(f"Uninstalled '{args.skill_id}': removed={res['removed']}")
        return 0

    if args.skill_cmd == "list":
        reg = SkillRegistry()
        pm = SkillPackageManager(cfg, reg, EventBus(), root_dir=root)
        loaded = pm.load_installed_skills()
        if not loaded:
            print(f"No dynamically installed skills found in {pm.installed_dir}")
        else:
            print(f"Installed skills ({len(loaded)}) in {pm.installed_dir}:")
            for sid in loaded:
                m = reg.get_manifest(sid)
                print(f"  - {m.skill_id:28s} v{m.version:8s} [{m.implementation_mode}] {m.name}")
        return 0

    if args.skill_cmd == "publish":
        zip_path = Path(args.zip_file)
        if not zip_path.exists():
            print(f"File not found: {zip_path}", file=sys.stderr)
            return 1
        url = args.url or cfg.skills.registry_publish_url
        if not url:
            print("Error: --url or skills.registry_publish_url is required.", file=sys.stderr)
            return 1
        headers = {"Authorization": f"Bearer {args.token}"} if args.token else {}
        with zip_path.open("rb") as fh:
            resp = httpx.post(
                url,
                headers=headers,
                files={"package": (zip_path.name, fh, "application/zip")},
                timeout=30.0,
            )
            resp.raise_for_status()
        print(f"Published {zip_path.name} -> {url} (HTTP {resp.status_code})")
        return 0

    return 1


def _handle_voice_cmd(args: argparse.Namespace) -> int:
    root = Path.cwd()
    cfg = load_config(args.config, root_dir=root)

    if args.voice_cmd == "doa":
        vid = args.vid if args.vid is not None else cfg.voice.doa_usb_vid
        pid = args.pid if args.pid is not None else cfg.voice.doa_usb_pid
        offset = args.offset if args.offset is not None else cfg.voice.doa_angle_offset_deg
        reader = ReSpeakerDoaReader(vid=vid, pid=pid, angle_offset_deg=offset)
        try:
            first = True
            while True:
                reading = reader.read(include_azimuth=args.azimuth)
                if not reading.available:
                    print(reading.error, file=sys.stderr)
                    if args.once:
                        return 1
                else:
                    if first:
                        print(
                            f"Connected ReSpeaker VID={reading.vendor_id}, PID={reading.product_id}, "
                            f"VERSION={reading.firmware_version or 'unknown'}"
                        )
                        first = False
                    line = (
                        f"SPEECH_DETECTED: {int(reading.speech_detected)}, "
                        f"DOA_VALUE: {reading.doa_deg}°"
                    )
                    if reading.adjusted_doa_deg != reading.doa_deg:
                        line += f" (adjusted: {reading.adjusted_doa_deg}°)"
                    if args.azimuth and reading.azimuth_deg:
                        line += f", AEC_AZIMUTH_DEG: {reading.azimuth_deg}"
                    print(line, flush=True)
                    if args.once:
                        return 0
                time.sleep(max(0.05, float(args.interval)))
        except KeyboardInterrupt:
            return 0
        finally:
            reader.close()

    if args.voice_cmd == "download-wakewords":
        raw_dir = cfg.voice.wake_word_models_dir.strip()
        if raw_dir:
            mdir = Path(raw_dir) if Path(raw_dir).is_absolute() else (root / raw_dir)
        else:
            data_dir = Path(cfg.system.data_dir)
            if not data_dir.is_absolute():
                data_dir = root / data_dir
            mdir = data_dir / "wakeword_models"
        targets = args.models or list(cfg.voice.wake_word_models)
        res = download_openwakeword_models(targets, mdir)
        print(
            f"openWakeWord models ready in {res['models_dir']}: "
            f"downloaded={res['downloaded']}, skipped={res['skipped']}"
        )
        if res["unknown"]:
            print(f"Unknown built-in model names ignored: {res['unknown']}", file=sys.stderr)
        return 0

    if args.voice_cmd == "download-sherpa-kws":
        data_dir = Path(cfg.system.data_dir)
        if not data_dir.is_absolute():
            data_dir = root / data_dir
        mdir = data_dir / "models" / "sherpa_kws"
        res = download_sherpa_kws_model(mdir, force=bool(args.force))
        print(
            f"Sherpa-ONNX KWS model ready in {res['model_dir']}: "
            f"downloaded={res['downloaded']}, bytes={res['size_bytes']}"
        )
        return 0

    return 1


async def _run_mcp_server(args: argparse.Namespace) -> int:
    root = Path.cwd()
    cfg = load_config(args.config, root_dir=root, calibration_path=getattr(args, "calibration", "") or None)
    robot_rt = RobotRuntime(config=cfg, root_dir=root)
    mcp_srv = RobotMcpServer(
        robot_rt,
        host=args.host or cfg.mcp.host,
        port=args.port if args.port is not None else cfg.mcp.port,
    )
    await robot_rt.start()
    try:
        if args.transport == "stdio":
            await mcp_srv.serve_stdio()
            return 0
        url = await mcp_srv.start_background_http()
        print(f"Robot Runtime + MCP Server listening at {url}", flush=True)
        print(f"Internal bootstrap token (export REBOT_MCP_TOKEN): {mcp_srv.internal_token}", flush=True)
        try:
            while mcp_srv.running_http:
                await asyncio.sleep(0.5)
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        return 0
    finally:
        await mcp_srv.stop_background_http()
        await robot_rt.stop()


async def _run_gateway(args: argparse.Namespace) -> int:
    root = Path.cwd()
    cfg = load_config(args.config, root_dir=root)
    if args.harness:
        cfg.agent.active_harness = args.harness
    data_dir = Path(cfg.system.data_dir)
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    token = args.mcp_token or os.getenv("REBOT_MCP_TOKEN", "").strip()
    mcp_url = args.mcp_url or f"http://{cfg.mcp.host}:{cfg.mcp.port}{cfg.mcp.mount_path}"
    client = RobotMcpClient(mcp_url, token=token)
    secrets = SecretStore(data_dir=data_dir)
    bus = EventBus()
    metrics = MetricsCollector()
    models = ModelRouter(cfg, secrets, bus, metrics)
    convs = ConversationManager()
    ctx_builder = ContextBuilder(McpRobotStateSource(client), convs, cfg.context)
    gw = AgentGateway(
        config=cfg.agent,
        context_builder=ctx_builder,
        conversations=convs,
        data_dir=data_dir,
        secrets=secrets,
        event_bus=bus,
        model_router=models,
        mcp_client=client,
    )
    app = create_gateway_http_app(gw)
    host = args.host or cfg.agent.gateway_host
    port = args.port if args.port is not None else cfg.agent.gateway_port
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level=cfg.system.log_level.lower()))
    print(f"Standalone Agent Gateway listening on http://{host}:{port} -> MCP {mcp_url}", flush=True)
    await server.serve()
    return 0


async def _run_voice_channel(args: argparse.Namespace) -> int:
    root = Path.cwd()
    cfg = load_config(args.config, root_dir=root)
    data_dir = Path(cfg.system.data_dir)
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    secrets = SecretStore(data_dir=data_dir)
    bus = EventBus()
    bus.bind_loop(asyncio.get_running_loop())
    metrics = MetricsCollector()

    mcp_token = args.mcp_token or os.getenv("REBOT_MCP_TOKEN", "").strip()
    mcp_client = RobotMcpClient(args.mcp_url, token=mcp_token) if args.mcp_url else None
    target = HttpGatewayChannelTarget(
        args.agent_url,
        mcp_client=mcp_client,
        api_token=args.agent_token or os.getenv("REBOT_AGENT_TOKEN", "").strip(),
    )
    vch = VoiceChannel(
        config=cfg.voice,
        secrets=secrets,
        event_bus=bus,
        target=target,
        metrics=metrics,
        data_dir=data_dir,
        root_dir=root,
    )
    snap = await vch.start_hardware_listening(session_id=args.session)
    print(
        f"Standalone VoiceChannel listening (input={snap.get('input_device')}, "
        f"agent_url={args.agent_url}, session={args.session})",
        flush=True,
    )
    try:
        while True:
            await asyncio.sleep(1.0)
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 0
    finally:
        await vch.close()


async def _run_headless_all(args: argparse.Namespace) -> int:
    """Headless full-system runner: RobotRuntime + MCP Server + AgentGateway + optional Voice + CLI (NO Web!)."""
    root = Path.cwd()
    cfg = load_config(args.config, root_dir=root, calibration_path=getattr(args, "calibration", "") or None)
    if args.harness:
        cfg.agent.active_harness = args.harness
    if args.mcp_port is not None:
        cfg.mcp.port = args.mcp_port

    rt = AgentRuntime(config=cfg, root_dir=root)
    await rt.start(start_mcp_http=True)
    print(
        f"ReBot Headless System started | harness={rt.agent_gateway.active_harness_id} "
        f"| MCP={rt.mcp_server.mcp_url} | safety={rt.safety.state.value}",
        flush=True,
    )
    try:
        if args.with_voice:
            await rt.voice_channel.start_hardware_listening(session_id=f"{args.session}_voice")
            print("VoiceChannel hardware listening enabled.", flush=True)
        cli_ch = CliChannel(LocalGatewayChannelTarget(rt.agent_gateway), session_id=args.session)
        await cli_ch.run_repl(auto_confirm=args.auto_confirm, wait_for_completion=True)
        return 0
    finally:
        await rt.stop()


async def _run_chat_or_cmd(args: argparse.Namespace, *, one_shot_text: str | None = None) -> int:
    root = Path.cwd()
    cfg = load_config(args.config, root_dir=root, calibration_path=getattr(args, "calibration", "") or None)
    if getattr(args, "harness", None):
        cfg.agent.active_harness = args.harness

    if args.gateway_url:
        mcp_client = (
            RobotMcpClient(args.mcp_url, token=args.mcp_token or os.getenv("REBOT_MCP_TOKEN", "").strip())
            if getattr(args, "mcp_url", "")
            else None
        )
        target = HttpGatewayChannelTarget(args.gateway_url, mcp_client=mcp_client)
        cli_ch = CliChannel(target, session_id=args.session)
        if one_shot_text is not None:
            res = await cli_ch.execute_command(
                one_shot_text,
                auto_confirm=args.auto_confirm,
                wait_for_completion=args.wait,
                stream_to_stdout=not args.json,
            )
            if args.json:
                print(json.dumps(res.model_dump(), ensure_ascii=False, indent=2))
            return 0
        await cli_ch.run_repl(auto_confirm=args.auto_confirm, wait_for_completion=True)
        return 0

    # Standalone self-contained headless execution (no external daemon, no Web frontend)
    rt = AgentRuntime(config=cfg, root_dir=root)
    need_http = cfg.agent.active_harness in ("claude_code", "codex", "external_mcp")
    await rt.start(start_mcp_http=need_http)
    try:
        cli_ch = CliChannel(LocalGatewayChannelTarget(rt.agent_gateway), session_id=args.session)
        if one_shot_text is not None:
            res = await cli_ch.execute_command(
                one_shot_text,
                auto_confirm=args.auto_confirm,
                wait_for_completion=args.wait,
                stream_to_stdout=not args.json,
            )
            if args.json:
                print(json.dumps(res.model_dump(), ensure_ascii=False, indent=2))
            return 0
        await cli_ch.run_repl(auto_confirm=args.auto_confirm, wait_for_completion=True)
        return 0
    finally:
        await rt.stop()


def cli() -> None:
    parser = argparse.ArgumentParser(
        prog="rebot-agent",
        description="Seeed reBot Arm Embodied AI Agent Framework CLI (Headless & Web)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. Full-stack convenience mode (independent MCP Server :8001 + optional Web Console :8000)
    serve_p = sub.add_parser("serve", help="Start Robot MCP Server + Agent Gateway + Web Management Console")
    serve_p.add_argument("--config", default="configs/default.yaml", help="Path to YAML config file")
    serve_p.add_argument(
        "--calibration",
        default="",
        help="Optional calibration YAML/JSON file override (or env REBOT_CALIBRATION_PATH)",
    )
    serve_p.add_argument("--host", default=None, help="Web Console bind host override")
    serve_p.add_argument("--port", type=int, default=None, help="Web Console bind port override")
    serve_p.add_argument("--mcp-port", type=int, default=None, help="Standalone Robot MCP Server port override")

    # 2. Headless all-in-one runner (ZERO Web frontend!)
    run_p = sub.add_parser("run", help="Run full headless system (RobotRuntime + MCP + AgentGateway + CLI; NO Web)")
    run_p.add_argument("--config", default="configs/default.yaml", help="Config path")
    run_p.add_argument(
        "--calibration",
        default="",
        help="Optional calibration YAML/JSON file override (or env REBOT_CALIBRATION_PATH)",
    )
    run_p.add_argument("--harness", default=None, help="Active harness: pydantic_ai | claude_code | codex | external_mcp")
    run_p.add_argument("--mcp-port", type=int, default=None, help="Robot MCP Server port (default 8001)")
    run_p.add_argument("--with-voice", action="store_true", help="Also start ReSpeaker VoiceChannel listening")
    run_p.add_argument("--session", default="cli_headless", help="Session ID")
    run_p.add_argument("--auto-confirm", action="store_true", help="Auto-confirm fragile/high-risk tasks")

    # 3. Decoupled standalone Robot Runtime + MCP Server daemon
    mcp_p = sub.add_parser("mcp-server", help="Run standalone headless Robot Runtime + Robot MCP Server (HTTP or stdio)")
    mcp_p.add_argument("--config", default="configs/default.yaml", help="Config path")
    mcp_p.add_argument(
        "--calibration",
        default="",
        help="Optional calibration YAML/JSON file override (or env REBOT_CALIBRATION_PATH)",
    )
    mcp_p.add_argument("--host", default=None, help="Bind host (default 127.0.0.1)")
    mcp_p.add_argument("--port", type=int, default=None, help="Bind port (default 8001)")
    mcp_p.add_argument("--transport", choices=["http", "stdio"], default="http", help="MCP transport")

    # 4. Decoupled standalone Agent Gateway daemon
    gw_p = sub.add_parser("gateway", help="Run standalone headless Agent Gateway + Context Builder connected over MCP")
    gw_p.add_argument("--config", default="configs/default.yaml", help="Config path")
    gw_p.add_argument("--host", default=None, help="Gateway bind host (default 127.0.0.1)")
    gw_p.add_argument("--port", type=int, default=None, help="Gateway bind port (default 8002)")
    gw_p.add_argument("--mcp-url", default="", help="Standalone Robot MCP URL (e.g. http://127.0.0.1:8001/mcp)")
    gw_p.add_argument("--mcp-token", default="", help="Bearer token for Robot MCP Server (or env REBOT_MCP_TOKEN)")
    gw_p.add_argument("--harness", default=None, help="Initial active harness")

    # 5. Decoupled standalone Voice Channel daemon
    vc_p = sub.add_parser("voice-channel", help="Run standalone VoiceChannel connected to local or external Agent")
    vc_p.add_argument("--config", default="configs/default.yaml", help="Config path")
    vc_p.add_argument("--agent-url", default="http://127.0.0.1:8002", help="Agent Gateway or External Bridge URL")
    vc_p.add_argument("--agent-token", default="", help="Optional Bearer token for Agent endpoint")
    vc_p.add_argument("--mcp-url", default="", help="Optional direct Robot MCP URL for fast local stop/DoA")
    vc_p.add_argument("--mcp-token", default="", help="Optional Bearer token for Robot MCP Server")
    vc_p.add_argument("--session", default="respeaker_live", help="Voice session ID")

    # 6. CLI interactive chat & single-shot cmd
    chat_p = sub.add_parser("chat", help="Interactive headless CLI chat controlling the Agent")
    chat_p.add_argument("--config", default="configs/default.yaml", help="Config path")
    chat_p.add_argument(
        "--calibration",
        default="",
        help="Optional calibration YAML/JSON file override (or env REBOT_CALIBRATION_PATH)",
    )
    chat_p.add_argument("--gateway-url", default="", help="Connect to running Agent Gateway URL (omit for standalone)")
    chat_p.add_argument("--mcp-url", default="", help="Optional Robot MCP URL for direct /stop & /estop")
    chat_p.add_argument("--mcp-token", default="", help="Optional MCP Bearer token")
    chat_p.add_argument("--harness", default=None, help="Harness override in standalone mode")
    chat_p.add_argument("--session", default="cli_default", help="Session ID")
    chat_p.add_argument("--auto-confirm", action="store_true", help="Auto-confirm high-risk tasks")

    cmd_p = sub.add_parser("cmd", help="Send a single command to the Agent from CLI")
    cmd_p.add_argument("instruction", help="Natural language instruction to send")
    cmd_p.add_argument("--config", default="configs/default.yaml", help="Config path")
    cmd_p.add_argument(
        "--calibration",
        default="",
        help="Optional calibration YAML/JSON file override (or env REBOT_CALIBRATION_PATH)",
    )
    cmd_p.add_argument("--gateway-url", default="", help="Connect to running Agent Gateway URL (omit for standalone)")
    cmd_p.add_argument("--mcp-url", default="", help="Optional Robot MCP URL")
    cmd_p.add_argument("--mcp-token", default="", help="Optional MCP Bearer token")
    cmd_p.add_argument("--harness", default=None, help="Harness override in standalone mode")
    cmd_p.add_argument("--session", default="cli_cmd", help="Session ID")
    cmd_p.add_argument("--wait", action="store_true", default=True, help="Wait for task completion (default true)")
    cmd_p.add_argument("--no-wait", dest="wait", action="store_false", help="Return immediately after task submission")
    cmd_p.add_argument("--auto-confirm", action="store_true", help="Auto-confirm high-risk tasks")
    cmd_p.add_argument("--json", action="store_true", help="Output structured JSON result")

    # 7. Skill package developer toolchain
    tool_p = sub.add_parser("tool", help="Built-in tool development")
    tool_init = tool_p.add_subparsers(dest="tool_cmd", required=True).add_parser("init")
    tool_init.add_argument("name")

    skill_p = sub.add_parser("skill", help="Skill package developer toolchain (init/validate/pack/install/uninstall)")
    skill_p.add_argument("--config", default="configs/default.yaml", help="Config path")
    skill_sub = skill_p.add_subparsers(dest="skill_cmd", required=True)

    init_p = skill_sub.add_parser("init", help="Scaffold a new installable skill package")
    init_p.add_argument("skill_id", help="Dotted skill ID, e.g. community.desk_tap")
    init_p.add_argument("--name", default="", help="Human readable skill name")
    init_p.add_argument("--description", default="自定义机械臂扩展技能")
    init_p.add_argument("--author", default="developer")
    init_p.add_argument("--category", default="manipulation")
    init_p.add_argument("--mode", default="mock", choices=["mock", "hardware", "hybrid"])
    init_p.add_argument("--keywords", default="", help="Comma-separated natural language trigger keywords")
    init_p.add_argument("--dir", default="", help="Output directory")

    val_p = skill_sub.add_parser("validate", help="Run manifest & AST safety audit on a skill folder")
    val_p.add_argument("path", help="Path to skill directory")

    pack_p = skill_sub.add_parser("pack", help="Validate and pack a skill folder into a .zip package")
    pack_p.add_argument("path", help="Path to skill directory")
    pack_p.add_argument("--output", default="", help="Optional output .zip file path")

    inst_p = skill_sub.add_parser("install", help="Install a skill from .zip or directory")
    inst_p.add_argument("source", help="Path to .zip archive or skill directory")

    uninst_p = skill_sub.add_parser("uninstall", help="Uninstall an installed skill")
    uninst_p.add_argument("skill_id", help="Installed skill_id to remove")

    skill_sub.add_parser("list", help="List persisted dynamically installed skills")

    pub_p = skill_sub.add_parser("publish", help="Upload a packed .zip skill to a remote Skill Hub server")
    pub_p.add_argument("zip_file", help="Path to packed .zip archive")
    pub_p.add_argument("--url", default="", help="Remote publish endpoint URL")
    pub_p.add_argument("--token", default="", help="Bearer auth token")

    # 8. Voice hardware utilities
    voice_p = sub.add_parser("voice", help="ReSpeaker DoA and openWakeWord local wake-word tools")
    voice_p.add_argument("--config", default="configs/default.yaml", help="Config path")
    voice_sub = voice_p.add_subparsers(dest="voice_cmd", required=True)

    doa_p = voice_sub.add_parser("doa", help="Read Direction of Arrival (DoA) from ReSpeaker XVF3800 over USB")
    doa_p.add_argument("--vid", type=lambda x: int(x, 0), default=None, help=f"USB VID (default: 0x{DEFAULT_VID:04x})")
    doa_p.add_argument("--pid", type=lambda x: int(x, 0), default=None, help="Optional USB PID")
    doa_p.add_argument("--interval", type=float, default=0.5, help="Polling interval in seconds")
    doa_p.add_argument("--offset", type=float, default=None, help="Mounting angle offset in degrees")
    doa_p.add_argument("--azimuth", action="store_true", help="Also print 4-beam AEC_AZIMUTH_VALUES")
    doa_p.add_argument("--once", action="store_true", help="Read once and exit")

    dl_p = voice_sub.add_parser("download-wakewords", help="Download openWakeWord ONNX feature & wake-word models")
    dl_p.add_argument("models", nargs="*", help="Model names (e.g. hey_jarvis alexa)")

    sherpa_p = voice_sub.add_parser(
        "download-sherpa-kws",
        help="Download Sherpa-ONNX bilingual (zh/en) streaming KWS model",
    )
    sherpa_p.add_argument("--force", action="store_true", help="Re-download even if model exists")

    # 9. Optional standalone MuJoCo physics & camera simulator (zero dependency for real-robot deployments)
    sim_p = sub.add_parser(
        "sim-mujoco",
        help="Launch standalone MuJoCo B601 simulator & camera bridge (requires optional `[sim]` extra)",
    )
    sim_p.add_argument("--model", default="b601_dm", choices=["b601_dm", "b601_rs"], help="Robot model preset")
    sim_p.add_argument("--config", default="", help="Optional YAML config to read mujoco_xml_path / port")
    sim_p.add_argument(
        "--scene",
        "--xml",
        dest="scene",
        default="",
        help="Optional custom MJCF XML path override (alias: --xml)",
    )
    sim_p.add_argument("--host", default="127.0.0.1", help="Bridge HTTP bind host")
    sim_p.add_argument("--port", type=int, default=8765, help="Bridge HTTP bind port")
    sim_p.add_argument("--headless", action="store_true", help="Disable native 3D viewer (EGL offscreen + web dashboard only)")
    sim_p.add_argument(
        "--export-calibration",
        default="",
        help="Export exact analytical camera intrinsics & hand-eye extrinsics from the MuJoCo scene to a YAML/JSON file and exit",
    )
    sim_p.add_argument("--calib-width", type=int, default=640, help="Camera width used for --export-calibration (default 640)")
    sim_p.add_argument("--calib-height", type=int, default=480, help="Camera height used for --export-calibration (default 480)")

    args = parser.parse_args()
    if args.command == "serve":
        root = Path.cwd()
        cfg = load_config(args.config, root_dir=root, calibration_path=args.calibration or None)
        if args.mcp_port is not None:
            cfg.mcp.port = args.mcp_port
        rt = AgentRuntime(config=cfg, root_dir=root)
        app = create_app(runtime=rt, root_dir=root, start_mcp_http=True)
        uvicorn.run(
            app,
            host=args.host or cfg.system.host,
            port=args.port or cfg.system.port,
            log_level=cfg.system.log_level.lower(),
        )
    elif args.command == "run":
        sys.exit(asyncio.run(_run_headless_all(args)))
    elif args.command == "mcp-server":
        sys.exit(asyncio.run(_run_mcp_server(args)))
    elif args.command == "gateway":
        sys.exit(asyncio.run(_run_gateway(args)))
    elif args.command == "voice-channel":
        sys.exit(asyncio.run(_run_voice_channel(args)))
    elif args.command == "chat":
        sys.exit(asyncio.run(_run_chat_or_cmd(args, one_shot_text=None)))
    elif args.command == "cmd":
        sys.exit(asyncio.run(_run_chat_or_cmd(args, one_shot_text=args.instruction)))
    elif args.command == "tool":
        print(scaffold_tool(Path.cwd(), args.name))
    elif args.command == "skill":
        sys.exit(_handle_skill_cmd(args))
    elif args.command == "voice":
        sys.exit(_handle_voice_cmd(args))
    elif args.command == "sim-mujoco":
        from urllib.parse import urlparse

        from rebot_agent.sim.mujoco_server import export_mujoco_scene_calibration, run_mujoco_sim_cli

        root = Path.cwd()
        xml_override = (args.scene or "").strip() or None
        bind_host = args.host
        bind_port = args.port
        if args.config:
            cfg = load_config(args.config, root_dir=root)
            t = dict(cfg.hardware.transport or {})
            if not xml_override and t.get("mujoco_xml_path"):
                xml_override = str(t["mujoco_xml_path"])
            if t.get("sim_server_url") and args.port == 8765 and args.host == "127.0.0.1":
                parsed_u = urlparse(str(t["sim_server_url"]))
                if parsed_u.hostname:
                    bind_host = parsed_u.hostname
                if parsed_u.port:
                    bind_port = int(parsed_u.port)
        if (args.export_calibration or "").strip():
            out_path = export_mujoco_scene_calibration(
                output_path=args.export_calibration.strip(),
                model_variant=args.model,
                xml_path=xml_override,
                width=int(args.calib_width),
                height=int(args.calib_height),
                root_dir=root,
            )
            suggested_cfg = args.config or (
                "configs/sim_mujoco_b601_dm_6dof.yaml"
                if xml_override and Path(xml_override).name == "b601_dm_complex_6dof.xml"
                else "configs/sim_mujoco_b601_dm.yaml"
            )
            print(f"[rebot-agent sim-mujoco] 已导出仿真免标定参数文件: {out_path}", flush=True)
            print("启动时传入示例:", flush=True)
            print(
                f"  uv run rebot-agent serve --config {suggested_cfg} "
                f"--calibration {args.export_calibration.strip()}",
                flush=True,
            )
            sys.exit(0)
        sys.exit(
            run_mujoco_sim_cli(
                model_variant=args.model,
                xml_path=xml_override,
                host=bind_host,
                port=bind_port,
                headless=bool(args.headless),
                root_dir=root,
            )
        )


if __name__ == "__main__":
    cli()

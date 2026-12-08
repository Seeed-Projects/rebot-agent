"""CLI entry point for rebot-agent (serve / skill developer toolchain)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import httpx
import uvicorn

from rebot_agent.api.app import create_app
from rebot_agent.core.config import load_config
from rebot_agent.core.event_bus import EventBus
from rebot_agent.skills.package_manager import SkillPackageManager
from rebot_agent.skills.registry import SkillRegistry
from rebot_agent.voice.respeaker_doa import DEFAULT_VID, ReSpeakerDoaReader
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
            name=args.name,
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
        report = pm.validate_directory(Path(args.path))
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

    return 1


def cli() -> None:
    parser = argparse.ArgumentParser(
        prog="rebot-agent",
        description="Seeed reBot Arm Embodied AI Agent Framework CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start FastAPI backend & Web Management Console")
    serve_p.add_argument("--config", default="configs/default.yaml", help="Path to YAML config file")
    serve_p.add_argument("--host", default=None, help="Bind host override")
    serve_p.add_argument("--port", type=int, default=None, help="Bind port override")

    skill_p = sub.add_parser("skill", help="Skill package developer toolchain (init/validate/pack/install/uninstall)")
    skill_p.add_argument("--config", default="configs/default.yaml", help="Config path")
    skill_sub = skill_p.add_subparsers(dest="skill_cmd", required=True)

    init_p = skill_sub.add_parser("init", help="Scaffold a new installable skill package")
    init_p.add_argument("skill_id", help="Dotted skill ID, e.g. community.desk_tap")
    init_p.add_argument("--name", required=True, help="Human readable skill name")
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

    voice_p = sub.add_parser("voice", help="ReSpeaker DoA and openWakeWord local wake-word tools")
    voice_p.add_argument("--config", default="configs/default.yaml", help="Config path")
    voice_sub = voice_p.add_subparsers(dest="voice_cmd", required=True)

    doa_p = voice_sub.add_parser("doa", help="Read Direction of Arrival (DoA) from ReSpeaker XVF3800 over USB")
    doa_p.add_argument("--vid", type=lambda x: int(x, 0), default=None, help=f"USB VID (default: 0x{DEFAULT_VID:04x})")
    doa_p.add_argument("--pid", type=lambda x: int(x, 0), default=None, help="Optional USB PID (auto-discover if omitted)")
    doa_p.add_argument("--interval", type=float, default=0.5, help="Polling interval in seconds (default: 0.5)")
    doa_p.add_argument("--offset", type=float, default=None, help="Mounting angle offset in degrees")
    doa_p.add_argument("--azimuth", action="store_true", help="Also print 4-beam AEC_AZIMUTH_VALUES")
    doa_p.add_argument("--once", action="store_true", help="Read once and exit")

    dl_p = voice_sub.add_parser("download-wakewords", help="Download openWakeWord ONNX feature & wake-word models")
    dl_p.add_argument("models", nargs="*", help="Model names (e.g. hey_jarvis alexa); omit to download configured models")

    args = parser.parse_args()
    if args.command == "serve":
        root = Path.cwd()
        cfg = load_config(args.config, root_dir=root)
        app = create_app(config_path=args.config, root_dir=root)
        uvicorn.run(
            app,
            host=args.host or cfg.system.host,
            port=args.port or cfg.system.port,
            log_level=cfg.system.log_level.lower(),
        )
    elif args.command == "skill":
        sys.exit(_handle_skill_cmd(args))
    elif args.command == "voice":
        sys.exit(_handle_voice_cmd(args))


if __name__ == "__main__":
    cli()

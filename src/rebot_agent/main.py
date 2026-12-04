"""CLI entry point for rebot-agent (serve / skill developer toolchain)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx
import uvicorn

from rebot_agent.api.app import create_app
from rebot_agent.core.config import load_config
from rebot_agent.core.event_bus import EventBus
from rebot_agent.skills.package_manager import SkillPackageManager
from rebot_agent.skills.registry import SkillRegistry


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


if __name__ == "__main__":
    cli()

"""Unit & integration tests for dynamic skill package lifecycle:
- scaffold -> validate -> pack -> install (.zip) -> hot natural-language invocation -> export -> uninstall
- AST static security auditing (blocks eval, os.system, safety tampering, unguarded motion)
- Zip-Slip archive attack protection
- Built-in skill override & automatic built-in restoration on uninstall
- Remote Skill Hub catalog fetch, SHA-256 verification (valid & tampered), and persistence across restarts
- Full FastAPI upload/catalog/install/export/uninstall endpoints
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rebot_agent.api.app import create_app
from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.executor.engine import TaskState
from rebot_agent.skills.package_manager import SkillPackageManager, audit_skill_source_ast

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_ast_security_audit_blocks_dangerous_patterns() -> None:
    # 1. Blocks eval / exec / os.system
    errs1, _ = audit_skill_source_ast("import os\nos.system('rm -rf /')\n", "evil.py")
    assert any("Forbidden OS/subprocess" in e for e in errs1)

    errs2, _ = audit_skill_source_ast("x = eval('1+1')\n", "evil2.py")
    assert any("Forbidden dynamic execution" in e for e in errs2)

    # 2. Blocks tampering with SafetySupervisor internals
    errs3, _ = audit_skill_source_ast("def f(ctx):\n    ctx.safety.stop()\n    ctx.safety._estop_latched = False\n")
    assert len(errs3) >= 2

    # 3. Blocks direct robot motion without execute_guarded_motion
    errs4, _ = audit_skill_source_ast("def f(ctx, pose):\n    return ctx.robot.move_pose(pose)\n")
    assert any("execute_guarded_motion" in e for e in errs4)

    # 4. Allows guarded motion via asyncio.to_thread
    errs5, _ = audit_skill_source_ast(
        "async def f(ctx, cmd, pose):\n"
        "    return await asyncio.to_thread(ctx.safety.execute_guarded_motion, cmd, lambda s: ctx.robot.move_pose(pose))\n"
    )
    assert errs5 == []


def test_zip_slip_archive_rejected(tmp_path: Path) -> None:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.skills.installed_dir = str(tmp_path / "installed")
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../escape.py", "print('evil')")
    with pytest.raises(ValueError, match="Zip-Slip"):
        rt.skill_packages.install_from_zip_bytes(buf.getvalue())


@pytest.mark.asyncio
async def test_scaffold_pack_hot_install_persist_override_and_uninstall(tmp_path: Path) -> None:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.skills.installed_dir = str(tmp_path / "installed")

    # 1. Scaffold, validate & pack a custom skill
    dev_dir = tmp_path / "dev_skill"
    SkillPackageManager.scaffold_skill(
        dev_dir,
        skill_id="community.custom_bow",
        name="自定义致敬",
        description="开发测试技能",
        implementation_mode="hybrid",
        trigger_keywords=["自定义致敬", "行礼"],
    )
    zip_path, sha, meta = SkillPackageManager.pack_directory(dev_dir)
    assert meta.skill_id == "community.custom_bow"

    # 2. Hot-install into running AgentRuntime -> immediate natural language invocation without restart!
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)
    await rt.start()
    try:
        inst = rt.skill_packages.install_from_zip_bytes(
            zip_path.read_bytes(), origin="uploaded", expected_sha256=sha
        )
        assert inst["ok"] is True
        assert inst["skill"]["origin"] == "uploaded"
        assert inst["skill"]["removable"] is True

        # Invoke smoothly via natural language trigger keyword (hot-synced into ToolRegistry + MCP)
        res = await rt.handle_user_input("请向来宾行礼", wait_for_completion=True)
        assert res["task"] is not None
        assert res["task"]["state"] == TaskState.SUCCEEDED.value
        assert res["task"]["plan"]["steps"][0]["skill_id"] == "community.custom_bow"
        assert res["intent"]["route_source"] in {"pydantic_ai", "dynamic_skill_registry"}

        # Export installed zip works
        exported_bytes, fname = rt.skill_packages.export_installed_zip("community.custom_bow")
        assert fname.endswith(".zip") and len(exported_bytes) > 100
    finally:
        await rt.stop()

    # 3. Persistence across runtime restart
    rt2 = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)
    await rt2.start()
    try:
        assert rt2.skills.get("community.custom_bow") is not None
        assert rt2.skills.get_manifest("community.custom_bow").origin == "uploaded"

        # Uninstall cleanly removes it
        un = rt2.skill_packages.uninstall("community.custom_bow")
        assert un["removed"] is True
        assert rt2.skills.get("community.custom_bow") is None

        # Built-in core skill cannot be uninstalled
        with pytest.raises(ValueError, match="built-in"):
            rt2.skill_packages.uninstall("arm.control")

        # 4. Overriding a built-in skill & auto-restoring built-in on uninstall
        override_dir = tmp_path / "override_arm"
        SkillPackageManager.scaffold_skill(
            override_dir,
            skill_id="arm.control",
            name="实机定制机械臂控制插件",
            description="覆盖内置机械臂控制技能",
            implementation_mode="hardware",
        )
        ov_zip, _, _ = SkillPackageManager.pack_directory(override_dir)
        ov_res = rt2.skill_packages.install_from_zip_bytes(ov_zip.read_bytes(), origin="uploaded")
        assert ov_res["skill"]["overrides_builtin"] is True
        assert rt2.skills.get_manifest("arm.control").implementation_mode == "hardware"

        un_ov = rt2.skill_packages.uninstall("arm.control")
        assert un_ov["restored_builtin"] is True
        assert rt2.skills.get_manifest("arm.control").origin == "builtin"
        assert rt2.skills.get_manifest("arm.control").implementation_mode == "hybrid"
    finally:
        await rt2.stop()


def test_web_api_upload_remote_hub_install_invoke_and_uninstall(tmp_path: Path) -> None:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "test.db")
    cfg.skills.installed_dir = str(tmp_path / "installed")
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)
    app = create_app(runtime=rt, root_dir=REPO_ROOT)

    with TestClient(app) as client:
        # 1. Fetch remote/sample Skill Hub catalog
        cat = client.get("/api/v1/skills/remote/catalog")
        assert cat.status_code == 200
        cat_data = cat.json()
        ids = {s["skill_id"] for s in cat_data["skills"]}
        assert "community.desk_tap" in ids
        assert "community.stretch_break" in ids

        # 2. One-click install from Skill Hub (verifies SHA-256 + AST + hot loads)
        r_inst = client.post("/api/v1/skills/install/remote", json={"skill_id": "community.desk_tap"})
        assert r_inst.status_code == 200
        assert r_inst.json()["skill"]["origin"] == "remote"

        # 3. Immediately use it via natural language without restarting!
        chat = client.post(
            "/api/v1/interact/text",
            json={"text": "帮我敲两下桌子提醒一下", "session_id": "hub_s", "wait_for_completion": True},
        )
        assert chat.status_code == 200
        assert chat.json()["task"]["state"] == "SUCCEEDED"

        # 4. Export installed skill as .zip
        exp = client.get("/api/v1/skills/community.desk_tap/export")
        assert exp.status_code == 200
        assert exp.headers["content-type"] == "application/zip"
        exported_zip = exp.content

        # 5. Uninstall via REST API
        rm = client.delete("/api/v1/skills/community.desk_tap")
        assert rm.status_code == 200
        assert rm.json()["removed"] is True

        # 6. Re-install via Web multipart .zip upload
        up = client.post(
            "/api/v1/skills/install/upload",
            files={"file": ("community.desk_tap-0.1.0.zip", exported_zip, "application/zip")},
            data={"allow_override": "true"},
        )
        assert up.status_code == 200
        assert up.json()["skill"]["origin"] == "uploaded"

        # 7. SHA-256 mismatch rejection test
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            rt.skill_packages.install_from_zip_bytes(exported_zip, expected_sha256="0" * 64)

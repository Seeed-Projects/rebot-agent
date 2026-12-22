"""Example standalone test for a custom installable skill package."""

from __future__ import annotations

from pathlib import Path

import pytest

from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.executor.engine import TaskState
from rebot_agent.skills.package_manager import SkillPackageManager

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.asyncio
async def test_starter_skill_install_and_run(tmp_path: Path) -> None:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "starter_test.db")
    cfg.skills.installed_dir = str(tmp_path / "installed")
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)
    await rt.start()
    try:
        package = SkillPackageManager.scaffold_skill(
            tmp_path / "starter", skill_id="community.starter", name="向访客致意"
        )
        res = rt.skill_packages.install_from_directory(package, origin="local_dir")
        assert res["ok"] is True

        # Invoke directly via natural language trigger keyword
        out = await rt.handle_user_input("请帮我向访客致意", wait_for_completion=True)
        assert out["task"]["state"] == TaskState.SUCCEEDED.value
    finally:
        await rt.stop()

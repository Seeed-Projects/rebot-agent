"""Public tool contracts in simulation and offline B601 configuration."""

import hashlib
import json
from pathlib import Path

import pytest

from rebot_agent.core.config import AppConfig
from rebot_agent.robot_runtime.runtime import RobotRuntime


def isolated_config(root, simulation=True):
    config = AppConfig()
    config.system.data_dir = str(root / "data")
    config.system.sqlite_path = str(root / "runtime.db")
    config.skills.installed_dir = str(root / "installed")
    if not simulation:
        config.hardware.adapter = "rebot_b601_dm"
        config.grasp.enabled = True
    return config


def contracts(runtime):
    return {
        row["canonical_id"]: [
            row["name"],
            row["execution_mode"],
            row["safety_level"],
            row["side_effect_level"],
            row["required_hardware"],
            row["mcp_exposed"],
            hashlib.sha256(
                json.dumps([row["input_schema"], row["output_schema"]], sort_keys=True).encode()
            ).hexdigest(),
        ]
        for row in runtime.tool_registry.list_with_status()
    }


@pytest.mark.parametrize("simulation", [True, False])
async def test_existing_contracts(tmp_path, simulation):
    runtime = RobotRuntime(isolated_config(tmp_path, simulation), root_dir=tmp_path)
    try:
        expected = json.loads(Path(__file__).with_name("tool_contracts.json").read_text())
        assert contracts(runtime) == expected["mock" if simulation else "offline"]
    finally:
        await runtime.stop()

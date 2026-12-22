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
        baseline = expected["mock" if simulation else "offline"]
        current = contracts(runtime)
        assert {key: current.get(key) for key in baseline} == baseline
        if not simulation:
            assert all(not key.startswith("sim.") for key in current)
    finally:
        await runtime.stop()


def test_discovery_order_conflicts_missing_and_cycles():
    from types import SimpleNamespace

    from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
    from rebot_agent.robot_runtime.capabilities.discovery import CapabilityLoader
    from rebot_agent.robot_runtime.capabilities.provider import Provider
    from rebot_agent.robot_runtime.tools.models import ToolSpec
    from rebot_agent.robot_runtime.tools.registry import ToolRegistry
    from rebot_agent.skills.registry import SkillRegistry

    registry = ToolRegistry(SkillRegistry())
    context = CapabilityContext(SimpleNamespace(tool_registry=registry))
    events = []

    def make(name, *deps):
        def register(ctx):
            events.append(name)
            ctx.registry.register_native(
                ToolSpec(name=name, canonical_id=f"demo.{name}", title=name, description=name),
                lambda args, caller: None,
            )

        return Provider(f"demo.{name}", name, register, deps, close=lambda ctx: events.append("-" + name))

    loader = CapabilityLoader(context)
    loader.providers = [
        make("second", "demo.first"),
        make("left", "demo.right"),
        make("right", "demo.left"),
        make("missing", "demo.absent"),
        make("first"),
    ]
    loader.register_all()
    assert "cycle" in loader.unavailable["demo.left"]
    assert "demo.absent" in loader.unavailable["demo.missing"]
    loader.lifecycle.close()
    loader.lifecycle.close()
    assert events == ["first", "second", "-second", "-first"]
    for other in (Provider("demo.a", "b", lambda ctx: None), Provider("demo.b", "a", lambda ctx: None)):
        loader.providers = [make("a"), other]
        with pytest.raises(ValueError, match="Duplicate"):
            loader.register_all()


def test_no_cross_provider_or_framework_imports():
    import ast

    src = Path(__file__).resolve().parents[1] / "src/rebot_agent"
    for path in src.rglob("*.py"):
        relative = path.relative_to(src)
        if relative.parts[0] not in ("robot_runtime", "tools", "safety", "agent", "api", "mcp_server"):
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            modules = []
            if isinstance(node, ast.ImportFrom):
                modules.append(node.module or "")
                if relative.parts[0] == "tools":
                    assert node.level <= 1, path
            elif isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            for module in modules:
                assert not module.startswith(("rebot_agent.tools.", "rebot_agent.skills.builtin")), path
            if isinstance(node, ast.Name):
                assert node.id not in {"BUILTIN_SKILL_MCP_NAMES", "register_builtin_runtime_tools"}, path
    adapter = src / "agent/adapters/pydantic_ai_adapter.py"
    baseline = json.loads(Path(__file__).with_name("tool_contracts.json").read_text())
    names = {row[0] for mode in baseline.values() for row in mode.values()}
    for node in ast.walk(ast.parse(adapter.read_text())):
        if isinstance(node, ast.Constant):
            assert node.value not in names


async def test_untrusted_sources_and_ambiguous_commands(tmp_path):
    from rebot_agent.agent.intent_context import IntentContext
    from rebot_agent.agent.local_model import _route
    from rebot_agent.context.models import AgentContextBundle

    rt = RobotRuntime(isolated_config(tmp_path), root_dir=tmp_path)
    try:
        folder = rt.skill_manager.custom_skills_dir / "untrusted"
        folder.mkdir()
        marker = tmp_path / "executed"
        code = f"open({str(marker)!r}, 'w').close()\neval('1')\n"
        (folder / "provider.py").write_text(code)
        (folder / "SKILL.md").write_text(
            "---\nname: untrusted\ndescription: test\nentry_point: test_entry:Example\n---\n"
        )
        (folder / "test_entry.py").write_text(code)
        rt.skill_manager.refresh()
        assert "AST" in rt.skill_manager.load_errors["untrusted"]
        assert not marker.exists()

        defs = [{"name": name, "trigger_keywords": ["same"]} for name in ("a", "b")]
        bundle = AgentContextBundle(system_prompt="", tool_definitions=defs)
        result = _route(IntentContext(bundle, {"a", "b"}, True, "same"), [])
        assert result.parts[0].part_kind == "text"
    finally:
        await rt.stop()

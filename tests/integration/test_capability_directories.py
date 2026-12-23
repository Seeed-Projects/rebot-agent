"""Cold imports from an isolated source tree, without an editable-install fallback."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(root, *args):
    result = subprocess.run(
        [sys.executable, "-B", *args],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_independent_directories(tmp_path):
    for source in ("src/rebot_agent", "skills/builtin", "configs"):
        shutil.copytree(ROOT / source, tmp_path / source, ignore=shutil.ignore_patterns("__pycache__"))
    tools = tmp_path / "src/rebot_agent/tools"
    run(tmp_path, "-c", PROBE)
    for path in sorted(tools.glob("*/*/provider.py")):
        package = path.parent
        parked = tmp_path / "parked"
        package.rename(parked)
        try:
            run(tmp_path, "-c", PROBE, package.parent.name, package.name)
        finally:
            parked.rename(package)
    emotion = tmp_path / "skills/builtin/b601-emotion"
    emotion.rename(tmp_path / "parked")
    run(tmp_path, "-c", PROBE, "skill", "play_emotion")
    (tmp_path / "parked").rename(emotion)
    run(tmp_path, "-c", PROBE, "restored")

    def files():
        return {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = files()
    run(tmp_path, "-m", "rebot_agent.main", "tool", "init", "echo_test")
    after = files()
    assert before.items() <= after.items()
    added = after.keys() - before.keys()
    assert added and all(p.is_relative_to("src/rebot_agent/tools/builtin/echo_test") for p in added)
    skill = tmp_path / "skills/builtin/echo-demo"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: echo-demo\ndescription: Greet\nrequired_tools: [runtime.echo_test]\n---\nGreet."
    )
    assert files().keys() - after.keys() == {Path("skills/builtin/echo-demo/SKILL.md")}
    run(tmp_path, "-c", PROBE, "example")
    run(tmp_path, "-m", "rebot_agent.main", "skill", "init", "community.my_skill")
    for cmd in ("validate", "pack"):
        run(tmp_path, "-m", "rebot_agent.main", "skill", cmd, "my_skills/community_my_skill")
    assert list((tmp_path / "my_skills").glob("*.zip"))


PROBE = """
import asyncio, json, sys
from pathlib import Path
from rebot_agent.context.prompts import build_tool_usage_guide
from rebot_agent.core.config import AppConfig
from rebot_agent.mcp_server.server import RobotMcpServer
from rebot_agent.robot_runtime import runtime

root = Path.cwd()
assert Path(runtime.__file__).is_relative_to(root)
args = sys.argv[1:]
removed = args[1] if len(args) == 2 else None

async def check(mock):
    config = AppConfig()
    if not mock:
        config.hardware.adapter = "rebot_b601_dm"
        config.grasp.enabled = True
        config.grasp.rgbd.enabled = True
        assert not config.hardware.layer1_safety_record.verified
    rt = runtime.RobotRuntime(config, root_dir=root)
    try:
        if mock:
            await rt.start()
        rows = rt.tool_registry.list_with_status()
        names = {r["name"]:r["canonical_id"] for r in rows}
        path = root / f"baseline-{mock}.json"
        server = RobotMcpServer(rt)
        if removed in ("robot_state", "task_control", "skill_manage"):
            import httpx
            transport = httpx.ASGITransport(app=server.build_asgi_app())
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
                response = await http.get("/runtime/state", headers={"Authorization": "Bearer " + server.internal_token})
                assert response.status_code == 503 and response.json()["error_code"] == "UNKNOWN_TOOL"
            await rt.soft_stop_all(reason="test internal stop")
        async with server.open_in_memory_client() as client:
            exposed = {item.name for item in (await client.list_tools()).tools}
        if not args:
            path.write_text(json.dumps(names))
        elif args == ["example"]:
            assert "echo_test" in exposed
            assert rt.skill_manager.load_skill("echo-demo").available
            result = await rt.call_tool("echo_test", {})
            assert result.ok and result.data == {"message":"Hello"}, result
            assert "Call echo_test" in build_tool_usage_guide(rows)
            rt.tool_registry.set_mcp_exposed("echo_test", False)
            async with server.open_in_memory_client() as client:
                assert (await client.call_tool("echo_test", {})).is_error
            rt.tool_registry.set_enabled("echo_test", False)
            assert not rt.skill_manager.load_skill("echo-demo").available
        else:
            expected = json.loads(path.read_text())
            if removed:
                canonical = expected.pop(removed)
                assert removed not in exposed
                assert not (await rt.call_tool(removed, {})).ok
                for skill in rt.skill_manager.get_catalog():
                    if set(skill.required_tools) & {removed, canonical}:
                        assert not skill.available and skill.unavailable_reason, skill
                if canonical == "manipulation.grasp_wrist_rgb":
                    assert "grasp_wrist_rgb(target_query=物体描述" not in build_tool_usage_guide(rows)
                    assert canonical in rt.skill_manager.load_skill("grasp-wrist-rgb").unavailable_reason
                if canonical == "manipulation.grasp_rgbd":
                    assert "grasp_rgbd(target_query=物体描述" not in build_tool_usage_guide(rows)
                    assert canonical in rt.skill_manager.load_skill("grasp-rgbd").unavailable_reason
            assert names == expected, (args, names, expected)
    finally:
        await rt.stop()

if not removed or args[0] == "simulation" or removed not in ("grasp_wrist_rgb", "grasp_rgbd", "place_rgbd"):
    asyncio.run(check(True))
if not removed or args in (["builtin", "grasp_wrist_rgb"], ["builtin", "grasp_rgbd"], ["builtin", "place_rgbd"]):
    asyncio.run(check(False))
"""

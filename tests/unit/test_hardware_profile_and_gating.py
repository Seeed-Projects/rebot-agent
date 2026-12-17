"""Unit tests for dynamic HardwareProfileManager, Safety isolation, Tool/Skill/DAG gating,
Context Builder hardware injection, and Pydantic AI no-camera honesty.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from rebot_agent.context.builder import ContextBuilder
from rebot_agent.context.state_source import LocalRobotStateSource
from rebot_agent.core.config import ContextConfig, load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.hardware.mock_robot import MockRobotAdapter
from rebot_agent.intent.conversation import ConversationManager
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.safety.supervisor import SafetyState

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_robot_runtime(tmp_path: Path, *, camera_installed: bool = True) -> RobotRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "hw_unit_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    if not camera_installed:
        for p in cfg.hardware.peripherals:
            if p.peripheral_id == "camera":
                p.installed = False
    return RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)


def _make_agent_runtime(tmp_path: Path) -> AgentRuntime:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "hw_agent_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    return AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.004)


@pytest.mark.asyncio
async def test_no_camera_arm_safety_tool_visibility_direct_call_and_dag_gating(
    tmp_path: Path,
) -> None:
    """An arm shipped WITHOUT a camera:
    - Does NOT enter FAULT_STOP;
    - Hides camera-dependent tools under hide_not_installed;
    - Rejects direct vision tool calls with HARDWARE_UNAVAILABLE;
    - Blocks vision DAG steps while allowing pure-motion DAG even without calibration.
    """
    rrt = _make_robot_runtime(tmp_path, camera_installed=False)
    await rrt.start()
    try:
        # Even without camera-to-base calibration, a no-camera arm stays SAFE_IDLE
        rrt.world.set_calibration(valid=False, version="uncalibrated_no_cam")
        rrt.safety._supervision_step(time.monotonic())
        assert rrt.safety.state == SafetyState.SAFE_IDLE

        hw_snap = rrt.hardware_profile.refresh_world_snapshot()
        assert hw_snap.peripherals["camera"].installed is False
        assert hw_snap.peripherals["camera"].status == "not_installed"
        assert "camera" not in hw_snap.available_capabilities
        assert "camera_calibrated" not in hw_snap.available_capabilities
        assert "arm" in hw_snap.available_capabilities
        assert "gripper" in hw_snap.available_capabilities

        # hide_not_installed dynamically removes camera-requiring tools
        visible = rrt.tool_registry.list_specs(visibility_policy="hide_not_installed")
        visible_names = {s.name for s in visible}
        assert {"vision_inspect", "locate_object", "pick_object", "track_visual_target"}.isdisjoint(visible_names)
        assert {"arm_control", "gripper_control", "play_emotion", "interaction_control", "robot_state", "plan_execute"}.issubset(
            visible_names
        )

        # Unavailable list transparently reports why camera tools are unavailable
        unavail = rrt.tool_registry.list_unavailable_for_hardware()
        unavail_map = {u["name"]: u for u in unavail}
        assert "vision_inspect" in unavail_map
        assert "camera" in unavail_map["vision_inspect"]["missing_hardware"]
        assert "camera" in unavail_map["pick_object"]["missing_hardware"]

        # Direct Tool Call hard gate returns HARDWARE_UNAVAILABLE
        res_detect = await rrt.call_tool("vision_inspect", {})
        assert res_detect.ok is False
        assert res_detect.error_code == "HARDWARE_UNAVAILABLE"
        assert "camera" in res_detect.data.get("missing_hardware", [])

        # Hardware profile query works
        res_hw = await rrt.call_tool("robot_state", {"scope": "hardware"})
        assert res_hw.ok is True
        assert res_hw.data["peripherals"]["camera"]["status"] == "not_installed"

        # Vision DAG is blocked by PlanValidator with missing-hardware error
        res_vision_dag = await rrt.call_tool(
            "plan_execute",
            {
                "action": "submit",
                "goal": "扫描桌面",
                "wait": True,
                "steps": [
                    {
                        "step_id": "s1",
                        "title": "定位目标",
                        "skill_id": "sim.locate_object",
                        "params": {"target": "block_1"},
                    }
                ],
            },
        )
        assert res_vision_dag.ok is False
        assert "camera" in res_vision_dag.message.lower() or "硬件" in res_vision_dag.message

        # Pure motion DAG SUCCEEDS cleanly even with camera=not_installed & calibration_valid=False!
        res_motion_dag = await rrt.call_tool(
            "plan_execute",
            {
                "action": "submit",
                "goal": "纯运动测试：回位、移动到点位并点头",
                "wait": True,
                "steps": [
                    {
                        "step_id": "m1",
                        "title": "回初始位",
                        "skill_id": "arm.control",
                        "params": {"action": "home"},
                    },
                    {
                        "step_id": "m2",
                        "title": "移动到工作空间点",
                        "skill_id": "arm.control",
                        "params": {"action": "move_to_pose", "x": 0.28, "y": 0.0, "z": 0.20},
                        "depends_on": ["m1"],
                    },
                    {
                        "step_id": "m3",
                        "title": "表达好奇情绪",
                        "skill_id": "emotion.play",
                        "params": {"emotion": "curious"},
                        "depends_on": ["m2"],
                    },
                ],
            },
        )
        assert res_motion_dag.ok is True
        assert res_motion_dag.status == "success"
    finally:
        await rrt.stop()


@pytest.mark.asyncio
async def test_no_gripper_and_installed_offline_camera_policies(tmp_path: Path) -> None:
    """Verify no-gripper mode, installed-but-offline camera policy, and safety_critical FAULT_STOP."""
    rrt = _make_robot_runtime(tmp_path, camera_installed=True)
    await rrt.start()
    try:
        # 1. Disable gripper -> gripper_control, pick_object & place_object hidden/blocked; vision_inspect & arm_control remain
        rrt.hardware_profile.set_peripheral_installed("gripper", False)
        names_no_grip = {s.name for s in rrt.tool_registry.list_specs(visibility_policy="hide_not_installed")}
        assert "gripper_control" not in names_no_grip
        assert "pick_object" not in names_no_grip
        assert "place_object" not in names_no_grip
        assert {"vision_inspect", "arm_control"}.issubset(names_no_grip)

        res_place = await rrt.call_tool("place_object", {"object_id": "block_1", "target_zone": "left_storage"})
        assert res_place.ok is False
        assert res_place.error_code == "HARDWARE_UNAVAILABLE"
        assert "gripper" in res_place.data.get("missing_hardware", [])

        # Re-enable gripper
        rrt.hardware_profile.set_peripheral_installed("gripper", True)

        # 2. Installed but OFFLINE camera (non-safety-critical) ->
        #    - stays SAFE_IDLE
        #    - visible under hide_not_installed with warning suffix
        #    - hidden under hide_unavailable
        #    - rejected with HARDWARE_UNAVAILABLE on direct invoke
        rrt.hardware_profile.update_peripherals(
            [{"peripheral_id": "camera", "installed": True, "safety_critical": False}]
        )
        robot = rrt.robot
        assert isinstance(robot, MockRobotAdapter)
        robot.inject_sensor_offline("rgbd_camera", True)
        rrt.safety._supervision_step(time.monotonic())
        assert rrt.safety.state == SafetyState.SAFE_IDLE

        snap = rrt.hardware_profile.refresh_world_snapshot()
        assert snap.peripherals["camera"].installed is True
        assert snap.peripherals["camera"].status == "offline"

        specs_hide_not_inst = {
            s.name: s for s in rrt.tool_registry.list_specs(visibility_policy="hide_not_installed")
        }
        assert "vision_inspect" in specs_hide_not_inst
        assert "[当前不可用:" in specs_hide_not_inst["vision_inspect"].description

        specs_hide_unavail = {
            s.name for s in rrt.tool_registry.list_specs(visibility_policy="hide_all_unavailable")
        }
        assert "vision_inspect" not in specs_hide_unavail

        specs_show_all = {s.name for s in rrt.tool_registry.list_specs(visibility_policy="show_all")}
        assert "vision_inspect" in specs_show_all

        res_off = await rrt.call_tool("vision_inspect", {})
        assert res_off.ok is False
        assert res_off.error_code == "HARDWARE_UNAVAILABLE"

        # 3. safety_critical=True offline sensor STILL triggers FAULT_STOP (Hard Invariant #1/#2)
        robot.inject_sensor_offline("obstacle_sensor", True)
        rrt.safety._supervision_step(time.monotonic())
        assert rrt.safety.state == SafetyState.FAULT_STOP
    finally:
        await rrt.stop()


@pytest.mark.asyncio
async def test_skill_manager_context_builder_and_pydantic_ai_no_camera_honesty(
    tmp_path: Path,
) -> None:
    """Verify SkillManager transitive hardware gating, 6-section ContextBuilder injection,
    and Pydantic AI honest refusal for vision requests + success for non-vision moves.
    """
    rt = _make_agent_runtime(tmp_path)
    await rt.start()
    try:
        # Disable camera dynamically
        rt.hardware_profile.set_peripheral_installed("camera", False)

        # 1. SkillManager marks vision-dependent SKILL.md entries unavailable with missing_hardware
        catalog = {s.name: s for s in rt.skill_manager.get_catalog()}
        for skill_name in ("pick-and-place", "tidy-desk", "desk-inspection"):
            assert skill_name in catalog
            assert catalog[skill_name].available is False
            assert "camera" in catalog[skill_name].missing_hardware

        # 2. ContextBuilder 6 sections accurately reflect hardware state & unavailable tools
        builder = ContextBuilder(
            LocalRobotStateSource(rt.robot_runtime),
            ConversationManager(),
            config=ContextConfig(max_history_turns=6),
        )
        bundle = await builder.build(
            session_id="hw-ctx-test",
            user_text="看看桌上有什么",
            channel="cli",
        )
        assert "严守实际硬件能力边界" in bundle.system_prompt
        tool_names = {t["name"] for t in bundle.tool_definitions}
        assert "vision_inspect" not in tool_names
        assert "arm_control" in tool_names
        assert any(u["name"] == "vision_inspect" for u in bundle.unavailable_tools)
        assert bundle.robot_state["hardware_profile"]["peripherals"]["camera"]["status"] == "not_installed"

        preview = bundle.to_preview_dict()
        assert preview["sections"]["2_tool_definitions"]["unavailable_count"] >= 4
        assert "hardware_profile" in preview["sections"]["3_robot_state"]

        # 3. Pydantic AI honestly informs user when camera is uninstalled instead of failing blindly
        vision_resp = await rt.handle_user_input(
            "帮我看看桌上有什么东西",
            session_id="hw-agent-s1",
            modality="text",
        )
        assert "摄像头" in vision_resp["reply"] or "camera" in vision_resp["reply"].lower()

        # 4. Non-vision command still executes smoothly on the no-camera arm!
        home_resp = await rt.handle_user_input(
            "回到初始位置",
            session_id="hw-agent-s1",
            modality="text",
            wait_for_completion=True,
        )
        assert home_resp.get("task") is not None
        assert home_resp["task"]["state"] == "SUCCEEDED"
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_respeaker_usb_probe_uses_find_respeaker_closes_handle_and_self_heals_on_live_doa(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for ReSpeaker DoA hardware_profile probe & live self-healing:
    1. Non-simulation probe calls `rebot_agent.voice.respeaker_doa.find_respeaker` (not typo'd name),
       uses configured VID/PID from `config.voice`, closes the returned handle, and marks `mic_array_doa` online.
    2. When probe finds no device, `mic_array_doa` becomes offline; a subsequent valid `voice.doa_updated`
       event automatically recovers `mic_array` / `mic_array_doa` to online without overriding `installed=False`.
    """
    from types import SimpleNamespace

    import rebot_agent.voice.respeaker_doa as respeaker_doa

    rt = _make_agent_runtime(tmp_path)
    await rt.start()
    try:
        # Force non-simulation probe path without touching real hardware
        monkeypatch.setattr(type(rt.robot), "is_simulation", property(lambda self: False))
        rt.config.voice.doa_usb_vid = 0x2886
        rt.config.voice.doa_usb_pid = 0x0024

        calls: list[tuple[int, int | None]] = []
        closed_handles: list[bool] = []

        class _FakeReSpeakerDevice:
            def __init__(self) -> None:
                self.dev = SimpleNamespace(idVendor=0x2886, idProduct=0x0024)

            def close(self) -> None:
                closed_handles.append(True)

        def _fake_find_online(vid: int = 0x2886, pid: int | None = None, **_: object) -> _FakeReSpeakerDevice:
            calls.append((vid, pid))
            return _FakeReSpeakerDevice()

        monkeypatch.setattr(respeaker_doa, "find_respeaker", _fake_find_online)

        probe_res = rt.hardware_profile.probe_peripherals()
        assert probe_res["ok"] is True
        assert calls == [(0x2886, 0x0024)]
        assert closed_handles == [True]
        assert probe_res["probe_results"]["mic_array"]["online"] is True
        assert probe_res["probe_results"]["mic_array"]["details"]["vendor_id"] == "0x2886"
        assert probe_res["probe_results"]["mic_array"]["details"]["product_id"] == "0x0024"
        snap_online = rt.hardware_profile.snapshot()
        assert snap_online.peripherals["mic_array"].status == "online"
        assert "mic_array_doa" in snap_online.available_capabilities
        assert "mic_array_doa" not in snap_online.unavailable_capabilities

        # Simulate temporary unplug during probe -> offline
        monkeypatch.setattr(respeaker_doa, "find_respeaker", lambda vid=0x2886, pid=None, **_: None)
        probe_off = rt.hardware_profile.probe_peripherals()
        assert probe_off["probe_results"]["mic_array"]["online"] is False
        snap_off = rt.hardware_profile.snapshot()
        assert snap_off.peripherals["mic_array"].status == "offline"
        assert "mic_array_doa" in snap_off.unavailable_capabilities

        # Subsequent live ReSpeaker DoA event self-heals hardware_profile back to online
        await rt.event_bus.publish(
            "voice.doa_updated",
            {
                "available": True,
                "doa_deg": 215,
                "adjusted_doa_deg": 215,
                "speech_detected": True,
                "vendor_id": "0x2886",
                "product_id": "0x0024",
                "firmware_version": "1.0.0",
            },
            source="respeaker_doa",
        )
        snap_healed = rt.hardware_profile.snapshot()
        assert snap_healed.peripherals["mic_array"].status == "online"
        assert "mic_array_doa" in snap_healed.available_capabilities
        assert "mic_array_doa" not in snap_healed.unavailable_capabilities
        assert snap_healed.peripherals["mic_array"].details.get("firmware_version") == "1.0.0"

        # Explicitly uninstalled mic_array must remain not_installed even if DoA events arrive
        rt.hardware_profile.set_peripheral_installed("mic_array", False)
        await rt.event_bus.publish(
            "voice.doa_updated",
            {"available": True, "doa_deg": 180, "adjusted_doa_deg": 180, "speech_detected": False},
            source="respeaker_doa",
        )
        snap_uninstalled = rt.hardware_profile.snapshot()
        assert snap_uninstalled.peripherals["mic_array"].status == "not_installed"
        assert "mic_array_doa" not in snap_uninstalled.available_capabilities
    finally:
        await rt.stop()

"""Tests for Phase 1 multi-grasp skills foundation and dual-camera coexistence.

Covers:
1. Single wrist RGB camera gating (`grasp_rgbd` hidden from MCP, `grasp-wrist-rgb` preferred)
2. Dual-camera coexistence without calibration -> graceful degradation to `grasp-wrist-rgb`
3. Dual-camera coexistence with `eye_to_hand` calibration -> both available, `grasp-rgbd` preferred,
   ContextBuilder renders `[默认首选]` and multi-grasp guidance, offline routing has zero ambiguity
4. Calibration mode mismatch protection (`eye_in_hand` calibration cannot authorize `eye_to_hand` RGB-D)
5. Single-camera offline fault tolerance (desktop RGB-D drops offline -> wrist RGB takes over preferred)
6. Phase 1 RGB-D fail-closed reservation + end-to-end safety/verification/cancellation with fake backend
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rebot_agent.core.config import AppConfig, ArmLimitsConfig, load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.manipulation import GraspOutcome, GraspPhase
from rebot_agent.manipulation.intent_helpers import detect_explicit_grasp_channel, parse_single_grasp_args
from rebot_agent.planner.plan_schema import PlanStep, TaskPlan
from rebot_agent.planner.validator import PlanValidator
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.skills.sdk import SkillContext, SkillErrorCode
from rebot_agent.tools.builtin.grasp_rgbd.tool import RgbdGraspInput, RgbdGraspSkill
from rebot_agent.tools.builtin.grasp_wrist_rgb.tool import WristRgbGraspSkill
from rebot_agent.world.models import Pose3D

ROOT = Path(__file__).resolve().parents[2]


def _isolated_dual_camera_config(
    tmp_path: Path,
    *,
    hardware_mode: bool = False,
    enable_rgbd: bool = True,
    wrist_installed: bool = True,
    desk_rgbd_installed: bool = True,
) -> AppConfig:
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.agent.sandbox_dir = str(tmp_path / "data" / "sandboxes")
    cfg.mcp.token_store_file = str(tmp_path / "data" / "mcp_tokens.yaml")
    cfg.calibration.hand_eye_mode = "eye_to_hand"
    cfg.grasp.enabled = True
    cfg.grasp.rgbd.enabled = enable_rgbd
    cfg.grasp.rgbd.camera_peripheral_id = "desk_rgbd_camera"
    cfg.grasp.rgbd.mount_mode = "eye_to_hand"
    for p in cfg.hardware.peripherals:
        if p.peripheral_id == "camera":
            p.installed = wrist_installed
        elif p.peripheral_id == "desk_rgbd_camera":
            p.installed = desk_rgbd_installed
            p.driver = "rgbd_camera"
            p.capabilities = ["camera", "rgb_camera", "depth_camera", "fixed_camera"]
    if not hardware_mode:
        cfg.system.mode = "simulation"
        cfg.hardware.adapter = "mock"
        cfg.hardware.arm_limits = ArmLimitsConfig()
        cfg.agent.dual_loop_enabled = False
    else:
        cfg.hardware.layer1_safety_record.verified = False
    return cfg


class _FakeWristBackend:
    name = "calibrated_rgb"

    def __init__(self) -> None:
        self.requests: list = []

    def execute(self, req, io, cancel_event):
        self.requests.append(req)
        return GraspOutcome(
            ok=True,
            phase=GraspPhase.SUCCEEDED,
            termination_reason="dry_run_completed" if req.dry_run else "lifted_and_held",
            backend_used=self.name,
            reported_held=not req.dry_run,
        )

    def close(self) -> None:
        pass


class _FakeRgbdBackend:
    name = "rgbd_3d"

    def __init__(self, *, report_held: bool = True, move_pose: bool = False) -> None:
        self.requests: list = []
        self.report_held = report_held
        self.move_pose = move_pose
        self.closed = False

    def execute(self, req, io, cancel_event):
        self.requests.append(req)
        if self.move_pose and not req.dry_run:
            pose = Pose3D(
                x=0.32,
                y=0.0,
                z=0.14,
                frame_id="base_link",
                unit="m",
                calibration_version=io.calibration_transform().version,
            )
            ok, code, msg, first = io.move_to_pose(pose, speed_scale=req.speed_scale)
            if not ok:
                return GraspOutcome(
                    ok=False,
                    phase=GraspPhase.SAFETY_BLOCKED if code == "SAFETY_BLOCKED" else GraspPhase.FAILED,
                    error_code=code,
                    termination_reason=code.lower(),
                    message=msg,
                    backend_used=self.name,
                    first_motion_at=first,
                )
        return GraspOutcome(
            ok=True,
            phase=GraspPhase.SUCCEEDED,
            termination_reason="dry_run_completed" if req.dry_run else "lifted_and_held",
            backend_used=self.name,
            steps_executed=1,
            reported_held=False if req.dry_run else self.report_held,
        )

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    ("text", "expected_channel", "expected_query", "expected_dry"),
    [
        ("帮我抓起白色水杯", None, "白色水杯", False),
        ("用深度相机抓起白色水杯", "rgbd", "白色水杯", False),
        ("用桌面RGB-D试运行抓取蓝色积木", "rgbd", "蓝色积木", True),
        ("用腕部摄像头试运行抓取白色水杯", "wrist_rgb", "白色水杯", True),
        ("请用腕部单目把红色魔方抓起来", "wrist_rgb", "红色魔方", False),
        ("深度抓取绿色水瓶，只推理", "rgbd", "绿色水瓶", True),
    ],
)
def test_multi_grasp_intent_parsing(text, expected_channel, expected_query, expected_dry):
    assert detect_explicit_grasp_channel(text) == expected_channel
    assert parse_single_grasp_args(text) == {
        "target_query": expected_query,
        "dry_run": expected_dry,
        "wait": True,
    }


def test_unified_b601_dm_config_template_loads():
    cfg = load_config("configs/hardware_b601_dm.yaml", root_dir=ROOT)
    periphs = {p.peripheral_id: p for p in cfg.hardware.peripherals}
    assert periphs["camera"].installed and "wrist_camera" in periphs["camera"].capabilities
    assert "desk_rgbd_camera" in periphs and "fixed_camera" in periphs["desk_rgbd_camera"].capabilities
    assert cfg.grasp.is_wrist_rgb_enabled() is True
    assert cfg.grasp.is_rgbd_enabled() is False
    assert cfg.grasp.strategy_priority == ["manipulation.grasp_rgbd", "manipulation.grasp_wrist_rgb"]


@pytest.mark.asyncio
async def test_single_wrist_rgb_hides_rgbd_from_mcp(tmp_path: Path, monkeypatch):
    cfg = _isolated_dual_camera_config(
        tmp_path,
        hardware_mode=True,
        enable_rgbd=True,
        wrist_installed=True,
        desk_rgbd_installed=False,
    )
    rt = RobotRuntime(cfg, root_dir=ROOT)
    try:
        # Simulate an online B601-DM arm + wrist USB camera without opening host devices
        rt.robot._online = True
        monkeypatch.setattr(rt.robot, "_has_local_usb_video_device", lambda: True)
        rt.world.set_calibration(valid=False)
        rt.hardware_profile.refresh_world_snapshot()
        specs = rt.tool_registry.list_specs(
            enabled_only=True, mcp_only=True, visibility_policy="hide_not_installed"
        )
        names = {s.name for s in specs}
        assert "grasp_wrist_rgb" in names
        assert "grasp_rgbd" not in names

        wrist_skill = rt.skill_manager.load_skill("grasp-wrist-rgb")
        rgbd_skill = rt.skill_manager.load_skill("grasp-rgbd")
        assert wrist_skill is not None and wrist_skill.available and wrist_skill.preferred
        assert rgbd_skill is not None and not rgbd_skill.available and not rgbd_skill.preferred
        assert "depth_camera" in rgbd_skill.missing_hardware
        assert "fixed_camera" in rgbd_skill.missing_hardware
    finally:
        await rt.stop()


@pytest.mark.asyncio
async def test_dual_camera_degrades_to_wrist_then_switches_to_rgbd_and_routes(
    tmp_path: Path, monkeypatch
):
    cfg = _isolated_dual_camera_config(tmp_path, hardware_mode=False, enable_rgbd=True)
    app = AgentRuntime(config=cfg, root_dir=ROOT)
    rt = app.robot_runtime
    await app.start()
    try:
        wrist_backend = _FakeWristBackend()
        rgbd_backend = _FakeRgbdBackend()
        rt.grasp_backends.register(wrist_backend)
        rt.grasp_backends.register(rgbd_backend)

        async def fake_detect(frame, *, query):
            match = SimpleNamespace(label="cup", bbox_norm=(0.2, 0.3, 0.4, 0.5))
            return SimpleNamespace(detector_used="vlm", best_match=match, detections=[match])

        monkeypatch.setattr(
            rt.calibration.camera,
            "capture_frames",
            lambda: (np.zeros((180, 320, 3), np.uint8), None, {"live": True}),
        )
        rt.skills.register(
            WristRgbGraspSkill(
                rt.calibration,
                cfg.grasp,
                rt.grasp_backends,
                detector=SimpleNamespace(detect_async=fake_detect),
            ),
            overwrite=True,
        )
        rt.skills.register(
            RgbdGraspSkill(
                rt.calibration,
                cfg.grasp.rgbd,
                rt.grasp_backends,
                detector=SimpleNamespace(detect_async=fake_detect),
            ),
            overwrite=True,
        )
        rt.skill_manager.refresh(notify=False)

        # Phase A: Dual cameras installed, but NOT calibrated -> graceful degradation to grasp-wrist-rgb!
        rt.world.set_calibration(valid=False, hand_eye_mode="eye_to_hand")
        rt.hardware_profile.refresh_world_snapshot()
        wrist_s = rt.skill_manager.load_skill("grasp-wrist-rgb")
        rgbd_s = rt.skill_manager.load_skill("grasp-rgbd")
        assert wrist_s.available and wrist_s.preferred
        assert not rgbd_s.available and not rgbd_s.preferred
        assert "eye_to_hand_calibrated" in rgbd_s.missing_hardware

        # Generic grasp request smoothly degrades to wrist RGB without ambiguity or error!
        t_fallback = await app.handle_user_input("试运行抓取白色水杯", wait_for_completion=True)
        assert len(wrist_backend.requests) == 1
        assert len(rgbd_backend.requests) == 0
        assert "腕部单目" in t_fallback["reply"]

        # Explicit RGB-D request while uncalibrated honestly reports missing calibration!
        t_explicit_uncal = await app.handle_user_input("用深度相机试运行抓取白色水杯", wait_for_completion=True)
        assert len(rgbd_backend.requests) == 0
        assert "标定" in t_explicit_uncal["reply"] or "不可用" in t_explicit_uncal["reply"]

        # Phase B: Wrong hand-eye calibration mode (`eye_in_hand` vs desktop `eye_to_hand`) MUST stay blocked!
        rt.world.set_calibration(valid=True, hand_eye_mode="eye_in_hand")
        rt.hardware_profile.refresh_world_snapshot()
        rgbd_wrong_mode = rt.skill_manager.load_skill("grasp-rgbd")
        assert not rgbd_wrong_mode.available
        assert "eye_in_hand" in rgbd_wrong_mode.unavailable_reason
        step_rgbd = PlanStep(
            step_id="g1", skill_id="manipulation.grasp_rgbd", params={"target_query": "cup", "dry_run": True}
        )
        val_wrong = PlanValidator(cfg).validate(
            TaskPlan(goal="rgbd grasp", steps=[step_rgbd]),
            registry=rt.skills,
            world=rt.world.snapshot(),
            safety=rt.safety,
        )
        assert not val_wrong.valid

        # Phase C: Complete desktop `eye_to_hand` calibration -> BOTH available, `grasp-rgbd` becomes preferred!
        rt.world.set_calibration(valid=True, hand_eye_mode="eye_to_hand")
        rt.hardware_profile.refresh_world_snapshot()
        wrist_s2 = rt.skill_manager.load_skill("grasp-wrist-rgb")
        rgbd_s2 = rt.skill_manager.load_skill("grasp-rgbd")
        assert wrist_s2.available and not wrist_s2.preferred
        assert rgbd_s2.available and rgbd_s2.preferred

        # ContextBuilder renders `[默认首选]` and multi-grasp routing guide!
        bundle = await app.context_builder.build(session_id="s_dual", user_text="抓起白色水杯")
        sys_txt = bundle.render_system_instructions()
        assert "`grasp-rgbd` (knowledge) [默认首选]" in sys_txt
        assert "多抓取能力选择原则" in sys_txt

        # Generic request routes cleanly to preferred `grasp_rgbd` with zero tie ambiguity!
        t_rgbd = await app.handle_user_input("试运行抓取白色水杯", wait_for_completion=True)
        assert len(rgbd_backend.requests) == 1
        assert rgbd_backend.requests[0].target.label == "白色水杯"
        assert "RGB-D" in t_rgbd["reply"]

        # Explicit wrist request routes cleanly to `grasp_wrist_rgb`!
        t_wrist = await app.handle_user_input("用腕部摄像头试运行抓取蓝色积木", wait_for_completion=True)
        assert len(wrist_backend.requests) == 2
        assert wrist_backend.requests[1].target.label == "蓝色积木"
        assert "腕部单目" in t_wrist["reply"]

        # Phase D: Desktop RGB-D drops offline -> automatic failover back to wrist RGB!
        rt.robot.inject_sensor_offline("desk_rgbd_camera", True)
        rt.hardware_profile.refresh_world_snapshot()
        assert not rt.skill_manager.load_skill("grasp-rgbd").available
        assert rt.skill_manager.load_skill("grasp-wrist-rgb").preferred

        t_failover = await app.handle_user_input("试运行抓取绿色水瓶", wait_for_completion=True)
        assert len(wrist_backend.requests) == 3
        assert len(rgbd_backend.requests) == 1
        assert "腕部单目" in t_failover["reply"]
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_rgbd_fail_closed_when_unregistered_and_enforces_safety_and_cancel(tmp_path: Path):
    cfg = _isolated_dual_camera_config(tmp_path, hardware_mode=False, enable_rgbd=True)
    rt = RobotRuntime(cfg, root_dir=ROOT)
    await rt.start()
    try:
        rt.world.set_calibration(valid=True, hand_eye_mode="eye_to_hand")
        rt.hardware_profile.refresh_world_snapshot()
        rt.skills.register(RgbdGraspSkill(rt.calibration, cfg.grasp.rgbd, rt.grasp_backends), overwrite=True)

        # 1. Explicit unregistered backend name -> must fail closed with zero motion!
        res_unreg = await rt.call_tool(
            "grasp_rgbd",
            {"target_query": "水杯", "dry_run": True, "backend": "unregistered_backend"},
            wait=True,
        )
        assert not res_unreg.ok and res_unreg.error_code == SkillErrorCode.PRECONDITION_FAILED.value
        assert rt.robot.motion_dispatch_count == 0

        # 2. Fragile object confirmation via `grasp` tag in PlanValidator!
        step_fragile = PlanStep(
            step_id="rgbd_cup",
            skill_id="manipulation.grasp_rgbd",
            params={"object_id": "cup_1"},
        )
        val_fragile = PlanValidator(cfg).validate(
            TaskPlan(goal="grasp fragile", steps=[step_fragile]),
            registry=rt.skills,
            world=rt.world.snapshot(),
            safety=rt.safety,
        )
        assert val_fragile.valid and val_fragile.requires_confirmation

        # 3. Empty grasp conflict detected by PostConditionVerifier even if backend reports held=True!
        backend = _FakeRgbdBackend(report_held=True, move_pose=True)
        rt.grasp_backends.register(backend)
        res_empty = await rt.call_tool("grasp_rgbd", {"target_query": "积木"}, wait=True)
        assert not res_empty.ok and res_empty.verification_outcome == "empty_grasp_conflict"

        # 4. E-STOP blocks execution before any motion!
        rt.safety.trigger_estop("test", "test")
        res_estop = await rt.call_tool("grasp_rgbd", {"target_query": "积木"}, wait=True)
        assert not res_estop.ok and res_estop.error_code == SkillErrorCode.SAFETY_BLOCKED.value
        rt.safety.reset_safety(operator="test", reason="resume for cancel test")

        # 5. Cooperative cancellation sets cancel_event and waits for worker exit!
        entered, exited = threading.Event(), threading.Event()

        class _WaitingRgbdBackend:
            name = "rgbd_3d"

            def execute(self, req, io, cancel_event):
                entered.set()
                cancel_event.wait(2.0)
                exited.set()
                return GraspOutcome(
                    ok=False,
                    phase=GraspPhase.CANCELLED,
                    error_code="CANCELLED",
                    termination_reason="cancelled",
                    backend_used=self.name,
                )

            def close(self) -> None:
                pass

        rt.grasp_backends.register(_WaitingRgbdBackend())
        skill = rt.skills.get("manipulation.grasp_rgbd")
        ctx = SkillContext(
            world=rt.world,
            robot=rt.robot,
            safety=rt.safety,
            observation=rt.observation,
            event_bus=rt.event_bus,
            cancel_event=threading.Event(),
            task_id="t_cancel",
            step_id="s_cancel",
        )
        task = asyncio.create_task(skill.execute(ctx, RgbdGraspInput(target_query="水杯")))
        assert await asyncio.to_thread(entered.wait, 1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ctx.cancel_event.is_set() and exited.is_set()
    finally:
        await rt.stop()

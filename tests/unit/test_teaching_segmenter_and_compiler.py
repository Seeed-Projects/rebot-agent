"""Unit tests for trajectory codec, DemoSegmenter, DemoToSkillCompiler, and SkillManager learned hot-load."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from rebot_agent.core.config import load_config
from rebot_agent.core.event_bus import EventBus
from rebot_agent.robot_runtime.skills.manager import SkillManager
from rebot_agent.robot_runtime.teaching.codec import (
    decode_trajectory_frames,
    encode_trajectory_frames,
    smooth_endpoint_preserving,
)
from rebot_agent.robot_runtime.teaching.compiler import (
    DemoToSkillCompiler,
    build_trigger_phrases,
    slugify_skill_name,
)
from rebot_agent.robot_runtime.teaching.models import KeyframeAnchor, TeachEvent, TeachSampleFrame
from rebot_agent.robot_runtime.teaching.segmenter import DemoSegmenter
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.package_manager import SkillPackageManager
from rebot_agent.skills.registry import SkillRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_trajectory_codec_roundtrip_and_endpoint_smoothing() -> None:
    t = np.linspace(0.0, 2.0, 60)
    frames = np.column_stack(
        [
            0.3 * np.sin(t),
            -0.45 + 0.25 * np.cos(t),
            -0.55 + 0.15 * np.sin(2 * t),
            0.2 + 0.1 * t,
            np.zeros_like(t),
            0.05 * np.sin(3 * t),
            np.linspace(1.0, 0.0, 60),
        ]
    )
    encoded = encode_trajectory_frames(frames)
    decoded = decode_trajectory_frames(encoded)
    assert decoded.shape == frames.shape
    assert float(np.max(np.abs(decoded - frames))) < 1e-5

    smoothed = smooth_endpoint_preserving(frames, window=5)
    assert np.allclose(smoothed[0], frames[0])
    assert np.allclose(smoothed[-1], frames[-1])


def test_slugify_and_trigger_phrases() -> None:
    assert slugify_skill_name("泡咖啡") == "make-coffee"
    assert slugify_skill_name("帮我泡个咖啡") == "make-coffee"
    assert slugify_skill_name("my-custom-skill") == "my-custom-skill"
    triggers = build_trigger_phrases("帮我泡个咖啡")
    assert "泡个咖啡" in triggers
    assert "泡咖啡" in triggers


def test_segmenter_and_compiler_coffee_demo_with_dwell_and_keyframes(tmp_path: Path) -> None:
    cfg = load_config(config_path="configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.teaching.dwell_min_sec = 1.5
    cfg.teaching.archive_raw_episode = True

    samples: list[TeachSampleFrame] = []
    events: list[TeachEvent] = []
    keyframes: list[KeyframeAnchor] = []
    kf_jpegs: dict[str, bytes] = {}

    def _add_pose(t_s: float, q: list[float], g: float) -> None:
        samples.append(
            TeachSampleFrame(
                t_sec=round(t_s, 3),
                joints_rad=list(q),
                ee_pose_xyz=[0.30, 0.0, 0.25],
                gripper_open_ratio=g,
            )
        )

    # Leading idle (0.0 -> 0.5s)
    q0 = [0.0, -0.35, 0.65, 0.0, 0.45, 0.0]
    for k in range(6):
        _add_pose(k * 0.1, q0, 1.0)
    keyframes.append(KeyframeAnchor(keyframe_id="kf_001", t_sec=0.0, trigger="start", label="起点", joints_rad=q0))
    kf_jpegs["kf_001"] = b"\xff\xd8\xff\xe0MOCK_JPG_START\xff\xd9"

    # Motion 1: reach coffee cup (0.5 -> 1.5s)
    q_cup = [0.25, -0.60, 0.85, 0.10, 0.40, 0.0]
    events.append(TeachEvent(t_sec=0.8, kind="annotation", label="拿杯子"))
    for k in range(1, 11):
        u = k / 10.0
        _add_pose(0.5 + u, [a + u * (b - a) for a, b in zip(q0, q_cup, strict=True)], 1.0)

    # Gripper close at 1.5s
    events.append(
        TeachEvent(
            t_sec=1.5,
            kind="gripper",
            label="夹紧杯子",
            payload={"action": "close", "open_ratio": 0.0, "is_holding_detected": True},
        )
    )
    keyframes.append(
        KeyframeAnchor(keyframe_id="kf_002", t_sec=1.5, trigger="gripper_close", label="夹紧杯子", joints_rad=q_cup)
    )
    kf_jpegs["kf_002"] = b"\xff\xd8\xff\xe0MOCK_JPG_GRASP\xff\xd9"

    # Motion 2: move to coffee machine & press button (1.6 -> 2.6s)
    q_btn = [-0.20, -0.50, 0.75, 0.25, 0.30, 0.0]
    events.append(TeachEvent(t_sec=2.2, kind="annotation", label="按咖啡机按钮"))
    for k in range(1, 11):
        u = k / 10.0
        _add_pose(1.6 + u, [a + u * (b - a) for a, b in zip(q_cup, q_btn, strict=True)], 0.0)

    # Implicit deliberate dwell wait (2.6 -> 4.8s = 2.2s stationary waiting for coffee!)
    for k in range(1, 23):
        _add_pose(2.6 + k * 0.1, q_btn, 0.0)

    # Motion 3: serve cup out to user (4.8 -> 5.8s)
    q_serve = [0.05, -0.30, 0.50, 0.0, 0.35, 0.0]
    events.append(TeachEvent(t_sec=5.3, kind="annotation", label="端出来"))
    for k in range(1, 11):
        u = k / 10.0
        _add_pose(4.8 + u, [a + u * (b - a) for a, b in zip(q_btn, q_serve, strict=True)], 0.0)

    # Gripper open at 5.8s
    events.append(
        TeachEvent(
            t_sec=5.8,
            kind="gripper",
            label="放下杯子",
            payload={"action": "open", "open_ratio": 1.0, "is_holding_detected": False},
        )
    )
    _add_pose(5.9, q_serve, 1.0)

    segmenter = DemoSegmenter(cfg.teaching, cfg.hardware.arm_limits)
    traj, warnings = segmenter.segment(
        skill_name="make-coffee",
        display_title="泡咖啡",
        goal="帮我泡个咖啡",
        samples=samples,
        events=events,
        keyframes=keyframes,
        recorded_mode="simulation",
        recorded_adapter="mock_b601_desktop",
        arm_build="sim",
        calibration_version="desk-cam-calib-v1.0",
    )

    kinds = [s.kind for s in traj.segments]
    assert kinds.count("motion") >= 3
    assert kinds.count("gripper") == 2
    assert kinds.count("wait") == 1
    assert "wait_1_sec" in traj.wait_parameters
    assert traj.wait_parameters["wait_1_sec"] == pytest.approx(2.2, abs=0.25)
    assert traj.has_gripper_actions is True
    assert traj.safety_check["within_joint_limits"] is True

    data_dir = tmp_path / "data"
    learned_dir = data_dir / "skills" / "learned"
    compiler = DemoToSkillCompiler(
        learned_skills_dir=learned_dir,
        data_dir=data_dir,
        default_replay_speed_scale=0.65,
        archive_raw_episode=True,
    )
    compiled = asyncio.run(
        compiler.compile_and_save(
            trajectory=traj,
            keyframe_jpegs=kf_jpegs,
            raw_samples=samples,
            raw_events=events,
            warnings=warnings,
        )
    )

    skill_dir = Path(compiled.skill_dir)
    assert compiled.skill_name == "make-coffee"
    assert compiled.keyframes_saved == 2
    assert (skill_dir / "SKILL.md").is_file()
    assert (skill_dir / "workflow.json").is_file()
    assert (skill_dir / "trajectory.json").is_file()
    assert compiled.episode_archive_path is not None and Path(compiled.episode_archive_path).is_file()

    # Verify SkillManager hot-loads learned skill, blocks direct text read of keyframes, and matches triggers
    bus = EventBus()
    sreg = SkillRegistry()
    treg = ToolRegistry(sreg, bus)
    pm = SkillPackageManager(cfg, sreg, bus, root_dir=tmp_path)
    sm = SkillManager(cfg, sreg, treg, pm, bus, root_dir=REPO_ROOT, data_dir=data_dir)
    entry = sm.load_skill("make-coffee")
    assert entry is not None
    assert entry.origin == "learned"
    assert entry.execution_type == "learned_trajectory"
    assert entry.recorded_mode == "simulation"
    assert entry.has_workflow is True
    assert "泡咖啡" in entry.trigger_phrases

    matched = sm.match_learned_skill_by_text("现在帮我泡个咖啡吧")
    assert matched is not None and matched.name == "make-coffee"

    # Workflow plan builds cleanly with parameter overrides
    plan = sm.build_workflow_plan("make-coffee", params={"speed_scale": 0.5, "wait_overrides": {"wait_1_sec": 8.0}})
    assert len(plan.steps) == 1
    assert plan.steps[0].skill_id == "learned.replay"
    assert plan.steps[0].params["speed_scale"] == 0.5
    assert plan.steps[0].params["wait_overrides"] == {"wait_1_sec": 8.0}

    # Keyframes directory is protected from UTF-8 read_resource but resolvable via resolve_keyframe_path
    loaded_entry, loaded_traj = sm.load_learned_trajectory("make-coffee")
    assert loaded_entry.name == "make-coffee"
    kf_rel = loaded_traj["keyframes"][0]["image_rel_path"]
    assert kf_rel.startswith("keyframes/")
    with pytest.raises(ValueError):
        sm.read_resource("make-coffee", kf_rel)
    resolved_kf = sm.resolve_keyframe_path("make-coffee", Path(kf_rel).name)
    assert resolved_kf.is_file()
    assert json.loads((skill_dir / "workflow.json").read_text(encoding="utf-8"))["steps"][0]["skill_id"] == "learned.replay"


def test_segmenter_detects_smooth_manual_hand_pinch_at_25hz(tmp_path: Path) -> None:
    """Verify gradual 25Hz human hand-pinching (<0.07/frame) compiles into discrete close & open gripper segments."""
    cfg = load_config(config_path="configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.teaching.dwell_min_sec = 5.0

    samples: list[TeachSampleFrame] = []
    dt = 0.04  # 25 Hz
    t = 0.0
    q_a = [0.0, -0.35, 0.65, 0.0, 0.45, 0.0]
    q_b = [0.30, -0.55, 0.85, 0.15, 0.40, 0.0]
    q_c = [-0.25, -0.40, 0.60, 0.05, 0.35, 0.0]

    def _push(q: list[float], g: float) -> None:
        nonlocal t
        samples.append(
            TeachSampleFrame(
                t_sec=round(t, 4),
                joints_rad=list(q),
                ee_pose_xyz=[0.28, 0.0, 0.25],
                gripper_open_ratio=round(g, 4),
            )
        )
        t += dt

    # Move A -> B with gripper open (1.0)
    for k in range(20):
        u = k / 19.0
        _push([a + u * (b - a) for a, b in zip(q_a, q_b, strict=True)], 1.0)
    # Smooth human hand pinch 1.0 -> 0.0 over 15 frames (0.60s, ~0.067/frame) + settle 5 frames
    for k in range(1, 16):
        _push(q_b, 1.0 - k / 15.0)
    for _ in range(5):
        _push(q_b, 0.0)
    # Move B -> C while holding closed (0.0)
    for k in range(20):
        u = k / 19.0
        _push([a + u * (b - a) for a, b in zip(q_b, q_c, strict=True)], 0.0)
    # Smooth human hand open 0.0 -> 1.0 over 15 frames + settle 5 frames
    for k in range(1, 16):
        _push(q_c, k / 15.0)
    for _ in range(5):
        _push(q_c, 1.0)

    segmenter = DemoSegmenter(cfg.teaching, cfg.hardware.arm_limits)
    traj, _warnings = segmenter.segment(
        skill_name="hand-pinch-drawer",
        display_title="手掰夹爪开抽屉",
        goal="开抽屉",
        samples=samples,
        events=[],
        keyframes=[],
        recorded_mode="hardware",
        recorded_adapter="rebot_b601_dm",
        arm_build="dm",
    )
    gripper_segs = [s for s in traj.segments if s.kind == "gripper"]
    assert len(gripper_segs) == 2
    assert gripper_segs[0].gripper_action == "close"
    assert gripper_segs[0].target_open_ratio == pytest.approx(0.0, abs=0.05)
    assert gripper_segs[1].gripper_action == "open"
    assert gripper_segs[1].target_open_ratio == pytest.approx(1.0, abs=0.05)

"""Comprehensive offline test suite for L2 Visual Anchoring, Foreground Anti-Background IBVS,
SE(3) Local Trajectory Warping, Closed-Loop Post-Action Verification, Trajectory Optimization,
Safe Partial Segment Re-Teaching, and L1 Backward Compatibility.

All tests are strictly isolated via `tmp_path` (Hard Invariant #7) and never write to repo `data/`.
"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from rebot_agent.core.config import BoundingBox3D, load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.robot_runtime.teaching.anchor_extractor import (
    RollingCameraFrame,
    VisualAnchorExtractor,
)
from rebot_agent.robot_runtime.teaching.codec import decode_trajectory_frames, encode_trajectory_frames
from rebot_agent.robot_runtime.teaching.compiler import DemoToSkillCompiler
from rebot_agent.robot_runtime.teaching.models import (
    KeyframeAnchor,
    LearnedSegment,
    LearnedTrajectoryV1,
    PostVerifySpec,
    VisualAnchorSpec,
)
from rebot_agent.robot_runtime.teaching.optimizer import SkillOptimizer
from rebot_agent.skills.sdk import SkillContext, SkillErrorCode
from rebot_agent.tools.builtin.replay_learned_skill.tool import (
    LearnedReplayInput,
    LearnedTrajectoryReplaySkill,
)
from rebot_agent.vision.kinematics import build_urdf_chain, effective_joint_limits_from_config
from rebot_agent.vision.visual_anchor import (
    VisualAnchorAligner,
    VisualAnchorMatcher,
    extract_foreground_anchor_signature,
    warp_local_trajectory,
)

# ---------------------------------------------------------------------------
# Synthetic Textured Scene Generator (Foreground Mug + Swappable Background)
# ---------------------------------------------------------------------------


def _draw_textured_mug(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    *,
    radius: int = 58,
    angle_deg: float = 0.0,
    scale: float = 1.0,
) -> tuple[float, float, float, float]:
    """Render a distinctive colorful textured mug with geometric decals & handle at (cx, cy)."""
    h, w = canvas.shape[:2]
    r = max(20, int(round(radius * scale)))
    patch_sz = r * 3
    patch = np.zeros((patch_sz, patch_sz, 3), dtype=np.uint8)
    mask = np.zeros((patch_sz, patch_sz), dtype=np.uint8)
    pc = patch_sz // 2

    # Base terracotta ceramic cylinder + inner rim + handle
    cv2.circle(patch, (pc, pc), r, (40, 110, 225), -1)
    cv2.circle(mask, (pc, pc), r, 255, -1)
    cv2.ellipse(patch, (pc + r, pc), (int(r * 0.42), int(r * 0.24)), 0, -90, 90, (30, 85, 195), max(4, r // 7))
    cv2.ellipse(mask, (pc + r, pc), (int(r * 0.42), int(r * 0.24)), 0, -90, 90, 255, max(5, r // 6))
    cv2.circle(patch, (pc, pc), int(r * 0.72), (25, 45, 75), -1)
    cv2.circle(patch, (pc, pc), int(r * 0.62), (70, 165, 245), 3)

    # Rich asymmetric SIFT-friendly logo markers on rim/surface
    pts_star = np.array(
        [
            [pc - r // 3, pc - r // 4],
            [pc + r // 4, pc - r // 3],
            [pc + r // 3, pc + r // 5],
            [pc - r // 5, pc + r // 3],
        ],
        dtype=np.int32,
    )
    cv2.polylines(patch, [pts_star], True, (240, 245, 255), 3)
    cv2.rectangle(patch, (pc - r // 2, pc - r // 6), (pc - r // 6, pc + r // 6), (50, 230, 240), -1)
    cv2.circle(patch, (pc + r // 3, pc - r // 5), max(4, r // 8), (60, 230, 90), -1)
    cv2.line(patch, (pc - r // 2, pc + r // 3), (pc + r // 2, pc - r // 2), (255, 220, 40), 2)
    cv2.putText(patch, "R2", (pc - r // 3, pc + r // 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, (255, 255, 255), 2)

    if abs(angle_deg) > 1e-3:
        M = cv2.getRotationMatrix2D((pc, pc), -angle_deg, 1.0)
        patch = cv2.warpAffine(patch, M, (patch_sz, patch_sz))
        mask = cv2.warpAffine(mask, M, (patch_sz, patch_sz), flags=cv2.INTER_NEAREST)

    x0 = int(round(cx)) - pc
    y0 = int(round(cy)) - pc
    x1, y1 = max(0, x0), max(0, y0)
    x2, y2 = min(w, x0 + patch_sz), min(h, y0 + patch_sz)
    if x2 > x1 and y2 > y1:
        px1, py1 = x1 - x0, y1 - y0
        px2, py2 = px1 + (x2 - x1), py1 + (y2 - y1)
        m_sub = mask[py1:py2, px1:px2] > 0
        canvas[y1:y2, x1:x2][m_sub] = patch[py1:py2, px1:px2][m_sub]

    return (
        max(0.0, (cx - r * 1.15) / w),
        max(0.0, (cy - r * 1.15) / h),
        min(1.0, (cx + r * 1.45) / w),
        min(1.0, (cy + r * 1.15) / h),
    )


def _make_background(w: int, h: int, *, variant: str = "wood", gripper_shift: int = 0) -> np.ndarray:
    rng = np.random.default_rng(101 if variant == "wood" else 909)
    if variant == "wood":
        bg = np.full((h, w, 3), (155, 185, 210), dtype=np.uint8)
        for y in range(0, h, 18):
            cv2.line(bg, (0, y), (w, y + int(rng.integers(-4, 5))), (130, 160, 185), 2)
        for x in range(30, w, 90):
            cv2.circle(bg, (x, int(rng.integers(20, h - 80))), 10, (120, 150, 175), 1)
    else:
        # Radically different high-contrast checkerboard + distracting clutter background!
        bg = np.full((h, w, 3), (60, 75, 55), dtype=np.uint8)
        tile = 32
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                if ((x // tile) + (y // tile)) % 2 == 0:
                    bg[y : y + tile, x : x + tile] = (195, 190, 175)
        # Add distracting blue notebook right where the old mug used to sit
        cv2.rectangle(bg, (250, 170), (370, 285), (185, 90, 40), -1)
        cv2.rectangle(bg, (265, 185), (355, 270), (220, 160, 80), 2)

    # Bottom 12% wrist-mounted gripper fingers (changes reflection between frames)
    gy = int(h * 0.90)
    cv2.rectangle(bg, (120 + gripper_shift, gy), (200 + gripper_shift, h), (35, 35, 35), -1)
    cv2.rectangle(bg, (440 - gripper_shift, gy), (520 - gripper_shift, h), (35, 35, 35), -1)
    return bg


def _make_runtime(tmp_path: Path) -> AgentRuntime:
    cfg = load_config("configs/default.yaml")
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    cfg.skills.library_dirs = [
        "skills/builtin",
        str(tmp_path / "data" / "skills" / "custom"),
        str(tmp_path / "data" / "skills" / "learned"),
    ]
    cfg.memory.file_path = str(tmp_path / "data" / "memory" / "MEMORY.md")
    cfg.agent.sandbox_dir = str(tmp_path / "data" / "sandboxes")
    cfg.mcp.token_store_file = str(tmp_path / "data" / "mcp_tokens.yaml")
    return AgentRuntime(config=cfg, motion_step_delay_sec=0.0)


def _encode_jpeg(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    return buf.tobytes()


# ---------------------------------------------------------------------------
# 1. Foreground Matcher Anti-Background-Replacement & Target-Missing Tests
# ---------------------------------------------------------------------------


def test_foreground_matcher_resists_background_swap_and_detects_missing_target() -> None:
    ref_img = _make_background(640, 480, variant="wood", gripper_shift=0)
    ref_box = _draw_textured_mug(ref_img, 300.0, 210.0, angle_deg=0.0, scale=1.0)

    sig = extract_foreground_anchor_signature(ref_img, bbox_norm=ref_box)
    anchor = VisualAnchorSpec(
        anchor_id="anc_mug",
        ref_bbox_norm=ref_box,
        ref_hsv_hist=sig["ref_hsv_hist"],
        feature_count=sig["feature_count"],
        anchor_quality="high",
    )

    # Case A: Mug shifted (+72px, -36px) & rotated +12deg while ENTIRE background is swapped + gripper moves!
    live_shifted = _make_background(640, 480, variant="checkerboard_clutter", gripper_shift=35)
    _draw_textured_mug(live_shifted, 372.0, 174.0, angle_deg=12.0, scale=1.0)

    matcher = VisualAnchorMatcher()
    res = matcher.match(live_shifted, ref_img, anchor)
    assert res.ok, f"Foreground matcher failed despite visible mug: {res.reason}"
    assert res.method.startswith("masked_")
    assert abs(res.du_px - 72.0) < 4.0, f"du_px={res.du_px}"
    assert abs(res.dv_px - (-36.0)) < 4.0, f"dv_px={res.dv_px}"
    assert abs(math.degrees(res.d_theta_rad) - 12.0) < 4.0

    # Case B: Target removed completely (background only) -> MUST fail-closed (never falsely lock background!)
    live_missing = _make_background(640, 480, variant="wood", gripper_shift=10)
    res_miss = matcher.match(live_missing, ref_img, anchor)
    assert not res_miss.ok, f"Matcher falsely locked onto empty background: {res_miss}"


# ---------------------------------------------------------------------------
# 2. Closed-Loop Eye-in-Hand IBVS Convergence & SafetySupervisor Guarding
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_closed_loop_ibvs_aligner_converges_via_safety_supervisor(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    await rt.start()
    try:
        chain, _profile = build_urdf_chain("B601-DM")
        # Comfortable mid-workspace hover pose inside ReBot_Arm_DM.urdf joint limits (J2/J3 <= 0)
        q_teach = [0.0, -0.75, -1.05, 0.30, 0.0, 0.0]
        rt.robot.move_joints(q_teach, speed_scale=1.0)
        rt.observation.observe_arm()

        p_cam0, R_cam0 = chain.camera_pose(np.asarray(q_teach, dtype=np.float64))
        z_depth = 0.24
        fx = 520.0

        # Physical mug center shifted laterally in optical frame by (+4.5cm right, -3.0cm down)
        shift_opt = np.array([0.045, -0.030, 0.0], dtype=np.float64)
        mug_world_live = p_cam0 + R_cam0 @ (np.array([0.0, 0.0, z_depth]) + shift_opt)

        ref_img = _make_background(640, 480, variant="wood")
        ref_box = _draw_textured_mug(ref_img, 320.0, 240.0)
        sig = extract_foreground_anchor_signature(ref_img, bbox_norm=ref_box)

        anchor = VisualAnchorSpec(
            anchor_id="anc_001",
            ref_bbox_norm=ref_box,
            ref_hsv_hist=sig["ref_hsv_hist"],
            ref_joints_rad=q_teach,
            nominal_depth_m=z_depth,
            convergence_px=8.0,
            max_correction_xy_m=0.15,
            max_correction_z_m=0.08,
        )

        def _render_live_from_robot_pose() -> tuple[np.ndarray, dict[str, Any]]:
            q_now = np.asarray(rt.robot.read_arm_state().joint_positions_rad[:6], dtype=np.float64)
            p_c, R_c = chain.camera_pose(q_now)
            pt_cam = R_c.T @ (mug_world_live - p_c)
            u = 320.0 + fx * (pt_cam[0] / max(pt_cam[2], 0.05))
            v = 240.0 + fx * (pt_cam[1] / max(pt_cam[2], 0.05))
            img = _make_background(640, 480, variant="checkerboard_clutter")
            _draw_textured_mug(img, float(u), float(v))
            return img, {"live": True, "source": "mock_mono"}

        ctx = SkillContext(
            world=rt.world,
            robot=rt.robot,
            safety=rt.safety,
            observation=rt.observation,
            event_bus=rt.event_bus,
            cancel_event=threading.Event(),
        )
        rt.robot.reset_motion_dispatch_count()

        aligner = VisualAnchorAligner(
            calibration=rt.calibration,
            model_name="B601-DM",
            allow_nominal_urdf_fallback=True,
        )
        report, q_aligned, T_teach, T_aligned, _ch = aligner.align(
            ctx,
            anchor=anchor,
            ref_bgr=ref_img,
            segment_id="motion_1_approach",
            max_iters=15,
            timeout_sec=10.0,
            frame_provider=_render_live_from_robot_pose,
        )
        assert report.ok, f"IBVS aligner failed to converge: {report}"
        assert report.final_error_px <= 8.5
        assert report.iterations >= 2
        assert rt.robot.motion_dispatch_count >= 2
        assert T_teach is not None and T_aligned is not None
        assert len(q_aligned) == 6

        # Verify SafetySupervisor motion block stops alignment fail-closed (Hard Invariant #2)
        rt.robot.move_joints(q_teach, speed_scale=1.0)
        rt.safety.block_motion("unit_test_block")
        rep_blk, *_ = aligner.align(
            ctx,
            anchor=anchor,
            ref_bgr=ref_img,
            max_iters=5,
            frame_provider=_render_live_from_robot_pose,
        )
        rt.safety.unblock_motion()
        assert not rep_blk.ok
        assert "门禁" in rep_blk.message
    finally:
        await rt.stop()


# ---------------------------------------------------------------------------
# 3. SE(3) Local Trajectory Warping + Offline Workspace / IK Pre-Check
# ---------------------------------------------------------------------------


def test_se3_local_trajectory_warping_and_workspace_rejection() -> None:
    chain, profile = build_urdf_chain("B601-DM")
    q_min, q_max = effective_joint_limits_from_config(chain, profile)

    # Create a 12-frame smooth descent segment inside valid B601-DM joint limits (J2/J3 <= 0)
    q0 = np.array([0.0, -0.75, -1.05, 0.30, 0.0, 0.0], dtype=np.float64)
    q1 = np.array([0.0, -0.60, -0.95, 0.25, 0.0, 0.0], dtype=np.float64)
    u = np.linspace(0.0, 1.0, 12)[:, None]
    q_mat = q0[None, :] + u * (q1 - q0)[None, :]
    seg_frames = np.column_stack([q_mat, np.ones(12)])

    T_teach = chain.ee_pose(q0)
    T_aligned = T_teach.copy()
    shift_xyz = np.array([0.035, -0.040, 0.010], dtype=np.float64)
    T_aligned[:3, 3] = T_teach[:3, 3] + shift_xyz

    # Valid shift within workspace -> succeeds with sub-3mm IK accuracy
    res = warp_local_trajectory(
        seg_frames,
        chain=chain,
        T_anchor_teach=T_teach,
        T_anchor_aligned=T_aligned,
        q_min=q_min,
        q_max=q_max,
        enforce_workspace=False,
    )
    assert res.ok, f"SE(3) warp failed unexpectedly: {res.reason}"
    assert res.max_pos_err_m < 0.003
    assert res.max_rot_err_deg < 3.0

    # Verify warped endpoint actually shifted by exact shift_xyz in base_link!
    T_orig_end = chain.ee_pose(q1)
    T_warp_end = chain.ee_pose(res.warped_frames[-1, :6])
    actual_shift = T_warp_end[:3, 3] - T_orig_end[:3, 3]
    assert np.allclose(actual_shift, shift_xyz, atol=0.003), f"actual={actual_shift}, expected={shift_xyz}"

    # Out-of-workspace violation -> rejected offline BEFORE any robot command!
    tight_box = BoundingBox3D(x_min=0.0, x_max=0.10, y_min=-0.05, y_max=0.05, z_min=0.05, z_max=0.15)
    res_oob = warp_local_trajectory(
        seg_frames,
        chain=chain,
        T_anchor_teach=T_teach,
        T_anchor_aligned=T_aligned,
        q_min=q_min,
        q_max=q_max,
        workspace_bounds=tight_box,
        enforce_workspace=True,
    )
    assert not res_oob.ok
    assert "超出安全工作空间" in res_oob.reason


# ---------------------------------------------------------------------------
# 4. Selective L2 vs L1 + Look-Back Anchor Extraction + v1.0 Backward Compat
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_selective_l2_vs_l1_and_v1_0_backward_compat(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    await rt.start()
    try:
        # 4A. Pure non-grasping skill (no gripper close, no manual anchor) -> L1 passthrough (`off`)
        frames = np.column_stack(
            [
                np.linspace([0.0, -0.35, 0.70, 0.0, 0.45, 0.0], [0.25, -0.30, 0.65, 0.0, 0.45, 0.0], 15),
                np.ones(15),
            ]
        )
        wave_traj = LearnedTrajectoryV1(
            skill_name="wave-only",
            display_title="挥手打招呼",
            goal="挥手打招呼",
            recorded_mode="simulation",
            arm_build="sim",
            start_joints_rad=frames[0, :6].tolist(),
            end_joints_rad=frames[-1, :6].tolist(),
            has_gripper_actions=False,
            segments=[
                LearnedSegment(
                    segment_id="motion_1",
                    kind="motion",
                    segment_role="transit",
                    title="挥手",
                    frame_start=0,
                    frame_end=15,
                    duration_sec=0.5,
                )
            ],
            frames_encoded=encode_trajectory_frames(frames),
        )
        extractor = VisualAnchorExtractor(rt.config.teaching)
        enriched, _jpegs, _w = extractor.enrich_trajectory(trajectory=wave_traj, keyframe_jpegs={})
        assert enriched.visual_alignment_mode == "off"
        assert enriched.visual_anchors() == []

        compiler = DemoToSkillCompiler(
            learned_skills_dir=rt.skill_manager.learned_skills_dir,
            data_dir=rt.data_dir,
        )
        await compiler.compile_and_save(trajectory=enriched, keyframe_jpegs={})
        rt.skill_manager.refresh(notify=False)

        replay_skill = LearnedTrajectoryReplaySkill(rt.skill_manager, calibration=rt.calibration)
        ctx = SkillContext(
            world=rt.world,
            robot=rt.robot,
            safety=rt.safety,
            observation=rt.observation,
            event_bus=rt.event_bus,
        )
        res_wave = await replay_skill.execute(ctx, LearnedReplayInput(skill_name="wave-only"))
        assert res_wave.ok
        assert res_wave.output["visual_alignment_used"] is False
        assert res_wave.output["alignment_reports"] == []

        # 4B. Rolling look-back auto-extraction for grasping skill splits long motion into transit + approach!
        q_start = np.array([0.0, -0.35, 0.70, 0.0, 0.45, 0.0])
        q_hover = np.array([0.15, -0.45, 0.85, -0.15, 0.40, 0.0])
        q_grasp = np.array([0.15, -0.35, 0.98, -0.25, 0.40, 0.0])
        m1 = np.linspace(q_start, q_hover, 12)
        m2 = np.linspace(q_hover, q_grasp, 10)[1:]
        grasp_frames = np.column_stack([np.vstack([m1, m2]), np.ones(21)])

        mug_img = _make_background(640, 480, variant="wood")
        _draw_textured_mug(mug_img, 320.0, 230.0)
        mug_jpg = _encode_jpeg(mug_img)

        grasp_traj = LearnedTrajectoryV1(
            skill_name="pick-mug",
            display_title="拿杯子",
            goal="拿杯子",
            recorded_mode="simulation",
            arm_build="sim",
            start_joints_rad=q_start.tolist(),
            end_joints_rad=q_grasp.tolist(),
            has_gripper_actions=True,
            segments=[
                LearnedSegment(segment_id="motion_1", kind="motion", title="靠近杯子", frame_start=0, frame_end=21, duration_sec=0.7),
                LearnedSegment(
                    segment_id="gripper_1",
                    kind="gripper",
                    title="夹住杯子",
                    gripper_action="close",
                    target_open_ratio=0.35,
                    expect_holding=True,
                    duration_sec=0.5,
                    keyframe_ids=["kf_002"],
                ),
            ],
            frames_encoded=encode_trajectory_frames(grasp_frames),
            keyframes=[
                KeyframeAnchor(
                    keyframe_id="kf_002",
                    t_sec=3.5,
                    trigger="gripper_close",
                    label="夹住杯子",
                    joints_rad=q_grasp.tolist(),
                    ee_pose_base_link={"x": 0.33, "y": -0.10, "z": 0.06},
                    gripper_open_ratio=0.35,
                )
            ],
        )
        rolling = [
            RollingCameraFrame(
                t_sec=2.0,
                joints_rad=q_hover.tolist(),
                ee_pose_base_link={"x": 0.33, "y": -0.10, "z": 0.20},
                jpeg_bytes=mug_jpg,
            )
        ]
        grasp_l2, jpegs_l2, _w2 = extractor.enrich_trajectory(
            trajectory=grasp_traj,
            keyframe_jpegs={},
            rolling_frames=rolling,
        )
        assert grasp_l2.visual_alignment_mode == "auto"
        assert len(grasp_l2.visual_anchors()) == 1
        assert any(s.segment_id == "motion_1_transit" and s.anchor_id is None for s in grasp_l2.segments)
        assert any(s.segment_id == "motion_1_approach" and s.anchor_id == "anc_001" for s in grasp_l2.segments)
        assert any(s.segment_id == "gripper_1" and s.verify_spec and s.verify_spec.check_gripper_holding for s in grasp_l2.segments)
        assert len(jpegs_l2) == 1

        # 4C. Legacy v1.0 trajectory.json without ANY L2 fields still loads & replays cleanly!
        legacy_dir = rt.skill_manager.learned_skills_dir / "legacy-v1"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        legacy_raw = {
            "schema_version": "1.0",
            "skill_name": "legacy-v1",
            "display_title": "旧版L1技能",
            "goal": "旧版L1技能",
            "recorded_mode": "simulation",
            "arm_build": "sim",
            "dof": 6,
            "fps": 30.0,
            "total_duration_sec": 0.5,
            "start_joints_rad": frames[0, :6].tolist(),
            "end_joints_rad": frames[-1, :6].tolist(),
            "has_gripper_actions": False,
            "segments": [
                {"segment_id": "motion_1", "kind": "motion", "title": "旧运动段", "frame_start": 0, "frame_end": 15, "duration_sec": 0.5}
            ],
            "frames_encoded": encode_trajectory_frames(frames),
            "keyframes": [],
        }
        (legacy_dir / "trajectory.json").write_text(json.dumps(legacy_raw), encoding="utf-8")
        (legacy_dir / "SKILL.md").write_text(
            "---\nname: legacy-v1\ndescription: legacy skill\nexecution_type: learned_trajectory\n---\n# legacy\n",
            encoding="utf-8",
        )
        rt.skill_manager.refresh(notify=False)
        res_legacy = await replay_skill.execute(ctx, LearnedReplayInput(skill_name="legacy-v1"))
        assert res_legacy.ok
    finally:
        await rt.stop()


# ---------------------------------------------------------------------------
# 5. Fail-Closed Missing Target & Post-Action Empty-Grasp / VLM Judge (Zero Blind Retry!)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_replay_fail_closed_missing_target_and_post_action_verification(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    await rt.start()
    try:
        q0 = np.array([0.0, -0.45, 0.85, -0.15, 0.40, 0.0])
        q1 = np.array([0.0, -0.35, 0.95, -0.25, 0.40, 0.0])
        seg_f = np.column_stack([np.linspace(q0, q1, 8), np.ones(8)])

        ref_img = _make_background(640, 480, variant="wood")
        ref_box = _draw_textured_mug(ref_img, 320.0, 230.0)
        sig = extract_foreground_anchor_signature(ref_img, bbox_norm=ref_box)

        anc = VisualAnchorSpec(
            anchor_id="anc_001",
            keyframe_id="kf_001",
            role="manual",
            target_segment_ids=["motion_1", "gripper_1"],
            ref_bbox_norm=ref_box,
            ref_hsv_hist=sig["ref_hsv_hist"],
            ref_joints_rad=q0.tolist(),
            anchor_quality="high",
            on_align_failure="abort",
        )
        traj = LearnedTrajectoryV1(
            skill_name="grab-coffee-cup",
            display_title="抓取咖啡杯",
            goal="抓取咖啡杯",
            recorded_mode="simulation",
            arm_build="sim",
            start_joints_rad=q0.tolist(),
            end_joints_rad=q1.tolist(),
            has_gripper_actions=True,
            visual_alignment_mode="auto",
            verify_mode="auto",
            segments=[
                LearnedSegment(
                    segment_id="motion_1",
                    kind="motion",
                    segment_role="interaction",
                    title="下压抓杯",
                    frame_start=0,
                    frame_end=8,
                    duration_sec=0.3,
                    anchor_id="anc_001",
                ),
                LearnedSegment(
                    segment_id="gripper_1",
                    kind="gripper",
                    segment_role="gripper",
                    title="夹紧杯子",
                    gripper_action="close",
                    target_open_ratio=0.0,
                    expect_holding=True,
                    anchor_id="anc_001",
                    verify_spec=PostVerifySpec(
                        enabled=True,
                        check_gripper_holding=True,
                        expected_open_ratio=0.35,
                        verify_prompt="夹爪是否稳稳夹住咖啡杯",
                    ),
                ),
            ],
            frames_encoded=encode_trajectory_frames(seg_f),
            keyframes=[
                KeyframeAnchor(
                    keyframe_id="kf_001",
                    t_sec=0.1,
                    trigger="visual_anchor",
                    label="咖啡杯锚点",
                    joints_rad=q0.tolist(),
                    visual_anchor=anc.model_dump(),
                )
            ],
        )
        compiler = DemoToSkillCompiler(learned_skills_dir=rt.skill_manager.learned_skills_dir, data_dir=rt.data_dir)
        await compiler.compile_and_save(trajectory=traj, keyframe_jpegs={"kf_001": _encode_jpeg(ref_img)})
        rt.skill_manager.refresh(notify=False)

        ctx = SkillContext(
            world=rt.world,
            robot=rt.robot,
            safety=rt.safety,
            observation=rt.observation,
            event_bus=rt.event_bus,
        )

        # Case A: Mock camera renders default ChArUco (NOT our mug -> target missing!) -> Fail-Closed abort!
        replay_skill = LearnedTrajectoryReplaySkill(rt.skill_manager, calibration=rt.calibration)
        res_miss = await replay_skill.execute(ctx, LearnedReplayInput(skill_name="grab-coffee-cup"))
        assert not res_miss.ok
        assert res_miss.error_code in (SkillErrorCode.OBJECT_NOT_FOUND, SkillErrorCode.POSTCONDITION_FAILED)
        assert res_miss.output["frames_executed"] == 0  # ZERO blind descent!
        assert res_miss.output["gripper_actions_executed"] == 0

        # Case B: Visual alignment disabled -> runs down and closes gripper in empty air -> GRASP_EMPTY, ZERO retries!
        rt.robot.reset_motion_dispatch_count()
        res_empty = await replay_skill.execute(
            ctx,
            LearnedReplayInput(skill_name="grab-coffee-cup", visual_alignment="off", verify_after_action="proprioceptive"),
        )
        assert not res_empty.ok
        assert res_empty.error_code == SkillErrorCode.GRASP_EMPTY
        assert res_empty.output["gripper_actions_executed"] == 1  # Executed ONCE, NEVER blindly retried!
        assert res_empty.output["verification_reports"][0]["gripper_passed"] is False

        # Case C: Gripper holds object, but VLM verifier judges task failed -> POSTCONDITION_FAILED!
        async def _stub_vlm_fail(_live: Any, _prompt: str, _ref: Any) -> dict[str, Any]:
            return {"passed": False, "confidence": 0.92, "observation": "画面显示杯子倒在桌面上未提起"}

        # Place mock cup directly at EE pose so mock gripper detects holding
        rt.robot.move_joints(q1.tolist(), speed_scale=1.0)
        ee1 = rt.robot.read_arm_state().ee_pose
        rt.robot.inject_object_shift("cup_1", ee1.x, ee1.y, ee1.z)

        replay_vlm = LearnedTrajectoryReplaySkill(
            rt.skill_manager,
            calibration=rt.calibration,
            vision_verifier=_stub_vlm_fail,
        )
        res_vlm = await replay_vlm.execute(
            ctx,
            LearnedReplayInput(skill_name="grab-coffee-cup", visual_alignment="off", verify_after_action="vlm"),
        )
        assert not res_vlm.ok
        assert res_vlm.error_code == SkillErrorCode.POSTCONDITION_FAILED
        assert res_vlm.output["verification_reports"][0]["vlm_checked"] is True
        assert res_vlm.output["verification_reports"][0]["vlm_passed"] is False
    finally:
        await rt.stop()


# ---------------------------------------------------------------------------
# 6. SkillOptimizer (Jittery A->B Cleanup, Refinement, Partial Re-Teach, Rollback)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_skill_optimizer_cleanup_refinement_reteach_and_rollback(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    await rt.start()
    try:
        # Build a skill with a messy jittery/detoured A->B transit segment + accidental short wait + curved interaction segment
        n1 = 50
        u1 = np.linspace(0.0, 1.0, n1)
        q_transit = np.zeros((n1, 6), dtype=np.float64)
        q_transit[:, 0] = 0.6 * u1 + 0.08 * np.sin(10.0 * math.pi * u1)  # heavy hand jitter!
        q_transit[:, 1] = -0.35 - 0.15 * u1 + 0.06 * np.sin(8.0 * math.pi * u1)
        q_transit[:, 2] = 0.70 + 0.10 * u1
        q_transit[:, 4] = 0.45

        n2 = 16
        u2 = np.linspace(0.0, 1.0, n2)
        q_inter = np.zeros((n2, 6), dtype=np.float64)
        q_inter[:, 0] = 0.6 + 0.10 * np.sin(math.pi * u2)  # deliberate curved contact approach
        q_inter[:, 1] = -0.50 + 0.12 * u2
        q_inter[:, 2] = 0.80 + 0.10 * u2
        q_inter[:, 4] = 0.45

        all_f = np.column_stack([np.vstack([q_transit, q_inter]), np.ones(n1 + n2)])
        traj = LearnedTrajectoryV1(
            skill_name="pour-tea",
            display_title="倒茶",
            goal="倒茶",
            recorded_mode="simulation",
            arm_build="sim",
            start_joints_rad=q_transit[0].tolist(),
            end_joints_rad=q_inter[-1].tolist(),
            visual_alignment_mode="off",
            wait_parameters={"wait_1_sec": 1.6},
            segments=[
                LearnedSegment(
                    segment_id="motion_1",
                    kind="motion",
                    segment_role="transit",
                    title="移动到茶壶上方",
                    frame_start=0,
                    frame_end=n1,
                    duration_sec=1.7,
                ),
                LearnedSegment(
                    segment_id="wait_1",
                    kind="wait",
                    segment_role="wait",
                    title="动作驻留等待",
                    duration_sec=1.6,
                    param_name="wait_1_sec",
                ),
                LearnedSegment(
                    segment_id="motion_2",
                    kind="motion",
                    segment_role="interaction",
                    title="贴近茶壶嘴",
                    frame_start=n1,
                    frame_end=n1 + n2,
                    duration_sec=0.55,
                ),
            ],
            frames_encoded=encode_trajectory_frames(all_f),
        )
        compiler = DemoToSkillCompiler(learned_skills_dir=rt.skill_manager.learned_skills_dir, data_dir=rt.data_dir)
        await compiler.compile_and_save(trajectory=traj, keyframe_jpegs={})
        rt.skill_manager.refresh(notify=False)

        # 6A. Optimize transit A->B + prune short accidental wait
        opt = SkillOptimizer(rt.skill_manager, rt.config.teaching, rt.config.hardware.arm_limits)
        rep = opt.optimize_trajectory("pour-tea", mode="simplify_transit", drop_short_waits_sec=2.0)
        assert rep.revision_id
        assert "motion_1" in rep.segments_optimized
        assert rep.waits_removed == 1
        assert rep.path_reduction_pct > 15.0
        assert rep.peak_accel_after_rad_s2 < rep.peak_accel_before_rad_s2

        # Verify curved interaction segment preserved its midpoint bend (not blind-straightened!)
        _, raw_after = rt.skill_manager.load_learned_trajectory("pour-tea")
        t_after = LearnedTrajectoryV1.model_validate(raw_after)
        f_after = decode_trajectory_frames(t_after.frames_encoded)
        seg2 = next(s for s in t_after.segments if s.segment_id == "motion_2")
        seg2_arr = f_after[seg2.frame_start : seg2.frame_end, :6]
        assert float(np.max(seg2_arr[:, 0])) > 0.65

        # 6B. Verbal incremental refinement (Cartesian bias + per-segment speed + new trigger phrase)
        ref_res = await rt.teaching.refine_skill(
            "pour-tea",
            segment_target="贴近茶壶嘴",
            offset_xyz_m=[0.015, -0.010, 0.0],
            offset_yaw_deg=5.0,
            segment_speed_scale=0.45,
            add_trigger_phrases=["帮我沏壶茶"],
        )
        assert ref_res["ok"]
        matched_cat = rt.skill_manager.match_learned_skill_by_text("请帮我沏壶茶吧")
        assert matched_cat is not None and matched_cat.name == "pour-tea"

        # 6C. Safe partial single-segment re-teaching (must start in PAUSED lock, zero drop!)
        rt_start = await rt.teaching.start_segment_reteach(skill_name="pour-tea", segment_id="motion_1")
        assert rt_start["ok"]
        assert rt_start["teaching"]["mode"] == "re_teach_segment"
        assert rt_start["teaching"]["state"] == "PAUSED"  # Safely held until user confirms!

        res_resume = await rt.teaching.resume_session()
        assert res_resume["ok"]
        assert res_resume["teaching"]["state"] == "RECORDING"

        await rt.teaching.record_mock_drag(joints_rad=[0.1, -0.38, 0.73, 0.0, 0.45, 0.0])
        await rt.teaching.record_mock_drag(joints_rad=[0.35, -0.44, 0.77, 0.0, 0.45, 0.0])
        await rt.teaching.record_mock_drag(joints_rad=[0.60, -0.50, 0.80, 0.0, 0.45, 0.0])

        rt_fin = await rt.teaching.finish_session()
        assert rt_fin["ok"]
        assert rt_fin["segment_id"] == "motion_1"

        # 6D. Rollback twice (undo re-teach -> undo refine -> undo optimize) cleanly!
        rb1 = await rt.teaching.rollback_skill("pour-tea")
        assert rb1["ok"]
        rb2 = await rt.teaching.rollback_skill("pour-tea")
        assert rb2["ok"]
        rb3 = await rt.teaching.rollback_skill("pour-tea")
        assert rb3["ok"]
        _, raw_orig = rt.skill_manager.load_learned_trajectory("pour-tea")
        assert len(raw_orig["segments"]) == 3  # wait_1 restored!
    finally:
        await rt.stop()


# ---------------------------------------------------------------------------
# 7. Active Teaching Voice Fast-Path for L2 Visual Anchor
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_active_teaching_voice_fast_path_mark_anchor(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    await rt.start()
    try:
        start = await rt.teaching.start_session(goal="按咖啡机按钮")
        assert start["ok"]
        await rt.teaching.record_mock_drag(joints_rad=[0.1, -0.40, 0.78, 0.0, 0.42, 0.0])

        turn = await rt.handle_user_input("记录锚点", session_id="s_l2", modality="voice")
        assert turn["harness_id"] == "teaching_fast_path"
        assert turn["tool_calls"][0]["args"]["action"] == "mark_anchor"

        snap = rt.teaching.status_snapshot()
        assert snap["anchors_count"] == 1
        assert snap["keyframes_count"] >= 2

        await rt.teaching.cancel_session(reason="test_done")
    finally:
        await rt.stop()

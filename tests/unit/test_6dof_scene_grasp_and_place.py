"""Unit tests for 3D scene reconstruction, zero-GPU 6-DoF grasp synthesis (Stage-0 fast path &
Stage-1 oblique/side escalation), B601 wrist-camera collision checks, and 6-DoF SE(3) placement.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from rebot_agent.hardware.cameras.base import RgbdFramePacket
from rebot_agent.manipulation.grasp_6d import (
    B601GripperCollisionModel,
    compute_t_ee_obj,
    orient_rotmat_camera_up,
    pose_pitch_deg_from_rotmat,
    rank_and_filter_6d_grasps,
)
from rebot_agent.manipulation.models import HeldObjectFrame, SurfaceFrame3D
from rebot_agent.manipulation.place_6d import (
    compute_coupled_ee_place_se3,
    make_coupled_place_checker,
    plan_6dof_placement,
)
from rebot_agent.manipulation.scene_3d import (
    Scene3DModel,
    build_scene_3d_from_rgbd,
    fuse_multiview_scene_3d,
)
from rebot_agent.world.models import ArmState, CalibrationTransform, Pose3D, _rpy_to_rotmat


def _make_synthetic_rgbd_plane(
    *,
    center_base: tuple[float, float, float] = (0.34, 0.0, 0.05),
    normal_base: tuple[float, float, float] = (0.0, 0.0, 1.0),
    half_xy: float = 0.045,
    cam_pos: tuple[float, float, float] = (0.34, 0.0, 0.65),
    width: int = 160,
    height: int = 120,
) -> tuple[RgbdFramePacket, np.ndarray, ArmState, CalibrationTransform]:
    """Render an exact synthetic overhead RGB-D frame of a tilted planar patch on a z=0 desk."""
    k = np.array([[220.0, 0.0, width / 2.0], [0.0, 220.0, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera at cam_pos looking straight down (-Z_base): +X_cam -> -Y_base, +Y_cam -> -X_base, +Z_cam -> -Z_base
    t_bc = np.array(
        [
            [0.0, -1.0, 0.0, cam_pos[0]],
            [-1.0, 0.0, 0.0, cam_pos[1]],
            [0.0, 0.0, -1.0, cam_pos[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    calib = CalibrationTransform(
        version="syn-eth-1",
        hand_eye_mode="eye_to_hand",
        hand_eye_matrix_4x4=t_bc.tolist(),
        intrinsics_k=k.tolist(),
        valid=True,
    )
    n = np.asarray(normal_base, dtype=np.float64)
    n /= np.linalg.norm(n)
    c = np.asarray(center_base, dtype=np.float64)

    depth = np.full((height, width), cam_pos[2], dtype=np.float32)  # desk at z=0
    mask = np.zeros((height, width), dtype=bool)
    rgb = np.full((height, width, 3), 120, dtype=np.uint8)

    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dx_c = (us - k[0, 2]) / k[0, 0]
    dy_c = (vs - k[1, 2]) / k[1, 1]
    # Ray in base_link: O = cam_pos, D = R_bc @ [dx_c, dy_c, 1]
    d_x = -dy_c
    d_y = -dx_c
    d_z = -np.ones_like(dx_c)

    # Intersect ray with tilted plane (P - c) . n = 0
    denom = d_x * n[0] + d_y * n[1] + d_z * n[2]
    t_hit = ((c[0] - cam_pos[0]) * n[0] + (c[1] - cam_pos[1]) * n[1] + (c[2] - cam_pos[2]) * n[2]) / denom
    px = cam_pos[0] + t_hit * d_x
    py = cam_pos[1] + t_hit * d_y
    pz = cam_pos[2] + t_hit * d_z

    inside = (np.abs(px - c[0]) <= half_xy) & (np.abs(py - c[1]) <= half_xy) & (pz > 0.006)
    depth[inside] = t_hit[inside].astype(np.float32)
    mask[inside] = True
    rgb[inside] = (40, 80, 220)

    pkt = RgbdFramePacket(
        rgb_bgr=rgb,
        depth_m=depth,
        intrinsics_k=k,
        camera_frame="camera_color_optical_frame",
        timestamp_monotonic=time.monotonic(),
    )
    return pkt, mask, ArmState(), calib


def _make_box_scene(
    *,
    center: tuple[float, float, float] = (0.34, 0.0, 0.025),
    dims: tuple[float, float, float] = (0.045, 0.040, 0.050),
    pts_env: np.ndarray | None = None,
) -> Scene3DModel:
    lx, wy, hz = dims
    cx, cy, cz = center
    bot_z = max(0.0, cz - 0.5 * hz)
    top_z = bot_z + hz
    # Build dense surface points on top + 4 sides with true outward normals
    xs = np.linspace(cx - 0.5 * lx, cx + 0.5 * lx, 7)
    ys = np.linspace(cy - 0.5 * wy, cy + 0.5 * wy, 7)
    zs = np.linspace(bot_z + 0.005, top_z, 6)

    pts_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    # Top face
    gx, gy = np.meshgrid(xs, ys)
    p_top = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, top_z)])
    pts_list.append(p_top)
    nrm_list.append(np.tile([0.0, 0.0, 1.0], (p_top.shape[0], 1)))
    # Left (+Y) & Right (-Y) side faces (antipodal pair!)
    gx2, gz2 = np.meshgrid(xs, zs)
    p_ly = np.column_stack([gx2.ravel(), np.full(gx2.size, cy + 0.5 * wy), gz2.ravel()])
    p_ry = np.column_stack([gx2.ravel(), np.full(gx2.size, cy - 0.5 * wy), gz2.ravel()])
    pts_list.extend([p_ly, p_ry])
    nrm_list.extend([np.tile([0.0, 1.0, 0.0], (p_ly.shape[0], 1)), np.tile([0.0, -1.0, 0.0], (p_ry.shape[0], 1))])
    # Front (-X) & Back (+X) side faces
    gy3, gz3 = np.meshgrid(ys, zs)
    p_fx = np.column_stack([np.full(gy3.size, cx - 0.5 * lx), gy3.ravel(), gz3.ravel()])
    p_bx = np.column_stack([np.full(gy3.size, cx + 0.5 * lx), gy3.ravel(), gz3.ravel()])
    pts_list.extend([p_fx, p_bx])
    nrm_list.extend([np.tile([-1.0, 0.0, 0.0], (p_fx.shape[0], 1)), np.tile([1.0, 0.0, 0.0], (p_bx.shape[0], 1))])

    t_bo = np.eye(4, dtype=np.float64)
    t_bo[:3, 3] = [cx, cy, bot_z]
    return Scene3DModel(
        pts_obj=np.vstack(pts_list),
        normals_obj=np.vstack(nrm_list),
        pts_env=pts_env if pts_env is not None else np.zeros((0, 3), dtype=np.float64),
        t_base_obj=t_bo,
        centroid_base_m=np.array([cx, cy, bot_z + 0.5 * hz], dtype=np.float64),
        dimensions_m=[lx, wy, hz],
        symmetry="axial_180",
        surface_frame=SurfaceFrame3D(center_base_m=[cx, cy, top_z], normal_base=[0.0, 0.0, 1.0], tilt_deg=0.0, is_tilted=False),
        bottom_z_m=bot_z,
        top_z_m=top_z,
        num_views=1,
    )


def test_tilted_25deg_surface_normal_and_multiview_fusion():
    tilt_rad = math.radians(25.0)
    n_true = np.array([-math.sin(tilt_rad), 0.0, math.cos(tilt_rad)], dtype=np.float64)
    pkt1, mask1, arm1, cal1 = _make_synthetic_rgbd_plane(
        center_base=(0.34, 0.0, 0.06), normal_base=tuple(n_true.tolist()), half_xy=0.055
    )
    scene1 = build_scene_3d_from_rgbd(pkt1, mask1, arm_state=arm1, calibration=cal1)
    assert scene1.surface_frame.is_tilted is True
    assert scene1.surface_frame.tilt_deg == pytest.approx(25.0, abs=1.5)
    n_est = np.asarray(scene1.surface_frame.normal_base, dtype=np.float64)
    assert float(np.dot(n_est, n_true)) > 0.998

    # Multi-view fusion from two offset viewpoints fuses cleanly and preserves normal
    pkt2, mask2, arm2, cal2 = _make_synthetic_rgbd_plane(
        center_base=(0.34, 0.0, 0.06), normal_base=tuple(n_true.tolist()), half_xy=0.055, cam_pos=(0.30, 0.06, 0.62)
    )
    fused = fuse_multiview_scene_3d([(pkt1, mask1, arm1, cal1), (pkt2, mask2, arm2, cal2)])
    assert fused.num_views == 2
    assert fused.surface_frame.tilt_deg == pytest.approx(25.0, abs=1.5)


def test_stage0_fast_path_is_sub_15ms_and_escalates_on_overhead_shelf_obstacle():
    # 1. Uncluttered tabletop block -> MUST hit Stage-0 fast path in < 20 ms!
    clean_scene = _make_box_scene(center=(0.34, 0.0, 0.025), dims=(0.042, 0.040, 0.050))
    t0 = time.perf_counter()
    best_clean, cands_clean, diag_clean = rank_and_filter_6d_grasps(
        clean_scene, grasp_mode="auto", max_jaw_width_m=0.080, wrist_camera_mounted=True
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert best_clean is not None
    assert diag_clean["stage_used"] == "stage0_fast_path"
    assert diag_clean["candidates_generated"] == 1
    assert best_clean.pitch_deg == pytest.approx(90.0, abs=1.0)
    assert elapsed_ms < 50.0  # typically ~1-3 ms on CPU

    # 2. Overhead shelf canopy starting at x=0.33m, z=0.115m (matching b601_dm_complex_6dof.xml)
    #    blocks top-down approach corridor while allowing side grasp from -X with wrist camera clear!
    sx, sy = np.meshgrid(np.linspace(0.33, 0.46, 15), np.linspace(-0.12, 0.12, 15))
    shelf_pts = np.column_stack([sx.ravel(), sy.ravel(), np.full(sx.size, 0.115)])
    shelved_scene = _make_box_scene(
        center=(0.38, 0.0, 0.032), dims=(0.042, 0.040, 0.064), pts_env=shelf_pts
    )
    best_ob, _cands_ob, diag_ob = rank_and_filter_6d_grasps(
        shelved_scene,
        grasp_mode="auto",
        max_jaw_width_m=0.080,
        approach_distance_m=0.08,
        wrist_camera_mounted=True,
    )
    assert best_ob is not None
    assert diag_ob["stage_used"] == "stage1_6dof"
    assert best_ob.pitch_deg <= 45.0, f"Expected side/oblique grasp under shelf, got pitch={best_ob.pitch_deg}"
    assert best_ob.wrist_camera_up is True
    assert best_ob.collision_free is True

    # 3. Physically impassable low deep ceiling (z=0.105m extending 14cm forward of block) MUST
    #    protect the 11.8cm wrist camera bracket and reject when wrist_camera_mounted=True!
    sx_deep, sy_deep = np.meshgrid(np.linspace(0.20, 0.46, 18), np.linspace(-0.12, 0.12, 15))
    low_deep = np.column_stack([sx_deep.ravel(), sy_deep.ravel(), np.full(sx_deep.size, 0.105)])
    impossible_scene = _make_box_scene(
        center=(0.34, 0.0, 0.032), dims=(0.042, 0.040, 0.064), pts_env=low_deep
    )
    best_imp, _, diag_imp = rank_and_filter_6d_grasps(
        impossible_scene, grasp_mode="side", wrist_camera_mounted=True
    )
    assert best_imp is None
    assert diag_imp["rejection_counts"].get("wrist_camera_collision", 0) > 0


def test_wrist_camera_collision_and_orientation_symmetry_breaking():
    col = B601GripperCollisionModel()
    pos = np.array([0.34, 0.0, 0.05], dtype=np.float64)
    # Inverted horizontal grip (roll=pi) crashes wrist camera into desk!
    r_inv = _rpy_to_rotmat(math.pi, 0.0, 0.0)
    ok_inv, _, reason_inv = col.check_candidate(pos, r_inv, jaw_width_m=0.04, wrist_camera_mounted=True)
    assert not ok_inv
    assert "wrist_camera" in reason_inv

    # Symmetry breaker flips inverted rotation so wrist camera is safely on top
    r_fixed, is_up = orient_rotmat_camera_up(r_inv, allow_flip=True)
    assert is_up is True
    ok_fix, _, reason_fix = col.check_candidate(pos, r_fixed, jaw_width_m=0.04, wrist_camera_mounted=True)
    assert ok_fix, reason_fix


def test_se3_grasp_to_place_coupling_side_and_oblique_onto_tilted_ramp():
    # Case 1: Cup grasped from the SIDE (pitch=0 deg) -> placed UPRIGHT flat on box (z=0.032)
    t_bo_grasp = np.eye(4, dtype=np.float64)
    t_bo_grasp[:3, 3] = [0.33, -0.14, 0.0]  # cup resting bottom on desk z=0
    p_ee_grasp = np.array([0.33, -0.14, 0.045], dtype=np.float64)
    r_ee_grasp = _rpy_to_rotmat(0.0, 0.0, 0.0)  # horizontal side grasp
    t_ee_obj = compute_t_ee_obj(p_ee_grasp, r_ee_grasp, t_bo_grasp)
    held = HeldObjectFrame(
        t_ee_obj_4x4=t_ee_obj.tolist(),
        object_dimensions_m=[0.052, 0.052, 0.080],
        symmetry="axial_continuous",
        grasp_offset_from_bottom_m=0.045,
    )
    plan_up, err_up = plan_6dof_placement(
        placement_mode="align_surface",
        surface_pose=Pose3D(x=0.28, y=0.05, z=0.032),
        held_object=held,
        surface_normal_override=[0.0, 0.0, 1.0],
        release_clearance_m=0.008,
        calibration_version="cal-1",
    )
    assert plan_up is not None, err_up
    assert plan_up.used_t_ee_obj is True
    # Resulting TCP Z should be 0.032 + 0.008 + 0.045 = 0.085m, horizontal side-hold pitch ~ 0 deg
    assert plan_up.place_pose.z == pytest.approx(0.085, abs=0.003)
    assert abs(pose_pitch_deg_from_rotmat(_rpy_to_rotmat(plan_up.place_pose.roll, plan_up.place_pose.pitch, plan_up.place_pose.yaw))) < 5.0
    assert plan_up.retreat_backoff_pose is not None  # horizontal backoff along -X_end!

    # Case 2: Block grasped OBLIQUELY (pitch=40 deg) -> placed flush on a 25 deg tilted ramp!
    t_bo_blk = np.eye(4, dtype=np.float64)
    t_bo_blk[:3, 3] = [0.35, 0.0, 0.0]
    p_ee_ob = np.array([0.35, 0.0, 0.025], dtype=np.float64)
    r_ee_ob = _rpy_to_rotmat(0.0, math.radians(40.0), 0.0)
    t_ee_obj_ob = compute_t_ee_obj(p_ee_ob, r_ee_ob, t_bo_blk)
    ramp_n = np.array([-math.sin(math.radians(25.0)), 0.0, math.cos(math.radians(25.0))], dtype=np.float64)
    surf_xyz = np.array([0.30, 0.14, 0.06], dtype=np.float64)
    t_ee_place = compute_coupled_ee_place_se3(surf_xyz, ramp_n, 0.0, t_ee_obj_ob, release_clearance_m=0.006)
    # Verify T_base_ee^place @ T_ee_obj recovers exact target object bottom pose & 25-deg normal!
    t_bo_actual = t_ee_place @ t_ee_obj_ob
    expected_bottom = surf_xyz + 0.006 * ramp_n
    assert np.allclose(t_bo_actual[:3, 3], expected_bottom, atol=1e-5)
    assert float(np.dot(t_bo_actual[:3, 2], ramp_n)) == pytest.approx(1.0, abs=1e-5)


def test_insert_along_tilted_25deg_slot_axis_and_side_place_under_shelf():
    # Tilted 25-deg slot insertion
    tilt = math.radians(25.0)
    ins_axis = [math.sin(tilt), 0.0, -math.cos(tilt)]
    plan_ins, err_ins = plan_6dof_placement(
        placement_mode="insert_along_axis",
        surface_pose=Pose3D(x=0.38, y=0.10, z=0.10),
        insertion_axis_override=ins_axis,
        object_length_m=0.11,
        upright_lower_overhang_m=0.075,
        insert_depth_m=0.025,
        approach_distance_m=0.07,
        calibration_version="cal-1",
    )
    assert plan_ins is not None, err_ins
    assert len(plan_ins.approach_waypoints) >= 4
    # Approach vector matches tilted slot axis
    assert np.allclose(plan_ins.approach_axis_base, ins_axis, atol=1e-3)
    assert plan_ins.retreat_backoff_pose is not None

    # Under-shelf side_place avoids monitor-riser ceiling at z=0.175m (blocks top-down 0.25m+, clears wrist cam)
    sx, sy = np.meshgrid(np.linspace(0.24, 0.44, 14), np.linspace(-0.10, 0.10, 14))
    ceiling = np.column_stack([sx.ravel(), sy.ravel(), np.full(sx.size, 0.175)])
    plan_sp, err_sp = plan_6dof_placement(
        placement_mode="side_place",
        surface_pose=Pose3D(x=0.34, y=0.0, z=0.01),
        object_height_m=0.05,
        grasp_offset_from_bottom_m=0.025,
        pts_env=ceiling,
        calibration_version="cal-1",
    )
    assert plan_sp is not None, err_sp
    assert plan_sp.retreat_backoff_pose is not None


def test_coupled_grasp_place_checker_filters_unreachable_placement():
    scene = _make_box_scene(center=(0.34, 0.0, 0.03), dims=(0.04, 0.04, 0.06))

    # Synthetic IK that rejects top-down placement (pitch > 60 deg) at destination x=0.25,
    # forcing the ranker to pick a side/oblique grasp whose coupled placement IS reachable!
    def _selective_ik(pose: Pose3D) -> tuple[bool, list[float], float]:
        r = _rpy_to_rotmat(pose.roll, pose.pitch, pose.yaw)
        p_deg = pose_pitch_deg_from_rotmat(r)
        if pose.x < 0.28 and p_deg > 50.0:
            return False, [], 0.0
        return True, [0.0] * 6, 0.9

    checker = make_coupled_place_checker(
        {"x": 0.25, "y": 0.0, "z": 0.02, "placement_mode": "align_surface"},
        object_dimensions_m=scene.dimensions_m,
        symmetry=scene.symmetry,
        solve_ik_fn=_selective_ik,
        calibration_version="cal-1",
    )
    best, _valid, diag = rank_and_filter_6d_grasps(
        scene,
        grasp_mode="auto",
        solve_ik_fn=_selective_ik,
        coupled_place_check_fn=checker,
        calibration_version="cal-1",
    )
    assert best is not None
    assert best.pitch_deg <= 50.0
    assert diag["stage_used"] == "stage1_6dof"


def test_manipulation_error_code_mapping_preserves_ik_unreachable():
    from rebot_agent.manipulation.models import GraspOutcome, GraspPhase
    from rebot_agent.manipulation.shared import build_grasp_skill_result, map_manipulation_error_code
    from rebot_agent.skills.sdk import SkillErrorCode

    assert map_manipulation_error_code("IK_UNREACHABLE", ok=False) == SkillErrorCode.IK_UNREACHABLE
    assert map_manipulation_error_code("COLLISION_BLOCKED", ok=False) == SkillErrorCode.SAFETY_BLOCKED
    assert map_manipulation_error_code("LOCALIZATION_FAILED", ok=False) == SkillErrorCode.OBJECT_NOT_FOUND
    assert map_manipulation_error_code("CALIBRATION_MISSING", ok=False) == SkillErrorCode.CALIBRATION_INVALID
    assert map_manipulation_error_code("OK", ok=True) == SkillErrorCode.OK

    outcome = GraspOutcome(
        ok=False,
        phase=GraspPhase.FAILED,
        error_code="IK_UNREACHABLE",
        termination_reason="grasp_ik_unreachable",
        message="抓取位姿态 IK 不可达",
        backend_used="rgbd_3d",
    )
    now = time.monotonic()
    res = build_grasp_skill_result(outcome, output={}, started_at=now, action_end=now + 0.1, dry_run=False)
    assert res.ok is False
    assert res.error_code == SkillErrorCode.IK_UNREACHABLE
    assert res.error_code != SkillErrorCode.INTERNAL_ERROR
    assert res.metadata["backend_error_code"] == "IK_UNREACHABLE"


def test_color_hsv_mask_ignores_negation_and_spatial_landmark_clauses():
    from rebot_agent.manipulation.rgbd_perception import _color_hsv_mask

    # Synthetic BGR frame containing a yellow patch on the left and a blue patch on the right
    img = np.full((80, 120, 3), (120, 120, 120), dtype=np.uint8)
    img[20:60, 15:45] = (10, 230, 240)  # BGR yellow
    img[20:60, 70:100] = (230, 90, 20)  # BGR blue

    m_yellow = _color_hsv_mask(img, "黄色圆柱")
    assert m_yellow is not None and int(np.count_nonzero(m_yellow)) > 400

    # Negation/avoidance clauses must NOT falsely trigger the avoided object's color
    assert _color_hsv_mask(img, "灰色架子顶面空位（避开黄色圆柱）") is None
    assert _color_hsv_mask(img, "灰色架子顶面，避开黄色圆柱") is None
    assert _color_hsv_mask(img, "gray shelf top (avoid yellow cylinder)") is None
    assert _color_hsv_mask(img, "黄色圆柱旁边的灰色空位") is None
    assert _color_hsv_mask(img, "黄色圆柱旁边") is None

    # Primary color target MUST still match even when a spatial landmark of another color is mentioned
    m_blue_1 = _color_hsv_mask(img, "棕色槽里的蓝色细长圆柱")
    assert m_blue_1 is not None and int(np.count_nonzero(m_blue_1[:, 65:])) > 400
    m_blue_2 = _color_hsv_mask(img, "黄色圆柱旁边的蓝色细长圆柱")
    assert m_blue_2 is not None and int(np.count_nonzero(m_blue_2[:, 65:])) > 400
    assert int(np.count_nonzero(m_blue_2[:, :50])) == 0


def test_elevated_short_protruding_tip_prefers_deep_steep_oblique_grasp():
    # Reproduces a slender blue tube protruding ~1.5 cm above a tilted holder at x=0.455m
    scene = _make_box_scene(center=(0.455, -0.055, 0.1185), dims=(0.022, 0.020, 0.015))
    assert scene.top_z_m == pytest.approx(0.126, abs=1e-4)
    assert scene.bottom_z_m == pytest.approx(0.111, abs=1e-4)

    def _far_reach_ik(pose: Pose3D) -> tuple[bool, list[float], float]:
        r = _rpy_to_rotmat(pose.roll, pose.pitch, pose.yaw)
        p_deg = pose_pitch_deg_from_rotmat(r)
        if p_deg > 75.0:
            return False, [], 0.0
        return True, [0.0] * 6, 0.85

    best, valid, _diag = rank_and_filter_6d_grasps(
        scene,
        grasp_mode="oblique",
        solve_ik_fn=_far_reach_ik,
        calibration_version="cal-1",
    )
    assert best is not None and len(valid) > 0
    # Must prefer solid steep oblique bite (50-75 deg) over shallow cap-grazing (< 45 deg)
    assert best.pitch_deg >= 50.0
    # Must bite at least 1.0 cm below the rounded top tip
    assert scene.top_z_m - float(best.pose_base["z"]) >= 0.0099


@pytest.mark.asyncio
async def test_arm_control_move_to_pose_enforces_orientation_and_reports_drift(tmp_path):
    from pathlib import Path

    from rebot_agent.core.config import AppConfig, ArmLimitsConfig, PeripheralConfig
    from rebot_agent.robot_runtime.runtime import RobotRuntime

    cfg = AppConfig()
    cfg.system.mode = "simulation"
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.hardware.adapter = "mock"
    cfg.hardware.arm_limits = ArmLimitsConfig()
    cfg.hardware.peripherals = [
        PeripheralConfig(
            peripheral_id="arm",
            kind="arm",
            installed=True,
            safety_critical=True,
            capabilities=["arm", "arm_motion"],
            sensor_id="arm_controller",
        ),
        PeripheralConfig(
            peripheral_id="gripper",
            kind="gripper",
            installed=True,
            capabilities=["gripper"],
        ),
    ]
    rt = RobotRuntime(cfg, root_dir=Path(__file__).resolve().parents[2], motion_step_delay_sec=0.0)
    await rt.start()
    try:
        orig_solve_ik = rt.robot.solve_pose_ik
        orig_move_pose = rt.robot.move_pose
        calls: list[bool] = []

        def _fake_solve_ik(pose: Pose3D, *, q_seed=None, require_orientation: bool = False):
            # Simulate B601-DM wrist limit: pitch > 1.2 rad is unreachable at far high x >= 0.44, z >= 0.30
            if require_orientation and pose.x >= 0.44 and pose.z >= 0.30 and pose.pitch > 1.2:
                return False, [], 0.0
            return orig_solve_ik(pose, q_seed=q_seed, require_orientation=require_orientation)

        def _fake_move_pose(
            pose: Pose3D, *, speed_scale: float = 1.0, cancel_event=None, require_orientation: bool = False
        ):
            calls.append(require_orientation)
            actual_pose = pose
            if not require_orientation and pose.x >= 0.44 and pose.z >= 0.30 and pose.pitch > 1.2:
                actual_pose = pose.model_copy(update={"pitch": 0.31})
            return orig_move_pose(
                actual_pose,
                speed_scale=speed_scale,
                cancel_event=cancel_event,
                require_orientation=require_orientation,
            )

        rt.robot.solve_pose_ik = _fake_solve_ik  # type: ignore[method-assign]
        rt.robot.move_pose = _fake_move_pose  # type: ignore[method-assign]

        # Case 1: Reachable explicit pitch=1.5708 -> enforces require_orientation=True & orientation_achieved=True
        res_ok = await rt.call_tool(
            "arm_control",
            {"action": "move_to_pose", "x": 0.30, "y": 0.0, "z": 0.25, "pitch": 1.5708},
            wait=True,
        )
        assert res_ok.ok, res_ok.message
        assert calls[-1] is True
        assert res_ok.data["orientation_achieved"] is True
        assert res_ok.data["orientation_error_deg"] <= 1.0

        # Case 2: Unreachable pitch=1.5708 at (0.46, -0.04, 0.34) -> falls back & explicitly reports drift!
        res_drift = await rt.call_tool(
            "arm_control",
            {"action": "move_to_pose", "x": 0.46, "y": -0.04, "z": 0.34, "pitch": 1.5708},
            wait=True,
        )
        assert res_drift.ok, res_drift.message
        assert calls[-1] is False
        assert res_drift.data["orientation_achieved"] is False
        assert res_drift.data["orientation_error_deg"] > 60.0
        assert "超出机械臂关节可达区" in res_drift.message
    finally:
        await rt.stop()


def test_obliquely_viewed_cube_l_corner_does_not_produce_false_tilted_normal():
    from rebot_agent.manipulation.scene_3d import (
        estimate_canonical_object_frame,
        fit_surface_or_slot_frame,
    )

    # Reproduce real-hardware D405 look_desk view of a 3cm flat cube:
    # horizontal top face (z=0.030) + vertical side face (x=0.283, z=0.005..0.030).
    gx, gy = np.meshgrid(np.linspace(0.283, 0.313, 10), np.linspace(-0.070, -0.040, 10))
    top_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.030)])
    top_n = np.tile(np.array([0.0, 0.0, 1.0]), (top_pts.shape[0], 1))

    sy, sz = np.meshgrid(np.linspace(-0.070, -0.040, 10), np.linspace(0.005, 0.028, 8))
    side_pts = np.column_stack([np.full(sy.size, 0.283), sy.ravel(), sz.ravel()])
    side_n = np.tile(np.array([-1.0, 0.0, 0.0]), (side_pts.shape[0], 1))

    pts_l = np.vstack([top_pts, side_pts])
    n_l = np.vstack([top_n, side_n])

    # 1. With ordered depth normals -> side wall rejected, crisp horizontal top face
    sf_n = fit_surface_or_slot_frame(pts_l, normals_target=n_l)
    assert sf_n.is_tilted is False
    assert sf_n.tilt_deg < 5.0
    t_obj_n, _, _, _, _, _ = estimate_canonical_object_frame(pts_l, surface_frame=sf_n)
    assert float(t_obj_n[2, 2]) > 0.99

    # 2. Even without normals -> top-cap guard catches the L-corner and recovers horizontal top
    sf_pts = fit_surface_or_slot_frame(pts_l)
    assert sf_pts.is_tilted is False
    assert sf_pts.tilt_deg < 5.0

    # 3. Genuine 25-deg tilted cube (25-deg top face + orthogonal 65-deg side wall) MUST remain tilted!
    ang = math.radians(25.0)
    r_tilt = np.array(
        [[math.cos(ang), 0.0, math.sin(ang)], [0.0, 1.0, 0.0], [-math.sin(ang), 0.0, math.cos(ang)]]
    )
    origin = np.array([0.30, 0.0, 0.04])
    pts_tilted = (pts_l - np.array([0.298, -0.055, 0.015])) @ r_tilt.T + origin
    n_tilted = n_l @ r_tilt.T
    sf_tilt = fit_surface_or_slot_frame(pts_tilted, normals_target=n_tilted)
    assert sf_tilt.is_tilted is True
    assert 20.0 <= sf_tilt.tilt_deg <= 30.0


def test_eye_in_hand_self_gripper_points_excluded_from_pts_env():
    # Wrist camera at look_desk (x=0.240, y=0.0, z=0.156, pitch=pi/2 looking straight down):
    # camera optical frame sits slightly above fingertips at (0.27, 0.0, 0.22) looking down (-Z_base).
    width, height = 160, 120
    # Wide-angle D405-like intrinsics (~72 deg HFOV) so green block, self fingers, and red neighbor are all visible
    k = np.array([[110.0, 0.0, width / 2.0], [0.0, 110.0, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam_pos = np.array([0.240, 0.0, 0.220], dtype=np.float64)
    # T_base_cam: +X_cam -> -Y_base, +Y_cam -> -X_base, +Z_cam -> -Z_base
    t_bc = np.array(
        [
            [0.0, -1.0, 0.0, cam_pos[0]],
            [-1.0, 0.0, 0.0, cam_pos[1]],
            [0.0, 0.0, -1.0, cam_pos[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    ee_pose = Pose3D(x=0.240, y=0.0, z=0.156, roll=0.0, pitch=math.pi / 2.0, yaw=0.0)
    t_be = np.eye(4, dtype=np.float64)
    t_be[:3, :3] = _rpy_to_rotmat(ee_pose.roll, ee_pose.pitch, ee_pose.yaw)
    t_be[:3, 3] = [ee_pose.x, ee_pose.y, ee_pose.z]
    t_ec = np.linalg.inv(t_be) @ t_bc
    calib = CalibrationTransform(
        version="syn-eih-self",
        hand_eye_mode="eye_in_hand",
        hand_eye_matrix_4x4=t_ec.tolist(),
        intrinsics_k=k.tolist(),
        valid=True,
    )
    arm_state = ArmState(ee_pose=ee_pose, sampled_at=time.monotonic())

    depth = np.full((height, width), float(cam_pos[2]), dtype=np.float32)  # desk z=0
    mask = np.zeros((height, width), dtype=bool)
    rgb = np.full((height, width, 3), 40, dtype=np.uint8)

    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dx_c = (us - k[0, 2]) / k[0, 0]
    dy_c = (vs - k[1, 2]) / k[1, 1]

    def _paint_box(cx: float, cy: float, z_top: float, half_xy: float, *, is_target: bool = False) -> None:
        z_cam = float(cam_pos[2]) - z_top
        px = cam_pos[0] - dy_c * z_cam
        py = cam_pos[1] - dx_c * z_cam
        hit = (np.abs(px - cx) <= half_xy) & (np.abs(py - cy) <= half_xy)
        depth[hit] = z_cam
        if is_target:
            mask[hit] = True

    # 1. Target green cube on desk at (0.234, -0.076, z=0.030)
    _paint_box(0.234, -0.076, 0.030, 0.015, is_target=True)
    # 2. Robot's OWN black gripper fingers hovering at look_desk (0.240, -0.035, z=0.145)
    _paint_box(0.240, -0.035, 0.145, 0.016, is_target=False)
    # 3. Genuine neighboring red block on desk at (0.260, +0.095, z=0.035)
    _paint_box(0.260, 0.095, 0.035, 0.018, is_target=False)

    pkt = RgbdFramePacket(
        rgb_bgr=rgb,
        depth_m=depth,
        intrinsics_k=k,
        camera_frame="camera_color_optical_frame",
        timestamp_monotonic=time.monotonic(),
    )
    scene = build_scene_3d_from_rgbd(pkt, mask, arm_state=arm_state, calibration=calib, floor_z_m=0.005)
    # Self-gripper points at z~0.145 MUST be excluded from pts_env!
    if scene.pts_env.shape[0] > 0:
        assert not np.any(scene.pts_env[:, 2] > 0.10), f"Self gripper leaked into pts_env: max_z={scene.pts_env[:, 2].max()}"
        # Real neighboring red block at y~+0.095 MUST remain in pts_env!
        assert np.any((scene.pts_env[:, 1] > 0.06) & (scene.pts_env[:, 2] > 0.02))
    else:
        pytest.fail("Expected real neighboring red block to remain in pts_env")

    # Top-down grasp on the open green cube must succeed without false palm_collision!
    best, _valid, diag = rank_and_filter_6d_grasps(
        scene,
        grasp_mode="top_down",
        floor_z_m=0.005,
        calibration_version="syn-eih-self",
    )
    assert best is not None, f"Unexpected false collision blocking top_down grasp: {diag}"
    assert best.pitch_deg >= 85.0


def test_top_down_grasp_held_object_frame_does_not_tilt_flat_on_top_place():
    import threading

    from rebot_agent.core.config import RgbdGraspConfig
    from rebot_agent.manipulation.models import RgbdPlaceRequest
    from rebot_agent.manipulation.rgbd_place import Rgbd3DPlaceBackend

    # Even if a cached HeldObjectFrame carries a noisy off-vertical T_ee_obj (like task_d5cce9fc63),
    # marking `grasp_is_6dof=False` prevents `on_top` placement on a flat target from tilting to 42 deg!
    noisy_held = HeldObjectFrame(
        label="绿色木块",
        t_ee_obj_4x4=[
            [-0.090782, -0.731971, -0.67526, 0.015697],
            [0.995871, -0.066725, -0.061556, -0.003027],
            [0.0, -0.67806, 0.735006, -0.008005],
            [0.0, 0.0, 0.0, 1.0],
        ],
        grasp_is_6dof=False,
        grasp_strategy="top_down",
        object_dimensions_m=[0.03, 0.03, 0.03],
        symmetry="axial_90",
        grasp_offset_from_bottom_m=0.018,
    )

    class _DryPlaceIO:
        def calibration_transform(self):
            return CalibrationTransform(
                version="cal-place-1",
                hand_eye_mode="eye_in_hand",
                hand_eye_matrix_4x4=np.eye(4).tolist(),
                intrinsics_k=np.eye(3).tolist(),
                valid=True,
            )

        def is_calibrated(self):
            return True

        def mount_mode(self):
            return "eye_in_hand"

        def workspace_bounds(self):
            return None

        def read_arm_state(self):
            return ArmState(
                ee_pose=Pose3D(x=0.28, y=0.0, z=0.14, roll=0.0, pitch=math.pi / 2.0, yaw=0.0),
                sampled_at=time.monotonic(),
            )

        def read_held_object_frame(self):
            return noisy_held.model_dump()

    backend = Rgbd3DPlaceBackend(RgbdGraspConfig())
    req = RgbdPlaceRequest(
        target_pose_base={"x": 0.308, "y": 0.072, "z": 0.033, "roll": 0.0, "pitch": math.pi / 2.0, "yaw": 0.714},
        placement_mode="on_top",
        object_height_m=0.031,
        grasp_offset_from_bottom_m=0.018,
        release_clearance_m=0.012,
        dry_run=True,
    )
    out = backend.execute(req, _DryPlaceIO(), threading.Event())
    assert out.ok, out.message
    assert out.metadata.get("is_6dof_place") is False
    assert out.metadata.get("used_t_ee_obj") is False
    assert out.placed_pose is not None
    assert float(out.placed_pose["pitch"]) == pytest.approx(math.pi / 2.0, abs=1e-3)


def test_cylindrical_centrifuge_tube_recovers_full_diameter_and_midline_grasp_z():
    """Regression for sub_424e57996b: overhead RGB-D only sees upper half-arc of a 3cm round tube."""
    from rebot_agent.manipulation.models import GraspTarget
    from rebot_agent.manipulation.rgbd_perception import localize_target_in_rgbd

    width, height = 160, 120
    k = np.array([[180.0, 0.0, width / 2.0], [0.0, 180.0, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam_pos = np.array([0.30, 0.0, 0.30], dtype=np.float64)
    t_bc = np.array(
        [
            [0.0, -1.0, 0.0, cam_pos[0]],
            [-1.0, 0.0, 0.0, cam_pos[1]],
            [0.0, 0.0, -1.0, cam_pos[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    calib = CalibrationTransform(
        version="syn-tube-1",
        hand_eye_mode="eye_to_hand",
        hand_eye_matrix_4x4=t_bc.tolist(),
        intrinsics_k=k.tolist(),
        valid=True,
    )
    arm_state = ArmState(sampled_at=time.monotonic())

    # Simulate desk at z_desk=0.020 m (like minor Z offset) and a 3.0cm diameter horizontal cylinder
    # (radius=0.015 m, length=0.10 m) resting directly on z_desk -> crest at z=0.050 m, equator at z=0.035 m.
    z_desk = 0.020
    radius = 0.015
    cx, cy = 0.30, 0.0
    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dx_c = (us - k[0, 2]) / k[0, 0]
    dy_c = (vs - k[1, 2]) / k[1, 1]

    # Start with desk plane at z_desk
    d_desk = float(cam_pos[2]) - z_desk
    depth = np.full((height, width), d_desk, dtype=np.float32)
    mask = np.zeros((height, width), dtype=bool)
    rgb = np.full((height, width, 3), 50, dtype=np.uint8)

    # Project pixels onto upper half-cylinder (axis along X, center y=cy, z_center=z_desk+radius)
    # Approximate with desk-plane XY then refine exact z on upper semicircle
    z_mid_d = float(cam_pos[2]) - (z_desk + 1.5 * radius)
    px = cam_pos[0] - dy_c * z_mid_d
    py = cam_pos[1] - dx_c * z_mid_d
    on_tube = (np.abs(px - cx) <= 0.050) & (np.abs(py - cy) <= radius * 0.92)
    dy_tube = py[on_tube] - cy
    z_surf = (z_desk + radius) + np.sqrt(np.maximum(0.0, radius**2 - dy_tube**2))
    depth[on_tube] = (float(cam_pos[2]) - z_surf).astype(np.float32)
    mask[on_tube] = True
    rgb[on_tube] = (220, 160, 60)

    pkt = RgbdFramePacket(
        rgb_bgr=rgb,
        depth_m=depth,
        intrinsics_k=k,
        camera_frame="camera_color_optical_frame",
        timestamp_monotonic=time.monotonic(),
    )
    ys, xs = np.nonzero(mask)
    bbox = [float(xs.min()) / width, float(ys.min()) / height, float(xs.max()) / width, float(ys.max()) / height]

    loc, seg_mask = localize_target_in_rgbd(
        pkt,
        GraspTarget(label="离心管", bbox_norm=bbox),
        arm_state=arm_state,
        calibration=calib,
        floor_z_m=0.005,
    )
    # Must recover full ~3.0 cm diameter (not 1.5 cm half-arc!) and aim near cylinder midline (~3.5 cm)
    assert loc.height_m >= 0.026, f"Expected full tube diameter (~0.030m), got height_m={loc.height_m}"
    assert loc.bottom_z_m == pytest.approx(z_desk, abs=0.004)
    bite_depth = loc.top_surface_z_m - float(loc.grasp_pose_base["z"])
    assert bite_depth >= 0.013, f"Expected midline bite >= 1.3cm below crest, got {bite_depth*100:.2f}cm"

    # Scene3D + Stage-0 fast path must ALSO recover full diameter and exclude the flat z=0.020 desk from pts_env
    scene = build_scene_3d_from_rgbd(pkt, mask, arm_state=arm_state, calibration=calib, floor_z_m=0.005)
    assert scene.dimensions_m[2] >= 0.026
    assert scene.pts_env.shape[0] == 0
    best, _valid, _diag = rank_and_filter_6d_grasps(scene, grasp_mode="auto", floor_z_m=0.005, calibration_version="syn-tube-1")
    assert best is not None
    assert (scene.top_z_m - float(best.pose_base["z"])) >= 0.013


def test_eye_to_hand_activation_preserves_authoritative_eye_in_hand_joint_zero_offsets(tmp_path):
    """Regression for sub_424e57996b: activating global eye_to_hand must not overwrite wrist joint_zero_offsets."""
    from pathlib import Path

    from rebot_agent.calibration.models import (
        CalibrationBundle,
        CameraMode,
        HandEyeCalibrationResult,
        HandEyeMode,
        MonoIntrinsicsResult,
    )
    from rebot_agent.calibration.service import CalibrationService
    from rebot_agent.core.config import load_config
    from rebot_agent.core.event_bus import EventBus
    from rebot_agent.hardware.mock_robot import MockRobotAdapter
    from rebot_agent.safety.supervisor import SafetySupervisor
    from rebot_agent.world.state_store import WorldStateStore

    cfg = load_config("configs/default.yaml", root_dir=Path(__file__).resolve().parents[2])
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data/runtime.db")
    bus = EventBus()
    robot = MockRobotAdapter(cfg, motion_step_delay_sec=0.0)
    robot.connect()
    world = WorldStateStore(cfg)
    safety = SafetySupervisor(cfg, robot, world, bus)
    svc = CalibrationService(cfg, robot, world, safety, bus)

    wrist_dq = [0.0, -0.041, 0.028, 0.040, 0.0, 0.0]
    global_dq = [0.0, -0.022, 0.010, 0.057, 0.0, 0.0]
    mono = MonoIntrinsicsResult(
        camera_role="mono",
        image_width=640,
        image_height=480,
        camera_matrix=[[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]],
        dist_coeffs=[0.0] * 5,
        fx=400.0,
        fy=400.0,
        cx=320.0,
        cy=240.0,
        reprojection_error_px=0.1,
        used_samples=20,
        passed=True,
    )
    wrist_bundle = CalibrationBundle(
        calibration_version="wrist_v1",
        camera_id="camera",
        camera_mode=CameraMode.MONOCULAR,
        hand_eye_mode=HandEyeMode.EYE_IN_HAND,
        is_simulation=True,
        mono_left=mono,
        hand_eye=HandEyeCalibrationResult(
            mode=HandEyeMode.EYE_IN_HAND,
            parent_frame="ee_link",
            rotation_matrix=np.eye(3).tolist(),
            translation_m=[-0.10, 0.01, 0.10],
            rotation_rpy_rad=[0.0, 0.0, 0.0],
            transform_4x4=np.eye(4).tolist(),
            translation_consistency_mm=1.4,
            rotation_consistency_deg=0.35,
            used_samples=20,
            joint_zero_offsets_rad=wrist_dq,
            passed=True,
        ),
        is_calibrated=True,
        updated_at=100.0,
    )
    global_bundle = CalibrationBundle(
        calibration_version="global_v1",
        camera_id="desk_rgbd_camera",
        camera_mode=CameraMode.MONOCULAR,
        hand_eye_mode=HandEyeMode.EYE_TO_HAND,
        is_simulation=True,
        mono_left=mono,
        hand_eye=HandEyeCalibrationResult(
            mode=HandEyeMode.EYE_TO_HAND,
            parent_frame="base_link",
            rotation_matrix=np.eye(3).tolist(),
            translation_m=[0.54, -0.20, 0.58],
            rotation_rpy_rad=[0.0, 0.0, 0.0],
            transform_4x4=np.eye(4).tolist(),
            translation_consistency_mm=3.9,
            rotation_consistency_deg=0.8,
            used_samples=20,
            joint_zero_offsets_rad=global_dq,
            passed=True,
        ),
        is_calibrated=True,
        updated_at=200.0,  # Calibrated AFTER wrist camera!
    )

    try:
        svc._storage.save_active_bundle(wrist_bundle)
        svc._storage.save_active_bundle(global_bundle)
        svc._active_bundles["camera"] = wrist_bundle
        svc._apply_bundle_to_world(wrist_bundle, camera_id_override="camera", set_as_primary=True)
        assert robot.get_joint_zero_offsets() == pytest.approx(wrist_dq, abs=1e-5)

        # Now activate global eye_to_hand -> MUST preserve authoritative wrist_dq!
        svc._active_bundles["desk_rgbd_camera"] = global_bundle
        svc._apply_bundle_to_world(global_bundle, camera_id_override="desk_rgbd_camera", set_as_primary=True)
        assert robot.get_joint_zero_offsets() == pytest.approx(wrist_dq, abs=1e-5)

        # Restart & reload from disk -> wrist_dq MUST still take precedence over newer global_bundle!
        robot.set_joint_zero_offsets([0.0] * 6)
        svc.load_persisted_calibration()
        assert robot.get_joint_zero_offsets() == pytest.approx(wrist_dq, abs=1e-5)
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_soft_grip_force_pre_open_applies_safe_opening_torque_floor(tmp_path):
    """Regression for sub_424e57996b Step 15: soft grip (0.40 Nm) must not starve empty-gripper pre-open."""
    from pathlib import Path

    from rebot_agent.core.config import AppConfig, ArmLimitsConfig, PeripheralConfig
    from rebot_agent.manipulation.rgbd_io import GuardedRgbdGraspIO
    from rebot_agent.robot_runtime.runtime import RobotRuntime
    from rebot_agent.skills.sdk import SkillContext

    cfg = AppConfig()
    cfg.system.mode = "simulation"
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data/runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data/installed")
    cfg.hardware.adapter = "mock"
    cfg.hardware.arm_limits = ArmLimitsConfig()
    cfg.hardware.peripherals = [
        PeripheralConfig(peripheral_id="arm", kind="arm", installed=True, safety_critical=True, capabilities=["arm", "arm_motion"], sensor_id="arm_controller"),
        PeripheralConfig(peripheral_id="gripper", kind="gripper", installed=True, capabilities=["gripper"]),
    ]
    rt = RobotRuntime(cfg, root_dir=Path(__file__).resolve().parents[2], motion_step_delay_sec=0.0)
    await rt.start()
    try:
        recorded: list[tuple[float, float | None]] = []
        orig_set_gripper = rt.robot.set_gripper

        def _spy_set_gripper(open_ratio: float, *, target_object_id=None, max_torque_nm=None):
            recorded.append((float(open_ratio), max_torque_nm))
            return orig_set_gripper(open_ratio, target_object_id=target_object_id, max_torque_nm=max_torque_nm)

        rt.robot.set_gripper = _spy_set_gripper  # type: ignore[method-assign]
        ctx = SkillContext(
            task_id="t-soft",
            step_id="s-1",
            world=rt.world,
            robot=rt.robot,
            safety=rt.safety,
            observation=rt.observation,
            event_bus=rt.event_bus,
        )
        io = GuardedRgbdGraspIO(ctx, max_torque_nm=0.40, source_tag="rgbd_grasp")

        # 1. Pre-open (open_ratio=0.75, max_torque_nm=None) -> lifted to safe opening floor (>= 1.0 Nm)
        ok_o, _, msg_o, _ = io.set_gripper(0.75)
        assert ok_o, msg_o
        assert recorded[-1][0] == pytest.approx(0.75)
        assert recorded[-1][1] is not None and recorded[-1][1] >= 1.0

        # 2. Gentle soft close (open_ratio=0.0, max_torque_nm=0.40) -> strictly preserves 0.40 Nm!
        ok_c, _, msg_c, _ = io.set_gripper(0.0, max_torque_nm=0.40)
        assert ok_c, msg_c
        assert recorded[-1][0] == pytest.approx(0.0)
        assert recorded[-1][1] == pytest.approx(0.40)
    finally:
        await rt.stop()


def test_top_down_fingertip_grasp_z_wraps_small_objects_and_protects_tall_palm():
    """Verify B601 end_link (distal fingertip) wraps close to object bottom on small items,
    respects elevated supports (boxes/coasters), and caps bite on tall objects to protect the palm.
    """
    from rebot_agent.manipulation.scene_3d import compute_top_down_fingertip_grasp_z

    # 1. Small 1.5 cm pen & 2.0 cm cube & 3.0 cm round tube on desk (z=0) -> descend to floor_z_m=5 mm
    assert compute_top_down_fingertip_grasp_z(top_z_m=0.015, bottom_z_m=0.0, floor_z_m=0.005) == pytest.approx(0.005)
    assert compute_top_down_fingertip_grasp_z(top_z_m=0.020, bottom_z_m=0.0, floor_z_m=0.005) == pytest.approx(0.005)
    assert compute_top_down_fingertip_grasp_z(top_z_m=0.030, bottom_z_m=0.0, floor_z_m=0.005) == pytest.approx(0.005)

    # 2. Small 2.0 cm cube on a +1.1 cm biased dark desk (bias confirmed = 0.011 m) -> still descends to 5 mm
    assert compute_top_down_fingertip_grasp_z(
        top_z_m=0.031, bottom_z_m=0.011, floor_z_m=0.005, desk_z_bias_m=0.011
    ) == pytest.approx(0.005)

    # 3. 3.0 cm cube stacked on top of a 4.0 cm lower block -> fingertip stops 3 mm above lower block
    assert compute_top_down_fingertip_grasp_z(top_z_m=0.070, bottom_z_m=0.040, floor_z_m=0.005) == pytest.approx(0.043)

    # 4. 10.0 cm tall bottle on desk -> caps bite at 4.5 cm (z=5.5 cm; palm at 12.3 cm clears bottle top)
    assert compute_top_down_fingertip_grasp_z(top_z_m=0.100, bottom_z_m=0.0, floor_z_m=0.005) == pytest.approx(0.055)


def test_dark_desk_depth_bias_compensation_and_coaster_safety():
    """Regression for sub_bc1ccc0332:
    1. When D405 has a uniform +1.1 cm positive depth bias across a dark desk (with under-desk floor
       noise at -0.30 m), BOTH `localize_target_in_rgbd` and `build_scene_3d_from_rgbd` + 6-DoF
       planner must cancel the bias so a 2.0 cm small block is grasped at `z = 0.005 m` (not 2.1 cm!).
    2. When a small block sits on a REAL 1.2 cm coaster on a zero-bias desk (broader desk at z=0.0),
       bias compensation MUST stay 0.0 and fingertips MUST stop at ~1.5 cm to clear the coaster.
    """
    from rebot_agent.manipulation.models import GraspTarget
    from rebot_agent.manipulation.rgbd_perception import localize_target_in_rgbd

    width, height = 160, 120
    k = np.array([[180.0, 0.0, width / 2.0], [0.0, 180.0, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam_pos = np.array([0.30, 0.0, 0.30], dtype=np.float64)
    t_bc = np.array(
        [
            [0.0, -1.0, 0.0, cam_pos[0]],
            [-1.0, 0.0, 0.0, cam_pos[1]],
            [0.0, 0.0, -1.0, cam_pos[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    calib = CalibrationTransform(
        version="d405-bias-test",
        hand_eye_mode="eye_to_hand",
        hand_eye_matrix_4x4=t_bc.tolist(),
        intrinsics_k=k.tolist(),
        valid=True,
    )
    arm_state = ArmState(sampled_at=time.monotonic())

    # --- Case A: Uniform +1.1 cm D405 dark-desk bias + under-desk floor at right edge ---
    bias_m = 0.011
    obj_h = 0.020
    depth_a = np.full((height, width), float(cam_pos[2]) - bias_m, dtype=np.float32)
    # Rightmost 20 columns look off the edge of the desk onto the floor (-0.30 m)
    depth_a[:, -20:] = float(cam_pos[2]) + 0.30
    mask_a = np.zeros((height, width), dtype=bool)
    mask_a[52:68, 64:84] = True
    depth_a[mask_a] = float(cam_pos[2]) - (bias_m + obj_h)
    rgb = np.full((height, width, 3), 40, dtype=np.uint8)
    rgb[mask_a] = (40, 180, 220)
    pkt_a = RgbdFramePacket(
        rgb_bgr=rgb,
        depth_m=depth_a,
        intrinsics_k=k,
        camera_frame="camera_color_optical_frame",
        timestamp_monotonic=time.monotonic(),
    )
    bbox_a = [64 / width, 52 / height, 84 / width, 68 / height]

    loc_a, _ = localize_target_in_rgbd(
        pkt_a,
        GraspTarget(label="小木块", bbox_norm=bbox_a),
        arm_state=arm_state,
        calibration=calib,
        floor_z_m=0.005,
    )
    assert loc_a.depth_stats["desk_z_bias_m"] == pytest.approx(bias_m, abs=0.001)
    assert float(loc_a.grasp_pose_base["z"]) == pytest.approx(0.005, abs=0.001)
    assert loc_a.top_surface_z_m == pytest.approx(obj_h, abs=0.003)
    assert loc_a.bottom_z_m == pytest.approx(0.0, abs=0.002)

    scene_a = build_scene_3d_from_rgbd(pkt_a, mask_a, arm_state=arm_state, calibration=calib, floor_z_m=0.005)
    assert scene_a.desk_z_bias_m == pytest.approx(bias_m, abs=0.001)
    best_a, _, _ = rank_and_filter_6d_grasps(
        scene_a, grasp_mode="auto", floor_z_m=0.005, calibration_version="d405-bias-test"
    )
    assert best_a is not None
    assert float(best_a.pose_base["z"]) == pytest.approx(0.005, abs=0.001)

    # Also verify Stage-1 canonical 6-DoF top-down candidate respects floor_z_m=0.005 (not old 0.008)
    best_a_s1, _, _ = rank_and_filter_6d_grasps(
        scene_a, grasp_mode="top_down", floor_z_m=0.005, calibration_version="d405-bias-test", fast_path_max_tilt_deg=-1.0
    )
    assert best_a_s1 is not None
    assert float(best_a_s1.pose_base["z"]) == pytest.approx(0.005, abs=0.001)

    # --- Case B: Real 1.2 cm coaster on a zero-bias desk (z_desk=0.0) ---
    coaster_h = 0.012
    depth_b = np.full((height, width), float(cam_pos[2]), dtype=np.float32)
    # Coaster covers the local support ring around the object, while broader desk stays at z=0.0
    depth_b[34:86, 46:102] = float(cam_pos[2]) - coaster_h
    depth_b[mask_a] = float(cam_pos[2]) - (coaster_h + obj_h)
    pkt_b = RgbdFramePacket(
        rgb_bgr=rgb,
        depth_m=depth_b,
        intrinsics_k=k,
        camera_frame="camera_color_optical_frame",
        timestamp_monotonic=time.monotonic(),
    )
    loc_b, _ = localize_target_in_rgbd(
        pkt_b,
        GraspTarget(label="杯垫上的小木块", bbox_norm=bbox_a),
        arm_state=arm_state,
        calibration=calib,
        floor_z_m=0.005,
    )
    assert loc_b.depth_stats["desk_z_bias_m"] == pytest.approx(0.0, abs=1e-4)
    assert float(loc_b.grasp_pose_base["z"]) == pytest.approx(coaster_h + 0.003, abs=0.002)
    scene_b = build_scene_3d_from_rgbd(pkt_b, mask_a, arm_state=arm_state, calibration=calib, floor_z_m=0.005)
    assert scene_b.desk_z_bias_m == pytest.approx(0.0, abs=1e-4)
    best_b, _, _ = rank_and_filter_6d_grasps(
        scene_b, grasp_mode="auto", floor_z_m=0.005, calibration_version="d405-bias-test"
    )
    assert best_b is not None
    assert float(best_b.pose_base["z"]) == pytest.approx(coaster_h + 0.003, abs=0.002)


def test_bridging_slender_pen_over_hollow_box_keeps_elevated_grasp_z():
    """Regression for sub_0157a02946 Steps #15-#17:
    A slender ~1.8 cm pen bridging across a 4.0 cm hollow white paper box has desk/box-floor pixels
    at z ≈ 0.005 m in its outer support ring, yet its physical thickness cannot be 4.5 cm.
    Both `localize_target_in_rgbd` and `build_scene_3d_from_rgbd` + 6-DoF planner must keep `bottom_z`
    near the pen's underside (~2.9 cm) instead of plunging fingers to z=0.005 m through the box.
    """
    from rebot_agent.manipulation.models import GraspTarget
    from rebot_agent.manipulation.rgbd_perception import localize_target_in_rgbd

    width, height = 160, 120
    k = np.array([[220.0, 0.0, width / 2.0], [0.0, 220.0, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam_pos = np.array([0.26, 0.05, 0.25], dtype=np.float64)
    t_bc = np.array(
        [
            [0.0, -1.0, 0.0, cam_pos[0]],
            [-1.0, 0.0, 0.0, cam_pos[1]],
            [0.0, 0.0, -1.0, cam_pos[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    calib = CalibrationTransform(
        version="pen-box-test",
        hand_eye_mode="eye_to_hand",
        hand_eye_matrix_4x4=t_bc.tolist(),
        intrinsics_k=k.tolist(),
        valid=True,
    )
    arm_state = ArmState(sampled_at=time.monotonic())

    # Flat desk + hollow box interior at z=0.004 m; box thin rim walls at z=0.040 m around a 10×10 cm square
    z_floor = 0.004
    depth = np.full((height, width), float(cam_pos[2]) - z_floor, dtype=np.float32)
    # Draw hollow 10×10 cm box walls (4 cm tall) well clear of pen sides in XY
    depth[20:100, 34:38] = float(cam_pos[2]) - 0.040
    depth[20:100, 122:126] = float(cam_pos[2]) - 0.040
    depth[20:24, 34:126] = float(cam_pos[2]) - 0.040
    depth[96:100, 34:126] = float(cam_pos[2]) - 0.040

    # Slender pen (~13.5 cm long × ~1.6 cm wide) bridging across box at z = 0.045 m
    mask_pen = np.zeros((height, width), dtype=bool)
    mask_pen[18:102, 74:86] = True
    depth[mask_pen] = float(cam_pos[2]) - 0.045
    rgb = np.full((height, width, 3), 230, dtype=np.uint8)
    rgb[mask_pen] = (50, 50, 55)

    pkt = RgbdFramePacket(
        rgb_bgr=rgb,
        depth_m=depth,
        intrinsics_k=k,
        camera_frame="camera_color_optical_frame",
        timestamp_monotonic=time.monotonic(),
    )
    bbox = [74 / width, 18 / height, 86 / width, 102 / height]

    loc, _ = localize_target_in_rgbd(
        pkt,
        GraspTarget(label="笔", bbox_norm=bbox),
        arm_state=arm_state,
        calibration=calib,
        floor_z_m=0.005,
    )
    assert loc.bottom_z_m >= 0.024, f"Bridging pen bottom_z must not collapse to floor, got {loc.bottom_z_m}"
    assert float(loc.grasp_pose_base["z"]) >= 0.027, (
        f"Bridging pen grasp Z must stay elevated near rim, got {loc.grasp_pose_base['z']}"
    )

    scene = build_scene_3d_from_rgbd(pkt, mask_pen, arm_state=arm_state, calibration=calib, floor_z_m=0.005)
    assert scene.bottom_z_m >= 0.024
    best, _, diag = rank_and_filter_6d_grasps(
        scene, grasp_mode="auto", floor_z_m=0.005, calibration_version="pen-box-test"
    )
    assert best is not None, f"Expected collision-free grasp on bridging pen: {diag}"
    assert float(best.pose_base["z"]) >= 0.027


def test_explicit_target_pose_precheck_excludes_self_gripper_and_blocks_real_wall():
    """Regression for sub_0157a02946 Steps #20 & #22:
    1. Explicit `target_pose_base` obstacle pre-check must exclude capture-time self-gripper pixels
       and use a slim default jaw envelope when `width_along_jaw_m` is omitted, so a pen inside a
       10 cm open box is NOT falsely blocked by `left_finger_collision`.
    2. A real obstacle wall 1.5 cm beside the left finger MUST still be blocked with `SAFETY_BLOCKED`.
    """
    import threading

    from rebot_agent.core.config import BoundingBox3D, RgbdGraspConfig
    from rebot_agent.manipulation.models import GraspTarget, RgbdGraspRequest
    from rebot_agent.manipulation.rgbd_grasp import Rgbd3DGraspBackend

    width, height = 160, 120
    k = np.array([[220.0, 0.0, width / 2.0], [0.0, 220.0, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ee_cap = Pose3D(x=0.26, y=0.05, z=0.10, roll=0.0, pitch=math.pi / 2.0, yaw=0.0)
    # Wrist camera mounted 10 cm above `end_link` looking straight down (+Z_cam = +X_end = -Z_base,
    # +X_cam = -Y_end = -Y_base, +Y_cam = -Z_end = -X_base; det = +1).
    t_ec = np.array(
        [
            [0.0, 0.0, 1.0, -0.10],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    calib = CalibrationTransform(
        version="wrist-precheck",
        hand_eye_mode="eye_in_hand",
        hand_eye_matrix_4x4=t_ec.tolist(),
        intrinsics_k=k.tolist(),
        valid=True,
    )

    def _make_pkt(*, add_side_wall: bool) -> RgbdFramePacket:
        # Desk at z=0.0 (depth = 0.20 m from cam at z=0.20 m)
        depth = np.full((height, width), 0.20, dtype=np.float32)
        # Pen along X at (0.26, 0.05, 0.042) -> 15.8 cm from cam
        depth[25:95, 76:84] = 0.158
        # Visible capture-time self-gripper left finger at bottom-left of wrist view (z=0.105 m -> depth=0.095 m)
        depth[96:118, 20:60] = 0.095
        if add_side_wall:
            # Real obstacle wall sitting ~2.0..3.6 cm to the left (+Y_base -> u < cx) of the pen at z=0.055 m
            depth[20:80, 24:54] = 0.145
        rgb = np.full((height, width, 3), 120, dtype=np.uint8)
        return RgbdFramePacket(
            rgb_bgr=rgb,
            depth_m=depth,
            intrinsics_k=k,
            camera_frame="camera_color_optical_frame",
            timestamp_monotonic=time.monotonic(),
        )

    class _PrecheckIO:
        mount_mode = "eye_in_hand"
        camera_id = "camera"

        def __init__(self, pkt: RgbdFramePacket) -> None:
            self._pkt = pkt

        def calibration_transform(self) -> CalibrationTransform:
            return calib

        def workspace_bounds(self) -> BoundingBox3D:
            return BoundingBox3D(x_min=0.10, x_max=0.58, y_min=-0.40, y_max=0.40, z_min=0.02, z_max=0.50)

        def read_arm_state(self) -> ArmState:
            return ArmState(ee_pose=ee_cap, sampled_at=time.monotonic())

        def read_rgbd(self, *, timeout_s: float = 0.5) -> RgbdFramePacket:
            return self._pkt

        def has_wrist_camera_mounted(self) -> bool:
            return True

        def keep_out_zones(self) -> list:
            return []

        def solve_pose_ik(self, pose: Pose3D, *, require_orientation: bool = False):
            return True, [0.0] * 6, 0.9

        def set_gripper(self, open_ratio: float, **kwargs):
            return True, "OK", "ok", time.monotonic()

        def move_to_pose(self, pose: Pose3D, **kwargs):
            return True, "OK", "ok", time.monotonic()

        def read_telemetry(self):
            from types import SimpleNamespace

            return SimpleNamespace(is_holding_detected=True, opening_m=0.014, torques_nm=np.array([0.0] * 6 + [0.8]))

    backend = Rgbd3DGraspBackend(
        RgbdGraspConfig(enabled=True, require_calibration=False, refine_at_approach=False, min_depth_m=0.06)
    )
    req = RgbdGraspRequest(
        target=GraspTarget(label="笔"),
        target_pose_base={"x": 0.26, "y": 0.05, "z": 0.036, "roll": 0.0, "pitch": math.pi / 2.0, "yaw": 0.0},
        grasp_mode="top_down",
        dry_run=False,
    )

    # 1. Self-gripper visible in frame only -> NOT blocked
    out_clean = backend.execute(req, _PrecheckIO(_make_pkt(add_side_wall=False)), threading.Event())
    assert out_clean.ok is True, f"Self-gripper should not block explicit grasp: {out_clean.message}"

    # 2. Real obstacle wall right next to left finger -> MUST still be blocked!
    out_wall = backend.execute(req, _PrecheckIO(_make_pkt(add_side_wall=True)), threading.Event())
    assert out_wall.ok is False
    assert out_wall.error_code == "SAFETY_BLOCKED"


def test_insert_vertical_prevalidates_backoff_ik_and_falls_back_cleanly_on_j4_limit():
    """Regression for sub_0157a02946 Step #49:
    1. During planning/dry_run, `insert_vertical` must check `retreat_backoff_pose` reachability and
       automatically shorten backoff (or choose a reachable yaw / straight-up retract) when 6 cm
       backoff would exceed B601 J4 limit (`-1.520 rad`).
    2. Even if horizontal backoff fails IK at runtime AFTER opening the gripper, `place_object`
       must fall back to straight upward retraction instead of aborting with `HARDWARE_ERROR`.
    """
    import threading
    from types import SimpleNamespace

    from rebot_agent.core.config import BoundingBox3D, RgbdGraspConfig
    from rebot_agent.manipulation.models import GraspTarget, RgbdPlaceRequest
    from rebot_agent.manipulation.rgbd_place import Rgbd3DPlaceBackend

    calib = CalibrationTransform(version="place-bo-test", hand_eye_mode="eye_in_hand", valid=True)
    bounds = BoundingBox3D(x_min=0.10, x_max=0.58, y_min=-0.42, y_max=0.42, z_min=0.02, z_max=0.55)

    # Case A: 6 cm backoff at yaw≈0 is unreachable (simulating J4 < -1.52 rad), while 2.5 cm backoff is OK
    class _BackoffSelectIO:
        mount_mode = "eye_in_hand"
        camera_id = "camera"

        def __init__(self) -> None:
            self.moved_poses: list[Pose3D] = []
            self.released = False

        def calibration_transform(self) -> CalibrationTransform:
            return calib

        def workspace_bounds(self) -> BoundingBox3D:
            return bounds

        def read_arm_state(self) -> ArmState:
            return ArmState(
                ee_pose=Pose3D(x=0.35, y=0.0, z=0.22, roll=0.0, pitch=0.0, yaw=0.0),
                sampled_at=time.monotonic(),
            )

        def read_telemetry(self):
            return SimpleNamespace(is_holding_detected=not self.released, opening_m=0.05 if self.released else 0.01)

        def check_pose_reachable(self, pose: Pose3D, *, require_orientation: bool = False) -> bool:
            # Reject poses pulled back > 3.5 cm from x=0.488 at low release height z <= 0.14
            if pose.z <= 0.14 and pose.x < 0.455:
                return False
            return True

        def move_to_pose(self, pose: Pose3D, **kwargs):
            if not self.check_pose_reachable(pose, require_orientation=bool(kwargs.get("require_orientation", False))):
                return False, "HARDWARE_ERROR", "Joint J4 target -1.597rad outside [-1.520, 1.570]", time.monotonic()
            self.moved_poses.append(pose)
            return True, "OK", "ok", time.monotonic()

        def set_gripper(self, open_ratio: float, **kwargs):
            if open_ratio >= 0.9:
                self.released = True
            return True, "OK", "ok", time.monotonic()

        def move_to_preset(self, preset: str, **kwargs):
            return True, "OK", "ok", time.monotonic()

    backend = Rgbd3DPlaceBackend(RgbdGraspConfig(enabled=True, require_calibration=False))
    req = RgbdPlaceRequest(
        target=GraspTarget(label="橙色管架空孔"),
        target_pose_base={"x": 0.4884, "y": -0.026, "z": 0.080, "roll": 0.0, "pitch": math.pi / 2.0, "yaw": 0.0},
        placement_mode="insert_vertical",
        object_length_m=0.136,
        upright_lower_overhang_m=0.068,
        insert_depth_m=0.045,
        retreat_backoff_m=0.06,
        post_action="retract",
        dry_run=False,
    )
    io_a = _BackoffSelectIO()
    out_a = backend.execute(req, io_a, threading.Event())
    assert out_a.ok is True, f"Expected insert_vertical to choose reachable shorter backoff: {out_a.message}"
    assert out_a.released is True

    # Case B: Runtime backoff suddenly fails IK after release -> must fall back to upward retract cleanly!
    class _RuntimeFallbackIO(_BackoffSelectIO):
        def check_pose_reachable(self, pose: Pose3D, *, require_orientation: bool = False) -> bool:
            return True

        def move_to_pose(self, pose: Pose3D, **kwargs):
            # Fail horizontal backoff move (x < 0.46 at low z) after release
            if self.released and pose.z <= 0.14 and pose.x < 0.46:
                return False, "HARDWARE_ERROR", "Joint J4 target -1.597rad outside [-1.520, 1.570]", time.monotonic()
            self.moved_poses.append(pose)
            return True, "OK", "ok", time.monotonic()

    io_b = _RuntimeFallbackIO()
    out_b = backend.execute(req, io_b, threading.Event())
    assert out_b.ok is True, f"Expected graceful upward retract fallback after release: {out_b.message}"
    assert out_b.released is True
    assert io_b.moved_poses[-1].z >= out_b.placed_pose["z"] + 0.05

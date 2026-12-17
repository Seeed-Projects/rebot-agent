"""Unit tests for shared vision detection, NanoTrack anti-drift/Re-ID, URDF optical kinematics,
IBVS live framing/optical-jog controller, and DoA interaction fixes.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from rebot_agent.core.config import load_config
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.vision.detectors import (
    COCO_NAMES,
    UnifiedObjectDetector,
    YoloV8Detector,
    draw_detections_overlay,
    is_face_query,
    match_coco_classes,
)
from rebot_agent.vision.ibvs import IBVSParams, IBVSServoController, TrackingSafetyFilter
from rebot_agent.vision.kinematics import (
    CameraIntrinsics,
    build_urdf_chain,
    solve_optical_displacement,
    solve_pixel_aim,
)
from rebot_agent.vision.models import resolve_vision_models_dir
from rebot_agent.vision.nanotrack import NanoTrackEngine
from rebot_agent.world.models import UtteranceDoaRecord

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_colored_target_frame(
    w: int = 320,
    h: int = 240,
    center: tuple[int, int] = (160, 120),
    box_wh: tuple[int, int] = (56, 56),
    bg_seed: int = 7,
    include_target: bool = True,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    rng = np.random.default_rng(bg_seed)
    # Neutral low-saturation textured gray background
    gray = rng.integers(155, 195, (h, w, 1), dtype=np.uint8)
    frame = np.repeat(gray, 3, axis=2)
    bw, bh = box_wh
    cx, cy = center
    x1, y1 = max(0, cx - bw // 2), max(0, cy - bh // 2)
    x2, y2 = min(w, x1 + bw), min(h, y1 + bh)
    if include_target:
        # Distinct bright orange-red textured patch with internal corner pattern
        patch = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)
        patch[:, :] = (25, 80, 235)  # BGR orange-red
        cv2.circle(patch, ((x2 - x1) // 2, (y2 - y1) // 2), min(bw, bh) // 4, (20, 220, 245), -1)
        cv2.rectangle(patch, (4, 4), (x2 - x1 - 5, y2 - y1 - 5), (10, 40, 180), 2)
        frame[y1:y2, x1:x2] = patch
    return frame, (float(x1), float(y1), float(x2), float(y2))


def test_resolve_vision_models_dir_isolates_tmp_data_dir(tmp_path: Path) -> None:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    data_dir = tmp_path / "isolated_data"
    resolved = resolve_vision_models_dir(cfg, data_dir=data_dir, root_dir=REPO_ROOT)
    assert resolved == data_dir / "models"


def test_coco_alias_and_face_query_matching() -> None:
    assert is_face_query("请跟随我的脸")
    assert is_face_query("face")
    assert not is_face_query("桌面上的水杯")
    assert "cup" in match_coco_classes("帮我找那个水杯")
    assert "bottle" in match_coco_classes("矿泉水瓶子")
    assert "cell phone" in match_coco_classes("我的手机")
    assert "person" in match_coco_classes("person")
    assert match_coco_classes("绿色魔方") == set()


def test_yolov8_single_tensor_decode_and_nms() -> None:
    num_classes = len(COCO_NAMES)
    cup_idx = COCO_NAMES.index("cup")
    person_idx = COCO_NAMES.index("person")

    # Build synthetic (1, 4 + 80, 3) tensor: two overlapping cups + one person
    out = np.zeros((1, 4 + num_classes, 3), dtype=np.float32)
    # Box 0: cup high conf centered at (160, 160), size 80x80 in 320x320 letterbox
    out[0, :4, 0] = [160.0, 160.0, 80.0, 80.0]
    out[0, 4 + cup_idx, 0] = 0.88
    # Box 1: overlapping cup lower conf (should be suppressed by NMS)
    out[0, :4, 1] = [164.0, 162.0, 78.0, 78.0]
    out[0, 4 + cup_idx, 1] = 0.62
    # Box 2: distinct person box
    out[0, :4, 2] = [60.0, 140.0, 60.0, 120.0]
    out[0, 4 + person_idx, 2] = 0.79

    # 640x480 image letterboxed into 320x320 -> scale=0.5, dw=0, dh=40
    dets = YoloV8Detector.decode_yolov8_single_tensor(
        out, scale=0.5, dw=0, dh=40, orig_w=640, orig_h=480, conf_thresh=0.30, iou_thresh=0.45
    )
    assert len(dets) == 2
    cls_ids = {int(row[5]) for row in dets}
    assert cls_ids == {cup_idx, person_idx}


@pytest.mark.asyncio
async def test_unified_detector_three_tiers_and_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    det = UnifiedObjectDetector(tmp_path / "models")

    # 1. Tier 1 fallback: YuNet absent, YOLO returns a person -> honest yolo_person_head fallback
    from rebot_agent.vision.detectors import _build_detection_item

    fake_person = _build_detection_item(
        index=0,
        label="person",
        label_zh="人",
        class_id=0,
        confidence=0.90,
        x1=200,
        y1=60,
        x2=420,
        y2=460,
        img_w=640,
        img_h=480,
        detector="yolo",
    )
    monkeypatch.setattr(det.face, "_ensure_loaded", lambda: False)
    monkeypatch.setattr(det.yolo, "_ensure_loaded", lambda: True)
    monkeypatch.setattr(
        det.yolo,
        "detect",
        lambda img, conf_thresh=None, allowed_classes=None: (
            ([fake_person] if (not allowed_classes or "person" in allowed_classes) else []),
            4.2,
        ),
    )

    face_fb = await det.detect_async(frame, query="我的脸", detector="auto")
    assert face_fb.ok is True
    assert face_fb.detector_used == "yolo_person_head"
    assert face_fb.fallback_used is True
    assert face_fb.best_match is not None
    assert face_fb.best_match.bbox_norm[3] < fake_person.bbox_norm[3]

    # 2. Tier 3 VLM open-vocabulary grounding (non-COCO "绿色魔方", supports 0..1000 scaling)
    async def _fake_vlm(_img: np.ndarray, q: str) -> dict[str, Any]:
        return {
            "found": True,
            "label": q,
            "confidence": 0.91,
            "bbox_norm": [300, 200, 500, 450],  # thousandths scale -> auto normalized to [0.3, 0.2, 0.5, 0.45]
            "model_name": "mock-vlm-vision",
        }

    det.set_vlm_grounder(_fake_vlm)
    vlm_res = await det.detect_async(frame, query="绿色魔方", detector="auto")
    assert vlm_res.ok is True
    assert vlm_res.detector_used == "vlm_grounding"
    assert vlm_res.best_match is not None
    assert vlm_res.best_match.bbox_norm == (0.3, 0.2, 0.5, 0.45)

    # 3. Annotated overlay rendering smoke check
    vis = draw_detections_overlay(frame, vlm_res.detections)
    assert vis.shape == frame.shape


def test_nanotrack_engine_tracks_anti_drift_and_global_reid(tmp_path: Path) -> None:
    frame1, box1 = _make_colored_target_frame(center=(110, 120), box_wh=(58, 58))
    engine = NanoTrackEngine(
        models_dir=tmp_path / "empty_models",  # Falls back cleanly to bundled NanoTrack ONNX assets
        score_thresh=0.50,
        appearance_thresh=0.45,
    )
    try:
        assert engine.active_backend in ("ONNX CPU", "OpenCV DNN", "OpenCV Nano", "RKNN NPU")
        assert engine.init(frame1, box1) is True

        # Slightly moved target -> tracks accurately
        frame2, box2 = _make_colored_target_frame(center=(122, 124), box_wh=(58, 58))
        res2 = engine.update(frame2)
        assert res2.ok is True
        assert res2.bbox_xyxy is not None
        cx2 = 0.5 * (res2.bbox_xyxy[0] + res2.bbox_xyxy[2])
        cy2 = 0.5 * (res2.bbox_xyxy[1] + res2.bbox_xyxy[3])
        assert abs(cx2 - 122.0) < 20.0
        assert abs(cy2 - 124.0) < 20.0

        # Target disappears completely -> HSV anti-drift MUST report LOST and freeze center
        blank_frame, _ = _make_colored_target_frame(include_target=False)
        res_lost = engine.update(blank_frame)
        assert res_lost.ok is False
        assert "LOST" in res_lost.label

        # Target reappears far across the frame -> Global Re-ID reacquires it!
        frame_reappear, _ = _make_colored_target_frame(center=(250, 165), box_wh=(58, 58))
        reacquired = None
        for _ in range(4):
            cand = engine.update(frame_reappear)
            if cand.ok:
                reacquired = cand
                break
        assert reacquired is not None, "Expected NanoTrack global Re-ID to reacquire target across frame"
        assert reacquired.bbox_xyxy is not None
        rcx = 0.5 * (reacquired.bbox_xyxy[0] + reacquired.bbox_xyxy[2])
        rcy = 0.5 * (reacquired.bbox_xyxy[1] + reacquired.bbox_xyxy[3])
        assert abs(rcx - 250.0) < 35.0
        assert abs(rcy - 165.0) < 35.0
    finally:
        engine.close()


@pytest.mark.parametrize("model_name", ["Seeed-reBot-Arm-B601-DM", "Seeed-reBot-Arm-B601-RS"])
def test_urdf_analytic_jacobian_matches_numerical(model_name: str) -> None:
    chain, profile = build_urdf_chain(model_name)
    q0 = np.asarray(profile.ready_pose, dtype=np.float64)
    J_ana = chain.geometric_jacobian(q0)

    eps = 1e-6
    p0, R0 = chain.camera_pose(q0)
    J_num = np.zeros_like(J_ana)
    for i in range(chain.num_joints):
        qp = q0.copy()
        qp[i] += eps
        pp, Rp = chain.camera_pose(qp)
        v_opt = R0.T @ ((pp - p0) / eps)
        dR = R0.T @ ((Rp - R0) / eps)
        w_opt = np.array([dR[2, 1], dR[0, 2], dR[1, 0]], dtype=np.float64)
        J_num[:, i] = np.concatenate([v_opt, w_opt])

    assert np.allclose(J_ana, J_num, atol=1e-4)


@pytest.mark.parametrize("j1_deg", [0.0, 60.0, -45.0])
def test_solve_optical_displacement_forward_5cm_any_j1_azimuth(j1_deg: float) -> None:
    """Moving +5cm along camera optical axis works accurately even when J1 turned toward speaker."""
    chain, profile = build_urdf_chain("Seeed-reBot-Arm-B601-DM")
    q_start = list(profile.ready_pose)
    q_start[0] = math.radians(j1_deg)

    p0, R0 = chain.camera_pose(np.asarray(q_start, dtype=np.float64))
    sol = solve_optical_displacement(
        chain,
        q_start,
        forward_m=0.05,
        servo_joints=profile.servo_joint_indices,
        ready_pose=profile.ready_pose,
        workspace_radius_m=profile.workspace_radius_m,
        workspace_z_min_m=profile.workspace_z_min_m,
    )
    assert sol.ok is True
    p1, _ = chain.camera_pose(np.asarray(sol.q_target, dtype=np.float64))
    actual_fwd = float(np.dot(p1 - p0, R0[:, 2]))
    assert abs(actual_fwd - 0.05) < 0.008, f"Expected ~5cm optical forward at J1={j1_deg}°, got {actual_fwd:.4f}m"
    # J6 locked level
    assert abs(sol.q_target[5] - q_start[5]) < 1e-6


def test_solve_pixel_aim_points_optical_axis_toward_target() -> None:
    chain, profile = build_urdf_chain("Seeed-reBot-Arm-B601-DM")
    q_start = list(profile.ready_pose)
    intr = CameraIntrinsics.from_hfov(640, 480, 78.0)
    # Target is to the right (u=0.75) and above center (v=0.30)
    sol = solve_pixel_aim(
        chain,
        q_start,
        target_uv=(0.75, 0.30),
        anchor_uv=(0.50, 0.50),
        intrinsics=intr,
        servo_joints=profile.servo_joint_indices,
        ready_pose=profile.ready_pose,
    )
    assert sol.achieved_yaw_deg > 8.0
    assert sol.achieved_pitch_deg > 5.0


def test_ibvs_optical_forward_5cm_reanchors_scale_and_safety_guard() -> None:
    chain, profile = build_urdf_chain("Seeed-reBot-Arm-B601-DM")
    q = np.asarray(profile.ready_pose, dtype=np.float64).copy()
    intr = CameraIntrinsics.from_hfov(640, 480, 78.0)

    ibvs = IBVSServoController(
        chain,
        IBVSParams(distance_keeping=True, cmd_tau_s=0.05),
        ready_pose=profile.ready_pose,
        servo_joint_indices=profile.servo_joint_indices,
    )
    sf = TrackingSafetyFilter(chain, profile, speed_scale=0.60, enforce_workspace=True)

    # Anchor centered target of height 0.25
    ibvs.set_reference((0.375, 0.375, 0.625, 0.625))
    assert ibvs.framing_snapshot().h_ref_norm == pytest.approx(0.25)

    # Framing adjust test
    fr = ibvs.adjust_framing(delta_u=-0.10, delta_v=0.05)
    assert fr.u_ref_norm == pytest.approx(0.40)
    assert fr.v_ref_norm == pytest.approx(0.55)
    ibvs.adjust_framing(reset_framing=True)
    assert ibvs.framing_snapshot().u_ref_norm == pytest.approx(0.50)

    # Enqueue exact +5cm optical-axis forward jog while simulating apparent box growth as arm gets closer
    p_start, R_start = chain.camera_pose(q)
    ibvs.enqueue_optical_forward(0.05, q, reanchor_on_complete=True)

    completed = False
    t_sim = 100.0
    dt = 0.03
    for _ in range(80):
        t_sim += dt
        p_cur, _ = chain.camera_pose(q)
        traveled = float(np.dot(p_cur - p_start, R_start[:, 2]))
        # Target appears taller as camera moves closer (e.g. 0.25 -> ~0.29 at +5cm)
        h_obs = 0.25 / max(0.5, 1.0 - traveled / 0.40)
        box = (0.5 - h_obs * 0.5, 0.5 - h_obs * 0.5, 0.5 + h_obs * 0.5, 0.5 + h_obs * 0.5)
        out = ibvs.compute(box, intr, q, dt, new_measurement=True, measurement_dt=dt, now_monotonic=t_sim)
        dec = sf.filter_servo_step(q, q, out.qdot_full, dt)
        q = dec.q_ref.copy()
        if out.jog_completed:
            completed = True
            break

    assert completed is True
    p_end, _ = chain.camera_pose(q)
    traveled_final = float(np.dot(p_end - p_start, R_start[:, 2]))
    assert traveled_final >= 0.044
    # Reference height auto-reanchored to larger observed height -> IBVS won't back up!
    assert ibvs.h_ref_norm > 0.27

    # Anti-lunge tiered check
    sf.clear_measurement_history()
    assert sf.check_measurement((0.40, 0.40, 0.60, 0.60), 0.90, 0.30)[0] == "ok"
    assert sf.check_measurement((0.35, 0.30, 0.65, 0.70), 0.90, 0.30)[0] == "freeze_scale"
    assert sf.check_measurement((0.05, 0.05, 0.25, 0.25), 0.90, 0.30)[0] == "reject"


def test_tracking_safety_filter_aligned_with_hardware_vlim_avoids_false_following_fault() -> None:
    """Regression test: aligning IBVS qdot_max with motor vlim & lead_band < max_following_error
    prevents false following-error aborts during continuous real-arm tracking at 15fps.
    """
    chain, profile = build_urdf_chain("Seeed-reBot-Arm-B601-DM")
    intr = CameraIntrinsics.from_hfov(1920, 1080, 78.0)
    q_meas = np.array([-1.76, -0.30, -0.40, 0.0, 0.0, 0.0], dtype=np.float64)
    q_ref = q_meas.copy()

    hw_base_vel = 0.60
    ibvs = IBVSServoController(
        chain,
        IBVSParams(distance_keeping=True),
        ready_pose=profile.ready_pose,
        servo_joint_indices=profile.servo_joint_indices,
    )
    ibvs.set_reference((0.50, 0.10, 0.66, 0.58), anchor_uv=(0.50, 0.50))
    sf = TrackingSafetyFilter(
        chain,
        profile,
        wrist_hold_pose=(0.0, 0.0),
        speed_scale=0.30,
        hardware_velocity_cap_rad_s=hw_base_vel * 0.85,
        enforce_workspace=True,
    )

    dt = 1.0 / 15.0
    # Simulate off-center moving target for 4 seconds (60 frames) with motor rate-limited at vlim
    for step in range(60):
        shift = 0.12 * math.sin(step * 0.12)
        box = (0.55 + shift, 0.12, 0.71 + shift, 0.60)
        out = ibvs.compute(box, intr, q_meas, dt)
        dec = sf.filter_servo_step(
            q_ref,
            q_meas,
            out.qdot_full,
            dt,
            lock_wrist=True,
            check_following_error=True,
            enable_anti_windup=True,
        )
        assert dec.fault_reason is None, f"Unexpected following error at step {step}: {dec.fault_reason}"
        peak_servo_vel = float(np.max(sf.qdot_max))
        dispatch_scale = min(1.0, max(sf.speed_scale, (peak_servo_vel * 1.20) / hw_base_vel))
        vlim = hw_base_vel * dispatch_scale
        q_meas = q_meas + np.clip(dec.q_ref - q_meas, -vlim * dt, vlim * dt)
        q_ref = dec.q_ref.copy()


@pytest.mark.asyncio
async def test_interaction_get_sound_direction_and_turn_to_speaker_look_forward(tmp_path: Path) -> None:
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "doa_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    rt = RobotRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt.start()
    try:
        rt.world.record_utterance_doa(
            UtteranceDoaRecord(
                utterance_id="utt_face_1",
                doa_deg=35,
                adjusted_doa_deg=35,
                speech_detected=True,
            )
        )
        # Previously raised AttributeError on captured_at/raw_doa_deg/vad_active
        res_get = await rt.call_tool(
            "interaction_control",
            {"action": "get_sound_direction", "utterance_id": "utt_face_1"},
        )
        assert res_get.ok is True, res_get
        assert res_get.data["doa_deg"] == 35.0
        assert res_get.data["sound_direction"]["available"] is True
        assert res_get.data["sound_direction"]["speech_detected"] is True

        res_turn = await rt.call_tool(
            "interaction_control",
            {"action": "turn_to_speaker", "posture": "look_forward", "wait": True},
        )
        assert res_turn.ok is True, res_turn
        assert res_turn.data["target_j1_deg"] == pytest.approx(35.0, abs=0.5)
        arm = rt.robot.read_arm_state()
        assert math.degrees(arm.joint_positions_rad[0]) == pytest.approx(35.0, abs=1.0)
        # Elevated look_forward posture applied on J2/J3
        assert arm.joint_positions_rad[1] == pytest.approx(-0.70, abs=0.05)
        assert arm.joint_positions_rad[2] == pytest.approx(-1.00, abs=0.05)
    finally:
        await rt.stop()


def test_ibvs_speed_scale_gain_scheduling_and_j1_free_nullspace() -> None:
    """Verify speed-tier gain scheduling matches camera_holder presets and J1-free nullspace
    prevents azimuth drift after DoA turns while actively unwinding twisted wrist J5.
    """
    p_slow = IBVSParams.for_speed_scale(0.30, distance_keeping=True)
    assert p_slow.k_yaw == pytest.approx(0.90)
    assert p_slow.k_pitch == pytest.approx(0.90)
    assert p_slow.k_scale == pytest.approx(0.45)
    assert p_slow.ff_gain == pytest.approx(0.0)
    assert p_slow.pred_s == pytest.approx(0.0)
    assert p_slow.cmd_tau_s == pytest.approx(0.14)

    p_med = IBVSParams.for_speed_scale(0.55, distance_keeping=True)
    assert p_med.k_yaw == pytest.approx(1.30)
    assert p_med.ff_gain == pytest.approx(0.20)
    assert p_med.pred_s == pytest.approx(0.01)
    assert p_med.cmd_tau_s == pytest.approx(0.10)

    p_fast = IBVSParams.for_speed_scale(1.00, distance_keeping=False)
    assert p_fast.distance_keeping is False
    assert p_fast.k_yaw == pytest.approx(2.00)
    assert p_fast.ff_gain == pytest.approx(0.45)
    assert p_fast.pred_s == pytest.approx(0.02)
    assert p_fast.cmd_tau_s == pytest.approx(0.07)

    chain, profile = build_urdf_chain("Seeed-reBot-Arm-B601-DM")
    intr = CameraIntrinsics.from_hfov(640, 480, 78.0)
    ibvs = IBVSServoController(
        chain,
        IBVSParams.for_speed_scale(0.30, distance_keeping=True),
        ready_pose=profile.ready_pose,
        servo_joint_indices=profile.servo_joint_indices,
    )
    ibvs.apply_speed_scale(0.80)
    assert ibvs.params.k_yaw > 1.5
    assert ibvs.params.ff_gain > 0.25

    centered_box = (0.375, 0.375, 0.625, 0.625)
    ibvs.set_reference(centered_box, anchor_uv=(0.5, 0.5))

    # 1. At J1=+60 deg (e.g. after DoA turn_to_speaker) with neutral wrist J5=0 and centered target:
    # J1-free nullspace must NOT pull J1 back toward 0 or twist J5 away from 0!
    q_doa = np.array(profile.ready_pose, dtype=np.float64)
    q_doa[0] = math.radians(60.0)
    out_doa = ibvs.compute(centered_box, intr, q_doa, dt=0.01, new_measurement=True, measurement_dt=0.033)
    assert abs(float(out_doa.qdot_full[0])) < 1e-4
    assert abs(float(out_doa.qdot_full[4])) < 1e-4

    # 2. When wrist J5 is twisted (+0.35 rad) with centered target, nullspace unwinds J5 back toward 0
    # while counter-rotating J1 in the nullspace to preserve camera aim!
    ibvs.reset_filters()
    q_twisted = q_doa.copy()
    q_twisted[4] = 0.35
    out_unwind = ibvs.compute(centered_box, intr, q_twisted, dt=0.01, new_measurement=True, measurement_dt=0.033)
    assert float(out_unwind.qdot_full[4]) < -1e-3  # J5 unwinds back toward 0


def test_detector_frame_cache_matches_bbox_and_expires(tmp_path: Path) -> None:
    from rebot_agent.vision.models import DetectionItem, DetectionResponse

    det = UnifiedObjectDetector(tmp_path / "models")
    frame, box_px = _make_colored_target_frame(center=(150, 120), box_wh=(60, 60))
    box_norm = (box_px[0] / 320.0, box_px[1] / 240.0, box_px[2] / 320.0, box_px[3] / 240.0)
    item = DetectionItem(
        index=0,
        label="cube",
        label_zh="魔方",
        confidence=0.92,
        bbox_norm=box_norm,
        bbox_px=(int(box_px[0]), int(box_px[1]), int(box_px[2]), int(box_px[3])),
        center_norm=(150 / 320.0, 120 / 240.0),
        size_norm=(60 / 320.0, 60 / 240.0),
        area_ratio=(60 * 60) / (320 * 240),
        detector="vlm",
    )
    resp = DetectionResponse(ok=True, query="魔方", detections=[item], best_match=item)
    det.cache_detection_frame(frame, {"live": True, "source": "usb_mono"}, resp)

    hit = det.get_cached_detection_for_bbox(box_norm, max_age_sec=5.0)
    assert hit is not None
    cached_img, cached_meta, age = hit
    assert cached_img.shape == frame.shape
    assert cached_meta["source"] == "usb_mono"
    assert age < 1.0

    # Unrelated bbox does not hit cache
    assert det.get_cached_detection_for_bbox((0.05, 0.05, 0.15, 0.15), max_age_sec=5.0) is None
    # Expired cache returns None
    assert det.get_cached_detection_for_bbox(box_norm, max_age_sec=0.0) is None

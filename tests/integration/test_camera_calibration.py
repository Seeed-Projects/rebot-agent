"""End-to-end integration tests for Monocular & Stereo ChArUco Camera Intrinsics,
Stereo Extrinsics, Hand-Eye Calibration (Eye-in-Hand & Eye-to-Hand), Automated Multi-Angle Capture,
Partial-Occlusion Corner Matching, Verification, Persistence across Restarts, and Web APIs.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from rebot_agent.api.app import create_app
from rebot_agent.calibration.charuco import (
    CharucoDetectionResult,
    create_charuco_board,
    match_stereo_charuco_points,
)
from rebot_agent.calibration.models import (
    ArucoDictionaryName,
    CalibrationCaptureRequest,
    CameraMode,
    CameraStreamConfig,
    HandEyeMode,
    StereoCameraSourceType,
)
from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_cfg(tmp_path: Path):
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "test.db")
    cfg.skills.installed_dir = str(tmp_path / "installed")
    return cfg


def test_charuco_validation_and_partial_stereo_matching() -> None:
    """ChArUco config validation rejects invalid marker sizes / dict overflows / mode mismatches,
    and stereo corner matcher handles partial non-identical visibility via ChArUco corner IDs.
    """
    with pytest.raises(ValueError, match="marker_size_m"):
        CameraStreamConfig(square_size_m=0.030, marker_size_m=0.030)

    with pytest.raises(ValueError, match="最大容量"):
        CameraStreamConfig(
            squares_x=12,
            squares_y=10,
            square_size_m=0.030,
            marker_size_m=0.022,
            aruco_dict=ArucoDictionaryName.DICT_4X4_50,
        )

    with pytest.raises(ValueError, match="不匹配"):
        CameraStreamConfig(
            camera_mode=CameraMode.MONOCULAR,
            source_type=StereoCameraSourceType.USB_SBS,
        )

    # Auto-aligned mode when only camera_mode or only source_type is provided
    mono_cfg = CameraStreamConfig(camera_mode=CameraMode.MONOCULAR)
    assert mono_cfg.source_type == StereoCameraSourceType.MOCK_MONO
    usb_mono_cfg = CameraStreamConfig(source_type=StereoCameraSourceType.USB_MONO)
    assert usb_mono_cfg.camera_mode == CameraMode.MONOCULAR

    # Partial stereo corner ID intersection (left sees IDs 0..17, right sees IDs 6..23 -> common 6..17)
    board = create_charuco_board(7, 5, 0.030, 0.022, ArucoDictionaryName.DICT_5X5_100)
    ids_l = np.arange(0, 18, dtype=np.int32).reshape(-1, 1)
    ids_r = np.arange(6, 24, dtype=np.int32).reshape(-1, 1)
    corners_l = np.arange(18 * 2, dtype=np.float32).reshape(-1, 1, 2)
    corners_r = np.arange(18 * 2, dtype=np.float32).reshape(-1, 1, 2) + 100.0
    det_l = CharucoDetectionResult(True, corners_l, ids_l, [], None, 18, 12, False)
    det_r = CharucoDetectionResult(True, corners_r, ids_r, [], None, 18, 12, False)

    matched = match_stereo_charuco_points(board, det_l, det_r, min_common_corners=6)
    assert matched is not None
    obj_p, pts_l, pts_r = matched
    assert obj_p.shape == (12, 3)
    assert pts_l.shape == (12, 1, 2)
    assert pts_r.shape == (12, 1, 2)


@pytest.mark.asyncio
async def test_stereo_charuco_eye_in_hand_full_pipeline_and_persistence(tmp_path: Path) -> None:
    """Full 5-stage Stereo ChArUco Eye-in-Hand pipeline recovers true intrinsics, 60mm baseline,
    and T_ee_cam, passes verification, activates in WorldState, and persists across restart.
    """
    cfg = _make_cfg(tmp_path)
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt.start()
    try:
        assert rt.calibration.status_summary()["is_calibrated"] is False
        assert rt.calibration.status_summary()["board_type"] == "charuco"

        # 1. Automated multi-angle stable ChArUco capture (stereo)
        req = CalibrationCaptureRequest(
            num_samples=10,
            camera_mode=CameraMode.STEREO,
            squares_x=7,
            squares_y=5,
            square_size_m=0.030,
            marker_size_m=0.022,
            aruco_dict=ArucoDictionaryName.DICT_5X5_100,
            hand_eye_mode=HandEyeMode.EYE_IN_HAND,
            settle_wait_sec=0.01,
            speed_scale=0.6,
        )
        await rt.calibration.start_auto_capture(req)
        sess = await rt.calibration.wait_for_capture(timeout=25.0)
        assert sess.status == "ready"
        assert sess.camera_mode == CameraMode.STEREO
        assert sess.board_type == "charuco"
        assert len(sess.samples) == 10
        assert sum(1 for s in sess.samples if s.left_corners_found and s.right_corners_found) >= 8
        assert all(s.left_markers_count >= 6 for s in sess.samples if s.left_corners_found)

        # 2. Monocular intrinsics (Left & Right)
        mono = await rt.calibration.run_monocular_calibration(sess.session_id, eye="both")
        assert mono["mono_left"]["passed"] is True
        assert mono["mono_right"]["passed"] is True
        assert abs(mono["mono_left"]["fx"] - 440.0) < 25.0
        assert mono["mono_left"]["reprojection_error_px"] < 1.0

        # 3. Stereo extrinsics & rectification
        stereo = await rt.calibration.run_stereo_calibration(sess.session_id)
        assert stereo["stereo"]["passed"] is True
        assert abs(stereo["stereo"]["baseline_mm"] - 60.0) < 2.5

        # 4. Hand-Eye (Eye-in-Hand) -> recovers MOCK_T_EE_CAM translation [0.045, -0.015, 0.030]
        he = await rt.calibration.run_hand_eye_calibration(sess.session_id, method="PARK")
        assert he["hand_eye"]["passed"] is True
        assert he["hand_eye"]["child_frame"] == "camera_left_optical_frame"
        tx, ty, tz = he["hand_eye"]["translation_m"]
        trans_err_mm = math.sqrt((tx - 0.045) ** 2 + (ty - (-0.015)) ** 2 + (tz - 0.030) ** 2) * 1000.0
        assert trans_err_mm < 10.0, f"Recovered T_ee_cam translation error too large: {trans_err_mm:.2f}mm"

        # 5. Quantitative verification & activation
        ver = await rt.calibration.run_verification(sess.session_id)
        assert ver["verification"]["passed"] is True
        assert ver["verification"]["stereo_epipolar_error_px"] is not None
        assert ver["verification"]["stereo_epipolar_error_px"] < 1.0

        act = await rt.calibration.activate_calibration(
            sess.session_id, version_override="b601-stereo-charuco-v2.0", notes="双目 ChArUco 自动化标定"
        )
        assert act["ok"] is True
        assert rt.calibration.status_summary()["is_calibrated"] is True
        assert rt.world.calibration.version == "b601-stereo-charuco-v2.0"

        # Normal object perception still works seamlessly after calibration version update!
        objs, _ = rt.observation.observe_objects()
        assert len(objs) >= 4
    finally:
        await rt.stop()

    # 6. Restart AgentRuntime -> persisted calibration auto-restores!
    rt2 = AgentRuntime(config=_make_cfg(tmp_path), root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt2.start()
    try:
        st2 = rt2.calibration.status_summary()
        assert st2["is_calibrated"] is True
        assert st2["active_bundle"]["calibration_version"] == "b601-stereo-charuco-v2.0"
        assert st2["active_bundle"]["camera_mode"] == "stereo"
        assert st2["active_bundle"]["board_type"] == "charuco"
        assert rt2.world.calibration.version == "b601-stereo-charuco-v2.0"
    finally:
        await rt2.stop()


@pytest.mark.asyncio
async def test_monocular_charuco_full_pipeline_and_config_persistence(tmp_path: Path) -> None:
    """Full 4-stage Monocular ChArUco pipeline skips stereo, recovers intrinsics & hand-eye,
    passes verification, activates in WorldState, and persists camera_mode across restart.
    """
    cfg = _make_cfg(tmp_path)
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt.start()
    try:
        cam_cfg = rt.calibration.update_camera_config(
            {
                "camera_mode": "monocular",
                "squares_x": 7,
                "squares_y": 5,
                "square_size_m": 0.030,
                "marker_size_m": 0.022,
                "aruco_dict": "DICT_4X4_100",
            }
        )
        assert cam_cfg.camera_mode == CameraMode.MONOCULAR
        assert cam_cfg.source_type == StereoCameraSourceType.MOCK_MONO

        req = CalibrationCaptureRequest(
            num_samples=10,
            camera_mode=CameraMode.MONOCULAR,
            squares_x=7,
            squares_y=5,
            square_size_m=0.030,
            marker_size_m=0.022,
            aruco_dict=ArucoDictionaryName.DICT_4X4_100,
            hand_eye_mode=HandEyeMode.EYE_IN_HAND,
            settle_wait_sec=0.01,
            speed_scale=0.6,
        )
        await rt.calibration.start_auto_capture(req)
        sess = await rt.calibration.wait_for_capture(timeout=25.0)
        assert sess.status == "ready"
        assert sess.camera_mode == CameraMode.MONOCULAR
        assert len(sess.samples) == 10
        assert all(s.right_image_file == "" for s in sess.samples)
        assert sum(1 for s in sess.samples if s.left_corners_found) >= 8

        # Monocular intrinsics only populates mono_left (camera_role="mono"), not mono_right
        mono = await rt.calibration.run_monocular_calibration(sess.session_id)
        assert mono["camera_mode"] == "monocular"
        assert mono["mono_left"]["camera_role"] == "mono"
        assert mono["mono_left"]["passed"] is True
        assert "mono_right" not in mono
        assert abs(mono["mono_left"]["fx"] - 440.0) < 25.0

        # Stereo calibration MUST reject in monocular mode
        with pytest.raises(ValueError, match="单目"):
            await rt.calibration.run_stereo_calibration(sess.session_id)

        # Hand-eye works seamlessly in monocular mode
        he = await rt.calibration.run_hand_eye_calibration(sess.session_id, method="PARK")
        assert he["hand_eye"]["passed"] is True
        assert he["hand_eye"]["child_frame"] == "camera_color_optical_frame"
        tx, ty, tz = he["hand_eye"]["translation_m"]
        trans_err_mm = math.sqrt((tx - 0.045) ** 2 + (ty - (-0.015)) ** 2 + (tz - 0.030) ** 2) * 1000.0
        assert trans_err_mm < 10.0

        # Verification passes without stereo checks
        ver = await rt.calibration.run_verification(sess.session_id)
        assert ver["verification"]["passed"] is True
        assert ver["verification"]["mono_right_error_px"] is None
        assert ver["verification"]["stereo_baseline_mm"] is None
        assert len(ver["verification"]["checks"]) == 3  # mono + hand_eye + optional live

        # Activation succeeds without stereo
        act = await rt.calibration.activate_calibration(
            sess.session_id, version_override="b601-mono-charuco-v1.0", notes="单目 ChArUco 标定"
        )
        assert act["ok"] is True
        assert act["bundle"]["camera_mode"] == "monocular"
        assert act["bundle"]["stereo"] is None
        assert rt.world.calibration.version == "b601-mono-charuco-v1.0"
    finally:
        await rt.stop()

    # Restart restores both active monocular calibration AND persisted camera_config!
    rt2 = AgentRuntime(config=_make_cfg(tmp_path), root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt2.start()
    try:
        st2 = rt2.calibration.status_summary()
        assert st2["is_calibrated"] is True
        assert st2["camera_mode"] == "monocular"
        assert st2["camera_config"]["source_type"] == "mock_mono"
        assert st2["camera_config"]["aruco_dict"] == "DICT_4X4_100"
        assert st2["active_bundle"]["calibration_version"] == "b601-mono-charuco-v1.0"
    finally:
        await rt2.stop()


@pytest.mark.asyncio
async def test_eye_to_hand_charuco_calibration_recovers_base_cam_extrinsics(tmp_path: Path) -> None:
    """Eye-to-Hand ChArUco pipeline recovers fixed overhead camera T_base_cam ([0.36, 0.0, 0.68])."""
    cfg = _make_cfg(tmp_path)
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt.start()
    try:
        req = CalibrationCaptureRequest(
            num_samples=10,
            camera_mode=CameraMode.MONOCULAR,
            hand_eye_mode=HandEyeMode.EYE_TO_HAND,
            settle_wait_sec=0.01,
            speed_scale=0.6,
        )
        await rt.calibration.start_auto_capture(req)
        sess = await rt.calibration.wait_for_capture(timeout=25.0)
        assert sess.status == "ready"

        await rt.calibration.run_monocular_calibration(sess.session_id)
        he = await rt.calibration.run_hand_eye_calibration(sess.session_id, method="PARK")
        assert he["hand_eye"]["passed"] is True
        assert he["hand_eye"]["parent_frame"] == "base_link"
        tx, ty, tz = he["hand_eye"]["translation_m"]
        err_mm = math.sqrt((tx - 0.36) ** 2 + (ty - 0.0) ** 2 + (tz - 0.68) ** 2) * 1000.0
        assert err_mm < 15.0, f"Recovered T_base_cam error too large: {err_mm:.2f}mm"
    finally:
        await rt.stop()


def test_calibration_web_api_mono_and_stereo_charuco_flow(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    app = create_app(runtime=rt, root_dir=REPO_ROOT)

    with TestClient(app) as client:
        # 1. Overview & status initially show not calibrated
        ov0 = client.get("/api/v1/system/overview").json()
        assert ov0["calibration"]["is_calibrated"] is False
        assert ov0["calibration"]["board_type"] == "charuco"

        # 2. Live stereo preview JPEG endpoint returns side-by-side width (~1280x480)
        frame_stereo = client.get("/api/v1/calibration/camera/frame?overlay=true")
        assert frame_stereo.status_code == 200
        assert frame_stereo.headers["content-type"] == "image/jpeg"
        img_s = cv2.imdecode(np.frombuffer(frame_stereo.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img_s is not None and img_s.shape[1] == 1280 and img_s.shape[0] == 480

        # 3. Switch to monocular via Web API -> preview JPEG returns single frame (~640x480)
        upd = client.put(
            "/api/v1/calibration/camera/config",
            json={
                "camera_mode": "monocular",
                "squares_x": 7,
                "squares_y": 5,
                "square_size_m": 0.030,
                "marker_size_m": 0.022,
                "aruco_dict": "DICT_5X5_100",
            },
        )
        assert upd.status_code == 200
        assert upd.json()["camera_config"]["camera_mode"] == "monocular"
        assert upd.json()["camera_config"]["source_type"] == "mock_mono"

        frame_mono = client.get("/api/v1/calibration/camera/frame?overlay=true")
        assert frame_mono.status_code == 200
        img_m = cv2.imdecode(np.frombuffer(frame_mono.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img_m is not None and img_m.shape[1] == 640 and img_m.shape[0] == 480

        # 4. Printable ChArUco board PNG download works
        board_png = client.get("/api/v1/calibration/board/image")
        assert board_png.status_code == 200
        assert board_png.headers["content-type"] == "image/png"
        assert len(board_png.content) > 2000

        # 5. Invalid ChArUco config (marker >= square) returns HTTP 400
        bad_cfg = client.put(
            "/api/v1/calibration/camera/config",
            json={"square_size_m": 0.025, "marker_size_m": 0.026},
        )
        assert bad_cfg.status_code == 400

        # 6. E-Stop MUST block starting automated arm capture
        client.post("/api/v1/safety/estop", json={"operator": "qa", "reason": "block_calib"})
        blocked = client.post(
            "/api/v1/calibration/capture/auto",
            json={"num_samples": 6, "settle_wait_sec": 0.01},
        )
        assert blocked.status_code == 409
        client.post("/api/v1/safety/reset", json={"operator": "qa", "reason": "clear"})

        # 7. Run full Monocular API calibration flow (Capture -> Mono -> Hand-Eye -> Verify -> Activate)
        started = client.post(
            "/api/v1/calibration/capture/auto",
            json={
                "num_samples": 8,
                "camera_mode": "monocular",
                "settle_wait_sec": 0.01,
                "speed_scale": 0.7,
            },
        )
        assert started.status_code == 200
        sid = started.json()["session"]["session_id"]

        for _ in range(100):
            st = client.get("/api/v1/calibration/status").json()
            if not st["capturing"] and st["current_session"]["status"] == "ready":
                break
            time.sleep(0.05)
        st = client.get("/api/v1/calibration/status").json()
        assert st["current_session"]["status"] == "ready"
        assert st["current_session"]["camera_mode"] == "monocular"
        assert len(st["current_session"]["samples"]) == 8

        first_smp = st["current_session"]["samples"][0]["sample_id"]
        thumb = client.get(f"/api/v1/calibration/sessions/{sid}/samples/{first_smp}/preview")
        assert thumb.status_code == 200
        assert thumb.headers["content-type"] == "image/jpeg"

        assert client.post("/api/v1/calibration/solve/monocular", json={"session_id": sid}).status_code == 200
        # Stereo endpoint returns 400 in monocular mode
        assert client.post("/api/v1/calibration/solve/stereo", json={"session_id": sid}).status_code == 400
        assert client.post("/api/v1/calibration/solve/hand-eye", json={"session_id": sid}).status_code == 200
        ver = client.post("/api/v1/calibration/verify", json={"session_id": sid})
        assert ver.status_code == 200 and ver.json()["verification"]["passed"] is True

        act = client.post("/api/v1/calibration/activate", json={"session_id": sid})
        assert act.status_code == 200
        assert act.json()["bundle"]["camera_mode"] == "monocular"
        assert act.json()["bundle"]["board_type"] == "charuco"

        # Overview now shows is_calibrated == True & export endpoint returns JSON
        ov1 = client.get("/api/v1/system/overview").json()
        assert ov1["calibration"]["is_calibrated"] is True
        assert ov1["calibration"]["camera_mode"] == "monocular"
        exp = client.get("/api/v1/calibration/export")
        assert exp.status_code == 200
        assert "camera_matrix" in exp.text
        assert "charuco" in exp.text

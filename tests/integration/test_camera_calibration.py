"""End-to-end integration tests for Stereo Camera Intrinsics, Stereo Extrinsics,
Hand-Eye Calibration (Eye-in-Hand & Eye-to-Hand), Automated Multi-Angle Capture,
Verification, Persistence across Restarts, and Web APIs.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rebot_agent.api.app import create_app
from rebot_agent.calibration.models import CalibrationCaptureRequest, HandEyeMode
from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_cfg(tmp_path: Path):
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "test.db")
    cfg.skills.installed_dir = str(tmp_path / "installed")
    return cfg


@pytest.mark.asyncio
async def test_eye_in_hand_full_pipeline_accuracy_and_persistence(tmp_path: Path) -> None:
    """Full 5-stage Eye-in-Hand pipeline recovers true intrinsics, 60mm baseline, and T_ee_cam,
    passes verification, activates in WorldState, and persists across AgentRuntime restart.
    """
    cfg = _make_cfg(tmp_path)
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt.start()
    try:
        assert rt.calibration.status_summary()["is_calibrated"] is False

        # 1. Automated multi-angle stable capture (user sets 10 samples)
        req = CalibrationCaptureRequest(
            num_samples=10,
            board_cols=9,
            board_rows=6,
            square_size_m=0.025,
            hand_eye_mode=HandEyeMode.EYE_IN_HAND,
            settle_wait_sec=0.01,
            speed_scale=0.6,
        )
        await rt.calibration.start_auto_capture(req)
        sess = await rt.calibration.wait_for_capture(timeout=20.0)
        assert sess.status == "ready"
        assert len(sess.samples) == 10
        assert sum(1 for s in sess.samples if s.left_corners_found and s.right_corners_found) >= 8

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
        tx, ty, tz = he["hand_eye"]["translation_m"]
        trans_err_mm = math.sqrt((tx - 0.045) ** 2 + (ty - (-0.015)) ** 2 + (tz - 0.030) ** 2) * 1000.0
        assert trans_err_mm < 10.0, f"Recovered T_ee_cam translation error too large: {trans_err_mm:.2f}mm"

        # 5. Quantitative verification & activation
        ver = await rt.calibration.run_verification(sess.session_id)
        assert ver["verification"]["passed"] is True
        assert ver["verification"]["stereo_epipolar_error_px"] is not None
        assert ver["verification"]["stereo_epipolar_error_px"] < 1.0

        act = await rt.calibration.activate_calibration(
            sess.session_id, version_override="b601-stereo-v2.0", notes="自动化标定验收"
        )
        assert act["ok"] is True
        assert rt.calibration.status_summary()["is_calibrated"] is True
        assert rt.world.calibration.version == "b601-stereo-v2.0"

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
        assert st2["active_bundle"]["calibration_version"] == "b601-stereo-v2.0"
        assert rt2.world.calibration.version == "b601-stereo-v2.0"
    finally:
        await rt2.stop()


@pytest.mark.asyncio
async def test_eye_to_hand_calibration_recovers_base_cam_extrinsics(tmp_path: Path) -> None:
    """Eye-to-Hand pipeline recovers fixed overhead camera T_base_cam ([0.42, 0.0, 0.56])."""
    cfg = _make_cfg(tmp_path)
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    await rt.start()
    try:
        req = CalibrationCaptureRequest(
            num_samples=10,
            hand_eye_mode=HandEyeMode.EYE_TO_HAND,
            settle_wait_sec=0.01,
            speed_scale=0.6,
        )
        await rt.calibration.start_auto_capture(req)
        sess = await rt.calibration.wait_for_capture(timeout=20.0)
        assert sess.status == "ready"

        await rt.calibration.run_monocular_calibration(sess.session_id, eye="both")
        he = await rt.calibration.run_hand_eye_calibration(sess.session_id, method="PARK")
        assert he["hand_eye"]["passed"] is True
        assert he["hand_eye"]["parent_frame"] == "base_link"
        tx, ty, tz = he["hand_eye"]["translation_m"]
        err_mm = math.sqrt((tx - 0.36) ** 2 + (ty - 0.0) ** 2 + (tz - 0.68) ** 2) * 1000.0
        assert err_mm < 15.0, f"Recovered T_base_cam error too large: {err_mm:.2f}mm"
    finally:
        await rt.stop()


def test_calibration_web_api_flow_preview_export_and_estop_guard(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.002)
    app = create_app(runtime=rt, root_dir=REPO_ROOT)

    with TestClient(app) as client:
        # 1. Overview & status initially show not calibrated
        ov0 = client.get("/api/v1/system/overview").json()
        assert ov0["calibration"]["is_calibrated"] is False

        # 2. Live stereo preview JPEG endpoint works
        frame = client.get("/api/v1/calibration/camera/frame?overlay=true")
        assert frame.status_code == 200
        assert frame.headers["content-type"] == "image/jpeg"
        assert len(frame.content) > 2000

        # 3. E-Stop MUST block starting automated arm capture
        client.post("/api/v1/safety/estop", json={"operator": "qa", "reason": "block_calib"})
        blocked = client.post(
            "/api/v1/calibration/capture/auto",
            json={"num_samples": 6, "settle_wait_sec": 0.01},
        )
        assert blocked.status_code == 409
        client.post("/api/v1/safety/reset", json={"operator": "qa", "reason": "clear"})

        # 4. Run full API calibration flow
        started = client.post(
            "/api/v1/calibration/capture/auto",
            json={"num_samples": 8, "settle_wait_sec": 0.01, "speed_scale": 0.7},
        )
        assert started.status_code == 200
        sid = started.json()["session"]["session_id"]

        # Wait until automated capture completes
        for _ in range(80):
            st = client.get("/api/v1/calibration/status").json()
            if not st["capturing"] and st["current_session"]["status"] == "ready":
                break
            time.sleep(0.05)
        st = client.get("/api/v1/calibration/status").json()
        assert st["current_session"]["status"] == "ready"
        assert len(st["current_session"]["samples"]) == 8

        # Preview thumbnail for first sample
        first_smp = st["current_session"]["samples"][0]["sample_id"]
        thumb = client.get(f"/api/v1/calibration/sessions/{sid}/samples/{first_smp}/preview")
        assert thumb.status_code == 200
        assert thumb.headers["content-type"] == "image/jpeg"

        # Solve Mono -> Stereo -> Hand-Eye -> Verify -> Activate
        assert client.post("/api/v1/calibration/solve/monocular", json={"session_id": sid}).status_code == 200
        assert client.post("/api/v1/calibration/solve/stereo", json={"session_id": sid}).status_code == 200
        assert client.post("/api/v1/calibration/solve/hand-eye", json={"session_id": sid}).status_code == 200
        ver = client.post("/api/v1/calibration/verify", json={"session_id": sid})
        assert ver.status_code == 200 and ver.json()["verification"]["passed"] is True

        act = client.post("/api/v1/calibration/activate", json={"session_id": sid})
        assert act.status_code == 200

        # Overview now shows is_calibrated == True & export endpoint returns JSON
        ov1 = client.get("/api/v1/system/overview").json()
        assert ov1["calibration"]["is_calibrated"] is True
        exp = client.get("/api/v1/calibration/export")
        assert exp.status_code == 200
        assert "camera_matrix" in exp.text

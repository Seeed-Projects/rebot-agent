"""Integration tests for flexible 1:1 desk layout, arm base placement, and custom desk zones."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from rebot_agent.api.app import create_app
from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_runtime_and_app(tmp_path: Path):
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "workspace_test.db")
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.005)
    return rt, create_app(runtime=rt, root_dir=REPO_ROOT)


def test_workspace_layout_update_persistence_validation_and_reset(tmp_path: Path) -> None:
    _, app1 = _make_runtime_and_app(tmp_path)
    with TestClient(app1) as client:
        # 1. GET /api/v1/world exposes desk_surface, arm_base, and arm_reach
        r0 = client.get("/api/v1/world")
        assert r0.status_code == 200
        w0 = r0.json()
        assert w0["desk_surface"]["width_m"] == 1.2
        assert w0["desk_surface"]["depth_m"] == 0.75
        assert w0["arm_base"]["desk_x_m"] == 0.6
        assert w0["arm_base"]["desk_y_m"] == 0.08
        assert w0["arm_reach"]["recommended_reach_m"] == 0.55
        assert w0["arm_reach"]["max_reach_m"] == 0.767
        assert w0["arm_reach"]["deadzone_radius_m"] == 0.10
        default_zones = w0["snapshot"]["desk_zones"]
        assert "stationery_zone" in default_zones
        assert "left_storage" in default_zones

        # 2. Reject a zone smaller than 4cm in width or depth
        bad_zones = dict(default_zones)
        bad_zones["tiny_zone"] = {
            "label": "过小区域",
            "center": [0.3, 0.0, 0.05],
            "bounds": {
                "x_min": 0.29,
                "x_max": 0.31,
                "y_min": -0.05,
                "y_max": 0.05,
                "z_min": 0.0,
                "z_max": 0.20,
            },
        }
        r_bad = client.put("/api/v1/workspace", json={"desk_zones": bad_zones})
        assert r_bad.status_code == 400
        assert "4cm" in r_bad.json()["detail"]

        # 3. Resize desk, move arm base, add book_zone, resize stationery_zone, delete drink_zone
        custom_zones = {k: v for k, v in default_zones.items() if k != "drink_zone"}
        custom_zones["stationery_zone"] = {
            "label": "大号文具区",
            "center": [0.0, 0.0, 0.05],  # backend should auto-normalize center to bounds midpoint
            "bounds": {
                "x_min": 0.30,
                "x_max": 0.50,
                "y_min": -0.05,
                "y_max": 0.25,
                "z_min": 0.0,
                "z_max": 0.20,
            },
        }
        custom_zones["book_zone"] = {
            "label": "书本区",
            "center": [0.34, -0.25, 0.05],
            "bounds": {
                "x_min": 0.22,
                "x_max": 0.46,
                "y_min": -0.40,
                "y_max": -0.10,
                "z_min": 0.0,
                "z_max": 0.25,
            },
        }
        # Test base clamping as well (desk_x_m beyond desk edge should clamp neatly to width_m - 0.02)
        r_upd = client.put(
            "/api/v1/workspace",
            json={
                "desk_surface": {"width_m": 1.60, "depth_m": 0.85},
                "arm_base": {"desk_x_m": 0.90, "desk_y_m": 0.14},
                "desk_zones": custom_zones,
            },
        )
        assert r_upd.status_code == 200
        payload = r_upd.json()
        assert payload["ok"] is True
        w1 = payload["world"]
        assert w1["desk_surface"] == {"width_m": 1.6, "depth_m": 0.85}
        assert w1["arm_base"] == {"desk_x_m": 0.9, "desk_y_m": 0.14}

        zones1 = w1["snapshot"]["desk_zones"]
        assert "drink_zone" not in zones1
        assert "book_zone" in zones1
        assert zones1["book_zone"]["label"] == "书本区"
        # Normalized center of stationery_zone: x=(0.30+0.50)/2=0.40, y=(-0.05+0.25)/2=0.10
        assert zones1["stationery_zone"]["label"] == "大号文具区"
        assert zones1["stationery_zone"]["center"] == [0.4, 0.1, 0.05]

        # Custom YAML file must be written inside data_dir
        custom_file = tmp_path / "data" / "workspace_desk_custom.yaml"
        assert custom_file.exists()

        # Objects in WorldStateStore should have their zones re-resolved against new zones
        obj_zones = {oid: o["zone"] for oid, o in w1["snapshot"]["objects"].items()}
        assert len(obj_zones) >= 1
        assert all(z != "drink_zone" for z in obj_zones.values())

        # Out-of-bounds arm base placement gets safely clamped inside the desk surface
        r_clamp = client.put(
            "/api/v1/workspace",
            json={"arm_base": {"desk_x_m": 2.95, "desk_y_m": 0.0}},
        )
        assert r_clamp.status_code == 200
        clamped = r_clamp.json()["world"]["arm_base"]
        assert clamped["desk_x_m"] == 1.58  # 1.60 - 0.02
        assert clamped["desk_y_m"] == 0.02  # min 0.02

        # Restore desired arm base placement before verifying restart persistence
        r_restore = client.put(
            "/api/v1/workspace",
            json={"arm_base": {"desk_x_m": 0.90, "desk_y_m": 0.14}},
        )
        assert r_restore.status_code == 200

    # 4. Restart a fresh AgentRuntime pointing at the same data_dir -> custom layout auto-restores
    _, app2 = _make_runtime_and_app(tmp_path)
    with TestClient(app2) as client2:
        w_reloaded = client2.get("/api/v1/world").json()
        assert w_reloaded["desk_surface"] == {"width_m": 1.6, "depth_m": 0.85}
        assert w_reloaded["arm_base"] == {"desk_x_m": 0.9, "desk_y_m": 0.14}
        assert "book_zone" in w_reloaded["snapshot"]["desk_zones"]
        assert "drink_zone" not in w_reloaded["snapshot"]["desk_zones"]

        # 5. Reset restores factory defaults and deletes custom YAML
        r_rst = client2.post("/api/v1/workspace/reset")
        assert r_rst.status_code == 200
        w_reset = r_rst.json()["world"]
        assert w_reset["desk_surface"] == {"width_m": 1.2, "depth_m": 0.75}
        assert w_reset["arm_base"] == {"desk_x_m": 0.6, "desk_y_m": 0.08}
        assert "drink_zone" in w_reset["snapshot"]["desk_zones"]
        assert "book_zone" not in w_reset["snapshot"]["desk_zones"]
        assert not (tmp_path / "data" / "workspace_desk_custom.yaml").exists()


def test_workspace_keep_out_zone_delete_persist_and_motion_guard_sync(tmp_path: Path) -> None:
    """Deleting monitor_screen keep-out zone via PUT /api/v1/workspace persists across restart,
    unblocks MotionGuard immediately, and is restored by POST /api/v1/workspace/reset.
    """
    import time

    from rebot_agent.hardware.base import MotionCommand, MotionCommandType
    from rebot_agent.safety.motion_guard import MotionGuard
    from rebot_agent.safety.states import SafetyState
    from rebot_agent.world.models import ArmState, Pose3D, WorldSnapshot

    rt1, app1 = _make_runtime_and_app(tmp_path)
    with TestClient(app1) as client:
        w0 = client.get("/api/v1/world").json()
        orig_kz = w0["keep_out_zones"]
        assert any(z["zone_id"] == "monitor_screen" for z in orig_kz)

        # Before deleting monitor_screen (x in [0.52, 0.78]), pose at x=0.55 is blocked by MotionGuard
        guard = MotionGuard(rt1.config)
        snap = WorldSnapshot(arm=ArmState(sampled_at=time.monotonic()), calibration_valid=True, calibration_version="v1")
        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_POSE,
            target_pose=Pose3D(x=0.55, y=0.0, z=0.15, source="arm_control"),
        )
        v_before = guard.validate(
            cmd,
            safety_state=SafetyState.SAFE_IDLE,
            world=snap,
            monitor_heartbeat_age_sec=0.05,
            motion_blocked=False,
        )
        assert not v_before.allowed and "monitor_screen" in v_before.reason

        # Delete monitor_screen keep-out zone via PUT /api/v1/workspace
        remaining_kz = [z for z in orig_kz if z["zone_id"] != "monitor_screen"]
        r_del = client.put("/api/v1/workspace", json={"keep_out_zones": remaining_kz})
        assert r_del.status_code == 200
        w1 = r_del.json()["world"]
        assert all(z["zone_id"] != "monitor_screen" for z in w1["keep_out_zones"])

        # MotionGuard immediately allows x=0.55 without restart
        v_after = guard.validate(
            cmd,
            safety_state=SafetyState.SAFE_IDLE,
            world=snap,
            monitor_heartbeat_age_sec=0.05,
            motion_blocked=False,
        )
        assert v_after.allowed is True

    # Restart fresh runtime -> deletion persists, reset restores monitor_screen
    _, app2 = _make_runtime_and_app(tmp_path)
    with TestClient(app2) as client2:
        w2 = client2.get("/api/v1/world").json()
        assert all(z["zone_id"] != "monitor_screen" for z in w2["keep_out_zones"])
        r_rst = client2.post("/api/v1/workspace/reset")
        assert r_rst.status_code == 200
        assert any(z["zone_id"] == "monitor_screen" for z in r_rst.json()["world"]["keep_out_zones"])

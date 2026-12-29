"""Tests for standalone MuJoCo B601-DM simulator daemon, pure-HTTP MujocoB601Adapter,
zero-mujoco-dependency invariant on core runtime, rendered cameras & VLM/tool integration.
"""

from __future__ import annotations

import ast
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from rebot_agent.calibration.models import CameraMode, StereoCameraSourceType
from rebot_agent.core.config import load_config
from rebot_agent.hardware.mujoco_b601 import MujocoB601Adapter
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.safety.states import SafetyState

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_core_runtime_and_mujoco_adapter_do_not_import_mujoco() -> None:
    """Real-robot deployments MUST NOT import or require `mujoco` in core runtime or adapter."""
    for rel in (
        "src/rebot_agent/hardware/mujoco_b601.py",
        "src/rebot_agent/hardware/kinematics.py",
        "src/rebot_agent/robot_runtime/runtime.py",
        "src/rebot_agent/calibration/camera.py",
        "src/rebot_agent/main.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("mujoco"), f"{rel} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("mujoco"), f"{rel} imports from {node.module}"

    # Verify in a clean Python subprocess that importing RobotRuntime & MujocoB601Adapter never loads mujoco
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from rebot_agent.robot_runtime.runtime import RobotRuntime; "
                "from rebot_agent.hardware.mujoco_b601 import MujocoB601Adapter; "
                "assert 'mujoco' not in sys.modules, 'mujoco should not be imported by core runtime!'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_sim_mujoco_b601_dm_config_loads_and_unifies_tools(tmp_path: Path) -> None:
    """Verify configs/sim_mujoco_b601_dm.yaml loads cleanly with unified builtin tools & no sim.* tools."""
    cfg = load_config("configs/sim_mujoco_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "mj_cfg.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    rt = RobotRuntime(config=cfg, root_dir=REPO_ROOT)

    assert isinstance(rt.robot, MujocoB601Adapter)
    assert rt.robot.is_simulation is True
    assert rt.robot.uses_realtime_dynamics is True
    assert rt.calibration.camera.config.source_type == StereoCameraSourceType.MUJOCO_WRIST

    all_tools = {s.name for s in rt.tool_registry.list_specs(enabled_only=False)}
    assert {"arm_control", "gripper_control", "camera_capture", "vision_inspect", "vision_detect", "grasp_wrist_rgb"}.issubset(all_tools)
    assert {"locate_object", "pick_object", "place_object"}.isdisjoint(all_tools)
    catalog_names = {c.name for c in rt.skill_manager.get_catalog()}
    assert {"pick-and-place", "tidy-desk"}.isdisjoint(catalog_names)
    assert {"grasp-wrist-rgb", "desk-inspection", "b601-emotion", "visual-tracking"}.issubset(catalog_names)


@pytest.mark.asyncio
async def test_mujoco_standalone_server_and_runtime_end_to_end(tmp_path: Path) -> None:
    """End-to-end integration against a real headless MuJoCo B601-DM simulator daemon."""
    pytest.importorskip("mujoco")
    from rebot_agent.sim.mujoco_server import MujocoSimEngine, MujocoSimHttpServer

    engine = MujocoSimEngine(
        model_variant="b601_dm",
        xml_path=REPO_ROOT / "assets/mujoco/b601_dm_desk.xml",
        root_dir=REPO_ROOT,
    )
    server = MujocoSimHttpServer(engine, host="127.0.0.1", port=0)
    sim_url = server.start_background()

    vlm_frames_seen: list[dict[str, Any]] = []

    async def fake_vlm_inspector(query: str) -> dict[str, Any] | None:
        jpeg, meta = rt.calibration.camera.capture_single_frame_jpeg()
        if not jpeg:
            return None
        vlm_frames_seen.append({"query": query, "bytes": len(jpeg), "source": meta.get("source")})
        return {
            "source": "camera_vlm",
            "description": f"仿真腕部画面看到蓝色积木与红色方块（{len(jpeg)} bytes）。",
            "model_name": "test-vlm",
        }

    cfg = load_config("configs/sim_mujoco_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "mj_e2e.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.hardware.transport["sim_server_url"] = sim_url

    rt = RobotRuntime(config=cfg, root_dir=REPO_ROOT, vision_inspector=fake_vlm_inspector)
    try:
        await rt.start()
        assert rt.robot.is_online() is True
        assert rt.safety.state == SafetyState.SAFE_IDLE

        # 1. Wrist, overhead & third-person cameras all render valid non-empty RGB frames
        for src_type in (
            StereoCameraSourceType.MUJOCO_WRIST,
            StereoCameraSourceType.MUJOCO_OVERHEAD,
            StereoCameraSourceType.MUJOCO_SIDE,
        ):
            rt.calibration.update_camera_config({"source_type": src_type.value})
            frame, right, meta = rt.calibration.camera.capture_frames()
            assert right is None
            assert meta["live"] is True
            assert meta["source"] == src_type.value
            assert frame.shape == (480, 640, 3)
            assert float(frame.std()) > 5.0

        # Switch back to wrist camera for VLM & tool tests
        rt.calibration.update_camera_config({"source_type": StereoCameraSourceType.MUJOCO_WRIST.value})

        # 2. camera_capture returns real JPEG attachment + saved snapshot
        cap_res = await rt.call_tool("camera_capture", {"view": "primary", "save_snapshot": True})
        assert cap_res.ok is True
        assert cap_res.data["source"] == "mujoco_wrist"
        assert cap_res.data["bytes_size"] > 2000
        assert len(cap_res.media) == 1

        # 3. arm_control(look_desk) drives MuJoCo joints smoothly through SafetySupervisor
        res_desk = await rt.call_tool("arm_control", {"action": "look_desk", "speed_scale": 0.9, "wait": True})
        assert res_desk.ok is True
        q_after = rt.robot.read_arm_state().joint_positions_rad
        target_desk = rt.robot.get_preset_joints("look_desk")
        assert target_desk is not None
        assert max(abs(a - b) for a, b in zip(q_after, target_desk, strict=True)) < 0.08

        # 4. vision_inspect feeds real MuJoCo rendered JPEG into VLM inspector hook!
        ins_res = await rt.call_tool("vision_inspect", {"query": "桌面上有什么？", "analyze_with_vlm": True, "wait": True})
        assert ins_res.ok is True
        assert len(vlm_frames_seen) == 1
        assert vlm_frames_seen[0]["source"] == "mujoco_wrist"
        assert vlm_frames_seen[0]["bytes"] > 2000
        assert "仿真腕部画面" in ins_res.message

        # 5. arm_control(move_to_pose) solves IK & physically reaches target Cartesian coordinates
        pose_res = await rt.call_tool(
            "arm_control",
            {"action": "move_to_pose", "x": 0.30, "y": 0.06, "z": 0.24, "speed_scale": 0.9, "wait": True},
        )
        assert pose_res.ok is True
        ee = rt.robot.read_arm_state().ee_pose
        dist = math.sqrt((ee.x - 0.30) ** 2 + (ee.y - 0.06) ** 2 + (ee.z - 0.24) ** 2)
        assert dist < 0.025, f"Expected EE near (0.30, 0.06, 0.24), got ({ee.x}, {ee.y}, {ee.z})"

        # 6. gripper_control physically closes and opens fingers
        g_close = await rt.call_tool("gripper_control", {"action": "close", "wait": True})
        assert g_close.ok is True
        assert rt.robot.read_gripper_feedback().open_ratio < 0.25
        g_open = await rt.call_tool("gripper_control", {"action": "open", "wait": True})
        assert g_open.ok is True
        assert rt.robot.read_gripper_feedback().open_ratio > 0.75

        # 7. E-Stop latches & blocks motion until human safety reset
        rt.safety.trigger_estop("test", "MuJoCo E-Stop test")
        assert rt.safety.state == SafetyState.ESTOP_LATCHED
        blocked = await rt.call_tool("arm_control", {"action": "home", "wait": True})
        assert blocked.ok is False

        ok_rst, msg_rst = rt.safety.reset_safety(operator="tester", reason="test_clear")
        assert ok_rst is True, msg_rst
        assert rt.safety.state == SafetyState.SAFE_IDLE

        # 8. Home succeeds cleanly after reset
        res_home = await rt.call_tool("arm_control", {"action": "home", "speed_scale": 0.9, "wait": True})
        assert res_home.ok is True

        # 9. Unified emotion playback (`play_emotion`) streams smoothly over MuJoCo bridge
        res_emo = await rt.call_tool("play_emotion", {"emotion": "happy", "speed": 1.8, "wait": True})
        assert res_emo.ok is True, res_emo.message

        # 10. Verify reserved B601-RS preset slot exists without breaking B601-DM
        from rebot_agent.sim.mujoco_server import SIM_MODEL_PRESETS

        assert "b601_dm" in SIM_MODEL_PRESETS and "b601_rs" in SIM_MODEL_PRESETS
    finally:
        await rt.stop()
        server.stop()


@pytest.mark.asyncio
async def test_mujoco_max_speed_and_all_emotions_no_false_collision_and_real_collision_trips(
    tmp_path: Path,
) -> None:
    """Regression for J3 20.46 Nm startup torque spike at 0.90 rad/s default speed.

    Verifies:
    1. Max-speed (0.90 rad/s) trajectories and `play_emotion(happy)` stay well below 18.0 Nm
       without triggering false `FAULT_STOP` / `RECOVERY_REQUIRED`.
    2. All 8 baked emotions with `apply_friction_lead=True` stay inside `[18,18,18,6.5,6.5,6.5] Nm`.
    3. A genuine rigid obstruction on J3 STILL exceeds 18.0 Nm (collision protection intact).
    """
    pytest.importorskip("mujoco")
    import numpy as np

    from rebot_agent.hardware.kinematics import minimum_jerk_points
    from rebot_agent.sim.mujoco_server import MujocoSimEngine, MujocoSimHttpServer

    # Part 1: Deterministic 500Hz physics check across 0.90 rad/s moves, all 8 emotions & hard collision
    eng = MujocoSimEngine(
        model_variant="b601_dm",
        xml_path=REPO_ROOT / "assets/mujoco/b601_dm_desk.xml",
        root_dir=REPO_ROOT,
    )
    thresholds = np.array([18.0, 18.0, 18.0, 6.5, 6.5, 6.5], dtype=np.float64)
    q_home = np.array([0.0, -0.45, -0.55, 0.20, 0.0, 0.0], dtype=np.float64)
    q_park = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q_desk = np.array([0.0, -1.55, -1.45, 1.47, 0.0, 0.0], dtype=np.float64)
    q_neu = np.array([0.0, -1.1937, -1.7522, 0.1949, -0.018, 0.002], dtype=np.float64)

    for q_start, q_end in ((q_home, q_neu), (q_park, q_neu), (q_desk, q_neu), (q_home, q_desk)):
        eng._apply_reset_on_sim_thread()
        for adr, val in zip(eng._arm_qpos_adr, q_start, strict=True):
            eng._data.qpos[adr] = float(val)
        eng._data.qvel[:] = 0.0
        eng._mj.mj_forward(eng._model, eng._data)
        eng._q_target = q_start.copy()
        eng._q_cmd = q_start.copy()
        eng._qd_cmd = np.zeros(6, dtype=np.float64)
        eng._tau_lpf = np.array([float(eng._data.qfrc_bias[a]) for a in eng._arm_dof_adr], dtype=np.float64)

        traj, _ = minimum_jerk_points(q_start, q_end, max_joint_vel_rad_s=2.20, step_hz=40.0)
        peak = np.zeros(6, dtype=np.float64)
        for pt in traj:
            eng.set_joint_target(pt.tolist(), max_joint_vel_rad_s=2.20 * 1.15)
            for _ in range(12):
                eng._step_physics_on_sim_thread(1)
                peak = np.maximum(peak, np.abs(eng._tau_lpf))
        assert float(peak[2]) < 12.0, f"J3 startup torque spike too high: {peak}"
        assert bool(np.all(peak < thresholds)), f"Unexpected collision torque threshold breach: {peak}"

    # All 8 baked emotions with default friction lead enabled
    emo_dir = str(REPO_ROOT / "skills/builtin/b601-emotion")
    if emo_dir not in sys.path:
        sys.path.insert(0, emo_dir)
    import player as emotion_player

    bank = emotion_player.load_baked_bank("dm")
    for emo_name in bank.clips:
        eng._apply_reset_on_sim_thread()
        for adr, val in zip(eng._arm_qpos_adr, q_neu, strict=True):
            eng._data.qpos[adr] = float(val)
        eng._data.qvel[:] = 0.0
        eng._mj.mj_forward(eng._model, eng._data)
        eng._q_target = q_neu.copy()
        eng._q_cmd = q_neu.copy()
        eng._qd_cmd = np.zeros(6, dtype=np.float64)
        eng._tau_lpf = np.array([float(eng._data.qfrc_bias[a]) for a in eng._arm_dof_adr], dtype=np.float64)

        motion = bank.motions[emo_name]
        peak = np.zeros(6, dtype=np.float64)
        for fdeg, ldir in zip(motion.active_frames_deg, motion.active_lead, strict=True):
            q_rad, g_ratio = emotion_player.lerobot_frame_to_motor_rad(
                fdeg,
                "dm",
                face_deg=0.0,
                lead_direction=ldir,
                band_deg_arr=bank.identified_band_deg,
                apply_lead=True,
            )
            eng.stream_joint_target(q_rad, gripper_open_ratio=g_ratio)
            for _ in range(17):
                eng._step_physics_on_sim_thread(1)
                peak = np.maximum(peak, np.abs(eng._tau_lpf))
        assert bool(np.all(peak < thresholds)), f"Emotion '{emo_name}' breached collision thresholds: {peak}"

    # Rigid obstruction on J3 must still reliably exceed 18.0 Nm!
    eng._apply_reset_on_sim_thread()
    eng.set_joint_target(q_neu.tolist(), max_joint_vel_rad_s=0.90)
    peak_blocked_j3 = 0.0
    for _ in range(250):
        eng._data.qpos[eng._arm_qpos_adr[2]] = float(q_home[2])
        eng._data.qvel[eng._arm_dof_adr[2]] = 0.0
        eng._step_physics_on_sim_thread(1)
        peak_blocked_j3 = max(peak_blocked_j3, abs(float(eng._tau_lpf[2])))
    assert peak_blocked_j3 > 18.0, f"Blocked J3 collision failed to trip threshold ({peak_blocked_j3:.2f} Nm)"

    # Part 2: Live end-to-end SafetySupervisor + RobotRuntime at max 2.20 rad/s speed running happy
    # plus persistence reload verification above 1.00 rad/s!
    eng._apply_reset_on_sim_thread()
    server = MujocoSimHttpServer(eng, host="127.0.0.1", port=0)
    sim_url = server.start_background()
    cfg = load_config("configs/sim_mujoco_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "mj_spd.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.hardware.transport["sim_server_url"] = sim_url

    rt = RobotRuntime(config=cfg, root_dir=REPO_ROOT)
    try:
        await rt.start()
        scfg0 = rt.robot.get_motion_speed_config()
        assert scfg0["max_safe_joint_velocity_rad_s"] == pytest.approx(2.20, abs=1e-3)
        res_hi = rt.robot.set_motion_speed_config(default_joint_velocity_rad_s=3.50)
        assert res_hi["ok"] is True
        assert res_hi["speed_config"]["default_joint_velocity_rad_s"] == pytest.approx(2.20, abs=1e-3)

        res_happy = await rt.call_tool("play_emotion", {"emotion": "happy", "speed": 1.6, "wait": True})
        assert res_happy.ok is True, f"happy failed at 2.20 rad/s: {res_happy.message}"
        assert rt.safety.state == SafetyState.SAFE_IDLE

        # Persist a high speed (> 1.00 rad/s) and verify a fresh adapter reloads it cleanly
        res_persist = rt.robot.set_motion_speed_config(default_joint_velocity_rad_s=1.85)
        assert res_persist["speed_config"]["default_joint_velocity_rad_s"] == pytest.approx(1.85, abs=1e-3)
        from rebot_agent.hardware.mujoco_b601 import MujocoB601Adapter

        cfg_reload = load_config("configs/sim_mujoco_b601_dm.yaml", root_dir=REPO_ROOT)
        cfg_reload.system.data_dir = str(tmp_path / "data")
        adapter_reload = MujocoB601Adapter(cfg_reload, root_dir=REPO_ROOT)
        assert adapter_reload.get_motion_speed_config()["default_joint_velocity_rad_s"] == pytest.approx(
            1.85, abs=1e-3
        )
    finally:
        await rt.stop()
        server.stop()


def test_mujoco_isolated_egl_render_subprocess_and_v2_bracket_mesh() -> None:
    """Verify isolated spawn EGL render subprocess avoids 503 GLX/EGL conflicts & loads bracket v2.0."""
    pytest.importorskip("mujoco")
    import httpx
    import mujoco

    from rebot_agent.sim.mujoco_server import MujocoSimEngine, MujocoSimHttpServer

    eng = MujocoSimEngine(
        model_variant="b601_dm",
        xml_path=REPO_ROOT / "assets/mujoco/b601_dm_desk.xml",
        root_dir=REPO_ROOT,
        use_render_subprocess=True,
    )
    # Confirm real 332000147 v2.0 wrist camera bracket mesh is compiled into the scene
    mesh_id = mujoco.mj_name2id(eng._model, mujoco.mjtObj.mjOBJ_MESH, "wrist_camera_bracket_v2_mesh")
    assert mesh_id >= 0

    srv = MujocoSimHttpServer(eng, host="127.0.0.1", port=0)
    url = srv.start_background()
    try:
        with httpx.Client(base_url=url, timeout=10.0) as client:
            for cam in ("wrist_rgb", "overhead_rgb", "third_person"):
                resp = client.get(f"/api/sim/camera/frame?camera={cam}&width=640&height=480&quality=85")
                assert resp.status_code == 200, f"{cam} returned {resp.status_code}: {resp.text}"
                assert len(resp.content) > 4000
    finally:
        srv.stop()


@pytest.mark.asyncio
async def test_mujoco_kinesthetic_drag_mode_and_teach_skill_replay(tmp_path: Path) -> None:
    """Verify free drag_mode (enter/drag/pause/resume/payload/exit) & teach_skill + replay in MuJoCo."""
    pytest.importorskip("mujoco")
    import asyncio

    import httpx

    from rebot_agent.sim.mujoco_server import MujocoSimEngine, MujocoSimHttpServer

    engine = MujocoSimEngine(
        model_variant="b601_dm",
        xml_path=REPO_ROOT / "assets/mujoco/b601_dm_desk.xml",
        root_dir=REPO_ROOT,
    )
    server = MujocoSimHttpServer(engine, host="127.0.0.1", port=0)
    sim_url = server.start_background()

    cfg = load_config("configs/sim_mujoco_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "mj_drag.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.teaching.park_before_teach = False
    cfg.hardware.transport["sim_server_url"] = sim_url

    rt = RobotRuntime(config=cfg, root_dir=REPO_ROOT)
    try:
        await rt.start()
        with httpx.Client(base_url=sim_url, timeout=5.0) as sim_http:
            # 1. Virtual drag is strictly rejected while NOT in gravity-comp mode
            rej = sim_http.post("/api/sim/command/drag", json={"joints_rad": [0.2, -0.5, -0.6, 0.2, 0.0, 0.0]}).json()
            assert rej["ok"] is False

            # 2. Enter unlimited free drag mode
            ent = await rt.call_tool("drag_mode", {"action": "enter", "park_first": False})
            assert ent.ok is True, ent.message
            assert rt.robot.is_gravity_comp_active is True
            assert rt.safety.is_teach_mode is True

            # Autonomous motion MUST stay blocked while dragging
            blocked = await rt.call_tool("arm_control", {"action": "home", "wait": True})
            assert blocked.ok is False

            # Drag via compliant virtual spring moves joints physically & updates telemetry
            drag_q = [0.35, -0.65, -0.95, 0.35, 0.0, 0.0]
            for _ in range(8):
                ok_d = sim_http.post("/api/sim/command/drag", json={"joints_rad": drag_q, "gripper_open_ratio": 0.4}).json()
                assert ok_d["ok"] is True
                await asyncio.sleep(0.08)
            sim_http.post("/api/sim/command/drag_release", json={})
            await asyncio.sleep(0.15)
            q_dragged = rt.robot.read_arm_state().joint_positions_rad
            assert abs(q_dragged[0] - 0.35) < 0.12
            assert abs(q_dragged[2] - (-0.95)) < 0.15

            # Pause locks posture & blocks drag; resume re-enables drag; payload/weigh/release/exit succeed
            p_res = await rt.call_tool("drag_mode", {"action": "pause"})
            assert p_res.ok is True and rt.robot.is_gravity_comp_active is False
            rej_paused = sim_http.post("/api/sim/command/drag", json={"joints_rad": [0.0, -0.5, -0.5, 0.2, 0.0, 0.0]}).json()
            assert rej_paused["ok"] is False

            r_res = await rt.call_tool("drag_mode", {"action": "resume"})
            assert r_res.ok is True and rt.robot.is_gravity_comp_active is True
            sp_res = await rt.call_tool("drag_mode", {"action": "set_payload", "payload_kg": 0.4})
            assert sp_res.ok is True and rt.robot.gravity_comp_payload_kg > 0.0
            wp_res = await rt.call_tool("drag_mode", {"action": "weigh_payload"})
            assert wp_res.ok is True
            rg_res = await rt.call_tool("drag_mode", {"action": "release_gripper"})
            assert rg_res.ok is True and rt.robot.gravity_comp_payload_kg == 0.0
            ex_res = await rt.call_tool("drag_mode", {"action": "exit"})
            assert ex_res.ok is True and rt.robot.is_gravity_comp_active is False
            assert rt.safety.state == SafetyState.SAFE_IDLE

            # 3. Full teach_skill drag recording -> compile -> replay_learned_skill on live MuJoCo arm
            st_res = await rt.call_tool(
                "teach_skill",
                {"action": "start", "skill_name": "mj-wave-demo", "goal": "MuJoCo 拖拽招手示教"},
            )
            assert st_res.ok is True, st_res.message
            assert rt.robot.is_gravity_comp_active is True

            waypoints = [
                [0.25, -0.55, -0.80, 0.25, 0.0, 0.0],
                [-0.25, -0.55, -0.80, 0.25, 0.0, 0.0],
                [0.0, -0.45, -0.55, 0.20, 0.0, 0.0],
            ]
            for wp in waypoints:
                for _ in range(5):
                    sim_http.post("/api/sim/command/drag", json={"joints_rad": wp})
                    await asyncio.sleep(0.08)
            sim_http.post("/api/sim/command/drag_release", json={})

            fin_res = await rt.call_tool("teach_skill", {"action": "finish"})
            assert fin_res.ok is True, fin_res.message
            assert rt.robot.is_gravity_comp_active is False
            assert rt.safety.state == SafetyState.SAFE_IDLE

            # Replay the compiled MuJoCo learned skill cleanly!
            rep_res = await rt.call_tool(
                "replay_learned_skill",
                {"skill_name": "mj-wave-demo", "speed_scale": 0.9, "wait": True},
            )
            assert rep_res.ok is True, rep_res.message
            # Wait briefly for final deceleration tick to settle SAFE_ACTIVE -> SAFE_IDLE
            for _ in range(25):
                if rt.safety.state == SafetyState.SAFE_IDLE:
                    break
                await asyncio.sleep(0.05)
            assert rt.safety.state == SafetyState.SAFE_IDLE
    finally:
        await rt.stop()
        server.stop()


@pytest.mark.asyncio
async def test_mujoco_profile_isolation_and_honest_ground_truth_gating(tmp_path: Path) -> None:
    """Verify MuJoCo keeps wrist_camera isolated from real-hardware overrides and gates ground-truth poses.

    1. A pre-existing real-hardware `hardware_profile_custom.yaml` lacking `wrist_camera` MUST NOT
       overwrite `configs/sim_mujoco_b601_dm.yaml`'s `wrist_camera` capability or hide `grasp_wrist_rgb`.
    2. Updating MuJoCo peripherals persists to `hardware_profile_mujoco_b601_dm_custom.yaml` without
       touching `hardware_profile_custom.yaml`.
    3. Default `expose_ground_truth_objects: false` prevents `capture_camera_objects()` / `vision_inspect`
       from leaking MuJoCo `mujoco_scene` coordinates or `held_object_hint`, while explicit `true` opts in.
    """
    import yaml

    from rebot_agent.hardware.mujoco_b601 import MujocoB601Adapter

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    real_custom_file = data_dir / "hardware_profile_custom.yaml"
    real_custom_payload = {
        "peripherals": [
            {
                "peripheral_id": "arm",
                "kind": "arm",
                "label": "6-DOF 机械臂本体 (B601-DM)",
                "installed": True,
                "safety_critical": True,
                "capabilities": ["arm", "arm_motion"],
                "sensor_id": "arm_controller",
                "driver": "rebot_b601_dm",
                "auto_probe": False,
                "metadata": {},
            },
            {
                "peripheral_id": "camera",
                "kind": "camera",
                "label": "USB 摄像头",
                "installed": True,
                "safety_critical": False,
                "capabilities": ["camera", "rgb_camera"],
                "sensor_id": "rgbd_camera",
                "driver": "usb_camera",
                "auto_probe": True,
                "metadata": {},
            },
        ]
    }
    real_custom_file.write_text(yaml.safe_dump(real_custom_payload, allow_unicode=True), encoding="utf-8")
    real_before = real_custom_file.read_text(encoding="utf-8")

    cfg = load_config("configs/sim_mujoco_b601_dm.yaml", root_dir=REPO_ROOT)
    assert cfg.hardware.transport.get("expose_ground_truth_objects") is False
    cfg.system.data_dir = str(data_dir)
    cfg.system.sqlite_path = str(data_dir / "mj_honest.db")
    cfg.skills.installed_dir = str(data_dir / "installed")

    rt = RobotRuntime(config=cfg, root_dir=REPO_ROOT)
    assert isinstance(rt.robot, MujocoB601Adapter)

    # 1. Stale real-hardware profile did NOT wipe MuJoCo's wrist_camera; grasp_wrist_rgb stays eligible!
    snap = rt.hardware_profile.snapshot()
    assert "wrist_camera" in snap.installed_capabilities
    grasp_skill = rt.skills.get("manipulation.grasp_wrist_rgb")
    assert grasp_skill is not None
    # Simulate online sensor state so availability evaluates installed+online capabilities
    rt.robot._online = True
    snap_online = rt.hardware_profile.snapshot()
    assert "wrist_camera" in snap_online.available_capabilities
    ev = rt.hardware_profile.evaluate_requirements(grasp_skill.manifest().required_hardware)
    assert ev.satisfied is True, f"grasp_wrist_rgb unexpectedly blocked: {ev.reasons}"

    # 2. Persisting MuJoCo peripheral change writes adapter-scoped file and leaves real custom file untouched
    rt.hardware_profile.set_peripheral_installed("desk_rgbd_camera", True)
    sim_custom_file = data_dir / "hardware_profile_mujoco_b601_dm_custom.yaml"
    assert sim_custom_file.exists()
    assert "adapter: mujoco_b601_dm" in sim_custom_file.read_text(encoding="utf-8")
    assert real_custom_file.read_text(encoding="utf-8") == real_before

    # 3. Default expose_ground_truth_objects=False suppresses mujoco_scene oracle & held_object_hint
    rt.robot._objects = [
        {
            "object_id": "red_cube",
            "category": "block",
            "label": "红色方块",
            "x": 0.34,
            "y": -0.05,
            "z": 0.022,
            "dimensions_m": [0.044, 0.044, 0.044],
            "mass_kg": 0.07,
        }
    ]
    rt.robot._gripper_state["is_holding_detected"] = True
    rt.robot._gripper_state["held_object_hint"] = "red_cube"

    assert rt.robot.capture_camera_objects() == []
    assert rt.robot.read_gripper_feedback().held_object_hint is None
    assert rt.robot.read_gripper_feedback().is_holding_detected is True

    # Explicit opt-in expose_ground_truth_objects=True restores oracle poses & held_object_hint
    rt.robot._config.hardware.transport["expose_ground_truth_objects"] = True
    objs = rt.robot.capture_camera_objects()
    assert len(objs) == 1
    assert objs[0].object_id == "red_cube"
    assert objs[0].source == "mujoco_scene"
    assert rt.robot.read_gripper_feedback().held_object_hint == "red_cube"


@pytest.mark.asyncio
async def test_mujoco_scene_charuco_board_and_simulation_calibration(tmp_path: Path) -> None:
    """MuJoCo desk carries a fixed ChArUco board visible to wrist/overhead cameras and completes
    the full Auto-Capture -> Mono Intrinsics -> Hand-Eye -> Verify -> Activate simulation calibration.
    """
    pytest.importorskip("mujoco")
    import numpy as np

    from rebot_agent.calibration.charuco import detect_charuco_board
    from rebot_agent.calibration.models import CalibrationCaptureRequest, HandEyeMode
    from rebot_agent.sim.mujoco_server import MujocoSimEngine, MujocoSimHttpServer

    engine = MujocoSimEngine(
        model_variant="b601_dm",
        xml_path=REPO_ROOT / "assets/mujoco/b601_dm_desk.xml",
        root_dir=REPO_ROOT,
    )
    # Settle the desk scene and verify the board body exists at the calibration default center (0.32, 0.0)
    engine._apply_reset_on_sim_thread()
    for _ in range(250):
        engine._step_physics_on_sim_thread(1)
    board_bid = engine._mj.mj_name2id(engine._model, engine._mj.mjtObj.mjOBJ_BODY, "charuco_board")
    assert board_bid >= 0
    board_xyz = engine._data.xpos[board_bid]
    assert board_xyz[0] == pytest.approx(0.32, abs=1e-3)
    assert abs(float(board_xyz[1])) < 1e-3

    # Board footprint (x 0.209..0.431, y -0.081..0.081) must stay clear of all free desktop objects
    board_xmin, board_xmax = 0.32 - 0.111, 0.32 + 0.111
    board_ymin, board_ymax = -0.081, 0.081
    object_clearance_radius = {
        "block_1": 0.029,
        "red_cube": 0.032,
        "cup_1": 0.026,
        "pen_1": 0.063,
        "green_cylinder": 0.021,
        "white_box": 0.063,
        "pen_holder": 0.036,
    }
    for name, radius in object_clearance_radius.items():
        bid = engine._mj.mj_name2id(engine._model, engine._mj.mjtObj.mjOBJ_BODY, name)
        assert bid >= 0, f"Missing scene object {name}"
        pos = engine._data.xpos[bid]
        dx = max(board_xmin - float(pos[0]), 0.0, float(pos[0]) - board_xmax)
        dy = max(board_ymin - float(pos[1]), 0.0, float(pos[1]) - board_ymax)
        assert math.hypot(dx, dy) > radius, f"{name} overlaps ChArUco board footprint at {pos}"

    server = MujocoSimHttpServer(engine, host="127.0.0.1", port=0)
    sim_url = server.start_background()
    cfg = load_config("configs/sim_mujoco_b601_dm.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "mj_calib.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.hardware.transport["sim_server_url"] = sim_url
    cfg.hardware.transport["default_camera_source"] = "mujoco_wrist_rgbd"
    cfg.grasp.rgbd.enabled = True
    cfg.grasp.rgbd.camera_peripheral_id = "camera"
    cfg.grasp.rgbd.mount_mode = "eye_in_hand"
    for p in cfg.hardware.peripherals:
        if p.peripheral_id == "camera":
            p.driver = "mujoco_rgbd"
            p.capabilities = ["camera", "rgb_camera", "depth_camera", "wrist_camera"]

    rt = RobotRuntime(config=cfg, root_dir=REPO_ROOT)
    try:
        await rt.start()
        cam_cfg = rt.calibration.camera.config
        assert cam_cfg.source_type == StereoCameraSourceType.MUJOCO_WRIST_RGBD
        assert cam_cfg.camera_mode == CameraMode.MONOCULAR

        # 1. Overhead camera (arm at home) detects the simulated board unobstructed
        rt.calibration.update_camera_config({"source_type": StereoCameraSourceType.MUJOCO_OVERHEAD.value})
        overhead_frame, _, _ = rt.calibration.camera.capture_frames()
        det_overhead = detect_charuco_board(
            overhead_frame,
            squares_x=7,
            squares_y=5,
            square_size_m=0.030,
            marker_size_m=0.022,
            aruco_dict=cam_cfg.aruco_dict,
            min_corners=cam_cfg.min_charuco_corners,
        )
        assert det_overhead.valid is True, f"overhead_rgb failed to detect ChArUco board: {det_overhead}"
        assert det_overhead.corners_count >= 10
        rt.calibration.update_camera_config({"source_type": StereoCameraSourceType.MUJOCO_WRIST_RGBD.value})

        # 2. Wrist camera at look_desk also clearly detects the simulated board
        res_desk = await rt.call_tool("arm_control", {"action": "look_desk", "speed_scale": 0.8, "wait": True})
        assert res_desk.ok is True, res_desk.message
        wrist_frame, _, _ = rt.calibration.camera.capture_frames()
        det_wrist = detect_charuco_board(
            wrist_frame,
            squares_x=7,
            squares_y=5,
            square_size_m=0.030,
            marker_size_m=0.022,
            aruco_dict=cam_cfg.aruco_dict,
            min_corners=cam_cfg.min_charuco_corners,
        )
        assert det_wrist.valid is True, f"wrist_rgb failed to detect ChArUco board: {det_wrist}"
        assert det_wrist.corners_count >= 8

        # 2. Default capture request targets the simulated board center (0.32, 0.0)
        req = CalibrationCaptureRequest(
            num_samples=6,
            hand_eye_mode=HandEyeMode.EYE_IN_HAND,
            settle_wait_sec=0.01,
            speed_scale=0.8,
        )
        assert req.board_center_x_m == pytest.approx(0.32, abs=1e-6)
        assert req.board_center_y_m == pytest.approx(0.0, abs=1e-6)

        await rt.calibration.start_auto_capture(req)
        sess = await rt.calibration.wait_for_capture(timeout=120.0)
        assert sess.status == "ready", sess.message
        assert len(sess.samples) == 6
        assert all(s.left_corners_found for s in sess.samples)
        assert min(s.left_corners_count for s in sess.samples) >= 8

        # 3. Mono intrinsics recover MuJoCo pinhole fy (≈552 px at 640x480, fovy 47°)
        mono = await rt.calibration.run_monocular_calibration(sess.session_id)
        assert mono["mono_left"]["passed"] is True
        assert 480.0 < mono["mono_left"]["fx"] < 630.0
        assert mono["mono_left"]["reprojection_error_px"] < 1.0

        # 4. Hand-eye recovers the MuJoCo analytical T_ee_cam (≈ [-0.106, 0.0, 0.097] m)
        he = await rt.calibration.run_hand_eye_calibration(sess.session_id, method="PARK")
        assert he["hand_eye"]["passed"] is True
        assert he["hand_eye"]["translation_consistency_mm"] < 3.0
        assert he["hand_eye"]["rotation_consistency_deg"] < 1.0
        tx, ty, tz = he["hand_eye"]["translation_m"]
        trans_err_mm = math.sqrt((tx + 0.106) ** 2 + ty ** 2 + (tz - 0.097) ** 2) * 1000.0
        assert trans_err_mm < 10.0, f"Recovered T_ee_cam translation error too large: {trans_err_mm:.2f}mm"

        # 5. Verification passes & activation persists a real ChArUco bundle (not nominal CAD)
        ver = await rt.calibration.run_verification(sess.session_id)
        assert ver["verification"]["passed"] is True
        act = await rt.calibration.activate_calibration(
            sess.session_id, version_override="sim-mujoco-charuco-v1.0", notes="MuJoCo simulation calibration"
        )
        assert act["ok"] is True
        assert rt.calibration.status_summary()["is_calibrated"] is True
        assert rt.world.calibration.version == "sim-mujoco-charuco-v1.0"
        assert rt.world.calibration.calibration_source == "charuco_calibrated"
        assert np.array(rt.world.calibration.hand_eye_matrix_4x4).shape == (4, 4)
    finally:
        await rt.stop()
        server.stop()


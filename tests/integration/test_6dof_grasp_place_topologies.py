"""Integration tests for 6-DoF grasp/place across camera topologies, WorldState T_ee_obj caching,
MCP tool contracts, and complex MuJoCo 6-DoF scene validation.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rebot_agent.core.config import ArmLimitsConfig, load_config
from rebot_agent.hardware.cameras import MockDepthCameraAdapter
from rebot_agent.hardware.mock_robot import _SimObject
from rebot_agent.robot_runtime.runtime import RobotRuntime

ROOT = Path(__file__).resolve().parents[2]


async def _make_runtime_for_preset(tmp_path: Path, preset_id: str) -> RobotRuntime:
    cfg = load_config("configs/sim_mujoco_b601_dm.yaml", root_dir=ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.mcp.token_store_file = str(tmp_path / "data" / "mcp_tokens.yaml")
    cfg.hardware.adapter = "mock"
    cfg.hardware.arm_limits = ArmLimitsConfig()
    cfg.vision.fastsam_auto_download = False
    cfg.calibration.allow_nominal_extrinsics = True
    cfg.calibration.valid = True
    rt = RobotRuntime(cfg, root_dir=ROOT)
    await rt.start()
    rt.hardware_profile.apply_camera_topology_preset(preset_id)

    # Register valid calibrations matching each installed camera in this preset
    snap = rt.hardware_profile.snapshot()
    topo = snap.camera_topology
    assert topo is not None
    for cam in topo.cameras:
        mat = (
            MockDepthCameraAdapter.DEFAULT_T_EE_CAM.tolist()
            if cam.mount_mode == "eye_in_hand"
            else MockDepthCameraAdapter.DEFAULT_T_BASE_CAM.tolist()
        )
        rt.world.set_calibration(
            camera_id=cam.camera_id,
            hand_eye_mode=cam.mount_mode,
            hand_eye_matrix_4x4=mat,
            valid=True,
            version=f"cal-{cam.camera_id}",
            calibration_source="charuco_calibrated",
        )
    if hasattr(rt.robot, "inject_calibration_version"):
        rt.robot.inject_calibration_version(rt.world.calibration.version)
    rt.hardware_profile.refresh_world_snapshot()
    return rt


@pytest.mark.parametrize(
    ("preset_id", "expected_6dof"),
    [
        ("dual_rgbd", "available"),
        ("wrist_rgbd_plus_global_rgb", "available"),
        ("wrist_rgb_plus_global_rgbd", "available"),
        ("wrist_rgbd_only", "available"),
        ("global_rgbd_only", "available"),
        ("wrist_rgb_plus_global_rgb", "unsupported"),
        ("wrist_rgb_only", "unsupported"),
        ("no_camera", "unsupported"),
    ],
)
async def test_camera_topology_6dof_capability_matrix(tmp_path: Path, preset_id: str, expected_6dof: str):
    rt = await _make_runtime_for_preset(tmp_path, preset_id)
    try:
        snap = rt.hardware_profile.snapshot()
        assert snap.camera_topology is not None
        cap = snap.camera_topology.task_capabilities.get("grasp_place_6dof")
        assert cap is not None
        assert cap.status == expected_6dof
    finally:
        await rt.stop()


async def test_pure_rgb_topology_honestly_rejects_explicit_6dof_grasp_and_place(tmp_path: Path):
    rt = await _make_runtime_for_preset(tmp_path, "wrist_rgb_plus_global_rgb")
    try:
        res_g = await rt.tool_runtime.invoke(
            "grasp_object",
            {"target_query": "黄色水杯", "grasp_mode": "side", "dry_run": True},
            wait=True,
        )
        assert not res_g.ok
        assert "RGB-D" in res_g.message

        res_p = await rt.tool_runtime.invoke(
            "place_object",
            {
                "target_pose_base": {"x": 0.30, "y": 0.0, "z": 0.05},
                "placement_mode": "align_surface",
                "surface_normal_base": [-0.42, 0.0, 0.907],
                "dry_run": True,
            },
            wait=True,
        )
        assert not res_p.ok
        assert "RGB-D" in res_p.message
    finally:
        await rt.stop()


async def test_dual_rgbd_end_to_end_side_grasp_and_coupled_6dof_place(tmp_path: Path):
    rt = await _make_runtime_for_preset(tmp_path, "dual_rgbd")
    try:
        rt.robot._objects = {
            "cup_1": _SimObject(
                object_id="cup_1",
                category="cup",
                label="黄色水杯",
                x=0.33,
                y=0.05,
                z=0.040,
                dimensions_m=[0.052, 0.052, 0.080],
                mass_kg=0.14,
            ),
            "white_box": _SimObject(
                object_id="white_box",
                category="box",
                label="白色盒子",
                x=0.26,
                y=-0.08,
                z=0.016,
                dimensions_m=[0.090, 0.090, 0.032],
                mass_kg=0.45,
            ),
        }
        rt.robot._ee_pos = [0.24, 0.0, 0.34]
        rt.robot._ee_rpy = [0.0, math.pi / 2.0, 0.0]

        # 1. Pre-localize with 6-DoF candidates & surface normal
        loc = await rt.tool_runtime.invoke(
            "vision_localize_rgbd",
            {
                "target_query": "黄色水杯",
                "estimate_6dof_grasps": True,
                "grasp_mode": "side",
                "estimate_surface_normal": True,
                "save_annotated": True,
            },
        )
        assert loc.ok, loc.message
        assert loc.data["surface_frame_3d"] is not None
        assert loc.data["object_frame_base_4x4"] is not None
        assert len(loc.data["grasp_candidates_6d"]) >= 1
        assert loc.data["grasp_candidates_6d"][0]["pitch_deg"] <= 35.0

        # 2. Execute 6-DoF side grasp -> caches HeldObjectFrame (T_ee_obj)
        grasp_res = await rt.tool_runtime.invoke(
            "grasp_object",
            {
                "target_query": "黄色水杯",
                "object_id": "cup_1",
                "grasp_mode": "side",
                "post_action": "hold",
            },
            wait=True,
            auto_confirm=True,
        )
        assert grasp_res.ok and grasp_res.status == "success", f"{grasp_res.status}: {grasp_res.message}"
        assert grasp_res.data["is_6dof_grasp"] is True
        assert grasp_res.data["grasp_pitch_deg"] <= 35.0
        assert grasp_res.data["held_object_frame"] is not None
        assert rt.world.get_held_object_frame() is not None

        # 3. Execute coupled placement onto a 22-deg tilted surface using auto-cached T_ee_obj
        tilt = math.radians(22.0)
        place_res = await rt.tool_runtime.invoke(
            "place_object",
            {
                "target_pose_base": {
                    "x": 0.28,
                    "y": -0.06,
                    "z": 0.04,
                    "calibration_version": "cal-desk_rgbd_camera",
                },
                "placement_mode": "align_surface",
                "surface_normal_base": [-math.sin(tilt), 0.0, math.cos(tilt)],
                "post_action": "retract",
            },
            wait=True,
            auto_confirm=True,
        )
        assert place_res.ok and place_res.status == "success", f"{place_res.status}: {place_res.message}"
        assert place_res.data["is_6dof_place"] is True
        assert place_res.data["used_t_ee_obj"] is True
        assert place_res.data["released"] is True
        # Cached T_ee_obj MUST be cleared after release (Hard Invariant #3 hygiene)
        assert rt.world.get_held_object_frame() is None
    finally:
        await rt.stop()


def test_mujoco_complex_6dof_scene_loads_and_settles_cleanly():
    mujoco = pytest.importorskip("mujoco")
    xml_path = ROOT / "assets/mujoco/b601_dm_complex_6dof.xml"
    assert xml_path.is_file()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    # Verify both oblique global camera & wrist camera exist
    cam_names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)}
    assert "wrist_rgb" in cam_names
    assert "overhead_rgb" in cam_names
    # Step 400 physics steps (0.8s) and verify zero NaNs & all complex 6-DoF props settle stably
    for _ in range(400):
        mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all()
    assert np.isfinite(data.qvel).all()
    for body_name in ("shelf_block", "tall_cup", "tilted_ramp", "tilted_holder", "slender_tube"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        assert bid >= 0, f"Missing body {body_name}"
        assert data.xpos[bid][2] >= -0.01, f"{body_name} fell through desk: z={data.xpos[bid][2]}"

    # Verify real B601-DM 6-DoF IK + collision & placement planners succeed on all 4 complex props!
    urdf_dm = ROOT / "third_party/reBotArm_control_py/urdf/DM/urdf/ReBot_Arm_DM.urdf"
    if urdf_dm.is_file():
        from rebot_agent.hardware.kinematics import B601Kinematics
        from rebot_agent.manipulation.grasp_6d import compute_t_ee_obj, rank_and_filter_6d_grasps
        from rebot_agent.manipulation.models import HeldObjectFrame, SurfaceFrame3D
        from rebot_agent.manipulation.place_6d import make_coupled_place_checker, plan_6dof_placement
        from rebot_agent.manipulation.scene_3d import Scene3DModel
        from rebot_agent.world.models import Pose3D, _rpy_to_rotmat

        kin = B601Kinematics(urdf_dm, ee_frame="end_link", dof=6, root_dir=ROOT)
        q_home = [0.0, -0.45, -0.55, 0.20, 0.0, 0.0]
        q_min = [-2.80, -3.14, -3.14, -1.52, -1.57, -3.14]
        q_max = [2.80, 0.0, 0.0, 1.57, 1.57, 3.14]

        def _real_b601_ik(p: Pose3D) -> tuple[bool, list[float], float]:
            ok, q, _err, qual = kin.ik_with_quality(
                [p.x, p.y, p.z], [p.roll, p.pitch, p.yaw], q_home,
                require_orientation=True, joint_min=q_min, joint_max=q_max,
            )
            return ok, q, qual

        # A. Under-shelf `shelf_block` -> coupled with 25-deg `tilted_ramp` placement!
        #    Real B601 IK + coupled checker picks an under-shelf side/oblique grasp whose coupled
        #    `align_surface` placement onto the 25-deg ramp is also 6-DoF IK reachable!
        sb_pos = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "shelf_block")].copy()
        ramp_pos = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tilted_ramp")].copy()
        tilt = math.radians(25.0)
        n_ramp = [math.sin(tilt), 0.0, math.cos(tilt)]
        sx, sy = np.meshgrid(np.linspace(0.335, 0.465, 14), np.linspace(0.08, 0.26, 14))
        shelf_env = np.column_stack([sx.ravel(), sy.ravel(), np.full(sx.size, 0.115)])
        t_sb = np.eye(4, dtype=np.float64)
        t_sb[:3, 3] = [sb_pos[0], sb_pos[1], 0.0]
        sb_scene = Scene3DModel(
            pts_obj=np.array([[sb_pos[0], sb_pos[1], 0.048], [sb_pos[0], sb_pos[1] - 0.02, 0.024], [sb_pos[0], sb_pos[1] + 0.02, 0.024]]),
            normals_obj=np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0]]),
            pts_env=shelf_env,
            t_base_obj=t_sb,
            centroid_base_m=np.array([sb_pos[0], sb_pos[1], 0.024]),
            dimensions_m=[0.040, 0.040, 0.048],
            symmetry="axial_90",
            surface_frame=SurfaceFrame3D(center_base_m=[float(sb_pos[0]), float(sb_pos[1]), 0.048]),
            bottom_z_m=0.0,
            top_z_m=0.048,
        )
        coupled_ramp_checker = make_coupled_place_checker(
            {
                "x": float(ramp_pos[0]),
                "y": float(ramp_pos[1]),
                "z": float(ramp_pos[2]) + 0.008,
                "placement_mode": "align_surface",
                "surface_normal_base": n_ramp,
            },
            object_dimensions_m=sb_scene.dimensions_m,
            symmetry=sb_scene.symmetry,
            solve_ik_fn=_real_b601_ik,
            wrist_camera_mounted=True,
        )
        best_sb, _, diag_sb = rank_and_filter_6d_grasps(
            sb_scene,
            grasp_mode="auto",
            wrist_camera_mounted=True,
            solve_ik_fn=_real_b601_ik,
            coupled_place_check_fn=coupled_ramp_checker,
            top_k_ik=24,
        )
        assert best_sb is not None, f"B601 failed coupled under-shelf 6-DoF grasp: {diag_sb}"
        assert best_sb.pitch_deg <= 60.0 and best_sb.wrist_camera_up

        # B. 25-deg `tilted_ramp` `align_surface` placement with real B601 IK!
        p_gr = np.array([best_sb.pose_base["x"], best_sb.pose_base["y"], best_sb.pose_base["z"]])
        r_gr = _rpy_to_rotmat(best_sb.pose_base["roll"], best_sb.pose_base["pitch"], best_sb.pose_base["yaw"])
        held_sb = HeldObjectFrame(
            t_ee_obj_4x4=compute_t_ee_obj(p_gr, r_gr, t_sb).tolist(),
            object_dimensions_m=[0.040, 0.040, 0.048],
            symmetry="axial_90",
            grasp_offset_from_bottom_m=float(p_gr[2]),
        )
        plan_ramp, err_ramp = plan_6dof_placement(
            placement_mode="align_surface",
            surface_pose=Pose3D(x=float(ramp_pos[0]), y=float(ramp_pos[1]), z=float(ramp_pos[2]) + 0.008),
            held_object=held_sb,
            surface_normal_override=n_ramp,
            wrist_camera_mounted=True,
            solve_ik_fn=_real_b601_ik,
        )
        assert plan_ramp is not None, f"B601 failed 25-deg tilted ramp align_surface: {err_ramp}"
        assert plan_ramp.used_t_ee_obj is True

        # C. 25-deg `tilted_holder` `insert_along_axis` with real B601 IK!
        th_pos = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tilted_holder")].copy()
        ins_axis = [-math.sin(tilt), 0.0, -math.cos(tilt)]
        rim_pos = th_pos - 0.050 * np.asarray(ins_axis)
        plan_th, err_th = plan_6dof_placement(
            placement_mode="insert_along_axis",
            surface_pose=Pose3D(x=float(rim_pos[0]), y=float(rim_pos[1]), z=float(rim_pos[2])),
            insertion_axis_override=ins_axis,
            object_length_m=0.11,
            upright_lower_overhang_m=0.070,
            insert_depth_m=0.025,
            approach_distance_m=0.06,
            wrist_camera_mounted=True,
            solve_ik_fn=_real_b601_ik,
        )
        assert plan_th is not None, f"B601 failed 25-deg tilted holder insert_along_axis: {err_th}"


def test_sim_mujoco_cli_accepts_scene_xml_and_config_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from rebot_agent import main as main_mod
    from rebot_agent.sim import mujoco_server

    captured: list[dict[str, object]] = []

    def _fake_run(**kwargs: object) -> int:
        captured.append(dict(kwargs))
        return 0

    monkeypatch.setattr(mujoco_server, "run_mujoco_sim_cli", _fake_run)
    monkeypatch.chdir(ROOT)

    for argv, expected_xml in (
        (
            ["rebot-agent", "sim-mujoco", "--scene", "assets/mujoco/b601_dm_complex_6dof.xml"],
            "assets/mujoco/b601_dm_complex_6dof.xml",
        ),
        (
            ["rebot-agent", "sim-mujoco", "--xml", "assets/mujoco/b601_dm_complex_6dof.xml"],
            "assets/mujoco/b601_dm_complex_6dof.xml",
        ),
        (
            ["rebot-agent", "sim-mujoco", "--config", "configs/sim_mujoco_b601_dm_6dof.yaml"],
            "assets/mujoco/b601_dm_complex_6dof.xml",
        ),
    ):
        captured.clear()
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exc_info:
            main_mod.cli()
        assert exc_info.value.code == 0
        assert len(captured) == 1
        assert captured[0]["xml_path"] == expected_xml


@pytest.mark.asyncio
async def test_sim_mujoco_6dof_config_profile_exposes_dual_rgbd_and_6dof(tmp_path: Path) -> None:
    cfg = load_config("configs/sim_mujoco_b601_dm_6dof.yaml", root_dir=ROOT)
    assert cfg.hardware.transport["mujoco_xml_path"] == "assets/mujoco/b601_dm_complex_6dof.xml"
    assert cfg.grasp.rgbd.enabled is True
    assert cfg.grasp.rgbd.enable_6dof is True
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.mcp.token_store_file = str(tmp_path / "data" / "mcp_tokens.yaml")
    cfg.hardware.adapter = "mock"
    cfg.hardware.arm_limits = ArmLimitsConfig()
    cfg.vision.fastsam_auto_download = False

    rt = RobotRuntime(cfg, root_dir=ROOT)
    await rt.start()
    try:
        for cam_id, mode, mat in (
            ("camera", "eye_in_hand", MockDepthCameraAdapter.DEFAULT_T_EE_CAM.tolist()),
            ("desk_rgbd_camera", "eye_to_hand", MockDepthCameraAdapter.DEFAULT_T_BASE_CAM.tolist()),
        ):
            rt.world.set_calibration(
                camera_id=cam_id,
                hand_eye_mode=mode,
                hand_eye_matrix_4x4=mat,
                valid=True,
                version=f"cal-6dof-cfg-{cam_id}",
                calibration_source="charuco_sim",
            )
        snap = rt.hardware_profile.snapshot()
        assert snap.camera_topology is not None
        assert snap.camera_topology.topology_id == "dual_rgbd"
        assert snap.camera_topology.task_capabilities["grasp_place_6dof"].status == "available"
    finally:
        await rt.stop()


def test_mujoco_sim_engine_discovers_6dof_and_custom_freejoint_objects(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    from rebot_agent.sim.mujoco_server import MujocoSimEngine

    # 1. Complex 6-DoF scene: manipulable free-joint props registered, static fixtures excluded, RGB-D renders OK
    engine = MujocoSimEngine(
        model_variant="b601_dm",
        xml_path=ROOT / "assets/mujoco/b601_dm_complex_6dof.xml",
        root_dir=ROOT,
    )
    engine.start_background()
    try:
        snap = engine.get_state_snapshot()
        obj_ids = {item["object_id"] for item in snap["objects"]}
        assert {"shelf_block", "tall_cup", "slender_tube"}.issubset(obj_ids)
        for static_fixture in ("desk_shelf", "tilted_ramp", "tilted_holder", "office_desk"):
            assert static_fixture not in obj_ids
            assert static_fixture not in engine._object_body_ids

        for cam in ("overhead_rgb", "wrist_rgb"):
            jpeg, depth_png, meta = engine.render_camera_rgbd(cam, width=320, height=240)
            assert jpeg and len(jpeg) > 500, f"Empty RGB for {cam}: {meta}"
            assert depth_png and len(depth_png) > 200, f"Empty depth for {cam}: {meta}"
            assert "t_base_cam_4x4" in meta
    finally:
        engine.stop()

    # 2. Arbitrary unlisted `<freejoint>` body in a custom MJCF XML is auto-discovered for gripper holding checks
    base_xml = (ROOT / "assets/mujoco/b601_dm_complex_6dof.xml").read_text(encoding="utf-8")
    custom_body = (
        '\n    <body name="custom_widget_xyz" pos="0.28 0.05 0.025">\n'
        '      <freejoint name="custom_widget_xyz_joint"/>\n'
        '      <geom name="custom_widget_col" class="collision" type="box" size="0.018 0.018 0.025" mass="0.06"/>\n'
        "    </body>\n"
    )
    patched_xml = base_xml.replace(
        'meshdir="../../third_party/reBotArm_control_py/urdf/DM/meshes"',
        f'meshdir="{(ROOT / "third_party/reBotArm_control_py/urdf/DM/meshes").resolve()}"',
    ).replace(
        'texturedir="../../assets/mujoco/textures"',
        f'texturedir="{(ROOT / "assets/mujoco/textures").resolve()}"',
    ).replace(
        'file="../../../../../assets/mujoco/meshes/wrist_camera_bracket_v2.stl"',
        f'file="{(ROOT / "assets/mujoco/meshes/wrist_camera_bracket_v2.stl").resolve()}"',
    ).replace(
        '    <body name="shelf_block"',
        custom_body + '    <body name="shelf_block"',
    )
    custom_xml_path = tmp_path / "custom_scene.xml"
    custom_xml_path.write_text(patched_xml, encoding="utf-8")

    custom_engine = MujocoSimEngine(model_variant="b601_dm", xml_path=custom_xml_path, root_dir=ROOT)
    try:
        custom_ids = {item["object_id"] for item in custom_engine.get_state_snapshot()["objects"]}
        assert "custom_widget_xyz" in custom_ids
        assert "custom_widget_xyz" in custom_engine._object_body_ids
        assert custom_engine._object_meta["custom_widget_xyz"]["dimensions_m"] == [0.036, 0.036, 0.05]
    finally:
        custom_engine.stop()


@pytest.mark.asyncio
async def test_sim_zero_calibration_preset_isolates_real_hardware_and_supports_cli_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify:
    1. `configs/sim_mujoco_b601_dm_6dof.yaml` boots zero-calibration with BOTH wrist & global cameras valid
       even BEFORE `sim-mujoco` connects AND ignores leftover real-hardware `data/calibrations/active/*.json`.
    2. `export_mujoco_scene_calibration` generates a valid YAML that works via `load_config(..., calibration_path=...)`
       and `REBOT_CALIBRATION_PATH`, overriding persisted simulation bundles cleanly.
    """
    pytest.importorskip("mujoco")
    from rebot_agent.calibration.models import (
        CalibrationBundle,
        CameraMode,
        HandEyeMode,
        StereoCameraSourceType,
    )
    from rebot_agent.calibration.storage import CalibrationStorage
    from rebot_agent.sim.mujoco_server import export_mujoco_scene_calibration

    # 1. Plant a REAL-HARDWARE (is_simulation=False) persisted bundle in BOTH data/calibrations and
    #    data/calibrations_mujoco_b601_dm to prove defense-in-depth isolation!
    fake_real_bundle = CalibrationBundle(
        calibration_version="real-usb-should-not-leak",
        session_id="sess-real",
        camera_id="desk_rgbd_camera",
        camera_mode=CameraMode.MONOCULAR,
        source_type=StereoCameraSourceType.USB_MONO,
        is_simulation=False,
        hand_eye_mode=HandEyeMode.EYE_TO_HAND,
        is_calibrated=True,
    )
    for sub in ("calibrations", "calibrations_mujoco_b601_dm"):
        CalibrationStorage(tmp_path / "data" / sub).save_active_bundle(fake_real_bundle)

    # 2. Boot 6-DoF MuJoCo config WITHOUT manual calibration (and even with sim server offline!)
    cfg = load_config("configs/sim_mujoco_b601_dm_6dof.yaml", root_dir=ROOT)
    assert cfg.calibration.allow_nominal_extrinsics is True
    assert "camera" in cfg.calibration.per_camera and "desk_rgbd_camera" in cfg.calibration.per_camera
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.mcp.token_store_file = str(tmp_path / "data" / "mcp_tokens.yaml")
    cfg.hardware.transport["sim_server_url"] = "http://127.0.0.1:1"  # offline sim server
    cfg.vision.fastsam_auto_download = False

    rt = RobotRuntime(cfg, root_dir=ROOT)
    await rt.start()
    try:
        # Must isolate MuJoCo calibration storage away from real-hardware `data/calibrations/`
        assert rt.calibration._storage.root_dir.name == "calibrations_mujoco_b601_dm"

        cal_w = rt.world.get_calibration(camera_id="camera", mount_mode="eye_in_hand")
        cal_g = rt.world.get_calibration(camera_id="desk_rgbd_camera", mount_mode="eye_to_hand")
        assert cal_w.valid is True and cal_w.calibration_source == "nominal_cad"
        assert cal_g.valid is True and cal_g.calibration_source == "nominal_cad"
        assert cal_g.version != "real-usb-should-not-leak"
        assert cal_w.translation_m == pytest.approx([-0.107, 0.0, 0.096], abs=1e-4)
        assert cal_g.translation_m == pytest.approx([0.78, 0.0, 0.54], abs=1e-4)
        assert cal_w.intrinsics_k is not None and cal_w.intrinsics_k[0][0] == pytest.approx(551.9622, abs=0.1)
        assert cal_g.intrinsics_k is not None and cal_g.intrinsics_k[0][0] == pytest.approx(471.0265, abs=0.1)

        snap = rt.hardware_profile.snapshot()
        assert snap.camera_topology is not None
        assert snap.camera_topology.topology_id == "dual_rgbd"
        assert all(c.calibration_valid for c in snap.camera_topology.cameras)
    finally:
        await rt.stop()

    # 3. Export fresh calibration YAML from MJCF & connect to a live headless MuJoCo 6-DoF server
    #    via `REBOT_CALIBRATION_PATH` (same path as CLI `--calibration`), proving:
    #    - persisted old sim bundles are overridden cleanly,
    #    - zero manual calibration needed: `dual_rgbd` + `grasp_place_6dof` are immediately `available`!
    from rebot_agent.sim.mujoco_server import MujocoSimEngine, MujocoSimHttpServer

    exported = export_mujoco_scene_calibration(
        output_path=tmp_path / "exported_sim_calib.yaml",
        xml_path=ROOT / "assets/mujoco/b601_dm_complex_6dof.xml",
        root_dir=ROOT,
    )
    assert exported.is_file()

    # Plant a persisted SIM bundle to prove explicit `--calibration` overrides persisted disk bundles!
    old_sim_bundle = CalibrationBundle(
        calibration_version="old-sim-bundle",
        session_id="sess-old-sim",
        camera_id="desk_rgbd_camera",
        camera_mode=CameraMode.MONOCULAR,
        source_type=StereoCameraSourceType.MUJOCO_OVERHEAD,
        is_simulation=True,
        hand_eye_mode=HandEyeMode.EYE_TO_HAND,
        is_calibrated=True,
    )
    CalibrationStorage(tmp_path / "data" / "calibrations_mujoco_b601_dm").save_active_bundle(old_sim_bundle)

    engine = MujocoSimEngine(
        model_variant="b601_dm",
        xml_path=ROOT / "assets/mujoco/b601_dm_complex_6dof.xml",
        root_dir=ROOT,
    )
    server = MujocoSimHttpServer(engine, host="127.0.0.1", port=0)
    sim_url = server.start_background()
    try:
        monkeypatch.setenv("REBOT_CALIBRATION_PATH", str(exported))
        cfg2 = load_config("configs/sim_mujoco_b601_dm_6dof.yaml", root_dir=ROOT)
        assert cfg2.calibration.override_persisted is True
        cfg2.system.data_dir = str(tmp_path / "data")
        cfg2.system.sqlite_path = str(tmp_path / "data" / "runtime2.db")
        cfg2.skills.installed_dir = str(tmp_path / "data" / "installed")
        cfg2.mcp.token_store_file = str(tmp_path / "data" / "mcp_tokens.yaml")
        cfg2.hardware.transport["sim_server_url"] = sim_url
        cfg2.vision.fastsam_auto_download = False

        rt2 = RobotRuntime(cfg2, root_dir=ROOT)
        await rt2.start()
        try:
            cal_g2 = rt2.world.get_calibration(camera_id="desk_rgbd_camera", mount_mode="eye_to_hand")
            assert cal_g2.valid is True
            assert cal_g2.version == "sim-b601_dm_complex_6dof-overhead_rgb-nominal"
            assert cal_g2.translation_m == pytest.approx([0.78, 0.0, 0.54], abs=1e-4)

            snap2 = rt2.hardware_profile.snapshot()
            assert snap2.camera_topology is not None
            assert snap2.camera_topology.topology_id == "dual_rgbd"
            assert snap2.camera_topology.task_capabilities["grasp_place_6dof"].status == "available"
            assert snap2.camera_topology.task_capabilities["pick_and_place_3d"].status == "available"
        finally:
            await rt2.stop()
    finally:
        server.stop()


@pytest.mark.asyncio
async def test_put_models_routing_persists_without_provider_route_collision(tmp_path: Path) -> None:
    """Regression test: `PUT /api/v1/models/routing` must not be shadowed by `PUT /api/v1/models/{provider_id}`."""
    from httpx import ASGITransport, AsyncClient

    from rebot_agent.api.app import create_app
    from rebot_agent.core.runtime import AgentRuntime

    cfg = load_config("configs/default.yaml", root_dir=ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "runtime.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed")
    cfg.agent.sandbox_dir = str(tmp_path / "data" / "sandboxes")
    cfg.mcp.token_store_file = str(tmp_path / "data" / "mcp_tokens.yaml")
    cfg.vision.fastsam_auto_download = False

    rt = AgentRuntime(config=cfg, root_dir=ROOT)
    app = create_app(runtime=rt, root_dir=ROOT, start_mcp_http=False)
    await rt.start(start_mcp_http=False)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            new_routing = {
                "planning": ["deepseek-main", "custom-llm"],
                "chat": ["deepseek-main", "custom-llm"],
                "vision_semantic": ["deepseek-main"],
            }
            resp = await client.put("/api/v1/models/routing", json={"routing": new_routing})
            assert resp.status_code == 200, resp.text
            data = resp.json()
            assert data["ok"] is True
            assert data["routing"]["planning"] == ["deepseek-main", "custom-llm"]
            assert data["routing"]["vision_semantic"] == ["deepseek-main"]

            # Verify persisted to data/models_custom.yaml and returned by GET /api/v1/models
            get_resp = await client.get("/api/v1/models")
            assert get_resp.status_code == 200
            assert get_resp.json()["routing"]["planning"] == ["deepseek-main", "custom-llm"]
            assert (tmp_path / "data" / "models_custom.yaml").is_file()
    finally:
        await rt.stop()


def test_6dof_thin_tube_next_to_tilted_holder_finds_collision_free_ik_grasp_and_rejects_crashing_pose() -> None:
    """Regression test reproducing the real MuJoCo failure:
    `slender_tube` lying at (0.475, -0.051, 0.010) 9mm in front of `tilted_holder` & next to `desk_shelf`.
    1. Updated calibrated 5-box B601 model + long-axis sampling finds a MuJoCo-zero-contact, 6-DoF IK-valid grasp.
    2. Explicit crashing top-down pose (0.475, -0.018, 0.011, pitch=90, yaw=+90.8) is rejected cleanly by collision check.
    """
    mujoco = pytest.importorskip("mujoco")
    urdf_dm = ROOT / "third_party/reBotArm_control_py/urdf/DM/urdf/ReBot_Arm_DM.urdf"
    if not urdf_dm.is_file():
        pytest.skip("B601-DM URDF not present")

    import cv2

    from rebot_agent.hardware.cameras.base import RgbdFramePacket
    from rebot_agent.hardware.kinematics import B601Kinematics
    from rebot_agent.manipulation.grasp_6d import B601GripperCollisionModel, rank_and_filter_6d_grasps
    from rebot_agent.manipulation.scene_3d import build_scene_3d_from_rgbd
    from rebot_agent.sim.mujoco_server import _compute_camera_geometry
    from rebot_agent.world.models import ArmState, CalibrationTransform, Pose3D, _rpy_to_rotmat

    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/mujoco/b601_dm_complex_6dof.xml"))
    d = mujoco.MjData(m)
    q_home = [0.0, -0.45, -0.55, 0.20, 0.0, 0.0]
    for i, jn in enumerate(("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")):
        d.qpos[int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)])] = q_home[i]
    sb_j = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "slender_tube_joint")])
    d.qpos[sb_j : sb_j + 3] = [0.47523, -0.05073, 0.010]
    d.qpos[sb_j + 3 : sb_j + 7] = [0.7071, 0.0, 0.0, 0.7071]
    mujoco.mj_forward(m, d)

    rend = mujoco.Renderer(m, height=480, width=640)
    try:
        rend.update_scene(d, camera="overhead_rgb")
        bgr = cv2.cvtColor(rend.render(), cv2.COLOR_RGB2BGR)
        rend.enable_depth_rendering()
        rend.update_scene(d, camera="overhead_rgb")
        depth_m = rend.render().astype(np.float32)
    finally:
        rend.close()

    geom = _compute_camera_geometry(mujoco, m, d, "overhead_rgb", 640, 480)
    pkt = RgbdFramePacket(
        rgb_bgr=bgr,
        depth_m=depth_m,
        intrinsics_k=np.array(geom["intrinsics_k"]),
        dist_coeffs=np.zeros(5),
        camera_frame="camera_color_optical_frame",
        timestamp_monotonic=0.0,
        meta={"min_depth_m": 0.15, "max_depth_m": 2.0},
    )
    cal = CalibrationTransform(
        version="sim",
        valid=True,
        hand_eye_mode="eye_to_hand",
        hand_eye_matrix_4x4=geom["t_base_cam_4x4"],
    )
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([95, 100, 80]), np.array([130, 255, 255]))
    scene = build_scene_3d_from_rgbd(
        pkt, mask, arm_state=ArmState(), calibration=cal, min_depth_m=0.15, max_depth_m=2.0, floor_z_m=0.008
    )

    kin = B601Kinematics(urdf_dm, ee_frame="end_link", dof=6, root_dir=ROOT)
    q_min = [-2.80, -3.14, -3.14, -1.52, -1.57, -3.14]
    q_max = [2.80, 0.0, 0.0, 1.57, 1.57, 3.14]

    def _ik(p: Pose3D) -> tuple[bool, list[float], float]:
        ok, q, _, qual = kin.ik_with_quality(
            [p.x, p.y, p.z],
            [p.roll, p.pitch, p.yaw],
            q_home,
            require_orientation=True,
            joint_min=q_min,
            joint_max=q_max,
        )
        return ok, q, qual

    # 1. Verify the old crashing pose (0.475, -0.018, 0.011, yaw=+90.8 deg) is blocked by B601 5-box model
    col = B601GripperCollisionModel()
    ok_bad, _, rsn_bad = col.check_candidate(
        np.array([0.47496, -0.01811, 0.01085]),
        _rpy_to_rotmat(0.0, math.pi / 2.0, 1.584496),
        jaw_width_m=0.020,
        pts_env=scene.pts_env,
        floor_z_m=0.008,
    )
    assert not ok_bad, "Crashing pose over tilted_holder & desk_shelf must be rejected"
    assert any(k in rsn_bad for k in ("palm", "wrist_camera", "finger")), rsn_bad

    # 2. Verify updated 6-DoF planner escalates to Stage-1 and finds a genuine collision-free & IK-reachable grasp!
    best, _, diag = rank_and_filter_6d_grasps(
        scene,
        grasp_mode="auto",
        approach_distance_m=0.06,
        floor_z_m=0.008,
        wrist_camera_mounted=True,
        solve_ik_fn=_ik,
    )
    assert best is not None, f"Expected valid 6-DoF grasp on thin tube next to holder: {diag}"
    assert diag["stage_used"] == "stage1_6dof"
    assert best.collision_free and best.ik_reachable
    # Verify actual MuJoCo forward kinematics has ZERO contacts between the robot and holder/shelf/desk!
    ok_sol, q_sol, _ = _ik(Pose3D(**best.pose_base))
    assert ok_sol
    for i, jn in enumerate(("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")):
        d.qpos[int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)])] = q_sol[i]
    mujoco.mj_forward(m, d)
    for ci in range(d.ncon):
        con = d.contact[ci]
        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
        pair = {g1, g2}
        involves_robot = any(k in g for g in pair for k in ("finger", "gripper", "link", "wrist_cam"))
        involves_obstacle = any(k in g for g in pair for k in ("holder", "shelf", "desk_top"))
        assert not (involves_robot and involves_obstacle), f"Unexpected robot-obstacle contact: {g1} <-> {g2}"

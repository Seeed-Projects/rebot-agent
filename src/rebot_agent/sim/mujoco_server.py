"""Standalone MuJoCo B601 physics & camera simulator daemon (`rebot-agent sim-mujoco`).

Runs completely out-of-process from `rebot-agent serve` so real-robot deployments never
require `mujoco` or OpenGL/EGL libraries. Exposes a low-latency local HTTP bridge
(`/api/sim/*`) plus a built-in live multi-camera HTML dashboard (`/`).
"""

from __future__ import annotations

import base64
import json
import logging
import math
import multiprocessing
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

logger = logging.getLogger("rebot_agent.sim.mujoco")

# Model presets: B601-DM fully implemented; B601-RS slot reserved for future MJCF integration.
SIM_MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "b601_dm": {
        "implemented": True,
        "model_name": "Seeed-reBot-Arm-B601-DM",
        "xml_path": "assets/mujoco/b601_dm_desk.xml",
        "arm_joints": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
        "arm_actuators": [
            "joint1_motor",
            "joint2_motor",
            "joint3_motor",
            "joint4_motor",
            "joint5_motor",
            "joint6_motor",
        ],
        "finger_joints": ("finger_left", "finger_right"),
        "finger_actuators": ("finger_left_motor", "finger_right_motor"),
        "finger_signs": (1.0, -1.0),
        "finger_max_stroke_m": 0.04,
        "ee_body": "end_link",
        "home_joints_rad": [0.0, -0.45, -0.55, 0.20, 0.0, 0.0],
        "kp": [70.0, 85.0, 70.0, 26.0, 20.0, 15.0],
        "kd": [6.5, 8.0, 6.5, 2.2, 1.8, 1.4],
        "max_acc_rad_s2": [5.5, 5.5, 5.5, 9.0, 9.0, 12.0],
        "stream_max_acc_rad_s2": [16.0, 7.0, 9.0, 16.0, 16.0, 22.0],
        "stream_vel_cap_rad_s": [3.0, 2.0, 2.5, 3.0, 3.0, 3.5],
        "gripper_kp": 680.0,
        "gripper_kd": 38.0,
        "gripper_closed_rad": 0.0,
        "gripper_open_rad": -4.5,
        "cameras": {
            "wrist_rgb": "eye_in_hand",
            "overhead_rgb": "eye_to_hand",
            "third_person": "eye_to_hand",
        },
        "objects": {
            "block_1": {
                "category": "block",
                "label": "蓝色积木",
                "dimensions_m": [0.04, 0.04, 0.04],
                "mass_kg": 0.065,
                "fragile": False,
            },
            "red_cube": {
                "category": "block",
                "label": "红色方块",
                "dimensions_m": [0.044, 0.044, 0.044],
                "mass_kg": 0.070,
                "fragile": False,
            },
            "cup_1": {
                "category": "cup",
                "label": "黄色水杯",
                "dimensions_m": [0.052, 0.052, 0.080],
                "mass_kg": 0.140,
                "fragile": True,
            },
            "pen_1": {
                "category": "pen",
                "label": "黑色签字笔",
                "dimensions_m": [0.126, 0.016, 0.016],
                "mass_kg": 0.025,
                "fragile": False,
            },
            "green_cylinder": {
                "category": "cylinder",
                "label": "绿色圆柱",
                "dimensions_m": [0.04, 0.04, 0.06],
                "mass_kg": 0.055,
                "fragile": False,
            },
            "white_box": {
                "category": "box",
                "label": "白色盒子",
                "dimensions_m": [0.088, 0.088, 0.032],
                "mass_kg": 0.450,
                "fragile": False,
            },
            "pen_holder": {
                "category": "pen_holder",
                "label": "木色笔筒",
                "dimensions_m": [0.072, 0.072, 0.105],
                "mass_kg": 0.174,
                "fragile": False,
            },
            # Complex 6-DoF benchmark scene (`assets/mujoco/b601_dm_complex_6dof.xml`) manipulable bodies
            "shelf_block": {
                "category": "block",
                "label": "货架红色木块",
                "dimensions_m": [0.040, 0.040, 0.048],
                "mass_kg": 0.075,
                "fragile": False,
            },
            "tall_cup": {
                "category": "cup",
                "label": "黄色高杯",
                "dimensions_m": [0.050, 0.050, 0.090],
                "mass_kg": 0.140,
                "fragile": True,
            },
            "slender_tube": {
                "category": "tube",
                "label": "蓝色细管",
                "dimensions_m": [0.130, 0.020, 0.020],
                "mass_kg": 0.035,
                "fragile": False,
            },
        },
    },
    "b601_rs": {
        "implemented": False,
        "model_name": "Seeed-reBot-Arm-B601-RS",
        "xml_path": "",
        "notes": "B601-RS 预留扩展位；如需立即运行，请通过 --scene 显式提供 RS MJCF 模型路径。",
    },
}


def _rotmat_to_rpy(rot: np.ndarray) -> tuple[float, float, float]:
    sy = math.sqrt(float(rot[0, 0] ** 2 + rot[1, 0] ** 2))
    if sy >= 1e-6:
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        pitch = math.atan2(float(-rot[2, 0]), sy)
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        roll = math.atan2(float(-rot[1, 2]), float(rot[1, 1]))
        pitch = math.atan2(float(-rot[2, 0]), sy)
        yaw = 0.0
    return roll, pitch, yaw


_DEPTH_SCALE_M = 0.0001  # 0.1 mm resolution matching RealSense D405 (uint16 range 0..6.55m)
_MJCAM_TO_OPTICAL = np.diag([1.0, -1.0, -1.0])


def _compute_camera_geometry(
    mj: Any,
    model: Any,
    data: Any,
    camera: str,
    width: int,
    height: int,
    ee_body_name: str = "end_link",
) -> dict[str, Any]:
    cam_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, str(camera))
    fovy_deg = float(model.cam_fovy[cam_id]) if cam_id >= 0 else 47.0
    fy = (0.5 * float(height)) / math.tan(0.5 * math.radians(max(5.0, min(170.0, fovy_deg))))
    k_mat = [
        [round(fy, 4), 0.0, round(float(width) * 0.5, 4)],
        [0.0, round(fy, 4), round(float(height) * 0.5, 4)],
        [0.0, 0.0, 1.0],
    ]
    out: dict[str, Any] = {"fovy_deg": round(fovy_deg, 3), "intrinsics_k": k_mat}
    if cam_id >= 0:
        cam_pos = np.asarray(data.cam_xpos[cam_id], dtype=np.float64).reshape(3)
        cam_rot_mj = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
        cam_rot_opt = cam_rot_mj @ _MJCAM_TO_OPTICAL
        t_base_cam = np.eye(4, dtype=np.float64)
        t_base_cam[:3, :3] = cam_rot_opt
        t_base_cam[:3, 3] = cam_pos
        out["t_base_cam_4x4"] = [[round(float(v), 6) for v in row] for row in t_base_cam]

        ee_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, ee_body_name)
        if ee_id >= 0:
            ee_pos = np.asarray(data.xpos[ee_id], dtype=np.float64).reshape(3)
            ee_rot = np.asarray(data.xmat[ee_id], dtype=np.float64).reshape(3, 3)
            t_ee_base = np.eye(4, dtype=np.float64)
            t_ee_base[:3, :3] = ee_rot.T
            t_ee_base[:3, 3] = -(ee_rot.T @ ee_pos)
            t_ee_cam = t_ee_base @ t_base_cam
            out["t_ee_cam_4x4"] = [[round(float(v), 6) for v in row] for row in t_ee_cam]
    return out


def _encode_depth_png16(depth_m: np.ndarray) -> bytes:
    arr = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(arr) & (arr > 0.0) & (arr < 6.5)
    scaled = np.zeros(arr.shape, dtype=np.uint16)
    if np.any(valid):
        scaled[valid] = np.clip(np.round(arr[valid] / _DEPTH_SCALE_M), 1, 65535).astype(np.uint16)
    ok, buf = cv2.imencode(".png", scaled)
    return buf.tobytes() if ok else b""


@dataclass
class _RenderRequest:
    camera: str
    width: int
    height: int
    quality: int
    include_depth: bool = False
    event: threading.Event = field(default_factory=threading.Event)
    jpeg_bytes: bytes = b""
    depth_png16_bytes: bytes = b""
    geom_meta: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    sim_time: float = 0.0
    hand_eye_mode: str = "eye_in_hand"


def _offscreen_render_worker_main(conn: Any, xml_path: str, camera_modes: dict[str, str]) -> None:
    """Isolated child-process EGL renderer so native GLFW 3D viewer never collides with EGL."""
    if sys.platform.startswith("linux"):
        os.environ["MUJOCO_GL"] = "egl"
    try:
        import cv2 as _cv2
        import mujoco as _mj
        import numpy as _np

        model = _mj.MjModel.from_xml_path(xml_path)
        data = _mj.MjData(model)
        renderers: dict[tuple[int, int], Any] = {}
        conn.send(("ready", ""))
    except Exception as exc:
        try:
            conn.send(("init_error", str(exc)))
        except Exception:
            pass
        return

    try:
        while True:
            try:
                msg = conn.recv()
            except EOFError:
                break
            if msg is None:
                break
            if len(msg) == 7:
                qpos_bytes, nq, camera, width, height, quality, include_depth = msg
            else:
                qpos_bytes, nq, camera, width, height, quality = msg
                include_depth = False
            try:
                q_arr = _np.frombuffer(qpos_bytes, dtype=_np.float64)
                n_copy = min(int(nq), int(model.nq), int(q_arr.size))
                data.qpos[:n_copy] = q_arr[:n_copy]
                _mj.mj_forward(model, data)

                key = (int(width), int(height))
                renderer = renderers.get(key)
                if renderer is None:
                    renderer = _mj.Renderer(model, height=int(height), width=int(width))
                    renderers[key] = renderer
                if hasattr(renderer, "disable_depth_rendering"):
                    renderer.disable_depth_rendering()
                renderer.update_scene(data, camera=str(camera))
                rgb = renderer.render()
                bgr = _cv2.cvtColor(rgb, _cv2.COLOR_RGB2BGR)
                ok, buf = _cv2.imencode(".jpg", bgr, [int(_cv2.IMWRITE_JPEG_QUALITY), int(quality)])
                depth_bytes = b""
                geom: dict[str, Any] = {}
                if ok and include_depth:
                    renderer.enable_depth_rendering()
                    renderer.update_scene(data, camera=str(camera))
                    depth_m = renderer.render()
                    renderer.disable_depth_rendering()
                    depth_bytes = _encode_depth_png16(depth_m)
                    geom = _compute_camera_geometry(_mj, model, data, str(camera), int(width), int(height))
                if not ok:
                    conn.send((False, b"", b"", {}, "", "JPEG encoding failed"))
                else:
                    conn.send(
                        (True, buf.tobytes(), depth_bytes, geom, camera_modes.get(str(camera), "eye_to_hand"), "")
                    )
            except Exception as exc:
                conn.send((False, b"", b"", {}, "", f"MuJoCo render error ({camera}): {exc}"))
    finally:
        for r in renderers.values():
            try:
                r.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


class _OffscreenRenderProcess:
    """Thread-safe handle to a spawned EGL offscreen renderer subprocess."""

    def __init__(self, xml_path: Path, camera_modes: dict[str, str]) -> None:
        self._xml_path = str(xml_path)
        self._camera_modes = dict(camera_modes)
        self._lock = threading.Lock()
        self._proc: Any = None
        self._conn: Any = None
        self._closed = False

    def start(self, *, timeout_sec: float = 15.0) -> None:
        with self._lock:
            self._closed = False
            self._ensure_started_locked(timeout_sec=timeout_sec)

    def _ensure_started_locked(self, *, timeout_sec: float = 15.0) -> None:
        if self._proc is not None and self._proc.is_alive() and self._conn is not None:
            return
        self._teardown_locked()
        ctx = multiprocessing.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        proc = ctx.Process(
            target=_offscreen_render_worker_main,
            args=(child_conn, self._xml_path, self._camera_modes),
            name="rebot-mujoco-egl-renderer",
            daemon=True,
        )
        proc.start()
        child_conn.close()
        if not parent_conn.poll(timeout_sec):
            proc.terminate()
            proc.join(timeout=2.0)
            parent_conn.close()
            raise RuntimeError("MuJoCo offscreen EGL render worker startup timed out")
        status, detail = parent_conn.recv()
        if status != "ready":
            proc.join(timeout=2.0)
            parent_conn.close()
            raise RuntimeError(f"MuJoCo offscreen EGL render worker init failed: {detail}")
        self._proc = proc
        self._conn = parent_conn
        logger.info("MuJoCo isolated EGL offscreen render subprocess started (pid=%s).", proc.pid)

    def render(
        self,
        qpos: np.ndarray,
        camera: str,
        *,
        width: int,
        height: int,
        quality: int,
        include_depth: bool = False,
        timeout_sec: float = 3.0,
    ) -> tuple[bytes, bytes, dict[str, Any], str, str]:
        with self._lock:
            if self._closed:
                return b"", b"", {}, "", "Render worker is closed"
            for attempt in range(2):
                try:
                    self._ensure_started_locked()
                    arr = np.ascontiguousarray(qpos, dtype=np.float64)
                    self._conn.send(
                        (arr.tobytes(), int(arr.size), camera, int(width), int(height), int(quality), bool(include_depth))
                    )
                    if not self._conn.poll(timeout_sec):
                        self._teardown_locked()
                        return b"", b"", {}, "", "MuJoCo offscreen render timeout"
                    ok, jpeg_bytes, depth_bytes, geom, mode, err = self._conn.recv()
                    if ok:
                        return jpeg_bytes, depth_bytes, geom, mode, ""
                    return b"", b"", {}, "", str(err or "MuJoCo offscreen render failed")
                except Exception as exc:
                    self._teardown_locked()
                    if attempt == 1:
                        return b"", b"", {}, "", f"MuJoCo offscreen worker error: {exc}"
            return b"", b"", {}, "", "MuJoCo offscreen worker failed"

    def _teardown_locked(self) -> None:
        conn, self._conn = self._conn, None
        proc, self._proc = self._proc, None
        if conn is not None:
            try:
                conn.send(None)
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        if proc is not None:
            try:
                proc.join(timeout=1.5)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=1.5)
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._teardown_locked()


class MujocoSimEngine:
    """Single-threaded MuJoCo physics stepper & GL-thread-safe offscreen camera renderer."""

    def __init__(
        self,
        *,
        model_variant: str = "b601_dm",
        xml_path: str | Path | None = None,
        root_dir: str | Path | None = None,
        use_render_subprocess: bool = False,
    ) -> None:
        variant = (model_variant or "b601_dm").strip().lower()
        if variant not in SIM_MODEL_PRESETS:
            raise ValueError(f"Unsupported MuJoCo model variant '{variant}'. Available: {sorted(SIM_MODEL_PRESETS)}")
        preset = dict(SIM_MODEL_PRESETS[variant])
        if not preset.get("implemented", False) and not xml_path:
            raise NotImplementedError(
                f"Model variant '{variant}' is reserved for future B601-RS integration. "
                "Use --model b601_dm or supply a custom --scene XML path."
            )

        self._root_dir = Path(root_dir) if root_dir is not None else Path.cwd()
        raw_xml = Path(xml_path) if xml_path else Path(str(preset["xml_path"]))
        if not raw_xml.is_absolute():
            raw_xml = (self._root_dir / raw_xml).resolve()
        if not raw_xml.is_file():
            raise FileNotFoundError(f"MuJoCo scene XML not found: {raw_xml}")

        self._variant = variant
        self._preset = preset
        self._xml_path = raw_xml
        self._use_render_subprocess = bool(use_render_subprocess)

        # Headless in-process rendering uses EGL directly; when a native GLFW 3D viewer is active,
        # keep main-process GL untouched and isolate EGL inside a dedicated spawned render worker.
        if (not self._use_render_subprocess) and sys.platform.startswith("linux") and not os.environ.get("MUJOCO_GL"):
            os.environ["MUJOCO_GL"] = "egl"

        try:
            import mujoco
        except ImportError as exc:
            raise RuntimeError(
                "MuJoCo 未安装（实机部署无需安装）。如需无实机仿真测试，请执行："
                "uv sync --extra sim 或 uv run --extra sim rebot-agent sim-mujoco"
            ) from exc

        self._mj = mujoco
        self._model = mujoco.MjModel.from_xml_path(str(self._xml_path))
        self._data = mujoco.MjData(self._model)

        # Resolve joint / actuator / body indices
        self._arm_jnames: list[str] = list(preset["arm_joints"])
        self._arm_jids = [mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self._arm_jnames]
        self._arm_qpos_adr = [int(self._model.jnt_qposadr[j]) for j in self._arm_jids]
        self._arm_dof_adr = [int(self._model.jnt_dofadr[j]) for j in self._arm_jids]
        self._arm_act_ids = [
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in preset["arm_actuators"]
        ]
        self._arm_jmin = np.array([float(self._model.jnt_range[j, 0]) for j in self._arm_jids], dtype=np.float64)
        self._arm_jmax = np.array([float(self._model.jnt_range[j, 1]) for j in self._arm_jids], dtype=np.float64)
        self._arm_ctrl_lo = np.array([float(self._model.actuator_ctrlrange[a, 0]) for a in self._arm_act_ids], dtype=np.float64)
        self._arm_ctrl_hi = np.array([float(self._model.actuator_ctrlrange[a, 1]) for a in self._arm_act_ids], dtype=np.float64)

        self._finger_jnames = tuple(preset["finger_joints"])
        self._finger_jids = [mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self._finger_jnames]
        self._finger_qpos_adr = [int(self._model.jnt_qposadr[j]) for j in self._finger_jids]
        self._finger_dof_adr = [int(self._model.jnt_dofadr[j]) for j in self._finger_jids]
        self._finger_act_ids = [
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in preset["finger_actuators"]
        ]
        self._finger_signs = np.array(preset["finger_signs"], dtype=np.float64)
        self._finger_max_stroke_m = float(preset["finger_max_stroke_m"])
        self._ee_body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, str(preset["ee_body"]))

        # Identify finger geoms & desktop object geoms for exact contact-force grasping feedback
        self._finger_body_ids = {
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, bn)
            for bn in ("finger_left_link", "finger_right_link")
        }
        self._finger_body_ids.discard(-1)

        self._object_meta: dict[str, dict[str, Any]] = dict(preset.get("objects") or {})
        self._object_body_ids: dict[str, int] = {}
        self._body_id_to_obj_name: dict[int, str] = {}
        for obj_id in self._object_meta:
            bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, obj_id)
            if bid >= 0:
                self._object_body_ids[obj_id] = bid
                self._body_id_to_obj_name[bid] = obj_id

        # Auto-discover any additional manipulable `<freejoint>` bodies in custom `--scene` XMLs
        # so gripper contact force & `is_holding_detected` work seamlessly on custom scenes while
        # excluding static furniture/fixtures (desk, shelves, ramps, holders).
        self._discover_freejoint_objects(mujoco)

        # Available cameras
        self._camera_modes: dict[str, str] = dict(preset.get("cameras") or {})
        self._available_cameras: list[str] = []
        for idx in range(int(self._model.ncam)):
            cname = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_CAMERA, idx)
            if cname:
                self._available_cameras.append(cname)
                self._camera_modes.setdefault(cname, "eye_to_hand")

        # Control parameters & thread-safe state
        self._kp = np.array(preset["kp"], dtype=np.float64)
        self._kd = np.array(preset["kd"], dtype=np.float64)
        self._max_acc = np.array(
            preset.get("max_acc_rad_s2", [5.5, 5.5, 5.5, 9.0, 9.0, 12.0]), dtype=np.float64
        )
        self._stream_max_acc = np.array(
            preset.get("stream_max_acc_rad_s2", [16.0, 7.0, 9.0, 16.0, 16.0, 22.0]), dtype=np.float64
        )
        self._stream_vel_cap = np.array(
            preset.get("stream_vel_cap_rad_s", [3.0, 2.0, 2.5, 3.0, 3.0, 3.5]), dtype=np.float64
        )
        self._gripper_kp = float(preset["gripper_kp"])
        self._gripper_kd = float(preset["gripper_kd"])
        self._gripper_closed_rad = float(preset["gripper_closed_rad"])
        self._gripper_open_rad = float(preset["gripper_open_rad"])
        self._home_q = np.array(preset["home_joints_rad"], dtype=np.float64)

        self._cmd_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._render_lock = threading.Lock()
        self._pending_renders: list[_RenderRequest] = []
        self._render_cache: dict[tuple[str, int, int], tuple[float, bytes, float, str]] = {}
        self._renderers: dict[tuple[int, int], Any] = {}
        self._render_worker: _OffscreenRenderProcess | None = (
            _OffscreenRenderProcess(self._xml_path, self._camera_modes) if self._use_render_subprocess else None
        )
        self._latest_qpos = np.zeros(int(self._model.nq), dtype=np.float64)
        self._latest_sim_time = 0.0

        # Command state
        self._q_target = self._home_q.copy()
        self._q_cmd = self._home_q.copy()
        self._qd_cmd = np.zeros(6, dtype=np.float64)
        self._qd_ff = np.zeros(6, dtype=np.float64)
        self._tau_lpf = np.zeros(6, dtype=np.float64)
        self._max_joint_vel = 0.75
        self._stream_mode = False
        self._gripper_target_ratio = 1.0
        self._gripper_cmd_ratio = 1.0
        self._gripper_max_torque_nm = 0.90
        self._torque_enabled = True
        self._gravity_comp_active = False
        self._gc_payload_kg = 0.0
        self._gc_gripper_compliant = False
        self._gc_drag_target: np.ndarray | None = None
        self._gc_drag_until = 0.0
        self._drag_kp = np.array([28.0, 34.0, 28.0, 12.0, 10.0, 8.0], dtype=np.float64)
        self._drag_kd = np.array([4.5, 5.5, 4.5, 1.8, 1.5, 1.2], dtype=np.float64)
        self._gc_damping = np.array([0.55, 0.70, 0.55, 0.25, 0.20, 0.15], dtype=np.float64)
        self._estop_active = False
        self._estop_reason = ""
        self._soft_stop_requested = False
        self._reset_requested = False
        self._state_seq = 0

        # Published telemetry snapshot
        self._snapshot: dict[str, Any] = {}
        self._stop_event = threading.Event()
        self._sim_thread: threading.Thread | None = None

        self._apply_reset_on_sim_thread()
        self._publish_snapshot()

    def _discover_freejoint_objects(self, mj: Any) -> None:
        """Auto-register any `<freejoint>` bodies absent from the static model preset."""
        excluded_bodies = {0, self._ee_body_id, *self._finger_body_ids}
        for jid in range(int(self._model.njnt)):
            if int(self._model.jnt_type[jid]) != int(mj.mjtJoint.mjJNT_FREE):
                continue
            bid = int(self._model.jnt_bodyid[jid])
            if bid in excluded_bodies or bid in self._body_id_to_obj_name:
                continue
            bname = mj.mj_id2name(self._model, mj.mjtObj.mjOBJ_BODY, bid)
            if not bname:
                continue
            if bname not in self._object_meta:
                dims = self._estimate_body_dimensions_m(mj, bid)
                mass_kg = float(self._model.body_mass[bid])
                if not math.isfinite(mass_kg) or mass_kg <= 0.0:
                    mass_kg = 0.05
                lower = bname.lower()
                if any(k in lower for k in ("cup", "mug", "glass", "bottle")):
                    category = "cup"
                    fragile = True
                elif any(k in lower for k in ("tube", "pen", "rod", "stick")):
                    category = "tube"
                    fragile = False
                elif "cyl" in lower:
                    category = "cylinder"
                    fragile = False
                elif "box" in lower:
                    category = "box"
                    fragile = False
                else:
                    category = "block"
                    fragile = False
                self._object_meta[bname] = {
                    "category": category,
                    "label": bname,
                    "dimensions_m": [round(float(v), 4) for v in dims],
                    "mass_kg": round(mass_kg, 4),
                    "fragile": fragile,
                }
            self._object_body_ids[bname] = bid
            self._body_id_to_obj_name[bid] = bname

    def _estimate_body_dimensions_m(self, mj: Any, body_id: int) -> list[float]:
        gstart = int(self._model.body_geomadr[body_id])
        gnum = int(self._model.body_geomnum[body_id])
        if gnum <= 0:
            return [0.04, 0.04, 0.04]
        col_gids = [
            gid
            for gid in range(gstart, gstart + gnum)
            if int(self._model.geom_contype[gid]) != 0 or int(self._model.geom_conaffinity[gid]) != 0
        ]
        target_gids = col_gids or list(range(gstart, gstart + gnum))
        max_dims = [0.0, 0.0, 0.0]
        for gid in target_gids:
            gtype = int(self._model.geom_type[gid])
            sz = self._model.geom_size[gid]
            if gtype == int(mj.mjtGeom.mjGEOM_BOX):
                d = [2.0 * float(sz[0]), 2.0 * float(sz[1]), 2.0 * float(sz[2])]
            elif gtype == int(mj.mjtGeom.mjGEOM_CYLINDER):
                d = [2.0 * float(sz[0]), 2.0 * float(sz[0]), 2.0 * float(sz[1])]
            elif gtype == int(mj.mjtGeom.mjGEOM_CAPSULE):
                r = float(sz[0])
                h = float(sz[1])
                d = [2.0 * (h + r), 2.0 * r, 2.0 * r]
            elif gtype == int(mj.mjtGeom.mjGEOM_SPHERE):
                r = float(sz[0])
                d = [2.0 * r, 2.0 * r, 2.0 * r]
            elif gtype == int(mj.mjtGeom.mjGEOM_ELLIPSOID):
                d = [2.0 * float(sz[0]), 2.0 * float(sz[1]), 2.0 * float(sz[2])]
            else:
                rb = float(self._model.geom_rbound[gid])
                d = [2.0 * rb, 2.0 * rb, 2.0 * rb]
            for i in range(3):
                if math.isfinite(d[i]) and d[i] > max_dims[i]:
                    max_dims[i] = d[i]
        return [v if v > 1e-4 else 0.04 for v in max_dims]

    @property
    def model_variant(self) -> str:
        return self._variant

    @property
    def xml_path(self) -> Path:
        return self._xml_path

    @property
    def available_cameras(self) -> list[str]:
        return list(self._available_cameras)

    def health_info(self) -> dict[str, Any]:
        snap = self.get_state_snapshot()
        return {
            "ok": True,
            "model_variant": self._variant,
            "model_name": self._preset["model_name"],
            "xml_path": str(self._xml_path),
            "dof": 6,
            "cameras": self.available_cameras,
            "camera_modes": dict(self._camera_modes),
            "sim_time": snap.get("sim_time", 0.0),
            "estop_active": snap.get("estop_active", False),
            "torque_enabled": snap.get("torque_enabled", True),
        }

    # --- Thread-safe Command APIs (called from HTTP threads or tests) ---

    def set_joint_target(
        self,
        joints_rad: list[float],
        *,
        max_joint_vel_rad_s: float = 0.65,
        gripper_open_ratio: float | None = None,
        gripper_max_torque_nm: float | None = None,
    ) -> dict[str, Any]:
        q = np.clip(np.asarray(joints_rad[:6], dtype=np.float64), self._arm_jmin, self._arm_jmax)
        with self._cmd_lock:
            if self._estop_active:
                return {"ok": False, "message": "MuJoCo E-Stop latched; clear E-Stop first"}
            if not self._torque_enabled:
                return {"ok": False, "message": "MuJoCo torque disabled; enable torque first"}
            self._q_target = q
            self._qd_ff = np.zeros(6, dtype=np.float64)
            self._max_joint_vel = max(0.05, min(3.5, float(max_joint_vel_rad_s)))
            self._stream_mode = False
            self._soft_stop_requested = False
            if gripper_open_ratio is not None:
                self._gripper_target_ratio = max(0.0, min(1.0, float(gripper_open_ratio)))
            if gripper_max_torque_nm is not None:
                self._gripper_max_torque_nm = max(0.15, min(2.2, float(gripper_max_torque_nm)))
        return {"ok": True, "target_joints_rad": [round(float(v), 5) for v in q]}

    def stream_joint_target(
        self,
        joints_rad: list[float],
        *,
        joint_velocities_rad_s: list[float] | None = None,
        max_joint_vel_rad_s: float = 1.5,
        gripper_open_ratio: float | None = None,
        gripper_max_torque_nm: float | None = None,
    ) -> dict[str, Any]:
        q = np.clip(np.asarray(joints_rad[:6], dtype=np.float64), self._arm_jmin, self._arm_jmax)
        qd = (
            np.clip(np.asarray(joint_velocities_rad_s[:6], dtype=np.float64), -3.5, 3.5)
            if joint_velocities_rad_s is not None and len(joint_velocities_rad_s) >= 6
            else np.zeros(6, dtype=np.float64)
        )
        with self._cmd_lock:
            if self._estop_active:
                return {"ok": False, "message": "MuJoCo E-Stop latched"}
            if not self._torque_enabled:
                return {"ok": False, "message": "MuJoCo torque disabled"}
            self._q_target = q
            self._qd_ff = qd
            self._max_joint_vel = max(0.1, min(4.5, float(max_joint_vel_rad_s)))
            self._stream_mode = True
            self._soft_stop_requested = False
            if gripper_open_ratio is not None:
                self._gripper_target_ratio = max(0.0, min(1.0, float(gripper_open_ratio)))
            if gripper_max_torque_nm is not None:
                self._gripper_max_torque_nm = max(0.15, min(2.2, float(gripper_max_torque_nm)))
        return {"ok": True}

    def set_gripper(self, open_ratio: float, *, max_torque_nm: float | None = None) -> dict[str, Any]:
        clamped = max(0.0, min(1.0, float(open_ratio)))
        with self._cmd_lock:
            if self._estop_active:
                return {"ok": False, "message": "MuJoCo E-Stop latched"}
            self._gripper_target_ratio = clamped
            if max_torque_nm is not None:
                self._gripper_max_torque_nm = max(0.15, min(2.2, float(max_torque_nm)))
        return {"ok": True, "open_ratio": clamped}

    def set_torque_enabled(self, enabled: bool) -> dict[str, Any]:
        with self._cmd_lock:
            self._torque_enabled = bool(enabled)
            if self._torque_enabled:
                snap = self.get_state_snapshot()
                cur_q = np.asarray(snap.get("qpos") or self._home_q, dtype=np.float64)
                self._q_target = cur_q.copy()
                self._q_cmd = cur_q.copy()
                self._qd_cmd = np.zeros(6, dtype=np.float64)
                self._qd_ff = np.zeros(6, dtype=np.float64)
                self._gravity_comp_active = False
        return {"ok": True, "torque_enabled": self._torque_enabled}

    def set_gravity_comp(
        self,
        active: bool,
        *,
        payload_kg: float | None = None,
        keep_gripper_locked: bool | None = None,
    ) -> dict[str, Any]:
        with self._cmd_lock:
            self._gravity_comp_active = bool(active)
            self._gc_drag_target = None
            self._gc_drag_until = 0.0
            if not active:
                snap = self.get_state_snapshot()
                cur_q = np.asarray(snap.get("qpos") or self._home_q, dtype=np.float64)
                self._q_target = cur_q.copy()
                self._q_cmd = cur_q.copy()
                self._qd_cmd = np.zeros(6, dtype=np.float64)
                self._qd_ff = np.zeros(6, dtype=np.float64)
                self._gc_gripper_compliant = False
                if payload_kg is not None:
                    self._gc_payload_kg = max(0.0, min(1.20, float(payload_kg)))
                else:
                    self._gc_payload_kg = 0.0
            else:
                if payload_kg is not None:
                    self._gc_payload_kg = max(0.0, min(1.20, float(payload_kg)))
                if keep_gripper_locked is not None:
                    self._gc_gripper_compliant = not bool(keep_gripper_locked)
                else:
                    self._gc_gripper_compliant = True
            self._state_seq += 1
            seq = self._state_seq
            gc_now = self._gravity_comp_active
            gc_payload = self._gc_payload_kg
            gc_grip = self._gc_gripper_compliant
        with self._state_lock:
            self._snapshot["gravity_comp_active"] = gc_now
            self._snapshot["gc_payload_kg"] = round(gc_payload, 4)
            self._snapshot["gripper_compliant"] = gc_grip
            self._snapshot["state_seq"] = seq
        return {
            "ok": True,
            "gravity_comp_active": gc_now,
            "payload_kg": round(gc_payload, 4),
            "gripper_compliant": gc_grip,
            "state_seq": seq,
        }

    def apply_drag_target(
        self,
        *,
        joints_rad: list[float] | None = None,
        gripper_open_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Compliant virtual hand-drag target (ONLY permitted while gravity_comp_active is True)."""
        with self._cmd_lock:
            if self._estop_active:
                return {"ok": False, "message": "MuJoCo 处于急停状态，拒绝拖拽操作。"}
            if not self._gravity_comp_active:
                return {
                    "ok": False,
                    "message": "当前未处于重力补偿/示教拖拽模式；请先开启自由拖拽或示教模式。",
                }
            if joints_rad is not None and len(joints_rad) >= 6:
                q = np.clip(np.asarray(joints_rad[:6], dtype=np.float64), self._arm_jmin, self._arm_jmax)
                self._gc_drag_target = q
                self._gc_drag_until = time.monotonic() + 0.55
            if gripper_open_ratio is not None:
                self._gripper_target_ratio = max(0.0, min(1.0, float(gripper_open_ratio)))
        return {"ok": True}

    def release_drag_target(self) -> dict[str, Any]:
        with self._cmd_lock:
            self._gc_drag_target = None
            self._gc_drag_until = 0.0
        return {"ok": True}

    def request_stop(self, *, mode: str = "soft", reason: str = "") -> dict[str, Any]:
        ts = time.monotonic()
        with self._cmd_lock:
            snap = self.get_state_snapshot()
            cur_q = np.asarray(snap.get("qpos") or self._home_q, dtype=np.float64)
            self._q_target = cur_q.copy()
            self._q_cmd = cur_q.copy()
            self._qd_cmd = np.zeros(6, dtype=np.float64)
            self._qd_ff = np.zeros(6, dtype=np.float64)
            self._stream_mode = False
            self._soft_stop_requested = True
            if mode == "estop":
                self._estop_active = True
                self._estop_reason = reason or "Emergency stop"
                self._gravity_comp_active = False
            self._state_seq += 1
            seq = self._state_seq
            estop_now = self._estop_active
            estop_reason = self._estop_reason
        with self._state_lock:
            self._snapshot["estop_active"] = estop_now
            self._snapshot["estop_reason"] = estop_reason
            self._snapshot["state_seq"] = seq
        return {"ok": True, "mode": mode, "timestamp": ts, "state_seq": seq}

    def clear_estop(self) -> dict[str, Any]:
        with self._cmd_lock:
            snap = self.get_state_snapshot()
            cur_q = np.asarray(snap.get("qpos") or self._home_q, dtype=np.float64)
            self._q_target = cur_q.copy()
            self._q_cmd = cur_q.copy()
            self._qd_cmd = np.zeros(6, dtype=np.float64)
            self._qd_ff = np.zeros(6, dtype=np.float64)
            self._estop_active = False
            self._estop_reason = ""
            self._soft_stop_requested = False
            self._state_seq += 1
            seq = self._state_seq
        with self._state_lock:
            self._snapshot["estop_active"] = False
            self._snapshot["estop_reason"] = ""
            self._snapshot["state_seq"] = seq
        return {"ok": True, "estop_active": False, "state_seq": seq}

    def request_reset(self) -> dict[str, Any]:
        with self._cmd_lock:
            self._reset_requested = True
        return {"ok": True}

    def get_state_snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            return dict(self._snapshot)

    def render_camera_jpeg(
        self,
        camera: str = "wrist_rgb",
        *,
        width: int = 640,
        height: int = 480,
        quality: int = 85,
        timeout_sec: float = 2.0,
    ) -> tuple[bytes, dict[str, Any]]:
        cam = camera if camera in self._available_cameras else (self._available_cameras[0] if self._available_cameras else "wrist_rgb")
        w = max(160, min(1280, int(width)))
        h = max(120, min(720, int(height)))
        q = max(30, min(95, int(quality)))
        now = time.monotonic()

        # Short 16ms frame cache avoids redundant GL renders when multiple viewers poll simultaneously
        with self._render_lock:
            cached = self._render_cache.get((cam, w, h))
            if cached is not None and (now - cached[0]) <= 0.016:
                return cached[1], {
                    "camera": cam,
                    "width": w,
                    "height": h,
                    "sim_time": cached[2],
                    "hand_eye_mode": cached[3],
                }
            worker = self._render_worker

        if worker is not None:
            return self._render_via_worker(worker, cam, width=w, height=h, quality=q, timeout_sec=timeout_sec)

        req = _RenderRequest(camera=cam, width=w, height=h, quality=q)
        with self._render_lock:
            self._pending_renders.append(req)

        if not req.event.wait(timeout=timeout_sec):
            return b"", {"camera": cam, "error": "MuJoCo render timeout"}
        if req.error or not req.jpeg_bytes:
            # Auto-fallback to isolated EGL subprocess if in-process GL context conflicts with viewer/X11
            if "EGL" in (req.error or "") or "context" in (req.error or "").lower():
                logger.warning("In-process EGL render failed (%s); switching to isolated EGL subprocess.", req.error)
                with self._render_lock:
                    if self._render_worker is None:
                        self._render_worker = _OffscreenRenderProcess(self._xml_path, self._camera_modes)
                    worker = self._render_worker
                return self._render_via_worker(worker, cam, width=w, height=h, quality=q, timeout_sec=timeout_sec)
            return b"", {"camera": cam, "error": req.error or "MuJoCo render failed"}
        return req.jpeg_bytes, {
            "camera": cam,
            "width": w,
            "height": h,
            "sim_time": req.sim_time,
            "hand_eye_mode": req.hand_eye_mode,
        }

    def render_camera_rgbd(
        self,
        camera: str = "wrist_rgb",
        *,
        width: int = 640,
        height: int = 480,
        quality: int = 88,
        timeout_sec: float = 2.5,
    ) -> tuple[bytes, bytes, dict[str, Any]]:
        """Render aligned RGB JPEG + 16-bit lossless metric depth PNG + exact pinhole intrinsics & extrinsics."""
        cam = camera if camera in self._available_cameras else (self._available_cameras[0] if self._available_cameras else "wrist_rgb")
        w = max(160, min(1280, int(width)))
        h = max(120, min(720, int(height)))
        q = max(30, min(95, int(quality)))

        with self._render_lock:
            worker = self._render_worker

        if worker is not None:
            with self._state_lock:
                qpos_copy = self._latest_qpos.copy()
                sim_time = float(self._latest_sim_time)
            jpeg, depth_png, geom, mode, err = worker.render(
                qpos_copy,
                cam,
                width=w,
                height=h,
                quality=q,
                include_depth=True,
                timeout_sec=max(2.5, timeout_sec),
            )
            if not jpeg or not depth_png:
                return b"", b"", {"camera": cam, "error": err or "MuJoCo RGB-D render failed"}
            return jpeg, depth_png, {
                "camera": cam,
                "width": w,
                "height": h,
                "sim_time": sim_time,
                "hand_eye_mode": mode,
                "depth_scale_m": _DEPTH_SCALE_M,
                **geom,
            }

        req = _RenderRequest(camera=cam, width=w, height=h, quality=q, include_depth=True)
        with self._render_lock:
            self._pending_renders.append(req)
        if not req.event.wait(timeout=timeout_sec):
            return b"", b"", {"camera": cam, "error": "MuJoCo RGB-D render timeout"}
        if req.error or not req.jpeg_bytes or not req.depth_png16_bytes:
            if "EGL" in (req.error or "") or "context" in (req.error or "").lower():
                with self._render_lock:
                    if self._render_worker is None:
                        self._render_worker = _OffscreenRenderProcess(self._xml_path, self._camera_modes)
                    worker = self._render_worker
                return self.render_camera_rgbd(cam, width=w, height=h, quality=q, timeout_sec=timeout_sec)
            return b"", b"", {"camera": cam, "error": req.error or "MuJoCo RGB-D render failed"}
        return req.jpeg_bytes, req.depth_png16_bytes, {
            "camera": cam,
            "width": w,
            "height": h,
            "sim_time": req.sim_time,
            "hand_eye_mode": req.hand_eye_mode,
            "depth_scale_m": _DEPTH_SCALE_M,
            **req.geom_meta,
        }

    def _render_via_worker(
        self,
        worker: _OffscreenRenderProcess,
        cam: str,
        *,
        width: int,
        height: int,
        quality: int,
        timeout_sec: float,
    ) -> tuple[bytes, dict[str, Any]]:
        with self._state_lock:
            qpos_copy = self._latest_qpos.copy()
            sim_time = float(self._latest_sim_time)
        jpeg_bytes, _depth_bytes, _geom, mode, err = worker.render(
            qpos_copy,
            cam,
            width=width,
            height=height,
            quality=quality,
            include_depth=False,
            timeout_sec=max(2.0, timeout_sec),
        )
        if not jpeg_bytes:
            return b"", {"camera": cam, "error": err or "MuJoCo render failed"}
        with self._render_lock:
            self._render_cache[(cam, width, height)] = (time.monotonic(), jpeg_bytes, sim_time, mode)
        return jpeg_bytes, {
            "camera": cam,
            "width": width,
            "height": height,
            "sim_time": sim_time,
            "hand_eye_mode": mode,
        }

    # --- Internal Sim Thread Operations (STRICTLY called on sim loop thread!) ---

    def _apply_reset_on_sim_thread(self) -> None:
        self._mj.mj_resetData(self._model, self._data)
        for idx, adr in enumerate(self._arm_qpos_adr):
            self._data.qpos[adr] = float(self._home_q[idx])
        for idx, adr in enumerate(self._finger_qpos_adr):
            self._data.qpos[adr] = float(self._finger_signs[idx] * self._finger_max_stroke_m)
        self._mj.mj_forward(self._model, self._data)
        # Settle objects onto desk cleanly for a short burst without moving the arm
        for _ in range(40):
            for i, act_id in enumerate(self._arm_act_ids):
                self._data.ctrl[act_id] = float(
                    np.clip(
                        self._data.qfrc_bias[self._arm_dof_adr[i]]
                        + self._kp[i] * (self._home_q[i] - self._data.qpos[self._arm_qpos_adr[i]])
                        - self._kd[i] * self._data.qvel[self._arm_dof_adr[i]],
                        self._arm_ctrl_lo[i],
                        self._arm_ctrl_hi[i],
                    )
                )
            for i, act_id in enumerate(self._finger_act_ids):
                tgt = float(self._finger_signs[i] * self._finger_max_stroke_m)
                self._data.ctrl[act_id] = float(
                    np.clip(
                        self._gripper_kp * (tgt - self._data.qpos[self._finger_qpos_adr[i]])
                        - self._gripper_kd * self._data.qvel[self._finger_dof_adr[i]],
                        -40.0,
                        40.0,
                    )
                )
            self._mj.mj_step(self._model, self._data)
        with self._cmd_lock:
            self._q_target = self._home_q.copy()
            self._q_cmd = self._home_q.copy()
            self._qd_cmd = np.zeros(6, dtype=np.float64)
            self._qd_ff = np.zeros(6, dtype=np.float64)
            self._tau_lpf = np.array([float(self._data.qfrc_actuator[a]) for a in self._arm_dof_adr], dtype=np.float64)
            self._gripper_target_ratio = 1.0
            self._gripper_cmd_ratio = 1.0
            self._estop_active = False
            self._estop_reason = ""
            self._soft_stop_requested = False
            self._gravity_comp_active = False
            self._gc_payload_kg = 0.0
            self._gc_gripper_compliant = False
            self._gc_drag_target = None
            self._gc_drag_until = 0.0
            self._torque_enabled = True
            self._reset_requested = False

    def _step_physics_on_sim_thread(self, n_substeps: int = 1, viewer_handle: Any = None) -> None:
        dt = float(self._model.opt.timestep)
        with self._cmd_lock:
            if self._reset_requested:
                self._apply_reset_on_sim_thread()
                return
            q_target = self._q_target.copy()
            qd_ff = self._qd_ff.copy()
            max_vel = self._max_joint_vel
            stream_mode = self._stream_mode
            g_target = self._gripper_target_ratio
            g_max_torque = self._gripper_max_torque_nm
            torque_enabled = self._torque_enabled
            gc_active = self._gravity_comp_active
            gc_drag_target = self._gc_drag_target.copy() if self._gc_drag_target is not None else None
            gc_drag_until = self._gc_drag_until
            estop = self._estop_active

        # Scale gripper force limit from configured motor torque ceiling (0.15..2.20 Nm -> 6..40 N)
        g_force_lim = max(6.0, min(40.0, g_max_torque * 18.0))
        # 15 ms first-order LPF matches real DM CAN motor current-loop filtering while preserving
        # >95% step response within 45 ms (faster than SafetySupervisor's 50 ms 3-tick debounce).
        alpha_tau = dt / (0.015 + dt)
        now_mono = time.monotonic()
        drag_ctrl_cap = np.array([14.0, 14.0, 14.0, 4.8, 4.8, 4.8], dtype=np.float64)

        for _ in range(max(1, n_substeps)):
            q_cur = np.array([float(self._data.qpos[a]) for a in self._arm_qpos_adr], dtype=np.float64)
            qd_cur = np.array([float(self._data.qvel[a]) for a in self._arm_dof_adr], dtype=np.float64)
            bias = np.array([float(self._data.qfrc_bias[a]) for a in self._arm_dof_adr], dtype=np.float64)

            if estop:
                # Active emergency braking
                self._q_cmd = q_cur.copy()
                self._qd_cmd = np.zeros(6, dtype=np.float64)
                tau_arm = np.clip(bias - (2.8 * self._kd) * qd_cur, self._arm_ctrl_lo, self._arm_ctrl_hi)
            elif not torque_enabled:
                self._q_cmd = q_cur.copy()
                self._qd_cmd = np.zeros(6, dtype=np.float64)
                tau_arm = np.zeros(6, dtype=np.float64)
            elif gc_active:
                self._q_cmd = q_cur.copy()
                self._qd_cmd = np.zeros(6, dtype=np.float64)
                if gc_drag_target is not None and now_mono <= gc_drag_until:
                    # Compliant virtual hand-drag spring (gentle & force-bounded, respects physics/limits)
                    drag_delta = np.clip(gc_drag_target - q_cur, -0.35, 0.35)
                    tau_arm = bias + self._drag_kp * drag_delta - self._drag_kd * qd_cur
                    tau_arm = np.clip(tau_arm, -drag_ctrl_cap, drag_ctrl_cap)
                else:
                    # Pure zero-gravity float with light smooth damping (for 3D viewer Ctrl+drag)
                    tau_arm = np.clip(
                        bias - self._gc_damping * qd_cur, self._arm_ctrl_lo, self._arm_ctrl_hi
                    )
            else:
                # C1 velocity + acceleration bounded reference tracker (eliminates 40Hz/30Hz
                # derivative-kick spikes while anti-windup lead clamp preserves real collision detection).
                err = q_target - self._q_cmd
                a_lim = self._stream_max_acc if stream_mode else self._max_acc
                v_cap = np.full(6, max_vel, dtype=np.float64)
                if stream_mode:
                    v_cap = np.maximum(v_cap, self._stream_vel_cap)
                v_brake = np.sqrt(2.0 * a_lim * np.abs(err))
                v_des = np.sign(err) * np.minimum(np.minimum(v_cap, v_brake), np.abs(err) / dt)
                if stream_mode and np.any(qd_ff != 0.0):
                    v_des = np.clip(v_des + 0.35 * np.clip(qd_ff, -v_cap, v_cap), -v_cap, v_cap)
                self._qd_cmd = self._qd_cmd + np.clip(v_des - self._qd_cmd, -a_lim * dt, a_lim * dt)
                self._q_cmd = np.clip(self._q_cmd + self._qd_cmd * dt, self._arm_jmin, self._arm_jmax)
                # 0.30 rad anti-windup lead clamp (matches rebot_b601.py & ensures blocked joint > 18 Nm)
                self._q_cmd = np.clip(self._q_cmd, q_cur - 0.30, q_cur + 0.30)
                tau_arm = bias + self._kp * (self._q_cmd - q_cur) + self._kd * (self._qd_cmd - qd_cur)
                tau_arm = np.clip(tau_arm, self._arm_ctrl_lo, self._arm_ctrl_hi)

            for i, act_id in enumerate(self._arm_act_ids):
                self._data.ctrl[act_id] = float(tau_arm[i])

            # Gripper symmetric finger control with smooth slew rate (2.2 ratios/s)
            g_diff = g_target - self._gripper_cmd_ratio
            g_step = 2.2 * dt
            if abs(g_diff) > g_step:
                self._gripper_cmd_ratio += math.copysign(g_step, g_diff)
            else:
                self._gripper_cmd_ratio = g_target

            for i, act_id in enumerate(self._finger_act_ids):
                if estop or not torque_enabled:
                    self._data.ctrl[act_id] = 0.0
                else:
                    tgt_m = float(self._finger_signs[i] * self._finger_max_stroke_m * self._gripper_cmd_ratio)
                    cur_m = float(self._data.qpos[self._finger_qpos_adr[i]])
                    vel_m = float(self._data.qvel[self._finger_dof_adr[i]])
                    f_cmd = self._gripper_kp * (tgt_m - cur_m) - self._gripper_kd * vel_m
                    self._data.ctrl[act_id] = float(np.clip(f_cmd, -g_force_lim, g_force_lim))

            # Apply native 3D viewer mouse perturbation force (double-click body + Ctrl+right/left drag)
            self._data.xfrc_applied[:] = 0.0
            if viewer_handle is not None:
                self._mj.mjv_applyPerturbForce(self._model, self._data, viewer_handle.perturb)

            self._mj.mj_step(self._model, self._data)
            qfrc_raw = np.array([float(self._data.qfrc_actuator[a]) for a in self._arm_dof_adr], dtype=np.float64)
            self._tau_lpf = (1.0 - alpha_tau) * self._tau_lpf + alpha_tau * qfrc_raw

    def _detect_gripper_contacts_on_sim_thread(self) -> tuple[float, str | None, int]:
        """Inspect MuJoCo contacts between fingers and desktop objects to return (normal_force_n, obj_id, finger_count)."""
        total_force = 0.0
        obj_fingers: dict[str, set[int]] = {}
        force6 = np.zeros(6, dtype=np.float64)

        for idx in range(int(self._data.ncon)):
            con = self._data.contact[idx]
            b1 = int(self._model.geom_bodyid[con.geom1])
            b2 = int(self._model.geom_bodyid[con.geom2])
            finger_b = b1 if b1 in self._finger_body_ids else (b2 if b2 in self._finger_body_ids else -1)
            other_b = b2 if finger_b == b1 else b1
            if finger_b < 0 or other_b not in self._body_id_to_obj_name:
                continue
            self._mj.mj_contactForce(self._model, self._data, idx, force6)
            fn = float(abs(force6[0]))
            total_force += fn
            obj_name = self._body_id_to_obj_name[other_b]
            obj_fingers.setdefault(obj_name, set()).add(finger_b)

        best_obj: str | None = None
        best_count = 0
        for obj_name, fset in obj_fingers.items():
            if len(fset) > best_count:
                best_obj = obj_name
                best_count = len(fset)
        return total_force, best_obj, best_count

    def _publish_snapshot(self) -> None:
        qpos = [float(self._data.qpos[a]) for a in self._arm_qpos_adr]
        qvel = [float(self._data.qvel[a]) for a in self._arm_dof_adr]
        qfrc = [float(v) for v in self._tau_lpf]

        ee_pos = self._data.xpos[self._ee_body_id]
        ee_rot = self._data.xmat[self._ee_body_id].reshape(3, 3)
        roll, pitch, yaw = _rotmat_to_rpy(ee_rot)

        f_left = float(self._data.qpos[self._finger_qpos_adr[0]])
        f_right = float(self._data.qpos[self._finger_qpos_adr[1]])
        stroke_ratio = (abs(f_left) + abs(f_right)) / max(1e-6, 2.0 * self._finger_max_stroke_m)
        open_ratio = max(0.0, min(1.0, stroke_ratio))
        pos_rad = self._gripper_closed_rad + (self._gripper_open_rad - self._gripper_closed_rad) * open_ratio

        contact_force_n, contact_obj, finger_cnt = self._detect_gripper_contacts_on_sim_thread()
        g_ctrl_force = max(abs(float(self._data.ctrl[self._finger_act_ids[0]])), abs(float(self._data.ctrl[self._finger_act_ids[1]])))
        # Convert finger linear force to equivalent B601 gripper motor torque Nm
        g_torque_nm = round(min(2.2, g_ctrl_force / 18.0), 3)
        is_holding = bool(
            open_ratio < 0.92
            and (
                (finger_cnt >= 2 and contact_force_n >= 0.25)
                or (contact_obj is not None and contact_force_n >= 0.6)
            )
        )

        with self._cmd_lock:
            q_err = float(np.max(np.abs(self._q_target - np.asarray(qpos, dtype=np.float64))))
            estop = self._estop_active
            estop_reason = self._estop_reason
            torque_enabled = self._torque_enabled
            gc_active = self._gravity_comp_active
            gc_payload_kg = self._gc_payload_kg
            gc_gripper_compliant = self._gc_gripper_compliant
            soft_stop = self._soft_stop_requested
            g_max_torque = self._gripper_max_torque_nm
            state_seq = self._state_seq

        max_vel = max((abs(v) for v in qvel), default=0.0)
        is_moving = bool(max_vel > 0.03 or (not estop and not soft_stop and torque_enabled and not gc_active and q_err > 0.02))
        controller_stopped = bool((not is_moving) and max_vel <= 0.035)

        objects_out: list[dict[str, Any]] = []
        for obj_id, bid in self._object_body_ids.items():
            pos = self._data.xpos[bid]
            meta = self._object_meta[obj_id]
            objects_out.append(
                {
                    "object_id": obj_id,
                    "category": meta["category"],
                    "label": meta["label"],
                    "x": round(float(pos[0]), 5),
                    "y": round(float(pos[1]), 5),
                    "z": round(float(pos[2]), 5),
                    "dimensions_m": list(meta["dimensions_m"]),
                    "mass_kg": float(meta["mass_kg"]),
                    "fragile": bool(meta.get("fragile", False)),
                }
            )

        snap = {
            "state_seq": state_seq,
            "sim_time": round(float(self._data.time), 4),
            "wall_time": time.time(),
            "monotonic_time": time.monotonic(),
            "qpos": [round(v, 5) for v in qpos],
            "qvel": [round(v, 5) for v in qvel],
            "qfrc": [round(v, 4) for v in qfrc],
            "ee_pose": {
                "x": round(float(ee_pos[0]), 5),
                "y": round(float(ee_pos[1]), 5),
                "z": round(float(ee_pos[2]), 5),
                "roll": round(roll, 5),
                "pitch": round(pitch, 5),
                "yaw": round(yaw, 5),
            },
            "gripper": {
                "open_ratio": round(open_ratio, 4),
                "position_rad": round(pos_rad, 4),
                "contact_force_n": round(contact_force_n, 3),
                "torque_nm": g_torque_nm if is_holding or open_ratio < 0.95 else 0.0,
                "max_torque_nm": round(g_max_torque, 3),
                "is_holding_detected": is_holding,
                "held_object_hint": contact_obj if is_holding else None,
            },
            "objects": objects_out,
            "is_moving": is_moving,
            "controller_stopped": controller_stopped,
            "estop_active": estop,
            "estop_reason": estop_reason,
            "torque_enabled": torque_enabled,
            "gravity_comp_active": gc_active,
            "gc_payload_kg": round(gc_payload_kg, 4),
            "gripper_compliant": gc_gripper_compliant,
            "joint_limits": {
                "min_rad": [round(float(v), 4) for v in self._arm_jmin],
                "max_rad": [round(float(v), 4) for v in self._arm_jmax],
            },
        }
        with self._state_lock:
            self._snapshot = snap
            self._latest_qpos = self._data.qpos.copy()
            self._latest_sim_time = float(self._data.time)

    def _service_renders_on_sim_thread(self) -> None:
        with self._render_lock:
            if not self._pending_renders:
                return
            batch = list(self._pending_renders)
            self._pending_renders.clear()

        for req in batch:
            try:
                key = (req.width, req.height)
                renderer = self._renderers.get(key)
                if renderer is None:
                    renderer = self._mj.Renderer(self._model, height=req.height, width=req.width)
                    self._renderers[key] = renderer
                if hasattr(renderer, "disable_depth_rendering"):
                    renderer.disable_depth_rendering()
                renderer.update_scene(self._data, camera=req.camera)
                rgb = renderer.render()
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), req.quality])
                if not ok:
                    req.error = "JPEG encoding failed"
                else:
                    req.jpeg_bytes = buf.tobytes()
                    req.sim_time = float(self._data.time)
                    req.hand_eye_mode = self._camera_modes.get(req.camera, "eye_to_hand")
                    if req.include_depth:
                        renderer.enable_depth_rendering()
                        renderer.update_scene(self._data, camera=req.camera)
                        depth_m = renderer.render()
                        renderer.disable_depth_rendering()
                        req.depth_png16_bytes = _encode_depth_png16(depth_m)
                        req.geom_meta = _compute_camera_geometry(
                            self._mj, self._model, self._data, req.camera, req.width, req.height
                        )
                    with self._render_lock:
                        self._render_cache[(req.camera, req.width, req.height)] = (
                            time.monotonic(),
                            req.jpeg_bytes,
                            req.sim_time,
                            req.hand_eye_mode,
                        )
            except Exception as exc:
                req.error = f"MuJoCo render error ({req.camera}): {exc}"
            finally:
                req.event.set()

    def _close_renderers_on_sim_thread(self) -> None:
        for renderer in self._renderers.values():
            try:
                renderer.close()
            except Exception:
                pass
        self._renderers.clear()

    def _run_loop_on_current_thread(self, *, with_viewer: bool = False) -> None:
        if with_viewer:
            with self._render_lock:
                if self._render_worker is None:
                    self._render_worker = _OffscreenRenderProcess(self._xml_path, self._camera_modes)
                worker = self._render_worker
            try:
                worker.start()
            except Exception as exc:
                logger.warning("Failed to pre-start isolated EGL render worker: %s", exc)

        viewer_handle = None
        if with_viewer:
            try:
                import mujoco.viewer as mj_viewer

                viewer_handle = mj_viewer.launch_passive(self._model, self._data)
                logger.info("MuJoCo native 3D interactive viewer launched.")
            except Exception as exc:
                logger.warning("Failed to launch MuJoCo 3D viewer (continuing headless): %s", exc)
                viewer_handle = None

        dt = float(self._model.opt.timestep)
        tick_sec = 0.004  # 250Hz wall-clock wakeup, 2 substeps @ 0.002s = real-time 1.0x
        substeps = max(1, int(round(tick_sec / max(dt, 1e-4))))
        last_viewer_sync = 0.0

        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                if viewer_handle is not None and not viewer_handle.is_running():
                    logger.info("MuJoCo 3D viewer window closed; stopping simulator.")
                    self._stop_event.set()
                    break

                if viewer_handle is not None:
                    with viewer_handle.lock():
                        self._step_physics_on_sim_thread(n_substeps=substeps, viewer_handle=viewer_handle)
                else:
                    self._step_physics_on_sim_thread(n_substeps=substeps)
                self._publish_snapshot()
                self._service_renders_on_sim_thread()

                now = time.perf_counter()
                if viewer_handle is not None and (now - last_viewer_sync) >= (1.0 / 30.0):
                    viewer_handle.sync()
                    last_viewer_sync = now

                elapsed = time.perf_counter() - t0
                sleep_s = tick_sec - elapsed
                if sleep_s > 0.0005:
                    time.sleep(sleep_s)
        finally:
            if viewer_handle is not None:
                try:
                    viewer_handle.close()
                except Exception:
                    pass
            self._close_renderers_on_sim_thread()
            if self._render_worker is not None:
                self._render_worker.close()

    def start_background(self) -> None:
        """Start headless physics + EGL rendering on a dedicated background thread (for tests)."""
        if self._sim_thread is not None and self._sim_thread.is_alive():
            return
        self._stop_event.clear()
        self._sim_thread = threading.Thread(
            target=self._run_loop_on_current_thread,
            kwargs={"with_viewer": False},
            name="rebot-mujoco-sim-engine",
            daemon=True,
        )
        self._sim_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._sim_thread is not None and self._sim_thread.is_alive():
            self._sim_thread.join(timeout=3.0)
        self._sim_thread = None
        if self._render_worker is not None:
            self._render_worker.close()


_DASHBOARD_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>ReBot B601 MuJoCo 独立仿真监控台</title>
<style>
  body { margin:0; font-family: ui-sans-serif, system-ui, sans-serif; background:#0b1120; color:#e2e8f0; }
  header { display:flex; justify-content:space-between; align-items:center; padding:12px 20px; background:#0f172a; border-bottom:1px solid #1e293b; }
  h1 { margin:0; font-size:16px; color:#38bdf8; }
  .btns { display:flex; gap:8px; }
  button { background:#1e293b; color:#e2e8f0; border:1px solid #334155; border-radius:6px; padding:6px 12px; cursor:pointer; font-size:12px; }
  button:hover { background:#334155; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap:12px; padding:14px 20px; }
  .card { background:#111827; border:1px solid #1e293b; border-radius:10px; overflow:hidden; }
  .card h2 { margin:0; padding:8px 12px; font-size:13px; background:#0f172a; border-bottom:1px solid #1e293b; color:#94a3b8; display:flex; justify-content:space-between; align-items:center; }
  .card img { width:100%; display:block; background:#020617; }
  pre { margin:0; padding:12px; font-size:12px; color:#cbd5e1; overflow:auto; max-height:310px; }
  .drag-body { padding:12px 14px; font-size:12px; }
  .tip { background:#0f172a; border:1px solid #1e293b; border-radius:8px; padding:8px 10px; margin-bottom:10px; color:#94a3b8; line-height:1.5; }
  .tip b { color:#e2e8f0; }
  .pill { padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; }
  .pill-on { background:#064e3b; color:#6ee7b7; border:1px solid #10b981; }
  .pill-off { background:#1e293b; color:#94a3b8; border:1px solid #334155; }
  .row { display:grid; grid-template-columns: 44px 1fr 94px; align-items:center; gap:8px; margin:7px 0; }
  .row label { color:#cbd5e1; font-weight:600; }
  .row input[type=range] { width:100%; accent-color:#38bdf8; }
  .row input[type=range]:disabled { opacity:0.4; cursor:not-allowed; }
  .row span { font-family:ui-monospace, monospace; font-size:11.5px; color:#94a3b8; text-align:right; }
</style>
</head>
<body>
<header>
  <h1>Seeed reBot Arm B601-DM · MuJoCo 独立仿真器</h1>
  <div class="btns">
    <button id="btn-gc" onclick="toggleGc()">切换重力补偿拖拽</button>
    <button onclick="fetch('/api/sim/command/reset',{method:'POST'})">重置桌面场景</button>
    <button onclick="fetch('/api/sim/command/clear_estop',{method:'POST'})">清除急停</button>
  </div>
</header>
<div class="grid">
  <div class="card"><h2>第三人称视角 (third_person)</h2><img src="/api/sim/camera/stream?camera=third_person&width=640&height=420&fps=15"/></div>
  <div class="card"><h2>腕部相机视角 (wrist_rgb · VLM/视觉 Tool 主画面)</h2><img src="/api/sim/camera/stream?camera=wrist_rgb&width=640&height=420&fps=15"/></div>
  <div class="card"><h2>俯视桌面视角 (overhead_rgb)</h2><img src="/api/sim/camera/stream?camera=overhead_rgb&width=640&height=420&fps=15"/></div>
</div>
<div class="grid">
  <div class="card">
    <h2>示教 / 自由拖拽虚拟操控台 <span id="gc-badge" class="pill pill-off">位置锁稳中</span></h2>
    <div class="drag-body">
      <div class="tip">
        <b>方式 A（原生 3D 窗口物理手拖）</b>：进入自由拖拽或示教录制后，在 3D 窗<b>双击</b>夹爪或连杆，按住 <b>Ctrl + 右键</b>平移拖拽 / <b>Ctrl + 左键</b>旋转拖拽。<br/>
        <b>方式 B（本页面虚拟滑块，支持 --headless）</b>：在重力补偿拖拽态下直接拖动下方滑块，即可柔顺带动机械臂并被 <code>teach_skill</code> 25Hz 录制或 <code>landmark_manage</code> 采点。
      </div>
      <div id="sliders"></div>
      <div class="row">
        <label>夹爪</label>
        <input id="sl-grip" type="range" min="0" max="1" step="0.02" value="1" disabled oninput="onGripInput(this.value)"/>
        <span id="val-grip">100%</span>
      </div>
    </div>
  </div>
  <div class="card"><h2>实时关节与夹爪物理遥测</h2><pre id="telemetry">Loading...</pre></div>
</div>
<script>
const J_MIN = [-2.80, -3.14, -3.14, -1.87, -1.57, -3.14];
const J_MAX = [ 2.80,  0.00,  0.00,  1.57,  1.57,  3.14];
let curQ = [0, -0.45, -0.55, 0.2, 0, 0];
let gcActive = false;
let dragging = false;
let lastSend = 0;

function initSliders() {
  const wrap = document.getElementById('sliders');
  wrap.innerHTML = '';
  for (let i = 0; i < 6; i++) {
    const row = document.createElement('div');
    row.className = 'row';
    row.innerHTML = `<label>J${i+1}</label><input id="sl-j${i}" type="range" min="${J_MIN[i]}" max="${J_MAX[i]}" step="0.01" value="${curQ[i]}" disabled /><span id="val-j${i}">0.0°</span>`;
    wrap.appendChild(row);
    const inp = row.querySelector('input');
    inp.addEventListener('pointerdown', () => { dragging = true; });
    inp.addEventListener('input', () => {
      curQ[i] = parseFloat(inp.value);
      updateLabel(i, curQ[i]);
      sendDrag(false);
    });
    const finish = () => { dragging = false; sendDrag(true); fetch('/api/sim/command/drag_release', {method:'POST'}).catch(()=>{}); };
    inp.addEventListener('pointerup', finish);
    inp.addEventListener('change', finish);
  }
}
function updateLabel(i, rad) {
  const el = document.getElementById('val-j' + i);
  if (el) el.textContent = `${(rad * 180 / Math.PI).toFixed(1)}° (${rad.toFixed(2)})`;
}
function sendDrag(force) {
  if (!gcActive) return;
  const now = performance.now();
  if (!force && now - lastSend < 30) return;
  lastSend = now;
  fetch('/api/sim/command/drag', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({joints_rad: curQ})
  }).catch(() => {});
}
function onGripInput(val) {
  const r = parseFloat(val);
  document.getElementById('val-grip').textContent = `${Math.round(r * 100)}%`;
  if (!gcActive) return;
  fetch('/api/sim/command/drag', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({gripper_open_ratio: r})
  }).catch(() => {});
}
async function toggleGc() {
  await fetch('/api/sim/command/gravity_comp', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({active: !gcActive})
  });
  poll();
}
initSliders();
async function poll() {
  try {
    const r = await fetch('/api/sim/state');
    const d = await r.json();
    gcActive = Boolean(d.gravity_comp_active);
    const badge = document.getElementById('gc-badge');
    badge.textContent = gcActive ? '重力补偿拖拽中（可拖动）' : '位置锁稳中';
    badge.className = 'pill ' + (gcActive ? 'pill-on' : 'pill-off');
    if (Array.isArray(d.qpos) && d.qpos.length >= 6) {
      for (let i = 0; i < 6; i++) {
        const inp = document.getElementById('sl-j' + i);
        if (inp) {
          inp.disabled = !gcActive;
          if (!dragging) {
            curQ[i] = d.qpos[i];
            inp.value = d.qpos[i];
            updateLabel(i, d.qpos[i]);
          }
        }
      }
    }
    const gInp = document.getElementById('sl-grip');
    if (gInp && d.gripper) {
      gInp.disabled = !gcActive;
      if (!dragging) {
        gInp.value = d.gripper.open_ratio;
        document.getElementById('val-grip').textContent = `${Math.round(d.gripper.open_ratio * 100)}%`;
      }
    }
    document.getElementById('telemetry').textContent = JSON.stringify({
      sim_time: d.sim_time,
      estop_active: d.estop_active,
      gravity_comp_active: d.gravity_comp_active,
      is_moving: d.is_moving,
      qpos_rad: d.qpos,
      qvel_rad_s: d.qvel,
      qfrc_nm: d.qfrc,
      ee_pose_m: d.ee_pose,
      gripper: d.gripper,
      objects: (d.objects || []).map(o => `${o.object_id}(${o.label}): [${o.x.toFixed(3)}, ${o.y.toFixed(3)}, ${o.z.toFixed(3)}]`)
    }, null, 2);
  } catch (e) {}
}
setInterval(poll, 250);
poll();
</script>
</body>
</html>
"""


class MujocoSimHttpServer:
    """Lightweight stdlib HTTP/1.1 keep-alive bridge wrapping `MujocoSimEngine`."""

    def __init__(self, engine: MujocoSimEngine, *, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.engine = engine
        self._host = host
        self._port = int(port)
        self._httpd: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        engine = self.engine

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                logger.debug("sim-http: " + format, *args)

            def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                if not raw:
                    return {}
                return json.loads(raw.decode("utf-8"))

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = parsed.path
                qs = parse_qs(parsed.query)

                if path in ("/", "/viewer"):
                    body = _DASHBOARD_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if path == "/api/sim/health":
                    self._send_json(engine.health_info())
                    return

                if path == "/api/sim/state":
                    self._send_json(engine.get_state_snapshot())
                    return

                if path == "/api/sim/camera/frame":
                    cam = (qs.get("camera") or ["wrist_rgb"])[0]
                    w = int((qs.get("width") or ["640"])[0])
                    h = int((qs.get("height") or ["480"])[0])
                    q = int((qs.get("quality") or ["88"])[0])
                    jpeg, meta = engine.render_camera_jpeg(cam, width=w, height=h, quality=q)
                    if not jpeg:
                        self._send_json({"ok": False, **meta}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.send_header("X-Camera-Name", str(meta.get("camera", cam)))
                    self.send_header("X-Hand-Eye-Mode", str(meta.get("hand_eye_mode", "eye_in_hand")))
                    self.send_header("X-Sim-Time", f"{float(meta.get('sim_time', 0.0)):.4f}")
                    self.end_headers()
                    self.wfile.write(jpeg)
                    return

                if path == "/api/sim/camera/rgbd":
                    cam = (qs.get("camera") or ["wrist_rgb"])[0]
                    w = int((qs.get("width") or ["640"])[0])
                    h = int((qs.get("height") or ["480"])[0])
                    q = int((qs.get("quality") or ["88"])[0])
                    jpeg, depth_png, meta = engine.render_camera_rgbd(cam, width=w, height=h, quality=q)
                    if not jpeg or not depth_png:
                        self._send_json({"ok": False, **meta}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                        return
                    self._send_json(
                        {
                            "ok": True,
                            "rgb_jpeg_b64": base64.b64encode(jpeg).decode("ascii"),
                            "depth_png16_b64": base64.b64encode(depth_png).decode("ascii"),
                            **meta,
                        }
                    )
                    return

                if path == "/api/sim/camera/stream":
                    cam = (qs.get("camera") or ["third_person"])[0]
                    w = int((qs.get("width") or ["640"])[0])
                    h = int((qs.get("height") or ["480"])[0])
                    fps = max(1, min(30, int((qs.get("fps") or ["15"])[0])))
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    interval = 1.0 / fps
                    try:
                        while not engine._stop_event.is_set():
                            t0 = time.monotonic()
                            jpeg, _ = engine.render_camera_jpeg(cam, width=w, height=h, quality=80)
                            if jpeg:
                                header = (
                                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                    + str(len(jpeg)).encode("ascii")
                                    + b"\r\n\r\n"
                                )
                                self.wfile.write(header + jpeg + b"\r\n")
                                self.wfile.flush()
                            rem = interval - (time.monotonic() - t0)
                            if rem > 0.002:
                                time.sleep(rem)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    return

                self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                try:
                    body = self._read_json()
                except Exception as exc:
                    self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                    return

                if path == "/api/sim/command/joints":
                    res = engine.set_joint_target(
                        body.get("joints_rad") or [],
                        max_joint_vel_rad_s=float(body.get("max_joint_vel_rad_s", 0.65)),
                        gripper_open_ratio=body.get("gripper_open_ratio"),
                        gripper_max_torque_nm=body.get("gripper_max_torque_nm"),
                    )
                    self._send_json(res)
                    return

                if path == "/api/sim/command/stream":
                    res = engine.stream_joint_target(
                        body.get("joints_rad") or [],
                        joint_velocities_rad_s=body.get("joint_velocities_rad_s"),
                        max_joint_vel_rad_s=float(body.get("max_joint_vel_rad_s", 1.5)),
                        gripper_open_ratio=body.get("gripper_open_ratio"),
                        gripper_max_torque_nm=body.get("gripper_max_torque_nm"),
                    )
                    self._send_json(res)
                    return

                if path == "/api/sim/command/gripper":
                    res = engine.set_gripper(
                        float(body.get("open_ratio", 1.0)),
                        max_torque_nm=body.get("max_torque_nm"),
                    )
                    self._send_json(res)
                    return

                if path == "/api/sim/command/torque":
                    res = engine.set_torque_enabled(bool(body.get("enabled", True)))
                    self._send_json(res)
                    return

                if path == "/api/sim/command/gravity_comp":
                    res = engine.set_gravity_comp(
                        bool(body.get("active", False)),
                        payload_kg=body.get("payload_kg"),
                        keep_gripper_locked=body.get("keep_gripper_locked"),
                    )
                    self._send_json(res)
                    return

                if path == "/api/sim/command/drag":
                    res = engine.apply_drag_target(
                        joints_rad=body.get("joints_rad"),
                        gripper_open_ratio=body.get("gripper_open_ratio"),
                    )
                    self._send_json(res)
                    return

                if path == "/api/sim/command/drag_release":
                    self._send_json(engine.release_drag_target())
                    return

                if path == "/api/sim/command/stop":
                    res = engine.request_stop(
                        mode=str(body.get("mode", "soft")),
                        reason=str(body.get("reason", "")),
                    )
                    self._send_json(res)
                    return

                if path == "/api/sim/command/clear_estop":
                    self._send_json(engine.clear_estop())
                    return

                if path == "/api/sim/command/reset":
                    self._send_json(engine.request_reset())
                    return

                self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)

        return _Handler

    def start_http_daemon(self) -> str:
        ThreadingHTTPServer.allow_reuse_address = True
        self._httpd = ThreadingHTTPServer((self._host, self._port), self._build_handler())
        self._httpd.daemon_threads = True
        self._http_thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="rebot-mujoco-http-bridge",
            daemon=True,
        )
        self._http_thread.start()
        return self.base_url

    def start_background(self) -> str:
        """Start both headless MuJoCo physics loop & HTTP bridge in background threads (for tests)."""
        self.engine.start_background()
        return self.start_http_daemon()

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._http_thread is not None and self._http_thread.is_alive():
            self._http_thread.join(timeout=2.0)
        self._http_thread = None
        self.engine.stop()


def export_mujoco_scene_calibration(
    *,
    output_path: str | Path,
    model_variant: str = "b601_dm",
    xml_path: str | Path | None = None,
    width: int = 640,
    height: int = 480,
    root_dir: str | Path | None = None,
) -> Path:
    """Compute exact analytical camera intrinsics & hand-eye extrinsics from an MJCF scene and write YAML/JSON."""
    import yaml

    variant = (model_variant or "b601_dm").strip().lower()
    if variant not in SIM_MODEL_PRESETS:
        raise ValueError(f"Unsupported MuJoCo model variant '{variant}'. Available: {sorted(SIM_MODEL_PRESETS)}")
    preset = dict(SIM_MODEL_PRESETS[variant])
    base_dir = Path(root_dir) if root_dir is not None else Path.cwd()
    raw_xml = Path(xml_path) if xml_path else Path(str(preset["xml_path"]))
    if not raw_xml.is_absolute():
        raw_xml = (base_dir / raw_xml).resolve()
    if not raw_xml.is_file():
        raise FileNotFoundError(f"MuJoCo scene XML not found: {raw_xml}")

    try:
        import mujoco
    except ImportError as exc:
        raise RuntimeError(
            "MuJoCo 未安装。请执行：uv sync --extra sim 或 uv run --extra sim rebot-agent sim-mujoco ..."
        ) from exc

    model = mujoco.MjModel.from_xml_path(str(raw_xml))
    data = mujoco.MjData(model)
    ee_body = str(preset.get("ee_body") or "end_link")
    for idx, jname in enumerate(preset.get("arm_joints") or []):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(jname))
        if jid >= 0 and idx < len(preset.get("home_joints_rad") or []):
            data.qpos[int(model.jnt_qposadr[jid])] = float(preset["home_joints_rad"][idx])
    mujoco.mj_forward(model, data)

    cam_mapping = (
        ("wrist_rgb", "camera", "eye_in_hand"),
        ("overhead_rgb", "desk_rgbd_camera", "eye_to_hand"),
    )
    per_camera: dict[str, dict[str, Any]] = {}
    scene_stem = raw_xml.stem
    for mj_cam, periph_id, mode in cam_mapping:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, mj_cam) < 0:
            continue
        geom = _compute_camera_geometry(mujoco, model, data, mj_cam, int(width), int(height), ee_body_name=ee_body)
        mat = geom.get("t_ee_cam_4x4") if mode == "eye_in_hand" else geom.get("t_base_cam_4x4")
        if mat is None:
            continue
        per_camera[periph_id] = {
            "version": f"sim-{scene_stem}-{mj_cam}-nominal",
            "hand_eye_mode": mode,
            "allow_nominal_extrinsics": True,
            "nominal_hand_eye_matrix_4x4": mat,
            "nominal_intrinsics_k": geom["intrinsics_k"],
        }

    payload: dict[str, Any] = {
        "allow_nominal_extrinsics": True,
        "camera_frame": "camera_color_optical_frame",
        "base_frame": "base_link",
        "per_camera": per_camera,
    }
    out = Path(output_path)
    if not out.is_absolute():
        out = (base_dir / out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".json":
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        rel_xml = str(raw_xml)
        try:
            rel_xml = str(raw_xml.relative_to(base_dir.resolve()))
        except ValueError:
            pass
        suggested_cfg = (
            "configs/sim_mujoco_b601_dm_6dof.yaml"
            if raw_xml.name == "b601_dm_complex_6dof.xml"
            else "configs/sim_mujoco_b601_dm.yaml"
        )
        header = (
            f"# Auto-exported MuJoCo simulation analytical camera calibration parameters\n"
            f"# Scene XML : {rel_xml} ({int(width)}x{int(height)})\n"
            f"# Usage     : uv run rebot-agent serve --config {suggested_cfg} --calibration {output_path}\n"
        )
        out.write_text(header + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def run_mujoco_sim_cli(
    *,
    model_variant: str = "b601_dm",
    xml_path: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    headless: bool = False,
    root_dir: str | Path | None = None,
) -> int:
    """Foreground entry point for `rebot-agent sim-mujoco`."""
    use_viewer = (not headless) and bool(os.environ.get("DISPLAY") or sys.platform in ("darwin", "win32"))
    try:
        engine = MujocoSimEngine(
            model_variant=model_variant,
            xml_path=xml_path,
            root_dir=root_dir,
            use_render_subprocess=use_viewer,
        )
    except (RuntimeError, NotImplementedError, FileNotFoundError, ValueError) as exc:
        print(f"[rebot-agent sim-mujoco] 启动失败：{exc}", file=sys.stderr)
        return 1

    server = MujocoSimHttpServer(engine, host=host, port=port)
    url = server.start_http_daemon()

    print("=" * 72, flush=True)
    print(f"Seeed reBot Arm {model_variant.upper()} MuJoCo 独立仿真器已启动", flush=True)
    print(f"  场景模型   : {engine.xml_path}", flush=True)
    print(f"  桥接地址   : {url}", flush=True)
    print(f"  实时监控页 : {url}/  (腕部/俯视/第三人称三视角 + 关节遥测)", flush=True)
    print(f"  3D 交互窗  : {'开启 (mujoco.viewer)' if use_viewer else '无头 EGL 模式 (--headless)'}", flush=True)
    suggested_cfg = (
        "configs/sim_mujoco_b601_dm_6dof.yaml"
        if engine.xml_path.name == "b601_dm_complex_6dof.xml"
        else "configs/sim_mujoco_b601_dm.yaml"
    )
    print("  连接方式   : 在另一个终端运行", flush=True)
    print(f"               uv run rebot-agent serve --config {suggested_cfg}", flush=True)
    print("=" * 72, flush=True)

    def _handle_sig(_signum: int, _frame: Any) -> None:
        engine._stop_event.set()

    prev_int = signal.signal(signal.SIGINT, _handle_sig)
    prev_term = signal.signal(signal.SIGTERM, _handle_sig)
    try:
        engine._run_loop_on_current_thread(with_viewer=use_viewer)
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        server.stop()
    return 0

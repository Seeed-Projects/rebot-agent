"""Remote HTTP-bridged MuJoCo B601 RobotAdapter (ZERO `mujoco` dependency).

Communicates with the standalone MuJoCo simulator process (`rebot-agent sim-mujoco`)
over local HTTP/1.1 keep-alive so real-robot deployments never require `mujoco` or
OpenGL libraries, while exposing identical B601-DM/RS kinematics, presets, safety
settling, gripper contact feedback, and live rendered simulator cameras.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from rebot_agent.core.config import AppConfig, PeripheralConfig
from rebot_agent.hardware.base import (
    DEFAULT_HOME_JOINTS_RAD,
    DEFAULT_LOOK_DESK_JOINTS_RAD,
    DEFAULT_LOOK_FORWARD_JOINTS_RAD,
    DEFAULT_PARK_JOINTS_RAD,
    MotionResult,
    RobotAdapter,
    compose_tcp_pose,
    normalize_joint_zero_offsets,
    normalize_tcp_offset,
    resolve_gripper_torque_limit_nm,
    strip_tcp_pose,
)
from rebot_agent.hardware.kinematics import B601Kinematics, minimum_jerk_points
from rebot_agent.world.models import (
    ArmState,
    GripperFeedback,
    HumanState,
    ObstacleInfo,
    PerceivedObject,
    Pose3D,
    SensorHealth,
)

logger = logging.getLogger("rebot_agent.hardware.mujoco_b601")


class MujocoB601Adapter(RobotAdapter):
    """RobotAdapter bridging `rebot-agent` to a standalone `rebot-agent sim-mujoco` daemon."""

    def __init__(self, config: AppConfig, *, root_dir: str | Path | None = None) -> None:
        self._config = config
        self._root_dir = Path(root_dir) if root_dir is not None else Path.cwd()
        data_path = Path(self._config.system.data_dir)
        self._data_dir = data_path if data_path.is_absolute() else (self._root_dir / data_path)
        self._motion_speed_file = self._data_dir / "b601_motion_speed.json"

        self._lock = threading.RLock()
        self._online = False
        self._motion_dispatch_count = 0
        self._estop_latched = False
        self._hw_estop_active = False
        self._min_state_seq = 0
        self._torque_enabled = True
        self._gravity_comp_active = False
        self._gc_payload_kg = 0.0
        self._gripper_compliant = False
        self._connect_error: str | None = None

        self._peripherals: list[PeripheralConfig] = [
            p.model_copy(deep=True) for p in config.hardware.peripherals
        ]
        self._load_persisted_motion_speed()

        t = self._transport()
        self._base_url = str(t.get("sim_server_url") or "http://127.0.0.1:8765").rstrip("/")
        self._timeout_sec = max(0.5, float(t.get("sim_request_timeout_sec", 3.0)))
        self._client: httpx.Client | None = None
        self._cam_client: httpx.Client | None = None

        # Cached state polled at ~60-100Hz so SafetySupervisor never blocks on HTTP
        home_q = self.get_preset_joints("home") or list(DEFAULT_HOME_JOINTS_RAD)
        self._q = list(home_q)
        self._qd = [0.0] * 6
        self._qfrc = [0.0] * 6
        self._ee_pose: dict[str, float] = {"x": 0.278, "y": 0.0, "z": 0.304, "roll": 0.0, "pitch": 0.1, "yaw": 0.0}
        self._is_moving = False
        self._controller_stopped = True
        self._last_state_mono = time.monotonic()

        default_g_torque, _ = resolve_gripper_torque_limit_nm(t)
        self._gripper_state: dict[str, Any] = {
            "open_ratio": 1.0,
            "position_rad": float(t.get("gripper_open_rad", -4.5)),
            "contact_force_n": 0.0,
            "torque_nm": 0.0,
            "max_torque_nm": default_g_torque,
            "is_holding_detected": False,
            "held_object_hint": None,
        }
        self._objects: list[dict[str, Any]] = []
        self._sim_cameras: list[str] = ["wrist_rgb", "overhead_rgb", "third_person"]
        self._poll_stop = threading.Event()
        self._poll_thread: threading.Thread | None = None

        self._kin: B601Kinematics | None = None
        self._init_kinematics()
        self._dof = int(self._config.hardware.arm_limits.dof)
        self._joint_zero_offsets_rad: list[float] = normalize_joint_zero_offsets(
            self._config.calibration.joint_zero_offsets_rad, dof=self._dof
        )
        self._tcp_offset_xyz_rpy: list[float] = normalize_tcp_offset(
            self._config.calibration.tcp_offset_xyz_rpy
        )

    # --- Properties & Config ---

    @property
    def adapter_name(self) -> str:
        return self._config.hardware.adapter or "mujoco_b601_dm"

    @property
    def is_simulation(self) -> bool:
        # Hard Invariant #8: MuJoCo is simulation and must NEVER claim to be real physical hardware.
        return True

    @property
    def uses_realtime_dynamics(self) -> bool:
        return True

    @property
    def motion_dispatch_count(self) -> int:
        with self._lock:
            return self._motion_dispatch_count

    @property
    def is_gravity_comp_active(self) -> bool:
        with self._lock:
            return self._gravity_comp_active

    @property
    def is_gripper_compliant(self) -> bool:
        with self._lock:
            return self._gripper_compliant

    @property
    def gravity_comp_payload_kg(self) -> float:
        with self._lock:
            return self._gc_payload_kg

    def _transport(self) -> dict[str, Any]:
        return dict(self._config.hardware.transport or {})

    def transport_config(self) -> dict[str, Any]:
        return self._transport()

    def _init_kinematics(self) -> None:
        t = self._transport()
        rel = str(t.get("urdf_path") or "third_party/reBotArm_control_py/urdf/DM/urdf/ReBot_Arm_DM.urdf")
        urdf = Path(rel)
        if not urdf.is_absolute():
            urdf = self._root_dir / urdf
        ee_frame = str(t.get("end_effector_frame") or "end_link")
        if urdf.is_file():
            try:
                self._kin = B601Kinematics(urdf, ee_frame=ee_frame, dof=6, root_dir=self._root_dir)
                logger.info("MujocoB601Adapter kinematics initialized (%s)", self._kin.backend_name)
            except Exception as exc:
                logger.warning("Failed to initialize B601Kinematics from %s: %s", urdf, exc)

    def sync_peripherals(self, peripherals: list[PeripheralConfig]) -> None:
        with self._lock:
            self._peripherals = [p.model_copy(deep=True) for p in peripherals]

    def _peripheral_by_sensor_id_locked(self, sensor_id: str) -> PeripheralConfig | None:
        for p in self._peripherals:
            if getattr(p, "sensor_id", None) == sensor_id:
                return p
        return None

    def is_peripheral_installed(self, peripheral_id_or_kind: str) -> bool:
        with self._lock:
            for p in self._peripherals:
                if p.peripheral_id == peripheral_id_or_kind or p.kind == peripheral_id_or_kind:
                    return bool(p.installed)
            return True

    # --- Speed Config (mirrors ReBotB601Adapter) ---

    def _default_safe_joint_vel(self) -> float:
        return max(0.10, min(self._max_safe_joint_vel(), float(self._transport().get("default_joint_velocity_rad_s", 0.90))))

    def _max_safe_joint_vel(self) -> float:
        lim = float(self._config.hardware.arm_limits.max_joint_velocity_rad_s)
        return max(0.20, min(lim, float(self._transport().get("max_safe_joint_velocity_rad_s", 2.20))))

    def _effective_joint_vel(self, speed_scale: float) -> float:
        base = self._default_safe_joint_vel()
        max_v = self._max_safe_joint_vel()
        return max(0.10, min(max_v, base * max(0.05, min(1.8, float(speed_scale) * 1.4))))

    def _load_persisted_motion_speed(self) -> None:
        if not self._motion_speed_file.is_file():
            return
        try:
            raw = json.loads(self._motion_speed_file.read_text(encoding="utf-8"))
            v = float(raw.get("default_joint_velocity_rad_s"))
            if math.isfinite(v):
                clamped = max(0.10, min(self._max_safe_joint_vel(), v))
                t = dict(self._config.hardware.transport or {})
                t["default_joint_velocity_rad_s"] = round(clamped, 3)
                self._config.hardware.transport = t
        except Exception:
            pass

    def get_motion_speed_config(self) -> dict[str, Any]:
        default_v = self._default_safe_joint_vel()
        max_v = self._max_safe_joint_vel()
        return {
            "default_joint_velocity_rad_s": round(default_v, 3),
            "default_joint_velocity_deg_s": round(math.degrees(default_v), 1),
            "min_joint_velocity_rad_s": 0.10,
            "max_safe_joint_velocity_rad_s": round(max_v, 3),
            "hard_limit_joint_velocity_rad_s": float(self._config.hardware.arm_limits.max_joint_velocity_rad_s),
            "speed_percent": int(round(default_v / max(max_v, 0.01) * 100)),
        }

    def set_motion_speed_config(self, *, default_joint_velocity_rad_s: float) -> dict[str, Any]:
        max_v = self._max_safe_joint_vel()
        clamped = round(max(0.10, min(max_v, float(default_joint_velocity_rad_s))), 3)
        t = dict(self._config.hardware.transport or {})
        t["default_joint_velocity_rad_s"] = clamped
        self._config.hardware.transport = t
        try:
            self._motion_speed_file.parent.mkdir(parents=True, exist_ok=True)
            self._motion_speed_file.write_text(
                json.dumps({"default_joint_velocity_rad_s": clamped}, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass
        return {
            "ok": True,
            "message": f"MuJoCo 仿真基准速度已调整为 {clamped:.2f} rad/s。",
            "speed_config": self.get_motion_speed_config(),
        }

    # --- Connection & Background Telemetry Poller ---

    def _make_client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self._base_url,
            timeout=httpx.Timeout(self._timeout_sec, connect=1.5),
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
        )

    def _apply_state_payload(self, data: dict[str, Any]) -> None:
        now = time.monotonic()
        with self._lock:
            qpos = data.get("qpos")
            if isinstance(qpos, list) and len(qpos) >= 6:
                self._q = [float(v) for v in qpos[:6]]
            qvel = data.get("qvel")
            if isinstance(qvel, list) and len(qvel) >= 6:
                self._qd = [float(v) for v in qvel[:6]]
            qfrc = data.get("qfrc")
            if isinstance(qfrc, list) and len(qfrc) >= 6:
                self._qfrc = [float(v) for v in qfrc[:6]]
            ee = data.get("ee_pose")
            if isinstance(ee, dict):
                self._ee_pose = {k: float(ee.get(k, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
            grip = data.get("gripper")
            if isinstance(grip, dict):
                self._gripper_state = dict(grip)
            objs = data.get("objects")
            if isinstance(objs, list):
                self._objects = list(objs)
            self._is_moving = bool(data.get("is_moving", False))
            self._controller_stopped = bool(data.get("controller_stopped", not self._is_moving))
            payload_seq = int(data.get("state_seq", 0))
            if payload_seq >= self._min_state_seq:
                self._estop_latched = bool(data.get("estop_active", False))
                self._hw_estop_active = bool(data.get("hw_estop_active", False))
                self._gravity_comp_active = bool(data.get("gravity_comp_active", False))
                if "gc_payload_kg" in data:
                    self._gc_payload_kg = float(data.get("gc_payload_kg") or 0.0)
                if "gripper_compliant" in data:
                    self._gripper_compliant = bool(data.get("gripper_compliant", False))
                self._min_state_seq = payload_seq
            self._torque_enabled = bool(data.get("torque_enabled", True))
            self._last_state_mono = now

    def _poll_loop(self) -> None:
        fail_count = 0
        while not self._poll_stop.is_set():
            client = self._client
            if client is None:
                break
            try:
                resp = client.get("/api/sim/state")
                if resp.status_code == 200:
                    self._apply_state_payload(resp.json())
                    fail_count = 0
                    with self._lock:
                        self._online = True
                        self._connect_error = None
                else:
                    fail_count += 1
            except Exception as exc:
                fail_count += 1
                if fail_count >= 15:
                    with self._lock:
                        self._online = False
                        self._connect_error = f"与 MuJoCo 仿真进程失联 ({self._base_url}): {exc}"
            self._poll_stop.wait(0.015)

    def connect(self) -> None:
        self._base_url = str(self._transport().get("sim_server_url") or self._base_url).rstrip("/")
        self._poll_stop.set()
        if self._poll_thread is not None and self._poll_thread.is_alive():
            self._poll_thread.join(timeout=1.0)
        if self._client is not None:
            self._client.close()
        if self._cam_client is not None:
            self._cam_client.close()

        client = self._make_client()
        cam_client = self._make_client()
        try:
            resp = client.get("/api/sim/health")
            resp.raise_for_status()
            health = resp.json()
            st_resp = client.get("/api/sim/state")
            st_resp.raise_for_status()
            st_data = st_resp.json()
        except Exception as exc:
            client.close()
            cam_client.close()
            hint = (
                f"无法连接独立 MuJoCo 仿真服务 ({self._base_url}): {exc}。"
                "请先在另一个终端启动仿真器：uv run --extra sim rebot-agent sim-mujoco"
            )
            with self._lock:
                self._online = False
                self._connect_error = hint
            raise RuntimeError(hint) from exc

        with self._lock:
            self._client = client
            self._cam_client = cam_client
            self._sim_cameras = list(health.get("cameras") or self._sim_cameras)
            self._online = True
            self._connect_error = None
        self._apply_state_payload(st_data)

        self._poll_stop.clear()
        self._poll_thread = threading.Thread(
            target=self._poll_loop,
            name="rebot-mujoco-telemetry-poller",
            daemon=True,
        )
        self._poll_thread.start()
        logger.info("Connected to standalone MuJoCo simulator at %s (cameras=%s)", self._base_url, self._sim_cameras)

    def disconnect(self) -> None:
        self._poll_stop.set()
        if self._poll_thread is not None and self._poll_thread.is_alive():
            self._poll_thread.join(timeout=1.5)
        self._poll_thread = None
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
        if self._cam_client is not None:
            try:
                self._cam_client.close()
            except Exception:
                pass
            self._cam_client = None
        with self._lock:
            self._online = False
            self._is_moving = False
            self._controller_stopped = True

    def is_online(self) -> bool:
        with self._lock:
            return self._online

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        client = self._client
        if client is None or not self.is_online():
            return {"ok": False, "message": f"MuJoCo simulator offline ({self._base_url})"}
        try:
            resp = client.post(path, json=payload)
            if resp.status_code == 200:
                return resp.json()
            return {"ok": False, "message": f"HTTP {resp.status_code}: {resp.text[:200]}"}
        except Exception as exc:
            return {"ok": False, "message": f"MuJoCo bridge request failed: {exc}"}

    # --- Telemetry Reads ---

    def forward_kinematics(self, joints_rad: list[float]) -> Pose3D | None:
        if self._kin is None:
            return None
        try:
            xyz, rpy = self._kin.fk([float(v) for v in joints_rad[: self._dof]])
            return Pose3D(
                x=float(xyz[0]),
                y=float(xyz[1]),
                z=float(xyz[2]),
                roll=float(rpy[0]),
                pitch=float(rpy[1]),
                yaw=float(rpy[2]),
                frame_id="base_link",
                unit="m",
                source="mujoco_fk",
            )
        except Exception:
            return None

    def calibratable_zero_offset_joint_indices(self) -> list[int]:
        return [i for i in range(1, min(4, self._dof))] if self._kin is not None else []

    def get_joint_zero_offsets(self) -> list[float]:
        with self._lock:
            return list(self._joint_zero_offsets_rad)

    def set_joint_zero_offsets(self, offsets_rad: list[float]) -> list[float]:
        clean = normalize_joint_zero_offsets(offsets_rad, dof=self._dof)
        with self._lock:
            self._joint_zero_offsets_rad = clean
        return list(clean)

    def get_tcp_offset(self) -> list[float]:
        with self._lock:
            return list(self._tcp_offset_xyz_rpy)

    def set_tcp_offset(self, xyz_rpy: list[float]) -> list[float]:
        clean = normalize_tcp_offset(xyz_rpy)
        with self._lock:
            self._tcp_offset_xyz_rpy = clean
        return list(clean)

    def read_arm_state(self) -> ArmState:
        with self._lock:
            ee = dict(self._ee_pose)
            q_cur = list(self._q)
            qd_cur = list(self._qd)
            qfrc_cur = list(self._qfrc)
            dq = list(self._joint_zero_offsets_rad)
            tcp_off = list(self._tcp_offset_xyz_rpy)
            g_open = float(self._gripper_state.get("open_ratio", 1.0))
            is_moving = self._is_moving
            ctrl_stopped = self._controller_stopped
            sampled_at = self._last_state_mono

        if self._kin is not None and any(abs(v) > 1e-9 for v in dq):
            try:
                ee_xyz, ee_rpy = self._kin.fk([q_cur[i] + dq[i] for i in range(len(q_cur))])
                ee = {
                    "x": ee_xyz[0],
                    "y": ee_xyz[1],
                    "z": ee_xyz[2],
                    "roll": ee_rpy[0],
                    "pitch": ee_rpy[1],
                    "yaw": ee_rpy[2],
                }
            except Exception:
                pass
        if any(abs(v) > 1e-9 for v in tcp_off):
            txyz, trpy = compose_tcp_pose(
                [ee["x"], ee["y"], ee["z"]],
                [ee["roll"], ee["pitch"], ee["yaw"]],
                tcp_off,
            )
            ee = {
                "x": txyz[0],
                "y": txyz[1],
                "z": txyz[2],
                "roll": trpy[0],
                "pitch": trpy[1],
                "yaw": trpy[2],
            }

        return ArmState(
            joint_positions_rad=q_cur,
            joint_velocities_rad_s=qd_cur,
            joint_torques_nm=qfrc_cur,
            ee_pose=Pose3D(
                x=round(ee["x"], 5),
                y=round(ee["y"], 5),
                z=round(ee["z"], 5),
                roll=round(ee["roll"], 5),
                pitch=round(ee["pitch"], 5),
                yaw=round(ee["yaw"], 5),
                frame_id="base_link",
                unit="m",
                sampled_at=sampled_at,
                source="mujoco_fk",
                calibration_version=self._config.calibration.camera_to_base_version,
            ),
            gripper_open_ratio=g_open,
            is_moving=is_moving,
            controller_stopped=ctrl_stopped,
            mode="mujoco_simulation",
            sampled_at=sampled_at,
            source="mujoco_sim",
        )

    def _expose_ground_truth_objects(self) -> bool:
        """Whether MuJoCo may expose simulator ground-truth object poses / held hints.

        Defaults to False so MuJoCo honestly matches a real monocular-wrist B601-DM and
        forces perception/grasping through rendered camera frames (grasp_object / VLM).
        """
        return bool(self._transport().get("expose_ground_truth_objects", False))

    def read_gripper_feedback(self) -> GripperFeedback:
        with self._lock:
            g = self._gripper_state
            expose_gt = self._expose_ground_truth_objects()
            return GripperFeedback(
                open_ratio=float(g.get("open_ratio", 1.0)),
                contact_force_n=float(g.get("contact_force_n", 0.0)),
                is_holding_detected=bool(g.get("is_holding_detected", False)),
                held_object_hint=g.get("held_object_hint") if expose_gt else None,
                position_rad=float(g["position_rad"]) if g.get("position_rad") is not None else None,
                torque_nm=float(g.get("torque_nm", 0.0)),
                max_torque_nm=float(g.get("max_torque_nm", 0.9)),
                temperature_c=28.0,
                thermal_derated=False,
                sampled_at=self._last_state_mono,
                source="mujoco_gripper_contact",
            )

    def read_obstacles(self) -> list[ObstacleInfo]:
        return []

    def read_human_state(self) -> HumanState:
        return HumanState(detected=False, min_distance_m=9.9, sampled_at=time.monotonic())

    def read_sensor_health(self) -> dict[str, SensorHealth]:
        with self._lock:
            now = time.monotonic()
            online = self._online
            sensors: dict[str, SensorHealth] = {}
            for periph in self._peripherals:
                sid = getattr(periph, "sensor_id", None)
                if not sid:
                    continue
                if not periph.installed:
                    sensors[sid] = SensorHealth(
                        sensor_id=sid,
                        status="not_installed",
                        safety_critical=False,
                        fps=0.0,
                        last_heartbeat=now,
                        error_message=f"Peripheral '{sid}' is not installed",
                    )
                elif not online:
                    sensors[sid] = SensorHealth(
                        sensor_id=sid,
                        status="offline",
                        safety_critical=bool(periph.safety_critical),
                        fps=0.0,
                        last_heartbeat=0.0,
                        error_message=self._connect_error or "MuJoCo simulator offline",
                    )
                else:
                    sensors[sid] = SensorHealth(
                        sensor_id=sid,
                        status="online",
                        safety_critical=bool(periph.safety_critical),
                        fps=60.0 if sid == "arm_controller" else 30.0,
                        last_heartbeat=self._last_state_mono,
                    )
            if "arm_controller" not in sensors:
                sensors["arm_controller"] = SensorHealth(
                    sensor_id="arm_controller",
                    status="online" if online else "offline",
                    safety_critical=True,
                    fps=60.0 if online else 0.0,
                    last_heartbeat=self._last_state_mono if online else 0.0,
                )
            return sensors

    def capture_camera_objects(self) -> list[PerceivedObject]:
        if not self.is_peripheral_installed("camera"):
            raise RuntimeError("Camera peripheral is not installed on this robot.")
        if not self._expose_ground_truth_objects():
            # Honest real-hardware parity: monocular wrist RGB camera has no built-in 3D oracle.
            return []
        with self._lock:
            if not self._online:
                return []
            now = self._last_state_mono
            out: list[PerceivedObject] = []
            for item in self._objects:
                out.append(
                    PerceivedObject(
                        object_id=str(item["object_id"]),
                        category=str(item.get("category", "object")),
                        label=str(item.get("label", item["object_id"])),
                        pose=Pose3D(
                            x=float(item["x"]),
                            y=float(item["y"]),
                            z=float(item["z"]),
                            frame_id=self._config.calibration.base_frame,
                            unit="m",
                            sampled_at=now,
                            source="mujoco_scene",
                            calibration_version=self._config.calibration.camera_to_base_version,
                        ),
                        dimensions_m=list(item.get("dimensions_m") or [0.04, 0.04, 0.04]),
                        mass_kg=float(item.get("mass_kg", 0.05)),
                        confidence=0.98,
                        graspable=True,
                        fragile=bool(item.get("fragile", False)),
                        sampled_at=now,
                        source="mujoco_scene",
                        ttl_sec=self._config.world.object_ttl_sec,
                    )
                )
            return out

    # --- Rendered Camera Frame Bridge ---

    def render_camera_frame(
        self,
        camera_name: str,
        width: int,
        height: int,
        *,
        include_depth: bool = False,
    ) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any]]:
        client = self._cam_client
        if client is None or not self.is_online():
            return None, None, {
                "live": False,
                "error": self._connect_error or f"MuJoCo 仿真进程未连接 ({self._base_url})，请先运行 `uv run --extra sim rebot-agent sim-mujoco`。",
            }
        try:
            if include_depth:
                resp = client.get(
                    "/api/sim/camera/rgbd",
                    params={"camera": camera_name, "width": int(width), "height": int(height), "quality": 88},
                )
                if resp.status_code != 200:
                    return None, None, {"live": False, "error": f"MuJoCo RGB-D 渲染失败 (HTTP {resp.status_code})"}
                data = resp.json()
                if not data.get("ok"):
                    return None, None, {"live": False, "error": str(data.get("error") or "MuJoCo RGB-D 渲染失败")}
                rgb_raw = base64.b64decode(data["rgb_jpeg_b64"])
                depth_raw = base64.b64decode(data["depth_png16_b64"])
                bgr = cv2.imdecode(np.frombuffer(rgb_raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                depth_u16 = cv2.imdecode(np.frombuffer(depth_raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if bgr is None or depth_u16 is None:
                    return None, None, {"live": False, "error": "MuJoCo RGB-D 帧解码失败"}
                scale = float(data.get("depth_scale_m", 0.0001))
                depth_m = depth_u16.astype(np.float32) * np.float32(scale)
                return bgr, depth_m, {
                    "live": True,
                    "camera": str(data.get("camera", camera_name)),
                    "hand_eye_mode": str(data.get("hand_eye_mode", "eye_in_hand")),
                    "sim_time": float(data.get("sim_time", 0.0) or 0.0),
                    "depth_scale_m": scale,
                    "fovy_deg": data.get("fovy_deg"),
                    "intrinsics_k": data.get("intrinsics_k"),
                    "t_ee_cam_4x4": data.get("t_ee_cam_4x4"),
                    "t_base_cam_4x4": data.get("t_base_cam_4x4"),
                }

            resp = client.get(
                "/api/sim/camera/frame",
                params={"camera": camera_name, "width": int(width), "height": int(height), "quality": 88},
            )
            if resp.status_code != 200 or not resp.content:
                return None, None, {"live": False, "error": f"MuJoCo 相机渲染失败 (HTTP {resp.status_code})"}
            arr = np.frombuffer(resp.content, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                return None, None, {"live": False, "error": "MuJoCo 相机帧 JPEG 解码失败"}
            return bgr, None, {
                "live": True,
                "camera": resp.headers.get("X-Camera-Name", camera_name),
                "hand_eye_mode": resp.headers.get("X-Hand-Eye-Mode", "eye_in_hand"),
                "sim_time": float(resp.headers.get("X-Sim-Time", "0.0") or 0.0),
            }
        except Exception as exc:
            return None, None, {"live": False, "error": f"无法获取 MuJoCo 仿真画面: {exc}"}

    # --- Motion Primitives ---

    def _plan_clearance_waypoints(self, q_start: np.ndarray, q_end: np.ndarray) -> list[np.ndarray]:
        """Mirror B601-DM J3 clearance unfold/fold staging to prevent wrist/J2 collision near park."""
        raw_clr = self._transport().get("unfold_j3_clearance_rad")
        if raw_clr is None:
            return [q_end]
        j3_clr = float(raw_clr)
        park_q = np.asarray(self.get_preset_joints("park") or DEFAULT_PARK_JOINTS_RAD, dtype=np.float64)
        start_near_park = float(np.max(np.abs(q_start[1:4] - park_q[1:4]))) < 0.12
        end_near_park = float(np.max(np.abs(q_end[1:4] - park_q[1:4]))) < 0.12

        if start_near_park and not end_near_park and q_end[2] < j3_clr:
            mid = q_start.copy()
            mid[2] = j3_clr
            return [mid, q_end]
        if end_near_park and not start_near_park and q_start[2] < j3_clr:
            mid = q_end.copy()
            mid[2] = j3_clr
            return [mid, q_end]
        return [q_end]

    def _execute_joint_trajectory(
        self,
        q_target: list[float],
        *,
        speed_scale: float = 0.5,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        with self._lock:
            if not self._online:
                return MotionResult(ok=False, message="MuJoCo simulator offline")
            if self._estop_latched or self._hw_estop_active:
                return MotionResult(ok=False, message="E-Stop latched; motion rejected")
            self._motion_dispatch_count += 1
            q_cur = np.asarray(self._q, dtype=np.float64)

        lim = self._config.hardware.arm_limits
        q_lo = np.asarray(lim.joint_min_rad[:6], dtype=np.float64)
        q_hi = np.asarray(lim.joint_max_rad[:6], dtype=np.float64)
        q_goal = np.clip(np.asarray(q_target[:6], dtype=np.float64), q_lo, q_hi)
        eff_vel = self._effective_joint_vel(speed_scale)
        first_motion_at = time.monotonic()

        waypoints = self._plan_clearance_waypoints(q_cur, q_goal)
        seg_start = q_cur
        step_hz = 40.0
        dt = 1.0 / step_hz

        for wp in waypoints:
            traj, _dur = minimum_jerk_points(
                seg_start, wp, max_joint_vel_rad_s=eff_vel, step_hz=step_hz, min_duration_sec=0.18
            )
            for idx in range(len(traj)):
                if self._estop_latched or self._hw_estop_active:
                    return MotionResult(
                        ok=False,
                        message="Motion preempted by E-Stop",
                        first_motion_at=first_motion_at,
                    )
                if cancel_event is not None and cancel_event.is_set():
                    self.soft_stop()
                    return MotionResult(
                        ok=False,
                        message="Motion cancelled",
                        first_motion_at=first_motion_at,
                        details={"cancelled": True},
                    )
                pt = traj[idx]
                reply = self._post(
                    "/api/sim/command/joints",
                    {"joints_rad": [float(v) for v in pt], "max_joint_vel_rad_s": max(eff_vel * 1.15, 0.35)},
                )
                if not reply.get("ok"):
                    return MotionResult(
                        ok=False,
                        message=str(reply.get("message") or "MuJoCo joint command rejected"),
                        first_motion_at=first_motion_at,
                    )
                if idx + 1 < len(traj):
                    time.sleep(dt)
            seg_start = wp

        # Wait briefly for physical convergence to final waypoint
        settle_deadline = time.monotonic() + 2.5
        while time.monotonic() < settle_deadline:
            if self._estop_latched or self._hw_estop_active:
                return MotionResult(ok=False, message="Motion preempted by E-Stop", first_motion_at=first_motion_at)
            if cancel_event is not None and cancel_event.is_set():
                self.soft_stop()
                return MotionResult(
                    ok=False,
                    message="Motion cancelled",
                    first_motion_at=first_motion_at,
                    details={"cancelled": True},
                )
            with self._lock:
                err = float(np.max(np.abs(np.asarray(self._q) - q_goal)))
                vel = max((abs(v) for v in self._qd), default=0.0)
            if err <= 0.035 and vel <= 0.06:
                break
            time.sleep(0.02)

        return MotionResult(
            ok=True,
            message="MuJoCo joints reached",
            first_motion_at=first_motion_at,
            details={"joints": list(self._q)},
        )

    def move_joints(
        self,
        joints_rad: list[float],
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        return self._execute_joint_trajectory(joints_rad, speed_scale=speed_scale, cancel_event=cancel_event)

    def _solve_pose_ik(
        self,
        pose: Pose3D,
        *,
        q_seed: list[float] | None = None,
        require_orientation: bool = False,
    ) -> tuple[bool, list[float], float, str]:
        if self._kin is None:
            return False, [], float("inf"), "B601 kinematics URDF not initialized for move_pose IK"
        with self._lock:
            q_seed_raw = list(q_seed) if q_seed is not None else list(self._q)
            dq = list(self._joint_zero_offsets_rad)
            tcp_off = list(self._tcp_offset_xyz_rpy)
        q_seed_kin = [q_seed_raw[i] + dq[i] for i in range(len(q_seed_raw))]
        use_rpy = (
            require_orientation
            or abs(pose.roll) > 1e-5
            or abs(pose.pitch) > 1e-5
            or abs(pose.yaw) > 1e-5
        )
        rpy: list[float] | None = [pose.roll, pose.pitch, pose.yaw] if use_rpy else None
        target_xyz = [pose.x, pose.y, pose.z]
        if any(abs(v) > 1e-9 for v in tcp_off):
            if rpy is None:
                cur_ee_xyz, cur_ee_rpy = self._kin.fk(q_seed_kin)
                _, rpy = compose_tcp_pose(cur_ee_xyz, cur_ee_rpy, tcp_off)
            target_xyz, rpy = strip_tcp_pose(target_xyz, rpy, tcp_off)
        ok_ik, q_kin_sol, err = self._kin.ik(
            target_xyz, rpy, q_seed_kin, require_orientation=require_orientation
        )
        if not ok_ik:
            mode_tag = "6-DoF orientation " if require_orientation else ""
            return (
                False,
                [],
                err,
                f"B601 {mode_tag}IK failed to reach ({pose.x:.3f}, {pose.y:.3f}, {pose.z:.3f})m (err={err:.4f})",
            )
        q_sol = [float(q_kin_sol[i]) - dq[i] for i in range(len(q_kin_sol))]
        limits = self._config.hardware.arm_limits
        for i, qv in enumerate(q_sol):
            if i < len(limits.joint_min_rad) and i < len(limits.joint_max_rad):
                if qv < float(limits.joint_min_rad[i]) - 0.02 or qv > float(limits.joint_max_rad[i]) + 0.02:
                    return False, [], err, f"Solved IK joint{i + 1}={qv:.3f} violates limits"
        return True, q_sol, err, "OK"

    def check_pose_reachable(
        self,
        pose: Pose3D,
        *,
        require_orientation: bool = False,
    ) -> bool:
        ok, _q, _err, _msg = self._solve_pose_ik(pose, require_orientation=require_orientation)
        return ok

    def solve_pose_ik(
        self,
        pose: Pose3D,
        *,
        q_seed: list[float] | None = None,
        require_orientation: bool = False,
    ) -> tuple[bool, list[float], float]:
        from rebot_agent.hardware.kinematics import joint_limit_margin_score

        ok, q_sol, _err, _msg = self._solve_pose_ik(
            pose, q_seed=q_seed, require_orientation=require_orientation
        )
        if not ok:
            return False, [], 0.0
        limits = self._config.hardware.arm_limits
        margin = joint_limit_margin_score(
            q_sol, joint_min=limits.joint_min_rad, joint_max=limits.joint_max_rad
        )
        q_ref = list(q_seed) if q_seed is not None else list(self._q)
        delta = math.sqrt(sum((a - b) ** 2 for a, b in zip(q_sol, q_ref, strict=False)))
        quality = max(0.0, min(1.0, 0.65 * margin + 0.35 * math.exp(-0.35 * delta)))
        return True, q_sol, quality

    def move_pose(
        self,
        pose: Pose3D,
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
        require_orientation: bool = False,
    ) -> MotionResult:
        ok_ik, q_sol, _err, err_msg = self._solve_pose_ik(pose, require_orientation=require_orientation)
        if not ok_ik:
            return MotionResult(ok=False, message=err_msg)
        return self._execute_joint_trajectory(q_sol, speed_scale=speed_scale, cancel_event=cancel_event)

    def stream_joint_target(
        self,
        joints_rad: list[float],
        *,
        speed_scale: float = 1.0,
        joint_velocities_rad_s: list[float] | None = None,
        gripper_open_ratio: float | None = None,
        gripper_max_torque_nm: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        first_motion_at = time.monotonic()
        with self._lock:
            if not self._online:
                return MotionResult(ok=False, message="MuJoCo simulator offline")
            if self._estop_latched or self._hw_estop_active:
                return MotionResult(ok=False, message="E-Stop latched; motion rejected")
            if cancel_event is not None and cancel_event.is_set():
                return MotionResult(
                    ok=False,
                    message="Streaming joint motion cancelled",
                    first_motion_at=first_motion_at,
                    details={"cancelled": True},
                )
            self._motion_dispatch_count += 1

        eff_vel = max(0.3, self._effective_joint_vel(speed_scale) * 1.8)
        payload: dict[str, Any] = {
            "joints_rad": [float(v) for v in joints_rad[:6]],
            "max_joint_vel_rad_s": eff_vel,
        }
        if joint_velocities_rad_s is not None and len(joint_velocities_rad_s) >= 6:
            payload["joint_velocities_rad_s"] = [float(v) for v in joint_velocities_rad_s[:6]]
        if gripper_open_ratio is not None:
            payload["gripper_open_ratio"] = max(0.0, min(1.0, float(gripper_open_ratio)))
        if gripper_max_torque_nm is not None:
            eff_tau, _ = resolve_gripper_torque_limit_nm(
                self._transport(), max_torque_nm=gripper_max_torque_nm, clamp_to_safe=True
            )
            payload["gripper_max_torque_nm"] = eff_tau

        reply = self._post("/api/sim/command/stream", payload)
        return MotionResult(
            ok=bool(reply.get("ok")),
            message=str(reply.get("message") or ("Streaming joint target applied" if reply.get("ok") else "Stream failed")),
            first_motion_at=first_motion_at,
            details={"joints": [float(v) for v in joints_rad[:6]]},
        )

    def set_gripper(
        self,
        open_ratio: float,
        *,
        target_object_id: str | None = None,
        max_torque_nm: float | None = None,
    ) -> MotionResult:
        _ = target_object_id
        with self._lock:
            if not self._online:
                return MotionResult(ok=False, message="MuJoCo simulator offline")
            if not self.is_peripheral_installed("gripper"):
                return MotionResult(ok=False, message="Gripper is not installed")
            if self._estop_latched or self._hw_estop_active:
                return MotionResult(ok=False, message="E-Stop latched; gripper command rejected")
            self._motion_dispatch_count += 1

        clamped = max(0.0, min(1.0, float(open_ratio)))
        eff_tau, _ = resolve_gripper_torque_limit_nm(
            self._transport(), max_torque_nm=max_torque_nm, clamp_to_safe=True
        )
        first_motion_at = time.monotonic()
        reply = self._post("/api/sim/command/gripper", {"open_ratio": clamped, "max_torque_nm": eff_tau})
        if not reply.get("ok"):
            return MotionResult(ok=False, message=str(reply.get("message") or "Gripper command failed"))

        # Wait briefly for physical finger motion / contact stabilization
        deadline = time.monotonic() + 0.8
        while time.monotonic() < deadline:
            time.sleep(0.03)
            with self._lock:
                cur_open = float(self._gripper_state.get("open_ratio", 1.0))
                holding = bool(self._gripper_state.get("is_holding_detected", False))
            if abs(cur_open - clamped) <= 0.04 or (clamped < 0.5 and holding):
                break

        return MotionResult(
            ok=True,
            message=f"MuJoCo gripper set to {clamped:.2f}",
            first_motion_at=first_motion_at,
            details={"open_ratio": clamped, "max_torque_nm": eff_tau},
        )

    def home(self, *, speed_scale: float = 1.0, cancel_event: threading.Event | None = None) -> MotionResult:
        q = self.get_preset_joints("home") or list(DEFAULT_HOME_JOINTS_RAD)
        return self._execute_joint_trajectory(q, speed_scale=speed_scale, cancel_event=cancel_event)

    def park(self, *, speed_scale: float = 0.5, cancel_event: threading.Event | None = None) -> MotionResult:
        q = self.get_preset_joints("park") or list(DEFAULT_PARK_JOINTS_RAD)
        return self._execute_joint_trajectory(q, speed_scale=speed_scale, cancel_event=cancel_event)

    def look_desk(self, *, speed_scale: float = 0.5, cancel_event: threading.Event | None = None) -> MotionResult:
        q = self.get_preset_joints("look_desk") or list(DEFAULT_LOOK_DESK_JOINTS_RAD)
        return self._execute_joint_trajectory(q, speed_scale=speed_scale, cancel_event=cancel_event)

    def look_forward(self, *, speed_scale: float = 0.5, cancel_event: threading.Event | None = None) -> MotionResult:
        q = self.get_preset_joints("look_forward") or list(DEFAULT_LOOK_FORWARD_JOINTS_RAD)
        return self._execute_joint_trajectory(q, speed_scale=speed_scale, cancel_event=cancel_event)

    # --- Safety Stop Primitives ---

    def soft_stop(self) -> float:
        ts = time.monotonic()
        self._post("/api/sim/command/stop", {"mode": "soft"})
        return ts

    def emergency_stop(self, reason: str) -> tuple[float, float]:
        ts = time.monotonic()
        with self._lock:
            self._estop_latched = True
        reply = self._post("/api/sim/command/stop", {"mode": "estop", "reason": reason})
        seq = int(reply.get("state_seq", 0)) if isinstance(reply, dict) else 0
        with self._lock:
            self._estop_latched = True
            if seq > self._min_state_seq:
                self._min_state_seq = seq
        return ts, 2.5

    def is_hardware_estop_active(self) -> bool:
        with self._lock:
            return self._hw_estop_active

    def clear_estop_latch(self) -> None:
        reply = self._post("/api/sim/command/clear_estop", {})
        seq = int(reply.get("state_seq", 0)) if isinstance(reply, dict) else 0
        with self._lock:
            self._estop_latched = False
            self._hw_estop_active = False
            if seq > self._min_state_seq:
                self._min_state_seq = seq

    # --- Diagnostics, Torque & Gravity-Comp Hooks ---

    def set_torque_enabled(self, enabled: bool) -> dict[str, Any]:
        res = self._post("/api/sim/command/torque", {"enabled": bool(enabled)})
        if res.get("ok"):
            with self._lock:
                self._torque_enabled = bool(enabled)
        return {
            "ok": bool(res.get("ok")),
            "torque_enabled": self._torque_enabled,
            "message": "MuJoCo 电机力矩已切换。" if res.get("ok") else str(res.get("message", "操作失败")),
        }

    def enter_gravity_compensation(
        self,
        *,
        kp: float | None = None,
        kd: float | None = None,
        tau_scale: list[float] | None = None,
        transition_duration: float | None = None,
        park_first: bool = True,
        payload_kg: float = 0.0,
        keep_gripper_locked: bool = False,
    ) -> dict[str, Any]:
        _ = (kp, kd, tau_scale, transition_duration, park_first)
        eff_payload = max(0.0, min(1.20, float(payload_kg or 0.0)))
        res = self._post(
            "/api/sim/command/gravity_comp",
            {
                "active": True,
                "payload_kg": eff_payload,
                "keep_gripper_locked": bool(keep_gripper_locked),
            },
        )
        ok = bool(res.get("ok"))
        seq = int(res.get("state_seq", 0)) if isinstance(res, dict) else 0
        if ok:
            with self._lock:
                self._gravity_comp_active = True
                self._gc_payload_kg = eff_payload
                self._gripper_compliant = not bool(keep_gripper_locked)
                if seq > self._min_state_seq:
                    self._min_state_seq = seq
        return {
            "ok": ok,
            "gravity_comp_active": ok,
            "payload_kg": eff_payload,
            "gripper_compliant": (not bool(keep_gripper_locked)) if ok else False,
            "message": (
                "MuJoCo 已切入重力补偿示教模式（可在 3D 窗口双击连杆 + Ctrl+右键拖拽，或在 :8765 监控页拖动滑块）。"
                if ok
                else str(res.get("message", "切换失败"))
            ),
        }

    def pause_gravity_compensation(self) -> dict[str, Any]:
        with self._lock:
            payload_now = self._gc_payload_kg
        res = self._post(
            "/api/sim/command/gravity_comp",
            {"active": False, "payload_kg": payload_now},
        )
        ok = bool(res.get("ok"))
        seq = int(res.get("state_seq", 0)) if isinstance(res, dict) else 0
        if ok:
            with self._lock:
                self._gravity_comp_active = False
                self._gripper_compliant = False
                if seq > self._min_state_seq:
                    self._min_state_seq = seq
        return {
            "ok": ok,
            "gravity_comp_active": False,
            "message": "MuJoCo 已原地锁稳当前姿态（暂停拖拽）。" if ok else str(res.get("message", "暂停失败")),
        }

    def resume_gravity_compensation(self) -> dict[str, Any]:
        with self._lock:
            payload_now = self._gc_payload_kg
            keep_locked = not self._gripper_compliant
        return self.enter_gravity_compensation(
            payload_kg=payload_now,
            keep_gripper_locked=keep_locked,
            park_first=False,
        )

    def set_gravity_comp_payload(
        self,
        payload_kg: float,
        *,
        ramp_duration: float = 0.40,
        apply_safety_scale: bool = True,
    ) -> dict[str, Any]:
        _ = ramp_duration
        raw = float(payload_kg)
        if not math.isfinite(raw) or raw < 0.0 or raw > 1.20:
            return {"ok": False, "payload_kg": self._gc_payload_kg, "message": "payload_kg 必须在 0.0~1.20 kg 之间。"}
        eff = round(raw * 0.85, 4) if (apply_safety_scale and raw > 0.0) else round(raw, 4)
        with self._lock:
            gc_active = self._gravity_comp_active
            keep_locked = not self._gripper_compliant
        res = self._post(
            "/api/sim/command/gravity_comp",
            {"active": gc_active, "payload_kg": eff, "keep_gripper_locked": keep_locked},
        )
        ok = bool(res.get("ok"))
        seq = int(res.get("state_seq", 0)) if isinstance(res, dict) else 0
        if ok:
            with self._lock:
                self._gc_payload_kg = eff
                if seq > self._min_state_seq:
                    self._min_state_seq = seq
        return {
            "ok": ok,
            "payload_kg": eff,
            "message": f"MuJoCo 末端负载补偿已更新为 {eff:.2f} kg。" if ok else str(res.get("message", "更新失败")),
        }

    def estimate_payload_kg(
        self,
        *,
        sample_duration_sec: float = 0.45,
        apply_compensation: bool = True,
        resume_after: bool = True,
    ) -> dict[str, Any]:
        _ = sample_duration_sec
        with self._lock:
            held_id = self._gripper_state.get("held_object_hint")
            objs = list(self._objects)
        est_kg = 0.0
        if held_id:
            for item in objs:
                if item.get("object_id") == held_id:
                    est_kg = float(item.get("mass_kg") or 0.0)
                    break
        applied_kg = round(est_kg * 0.85, 4) if est_kg >= 0.02 else 0.0
        if apply_compensation:
            self.set_gravity_comp_payload(applied_kg, apply_safety_scale=False)
            if resume_after and not self._gravity_comp_active:
                self.resume_gravity_compensation()
        return {
            "ok": True,
            "estimated_payload_kg": round(est_kg, 4),
            "applied_payload_kg": applied_kg,
            "message": f"MuJoCo 仿真称重完成：估测负载 {est_kg:.3f} kg，保守补偿 {applied_kg:.3f} kg。",
        }

    def release_gripper_compliant(self) -> dict[str, Any]:
        with self._lock:
            gc_active = self._gravity_comp_active
        self._post("/api/sim/command/gravity_comp", {"active": gc_active, "payload_kg": 0.0, "keep_gripper_locked": False})
        with self._lock:
            self._gc_payload_kg = 0.0
            self._gripper_compliant = True
        return {
            "ok": True,
            "gripper_compliant": True,
            "payload_kg": 0.0,
            "message": "MuJoCo 夹爪已释放为可手掰柔顺态，负载补偿已清零。",
        }

    def exit_gravity_compensation(self) -> dict[str, Any]:
        res = self._post("/api/sim/command/gravity_comp", {"active": False, "payload_kg": 0.0})
        seq = int(res.get("state_seq", 0)) if isinstance(res, dict) else 0
        with self._lock:
            self._gravity_comp_active = False
            self._gc_payload_kg = 0.0
            self._gripper_compliant = False
            if seq > self._min_state_seq:
                self._min_state_seq = seq
        return {
            "ok": bool(res.get("ok")),
            "gravity_comp_active": False,
            "message": "MuJoCo 已退出重力补偿并锁稳当前位姿。",
        }

    def reset_scene(self) -> dict[str, Any]:
        return self._post("/api/sim/command/reset", {})

    def read_motor_diagnostics(self) -> dict[str, Any]:
        arm = self.read_arm_state()
        grip = self.read_gripper_feedback()
        lim = self._config.hardware.arm_limits
        t = self._transport()
        motors: list[dict[str, Any]] = []
        for idx in range(6):
            pos = arm.joint_positions_rad[idx]
            vel = arm.joint_velocities_rad_s[idx]
            tau = arm.joint_torques_nm[idx]
            lo = lim.joint_min_rad[idx]
            hi = lim.joint_max_rad[idx]
            motors.append(
                {
                    "name": f"joint{idx + 1}",
                    "label": f"J{idx + 1}",
                    "motor_id": f"0x{idx + 1:02X}",
                    "model": "DM-J4340P (MuJoCo)" if idx < 3 else "DM-J4310 (MuJoCo)",
                    "online": self.is_online(),
                    "status_code": 1 if (self.is_online() and self._torque_enabled) else 0,
                    "status_label": (
                        "ENABLED"
                        if (self.is_online() and self._torque_enabled)
                        else ("DISABLED" if self.is_online() else "OFFLINE")
                    ),
                    "pos_rad": round(pos, 5),
                    "pos_deg": round(math.degrees(pos), 2),
                    "vel_rad_s": round(vel, 4),
                    "torque_nm": round(tau, 3),
                    "t_mos_c": 28.0 if self.is_online() else None,
                    "t_rotor_c": 28.0 if self.is_online() else None,
                    "min_rad": round(lo, 3),
                    "max_rad": round(hi, 3),
                    "within_limits": bool(lo - 0.02 <= pos <= hi + 0.02),
                }
            )
        g_pos = grip.position_rad if grip.position_rad is not None else 0.0
        g_closed = float(t.get("gripper_closed_rad", 0.0))
        g_open = float(t.get("gripper_open_rad", -4.5))
        motors.append(
            {
                "name": "gripper",
                "label": "Gripper",
                "motor_id": "0x07",
                "model": "DM-J4310 (MuJoCo)",
                "online": self.is_online(),
                "status_code": 1 if self.is_online() else 0,
                "status_label": "ENABLED" if self.is_online() else "OFFLINE",
                "pos_rad": round(g_pos, 4),
                "pos_deg": round(math.degrees(g_pos), 2),
                "vel_rad_s": 0.0,
                "torque_nm": round(float(grip.torque_nm or 0.0), 3),
                "t_mos_c": 28.0 if self.is_online() else None,
                "t_rotor_c": 28.0 if self.is_online() else None,
                "min_rad": min(g_closed, g_open),
                "max_rad": max(g_closed, g_open),
                "within_limits": True,
            }
        )
        return {
            "adapter": self.adapter_name,
            "is_simulation": True,
            "connected": self.is_online(),
            "torque_enabled": self._torque_enabled,
            "zero_mode": False,
            "gravity_comp_active": self._gravity_comp_active,
            "connect_error": self._connect_error,
            "serial_port": self._base_url,
            "available_ports": [],
            "gripper_closed_rad": g_closed,
            "gripper_open_rad": g_open,
            "gripper_open_ratio": grip.open_ratio,
            "speed_config": self.get_motion_speed_config(),
            "ee_pose": arm.ee_pose.model_dump(),
            "motors": motors,
        }

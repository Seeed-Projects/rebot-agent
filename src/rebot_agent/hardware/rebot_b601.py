"""Seeed Studio reBot Arm B601 (DM / RS) hardware adapter backed by `reBotArm_control_py`.

Safety & engineering invariants strictly enforced by this adapter:
1. Layer-1 Verification Gate: Physical connect & motion are blocked while
   `hardware.simulation_only_unless_layer1_verified` is True and
   `hardware.layer1_safety_record.verified` is False.
2. Zero-Jump Startup: Before enabling motors or starting the control loop, reads
   ACTUAL live joint & gripper positions and locks targets to current posture.
3. Conservative Speed & Minimum-Jerk Smoothing: Defaults to <= 0.50 rad/s (capped at
   <= 1.00 rad/s or arm_limits) with zero-endpoint-velocity minimum-jerk interpolation.
4. Dedicated Heartbeat Thread: Runs `rebotarm.start_control_loop` in its own thread
   and caches live telemetry so SafetySupervisor (60Hz) never stalls the bus.
5. Drop-Proof Park Before Teardown: `disconnect()` smoothly interpolates back to the
   configured safe folded `park_joints_rad` (`[0,0,0,0,0,0]` on B601-DM) before
   disabling motor torque, unless already E-Stopped.
6. Explicit DM vs RS Selection: Never relies on upstream `rebotarm.yaml` global default;
   explicitly passes `rebotarm_dm.yaml` / `rebotarm_rs.yaml` and matching URDF.
"""

from __future__ import annotations

import atexit
import logging
import math
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rebot_agent.core.config import AppConfig, PeripheralConfig
from rebot_agent.hardware.base import MotionResult, RobotAdapter
from rebot_agent.world.models import (
    ArmState,
    GripperFeedback,
    HumanState,
    ObstacleInfo,
    PerceivedObject,
    Pose3D,
    SensorHealth,
)

logger = logging.getLogger("rebot_agent.hardware.b601")

# Validated on ReBot_Arm_DM.urdf via Pinocchio FK:
# - Park / folded resting zero pose: (x=+0.260m, y=0.000m, z=+0.192m)
# - Gentle upright desktop ready pose: (x=+0.278m, y=0.000m, z=+0.304m)
DEFAULT_DM_PARK_JOINTS_RAD: list[float] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
DEFAULT_DM_HOME_JOINTS_RAD: list[float] = [0.0, -0.45, -0.55, 0.20, 0.0, 0.0]

# Damiao protocol status codes (0x00=disabled, 0x01=enabled, 0x08-0x0E=hardware faults)
DAMIAO_STATUS_LABELS: dict[int, str] = {
    0x00: "DISABLED",
    0x01: "ENABLED",
    0x08: "FAULT_OVER_VOLTAGE",
    0x09: "FAULT_UNDER_VOLTAGE",
    0x0A: "FAULT_OVER_CURRENT",
    0x0B: "FAULT_MOS_OVER_TEMP",
    0x0C: "FAULT_ROTOR_OVER_TEMP",
    0x0D: "FAULT_COMM_LOST",
    0x0E: "FAULT_OVERLOAD",
}

_NON_CAN_KEYWORDS = ("camera", "webcam", "video", "audio", "mic", "respeaker", "modem")
_DM_CAN_VIDS = {"2e88"}  # HDSC MCU used on Damiao DM-USB2CAN bridge (VID=2e88, PID=4603)
_GENERIC_CAN_VIDS = {"1a86", "0483", "10c4", "0403"}  # WCH/CH340, STM32 CDC, CP210x, FTDI


@dataclass
class SerialPortInfo:
    """Read-only USB serial port metadata discovered from Linux sysfs & /dev/serial/by-id."""

    device: str
    by_id: str | None = None
    vid: str = ""
    pid: str = ""
    manufacturer: str = ""
    product: str = ""
    serial: str = ""
    is_dm_candidate: bool = False
    is_likely_non_can: bool = False
    score: int = 0


@dataclass
class MotorBusTelemetry:
    """Verified per-motor feedback snapshot from a live (or fake) RebotArm bus."""

    q_all: np.ndarray
    qd_all: np.ndarray
    tau_all: np.ndarray
    per_motor: list[dict[str, Any]] = field(default_factory=list)
    missing_arm_motors: list[str] = field(default_factory=list)
    missing_gripper: bool = False
    faulted_motors: list[str] = field(default_factory=list)
    verified_per_motor: bool = False


def decode_damiao_status(status_code: int, fault_code: int = 0) -> str:
    label = DAMIAO_STATUS_LABELS.get(int(status_code), f"STATUS_0x{int(status_code):02X}")
    if fault_code and int(status_code) < 0x08:
        return f"{label}|FAULT_0x{int(fault_code):02X}"
    return label


def discover_dm_serial_ports() -> list[SerialPortInfo]:
    """Inspect `/dev/ttyACM*` (and `/dev/ttyUSB*`) via sysfs without opening any port."""
    by_id_map: dict[str, str] = {}
    by_id_dir = Path("/dev/serial/by-id")
    if by_id_dir.is_dir():
        for link in sorted(by_id_dir.iterdir()):
            try:
                target = str(link.resolve())
                by_id_map[target] = str(link)
            except OSError:
                continue

    ports: list[SerialPortInfo] = []
    dev_dir = Path("/dev")
    candidates = sorted(list(dev_dir.glob("ttyACM*")) + list(dev_dir.glob("ttyUSB*")))
    for dev in candidates:
        dev_str = str(dev)
        sys_dev = Path("/sys/class/tty") / dev.name / "device"
        meta: dict[str, str] = {}
        try:
            if sys_dev.exists():
                cur = sys_dev.resolve()
                for _ in range(5):
                    if (cur / "idVendor").exists():
                        for key in ("idVendor", "idProduct", "manufacturer", "product", "serial"):
                            fp = cur / key
                            if fp.exists():
                                meta[key] = fp.read_text(errors="ignore").strip()
                        break
                    if cur.parent == cur:
                        break
                    cur = cur.parent
        except OSError:
            pass

        vid = meta.get("idVendor", "").lower()
        pid = meta.get("idProduct", "").lower()
        manufacturer = meta.get("manufacturer", "")
        product = meta.get("product", "")
        serial = meta.get("serial", "")
        by_id = by_id_map.get(dev_str)
        desc_lower = f"{manufacturer} {product} {by_id or ''}".lower()

        is_non_can = any(kw in desc_lower for kw in _NON_CAN_KEYWORDS)
        score = 0
        if is_non_can:
            score = -100
        elif vid in _DM_CAN_VIDS and pid == "4603":
            score = 100
        elif vid in _DM_CAN_VIDS or "hdsc" in desc_lower:
            score = 90
        elif "can" in desc_lower or "damiao" in desc_lower:
            score = 80
        elif vid in _GENERIC_CAN_VIDS:
            score = 40
        elif dev.name.startswith("ttyACM"):
            score = 10

        ports.append(
            SerialPortInfo(
                device=dev_str,
                by_id=by_id,
                vid=vid,
                pid=pid,
                manufacturer=manufacturer,
                product=product,
                serial=serial,
                is_dm_candidate=score >= 40,
                is_likely_non_can=is_non_can,
                score=score,
            )
        )
    ports.sort(key=lambda p: (-p.score, p.device))
    return ports


def resolve_dm_serial_port(configured_port: str | None) -> tuple[str, list[SerialPortInfo]]:
    """Resolve `"auto"`, `/dev/serial/by-id/...`, or `/dev/ttyACM*` to a real `/dev/tty*` path.

    Note: Upstream `reBotArm_control_py.actuator.RebotArm._make_controller()` checks
    `self._channel.startswith("/dev/tty")` to select Damiao USB-serial vs SocketCAN,
    so `/dev/serial/by-id/...` symlinks MUST be resolved to `/dev/ttyACM*` first.
    """
    ports = discover_dm_serial_ports()
    raw = (configured_port or "").strip()

    if not raw or raw.lower() == "auto":
        candidates = [p for p in ports if not p.is_likely_non_can and p.score > 0]
        if not candidates:
            detail = ", ".join(f"{p.device} ({p.manufacturer} {p.product})" for p in ports) or "none"
            raise RuntimeError(
                f"Cannot auto-detect Damiao USB-to-CAN serial port. Found ports: {detail}. "
                "Check USB-CAN cable or specify --port / serial_port explicitly."
            )
        best = candidates[0]
        logger.info(
            "Auto-selected Damiao USB-CAN port %s (VID=%s PID=%s %s %s, by-id=%s)",
            best.device,
            best.vid,
            best.pid,
            best.manufacturer,
            best.product,
            best.by_id,
        )
        return best.device, ports

    # Non-serial SocketCAN interface name (e.g. "can0") passes through unchanged
    if not raw.startswith("/dev/"):
        return raw, ports

    p_path = Path(raw)
    resolved = str(p_path.resolve()) if p_path.exists() else raw
    matched = next((p for p in ports if p.device == resolved or p.by_id == raw), None)
    if matched is not None and matched.is_likely_non_can:
        alt = [p.device for p in ports if p.is_dm_candidate]
        logger.warning(
            "Configured serial_port '%s' (%s %s) appears to be a non-CAN peripheral (e.g. USB Camera)! "
            "Damiao USB-CAN candidate(s): %s",
            resolved,
            matched.manufacturer,
            matched.product,
            alt or "none",
        )
    return resolved, ports


def poll_verified_motor_states(
    arm_sdk: Any,
    *,
    arm_dof: int = 6,
    max_polls: int = 20,
    poll_interval_s: float = 0.03,
    require_gripper: bool = False,
) -> MotorBusTelemetry:
    """Poll motor bus feedback and fail-closed detect unresponsive or faulted motors.

    Upstream `RebotArm.get_state()` silently fills `0.0` whenever `motor.get_state() is None`.
    This function inspects every motor's real `MotorState` object directly so missing CAN
    replies (wrong `/dev/ttyACM*` port, 24V power off, loose CAN wire) are NEVER mistaken
    for a valid all-zero joint posture.
    """
    motor_map = getattr(arm_sdk, "_motor_map", None)
    all_joints = getattr(arm_sdk, "_all_joints", None)
    ctrl_map = getattr(arm_sdk, "_ctrl_map", None)

    if not motor_map or not all_joints:
        # Simplified unit-test fake SDK without per-motor map
        q_all, qd_all, tau_all = arm_sdk.get_state(request_feedback=True)
        return MotorBusTelemetry(
            q_all=np.asarray(q_all, dtype=np.float64),
            qd_all=np.asarray(qd_all, dtype=np.float64),
            tau_all=np.asarray(tau_all, dtype=np.float64),
            verified_per_motor=False,
        )

    for attempt in range(max(1, max_polls)):
        missing_any = False
        for jc in all_joints:
            mot = motor_map.get(jc.name)
            if mot is None:
                continue
            if attempt == 0 or mot.get_state() is None:
                try:
                    mot.request_feedback()
                except Exception:
                    pass
                missing_any = True
        if poll_interval_s > 0:
            time.sleep(poll_interval_s)
        for ctrl in (ctrl_map or {}).values():
            try:
                ctrl.poll_feedback_once()
            except Exception:
                pass
        if not missing_any or all(motor_map[jc.name].get_state() is not None for jc in all_joints if jc.name in motor_map):
            break

    pos: list[float] = []
    vel: list[float] = []
    torq: list[float] = []
    per_motor: list[dict[str, Any]] = []
    missing_arm: list[str] = []
    missing_gripper = False
    faulted: list[str] = []

    for idx, jc in enumerate(all_joints):
        mot = motor_map.get(jc.name)
        st = mot.get_state() if mot is not None else None
        is_gripper = jc.name == "gripper" or idx >= arm_dof
        if st is None:
            pos.append(0.0)
            vel.append(0.0)
            torq.append(0.0)
            if is_gripper:
                missing_gripper = True
            else:
                missing_arm.append(f"{jc.name}(0x{getattr(jc, 'motor_id', idx + 1):02X})")
            per_motor.append(
                {
                    "name": jc.name,
                    "motor_id": getattr(jc, "motor_id", idx + 1),
                    "feedback_id": getattr(jc, "feedback_id", 0),
                    "model": getattr(jc, "model", ""),
                    "online": False,
                    "status_code": None,
                    "status_label": "NO_RESPONSE",
                    "fault_code": 0,
                    "pos": None,
                    "vel": None,
                    "torq": None,
                    "t_mos": None,
                    "t_rotor": None,
                }
            )
            continue

        status_code = int(getattr(st, "status_code", 0))
        fault_code = int(getattr(st, "fault_code", 0))
        status_label = decode_damiao_status(status_code, fault_code)
        if fault_code != 0 or status_code >= 0x08:
            faulted.append(f"{jc.name}(0x{getattr(jc, 'motor_id', idx + 1):02X}:{status_label})")

        p_val = float(st.pos)
        v_val = float(st.vel)
        t_val = float(st.torq)
        pos.append(p_val)
        vel.append(v_val)
        torq.append(t_val)
        per_motor.append(
            {
                "name": jc.name,
                "motor_id": getattr(jc, "motor_id", idx + 1),
                "feedback_id": getattr(jc, "feedback_id", 0),
                "model": getattr(jc, "model", ""),
                "online": True,
                "status_code": status_code,
                "status_label": status_label,
                "fault_code": fault_code,
                "pos": p_val,
                "vel": v_val,
                "torq": t_val,
                "t_mos": float(getattr(st, "t_mos", 0.0)),
                "t_rotor": float(getattr(st, "t_rotor", 0.0)),
            }
        )

    if not require_gripper:
        # Still reported in per_motor/missing_gripper for callers to inspect
        pass

    return MotorBusTelemetry(
        q_all=np.array(pos, dtype=np.float64),
        qd_all=np.array(vel, dtype=np.float64),
        tau_all=np.array(torq, dtype=np.float64),
        per_motor=per_motor,
        missing_arm_motors=missing_arm,
        missing_gripper=missing_gripper,
        faulted_motors=faulted,
        verified_per_motor=True,
    )


def _ensure_sdk_on_path(sdk_dir: Path | None = None) -> Path | None:
    """Locate and add `third_party/reBotArm_control_py` to `sys.path` if present."""
    candidates: list[Path] = []
    if sdk_dir is not None:
        candidates.append(sdk_dir)
    repo_root = Path(__file__).resolve().parents[3]
    candidates.append(repo_root / "third_party" / "reBotArm_control_py")
    candidates.append(Path.cwd() / "third_party" / "reBotArm_control_py")
    for cand in candidates:
        if (cand / "reBotArm_control_py").is_dir():
            s = str(cand.resolve())
            if s not in sys.path:
                sys.path.insert(0, s)
            return cand.resolve()
    return None


class _PinocchioKinematics:
    """Lightweight Pinocchio FK/IK wrapper pinned to the explicit DM or RS URDF."""

    def __init__(self, urdf_path: Path, ee_frame: str = "end_link", dof: int = 6) -> None:
        import pinocchio as pin
        from reBotArm_control_py.kinematics import compute_fk, pad_q_for_model
        from reBotArm_control_py.kinematics.inverse_kinematics import (
            IKParams,
            pos_rot_to_se3,
            solve_ik,
        )

        self._pin = pin
        self._compute_fk = compute_fk
        self._pad_q = pad_q_for_model
        self._pos_rot_to_se3 = pos_rot_to_se3
        self._solve_ik = solve_ik
        self._ik_params = IKParams(max_iter=250, tolerance=1e-4, step_size=0.5, damping=1e-5)

        if not urdf_path.exists():
            raise FileNotFoundError(f"B601 URDF not found: {urdf_path}")
        self._model = pin.buildModelFromUrdf(str(urdf_path))
        self._data = self._model.createData()
        self._ee_frame = ee_frame
        self._ee_frame_id = self._model.getFrameId(ee_frame)
        if self._ee_frame_id >= self._model.nframes:
            raise ValueError(f"End-effector frame '{ee_frame}' not found in URDF {urdf_path}")
        self._dof = dof

    def fk(self, q_arm: list[float] | np.ndarray) -> tuple[list[float], list[float]]:
        """Compute (xyz_m, rpy_rad) of end-effector frame in base_link."""
        q_arr = np.asarray(q_arm, dtype=np.float64).reshape(-1)
        q_pad = self._pad_q(self._model, q_arr, self._dof)
        pos, rot, _ = self._compute_fk(self._model, q_pad, frame_name=self._ee_frame)
        rpy = self._pin.rpy.matrixToRpy(rot)
        return (
            [float(pos[0]), float(pos[1]), float(pos[2])],
            [float(rpy[0]), float(rpy[1]), float(rpy[2])],
        )

    def ik(
        self,
        xyz_m: list[float],
        rpy_rad: list[float] | None,
        q_seed: list[float] | np.ndarray,
    ) -> tuple[bool, list[float], float]:
        """Solve damped least-squares IK; falls back to position-only if 6-DoF orientation fails."""
        q_arr = np.asarray(q_seed, dtype=np.float64).reshape(-1)
        q_pad = self._pad_q(self._model, q_arr, self._dof)
        pos = np.asarray(xyz_m, dtype=np.float64)

        if rpy_rad is not None:
            target = self._pos_rot_to_se3(pos, roll=rpy_rad[0], pitch=rpy_rad[1], yaw=rpy_rad[2])
            res = self._solve_ik(
                self._model,
                self._data,
                self._ee_frame_id,
                target,
                q_pad,
                self._ik_params,
                controlled_joints=self._dof,
                position_only=False,
            )
            if res.success:
                return True, [float(v) for v in res.q[: self._dof]], float(res.error)

        # Position-only fallback (keeps wrist posture close to current seed while reaching target xyz)
        target_pos_only = self._pos_rot_to_se3(pos)
        res_pos = self._solve_ik(
            self._model,
            self._data,
            self._ee_frame_id,
            target_pos_only,
            q_pad,
            self._ik_params,
            controlled_joints=self._dof,
            position_only=True,
        )
        return (
            bool(res_pos.success),
            [float(v) for v in res_pos.q[: self._dof]],
            float(res_pos.error),
        )


def _minimum_jerk_points(
    q_start: np.ndarray,
    q_end: np.ndarray,
    *,
    max_joint_vel_rad_s: float,
    step_hz: float = 50.0,
    min_duration_sec: float = 0.25,
) -> tuple[np.ndarray, float]:
    """Generate smooth zero-endpoint-velocity minimum-jerk joint waypoints.

    s(t) = 10 u^3 - 15 u^4 + 6 u^5 (peak velocity = 1.875 * |Δq| / T).
    Therefore setting T = max(min_duration, 1.875 * max(|Δq|) / max_vel) strictly
    bounds peak joint velocity to `<= max_joint_vel_rad_s`!
    """
    delta = q_end - q_start
    max_delta = float(np.max(np.abs(delta))) if delta.size else 0.0
    if max_delta < 1e-4:
        return np.vstack([q_end]), 0.0

    # 1.875 is exact peak derivative of 10u^3 - 15u^4 + 6u^5 at u=0.5
    duration = max(min_duration_sec, (1.875 * max_delta) / max(0.05, max_joint_vel_rad_s))
    steps = max(2, int(math.ceil(duration * step_hz)) + 1)
    u = np.linspace(0.0, 1.0, steps)
    s = 10.0 * (u**3) - 15.0 * (u**4) + 6.0 * (u**5)
    traj = q_start[None, :] + s[:, None] * delta[None, :]
    return traj, duration


class ReBotB601Adapter(RobotAdapter):
    """Real hardware adapter for Seeed reBot Arm B601-DM (24V Damiao) & B601-RS (48V RobStride)."""

    def __init__(
        self,
        config: AppConfig,
        *,
        root_dir: str | Path | None = None,
        sdk_arm_factory: Callable[[str], Any] | None = None,
        kinematics_backend: Any | None = None,
        stream_hz: float = 50.0,
    ) -> None:
        self._config = config
        self._root_dir = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parents[3]
        self._sdk_arm_factory = sdk_arm_factory
        self._kinematics_override = kinematics_backend
        self._stream_hz = max(10.0, float(stream_hz))

        self._lock = threading.RLock()
        self._motion_lock = threading.Lock()
        self._soft_stop_event = threading.Event()
        self._online = False
        self._dispatch_count = 0
        self._estop_latched = False
        self._is_moving = False
        self._controller_stopped = True

        self._dof = int(self._config.hardware.arm_limits.dof)
        self._arm_sdk: Any | None = None
        self._kin: Any | None = None

        # Cached live telemetry updated by background control loop
        self._q_meas = np.zeros(self._dof, dtype=np.float64)
        self._qd_meas = np.zeros(self._dof, dtype=np.float64)
        self._tau_meas = np.zeros(self._dof, dtype=np.float64)
        self._gripper_pos_rad: float = 0.0
        self._gripper_vel_rad_s: float = 0.0
        self._gripper_torq_nm: float = 0.0
        self._last_telemetry_at: float = time.monotonic()

        # Thread-shared target command read by the dedicated control/heartbeat loop
        self._q_target = np.zeros(self._dof, dtype=np.float64)
        self._vlim_target = np.full(self._dof, self._default_safe_joint_vel(), dtype=np.float64)
        self._gripper_target_rad: float = 0.0
        self._gripper_last_cmd_at: float = 0.0
        self._last_fb_poll_at: float = 0.0

        # Peripheral installation map (synchronized by HardwareProfileManager)
        self._peripherals: dict[str, PeripheralConfig] = {
            p.peripheral_id: p.model_copy(deep=True) for p in self._config.hardware.peripherals
        }
        self._atexit_registered = False

    # --- Configuration Helpers ---

    @property
    def adapter_name(self) -> str:
        return self._config.hardware.adapter

    @property
    def is_simulation(self) -> bool:
        return False

    @property
    def motion_dispatch_count(self) -> int:
        return self._dispatch_count

    def _transport(self) -> dict[str, Any]:
        return dict(self._config.hardware.transport or {})

    def _default_safe_joint_vel(self) -> float:
        t = self._transport()
        # Physical robot safety rule: unknown/default <= 0.50 rad/s
        return max(0.05, min(0.50, float(t.get("default_joint_velocity_rad_s", 0.50))))

    def _max_safe_joint_vel(self) -> float:
        t = self._transport()
        lim = float(self._config.hardware.arm_limits.max_joint_velocity_rad_s)
        # Physical robot safety rule: hard ceiling <= 1.00 rad/s unless explicitly raised in transport
        return max(0.10, min(lim, float(t.get("max_safe_joint_velocity_rad_s", 1.00))))

    def _effective_joint_vel(self, speed_scale: float) -> float:
        scaled = self._default_safe_joint_vel() * max(0.10, min(2.0, float(speed_scale)))
        return max(0.05, min(self._max_safe_joint_vel(), scaled))

    def _gripper_closed_rad(self) -> float:
        return float(self._transport().get("gripper_closed_rad", 0.0))

    def _gripper_open_rad(self) -> float:
        return float(self._transport().get("gripper_open_rad", 1.0))

    def _home_joints(self) -> list[float]:
        raw = self._transport().get("home_joints_rad")
        if isinstance(raw, list) and len(raw) == self._dof:
            return [float(v) for v in raw]
        return list(DEFAULT_DM_HOME_JOINTS_RAD[: self._dof])

    def _park_joints(self) -> list[float]:
        raw = self._transport().get("park_joints_rad")
        if isinstance(raw, list) and len(raw) == self._dof:
            return [float(v) for v in raw]
        return list(DEFAULT_DM_PARK_JOINTS_RAD[: self._dof])

    def _resolve_sdk_hw_yaml(self) -> str:
        t = self._transport()
        if t.get("sdk_hardware_yaml"):
            return str(t["sdk_hardware_yaml"])
        if self._config.hardware.adapter == "rebot_b601_rs":
            return "rebotarm_rs.yaml"
        return "rebotarm_dm.yaml"

    def _resolve_urdf_path(self, sdk_root: Path | None) -> Path | None:
        t = self._transport()
        if t.get("urdf_path"):
            p = Path(str(t["urdf_path"]))
            return p if p.is_absolute() else (self._root_dir / p)
        if sdk_root is None:
            return None
        if self._config.hardware.adapter == "rebot_b601_rs":
            return sdk_root / "urdf" / "RS" / "urdf" / "ReBot_Arm_RS.urdf"
        return sdk_root / "urdf" / "DM" / "urdf" / "ReBot_Arm_DM.urdf"

    def sync_peripherals(self, peripherals: list[PeripheralConfig] | dict[str, PeripheralConfig]) -> None:
        """Hot-sync declared physical peripheral attachments from HardwareProfileManager."""
        with self._lock:
            if isinstance(peripherals, dict):
                self._peripherals = {k: v.model_copy(deep=True) for k, v in peripherals.items()}
            else:
                self._peripherals = {p.peripheral_id: p.model_copy(deep=True) for p in peripherals}

    def is_peripheral_installed(self, peripheral_id: str) -> bool:
        with self._lock:
            p = self._peripherals.get(peripheral_id)
            return True if p is None else bool(p.installed)

    def _assert_layer1_verified(self) -> None:
        hw = self._config.hardware
        if hw.simulation_only_unless_layer1_verified and not hw.layer1_safety_record.verified:
            raise RuntimeError(
                "Layer-1 hardware safety verification is incomplete for "
                f"{hw.model_name}. Physical motion is blocked; only simulation mode is permitted."
            )

    def _assert_within_joint_limits(self, q: list[float] | np.ndarray) -> None:
        limits = self._config.hardware.arm_limits
        if len(q) != limits.dof:
            raise ValueError(f"Expected {limits.dof} joints, got {len(q)}.")
        for idx, val in enumerate(q):
            lo, hi = limits.joint_min_rad[idx], limits.joint_max_rad[idx]
            if not (lo - 1e-4 <= float(val) <= hi + 1e-4):
                raise ValueError(
                    f"Joint J{idx + 1} target {val:.3f}rad outside B601 limits [{lo:.3f}, {hi:.3f}]."
                )

    # --- Lifecycle & Dedicated Control / Heartbeat Loop ---

    def connect(self) -> None:
        self._assert_layer1_verified()
        with self._lock:
            if self._online:
                return

        sdk_root = _ensure_sdk_on_path(
            Path(str(self._transport()["sdk_dir"])) if self._transport().get("sdk_dir") else None
        )

        # 1. Initialize Pinocchio kinematics (optional if injected in tests)
        if self._kinematics_override is not None:
            self._kin = self._kinematics_override
        else:
            urdf_path = self._resolve_urdf_path(sdk_root)
            if urdf_path is not None and urdf_path.exists():
                try:
                    ee_frame = str(self._transport().get("end_effector_frame", "end_link"))
                    self._kin = _PinocchioKinematics(urdf_path, ee_frame=ee_frame, dof=self._dof)
                except Exception as exc:
                    logger.warning("Pinocchio kinematics init failed (%s); move_pose IK unavailable.", exc)
                    self._kin = None

        # 2. Construct and connect underlying RebotArm motor bus
        hw_yaml = self._resolve_sdk_hw_yaml()
        resolved_channel = str(self._transport().get("serial_port") or self._transport().get("channel") or "auto")
        discovered_ports: list[SerialPortInfo] = []
        if self._sdk_arm_factory is not None:
            arm_sdk = self._sdk_arm_factory(hw_yaml)
        else:
            try:
                from reBotArm_control_py.actuator import RebotArm
            except ImportError as exc:
                raise RuntimeError(
                    "Seeed `reBotArm_control_py` SDK (or `pin`/`motorbridge`) is not installed. "
                    "Run `git submodule update --init --recursive` and `uv sync --extra hardware`."
                ) from exc
            resolved_channel, discovered_ports = resolve_dm_serial_port(resolved_channel)
            arm_sdk = RebotArm(hw_yaml=hw_yaml)
            if hasattr(arm_sdk, "_channel"):
                arm_sdk._channel = resolved_channel

        arm_sdk.connect()

        # 3. CRITICAL PHYSICAL SAFETY: Poll & VERIFY real live motor feedback BEFORE enabling!
        #    NEVER enable motors onto fake 0.0 readings when CAN replies are missing.
        has_gripper = bool(getattr(arm_sdk, "has_gripper", False)) and self.is_peripheral_installed("gripper")
        try:
            telemetry = poll_verified_motor_states(
                arm_sdk,
                arm_dof=self._dof,
                max_polls=20,
                poll_interval_s=0.03,
                require_gripper=has_gripper,
            )
            if telemetry.missing_arm_motors or (has_gripper and telemetry.missing_gripper):
                missing_list = list(telemetry.missing_arm_motors)
                if has_gripper and telemetry.missing_gripper:
                    missing_list.append("gripper(0x07)")
                alt_hint = ""
                cand_ports = [p.device for p in discovered_ports if p.is_dm_candidate and p.device != resolved_channel]
                if cand_ports:
                    alt_hint = f" Detected Damiao USB-CAN candidate port(s): {cand_ports}."
                raise RuntimeError(
                    f"B601-DM bus feedback check FAILED on port '{resolved_channel}': "
                    f"no CAN response from {missing_list}. "
                    "Motors were NOT enabled! Check serial_port, 24V power, and CAN wiring." + alt_hint
                )
            if telemetry.faulted_motors:
                raise RuntimeError(
                    f"B601-DM motor fault detected BEFORE enable on port '{resolved_channel}': "
                    f"{telemetry.faulted_motors}. Clear hardware fault before powering motion."
                )
        except Exception:
            try:
                arm_sdk.disconnect()
            except Exception:
                pass
            raise

        q_all, qd_all, tau_all = telemetry.q_all, telemetry.qd_all, telemetry.tau_all
        q_arm = np.asarray(q_all[: self._dof], dtype=np.float64).copy()
        qd_arm = np.asarray(qd_all[: self._dof], dtype=np.float64).copy()
        tau_arm = np.asarray(tau_all[: self._dof], dtype=np.float64).copy()
        g_pos = float(q_all[self._dof]) if has_gripper and len(q_all) > self._dof else self._gripper_open_rad()
        g_vel = float(qd_all[self._dof]) if has_gripper and len(qd_all) > self._dof else 0.0
        g_tau = float(tau_all[self._dof]) if has_gripper and len(tau_all) > self._dof else 0.0

        init_vlim = np.full(self._dof, self._default_safe_joint_vel(), dtype=np.float64)

        with self._lock:
            self._arm_sdk = arm_sdk
            self._q_meas = q_arm
            self._qd_meas = qd_arm
            self._tau_meas = tau_arm
            self._q_target = q_arm.copy()  # Zero-jump startup lock!
            self._vlim_target = init_vlim
            self._gripper_pos_rad = g_pos
            self._gripper_vel_rad_s = g_vel
            self._gripper_torq_nm = g_tau
            self._gripper_target_rad = g_pos
            self._last_telemetry_at = time.monotonic()
            self._estop_latched = False
            self._soft_stop_event.clear()

        # 4. Configure conservative POS_VEL control on arm & MIT on gripper BEFORE enabling motors!
        arm_sdk.arm.mode_pos_vel(vlim=init_vlim)
        if has_gripper:
            arm_sdk.gripper.mode_mit()
        arm_sdk.arm.enable()
        if has_gripper:
            arm_sdk.gripper.enable()

        # 5. Start dedicated background motor heartbeat & control loop
        ctrl_rate = float(self._transport().get("control_rate_hz", 200.0))
        arm_sdk.start_control_loop(self._control_loop_cb, rate=ctrl_rate)

        with self._lock:
            self._online = True
            self._controller_stopped = True
            self._is_moving = False

        if not self._atexit_registered:
            atexit.register(self._safe_atexit_disconnect)
            self._atexit_registered = True

        logger.info(
            "Connected B601 adapter '%s' (hw_yaml=%s, rate=%.0fHz, live_q=%s, has_gripper=%s)",
            self.adapter_name,
            hw_yaml,
            ctrl_rate,
            [round(float(x), 3) for x in q_arm],
            has_gripper,
        )

    def _safe_atexit_disconnect(self) -> None:
        try:
            if self._online:
                self.disconnect(park_first=True)
        except Exception as exc:
            logger.warning("atexit B601 teardown error: %s", exc)

    def _control_loop_cb(self, arm_sdk: Any, _dt: float) -> None:
        """High-frequency motor heartbeat callback running on RebotArm's dedicated thread."""
        with self._lock:
            if self._estop_latched or not self._online:
                return
            q_tgt = self._q_target.copy()
            vlim = self._vlim_target.copy()
            g_tgt = self._gripper_target_rad
            g_age = time.monotonic() - self._gripper_last_cmd_at if self._gripper_last_cmd_at > 0 else 999.0
            has_gripper = bool(getattr(arm_sdk, "has_gripper", False)) and self.is_peripheral_installed("gripper")

        arm_sdk.arm.send_pos_vel(q_tgt, vlim=vlim)
        if has_gripper:
            # Thermal protection: keep compliant hold stiffness & relax target if stalled idle >3s
            with self._lock:
                g_pos_cur = self._gripper_pos_rad
                g_tau_cur = self._gripper_torq_nm
                if g_age > 3.0 and abs(g_tau_cur) > 0.90:
                    err = self._gripper_target_rad - g_pos_cur
                    if abs(err) > 0.04:
                        self._gripper_target_rad = g_pos_cur + math.copysign(0.04, err)
                        g_tgt = self._gripper_target_rad
            kp_val = 6.0 if g_age < 25.0 else 2.5
            kd_val = 1.0
            arm_sdk.gripper.send_mit(
                np.array([g_tgt], dtype=np.float64),
                kp=np.array([kp_val], dtype=np.float64),
                kd=np.array([kd_val], dtype=np.float64),
            )

        # Refresh cached telemetry at ~50Hz without triggering slow explicit bus stalls
        now = time.monotonic()
        if now - self._last_fb_poll_at >= 0.02:
            self._last_fb_poll_at = now
            try:
                q_all, qd_all, tau_all = arm_sdk.get_state(request_feedback=False)
                q_arm = np.asarray(q_all[: self._dof], dtype=np.float64)
                qd_arm = np.asarray(qd_all[: self._dof], dtype=np.float64)
                tau_arm = np.asarray(tau_all[: self._dof], dtype=np.float64)
                with self._lock:
                    self._q_meas = q_arm
                    self._qd_meas = qd_arm
                    self._tau_meas = tau_arm
                    if has_gripper and len(q_all) > self._dof:
                        self._gripper_pos_rad = float(q_all[self._dof])
                        self._gripper_vel_rad_s = float(qd_all[self._dof])
                        self._gripper_torq_nm = float(tau_all[self._dof])
                    self._last_telemetry_at = now
            except Exception as exc:
                logger.debug("B601 telemetry poll error: %s", exc)

    def disconnect(self, *, park_first: bool = True) -> None:
        """Drop-proof disconnect: smoothly parks arm at <=0.5 rad/s BEFORE disabling torque."""
        with self._lock:
            arm_sdk = self._arm_sdk
            online = self._online
            estopped = self._estop_latched
        if not online or arm_sdk is None:
            with self._lock:
                self._online = False
            return

        if park_first and not estopped:
            try:
                logger.info("Parking B601 arm smoothly before disabling motor torque...")
                self.park(speed_scale=0.6)
            except Exception as exc:
                logger.warning("Pre-disconnect park failed (%s); proceeding to safe disable.", exc)

        with self._lock:
            self._online = False
            self._is_moving = False
            self._controller_stopped = True
        try:
            arm_sdk.disconnect()
        finally:
            with self._lock:
                self._arm_sdk = None

    def is_online(self) -> bool:
        with self._lock:
            return self._online

    # --- State & Sensor Telemetry ---

    def read_arm_state(self) -> ArmState:
        with self._lock:
            q_list = [float(x) for x in self._q_meas]
            qd_list = [float(x) for x in self._qd_meas]
            tau_list = [float(x) for x in self._tau_meas]
            sampled = self._last_telemetry_at
            is_moving = self._is_moving
            ctrl_stopped = self._controller_stopped
            kin = self._kin

        xyz, rpy = [0.26, 0.0, 0.19], [0.0, 0.0, 0.0]
        if kin is not None:
            try:
                xyz, rpy = kin.fk(q_list)
            except Exception as exc:
                logger.debug("Pinocchio FK error: %s", exc)

        max_vel = max((abs(v) for v in qd_list), default=0.0)
        thresh = self._config.hardware.settling.velocity_threshold_rad_s
        effective_stopped = ctrl_stopped and (max_vel <= thresh) and (not is_moving)

        return ArmState(
            mode="hardware",
            joint_positions_rad=q_list,
            joint_velocities_rad_s=qd_list,
            joint_torques_nm=tau_list,
            ee_pose=Pose3D(
                x=xyz[0],
                y=xyz[1],
                z=xyz[2],
                roll=rpy[0],
                pitch=rpy[1],
                yaw=rpy[2],
                frame_id=self._config.workspace.frame_id,
                unit="m",
                source="b601_fk",
                calibration_version=self._config.calibration.camera_to_base_version,
            ),
            is_moving=is_moving or (max_vel > thresh),
            controller_stopped=effective_stopped,
            sampled_at=sampled,
        )

    def read_gripper_feedback(self) -> GripperFeedback:
        with self._lock:
            pos_rad = self._gripper_pos_rad
            torq_nm = self._gripper_torq_nm
            sampled = self._last_telemetry_at

        closed = self._gripper_closed_rad()
        opened = self._gripper_open_rad()
        span = opened - closed
        ratio = 0.0 if abs(span) < 1e-6 else max(0.0, min(1.0, (pos_rad - closed) / span))
        # Heuristic contact force & holding estimate from gripper motor torque and partial closure
        contact_n = abs(torq_nm) * 10.0
        holding = (0.06 < ratio < 0.90) and (abs(torq_nm) > 0.15)
        return GripperFeedback(
            open_ratio=round(ratio, 3),
            contact_force_n=round(contact_n, 3),
            is_holding_detected=holding,
            held_object_hint=None,
            sampled_at=sampled,
            source="b601_gripper_motor",
        )

    def read_obstacles(self) -> list[ObstacleInfo]:
        return []

    def read_human_state(self) -> HumanState:
        return HumanState(sampled_at=time.monotonic(), source="rgbd_camera")

    def read_sensor_health(self) -> dict[str, SensorHealth]:
        with self._lock:
            online = self._online
            periphs = list(self._peripherals.values())

        status = "online" if online else "offline"
        sensors: dict[str, SensorHealth] = {
            "arm_controller": SensorHealth(
                sensor_id="arm_controller",
                status=status,
                safety_critical=True,
                fps=float(self._transport().get("control_rate_hz", 200.0)) if online else 0.0,
            )
        }
        for p in periphs:
            if not p.sensor_id or p.sensor_id == "arm_controller":
                continue
            if not p.installed:
                sensors[p.sensor_id] = SensorHealth(
                    sensor_id=p.sensor_id,
                    status="not_installed",
                    safety_critical=False,
                    fps=0.0,
                    error_message=f"{p.label or p.peripheral_id} is not installed",
                )
            else:
                sensors[p.sensor_id] = SensorHealth(
                    sensor_id=p.sensor_id,
                    status=status,
                    safety_critical=p.safety_critical,
                    fps=30.0 if online else 0.0,
                )
        return sensors

    def capture_camera_objects(self) -> list[PerceivedObject]:
        if not self.is_peripheral_installed("camera"):
            raise RuntimeError("Camera peripheral is not installed on this robot.")
        # Stage 1: USB camera VLM description works via `vision_inspector`; 3D object detector is Stage 3.
        return []

    # --- Guarded Trajectory Execution Primitives ---

    def _stream_joint_trajectory(
        self,
        target_joints: list[float],
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
        action_label: str = "move_joints",
    ) -> MotionResult:
        self._assert_layer1_verified()
        self._assert_within_joint_limits(target_joints)

        with self._lock:
            if not self._online or self._arm_sdk is None:
                return MotionResult(ok=False, message="B601 hardware adapter is not connected.")
            if self._estop_latched:
                return MotionResult(ok=False, message="B601 E-Stop is latched; motion rejected.")

        with self._motion_lock:
            self._soft_stop_event.clear()
            with self._lock:
                q_start = self._q_meas.copy()
            q_end = np.asarray(target_joints, dtype=np.float64)
            eff_vel = self._effective_joint_vel(speed_scale)
            traj, duration = _minimum_jerk_points(
                q_start,
                q_end,
                max_joint_vel_rad_s=eff_vel,
                step_hz=self._stream_hz,
            )

            first_motion_at = time.monotonic()
            vlim_arr = np.full(self._dof, eff_vel, dtype=np.float64)
            with self._lock:
                self._dispatch_count += 1
                self._is_moving = True
                self._controller_stopped = False
                self._vlim_target = vlim_arr

            dt_step = (duration / max(1, len(traj) - 1)) if duration > 0 else 0.0
            cancelled = False
            try:
                for pt in traj:
                    if (
                        self._estop_latched
                        or self._soft_stop_event.is_set()
                        or (cancel_event is not None and cancel_event.is_set())
                    ):
                        cancelled = True
                        with self._lock:
                            # Hold current measured position (prevent sagging/overshoot)
                            self._q_target = self._q_meas.copy()
                        break
                    with self._lock:
                        self._q_target = pt.copy()
                    if dt_step > 0:
                        time.sleep(dt_step)

                # Wait briefly for physical settling near target (or current pose if cancelled)
                settle_deadline = time.monotonic() + min(3.0, self._config.hardware.settling.confirm_timeout_sec)
                vel_thresh = self._config.hardware.settling.velocity_threshold_rad_s
                while time.monotonic() < settle_deadline:
                    with self._lock:
                        if self._estop_latched:
                            cancelled = True
                            break
                        max_vel = float(np.max(np.abs(self._qd_meas)))
                        err = float(np.max(np.abs(self._q_target - self._q_meas)))
                    if max_vel <= vel_thresh and (cancelled or err <= 0.03):
                        break
                    time.sleep(0.02)
            finally:
                with self._lock:
                    self._is_moving = False
                    self._controller_stopped = True

            if cancelled:
                return MotionResult(
                    ok=False,
                    message=f"B601 {action_label} cancelled and held at current pose.",
                    first_motion_at=first_motion_at,
                    details={"cancelled": True, "action": action_label},
                )
            return MotionResult(
                ok=True,
                message=f"B601 {action_label} completed smoothly (max_vel={eff_vel:.2f} rad/s).",
                first_motion_at=first_motion_at,
                details={
                    "action": action_label,
                    "target_joints_rad": [round(float(x), 4) for x in q_end],
                    "effective_vel_rad_s": round(eff_vel, 3),
                },
            )

    def move_joints(
        self,
        joints_rad: list[float],
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        return self._stream_joint_trajectory(
            joints_rad,
            speed_scale=speed_scale,
            cancel_event=cancel_event,
            action_label="move_joints",
        )

    def move_pose(
        self,
        pose: Pose3D,
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        self._assert_layer1_verified()
        with self._lock:
            kin = self._kin
            q_seed = self._q_meas.copy()
        if kin is None:
            return MotionResult(
                ok=False,
                message="Pinocchio kinematics model is unavailable; cannot solve IK for move_pose.",
            )

        # Preserve current EE orientation when caller leaves RPY at default zero
        use_rpy: list[float] | None
        if abs(pose.roll) < 1e-6 and abs(pose.pitch) < 1e-6 and abs(pose.yaw) < 1e-6:
            try:
                _, cur_rpy = kin.fk(q_seed)
                use_rpy = cur_rpy
            except Exception:
                use_rpy = None
        else:
            use_rpy = [pose.roll, pose.pitch, pose.yaw]

        ok_ik, q_sol, err = kin.ik([pose.x, pose.y, pose.z], use_rpy, q_seed)
        if not ok_ik:
            return MotionResult(
                ok=False,
                message=(
                    f"B601 IK failed to reach ({pose.x:.3f}, {pose.y:.3f}, {pose.z:.3f})m "
                    f"(residual error={err:.4f}m)."
                ),
                details={"ik_error": err},
            )

        try:
            self._assert_within_joint_limits(q_sol)
        except ValueError as exc:
            return MotionResult(ok=False, message=f"Solved IK violates B601 joint limits: {exc}")

        return self._stream_joint_trajectory(
            q_sol,
            speed_scale=speed_scale,
            cancel_event=cancel_event,
            action_label="move_pose",
        )

    def set_gripper(
        self,
        open_ratio: float,
        *,
        target_object_id: str | None = None,
    ) -> MotionResult:
        self._assert_layer1_verified()
        if not self.is_peripheral_installed("gripper"):
            return MotionResult(ok=False, message="Gripper peripheral is not installed on this robot.")
        with self._lock:
            if not self._online or self._arm_sdk is None:
                return MotionResult(ok=False, message="B601 hardware adapter is not connected.")
            if self._estop_latched:
                return MotionResult(ok=False, message="B601 E-Stop is latched; gripper command rejected.")
            if not getattr(self._arm_sdk, "has_gripper", False):
                return MotionResult(ok=False, message="Gripper motor group is not configured in SDK YAML.")

        clamped = max(0.0, min(1.0, float(open_ratio)))
        closed = self._gripper_closed_rad()
        opened = self._gripper_open_rad()
        target_rad = closed + clamped * (opened - closed)

        first_motion_at = time.monotonic()
        with self._lock:
            self._dispatch_count += 1
            self._gripper_target_rad = target_rad
            self._gripper_last_cmd_at = first_motion_at

        # Wait for gripper travel to settle while monitoring for hard-stop stall (thermal protection)
        deadline = time.monotonic() + 1.5
        stall_since: float | None = None
        stalled = False
        while time.monotonic() < deadline:
            with self._lock:
                if self._estop_latched:
                    return MotionResult(ok=False, message="Gripper interrupted by E-Stop.")
                cur_pos = self._gripper_pos_rad
                vel = abs(self._gripper_vel_rad_s)
                torq = abs(self._gripper_torq_nm)
            diff = abs(cur_pos - target_rad)
            if diff <= 0.06 and vel <= 0.05:
                break
            if diff > 0.10 and vel <= 0.04 and torq >= 0.85:
                if stall_since is None:
                    stall_since = time.monotonic()
                elif time.monotonic() - stall_since >= 0.25:
                    stalled = True
                    break
            else:
                stall_since = None
            time.sleep(0.025)

        with self._lock:
            final_pos = self._gripper_pos_rad
            final_torq = self._gripper_torq_nm
            final_diff = abs(final_pos - target_rad)
            if stalled or final_diff > 0.12:
                # Pull target back near measured position to prevent continuous high-torque thermal stall!
                if clamped < 0.5 and final_diff > 0.04:
                    # Gentle inward holding bias when closing onto an object (~0.25 Nm)
                    bias = math.copysign(min(0.04, final_diff), target_rad - final_pos)
                    self._gripper_target_rad = final_pos + bias
                else:
                    self._gripper_target_rad = final_pos

        if final_diff > 0.15 and clamped >= 0.5:
            return MotionResult(
                ok=False,
                message=(
                    f"B601 gripper stalled at {final_pos:+.3f} rad (target={target_rad:+.3f} rad, "
                    f"torque={final_torq:+.2f} Nm; configured closed={closed:+.3f}, open={opened:+.3f} rad). "
                    "Target relaxed to prevent motor overheating. Run `scripts/b601_dm_bringup_check.py --monitor` "
                    "to measure real gripper_closed_rad / gripper_open_rad (check +/- open direction)."
                ),
                first_motion_at=first_motion_at,
                details={
                    "open_ratio": clamped,
                    "target_rad": round(target_rad, 4),
                    "measured_rad": round(final_pos, 4),
                    "torque_nm": round(final_torq, 3),
                    "stalled": True,
                    "configured_closed_rad": closed,
                    "configured_open_rad": opened,
                    "target_object_id": target_object_id,
                },
            )

        return MotionResult(
            ok=True,
            message=(
                f"B601 gripper set to open_ratio={clamped:.2f} "
                f"(target={target_rad:+.3f} rad, measured={final_pos:+.3f} rad)."
            ),
            first_motion_at=first_motion_at,
            details={
                "open_ratio": clamped,
                "target_rad": round(target_rad, 4),
                "measured_rad": round(final_pos, 4),
                "torque_nm": round(final_torq, 3),
                "stalled": stalled,
                "target_object_id": target_object_id,
            },
        )

    def home(
        self,
        *,
        speed_scale: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        return self._stream_joint_trajectory(
            self._home_joints(),
            speed_scale=min(1.0, speed_scale),
            cancel_event=cancel_event,
            action_label="home",
        )

    def park(
        self,
        *,
        speed_scale: float = 0.6,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        """Smoothly fold arm to safe resting zero pose (`<= 0.50 rad/s`)."""
        return self._stream_joint_trajectory(
            self._park_joints(),
            speed_scale=min(0.8, speed_scale),
            cancel_event=cancel_event,
            action_label="park",
        )

    # --- Stopping & E-Stop ---

    def soft_stop(self) -> float:
        ts = time.monotonic()
        self._soft_stop_event.set()
        with self._lock:
            # Freeze target at current measured pose so arm holds safely without dropping
            self._q_target = self._q_meas.copy()
        return ts

    def emergency_stop(self, reason: str) -> tuple[float, float]:
        ts = time.monotonic()
        self._soft_stop_event.set()
        with self._lock:
            self._estop_latched = True
            self._is_moving = False
            self._controller_stopped = True
            arm_sdk = self._arm_sdk
        if arm_sdk is not None:
            try:
                arm_sdk.estop()
            except Exception as exc:
                logger.error("B601 hardware estop() call raised error: %s", exc)
        logger.error("B601 EMERGENCY STOP issued (%s)", reason)
        return ts, 0.0

    def is_hardware_estop_active(self) -> bool:
        return self._estop_latched

    def clear_estop_latch(self) -> None:
        with self._lock:
            arm_sdk = self._arm_sdk
            online = self._online
        if online and arm_sdk is not None:
            # Re-verify live motor telemetry & re-lock targets BEFORE re-enabling motors!
            has_gripper = bool(getattr(arm_sdk, "has_gripper", False)) and self.is_peripheral_installed("gripper")
            telemetry = poll_verified_motor_states(
                arm_sdk,
                arm_dof=self._dof,
                max_polls=15,
                poll_interval_s=0.03,
                require_gripper=has_gripper,
            )
            if telemetry.missing_arm_motors or telemetry.faulted_motors:
                raise RuntimeError(
                    "Cannot clear E-Stop latch: motor bus telemetry check failed "
                    f"(missing={telemetry.missing_arm_motors}, faulted={telemetry.faulted_motors})."
                )
            with self._lock:
                self._q_meas = np.asarray(telemetry.q_all[: self._dof], dtype=np.float64)
                self._q_target = self._q_meas.copy()
                if has_gripper and len(telemetry.q_all) > self._dof:
                    self._gripper_pos_rad = float(telemetry.q_all[self._dof])
                    self._gripper_target_rad = self._gripper_pos_rad
                self._estop_latched = False
                self._soft_stop_event.clear()
            try:
                arm_sdk.enable_all()
            except Exception as exc:
                logger.warning("B601 enable_all() after estop clear failed: %s", exc)
        else:
            with self._lock:
                self._estop_latched = False
                self._soft_stop_event.clear()

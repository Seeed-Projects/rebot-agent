"""Seeed Studio reBot Arm B601 (DM / RS) hardware adapter backed by `reBotArm_control_py`.

Safety & engineering invariants strictly enforced by this adapter:
1. Layer-1 Verification Gate: Physical connect & motion are blocked while
   `hardware.simulation_only_unless_layer1_verified` is True and
   `hardware.layer1_safety_record.verified` is False.
2. Zero-Jump Startup: Before enabling motors or starting the control loop, reads
   ACTUAL live joint & gripper positions and locks targets to current posture.
3. Conservative Speed & Minimum-Jerk Smoothing: Defaults to <= 0.50 rad/s (adjustable up to
   max_safe_joint_velocity_rad_s / arm_limits) with zero-endpoint-velocity minimum-jerk interpolation.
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
import json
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

# Validated on ReBot_Arm_DM.urdf via Pinocchio FK (end_link):
# - Park / folded resting zero pose:     (x=+0.260m, y=0.000m, z=+0.192m), pitch=+0.0°
# - Gentle upright desktop ready pose:   (x=+0.278m, y=0.000m, z=+0.304m), pitch=+5.7°
# - Elevated desk-view pose (EE down):   (x=+0.259m, y=0.000m, z=+0.172m), pitch=+90.0° (link6 z=+0.327m)
# - Elevated horizontal forward pose:    (x=+0.296m, y=0.000m, z=+0.431m), pitch=+0.0°
DEFAULT_DM_PARK_JOINTS_RAD: list[float] = list(DEFAULT_PARK_JOINTS_RAD)
DEFAULT_DM_HOME_JOINTS_RAD: list[float] = list(DEFAULT_HOME_JOINTS_RAD)
DEFAULT_DM_LOOK_DESK_JOINTS_RAD: list[float] = list(DEFAULT_LOOK_DESK_JOINTS_RAD)
DEFAULT_DM_LOOK_FORWARD_JOINTS_RAD: list[float] = list(DEFAULT_LOOK_FORWARD_JOINTS_RAD)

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


def disconnect_sdk_cleanly(arm_sdk: Any, *, disable_motors: bool = True) -> None:
    """Release ALL motorbridge Rust FFI handles & serial/CAN bus locks cleanly.

    Upstream `RebotArm.disconnect()` omits `motor.close()` (`motor_handle_free`) and
    `ctrl.close_bus()` (`motor_controller_close_bus`), and returns early whenever
    `_connected` is False (e.g. partial connect failure). Because `motorbridge`'s
    `Motor` and `Controller` wrappers have no `__del__`, any unclosed handle keeps
    an `Arc<DmSerialBus>` alive inside Rust and permanently leaks `/dev/ttyACM*`
    with an exclusive `flock` write lock (`Device or resource busy` on reopen).
    """
    if arm_sdk is None:
        return

    motor_map = getattr(arm_sdk, "_motor_map", None)
    ctrl_map = getattr(arm_sdk, "_ctrl_map", None)
    motors = list(motor_map.values()) if isinstance(motor_map, dict) else []
    ctrls = list(ctrl_map.values()) if isinstance(ctrl_map, dict) else []

    if isinstance(motor_map, dict) and isinstance(ctrl_map, dict) and not motors and not ctrls:
        if not getattr(arm_sdk, "_connected", False):
            return

    has_native_handles = any(callable(getattr(m, "close", None)) for m in motors) or any(
        callable(getattr(c, "close_bus", None)) or callable(getattr(c, "close", None)) for c in ctrls
    )

    if not has_native_handles:
        disconnect_fn = getattr(arm_sdk, "disconnect", None)
        if callable(disconnect_fn):
            disconnect_fn()
        return

    stop_loop = getattr(arm_sdk, "stop_control_loop", None)
    if callable(stop_loop):
        try:
            stop_loop()
        except Exception:
            pass

    if disable_motors:
        disable_all = getattr(arm_sdk, "disable_all", None)
        if callable(disable_all) and getattr(arm_sdk, "_connected", True):
            try:
                disable_all()
                time.sleep(0.15)
            except Exception:
                pass
        for ctrl in ctrls:
            shutdown_fn = getattr(ctrl, "shutdown", None)
            if callable(shutdown_fn):
                try:
                    shutdown_fn()
                except Exception:
                    pass

    # 1. Free every Motor FFI handle first so no Rust Arc<Bus> references survive
    for mot in motors:
        close_fn = getattr(mot, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    # 2. Explicitly close underlying serial/CAN bus (releases /dev/ttyACM* FD & flock)
    #    then free Controller FFI pointer
    for ctrl in ctrls:
        close_bus_fn = getattr(ctrl, "close_bus", None)
        if callable(close_bus_fn):
            try:
                close_bus_fn()
            except Exception:
                pass
        close_fn = getattr(ctrl, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    if isinstance(motor_map, dict):
        motor_map.clear()
    if isinstance(ctrl_map, dict):
        ctrl_map.clear()
    if hasattr(arm_sdk, "_connected"):
        arm_sdk._connected = False
    # Brief settle window for Linux CDC-ACM driver to complete tty close before immediate reopen
    time.sleep(0.08)


def _connect_sdk_with_retry(
    arm_sdk: Any,
    *,
    max_attempts: int = 3,
    retry_delay_s: float = 0.35,
) -> None:
    """Connect `RebotArm` with brief retries for transient `Device or resource busy`."""
    last_exc: Exception | None = None
    for attempt in range(max(1, max_attempts)):
        try:
            arm_sdk.connect()
            return
        except Exception as exc:
            last_exc = exc
            disconnect_sdk_cleanly(arm_sdk, disable_motors=False)
            msg = str(exc).lower()
            is_busy = "device or resource busy" in msg or "ebusy" in msg
            if not is_busy or attempt + 1 >= max_attempts:
                raise
            logger.info(
                "Serial port temporarily busy (%s); retrying connect (%d/%d)...",
                exc,
                attempt + 1,
                max_attempts,
            )
            time.sleep(retry_delay_s)
    if last_exc is not None:
        raise last_exc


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
        # Separate Pinocchio Data for 200Hz gravity-compensation callback (thread-safe vs FK/IK)
        self._gc_data = self._model.createData()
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
        *,
        require_orientation: bool = False,
    ) -> tuple[bool, list[float], float]:
        """Solve multi-seed damped least-squares IK; falls back to position-only unless `require_orientation=True`."""
        from rebot_agent.hardware.kinematics import build_6dof_ik_seeds, orientation_error_rad
        from rebot_agent.vision.kinematics import rpy_to_matrix

        q_arr = np.asarray(q_seed, dtype=np.float64).reshape(-1)[: self._dof]
        pos = np.asarray(xyz_m, dtype=np.float64)

        if rpy_rad is not None:
            target = self._pos_rot_to_se3(pos, roll=rpy_rad[0], pitch=rpy_rad[1], yaw=rpy_rad[2])
            r_tgt = rpy_to_matrix(rpy_rad)
            best_sol: tuple[float, list[float], float] | None = None
            seeds = build_6dof_ik_seeds(pos, rpy_rad, q_arr, dof=self._dof)
            for idx, seed in enumerate(seeds):
                q_pad = self._pad_q(self._model, seed, self._dof)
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
                    q_cand = [float(v) for v in res.q[: self._dof]]
                    fk_xyz, fk_rpy = self.fk(q_cand)
                    pos_err = float(np.linalg.norm(np.asarray(fk_xyz) - pos))
                    rot_err = orientation_error_rad(r_tgt, rpy_to_matrix(fk_rpy))
                    if pos_err <= 0.008 and rot_err <= math.radians(5.0):
                        if idx == 0:
                            return True, q_cand, float(res.error)
                        cost = float(np.linalg.norm(np.asarray(q_cand) - q_arr))
                        if best_sol is None or cost < best_sol[0]:
                            best_sol = (cost, q_cand, float(res.error))
            if best_sol is not None:
                return True, best_sol[1], best_sol[2]
            if require_orientation:
                return False, [float(v) for v in q_arr], float("inf")

        # Position-only fallback (keeps wrist posture close to current seed while reaching target xyz)
        q_pad = self._pad_q(self._model, q_arr, self._dof)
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

    def gravity_torque(self, q_arm: list[float] | np.ndarray) -> np.ndarray:
        """Compute generalized gravity torque g(q) (N·m) on dedicated Pinocchio Data."""
        q_arr = np.asarray(q_arm, dtype=np.float64).reshape(-1)
        q_pad = self._pad_q(self._model, q_arr, self._dof)
        self._pin.computeGeneralizedGravity(self._model, self._gc_data, q_pad)
        return np.asarray(self._gc_data.g[: self._dof], dtype=np.float64).copy()

    def ee_vertical_jacobian(self, q_arm: list[float] | np.ndarray) -> np.ndarray:
        """Return d(z_ee)/d(q_arm) in base_link (+Z up, m/rad) on dedicated _gc_data."""
        q_arr = np.asarray(q_arm, dtype=np.float64).reshape(-1)
        q_pad = self._pad_q(self._model, q_arr, self._dof)
        J = self._pin.computeFrameJacobian(
            self._model,
            self._gc_data,
            q_pad,
            self._ee_frame_id,
            self._pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )
        return np.asarray(J[2, : self._dof], dtype=np.float64).copy()

    def payload_gravity_torque(self, q_arm: list[float] | np.ndarray, payload_kg: float) -> np.ndarray:
        """Compute generalized motor gravity torque (N·m) needed to support point mass `payload_kg` at EE."""
        m = max(0.0, float(payload_kg))
        if m <= 1e-6:
            return np.zeros(self._dof, dtype=np.float64)
        g_mag = float(abs(self._model.gravity.linear[2]))
        return m * g_mag * self.ee_vertical_jacobian(q_arm)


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
        self._bus_lock = threading.RLock()
        self._mode_io_lock = threading.RLock()
        self._motion_lock = threading.Lock()
        self._soft_stop_event = threading.Event()
        self._online = False
        self._torque_enabled = False
        self._zero_mode = False
        self._gravity_comp_active = False
        self._gc_transitioning = False
        self._gc_started_at: float = 0.0
        self._gc_paused_lock: bool = False
        self._gc_pause_started_at: float = 0.0
        self._gc_pause_duration: float = 0.25
        self._gc_pause_q_lock = np.zeros(int(self._config.hardware.arm_limits.dof), dtype=np.float64)
        self._gc_exit_started_at: float = 0.0
        self._gc_exit_duration: float = 0.30
        self._gc_gripper_hold_locked: bool = True
        self._gc_q_hold = np.zeros(int(self._config.hardware.arm_limits.dof), dtype=np.float64)
        self._gc_compliant_kp = np.full(int(self._config.hardware.arm_limits.dof), 1.5, dtype=np.float64)
        self._gc_compliant_kd = np.full(int(self._config.hardware.arm_limits.dof), 1.0, dtype=np.float64)
        self._gc_exit_from_kp = self._gc_compliant_kp.copy()
        self._gc_exit_from_kd = self._gc_compliant_kd.copy()
        self._gc_hold_kp = np.array([120.0, 120.0, 120.0, 18.0, 18.0, 18.0], dtype=np.float64)[
            : int(self._config.hardware.arm_limits.dof)
        ]
        self._gc_hold_kd = np.array([8.0, 8.0, 8.0, 2.0, 2.0, 2.0], dtype=np.float64)[
            : int(self._config.hardware.arm_limits.dof)
        ]
        self._gc_tau_scale = np.ones(int(self._config.hardware.arm_limits.dof), dtype=np.float64)
        self._gc_joint_direction = np.ones(int(self._config.hardware.arm_limits.dof), dtype=np.float64)
        self._gc_transition_duration: float = 0.5
        self._gc_tau_cap = np.array([9.0, 9.0, 9.0, 3.5, 3.5, 3.5], dtype=np.float64)[
            : int(self._config.hardware.arm_limits.dof)
        ]
        self._gc_last_tau_g = np.zeros(int(self._config.hardware.arm_limits.dof), dtype=np.float64)
        # Smoothstep end-effector payload compensation state (kg) for carrying heavy objects in drag mode
        self._gc_payload_from_kg: float = 0.0
        self._gc_payload_target_kg: float = 0.0
        self._gc_payload_ramp_started_at: float = 0.0
        self._gc_payload_ramp_duration: float = 0.40
        self._active_arm_mode: str = self._configured_arm_control_mode()
        self._q_cmd = np.zeros(int(self._config.hardware.arm_limits.dof), dtype=np.float64)
        self._mit_integral = np.zeros(int(self._config.hardware.arm_limits.dof), dtype=np.float64)
        self._mit_ki = np.array([6.0, 6.0, 6.0, 2.0, 2.0, 2.0], dtype=np.float64)[
            : int(self._config.hardware.arm_limits.dof)
        ]
        self._mit_i_cap = np.array([1.5, 1.5, 1.5, 0.5, 0.5, 0.5], dtype=np.float64)[
            : int(self._config.hardware.arm_limits.dof)
        ]
        self._last_ctrl_tick_at: float = 0.0
        self._resolved_serial_port: str | None = None
        self._last_connect_error: str | None = None
        self._motor_meta: dict[str, dict[str, Any]] = {}
        self._dispatch_count = 0
        self._estop_latched = False
        self._hw_estop_active = False
        self._is_moving = False
        self._controller_stopped = True

        self._dof = int(self._config.hardware.arm_limits.dof)
        self._joint_zero_offsets_rad: list[float] = normalize_joint_zero_offsets(
            self._config.calibration.joint_zero_offsets_rad, dof=self._dof
        )
        self._tcp_offset_xyz_rpy: list[float] = normalize_tcp_offset(
            self._config.calibration.tcp_offset_xyz_rpy
        )
        self._arm_sdk: Any | None = None
        self._kin: Any | None = None
        self._zero_poll_stop = threading.Event()
        self._zero_poll_thread: threading.Thread | None = None
        self._last_meta_poll_at: float = 0.0

        # Resolve isolated data_dir for persisting gripper stroke calibration & motion speed
        data_path = Path(self._config.system.data_dir)
        self._data_dir = data_path if data_path.is_absolute() else (self._root_dir / data_path)
        self._gripper_calib_file = self._data_dir / "b601_gripper_calibration.json"
        self._motion_speed_file = self._data_dir / "b601_motion_speed.json"
        self._load_persisted_gripper_calibration()
        self._load_persisted_motion_speed()

        # Cached live telemetry updated by background control loop
        self._q_meas = np.zeros(self._dof, dtype=np.float64)
        self._qd_meas = np.zeros(self._dof, dtype=np.float64)
        self._tau_meas = np.zeros(self._dof, dtype=np.float64)
        self._gripper_pos_rad: float = 0.0
        self._gripper_vel_rad_s: float = 0.0
        self._gripper_torq_nm: float = 0.0
        self._last_telemetry_at: float = time.monotonic()
        self._usb_cam_cache_at: float = 0.0
        self._usb_cam_present: bool = False

        # Thread-shared target command read by the dedicated control/heartbeat loop
        self._q_target = np.zeros(self._dof, dtype=np.float64)
        self._vlim_target = np.full(self._dof, self._default_safe_joint_vel(), dtype=np.float64)
        self._qd_ff_target = np.zeros(self._dof, dtype=np.float64)
        self._qd_ff_active: bool = False
        self._qd_ff_updated_at: float = 0.0
        self._fk_cache_q: tuple[Any, ...] | None = None
        self._fk_cache_val: tuple[list[float], list[float]] | None = None
        self._gripper_target_rad: float = 0.0
        self._gripper_cmd_rad: float = 0.0
        self._gripper_last_cmd_at: float = 0.0
        self._last_gripper_ctrl_at: float = 0.0
        default_g_torque, _ = resolve_gripper_torque_limit_nm(self._transport())
        self._gripper_torque_limit_nm: float = default_g_torque
        self._gripper_effective_torque_nm: float = default_g_torque
        self._gripper_thermal_derated: bool = False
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

    def transport_config(self) -> dict[str, Any]:
        return self._transport()

    def _configured_arm_control_mode(self) -> str:
        raw = str(self._transport().get("arm_control_mode") or "").strip().lower()
        if raw in ("mit", "mit_gravity", "mit_gc"):
            return "mit"
        if raw in ("posvel", "pos_vel"):
            return "posvel"
        # Default normal motion mode is motor-internal POS_VEL;
        # kinesthetic teaching folds to park and switches to MIT + Pinocchio g(q).
        return "posvel"

    @property
    def arm_control_mode(self) -> str:
        with self._lock:
            return self._active_arm_mode

    @property
    def is_gripper_compliant(self) -> bool:
        with self._lock:
            return bool(self._gravity_comp_active and not self._gc_gripper_hold_locked)

    def _max_gc_payload_kg(self) -> float:
        rated = float(self._config.hardware.arm_limits.rated_payload_kg)
        cfg_cap = float(self._transport().get("gravity_comp_max_payload_kg", 1.20))
        return max(0.2, min(rated, cfg_cap))

    def _effective_gc_payload_kg_locked(self, now: float | None = None) -> float:
        t_now = time.monotonic() if now is None else now
        t0 = self._gc_payload_ramp_started_at
        dur = max(1e-3, float(self._gc_payload_ramp_duration))
        if t0 <= 0.0 or (t_now - t0) >= dur:
            return max(0.0, float(self._gc_payload_target_kg))
        r = max(0.0, min(1.0, (t_now - t0) / dur))
        blend = r * r * (3.0 - 2.0 * r)
        val = self._gc_payload_from_kg + blend * (self._gc_payload_target_kg - self._gc_payload_from_kg)
        return max(0.0, float(val))

    def _set_gc_payload_ramp_locked(self, target_kg: float, *, ramp_duration: float = 0.40) -> None:
        now = time.monotonic()
        cur = self._effective_gc_payload_kg_locked(now)
        self._gc_payload_from_kg = cur
        self._gc_payload_target_kg = max(0.0, float(target_kg))
        self._gc_payload_ramp_started_at = now
        self._gc_payload_ramp_duration = max(0.05, min(2.0, float(ramp_duration)))

    @property
    def gravity_comp_payload_kg(self) -> float:
        with self._lock:
            return round(self._effective_gc_payload_kg_locked(), 3)

    def _default_safe_joint_vel(self) -> float:
        t = self._transport()
        # Safe conservative default <= 0.45 rad/s when unset; explicit config or operator speed
        # adjustment is strictly bounded by [0.10, _max_safe_joint_vel()].
        raw = float(t.get("default_joint_velocity_rad_s", 0.45))
        return max(0.10, min(self._max_safe_joint_vel(), raw))

    def _max_safe_joint_vel(self) -> float:
        t = self._transport()
        lim = float(self._config.hardware.arm_limits.max_joint_velocity_rad_s)
        # Hard ceiling <= min(arm_limits.max_joint_velocity_rad_s, max_safe_joint_velocity_rad_s)
        return max(0.10, min(lim, float(t.get("max_safe_joint_velocity_rad_s", 1.80))))

    def _effective_joint_vel(self, speed_scale: float) -> float:
        scaled = self._default_safe_joint_vel() * max(0.10, min(2.0, float(speed_scale)))
        return max(0.05, min(self._max_safe_joint_vel(), scaled))

    def _load_persisted_motion_speed(self) -> None:
        if not self._motion_speed_file.exists():
            return
        try:
            raw = json.loads(self._motion_speed_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            if "default_joint_velocity_rad_s" in raw:
                val = float(raw["default_joint_velocity_rad_s"])
                if math.isfinite(val):
                    clamped = max(0.10, min(self._max_safe_joint_vel(), val))
                    t = dict(self._config.hardware.transport or {})
                    t["default_joint_velocity_rad_s"] = round(clamped, 3)
                    self._config.hardware.transport = t
        except Exception as exc:
            logger.debug("Failed to load persisted B601 motion speed: %s", exc)

    def _save_persisted_motion_speed(self) -> None:
        try:
            self._motion_speed_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "default_joint_velocity_rad_s": round(self._default_safe_joint_vel(), 3),
                "updated_at": time.time(),
            }
            self._motion_speed_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("Failed to persist B601 motion speed: %s", exc)

    def get_motion_speed_config(self) -> dict[str, Any]:
        default_v = self._default_safe_joint_vel()
        max_v = self._max_safe_joint_vel()
        hard_lim = float(self._config.hardware.arm_limits.max_joint_velocity_rad_s)
        return {
            "default_joint_velocity_rad_s": round(default_v, 3),
            "default_joint_velocity_deg_s": round(math.degrees(default_v), 1),
            "min_joint_velocity_rad_s": 0.10,
            "max_safe_joint_velocity_rad_s": round(max_v, 3),
            "hard_limit_joint_velocity_rad_s": round(hard_lim, 3),
            "speed_percent": int(round(default_v / max(max_v, 0.01) * 100)),
        }

    def set_motion_speed_config(
        self,
        *,
        default_joint_velocity_rad_s: float,
    ) -> dict[str, Any]:
        req = float(default_joint_velocity_rad_s)
        if not math.isfinite(req):
            return {
                "ok": False,
                "message": "关节速度参数无效。",
                "speed_config": self.get_motion_speed_config(),
                "diagnostics": self.read_motor_diagnostics(),
            }
        max_v = self._max_safe_joint_vel()
        clamped = round(max(0.10, min(max_v, req)), 3)
        with self._lock:
            t = dict(self._config.hardware.transport or {})
            t["default_joint_velocity_rad_s"] = clamped
            self._config.hardware.transport = t
            if self._online and self._torque_enabled and not self._estop_latched and not self._is_moving:
                self._vlim_target = np.full(self._dof, clamped, dtype=np.float64)
        self._save_persisted_motion_speed()
        cfg = self.get_motion_speed_config()
        clamp_note = f"（已按安全上限 {max_v:.2f} rad/s 自动限幅）" if abs(clamped - req) > 1e-3 else ""
        return {
            "ok": True,
            "speed_config": cfg,
            "message": (
                f"已更新机械臂基准关节速度为 {clamped:.2f} rad/s（{cfg['default_joint_velocity_deg_s']:.1f}°/s）"
                f"并持久化保存{clamp_note}。"
            ),
            "diagnostics": self.read_motor_diagnostics(),
        }

    def _gripper_closed_rad(self) -> float:
        return float(self._transport().get("gripper_closed_rad", 0.0))

    def _gripper_open_rad(self) -> float:
        return float(self._transport().get("gripper_open_rad", 1.0))

    def _gripper_kp(self) -> float:
        return max(1.0, min(20.0, float(self._transport().get("gripper_kp", 6.0))))

    def _gripper_kd(self) -> float:
        return max(0.10, min(3.0, float(self._transport().get("gripper_kd", 0.35))))

    def _gripper_max_speed_rad_s(self) -> float:
        return max(0.5, min(8.0, float(self._transport().get("gripper_max_speed_rad_s", 3.0))))

    def _gripper_thermal_warn_c(self) -> float:
        return max(40.0, float(self._transport().get("gripper_thermal_warn_c", 58.0)))

    def _gripper_thermal_limit_c(self) -> float:
        warn_c = self._gripper_thermal_warn_c()
        return max(warn_c + 2.0, float(self._transport().get("gripper_thermal_limit_c", 68.0)))

    def _gripper_thermal_derated_torque_nm(self) -> float:
        return max(0.15, min(1.0, float(self._transport().get("gripper_thermal_derated_torque_nm", 0.50))))

    def _gripper_idle_relax_sec(self) -> float:
        return max(5.0, float(self._transport().get("gripper_idle_relax_sec", 45.0)))

    def _gripper_temperature_c_locked(self) -> float | None:
        meta = self._motor_meta.get("gripper")
        if not isinstance(meta, dict):
            return None
        vals = [
            float(v)
            for v in (meta.get("t_rotor"), meta.get("t_mos"))
            if isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > 0.0
        ]
        return max(vals) if vals else None

    def _effective_gripper_torque_limit_locked(self, g_age: float) -> tuple[float, float | None, bool]:
        """Compute active gripper torque limit (Nm) with real-temperature derating & long-idle guard."""
        req, max_safe = resolve_gripper_torque_limit_nm(
            self._transport(),
            max_torque_nm=self._gripper_torque_limit_nm,
            clamp_to_safe=True,
        )
        eff = max(0.15, min(max_safe, req))
        temp_c = self._gripper_temperature_c_locked()
        warn_c = self._gripper_thermal_warn_c()
        limit_c = self._gripper_thermal_limit_c()
        derated_nm = self._gripper_thermal_derated_torque_nm()
        idle_relax_sec = self._gripper_idle_relax_sec()
        derated = False

        if temp_c is not None:
            if temp_c >= limit_c:
                if derated_nm < eff:
                    eff = derated_nm
                    derated = True
            elif temp_c > warn_c and derated_nm < eff:
                alpha = (temp_c - warn_c) / max(1.0, limit_c - warn_c)
                eff = eff + alpha * (derated_nm - eff)
                derated = True

        # Unattended long-idle clamp fallback (tens of seconds) to protect CAN bus against thermal fault
        if g_age > idle_relax_sec:
            if temp_c is None:
                idle_cap = max(0.60, derated_nm)
                if eff > idle_cap:
                    eff = idle_cap
                    derated = True
            elif temp_c >= (warn_c - 8.0):
                idle_cap = max(0.75, derated_nm)
                if eff > idle_cap:
                    eff = idle_cap
                    derated = True

        return round(max(0.15, min(max_safe, eff)), 3), temp_c, derated

    def _load_persisted_gripper_calibration(self) -> None:
        if not self._gripper_calib_file.exists():
            return
        try:
            raw = json.loads(self._gripper_calib_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            t = dict(self._config.hardware.transport or {})
            if "gripper_closed_rad" in raw:
                t["gripper_closed_rad"] = float(raw["gripper_closed_rad"])
            if "gripper_open_rad" in raw:
                t["gripper_open_rad"] = float(raw["gripper_open_rad"])
            self._config.hardware.transport = t
        except Exception as exc:
            logger.debug("Failed to load persisted B601 gripper calibration: %s", exc)

    def _save_persisted_gripper_calibration(self) -> None:
        try:
            self._gripper_calib_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "gripper_closed_rad": self._gripper_closed_rad(),
                "gripper_open_rad": self._gripper_open_rad(),
                "updated_at": time.time(),
            }
            self._gripper_calib_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("Failed to persist B601 gripper calibration: %s", exc)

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

    def _look_desk_joints(self) -> list[float]:
        raw = self._transport().get("look_desk_joints_rad")
        if isinstance(raw, list) and len(raw) == self._dof:
            return [float(v) for v in raw]
        return list(DEFAULT_DM_LOOK_DESK_JOINTS_RAD[: self._dof])

    def _look_forward_joints(self) -> list[float]:
        raw = self._transport().get("look_forward_joints_rad")
        if isinstance(raw, list) and len(raw) == self._dof:
            return [float(v) for v in raw]
        return list(DEFAULT_DM_LOOK_FORWARD_JOINTS_RAD[: self._dof])

    def _unfold_j3_clearance_rad(self) -> float | None:
        raw = self._transport().get("unfold_j3_clearance_rad")
        if raw is None or raw == "":
            return None
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None

    def _plan_clearance_waypoints(
        self,
        q_start: np.ndarray,
        q_end: np.ndarray,
    ) -> tuple[list[np.ndarray], str | None]:
        """Insert J3-first unfold lift / J3-last fold touchdown waypoints on B601-DM so J5/J6
        bottom clears the J2 motor housing (~3.6 mm nominal gap at park [0,0,0,0,0,0])."""
        clear_j3 = self._unfold_j3_clearance_rad()
        if clear_j3 is None or self._dof < 4:
            return [q_end], None
        limits = self._config.hardware.arm_limits
        jmin = np.asarray(limits.joint_min_rad[: self._dof], dtype=np.float64)
        jmax = np.asarray(limits.joint_max_rad[: self._dof], dtype=np.float64)
        if clear_j3 >= -0.05 or clear_j3 < float(jmin[2]) or clear_j3 > float(jmax[2]):
            return [q_end], None

        folded_j2_thresh = -0.25
        folded_j3_thresh = clear_j3 + 0.08  # e.g. -0.27 rad when clear_j3 = -0.35 rad
        start_folded = (float(q_start[1]) > folded_j2_thresh) and (float(q_start[2]) > folded_j3_thresh)
        end_folded = (float(q_end[1]) > folded_j2_thresh) and (float(q_end[2]) > folded_j3_thresh)
        non_j3_moved = bool(
            abs(float(q_end[1] - q_start[1])) > 0.04
            or abs(float(q_end[3] - q_start[3])) > 0.06
            or abs(float(q_end[0] - q_start[0])) > 0.12
        )

        waypoints: list[np.ndarray] = []
        stage: str | None = None

        # 1. Leaving folded park pose: lift ONLY J3 first so J5/J6 rises cleanly off J2 motor housing.
        if start_folded and non_j3_moved:
            q_lift = np.clip(q_start.copy(), jmin, jmax)
            q_lift[2] = float(clear_j3)
            if float(np.max(np.abs(q_lift - q_start))) > 0.02 and float(np.max(np.abs(q_end - q_lift))) > 0.02:
                waypoints.append(q_lift)
                stage = "j3_pre_lift"

        # 2. Returning to folded park pose: bring J1/J2/J4/J5/J6 to park with J3 held lifted, then lower J3 last.
        if end_folded and (not start_folded) and non_j3_moved:
            q_pre_park = np.clip(q_end.copy(), jmin, jmax)
            q_pre_park[2] = float(clear_j3)
            prev_pt = waypoints[-1] if waypoints else q_start
            if float(np.max(np.abs(q_pre_park - prev_pt))) > 0.02 and float(np.max(np.abs(q_end - q_pre_park))) > 0.02:
                waypoints.append(q_pre_park)
                stage = "j3_post_lower" if stage is None else f"{stage}+j3_post_lower"

        waypoints.append(q_end)
        return waypoints, stage

    def get_preset_joints(self, preset: str) -> list[float] | None:
        if preset == "home":
            return self._home_joints()
        if preset == "park":
            return self._park_joints()
        if preset == "look_desk":
            return self._look_desk_joints()
        if preset == "look_forward":
            return self._look_forward_joints()
        return None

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
        try:
            self._connect_impl()
        except Exception as exc:
            with self._lock:
                self._last_connect_error = str(exc)
            raise

    def _init_kinematics_if_needed(self, sdk_root: Path | None) -> None:
        if self._kin is not None:
            return
        if self._kinematics_override is not None:
            self._kin = self._kinematics_override
            return
        urdf_path = self._resolve_urdf_path(sdk_root)
        if urdf_path is not None and urdf_path.exists():
            try:
                ee_frame = str(self._transport().get("end_effector_frame", "end_link"))
                self._kin = _PinocchioKinematics(urdf_path, ee_frame=ee_frame, dof=self._dof)
            except Exception as exc:
                logger.warning("Pinocchio kinematics init failed (%s); move_pose IK unavailable.", exc)
                self._kin = None

    def _build_sdk_instance(
        self,
        *,
        serial_port_override: str | None = None,
    ) -> tuple[Any, str, str, list[SerialPortInfo]]:
        sdk_root = _ensure_sdk_on_path(
            Path(str(self._transport()["sdk_dir"])) if self._transport().get("sdk_dir") else None
        )
        self._init_kinematics_if_needed(sdk_root)
        hw_yaml = self._resolve_sdk_hw_yaml()
        raw_channel = (
            serial_port_override
            or str(self._transport().get("serial_port") or self._transport().get("channel") or "auto")
        )
        discovered_ports: list[SerialPortInfo] = []
        if self._sdk_arm_factory is not None:
            return self._sdk_arm_factory(hw_yaml), hw_yaml, raw_channel, discovered_ports

        try:
            from reBotArm_control_py.actuator import RebotArm
        except ImportError as exc:
            raise RuntimeError(
                "Seeed `reBotArm_control_py` SDK (or `pin`/`motorbridge`) is not installed. "
                "Run `git submodule update --init --recursive` and `uv sync --extra hardware`."
            ) from exc
        resolved_channel, discovered_ports = resolve_dm_serial_port(raw_channel)
        arm_sdk = RebotArm(hw_yaml=hw_yaml)
        if hasattr(arm_sdk, "_channel"):
            arm_sdk._channel = resolved_channel
        return arm_sdk, hw_yaml, resolved_channel, discovered_ports

    def _update_motor_meta_from_telemetry(self, telemetry: MotorBusTelemetry) -> None:
        if not telemetry.per_motor:
            return
        with self._lock:
            for row in telemetry.per_motor:
                self._motor_meta[str(row["name"])] = dict(row)

    def _stop_zero_poller(self) -> None:
        self._zero_poll_stop.set()
        t = self._zero_poll_thread
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        self._zero_poll_thread = None

    def _connect_impl(self) -> None:
        self._assert_layer1_verified()
        with self._bus_lock:
            with self._lock:
                if self._online and self._torque_enabled:
                    return
                existing_sdk = self._arm_sdk

            self._stop_zero_poller()
            if existing_sdk is not None:
                # Close any prior read-only/zero-mode bus handle cleanly before full connect
                try:
                    disconnect_sdk_cleanly(existing_sdk, disable_motors=True)
                except Exception:
                    pass
                with self._lock:
                    self._arm_sdk = None

            # 1-2. Initialize kinematics and connect underlying RebotArm motor bus
            arm_sdk, hw_yaml, resolved_channel, discovered_ports = self._build_sdk_instance()

            _connect_sdk_with_retry(arm_sdk)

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
                    cand_ports = [
                        p.device for p in discovered_ports if p.is_dm_candidate and p.device != resolved_channel
                    ]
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

                self._update_motor_meta_from_telemetry(telemetry)
                q_all, qd_all, tau_all = telemetry.q_all, telemetry.qd_all, telemetry.tau_all
                q_arm = np.asarray(q_all[: self._dof], dtype=np.float64).copy()
                qd_arm = np.asarray(qd_all[: self._dof], dtype=np.float64).copy()
                tau_arm = np.asarray(tau_all[: self._dof], dtype=np.float64).copy()
                g_pos = (
                    float(q_all[self._dof]) if has_gripper and len(q_all) > self._dof else self._gripper_open_rad()
                )
                g_vel = float(qd_all[self._dof]) if has_gripper and len(qd_all) > self._dof else 0.0
                g_tau = float(tau_all[self._dof]) if has_gripper and len(tau_all) > self._dof else 0.0

                init_vlim = np.full(self._dof, self._default_safe_joint_vel(), dtype=np.float64)

                with self._lock:
                    self._arm_sdk = arm_sdk
                    self._resolved_serial_port = resolved_channel
                    self._last_connect_error = None
                    self._q_meas = q_arm
                    self._qd_meas = qd_arm
                    self._tau_meas = tau_arm
                    self._q_target = q_arm.copy()  # Zero-jump startup lock!
                    self._q_cmd = q_arm.copy()
                    self._mit_integral = np.zeros(self._dof, dtype=np.float64)
                    self._vlim_target = init_vlim
                    self._gripper_pos_rad = g_pos
                    self._gripper_vel_rad_s = g_vel
                    self._gripper_torq_nm = g_tau
                    self._gripper_target_rad = g_pos
                    self._gripper_cmd_rad = g_pos
                    self._last_gripper_ctrl_at = 0.0
                    self._gc_gripper_hold_locked = True
                    self._gc_paused_lock = False
                    self._gc_exit_started_at = 0.0
                    self._last_ctrl_tick_at = 0.0
                    self._last_telemetry_at = time.monotonic()
                    self._estop_latched = False
                    self._soft_stop_event.clear()

                # 4. Configure arm mode (MIT+g(q) for zero-drop DM, or POS_VEL) & MIT gripper BEFORE enabling!
                self._configure_arm_startup_mode(
                    arm_sdk,
                    q_arm=q_arm,
                    qd_arm=qd_arm,
                    init_vlim=init_vlim,
                    has_gripper=has_gripper,
                )

                # 5. Start dedicated background motor heartbeat & control loop
                ctrl_rate = float(self._transport().get("control_rate_hz", 200.0))
                arm_sdk.start_control_loop(self._control_loop_cb, rate=ctrl_rate)
            except Exception:
                with self._lock:
                    if self._arm_sdk is arm_sdk:
                        self._arm_sdk = None
                    self._online = False
                    self._torque_enabled = False
                    self._zero_mode = False
                try:
                    disconnect_sdk_cleanly(arm_sdk, disable_motors=True)
                except Exception:
                    pass
                raise

            with self._lock:
                self._online = True
                self._torque_enabled = True
                self._zero_mode = False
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
            estop = self._estop_latched
            online = self._online
            torque_en = self._torque_enabled
            zero_mode = self._zero_mode
            gc_active = self._gravity_comp_active
            gc_paused_lock = self._gc_paused_lock
            gc_transitioning = self._gc_transitioning
            active_mode = self._active_arm_mode
            q_tgt = self._q_target.copy()
            vlim = self._vlim_target.copy()
            g_tgt = self._gripper_target_rad
            g_hold_locked = self._gc_gripper_hold_locked
            g_age = time.monotonic() - self._gripper_last_cmd_at if self._gripper_last_cmd_at > 0 else 999.0
            has_gripper = bool(getattr(arm_sdk, "has_gripper", False)) and self.is_peripheral_installed("gripper")

        if not online or zero_mode or gc_transitioning:
            return

        if estop or not torque_en:
            # Motors are disabled (E-Stop / FAULT_STOP): NEVER issue torque/position commands,
            # but keep refreshing read-only telemetry at ~10 Hz so stale pre-stop torques/velocities
            # decay to real disabled readings and SafetySupervisor can enter RECOVERY_REQUIRED!
            now = time.monotonic()
            if now - self._last_fb_poll_at >= 0.10:
                if self._bus_lock.acquire(blocking=False):
                    try:
                        self._last_fb_poll_at = now
                        q_all, qd_all, tau_all = arm_sdk.get_state(request_feedback=True)
                        q_arm = np.asarray(q_all[: self._dof], dtype=np.float64)
                        qd_arm = np.asarray(qd_all[: self._dof], dtype=np.float64)
                        tau_arm = np.asarray(tau_all[: self._dof], dtype=np.float64)
                        with self._lock:
                            self._q_meas = q_arm
                            self._qd_meas = qd_arm
                            self._tau_meas = tau_arm
                            self._q_cmd = q_arm.copy()
                            self._mit_integral = np.zeros(self._dof, dtype=np.float64)
                            if has_gripper and len(q_all) > self._dof:
                                self._gripper_pos_rad = float(q_all[self._dof])
                                self._gripper_vel_rad_s = float(qd_all[self._dof])
                                self._gripper_torq_nm = float(tau_all[self._dof])
                                self._gripper_cmd_rad = self._gripper_pos_rad
                            self._last_telemetry_at = now
                        self._refresh_motor_meta_nonblocking(arm_sdk)
                    except Exception as exc:
                        logger.debug("B601 estop read-only telemetry poll error: %s", exc)
                    finally:
                        self._bus_lock.release()
            return

        if not self._mode_io_lock.acquire(blocking=False):
            return
        try:
            now_tick = time.monotonic()
            if gc_active and gc_paused_lock:
                # Paused stiff hold inside MIT teaching (zero mode-switch, zero drop!)
                with self._lock:
                    q_live = self._q_meas.copy()
                    qd_live = self._qd_meas.copy()
                    q_lock = self._gc_pause_q_lock.copy()
                    t0_p = self._gc_pause_started_at
                    dur_p = max(1e-3, self._gc_pause_duration)
                    hold_kp = self._gc_hold_kp.copy()
                    hold_kd = self._gc_hold_kd.copy()
                    comp_kp = self._gc_compliant_kp.copy()
                    comp_kd = self._gc_compliant_kd.copy()
                    self._q_cmd = q_lock.copy()
                    self._mit_integral = np.zeros(self._dof, dtype=np.float64)
                    self._last_ctrl_tick_at = now_tick
                ratio = max(0.0, min(1.0, (now_tick - t0_p) / dur_p))
                blend = ratio * ratio * (3.0 - 2.0 * ratio)
                kp_cmd = comp_kp + blend * (hold_kp - comp_kp)
                kd_cmd = comp_kd + blend * (hold_kd - comp_kd)
                tau_cmd = self._compute_gravity_comp_tau(q_live, qd_live, include_soft_wall=False)
                arm_sdk.arm.send_mit(
                    pos=q_lock,
                    vel=np.zeros(self._dof, dtype=np.float64),
                    kp=kp_cmd,
                    kd=kd_cmd,
                    tau=tau_cmd,
                )
            elif gc_active:
                # Compliant MIT gravity compensation + smoothstep fade + soft joint-limit wall
                with self._lock:
                    q_live = self._q_meas.copy()
                    qd_live = self._qd_meas.copy()
                    gc_t0 = self._gc_started_at
                    gc_dur = max(1e-3, self._gc_transition_duration)
                    q_hold = self._gc_q_hold.copy()
                    hold_kp = self._gc_hold_kp.copy()
                    hold_kd = self._gc_hold_kd.copy()
                    comp_kp = self._gc_compliant_kp.copy()
                    comp_kd = self._gc_compliant_kd.copy()
                    self._q_cmd = q_live.copy()
                    self._mit_integral = np.zeros(self._dof, dtype=np.float64)
                    self._last_ctrl_tick_at = now_tick
                ratio = max(0.0, min(1.0, (now_tick - gc_t0) / gc_dur))
                blend = ratio * ratio * (3.0 - 2.0 * ratio)
                kp_cmd = hold_kp + blend * (comp_kp - hold_kp)
                kd_cmd = hold_kd + blend * (comp_kd - hold_kd)
                q_mit_target = q_live if blend >= 1.0 else (q_hold + blend * (q_live - q_hold))
                tau_cmd = self._compute_gravity_comp_tau(q_live, qd_live, include_soft_wall=True)
                arm_sdk.arm.send_mit(
                    pos=q_mit_target,
                    vel=np.zeros(self._dof, dtype=np.float64),
                    kp=kp_cmd,
                    kd=kd_cmd,
                    tau=tau_cmd,
                )
            elif active_mode == "mit":
                # Unified MIT + Pinocchio g(q) + 200Hz software velocity limiter & anti-windup clamp
                limits = self._config.hardware.arm_limits
                jmin = np.asarray(limits.joint_min_rad[: self._dof], dtype=np.float64)
                jmax = np.asarray(limits.joint_max_rad[: self._dof], dtype=np.float64)
                with self._lock:
                    q_live = self._q_meas.copy()
                    qd_live = self._qd_meas.copy()
                    prev_tick = self._last_ctrl_tick_at
                    self._last_ctrl_tick_at = now_tick
                    dt_tick = (
                        max(0.0005, min(0.02, now_tick - prev_tick))
                        if prev_tick > 0
                        else max(0.0005, min(0.02, float(_dt or 0.005)))
                    )
                    q_cmd_prev = self._q_cmd.copy()
                    qd_ff_active = self._qd_ff_active and (now_tick - self._qd_ff_updated_at) <= 0.25
                    qd_ff_req = self._qd_ff_target.copy() if qd_ff_active else None
                    max_step = np.maximum(0.05, vlim) * dt_tick
                    step = np.clip(q_tgt - q_cmd_prev, -max_step, max_step)
                    q_cmd_next = q_cmd_prev + step
                    # Anti-windup tracking lead clamp + joint-limit hard clamp
                    max_lead = 0.25
                    q_cmd_next = np.clip(q_cmd_next, q_live - max_lead, q_live + max_lead)
                    q_cmd_next = np.clip(q_cmd_next, jmin, jmax)
                    self._q_cmd = q_cmd_next.copy()
                    if qd_ff_req is not None:
                        qd_ff = np.clip(qd_ff_req, -vlim, vlim)
                    else:
                        qd_ff = np.clip((q_cmd_next - q_cmd_prev) / dt_tick, -vlim, vlim)
                        if float(np.max(np.abs(q_tgt - q_cmd_next))) < 1e-4:
                            qd_ff = np.zeros(self._dof, dtype=np.float64)

                    hold_kp = self._gc_hold_kp.copy()
                    hold_kd = self._gc_hold_kd.copy()
                    exit_t0 = self._gc_exit_started_at
                    exit_dur = max(1e-3, self._gc_exit_duration)
                    exit_from_kp = self._gc_exit_from_kp.copy()
                    exit_from_kd = self._gc_exit_from_kd.copy()
                    tau_cap = self._gc_tau_cap.copy()
                    if exit_t0 > 0.0:
                        r_ex = max(0.0, min(1.0, (now_tick - exit_t0) / exit_dur))
                        b_ex = r_ex * r_ex * (3.0 - 2.0 * r_ex)
                        kp_cmd = exit_from_kp + b_ex * (hold_kp - exit_from_kp)
                        kd_cmd = exit_from_kd + b_ex * (hold_kd - exit_from_kd)
                        if r_ex >= 1.0:
                            self._gc_exit_started_at = 0.0
                        tau_i = np.zeros(self._dof, dtype=np.float64)
                        self._mit_integral = tau_i.copy()
                    else:
                        kp_cmd = hold_kp
                        kd_cmd = hold_kd
                        if qd_ff_req is not None:
                            # Gently leak integral term during active high-rate velocity servoing
                            # so direction reversals stay crisp without phase lag (tau_g handles gravity).
                            self._mit_integral *= max(0.0, 1.0 - 2.5 * dt_tick)
                            tau_i = self._mit_integral.copy()
                        else:
                            # Bounded anti-friction integral to remove residual steady-state droop
                            self._mit_integral = np.clip(
                                self._mit_integral + self._mit_ki * (q_cmd_next - q_live) * dt_tick,
                                -self._mit_i_cap,
                                self._mit_i_cap,
                            )
                            tau_i = self._mit_integral.copy()

                tau_g = self._compute_gravity_comp_tau(q_live, qd_live, include_soft_wall=False)
                tau_total = np.clip(tau_g + tau_i, -(tau_cap + self._mit_i_cap), tau_cap + self._mit_i_cap)
                arm_sdk.arm.send_mit(
                    pos=q_cmd_next,
                    vel=qd_ff,
                    kp=kp_cmd,
                    kd=kd_cmd,
                    tau=tau_total,
                )
            else:
                arm_sdk.arm.send_pos_vel(q_tgt, vlim=vlim)

            if has_gripper:
                if gc_active and not g_hold_locked:
                    # Zero-resistance hand-draggable MIT mode during zero-gravity teaching:
                    # motor stays enabled & reporting 200Hz telemetry with kp=0, kd=0, tau=0
                    # so the user can freely open/close the jaws by hand (matching disabled backdrive feel).
                    with self._lock:
                        g_pos_cur = self._gripper_pos_rad
                        self._gripper_target_rad = g_pos_cur
                        self._gripper_cmd_rad = g_pos_cur
                        self._last_gripper_ctrl_at = now_tick
                        self._gripper_thermal_derated = False
                    arm_sdk.gripper.send_mit(
                        np.array([g_pos_cur], dtype=np.float64),
                        vel=np.array([0.0], dtype=np.float64),
                        kp=np.array([0.0], dtype=np.float64),
                        kd=np.array([0.0], dtype=np.float64),
                        tau=np.array([0.0], dtype=np.float64),
                    )
                else:
                    # Real-time 200Hz MIT force-limited & velocity-ramped gripper control with temperature derating
                    with self._lock:
                        g_pos_cur = self._gripper_pos_rad
                        g_tau_cur = self._gripper_torq_nm
                        g_tgt = self._gripper_target_rad
                        g_cmd_prev = self._gripper_cmd_rad
                        prev_g_tick = self._last_gripper_ctrl_at
                        self._last_gripper_ctrl_at = now_tick
                        eff_torque_nm, _g_temp_c, g_derated = self._effective_gripper_torque_limit_locked(g_age)
                        self._gripper_effective_torque_nm = eff_torque_nm
                        self._gripper_thermal_derated = g_derated

                    g_dt = (
                        max(0.001, min(0.05, now_tick - prev_g_tick))
                        if prev_g_tick > 0.0
                        else max(0.001, min(0.05, float(_dt or 0.005)))
                    )
                    g_ratio = self._compute_gripper_open_ratio(g_pos_cur)
                    actively_holding = (0.06 < g_ratio < 0.90) and (abs(g_tau_cur) > 0.15)
                    kp_base = self._gripper_kp()
                    kd_val = self._gripper_kd()
                    kp_val = kp_base if (g_age < 25.0 or gc_active or actively_holding) else min(2.5, kp_base)

                    # 1. Smooth velocity ramp toward target (no single-step jump slam)
                    max_step = self._gripper_max_speed_rad_s() * g_dt
                    step_err = g_tgt - g_cmd_prev
                    if abs(step_err) > max_step:
                        q_ramp = g_cmd_prev + math.copysign(max_step, step_err)
                    else:
                        q_ramp = g_tgt

                    # 2. Real-time MIT position-lead clamp: |kp * (q_send - g_pos_cur)| <= eff_torque_nm
                    # Caps peak contact & holding torque from millisecond 0 without overshoot.
                    max_lead = eff_torque_nm / max(kp_val, 1e-3)
                    lead_err = q_ramp - g_pos_cur
                    if abs(lead_err) > max_lead:
                        q_send = g_pos_cur + math.copysign(max_lead, lead_err)
                        q_ramp = q_send  # Prevent ramp windup against grasped object
                    else:
                        q_send = q_ramp

                    with self._lock:
                        self._gripper_cmd_rad = q_ramp

                    arm_sdk.gripper.send_mit(
                        np.array([q_send], dtype=np.float64),
                        vel=np.array([0.0], dtype=np.float64),
                        kp=np.array([kp_val], dtype=np.float64),
                        kd=np.array([kd_val], dtype=np.float64),
                    )

            # Drain non-blocking CAN RX feedback at full control rate (~200 Hz, ~5 ms freshness)
            # without issuing explicit TX feedback requests (mirrors camera_holder MotorBridge bus loop).
            now = time.monotonic()
            if now - self._last_fb_poll_at >= 0.004:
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
                    if now - self._last_meta_poll_at >= 0.25:
                        self._last_meta_poll_at = now
                        self._refresh_motor_meta_nonblocking(arm_sdk)
                except Exception as exc:
                    logger.debug("B601 telemetry poll error: %s", exc)
        finally:
            self._mode_io_lock.release()

    def _refresh_motor_meta_nonblocking(self, arm_sdk: Any) -> None:
        """Read cached per-motor status/temp from motorbridge without issuing extra CAN TX."""
        motor_map = getattr(arm_sdk, "_motor_map", None)
        all_joints = getattr(arm_sdk, "_all_joints", None)
        if not motor_map or not all_joints:
            return
        updated: dict[str, dict[str, Any]] = {}
        for idx, jc in enumerate(all_joints):
            mot = motor_map.get(jc.name)
            st = mot.get_state() if mot is not None else None
            if st is None:
                updated[jc.name] = {
                    "name": jc.name,
                    "motor_id": getattr(jc, "motor_id", idx + 1),
                    "model": getattr(jc, "model", ""),
                    "online": False,
                    "status_code": None,
                    "status_label": "NO_RESPONSE",
                    "t_mos": None,
                    "t_rotor": None,
                }
            else:
                sc = int(getattr(st, "status_code", 0))
                fc = int(getattr(st, "fault_code", 0))
                updated[jc.name] = {
                    "name": jc.name,
                    "motor_id": getattr(jc, "motor_id", idx + 1),
                    "model": getattr(jc, "model", ""),
                    "online": True,
                    "status_code": sc,
                    "status_label": decode_damiao_status(sc, fc),
                    "t_mos": float(getattr(st, "t_mos", 0.0)),
                    "t_rotor": float(getattr(st, "t_rotor", 0.0)),
                }
        with self._lock:
            self._motor_meta.update(updated)

    def disconnect(self, *, park_first: bool = True) -> None:
        """Drop-proof disconnect: smoothly parks arm at <=0.5 rad/s BEFORE disabling torque."""
        with self._bus_lock:
            self._stop_zero_poller()
            with self._lock:
                arm_sdk = self._arm_sdk
                online = self._online
                torque_en = self._torque_enabled
                estopped = self._estop_latched
            if arm_sdk is None:
                with self._lock:
                    self._online = False
                    self._torque_enabled = False
                    self._zero_mode = False
                return

            if online and torque_en and park_first and not estopped:
                if self.is_gravity_comp_active:
                    try:
                        self.exit_gravity_compensation()
                    except Exception as exc:
                        logger.warning("Pre-disconnect exit_gravity_compensation failed: %s", exc)
                try:
                    logger.info("Parking B601 arm smoothly before disabling motor torque...")
                    self.park(speed_scale=0.6)
                except Exception as exc:
                    logger.warning("Pre-disconnect park failed (%s); proceeding to safe disable.", exc)

            with self._lock:
                self._online = False
                self._torque_enabled = False
                self._zero_mode = False
                self._gravity_comp_active = False
                self._gc_transitioning = False
                self._gc_payload_from_kg = 0.0
                self._gc_payload_target_kg = 0.0
                self._gc_payload_ramp_started_at = 0.0
                self._is_moving = False
                self._controller_stopped = True
            try:
                disconnect_sdk_cleanly(arm_sdk, disable_motors=True)
            finally:
                with self._lock:
                    self._arm_sdk = None

    def is_online(self) -> bool:
        with self._lock:
            return self._online

    # --- State & Sensor Telemetry ---

    def _compute_gripper_open_ratio(self, pos_rad: float) -> float:
        closed = self._gripper_closed_rad()
        opened = self._gripper_open_rad()
        span = opened - closed
        if abs(span) < 1e-6:
            return 0.0
        return max(0.0, min(1.0, (pos_rad - closed) / span))

    def forward_kinematics(self, joints_rad: list[float]) -> Pose3D | None:
        """Stateless nominal URDF FK (`base_link -> end_link`, excluding TCP offset)."""
        with self._lock:
            kin = self._kin
        if kin is None:
            sdk_root = _ensure_sdk_on_path(
                Path(str(self._transport()["sdk_dir"])) if self._transport().get("sdk_dir") else None
            )
            self._init_kinematics_if_needed(sdk_root)
            with self._lock:
                kin = self._kin
        if kin is None:
            return None
        try:
            xyz, rpy = kin.fk([float(v) for v in joints_rad[: self._dof]])
            return Pose3D(
                x=float(xyz[0]),
                y=float(xyz[1]),
                z=float(xyz[2]),
                roll=float(rpy[0]),
                pitch=float(rpy[1]),
                yaw=float(rpy[2]),
                frame_id=self._config.workspace.frame_id,
                unit="m",
                source="b601_fk",
            )
        except Exception as exc:
            logger.debug("Pinocchio stateless FK failed: %s", exc)
            return None

    def calibratable_zero_offset_joint_indices(self) -> list[int]:
        return [i for i in range(1, min(4, self._dof))]

    def get_joint_zero_offsets(self) -> list[float]:
        with self._lock:
            return list(self._joint_zero_offsets_rad)

    def set_joint_zero_offsets(self, offsets_rad: list[float]) -> list[float]:
        clean = normalize_joint_zero_offsets(offsets_rad, dof=self._dof)
        with self._lock:
            self._joint_zero_offsets_rad = clean
            self._fk_cache_q = None
            self._fk_cache_val = None
        return list(clean)

    def get_tcp_offset(self) -> list[float]:
        with self._lock:
            return list(self._tcp_offset_xyz_rpy)

    def set_tcp_offset(self, xyz_rpy: list[float]) -> list[float]:
        clean = normalize_tcp_offset(xyz_rpy)
        with self._lock:
            self._tcp_offset_xyz_rpy = clean
            self._fk_cache_q = None
            self._fk_cache_val = None
        return list(clean)

    def read_arm_state(self) -> ArmState:
        with self._lock:
            q_list = [float(x) for x in self._q_meas]
            qd_list = [float(x) for x in self._qd_meas]
            tau_list = [float(x) for x in self._tau_meas]
            gripper_pos = float(self._gripper_pos_rad)
            sampled = self._last_telemetry_at
            is_moving = self._is_moving
            ctrl_stopped = self._controller_stopped
            kin = self._kin
            dq = list(self._joint_zero_offsets_rad)
            tcp_off = list(self._tcp_offset_xyz_rpy)

        xyz, rpy = [0.26, 0.0, 0.19], [0.0, 0.0, 0.0]
        if kin is not None:
            q_key = (
                tuple(round(v, 5) for v in q_list),
                tuple(round(v, 5) for v in dq),
                tuple(round(v, 5) for v in tcp_off),
            )
            with self._lock:
                cached_fk = self._fk_cache_val if self._fk_cache_q == q_key else None
            if cached_fk is not None:
                xyz, rpy = cached_fk
            else:
                try:
                    q_kin = [q_list[i] + dq[i] for i in range(len(q_list))]
                    ee_xyz, ee_rpy = kin.fk(q_kin)
                    xyz, rpy = compose_tcp_pose(ee_xyz, ee_rpy, tcp_off)
                    with self._lock:
                        self._fk_cache_q = q_key
                        self._fk_cache_val = (list(xyz), list(rpy))
                except Exception as exc:
                    logger.debug("Pinocchio FK error: %s", exc)

        max_vel = max((abs(v) for v in qd_list), default=0.0)
        thresh = self._config.hardware.settling.velocity_threshold_rad_s
        effective_stopped = ctrl_stopped and (max_vel <= thresh) and (not is_moving)
        grip_ratio = round(self._compute_gripper_open_ratio(gripper_pos), 3)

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
            gripper_open_ratio=grip_ratio,
            is_moving=is_moving or (max_vel > thresh),
            controller_stopped=effective_stopped,
            sampled_at=sampled,
        )

    def read_gripper_feedback(self) -> GripperFeedback:
        with self._lock:
            pos_rad = self._gripper_pos_rad
            torq_nm = self._gripper_torq_nm
            sampled = self._last_telemetry_at
            g_age = time.monotonic() - self._gripper_last_cmd_at if self._gripper_last_cmd_at > 0 else 999.0
            eff_torque_nm, temp_c, derated = self._effective_gripper_torque_limit_locked(g_age)

        ratio = self._compute_gripper_open_ratio(pos_rad)
        # Heuristic contact force & holding estimate from gripper motor torque and partial closure
        contact_n = abs(torq_nm) * 10.0
        transport = self._transport()
        holding = (
            float(transport.get("gripper_hold_min_ratio", 0.03))
            < ratio < float(transport.get("gripper_hold_max_ratio", 0.90))
            and abs(torq_nm) > float(transport.get("gripper_hold_min_torque_nm", 0.15))
        )
        return GripperFeedback(
            open_ratio=round(ratio, 3),
            position_rad=round(float(pos_rad), 5),
            contact_force_n=round(contact_n, 3),
            is_holding_detected=holding,
            held_object_hint=None,
            torque_nm=round(torq_nm, 3),
            max_torque_nm=round(eff_torque_nm, 3),
            temperature_c=round(temp_c, 1) if temp_c is not None else None,
            thermal_derated=derated,
            sampled_at=sampled,
            source="b601_gripper_motor",
        )

    def read_obstacles(self) -> list[ObstacleInfo]:
        return []

    def read_human_state(self) -> HumanState:
        return HumanState(sampled_at=time.monotonic(), source="rgbd_camera")

    def _has_local_usb_video_device(self, *, force_refresh: bool = False) -> bool:
        """Fast cached check for local `/dev/video*` nodes (independent of arm CAN bus)."""
        now = time.monotonic()
        if not force_refresh and (now - self._usb_cam_cache_at) < 2.0:
            return self._usb_cam_present
        dev_root = Path("/dev")
        present = False
        if dev_root.exists():
            for p in dev_root.glob("video*"):
                if p.name.removeprefix("video").isdigit():
                    present = True
                    break
        self._usb_cam_present = present
        self._usb_cam_cache_at = now
        return present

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
            elif p.kind == "camera":
                # Depth cameras with dedicated SDK drivers (RealSense / Orbbec / ROS 2) are monitored
                # by `DepthCameraManager`; skip generic `/dev/video*` probe so host webcams don't mask them.
                drv_low = (p.driver or "").strip().lower()
                if any(tok in drv_low for tok in ("realsense", "orbbec", "ros2_rgbd")):
                    continue
                # USB camera plugs directly into host PC independently of the B601 CAN motor bus!
                cam_online = self._has_local_usb_video_device()
                sensors[p.sensor_id] = SensorHealth(
                    sensor_id=p.sensor_id,
                    status="online" if cam_online else "offline",
                    safety_critical=p.safety_critical,
                    fps=30.0 if cam_online else 0.0,
                    error_message="" if cam_online else "未在系统 /dev/video* 检测到 USB 摄像头",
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

    def _ensure_arm_motors_enabled(self, arm_sdk: Any) -> tuple[bool, str]:
        """Self-heal any arm joint (0x01..0x06) that unexpectedly fell into DISABLED (status_code=0x00)."""
        motor_map = getattr(arm_sdk, "_motor_map", None)
        if not isinstance(motor_map, dict):
            return True, "no_motor_map"
        disabled_names: list[str] = []
        faulted: list[str] = []
        for idx in range(self._dof):
            jname = f"joint{idx + 1}"
            mot = motor_map.get(jname)
            if mot is None or not callable(getattr(mot, "get_state", None)):
                continue
            try:
                st = mot.get_state()
            except Exception:
                st = None
            if st is None:
                continue
            sc = int(getattr(st, "status_code", 1))
            fc = int(getattr(st, "fault_code", 0))
            if fc != 0 or sc >= 0x08:
                faulted.append(f"{jname}:{decode_damiao_status(sc, fc)}")
            elif sc == 0:
                disabled_names.append(jname)
        if faulted:
            return False, f"arm motor fault(s): {', '.join(faulted)}"
        if not disabled_names:
            return True, "ok"

        logger.warning(
            "B601 detected disabled arm motor(s) %s while torque_enabled=True; re-enabling before motion.",
            disabled_names,
        )
        with self._bus_lock, self._mode_io_lock:
            try:
                arm_sdk.arm.enable()
                for jname in disabled_names:
                    mot = motor_map.get(jname)
                    if mot is not None and callable(getattr(mot, "enable", None)):
                        mot.enable()
                time.sleep(0.05)
                q_all, qd_all, tau_all = arm_sdk.get_state(request_feedback=True)
                with self._lock:
                    self._q_meas = np.asarray(q_all[: self._dof], dtype=np.float64)
                    self._qd_meas = np.asarray(qd_all[: self._dof], dtype=np.float64)
                    self._tau_meas = np.asarray(tau_all[: self._dof], dtype=np.float64)
                    self._q_target = self._q_meas.copy()
                    self._q_cmd = self._q_meas.copy()
                    self._last_telemetry_at = time.monotonic()
                self._refresh_motor_meta_nonblocking(arm_sdk)
            except Exception as exc:
                return False, f"arm motor re-enable failed: {exc}"

        still_disabled: list[str] = []
        for jname in disabled_names:
            mot = motor_map.get(jname)
            st = mot.get_state() if mot is not None and callable(getattr(mot, "get_state", None)) else None
            if st is not None and int(getattr(st, "status_code", 1)) == 0:
                still_disabled.append(jname)
        if still_disabled:
            return False, f"arm motor(s) stayed DISABLED after re-enable: {', '.join(still_disabled)}"
        return True, "reenabled"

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
            if not self._torque_enabled or self._zero_mode:
                return MotionResult(
                    ok=False,
                    message="B601 motor torque is disabled (zero-calibration mode); re-enable torque first.",
                )
            if self._estop_latched:
                return MotionResult(ok=False, message="B601 E-Stop is latched; motion rejected.")
            if self._gravity_comp_active:
                return MotionResult(
                    ok=False,
                    message="B601 is in gravity-compensation teaching mode; autonomous motion rejected.",
                )
            arm_sdk = self._arm_sdk

        ok_arm, arm_en_msg = self._ensure_arm_motors_enabled(arm_sdk)
        if not ok_arm:
            return MotionResult(ok=False, message=f"B601 {action_label} rejected: {arm_en_msg}")

        with self._motion_lock:
            self._soft_stop_event.clear()
            with self._lock:
                q_start = self._q_meas.copy()
            q_end = np.asarray(target_joints, dtype=np.float64)
            eff_vel = self._effective_joint_vel(speed_scale)
            waypoints, clearance_stage = self._plan_clearance_waypoints(q_start, q_end)
            if clearance_stage:
                logger.info(
                    "B601 %s inserting %s waypoint(s) (J3 clearance=%.2f rad) to clear J2 motor housing.",
                    action_label,
                    clearance_stage,
                    float(self._unfold_j3_clearance_rad() or 0.0),
                )

            first_motion_at = time.monotonic()
            vlim_arr = np.full(self._dof, eff_vel, dtype=np.float64)
            with self._lock:
                self._dispatch_count += 1
                self._is_moving = True
                self._controller_stopped = False
                self._vlim_target = vlim_arr
                self._qd_ff_active = False
                self._qd_ff_target = np.zeros(self._dof, dtype=np.float64)

            cancelled = False
            try:
                seg_start = q_start.copy()
                for wp_idx, wp in enumerate(waypoints):
                    traj, duration = _minimum_jerk_points(
                        seg_start,
                        wp,
                        max_joint_vel_rad_s=eff_vel,
                        step_hz=self._stream_hz,
                    )
                    dt_step = (duration / max(1, len(traj) - 1)) if duration > 0 else 0.0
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
                                self._q_cmd = self._q_meas.copy()
                                self._mit_integral = np.zeros(self._dof, dtype=np.float64)
                            break
                        with self._lock:
                            self._q_target = pt.copy()
                        if dt_step > 0:
                            time.sleep(dt_step)
                    if cancelled:
                        break

                    # For intermediate clearance waypoints, confirm physical J2/J3 actually cleared
                    # before starting the next segment so J5/J6 never drags over J2 motor housing.
                    if wp_idx < len(waypoints) - 1:
                        mid_deadline = time.monotonic() + 1.0
                        while time.monotonic() < mid_deadline:
                            if (
                                self._estop_latched
                                or self._soft_stop_event.is_set()
                                or (cancel_event is not None and cancel_event.is_set())
                            ):
                                cancelled = True
                                with self._lock:
                                    self._q_target = self._q_meas.copy()
                                    self._q_cmd = self._q_meas.copy()
                                    self._mit_integral = np.zeros(self._dof, dtype=np.float64)
                                break
                            with self._lock:
                                j3_err = abs(float(self._q_meas[2] - wp[2]))
                                j2_err = abs(float(self._q_meas[1] - wp[1]))
                            if j3_err <= 0.05 and j2_err <= 0.05:
                                break
                            time.sleep(0.02)
                        if cancelled:
                            break
                        seg_start = wp.copy()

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
            with self._lock:
                final_q = self._q_meas.copy()
            final_err = float(np.max(np.abs(q_end - final_q)))
            if final_err > 0.25:
                logger.error(
                    "B601 %s did not reach target (max_err=%.3f rad; target=%s, measured=%s).",
                    action_label,
                    final_err,
                    [round(float(x), 3) for x in q_end],
                    [round(float(x), 3) for x in final_q],
                )
                return MotionResult(
                    ok=False,
                    message=(
                        f"B601 {action_label} failed to reach target "
                        f"(residual joint error={final_err:.3f} rad; motors may be disabled or obstructed)."
                    ),
                    first_motion_at=first_motion_at,
                    details={
                        "action": action_label,
                        "target_joints_rad": [round(float(x), 4) for x in q_end],
                        "measured_joints_rad": [round(float(x), 4) for x in final_q],
                        "residual_error_rad": round(final_err, 4),
                    },
                )
            return MotionResult(
                ok=True,
                message=f"B601 {action_label} completed smoothly (max_vel={eff_vel:.2f} rad/s).",
                first_motion_at=first_motion_at,
                details={
                    "action": action_label,
                    "target_joints_rad": [round(float(x), 4) for x in q_end],
                    "effective_vel_rad_s": round(eff_vel, 3),
                    "clearance_stage": clearance_stage,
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
        """Atomically update 200Hz motor heartbeat target without blocking/settling per servo frame."""
        self._assert_layer1_verified()
        self._assert_within_joint_limits(joints_rad)

        if cancel_event is not None and cancel_event.is_set():
            return MotionResult(
                ok=False,
                message="B601 stream_joint_target cancelled.",
                details={"cancelled": True, "action": "stream_joint_target"},
            )

        q_end = np.asarray(joints_rad, dtype=np.float64)
        eff_vel = self._effective_joint_vel(speed_scale)
        qd_ff_arr: np.ndarray | None = None
        if joint_velocities_rad_s is not None:
            raw_qd = np.asarray(joint_velocities_rad_s[: self._dof], dtype=np.float64)
            if raw_qd.shape == (self._dof,) and np.isfinite(raw_qd).all():
                qd_ff_arr = np.clip(raw_qd, -eff_vel, eff_vel)
        first_motion_at = time.monotonic()

        gripper_target_rad: float | None = None
        if gripper_open_ratio is not None and self.is_peripheral_installed("gripper"):
            clamped_g = max(0.0, min(1.0, float(gripper_open_ratio)))
            closed = self._gripper_closed_rad()
            opened = self._gripper_open_rad()
            gripper_target_rad = closed + clamped_g * (opened - closed)

        req_torque_nm = None
        if gripper_max_torque_nm is not None:
            req_torque_nm, _ = resolve_gripper_torque_limit_nm(
                self._transport(), max_torque_nm=gripper_max_torque_nm, clamp_to_safe=True
            )

        with self._lock:
            if not self._online or self._arm_sdk is None:
                return MotionResult(ok=False, message="B601 hardware adapter is not connected.")
            if not self._torque_enabled or self._zero_mode:
                return MotionResult(
                    ok=False,
                    message="B601 motor torque is disabled (zero-calibration mode); re-enable torque first.",
                )
            if self._estop_latched:
                return MotionResult(ok=False, message="B601 E-Stop is latched; motion rejected.")
            if self._gravity_comp_active:
                return MotionResult(
                    ok=False,
                    message="B601 is in gravity-compensation teaching mode; autonomous motion rejected.",
                )
            if req_torque_nm is not None:
                self._gripper_torque_limit_nm = req_torque_nm
                eff_torque_nm, _, _ = self._effective_gripper_torque_limit_locked(0.0)
                self._gripper_effective_torque_nm = eff_torque_nm
            if qd_ff_arr is not None:
                # Synchronized per-joint velocity limits (POS_VEL) & direct velocity feedforward (MIT):
                # keeps all servo joints moving in exact Jacobian ratio while preserving stiff hold floor.
                vlim_floor = min(eff_vel, 0.10)
                pos_catchup = np.abs(q_end - self._q_meas) * 4.0
                vlim_arr = np.clip(np.maximum(np.abs(qd_ff_arr) * 1.15, pos_catchup), vlim_floor, eff_vel)
                self._qd_ff_target = qd_ff_arr.copy()
                self._qd_ff_active = True
                self._qd_ff_updated_at = first_motion_at
            else:
                vlim_arr = np.full(self._dof, eff_vel, dtype=np.float64)
                self._qd_ff_target = np.zeros(self._dof, dtype=np.float64)
                self._qd_ff_active = False

            self._soft_stop_event.clear()
            self._dispatch_count += 1
            self._q_target = q_end.copy()
            self._vlim_target = vlim_arr
            if gripper_target_rad is not None and getattr(self._arm_sdk, "has_gripper", False):
                self._gripper_target_rad = gripper_target_rad
                self._gripper_last_cmd_at = first_motion_at
            self._is_moving = True
            self._controller_stopped = False

        details: dict[str, Any] = {
            "action": "stream_joint_target",
            "target_joints_rad": [round(float(x), 4) for x in q_end],
            "effective_vel_rad_s": round(eff_vel, 3),
            "vlim_per_joint_rad_s": [round(float(x), 3) for x in vlim_arr],
        }
        if qd_ff_arr is not None:
            details["joint_velocities_rad_s"] = [round(float(x), 4) for x in qd_ff_arr]
        if gripper_target_rad is not None:
            details["gripper_target_rad"] = round(gripper_target_rad, 4)
        return MotionResult(
            ok=True,
            message="B601 streaming joint target updated.",
            first_motion_at=first_motion_at,
            details=details,
        )

    def _solve_pose_ik(
        self,
        pose: Pose3D,
        *,
        require_orientation: bool = False,
    ) -> tuple[bool, list[float], float, str]:
        with self._lock:
            kin = self._kin
            q_seed_raw = self._q_meas.copy()
            dq = list(self._joint_zero_offsets_rad)
            tcp_off = list(self._tcp_offset_xyz_rpy)
        if kin is None:
            return False, [], float("inf"), "Pinocchio kinematics model is unavailable; cannot solve IK for move_pose."

        q_seed_kin = [float(q_seed_raw[i]) + dq[i] for i in range(self._dof)]
        # Preserve current TCP orientation when caller leaves RPY at default zero (unless require_orientation=True)
        use_rpy: list[float] | None
        if (
            not require_orientation
            and abs(pose.roll) < 1e-6
            and abs(pose.pitch) < 1e-6
            and abs(pose.yaw) < 1e-6
        ):
            try:
                cur_ee_xyz, cur_ee_rpy = kin.fk(q_seed_kin)
                _, cur_tcp_rpy = compose_tcp_pose(cur_ee_xyz, cur_ee_rpy, tcp_off)
                use_rpy = cur_tcp_rpy
            except Exception:
                use_rpy = None
        else:
            use_rpy = [pose.roll, pose.pitch, pose.yaw]

        target_xyz = [pose.x, pose.y, pose.z]
        target_rpy = use_rpy
        if any(abs(v) > 1e-9 for v in tcp_off):
            if target_rpy is None:
                target_rpy = [0.0, 0.0, 0.0]
            target_xyz, target_rpy = strip_tcp_pose(target_xyz, target_rpy, tcp_off)

        ok_ik, q_kin_sol, err = kin.ik(
            target_xyz, target_rpy, q_seed_kin, require_orientation=require_orientation
        )
        if not ok_ik:
            mode_tag = "6-DoF orientation " if require_orientation else ""
            return (
                False,
                [],
                err,
                (
                    f"B601 {mode_tag}IK failed to reach ({pose.x:.3f}, {pose.y:.3f}, {pose.z:.3f})m "
                    f"(rpy=[{math.degrees(pose.roll):.1f}°, {math.degrees(pose.pitch):.1f}°, {math.degrees(pose.yaw):.1f}°], "
                    f"residual error={err:.4f}m)."
                ),
            )

        q_sol = [float(q_kin_sol[i]) - dq[i] for i in range(self._dof)]
        try:
            self._assert_within_joint_limits(q_sol)
        except ValueError as exc:
            return False, [], err, f"Solved IK violates B601 joint limits: {exc}"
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

        _ = q_seed  # _solve_pose_ik uses live arm state seed
        ok, q_sol, _err, _msg = self._solve_pose_ik(pose, require_orientation=require_orientation)
        if not ok:
            return False, [], 0.0
        limits = self._config.hardware.arm_limits
        margin = joint_limit_margin_score(
            q_sol, joint_min=limits.joint_min_rad, joint_max=limits.joint_max_rad
        )
        q_ref = list(q_seed) if q_seed is not None else list(self.read_arm_state().joint_positions_rad)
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
        self._assert_layer1_verified()
        ok_ik, q_sol, err, err_msg = self._solve_pose_ik(pose, require_orientation=require_orientation)
        if not ok_ik:
            return MotionResult(ok=False, message=err_msg, details={"ik_error": err})

        return self._stream_joint_trajectory(
            q_sol,
            speed_scale=speed_scale,
            cancel_event=cancel_event,
            action_label="move_pose",
        )

    def _ensure_gripper_motor_mit_enabled(
        self,
        arm_sdk: Any,
        *,
        force_reassert: bool = False,
    ) -> tuple[bool, str]:
        """Verify ONLY gripper motor 0x07 is enabled in MIT mode (never touches arm joints 0x01..0x06)."""
        motor_map = getattr(arm_sdk, "_motor_map", None)
        mot = motor_map.get("gripper") if isinstance(motor_map, dict) else None
        if mot is None:
            return True, "no_motor_handle"
        st = None
        if callable(getattr(mot, "get_state", None)):
            try:
                st = mot.get_state()
            except Exception:
                st = None
        sc = int(getattr(st, "status_code", 1)) if st is not None else 1
        fc = int(getattr(st, "fault_code", 0)) if st is not None else 0
        if fc != 0 or sc >= 0x08:
            lbl = decode_damiao_status(sc, fc)
            return False, f"gripper motor fault ({lbl}, status=0x{sc:02X}, fault=0x{fc:02X})"

        if sc != 0 and not force_reassert:
            return True, "ok"

        mit_mode: Any = 1
        try:
            from motorbridge import Mode

            mit_mode = Mode.MIT
        except Exception:
            mit_mode = 1

        logger.warning(
            "B601 re-asserting gripper motor 0x07 MIT mode + enable (status_code=0x%02X, force=%s).",
            sc,
            force_reassert,
        )
        with self._bus_lock, self._mode_io_lock:
            try:
                if callable(getattr(mot, "ensure_mode", None)):
                    mot.ensure_mode(mit_mode, 500)
                if callable(getattr(mot, "enable", None)):
                    mot.enable()
            except Exception as exc:
                logger.warning("B601 gripper 0x07 re-enable/mode_mit failed: %s", exc)
                return False, f"gripper re-enable failed: {exc}"
        return True, "reasserted"

    def set_gripper(
        self,
        open_ratio: float,
        *,
        target_object_id: str | None = None,
        max_torque_nm: float | None = None,
    ) -> MotionResult:
        self._assert_layer1_verified()
        if not self.is_peripheral_installed("gripper"):
            return MotionResult(ok=False, message="Gripper peripheral is not installed on this robot.")
        with self._lock:
            if not self._online or self._arm_sdk is None:
                return MotionResult(ok=False, message="B601 hardware adapter is not connected.")
            if not self._torque_enabled or self._zero_mode:
                return MotionResult(
                    ok=False,
                    message="B601 motor torque is disabled (zero-calibration mode); re-enable torque first.",
                )
            if self._estop_latched:
                return MotionResult(ok=False, message="B601 E-Stop is latched; gripper command rejected.")
            if not getattr(self._arm_sdk, "has_gripper", False):
                return MotionResult(ok=False, message="Gripper motor group is not configured in SDK YAML.")
            arm_sdk = self._arm_sdk

        # Self-heal individual gripper motor 0x07 if it ever fell into DISABLED (status_code=0x00)
        ok_gmot, gmot_msg = self._ensure_gripper_motor_mit_enabled(arm_sdk, force_reassert=False)
        if not ok_gmot:
            return MotionResult(ok=False, message=f"B601 gripper cannot actuate: {gmot_msg}")

        clamped = max(0.0, min(1.0, float(open_ratio)))
        closed = self._gripper_closed_rad()
        opened = self._gripper_open_rad()
        target_rad = closed + clamped * (opened - closed)
        req_torque_nm, max_safe_nm = resolve_gripper_torque_limit_nm(
            self._transport(),
            max_torque_nm=max_torque_nm,
            clamp_to_safe=True,
        )
        # Opening jaws never crushes an object: ensure brisk opening torque across long (-4.5 rad) strokes
        if clamped >= 0.5 and max_torque_nm is None:
            req_torque_nm = round(min(max_safe_nm, max(req_torque_nm, 1.40)), 3)

        first_motion_at = time.monotonic()
        with self._lock:
            self._dispatch_count += 1
            start_pos = self._gripper_pos_rad
            if clamped >= 0.5 and self._gc_payload_target_kg > 0.0:
                # Anti-float safety: begin clearing payload compensation BEFORE jaws release object!
                self._set_gc_payload_ramp_locked(0.0, ramp_duration=0.20)
            self._gc_gripper_hold_locked = True
            self._gripper_torque_limit_nm = req_torque_nm
            eff_torque_nm, _temp_c, _derated = self._effective_gripper_torque_limit_locked(0.0)
            self._gripper_effective_torque_nm = eff_torque_nm
            self._gripper_target_rad = target_rad
            self._gripper_cmd_rad = start_pos
            self._gripper_last_cmd_at = first_motion_at

        # Friction-realistic travel budget (handles long -4.5 rad strokes cleanly without false timeout)
        travel_rad = abs(target_rad - start_pos)
        kd_val = self._gripper_kd()
        net_torque_est = max(0.25, eff_torque_nm - 0.25)
        est_speed = min(self._gripper_max_speed_rad_s(), max(0.65, net_torque_est / max(kd_val, 0.25)))
        wait_budget = max(2.2, min(5.5, travel_rad / est_speed + 1.25))
        deadline = time.monotonic() + wait_budget
        stall_since: float | None = None
        stalled = False
        reasserted_zero_torque = False
        while time.monotonic() < deadline:
            with self._lock:
                if self._estop_latched:
                    return MotionResult(ok=False, message="Gripper interrupted by E-Stop.")
                cur_pos = self._gripper_pos_rad
                vel = abs(self._gripper_vel_rad_s)
                torq = abs(self._gripper_torq_nm)
                active_lim = max(0.15, float(self._gripper_effective_torque_nm or eff_torque_nm))
            diff = abs(cur_pos - target_rad)
            if diff <= 0.06 and vel <= 0.05:
                break

            # Detect zero-torque non-response on 0x07 (e.g. motor dropped out of MIT/enable) and self-heal once
            elapsed = time.monotonic() - first_motion_at
            if (
                not reasserted_zero_torque
                and elapsed >= 0.35
                and abs(cur_pos - start_pos) < 0.025
                and diff > 0.20
                and torq < 0.08
            ):
                reasserted_zero_torque = True
                ok_re, _msg_re = self._ensure_gripper_motor_mit_enabled(arm_sdk, force_reassert=True)
                if ok_re:
                    with self._lock:
                        self._gripper_cmd_rad = self._gripper_pos_rad
                        self._gripper_last_cmd_at = time.monotonic()
                    deadline = min(first_motion_at + 6.0, time.monotonic() + max(1.8, travel_rad / est_speed + 0.8))
                    stall_since = None
                    time.sleep(0.04)
                    continue

            stall_torq_thresh = max(0.18, 0.72 * active_lim)
            if diff > 0.08 and vel <= 0.04 and torq >= stall_torq_thresh:
                if stall_since is None:
                    stall_since = time.monotonic()
                elif time.monotonic() - stall_since >= 0.20:
                    stalled = True
                    break
            else:
                stall_since = None
            time.sleep(0.025)

        with self._lock:
            final_pos = self._gripper_pos_rad
            final_torq = self._gripper_torq_nm
            final_diff = abs(final_pos - target_rad)
            g_meta = dict(self._motor_meta.get("gripper") or {})
            final_eff_torque, final_temp_c, final_derated = self._effective_gripper_torque_limit_locked(
                time.monotonic() - first_motion_at
            )
            self._gripper_effective_torque_nm = final_eff_torque
            self._gripper_thermal_derated = final_derated
            if stalled or final_diff > 0.12:
                # Anchor target near measured position with force-bounded inward bias so fragile objects
                # stop being squeezed while heavy objects keep holding at up to final_eff_torque!
                if clamped < 0.5 and final_diff > 0.04:
                    hold_lead = final_eff_torque / max(1.0, self._gripper_kp())
                    bias = math.copysign(min(hold_lead, final_diff), target_rad - final_pos)
                    self._gripper_target_rad = final_pos + bias
                else:
                    self._gripper_target_rad = final_pos
                self._gripper_cmd_rad = self._gripper_target_rad
            if self._gravity_comp_active and clamped >= 0.85 and final_diff <= 0.15:
                # After explicitly opening during teaching, return to hand-draggable compliant mode
                self._gc_gripper_hold_locked = False

        if final_diff > 0.15 and clamped >= 0.5:
            g_status_lbl = g_meta.get("status_label") or "UNKNOWN"
            return MotionResult(
                ok=False,
                message=(
                    f"B601 gripper stalled at {final_pos:+.3f} rad (target={target_rad:+.3f} rad, "
                    f"torque={final_torq:+.2f} Nm, limit={final_eff_torque:.2f} Nm, motor_status={g_status_lbl}; "
                    f"configured closed={closed:+.3f}, open={opened:+.3f} rad). "
                    "Target relaxed to prevent motor overheating. Run `scripts/b601_dm_bringup_check.py --monitor` "
                    "to measure real gripper_closed_rad / gripper_open_rad (check +/- open direction)."
                ),
                first_motion_at=first_motion_at,
                details={
                    "open_ratio": clamped,
                    "target_rad": round(target_rad, 4),
                    "measured_rad": round(final_pos, 4),
                    "torque_nm": round(final_torq, 3),
                    "max_torque_nm": round(final_eff_torque, 3),
                    "temperature_c": round(final_temp_c, 1) if final_temp_c is not None else None,
                    "thermal_derated": final_derated,
                    "motor_status": g_status_lbl,
                    "reasserted_mit_enable": reasserted_zero_torque,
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
                f"(target={target_rad:+.3f} rad, measured={final_pos:+.3f} rad, "
                f"max_torque={final_eff_torque:.2f} Nm)."
            ),
            first_motion_at=first_motion_at,
            details={
                "open_ratio": clamped,
                "target_rad": round(target_rad, 4),
                "measured_rad": round(final_pos, 4),
                "torque_nm": round(final_torq, 3),
                "max_torque_nm": round(final_eff_torque, 3),
                "temperature_c": round(final_temp_c, 1) if final_temp_c is not None else None,
                "thermal_derated": final_derated,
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

    def look_desk(
        self,
        *,
        speed_scale: float = 0.6,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        """Smoothly raise arm to elevated desk-inspection pose (gripper pointing straight down)."""
        return self._stream_joint_trajectory(
            self._look_desk_joints(),
            speed_scale=min(1.0, speed_scale),
            cancel_event=cancel_event,
            action_label="look_desk",
        )

    def look_forward(
        self,
        *,
        speed_scale: float = 0.6,
        cancel_event: threading.Event | None = None,
    ) -> MotionResult:
        """Smoothly raise arm to elevated horizontal forward-looking pose."""
        return self._stream_joint_trajectory(
            self._look_forward_joints(),
            speed_scale=min(1.0, speed_scale),
            cancel_event=cancel_event,
            action_label="look_forward",
        )

    # --- Stopping & E-Stop ---

    def soft_stop(self) -> float:
        ts = time.monotonic()
        self._soft_stop_event.set()
        with self._lock:
            # Freeze target & MIT slew command at current measured pose so arm holds safely without dropping,
            # and clear streaming motion latch so read_arm_state() reflects real motor velocity settling.
            self._q_target = self._q_meas.copy()
            self._q_cmd = self._q_meas.copy()
            self._qd_ff_target = np.zeros(self._dof, dtype=np.float64)
            self._qd_ff_active = False
            self._mit_integral = np.zeros(self._dof, dtype=np.float64)
            self._is_moving = False
            self._controller_stopped = True
        return ts

    def emergency_stop(self, reason: str) -> tuple[float, float]:
        ts = time.monotonic()
        self._soft_stop_event.set()
        with self._lock:
            self._estop_latched = True
            self._torque_enabled = False
            self._gravity_comp_active = False
            self._gc_transitioning = False
            self._gc_payload_from_kg = 0.0
            self._gc_payload_target_kg = 0.0
            self._gc_payload_ramp_started_at = 0.0
            self._qd_ff_target = np.zeros(self._dof, dtype=np.float64)
            self._qd_ff_active = False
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

    @property
    def is_estop_latched(self) -> bool:
        with self._lock:
            return self._estop_latched

    def is_hardware_estop_active(self) -> bool:
        with self._lock:
            return self._hw_estop_active

    def clear_estop_latch(self) -> None:
        with self._lock:
            arm_sdk = self._arm_sdk
            online = self._online
            estop_latched = self._estop_latched
            torque_enabled = self._torque_enabled
            zero_mode = self._zero_mode
            telemetry_age = time.monotonic() - self._last_telemetry_at if self._last_telemetry_at > 0 else 999.0
            meta_snapshot = dict(self._motor_meta)
        if online and arm_sdk is not None:
            # Fast-path when the 200Hz control loop is already running cleanly with fresh non-faulted
            # telemetry (e.g. recovering from a startup-offline FAULT_STOP after reconnect) so we do
            # not contend with the live USB-CAN bus thread.
            faulted_cached = [
                name
                for name, m in meta_snapshot.items()
                if int(m.get("fault_code", 0) or 0) != 0
                or (m.get("status_code") is not None and int(m["status_code"]) >= 0x08)
            ]
            if (
                not estop_latched
                and torque_enabled
                and not zero_mode
                and telemetry_age < 0.5
                and not faulted_cached
            ):
                with self._lock:
                    self._soft_stop_event.clear()
                return

            with self._bus_lock:
                self._stop_zero_poller()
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
                self._update_motor_meta_from_telemetry(telemetry)
                init_vlim = np.full(self._dof, self._default_safe_joint_vel(), dtype=np.float64)
                with self._lock:
                    self._q_meas = np.asarray(telemetry.q_all[: self._dof], dtype=np.float64)
                    self._qd_meas = np.asarray(telemetry.qd_all[: self._dof], dtype=np.float64)
                    self._tau_meas = np.asarray(telemetry.tau_all[: self._dof], dtype=np.float64)
                    self._q_target = self._q_meas.copy()
                    self._q_cmd = self._q_meas.copy()
                    self._mit_integral = np.zeros(self._dof, dtype=np.float64)
                    self._vlim_target = init_vlim
                    if has_gripper and len(telemetry.q_all) > self._dof:
                        self._gripper_pos_rad = float(telemetry.q_all[self._dof])
                        self._gripper_target_rad = self._gripper_pos_rad
                        self._gripper_cmd_rad = self._gripper_pos_rad
                    self._gc_gripper_hold_locked = True
                    self._gc_paused_lock = False
                    self._gc_exit_started_at = 0.0
                    self._last_ctrl_tick_at = 0.0
                    self._last_telemetry_at = time.monotonic()
                try:
                    self._configure_arm_startup_mode(
                        arm_sdk,
                        q_arm=self._q_meas.copy(),
                        qd_arm=self._qd_meas.copy(),
                        init_vlim=init_vlim,
                        has_gripper=has_gripper,
                    )
                except Exception as exc:
                    logger.warning("B601 mode/enable after estop clear failed: %s", exc)
                with self._lock:
                    self._estop_latched = False
                    self._torque_enabled = True
                    self._zero_mode = False
                    self._soft_stop_event.clear()
        else:
            with self._lock:
                self._estop_latched = False
                self._soft_stop_event.clear()

    # --- Per-Motor Diagnostics, Read-Only Probe, Free-Drive & Zero Calibration ---

    def _start_zero_mode_poller(self, arm_sdk: Any) -> None:
        self._stop_zero_poller()
        self._zero_poll_stop.clear()

        def _poll_loop() -> None:
            while not self._zero_poll_stop.is_set():
                try:
                    tel = poll_verified_motor_states(
                        arm_sdk,
                        arm_dof=self._dof,
                        max_polls=3,
                        poll_interval_s=0.02,
                        require_gripper=False,
                    )
                    self._update_motor_meta_from_telemetry(tel)
                    has_gripper = bool(getattr(arm_sdk, "has_gripper", False)) and self.is_peripheral_installed("gripper")
                    with self._lock:
                        self._q_meas = np.asarray(tel.q_all[: self._dof], dtype=np.float64).copy()
                        self._qd_meas = np.asarray(tel.qd_all[: self._dof], dtype=np.float64).copy()
                        self._tau_meas = np.asarray(tel.tau_all[: self._dof], dtype=np.float64).copy()
                        if has_gripper and len(tel.q_all) > self._dof:
                            self._gripper_pos_rad = float(tel.q_all[self._dof])
                            self._gripper_vel_rad_s = float(tel.qd_all[self._dof])
                            self._gripper_torq_nm = float(tel.tau_all[self._dof])
                        self._last_telemetry_at = time.monotonic()
                except Exception as exc:
                    logger.debug("B601 zero-mode read-only poll error: %s", exc)
                self._zero_poll_stop.wait(0.12)

        self._zero_poll_thread = threading.Thread(
            target=_poll_loop,
            name="b601-zero-mode-poller",
            daemon=True,
        )
        self._zero_poll_thread.start()

    def read_motor_diagnostics(self) -> dict[str, Any]:
        """Return live per-joint & gripper telemetry, temps, limits, and USB serial diagnostics."""
        joint_labels = [
            "J1 底座旋转",
            "J2 肩部俯仰",
            "J3 肘部俯仰",
            "J4 腕部俯仰",
            "J5 腕部偏航",
            "J6 末端滚转",
        ]
        arm = self.read_arm_state()
        grip = self.read_gripper_feedback()
        limits = self._config.hardware.arm_limits
        ports = discover_dm_serial_ports()

        with self._lock:
            online = self._online
            torque_en = self._torque_enabled
            zero_mode = self._zero_mode
            connect_err = self._last_connect_error
            resolved_port = self._resolved_serial_port or str(self._transport().get("serial_port", "auto"))
            meta_copy = {k: dict(v) for k, v in self._motor_meta.items()}
            g_pos = self._gripper_pos_rad
            g_vel = self._gripper_vel_rad_s
            g_tau = self._gripper_torq_nm
            has_gripper_cfg = self.is_peripheral_installed("gripper")

        closed_rad = self._gripper_closed_rad()
        open_rad = self._gripper_open_rad()
        motors: list[dict[str, Any]] = []
        for idx in range(self._dof):
            jname = f"joint{idx + 1}"
            m = meta_copy.get(jname, {})
            pos = float(arm.joint_positions_rad[idx]) if idx < len(arm.joint_positions_rad) else 0.0
            vel = float(arm.joint_velocities_rad_s[idx]) if idx < len(arm.joint_velocities_rad_s) else 0.0
            tau = float(arm.joint_torques_nm[idx]) if idx < len(arm.joint_torques_nm) else 0.0
            lo = float(limits.joint_min_rad[idx]) if idx < len(limits.joint_min_rad) else -3.14
            hi = float(limits.joint_max_rad[idx]) if idx < len(limits.joint_max_rad) else 3.14
            m_online = bool(m.get("online", online))
            m_status = str(
                m.get("status_label")
                or ("ENABLED" if (online and torque_en) else ("DISABLED" if zero_mode else "OFFLINE"))
            )
            mid_int = int(m.get("motor_id", idx + 1))
            motors.append(
                {
                    "name": jname,
                    "label": joint_labels[idx] if idx < len(joint_labels) else f"J{idx + 1}",
                    "motor_id": f"0x{mid_int:02X}",
                    "model": str(m.get("model") or ("4340P" if idx < 3 else "4310")),
                    "online": m_online,
                    "status_code": m.get("status_code"),
                    "status_label": m_status,
                    "pos_rad": round(pos, 5),
                    "pos_deg": round(math.degrees(pos), 2),
                    "vel_rad_s": round(vel, 4),
                    "torque_nm": round(tau, 3),
                    "t_mos_c": m.get("t_mos"),
                    "t_rotor_c": m.get("t_rotor"),
                    "min_rad": round(lo, 3),
                    "max_rad": round(hi, 3),
                    "within_limits": bool(lo - 0.06 <= pos <= hi + 0.06),
                }
            )

        if has_gripper_cfg:
            gm = meta_copy.get("gripper", {})
            g_online = bool(gm.get("online", online))
            g_status = str(
                gm.get("status_label")
                or ("ENABLED" if (online and torque_en) else ("DISABLED" if zero_mode else "OFFLINE"))
            )
            motors.append(
                {
                    "name": "gripper",
                    "label": "Gripper 夹爪",
                    "motor_id": f"0x{int(gm.get('motor_id', 7)):02X}",
                    "model": str(gm.get("model") or "4310"),
                    "online": g_online,
                    "status_code": gm.get("status_code"),
                    "status_label": g_status,
                    "pos_rad": round(g_pos, 5),
                    "pos_deg": round(math.degrees(g_pos), 2),
                    "vel_rad_s": round(g_vel, 4),
                    "torque_nm": round(g_tau, 3),
                    "t_mos_c": gm.get("t_mos"),
                    "t_rotor_c": gm.get("t_rotor"),
                    "min_rad": round(min(closed_rad, open_rad), 3),
                    "max_rad": round(max(closed_rad, open_rad), 3),
                    "within_limits": True,
                }
            )

        return {
            "adapter": self.adapter_name,
            "is_simulation": False,
            "connected": online,
            "torque_enabled": torque_en,
            "zero_mode": zero_mode,
            "arm_control_mode": self.arm_control_mode,
            "gravity_comp_active": self.is_gravity_comp_active,
            "gripper_compliant": self.is_gripper_compliant,
            "layer1_verified": bool(self._config.hardware.layer1_safety_record.verified),
            "connect_error": connect_err,
            "serial_port": resolved_port,
            "available_ports": [
                {
                    "device": p.device,
                    "by_id": p.by_id,
                    "vid": p.vid,
                    "pid": p.pid,
                    "manufacturer": p.manufacturer,
                    "product": p.product,
                    "is_dm_candidate": p.is_dm_candidate,
                    "is_likely_non_can": p.is_likely_non_can,
                }
                for p in ports
            ],
            "gripper_closed_rad": round(closed_rad, 4),
            "gripper_open_rad": round(open_rad, 4),
            "gripper_open_ratio": grip.open_ratio,
            "speed_config": self.get_motion_speed_config(),
            "ee_pose": arm.ee_pose.model_dump(),
            "motors": motors,
        }

    def probe_read_only(self, *, serial_port: str | None = None) -> dict[str, Any]:
        """Zero-torque read-only bus telemetry refresh (safe even while Layer-1 unverified or offline)."""
        with self._bus_lock:
            with self._lock:
                active_sdk = self._arm_sdk
                online = self._online
                torque_en = self._torque_enabled

            if active_sdk is not None and online and torque_en:
                # Already streaming at 200Hz; just refresh metadata from live cache without stalling bus
                self._refresh_motor_meta_nonblocking(active_sdk)
                return self.read_motor_diagnostics()

            if active_sdk is not None:
                tel = poll_verified_motor_states(
                    active_sdk,
                    arm_dof=self._dof,
                    max_polls=12,
                    poll_interval_s=0.025,
                    require_gripper=False,
                )
                self._update_motor_meta_from_telemetry(tel)
                with self._lock:
                    self._q_meas = np.asarray(tel.q_all[: self._dof], dtype=np.float64).copy()
                    self._qd_meas = np.asarray(tel.qd_all[: self._dof], dtype=np.float64).copy()
                    self._tau_meas = np.asarray(tel.tau_all[: self._dof], dtype=np.float64).copy()
                    if len(tel.q_all) > self._dof:
                        self._gripper_pos_rad = float(tel.q_all[self._dof])
                        self._gripper_vel_rad_s = float(tel.qd_all[self._dof])
                        self._gripper_torq_nm = float(tel.tau_all[self._dof])
                    self._last_telemetry_at = time.monotonic()
                return self.read_motor_diagnostics()

            # Disconnected: open a temporary zero-torque read-only connection, poll once, then release ALL handles
            temp_sdk, _hw_yaml, resolved_channel, _ports = self._build_sdk_instance(serial_port_override=serial_port)
            try:
                _connect_sdk_with_retry(temp_sdk)
                tel = poll_verified_motor_states(
                    temp_sdk,
                    arm_dof=self._dof,
                    max_polls=20,
                    poll_interval_s=0.03,
                    require_gripper=False,
                )
                self._update_motor_meta_from_telemetry(tel)
                with self._lock:
                    self._resolved_serial_port = resolved_channel
                    self._q_meas = np.asarray(tel.q_all[: self._dof], dtype=np.float64).copy()
                    self._qd_meas = np.asarray(tel.qd_all[: self._dof], dtype=np.float64).copy()
                    self._tau_meas = np.asarray(tel.tau_all[: self._dof], dtype=np.float64).copy()
                    if len(tel.q_all) > self._dof:
                        self._gripper_pos_rad = float(tel.q_all[self._dof])
                        self._gripper_vel_rad_s = float(tel.qd_all[self._dof])
                        self._gripper_torq_nm = float(tel.tau_all[self._dof])
                    self._last_telemetry_at = time.monotonic()
            finally:
                try:
                    disconnect_sdk_cleanly(temp_sdk, disable_motors=False)
                except Exception:
                    pass
            return self.read_motor_diagnostics()

    def set_torque_enabled(self, enabled: bool) -> dict[str, Any]:
        """Toggle motor torque: False enters zero-torque free-drive for manual zeroing; True re-locks."""
        with self._bus_lock:
            if not enabled:
                with self._lock:
                    arm_sdk = self._arm_sdk
                if arm_sdk is not None:
                    try:
                        arm_sdk.stop_control_loop()
                    except Exception:
                        pass
                    try:
                        arm_sdk.disable_all()
                    except Exception as exc:
                        logger.warning("B601 disable_all() warning: %s", exc)
                    with self._lock:
                        self._torque_enabled = False
                        self._zero_mode = True
                        self._gravity_comp_active = False
                        self._gc_transitioning = False
                        self._is_moving = False
                        self._controller_stopped = True
                    self._start_zero_mode_poller(arm_sdk)
                    return {
                        "ok": True,
                        "torque_enabled": False,
                        "zero_mode": True,
                        "message": "已释放全部电机力矩（自由手掰校零模式），页面正实时刷新各关节与夹爪角度。",
                        "diagnostics": self.read_motor_diagnostics(),
                    }

                # Not connected yet: open a read-only zero-torque bus session (works even if Layer-1 unverified!)
                ro_sdk, _hw_yaml, resolved_channel, _ports = self._build_sdk_instance()
                try:
                    _connect_sdk_with_retry(ro_sdk)
                    try:
                        ro_sdk.disable_all()
                    except Exception:
                        pass
                    tel = poll_verified_motor_states(
                        ro_sdk,
                        arm_dof=self._dof,
                        max_polls=20,
                        poll_interval_s=0.03,
                        require_gripper=False,
                    )
                except Exception:
                    try:
                        disconnect_sdk_cleanly(ro_sdk, disable_motors=False)
                    except Exception:
                        pass
                    raise
                self._update_motor_meta_from_telemetry(tel)
                with self._lock:
                    self._arm_sdk = ro_sdk
                    self._resolved_serial_port = resolved_channel
                    self._torque_enabled = False
                    self._zero_mode = True
                    self._q_meas = np.asarray(tel.q_all[: self._dof], dtype=np.float64).copy()
                    self._qd_meas = np.asarray(tel.qd_all[: self._dof], dtype=np.float64).copy()
                    self._tau_meas = np.asarray(tel.tau_all[: self._dof], dtype=np.float64).copy()
                    if len(tel.q_all) > self._dof:
                        self._gripper_pos_rad = float(tel.q_all[self._dof])
                        self._gripper_vel_rad_s = float(tel.qd_all[self._dof])
                        self._gripper_torq_nm = float(tel.tau_all[self._dof])
                    self._last_telemetry_at = time.monotonic()
                self._start_zero_mode_poller(ro_sdk)
                return {
                    "ok": True,
                    "torque_enabled": False,
                    "zero_mode": True,
                    "message": f"已在 {resolved_channel} 建立零力矩手掰校零会话（未使能任何电机力矩）。",
                    "diagnostics": self.read_motor_diagnostics(),
                }

            # Re-enabling torque requires Layer-1 verification (Hard Invariant #8) and zero-jump target lock!
            self._assert_layer1_verified()
            self._stop_zero_poller()
            with self._lock:
                arm_sdk = self._arm_sdk
            if arm_sdk is None:
                self.connect()
                return {
                    "ok": True,
                    "torque_enabled": True,
                    "zero_mode": False,
                    "message": "机械臂已重新连接并零跳变使能锁定。",
                    "diagnostics": self.read_motor_diagnostics(),
                }

            has_gripper = bool(getattr(arm_sdk, "has_gripper", False)) and self.is_peripheral_installed("gripper")
            tel = poll_verified_motor_states(
                arm_sdk,
                arm_dof=self._dof,
                max_polls=20,
                poll_interval_s=0.03,
                require_gripper=has_gripper,
            )
            if tel.missing_arm_motors or tel.faulted_motors:
                raise RuntimeError(
                    "重新使能失败：电机反馈异常 "
                    f"(missing={tel.missing_arm_motors}, faulted={tel.faulted_motors})。"
                )
            self._update_motor_meta_from_telemetry(tel)
            init_vlim = np.full(self._dof, self._default_safe_joint_vel(), dtype=np.float64)
            with self._lock:
                self._q_meas = np.asarray(tel.q_all[: self._dof], dtype=np.float64).copy()
                self._qd_meas = np.asarray(tel.qd_all[: self._dof], dtype=np.float64).copy()
                self._tau_meas = np.asarray(tel.tau_all[: self._dof], dtype=np.float64).copy()
                self._q_target = self._q_meas.copy()  # Zero-jump lock!
                self._q_cmd = self._q_meas.copy()
                self._mit_integral = np.zeros(self._dof, dtype=np.float64)
                self._vlim_target = init_vlim
                if has_gripper and len(tel.q_all) > self._dof:
                    self._gripper_pos_rad = float(tel.q_all[self._dof])
                    self._gripper_target_rad = self._gripper_pos_rad
                    self._gripper_cmd_rad = self._gripper_pos_rad
                self._gc_gripper_hold_locked = True
                self._gc_paused_lock = False
                self._gc_exit_started_at = 0.0
                self._last_ctrl_tick_at = 0.0
                self._last_telemetry_at = time.monotonic()
                self._last_connect_error = None

            self._configure_arm_startup_mode(
                arm_sdk,
                q_arm=self._q_meas.copy(),
                qd_arm=self._qd_meas.copy(),
                init_vlim=init_vlim,
                has_gripper=has_gripper,
            )
            ctrl_rate = float(self._transport().get("control_rate_hz", 200.0))
            with self._lock:
                self._online = True
                self._torque_enabled = True
                self._zero_mode = False
                self._is_moving = False
                self._controller_stopped = True
            arm_sdk.start_control_loop(self._control_loop_cb, rate=ctrl_rate)
            return {
                "ok": True,
                "torque_enabled": True,
                "zero_mode": False,
                "message": "电机已零跳变锁定当前姿态并重新使能。",
                "diagnostics": self.read_motor_diagnostics(),
            }

    def zero_joints(
        self,
        joint_names: list[str] | None = None,
        *,
        serial_port: str | None = None,
    ) -> dict[str, Any]:
        """Write motor software zero position (`set_zero_position()`) while motors are disabled.

        Works for all arm joints (default), a single joint (e.g. `['joint2']`), or `['gripper']`.
        Motors are strictly kept disabled (zero torque) throughout zero calibration.
        """
        targets = joint_names or [f"joint{i}" for i in range(1, self._dof + 1)]
        created_temp = False
        with self._bus_lock:
            with self._lock:
                arm_sdk = self._arm_sdk
                was_zero_mode = self._zero_mode

            self._stop_zero_poller()
            if arm_sdk is None:
                arm_sdk, _hw_yaml, resolved_channel, _ports = self._build_sdk_instance(
                    serial_port_override=serial_port
                )
                _connect_sdk_with_retry(arm_sdk)
                created_temp = True
                with self._lock:
                    self._resolved_serial_port = resolved_channel
            else:
                try:
                    arm_sdk.stop_control_loop()
                except Exception:
                    pass
                with self._lock:
                    self._torque_enabled = False
                    self._zero_mode = True

            zeroed: list[str] = []
            errors: list[str] = []
            try:
                arm_sdk.disable_all()
                time.sleep(0.25)

                motor_map = getattr(arm_sdk, "_motor_map", None)
                ctrl_map = getattr(arm_sdk, "_ctrl_map", None)
                if not motor_map:
                    raise RuntimeError("Underlying SDK does not expose per-motor map for zero calibration.")

                for jname in targets:
                    mot = motor_map.get(jname)
                    if mot is None:
                        errors.append(f"{jname}: 未在电机配置中找到")
                        continue
                    # Wait for motor to confirm DISABLED (status_code == 0) before writing zero
                    ready = False
                    for _ in range(25):
                        try:
                            mot.request_feedback()
                        except Exception:
                            pass
                        time.sleep(0.025)
                        for ctrl in (ctrl_map or {}).values():
                            try:
                                ctrl.poll_feedback_once()
                            except Exception:
                                pass
                        st = mot.get_state()
                        if st is not None and int(getattr(st, "status_code", -1)) == 0:
                            ready = True
                            break
                    if not ready:
                        errors.append(f"{jname}: 未收到失能态(status=0)反馈，跳过校零")
                        continue
                    try:
                        mot.set_zero_position()
                        zeroed.append(jname)
                    except Exception as exc:
                        errors.append(f"{jname}: 写零失败 ({exc})")
                    time.sleep(0.1)

                # Re-poll fresh encoder positions right after zeroing
                tel = poll_verified_motor_states(
                    arm_sdk,
                    arm_dof=self._dof,
                    max_polls=15,
                    poll_interval_s=0.03,
                    require_gripper=False,
                )
                self._update_motor_meta_from_telemetry(tel)
                with self._lock:
                    self._q_meas = np.asarray(tel.q_all[: self._dof], dtype=np.float64).copy()
                    self._qd_meas = np.asarray(tel.qd_all[: self._dof], dtype=np.float64).copy()
                    self._tau_meas = np.asarray(tel.tau_all[: self._dof], dtype=np.float64).copy()
                    self._q_target = self._q_meas.copy()
                    if len(tel.q_all) > self._dof:
                        self._gripper_pos_rad = float(tel.q_all[self._dof])
                        self._gripper_target_rad = self._gripper_pos_rad
                        self._gripper_cmd_rad = self._gripper_pos_rad
                    self._last_telemetry_at = time.monotonic()
            finally:
                if created_temp:
                    try:
                        disconnect_sdk_cleanly(arm_sdk, disable_motors=False)
                    except Exception:
                        pass
                elif was_zero_mode or not self._torque_enabled:
                    self._start_zero_mode_poller(arm_sdk)

            ok = len(zeroed) > 0 and len(errors) == 0
            msg = (
                f"校零完成：已将 {zeroed} 当前位置写入电机零点（电机保持失能状态，确认安全后可点击“重新使能锁定”）。"
                if ok
                else f"校零部分或全部失败（成功={zeroed}，异常={'; '.join(errors)}）。"
            )
            return {
                "ok": ok,
                "zeroed_joints": zeroed,
                "errors": errors,
                "message": msg,
                "diagnostics": self.read_motor_diagnostics(),
            }

    def calibrate_gripper_endpoint(
        self,
        endpoint: str,
        *,
        rad: float | None = None,
    ) -> dict[str, Any]:
        """Record live (or explicit) gripper motor angle as 'closed' or 'open' endpoint & persist."""
        if endpoint not in ("closed", "open"):
            return {"ok": False, "message": "endpoint 必须为 'closed' 或 'open'。"}
        if rad is None:
            # Refresh live reading if disconnected or in zero mode
            if not (self._online and self._torque_enabled):
                try:
                    self.probe_read_only()
                except Exception:
                    pass
            with self._lock:
                val = float(self._gripper_pos_rad)
        else:
            val = float(rad)

        with self._lock:
            t = dict(self._config.hardware.transport or {})
            key = "gripper_closed_rad" if endpoint == "closed" else "gripper_open_rad"
            t[key] = round(val, 4)
            self._config.hardware.transport = t
        self._save_persisted_gripper_calibration()
        return {
            "ok": True,
            "endpoint": endpoint,
            "value_rad": round(val, 4),
            "gripper_closed_rad": round(self._gripper_closed_rad(), 4),
            "gripper_open_rad": round(self._gripper_open_rad(), 4),
            "message": (
                f"已将夹爪 {endpoint} 端点标定为 {val:+.4f} rad 并持久化保存 "
                f"（当前闭合={self._gripper_closed_rad():+.4f} rad，张开={self._gripper_open_rad():+.4f} rad）。"
            ),
            "diagnostics": self.read_motor_diagnostics(),
        }

    # --- Kinesthetic Teaching: MIT Gravity Compensation ---

    @property
    def is_gravity_comp_active(self) -> bool:
        with self._lock:
            return bool(self._gravity_comp_active and not self._gc_paused_lock)

    def _resolve_gc_vector(self, value: float | list[float] | np.ndarray, default: float) -> np.ndarray:
        if isinstance(value, (int, float)):
            return np.full(self._dof, float(value), dtype=np.float64)
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size == 1:
            return np.full(self._dof, float(arr[0]), dtype=np.float64)
        if arr.size >= self._dof:
            return arr[: self._dof].copy()
        out = np.full(self._dof, default, dtype=np.float64)
        out[: arr.size] = arr
        return out

    def _load_gravity_comp_profile(
        self,
        *,
        kp: float | None = None,
        kd: float | None = None,
        tau_scale: list[float] | None = None,
        transition_duration: float | None = None,
    ) -> dict[str, Any]:
        """Resolve gravity compensation gains from SDK hw_yaml + transport overrides + call args."""
        profile: dict[str, Any] = {
            "kp": 1.5,
            "kd": 1.0,
            "tau_scale": [1.0] * self._dof,
            "joint_direction": [1.0] * self._dof,
            "transition_duration": 0.5,
            "tau_cap_nm": [9.0, 9.0, 9.0, 3.5, 3.5, 3.5][: self._dof],
        }
        sdk_root = _ensure_sdk_on_path(
            Path(str(self._transport()["sdk_dir"])) if self._transport().get("sdk_dir") else None
        )
        if sdk_root is not None:
            hw_yaml_path = sdk_root / "config" / self._resolve_sdk_hw_yaml()
            if hw_yaml_path.is_file():
                try:
                    import yaml

                    raw = yaml.safe_load(hw_yaml_path.read_text(encoding="utf-8")) or {}
                    gc = raw.get("gravity_compensation") if isinstance(raw, dict) else None
                    if isinstance(gc, dict):
                        for k in ("kp", "kd", "tau_scale", "joint_direction", "transition_duration"):
                            if k in gc and gc[k] is not None:
                                profile[k] = gc[k]
                except Exception as exc:
                    logger.debug("Failed to parse gravity_compensation from %s: %s", hw_yaml_path, exc)

        transport_gc = self._transport().get("gravity_compensation")
        if isinstance(transport_gc, dict):
            for k in ("kp", "kd", "tau_scale", "joint_direction", "transition_duration", "tau_cap_nm"):
                if k in transport_gc and transport_gc[k] is not None:
                    profile[k] = transport_gc[k]

        if kp is not None:
            profile["kp"] = float(kp)
        if kd is not None:
            profile["kd"] = float(kd)
        if tau_scale is not None:
            profile["tau_scale"] = list(tau_scale)
        if transition_duration is not None:
            profile["transition_duration"] = float(transition_duration)
        return profile

    def _resolve_mit_hold_gains(self, arm_sdk: Any) -> tuple[np.ndarray, np.ndarray]:
        t = self._transport()
        default_hold_kp = np.array([120.0, 120.0, 120.0, 18.0, 18.0, 18.0], dtype=np.float64)[: self._dof]
        default_hold_kd = np.array([8.0, 8.0, 8.0, 2.0, 2.0, 2.0], dtype=np.float64)[: self._dof]
        if t.get("mit_hold_kp") is not None:
            resolved_kp = self._resolve_gc_vector(t["mit_hold_kp"], 120.0)
        else:
            sdk_kp = getattr(arm_sdk.arm, "_mit_kp", None)
            resolved_kp = (
                np.asarray(sdk_kp, dtype=np.float64)[: self._dof].copy()
                if sdk_kp is not None and len(sdk_kp) >= self._dof
                else default_hold_kp
            )
        if t.get("mit_hold_kd") is not None:
            resolved_kd = self._resolve_gc_vector(t["mit_hold_kd"], 8.0)
        else:
            sdk_kd = getattr(arm_sdk.arm, "_mit_kd", None)
            resolved_kd = (
                np.asarray(sdk_kd, dtype=np.float64)[: self._dof].copy()
                if sdk_kd is not None and len(sdk_kd) >= self._dof
                else default_hold_kd
            )
        return resolved_kp, resolved_kd

    def _configure_arm_startup_mode(
        self,
        arm_sdk: Any,
        *,
        q_arm: np.ndarray,
        qd_arm: np.ndarray,
        init_vlim: np.ndarray,
        has_gripper: bool,
    ) -> None:
        """Configure arm mode (MIT+g(q) default on DM for 0ms seamless teaching, or POS_VEL) before enable."""
        target_mode = self._configured_arm_control_mode()
        prof = self._load_gravity_comp_profile()
        hold_kp, hold_kd = self._resolve_mit_hold_gains(arm_sdk)
        with self._lock:
            self._gc_hold_kp = hold_kp
            self._gc_hold_kd = hold_kd
            self._gc_compliant_kp = self._resolve_gc_vector(prof["kp"], 1.5)
            self._gc_compliant_kd = self._resolve_gc_vector(prof["kd"], 1.0)
            self._gc_tau_scale = self._resolve_gc_vector(prof["tau_scale"], 1.0)
            self._gc_joint_direction = self._resolve_gc_vector(prof["joint_direction"], 1.0)
            self._gc_tau_cap = self._resolve_gc_vector(prof["tau_cap_nm"], 9.0)
            self._gc_transition_duration = max(0.05, min(3.0, float(prof["transition_duration"])))

        with self._mode_io_lock:
            if target_mode == "mit":
                arm_sdk.arm.mode_mit()
                if has_gripper:
                    arm_sdk.gripper.mode_mit()
                arm_sdk.arm.enable()
                if has_gripper:
                    arm_sdk.gripper.enable()
                # Immediately seed stiff MIT hold + gravity feedforward so motors never idle after enable
                tau_hold = self._compute_gravity_comp_tau(q_arm, qd_arm, include_soft_wall=False)
                arm_sdk.arm.send_mit(
                    pos=q_arm,
                    vel=np.zeros(self._dof, dtype=np.float64),
                    kp=hold_kp,
                    kd=hold_kd,
                    tau=tau_hold,
                )
                with self._lock:
                    self._active_arm_mode = "mit"
            else:
                arm_sdk.arm.mode_pos_vel(vlim=init_vlim)
                if has_gripper:
                    arm_sdk.gripper.mode_mit()
                arm_sdk.arm.enable()
                if has_gripper:
                    arm_sdk.gripper.enable()
                # Immediately seed zero-jump position lock before the first 200Hz control tick
                arm_sdk.arm.send_pos_vel(q_arm, vlim=init_vlim)
                with self._lock:
                    self._active_arm_mode = "posvel"

    def _switch_arm_mode_at_park(
        self,
        arm_sdk: Any,
        *,
        target_mode: str,
        q_hold: np.ndarray,
        qd_hold: np.ndarray | None = None,
        hold_kp: np.ndarray | None = None,
        hold_kd: np.ndarray | None = None,
        init_vlim: np.ndarray | None = None,
        has_gripper: bool = False,
    ) -> np.ndarray:
        """Atomically switch Damiao arm joints (0x01..0x06) between POS_VEL and MIT at `park`.

        Damiao firmware requires motors to be disabled cleanly to latch `RID_CTRL_MODE` / PID
        registers and MUST be explicitly re-enabled afterward (matching official Seeed SDK
        `gravity_compensation.py` / `3_mit_control.py` / `4_pos_vel_control.py`). Only arm
        joints `joint1..joint6` are disabled individually so gripper `0x07` stays locked when
        carrying a heavy object.
        """
        q_seed = np.asarray(q_hold, dtype=np.float64).copy()
        qd_seed = (
            np.asarray(qd_hold, dtype=np.float64).copy()
            if qd_hold is not None
            else np.zeros(self._dof, dtype=np.float64)
        )
        motor_map = getattr(arm_sdk, "_motor_map", None)
        has_motor_map = isinstance(motor_map, dict)

        with self._mode_io_lock:
            # 1. Individually disable ONLY arm joints (0x01..0x06) while safely folded at park;
            #    never call disable_all() so gripper 0x07 does not drop a held object.
            if has_motor_map:
                disabled_any = False
                for idx in range(self._dof):
                    mot = motor_map.get(f"joint{idx + 1}")
                    if mot is not None and callable(getattr(mot, "disable", None)):
                        try:
                            mot.disable()
                            disabled_any = True
                        except Exception as exc:
                            logger.debug("B601 pre-switch disable joint%d ignored: %s", idx + 1, exc)
                if disabled_any:
                    with self._lock:
                        self._last_telemetry_at = time.monotonic()
                    time.sleep(0.06)

            # 2. Switch control mode with return-value verification & single retry;
            #    always re-enable arm (+ gripper) afterward even if mode switch raises so motors never stay DISABLED.
            ok_mode: Any = True
            try:
                for attempt in range(2):
                    if target_mode == "mit":
                        ok_mode = arm_sdk.arm.mode_mit()
                    else:
                        ok_mode = arm_sdk.arm.mode_pos_vel(vlim=init_vlim)
                    # Active CAN register write completed without bus disconnect -> refresh telemetry watchdog
                    with self._lock:
                        self._last_telemetry_at = time.monotonic()
                    if ok_mode is not False:
                        break
                    logger.warning(
                        "B601 arm mode switch to %s returned False (attempt %d/2); retrying...",
                        target_mode,
                        attempt + 1,
                    )
                    time.sleep(0.08)
            finally:
                arm_sdk.arm.enable()
                if has_gripper:
                    arm_sdk.gripper.enable()
                with self._lock:
                    self._last_telemetry_at = time.monotonic()

            if ok_mode is False:
                raise RuntimeError(f"Damiao arm mode switch to '{target_mode}' failed on one or more joints.")

            # 4. Verify live Damiao motor status_code != 0 (ENABLED) and refresh post-switch pose
            if has_motor_map:
                time.sleep(0.04)
                try:
                    q_all, qd_all, tau_all = arm_sdk.get_state(request_feedback=True)
                    q_seed = np.asarray(q_all[: self._dof], dtype=np.float64).copy()
                    qd_seed = np.asarray(qd_all[: self._dof], dtype=np.float64).copy()
                    with self._lock:
                        self._q_meas = q_seed.copy()
                        self._qd_meas = qd_seed.copy()
                        self._tau_meas = np.asarray(tau_all[: self._dof], dtype=np.float64).copy()
                        self._last_telemetry_at = time.monotonic()
                except Exception as exc:
                    logger.debug("B601 post-switch feedback poll error: %s", exc)

                disabled_after: list[str] = []
                faulted_after: list[str] = []
                for idx in range(self._dof):
                    jname = f"joint{idx + 1}"
                    mot = motor_map.get(jname)
                    st = mot.get_state() if mot is not None and callable(getattr(mot, "get_state", None)) else None
                    if st is None:
                        continue
                    sc = int(getattr(st, "status_code", 1))
                    fc = int(getattr(st, "fault_code", 0))
                    if fc != 0 or sc >= 0x08:
                        faulted_after.append(f"{jname}:{decode_damiao_status(sc, fc)}")
                    elif sc == 0:
                        disabled_after.append(jname)

                if disabled_after and not faulted_after:
                    logger.warning(
                        "B601 arm joint(s) %s remained DISABLED after mode_%s; issuing per-motor enable.",
                        disabled_after,
                        target_mode,
                    )
                    for jname in disabled_after:
                        mot = motor_map.get(jname)
                        if mot is not None and callable(getattr(mot, "enable", None)):
                            mot.enable()
                    with self._lock:
                        self._last_telemetry_at = time.monotonic()
                    time.sleep(0.05)
                    try:
                        q_all, qd_all, tau_all = arm_sdk.get_state(request_feedback=True)
                        q_seed = np.asarray(q_all[: self._dof], dtype=np.float64).copy()
                        qd_seed = np.asarray(qd_all[: self._dof], dtype=np.float64).copy()
                    except Exception:
                        pass
                    still_disabled = []
                    for jname in disabled_after:
                        mot = motor_map.get(jname)
                        st = mot.get_state() if mot is not None and callable(getattr(mot, "get_state", None)) else None
                        if st is not None and int(getattr(st, "status_code", 1)) == 0:
                            still_disabled.append(jname)
                    disabled_after = still_disabled

                self._refresh_motor_meta_nonblocking(arm_sdk)
                if faulted_after:
                    raise RuntimeError(
                        f"Damiao arm motor fault after mode switch to '{target_mode}': {', '.join(faulted_after)}"
                    )
                if disabled_after:
                    raise RuntimeError(
                        f"Damiao arm motor(s) stayed DISABLED after mode switch to '{target_mode}': "
                        f"{', '.join(disabled_after)}"
                    )

            if has_gripper:
                self._ensure_gripper_motor_mit_enabled(arm_sdk, force_reassert=False)

            # 5. Seed first active hold frame immediately before resuming the 200Hz loop
            if target_mode == "mit":
                kp_use = hold_kp if hold_kp is not None else self._gc_hold_kp.copy()
                kd_use = hold_kd if hold_kd is not None else self._gc_hold_kd.copy()
                tau_hold = self._compute_gravity_comp_tau(q_seed, qd_seed, include_soft_wall=False)
                arm_sdk.arm.send_mit(
                    pos=q_seed,
                    vel=np.zeros(self._dof, dtype=np.float64),
                    kp=kp_use,
                    kd=kd_use,
                    tau=tau_hold,
                )
            else:
                vlim_use = (
                    init_vlim
                    if init_vlim is not None
                    else np.full(self._dof, self._default_safe_joint_vel(), dtype=np.float64)
                )
                arm_sdk.arm.send_pos_vel(q_seed, vlim=vlim_use)

        return q_seed

    def prepare_mit_mode_at_park(self) -> dict[str, Any]:
        """Safely transition from POS_VEL to stiff MIT+g(q) hold ONLY while folded at `park`.

        Used by L2 partial segment re-teaching (`re_teach_segment`) so the arm switches
        POS_VEL -> MIT cleanly at `park` (zero mid-air drop) before smoothly rising to an
        elevated segment start pose in MIT+g(q).
        """
        self._assert_layer1_verified()
        with self._lock:
            arm_sdk = self._arm_sdk
            online = self._online
            torque_en = self._torque_enabled
            zero_mode = self._zero_mode
            estop = self._estop_latched
            active_mode = self._active_arm_mode
        if not online or arm_sdk is None or estop or not torque_en or zero_mode:
            return {"ok": False, "arm_control_mode": active_mode, "message": "机械臂未处于可切换使能状态。"}
        if active_mode == "mit":
            return {"ok": True, "arm_control_mode": "mit", "switched": False, "message": "当前已处于 MIT 模式。"}
        if not self._is_near_park_pose(tol_rad=0.15):
            return {
                "ok": False,
                "arm_control_mode": active_mode,
                "message": "机械臂当前未处于折叠停靠位（park），禁止在半空从 POS_VEL 切换至 MIT 模式。",
            }

        prof = self._load_gravity_comp_profile()
        hold_kp, hold_kd = self._resolve_mit_hold_gains(arm_sdk)
        has_gripper = bool(getattr(arm_sdk, "has_gripper", False)) and self.is_peripheral_installed("gripper")
        with self._bus_lock:
            with self._lock:
                if not self._online or self._arm_sdk is None or self._estop_latched:
                    return {"ok": False, "arm_control_mode": self._active_arm_mode, "message": "硬件状态变化。"}
                self._gc_transitioning = True
                self._gc_hold_kp = hold_kp
                self._gc_hold_kd = hold_kd
                self._gc_compliant_kp = self._resolve_gc_vector(prof["kp"], 1.5)
                self._gc_compliant_kd = self._resolve_gc_vector(prof["kd"], 1.0)
                self._gc_tau_scale = self._resolve_gc_vector(prof["tau_scale"], 1.0)
                self._gc_joint_direction = self._resolve_gc_vector(prof["joint_direction"], 1.0)
                self._gc_tau_cap = self._resolve_gc_vector(prof["tau_cap_nm"], 9.0)
                self._gc_transition_duration = max(0.05, min(3.0, float(prof["transition_duration"])))
                q_hold = self._q_meas.copy()
                qd_hold = self._qd_meas.copy()
            try:
                q_seeded = self._switch_arm_mode_at_park(
                    arm_sdk,
                    target_mode="mit",
                    q_hold=q_hold,
                    qd_hold=qd_hold,
                    hold_kp=hold_kp,
                    hold_kd=hold_kd,
                    has_gripper=has_gripper,
                )
                with self._lock:
                    self._active_arm_mode = "mit"
                    self._q_target = q_seeded.copy()
                    self._q_cmd = q_seeded.copy()
                    self._mit_integral = np.zeros(self._dof, dtype=np.float64)
                    self._gc_exit_started_at = 0.0
                    self._gc_transitioning = False
            except Exception as exc:
                with self._lock:
                    self._gc_transitioning = False
                return {"ok": False, "arm_control_mode": self._active_arm_mode, "message": f"停靠位切入 MIT 失败：{exc}"}

        return {"ok": True, "arm_control_mode": "mit", "switched": True, "message": "已在停靠位安全切入 MIT 保持态。"}

    def restore_configured_arm_mode_at_park(self) -> dict[str, Any]:
        """Safely fold to `park` (if needed) and restore configured `posvel` mode after an aborted MIT prep."""
        target_mode = self._configured_arm_control_mode()
        with self._lock:
            arm_sdk = self._arm_sdk
            online = self._online
            estop = self._estop_latched
            active_mode = self._active_arm_mode
        if not online or arm_sdk is None or estop or active_mode == target_mode or target_mode == "mit":
            return {"ok": True, "arm_control_mode": active_mode}

        parked_ok = self._is_near_park_pose(tol_rad=0.15)
        if not parked_ok:
            park_res = self.park(speed_scale=0.6)
            parked_ok = bool(park_res.ok) and self._is_near_park_pose(tol_rad=0.20)
        if not parked_ok:
            return {"ok": False, "arm_control_mode": self.arm_control_mode, "message": "未能安全折叠回 park，暂保持 MIT 锁定。"}

        init_vlim = np.full(self._dof, self._default_safe_joint_vel(), dtype=np.float64)
        has_gripper = bool(getattr(arm_sdk, "has_gripper", False)) and self.is_peripheral_installed("gripper")
        with self._bus_lock:
            with self._lock:
                self._gc_transitioning = True
                q_final = self._q_meas.copy()
                self._q_target = q_final
                self._q_cmd = q_final
                self._vlim_target = init_vlim
            try:
                q_seeded = self._switch_arm_mode_at_park(
                    arm_sdk,
                    target_mode="posvel",
                    q_hold=q_final,
                    init_vlim=init_vlim,
                    has_gripper=has_gripper,
                )
                with self._lock:
                    self._q_target = q_seeded.copy()
                    self._q_cmd = q_seeded.copy()
                    self._active_arm_mode = "posvel"
            except Exception as exc:
                logger.warning("Failed to restore B601 POS_VEL mode at park: %s", exc)
            finally:
                with self._lock:
                    self._gc_transitioning = False
        return {"ok": self.arm_control_mode == "posvel", "arm_control_mode": self.arm_control_mode}

    def _is_near_park_pose(self, tol_rad: float = 0.15) -> bool:
        park_q = np.asarray(self._park_joints(), dtype=np.float64)
        with self._lock:
            q_cur = self._q_meas.copy()
        return bool(float(np.max(np.abs(q_cur - park_q))) <= tol_rad)

    def _compute_gravity_comp_tau(
        self,
        q_arm: np.ndarray,
        qd_arm: np.ndarray,
        *,
        include_soft_wall: bool = True,
    ) -> np.ndarray:
        """Compute scaled gravity feedforward torque + optional soft joint-limit restoring wall."""
        with self._lock:
            kin = self._kin
            tau_scale = self._gc_tau_scale.copy()
            jdir = self._gc_joint_direction.copy()
            base_tau_cap = self._gc_tau_cap.copy()
            eff_payload_kg = self._effective_gc_payload_kg_locked()

        tau_g = np.zeros(self._dof, dtype=np.float64)
        tau_payload = np.zeros(self._dof, dtype=np.float64)
        if kin is not None and callable(getattr(kin, "gravity_torque", None)):
            try:
                raw_g = np.asarray(kin.gravity_torque(q_arm * jdir), dtype=np.float64).reshape(-1)
                if raw_g.size >= self._dof and np.all(np.isfinite(raw_g[: self._dof])):
                    tau_g = raw_g[: self._dof] * jdir * tau_scale
                if eff_payload_kg > 1e-4 and callable(getattr(kin, "payload_gravity_torque", None)):
                    raw_p = np.asarray(
                        kin.payload_gravity_torque(q_arm * jdir, eff_payload_kg),
                        dtype=np.float64,
                    ).reshape(-1)
                    if raw_p.size >= self._dof and np.all(np.isfinite(raw_p[: self._dof])):
                        tau_payload = raw_p[: self._dof] * jdir
            except Exception as exc:
                logger.debug("Pinocchio gravity_torque failed: %s", exc)

        # Keep empty-arm conservative cap (9.0 / 3.5 Nm) unchanged when unloaded;
        # dynamically allow collision-safe headroom (<= 80% collision threshold) when carrying heavy payload.
        tau_cap = base_tau_cap.copy()
        if eff_payload_kg > 1e-4:
            coll_list = list(self._config.safety.collision_torque_thresholds_nm or [])
            if len(coll_list) >= self._dof:
                safe_coll_cap = np.asarray(coll_list[: self._dof], dtype=np.float64) * 0.80
            else:
                default_coll = float(self._config.safety.collision_torque_threshold_nm)
                safe_coll_cap = np.full(self._dof, default_coll * 0.80, dtype=np.float64)
            tau_cap = np.maximum(base_tau_cap, safe_coll_cap)

        tau_wall = np.zeros(self._dof, dtype=np.float64)
        if include_soft_wall:
            # Soft haptic boundary wall within 0.08 rad of joint limits during human drag teaching
            limits = self._config.hardware.arm_limits
            soft_margin = 0.08
            wall_kp = 18.0
            wall_kd = 1.5
            for i in range(self._dof):
                lo = float(limits.joint_min_rad[i])
                hi = float(limits.joint_max_rad[i])
                qi = float(q_arm[i])
                qdi = float(qd_arm[i]) if i < qd_arm.size else 0.0
                if qi < lo + soft_margin:
                    penetration = (lo + soft_margin) - qi
                    tau_wall[i] = wall_kp * penetration - wall_kd * min(0.0, qdi)
                elif qi > hi - soft_margin:
                    penetration = qi - (hi - soft_margin)
                    tau_wall[i] = -wall_kp * penetration - wall_kd * max(0.0, qdi)

        tau_total = np.clip(tau_g + tau_payload + tau_wall, -tau_cap, tau_cap)
        with self._lock:
            self._gc_last_tau_g = (tau_g + tau_payload).copy()
        return tau_total

    def set_gravity_comp_payload(
        self,
        payload_kg: float,
        *,
        ramp_duration: float = 0.40,
        apply_safety_scale: bool = True,
    ) -> dict[str, Any]:
        """Smoothly set or clear end-effector payload compensation (kg) with anti-float safety scaling."""
        max_kg = self._max_gc_payload_kg()
        req = float(payload_kg)
        if not math.isfinite(req) or req < 0.0 or req > max_kg + 1e-6:
            return {
                "ok": False,
                "payload_kg": self.gravity_comp_payload_kg,
                "message": f"负载重量 {req:.2f} kg 超出 B601 安全补偿范围 [0.00, {max_kg:.2f}] kg。",
            }
        manual_scale = max(
            0.50,
            min(1.0, float(self._transport().get("gravity_comp_manual_payload_scale", 0.90))),
        )
        eff = round(min(max_kg, req * (manual_scale if apply_safety_scale else 1.0)), 3) if req > 0.0 else 0.0
        with self._lock:
            self._set_gc_payload_ramp_locked(eff, ramp_duration=ramp_duration)
        return {
            "ok": True,
            "requested_payload_kg": round(req, 3),
            "payload_kg": eff,
            "message": (
                f"已平滑加载末端负载重力补偿：目标 {req:.2f} kg，保守生效 {eff:.2f} kg（防空载上飘，松爪自动归零）。"
                if eff > 0.0
                else "已平滑清零末端负载重力补偿。"
            ),
        }

    def estimate_payload_kg(
        self,
        *,
        sample_duration_sec: float = 0.45,
        apply_compensation: bool = True,
        resume_after: bool = True,
    ) -> dict[str, Any]:
        """Stationary sensorless payload weighing via Pinocchio vertical Jacobian + joint torque residuals.

        Locks the arm briefly if currently in compliant drag, verifies zero motion / low disturbance
        (rejects if human is still pushing the arm), solves least-squares mass on load-bearing joints,
        applies conservative anti-float scaling (default 85%), and optionally resumes compliant drag.
        """
        with self._lock:
            online = self._online
            torque_en = self._torque_enabled
            zero_mode = self._zero_mode
            estop = self._estop_latched
            kin = self._kin
            was_dragging = bool(self._gravity_comp_active and not self._gc_paused_lock)
            tau_scale = self._gc_tau_scale.copy()
            jdir = self._gc_joint_direction.copy()

        if not online or estop or not torque_en or zero_mode:
            return {
                "ok": False,
                "estimated_payload_kg": 0.0,
                "applied_payload_kg": 0.0,
                "payload_kg": self.gravity_comp_payload_kg,
                "message": "机械臂未在线使能，无法执行静止称重。",
            }
        if kin is None or not callable(getattr(kin, "ee_vertical_jacobian", None)):
            return {
                "ok": False,
                "estimated_payload_kg": 0.0,
                "applied_payload_kg": 0.0,
                "payload_kg": self.gravity_comp_payload_kg,
                "message": "Pinocchio 运动学模型未初始化，无法执行自动称重。",
            }

        paused_here = False
        if was_dragging:
            p_res = self.pause_gravity_compensation()
            if not p_res.get("ok"):
                return {
                    "ok": False,
                    "estimated_payload_kg": 0.0,
                    "applied_payload_kg": 0.0,
                    "payload_kg": self.gravity_comp_payload_kg,
                    "message": f"称重前锁稳姿态失败：{p_res.get('message')}",
                }
            paused_here = True
            time.sleep(0.12)  # Extra settle beyond pause_gravity_compensation ramp

        try:
            dur = max(0.20, min(1.5, float(sample_duration_sec)))
            deadline = time.monotonic() + dur
            q_samples: list[np.ndarray] = []
            qd_samples: list[np.ndarray] = []
            tau_samples: list[np.ndarray] = []
            while time.monotonic() < deadline or len(q_samples) < 6:
                with self._lock:
                    if self._estop_latched or not self._online:
                        return {
                            "ok": False,
                            "estimated_payload_kg": 0.0,
                            "applied_payload_kg": 0.0,
                            "payload_kg": self.gravity_comp_payload_kg,
                            "message": "称重过程被急停或断连中断。",
                        }
                    q_samples.append(self._q_meas.copy())
                    qd_samples.append(self._qd_meas.copy())
                    tau_samples.append(self._tau_meas.copy())
                time.sleep(0.025)

            q_arr = np.vstack(q_samples)
            qd_arr = np.vstack(qd_samples)
            tau_arr = np.vstack(tau_samples)

            max_vel = float(np.max(np.abs(qd_arr)))
            load_idx = [i for i in (1, 2, 3) if i < self._dof]
            tau_std = float(np.max(np.std(tau_arr[:, load_idx], axis=0))) if load_idx else 0.0
            if max_vel > 0.12 or tau_std > 0.85:
                return {
                    "ok": False,
                    "estimated_payload_kg": 0.0,
                    "applied_payload_kg": 0.0,
                    "payload_kg": self.gravity_comp_payload_kg,
                    "message": (
                        f"检测到机械臂仍在晃动或受人手外力（max_vel={max_vel:.2f} rad/s, "
                        f"tau_std={tau_std:.2f} Nm），请先松开手静止 0.5 秒后再称重。"
                    ),
                }

            q_mean = np.mean(q_arr, axis=0)
            tau_mean = np.mean(tau_arr, axis=0)
            raw_g = np.asarray(kin.gravity_torque(q_mean * jdir), dtype=np.float64).reshape(-1)
            g_empty = raw_g[: self._dof] * jdir * tau_scale
            jz = np.asarray(kin.ee_vertical_jacobian(q_mean * jdir), dtype=np.float64).reshape(-1)[: self._dof] * jdir

            jz_load = jz[load_idx]
            jz_norm = float(np.linalg.norm(jz_load))
            if jz_norm < 0.08:
                return {
                    "ok": False,
                    "estimated_payload_kg": 0.0,
                    "applied_payload_kg": 0.0,
                    "payload_kg": self.gravity_comp_payload_kg,
                    "message": "当前机械臂过于接近折叠/竖直奇异位，无法准确称重；请先微抬展开手臂再称重。",
                }

            residual_load = (tau_mean - g_empty)[load_idx]
            g_mag = 9.81
            m_raw = float(np.dot(jz_load, residual_load)) / (jz_norm * jz_norm * g_mag)
            max_kg = self._max_gc_payload_kg()
            auto_scale = max(
                0.50,
                min(0.95, float(self._transport().get("gravity_comp_payload_safety_scale", 0.85))),
            )
            estimated_kg = round(max(0.0, min(1.50, m_raw)), 3)
            applied_kg = 0.0 if estimated_kg < 0.08 else round(min(max_kg, estimated_kg * auto_scale), 3)

            if apply_compensation:
                with self._lock:
                    self._set_gc_payload_ramp_locked(applied_kg, ramp_duration=0.40)

            msg = (
                f"称重完成：估测重物约 {estimated_kg:.2f} kg，已按 {auto_scale * 100:.0f}% 保守补偿 "
                f"{applied_kg:.2f} kg（松开夹爪或退出时将自动清零防上飘）。"
                if applied_kg > 0.0
                else f"称重完成：估测负载约 {estimated_kg:.2f} kg（低于 0.08 kg 阈值，维持空载重力补偿）。"
            )
            return {
                "ok": True,
                "estimated_payload_kg": estimated_kg,
                "applied_payload_kg": applied_kg,
                "payload_kg": applied_kg if apply_compensation else self.gravity_comp_payload_kg,
                "observability_m_per_rad": round(jz_norm, 3),
                "message": msg,
            }
        finally:
            if paused_here and resume_after:
                try:
                    self.resume_gravity_compensation()
                except Exception as exc:
                    logger.warning("Failed to resume gravity comp after payload weighing: %s", exc)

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
        """Enter compliant MIT gravity-compensation drag mode starting cleanly from `park` ([0,0,0,0,0,0]).

        - Always folds smoothly to `park` first when `park_first=True` (or when switching from `posvel`),
          guaranteeing a consistent, safe starting posture across every taught demonstration.
        - In unified MIT mode (`arm_control_mode="mit"`): 0ms seamless gain fade with ZERO mode switches.
        - Always releases the gripper to pure zero-resistance hand-draggable MIT (`kp=0, kd=0, tau=0`)
          on entry so the operator can open/close it freely by hand or lock it via voice/UI commands.
        """
        self._assert_layer1_verified()
        with self._lock:
            arm_sdk = self._arm_sdk
            online = self._online
            torque_en = self._torque_enabled
            zero_mode = self._zero_mode
            estop = self._estop_latched
            already_gc = self._gravity_comp_active
            was_paused = self._gc_paused_lock
            active_mode = self._active_arm_mode

        if already_gc:
            if was_paused:
                return self.resume_gravity_compensation()
            return {
                "ok": True,
                "gravity_comp_active": True,
                "gripper_compliant": self.is_gripper_compliant,
                "message": "机械臂已处于重力补偿示教模式。",
            }
        if not online or arm_sdk is None:
            return {"ok": False, "gravity_comp_active": False, "message": "B601 硬件未连接，无法进入示教模式。"}
        if estop:
            return {"ok": False, "gravity_comp_active": False, "message": "急停已锁死，无法进入示教模式。"}
        if not torque_en or zero_mode:
            return {
                "ok": False,
                "gravity_comp_active": False,
                "message": "电机处于失能校零态，请先重新使能电机再进入重力补偿示教。",
            }

        # Always fold smoothly to park ([0,0,0,0,0,0]) first when away from park (unified start + drop-proof)
        parked_before_switch = False
        if (park_first or active_mode != "mit") and not self._is_near_park_pose(tol_rad=0.12):
            logger.info("B601 folding safely to park ([0,0,0,0,0,0]) before entering gravity-comp teaching...")
            park_res = self.park(speed_scale=0.6)
            if not park_res.ok or not self._is_near_park_pose(tol_rad=0.20):
                return {
                    "ok": False,
                    "gravity_comp_active": False,
                    "message": (
                        "切入示教/拖拽前安全折叠回停靠位（park）失败，已取消进入："
                        f"{park_res.message}"
                    ),
                }
            parked_before_switch = True
        if active_mode != "mit" and not self._is_near_park_pose(tol_rad=0.20):
            return {
                "ok": False,
                "gravity_comp_active": False,
                "message": "机械臂未处于折叠停靠位（park），禁止在半空从 POS_VEL 切换至 MIT 模式。",
            }

        # Keep gripper firmly locked when entering drag mode with a heavy object / explicit lock;
        # otherwise release gripper into zero-resistance hand-draggable mode for empty-handed teaching.
        req_payload_kg = max(0.0, min(self._max_gc_payload_kg(), float(payload_kg)))
        manual_scale = max(
            0.50,
            min(1.0, float(self._transport().get("gravity_comp_manual_payload_scale", 0.90))),
        )
        initial_payload_kg = round(req_payload_kg * manual_scale, 3) if req_payload_kg > 0.0 else 0.0
        initial_gripper_locked = bool(keep_gripper_locked or initial_payload_kg > 0.0)

        with self._bus_lock:
            with self._lock:
                arm_sdk = self._arm_sdk
                if not self._online or arm_sdk is None or self._estop_latched:
                    return {"ok": False, "gravity_comp_active": False, "message": "硬件状态变化，无法进入示教模式。"}
                active_mode = self._active_arm_mode

            prof = self._load_gravity_comp_profile(
                kp=kp,
                kd=kd,
                tau_scale=tau_scale,
                transition_duration=transition_duration,
            )
            resolved_hold_kp, resolved_hold_kd = self._resolve_mit_hold_gains(arm_sdk)
            comp_kp = self._resolve_gc_vector(prof["kp"], 1.5)
            comp_kd = self._resolve_gc_vector(prof["kd"], 1.0)
            tau_scale_vec = self._resolve_gc_vector(prof["tau_scale"], 1.0)
            jdir_vec = self._resolve_gc_vector(prof["joint_direction"], 1.0)
            tau_cap_vec = self._resolve_gc_vector(prof["tau_cap_nm"], 9.0)
            trans_dur = max(0.05, min(3.0, float(prof["transition_duration"])))

            if active_mode == "mit":
                # 0ms seamless zero-drop path: NO ensure_mode(), NO _gc_transitioning pause!
                with self._lock:
                    q_hold = self._q_meas.copy()
                    self._is_moving = False
                    self._controller_stopped = True
                    self._gc_compliant_kp = comp_kp
                    self._gc_compliant_kd = comp_kd
                    self._gc_hold_kp = resolved_hold_kp
                    self._gc_hold_kd = resolved_hold_kd
                    self._gc_tau_scale = tau_scale_vec
                    self._gc_joint_direction = jdir_vec
                    self._gc_tau_cap = tau_cap_vec
                    self._gc_transition_duration = trans_dur
                    self._gc_q_hold = q_hold.copy()
                    self._q_cmd = q_hold.copy()
                    self._mit_integral = np.zeros(self._dof, dtype=np.float64)
                    self._gc_exit_started_at = 0.0
                    self._gc_paused_lock = False
                    self._gc_gripper_hold_locked = initial_gripper_locked
                    self._set_gc_payload_ramp_locked(initial_payload_kg, ramp_duration=max(0.25, trans_dur))
                    self._gc_started_at = time.monotonic()
                    self._gravity_comp_active = True
            else:
                # POS_VEL -> MIT mode switch (only reached while safely folded at park)
                with self._lock:
                    self._gc_transitioning = True
                    self._is_moving = False
                    self._controller_stopped = True
                    self._gc_compliant_kp = comp_kp
                    self._gc_compliant_kd = comp_kd
                    self._gc_hold_kp = resolved_hold_kp
                    self._gc_hold_kd = resolved_hold_kd
                    self._gc_tau_scale = tau_scale_vec
                    self._gc_joint_direction = jdir_vec
                    self._gc_tau_cap = tau_cap_vec
                    self._gc_transition_duration = trans_dur
                    q_hold = self._q_meas.copy()
                    qd_hold = self._qd_meas.copy()

                try:
                    has_gripper = bool(getattr(arm_sdk, "has_gripper", False)) and self.is_peripheral_installed(
                        "gripper"
                    )
                    q_seeded = self._switch_arm_mode_at_park(
                        arm_sdk,
                        target_mode="mit",
                        q_hold=q_hold,
                        qd_hold=qd_hold,
                        hold_kp=resolved_hold_kp,
                        hold_kd=resolved_hold_kd,
                        has_gripper=has_gripper,
                    )
                    with self._lock:
                        self._active_arm_mode = "mit"
                        self._gc_q_hold = q_seeded.copy()
                        self._q_cmd = q_seeded.copy()
                        self._mit_integral = np.zeros(self._dof, dtype=np.float64)
                        self._gc_exit_started_at = 0.0
                        self._gc_paused_lock = False
                        self._gc_gripper_hold_locked = initial_gripper_locked
                        self._set_gc_payload_ramp_locked(initial_payload_kg, ramp_duration=max(0.25, trans_dur))
                        self._gc_started_at = time.monotonic()
                        self._gravity_comp_active = True
                        self._gc_transitioning = False
                except Exception as exc:
                    with self._lock:
                        self._gravity_comp_active = False
                        self._gc_transitioning = False
                    logger.error("Failed to enter B601 gravity compensation mode: %s", exc)
                    return {
                        "ok": False,
                        "gravity_comp_active": False,
                        "message": f"切换 MIT 重力补偿模式失败：{exc}",
                    }

        # Wait for smoothstep fade-in (capped safely so callers know the arm is compliant when returning)
        fade_wait = min(0.6, float(self._gc_transition_duration))
        if fade_wait > 0.01:
            time.sleep(fade_wait)

        seamless = active_mode == "mit"
        gripper_note = (
            "夹爪已保持夹紧锁定防掉落（可随时说「打开夹爪」或「松开夹爪」）"
            if initial_gripper_locked
            else "夹爪已释放为零阻尼手掰态（可直接手捏/掰开，也可语音说「关闭/打开夹爪」）"
        )
        prefix = (
            (
                "已先回到折叠停靠位（park），B601 已 0ms 无缝进入 MIT 零重力示教模式"
                if parked_before_switch
                else "B601 已在停靠位（park）0ms 无缝进入 MIT 零重力示教模式"
            )
            if seamless
            else (
                "已先安全折叠回停靠位（park），B601 已切换进入 MIT 零重力示教模式"
                if parked_before_switch
                else "B601 已在停靠位（park）切换进入 MIT 零重力示教模式"
            )
        )
        logger.info(
            "B601 entered gravity compensation teaching mode (seamless=%s, parked_first=%s, kp=%s, kd=%s, fade=%.2fs, gripper_compliant=%s)",
            seamless,
            parked_before_switch,
            [round(float(x), 2) for x in self._gc_compliant_kp],
            [round(float(x), 2) for x in self._gc_compliant_kd],
            self._gc_transition_duration,
            not initial_gripper_locked,
        )
        return {
            "ok": True,
            "gravity_comp_active": True,
            "seamless_transition": seamless,
            "parked_before_switch": parked_before_switch,
            "gripper_compliant": not initial_gripper_locked,
            "mode": "b601_mit_gravity_comp",
            "transition_duration": self._gc_transition_duration,
            "message": f"{prefix}（{gripper_note}）。",
        }

    def pause_gravity_compensation(self) -> dict[str, Any]:
        """Stiffly lock current pose in mid-air inside MIT mode (0ms drop, zero mode switch)."""
        with self._lock:
            if not self._gravity_comp_active:
                return {
                    "ok": True,
                    "gravity_comp_active": False,
                    "paused_lock": False,
                    "message": "机械臂当前未处于示教模式。",
                }
            if self._gc_paused_lock:
                return {
                    "ok": True,
                    "gravity_comp_active": True,
                    "paused_lock": True,
                    "message": "机械臂已处于原地锁稳暂停状态。",
                }
            self._gc_pause_q_lock = self._q_meas.copy()
            self._gc_pause_started_at = time.monotonic()
            self._gc_paused_lock = True
            self._is_moving = False
            self._controller_stopped = True
        time.sleep(min(0.25, self._gc_pause_duration))
        return {
            "ok": True,
            "gravity_comp_active": True,
            "paused_lock": True,
            "message": "已原地锁稳当前姿态（零掉落），说「继续」可平滑恢复拖动。",
        }

    def resume_gravity_compensation(self) -> dict[str, Any]:
        """Smoothly fade from paused stiff hold back into compliant MIT gravity compensation."""
        with self._lock:
            if not self._gravity_comp_active:
                return self.enter_gravity_compensation()
            self._gc_q_hold = self._q_meas.copy()
            self._gc_started_at = time.monotonic()
            self._gc_paused_lock = False
            self._is_moving = False
            self._controller_stopped = True
            fade = min(0.45, float(self._gc_transition_duration))
        if fade > 0.01:
            time.sleep(fade)
        return {
            "ok": True,
            "gravity_comp_active": True,
            "paused_lock": False,
            "gripper_compliant": self.is_gripper_compliant,
            "message": "已平滑恢复零重力补偿，请继续拖动示范。",
        }

    def release_gripper_compliant(self) -> dict[str, Any]:
        """Release active gripper holding torque into free hand-draggable compliant mode during teaching."""
        with self._lock:
            if not self._online or self._arm_sdk is None:
                return {"ok": False, "gripper_compliant": False, "message": "B601 硬件未连接。"}
            if not self._gravity_comp_active:
                return {
                    "ok": False,
                    "gripper_compliant": False,
                    "message": "仅在示教零重力模式下支持释放夹爪为手掰柔顺态。",
                }
            self._gc_gripper_hold_locked = False
            self._gripper_target_rad = self._gripper_pos_rad
            self._gripper_cmd_rad = self._gripper_pos_rad
            if self._gc_payload_target_kg > 0.0:
                # Anti-float safety: releasing gripper drops any held object -> clear payload comp immediately!
                self._set_gc_payload_ramp_locked(0.0, ramp_duration=0.20)
        return {
            "ok": True,
            "gripper_compliant": True,
            "payload_kg": self.gravity_comp_payload_kg,
            "message": "夹爪已释放为柔顺手掰态（负载补偿已自动清零），可直接用手开合，或语音说「夹紧/关闭夹爪」重新锁紧。",
        }

    def exit_gravity_compensation(self) -> dict[str, Any]:
        """Seamlessly lock current pose in MIT (0ms drop), or safely park before returning to POS_VEL."""
        with self._lock:
            arm_sdk = self._arm_sdk
            online = self._online
            gc_active = self._gravity_comp_active
            estop = self._estop_latched
            if not gc_active:
                return {
                    "ok": True,
                    "gravity_comp_active": False,
                    "gripper_compliant": False,
                    "message": "机械臂当前未处于重力补偿模式。",
                }
            q_lock = self._q_meas.copy()
            was_paused = self._gc_paused_lock
            from_kp = self._gc_hold_kp.copy() if was_paused else self._gc_compliant_kp.copy()
            from_kd = self._gc_hold_kd.copy() if was_paused else self._gc_compliant_kd.copy()
            init_vlim = np.full(self._dof, self._default_safe_joint_vel(), dtype=np.float64)
            # Atomically transition 200Hz MIT loop from compliant drag -> smooth stiff hold at q_lock (0ms drop!)
            self._q_target = q_lock.copy()
            self._q_cmd = q_lock.copy()
            self._vlim_target = init_vlim
            self._mit_integral = np.zeros(self._dof, dtype=np.float64)
            self._gc_exit_from_kp = from_kp
            self._gc_exit_from_kd = from_kd
            self._gc_exit_started_at = time.monotonic()
            self._gravity_comp_active = False
            self._gc_paused_lock = False
            self._is_moving = False
            self._controller_stopped = True
            # Lock gripper cleanly at measured position on exit (zero snap!)
            self._gripper_target_rad = self._gripper_pos_rad
            self._gripper_cmd_rad = self._gripper_pos_rad
            self._gc_gripper_hold_locked = True
            self._gripper_last_cmd_at = time.monotonic()
            target_mode = self._configured_arm_control_mode()

        if online and arm_sdk is not None and not estop:
            # Allow smoothstep ramp-up to complete so arm is firmly held in MIT
            time.sleep(min(0.32, float(self._gc_exit_duration)))

            if target_mode != "mit":
                # Conservative POS_VEL target: NEVER switch MIT -> POS_VEL while elevated!
                parked_ok = self._is_near_park_pose()
                if not parked_ok:
                    logger.info("B601 exiting gravity comp in POS_VEL config; folding safely to park in stiff MIT first...")
                    park_res = self.park(speed_scale=0.6)
                    parked_ok = bool(park_res.ok) and self._is_near_park_pose(tol_rad=0.20)
                if parked_ok:
                    has_gripper = bool(getattr(arm_sdk, "has_gripper", False)) and self.is_peripheral_installed(
                        "gripper"
                    )
                    with self._bus_lock:
                        with self._lock:
                            self._gc_transitioning = True
                            q_final = self._q_meas.copy()
                            self._q_target = q_final
                            self._q_cmd = q_final
                            self._vlim_target = init_vlim
                        try:
                            q_seeded = self._switch_arm_mode_at_park(
                                arm_sdk,
                                target_mode="posvel",
                                q_hold=q_final,
                                init_vlim=init_vlim,
                                has_gripper=has_gripper,
                            )
                            with self._lock:
                                self._q_target = q_seeded.copy()
                                self._q_cmd = q_seeded.copy()
                                self._active_arm_mode = "posvel"
                        except Exception as exc:
                            logger.warning("Error while switching B601 MIT -> POS_VEL at park: %s", exc)
                        finally:
                            with self._lock:
                                self._gc_transitioning = False
                else:
                    logger.warning(
                        "B601 could not fold to park before POS_VEL switch; keeping arm safely locked in stiff MIT mode."
                    )

        with self._lock:
            self._gc_payload_from_kg = 0.0
            self._gc_payload_target_kg = 0.0
            self._gc_payload_ramp_started_at = 0.0
        mode_now = self.arm_control_mode
        logger.info("B601 exited gravity compensation and locked posture seamlessly (active_mode=%s).", mode_now)
        return {
            "ok": True,
            "gravity_comp_active": False,
            "gripper_compliant": False,
            "arm_control_mode": mode_now,
            "message": (
                "B601 已 0ms 无缝退出重力补偿并原地锁稳当前姿态。"
                if mode_now == "mit"
                else "B601 已安全折叠回停靠位并切回 POS_VEL 锁定姿态。"
            ),
        }

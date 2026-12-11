"""Baked expressive motion library & kinematics/lead math for Seeed Studio reBot B601 (DM & RS).

Integrates the pre-baked, simulation-checked 30 Hz emotional body-language trajectories
(`neutral`, `happy`, `afraid`, `curious`, `sad`, `angry`, `surprised`, `calm`) from the
`b601-emotion` skill for both hardware builds:
- **B601-DM** (Damiao 24V, `assets/b601.json`): URDF & `reBotArm_control_py` joint frame matches
  LeRobot sign (`joint_sign = +1.0`).
- **B601-RS** (RobStride 48V, `assets/b601_rs.json`): URDF & `reBotArm_control_py` joint frame is
  opposite to LeRobot sign (`joint_sign = -1.0`, matching upstream `b601-rs-driver`'s `DIRECTION = -1.0`).

In both builds, `face_deg` follows the viewer-bearing convention (positive = counterclockwise seen
from above / toward the arm's left, clamped within ±90°), applied to `shoulder_pan` in LeRobot frame
before converting to URDF/motor radians.
"""

from __future__ import annotations

import base64
import json
import math
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
MOTIONS_DM = ASSETS_DIR / "b601.json"
MOTIONS_RS = ASSETS_DIR / "b601_rs.json"

BuildId = Literal["dm", "rs"]
EmotionName = Literal[
    "neutral",
    "happy",
    "afraid",
    "curious",
    "sad",
    "angry",
    "surprised",
    "calm",
]

EMOTION_NAMES: tuple[EmotionName, ...] = (
    "neutral",
    "happy",
    "afraid",
    "curious",
    "sad",
    "angry",
    "surprised",
    "calm",
)

EMOTION_LABELS_ZH: dict[str, str] = {
    "neutral": "中性待机",
    "happy": "开心愉悦",
    "afraid": "害怕退缩",
    "curious": "好奇张望",
    "sad": "难过低落",
    "angry": "生气不满",
    "surprised": "惊讶一惊",
    "calm": "平静安抚",
}

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
)
MOTORS = (*JOINTS, "gripper")

# Soft joint limits in LeRobot degrees (from upstream b601-emotion/scripts/play.py)
DM_LIMITS_DEG: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-150.0, 150.0),
    "shoulder_lift": (-200.0, 1.0),
    "elbow_flex": (-200.0, 1.0),
    "wrist_flex": (-80.0, 90.0),
    "wrist_yaw": (-90.0, 90.0),
    "wrist_roll": (-90.0, 90.0),
    "gripper": (-270.0, 0.0),
}
RS_LIMITS_DEG: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-145.0, 145.0),
    "shoulder_lift": (-170.0, 0.0),
    "elbow_flex": (-200.0, 0.0),
    "wrist_flex": (-90.0, 80.0),
    "wrist_yaw": (-90.0, 90.0),
    "wrist_roll": (-90.0, 90.0),
    "gripper": (-270.0, 0.0),
}

FACE_LIMIT_DEG = 90.0
GRIPPER_OPEN_SPAN_DEG = 270.0  # LeRobot convention: 0 deg = closed, -270 deg = fully open
REST_TOLERANCE_DEG = 5.0
PARK_SPEED_DEG_S = 30.0
PARK_MIN_S = 1.0

# Critically damped viewer follower constants (from b601-emotion/scripts/play.py)
FOLLOW_START_DEG, FOLLOW_STOP_DEG, FOLLOW_SLOW_DEG_S, FOLLOW_STEP_DEG = 5.0, 1.5, 3.0, 0.022
FOLLOW_OMEGA, FOLLOW_SPEED_DEG_S, FOLLOW_ACCEL_DEG_S2, FOLLOW_SMOOTH_S = 6.0, 60.0, 400.0, 0.1
FOLLOW_HOLD_S, CLIP_SWITCHES_S = 0.3, (1.0, 8.0)
FOLLOW_SUBSTEPS = 10

FORMAT = 2
STEP_DEG = 1e-6
ENCODING = "int32 second differences, zlib, base64"


@dataclass(frozen=True)
class ArmBuildSpec:
    build: BuildId
    arm_name: str
    motions_path: Path
    limits_deg: dict[str, tuple[float, float]]
    joint_sign: float  # +1.0 for DM (URDF == LeRobot), -1.0 for RS (URDF == -LeRobot)
    temp_warn_c: float
    temp_abort_c: float
    plausible_friction: tuple[float, float]


BUILD_SPECS: dict[BuildId, ArmBuildSpec] = {
    "dm": ArmBuildSpec(
        build="dm",
        arm_name="reBot B601-DM",
        motions_path=MOTIONS_DM,
        limits_deg=DM_LIMITS_DEG,
        joint_sign=1.0,
        temp_warn_c=57.0,
        temp_abort_c=61.0,
        plausible_friction=(0.25, 2.0),
    ),
    "rs": ArmBuildSpec(
        build="rs",
        arm_name="reBot B601-RS",
        motions_path=MOTIONS_RS,
        limits_deg=RS_LIMITS_DEG,
        joint_sign=-1.0,
        temp_warn_c=135.0,
        temp_abort_c=140.0,
        plausible_friction=(0.45, 2.2),
    ),
}


def resolve_arm_build(adapter_name: str = "", model_name: str = "") -> BuildId:
    """Resolve B601 build ('dm' or 'rs') from active adapter and model name."""
    combined = f"{adapter_name} {model_name}".lower()
    if "b601_rs" in combined or "b601-rs" in combined or combined.strip().endswith("_rs") or combined.strip().endswith("-rs"):
        return "rs"
    return "dm"


@dataclass(frozen=True)
class BakedMotion:
    """A single baked trajectory in LeRobot degrees (N x 7) plus friction lead direction (N x 6)."""

    name: str
    kind: str  # clip | unfold | fold | wake
    frames_deg: np.ndarray  # (N, 7)
    lead: np.ndarray  # (N, 6)
    start: int = 0
    measured_only: bool = False
    passes: bool = True
    lead_with: str | None = "identified"

    @property
    def active_frames_deg(self) -> np.ndarray:
        return self.frames_deg[self.start :]

    @property
    def active_lead(self) -> np.ndarray:
        return self.lead[self.start :]


@dataclass
class BakedEmotionBank:
    """Decoded baked motion file for one B601 build (DM or RS)."""

    fps: float
    rest_deg: np.ndarray  # (7,)
    neutral_deg: np.ndarray  # (7,)
    kp: np.ndarray  # (6,)
    friction: np.ndarray  # (6,)
    damping: np.ndarray  # (6,)
    lead_filter: dict[str, float]
    wake: dict[str, float]
    drive: dict[str, Any] = field(default_factory=dict)
    motions: dict[str, BakedMotion] = field(default_factory=dict)
    arm: str = "reBot B601-DM"
    build: BuildId = "dm"

    @property
    def clips(self) -> list[str]:
        return [name for name, m in self.motions.items() if m.kind == "clip"]

    @property
    def spec(self) -> ArmBuildSpec:
        return BUILD_SPECS[self.build]

    @property
    def identified_band_deg(self) -> np.ndarray:
        return band_deg(self.friction, self.kp)


def encode_frames(frames_deg: np.ndarray, step_deg: float = STEP_DEG) -> dict[str, Any]:
    """Encode (N x 7) degree goals as int32 second differences + zlib + base64."""
    q = np.round(np.asarray(frames_deg, dtype=float) / step_deg).astype(np.int64)
    d2 = np.diff(q, n=2, axis=0, prepend=np.zeros((2, q.shape[1]), np.int64))
    if np.abs(d2).max() >= 2**31:
        raise ValueError("Second difference exceeds signed 32-bit integer range.")
    return {
        "shape": list(q.shape),
        "step_deg": step_deg,
        "encoding": ENCODING,
        "data": base64.b64encode(zlib.compress(d2.astype("<i4").tobytes(), 9)).decode("ascii"),
    }


def decode_frames(stored: dict[str, Any]) -> np.ndarray:
    """Decode format-2 compressed trajectory frames back to (N x 7) float degrees."""
    if stored.get("encoding") != ENCODING:
        raise ValueError(f"Unsupported baked frame encoding: {stored.get('encoding')!r}")
    raw_bytes = zlib.decompress(base64.b64decode(stored["data"]))
    d2 = np.frombuffer(raw_bytes, "<i4").reshape(stored["shape"]).astype(np.int64)
    return np.cumsum(np.cumsum(d2, axis=0), axis=0) * float(stored["step_deg"])


def band_deg(friction: Sequence[float] | np.ndarray, kp: Sequence[float] | np.ndarray) -> np.ndarray:
    """Per-joint dry friction deadband in degrees: deg(friction / kp)."""
    return np.degrees(np.asarray(friction, dtype=float) / np.asarray(kp, dtype=float))


def lead_directions(goal_rad: np.ndarray, fps: float, lead_filter: dict[str, float]) -> np.ndarray:
    """Per-frame friction lead direction (-1..+1, N x 6) for joint trajectories in radians."""
    goal = np.asarray(goal_rad, dtype=float)
    dt = 1.0 / float(fps)
    velocity = np.gradient(goal, dt, axis=0) if len(goal) > 1 else np.zeros_like(goal)
    alpha = min(1.0, dt / float(lead_filter["time"]))
    direction = np.zeros(goal.shape[1], dtype=float)
    resting_for = np.zeros(goal.shape[1], dtype=float)
    out = np.zeros_like(goal)
    speed_thresh = float(lead_filter["speed"])
    rest_hold = float(lead_filter["rest_hold"])
    for k in range(len(goal)):
        moving = np.abs(velocity[k]) >= speed_thresh
        resting_for = np.where(moving, 0.0, resting_for + dt)
        target = np.where(moving, np.sign(velocity[k]), np.where(resting_for > rest_hold, 0.0, direction))
        direction = direction + (target - direction) * alpha
        out[k] = direction
    return out


def minimum_jerk(u: np.ndarray | float) -> np.ndarray | float:
    u_clipped = np.clip(u, 0.0, 1.0)
    return u_clipped**3 * (10.0 - 15.0 * u_clipped + 6.0 * u_clipped**2)


def park_plan(
    goal_deg: np.ndarray,
    target_deg: np.ndarray,
    fps: float,
    settle: float = 0.75,
    speed_deg_s: float = PARK_SPEED_DEG_S,
) -> np.ndarray:
    """Minimum-jerk transition (M x 7, deg) from current goal to target, held for `settle` s."""
    goal = np.asarray(goal_deg, dtype=float)
    target = np.asarray(target_deg, dtype=float)
    delta = target - goal
    duration = max(PARK_MIN_S, 1.875 * float(np.abs(delta[:6]).max()) / max(1.0, float(speed_deg_s)))
    duration = math.ceil(duration * fps) / fps
    t = np.arange(1, round(duration * fps) + 1)[:, None] / fps
    ramp = goal + delta * minimum_jerk(t / duration)
    hold_n = max(0, round(settle * fps))
    if hold_n == 0:
        return ramp
    return np.vstack([ramp, np.tile(target, (hold_n, 1))])


def fit_friction(
    q_rad: np.ndarray,
    qd_rad_s: np.ndarray,
    tau_nm: np.ndarray,
    wake: dict[str, float],
    damping: np.ndarray,
    degree: int = 2,
) -> dict[str, Any]:
    """Least-squares dry-friction identification from wake-up sweep telemetry."""
    speed, steady = float(wake["speed"]), float(wake["steady"])
    min_samples = int(wake["min_samples"])
    out = np.zeros(q_rad.shape[1], dtype=float)
    rows: list[dict[str, Any]] = []
    for j in range(q_rad.shape[1]):
        up = np.abs(qd_rad_s[:, j] - speed) < steady * speed
        down = np.abs(qd_rad_s[:, j] + speed) < steady * speed
        sel = up | down
        if int(up.sum()) < min_samples or int(down.sum()) < min_samples:
            raise ValueError(
                f"{JOINTS[j]}: insufficient steady samples ({int(up.sum())} up, {int(down.sum())} down)"
            )
        x = q_rad[sel, j]
        z = (x - x.mean()) / (np.ptp(x) / 2.0 + 1e-12)
        design = np.column_stack([np.where(up[sel], 1.0, -1.0)] + [z**p for p in range(degree + 1)])
        coef, *_ = np.linalg.lstsq(design, tau_nm[sel, j], rcond=None)
        out[j] = float(coef[0] - damping[j] * speed)
        rows.append(
            {"joint": JOINTS[j], "up": int(up.sum()), "down": int(down.sum()), "friction": float(out[j])}
        )
    return {"friction": out, "joints": rows}


class Follower:
    """Critically damped viewer-bearing follower on the base pan joint (no overshoot)."""

    def __init__(self, fps: float, facing_deg: float = 0.0) -> None:
        self.dt = 1.0 / float(fps)
        self.seen: float | None = None
        self.turns = 0
        self.x = 0.0
        self.v = 0.0
        self.target = 0.0
        self.tracking = False
        self.hold(facing_deg)

    def hold(self, facing_deg: float) -> None:
        self.x = float(facing_deg)
        self.v = 0.0
        self.target = float(facing_deg)
        self.tracking = False

    def step(self, bearing_deg: float | None, may_start: bool = True) -> float:
        if bearing_deg is not None and math.isfinite(bearing_deg):
            clamped = min(FACE_LIMIT_DEG, max(-FACE_LIMIT_DEG, float(bearing_deg)))
            self.seen = (
                clamped
                if self.seen is None
                else self.seen + (clamped - self.seen) * min(1.0, self.dt / FOLLOW_SMOOTH_S)
            )
        if self.seen is not None:
            if not self.tracking and may_start and abs(self.seen - self.x) > FOLLOW_START_DEG:
                self.tracking = True
                self.turns += 1
            if self.tracking:
                self.target = self.seen
                if abs(self.seen - self.x) < FOLLOW_STOP_DEG and abs(self.v) < FOLLOW_SLOW_DEG_S:
                    self.tracking = False
                    if (self.target - self.x) * math.copysign(1.0, self.v) < abs(self.v) / FOLLOW_OMEGA:
                        self.target = self.x + self.v / FOLLOW_OMEGA
        h = self.dt / FOLLOW_SUBSTEPS
        for _ in range(FOLLOW_SUBSTEPS):
            acc = FOLLOW_OMEGA**2 * (self.target - self.x) - 2.0 * FOLLOW_OMEGA * self.v
            acc = min(FOLLOW_ACCEL_DEG_S2, max(-FOLLOW_ACCEL_DEG_S2, acc))
            self.v = min(FOLLOW_SPEED_DEG_S, max(-FOLLOW_SPEED_DEG_S, self.v + acc * h))
            self.x += self.v * h
        if not self.tracking and abs(self.target - self.x) <= FOLLOW_STEP_DEG:
            self.x, self.v = self.target, 0.0
        return self.x


def pan_velocity(frames_deg: np.ndarray, fps: float) -> np.ndarray:
    pan_rad = np.radians(np.asarray(frames_deg, dtype=float)[:, 0])
    return np.gradient(pan_rad, 1.0 / float(fps)) if len(pan_rad) > 1 else np.zeros_like(pan_rad)


class PanLead:
    """Streaming friction lead direction for pan when tracking a moving viewer."""

    def __init__(self, fps: float, lead_filter: dict[str, float], warm: Sequence[float] = ()) -> None:
        self.dt = 1.0 / float(fps)
        self.filter = lead_filter
        self.alpha = min(1.0, self.dt / float(lead_filter["time"]))
        self.direction = 0.0
        self.resting = 0.0
        for vel in warm:
            self.step(float(vel))

    def step(self, velocity_rad_s: float, facing_deg: float = 0.0, before_deg: float = 0.0) -> float:
        vel = float(velocity_rad_s) + math.radians(facing_deg - before_deg) / self.dt
        moving = abs(vel) >= float(self.filter["speed"])
        self.resting = 0.0 if moving else self.resting + self.dt
        target = (
            math.copysign(1.0, vel)
            if moving
            else (0.0 if self.resting > float(self.filter["rest_hold"]) else self.direction)
        )
        self.direction = self.direction + (target - self.direction) * self.alpha
        return self.direction


def load_baked_bank_from_path(path: Path) -> BakedEmotionBank:
    """Load and decode a format-2 B601 emotion motion JSON file from disk."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("format") != FORMAT or tuple(raw.get("joints", ())) != MOTORS or "arm" not in raw:
        raise ValueError(f"{path}: invalid format-{FORMAT} B601 motion file")

    arm_name = str(raw["arm"])
    build: BuildId | None = None
    for key, spec in BUILD_SPECS.items():
        if spec.arm_name == arm_name:
            build = key
            break
    if build is None:
        raise ValueError(f"{path}: motions baked for unknown arm {arm_name!r}")

    fps = float(raw["fps"])
    lead_filter = {k: float(v) for k, v in raw["lead_filter"].items()}
    wake = {k: float(v) for k, v in raw["wake"].items()}
    bank = BakedEmotionBank(
        fps=fps,
        rest_deg=np.asarray(raw["rest"], dtype=float),
        neutral_deg=np.asarray(raw["neutral"], dtype=float),
        kp=np.asarray(raw["drive"]["kp"], dtype=float),
        friction=np.asarray(raw["friction"]["identified"], dtype=float),
        damping=np.asarray(raw["friction"]["damping"], dtype=float),
        lead_filter=lead_filter,
        wake=wake,
        drive=dict(raw["drive"]),
        arm=arm_name,
        build=build,
    )
    for name, m in raw["motions"].items():
        frames = decode_frames(m["frames"])
        lead = lead_directions(np.radians(frames[:, :6]), fps, lead_filter)
        bank.motions[name] = BakedMotion(
            name=name,
            kind=str(m["kind"]),
            frames_deg=frames,
            lead=lead,
            start=int(m.get("start", 0)),
            measured_only=bool(m.get("measured_only", False)),
            passes=bool(m.get("passes", True)),
            lead_with=m.get("lead_with", "identified"),
        )
    return bank


@lru_cache(maxsize=4)
def load_baked_bank(build: BuildId = "dm") -> BakedEmotionBank:
    """Return cached decoded baked motion bank for B601-DM or B601-RS."""
    spec = BUILD_SPECS[build]
    return load_baked_bank_from_path(spec.motions_path)


def gripper_deg_to_open_ratio(gripper_deg: float) -> float:
    """Convert LeRobot gripper angle (0 deg closed .. -270 deg fully open) to [0.0, 1.0] open_ratio."""
    return max(0.0, min(1.0, -float(gripper_deg) / GRIPPER_OPEN_SPAN_DEG))


def motor_pan_to_face_deg(j1_rad: float, build: BuildId) -> float:
    """Convert live motor/URDF J1 angle (rad) into clamped LeRobot viewer-facing degrees."""
    sign = BUILD_SPECS[build].joint_sign
    deg = sign * math.degrees(float(j1_rad))
    return max(-FACE_LIMIT_DEG, min(FACE_LIMIT_DEG, deg))


def lerobot_frame_to_motor_rad(
    frame_deg: np.ndarray,
    build: BuildId,
    *,
    face_deg: float = 0.0,
    lead_direction: np.ndarray | None = None,
    band_deg_arr: np.ndarray | None = None,
    apply_lead: bool = False,
    joint_min_rad: Sequence[float] | None = None,
    joint_max_rad: Sequence[float] | None = None,
) -> tuple[list[float], float]:
    """Convert one 7-channel LeRobot degree frame into URDF/motor 6-DOF radians + gripper open_ratio.

    Applies:
    1. Viewer pan offset (`face_deg`, clamped to ±90°) in LeRobot frame.
    2. Optional MIT dry-friction deadband lead (`band_deg_arr * lead_direction`).
    3. Build soft limits in LeRobot degrees (`DM_LIMITS_DEG` / `RS_LIMITS_DEG`).
    4. Exact build sign conversion (`+1.0` for DM, `-1.0` for RS) to match `ReBot_Arm_{DM,RS}.urdf`
       and `reBotArm_control_py` motor frame.
    5. Final strict clamping to active `AppConfig.hardware.arm_limits` so every frame passes `MotionGuard`.
    """
    spec = BUILD_SPECS[build]
    clamped_face = max(-FACE_LIMIT_DEG, min(FACE_LIMIT_DEG, float(face_deg)))

    goal = np.array(frame_deg, dtype=float, copy=True)
    goal[0] += clamped_face
    if apply_lead and lead_direction is not None and band_deg_arr is not None:
        goal[:6] += np.asarray(band_deg_arr, dtype=float) * np.asarray(lead_direction, dtype=float)

    for idx, mname in enumerate(MOTORS):
        lo, hi = spec.limits_deg[mname]
        goal[idx] = min(hi, max(lo, float(goal[idx])))

    q_rad = spec.joint_sign * np.radians(goal[:6])
    if joint_min_rad is not None and joint_max_rad is not None and len(joint_min_rad) >= 6 and len(joint_max_rad) >= 6:
        lo_arr = np.asarray(joint_min_rad[:6], dtype=float)
        hi_arr = np.asarray(joint_max_rad[:6], dtype=float)
        q_rad = np.clip(q_rad, lo_arr, hi_arr)

    open_ratio = gripper_deg_to_open_ratio(float(goal[6]))
    return [float(v) for v in q_rad], open_ratio


def compute_frame_pacing_dt(
    q_prev_rad: Sequence[float],
    q_next_rad: Sequence[float],
    *,
    nominal_dt: float,
    max_joint_vel_rad_s: float | None = None,
) -> float:
    """Compute velocity-bounded inter-frame duration so hardware tracks peaks cleanly without lag."""
    dt = max(0.005, float(nominal_dt))
    if max_joint_vel_rad_s is None or max_joint_vel_rad_s <= 0.0:
        return dt
    max_dq = max((abs(float(b) - float(a)) for a, b in zip(q_prev_rad, q_next_rad, strict=True)), default=0.0)
    if max_dq <= 1e-6:
        return dt
    return max(dt, max_dq / float(max_joint_vel_rad_s))

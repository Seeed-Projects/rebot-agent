"""Shared camera and synchronous, safety-supervised arm IO."""

import math
import time
from collections.abc import Callable
from typing import Any, Protocol

import cv2
import numpy as np

from rebot_agent.hardware.base import MotionCommand, MotionCommandType, MotionResult
from rebot_agent.manipulation.base import MotionReply
from rebot_agent.manipulation.models import ArmTelemetrySnapshot
from rebot_agent.skills.sdk import SkillContext

from .kinematics import JawCalibration, array, quat_matrix


def _crop_rect(shape: tuple[int, ...], zoom: float, bias: float) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    cw, ch = max(1, round(w / zoom)), max(1, round(h / zoom))
    return (w - cw) // 2, round((h - ch) * (1 + bias) / 2), cw, ch


def preprocess_bgr_to_rgb(
    frame_bgr: np.ndarray, *, width: int, height: int, crop_zoom: float = 1.0,
    crop_y_bias: float = 0.0, rotate_180: bool = False,
) -> np.ndarray:
    x, y, w, h = _crop_rect(frame_bgr.shape, crop_zoom, crop_y_bias)
    view = frame_bgr[y:y+h, x:x+w]
    if rotate_180:
        view = cv2.rotate(view, cv2.ROTATE_180)
    resized = cv2.resize(view, (width, height), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB), dtype=np.uint8)


class FrameSource(Protocol):
    def read_rgb(self, timeout_s: float = 0.05) -> tuple[np.ndarray, float, int] | None: ...

    def read_bgr_raw(self, timeout_s: float = 0.10) -> tuple[np.ndarray, float, dict[str, Any]] | None: ...

    def close(self) -> None: ...


class StereoCameraFrameSource:
    def __init__(
        self, camera: Any, *, width: int = 320, height: int = 180, crop_zoom: float = 1.0,
        crop_y_bias: float = 0.0, rotate_180: bool = False, allow_repeat: bool = False,
        require_live: bool = False,
    ) -> None:
        self.camera = camera
        self.width, self.height = width, height
        self.zoom, self.bias, self.rotate = crop_zoom, crop_y_bias, rotate_180
        self.allow_repeat = allow_repeat
        self.require_live = require_live
        self._last_seq = -1
        self._last: tuple[np.ndarray, float, dict[str, Any]] | None = None

    def read_bgr_raw(self, timeout_s: float = 0.10) -> tuple[np.ndarray, float, dict[str, Any]] | None:
        # Support unified `CameraSource` (`wait_latest_rgb` / `read_rgb`) AND legacy `StereoCameraManager`
        wait_rgb = getattr(self.camera, "wait_latest_rgb", None)
        read_rgb = getattr(self.camera, "read_rgb", None)
        if callable(wait_rgb) or callable(read_rgb):
            rgb_pkt = (
                wait_rgb(last_seq=self._last_seq, timeout_s=timeout_s)
                if callable(wait_rgb)
                else read_rgb(timeout_s=timeout_s)
            )
            if rgb_pkt is None and self._last is None and callable(read_rgb):
                rgb_pkt = read_rgb(timeout_s=timeout_s)
            if rgb_pkt is None:
                return self._last if self.allow_repeat else None
            frame = rgb_pkt.rgb_bgr
            meta = dict(rgb_pkt.meta or {})
            meta.setdefault("seq", rgb_pkt.seq)
            meta.setdefault("timestamp_monotonic", rgb_pkt.timestamp_monotonic)
            meta.setdefault("live", True)
        else:
            wait = getattr(self.camera, "wait_latest_frame", None)
            packet = (wait(last_seq=self._last_seq, timeout=timeout_s)
                      if callable(wait) else self.camera.capture_frames())
            if packet is None and self._last is None and callable(wait) and hasattr(self.camera, "capture_frames"):
                packet = self.camera.capture_frames()
            if packet is None:
                return self._last if self.allow_repeat else None
            frame, _, meta = packet
        if self.require_live and (meta.get("live") is False or str(meta.get("source", "")).startswith("mock_")):
            raise RuntimeError("Live wrist camera required")
        seq = int(meta.get("seq", self._last_seq + 1))
        if seq <= self._last_seq:
            return self._last if self.allow_repeat else None
        stamp = float(meta.get("timestamp_monotonic", time.monotonic()))
        self._last_seq = seq
        self._last = frame, stamp, dict(meta)
        return self._last

    def read_rgb(self, timeout_s: float = 0.05) -> tuple[np.ndarray, float, int] | None:
        packet = self.read_bgr_raw(timeout_s)
        if packet is None:
            return None
        frame, stamp, _ = packet
        rgb = preprocess_bgr_to_rgb(
            frame, width=self.width, height=self.height, crop_zoom=self.zoom,
            crop_y_bias=self.bias, rotate_180=self.rotate,
        )
        return rgb, stamp, self._last_seq

    def policy_box(self, frame: np.ndarray, bbox: list[float]) -> list[float]:
        """Transform a detector box from the original frame into the policy view."""
        x, y, w, h = _crop_rect(frame.shape, self.zoom, self.bias)
        points = np.asarray(bbox).reshape(2, 2) * frame.shape[1::-1]
        points = np.clip((points - (x, y)) / (w, h), 0, 1)
        if self.rotate:
            points = 1 - points[::-1]
        return points.ravel().tolist()

    def close(self) -> None:
        # The shared grabber belongs to CalibrationService.
        self._last = None


class GuardedRobotGraspIO:
    def __init__(
        self, ctx: SkillContext, frame_source: FrameSource,
        jaw: JawCalibration | Callable[[], JawCalibration | None] | None = None,
        *, max_torque_nm: float | None = None, dry_run: bool = False,
    ) -> None:
        self.ctx, self.frames, self.jaw = ctx, frame_source, jaw
        self.max_torque_nm = max_torque_nm
        self.dry_run = dry_run
        self.refresh_target: Callable[[], bool] | None = None
        transport = ctx.robot.transport_config()
        self.closed = float(transport.get("gripper_closed_rad", 0.0))
        self.span = float(transport.get("gripper_open_rad", 1.0)) - self.closed
        if not math.isfinite(self.span) or abs(self.span) < 1e-8:
            raise ValueError("Invalid gripper motor endpoints")

    def read_frame_rgb(self, timeout_s: float = 0.05) -> tuple[np.ndarray, float, int] | None:
        return self.frames.read_rgb(timeout_s)

    def read_telemetry(self) -> ArmTelemetrySnapshot:
        arm = self.ctx.robot.read_arm_state()
        grip = self.ctx.robot.read_gripper_feedback()
        now = time.monotonic()
        j7 = grip.position_rad
        if j7 is None:
            j7 = self.closed + self.span * grip.open_ratio
        jaw = self.jaw() if callable(self.jaw) else self.jaw
        return ArmTelemetrySnapshot(
            positions_hw=array([*arm.joint_positions_rad, j7], (7,)),
            velocities_hw=array([*arm.joint_velocities_rad_s, 0.0], (7,)),
            torques_nm=array([*arm.joint_torques_nm, grip.torque_nm or 0.0], (7,)),
            opening_m=jaw.opening(j7) if jaw is not None else grip.open_ratio * 0.08,
            open_ratio=grip.open_ratio,
            max_age_ms=max(now - arm.sampled_at, now - grip.sampled_at) * 1000.0,
            sampled_at=min(arm.sampled_at, grip.sampled_at),
            is_holding_detected=grip.is_holding_detected,
        )

    def _dispatch(self, cmd: MotionCommand, send: Callable[[float], MotionResult]) -> MotionReply:
        if self.dry_run:
            return False, "SAFETY_BLOCKED", "Motion disabled during dry run", None
        if self.ctx.cancel_event.is_set():
            return False, "CANCELLED", "Cancelled", None

        def dispatch(speed: float) -> MotionResult:
            if self.ctx.cancel_event.is_set():
                return MotionResult(ok=False, message="Cancelled", details={"cancelled": True})
            return send(speed)

        verdict, result = self.ctx.safety.execute_guarded_motion(cmd, dispatch)
        if not verdict.allowed:
            return False, "SAFETY_BLOCKED", verdict.reason, None
        if result is None:
            return False, "HARDWARE_ERROR", "Missing motion result", None
        if result.details.get("cancelled") or self.ctx.cancel_event.is_set():
            return False, "CANCELLED", result.message, result.first_motion_at
        return result.ok, "OK" if result.ok else "HARDWARE_ERROR", result.message, result.first_motion_at

    def stream_target(
        self, goal_hw7: np.ndarray, *, speed_scale: float, joint_velocities_rad_s: list[float] | None = None,
        max_torque_nm: float | None = None,
    ) -> MotionReply:
        goal = array(goal_hw7, (7,))
        joints = goal[:6].tolist()
        ratio = float(np.clip((goal[6] - self.closed) / self.span, 0., 1.))
        torque = self.max_torque_nm if max_torque_nm is None else max_torque_nm
        cmd = MotionCommand(
            command_type=MotionCommandType.TRACK_STEP, target_joints_rad=joints,
            gripper_open_ratio=ratio, gripper_max_torque_nm=torque, speed_scale=speed_scale,
            metadata={"source": "student6d_grasp"},
        )
        return self._dispatch(cmd, lambda speed: self.ctx.robot.stream_joint_target(
            joints, speed_scale=speed, joint_velocities_rad_s=joint_velocities_rad_s,
            gripper_open_ratio=ratio, gripper_max_torque_nm=torque, cancel_event=self.ctx.cancel_event,
        ))

    def move_to_joints(
        self, joints_hw6: list[float], *, speed_scale: float, gripper_open_ratio: float | None = None,
    ) -> MotionReply:
        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_JOINTS, target_joints_rad=joints_hw6,
            speed_scale=speed_scale, metadata={"source": "student6d_grasp_transfer"},
            gripper_max_torque_nm=self.max_torque_nm,
        )
        reply = self._dispatch(cmd, lambda speed: self.ctx.robot.move_joints(
            joints_hw6, speed_scale=speed, cancel_event=self.ctx.cancel_event,
        ))
        if not reply[0] or gripper_open_ratio is None:
            return reply
        cmd = MotionCommand(
            command_type=MotionCommandType.SET_GRIPPER, gripper_open_ratio=gripper_open_ratio,
            gripper_max_torque_nm=self.max_torque_nm, speed_scale=speed_scale,
            metadata={"source": "student6d_grasp_transfer"},
        )
        ok, code, message, first = self._dispatch(cmd, lambda _: self.ctx.robot.set_gripper(
            gripper_open_ratio, max_torque_nm=self.max_torque_nm,
        ))
        if ok and self.refresh_target is not None:
            refresh = self.refresh_target
            self.refresh_target = None
            if not refresh():
                return False, "OBJECT_NOT_FOUND", "Target missing at observation pose", reply[3] or first
        return ok, code, message, reply[3] or first

    def hold_current(
        self, hold_hw7: np.ndarray, *, max_torque_nm: float | None = None
    ) -> tuple[bool, str, str]:
        return self.stream_target(hold_hw7, speed_scale=0.1, max_torque_nm=max_torque_nm)[:3]

    def home_joints(self) -> list[float] | None:
        joints = self.ctx.robot.transport_config().get("home_joints_rad")
        return array(joints, (6,)).tolist() if joints is not None else None


class MockTabletopScene:
    """World-fixed objects and wood grain viewed through the moving wrist camera."""
    objects = [(.365, .002, .021, (218, 62, 48), 4), (.411, .105, .024, (37, 103, 199), 40),
               (.304, -.088, .022, (241, 183, 34), 6), (.427, -.12, .019, (21, 155, 119), 4)]

    def __init__(self, kin, camera):
        self.kin, self.camera = kin, camera
        self.z = kin.base[2] + .02
        self.centers = [kin.base + [a, b, .02] for a, b, *_ in self.objects]
        self.held = None
        self.y, self.x = np.indices((camera.height, camera.width), dtype=np.float32)
        self.grain = np.random.default_rng(3576).normal(0., 3., self.x.shape)

    def render(self, end, wrist, tcp, opening):
        if self.held is None and opening < .027:
            distances = [np.linalg.norm(center-tcp) for center in self.centers]
            if min(distances) < .018:
                self.held = int(np.argmin(distances))
        if self.held is not None:
            self.centers[self.held] = tcp.copy()
            if opening > .035:
                self.centers[self.held][2] = self.z
                self.held = None
        cam = self.camera
        origin, rot = cam.pose(end, wrist)
        x, y = (self.x-cam.cx)/cam.fx, (self.y-cam.cy)/cam.fy
        rays = [x*a+y*b+c for a, b, c in rot.astype(np.float32)]
        t = (origin[2]-self.z+.025)/np.maximum(-rays[2], .05)
        u, v = origin[0]+t*rays[0], origin[1]+t*rays[1]
        phase = 760*u + 2*np.sin(v*26 + np.sin(u*81)) + np.sin(52*u+v*18)
        tone = self.grain + 6*np.sin(phase) + 4*np.sin(phase*2.7) + 8*np.sin(u*105) - 32*(x*x+y*y)
        tone -= 28*((u % .099) < .0012)
        image = (tone[..., None] + [178, 132, 94]).clip(0, 255).astype(np.uint8)
        for center, (_, _, radius, color, sides) in zip(self.centers, self.objects, strict=True):
            angles = np.arange(sides) * (2*math.pi/sides) + .6
            points = center + radius*np.column_stack((np.cos(angles), np.sin(angles), np.zeros(sides)))
            layers = []
            for dz in (-.024, 0.):
                coords = (points + [0., 0., dz] - origin) @ rot
                if coords[:, 2].min() <= .02:
                    break
                pixels = coords[:, :2] / coords[:, 2:] * (cam.fx, cam.fy) + (cam.cx, cam.cy)
                layers.append(np.rint(pixels).astype(np.int32))
            if len(layers) == 2:
                hull = cv2.convexHull(np.vstack(layers))
                cv2.fillPoly(image, [hull], tuple(round(c*.72) for c in color))
                cv2.fillPoly(image, [layers[1]], color)
        return image

    def depth(self, uv, end, wrist):
        # The simulator knows the surface depth even at contact, where TCP distance goes to zero.
        origin, _ = self.camera.pose(end, wrist)
        ray = self.camera.unproject(uv, 1., end, wrist) - origin
        z = self.z if self.held is None else self.centers[self.held][2]
        return (z-origin[2])/min(-1e-5, ray[2])

    def infer(self, uv, tcp, wrist, end, opening, hidden):
        target = self.camera.unproject(uv, self.depth(uv, end, wrist), end, wrist)
        offset = quat_matrix(wrist).T
        aux = np.zeros(12, np.float32)
        aux[:3], aux[10:] = offset @ (target-tcp), [5., 5.]
        action = np.zeros(8, np.float32)
        hidden = hidden.copy()
        if not hidden[0, 0] and np.linalg.norm(aux[:3]) < .012:
            hidden[0, 0] = 1.
            hidden[0, 1:3] = target[:2]
        closing = hidden[0, 0] > 0
        if closing:
            target[:2] = hidden[0, 1:3]
            target[2] = self.z + (.12 if opening < .026 else 0.)
        action[:3] = np.clip(offset @ (target-tcp)/.015, -1., 1.)
        action[6:] = [-.5 if closing else 1., .9]
        return action, hidden, aux

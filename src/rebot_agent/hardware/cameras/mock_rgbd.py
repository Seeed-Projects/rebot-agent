"""High-fidelity synthetic pinhole RGB-D camera adapter for deterministic testing & mock simulation.

Renders aligned RGB + exact metric float32 depth maps of the desk plane (`z = 0`) and every
desktop object in `RobotAdapter.capture_camera_objects()` using exact SE(3) camera geometry
for both wrist (`eye_in_hand`: `T_base_cam = T_base_ee @ T_ee_cam`) and global fixed
(`eye_to_hand`: `T_base_cam`) mounting modes.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import cv2
import numpy as np

from rebot_agent.hardware.base import RobotAdapter
from rebot_agent.hardware.cameras.base import (
    CameraIntrinsicsModel,
    DepthCameraAdapter,
    DepthCameraConfig,
    DepthCameraDeviceInfo,
    RgbdFramePacket,
)
from rebot_agent.world.models import SensorHealth


def _euler_rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _make_t4(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = np.asarray(trans, dtype=np.float64).reshape(3)
    return mat


def _invert_t4(mat: np.ndarray) -> np.ndarray:
    rot = mat[:3, :3]
    trans = mat[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot.T
    inv[:3, 3] = -(rot.T @ trans)
    return inv


def _color_for_object(label: str, category: str) -> tuple[int, int, int]:
    low = f"{label} {category}".lower()
    if any(k in low for k in ("红", "red")):
        return (40, 50, 225)
    if any(k in low for k in ("蓝", "blue")):
        return (225, 120, 35)
    if any(k in low for k in ("绿", "green")):
        return (65, 195, 70)
    if any(k in low for k in ("黄", "yellow", "金")):
        return (45, 210, 235)
    if any(k in low for k in ("白", "white", "盒", "box")):
        return (230, 235, 240)
    if any(k in low for k in ("木", "wood", "棕", "brown")):
        return (75, 130, 185)
    return (160, 145, 125)


class MockDepthCameraAdapter(DepthCameraAdapter):
    """Deterministic synthetic RGB-D camera obeying exact pinhole & SE(3) hand-eye geometry."""

    # Default eye-in-hand wrist D405 nominal extrinsics in end_link frame:
    # When end_link points straight down (+X_end -> -Z_base, pitch=+pi/2):
    #   camera +Z_opt along +X_end (pointing down toward desk)
    #   camera +X_opt along -Y_end (right in image)
    #   camera +Y_opt along -Z_end (down in image)
    DEFAULT_T_EE_CAM = np.array(
        [
            [0.0, 0.0, 1.0, -0.095],
            [-1.0, 0.0, 0.0, 0.000],
            [0.0, -1.0, 0.0, 0.055],
            [0.0, 0.0, 0.0, 1.000],
        ],
        dtype=np.float64,
    )
    # Default eye-to-hand fixed overhead camera looking straight down at desk center (0.33, 0.0, 0.72)
    DEFAULT_T_BASE_CAM = np.array(
        [
            [0.0, -1.0, 0.0, 0.33],
            [-1.0, 0.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.72],
            [0.0, 0.0, 0.0, 1.00],
        ],
        dtype=np.float64,
    )

    def __init__(
        self,
        config: DepthCameraConfig,
        *,
        robot: RobotAdapter | None = None,
        t_hand_eye_4x4: np.ndarray | None = None,
    ) -> None:
        super().__init__(config)
        self._robot = robot
        self._lock = threading.RLock()
        self._online = True
        self._seq = 0
        self._last_frame_mono = 0.0
        extra_t = (config.extra or {}).get("hand_eye_matrix_4x4")
        if t_hand_eye_4x4 is not None:
            self._t_hand_eye = np.asarray(t_hand_eye_4x4, dtype=np.float64).reshape(4, 4)
        elif extra_t is not None:
            self._t_hand_eye = np.asarray(extra_t, dtype=np.float64).reshape(4, 4)
        elif config.mount_mode == "eye_to_hand":
            self._t_hand_eye = self.DEFAULT_T_BASE_CAM.copy()
        else:
            self._t_hand_eye = self.DEFAULT_T_EE_CAM.copy()

    @property
    def driver_name(self) -> str:
        return "mock_rgbd"

    @property
    def is_simulation(self) -> bool:
        return True

    def set_hand_eye_matrix(self, mat_4x4: np.ndarray) -> None:
        with self._lock:
            self._t_hand_eye = np.asarray(mat_4x4, dtype=np.float64).reshape(4, 4)

    def hand_eye_matrix(self) -> np.ndarray:
        with self._lock:
            return self._t_hand_eye.copy()

    def set_online(self, online: bool) -> None:
        with self._lock:
            self._online = bool(online)

    def connect(self) -> None:
        with self._lock:
            self._online = True

    def disconnect(self) -> None:
        with self._lock:
            self._online = False

    def is_online(self) -> bool:
        with self._lock:
            if not self._online:
                return False
        if self._robot is not None:
            sensors = self._robot.read_sensor_health()
            sh = sensors.get(self._config.sensor_id)
            if sh is not None and sh.status in ("offline", "not_installed"):
                return False
        return True

    def _intrinsics_matrix(self) -> np.ndarray:
        w, h = float(self._config.width), float(self._config.height)
        fx = 440.0 * (w / 640.0)
        fy = 440.0 * (h / 480.0)
        return np.array([[fx, 0.0, w * 0.5], [0.0, fy, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _compute_t_base_cam(self) -> np.ndarray:
        with self._lock:
            t_he = self._t_hand_eye.copy()
        if self._config.mount_mode == "eye_to_hand":
            return t_he
        if self._robot is None:
            t_be = _make_t4(_euler_rpy_to_matrix(0.0, math.pi / 2.0, 0.0), np.array([0.30, 0.0, 0.34]))
        else:
            arm = self._robot.read_arm_state()
            p = arm.ee_pose
            t_be = _make_t4(_euler_rpy_to_matrix(p.roll, p.pitch, p.yaw), np.array([p.x, p.y, p.z]))
        return t_be @ t_he

    def read_rgbd(self, timeout_s: float = 0.10) -> RgbdFramePacket | None:
        _ = timeout_s
        if not self.is_online():
            return None

        w, h = int(self._config.width), int(self._config.height)
        k_mat = self._intrinsics_matrix()
        fx, fy, cx, cy = float(k_mat[0, 0]), float(k_mat[1, 1]), float(k_mat[0, 2]), float(k_mat[1, 2])
        t_base_cam = self._compute_t_base_cam()
        t_cam_base = _invert_t4(t_base_cam)

        # Render exact desk plane z_base = 0 via ray-plane intersection
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        rays_cam = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
        r_bc = t_base_cam[:3, :3]
        cam_z_base = float(t_base_cam[2, 3])
        ray_z_base = rays_cam @ r_bc[2]
        hit_desk = ray_z_base < -1e-4
        t_hit = np.where(hit_desk, -cam_z_base / np.where(hit_desk, ray_z_base, -1.0), 0.0)
        depth_m = np.where((t_hit >= self._config.min_depth_m) & (t_hit <= self._config.max_depth_m), t_hit, 0.0).astype(
            np.float32
        )

        # Neutral light-wood desk surface color
        rgb_bgr = np.full((h, w, 3), (128, 148, 168), dtype=np.uint8)
        rgb_bgr[depth_m <= 0.0] = (32, 38, 46)

        rendered_boxes: list[dict[str, Any]] = []
        objects = []
        if self._robot is not None:
            try:
                objects = self._robot.capture_camera_objects()
            except Exception:
                objects = []

        # Paint every object's top face (exact ray-plane intersection at z = obj_top_z inside XY footprint!)
        # Sort far-to-near by camera Z so nearer objects naturally occlude farther ones
        obj_records: list[tuple[float, Any]] = []
        for obj in objects:
            p_base = np.array([obj.pose.x, obj.pose.y, obj.pose.z, 1.0], dtype=np.float64)
            p_cam = t_cam_base @ p_base
            if p_cam[2] > 0.02:
                obj_records.append((float(p_cam[2]), obj))
        obj_records.sort(key=lambda item: item[0], reverse=True)

        # World-space ray hit coordinates on any horizontal plane z = plane_z
        ray_x_base = rays_cam @ r_bc[0]
        ray_y_base = rays_cam @ r_bc[1]
        cam_x_base = float(t_base_cam[0, 3])
        cam_y_base = float(t_base_cam[1, 3])

        for _cam_z, obj in obj_records:
            dims = list(obj.dimensions_m or [0.04, 0.04, 0.04])
            dx, dy, dz = float(dims[0]), float(dims[1]), float(dims[2])
            ox, oy, oz = float(obj.pose.x), float(obj.pose.y), float(obj.pose.z)
            # Treat pose.z as object center height above desk (or clamped so bottom >= 0)
            top_z = oz + 0.5 * dz if oz >= 0.5 * dz - 1e-4 else max(dz, oz)
            # Intersect rays with the horizontal top surface z = top_z
            t_top = np.where(hit_desk, (top_z - cam_z_base) / np.where(hit_desk, ray_z_base, -1.0), -1.0)
            valid_t = (t_top >= self._config.min_depth_m) & (t_top <= self._config.max_depth_m)
            hx = cam_x_base + t_top * ray_x_base
            hy = cam_y_base + t_top * ray_y_base

            # Support object yaw rotation in base_link XY plane
            yaw = float(obj.pose.yaw)
            cy_o, sy_o = math.cos(-yaw), math.sin(-yaw)
            lx = cy_o * (hx - ox) - sy_o * (hy - oy)
            ly = sy_o * (hx - ox) + cy_o * (hy - oy)

            inside = valid_t & (np.abs(lx) <= 0.5 * dx) & (np.abs(ly) <= 0.5 * dy)
            closer = inside & ((depth_m <= 0.0) | (t_top < depth_m))
            if np.any(closer):
                depth_m[closer] = t_top[closer].astype(np.float32)
                color = _color_for_object(obj.label, obj.category)
                rgb_bgr[closer] = color
                ys, xs = np.where(closer)
                rendered_boxes.append(
                    {
                        "object_id": obj.object_id,
                        "label": obj.label,
                        "category": obj.category,
                        "bbox_norm": [
                            round(float(xs.min()) / w, 4),
                            round(float(ys.min()) / h, 4),
                            round(float(xs.max() + 1) / w, 4),
                            round(float(ys.max() + 1) / h, 4),
                        ],
                    }
                )

        ts = time.monotonic()
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._last_frame_mono = ts
            t_he = self._t_hand_eye.copy()

        cv2.putText(
            rgb_bgr,
            f"SIM RGB-D ({self._config.mount_mode})",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 245, 255),
            1,
            cv2.LINE_AA,
        )
        return RgbdFramePacket(
            rgb_bgr=rgb_bgr,
            depth_m=depth_m,
            intrinsics_k=k_mat,
            dist_coeffs=np.zeros(5, dtype=np.float64),
            camera_frame=self._config.camera_frame,
            timestamp_monotonic=ts,
            seq=seq,
            depth_scale=0.0001,
            device_serial=f"mock-{self.camera_id}",
            meta={
                "source": "mock_rgbd",
                "driver": "mock_rgbd",
                "mount_mode": self._config.mount_mode,
                "hand_eye_mode": self._config.mount_mode,
                "camera_id": self.camera_id,
                "live": True,
                "actual_width": w,
                "actual_height": h,
                "reported_fps": float(self._config.fps),
                "measured_fps": float(self._config.fps),
                "fourcc": "MOCK_RGBD",
                "min_depth_m": float(self._config.min_depth_m),
                "max_depth_m": float(self._config.max_depth_m),
                "rendered_objects": rendered_boxes,
                "t_ee_cam_4x4": t_he.tolist() if self._config.mount_mode == "eye_in_hand" else None,
                "t_base_cam_4x4": t_he.tolist() if self._config.mount_mode == "eye_to_hand" else None,
                "seq": seq,
                "timestamp_monotonic": ts,
            },
        )

    def get_intrinsics(self) -> CameraIntrinsicsModel | None:
        return CameraIntrinsicsModel.from_matrix(
            self._intrinsics_matrix(), self._config.width, self._config.height
        )

    def get_device_info(self) -> DepthCameraDeviceInfo:
        return DepthCameraDeviceInfo(
            driver="mock_rgbd",
            model=f"Synthetic Mock RGB-D ({self._config.mount_mode})",
            serial_number=f"mock-{self.camera_id}",
            name=f"Mock RGB-D ({self._config.mount_mode})",
            min_depth_m=self._config.min_depth_m,
            max_depth_m=self._config.max_depth_m,
            sdk_available=True,
            capabilities=["camera", "rgb_camera", "depth_camera"],
            metadata={"mount_mode": self._config.mount_mode},
        )

    def read_sensor_health(self) -> SensorHealth:
        online = self.is_online()
        return SensorHealth(
            sensor_id=self._config.sensor_id or self.camera_id,
            status="online" if online else "offline",
            safety_critical=False,
            fps=float(self._config.fps) if online else 0.0,
            last_heartbeat=self._last_frame_mono or (time.monotonic() if online else 0.0),
            error_message="" if online else "Mock RGB-D camera offline",
        )

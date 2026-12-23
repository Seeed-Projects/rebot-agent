"""MuJoCo HTTP-bridged RGB-D camera adapter (ZERO `mujoco` dependency in main process).

Reads aligned RGB + metric depth + exact pinhole intrinsics & analytical hand-eye extrinsics
from `RobotAdapter.render_camera_frame(..., include_depth=True)`.
Supports both wrist (`wrist_rgb` / `eye_in_hand`) and global fixed (`overhead_rgb` / `eye_to_hand`).
"""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from rebot_agent.hardware.base import RobotAdapter
from rebot_agent.hardware.cameras.base import (
    CameraIntrinsicsModel,
    DepthCameraAdapter,
    DepthCameraConfig,
    DepthCameraDeviceInfo,
    RgbdFramePacket,
    intrinsics_from_fovy,
)
from rebot_agent.world.models import SensorHealth


class MujocoDepthCameraAdapter(DepthCameraAdapter):
    """Pulls aligned RGB + metric float32 depth frames from a connected `MujocoB601Adapter`."""

    def __init__(self, config: DepthCameraConfig, *, robot: RobotAdapter | None = None) -> None:
        super().__init__(config)
        self._robot = robot
        self._lock = threading.RLock()
        self._seq = 0
        self._last_frame_mono = 0.0
        self._last_error = ""
        self._intrinsics: CameraIntrinsicsModel | None = None
        self._last_meta: dict[str, Any] = {}

    @property
    def driver_name(self) -> str:
        return self._config.driver or "mujoco_rgbd"

    @property
    def is_simulation(self) -> bool:
        return True

    def _resolved_camera_name(self) -> str:
        if self._config.camera_name:
            return self._config.camera_name
        drv = self.driver_name.lower()
        if "overhead" in drv or self._config.mount_mode == "eye_to_hand":
            return "overhead_rgb"
        return "wrist_rgb"

    def connect(self) -> None:
        # Stateless HTTP bridge via RobotAdapter; nothing to open locally.
        return

    def disconnect(self) -> None:
        return

    def is_online(self) -> bool:
        return self._robot is not None and self._robot.is_online()

    def read_rgbd(self, timeout_s: float = 0.10) -> RgbdFramePacket | None:
        _ = timeout_s
        if self._robot is None or not self._robot.is_online():
            with self._lock:
                self._last_error = "MuJoCo 仿真机器人未在线，无法获取仿真深度帧。"
            return None

        cam_name = self._resolved_camera_name()
        bgr, depth_m, rmeta = self._robot.render_camera_frame(
            cam_name,
            int(self._config.width),
            int(self._config.height),
            include_depth=True,
        )
        if bgr is None or not rmeta.get("live"):
            with self._lock:
                self._last_error = str(rmeta.get("error") or f"MuJoCo 相机 '{cam_name}' 渲染失败")
            return None

        h, w = int(bgr.shape[0]), int(bgr.shape[1])
        if depth_m is None:
            depth_arr = np.zeros((h, w), dtype=np.float32)
        else:
            depth_arr = np.asarray(depth_m, dtype=np.float32)
            lo, hi = float(self._config.min_depth_m), float(self._config.max_depth_m)
            bad = (~np.isfinite(depth_arr)) | (depth_arr < lo) | (depth_arr > hi)
            if np.any(bad):
                depth_arr = depth_arr.copy()
                depth_arr[bad] = 0.0

        raw_k = rmeta.get("intrinsics_k")
        if raw_k is not None:
            k_mat = np.asarray(raw_k, dtype=np.float64).reshape(3, 3)
        else:
            fovy = float(rmeta.get("fovy_deg") or (47.0 if cam_name == "wrist_rgb" else 54.0))
            k_mat = intrinsics_from_fovy(w, h, fovy)

        ts = time.monotonic()
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._last_frame_mono = ts
            self._last_error = ""
            self._intrinsics = CameraIntrinsicsModel.from_matrix(k_mat, w, h)
            self._last_meta = dict(rmeta)

        src_tag = "mujoco_overhead_rgbd" if cam_name == "overhead_rgb" else "mujoco_wrist_rgbd"
        meta: dict[str, Any] = {
            "source": src_tag,
            "driver": self.driver_name,
            "camera_name": cam_name,
            "camera_id": self.camera_id,
            "mount_mode": self._config.mount_mode,
            "hand_eye_mode": str(rmeta.get("hand_eye_mode") or self._config.mount_mode),
            "live": True,
            "actual_width": w,
            "actual_height": h,
            "reported_fps": float(self._config.fps),
            "measured_fps": float(self._config.fps),
            "fourcc": "MJ_RGBD",
            "sim_time": rmeta.get("sim_time"),
            "min_depth_m": float(self._config.min_depth_m),
            "max_depth_m": float(self._config.max_depth_m),
            "seq": seq,
            "timestamp_monotonic": ts,
        }
        if rmeta.get("t_ee_cam_4x4") is not None:
            meta["t_ee_cam_4x4"] = rmeta["t_ee_cam_4x4"]
        if rmeta.get("t_base_cam_4x4") is not None:
            meta["t_base_cam_4x4"] = rmeta["t_base_cam_4x4"]

        return RgbdFramePacket(
            rgb_bgr=bgr,
            depth_m=depth_arr,
            intrinsics_k=k_mat,
            dist_coeffs=np.zeros(5, dtype=np.float64),
            camera_frame=self._config.camera_frame,
            timestamp_monotonic=ts,
            seq=seq,
            depth_scale=float(rmeta.get("depth_scale_m", 0.0001)),
            device_serial=f"sim-{cam_name}",
            meta=meta,
        )

    def get_intrinsics(self) -> CameraIntrinsicsModel | None:
        with self._lock:
            if self._intrinsics is not None:
                return self._intrinsics.model_copy(deep=True)
        cam_name = self._resolved_camera_name()
        fovy = 47.0 if cam_name == "wrist_rgb" else 54.0
        k = intrinsics_from_fovy(self._config.width, self._config.height, fovy)
        return CameraIntrinsicsModel.from_matrix(k, self._config.width, self._config.height)

    def get_device_info(self) -> DepthCameraDeviceInfo:
        cam_name = self._resolved_camera_name()
        return DepthCameraDeviceInfo(
            driver=self.driver_name,
            model=f"MuJoCo Simulated RGB-D ({cam_name})",
            serial_number=f"sim-{cam_name}",
            name=f"MuJoCo RGB-D ({cam_name})",
            min_depth_m=self._config.min_depth_m,
            max_depth_m=self._config.max_depth_m,
            sdk_available=True,
            capabilities=["camera", "rgb_camera", "depth_camera"],
            metadata={"camera_name": cam_name, "mount_mode": self._config.mount_mode},
        )

    def read_sensor_health(self) -> SensorHealth:
        online = self.is_online()
        with self._lock:
            last_ts = self._last_frame_mono
            err = self._last_error
        return SensorHealth(
            sensor_id=self._config.sensor_id or self.camera_id,
            status="online" if online else "offline",
            safety_critical=False,
            fps=float(self._config.fps) if online else 0.0,
            last_heartbeat=last_ts or (time.monotonic() if online else 0.0),
            error_message="" if online else (err or "MuJoCo 仿真进程离线"),
        )

"""DepthCameraManager: manages one or more depth camera adapters (wrist + global/fixed) in RobotRuntime."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from rebot_agent.core.config import AppConfig, PeripheralConfig
from rebot_agent.hardware.base import RobotAdapter
from rebot_agent.hardware.cameras.base import (
    DepthCameraAdapter,
    DepthCameraConfig,
    DepthCameraDeviceInfo,
    RgbdFramePacket,
)
from rebot_agent.hardware.cameras.registry import DEFAULT_DEPTH_CAMERA_REGISTRY, DepthCameraRegistry
from rebot_agent.world.models import SensorHealth

logger = logging.getLogger("rebot_agent.hardware.cameras.manager")

_DEPTH_DRIVER_KEYWORDS = ("realsense", "orbbec", "ros2_rgbd", "mujoco_rgbd", "mock_rgbd", "rgbd_camera")


def is_depth_camera_peripheral(periph: PeripheralConfig, registry: DepthCameraRegistry) -> bool:
    if periph.kind != "camera":
        return False
    if registry.supports_driver(periph.driver):
        return True
    if "depth_camera" in (periph.capabilities or []):
        return True
    drv = (periph.driver or "").strip().lower()
    return any(tok in drv for tok in _DEPTH_DRIVER_KEYWORDS)


class DepthCameraManager:
    """Thread-safe lifecycle & multi-camera manager for wrist and fixed depth cameras."""

    def __init__(
        self,
        config: AppConfig,
        robot: RobotAdapter,
        *,
        registry: DepthCameraRegistry | None = None,
    ) -> None:
        self._config = config
        self._robot = robot
        self._registry = registry or DEFAULT_DEPTH_CAMERA_REGISTRY
        self._lock = threading.RLock()
        self._adapters: dict[str, DepthCameraAdapter] = {}
        self._primary_camera_id: str | None = None
        self.rebuild_from_config()

    @property
    def registry(self) -> DepthCameraRegistry:
        return self._registry

    def _infer_driver(self, periph: PeripheralConfig) -> str | None:
        drv = (periph.driver or "").strip().lower()
        if self._robot.is_simulation:
            if self._robot.adapter_name.startswith("mujoco_"):
                if drv in ("mujoco_camera", "mujoco_rgbd", "mujoco_wrist_rgbd", "mujoco_overhead_rgbd", "rgbd_camera", ""):
                    return "mujoco_rgbd"
            if drv in ("usb_camera", "rgbd_camera", "mock_rgbd", ""):
                return "mock_rgbd"
        if self._registry.supports_driver(drv):
            return drv
        if "depth_camera" in (periph.capabilities or []):
            return "mock_rgbd" if self._robot.is_simulation else "realsense"
        return None

    def _build_camera_config(self, periph: PeripheralConfig, driver: str) -> DepthCameraConfig:
        meta = dict(periph.metadata or {})
        mount_raw = str(meta.get("mount") or "").strip().lower()
        if mount_raw == "wrist" or "wrist_camera" in (periph.capabilities or []):
            mount_mode = "eye_in_hand"
        elif mount_raw in ("fixed", "overhead", "desk") or "fixed_camera" in (periph.capabilities or []):
            mount_mode = "eye_to_hand"
        else:
            mount_mode = self._config.grasp.rgbd.mount_mode

        is_d405 = "d405" in driver.lower() or str(meta.get("model") or "").lower() == "d405"
        default_min = 0.06 if is_d405 else float(self._config.grasp.rgbd.min_depth_m)
        default_max = 0.55 if is_d405 else float(self._config.grasp.rgbd.max_depth_m)

        return DepthCameraConfig(
            camera_id=periph.peripheral_id,
            driver=driver,
            serial_number=str(meta.get("serial_number") or ""),
            camera_name=str(meta.get("camera_name") or ("wrist_rgb" if mount_mode == "eye_in_hand" else "overhead_rgb")),
            mount_mode=mount_mode,  # type: ignore[arg-type]
            camera_frame=str(meta.get("camera_frame") or self._config.calibration.camera_frame),
            sensor_id=periph.sensor_id or periph.peripheral_id,
            width=int(meta.get("width", 640)),
            height=int(meta.get("height", 480)),
            fps=int(meta.get("fps", 30)),
            min_depth_m=float(meta.get("min_depth_m", default_min)),
            max_depth_m=float(meta.get("max_depth_m", default_max)),
            align_depth_to_color=bool(meta.get("align_depth_to_color", True)),
            enable_post_processing=bool(meta.get("enable_post_processing", True)),
            extra={k: v for k, v in meta.items() if k not in {
                "mount", "serial_number", "camera_name", "camera_frame",
                "width", "height", "fps", "min_depth_m", "max_depth_m",
                "align_depth_to_color", "enable_post_processing",
            }},
        )

    def rebuild_from_config(self) -> None:
        """Instantiate or reuse adapters for all installed depth-capable camera peripherals.

        Unchanged live adapters (identical `DepthCameraConfig`) are preserved in-place so modifying
        an unrelated USB camera never tears down an active RealSense/Orbbec USB pipeline.
        Removed or reconfigured adapters are cleanly closed BEFORE new instances are created.
        """
        preferred_id = self._config.grasp.rgbd.camera_peripheral_id
        desired_cfgs: dict[str, DepthCameraConfig] = {}

        for periph in self._config.hardware.peripherals or []:
            if not periph.installed or not is_depth_camera_peripheral(periph, self._registry):
                continue
            driver = self._infer_driver(periph)
            if driver is None:
                continue
            # Keep pure RGB wrist cameras (without depth_camera capability & using usb_camera/mujoco_camera) untouched
            if "depth_camera" not in (periph.capabilities or []) and not self._registry.supports_driver(periph.driver):
                continue
            desired_cfgs[periph.peripheral_id] = self._build_camera_config(periph, driver)

        with self._lock:
            old_adapters = dict(self._adapters)

        to_close: list[DepthCameraAdapter] = []
        reused: dict[str, DepthCameraAdapter] = {}
        to_create: dict[str, DepthCameraConfig] = {}

        for pid, old_adapter in old_adapters.items():
            target_cfg = desired_cfgs.get(pid)
            if target_cfg is not None and old_adapter.config == target_cfg:
                reused[pid] = old_adapter
            else:
                to_close.append(old_adapter)

        for pid, cfg in desired_cfgs.items():
            if pid not in reused:
                to_create[pid] = cfg

        # Close removed/reconfigured adapters FIRST so Linux UVC / pyrealsense2 releases V4L2 cleanly
        closed_hw = False
        for adapter in to_close:
            try:
                if not adapter.is_simulation:
                    closed_hw = True
                adapter.close()
            except Exception:
                pass
        if closed_hw and to_create:
            time.sleep(0.25)

        new_adapters: dict[str, DepthCameraAdapter] = dict(reused)
        for pid, cfg in to_create.items():
            try:
                new_adapters[pid] = self._registry.create(cfg, robot=self._robot)
            except Exception as exc:
                logger.warning(
                    "Could not create depth camera adapter for peripheral '%s' (driver=%s): %s",
                    pid,
                    cfg.driver,
                    exc,
                )

        with self._lock:
            self._adapters = new_adapters
            if preferred_id in new_adapters:
                self._primary_camera_id = preferred_id
            elif "camera" in new_adapters:
                self._primary_camera_id = "camera"
            elif new_adapters:
                self._primary_camera_id = next(iter(new_adapters))
            else:
                self._primary_camera_id = None

    def register_adapter(
        self,
        camera_id: str,
        adapter: DepthCameraAdapter,
        *,
        make_primary: bool = False,
    ) -> None:
        """Directly attach a custom or test `DepthCameraAdapter` instance."""
        with self._lock:
            old = self._adapters.get(camera_id)
            self._adapters[camera_id] = adapter
            if make_primary or self._primary_camera_id is None:
                self._primary_camera_id = camera_id
        if old is not None and old is not adapter:
            try:
                old.close()
            except Exception:
                pass

    def reconfigure_camera(
        self,
        camera_id: str,
        *,
        driver: str | None = None,
        serial_number: str | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        mount_mode: str | None = None,
        camera_name: str | None = None,
    ) -> DepthCameraAdapter:
        """Hot-reconfigure or dynamically create a depth camera adapter (e.g. from Web UI)."""
        with self._lock:
            existing = self._adapters.get(camera_id)
        base_cfg = existing.config if existing is not None else DepthCameraConfig(
            camera_id=camera_id,
            driver=driver or ("mock_rgbd" if self._robot.is_simulation else "realsense"),
            mount_mode=self._config.grasp.rgbd.mount_mode,
        )
        updates: dict[str, Any] = {}
        if driver:
            updates["driver"] = driver
        if serial_number is not None:
            updates["serial_number"] = serial_number
        if width is not None:
            updates["width"] = int(width)
        if height is not None:
            updates["height"] = int(height)
        if fps is not None:
            updates["fps"] = int(fps)
        if mount_mode in ("eye_in_hand", "eye_to_hand"):
            updates["mount_mode"] = mount_mode
        if camera_name:
            updates["camera_name"] = camera_name

        new_cfg = base_cfg.model_copy(update=updates)
        if existing is not None and existing.config == new_cfg:
            return existing
        if existing is not None:
            try:
                existing.close()
                if not existing.is_simulation:
                    time.sleep(0.25)
            except Exception:
                pass
        adapter = self._registry.create(new_cfg, robot=self._robot)
        self.register_adapter(camera_id, adapter, make_primary=True)
        return adapter

    def get_source(self, peripheral_id: str | None = None) -> DepthCameraAdapter | None:
        with self._lock:
            if peripheral_id and peripheral_id in self._adapters:
                return self._adapters[peripheral_id]
            if self._primary_camera_id and self._primary_camera_id in self._adapters:
                return self._adapters[self._primary_camera_id]
            if self._adapters:
                return next(iter(self._adapters.values()))
            return None

    def get_primary_source(self) -> DepthCameraAdapter | None:
        return self.get_source(None)

    def list_camera_ids(self) -> list[str]:
        with self._lock:
            return list(self._adapters.keys())

    def has_depth_camera(self, peripheral_id: str | None = None) -> bool:
        return self.get_source(peripheral_id) is not None

    def connect_all(self) -> dict[str, str]:
        """Connect all configured depth cameras with degraded-startup fault isolation."""
        errors: dict[str, str] = {}
        with self._lock:
            items = list(self._adapters.items())
        for cid, adapter in items:
            try:
                adapter.connect()
            except Exception as exc:
                errors[cid] = str(exc)
                logger.warning("Depth camera '%s' (%s) failed to connect during startup: %s", cid, adapter.driver_name, exc)
        return errors

    def close_all(self) -> None:
        with self._lock:
            adapters = list(self._adapters.values())
        for adapter in adapters:
            try:
                adapter.close()
            except Exception:
                logger.exception("Error closing depth camera '%s'", adapter.camera_id)

    def read_rgbd(
        self,
        peripheral_id: str | None = None,
        *,
        timeout_s: float = 0.10,
    ) -> RgbdFramePacket | None:
        src = self.get_source(peripheral_id)
        if src is None:
            return None
        return src.read_rgbd(timeout_s=timeout_s)

    def read_sensor_health(self) -> dict[str, SensorHealth]:
        out: dict[str, SensorHealth] = {}
        with self._lock:
            items = list(self._adapters.items())
        for cid, adapter in items:
            health = adapter.read_sensor_health()
            out[health.sensor_id] = health
            out[cid] = health
        return out

    def discover_devices(self, *, driver_filter: str | None = None) -> list[DepthCameraDeviceInfo]:
        devices = self._registry.discover_all(driver_filter=driver_filter)
        if self._robot.is_simulation:
            with self._lock:
                for adapter in self._adapters.values():
                    if adapter.is_simulation:
                        devices.append(adapter.get_device_info())
        return devices

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            items = list(self._adapters.items())
            primary = self._primary_camera_id
        cameras: dict[str, dict[str, Any]] = {}
        for cid, adapter in items:
            intr = adapter.get_intrinsics()
            cameras[cid] = {
                "camera_id": cid,
                "driver": adapter.driver_name,
                "mount_mode": adapter.mount_mode,
                "camera_frame": adapter.camera_frame,
                "online": adapter.is_online(),
                "is_simulation": adapter.is_simulation,
                "device_info": adapter.get_device_info().model_dump(),
                "intrinsics": intr.model_dump() if intr is not None else None,
                "stats": adapter.get_live_stream_stats(),
                "health": adapter.read_sensor_health().model_dump(),
            }
        return {
            "primary_camera_id": primary,
            "cameras": cameras,
            "registered_drivers": self._registry.list_drivers(),
        }

"""Pluggable multi-vendor depth camera driver registry and discovery aggregator."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from rebot_agent.hardware.base import RobotAdapter
from rebot_agent.hardware.cameras.base import (
    DepthCameraAdapter,
    DepthCameraConfig,
    DepthCameraDeviceInfo,
)
from rebot_agent.hardware.cameras.mock_rgbd import MockDepthCameraAdapter
from rebot_agent.hardware.cameras.mujoco_rgbd import MujocoDepthCameraAdapter
from rebot_agent.hardware.cameras.orbbec import OrbbecDepthCameraAdapter, discover_orbbec_devices
from rebot_agent.hardware.cameras.realsense import RealSenseDepthCameraAdapter, discover_realsense_devices
from rebot_agent.hardware.cameras.ros2_rgbd import Ros2DepthCameraAdapter, discover_ros2_rgbd_devices

logger = logging.getLogger("rebot_agent.hardware.cameras.registry")

DepthCameraFactory = Callable[[DepthCameraConfig, RobotAdapter | None], DepthCameraAdapter]
DepthCameraDiscoverer = Callable[[], list[DepthCameraDeviceInfo]]


@dataclass
class DepthCameraDriverSpec:
    driver_id: str
    factory: DepthCameraFactory
    label: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)
    discoverer: DepthCameraDiscoverer | None = None
    is_simulation: bool = False


class DepthCameraRegistry:
    """Registry supporting plug-and-play depth camera drivers (RealSense, Orbbec, ROS 2, MuJoCo, custom)."""

    def __init__(self, *, register_builtins: bool = True) -> None:
        self._specs: dict[str, DepthCameraDriverSpec] = {}
        self._aliases: dict[str, str] = {}
        if register_builtins:
            self._register_builtin_drivers()

    def _register_builtin_drivers(self) -> None:
        self.register(
            "realsense",
            lambda cfg, _robot: RealSenseDepthCameraAdapter(cfg),
            label="Intel RealSense (D405 / D415 / D435 / D435i / D455 / L515)",
            aliases=(
                "realsense_d405",
                "realsense_d415",
                "realsense_d435",
                "realsense_d435i",
                "realsense_d455",
                "realsense_l515",
                "intel_realsense",
                "rgbd_camera",
            ),
            discoverer=discover_realsense_devices,
            is_simulation=False,
        )
        self.register(
            "orbbec",
            lambda cfg, _robot: OrbbecDepthCameraAdapter(cfg),
            label="Orbbec RGB-D (Gemini 2 / Femto Bolt / Astra)",
            aliases=("orbbec_gemini", "orbbec_femto", "orbbec_astra"),
            discoverer=discover_orbbec_devices,
            is_simulation=False,
        )
        self.register(
            "ros2_rgbd",
            lambda cfg, _robot: Ros2DepthCameraAdapter(cfg),
            label="ROS 2 RGB-D Topic Bridge (ZED / OAK-D / Azure Kinect / Custom)",
            aliases=("ros2_depth",),
            discoverer=discover_ros2_rgbd_devices,
            is_simulation=False,
        )
        self.register(
            "mujoco_rgbd",
            lambda cfg, robot: MujocoDepthCameraAdapter(cfg, robot=robot),
            label="MuJoCo Simulated RGB-D Camera",
            aliases=("mujoco_wrist_rgbd", "mujoco_overhead_rgbd"),
            discoverer=None,
            is_simulation=True,
        )
        self.register(
            "mock_rgbd",
            lambda cfg, robot: MockDepthCameraAdapter(cfg, robot=robot),
            label="Synthetic Mock RGB-D Camera",
            aliases=("mock_depth",),
            discoverer=None,
            is_simulation=True,
        )

    def register(
        self,
        driver_id: str,
        factory: DepthCameraFactory,
        *,
        label: str = "",
        aliases: tuple[str, ...] = (),
        discoverer: DepthCameraDiscoverer | None = None,
        is_simulation: bool = False,
        overwrite: bool = False,
    ) -> None:
        key = driver_id.strip().lower()
        if not key:
            raise ValueError("driver_id cannot be empty.")
        if key in self._specs and not overwrite:
            raise ValueError(f"Duplicate depth camera driver '{key}'.")
        norm_aliases = tuple(a.strip().lower() for a in aliases if a and a.strip())
        self._specs[key] = DepthCameraDriverSpec(
            driver_id=key,
            factory=factory,
            label=label or key,
            aliases=norm_aliases,
            discoverer=discoverer,
            is_simulation=is_simulation,
        )
        for alias in norm_aliases:
            self._aliases[alias] = key

    def resolve_driver_id(self, driver_name: str) -> str | None:
        key = (driver_name or "").strip().lower()
        if key in self._specs:
            return key
        return self._aliases.get(key)

    def supports_driver(self, driver_name: str) -> bool:
        return self.resolve_driver_id(driver_name) is not None

    def create(
        self,
        config: DepthCameraConfig,
        *,
        robot: RobotAdapter | None = None,
    ) -> DepthCameraAdapter:
        canonical = self.resolve_driver_id(config.driver)
        if canonical is None:
            raise ValueError(
                f"Unsupported depth camera driver '{config.driver}'. "
                f"Registered drivers: {sorted(self._specs)}"
            )
        return self._specs[canonical].factory(config, robot)

    def list_drivers(self) -> list[dict[str, Any]]:
        return [
            {
                "driver_id": spec.driver_id,
                "label": spec.label,
                "aliases": list(spec.aliases),
                "is_simulation": spec.is_simulation,
            }
            for spec in self._specs.values()
        ]

    def discover_all(self, *, driver_filter: str | None = None) -> list[DepthCameraDeviceInfo]:
        canonical_filter = self.resolve_driver_id(driver_filter) if driver_filter else None
        discovered: list[DepthCameraDeviceInfo] = []
        for spec in self._specs.values():
            if canonical_filter and spec.driver_id != canonical_filter:
                continue
            if spec.discoverer is None:
                continue
            try:
                discovered.extend(spec.discoverer())
            except Exception as exc:
                logger.warning("Depth camera discoverer '%s' failed: %s", spec.driver_id, exc)
        return discovered


DEFAULT_DEPTH_CAMERA_REGISTRY = DepthCameraRegistry()

"""MultiCameraManager (CameraHub): unified N-camera bus & role/capability router.

Manages ALL installed camera peripherals (RGB, stereo, and RGB-D across wrist, global,
and observer mounts) through a single zero-contention hardware layer. Depth cameras reuse
the live adapters owned by `DepthCameraManager` without ever double-opening USB/SDK devices.

Static import invariant: `hardware/` MUST NEVER import `safety/`, `skills/`, `planner/`,
`executor/`, `api/`, `agent/`, `mcp_server/`, `calibration/`, or `manipulation/`.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Literal

from rebot_agent.core.config import AppConfig, PeripheralConfig
from rebot_agent.hardware.base import RobotAdapter
from rebot_agent.hardware.cameras.manager import DepthCameraManager, is_depth_camera_peripheral
from rebot_agent.hardware.cameras.sources import (
    CameraDescriptor,
    CameraModality,
    CameraSource,
    DepthCameraSourceAdapter,
    MockRgbCameraSource,
    MountMode,
    MujocoRgbCameraSource,
    UsbCameraSource,
    is_depth_camera_v4l2_node,
    pick_default_usb_camera_device,
)
from rebot_agent.world.models import SensorHealth

logger = logging.getLogger("rebot_agent.hardware.cameras.hub")

CameraPurpose = Literal[
    "inspect",
    "detect",
    "segment",
    "track",
    "aim_camera",
    "grasp_wrist_rgb",
    "teach_anchor",
    "localize_3d",
    "grasp_rgbd",
    "place_rgbd",
    "localize_plane",
    "calibration",
]

WRIST_ONLY_PURPOSES: frozenset[str] = frozenset(
    {"track", "aim_camera", "grasp_wrist_rgb", "teach_anchor"}
)
GLOBAL_FIRST_PURPOSES: frozenset[str] = frozenset(
    {"inspect", "detect", "segment", "localize_plane"}
)
DEPTH_PURPOSES: frozenset[str] = frozenset(
    {"localize_3d", "grasp_rgbd", "place_rgbd"}
)

_WRIST_ALIASES = frozenset({"wrist", "eye_in_hand", "hand", "wrist_camera"})
_GLOBAL_ALIASES = frozenset({"global", "fixed", "overhead", "desk", "eye_to_hand", "fixed_camera"})
_OBSERVER_ALIASES = frozenset({"observer", "side", "third_person"})


def infer_camera_mount_mode(periph: PeripheralConfig, config: AppConfig) -> MountMode:
    """Infer canonical mount mode (`eye_in_hand` | `eye_to_hand` | `observer`) from a peripheral."""
    meta = dict(periph.metadata or {})
    mount_raw = str(meta.get("mount") or meta.get("mount_mode") or "").strip().lower()
    if mount_raw in ("wrist", "eye_in_hand", "hand"):
        return "eye_in_hand"
    if mount_raw in ("fixed", "global", "overhead", "desk", "eye_to_hand"):
        return "eye_to_hand"
    if mount_raw in ("observer", "side", "third_person"):
        return "observer"

    caps = set(periph.capabilities or [])
    has_wrist = "wrist_camera" in caps
    has_fixed = "fixed_camera" in caps
    if has_wrist and not has_fixed:
        return "eye_in_hand"
    if has_fixed and not has_wrist:
        return "eye_to_hand"

    pid_low = (periph.peripheral_id or "").strip().lower()
    if any(tok in pid_low for tok in ("desk", "global", "overhead", "fixed")):
        return "eye_to_hand"
    if "wrist" in pid_low:
        return "eye_in_hand"

    cfg_mode = str(getattr(config.calibration, "hand_eye_mode", "") or "").strip().lower()
    if cfg_mode == "eye_to_hand":
        return "eye_to_hand"
    return "eye_in_hand"


def infer_camera_modality(periph: PeripheralConfig, depth_cameras: DepthCameraManager) -> CameraModality:
    if is_depth_camera_peripheral(periph, depth_cameras.registry):
        return "rgbd"
    caps = set(periph.capabilities or [])
    drv = (periph.driver or "").strip().lower()
    if "stereo_camera" in caps or drv in ("usb_sbs", "usb_dual", "stereo_sbs", "stereo_dual", "mock_stereo"):
        return "stereo"
    return "rgb"


class MultiCameraManager:
    """Thread-safe N-camera hub unifying RGB, stereo, and RGB-D cameras with role-based routing."""

    def __init__(
        self,
        config: AppConfig,
        robot: RobotAdapter,
        *,
        depth_cameras: DepthCameraManager | None = None,
    ) -> None:
        self._config = config
        self._robot = robot
        self._depth_cameras = depth_cameras or DepthCameraManager(config, robot)
        self._lock = threading.RLock()
        self._sources: dict[str, CameraSource] = {}
        self.rebuild_from_config(rebuild_depth=False)

    @property
    def depth_cameras(self) -> DepthCameraManager:
        return self._depth_cameras

    def _build_descriptor(
        self,
        periph: PeripheralConfig,
        *,
        mount_mode: MountMode,
        modality: CameraModality,
        usb_fallback_idx: int,
    ) -> CameraDescriptor:
        meta = dict(periph.metadata or {})
        drv = (periph.driver or "").strip().lower()
        if not drv:
            drv = "realsense" if modality == "rgbd" else ("mujoco_camera" if self._robot.adapter_name.startswith("mujoco_") else "usb_mono")

        raw_dev = meta.get("device", meta.get("left_device"))
        dev_idx: int | None = None
        if not self._robot.is_simulation and modality != "rgbd":
            if raw_dev is not None and str(raw_dev).strip() != "":
                cand_idx = int(raw_dev)
                is_depth_node, _ = is_depth_camera_v4l2_node(cand_idx)
                if is_depth_node:
                    # Auto-avoid RealSense/Orbbec depth-camera V4L2 nodes if a legacy config defaulted to /dev/video2
                    dev_idx = pick_default_usb_camera_device(fallback=cand_idx)
                else:
                    dev_idx = cand_idx
            else:
                dev_idx = pick_default_usb_camera_device(fallback=usb_fallback_idx)
        elif raw_dev is not None and str(raw_dev).strip() != "":
            dev_idx = int(raw_dev)
        raw_rdev = meta.get("right_device")
        rdev_idx = int(raw_rdev) if raw_rdev is not None and str(raw_rdev).strip() != "" else None
        cam_name = str(
            meta.get("camera_name")
            or (
                "wrist_rgb"
                if mount_mode == "eye_in_hand"
                else ("overhead_rgb" if mount_mode == "eye_to_hand" else "third_person")
            )
        )
        return CameraDescriptor(
            camera_id=periph.peripheral_id,
            label=periph.label or periph.peripheral_id,
            mount_mode=mount_mode,
            modality=modality,
            driver=drv,
            sensor_id=periph.sensor_id or periph.peripheral_id,
            camera_frame=str(meta.get("camera_frame") or self._config.calibration.camera_frame),
            device_index=dev_idx,
            right_device_index=rdev_idx,
            serial_number=str(meta.get("serial_number") or ""),
            camera_name=cam_name,
            width=int(meta.get("width", 640)),
            height=int(meta.get("height", 480)),
            fps=int(meta.get("fps", 30)),
            is_simulation=bool(self._robot.is_simulation),
            has_depth=(modality == "rgbd"),
            is_stereo=(modality == "stereo"),
            capabilities=list(periph.capabilities or []),
            metadata=meta,
        )

    def rebuild_from_config(self, *, rebuild_depth: bool = True) -> None:
        """Instantiate or reuse `CameraSource` objects for all installed camera peripherals."""
        if rebuild_depth:
            self._depth_cameras.rebuild_from_config()

        with self._lock:
            old_sources = dict(self._sources)

        desired_specs: list[tuple[PeripheralConfig, MountMode, CameraModality, CameraDescriptor, Any | None]] = []
        used_usb_indices: set[int] = set()
        usb_idx_counter = 0

        for periph in self._config.hardware.peripherals or []:
            if periph.kind != "camera" or not periph.installed:
                continue
            mount_mode = infer_camera_mount_mode(periph, self._config)
            modality = infer_camera_modality(periph, self._depth_cameras)
            desc = self._build_descriptor(
                periph,
                mount_mode=mount_mode,
                modality=modality,
                usb_fallback_idx=usb_idx_counter,
            )
            if not self._robot.is_simulation and modality != "rgbd":
                if desc.device_index is not None and desc.device_index in used_usb_indices:
                    alt = pick_default_usb_camera_device(exclude=used_usb_indices, fallback=desc.device_index)
                    desc = desc.model_copy(update={"device_index": alt})
                if desc.device_index is not None:
                    used_usb_indices.add(int(desc.device_index))
                usb_idx_counter += 2

            depth_adapter = None
            if modality == "rgbd":
                cand = self._depth_cameras.get_source(periph.peripheral_id)
                if cand is not None and cand.camera_id == periph.peripheral_id:
                    depth_adapter = cand
            desired_specs.append((periph, mount_mode, modality, desc, depth_adapter))

        desired_ids = {spec[0].peripheral_id for spec in desired_specs}
        new_sources: dict[str, CameraSource] = {}
        to_close: list[CameraSource] = []

        for cid, old_src in old_sources.items():
            if cid not in desired_ids:
                to_close.append(old_src)

        # Close removed/reconfigured sources BEFORE creating new ones
        reused_ids: set[str] = set()
        for periph, _mount_mode, _modality, desc, depth_adapter in desired_specs:
            pid = periph.peripheral_id
            old_src = old_sources.get(pid)
            if depth_adapter is not None:
                if (
                    isinstance(old_src, DepthCameraSourceAdapter)
                    and old_src.depth_adapter is depth_adapter
                    and old_src.descriptor.width == desc.width
                    and old_src.descriptor.height == desc.height
                    and old_src.descriptor.fps == desc.fps
                    and old_src.descriptor.mount_mode == desc.mount_mode
                ):
                    new_sources[pid] = old_src
                    reused_ids.add(pid)
                elif old_src is not None:
                    to_close.append(old_src)
            else:
                if (
                    old_src is not None
                    and not isinstance(old_src, DepthCameraSourceAdapter)
                    and old_src.descriptor == desc
                ):
                    new_sources[pid] = old_src
                    reused_ids.add(pid)
                elif old_src is not None:
                    to_close.append(old_src)

        for src in to_close:
            try:
                src.close()
            except Exception:
                pass

        for periph, _mount_mode, _modality, desc, depth_adapter in desired_specs:
            pid = periph.peripheral_id
            if pid in reused_ids:
                continue
            if depth_adapter is not None:
                new_sources[pid] = DepthCameraSourceAdapter(depth_adapter, desc)
                continue
            if self._robot.is_simulation:
                if self._robot.adapter_name.startswith("mujoco_"):
                    new_sources[pid] = MujocoRgbCameraSource(desc, robot=self._robot)
                else:
                    new_sources[pid] = MockRgbCameraSource(desc, robot=self._robot)
            else:
                new_sources[pid] = UsbCameraSource(desc)

        with self._lock:
            self._sources = new_sources

    def register_source(self, camera_id: str, source: CameraSource) -> None:
        """Directly attach a custom or test `CameraSource` instance."""
        with self._lock:
            old = self._sources.get(camera_id)
            self._sources[camera_id] = source
        if old is not None and old is not source:
            try:
                old.close()
            except Exception:
                pass

    def connect_all(self) -> dict[str, str]:
        errors = self._depth_cameras.connect_all()
        with self._lock:
            items = list(self._sources.items())
        for cid, src in items:
            if isinstance(src, DepthCameraSourceAdapter):
                continue
            try:
                src.connect()
            except Exception as exc:
                errors[cid] = str(exc)
                logger.warning("Camera '%s' failed to connect: %s", cid, exc)
        return errors

    def close_all(self) -> None:
        with self._lock:
            sources = list(self._sources.values())
        for src in sources:
            try:
                src.close()
            except Exception:
                logger.exception("Error closing camera source '%s'", src.camera_id)

    def get(self, camera_id: str) -> CameraSource | None:
        with self._lock:
            return self._sources.get((camera_id or "").strip())

    def list_sources(self) -> list[CameraSource]:
        with self._lock:
            return list(self._sources.values())

    def list_camera_ids(self) -> list[str]:
        with self._lock:
            return list(self._sources.keys())

    def list_descriptors(self) -> list[CameraDescriptor]:
        with self._lock:
            return [s.descriptor for s in self._sources.values()]

    @staticmethod
    def _is_calibrated(src: CameraSource, world: Any | None) -> bool:
        if world is None:
            return True
        get_cal = getattr(world, "get_calibration", None)
        if callable(get_cal):
            cal = get_cal(camera_id=src.camera_id, mount_mode=src.mount_mode)
        else:
            cal = getattr(world, "calibration", None)
        if cal is None or not getattr(cal, "valid", False):
            return False
        mode = str(getattr(cal, "hand_eye_mode", "") or "")
        return mode in ("", src.mount_mode)

    @staticmethod
    def _matches_mount_filter(src: CameraSource, mount_target: MountMode) -> bool:
        if src.mount_mode == mount_target:
            return True
        # Legacy single-camera default.yaml mock declares both wrist_camera and fixed_camera
        caps = set(src.descriptor.capabilities)
        if mount_target == "eye_in_hand" and "wrist_camera" in caps and "fixed_camera" in caps:
            return True
        if mount_target == "eye_to_hand" and "fixed_camera" in caps and "wrist_camera" in caps:
            return True
        return False

    def resolve_camera(
        self,
        camera: str | None = "auto",
        *,
        purpose: CameraPurpose = "inspect",
        require_depth: bool = False,
        require_calibrated: bool = False,
        world: Any | None = None,
        prefer_mount: str | None = None,
    ) -> CameraSource | None:
        """Resolve the best matching `CameraSource` for a caller's requested camera & purpose."""
        with self._lock:
            sources = list(self._sources.values())
        if not sources:
            return None

        need_depth = bool(require_depth or purpose in DEPTH_PURPOSES)
        raw_cam = (camera or "auto").strip()
        cam_low = raw_cam.lower()

        # 1. Explicit camera_id or mount-role alias
        if cam_low not in ("", "auto"):
            exact = next((s for s in sources if s.camera_id == raw_cam), None)
            if exact is not None:
                candidates = [exact]
            elif cam_low in _WRIST_ALIASES:
                candidates = [s for s in sources if self._matches_mount_filter(s, "eye_in_hand")]
            elif cam_low in _GLOBAL_ALIASES:
                candidates = [s for s in sources if self._matches_mount_filter(s, "eye_to_hand")]
            elif cam_low in _OBSERVER_ALIASES:
                candidates = [s for s in sources if s.mount_mode == "observer"]
            else:
                return None
        else:
            candidates = list(sources)

        # 2. Enforce strict physical mount & modality invariants
        if purpose in WRIST_ONLY_PURPOSES:
            candidates = [s for s in candidates if self._matches_mount_filter(s, "eye_in_hand")]
        if need_depth:
            candidates = [s for s in candidates if s.has_depth]
        if not candidates:
            return None

        if require_calibrated and world is not None:
            cal_cands = [s for s in candidates if self._is_calibrated(s, world)]
            if not cal_cands:
                return None
            candidates = cal_cands

        # 3. Deterministic priority ranking
        pref = (prefer_mount or "").strip().lower()
        if not pref and purpose in DEPTH_PURPOSES:
            pref = str(getattr(self._config.grasp.rgbd, "preferred_mount", "auto") or "auto").strip().lower()

        def _rank(src: CameraSource) -> tuple[int, int, int, int, str]:
            online_rank = 0 if src.is_online() else 1
            cal_rank = 0 if self._is_calibrated(src, world) else 1

            if purpose in WRIST_ONLY_PURPOSES:
                mount_rank = 0 if src.mount_mode == "eye_in_hand" else 1
            elif purpose in GLOBAL_FIRST_PURPOSES:
                mount_rank = 0 if src.mount_mode == "eye_to_hand" else (1 if src.mount_mode == "eye_in_hand" else 2)
            elif purpose in DEPTH_PURPOSES:
                if pref == "eye_in_hand":
                    mount_rank = 0 if src.mount_mode == "eye_in_hand" else 1
                else:
                    # Global fixed RGB-D preferred first when unobstructed (auto / eye_to_hand)
                    mount_rank = 0 if src.mount_mode == "eye_to_hand" else 1
            else:
                mount_rank = 0 if src.mount_mode == "eye_in_hand" else 1

            # For localize_plane, prefer calibrated global RGB first (and if only depth is calibrated, still works)
            cfg_pref_id = str(getattr(self._config.grasp.rgbd, "camera_peripheral_id", "") or "")
            id_rank = 0 if (purpose in DEPTH_PURPOSES and pref == "auto" and len(candidates) == 1 and src.camera_id == cfg_pref_id) else 1
            return (online_rank, cal_rank, mount_rank, id_rank, src.camera_id)

        candidates.sort(key=_rank)
        return candidates[0]

    def resolve_rgbd_pair(
        self,
        camera: str | None = "auto",
        *,
        world: Any | None = None,
        require_calibrated: bool = True,
        allow_wrist_refine: bool | None = None,
    ) -> tuple[CameraSource | None, CameraSource | None]:
        """Resolve `(primary_rgbd, refine_wrist_rgbd)` supporting single and dual RGB-D setups.

        In Dual RGB-D topology (both global eye_to_hand & wrist eye_in_hand depth cameras
        online & calibrated) with `camera="auto"` or `"global"`, returns:
            `(global_rgbd, wrist_rgbd)`
        enabling unobstructed global 3D coarse localization + close-range wrist 3D hover refinement.
        """
        primary = self.resolve_camera(
            camera,
            purpose="grasp_rgbd",
            require_depth=True,
            require_calibrated=require_calibrated,
            world=world,
        )
        if primary is None:
            return None, None

        enable_dual_refine = (
            bool(getattr(self._config.grasp.rgbd, "dual_rgbd_wrist_refine", True))
            if allow_wrist_refine is None
            else bool(allow_wrist_refine)
        )
        if not enable_dual_refine or primary.mount_mode != "eye_to_hand":
            return primary, None

        # Look for a distinct calibrated wrist depth camera for close-range hover refinement
        wrist_refine = self.resolve_camera(
            "wrist",
            purpose="grasp_rgbd",
            require_depth=True,
            require_calibrated=require_calibrated,
            world=world,
            prefer_mount="eye_in_hand",
        )
        if (
            wrist_refine is not None
            and wrist_refine.camera_id != primary.camera_id
            and wrist_refine.mount_mode == "eye_in_hand"
            and wrist_refine.is_online()
        ):
            return primary, wrist_refine
        return primary, None

    def read_sensor_health(self) -> dict[str, SensorHealth]:
        out = self._depth_cameras.read_sensor_health()
        with self._lock:
            items = list(self._sources.items())
        for cid, src in items:
            if isinstance(src, DepthCameraSourceAdapter):
                continue
            health = src.read_sensor_health()
            out[cid] = health
            if health.sensor_id and health.sensor_id not in out:
                out[health.sensor_id] = health
        return out

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            items = list(self._sources.items())
        cameras: dict[str, dict[str, Any]] = {}
        for cid, src in items:
            intr = src.get_intrinsics()
            cameras[cid] = {
                "camera_id": cid,
                "label": src.descriptor.label,
                "mount_mode": src.mount_mode,
                "mount_role": src.descriptor.mount_role,
                "modality": src.modality,
                "driver": src.driver_name,
                "has_depth": src.has_depth,
                "is_stereo": src.descriptor.is_stereo,
                "is_simulation": src.is_simulation,
                "online": src.is_online(),
                "descriptor": src.descriptor.model_dump(),
                "intrinsics": intr.model_dump() if intr is not None else None,
                "stats": src.get_live_stream_stats(),
                "health": src.read_sensor_health().model_dump(),
            }
        return {
            "cameras": cameras,
            "count": len(cameras),
            "depth": self._depth_cameras.status_snapshot(),
        }


CameraHub = MultiCameraManager

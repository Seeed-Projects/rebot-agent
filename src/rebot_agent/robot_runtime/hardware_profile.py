"""HardwareProfileManager: authoritative real-time hardware attachment & capability manager.

Fuses:
1. Declarative peripheral inventory (`configs/default.yaml` -> `hardware.peripherals`
   + hot-persisted `data/hardware_profile_custom.yaml`)
2. Live `RobotAdapter.read_sensor_health()` and `RobotAdapter.is_online()`
3. Live `WorldStateStore` calibration validity (`camera_calibrated` capability)
4. Optional live OS/USB hardware probes (USB camera `/dev/video*` & ReSpeaker DoA)

Guarantees that heterogeneous robot configurations (e.g., arm without camera, arm without
gripper, custom suction cup / conveyor / force sensor) are accurately exposed to MCP,
ContextBuilder, ToolRuntime, PlanValidator, and SkillManager.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from rebot_agent.core.config import AppConfig, PeripheralConfig, default_hardware_peripherals
from rebot_agent.core.event_bus import EventBus
from rebot_agent.hardware.base import RobotAdapter
from rebot_agent.world.models import (
    CameraNodeStatus,
    CameraTopologySnapshot,
    HardwareStatusSnapshot,
    PeripheralStatus,
    TaskCapabilityStatus,
)
from rebot_agent.world.state_store import WorldStateStore

logger = logging.getLogger("rebot_agent.robot_runtime.hardware_profile")

CAPABILITY_LABELS: dict[str, str] = {
    "arm": "机械臂本体",
    "arm_motion": "机械臂运动",
    "gripper": "末端夹爪",
    "camera": "视觉摄像头",
    "rgb_camera": "RGB 摄像头",
    "depth_camera": "深度/双目摄像头",
    "wrist_camera": "腕部摄像头 (Eye-in-Hand)",
    "fixed_camera": "桌面固定摄像头 (Eye-to-Hand)",
    "wrist_rgb_camera": "腕部 RGB 摄像头",
    "wrist_depth_camera": "腕部深度摄像头 (Eye-in-Hand RGB-D)",
    "fixed_rgb_camera": "全局固定 RGB 摄像头",
    "fixed_depth_camera": "全局固定深度摄像头 (Eye-to-Hand RGB-D)",
    "stereo_camera": "双目摄像头",
    "camera_calibrated": "相机-机械臂标定",
    "eye_in_hand_calibrated": "腕部眼在手上标定",
    "eye_to_hand_calibrated": "外部眼在手外标定",
    "wrist_depth_calibrated": "腕部深度相机眼在手上标定",
    "fixed_depth_calibrated": "全局深度相机眼在手外标定",
    "depth_camera_calibrated": "已标定深度相机 (3D)",
    "rgb_plane_calibrated": "已标定相机 (桌面平面投影)",
    "mic_array": "麦克风阵列",
    "mic_array_doa": "声源方位 (DoA)",
    "obstacle_sensor": "近场避障传感器",
    "force_sensor": "力矩/力控传感器",
    "audio_out": "音频播报输出",
}

TOPOLOGY_LABELS: dict[str, str] = {
    "wrist_rgbd_plus_global_rgb": "腕部 RGB-D + 全局 RGB",
    "wrist_rgb_plus_global_rgbd": "腕部 RGB + 全局 RGB-D",
    "wrist_rgb_plus_global_rgb": "腕部 RGB + 全局 RGB",
    "wrist_rgb_only": "仅腕部 RGB（无全局摄像头）",
    "dual_rgbd": "腕部 RGB-D + 全局 RGB-D（双深度粗精协同）",
    "wrist_rgbd_only": "仅腕部 RGB-D",
    "global_rgbd_only": "仅全局 RGB-D",
    "global_rgb_only": "仅全局 RGB",
    "no_camera": "无摄像头（纯示教/地标/动作模式）",
    "custom": "自定义多相机组合",
}

CAMERA_TOPOLOGY_PRESETS: list[dict[str, Any]] = [
    {
        "preset_id": "wrist_rgbd_plus_global_rgb",
        "label": "1. 腕部 RGB-D + 全局 RGB",
        "description": "腕部 RealSense D405 等短距深度相机负责精准 3D 抓放，全局普通 USB RGB 负责桌面全景巡检、平面粗导引与放置后验收。",
        "wrist": {"installed": True, "modality": "rgbd", "driver_hw": "realsense_d405", "driver_sim": "mujoco_rgbd"},
        "global": {"installed": True, "modality": "rgb", "driver_hw": "usb_mono", "driver_sim": "mujoco_camera"},
    },
    {
        "preset_id": "wrist_rgb_plus_global_rgbd",
        "label": "2. 腕部 RGB + 全局 RGB-D",
        "description": "全局固定深度相机（如 D435i/D455/Orbbec）无遮挡 3D 抓放，腕部 USB RGB 负责跟拍、近距看清细节与未标定时单目降级抓取。",
        "wrist": {"installed": True, "modality": "rgb", "driver_hw": "usb_mono", "driver_sim": "mujoco_camera"},
        "global": {"installed": True, "modality": "rgbd", "driver_hw": "realsense", "driver_sim": "mujoco_rgbd"},
    },
    {
        "preset_id": "wrist_rgb_plus_global_rgb",
        "label": "3. 腕部 RGB + 全局 RGB",
        "description": "双普通 USB RGB：全局+腕部均标定后支持双视角 3D 三角测高与顶面叠放（vision_triangulate_rgb + grasp_object + place_object）、全景巡检与跟拍。",
        "wrist": {"installed": True, "modality": "rgb", "driver_hw": "usb_mono", "driver_sim": "mujoco_camera"},
        "global": {"installed": True, "modality": "rgb", "driver_hw": "usb_mono", "driver_sim": "mujoco_camera"},
    },
    {
        "preset_id": "wrist_rgb_only",
        "label": "4. 仅腕部 RGB（无全局）",
        "description": "最精简方案：完成腕部 eye_in_hand 标定后支持单腕部多视角主动三角测高、3D 抓放叠放、人脸/物体跟拍与拖动示教。",
        "wrist": {"installed": True, "modality": "rgb", "driver_hw": "usb_mono", "driver_sim": "mujoco_camera"},
        "global": {"installed": False, "modality": "rgb", "driver_hw": "usb_mono", "driver_sim": "mujoco_camera"},
    },
    {
        "preset_id": "dual_rgbd",
        "label": "5. 腕部 RGB-D + 全局 RGB-D（双深度顶配）",
        "description": "全局 RGB-D 无遮挡 3D 粗定位 + 腕部 D405 到达悬停位自动执行 3D→2D 重投影亚毫米精修。",
        "wrist": {"installed": True, "modality": "rgbd", "driver_hw": "realsense_d405", "driver_sim": "mujoco_rgbd"},
        "global": {"installed": True, "modality": "rgbd", "driver_hw": "realsense", "driver_sim": "mujoco_rgbd"},
    },
    {
        "preset_id": "wrist_rgbd_only",
        "label": "6. 仅腕部 RGB-D（如单 D405）",
        "description": "单腕部深度相机：空爪俯视定位双目标后执行 3D 抓放与悬停近距精修，同时支持跟拍与示教。",
        "wrist": {"installed": True, "modality": "rgbd", "driver_hw": "realsense_d405", "driver_sim": "mujoco_rgbd"},
        "global": {"installed": False, "modality": "rgbd", "driver_hw": "realsense", "driver_sim": "mujoco_rgbd"},
    },
    {
        "preset_id": "global_rgbd_only",
        "label": "7. 仅全局固定 RGB-D（如单 D435i/Orbbec）",
        "description": "单全局固定深度相机：机械臂保持避让位即可无遮挡完成全景巡检与精准 3D 抓放、叠放、插孔。",
        "wrist": {"installed": False, "modality": "rgb", "driver_hw": "usb_mono", "driver_sim": "mujoco_camera"},
        "global": {"installed": True, "modality": "rgbd", "driver_hw": "realsense", "driver_sim": "mujoco_rgbd"},
    },
    {
        "preset_id": "no_camera",
        "label": "8. 无摄像头（纯示教/地标/语音动作）",
        "description": "不启用任何视觉摄像头，专注拖动示教、空间地标、情绪表达与语音动作控制。",
        "wrist": {"installed": False, "modality": "rgb", "driver_hw": "usb_mono", "driver_sim": "mujoco_camera"},
        "global": {"installed": False, "modality": "rgb", "driver_hw": "usb_mono", "driver_sim": "mujoco_camera"},
    },
]


class HardwareRequirementCheck(BaseModel):
    """Structured result of checking a Tool/Skill/Step's required hardware capabilities."""

    satisfied: bool = True
    has_not_installed: bool = False
    has_offline_or_degraded: bool = False
    has_uncalibrated_only: bool = False
    missing_capabilities: list[str] = Field(default_factory=list)
    not_installed_capabilities: list[str] = Field(default_factory=list)
    offline_capabilities: list[str] = Field(default_factory=list)
    uncalibrated_capabilities: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    details: dict[str, dict[str, Any]] = Field(default_factory=dict)


def detect_camera_device_conflicts(
    peripherals: list[PeripheralConfig],
    *,
    is_simulation: bool = False,
) -> list[dict[str, Any]]:
    """Detect device-index or serial-number conflicts across installed physical cameras."""
    if is_simulation:
        return []

    conflicts: list[dict[str, Any]] = []
    usb_bindings: dict[int, list[tuple[str, str]]] = {}
    depth_by_vendor: dict[str, list[tuple[str, str, str]]] = {}

    for p in peripherals:
        if p.kind != "camera" or not p.installed:
            continue
        meta = dict(p.metadata or {})
        drv = (p.driver or "").strip().lower()
        caps = set(p.capabilities or [])
        is_depth = "depth_camera" in caps or any(
            tok in drv for tok in ("realsense", "orbbec", "ros2_rgbd", "mujoco_rgbd", "mock_rgbd", "rgbd_camera")
        )
        label = p.label or p.peripheral_id

        if is_depth:
            if "realsense" in drv or drv == "rgbd_camera":
                vendor = "realsense"
            elif "orbbec" in drv:
                vendor = "orbbec"
            else:
                vendor = drv or "depth"
            sn = str(meta.get("serial_number") or "").strip()
            depth_by_vendor.setdefault(vendor, []).append((p.peripheral_id, label, sn))
            continue

        # Non-depth USB camera device indices
        if drv.startswith(("mujoco", "mock")):
            continue
        raw_dev = meta.get("device", meta.get("left_device"))
        if raw_dev is not None and str(raw_dev).strip() != "":
            try:
                dev_idx = int(raw_dev)
                usb_bindings.setdefault(dev_idx, []).append((p.peripheral_id, label))
            except (TypeError, ValueError):
                pass
        if drv in ("usb_dual", "stereo_dual"):
            raw_rdev = meta.get("right_device")
            if raw_rdev is not None and str(raw_rdev).strip() != "":
                try:
                    rdev_idx = int(raw_rdev)
                    usb_bindings.setdefault(rdev_idx, []).append((p.peripheral_id, f"{label} (右目)"))
                except (TypeError, ValueError):
                    pass

    for dev_idx, owners in sorted(usb_bindings.items()):
        unique_ids = list(dict.fromkeys(cid for cid, _ in owners))
        if len(unique_ids) > 1 or len(owners) > 1:
            names = "、".join(lbl for _, lbl in owners)
            conflicts.append(
                {
                    "code": "duplicate_usb_device",
                    "severity": "error",
                    "camera_ids": unique_ids,
                    "device": dev_idx,
                    "message": (
                        f"摄像头（{names}）绑定了相同的 USB 设备号 /dev/video{dev_idx}，"
                        "同时拉流会发生 V4L2 设备争用，请分别指定不同的视频流设备号。"
                    ),
                }
            )

    for vendor, entries in sorted(depth_by_vendor.items()):
        if len(entries) < 2 or vendor in ("mock_rgbd", "mujoco_rgbd"):
            continue
        by_sn: dict[str, list[tuple[str, str]]] = {}
        unbound: list[tuple[str, str]] = []
        for cid, lbl, sn in entries:
            if sn:
                by_sn.setdefault(sn, []).append((cid, lbl))
            else:
                unbound.append((cid, lbl))
        for sn, owners in by_sn.items():
            if len(owners) > 1:
                names = "、".join(lbl for _, lbl in owners)
                conflicts.append(
                    {
                        "code": "duplicate_depth_serial",
                        "severity": "error",
                        "camera_ids": [cid for cid, _ in owners],
                        "serial_number": sn,
                        "message": (
                            f"深度相机（{names}）绑定了相同的设备序列号 {sn}，"
                            "请分别为腕部与全局相机选择各自独立的序列号。"
                        ),
                    }
                )
        if unbound:
            names = "、".join(lbl for _, lbl in unbound)
            conflicts.append(
                {
                    "code": "unbound_dual_depth_serial",
                    "severity": "warning",
                    "camera_ids": [cid for cid, _ in unbound],
                    "vendor": vendor,
                    "message": (
                        f"双深度相机共存时建议为 {names} 绑定具体设备序列号（可直接点选下方探测到的设备芯片），"
                        "防止重启后腕部与全局镜头互串。"
                    ),
                }
            )

    return conflicts


class HardwareProfileManager:
    """Thread-safe hardware peripheral & live capability registry inside RobotRuntime."""

    def __init__(
        self,
        config: AppConfig,
        robot: RobotAdapter,
        world: WorldStateStore,
        event_bus: EventBus,
        *,
        data_dir: Path,
        depth_cameras: Any | None = None,
        cameras: Any | None = None,
    ) -> None:
        self._config = config
        self._robot = robot
        self._world = world
        self._event_bus = event_bus
        self._data_dir = data_dir
        self._depth_cameras = depth_cameras
        self._cameras = cameras
        adapter_name = str(
            getattr(robot, "adapter_name", "") or config.hardware.adapter or "default"
        ).strip()
        self._adapter_name = adapter_name
        self._config_name = str(getattr(config.system, "name", "") or "").strip()
        # Isolate MuJoCo simulator custom hardware profiles from real-hardware overrides so a
        # leftover real-robot `hardware_profile_custom.yaml` never wipes sim `wrist_camera` (or vice versa).
        if adapter_name.startswith("mujoco_"):
            self._custom_file = data_dir / f"hardware_profile_{adapter_name}_custom.yaml"
        else:
            self._custom_file = data_dir / "hardware_profile_custom.yaml"
        self._lock = threading.RLock()

        # Keep clean copy of factory defaults for reset
        self._factory_peripherals: list[PeripheralConfig] = [
            p.model_copy(deep=True)
            for p in (config.hardware.peripherals or default_hardware_peripherals())
        ]
        self._factory_grasp = config.grasp.model_copy(deep=True)
        self._grasp_overrides: dict[str, Any] = {}
        self._peripherals: dict[str, PeripheralConfig] = {
            p.peripheral_id: p.model_copy(deep=True) for p in self._factory_peripherals
        }
        # Optional live OS/USB probe overrides: peripheral_id -> {"online": bool, "details": dict, "reason": str, "probed_at": float}
        self._probe_results: dict[str, dict[str, Any]] = {}
        self._load_persisted()
        self._sync_to_robot()
        self.refresh_world_snapshot()

    def _apply_grasp_overrides_to_config(self, overrides: dict[str, Any]) -> None:
        if not overrides:
            return
        grasp = self._config.grasp
        if "enabled" in overrides and overrides["enabled"] is not None:
            grasp.enabled = bool(overrides["enabled"])
        if "wrist_rgb_enabled" in overrides:
            val = overrides["wrist_rgb_enabled"]
            grasp.wrist_rgb_enabled = None if val is None else bool(val)
        rgbd_ov = overrides.get("rgbd")
        if isinstance(rgbd_ov, dict):
            if "enabled" in rgbd_ov and rgbd_ov["enabled"] is not None:
                grasp.rgbd.enabled = bool(rgbd_ov["enabled"])
            if "mount_mode" in rgbd_ov and rgbd_ov["mount_mode"]:
                grasp.rgbd.mount_mode = str(rgbd_ov["mount_mode"])
            if "preferred_mount" in rgbd_ov and rgbd_ov["preferred_mount"]:
                grasp.rgbd.preferred_mount = str(rgbd_ov["preferred_mount"])
            if "camera_peripheral_id" in rgbd_ov and rgbd_ov["camera_peripheral_id"]:
                grasp.rgbd.camera_peripheral_id = str(rgbd_ov["camera_peripheral_id"])
            if "dual_rgbd_wrist_refine" in rgbd_ov and rgbd_ov["dual_rgbd_wrist_refine"] is not None:
                grasp.rgbd.dual_rgbd_wrist_refine = bool(rgbd_ov["dual_rgbd_wrist_refine"])
            if "min_depth_m" in rgbd_ov and rgbd_ov["min_depth_m"] is not None:
                grasp.rgbd.min_depth_m = float(rgbd_ov["min_depth_m"])
            if "max_depth_m" in rgbd_ov and rgbd_ov["max_depth_m"] is not None:
                grasp.rgbd.max_depth_m = float(rgbd_ov["max_depth_m"])

    def _sync_grasp_overrides_from_cameras(self) -> dict[str, Any]:
        """Align `config.grasp` enablement with installed camera topology and store for persistence."""
        with self._lock:
            cam_periphs = [p for p in self._peripherals.values() if p.kind == "camera" and p.installed]

        wrist_cams: list[PeripheralConfig] = []
        global_cams: list[PeripheralConfig] = []
        wrist_depth: list[PeripheralConfig] = []
        global_depth: list[PeripheralConfig] = []

        for p in cam_periphs:
            caps = set(p.capabilities or [])
            meta = dict(p.metadata or {})
            mount = str(meta.get("mount") or meta.get("mount_mode") or "").strip().lower()
            drv = (p.driver or "").strip().lower()
            is_depth = "depth_camera" in caps or any(
                tok in drv for tok in ("realsense", "orbbec", "ros2_rgbd", "mujoco_rgbd", "mock_rgbd", "rgbd_camera")
            )
            is_fixed = ("fixed_camera" in caps and "wrist_camera" not in caps) or mount in (
                "fixed",
                "global",
                "overhead",
                "desk",
                "eye_to_hand",
            )
            if is_fixed:
                global_cams.append(p)
                if is_depth:
                    global_depth.append(p)
            else:
                wrist_cams.append(p)
                if is_depth:
                    wrist_depth.append(p)

        has_depth = bool(wrist_depth or global_depth)
        both_depth = bool(wrist_depth and global_depth)
        has_wrist = bool(wrist_cams)

        rgbd_cam_id = (
            global_depth[0].peripheral_id
            if global_depth
            else (wrist_depth[0].peripheral_id if wrist_depth else self._config.grasp.rgbd.camera_peripheral_id)
        )
        pref_mount = "auto" if both_depth else ("eye_to_hand" if global_depth else ("eye_in_hand" if wrist_depth else "auto"))

        depth_mins = [
            float((p.metadata or {}).get("min_depth_m", 0.06 if p in wrist_depth else 0.15))
            for p in (*wrist_depth, *global_depth)
        ]
        depth_maxs = [
            float((p.metadata or {}).get("max_depth_m", 0.60 if p in wrist_depth else 2.00))
            for p in (*wrist_depth, *global_depth)
        ]

        # Preserve overall grasp.enabled if already enabled, or enable when switching to a depth topology
        grasp_enabled = bool(self._config.grasp.enabled or has_depth)
        rgbd_ov: dict[str, Any] = {
            "enabled": bool(has_depth and grasp_enabled),
            "mount_mode": "auto",
            "preferred_mount": pref_mount,
            "camera_peripheral_id": rgbd_cam_id,
            "dual_rgbd_wrist_refine": both_depth,
        }
        if depth_mins:
            rgbd_ov["min_depth_m"] = min(depth_mins)
        if depth_maxs:
            rgbd_ov["max_depth_m"] = max(depth_maxs)
        overrides: dict[str, Any] = {
            "enabled": grasp_enabled,
            "wrist_rgb_enabled": bool(has_wrist) if grasp_enabled else False,
            "rgbd": rgbd_ov,
        }
        with self._lock:
            self._grasp_overrides = overrides
        self._apply_grasp_overrides_to_config(overrides)
        return overrides

    def _load_persisted(self) -> None:
        if not self._custom_file.exists():
            return
        try:
            raw = yaml.safe_load(self._custom_file.read_text(encoding="utf-8")) or {}
            saved_adapter = str(raw.get("adapter") or "").strip()
            if saved_adapter and self._adapter_name and saved_adapter != self._adapter_name:
                logger.info(
                    "Skipping persisted hardware profile %s (adapter '%s' != active '%s')",
                    self._custom_file,
                    saved_adapter,
                    self._adapter_name,
                )
                return
            saved_config_name = str(raw.get("config_name") or "").strip()
            if saved_config_name and self._config_name and saved_config_name != self._config_name:
                logger.info(
                    "Skipping persisted hardware profile %s (config '%s' != active '%s')",
                    self._custom_file,
                    saved_config_name,
                    self._config_name,
                )
                return
            items = raw.get("peripherals") or []
            if not items:
                return
            loaded = [PeripheralConfig.model_validate(item) for item in items]
            factory_map = {p.peripheral_id: p for p in self._factory_peripherals}
            is_legacy_unscoped = not saved_config_name
            merged: dict[str, PeripheralConfig] = {}
            for p in loaded:
                fac = factory_map.get(p.peripheral_id)
                if is_legacy_unscoped and fac is not None:
                    saved_drv = (p.driver or "").strip().lower()
                    fac_drv = (fac.driver or "").strip().lower()
                    if fac_drv and saved_drv and fac_drv != saved_drv:
                        # Active config template explicitly switched hardware driver (e.g. usb_camera -> realsense_d405);
                        # do NOT let a legacy persisted profile overwrite the new hardware kit's driver & capabilities.
                        logger.info(
                            "Upgrading stale legacy peripheral '%s' from persisted %s "
                            "(saved driver='%s' -> active config driver='%s')",
                            p.peripheral_id,
                            self._custom_file,
                            saved_drv,
                            fac_drv,
                        )
                        merged[p.peripheral_id] = fac.model_copy(deep=True)
                        continue
                    if p.installed and fac.installed:
                        # Preserve user's installed/safety flags while backfilling newly added factory
                        # capabilities & mount metadata that pre-upgrade legacy files lacked.
                        caps = list(dict.fromkeys([*p.capabilities, *fac.capabilities]))
                        meta = {**fac.metadata, **p.metadata}
                        p = p.model_copy(update={"capabilities": caps, "metadata": meta})
                merged[p.peripheral_id] = p

            if is_legacy_unscoped:
                for pid, fac in factory_map.items():
                    if pid not in merged:
                        merged[pid] = fac.model_copy(deep=True)

            with self._lock:
                self._peripherals = merged
                self._config.hardware.peripherals = [p.model_copy(deep=True) for p in merged.values()]
                raw_grasp_ov = raw.get("grasp_overrides")
                if isinstance(raw_grasp_ov, dict) and raw_grasp_ov:
                    self._grasp_overrides = dict(raw_grasp_ov)
            if self._grasp_overrides:
                self._apply_grasp_overrides_to_config(self._grasp_overrides)
            logger.info("Loaded persisted custom hardware profile from %s", self._custom_file)
        except Exception as exc:
            logger.warning("Failed to load persisted hardware profile: %s", exc)

    def _persist(self) -> None:
        self._custom_file.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            rows = [p.model_dump(mode="json") for p in self._peripherals.values()]
            grasp_ov = dict(self._grasp_overrides)
        payload: dict[str, Any] = {}
        if self._adapter_name:
            payload["adapter"] = self._adapter_name
        if self._config_name:
            payload["config_name"] = self._config_name
        if grasp_ov:
            payload["grasp_overrides"] = grasp_ov
        payload["peripherals"] = rows
        self._custom_file.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def _sync_to_robot(self, *, rebuild_cameras: bool = False) -> None:
        with self._lock:
            plist = [p.model_copy(deep=True) for p in self._peripherals.values()]
            self._config.hardware.peripherals = plist
        sync_fn = getattr(self._robot, "sync_peripherals", None)
        if callable(sync_fn):
            sync_fn(plist)
        if rebuild_cameras and self._cameras is not None:
            try:
                self._cameras.rebuild_from_config(rebuild_depth=True)
            except Exception as exc:
                logger.warning("Failed to rebuild MultiCameraManager after peripheral update: %s", exc)
        elif rebuild_cameras and self._depth_cameras is not None:
            try:
                self._depth_cameras.rebuild_from_config()
            except Exception as exc:
                logger.warning("Failed to rebuild DepthCameraManager after peripheral update: %s", exc)

    def list_peripheral_configs(self) -> list[PeripheralConfig]:
        with self._lock:
            return [p.model_copy(deep=True) for p in self._peripherals.values()]

    def snapshot(self) -> HardwareStatusSnapshot:
        """Compute live authoritative HardwareStatusSnapshot fusing config, sensors & calibration."""
        now_m = time.monotonic()
        now_w = time.time()
        sensors = dict(self._robot.read_sensor_health())
        depth_health: dict[str, Any] = {}
        if self._depth_cameras is not None:
            try:
                depth_health = self._depth_cameras.read_sensor_health()
            except Exception as exc:
                logger.debug("Failed to read depth camera sensor health: %s", exc)
        robot_online = self._robot.is_online()
        calib = self._world.calibration

        with self._lock:
            periph_configs = [p.model_copy(deep=True) for p in self._peripherals.values()]
            probe_copy = {k: dict(v) for k, v in self._probe_results.items()}

        peripherals_out: dict[str, PeripheralStatus] = {}
        installed_caps: set[str] = set()
        available_caps: set[str] = set()
        unavailable_caps: dict[str, dict[str, Any]] = {}
        get_cal_fn = getattr(self._world, "get_calibration", None)
        camera_nodes: list[CameraNodeStatus] = []

        for cfg in periph_configs:
            caps = list(cfg.capabilities) if cfg.capabilities else [cfg.peripheral_id]
            cam_has_wrist = False
            cam_has_fixed = False
            cam_has_rgb = False
            cam_has_depth = False
            cam_mount_mode = "eye_in_hand"
            cam_mount_role = "wrist"
            cam_modality = "rgb"

            if cfg.kind == "camera":
                mount = str(cfg.metadata.get("mount") or cfg.metadata.get("mount_mode") or "").strip().lower()
                if mount in ("wrist", "eye_in_hand", "hand") and "wrist_camera" not in caps:
                    caps.append("wrist_camera")
                elif mount in ("fixed", "global", "overhead", "desk", "eye_to_hand") and "fixed_camera" not in caps:
                    caps.append("fixed_camera")
                cam_has_wrist = "wrist_camera" in caps or mount in ("wrist", "eye_in_hand", "hand")
                cam_has_fixed = "fixed_camera" in caps or mount in ("fixed", "global", "overhead", "desk", "eye_to_hand")
                if not cam_has_wrist and not cam_has_fixed:
                    cam_has_wrist = True
                    caps.append("wrist_camera")
                cam_has_depth = "depth_camera" in caps or any(
                    tok in (cfg.driver or "").lower()
                    for tok in ("realsense", "orbbec", "ros2_rgbd", "mujoco_rgbd", "mock_rgbd", "rgbd_camera")
                )
                cam_has_rgb = "rgb_camera" in caps or "camera" in caps or cam_has_depth
                if cam_has_rgb and "rgb_camera" not in caps:
                    caps.append("rgb_camera")
                if cam_has_depth and "depth_camera" not in caps:
                    caps.append("depth_camera")
                # Synthesize per-camera composite mount x modality capabilities (NEVER cross-camera!)
                if cam_has_wrist and cam_has_rgb and "wrist_rgb_camera" not in caps:
                    caps.append("wrist_rgb_camera")
                if cam_has_wrist and cam_has_depth and "wrist_depth_camera" not in caps:
                    caps.append("wrist_depth_camera")
                if cam_has_fixed and cam_has_rgb and "fixed_rgb_camera" not in caps:
                    caps.append("fixed_rgb_camera")
                if cam_has_fixed and cam_has_depth and "fixed_depth_camera" not in caps:
                    caps.append("fixed_depth_camera")

                if cam_has_fixed and not cam_has_wrist:
                    cam_mount_mode = "eye_to_hand"
                    cam_mount_role = "global"
                elif mount in ("observer", "side", "third_person"):
                    cam_mount_mode = "observer"
                    cam_mount_role = "observer"
                else:
                    cam_mount_mode = "eye_in_hand"
                    cam_mount_role = "wrist"
                cam_modality = (
                    "rgbd"
                    if cam_has_depth
                    else ("stereo" if "stereo_camera" in caps else "rgb")
                )

            label = cfg.label or CAPABILITY_LABELS.get(cfg.peripheral_id, cfg.peripheral_id)
            details = dict(cfg.metadata)
            source = "config"
            reason = ""
            status = "online"

            if not cfg.installed:
                status = "not_installed"
                reason = f"当前机械臂未装配{label}"
            else:
                # Reconcile live connected depth camera metadata & capabilities so a streaming
                # RealSense/Orbbec/ROS 2 depth camera is always accurately represented in robot_state.
                if cfg.kind == "camera" and self._depth_cameras is not None:
                    live_adapter = self._depth_cameras.get_source(cfg.peripheral_id)
                    if live_adapter is not None and live_adapter.config.camera_id == cfg.peripheral_id:
                        dev_info = live_adapter.get_device_info()
                        details["depth_driver"] = live_adapter.driver_name
                        details["depth_mount_mode"] = live_adapter.config.mount_mode
                        details["depth_connected"] = bool(live_adapter.is_online())
                        if dev_info.model:
                            details["model"] = dev_info.model
                        if dev_info.serial_number:
                            details["serial_number"] = dev_info.serial_number
                        if live_adapter.is_online():
                            cam_has_depth = True
                            cam_modality = "rgbd"
                            if "depth_camera" not in caps:
                                caps.append("depth_camera")
                            if live_adapter.config.mount_mode == "eye_in_hand":
                                cam_has_wrist = True
                                cam_mount_mode = "eye_in_hand"
                                cam_mount_role = "wrist"
                                for c_add in ("wrist_camera", "wrist_rgb_camera", "wrist_depth_camera"):
                                    if c_add not in caps:
                                        caps.append(c_add)
                            elif live_adapter.config.mount_mode == "eye_to_hand":
                                cam_has_fixed = True
                                cam_mount_mode = "eye_to_hand"
                                cam_mount_role = "global"
                                for c_add in ("fixed_camera", "fixed_rgb_camera", "fixed_depth_camera"):
                                    if c_add not in caps:
                                        caps.append(c_add)

                installed_caps.update(caps)
                # 1. Check live DepthCameraManager health first for managed depth cameras, then RobotAdapter sensor health
                sh = depth_health.get(cfg.peripheral_id)
                if sh is None and cfg.sensor_id:
                    sh = depth_health.get(cfg.sensor_id) or sensors.get(cfg.sensor_id)
                if sh is not None:
                    # On simulation adapters where robot explicitly injected sensor offline, respect robot's offline state
                    robot_sh = sensors.get(cfg.sensor_id) if (self._robot.is_simulation and cfg.sensor_id) else None
                    if robot_sh is not None and robot_sh.status in ("offline", "not_installed") and sh.status == "online":
                        sh = robot_sh
                    source = f"sensor:{sh.sensor_id}"
                    details["fps"] = sh.fps
                    if sh.status == "not_installed":
                        status = "not_installed"
                        reason = sh.error_message or f"{label}未装配"
                    elif sh.status == "offline":
                        status = "offline"
                        reason = sh.error_message or f"{label}当前离线或未连接"
                    elif sh.status == "degraded":
                        status = "degraded"
                        reason = sh.error_message or f"{label}处于降级状态"
                    else:
                        status = "online"
                elif cfg.kind in ("arm", "gripper") and not robot_online:
                    status = "offline"
                    source = "robot_adapter"
                    reason = f"{label}随机械臂控制器离线"

                # 2. Overlay live OS/USB probe result if available (only on non-simulation or explicit probe)
                probe = probe_copy.get(cfg.peripheral_id)
                if probe is not None and status == "online":
                    source = str(probe.get("source") or "live_probe")
                    details.update(probe.get("details") or {})
                    if probe.get("online") is False:
                        status = "offline"
                        reason = str(probe.get("reason") or f"{label}实时探测未发现设备")

                # 3. Per-camera calibration evaluation (strictly bound to this physical camera & mount_mode)
                cam_cal_valid = False
                cam_cal_ver = ""
                cam_cal_src = ""
                cam_cal_mode = ""
                if cfg.kind == "camera":
                    cam_cal = (
                        get_cal_fn(camera_id=cfg.peripheral_id, mount_mode=cam_mount_mode)
                        if callable(get_cal_fn)
                        else calib
                    )
                    # For legacy single combined mock camera declaring both wrist & fixed, accept any valid mode
                    if cam_has_wrist and cam_has_fixed:
                        cam_cal_valid = bool(cam_cal.valid or calib.valid)
                        cam_cal_ver = cam_cal.version if cam_cal.valid else (calib.version if calib.valid else "")
                        cam_cal_src = cam_cal.calibration_source if cam_cal.valid else calib.calibration_source
                        cam_cal_mode = cam_cal.hand_eye_mode or calib.hand_eye_mode or cam_mount_mode
                    else:
                        cam_cal_valid = bool(
                            cam_cal.valid and cam_cal.hand_eye_mode in ("", cam_mount_mode)
                        )
                        cam_cal_ver = cam_cal.version if cam_cal_valid else ""
                        cam_cal_src = cam_cal.calibration_source if cam_cal_valid else ""
                        cam_cal_mode = cam_cal.hand_eye_mode or cam_mount_mode

                    details["mount"] = cam_mount_role
                    details["mount_mode"] = cam_mount_mode
                    details["modality"] = cam_modality
                    details["calibration_valid"] = cam_cal_valid
                    if cam_cal_ver:
                        details["calibration_version"] = cam_cal_ver
                    if status == "online" and not cam_cal_valid:
                        reason = f"摄像头在线，但尚未完成 {cam_mount_mode} 手眼标定"

                    camera_nodes.append(
                        CameraNodeStatus(
                            camera_id=cfg.peripheral_id,
                            label=label,
                            mount=cam_mount_role,
                            mount_mode=cam_mount_mode,
                            modality=cam_modality,
                            driver=str(details.get("depth_driver") or cfg.driver or ""),
                            status=status,
                            calibration_valid=cam_cal_valid,
                            calibration_version=cam_cal_ver,
                            calibration_source=cam_cal_src,
                            hand_eye_mode=cam_cal_mode,
                            has_depth=cam_has_depth,
                            reason=reason,
                        )
                    )

            p_status = PeripheralStatus(
                peripheral_id=cfg.peripheral_id,
                kind=cfg.kind,
                label=label,
                installed=cfg.installed,
                status=status,
                safety_critical=cfg.safety_critical if cfg.installed else False,
                capabilities=caps,
                sensor_id=cfg.sensor_id,
                driver=cfg.driver,
                reason=reason,
                details=details,
                source=source,
                sampled_at=now_m,
            )
            peripherals_out[cfg.peripheral_id] = p_status

            if status in ("online", "degraded"):
                available_caps.update(caps)
            else:
                for cap in caps:
                    # Only mark capability unavailable if no other installed online peripheral provides it
                    if cap not in available_caps:
                        unavailable_caps[cap] = {
                            "status": status,
                            "reason": reason or f"{label}当前不可用 ({status})",
                            "peripheral_id": cfg.peripheral_id,
                            "label": CAPABILITY_LABELS.get(cap, label),
                        }

        # Remove any capability from unavailable_caps if another online peripheral provided it
        for cap in available_caps:
            unavailable_caps.pop(cap, None)

        # Synthesize virtual capability `camera_calibrated`
        any_cam_cal = any(n.status in ("online", "degraded") and n.calibration_valid for n in camera_nodes)
        if "camera" in installed_caps:
            installed_caps.add("camera_calibrated")
            if "camera" in available_caps and (any_cam_cal or calib.valid):
                available_caps.add("camera_calibrated")
            elif "camera" not in available_caps:
                cam_info = unavailable_caps.get("camera") or {}
                unavailable_caps["camera_calibrated"] = {
                    "status": cam_info.get("status", "offline"),
                    "reason": cam_info.get("reason", "摄像头不可用，无法使用视觉坐标标定"),
                    "peripheral_id": cam_info.get("peripheral_id", "camera"),
                    "label": CAPABILITY_LABELS["camera_calibrated"],
                }
            else:
                unavailable_caps["camera_calibrated"] = {
                    "status": "uncalibrated",
                    "reason": "摄像头在线，但相机-机械臂标定无效或尚未完成",
                    "peripheral_id": "camera",
                    "label": CAPABILITY_LABELS["camera_calibrated"],
                }
        else:
            unavailable_caps["camera_calibrated"] = {
                "status": "not_installed",
                "reason": "当前机械臂未装配摄像头，无视觉标定能力",
                "peripheral_id": "camera",
                "label": CAPABILITY_LABELS["camera_calibrated"],
            }

        # Synthesize mount-scoped hand-eye calibration capabilities (`eye_in_hand_calibrated`, `eye_to_hand_calibrated`)
        for cal_cap, cam_cap, mode_expected, mode_label in (
            ("eye_in_hand_calibrated", "wrist_camera", "eye_in_hand", "腕部眼在手上"),
            ("eye_to_hand_calibrated", "fixed_camera", "eye_to_hand", "外部眼在手外"),
        ):
            mode_cal = (
                get_cal_fn(mount_mode=mode_expected)
                if callable(get_cal_fn)
                else calib
            )
            matching_nodes = [
                n for n in camera_nodes
                if n.mount_mode == mode_expected
                or (
                    cam_cap in (peripherals_out.get(n.camera_id).capabilities if peripherals_out.get(n.camera_id) else [])
                )
            ]
            node_cal_ok = any(
                n.status in ("online", "degraded")
                and (
                    (n.calibration_valid and n.hand_eye_mode in ("", mode_expected))
                    or (
                        # Legacy combined mock camera in default.yaml
                        "wrist_camera" in (peripherals_out[n.camera_id].capabilities if n.camera_id in peripherals_out else [])
                        and "fixed_camera" in (peripherals_out[n.camera_id].capabilities if n.camera_id in peripherals_out else [])
                        and mode_cal.valid
                        and mode_cal.hand_eye_mode in ("", mode_expected)
                    )
                )
                for n in matching_nodes
            )
            if cam_cap in installed_caps:
                installed_caps.add(cal_cap)
                if cam_cap not in available_caps:
                    cam_info = unavailable_caps.get(cam_cap) or {}
                    unavailable_caps[cal_cap] = {
                        "status": cam_info.get("status", "offline"),
                        "reason": cam_info.get("reason", f"{mode_label}对应摄像头不可用"),
                        "peripheral_id": cam_info.get("peripheral_id", cam_cap),
                        "label": CAPABILITY_LABELS[cal_cap],
                    }
                elif node_cal_ok or (not matching_nodes and mode_cal.valid and mode_cal.hand_eye_mode in ("", mode_expected)):
                    available_caps.add(cal_cap)
                else:
                    if calib.valid and calib.hand_eye_mode and calib.hand_eye_mode != mode_expected:
                        cal_reason = f"当前仅完成 {calib.hand_eye_mode} 标定，缺少{mode_label}标定"
                    elif mode_cal.valid and mode_cal.hand_eye_mode and mode_cal.hand_eye_mode != mode_expected:
                        cal_reason = f"当前仅完成 {mode_cal.hand_eye_mode} 标定，缺少{mode_label}标定"
                    else:
                        cal_reason = f"摄像头在线，但尚未完成{mode_label}标定"
                    owner_pid = next(
                        (
                            p.peripheral_id
                            for p in peripherals_out.values()
                            if p.installed and cam_cap in p.capabilities
                        ),
                        cam_cap,
                    )
                    unavailable_caps[cal_cap] = {
                        "status": "uncalibrated",
                        "reason": cal_reason,
                        "peripheral_id": owner_pid,
                        "label": CAPABILITY_LABELS[cal_cap],
                    }
            else:
                unavailable_caps[cal_cap] = {
                    "status": "not_installed",
                    "reason": f"当前机械臂未装配{mode_label}摄像头",
                    "peripheral_id": cam_cap,
                    "label": CAPABILITY_LABELS[cal_cap],
                }

        # Synthesize strict per-camera depth & plane calibration composite capabilities (ZERO cross-camera spoofing!)
        depth_nodes = [n for n in camera_nodes if n.has_depth]
        online_depth_nodes = [n for n in depth_nodes if n.status in ("online", "degraded")]

        for cap_name, pred_mount, parent_depth_cap, mode_lbl in (
            ("wrist_depth_calibrated", "eye_in_hand", "wrist_depth_camera", "腕部深度相机眼在手上"),
            ("fixed_depth_calibrated", "eye_to_hand", "fixed_depth_camera", "全局深度相机眼在手外"),
        ):
            scoped_nodes = [
                n for n in depth_nodes
                if n.mount_mode == pred_mount
                or parent_depth_cap in (peripherals_out[n.camera_id].capabilities if n.camera_id in peripherals_out else [])
            ]
            if scoped_nodes:
                installed_caps.add(cap_name)
                online_scoped = [n for n in scoped_nodes if n.status in ("online", "degraded")]
                if not online_scoped:
                    unavailable_caps[cap_name] = {
                        "status": "offline",
                        "reason": f"{mode_lbl}对应深度相机当前离线",
                        "peripheral_id": scoped_nodes[0].camera_id,
                        "label": CAPABILITY_LABELS[cap_name],
                    }
                elif any(n.calibration_valid and n.hand_eye_mode in ("", pred_mount) for n in online_scoped):
                    available_caps.add(cap_name)
                else:
                    unavailable_caps[cap_name] = {
                        "status": "uncalibrated",
                        "reason": f"{online_scoped[0].label}在线，但尚未完成{mode_lbl}标定",
                        "peripheral_id": online_scoped[0].camera_id,
                        "label": CAPABILITY_LABELS[cap_name],
                    }
            else:
                unavailable_caps[cap_name] = {
                    "status": "not_installed",
                    "reason": f"当前未装配{mode_lbl}摄像头",
                    "peripheral_id": parent_depth_cap,
                    "label": CAPABILITY_LABELS[cap_name],
                }

        # `depth_camera_calibrated`: TRUE iff at least ONE online depth camera has valid matching calibration!
        if depth_nodes:
            installed_caps.add("depth_camera_calibrated")
            if not online_depth_nodes:
                unavailable_caps["depth_camera_calibrated"] = {
                    "status": "offline",
                    "reason": "已装配的深度相机当前离线",
                    "peripheral_id": depth_nodes[0].camera_id,
                    "label": CAPABILITY_LABELS["depth_camera_calibrated"],
                }
            elif any(n.calibration_valid for n in online_depth_nodes):
                available_caps.add("depth_camera_calibrated")
            else:
                modes_needed = " / ".join(sorted({n.mount_mode for n in online_depth_nodes}))
                if calib.valid and calib.hand_eye_mode and calib.hand_eye_mode not in {n.mount_mode for n in online_depth_nodes}:
                    d_reason = f"当前仅完成 {calib.hand_eye_mode} 标定，深度相机缺少 {modes_needed} 标定"
                else:
                    d_reason = f"深度相机（{online_depth_nodes[0].label}）在线，但尚未完成 {modes_needed} 手眼标定"
                unavailable_caps["depth_camera_calibrated"] = {
                    "status": "uncalibrated",
                    "reason": d_reason,
                    "peripheral_id": online_depth_nodes[0].camera_id,
                    "label": CAPABILITY_LABELS["depth_camera_calibrated"],
                }
        else:
            unavailable_caps["depth_camera_calibrated"] = {
                "status": "not_installed",
                "reason": "当前未装配深度相机，无法执行 RGB-D 3D 定位与抓放",
                "peripheral_id": "depth_camera",
                "label": CAPABILITY_LABELS["depth_camera_calibrated"],
            }

        # `rgb_plane_calibrated`: TRUE iff at least ONE online camera has valid calibration for ray-plane projection
        if camera_nodes:
            installed_caps.add("rgb_plane_calibrated")
            online_cams = [n for n in camera_nodes if n.status in ("online", "degraded")]
            if not online_cams:
                unavailable_caps["rgb_plane_calibrated"] = {
                    "status": "offline",
                    "reason": "摄像头当前离线，无法执行单目桌面平面投影定位",
                    "peripheral_id": camera_nodes[0].camera_id,
                    "label": CAPABILITY_LABELS["rgb_plane_calibrated"],
                }
            elif any(n.calibration_valid for n in online_cams):
                available_caps.add("rgb_plane_calibrated")
            else:
                unavailable_caps["rgb_plane_calibrated"] = {
                    "status": "uncalibrated",
                    "reason": "摄像头在线，但尚未完成任何一路手眼标定（单目桌面平面投影需至少标定一路相机）",
                    "peripheral_id": online_cams[0].camera_id,
                    "label": CAPABILITY_LABELS["rgb_plane_calibrated"],
                }
        else:
            unavailable_caps["rgb_plane_calibrated"] = {
                "status": "not_installed",
                "reason": "当前未装配摄像头，无法执行平面投影定位",
                "peripheral_id": "camera",
                "label": CAPABILITY_LABELS["rgb_plane_calibrated"],
            }

        topology = self._build_camera_topology(camera_nodes, available_caps)

        installed_sorted = sorted(installed_caps)
        available_sorted = sorted(available_caps)

        installed_labels = [
            f"{p.label}({p.status})" for p in peripherals_out.values() if p.installed
        ]
        missing_labels = [
            p.label for p in peripherals_out.values() if not p.installed
        ]
        summary = f"已装配外设：{('、'.join(installed_labels) if installed_labels else '无')}。"
        if missing_labels:
            summary += f" 未装配外设：{'、'.join(missing_labels)}。"
        if topology.summary_text:
            summary += f" 相机拓扑：{topology.summary_text}"

        return HardwareStatusSnapshot(
            hardware_model=self._config.hardware.model_name,
            adapter=self._robot.adapter_name,
            is_simulation=self._robot.is_simulation,
            calibration_valid=calib.valid or any_cam_cal,
            calibration_version=calib.version,
            installed_capabilities=installed_sorted,
            available_capabilities=available_sorted,
            unavailable_capabilities=unavailable_caps,
            peripherals=peripherals_out,
            camera_topology=topology,
            summary_text=summary,
            captured_at=now_m,
            wall_time=now_w,
        )

    def _build_camera_topology(
        self,
        nodes: list[CameraNodeStatus],
        available_caps: set[str],
    ) -> CameraTopologySnapshot:
        """Classify active camera topology, default role routing, and structured task feasibility."""
        wrist_nodes = [n for n in nodes if n.mount == "wrist"]
        global_nodes = [n for n in nodes if n.mount == "global"]

        wrist_has_depth = any(n.has_depth for n in wrist_nodes)
        global_has_depth = any(n.has_depth for n in global_nodes)

        if not nodes:
            topo_id = "no_camera"
        elif wrist_nodes and global_nodes:
            if wrist_has_depth and global_has_depth:
                topo_id = "dual_rgbd"
            elif wrist_has_depth and not global_has_depth:
                topo_id = "wrist_rgbd_plus_global_rgb"
            elif not wrist_has_depth and global_has_depth:
                topo_id = "wrist_rgb_plus_global_rgbd"
            else:
                topo_id = "wrist_rgb_plus_global_rgb"
        elif wrist_nodes and not global_nodes:
            topo_id = "wrist_rgbd_only" if wrist_has_depth else "wrist_rgb_only"
        elif global_nodes and not wrist_nodes:
            topo_id = "global_rgbd_only" if global_has_depth else "global_rgb_only"
        else:
            topo_id = "custom"

        def _pick(cands: list[CameraNodeStatus], *, need_cal: bool = False) -> CameraNodeStatus | None:
            filtered = [c for c in cands if c.status in ("online", "degraded")]
            if need_cal:
                filtered = [c for c in filtered if c.calibration_valid]
            return filtered[0] if filtered else None

        online_global = _pick(global_nodes)
        online_wrist = _pick(wrist_nodes)
        cal_global_depth = _pick([n for n in global_nodes if n.has_depth], need_cal=True)
        cal_wrist_depth = _pick([n for n in wrist_nodes if n.has_depth], need_cal=True)
        any_depth = _pick([n for n in nodes if n.has_depth])
        cal_global_any = _pick(global_nodes, need_cal=True)
        cal_wrist_any = _pick(wrist_nodes, need_cal=True)

        pref_mount = str(getattr(self._config.grasp.rgbd, "preferred_mount", "auto") or "auto").strip().lower()
        if pref_mount == "eye_in_hand":
            primary_depth = cal_wrist_depth or cal_global_depth
        else:
            primary_depth = cal_global_depth or cal_wrist_depth
        refine_depth = (
            cal_wrist_depth
            if (
                primary_depth is not None
                and primary_depth.mount_mode == "eye_to_hand"
                and cal_wrist_depth is not None
                and cal_wrist_depth.camera_id != primary_depth.camera_id
                and bool(getattr(self._config.grasp.rgbd, "dual_rgbd_wrist_refine", True))
            )
            else None
        )

        routing: dict[str, str | None] = {
            "inspect": (online_global or online_wrist).camera_id if (online_global or online_wrist) else None,
            "detect": (online_global or online_wrist).camera_id if (online_global or online_wrist) else None,
            "track": online_wrist.camera_id if online_wrist else None,
            "grasp_rgb": online_wrist.camera_id if online_wrist else None,
            "localize_rgbd": primary_depth.camera_id if primary_depth else None,
            "grasp_depth": primary_depth.camera_id if primary_depth else None,
            "grasp_depth_refine": refine_depth.camera_id if refine_depth else None,
            "localize_plane": (cal_global_any or cal_wrist_any).camera_id if (cal_global_any or cal_wrist_any) else None,
            "triangulate_rgb": (
                cal_global_any.camera_id
                if (cal_global_any is not None and cal_wrist_any is not None)
                else (cal_wrist_any.camera_id if cal_wrist_any is not None else None)
            ),
        }

        has_arm_grip = "arm" in available_caps and "gripper" in available_caps
        tasks: dict[str, TaskCapabilityStatus] = {}

        # 1. Global panoramic overview (zero arm motion)
        if online_global is not None:
            tasks["global_overview"] = TaskCapabilityStatus(
                status="available",
                reason="全局摄像头在线，无需摆姿即可巡检全桌与放置后全景验收。",
                preferred_camera_id=online_global.camera_id,
            )
        elif online_wrist is not None:
            tasks["global_overview"] = TaskCapabilityStatus(
                status="unsupported",
                reason="未装配全局摄像头；巡检桌面需先将机械臂摆姿至 look_desk/look_forward 后使用腕部镜头。",
                preferred_camera_id=online_wrist.camera_id,
            )
        else:
            tasks["global_overview"] = TaskCapabilityStatus(status="unsupported", reason="未装配摄像头。")

        # 2. Eye-in-hand visual tracking
        if online_wrist is not None and "arm" in available_caps:
            tasks["visual_tracking"] = TaskCapabilityStatus(
                status="available",
                reason="腕部摄像头在线，支持人脸/物体 NanoTrack + 100Hz IBVS 实时跟拍。",
                preferred_camera_id=online_wrist.camera_id,
            )
        else:
            tasks["visual_tracking"] = TaskCapabilityStatus(
                status="unsupported",
                reason="眼在手上跟拍需要腕部摄像头（仅全局固定相机不可用于 IBVS 跟拍）。",
            )

        # 3. Calibrated wrist RGB multi-view / active-stereo single-object grasp
        if cal_wrist_any is not None and has_arm_grip:
            tasks["grasp_single_rgb"] = TaskCapabilityStatus(
                status="available",
                reason="腕部 RGB 摄像头已完成 eye_in_hand 手眼标定，支持多视角主动双目测距抓取并保持夹持。",
                preferred_camera_id=cal_wrist_any.camera_id,
            )
        elif online_wrist is not None and has_arm_grip:
            tasks["grasp_single_rgb"] = TaskCapabilityStatus(
                status="needs_calibration",
                reason="腕部摄像头在线，但尚未完成 eye_in_hand 手眼标定，需标定后方可启用腕部 RGB 几何抓取。",
                preferred_camera_id=online_wrist.camera_id,
            )
        else:
            tasks["grasp_single_rgb"] = TaskCapabilityStatus(
                status="unsupported",
                reason="腕部 RGB 几何抓取需要腕部摄像头与夹爪。",
            )

        # 4. Metric RGB-D 3D localization & 3D pick-and-place
        if primary_depth is not None and has_arm_grip:
            if refine_depth is not None:
                r_txt = (
                    f"双 RGB-D 粗精协同就绪：全局深度（{primary_depth.camera_id}）3D 粗定位 + "
                    f"腕部深度（{refine_depth.camera_id}）悬停亚毫米精修。"
                )
            else:
                r_txt = f"深度相机（{primary_depth.camera_id}, {primary_depth.mount_mode}）已完成标定，支持精准 3D 抓取、叠放与插孔。"
            tasks["pick_and_place_3d"] = TaskCapabilityStatus(
                status="available",
                reason=r_txt,
                preferred_camera_id=primary_depth.camera_id,
                refine_camera_id=refine_depth.camera_id if refine_depth else None,
            )
        elif any_depth is not None:
            tasks["pick_and_place_3d"] = TaskCapabilityStatus(
                status="needs_calibration",
                reason=f"深度相机（{any_depth.camera_id}）在线，但尚未完成 {any_depth.mount_mode} 手眼标定。",
                preferred_camera_id=any_depth.camera_id,
            )
        else:
            if cal_global_any is not None and cal_wrist_any is not None and has_arm_grip:
                p3d_reason = (
                    "当前无 RGB-D 深度相机，不支持基于点云的 RGB-D 精密插孔（vision_localize_rgbd 与 insert_vertical 不可用）；"
                    "但全局与腕部双 RGB 均已标定，可通过 rgb_3d_triangulation（vision_triangulate_rgb + grasp_object + place_object）"
                    "双视角测量未知物体高度并完成 3D 顶面叠放。"
                )
            elif cal_wrist_any is not None and has_arm_grip:
                p3d_reason = (
                    "当前无 RGB-D 深度相机，不支持基于点云的 RGB-D 精密插孔（vision_localize_rgbd 与 insert_vertical 不可用）；"
                    "但腕部 RGB 已完成 eye_in_hand 标定，可通过 rgb_3d_triangulation（单腕部多视角拍照 + vision_triangulate_rgb）"
                    "测量目标高度并配合 grasp_object + place_object 完成 3D 顶面叠放。"
                )
            else:
                p3d_reason = "当前无已标定深度相机，且尚未完成腕部 RGB 手眼标定，不支持测量未知物体高度的 3D 顶面叠放或精密插孔。"
            tasks["pick_and_place_3d"] = TaskCapabilityStatus(
                status="unsupported",
                reason=p3d_reason,
            )

        # 4.2 Complex 6-DoF oblique/side grasping & tilted/coaxial placement (strictly RGB-D calibrated topologies!)
        if primary_depth is not None and has_arm_grip:
            if refine_depth is not None:
                r6d_txt = (
                    f"双 RGB-D 6-DoF 顶配就绪（推荐标杆）：全局深度（{primary_depth.camera_id}）全局避障与放点法向感知 + "
                    f"腕部深度（{refine_depth.camera_id}）局部精修，完整支持斜抓/侧抓、斜面贴合与斜插孔。"
                )
            elif topo_id == "wrist_rgbd_plus_global_rgb":
                r6d_txt = (
                    f"腕部 RGB-D（{primary_depth.camera_id}）+ 全局 RGB 6-DoF 高性价比组合就绪："
                    "全局全景避障引导 + 腕部近距 6-DoF 斜抓/侧抓与可选多视角补点融合。"
                )
            else:
                r6d_txt = (
                    f"已标定深度相机（{primary_depth.camera_id}, {primary_depth.mount_mode}）支持 6-DoF 斜抓/侧抓、"
                    "斜面放置（align_surface）、斜插孔（insert_along_axis）与避障侧放（side_place）。"
                )
            tasks["grasp_place_6dof"] = TaskCapabilityStatus(
                status="available",
                reason=r6d_txt,
                preferred_camera_id=primary_depth.camera_id,
                refine_camera_id=refine_depth.camera_id if refine_depth else None,
            )
        elif any_depth is not None:
            tasks["grasp_place_6dof"] = TaskCapabilityStatus(
                status="needs_calibration",
                reason=f"深度相机（{any_depth.camera_id}）在线，完成 {any_depth.mount_mode} 手眼标定后即可启用复杂 6-DoF 斜抓斜放。",
                preferred_camera_id=any_depth.camera_id,
            )
        else:
            tasks["grasp_place_6dof"] = TaskCapabilityStatus(
                status="unsupported",
                reason=(
                    "复杂 6-DoF 斜抓/侧抓与斜面/斜孔放置需要稠密 3D 点云防撞与法向估计，仅支持已标定 RGB-D 拓扑"
                    "（推荐双 RGB-D 或腕部 RGB-D + 全局 RGB）；当前无深度相机，请使用常规垂直抓放或示教地标。"
                ),
            )

        # 4.5 Calibrated RGB multi-view 3D triangulation & top-surface stacking (dual-RGB or wrist-only multi-pose)
        if cal_global_any is not None and cal_wrist_any is not None and has_arm_grip:
            tasks["rgb_3d_triangulation"] = TaskCapabilityStatus(
                status="available",
                reason=(
                    f"全局相机（{cal_global_any.camera_id}/eye_to_hand）与腕部相机（{cal_wrist_any.camera_id}/eye_in_hand）"
                    "均已完成手眼标定，支持调用 vision_triangulate_rgb 双视角（或多视角）三角测量未知物体 3D 顶面高度，"
                    "并配合 grasp_object 与 place_object 完成桌面物体 3D 顶面叠放（若有已标定深度相机仍优先用 pick_and_place_3d）。"
                ),
                preferred_camera_id=cal_global_any.camera_id,
                refine_camera_id=cal_wrist_any.camera_id,
            )
        elif cal_wrist_any is not None and has_arm_grip:
            tasks["rgb_3d_triangulation"] = TaskCapabilityStatus(
                status="available",
                reason=(
                    f"腕部相机（{cal_wrist_any.camera_id}/eye_in_hand）已完成手眼标定，支持单腕部多视角主动三角测高："
                    "在 2 个以上不同机械臂位姿（平移/环绕 8–15cm）各调用 camera_capture(camera='wrist')，"
                    "再传 views 给 vision_triangulate_rgb 求解 3D 顶面高度并配合 grasp_object + place_object 完成叠放。"
                ),
                preferred_camera_id=cal_wrist_any.camera_id,
            )
        elif online_wrist is not None and has_arm_grip:
            tasks["rgb_3d_triangulation"] = TaskCapabilityStatus(
                status="needs_calibration",
                reason=(
                    f"腕部相机（{online_wrist.camera_id}）在线，但尚未完成 eye_in_hand 手眼标定；"
                    "完成腕部标定（或全局 eye_to_hand + 腕部 eye_in_hand 双标定）后方可启用 vision_triangulate_rgb 三角测高叠放。"
                ),
                preferred_camera_id=online_wrist.camera_id,
            )
        else:
            tasks["rgb_3d_triangulation"] = TaskCapabilityStatus(
                status="unsupported",
                reason="RGB 多视角三角测高需要可移动的已标定腕部相机（仅固定全局相机基线为零无法测高，仅支持已知桌面高度的平面投影）。",
            )

        # 5. Depth-free placement to desk zone / landmark
        if has_arm_grip:
            tasks["place_zone_or_landmark"] = TaskCapabilityStatus(
                status="available",
                reason="支持使用 place_object 将夹持物体放到预定义桌面分区、示教地标或桌面平面坐标。",
            )
        else:
            tasks["place_zone_or_landmark"] = TaskCapabilityStatus(
                status="unsupported",
                reason="缺少机械臂或夹爪。",
            )

        # 6. Monocular ray-plane projection (known table z) & Macro-to-Micro guidance
        if cal_global_any is not None or cal_wrist_any is not None:
            plane_cam = cal_global_any or cal_wrist_any
            assert plane_cam is not None
            tasks["mono_table_plane_projection"] = TaskCapabilityStatus(
                status="available",
                reason=(
                    f"相机（{plane_cam.camera_id}, {plane_cam.mount_mode}）已标定，支持基于已知桌面高度的"
                    "单目平面 2D→3D 粗定位与腕部导引（z 为平面假设）。"
                ),
                preferred_camera_id=plane_cam.camera_id,
            )
        elif nodes:
            pref_plane = online_global or online_wrist or nodes[0]
            tasks["mono_table_plane_projection"] = TaskCapabilityStatus(
                status="needs_calibration",
                reason=f"完成 {pref_plane.camera_id} ({pref_plane.mount_mode}) 手眼标定后即可启用桌面平面投影定位。",
                preferred_camera_id=pref_plane.camera_id,
            )
        else:
            tasks["mono_table_plane_projection"] = TaskCapabilityStatus(
                status="unsupported",
                reason="未装配摄像头。",
            )

        topo_label = TOPOLOGY_LABELS.get(topo_id, topo_id)
        cam_bits = [
            f"{n.camera_id}({n.mount}/{n.modality}/{'已标定' if n.calibration_valid else '未标定'})"
            for n in nodes
        ]
        summary_text = f"{topo_label}" + (f" [{', '.join(cam_bits)}]" if cam_bits else "")
        return CameraTopologySnapshot(
            topology_id=topo_id,
            topology_label=topo_label,
            cameras=nodes,
            routing_defaults=routing,
            task_capabilities=tasks,
            summary_text=summary_text,
        )

    def refresh_world_snapshot(self) -> HardwareStatusSnapshot:
        """Compute live snapshot and write it into WorldStateStore."""
        snap = self.snapshot()
        self._world.update_hardware_profile(snap)
        return snap

    def evaluate_requirements(
        self,
        required_hardware: list[str],
        snap: HardwareStatusSnapshot | None = None,
    ) -> HardwareRequirementCheck:
        """Evaluate whether all `required_hardware` capabilities are currently satisfied."""
        if not required_hardware:
            return HardwareRequirementCheck(satisfied=True)

        cur = snap or self.snapshot()
        avail = set(cur.available_capabilities)
        missing: list[str] = []
        not_installed: list[str] = []
        offline: list[str] = []
        uncalibrated: list[str] = []
        reasons: list[str] = []
        details: dict[str, dict[str, Any]] = {}

        for raw_cap in required_hardware:
            cap = str(raw_cap).strip()
            if not cap or cap in avail:
                continue
            missing.append(cap)
            info = cur.unavailable_capabilities.get(cap)
            if info is None:
                # Unknown custom capability not provided by any installed peripheral -> not_installed
                lbl = CAPABILITY_LABELS.get(cap, cap)
                info = {
                    "status": "not_installed",
                    "reason": f"当前机械臂未装配提供 '{cap}'（{lbl}）能力的外设",
                    "peripheral_id": cap,
                    "label": lbl,
                }
            st = str(info.get("status") or "not_installed")
            reason = str(info.get("reason") or f"缺少硬件能力 '{cap}' ({st})")
            details[cap] = dict(info)
            if st == "not_installed":
                not_installed.append(cap)
            elif st == "uncalibrated":
                uncalibrated.append(cap)
            else:
                offline.append(cap)
            reasons.append(f"{reason} [{cap}: {st}]")

        return HardwareRequirementCheck(
            satisfied=len(missing) == 0,
            has_not_installed=len(not_installed) > 0,
            has_offline_or_degraded=len(offline) > 0,
            has_uncalibrated_only=bool(uncalibrated) and not not_installed and not offline,
            missing_capabilities=missing,
            not_installed_capabilities=not_installed,
            offline_capabilities=offline,
            uncalibrated_capabilities=uncalibrated,
            reasons=reasons,
            details=details,
        )

    def _notify_changed(self, action: str, peripheral_ids: list[str]) -> HardwareStatusSnapshot:
        rebuild_cams = action in ("toggle_installed", "batch_update", "removed", "reset", "camera_preset")
        self._sync_to_robot(rebuild_cameras=rebuild_cams)
        snap = self.refresh_world_snapshot()
        self._event_bus.publish_threadsafe(
            "runtime.hardware_profile_changed",
            {
                "action": action,
                "peripheral_ids": peripheral_ids,
                "installed_capabilities": snap.installed_capabilities,
                "available_capabilities": snap.available_capabilities,
                "camera_topology": snap.camera_topology.model_dump() if snap.camera_topology else None,
            },
            source="hardware_profile",
            priority=65,
        )
        self._event_bus.publish_threadsafe(
            "runtime.tools_changed",
            {"action": "hardware_profile_changed", "peripheral_ids": peripheral_ids},
            source="hardware_profile",
            priority=60,
        )
        return snap

    def apply_camera_topology_preset(self, preset_id: str) -> HardwareStatusSnapshot:
        """Apply one of the standard multi-camera topology presets and rebuild camera sources."""
        pid = (preset_id or "").strip().lower()
        preset = next((p for p in CAMERA_TOPOLOGY_PRESETS if p["preset_id"] == pid), None)
        if preset is None:
            valid = ", ".join(p["preset_id"] for p in CAMERA_TOPOLOGY_PRESETS)
            raise ValueError(f"Unknown camera topology preset '{preset_id}'. Valid: {valid}")

        is_sim = bool(self._robot.is_simulation)
        is_mujoco = self._robot.adapter_name.startswith("mujoco_")
        used_usb_devs: set[int] = set()

        from rebot_agent.hardware.cameras.sources import (
            is_depth_camera_v4l2_node,
            pick_default_usb_camera_device,
        )

        def _cam_cfg(
            cam_id: str,
            mount: str,
            spec: dict[str, Any],
            default_usb_dev: int,
        ) -> PeripheralConfig:
            installed = bool(spec["installed"])
            modality = str(spec["modality"])
            is_depth = modality == "rgbd"
            if is_sim:
                driver = spec["driver_sim"] if is_mujoco else ("mock_rgbd" if is_depth else "mock_rgb")
            else:
                driver = spec["driver_hw"]
            mount_cap = "wrist_camera" if mount == "wrist" else "fixed_camera"
            caps = ["camera", "rgb_camera", mount_cap]
            if is_depth:
                caps.append("depth_camera")
            label = (
                f"腕部 {'RGB-D 深度' if is_depth else 'RGB '}摄像头"
                if mount == "wrist"
                else f"全局固定 {'RGB-D 深度' if is_depth else 'RGB '}摄像头"
            )
            with self._lock:
                prev = self._peripherals.get(cam_id)
            prev_meta = dict(prev.metadata) if prev is not None else {}
            meta = {
                **prev_meta,
                "mount": mount,
                "camera_name": "wrist_rgb" if mount == "wrist" else "overhead_rgb",
                "width": int(prev_meta.get("width", 640)),
                "height": int(prev_meta.get("height", 480)),
                "fps": int(prev_meta.get("fps", 30)),
            }
            if is_depth:
                meta["min_depth_m"] = float(prev_meta.get("min_depth_m", 0.06 if mount == "wrist" else 0.15))
                meta["max_depth_m"] = float(prev_meta.get("max_depth_m", 0.60 if mount == "wrist" else 2.00))
            elif not is_sim and installed:
                raw_prev = meta.get("device")
                need_pick = raw_prev is None or str(raw_prev).strip() == ""
                if not need_pick:
                    try:
                        prev_idx = int(raw_prev)
                        is_d_node, _ = is_depth_camera_v4l2_node(prev_idx)
                        if is_d_node or prev_idx in used_usb_devs:
                            need_pick = True
                        else:
                            used_usb_devs.add(prev_idx)
                    except (TypeError, ValueError):
                        need_pick = True
                if need_pick:
                    chosen = pick_default_usb_camera_device(exclude=used_usb_devs, fallback=default_usb_dev)
                    meta["device"] = chosen
                    used_usb_devs.add(chosen)
            return PeripheralConfig(
                peripheral_id=cam_id,
                kind="camera",
                label=label,
                installed=installed,
                safety_critical=False,
                capabilities=caps,
                sensor_id="rgbd_camera" if mount == "wrist" else "desk_rgbd_camera",
                driver=driver,
                auto_probe=(not is_sim and installed),
                metadata=meta,
            )

        wrist_cfg = _cam_cfg("camera", "wrist", preset["wrist"], default_usb_dev=0)
        global_cfg = _cam_cfg("desk_rgbd_camera", "fixed", preset["global"], default_usb_dev=2)

        with self._lock:
            self._peripherals["camera"] = wrist_cfg
            self._peripherals["desk_rgbd_camera"] = global_cfg
            self._probe_results.pop("camera", None)
            self._probe_results.pop("desk_rgbd_camera", None)
        self._sync_grasp_overrides_from_cameras()
        self._persist()
        return self._notify_changed("camera_preset", ["camera", "desk_rgbd_camera"])

    def set_peripheral_installed(
        self,
        peripheral_id: str,
        installed: bool,
        *,
        safety_critical: bool | None = None,
    ) -> HardwareStatusSnapshot:
        """Toggle whether a declared peripheral is physically installed on this robot."""
        pid = peripheral_id.strip()
        with self._lock:
            existing = self._peripherals.get(pid)
            if existing is None:
                raise KeyError(f"Unknown peripheral '{pid}'.")
            updates: dict[str, Any] = {"installed": bool(installed)}
            if safety_critical is not None:
                updates["safety_critical"] = bool(safety_critical)
            self._peripherals[pid] = existing.model_copy(update=updates)
            self._probe_results.pop(pid, None)
        self._persist()
        return self._notify_changed("toggle_installed", [pid])

    def update_peripherals(
        self,
        updates: list[dict[str, Any]],
        *,
        replace_all: bool = False,
        sync_grasp_overrides: bool = False,
    ) -> HardwareStatusSnapshot:
        """Batch update or upsert peripherals and persist to data/hardware_profile_custom.yaml."""
        touched: list[str] = []
        with self._lock:
            if replace_all:
                self._peripherals.clear()
            for item in updates:
                pid = str(item.get("peripheral_id") or "").strip()
                if not pid:
                    raise ValueError("peripheral_id is required.")
                existing = self._peripherals.get(pid)
                if existing is not None:
                    merged = {**existing.model_dump(), **{k: v for k, v in item.items() if v is not None}}
                    cfg = PeripheralConfig.model_validate(merged)
                else:
                    cfg = PeripheralConfig.model_validate(item)
                if not cfg.capabilities:
                    cfg = cfg.model_copy(update={"capabilities": [cfg.peripheral_id]})
                self._peripherals[pid] = cfg
                self._probe_results.pop(pid, None)
                touched.append(pid)
        if sync_grasp_overrides:
            self._sync_grasp_overrides_from_cameras()
        self._persist()
        return self._notify_changed("batch_update", touched)

    def remove_peripheral(self, peripheral_id: str) -> HardwareStatusSnapshot:
        """Remove a custom peripheral (core 'arm' cannot be deleted)."""
        pid = peripheral_id.strip()
        if pid == "arm":
            raise ValueError("Core peripheral 'arm' cannot be removed.")
        with self._lock:
            if pid not in self._peripherals:
                raise KeyError(f"Unknown peripheral '{pid}'.")
            self._peripherals.pop(pid, None)
            self._probe_results.pop(pid, None)
        self._persist()
        return self._notify_changed("removed", [pid])

    def reset_to_default(self) -> HardwareStatusSnapshot:
        """Reset peripheral inventory to factory config defaults and delete custom override file."""
        with self._lock:
            self._peripherals = {
                p.peripheral_id: p.model_copy(deep=True) for p in self._factory_peripherals
            }
            self._grasp_overrides = {}
            self._config.grasp = self._factory_grasp.model_copy(deep=True)
            self._probe_results.clear()
        if self._custom_file.exists():
            self._custom_file.unlink(missing_ok=True)
        return self._notify_changed("reset", list(self._peripherals.keys()))

    def detect_camera_conflicts(self) -> list[dict[str, Any]]:
        """Detect USB device-index or dual depth-camera serial-number conflicts."""
        with self._lock:
            periphs = [p.model_copy(deep=True) for p in self._peripherals.values()]
        return detect_camera_device_conflicts(periphs, is_simulation=bool(self._robot.is_simulation))

    def report_peripheral_status(
        self,
        peripheral_id: str,
        *,
        online: bool,
        source: str = "runtime_signal",
        reason: str = "",
        details: dict[str, Any] | None = None,
    ) -> HardwareStatusSnapshot | None:
        """Sync live runtime health signal (e.g., successful ReSpeaker DoA read) into probe state.

        Skips emitting change events when the peripheral is uninstalled or its online status is unchanged.
        """
        pid = peripheral_id.strip()
        now_m = time.monotonic()
        with self._lock:
            cfg = self._peripherals.get(pid)
            if cfg is None or not cfg.installed:
                return None
            prev = self._probe_results.get(pid)
            prev_online = bool(prev.get("online")) if prev is not None and "online" in prev else True
            target_online = bool(online)
            self._probe_results[pid] = {
                "online": target_online,
                "source": source,
                "reason": "" if target_online else (reason or f"{cfg.label or pid}当前离线"),
                "details": dict(details or {}),
                "probed_at": now_m,
            }
            changed = prev_online != target_online
        if changed:
            return self._notify_changed("runtime_signal", [pid])
        return self.refresh_world_snapshot()

    def probe_peripherals(
        self,
        *,
        camera_manager: Any | None = None,
        voice_config: Any | None = None,
    ) -> dict[str, Any]:
        """Actively probe local OS/USB peripherals (cameras & ReSpeaker DoA) without affecting mock mode."""
        results: dict[str, Any] = {}
        now_m = time.monotonic()

        with self._lock:
            periphs = [p.model_copy(deep=True) for p in self._peripherals.values()]

        for p in periphs:
            if not p.installed:
                results[p.peripheral_id] = {"status": "not_installed", "probed": False}
                continue

            if p.kind == "camera":
                if self._robot.is_simulation:
                    results[p.peripheral_id] = {
                        "status": "online",
                        "probed": True,
                        "source": "simulation_camera",
                        "details": {"mode": "simulation"},
                    }
                    continue

                is_depth_periph = "depth_camera" in (p.capabilities or []) or any(
                    tok in (p.driver or "").lower() for tok in ("realsense", "orbbec", "ros2_rgbd")
                )
                if is_depth_periph and self._depth_cameras is not None:
                    drv_filter = p.driver if self._depth_cameras.registry.supports_driver(p.driver) else None
                    depth_devs = self._depth_cameras.discover_devices(driver_filter=drv_filter)
                    adapter = self._depth_cameras.get_source(p.peripheral_id)
                    adapter_online = bool(adapter is not None and adapter.is_online())
                    sdk_missing = bool(depth_devs and not any(d.sdk_available for d in depth_devs))
                    online = adapter_online or any(d.sdk_available for d in depth_devs)
                    reason = ""
                    if not online:
                        if sdk_missing:
                            reason = f"已探测到深度相机 {depth_devs[0].model}，但未安装对应 SDK（请执行 uv sync --extra realsense）。"
                        else:
                            reason = f"未探测到可用的深度相机设备（driver={p.driver or 'depth'}）。"
                    probe_info = {
                        "online": online,
                        "source": "depth_camera_probe",
                        "reason": reason,
                        "details": {
                            "detected_depth_cameras": len(depth_devs),
                            "models": [d.model for d in depth_devs],
                            "serials": [d.serial_number for d in depth_devs if d.serial_number],
                            "sdk_available": not sdk_missing,
                        },
                        "probed_at": now_m,
                    }
                    with self._lock:
                        self._probe_results[p.peripheral_id] = probe_info
                    results[p.peripheral_id] = probe_info
                    continue

                devices: list[dict[str, Any]] = []
                if camera_manager is not None and hasattr(camera_manager, "discover_devices"):
                    try:
                        devices = list(camera_manager.discover_devices())
                    except Exception as exc:
                        logger.warning("Camera probe failed: %s", exc)
                else:
                    try:
                        from rebot_agent.calibration.camera import list_usb_video_devices

                        devices = list_usb_video_devices()
                    except Exception as exc:
                        logger.warning("Fallback USB camera probe failed: %s", exc)
                capture_devices = [
                    d for d in devices if d.get("is_capture", True) and not d.get("is_depth_camera", False)
                ]
                raw_dev = p.metadata.get("device", p.metadata.get("left_device"))
                if raw_dev is not None and str(raw_dev).strip() != "":
                    target_idx = int(raw_dev)
                    depth_hit = [
                        d for d in devices if int(d.get("index", -1)) == target_idx and d.get("is_depth_camera", False)
                    ]
                    if depth_hit:
                        online = False
                        usb_reason = (
                            f"/dev/video{target_idx} ({depth_hit[0].get('name', 'Depth Camera')}) "
                            "是深度相机专用节点，请在硬件页改选普通 USB 摄像头设备号"
                        )
                    else:
                        matched = [d for d in capture_devices if int(d.get("index", -1)) == target_idx]
                        online = len(matched) > 0
                        usb_reason = (
                            ""
                            if online
                            else f"未在系统探测到绑定的 USB 摄像头 /dev/video{target_idx}"
                        )
                else:
                    online = len(capture_devices) > 0
                    usb_reason = "" if online else "未在系统 /dev/video* 探测到可用普通 USB 摄像头"
                probe_info = {
                    "online": online,
                    "source": "usb_camera_probe",
                    "reason": usb_reason,
                    "details": {
                        "detected_video_devices": len(devices),
                        "capture_video_devices": len(capture_devices),
                        "configured_device": int(raw_dev) if raw_dev is not None and str(raw_dev).strip() != "" else None,
                    },
                    "probed_at": now_m,
                }
                with self._lock:
                    self._probe_results[p.peripheral_id] = probe_info
                results[p.peripheral_id] = probe_info

            elif p.kind == "mic_array":
                if self._robot.is_simulation:
                    results[p.peripheral_id] = {
                        "status": "online",
                        "probed": True,
                        "source": "simulation_mic_array",
                        "details": {"mode": "simulation"},
                    }
                    continue
                found_dev = None
                probe_error = ""
                eff_voice_cfg = (
                    voice_config
                    if voice_config is not None
                    else getattr(self._config, "voice", None)
                )
                vid = (
                    int(getattr(eff_voice_cfg, "doa_usb_vid", 0x2886))
                    if eff_voice_cfg is not None
                    else 0x2886
                )
                pid = getattr(eff_voice_cfg, "doa_usb_pid", None) if eff_voice_cfg is not None else None
                probe_details: dict[str, Any] = {"found": False}
                try:
                    from rebot_agent.voice.respeaker_doa import find_respeaker

                    found_dev = find_respeaker(vid=vid, pid=pid)
                    if found_dev is not None:
                        probe_details["found"] = True
                        raw_dev = getattr(found_dev, "dev", None)
                        raw_vid = getattr(raw_dev, "idVendor", None)
                        raw_pid = getattr(raw_dev, "idProduct", None)
                        if raw_vid is not None:
                            probe_details["vendor_id"] = f"0x{int(raw_vid):04x}"
                        if raw_pid is not None:
                            probe_details["product_id"] = f"0x{int(raw_pid):04x}"
                except Exception as exc:
                    probe_error = str(exc) or type(exc).__name__
                    probe_details["error"] = probe_error
                    logger.warning("ReSpeaker USB probe failed: %s", exc)
                finally:
                    if found_dev is not None:
                        with contextlib.suppress(Exception):
                            found_dev.close()
                online = found_dev is not None
                probe_info = {
                    "online": online,
                    "source": "usb_respeaker_probe",
                    "reason": (
                        ""
                        if online
                        else (
                            f"ReSpeaker USB 探测失败：{probe_error}"
                            if probe_error
                            else "未通过 USB 探测到 ReSpeaker XVF3800 麦阵设备"
                        )
                    ),
                    "details": probe_details,
                    "probed_at": now_m,
                }
                with self._lock:
                    self._probe_results[p.peripheral_id] = probe_info
                results[p.peripheral_id] = probe_info

        snap = self._notify_changed("probe", list(results.keys()))
        return {"ok": True, "probe_results": results, "hardware_profile": snap.model_dump()}

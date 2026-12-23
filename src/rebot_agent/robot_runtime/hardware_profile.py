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
from rebot_agent.world.models import HardwareStatusSnapshot, PeripheralStatus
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
    "stereo_camera": "双目摄像头",
    "camera_calibrated": "相机-机械臂标定",
    "eye_in_hand_calibrated": "腕部眼在手上标定",
    "eye_to_hand_calibrated": "外部眼在手外标定",
    "mic_array": "麦克风阵列",
    "mic_array_doa": "声源方位 (DoA)",
    "obstacle_sensor": "近场避障传感器",
    "force_sensor": "力矩/力控传感器",
    "audio_out": "音频播报输出",
}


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
    ) -> None:
        self._config = config
        self._robot = robot
        self._world = world
        self._event_bus = event_bus
        self._data_dir = data_dir
        adapter_name = str(
            getattr(robot, "adapter_name", "") or config.hardware.adapter or "default"
        ).strip()
        self._adapter_name = adapter_name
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
        self._peripherals: dict[str, PeripheralConfig] = {
            p.peripheral_id: p.model_copy(deep=True) for p in self._factory_peripherals
        }
        # Optional live OS/USB probe overrides: peripheral_id -> {"online": bool, "details": dict, "reason": str, "probed_at": float}
        self._probe_results: dict[str, dict[str, Any]] = {}
        self._load_persisted()
        self._sync_to_robot()
        self.refresh_world_snapshot()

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
            items = raw.get("peripherals") or []
            if not items:
                return
            loaded = [PeripheralConfig.model_validate(item) for item in items]
            with self._lock:
                self._peripherals = {p.peripheral_id: p for p in loaded}
                self._config.hardware.peripherals = [p.model_copy(deep=True) for p in loaded]
            logger.info("Loaded persisted custom hardware profile from %s", self._custom_file)
        except Exception as exc:
            logger.warning("Failed to load persisted hardware profile: %s", exc)

    def _persist(self) -> None:
        self._custom_file.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            rows = [p.model_dump(mode="json") for p in self._peripherals.values()]
        payload: dict[str, Any] = {"peripherals": rows}
        if self._adapter_name:
            payload = {"adapter": self._adapter_name, "peripherals": rows}
        self._custom_file.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def _sync_to_robot(self) -> None:
        with self._lock:
            plist = [p.model_copy(deep=True) for p in self._peripherals.values()]
            self._config.hardware.peripherals = plist
        sync_fn = getattr(self._robot, "sync_peripherals", None)
        if callable(sync_fn):
            sync_fn(plist)

    def list_peripheral_configs(self) -> list[PeripheralConfig]:
        with self._lock:
            return [p.model_copy(deep=True) for p in self._peripherals.values()]

    def snapshot(self) -> HardwareStatusSnapshot:
        """Compute live authoritative HardwareStatusSnapshot fusing config, sensors & calibration."""
        now_m = time.monotonic()
        now_w = time.time()
        sensors = self._robot.read_sensor_health()
        robot_online = self._robot.is_online()
        calib = self._world.calibration

        with self._lock:
            periph_configs = [p.model_copy(deep=True) for p in self._peripherals.values()]
            probe_copy = {k: dict(v) for k, v in self._probe_results.items()}

        peripherals_out: dict[str, PeripheralStatus] = {}
        installed_caps: set[str] = set()
        available_caps: set[str] = set()
        unavailable_caps: dict[str, dict[str, Any]] = {}

        for cfg in periph_configs:
            caps = list(cfg.capabilities) if cfg.capabilities else [cfg.peripheral_id]
            if cfg.kind == "camera":
                mount = str(cfg.metadata.get("mount") or "").strip().lower()
                if mount == "wrist" and "wrist_camera" not in caps:
                    caps.append("wrist_camera")
                elif mount in ("fixed", "overhead", "desk") and "fixed_camera" not in caps:
                    caps.append("fixed_camera")
            label = cfg.label or CAPABILITY_LABELS.get(cfg.peripheral_id, cfg.peripheral_id)
            details = dict(cfg.metadata)
            source = "config"
            reason = ""
            status = "online"

            if not cfg.installed:
                status = "not_installed"
                reason = f"当前机械臂未装配{label}"
            else:
                installed_caps.update(caps)
                # 1. Check live RobotAdapter sensor health if mapped
                sh = sensors.get(cfg.sensor_id) if cfg.sensor_id else None
                if sh is not None:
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

                # 3. Camera calibration note (camera itself can still be online; camera_calibrated tracked separately)
                if cfg.kind == "camera" and status == "online" and not calib.valid:
                    details["calibration_valid"] = False
                    reason = "摄像头在线，但尚未完成相机-机械臂标定"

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
        if "camera" in installed_caps:
            installed_caps.add("camera_calibrated")
            if "camera" in available_caps and calib.valid:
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
                elif calib.valid and calib.hand_eye_mode in ("", mode_expected):
                    available_caps.add(cal_cap)
                else:
                    if calib.valid and calib.hand_eye_mode and calib.hand_eye_mode != mode_expected:
                        cal_reason = f"当前仅完成 {calib.hand_eye_mode} 标定，缺少{mode_label}标定"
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

        return HardwareStatusSnapshot(
            hardware_model=self._config.hardware.model_name,
            adapter=self._robot.adapter_name,
            is_simulation=self._robot.is_simulation,
            calibration_valid=calib.valid,
            calibration_version=calib.version,
            installed_capabilities=installed_sorted,
            available_capabilities=available_sorted,
            unavailable_capabilities=unavailable_caps,
            peripherals=peripherals_out,
            summary_text=summary,
            captured_at=now_m,
            wall_time=now_w,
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
        self._sync_to_robot()
        snap = self.refresh_world_snapshot()
        self._event_bus.publish_threadsafe(
            "runtime.hardware_profile_changed",
            {
                "action": action,
                "peripheral_ids": peripheral_ids,
                "installed_capabilities": snap.installed_capabilities,
                "available_capabilities": snap.available_capabilities,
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
            self._probe_results.clear()
        if self._custom_file.exists():
            self._custom_file.unlink(missing_ok=True)
        return self._notify_changed("reset", list(self._peripherals.keys()))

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
                capture_devices = [d for d in devices if d.get("is_capture", True)]
                online = len(capture_devices) > 0 or len(devices) > 0
                probe_info = {
                    "online": online,
                    "source": "usb_camera_probe",
                    "reason": "" if online else "未在系统 /dev/video* 探测到可用 USB 摄像头",
                    "details": {
                        "detected_video_devices": len(devices),
                        "capture_video_devices": len(capture_devices),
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

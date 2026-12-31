import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  Camera,
  CheckCircle2,
  Layers,
  Play,
  RefreshCw,
  Save,
  Square,
} from "lucide-react";
import {
  api,
  type CameraCaptureToolResponse,
  type CameraConflictWarning,
  type CameraNodeStatus,
  type CameraTopologyPreset,
  type CameraTopologySnapshot,
  type DepthCameraDeviceInfo,
  type DepthCameraDriverSpec,
  type MultiHardwareCameraEntry,
  type MultiHardwareCamerasPayload,
  type UsbVideoDevice,
} from "../api/client";
import { LiveStreamImage } from "./LiveStreamImage";

const TASK_CAP_LABELS: Record<string, string> = {
  global_overview: "全局全景巡检",
  visual_tracking: "腕部实时跟拍",
  grasp_single_rgb: "腕部RGB标定抓取",
  pick_and_place_3d: "RGB-D 3D精准抓放/插孔",
  rgb_3d_triangulation: "RGB多视角三角测高/叠放",
  place_zone_or_landmark: "分区/地标放置",
  mono_table_plane_projection: "单目桌面平面定位",
};

interface Props {
  onRefreshGlobal?: () => void;
}

interface CameraSlotDraft {
  camera_id: string;
  label: string;
  mount: "wrist" | "fixed" | "observer";
  modality: "rgb" | "rgbd" | "stereo";
  driver: string;
  device: number;
  right_device: number;
  serial_number: string;
  camera_name: string;
  width: number;
  height: number;
  fps: number;
  min_depth_m: number;
  max_depth_m: number;
}

const RESOLUTION_PRESETS: Array<{ label: string; width: number; height: number }> = [
  { label: "640 × 480 (推荐稳定 · 跟拍低延迟)", width: 640, height: 480 },
  { label: "1280 × 720 (HD · MJPG)", width: 1280, height: 720 },
  { label: "1920 × 1080 (FHD · MJPG)", width: 1920, height: 1080 },
];

const FPS_PRESETS: number[] = [10, 15, 20, 30, 60];

const BUILTIN_DEPTH_DRIVER_IDS = new Set([
  "realsense_d405",
  "realsense",
  "orbbec",
  "ros2_rgbd",
  "mujoco_rgbd",
  "mujoco_wrist_rgbd",
  "mujoco_overhead_rgbd",
  "mock_rgbd",
  "rgbd_camera",
]);

function inferDraftDriver(
  rawDriver: string,
  modality: "rgb" | "rgbd" | "stereo",
  mount: "wrist" | "fixed" | "observer",
  isSimulation: boolean
): string {
  const drv = (rawDriver || "").trim().toLowerCase();
  if (modality === "rgbd") {
    if (drv && drv !== "usb_camera" && drv !== "usb_mono" && drv !== "rgbd_camera") {
      return drv;
    }
    if (isSimulation) return "mock_rgbd";
    return mount === "wrist" ? "realsense_d405" : "realsense";
  }
  if (modality === "stereo") {
    if (drv === "usb_sbs" || drv === "usb_dual" || drv === "mock_stereo") return drv;
    return isSimulation ? "mock_stereo" : "usb_sbs";
  }
  if (drv === "usb_mono" || drv === "usb_sbs" || drv === "usb_dual" || drv === "mujoco_camera" || drv === "mock_rgb") {
    return drv;
  }
  if (drv === "usb_camera" || !drv) {
    return isSimulation ? "mock_rgb" : "usb_mono";
  }
  return drv;
}

function buildDraftFromPayload(
  node: CameraNodeStatus,
  periph: MultiHardwareCamerasPayload["peripherals"][number] | undefined,
  camEntry: MultiHardwareCameraEntry | undefined,
  isSimulation: boolean,
  fallbackDevice: number
): CameraSlotDraft {
  const meta = (periph?.metadata || camEntry?.descriptor?.metadata || {}) as Record<string, unknown>;
  const mount: "wrist" | "fixed" | "observer" =
    node.mount === "global" || node.mount_mode === "eye_to_hand"
      ? "fixed"
      : node.mount === "observer"
        ? "observer"
        : "wrist";
  const modality: "rgb" | "rgbd" | "stereo" =
    node.has_depth || node.modality === "rgbd"
      ? "rgbd"
      : node.modality === "stereo"
        ? "stereo"
        : "rgb";
  const driver = inferDraftDriver(periph?.driver || camEntry?.driver || node.driver || "", modality, mount, isSimulation);

  const rawDev =
    meta.device ?? meta.left_device ?? camEntry?.descriptor?.device_index ?? camEntry?.stats?.device;
  const device =
    typeof rawDev === "number" && Number.isFinite(rawDev)
      ? rawDev
      : typeof rawDev === "string" && rawDev.trim() !== "" && Number.isFinite(Number(rawDev))
        ? Number(rawDev)
        : fallbackDevice;

  const rawRightDev =
    meta.right_device ?? camEntry?.descriptor?.right_device_index ?? camEntry?.stats?.right_device;
  const right_device =
    typeof rawRightDev === "number" && Number.isFinite(rawRightDev)
      ? rawRightDev
      : device + 1;

  const serial_number = String(
    meta.serial_number ?? camEntry?.descriptor?.serial_number ?? camEntry?.stats?.serial_number ?? ""
  );
  const camera_name = String(
    meta.camera_name ??
      camEntry?.descriptor?.camera_name ??
      (mount === "wrist" ? "wrist_rgb" : mount === "fixed" ? "overhead_rgb" : "third_person")
  );
  const width = Number(meta.width ?? camEntry?.descriptor?.width ?? camEntry?.stats?.configured_width ?? 640) || 640;
  const height = Number(meta.height ?? camEntry?.descriptor?.height ?? camEntry?.stats?.configured_height ?? 480) || 480;
  const fps = Number(meta.fps ?? camEntry?.descriptor?.fps ?? camEntry?.stats?.configured_fps ?? 30) || 30;
  const min_depth_m =
    Number(meta.min_depth_m ?? camEntry?.stats?.min_depth_m ?? (mount === "wrist" ? 0.06 : 0.15)) || 0.06;
  const max_depth_m =
    Number(meta.max_depth_m ?? camEntry?.stats?.max_depth_m ?? (mount === "wrist" ? 0.60 : 2.00)) || 1.50;

  return {
    camera_id: node.camera_id,
    label: node.label || periph?.label || node.camera_id,
    mount,
    modality,
    driver,
    device,
    right_device,
    serial_number,
    camera_name,
    width,
    height,
    fps,
    min_depth_m,
    max_depth_m,
  };
}

function sortNodesByMount(nodes: CameraNodeStatus[]): CameraNodeStatus[] {
  const rank = (n: CameraNodeStatus) => {
    if (n.mount === "wrist" || n.mount_mode === "eye_in_hand") return 0;
    if (n.mount === "global" || n.mount_mode === "eye_to_hand") return 1;
    return 2;
  };
  return [...nodes].sort((a, b) => rank(a) - rank(b) || a.camera_id.localeCompare(b.camera_id));
}

function computeDraftConflicts(
  drafts: Record<string, CameraSlotDraft>,
  orderedIds: string[],
  isSimulation: boolean
): CameraConflictWarning[] {
  if (isSimulation) return [];
  const conflicts: CameraConflictWarning[] = [];
  const usbMap = new Map<number, Array<{ id: string; label: string }>>();
  const depthVendorMap = new Map<string, Array<{ id: string; label: string; sn: string }>>();

  for (const id of orderedIds) {
    const d = drafts[id];
    if (!d) continue;
    const drv = d.driver.toLowerCase();
    if (d.modality === "rgbd") {
      if (drv.startsWith("mock") || drv.startsWith("mujoco")) continue;
      const vendor = drv.includes("realsense") ? "realsense" : drv.includes("orbbec") ? "orbbec" : drv || "depth";
      const list = depthVendorMap.get(vendor) || [];
      list.push({ id, label: d.label, sn: d.serial_number.trim() });
      depthVendorMap.set(vendor, list);
      continue;
    }
    if (drv.startsWith("mock") || drv.startsWith("mujoco")) continue;
    const list = usbMap.get(d.device) || [];
    list.push({ id, label: d.label });
    usbMap.set(d.device, list);
    if (drv === "usb_dual") {
      const rlist = usbMap.get(d.right_device) || [];
      rlist.push({ id, label: `${d.label} (右目)` });
      usbMap.set(d.right_device, rlist);
    }
  }

  for (const [dev, owners] of usbMap.entries()) {
    if (owners.length > 1) {
      conflicts.push({
        code: "duplicate_usb_device",
        severity: "error",
        camera_ids: Array.from(new Set(owners.map((o) => o.id))),
        device: dev,
        message: `摄像头（${owners.map((o) => o.label).join("、")}）选择了相同的 USB 设备号 /dev/video${dev}，同时开启会导致 V4L2 争用，请分别指定不同设备号。`,
      });
    }
  }

  for (const [vendor, entries] of depthVendorMap.entries()) {
    if (entries.length < 2) continue;
    const snMap = new Map<string, Array<{ id: string; label: string }>>();
    const unbound: Array<{ id: string; label: string }> = [];
    for (const e of entries) {
      if (e.sn) {
        const list = snMap.get(e.sn) || [];
        list.push({ id: e.id, label: e.label });
        snMap.set(e.sn, list);
      } else {
        unbound.push({ id: e.id, label: e.label });
      }
    }
    for (const [sn, owners] of snMap.entries()) {
      if (owners.length > 1) {
        conflicts.push({
          code: "duplicate_depth_serial",
          severity: "error",
          camera_ids: owners.map((o) => o.id),
          serial_number: sn,
          message: `双深度相机（${owners.map((o) => o.label).join("、")}）绑定了相同序列号 ${sn}，请分别为腕部与全局相机绑定不同序列号。`,
        });
      }
    }
    if (unbound.length > 0) {
      conflicts.push({
        code: "unbound_dual_depth_serial",
        severity: "warning",
        camera_ids: unbound.map((u) => u.id),
        vendor,
        message: `双深度相机共存时建议为 ${unbound.map((u) => u.label).join("、")} 绑定设备序列号（可直接点选下方探测到的设备芯片），防止重启后腕部与全局镜头互串。`,
      });
    }
  }

  return conflicts;
}

export const CameraDevicePanel: React.FC<Props> = ({ onRefreshGlobal }) => {
  const [payload, setPayload] = useState<MultiHardwareCamerasPayload | null>(null);
  const [drafts, setDrafts] = useState<Record<string, CameraSlotDraft>>({});
  const [dirtyIds, setDirtyIds] = useState<Record<string, boolean>>({});
  const [selectedPreset, setSelectedPreset] = useState("");
  const [busyPreset, setBusyPreset] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [savingId, setSavingId] = useState<string | null>(null);
  const [capturingIds, setCapturingIds] = useState<Record<string, boolean>>({});
  const [liveIds, setLiveIds] = useState<Record<string, boolean>>({});
  const [depthPreviewIds, setDepthPreviewIds] = useState<Record<string, boolean>>({});
  const [streamNonces, setStreamNonces] = useState<Record<string, number>>({});
  const [depthNonces, setDepthNonces] = useState<Record<string, number>>({});
  const [capturesByCam, setCapturesByCam] = useState<Record<string, CameraCaptureToolResponse | null>>({});
  const [previewNonces, setPreviewNonces] = useState<Record<string, number>>({});
  const [globalNotice, setGlobalNotice] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [cardNotices, setCardNotices] = useState<Record<string, { kind: "ok" | "err"; text: string } | null>>({});

  const syncDraftsFromPayload = useCallback(
    (data: MultiHardwareCamerasPayload, forceResetAll: boolean) => {
      const nodes = sortNodesByMount(data.camera_topology?.cameras || []);
      const periphMap = new Map(data.peripherals.map((p) => [p.peripheral_id, p]));
      setDrafts((prev) => {
        const next: Record<string, CameraSlotDraft> = {};
        nodes.forEach((node, idx) => {
          if (!forceResetAll && prev[node.camera_id] && dirtyIds[node.camera_id]) {
            next[node.camera_id] = prev[node.camera_id];
          } else {
            next[node.camera_id] = buildDraftFromPayload(
              node,
              periphMap.get(node.camera_id),
              data.cameras?.[node.camera_id],
              data.is_simulation,
              idx * 2
            );
          }
        });
        return next;
      });
      if (forceResetAll) {
        setDirtyIds({});
      }
    },
    [dirtyIds]
  );

  const loadCameras = useCallback(
    async (opts?: { forceResetDrafts?: boolean; silent?: boolean }) => {
      if (!opts?.silent) setRefreshing(true);
      try {
        const data = await api.getHardwareCameras();
        setPayload(data);
        syncDraftsFromPayload(data, Boolean(opts?.forceResetDrafts));
        if (data.camera_topology?.topology_id) {
          setSelectedPreset((prev) =>
            opts?.forceResetDrafts || !prev ? data.camera_topology?.topology_id || "" : prev
          );
        }
      } catch (err) {
        if (!opts?.silent) {
          setGlobalNotice({ kind: "err", text: `加载多摄像头配置失败：${String(err)}` });
        }
      } finally {
        if (!opts?.silent) setRefreshing(false);
      }
    },
    [syncDraftsFromPayload]
  );

  useEffect(() => {
    void loadCameras({ forceResetDrafts: true });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const anyLiveStream = Object.values(liveIds).some(Boolean);

  // Periodically refresh real-time stats & device online status without clobbering unsaved drafts
  useEffect(() => {
    const intervalMs = anyLiveStream ? 1500 : 4000;
    const timer = setInterval(() => {
      void loadCameras({ forceResetDrafts: false, silent: true });
    }, intervalMs);
    return () => clearInterval(timer);
  }, [anyLiveStream, loadCameras]);

  const topology: CameraTopologySnapshot | null = payload?.camera_topology ?? null;
  const presets: CameraTopologyPreset[] = payload?.presets ?? [];
  const usbDevices: UsbVideoDevice[] = payload?.usb_devices ?? [];
  const depthDevices: DepthCameraDeviceInfo[] = payload?.depth_cameras ?? [];
  const depthDrivers: DepthCameraDriverSpec[] = payload?.depth_status?.registered_drivers ?? [];
  const isSimulation = Boolean(payload?.is_simulation);

  const orderedNodes = useMemo(
    () => sortNodesByMount(topology?.cameras || []),
    [topology?.cameras]
  );
  const orderedIds = useMemo(() => orderedNodes.map((n) => n.camera_id), [orderedNodes]);

  const liveConflicts = useMemo(
    () => computeDraftConflicts(drafts, orderedIds, isSimulation),
    [drafts, orderedIds, isSimulation]
  );

  const captureDevices = useMemo(
    () => usbDevices.filter((d) => d.is_capture !== false && !d.is_depth_camera),
    [usbDevices]
  );
  const nonUsbRgbDevices = useMemo(
    () => usbDevices.filter((d) => d.is_capture === false || Boolean(d.is_depth_camera)),
    [usbDevices]
  );
  const orderedUsbOptions: UsbVideoDevice[] = useMemo(
    () =>
      usbDevices.length
        ? [...captureDevices, ...nonUsbRgbDevices]
        : [
            { index: 0, path: "/dev/video0", label: "/dev/video0", is_capture: true },
            { index: 2, path: "/dev/video2", label: "/dev/video2", is_capture: true },
            { index: 4, path: "/dev/video4", label: "/dev/video4", is_capture: true },
          ],
    [usbDevices, captureDevices, nonUsbRgbDevices]
  );

  const updateDraft = (cameraId: string, patch: Partial<CameraSlotDraft>) => {
    setDrafts((prev) => {
      const cur = prev[cameraId];
      if (!cur) return prev;
      return { ...prev, [cameraId]: { ...cur, ...patch } };
    });
    setDirtyIds((prev) => ({ ...prev, [cameraId]: true }));
  };

  const handleApplyTopologyPreset = async () => {
    if (!selectedPreset) return;
    setBusyPreset(true);
    setGlobalNotice(null);
    setCardNotices({});
    try {
      const res = await api.applyHardwareCameraPreset(selectedPreset);
      setPayload(res);
      syncDraftsFromPayload(res, true);
      setLiveIds({});
      setDepthPreviewIds({});
      const syncParts: string[] = [];
      if (res.provider_sync?.activated?.length) {
        syncParts.push(`已热注册工具：${res.provider_sync.activated.join(", ")}`);
      }
      if (res.provider_sync?.enabled?.length) {
        syncParts.push(`已重新启用：${res.provider_sync.enabled.join(", ")}`);
      }
      if (res.provider_sync?.disabled?.length) {
        syncParts.push(`已自动隐藏：${res.provider_sync.disabled.join(", ")}`);
      }
      const syncSuffix = syncParts.length ? `（${syncParts.join("；")}，免重启生效）` : "";
      setGlobalNotice({
        kind: "ok",
        text: `已切换多摄像头拓扑预设：${res.camera_topology?.topology_label || selectedPreset}${syncSuffix}。`,
      });
      onRefreshGlobal?.();
    } catch (err) {
      setGlobalNotice({ kind: "err", text: `应用摄像头拓扑预设失败：${String(err)}` });
    } finally {
      setBusyPreset(false);
    }
  };

  const saveCameraSlot = async (cameraId: string, silentOk = false): Promise<boolean> => {
    const draft = drafts[cameraId];
    if (!draft) return false;
    setSavingId(cameraId);
    setCardNotices((prev) => ({ ...prev, [cameraId]: null }));
    try {
      const isRgbd = draft.modality === "rgbd";
      const isUsb = !isRgbd && !draft.driver.startsWith("mujoco") && !draft.driver.startsWith("mock");
      const res = await api.updateHardwareCameraById(cameraId, {
        mount: draft.mount,
        modality: draft.modality,
        driver: draft.driver,
        width: draft.width,
        height: draft.height,
        fps: draft.fps,
        ...(isUsb
          ? {
              device: draft.device,
              ...(draft.driver === "usb_dual" ? { right_device: draft.right_device } : {}),
            }
          : {}),
        ...(isRgbd
          ? {
              serial_number: draft.serial_number.trim(),
              min_depth_m: draft.min_depth_m,
              max_depth_m: draft.max_depth_m,
            }
          : {}),
      });
      setPayload(res);
      setDirtyIds((prev) => ({ ...prev, [cameraId]: false }));
      // Re-sync saved card from authoritative response
      const updatedNode = (res.camera_topology?.cameras || []).find((n) => n.camera_id === cameraId);
      const updatedPeriph = (res.peripherals || []).find((p) => p.peripheral_id === cameraId);
      if (updatedNode) {
        setDrafts((prev) => ({
          ...prev,
          [cameraId]: buildDraftFromPayload(
            updatedNode,
            updatedPeriph,
            res.cameras?.[cameraId],
            res.is_simulation,
            draft.device
          ),
        }));
      }
      setStreamNonces((prev) => ({ ...prev, [cameraId]: (prev[cameraId] || 0) + 1 }));
      setDepthNonces((prev) => ({ ...prev, [cameraId]: (prev[cameraId] || 0) + 1 }));
      if (!silentOk) {
        const devDesc = isRgbd
          ? `${draft.driver}${draft.serial_number.trim() ? ` · SN:${draft.serial_number.trim()}` : " · 自动匹配"}`
          : isUsb
            ? draft.driver === "usb_dual"
              ? `/dev/video${draft.device} & /dev/video${draft.right_device}`
              : `/dev/video${draft.device}`
            : draft.driver;
        const activatedNote = res.provider_sync?.activated?.length
          ? `；已热注册工具：${res.provider_sync.activated.join(", ")}`
          : "";
        setCardNotices((prev) => ({
          ...prev,
          [cameraId]: {
            kind: "ok",
            text: `已保存并生效（${devDesc} · ${draft.width}×${draft.height} @ ${draft.fps} fps${activatedNote}）。`,
          },
        }));
      }
      onRefreshGlobal?.();
      return true;
    } catch (err) {
      setCardNotices((prev) => ({
        ...prev,
        [cameraId]: { kind: "err", text: `保存配置失败：${String(err)}` },
      }));
      return false;
    } finally {
      setSavingId(null);
    }
  };

  const handleCaptureSlot = async (cameraId: string) => {
    const draft = drafts[cameraId];
    if (!draft) return;
    setCapturingIds((prev) => ({ ...prev, [cameraId]: true }));
    setCardNotices((prev) => ({ ...prev, [cameraId]: null }));
    try {
      if (dirtyIds[cameraId]) {
        const saved = await saveCameraSlot(cameraId, true);
        if (!saved) return;
      }
      const res = await api.captureHardwareCamera({
        camera: cameraId,
        view: draft.modality === "stereo" ? "stereo" : "primary",
        max_width: 640,
        save_snapshot: true,
      });
      setCapturesByCam((prev) => ({ ...prev, [cameraId]: res }));
      setPreviewNonces((prev) => ({ ...prev, [cameraId]: (prev[cameraId] || 0) + 1 }));
      setLiveIds((prev) => ({ ...prev, [cameraId]: false }));
      setDepthPreviewIds((prev) => ({ ...prev, [cameraId]: false }));
      setCardNotices((prev) => ({
        ...prev,
        [cameraId]: {
          kind: res.ok ? "ok" : "err",
          text: res.message || (res.ok ? "抓拍测试成功。" : "抓拍失败，请检查设备连接或设备号。"),
        },
      }));
      void loadCameras({ forceResetDrafts: false, silent: true });
      onRefreshGlobal?.();
    } catch (err) {
      setCardNotices((prev) => ({
        ...prev,
        [cameraId]: { kind: "err", text: `抓拍失败：${String(err)}` },
      }));
    } finally {
      setCapturingIds((prev) => ({ ...prev, [cameraId]: false }));
    }
  };

  if (!payload) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs text-slate-400">
        正在加载多摄像头拓扑与设备列表...
      </div>
    );
  }

  const activePresetMeta = presets.find((p) => p.preset_id === selectedPreset);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs space-y-3.5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Camera className="h-4 w-4 text-sky-400" />
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              多摄像头 / RGB-D 深度相机配置与实时预览
            </h3>
            <p className="text-[11px] text-slate-400">
              腕部与全局摄像头各自独立配置、并发拉流、互不争用；标定页、视觉巡检与 RGB-D 抓放共用同一套管线配置。
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="rounded-full border border-slate-700 bg-slate-800/80 px-2.5 py-0.5 font-mono text-[10px] text-slate-300">
            已装配镜头：{orderedNodes.length} 路 · USB 节点 {captureDevices.length} · 深度相机 {depthDevices.length}
          </span>
          <button
            type="button"
            disabled={refreshing || busyPreset}
            onClick={() => void loadCameras({ forceResetDrafts: false })}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-slate-700 disabled:opacity-50"
          >
            <RefreshCw className={`h-3 w-3 text-sky-400 ${refreshing ? "animate-spin" : ""}`} /> 刷新设备
          </button>
        </div>
      </div>

      {globalNotice && (
        <div
          className={`flex items-start gap-1.5 rounded-lg border px-3 py-1.5 text-[11px] ${
            globalNotice.kind === "ok"
              ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
              : "border-rose-500/40 bg-rose-500/10 text-rose-200"
          }`}
        >
          {globalNotice.kind === "ok" ? (
            <CheckCircle2 className="h-3.5 w-3.5 mt-0.5 shrink-0" />
          ) : (
            <AlertCircle className="h-3.5 w-3.5 mt-0.5 shrink-0" />
          )}
          <span>{globalNotice.text}</span>
        </div>
      )}

      {/* Multi-Camera Topology Selector & Task Capability Matrix */}
      {topology && (
        <div className="rounded-lg border border-slate-800 bg-slate-950/75 p-3 space-y-2.5">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <Layers className="h-3.5 w-3.5 text-sky-400" />
                <span className="font-semibold text-slate-200">多摄像头拓扑架构</span>
                <span className="rounded-full border border-sky-500/40 bg-sky-500/10 px-2 py-0.5 font-mono text-[10px] text-sky-200">
                  {topology.topology_label || topology.topology_id}
                </span>
                {isSimulation && (
                  <span className="rounded-full border border-purple-500/40 bg-purple-500/10 px-2 py-0.5 font-mono text-[10px] text-purple-200">
                    仿真模式
                  </span>
                )}
              </div>
              <div className="text-[11px] text-slate-400">{topology.summary_text}</div>
            </div>

            {presets.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5">
                <select
                  aria-label="选择多摄像头拓扑预设"
                  value={selectedPreset}
                  onChange={(e) => setSelectedPreset(e.target.value)}
                  className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-[11px] text-slate-100"
                >
                  {presets.map((p) => (
                    <option key={p.preset_id} value={p.preset_id}>
                      {p.label}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  disabled={busyPreset || !selectedPreset}
                  onClick={() => void handleApplyTopologyPreset()}
                  className="rounded-lg border border-sky-500/40 bg-sky-600/20 px-3 py-1.5 text-[11px] font-medium text-sky-200 hover:bg-sky-600/30 disabled:opacity-50"
                >
                  {busyPreset ? "应用中..." : "一键应用拓扑预设"}
                </button>
              </div>
            )}
          </div>

          {activePresetMeta && (
            <div className="text-[11px] text-slate-500">
              {activePresetMeta.description} ·{" "}
              <span className="text-slate-400">
                前端切换仅覆写当前配置模板的摄像头与抓取工具并持久化至 hardware_profile_custom.yaml，不改动机械臂安全限位。
              </span>
            </div>
          )}

          {/* Task Capability Matrix */}
          <div className="flex flex-wrap gap-1.5 pt-0.5">
            {Object.entries(topology.task_capabilities || {}).map(([key, cap]) => {
              const cls =
                cap.status === "available"
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
                  : cap.status === "needs_calibration"
                    ? "border-amber-500/40 bg-amber-500/10 text-amber-200"
                    : "border-slate-700 bg-slate-900/80 text-slate-400";
              const tag =
                cap.status === "available" ? "可用" : cap.status === "needs_calibration" ? "待标定" : "不支持";
              return (
                <span
                  key={key}
                  title={cap.reason}
                  className={`rounded-full border px-2 py-0.5 text-[10px] ${cls}`}
                >
                  {TASK_CAP_LABELS[key] || key}：{tag}
                </span>
              );
            })}
          </div>
        </div>
      )}

      {/* Cross-Camera Conflict Alerts */}
      {liveConflicts.length > 0 && (
        <div className="space-y-1.5">
          {liveConflicts.map((c, idx) => (
            <div
              key={`${c.code}-${idx}`}
              className={`flex items-start gap-2 rounded-lg border px-3 py-2 text-[11px] ${
                c.severity === "error"
                  ? "border-rose-500/40 bg-rose-500/10 text-rose-200"
                  : "border-amber-500/40 bg-amber-500/10 text-amber-200"
              }`}
            >
              <AlertTriangle className="h-3.5 w-3.5 mt-0.5 shrink-0" />
              <span>{c.message}</span>
            </div>
          ))}
        </div>
      )}

      {/* Per-Camera Stacked Full-Width Cards (Wrist on top, Global below) */}
      {orderedNodes.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-700 bg-slate-950/60 px-4 py-8 text-center text-slate-400">
          当前机械臂未装配任何摄像头（纯示教/地标/动作模式）。如需接入摄像头，请在上方选择一个多摄像头拓扑预设并点击「一键应用拓扑预设」。
        </div>
      ) : (
        <div className="space-y-3">
          {orderedNodes.map((node) => {
            const camId = node.camera_id;
            const draft = drafts[camId];
            if (!draft) return null;

            const camEntry = payload.cameras?.[camId];
            const stats = camEntry?.stats;
            const isWrist = draft.mount === "wrist";
            const isGlobal = draft.mount === "fixed";
            const roleTitle = isWrist
              ? "腕部摄像头 (Eye-in-Hand)"
              : isGlobal
                ? "全局固定摄像头 (Eye-to-Hand)"
                : "观察视角摄像头";
            const roleShort = isWrist ? "腕部" : isGlobal ? "全局" : "观察";
            const isRgbd = draft.modality === "rgbd";
            const isSimDriver = draft.driver.startsWith("mujoco") || draft.driver.startsWith("mock");
            const isUsb = !isRgbd && !isSimDriver;
            const isDualUsb = isUsb && draft.driver === "usb_dual";

            const isSaving = savingId === camId;
            const isCapturing = Boolean(capturingIds[camId]);
            const isLive = Boolean(liveIds[camId]);
            const showDepth = Boolean(depthPreviewIds[camId]) && isRgbd;
            const capRes = capturesByCam[camId] || null;
            const cardNotice = cardNotices[camId] || null;
            const isDirty = Boolean(dirtyIds[camId]);

            const liveWidth = stats?.actual_width ?? draft.width;
            const liveHeight = stats?.actual_height ?? draft.height;
            const liveReportedFps = stats?.reported_fps ?? draft.fps;
            const liveMeasuredFps = stats?.measured_fps ?? 0;
            const liveFourcc = stats?.fourcc || "";

            // Track device indices / serials currently held by OTHER installed cameras
            const otherUsbIndices = new Set<number>();
            const otherDepthSerials = new Set<string>();
            for (const otherId of orderedIds) {
              if (otherId === camId) continue;
              const od = drafts[otherId];
              if (!od) continue;
              if (od.modality === "rgbd") {
                if (od.serial_number.trim()) otherDepthSerials.add(od.serial_number.trim());
              } else if (!od.driver.startsWith("mujoco") && !od.driver.startsWith("mock")) {
                otherUsbIndices.add(od.device);
                if (od.driver === "usb_dual") otherUsbIndices.add(od.right_device);
              }
            }

            const hasLeftInOptions = orderedUsbOptions.some((d) => d.index === draft.device);
            const hasRightInOptions = orderedUsbOptions.some((d) => d.index === draft.right_device);
            const curResValue = `${draft.width}x${draft.height}`;

            const dualRoleHint =
              topology?.topology_id === "dual_rgbd"
                ? isGlobal
                  ? "双深度职责：全局 3D 粗定位"
                  : isWrist
                    ? "双深度职责：悬停 3D 亚毫米精修"
                    : ""
                : "";

            return (
              <div
                key={camId}
                className={`rounded-xl border p-3.5 space-y-3 ${
                  isWrist
                    ? "border-sky-500/30 bg-slate-950/60"
                    : isGlobal
                      ? "border-indigo-500/30 bg-slate-950/60"
                      : "border-slate-800 bg-slate-950/60"
                }`}
              >
                {/* Card Header */}
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-2.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`rounded-md border px-2 py-0.5 text-[11px] font-semibold ${
                        isWrist
                          ? "border-sky-500/40 bg-sky-500/15 text-sky-200"
                          : isGlobal
                            ? "border-indigo-500/40 bg-indigo-500/15 text-indigo-200"
                            : "border-slate-700 bg-slate-800 text-slate-200"
                      }`}
                    >
                      {roleTitle}
                    </span>
                    <span className="font-medium text-slate-100">{draft.label}</span>
                    <span className="font-mono text-[10px] text-slate-500">({camId})</span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-purple-300">
                      {draft.modality.toUpperCase()}
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                        node.calibration_valid
                          ? "bg-emerald-500/15 text-emerald-300"
                          : "bg-amber-500/15 text-amber-300"
                      }`}
                      title={
                        node.calibration_valid
                          ? `标定版本：${node.calibration_version} (${node.calibration_source || "charuco"})`
                          : "尚未完成此镜头的手眼标定，可在「相机标定」页选择该镜头进行标定"
                      }
                    >
                      {node.calibration_valid ? "已标定" : "未标定"}
                    </span>
                    {dualRoleHint && (
                      <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 text-[10px] text-cyan-200">
                        {dualRoleHint}
                      </span>
                    )}
                    {isDirty && (
                      <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-200">
                        未保存修改
                      </span>
                    )}
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="rounded-full border border-slate-700/80 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-sky-200">
                      {liveWidth}×{liveHeight} · 目标 {draft.fps} fps
                      {liveMeasuredFps > 0 ? ` · 实测 ${liveMeasuredFps.toFixed(1)} fps` : ""}
                      {liveFourcc ? ` · ${liveFourcc}` : ""}
                    </span>
                    <span
                      className={`rounded-full border px-2 py-0.5 font-mono text-[10px] ${
                        node.status === "online"
                          ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                          : "border-amber-500/30 bg-amber-500/10 text-amber-300"
                      }`}
                    >
                      {node.status}
                    </span>
                  </div>
                </div>

                {cardNotice && (
                  <div
                    className={`flex items-start gap-1.5 rounded-lg border px-3 py-1.5 text-[11px] ${
                      cardNotice.kind === "ok"
                        ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
                        : "border-rose-500/40 bg-rose-500/10 text-rose-200"
                    }`}
                  >
                    {cardNotice.kind === "ok" ? (
                      <CheckCircle2 className="h-3.5 w-3.5 mt-0.5 shrink-0" />
                    ) : (
                      <AlertCircle className="h-3.5 w-3.5 mt-0.5 shrink-0" />
                    )}
                    <span>{cardNotice.text}</span>
                  </div>
                )}

                {/* Card Body: Left 7-col Config Form + Right 5-col Live Preview */}
                <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
                  {/* Left: Per-Camera Configuration Form */}
                  <div className="lg:col-span-7 space-y-2.5">
                    {/* Row 1: Camera Type/Driver + Resolution */}
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                      <label className="space-y-1">
                        <span className="text-slate-400">{roleShort}摄像头类型与驱动</span>
                        <select
                          aria-label={`${roleShort}摄像头类型与驱动`}
                          value={draft.driver}
                          onChange={(e) => {
                            const nextDrv = e.target.value;
                            const nextIsDepth =
                              BUILTIN_DEPTH_DRIVER_IDS.has(nextDrv) ||
                              depthDrivers.some((d) => d.driver_id === nextDrv);
                            const nextModality: "rgb" | "rgbd" | "stereo" = nextIsDepth
                              ? "rgbd"
                              : nextDrv === "usb_sbs" || nextDrv === "usb_dual" || nextDrv === "mock_stereo"
                                ? "stereo"
                                : "rgb";
                            const nextMinDepth =
                              nextDrv === "realsense_d405" ? 0.06 : isWrist ? 0.06 : 0.15;
                            const nextMaxDepth =
                              nextDrv === "realsense_d405" ? 0.60 : isWrist ? 0.65 : 2.00;
                            updateDraft(camId, {
                              driver: nextDrv,
                              modality: nextModality,
                              ...(nextIsDepth ? { min_depth_m: nextMinDepth, max_depth_m: nextMaxDepth } : {}),
                            });
                          }}
                          className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-[11px] text-slate-100"
                        >
                          <optgroup label="RGB-D 深度相机">
                            <option value="realsense_d405">realsense_d405 (RealSense D405 · 7–55cm 短距)</option>
                            <option value="realsense">realsense (RealSense D415 / D435i / D455)</option>
                            <option value="orbbec">orbbec (奥比中光 Gemini 2 / Femto)</option>
                            <option value="ros2_rgbd">ros2_rgbd (ROS 2 RGB-D 话题桥接)</option>
                            <option value="mujoco_rgbd">mujoco_rgbd (MuJoCo 仿真深度相机)</option>
                            <option value="mock_rgbd">mock_rgbd (合成 RGB-D 联调)</option>
                            {depthDrivers
                              .filter((d) => !BUILTIN_DEPTH_DRIVER_IDS.has(d.driver_id))
                              .map((d) => (
                                <option key={d.driver_id} value={d.driver_id}>
                                  {d.driver_id} ({d.label})
                                </option>
                              ))}
                          </optgroup>
                          <optgroup label="普通 RGB / 双目 USB 摄像头">
                            <option value="usb_mono">usb_mono (单目 USB RGB 摄像头)</option>
                            <option value="usb_sbs">usb_sbs (双目并排 USB 摄像头)</option>
                            <option value="usb_dual">usb_dual (双目双口 USB 摄像头)</option>
                            <option value="mujoco_camera">mujoco_camera (MuJoCo 仿真 RGB)</option>
                            <option value="mock_rgb">mock_rgb (合成单目 RGB 联调)</option>
                          </optgroup>
                        </select>
                      </label>

                      <label className="space-y-1">
                        <span className="text-slate-400">采集分辨率</span>
                        <select
                          aria-label={`${roleShort}采集分辨率`}
                          value={
                            RESOLUTION_PRESETS.some((r) => `${r.width}x${r.height}` === curResValue)
                              ? curResValue
                              : "custom"
                          }
                          onChange={(e) => {
                            const p = RESOLUTION_PRESETS.find((r) => `${r.width}x${r.height}` === e.target.value);
                            if (p) updateDraft(camId, { width: p.width, height: p.height });
                          }}
                          className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-100"
                        >
                          {RESOLUTION_PRESETS.map((p) => (
                            <option key={p.label} value={`${p.width}x${p.height}`}>
                              {p.label}
                            </option>
                          ))}
                          {!RESOLUTION_PRESETS.some((r) => `${r.width}x${r.height}` === curResValue) && (
                            <option value="custom">
                              自定义 ({draft.width} × {draft.height})
                            </option>
                          )}
                        </select>
                      </label>
                    </div>

                    {/* Row 2: Modality-Specific Device Binding */}
                    {isRgbd ? (
                      <div className="rounded-lg border border-sky-500/25 bg-sky-500/5 p-2.5 space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-medium text-sky-200">
                            RGB-D 深度相机设备绑定与有效量程
                          </span>
                          <span className="font-mono text-[10px] text-slate-400">
                            已探测深度相机：{depthDevices.length} 台
                          </span>
                        </div>
                        <div className="grid grid-cols-1 gap-2 sm:grid-cols-12">
                          <label className="sm:col-span-6 space-y-1">
                            <span className="text-slate-400">
                              设备序列号（双深度相机必选，单台可留空）
                            </span>
                            <input
                              aria-label={`${roleShort}深度相机序列号`}
                              value={draft.serial_number}
                              onChange={(e) => updateDraft(camId, { serial_number: e.target.value })}
                              placeholder="如 RealSense 序列号，留空自动匹配"
                              className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-[11px] text-slate-100"
                            />
                          </label>
                          <label className="sm:col-span-3 space-y-1">
                            <span className="text-slate-400">最小深度 (m)</span>
                            <input
                              type="number"
                              step={0.01}
                              min={0.02}
                              max={3.0}
                              aria-label={`${roleShort}最小有效深度`}
                              value={draft.min_depth_m}
                              onChange={(e) =>
                                updateDraft(camId, {
                                  min_depth_m: Math.max(0.02, Number(e.target.value) || 0.06),
                                })
                              }
                              className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1.5 font-mono text-[11px] text-slate-100"
                            />
                          </label>
                          <label className="sm:col-span-3 space-y-1">
                            <span className="text-slate-400">最大深度 (m)</span>
                            <input
                              type="number"
                              step={0.05}
                              min={0.15}
                              max={10.0}
                              aria-label={`${roleShort}最大有效深度`}
                              value={draft.max_depth_m}
                              onChange={(e) =>
                                updateDraft(camId, {
                                  max_depth_m: Math.max(0.15, Number(e.target.value) || 1.5),
                                })
                              }
                              className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1.5 font-mono text-[11px] text-slate-100"
                            />
                          </label>
                        </div>

                        {depthDevices.length > 0 && (
                          <div className="flex flex-wrap gap-1.5 pt-0.5">
                            {depthDevices.map((d, idx) => {
                              const sn = (d.serial_number || "").trim();
                              const isSelected = Boolean(sn) && draft.serial_number.trim() === sn;
                              const usedByOther = Boolean(sn) && otherDepthSerials.has(sn);
                              return (
                                <button
                                  key={`${d.driver}-${sn || idx}`}
                                  type="button"
                                  onClick={() =>
                                    updateDraft(camId, {
                                      driver: d.driver,
                                      serial_number: sn,
                                      min_depth_m: Number(d.min_depth_m.toFixed(2)),
                                      max_depth_m: Number(d.max_depth_m.toFixed(2)),
                                    })
                                  }
                                  className={`rounded border px-2 py-1 text-left font-mono text-[10px] transition ${
                                    isSelected
                                      ? "border-sky-400 bg-sky-500/20 text-sky-100"
                                      : usedByOther
                                        ? "border-amber-500/40 bg-amber-500/10 text-amber-200 hover:border-amber-400"
                                        : "border-slate-700 bg-slate-900 text-slate-200 hover:border-sky-400"
                                  }`}
                                >
                                  {d.model}
                                  {sn ? ` · SN:${sn}` : ""}
                                  {` · ${Math.round(d.min_depth_m * 100)}-${Math.round(d.max_depth_m * 100)}cm`}
                                  {usedByOther ? " (另一镜头已用)" : ""}
                                  {!d.sdk_available ? " (缺少 SDK)" : ""}
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    ) : isUsb ? (
                      <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-2.5 space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-medium text-slate-200">
                            {isDualUsb
                              ? `${roleShort}双口 USB 设备号 (/dev/videoN)`
                              : `${roleShort} USB 摄像头设备号 (/dev/videoN)`}
                          </span>
                          <span className="font-mono text-[10px] text-slate-400">
                            可用视频流节点：{captureDevices.length} 个（共 {usbDevices.length} 个）
                          </span>
                        </div>
                        <div className="flex items-center gap-2">
                          <select
                            aria-label={`${roleShort} USB 摄像头设备号`}
                            value={draft.device}
                            onChange={(e) => updateDraft(camId, { device: Number(e.target.value) })}
                            className="flex-1 rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-[11px] text-slate-100"
                          >
                            {!hasLeftInOptions && (
                              <option value={draft.device}>
                                /dev/video{draft.device} (当前配置)
                              </option>
                            )}
                            {orderedUsbOptions.map((d) => {
                              const usedByOther = otherUsbIndices.has(d.index);
                              const isBlocked = d.is_capture === false || Boolean(d.is_depth_camera);
                              const prefix = d.is_depth_camera ? "⛔ " : d.is_capture === false ? "✗ " : "✓ ";
                              return (
                                <option
                                  key={d.index}
                                  value={d.index}
                                  disabled={isBlocked}
                                >
                                  {prefix}
                                  {d.label}
                                  {usedByOther && !isBlocked ? " [另一镜头已占]" : ""}
                                </option>
                              );
                            })}
                          </select>
                          <input
                            type="number"
                            min={0}
                            max={64}
                            aria-label={`${roleShort} USB 设备编号`}
                            title="直接输入 Linux /dev/videoN 编号"
                            value={draft.device}
                            onChange={(e) =>
                              updateDraft(camId, {
                                device: Math.max(0, Math.min(64, Number(e.target.value) || 0)),
                              })
                            }
                            className="w-20 rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-center font-mono text-slate-100"
                          />
                        </div>

                        {isDualUsb && (
                          <div className="space-y-1 pt-1">
                            <span className="text-slate-400">右目 USB 设备号 (/dev/videoN)</span>
                            <div className="flex items-center gap-2">
                              <select
                                aria-label={`${roleShort}右目 USB 设备号`}
                                value={draft.right_device}
                                onChange={(e) => updateDraft(camId, { right_device: Number(e.target.value) })}
                                className="flex-1 rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-[11px] text-slate-100"
                              >
                                {!hasRightInOptions && (
                                  <option value={draft.right_device}>
                                    /dev/video{draft.right_device} (当前配置)
                                  </option>
                                )}
                                {orderedUsbOptions.map((d) => {
                                  const isBlocked = d.is_capture === false || Boolean(d.is_depth_camera);
                                  const prefix = d.is_depth_camera ? "⛔ " : d.is_capture === false ? "✗ " : "✓ ";
                                  return (
                                    <option key={d.index} value={d.index} disabled={isBlocked}>
                                      {prefix}
                                      {d.label}
                                    </option>
                                  );
                                })}
                              </select>
                              <input
                                type="number"
                                min={0}
                                max={64}
                                aria-label={`${roleShort}右目 USB 设备编号`}
                                value={draft.right_device}
                                onChange={(e) =>
                                  updateDraft(camId, {
                                    right_device: Math.max(0, Math.min(64, Number(e.target.value) || 0)),
                                  })
                                }
                                className="w-20 rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-center font-mono text-slate-100"
                              />
                            </div>
                          </div>
                        )}
                      </div>
                    ) : (
                      <div className="rounded-lg border border-purple-500/25 bg-purple-500/5 px-3 py-2 text-[11px] text-purple-200">
                        仿真摄像头驱动：<span className="font-mono">{draft.driver}</span>
                        {draft.camera_name ? (
                          <>
                            {" "}
                            · 视角 <span className="font-mono">{draft.camera_name}</span>
                          </>
                        ) : null}
                        （仿真模式无需绑定 Linux /dev/videoN 设备号）
                      </div>
                    )}

                    {/* Row 3: FPS Slider + Presets */}
                    <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-2.5 space-y-1.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-slate-300 font-medium">目标采集帧率 (FPS)</span>
                        <span className="font-mono text-[11px] text-sky-300">
                          当前配置: {draft.fps} fps
                          {liveMeasuredFps > 0
                            ? ` · 实测 ${liveMeasuredFps.toFixed(1)} fps`
                            : stats?.has_live_frame
                              ? ` · 协商 ${liveReportedFps} fps`
                              : ""}
                        </span>
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <input
                          type="range"
                          aria-label={`${roleShort}目标帧率`}
                          min={1}
                          max={60}
                          step={1}
                          value={draft.fps}
                          onChange={(e) =>
                            updateDraft(camId, {
                              fps: Math.max(1, Math.min(60, Number(e.target.value) || 15)),
                            })
                          }
                          className="h-2 flex-1 min-w-[120px] cursor-pointer accent-sky-500"
                        />
                        <input
                          type="number"
                          aria-label={`${roleShort}目标帧率数值`}
                          min={1}
                          max={60}
                          value={draft.fps}
                          onChange={(e) =>
                            updateDraft(camId, {
                              fps: Math.max(1, Math.min(60, Number(e.target.value) || 1)),
                            })
                          }
                          className="w-16 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-center font-mono text-slate-100"
                        />
                        <div className="flex flex-wrap items-center gap-1">
                          {FPS_PRESETS.map((presetFps) => (
                            <button
                              key={presetFps}
                              type="button"
                              onClick={() => updateDraft(camId, { fps: presetFps })}
                              className={`rounded border px-2 py-0.5 font-mono text-[10px] ${
                                draft.fps === presetFps
                                  ? "border-sky-400 bg-sky-500/20 text-sky-200"
                                  : "border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700"
                              }`}
                            >
                              {presetFps}
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>

                    {/* Row 4: Independent Actions */}
                    <div className="flex flex-wrap items-center gap-2 pt-0.5">
                      <button
                        type="button"
                        disabled={isSaving || busyPreset}
                        onClick={() => void saveCameraSlot(camId)}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
                      >
                        <Save className="h-3.5 w-3.5" />
                        {isSaving ? "保存中..." : `保存${roleShort}配置`}
                      </button>
                      <button
                        type="button"
                        disabled={isCapturing || isSaving}
                        onClick={() => void handleCaptureSlot(camId)}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-50"
                      >
                        <Camera className="h-3.5 w-3.5" />
                        {isCapturing ? "抓拍中..." : "抓拍测试"}
                      </button>
                      <button
                        type="button"
                        disabled={isSaving}
                        onClick={async () => {
                          if (!isLive && dirtyIds[camId]) {
                            const ok = await saveCameraSlot(camId, true);
                            if (!ok) return;
                          }
                          setDepthPreviewIds((prev) => ({ ...prev, [camId]: false }));
                          setLiveIds((prev) => ({ ...prev, [camId]: !prev[camId] }));
                          setStreamNonces((prev) => ({ ...prev, [camId]: (prev[camId] || 0) + 1 }));
                        }}
                        className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-medium disabled:opacity-50 ${
                          isLive
                            ? "border-amber-500/40 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25"
                            : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
                        }`}
                      >
                        {isLive ? (
                          <>
                            <Square className="h-3 w-3" /> 停止实时流
                          </>
                        ) : (
                          <>
                            <Play className="h-3 w-3" /> 开启实时流预览
                          </>
                        )}
                      </button>
                      {isRgbd && (
                        <button
                          type="button"
                          disabled={isSaving}
                          onClick={async () => {
                            if (!showDepth && dirtyIds[camId]) {
                              const ok = await saveCameraSlot(camId, true);
                              if (!ok) return;
                            }
                            setLiveIds((prev) => ({ ...prev, [camId]: false }));
                            setDepthPreviewIds((prev) => ({ ...prev, [camId]: !prev[camId] }));
                            setDepthNonces((prev) => ({ ...prev, [camId]: (prev[camId] || 0) + 1 }));
                          }}
                          className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-medium disabled:opacity-50 ${
                            showDepth
                              ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25"
                              : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
                          }`}
                        >
                          {showDepth ? "切回 RGB 画面" : "查看深度伪彩图"}
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Right 5-col: Independent Live Preview Box */}
                  <div className="lg:col-span-5">
                    <div className="flex h-full min-h-[210px] flex-col items-center justify-center overflow-hidden rounded-lg border border-slate-800 bg-slate-950 p-2">
                      {showDepth ? (
                        <div className="w-full space-y-1.5">
                          <img
                            key={depthNonces[camId] || 0}
                            src={`/api/v1/hardware/camera/depth-preview?camera_id=${encodeURIComponent(camId)}&v=${depthNonces[camId] || 0}`}
                            alt={`${roleShort}深度伪彩图`}
                            className="max-h-[235px] w-full rounded bg-black object-contain"
                          />
                          <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] font-mono text-emerald-300">
                            <span>
                              DEPTH COLORMAP · {draft.driver} ({draft.min_depth_m}–{draft.max_depth_m}m)
                            </span>
                            <button
                              type="button"
                              onClick={() =>
                                setDepthNonces((prev) => ({ ...prev, [camId]: (prev[camId] || 0) + 1 }))
                              }
                              className="underline hover:text-emerald-200"
                            >
                              刷新深度帧
                            </button>
                          </div>
                        </div>
                      ) : isLive ? (
                        <div className="w-full space-y-1.5">
                          <LiveStreamImage
                            src={`/api/v1/hardware/camera/stream?camera_id=${encodeURIComponent(camId)}&fps=${Math.min(30, Math.max(1, draft.fps))}&v=${streamNonces[camId] || 0}`}
                            alt={`${roleShort}实时画面`}
                            className="max-h-[235px] w-full rounded bg-black object-contain"
                          />
                          <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] font-mono text-emerald-300">
                            <span>
                              LIVE · {liveWidth}×{liveHeight}
                              {liveMeasuredFps > 0
                                ? ` @ ${liveMeasuredFps.toFixed(1)} fps`
                                : ` @ ${liveReportedFps} fps`}
                              {liveFourcc ? ` (${liveFourcc})` : ""}
                            </span>
                            <span>
                              {isUsb
                                ? `/dev/video${draft.device}`
                                : isRgbd && draft.serial_number.trim()
                                  ? `SN:${draft.serial_number.trim()}`
                                  : draft.driver}
                            </span>
                          </div>
                        </div>
                      ) : capRes?.ok && capRes.data.preview_url ? (
                        <div className="w-full space-y-1.5">
                          <img
                            src={`${capRes.data.preview_url}?v=${previewNonces[camId] || 0}`}
                            alt={`${roleShort}抓拍画面`}
                            className="max-h-[235px] w-full rounded bg-black object-contain"
                          />
                          <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] font-mono text-slate-400">
                            <span>
                              采集 {capRes.data.capture_width ?? capRes.data.width}×
                              {capRes.data.capture_height ?? capRes.data.height}
                              {capRes.data.reported_fps ? ` @ ${capRes.data.reported_fps} fps` : ""} ·{" "}
                              {typeof capRes.data.device === "number"
                                ? `/dev/video${capRes.data.device}`
                                : capRes.data.source || draft.driver}
                            </span>
                            <span>
                              预览 {capRes.data.width}×{capRes.data.height}
                              {capRes.data.bytes_size
                                ? ` · ${(capRes.data.bytes_size / 1024).toFixed(1)} KB`
                                : ""}
                            </span>
                          </div>
                        </div>
                      ) : (
                        <div className="text-center text-[11px] text-slate-500 px-3 py-6 space-y-1">
                          <div>
                            {isRgbd
                              ? `确认${roleShort}深度相机驱动与序列号后，点击「抓拍测试」「开启实时流预览」或「查看深度伪彩图」验证画面。`
                              : isUsb
                                ? `为${roleShort}摄像头选择带「✓」的 /dev/videoN 后，点击「抓拍测试」或「开启实时流预览」验证画面。`
                                : `点击「抓拍测试」或「开启实时流预览」验证${roleShort}仿真镜头画面。`}
                          </div>
                          {node.reason && node.status !== "online" && (
                            <div className="text-amber-300/90 text-[10px]">{node.reason}</div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};

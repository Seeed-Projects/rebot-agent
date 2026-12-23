import React, { useCallback, useEffect, useState } from "react";
import { AlertCircle, Camera, CheckCircle2, Play, RefreshCw, Save, Square } from "lucide-react";
import {
  api,
  type CameraCaptureToolResponse,
  type CameraLiveStats,
  type CameraSourceType,
  type CameraStreamConfig,
  type DepthCameraDeviceInfo,
  type DepthCameraDriverSpec,
  type UsbVideoDevice,
} from "../api/client";

interface Props {
  onRefreshGlobal?: () => void;
}

const RESOLUTION_PRESETS: Array<{ label: string; width: number; height: number }> = [
  { label: "640 × 480 (推荐稳定 · 跟拍低延迟)", width: 640, height: 480 },
  { label: "1280 × 720 (HD · MJPG)", width: 1280, height: 720 },
  { label: "1920 × 1080 (FHD · MJPG)", width: 1920, height: 1080 },
];

const FPS_PRESETS: number[] = [10, 15, 20, 30, 60];

export const CameraDevicePanel: React.FC<Props> = ({ onRefreshGlobal }) => {
  const [camCfg, setCamCfg] = useState<CameraStreamConfig | null>(null);
  const [camStats, setCamStats] = useState<CameraLiveStats | null>(null);
  const [usbDevices, setUsbDevices] = useState<UsbVideoDevice[]>([]);
  const [depthDevices, setDepthDevices] = useState<DepthCameraDeviceInfo[]>([]);
  const [depthDrivers, setDepthDrivers] = useState<DepthCameraDriverSpec[]>([]);
  const [showDepthPreview, setShowDepthPreview] = useState(false);
  const [depthPreviewNonce, setDepthPreviewNonce] = useState(0);
  const [cameraInstalled, setCameraInstalled] = useState(true);
  const [cameraStatus, setCameraStatus] = useState("unknown");
  const [busy, setBusy] = useState(false);
  const [capturing, setCapturing] = useState(false);
  const [livePreview, setLivePreview] = useState(false);
  const [streamKey, setStreamKey] = useState(0);
  const [notice, setNotice] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [captureRes, setCaptureRes] = useState<CameraCaptureToolResponse | null>(null);
  const [previewNonce, setPreviewNonce] = useState(0);

  const loadCamera = useCallback(async () => {
    try {
      const res = await api.getHardwareCamera();
      setCamCfg(res.camera_config);
      if (res.camera_stats) {
        setCamStats(res.camera_stats);
      }
      setUsbDevices(res.usb_devices || []);
      setDepthDevices(res.depth_cameras || []);
      setDepthDrivers(res.depth_status?.registered_drivers || []);
      setCameraInstalled(res.camera_installed);
      setCameraStatus(res.camera_status);
    } catch (err) {
      setNotice({ kind: "err", text: `加载摄像头配置失败：${String(err)}` });
    }
  }, []);

  const pollCameraStats = useCallback(async () => {
    try {
      const res = await api.getHardwareCamera();
      if (res.camera_stats) {
        setCamStats(res.camera_stats);
      }
      setCameraStatus(res.camera_status);
    } catch {
      // Ignore transient poll errors during live stream
    }
  }, []);

  useEffect(() => {
    void loadCamera();
  }, [loadCamera]);

  // Periodically refresh actual resolution & measured FPS without overwriting user's form draft
  useEffect(() => {
    const intervalMs = livePreview ? 1000 : 3000;
    const timer = setInterval(() => void pollCameraStats(), intervalMs);
    return () => clearInterval(timer);
  }, [livePreview, pollCameraStats]);

  if (!camCfg) {
    return null;
  }

  const isUsb = camCfg.source_type === "usb_mono" || camCfg.source_type === "usb_sbs" || camCfg.source_type === "usb_dual";
  const isDual = camCfg.source_type === "usb_dual";
  const isDepthSource =
    camCfg.source_type === "realsense_rgbd" ||
    camCfg.source_type === "depth_camera" ||
    camCfg.source_type === "mujoco_wrist_rgbd" ||
    camCfg.source_type === "mujoco_overhead_rgbd" ||
    camCfg.source_type === "mock_rgbd";

  const handleSave = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const res = await api.updateHardwareCamera({
        source_type: camCfg.source_type,
        left_device: camCfg.left_device,
        right_device: camCfg.right_device,
        depth_camera_id: camCfg.depth_camera_id || "camera",
        depth_driver: camCfg.depth_driver || "",
        depth_serial: camCfg.depth_serial || "",
        width: camCfg.width,
        height: camCfg.height,
        fps: camCfg.fps,
      });
      setCamCfg(res.camera_config);
      if (res.camera_stats) {
        setCamStats(res.camera_stats);
      }
      setUsbDevices(res.usb_devices || []);
      setDepthDevices(res.depth_cameras || []);
      setDepthDrivers(res.depth_status?.registered_drivers || []);
      setCameraStatus(res.camera_status);
      setStreamKey((k) => k + 1);
      setDepthPreviewNonce((n) => n + 1);
      const devSummary =
        res.camera_config.source_type === "usb_dual"
          ? `/dev/video${res.camera_config.left_device} & /dev/video${res.camera_config.right_device}`
          : res.camera_config.source_type.startsWith("usb")
            ? `/dev/video${res.camera_config.left_device}`
            : res.camera_config.depth_serial
              ? `${res.camera_config.depth_driver || res.camera_config.source_type} (${res.camera_config.depth_serial})`
              : res.camera_config.source_type;
      setNotice({
        kind: "ok",
        text: `摄像头配置已保存并持久化（${res.camera_config.source_type} · ${devSummary} · ${res.camera_config.width}×${res.camera_config.height} @ ${res.camera_config.fps} fps），相机标定页、RGB-D 抓放与 camera_capture 将自动共享单管线配置。`,
      });
      onRefreshGlobal?.();
    } catch (err) {
      setNotice({ kind: "err", text: `保存摄像头配置失败：${String(err)}` });
    } finally {
      setBusy(false);
    }
  };

  const handleCapture = async () => {
    setCapturing(true);
    setNotice(null);
    try {
      await api.updateHardwareCamera({
        source_type: camCfg.source_type,
        left_device: camCfg.left_device,
        right_device: camCfg.right_device,
        depth_camera_id: camCfg.depth_camera_id || "camera",
        depth_driver: camCfg.depth_driver || "",
        depth_serial: camCfg.depth_serial || "",
        width: camCfg.width,
        height: camCfg.height,
        fps: camCfg.fps,
      });
      const res = await api.captureHardwareCamera({
        view: camCfg.camera_mode === "stereo" ? "stereo" : "primary",
        max_width: 640,
        save_snapshot: true,
      });
      setCaptureRes(res);
      if (res.camera_stats) {
        setCamStats(res.camera_stats);
      }
      setPreviewNonce((n) => n + 1);
      setLivePreview(false);
      if (res.ok) {
        setNotice({ kind: "ok", text: res.message || "已抓取实时摄像头画面。" });
      } else {
        setNotice({
          kind: "err",
          text: res.message || "抓拍失败，请检查设备号或分辨率。",
        });
      }
      onRefreshGlobal?.();
    } catch (err) {
      setNotice({ kind: "err", text: `抓拍画面失败：${String(err)}` });
    } finally {
      setCapturing(false);
    }
  };

  const captureDevices = usbDevices.filter((d) => d.is_capture !== false);
  const metadataDevices = usbDevices.filter((d) => d.is_capture === false);
  const orderedOptions: UsbVideoDevice[] = usbDevices.length
    ? [...captureDevices, ...metadataDevices]
    : [
        { index: 0, path: "/dev/video0", label: "/dev/video0", is_capture: true },
        { index: 2, path: "/dev/video2", label: "/dev/video2", is_capture: true },
        { index: 4, path: "/dev/video4", label: "/dev/video4", is_capture: true },
      ];

  const hasLeftInOptions = orderedOptions.some((d) => d.index === camCfg.left_device);
  const hasRightInOptions = orderedOptions.some((d) => d.index === camCfg.right_device);
  const curResValue = `${camCfg.width}x${camCfg.height}`;
  const liveWidth = camStats?.actual_width ?? camCfg.width;
  const liveHeight = camStats?.actual_height ?? camCfg.height;
  const liveReportedFps = camStats?.reported_fps ?? camCfg.fps;
  const liveMeasuredFps = camStats?.measured_fps ?? 0;
  const liveFourcc = camStats?.fourcc || "";

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Camera className="h-4 w-4 text-sky-400" />
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              摄像头 / RGB-D 深度相机配置与实时预览 (标定 / 抓放共用单管线)
            </h3>
            <p className="text-[11px] text-slate-400">
              统一管理 USB 摄像头与 RealSense D405 / D4xx / Orbbec / ROS 2 / MuJoCo 深度相机，单管线复用避免 USB 争用。
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <span
            className="rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-0.5 font-mono text-[10px] text-sky-200"
            title="当前画面实际分辨率、驱动协商帧率与实测采集帧率"
          >
            画面 {liveWidth}×{liveHeight} · 目标 {camCfg.fps} fps
            {camStats?.has_live_frame ? ` · 协商 ${liveReportedFps} fps` : ""}
            {liveMeasuredFps > 0 ? ` · 实测 ${liveMeasuredFps.toFixed(1)} fps` : ""}
            {liveFourcc ? ` · ${liveFourcc}` : ""}
          </span>
          <span
            className={`rounded-full border px-2 py-0.5 font-mono text-[10px] ${
              !cameraInstalled
                ? "border-slate-700 bg-slate-800 text-slate-400"
                : cameraStatus === "online"
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : "border-amber-500/30 bg-amber-500/10 text-amber-300"
            }`}
          >
            {cameraInstalled ? cameraStatus : "not_installed"}
          </span>
          <button
            type="button"
            disabled={busy}
            onClick={() => void loadCamera()}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-slate-700 disabled:opacity-50"
          >
            <RefreshCw className="h-3 w-3 text-sky-400" /> 刷新设备
          </button>
        </div>
      </div>

      {notice && (
        <div
          className={`flex items-start gap-1.5 rounded-lg border px-3 py-1.5 text-[11px] ${
            notice.kind === "ok"
              ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
              : "border-rose-500/40 bg-rose-500/10 text-rose-200"
          }`}
        >
          {notice.kind === "ok" ? (
            <CheckCircle2 className="h-3.5 w-3.5 mt-0.5 shrink-0" />
          ) : (
            <AlertCircle className="h-3.5 w-3.5 mt-0.5 shrink-0" />
          )}
          <span>{notice.text}</span>
        </div>
      )}

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
        <div className="lg:col-span-7 space-y-2.5">
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            <label className="space-y-1">
              <span className="text-slate-400">摄像头类型与数据源</span>
              <select
                value={camCfg.source_type}
                onChange={(e) => {
                  const nextSrc = e.target.value as CameraSourceType;
                  setCamCfg({
                    ...camCfg,
                    source_type: nextSrc,
                    camera_mode:
                      nextSrc === "usb_sbs" || nextSrc === "usb_dual" || nextSrc === "mock_stereo"
                        ? "stereo"
                        : "monocular",
                    depth_driver:
                      nextSrc === "realsense_rgbd"
                        ? camCfg.depth_driver || "realsense_d405"
                        : nextSrc === "mujoco_wrist_rgbd"
                          ? "mujoco_wrist_rgbd"
                          : nextSrc === "mujoco_overhead_rgbd"
                            ? "mujoco_overhead_rgbd"
                            : nextSrc === "mock_rgbd"
                              ? "mock_rgbd"
                              : camCfg.depth_driver || "",
                  });
                }}
                className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
              >
                <option value="realsense_rgbd">Intel RealSense 深度相机 (D405 / D435 / D455)</option>
                <option value="depth_camera">通用多厂商深度相机 (Orbbec / ROS 2 / 自定义驱动)</option>
                <option value="mujoco_wrist_rgbd">MuJoCo 腕部 RGB-D 深度仿真相机 (mujoco_wrist_rgbd)</option>
                <option value="mujoco_overhead_rgbd">MuJoCo 全局俯视 RGB-D 仿真相机 (mujoco_overhead_rgbd)</option>
                <option value="mock_rgbd">合成 RGB-D 深度相机 (mock_rgbd · 离线联调)</option>
                <option value="usb_mono">单目 USB 摄像头 (usb_mono)</option>
                <option value="usb_sbs">双目并排 USB 摄像头 (usb_sbs)</option>
                <option value="usb_dual">双目双口 USB 摄像头 (usb_dual)</option>
                <option value="mujoco_wrist">MuJoCo 腕部仿真相机 (mujoco_wrist)</option>
                <option value="mujoco_overhead">MuJoCo 俯视仿真相机 (mujoco_overhead)</option>
                <option value="mujoco_side">MuJoCo 第三人称仿真相机 (mujoco_side)</option>
                <option value="mock_mono">仿真单目相机 (mock_mono · 离线标定)</option>
                <option value="mock_stereo">仿真双目相机 (mock_stereo · 离线标定)</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-slate-400">采集分辨率</span>
              <select
                value={RESOLUTION_PRESETS.some((r) => `${r.width}x${r.height}` === curResValue) ? curResValue : "custom"}
                onChange={(e) => {
                  const preset = RESOLUTION_PRESETS.find((r) => `${r.width}x${r.height}` === e.target.value);
                  if (preset) {
                    setCamCfg({ ...camCfg, width: preset.width, height: preset.height });
                  }
                }}
                className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
              >
                {RESOLUTION_PRESETS.map((p) => (
                  <option key={p.label} value={`${p.width}x${p.height}`}>
                    {p.label}
                  </option>
                ))}
                {!RESOLUTION_PRESETS.some((r) => `${r.width}x${r.height}` === curResValue) && (
                  <option value="custom">
                    自定义 ({camCfg.width} × {camCfg.height})
                  </option>
                )}
              </select>
            </label>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-slate-300 font-medium">目标采集帧率 (FPS)</span>
              <span className="font-mono text-[11px] text-sky-300">
                当前配置: {camCfg.fps} fps
                {liveMeasuredFps > 0
                  ? ` · 实测 ${liveMeasuredFps.toFixed(1)} fps`
                  : camStats?.has_live_frame
                    ? ` · 驱动协商 ${liveReportedFps} fps`
                    : ""}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <input
                type="range"
                aria-label="摄像头目标帧率"
                min={1}
                max={60}
                step={1}
                value={camCfg.fps}
                onChange={(e) => {
                  const nextFps = Math.max(1, Math.min(60, Number(e.target.value) || 15));
                  setCamCfg({ ...camCfg, fps: nextFps });
                }}
                className="h-2 flex-1 min-w-[140px] cursor-pointer accent-sky-500"
              />
              <input
                type="number"
                aria-label="摄像头目标帧率数值"
                min={1}
                max={60}
                value={camCfg.fps}
                onChange={(e) => {
                  const nextFps = Math.max(1, Math.min(60, Number(e.target.value) || 1));
                  setCamCfg({ ...camCfg, fps: nextFps });
                }}
                className="w-16 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-center font-mono text-slate-100"
              />
              <div className="flex flex-wrap items-center gap-1">
                {FPS_PRESETS.map((presetFps) => (
                  <button
                    key={presetFps}
                    type="button"
                    onClick={() => setCamCfg({ ...camCfg, fps: presetFps })}
                    className={`rounded border px-2 py-0.5 font-mono text-[10px] ${
                      camCfg.fps === presetFps
                        ? "border-sky-400 bg-sky-500/20 text-sky-200"
                        : "border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700"
                    }`}
                  >
                    {presetFps}
                  </button>
                ))}
              </div>
            </div>
            <div className="text-[10px] text-slate-500">
              调整帧率后点击「保存设备配置」或直接开启实时流即生效；高帧率视觉跟拍推荐 640×480 @ 30 fps（实际帧率以 USB 摄像头 MJPG 硬件支持为准）。
            </div>
          </div>

          {isDepthSource && (
            <div className="rounded-lg border border-sky-500/25 bg-sky-500/5 p-2.5 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-medium text-sky-200">RGB-D 深度相机驱动与设备选择</span>
                <span className="font-mono text-[10px] text-slate-400">
                  已探测深度相机：{depthDevices.length} 台
                </span>
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <label className="space-y-1">
                  <span className="text-slate-400">深度相机驱动 (driver)</span>
                  <select
                    value={camCfg.depth_driver || "realsense_d405"}
                    onChange={(e) => setCamCfg({ ...camCfg, depth_driver: e.target.value })}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-[11px] text-slate-100"
                  >
                    <option value="realsense_d405">realsense_d405 (RealSense D405 · 7–55cm)</option>
                    <option value="realsense">realsense (RealSense D415 / D435i / D455)</option>
                    <option value="orbbec">orbbec (奥比中光 Gemini 2 / Femto)</option>
                    <option value="ros2_rgbd">ros2_rgbd (ROS 2 RGB-D 话题桥接)</option>
                    <option value="mujoco_wrist_rgbd">mujoco_wrist_rgbd (MuJoCo 腕部深度)</option>
                    <option value="mujoco_overhead_rgbd">mujoco_overhead_rgbd (MuJoCo 全局俯视深度)</option>
                    <option value="mock_rgbd">mock_rgbd (合成深度相机)</option>
                    {depthDrivers
                      .filter(
                        (d) =>
                          ![
                            "realsense",
                            "orbbec",
                            "ros2_rgbd",
                            "mujoco_rgbd",
                            "mock_rgbd",
                          ].includes(d.driver_id)
                      )
                      .map((d) => (
                        <option key={d.driver_id} value={d.driver_id}>
                          {d.driver_id} ({d.label})
                        </option>
                      ))}
                  </select>
                </label>

                <label className="space-y-1">
                  <span className="text-slate-400">设备序列号 (留空自动匹配)</span>
                  <input
                    value={camCfg.depth_serial || ""}
                    onChange={(e) => setCamCfg({ ...camCfg, depth_serial: e.target.value })}
                    placeholder="如 RealSense 序列号，留空自动"
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-[11px] text-slate-100"
                  />
                </label>
              </div>
              {depthDevices.length > 0 && (
                <div className="flex flex-wrap gap-1.5 pt-0.5">
                  {depthDevices.map((d, idx) => (
                    <button
                      key={`${d.driver}-${d.serial_number || idx}`}
                      type="button"
                      onClick={() =>
                        setCamCfg({
                          ...camCfg,
                          depth_driver: d.driver,
                          depth_serial: d.serial_number || "",
                        })
                      }
                      className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-left font-mono text-[10px] text-slate-200 hover:border-sky-400"
                    >
                      {d.model}
                      {d.serial_number ? ` · SN:${d.serial_number}` : ""}
                      {` · ${Math.round(d.min_depth_m * 100)}-${Math.round(d.max_depth_m * 100)}cm`}
                      {!d.sdk_available ? " (缺少 SDK)" : ""}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {isUsb && (
            <div className="space-y-2">
              <div className="space-y-1">
                <span className="text-slate-400">
                  {isDual ? "左目 USB 设备号 (/dev/videoN)" : "USB 摄像头设备号 (/dev/videoN)"}
                </span>
                <div className="flex items-center gap-2">
                  <select
                    value={camCfg.left_device}
                    onChange={(e) => setCamCfg({ ...camCfg, left_device: Number(e.target.value) })}
                    className="flex-1 rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-[11px] text-slate-100"
                  >
                    {!hasLeftInOptions && (
                      <option value={camCfg.left_device}>
                        /dev/video{camCfg.left_device} (当前配置)
                      </option>
                    )}
                    {orderedOptions.map((d) => (
                      <option key={d.index} value={d.index} disabled={d.is_capture === false}>
                        {d.is_capture === false ? "✗ " : "✓ "}
                        {d.label}
                      </option>
                    ))}
                  </select>
                  <input
                    type="number"
                    min={0}
                    max={64}
                    aria-label="USB 摄像头设备号"
                    title="直接输入 Linux /dev/videoN 编号"
                    value={camCfg.left_device}
                    onChange={(e) => {
                      const v = Math.max(0, Math.min(64, Number(e.target.value) || 0));
                      setCamCfg({ ...camCfg, left_device: v });
                    }}
                    className="w-20 rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-center font-mono text-slate-100"
                  />
                </div>
              </div>

              {isDual && (
                <div className="space-y-1">
                  <span className="text-slate-400">右目 USB 设备号 (/dev/videoN)</span>
                  <div className="flex items-center gap-2">
                    <select
                      value={camCfg.right_device}
                      onChange={(e) => setCamCfg({ ...camCfg, right_device: Number(e.target.value) })}
                      className="flex-1 rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-[11px] text-slate-100"
                    >
                      {!hasRightInOptions && (
                        <option value={camCfg.right_device}>
                          /dev/video{camCfg.right_device} (当前配置)
                        </option>
                      )}
                      {orderedOptions.map((d) => (
                        <option key={d.index} value={d.index} disabled={d.is_capture === false}>
                          {d.is_capture === false ? "✗ " : "✓ "}
                          {d.label}
                        </option>
                      ))}
                    </select>
                    <input
                      type="number"
                      min={0}
                      max={64}
                      aria-label="右目 USB 摄像头设备号"
                      value={camCfg.right_device}
                      onChange={(e) => {
                        const v = Math.max(0, Math.min(64, Number(e.target.value) || 0));
                        setCamCfg({ ...camCfg, right_device: v });
                      }}
                      className="w-20 rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-center font-mono text-slate-100"
                    />
                  </div>
                </div>
              )}
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2 pt-1">
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleSave()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
            >
              <Save className="h-3.5 w-3.5" /> 保存设备配置
            </button>
            <button
              type="button"
              disabled={capturing || !cameraInstalled}
              onClick={() => void handleCapture()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-50"
            >
              <Camera className="h-3.5 w-3.5" /> {capturing ? "抓拍中..." : "抓拍测试"}
            </button>
            <button
              type="button"
              disabled={!cameraInstalled}
              onClick={async () => {
                if (!livePreview) {
                  await handleSave();
                }
                setLivePreview((v) => !v);
                setStreamKey((k) => k + 1);
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-medium disabled:opacity-50 ${
                livePreview
                  ? "border-amber-500/40 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25"
                  : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
              }`}
            >
              {livePreview ? (
                <>
                  <Square className="h-3 w-3" /> 停止实时流
                </>
              ) : (
                <>
                  <Play className="h-3 w-3" /> 开启实时流预览
                </>
              )}
            </button>
            {isDepthSource && (
              <button
                type="button"
                disabled={!cameraInstalled}
                onClick={async () => {
                  if (!showDepthPreview) {
                    await handleSave();
                  }
                  setShowDepthPreview((v) => !v);
                  setDepthPreviewNonce((n) => n + 1);
                }}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-medium disabled:opacity-50 ${
                  showDepthPreview
                    ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25"
                    : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
                }`}
              >
                {showDepthPreview ? "切回 RGB 画面" : "查看深度伪彩图"}
              </button>
            )}
            <span className="text-[11px] text-slate-500">
              {isDepthSource
                ? `已探测深度相机：${depthDevices.length} 台`
                : `可用视频流节点：${captureDevices.length} 个（共 ${usbDevices.length} 个 /dev/video*）`}
            </span>
          </div>
        </div>

        <div className="lg:col-span-5">
          <div className="flex h-full min-h-[175px] flex-col items-center justify-center overflow-hidden rounded-lg border border-slate-800 bg-slate-950 p-2">
            {showDepthPreview && isDepthSource ? (
              <div className="w-full space-y-1.5">
                <img
                  key={depthPreviewNonce}
                  src={`/api/v1/hardware/camera/depth-preview?camera_id=${encodeURIComponent(camCfg.depth_camera_id || "camera")}&v=${depthPreviewNonce}`}
                  alt="Depth Colormap Preview"
                  className="max-h-[210px] w-full rounded object-contain"
                />
                <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] font-mono text-emerald-300">
                  <span>DEPTH COLORMAP · {camCfg.depth_driver || camCfg.source_type}</span>
                  <button
                    type="button"
                    onClick={() => setDepthPreviewNonce((n) => n + 1)}
                    className="underline hover:text-emerald-200"
                  >
                    刷新深度帧
                  </button>
                </div>
              </div>
            ) : livePreview ? (
              <div className="w-full space-y-1.5">
                <img
                  key={streamKey}
                  src={`/api/v1/calibration/camera/stream?overlay=false&v=${streamKey}`}
                  alt="Live USB Camera Stream"
                  className="max-h-[210px] w-full rounded object-contain"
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
                    {camCfg.source_type} · {isUsb ? `/dev/video${camCfg.left_device}` : camCfg.camera_mode}
                  </span>
                </div>
              </div>
            ) : captureRes?.ok && captureRes.data.preview_url ? (
              <div className="w-full space-y-1.5">
                <img
                  src={`${captureRes.data.preview_url}?v=${previewNonce}`}
                  alt="Captured USB Camera Frame"
                  className="max-h-[210px] w-full rounded object-contain"
                />
                <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] font-mono text-slate-400">
                  <span>
                    采集 {captureRes.data.capture_width ?? captureRes.data.width}×
                    {captureRes.data.capture_height ?? captureRes.data.height}
                    {captureRes.data.reported_fps ? ` @ ${captureRes.data.reported_fps} fps` : ""} ·{" "}
                    {typeof captureRes.data.device === "number"
                      ? `/dev/video${captureRes.data.device}`
                      : captureRes.data.source}
                  </span>
                  <span>
                    预览 {captureRes.data.width}×{captureRes.data.height}
                    {captureRes.data.bytes_size ? ` · ${(captureRes.data.bytes_size / 1024).toFixed(1)} KB` : ""}
                  </span>
                </div>
              </div>
            ) : (
              <div className="text-center text-[11px] text-slate-500 px-3 py-6">
                选择带「✓」的视频流设备号后，点击「抓拍测试」或「开启实时流预览」即可立即验证画面。
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

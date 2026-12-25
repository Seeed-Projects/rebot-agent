import React, { useCallback, useEffect, useState } from "react";
import {
  Camera,
  CheckCircle2,
  Download,
  Eye,
  EyeOff,
  History,
  Play,
  QrCode,
  RefreshCw,
  Save,
  SlidersHorizontal,
  Square,
  Trash2,
  Video,
  XCircle,
} from "lucide-react";
import {
  api,
  type CalibrationStatusPayload,
  type CameraStreamConfig,
  type CrossCameraConsistencyReport,
  type EyeToHandBoardActionResult,
  type EyeToHandBoardOrientation,
} from "../api/client";
import { LiveStreamImage } from "../components/LiveStreamImage";

type CalibStep = "capture" | "mono" | "stereo" | "handeye" | "verify";

const DEFAULT_ARUCO_DICTS = [
  "DICT_4X4_50",
  "DICT_4X4_100",
  "DICT_4X4_250",
  "DICT_4X4_1000",
  "DICT_5X5_50",
  "DICT_5X5_100",
  "DICT_5X5_250",
  "DICT_5X5_1000",
  "DICT_6X6_50",
  "DICT_6X6_100",
  "DICT_6X6_250",
  "DICT_6X6_1000",
  "DICT_7X7_50",
  "DICT_7X7_100",
  "DICT_7X7_250",
  "DICT_7X7_1000",
  "DICT_ARUCO_ORIGINAL",
];

export const CalibrationPage: React.FC<{ onRefreshGlobal: () => void; onOpenHardware?: () => void }> = ({
  onRefreshGlobal,
  onOpenHardware,
}) => {
  const [step, setStep] = useState<CalibStep>("capture");
  const [status, setStatus] = useState<CalibrationStatusPayload | null>(null);
  const [streamEnabled, setStreamEnabled] = useState(true);
  const [streamKey, setStreamKey] = useState(0);
  const [busy, setBusy] = useState(false);
  const [activatingVersion, setActivatingVersion] = useState<string | null>(null);
  const [historyFeedback, setHistoryFeedback] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [banner, setBanner] = useState<{ kind: "ok" | "err"; text: string } | null>(null);

  // Camera stream & ChArUco board config form
  const [camCfg, setCamCfg] = useState<CameraStreamConfig>({
    camera_mode: "stereo",
    source_type: "mock_stereo",
    left_device: 0,
    right_device: 1,
    width: 640,
    height: 480,
    fps: 12,
    draw_corners_overlay: true,
    squares_x: 7,
    squares_y: 5,
    square_size_m: 0.03,
    marker_size_m: 0.022,
    aruco_dict: "DICT_5X5_100",
    min_charuco_corners: 6,
  });

  // Capture parameters (user configurable)
  const [selectedCameraId, setSelectedCameraId] = useState<string>("");
  const [crossReport, setCrossReport] = useState<CrossCameraConsistencyReport | null>(null);
  const [numSamples, setNumSamples] = useState(12);
  const [handEyeMode, setHandEyeMode] = useState<"eye_in_hand" | "eye_to_hand">("eye_in_hand");
  const [boardCenterXCm, setBoardCenterXCm] = useState(32);
  const [boardCenterYCm, setBoardCenterYCm] = useState(0);
  const [e2hBoardOrientation, setE2hBoardOrientation] = useState<EyeToHandBoardOrientation>("face_left");
  const [e2hCenterXCm, setE2hCenterXCm] = useState(34);
  const [e2hCenterYCm, setE2hCenterYCm] = useState(0);
  const [boardStage, setBoardStage] = useState<
    "idle" | "ready_to_insert" | "clamped_let_go" | "preview_ready" | "released"
  >("idle");
  const [boardBusyAction, setBoardBusyAction] = useState<string | null>(null);
  const [boardLastResult, setBoardLastResult] = useState<EyeToHandBoardActionResult | null>(null);
  const [confirmHoldingBoard, setConfirmHoldingBoard] = useState(false);
  const [settleWaitSec, setSettleWaitSec] = useState(0.2);
  const [speedScale, setSpeedScale] = useState(0.45);
  const [handEyeMethod, setHandEyeMethod] = useState("PARK");
  const [useFactoryIntrinsics, setUseFactoryIntrinsics] = useState(true);
  const [optimizeJointZeroOffsets, setOptimizeJointZeroOffsets] = useState(true);
  const [tcpMmDeg, setTcpMmDeg] = useState<[number, number, number, number, number, number]>([0, 0, 0, 0, 0, 0]);
  const [versionOverride, setVersionOverride] = useState("");
  const [notes, setNotes] = useState("");

  const loadStatus = useCallback(async (camOverride?: string) => {
    try {
      const targetCam = camOverride !== undefined ? camOverride : selectedCameraId;
      const data = await api.getCalibrationStatus(targetCam || undefined);
      setStatus(data);
      setCamCfg(data.camera_config);
      const nextCid = targetCam || data.selected_camera_id || data.cameras?.[0]?.camera_id || "";
      if (nextCid && nextCid !== selectedCameraId) {
        setSelectedCameraId(nextCid);
      }
      const matchedCam = data.cameras?.find((c) => c.camera_id === nextCid);
      if (matchedCam && (matchedCam.mount_mode === "eye_in_hand" || matchedCam.mount_mode === "eye_to_hand")) {
        setHandEyeMode(matchedCam.mount_mode);
      }
      if (data.tcp_offset_xyz_rpy && data.tcp_offset_xyz_rpy.length >= 6) {
        const t = data.tcp_offset_xyz_rpy;
        setTcpMmDeg([
          Number((t[0] * 1000).toFixed(2)),
          Number((t[1] * 1000).toFixed(2)),
          Number((t[2] * 1000).toFixed(2)),
          Number(((t[3] * 180) / Math.PI).toFixed(2)),
          Number(((t[4] * 180) / Math.PI).toFixed(2)),
          Number(((t[5] * 180) / Math.PI).toFixed(2)),
        ]);
      }
    } catch (err) {
      setBanner({ kind: "err", text: `加载标定状态失败：${String(err)}` });
    }
  }, [selectedCameraId]);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  // Poll faster while automated arm capture is running
  useEffect(() => {
    if (!status?.capturing) return;
    const timer = setInterval(() => void loadStatus(), 600);
    return () => clearInterval(timer);
  }, [status?.capturing, loadStatus]);

  const isMono = camCfg.camera_mode === "monocular";

  // Automatically leave the stereo-only step when switching to monocular mode
  useEffect(() => {
    if (isMono && step === "stereo") {
      setStep("handeye");
    }
  }, [isMono, step]);

  const steps: Array<{ id: CalibStep; num: number; label: string }> = isMono
    ? [
        { id: "capture", num: 1, label: "采集数据" },
        { id: "mono", num: 2, label: "单目内参标定" },
        { id: "handeye", num: 3, label: "手眼标定" },
        { id: "verify", num: 4, label: "测试验证与保存" },
      ]
    : [
        { id: "capture", num: 1, label: "采集数据" },
        { id: "mono", num: 2, label: "单目内参标定" },
        { id: "stereo", num: 3, label: "双目标定" },
        { id: "handeye", num: 4, label: "手眼标定" },
        { id: "verify", num: 5, label: "测试验证与保存" },
      ];

  const applyCameraConfig = async (override?: Partial<CameraStreamConfig>) => {
    const next = { ...camCfg, ...(override || {}) };
    setCamCfg(next);
    try {
      // Only update ChArUco board & overlay settings here; camera type/source/USB device are configured on HardwarePage
      const res = await api.updateCalibrationCamera({
        draw_corners_overlay: next.draw_corners_overlay,
        squares_x: next.squares_x,
        squares_y: next.squares_y,
        square_size_m: next.square_size_m,
        marker_size_m: next.marker_size_m,
        aruco_dict: next.aruco_dict,
        min_charuco_corners: next.min_charuco_corners,
      });
      setCamCfg(res.camera_config);
      setStreamKey((k) => k + 1);
      setBanner({
        kind: "ok",
        text: `ChArUco 标定板参数已应用（${res.camera_config.squares_x}×${res.camera_config.squares_y} ${res.camera_config.aruco_dict}）。`,
      });
      await loadStatus();
    } catch (err) {
      setBanner({ kind: "err", text: `更新 ChArUco 参数失败：${String(err)}` });
    }
  };

  const handleEyeToHandBoardAction = async (
    action: "prepare_load" | "clamp_board" | "preview_face_up" | "release_board"
  ) => {
    setBoardBusyAction(action);
    setBanner(null);
    try {
      const res = await api.eyeToHandBoardAction({
        action,
        camera_id: selectedCameraId || undefined,
        board_orientation: e2hBoardOrientation,
        board_center_x_m: Number((e2hCenterXCm / 100).toFixed(3)),
        board_center_y_m: Number((e2hCenterYCm / 100).toFixed(3)),
        speed_scale: Math.min(0.45, Math.max(0.2, speedScale)),
        confirm_holding_board: action === "release_board" ? confirmHoldingBoard : false,
      });
      setBoardLastResult(res);
      setBoardStage(res.stage);
      if (action === "release_board") {
        setConfirmHoldingBoard(false);
      }
      setBanner({
        kind: action === "preview_face_up" && res.detected_valid === false ? "err" : "ok",
        text: res.message,
      });
      await loadStatus();
    } catch (err) {
      setBanner({ kind: "err", text: `眼在手外标定板操作失败：${String(err)}` });
    } finally {
      setBoardBusyAction(null);
    }
  };

  const handleStartAutoCapture = async () => {
    setBanner(null);
    try {
      const centerXCm = handEyeMode === "eye_to_hand" ? e2hCenterXCm : boardCenterXCm;
      const centerYCm = handEyeMode === "eye_to_hand" ? e2hCenterYCm : boardCenterYCm;
      await api.startAutoCapture({
        num_samples: numSamples,
        camera_id: selectedCameraId || undefined,
        camera_mode: camCfg.camera_mode,
        squares_x: camCfg.squares_x,
        squares_y: camCfg.squares_y,
        square_size_m: camCfg.square_size_m,
        marker_size_m: camCfg.marker_size_m,
        aruco_dict: camCfg.aruco_dict,
        min_charuco_corners: camCfg.min_charuco_corners,
        hand_eye_mode: handEyeMode,
        board_orientation: handEyeMode === "eye_to_hand" ? e2hBoardOrientation : undefined,
        board_center_x_m: Number((centerXCm / 100).toFixed(3)),
        board_center_y_m: Number((centerYCm / 100).toFixed(3)),
        settle_wait_sec: settleWaitSec,
        speed_scale: speedScale,
        require_both_corners: !isMono,
      });
      setBanner({
        kind: "ok",
        text:
          handEyeMode === "eye_to_hand"
            ? `已启动眼在手外自动多角度 ChArUco 采集（${isMono ? "单目" : "双目"} · 共 ${numSamples} 张 · 图案朝上翻转模式：${e2hBoardOrientation}；结束后夹爪将保持夹紧不会自动松爪）。`
            : `已启动机械臂自动多角度 ChArUco 采集（${isMono ? "单目" : "双目"} · 共 ${numSamples} 张，每姿态停稳并防抖 ${settleWaitSec}s 后拍照）。`,
      });
      await loadStatus();
    } catch (err) {
      setBanner({ kind: "err", text: `启动自动采集失败：${String(err)}` });
    }
  };

  const handleCancelCapture = async () => {
    await api.cancelAutoCapture();
    setBanner({ kind: "ok", text: "已发送采集中止请求。" });
    await loadStatus();
  };

  const handleManualSnap = async () => {
    setBusy(true);
    setBanner(null);
    try {
      const sameModeSession =
        status?.current_session && status.current_session.camera_mode === camCfg.camera_mode
          ? status.current_session.session_id
          : undefined;
      await api.captureSingleSample({
        session_id: sameModeSession,
        camera_id: selectedCameraId || undefined,
        camera_mode: camCfg.camera_mode,
        squares_x: camCfg.squares_x,
        squares_y: camCfg.squares_y,
        square_size_m: camCfg.square_size_m,
        marker_size_m: camCfg.marker_size_m,
        aruco_dict: camCfg.aruco_dict,
        min_charuco_corners: camCfg.min_charuco_corners,
        hand_eye_mode: handEyeMode,
      });
      await loadStatus();
    } catch (err) {
      setBanner({ kind: "err", text: `手动拍照失败：${String(err)}` });
    } finally {
      setBusy(false);
    }
  };

  const runAction = async (fn: () => Promise<unknown>, okText: string) => {
    setBusy(true);
    setBanner(null);
    try {
      await fn();
      setBanner({ kind: "ok", text: okText });
      await loadStatus();
      onRefreshGlobal();
    } catch (err) {
      setBanner({ kind: "err", text: String(err) });
    } finally {
      setBusy(false);
    }
  };

  const curSession = status?.current_session || null;
  const activeBundle = status?.active_bundle || null;
  const sessionModeMismatch = Boolean(curSession && curSession.camera_mode !== camCfg.camera_mode);
  const matchedSession = sessionModeMismatch ? null : curSession;
  const matchedActiveBundle =
    activeBundle && activeBundle.camera_mode === camCfg.camera_mode ? activeBundle : null;
  const workingBundle = matchedSession?.bundle || matchedActiveBundle || null;
  const arucoDicts = status?.aruco_dicts?.length ? status.aruco_dicts : DEFAULT_ARUCO_DICTS;
  const markerTooLarge = camCfg.marker_size_m >= camCfg.square_size_m * 0.96;

  const stageBadges: Array<[string, boolean | undefined]> = isMono
    ? [
        ["采集数据", Boolean(matchedSession && matchedSession.samples.length >= 4)],
        ["单目内参", Boolean(workingBundle?.mono_left?.passed)],
        ["手眼标定", Boolean(workingBundle?.hand_eye?.passed)],
        ["测试验证", Boolean(workingBundle?.verification?.passed)],
      ]
    : [
        ["采集数据", Boolean(matchedSession && matchedSession.samples.length >= 4)],
        ["左目内参", Boolean(workingBundle?.mono_left?.passed)],
        ["右目内参", Boolean(workingBundle?.mono_right?.passed)],
        ["双目外参", Boolean(workingBundle?.stereo?.passed)],
        ["手眼标定", Boolean(workingBundle?.hand_eye?.passed)],
        ["测试验证", Boolean(workingBundle?.verification?.passed)],
      ];

  const isUsbSource =
    camCfg.source_type === "usb_mono" ||
    camCfg.source_type === "usb_sbs" ||
    camCfg.source_type === "usb_dual";
  const hasFactoryIntrinsics = Boolean(status?.has_factory_intrinsics && status?.factory_intrinsics);
  const supportsJointZeroCal = Boolean(status?.supports_joint_zero_calibration);

  const handleSaveTcpOffset = async (vals: [number, number, number, number, number, number]) => {
    const xyzRpy = [
      vals[0] / 1000,
      vals[1] / 1000,
      vals[2] / 1000,
      (vals[3] * Math.PI) / 180,
      (vals[4] * Math.PI) / 180,
      (vals[5] * Math.PI) / 180,
    ];
    await runAction(
      () => api.updateCalibrationTcpOffset(xyzRpy),
      `已保存通用 TCP 偏移：(${vals[0].toFixed(1)}, ${vals[1].toFixed(1)}, ${vals[2].toFixed(1)}) mm`
    );
  };

  return (
    <div className="space-y-5 text-xs">
      {/* 0. Multi-Camera Independent Calibration Selector */}
      {status?.cameras && status.cameras.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="font-semibold text-slate-200">
                选择待标定相机（多路相机独立标定与持久化，互不覆盖）
              </span>
              <span className="ml-2 text-[11px] text-slate-400">
                共装配 {status.cameras.length} 路摄像头
              </span>
            </div>
            {status.cameras.filter((c) => c.calibration_valid).length >= 2 && (
              <button
                type="button"
                disabled={busy}
                onClick={() => {
                  const cals = (status.cameras || []).filter((c) => c.calibration_valid);
                  if (cals.length >= 2) {
                    setBusy(true);
                    setBanner(null);
                    void api
                      .verifyCrossCameraCalibration({
                        camera_a_id: cals[0].camera_id,
                        camera_b_id: cals[1].camera_id,
                      })
                      .then((rep) => {
                        setCrossReport(rep);
                        setBanner({ kind: rep.passed ? "ok" : "err", text: rep.summary });
                      })
                      .catch((err) => setBanner({ kind: "err", text: String(err) }))
                      .finally(() => setBusy(false));
                  }
                }}
                className="rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1 text-[11px] font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-50"
              >
                校验双相机跨视角一致性
              </button>
            )}
          </div>
          <div className="flex flex-wrap gap-2">
            {status.cameras.map((c) => {
              const activeTab = c.camera_id === (selectedCameraId || status.selected_camera_id);
              return (
                <div
                  key={c.camera_id}
                  onClick={() => {
                    setSelectedCameraId(c.camera_id);
                    if (c.mount_mode === "eye_in_hand" || c.mount_mode === "eye_to_hand") {
                      setHandEyeMode(c.mount_mode);
                    }
                    setStreamKey((k) => k + 1);
                    void loadStatus(c.camera_id);
                  }}
                  className={`cursor-pointer rounded-lg border px-3 py-2 transition ${
                    activeTab
                      ? "border-sky-500 bg-sky-500/15 text-slate-100"
                      : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-center gap-2">
                    <span className="font-medium">{c.label || c.camera_id}</span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-sky-300">
                      {c.mount_mode === "eye_to_hand" ? "全局 Eye-to-Hand" : "腕部 Eye-in-Hand"}
                    </span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-purple-300">
                      {c.modality.toUpperCase()}
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                        c.calibration_valid
                          ? "bg-emerald-500/20 text-emerald-300"
                          : "bg-amber-500/20 text-amber-300"
                      }`}
                    >
                      {c.calibration_valid ? `已标定 (${c.calibration_source || "ok"})` : "未标定"}
                    </span>
                    {c.has_charuco_bundle && (
                      <button
                        type="button"
                        title="清除该相机标定"
                        onClick={(e) => {
                          e.stopPropagation();
                          void runAction(
                            () => api.clearCameraCalibration(c.camera_id),
                            `已清除相机 ${c.camera_id} 的激活标定（不影响其他相机）。`
                          );
                        }}
                        className="text-slate-500 hover:text-rose-400"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
          {crossReport && (
            <div
              className={`rounded border px-3 py-1.5 text-[11px] ${
                crossReport.passed
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
                  : "border-amber-500/40 bg-amber-500/10 text-amber-200"
              }`}
            >
              {crossReport.summary}
            </div>
          )}
        </div>
      )}

      {/* 1. Overall Calibration Status Banner */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-base font-semibold text-slate-100">
              {isMono ? "单目相机内参与手眼标定 (ChArUco)" : "双目相机内外参与手眼标定 (ChArUco)"}
            </h2>
            <span className="rounded-full border border-sky-500/40 bg-sky-500/10 px-2.5 py-0.5 text-[11px] font-medium text-sky-300">
              {isMono ? "单目模式" : "双目模式"} · ChArUco {camCfg.squares_x}×{camCfg.squares_y}
            </span>
            {status?.is_calibrated ? (
              <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/50 bg-emerald-500/15 px-3 py-0.5 text-xs font-semibold text-emerald-300">
                <CheckCircle2 className="h-3.5 w-3.5" /> 已标定 · {activeBundle?.calibration_version}
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/50 bg-amber-500/15 px-3 py-0.5 text-xs font-semibold text-amber-200">
                <XCircle className="h-3.5 w-3.5" /> 未标定（请完成下方{isMono ? "四" : "五"}步 ChArUco 标定流程）
              </span>
            )}
          </div>
          <div className="flex flex-wrap gap-2 text-[11px]">
            {stageBadges.map(([label, ok]) => (
              <span
                key={label}
                className={`rounded border px-2 py-0.5 ${
                  ok
                    ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                    : "border-slate-700 bg-slate-800/70 text-slate-400"
                }`}
              >
                {ok ? "✓" : "○"} {label}
              </span>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-2">
          {status?.is_calibrated && (
            <a
              href="/api/v1/calibration/export"
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-slate-200 hover:bg-slate-700"
            >
              <Download className="h-3.5 w-3.5" /> 导出标定 JSON
            </a>
          )}
          <button
            onClick={() => void loadStatus()}
            className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-3 py-1.5 text-slate-200 hover:bg-slate-700"
          >
            <RefreshCw className="h-3.5 w-3.5" /> 刷新状态
          </button>
        </div>
      </div>

      {banner && (
        <div
          className={`rounded-lg border px-4 py-2.5 ${
            banner.kind === "ok"
              ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
              : "border-rose-500/40 bg-rose-500/10 text-rose-200"
          }`}
        >
          {banner.text}
        </div>
      )}

      {sessionModeMismatch && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-2 text-amber-200">
          提示：当前已切换到「{isMono ? "单目" : "双目"}」模式，而下方缓存会话{" "}
          <code className="font-mono">{curSession?.session_id}</code> 为「
          {curSession?.camera_mode === "monocular" ? "单目" : "双目"}」采集数据；重新执行采集即可自动创建新的
          {isMono ? "单目" : "双目"}标定会话。
        </div>
      )}

      {/* 2. Live Camera Preview + Camera Mode & ChArUco Settings */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold">
              <Video className="h-4 w-4 text-sky-400" />
              {isMono ? "单目摄像头实时预览画面" : "双目摄像头实时预览画面（左目 | 右目）"}
            </div>
            <div className="flex items-center gap-2">
              <label className="flex items-center gap-1.5 text-slate-300">
                <input
                  type="checkbox"
                  checked={camCfg.draw_corners_overlay}
                  onChange={(e) => void applyCameraConfig({ draw_corners_overlay: e.target.checked })}
                />
                叠加 ChArUco 角点与 ArUco 标记
              </label>
              <button
                onClick={() => setStreamEnabled((v) => !v)}
                className="inline-flex items-center gap-1 rounded bg-slate-800 px-2.5 py-1 text-slate-200 hover:bg-slate-700"
              >
                {streamEnabled ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                {streamEnabled ? "暂停预览" : "开启预览"}
              </button>
            </div>
          </div>

          <div className="overflow-hidden rounded-lg border border-slate-800 bg-slate-950 flex items-center justify-center min-h-[240px]">
            {streamEnabled && status ? (
              <LiveStreamImage
                src={`/api/v1/calibration/camera/stream?overlay=${camCfg.draw_corners_overlay}${selectedCameraId ? `&camera_id=${encodeURIComponent(selectedCameraId)}` : ""}&v=${streamKey}`}
                alt={isMono ? "Monocular Camera Live Feed" : "Stereo Camera Live Feed"}
                className="w-full max-h-[340px] object-contain"
              />
            ) : streamEnabled ? (
              <div className="text-slate-500 py-16">正在加载相机状态...</div>
            ) : (
              <div className="text-slate-500 py-16">实时预览已暂停（点击右上角“开启预览”恢复）</div>
            )}
          </div>
        </div>

        {/* ChArUco Board Settings (Camera type/source/USB device configured in HardwarePage) */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <h3 className="flex items-center gap-1.5 text-sm font-semibold">
            <SlidersHorizontal className="h-4 w-4 text-sky-400" /> ChArUco 标定板设置
          </h3>

          {/* Read-only active camera summary with link to HardwarePage */}
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 space-y-1.5 text-[11px]">
            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-400">当前摄像头设备</span>
              <span className="font-mono text-sky-300">
                {isMono ? "单目" : "双目"} · {camCfg.source_type}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2 text-slate-400">
              <span>设备与分辨率</span>
              <span className="font-mono text-slate-200">
                {isUsbSource
                  ? camCfg.source_type === "usb_dual"
                    ? `/dev/video${camCfg.left_device} & /dev/video${camCfg.right_device}`
                    : `/dev/video${camCfg.left_device}`
                  : camCfg.source_type === "realsense_rgbd" || camCfg.source_type === "depth_camera"
                    ? `${camCfg.depth_driver || camCfg.source_type}${camCfg.depth_serial ? ` (${camCfg.depth_serial})` : ""}`
                    : "仿真相机"}{" "}
                · {camCfg.width}×{camCfg.height}
              </span>
            </div>
            {onOpenHardware && (
              <button
                type="button"
                onClick={onOpenHardware}
                className="mt-1 w-full rounded border border-sky-500/40 bg-sky-500/10 px-2.5 py-1 text-[11px] font-medium text-sky-200 hover:bg-sky-500/20"
              >
                前往「设备硬件」修改摄像头类型与设备号 →
              </button>
            )}
          </div>

          {/* ChArUco Board Parameters */}
          <div className="space-y-2 border-t border-slate-800 pt-2.5">
            <div className="flex items-center justify-between">
              <span className="font-medium text-slate-300 flex items-center gap-1">
                <QrCode className="h-3.5 w-3.5 text-sky-400" /> ChArUco 标定板参数
              </span>
              <span className="text-[11px] text-slate-500">
                内角点 {(camCfg.squares_x - 1) * (camCfg.squares_y - 1)} 个
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-1">
                <span className="text-slate-400">X 方向方格数</span>
                <input
                  type="number"
                  min={3}
                  max={20}
                  value={camCfg.squares_x}
                  onChange={(e) => setCamCfg({ ...camCfg, squares_x: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5"
                />
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">Y 方向方格数</span>
                <input
                  type="number"
                  min={3}
                  max={20}
                  value={camCfg.squares_y}
                  onChange={(e) => setCamCfg({ ...camCfg, squares_y: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5"
                />
              </label>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-1">
                <span className="text-slate-400">方格边长 (mm)</span>
                <input
                  type="number"
                  min={5}
                  max={200}
                  step={0.5}
                  value={Number((camCfg.square_size_m * 1000).toFixed(1))}
                  onChange={(e) =>
                    setCamCfg({ ...camCfg, square_size_m: Number(e.target.value) / 1000 })
                  }
                  className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5"
                />
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">ArUco 标记边长 (mm)</span>
                <input
                  type="number"
                  min={3}
                  max={190}
                  step={0.5}
                  value={Number((camCfg.marker_size_m * 1000).toFixed(1))}
                  onChange={(e) =>
                    setCamCfg({ ...camCfg, marker_size_m: Number(e.target.value) / 1000 })
                  }
                  className={`w-full rounded border bg-slate-950 px-2 py-1.5 ${
                    markerTooLarge ? "border-rose-500 text-rose-300" : "border-slate-700"
                  }`}
                />
              </label>
            </div>

            {markerTooLarge && (
              <div className="text-[11px] text-rose-400">
                标记边长必须小于方格边长（推荐为方格边长的 70% ~ 80%）。
              </div>
            )}

            <label className="block space-y-1">
              <span className="text-slate-400">ArUco 字典</span>
              <select
                value={camCfg.aruco_dict}
                onChange={(e) => setCamCfg({ ...camCfg, aruco_dict: e.target.value })}
                className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-[11px]"
              >
                {arucoDicts.map((d) => (
                  <option key={d} value={d}>
                    {d}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="flex flex-col gap-2">
            <button
              disabled={markerTooLarge}
              onClick={() => void applyCameraConfig()}
              className="w-full rounded-lg bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
            >
              应用 ChArUco 标定板参数
            </button>
            <a
              href={`/api/v1/calibration/board/image?v=${streamKey}`}
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-slate-200 hover:bg-slate-700"
            >
              <Download className="h-3.5 w-3.5" /> 下载当前 ChArUco 标定板 PNG
            </a>
          </div>

          <div className="text-[11px] text-slate-400">
            检测到本机视频设备：{status?.usb_devices.length || 0} 个
            {status?.usb_devices.length ? ` (${status.usb_devices.map((d) => d.path).join(", ")})` : ""}
          </div>
        </div>
      </div>

      {/* 3. Dynamic 4-Step (Mono) or 5-Step (Stereo) Calibration Stepper */}
      <div className="flex flex-wrap gap-2 rounded-xl border border-slate-800 bg-slate-900/70 p-2.5">
        {steps.map((s) => (
          <button
            key={s.id}
            onClick={() => setStep(s.id)}
            className={`flex items-center gap-2 rounded-lg px-3.5 py-2 font-medium transition ${
              step === s.id
                ? "bg-sky-500/20 text-sky-300 border border-sky-500/50"
                : "text-slate-400 hover:bg-slate-800 hover:text-slate-200 border border-transparent"
            }`}
          >
            <span className="flex h-5 w-5 items-center justify-center rounded-full bg-slate-800 text-[11px]">
              {s.num}
            </span>
            {s.label}
          </button>
        ))}
      </div>

      {/* STEP 1: Data Capture (Automated Multi-Angle Arm + Manual Shot) */}
      {step === "capture" && (
        <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          {hasFactoryIntrinsics && status?.factory_intrinsics && (
            <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 text-[11px] text-emerald-200">
              已自动读取 RealSense / RGB-D 深度相机出厂内参（fx={status.factory_intrinsics.fx.toFixed(1)}, fy=
              {status.factory_intrinsics.fy.toFixed(1)}, {status.factory_intrinsics.width}×
              {status.factory_intrinsics.height}）。采集 6~15 张不同角度 ChArUco 画面后，
              <strong>无需单独标定内参</strong>，可直接进入「手眼标定」求解外参。
            </div>
          )}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
            <label className="space-y-1">
              <span className="text-slate-400">自动拍摄张数 (4 ~ 50)</span>
              <input
                type="number"
                min={4}
                max={50}
                value={numSamples}
                onChange={(e) => setNumSamples(Number(e.target.value))}
                className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">手眼安装方式</span>
              <select
                value={handEyeMode}
                onChange={(e) => setHandEyeMode(e.target.value as "eye_in_hand" | "eye_to_hand")}
                className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5"
              >
                <option value="eye_in_hand">眼在手上 (Eye-in-Hand · 相机装末端)</option>
                <option value="eye_to_hand">眼在手外 (Eye-to-Hand · 相机固定)</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">机械臂到位稳定延时 (秒)</span>
              <input
                type="number"
                min={0}
                max={5}
                step={0.05}
                value={settleWaitSec}
                onChange={(e) => setSettleWaitSec(Number(e.target.value))}
                className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">机械臂采集速度倍率</span>
              <input
                type="number"
                min={0.1}
                max={0.8}
                step={0.05}
                value={speedScale}
                onChange={(e) => setSpeedScale(Number(e.target.value))}
                className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5"
              />
            </label>
          </div>

          {handEyeMode === "eye_in_hand" && (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-3 rounded-lg border border-slate-800/80 bg-slate-950/50 p-3">
              <label className="space-y-1">
                <span className="text-slate-400">标定板中心距基座前向距离 X (cm)</span>
                <input
                  type="number"
                  min={14}
                  max={45}
                  step={1}
                  value={boardCenterXCm}
                  onChange={(e) => setBoardCenterXCm(Number(e.target.value))}
                  className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5"
                />
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">标定板左右偏移 Y (cm，左正右负)</span>
                <input
                  type="number"
                  min={-25}
                  max={25}
                  step={1}
                  value={boardCenterYCm}
                  onChange={(e) => setBoardCenterYCm(Number(e.target.value))}
                  className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5"
                />
              </label>
              <div className="flex items-end text-[11px] text-slate-400 pb-1">
                机械臂将按 33° 腕部俯角自动围绕 ({boardCenterXCm} cm, {boardCenterYCm} cm) 多高度多倾角对准拍摄。
              </div>
            </div>
          )}

          {handEyeMode === "eye_to_hand" && (
            <div className="space-y-3 rounded-xl border border-sky-500/40 bg-sky-950/20 p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="text-xs font-semibold text-sky-200">
                    全局固定相机（Eye-to-Hand）夹持标定板与转腕朝上引导
                  </div>
                  <div className="text-[11px] text-slate-400 mt-0.5">
                    B601 平行夹爪左右开合：将硬质 ChArUco 标定板白边竖直放入夹爪（图案朝左或朝右），夹紧松手后腕部 J6 将自动旋转 ±90° 让标定板朝上方全局相机，并在整个采集过程中保持夹紧不松爪。
                  </div>
                </div>
                <span
                  className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                    boardStage === "preview_ready"
                      ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                      : boardStage === "clamped_let_go"
                        ? "border-amber-500/50 bg-amber-500/15 text-amber-200"
                        : boardStage === "ready_to_insert"
                          ? "border-sky-500/50 bg-sky-500/15 text-sky-200"
                          : "border-slate-700 bg-slate-800/80 text-slate-300"
                  }`}
                >
                  {boardStage === "idle" && "步骤：未装板"}
                  {boardStage === "ready_to_insert" && "步骤 1/3：已张开夹爪 · 请放入标定板"}
                  {boardStage === "clamped_let_go" && "步骤 2/3：已夹紧 · 请松手远离工作区"}
                  {boardStage === "preview_ready" && "步骤 3/3：已转腕朝上 · 可开始自动采集"}
                  {boardStage === "released" && "已安全松爪取板"}
                </span>
              </div>

              {/* Board orientation & overhead center config */}
              <div className="grid grid-cols-1 gap-3 md:grid-cols-4 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                <label className="space-y-1 md:col-span-2">
                  <span className="text-slate-300 font-medium">标定板插入夹爪时的图案朝向</span>
                  <select
                    value={e2hBoardOrientation}
                    onChange={(e) => setE2hBoardOrientation(e.target.value as EyeToHandBoardOrientation)}
                    disabled={Boolean(boardBusyAction) || Boolean(status?.capturing)}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
                  >
                    <option value="face_left">图案朝机械臂左侧 (+Y) → 自动转腕 +90° 朝上（推荐）</option>
                    <option value="face_right">图案朝机械臂右侧 (-Y) → 自动转腕 -90° 朝上</option>
                    <option value="keep_current">不翻转 (0°) → 适合斜前方全局相机或自制朝上支架</option>
                  </select>
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">上方采样中心 X (cm)</span>
                  <input
                    type="number"
                    min={26}
                    max={38}
                    step={1}
                    value={e2hCenterXCm}
                    disabled={Boolean(boardBusyAction) || Boolean(status?.capturing)}
                    onChange={(e) => setE2hCenterXCm(Number(e.target.value))}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">上方采样中心 Y (cm，左正右负)</span>
                  <input
                    type="number"
                    min={-14}
                    max={14}
                    step={1}
                    value={e2hCenterYCm}
                    disabled={Boolean(boardBusyAction) || Boolean(status?.capturing)}
                    onChange={(e) => setE2hCenterYCm(Number(e.target.value))}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5"
                  />
                </label>
              </div>

              {/* 3-Step Load / Clamp / Face-Up Preview Buttons */}
              <div className="grid grid-cols-1 gap-2.5 md:grid-cols-3">
                <button
                  type="button"
                  disabled={Boolean(boardBusyAction) || Boolean(status?.capturing)}
                  onClick={() => void handleEyeToHandBoardAction("prepare_load")}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-left hover:border-sky-500/60 hover:bg-slate-800/80 disabled:opacity-50"
                >
                  <div className="font-semibold text-slate-100">
                    {boardBusyAction === "prepare_load" ? "执行中..." : "1. 回装板位并张开夹爪"}
                  </div>
                  <div className="text-[11px] text-slate-400 mt-0.5">
                    机械臂回安全位并打开夹爪，准备竖直插入标定板白边
                  </div>
                </button>

                <button
                  type="button"
                  disabled={Boolean(boardBusyAction) || Boolean(status?.capturing)}
                  onClick={() => void handleEyeToHandBoardAction("clamp_board")}
                  className="rounded-lg border border-amber-500/50 bg-amber-500/15 px-3 py-2 text-left hover:bg-amber-500/25 disabled:opacity-50"
                >
                  <div className="font-semibold text-amber-200">
                    {boardBusyAction === "clamp_board" ? "夹紧中..." : "2. 夹紧标定板（默认力矩）"}
                  </div>
                  <div className="text-[11px] text-amber-200/80 mt-0.5">
                    扶稳标定板后点击，按默认安全力矩夹紧并暂停等您松手
                  </div>
                </button>

                <button
                  type="button"
                  disabled={Boolean(boardBusyAction) || Boolean(status?.capturing)}
                  onClick={() => void handleEyeToHandBoardAction("preview_face_up")}
                  className="rounded-lg border border-emerald-500/50 bg-emerald-500/15 px-3 py-2 text-left hover:bg-emerald-500/25 disabled:opacity-50"
                >
                  <div className="font-semibold text-emerald-200">
                    {boardBusyAction === "preview_face_up" ? "转腕预览中..." : "3. 已松手 · 转腕朝上预览"}
                  </div>
                  <div className="text-[11px] text-emerald-200/80 mt-0.5">
                    确认手离开后点击：转腕面向全局相机并自动检测 ChArUco 角点
                  </div>
                </button>
              </div>

              {/* Explicit hands-clear warning banner right after clamping */}
              {boardStage === "clamped_let_go" && (
                <div className="rounded-lg border border-amber-500/60 bg-amber-500/15 px-3 py-2 text-[11px] font-medium text-amber-100">
                  ⚠ 夹爪已按默认安全力矩夹紧标定板！请轻拉确认标定板牢固不松动后，
                  <strong className="underline">立即松手并撤离机械臂工作区</strong>
                  ，再点击「3. 已松手 · 转腕朝上预览」确认上方全局相机能清晰识别角点。
                </div>
              )}

              {/* Live preview detection feedback */}
              {boardLastResult && boardLastResult.action === "preview_face_up" && (
                <div
                  className={`rounded-lg border px-3 py-2 text-[11px] ${
                    boardLastResult.detected_valid
                      ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-200"
                      : "border-rose-500/50 bg-rose-500/15 text-rose-200"
                  }`}
                >
                  <div className="font-semibold">
                    {boardLastResult.detected_valid ? "✓ 上方预览识别通过" : "△ 预览位未检出足够角点"}
                    {" · "}roll={boardLastResult.roll_deg ?? 0}° · 检出 {boardLastResult.corners_count ?? 0} 角点 /{" "}
                    {boardLastResult.markers_count ?? 0} 标记
                  </div>
                  <div className="mt-0.5 opacity-90">{boardLastResult.message}</div>
                </div>
              )}

              {/* Safe Release Bar (prevents dropping board) */}
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-2">
                <label className="flex items-center gap-2 text-[11px] text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={confirmHoldingBoard}
                    onChange={(e) => setConfirmHoldingBoard(e.target.checked)}
                    disabled={Boolean(boardBusyAction) || Boolean(status?.capturing)}
                  />
                  取出标定板前确认：我已用手托稳 ChArUco 标定板（防止松爪坠落）
                </label>
                <button
                  type="button"
                  disabled={!confirmHoldingBoard || Boolean(boardBusyAction) || Boolean(status?.capturing)}
                  onClick={() => void handleEyeToHandBoardAction("release_board")}
                  className="rounded-lg border border-slate-600 bg-slate-800 px-3 py-1.5 text-[11px] font-medium text-slate-100 hover:bg-slate-700 disabled:opacity-40"
                >
                  {boardBusyAction === "release_board" ? "松爪中..." : "回到取板位并松开夹爪"}
                </button>
              </div>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2.5">
            {!status?.capturing ? (
              <button
                disabled={markerTooLarge || Boolean(boardBusyAction)}
                onClick={() => void handleStartAutoCapture()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-4 py-2 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
              >
                <Play className="h-4 w-4" /> 启动机械臂自动多角度 ChArUco 采集 ({numSamples} 张)
              </button>
            ) : (
              <button
                onClick={() => void handleCancelCapture()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-4 py-2 font-medium text-white hover:bg-rose-500"
              >
                <Square className="h-4 w-4" /> 中止自动采集
              </button>
            )}
            <button
              disabled={busy || status?.capturing || markerTooLarge || Boolean(boardBusyAction)}
              onClick={() => void handleManualSnap()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3.5 py-2 text-slate-200 hover:bg-slate-700 disabled:opacity-50"
            >
              <Camera className="h-4 w-4" /> 手动单张拍照
            </button>
            {matchedSession && matchedSession.samples.length >= 4 && !status?.capturing && (
              hasFactoryIntrinsics ? (
                <button
                  onClick={() => setStep("handeye")}
                  className="rounded-lg bg-emerald-600/80 px-3.5 py-2 font-medium text-white hover:bg-emerald-500"
                >
                  下一步：手眼标定（用出厂内参） →
                </button>
              ) : (
                <button
                  onClick={() => setStep("mono")}
                  className="rounded-lg bg-emerald-600/80 px-3.5 py-2 font-medium text-white hover:bg-emerald-500"
                >
                  下一步：单目内参标定 →
                </button>
              )
            )}
          </div>

          {/* Capture Progress */}
          {curSession && (
            <div className="space-y-1.5 rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <div className="flex items-center justify-between text-slate-300">
                <span>
                  会话 <code className="text-sky-300">{curSession.session_id}</code> (
                  {curSession.camera_mode === "monocular" ? "单目" : "双目"} · ChArUco{" "}
                  {curSession.squares_x}×{curSession.squares_y}) · {curSession.message}
                </span>
                <span className="font-mono">{Math.round(curSession.progress * 100)}%</span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full bg-sky-500 transition-all"
                  style={{ width: `${Math.round(curSession.progress * 100)}%` }}
                />
              </div>
            </div>
          )}

          {/* Sample Gallery */}
          {curSession && curSession.samples.length > 0 && (
            <div className="space-y-2">
              <div className="text-slate-400">
                已采集样本 ({curSession.samples.length} 组，可删除异常/模糊帧)：
              </div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4 max-h-[340px] overflow-y-auto pr-1">
                {curSession.samples.map((smp) => {
                  const smpMono = curSession.camera_mode === "monocular";
                  const sampleOk = smpMono
                    ? smp.left_corners_found
                    : smp.left_corners_found && smp.right_corners_found;
                  return (
                    <div
                      key={smp.sample_id}
                      className="rounded-lg border border-slate-800 bg-slate-950 p-2 space-y-1.5"
                    >
                      <img
                        src={`/api/v1/calibration/sessions/${curSession.session_id}/samples/${smp.sample_id}/preview`}
                        alt={`Sample ${smp.index}`}
                        className="w-full rounded object-cover"
                      />
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-mono text-slate-200">#{smp.index}</span>
                        <span className={sampleOk ? "text-emerald-400" : "text-amber-300"}>
                          {smpMono
                            ? `ChArUco:${smp.left_corners_count}pts (${smp.left_corners_found ? "OK" : "×"})`
                            : `L:${smp.left_corners_count}(${smp.left_corners_found ? "OK" : "×"}) / R:${smp.right_corners_count}(${smp.right_corners_found ? "OK" : "×"})`}
                        </span>
                        <button
                          title="删除样本"
                          onClick={() =>
                            void runAction(
                              () => api.deleteCalibrationSample(curSession.session_id, smp.sample_id),
                              `已删除样本 #${smp.index}`
                            )
                          }
                          className="text-rose-400 hover:text-rose-300"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                      <div className="font-mono text-[10px] text-slate-500 truncate">
                        XYZ: ({smp.arm_ee_pose.x?.toFixed(2)}, {smp.arm_ee_pose.y?.toFixed(2)},{" "}
                        {smp.arm_ee_pose.z?.toFixed(2)})
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}

      {/* STEP 2: Monocular Intrinsics Calibration (Single Camera or Left + Right) */}
      {step === "mono" && (
        <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold">
                {isMono
                  ? "步骤 2 · 单目相机内参标定 (ChArUco · cv2.calibrateCamera)"
                  : "步骤 2 · 左右单目内参标定 (ChArUco · cv2.calibrateCamera)"}
              </h3>
              <p className="text-slate-400">
                {isMono
                  ? "基于 ChArUco 亚像素角点计算单目相机焦距 (fx, fy)、主点 (cx, cy) 及镜头畸变系数（支持部分遮挡视角）。"
                  : "基于 ChArUco 亚像素角点独立计算左目与右目焦距 (fx, fy)、主点 (cx, cy) 及镜头畸变系数。"}
              </p>
            </div>
            <div className="flex gap-2">
              <button
                disabled={busy || !matchedSession}
                onClick={() =>
                  void runAction(
                    () => api.solveMonocular(matchedSession?.session_id, isMono ? "left" : "both"),
                    isMono ? "单目内参标定计算完成！" : "左右单目内参标定计算完成！"
                  )
                }
                className="rounded-lg bg-sky-600 px-4 py-2 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
              >
                {busy ? "计算中..." : isMono ? "运行单目内参标定" : "运行左右单目内参标定"}
              </button>
              {isMono
                ? workingBundle?.mono_left && (
                    <button
                      onClick={() => setStep("handeye")}
                      className="rounded-lg bg-emerald-600/80 px-3.5 py-2 font-medium text-white hover:bg-emerald-500"
                    >
                      下一步：手眼标定 →
                    </button>
                  )
                : workingBundle?.mono_left &&
                  workingBundle?.mono_right && (
                    <button
                      onClick={() => setStep("stereo")}
                      className="rounded-lg bg-emerald-600/80 px-3.5 py-2 font-medium text-white hover:bg-emerald-500"
                    >
                      下一步：双目标定 →
                    </button>
                  )}
            </div>
          </div>

          <div className={`grid grid-cols-1 gap-4 ${isMono ? "md:grid-cols-1" : "md:grid-cols-2"}`}>
            {(isMono
              ? ([["单目相机内参 (Monocular)", workingBundle?.mono_left]] as const)
              : ([
                  ["左目相机内参 (Left)", workingBundle?.mono_left],
                  ["右目相机内参 (Right)", workingBundle?.mono_right],
                ] as const)
            ).map(([title, m]) => (
              <div key={title} className="rounded-lg border border-slate-800 bg-slate-950/80 p-3.5 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-slate-200">{title}</span>
                  {m && (
                    <span className={m.passed ? "text-emerald-400" : "text-rose-400"}>
                      重投影误差: {m.reprojection_error_px} px ({m.passed ? "PASS" : "超阈值"})
                    </span>
                  )}
                </div>
                {m ? (
                  <div className="space-y-1 font-mono text-[11px] text-slate-300">
                    <div>
                      分辨率: {m.image_width}×{m.image_height} · 有效样本: {m.used_samples} 张
                    </div>
                    <div>
                      fx={m.fx} · fy={m.fy} · cx={m.cx} · cy={m.cy}
                    </div>
                    <div className="text-slate-400 break-all">
                      畸变系数: [{m.dist_coeffs.map((v) => v.toFixed(5)).join(", ")}]
                    </div>
                  </div>
                ) : (
                  <div className="text-slate-500">尚未计算，请点击上方按钮运行单目内参标定。</div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* STEP 3 (Stereo Mode Only): Stereo Extrinsics & Rectification */}
      {step === "stereo" && !isMono && (
        <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold">步骤 3 · 双目外参与极线校正标定 (ChArUco · cv2.stereoCalibrate)</h3>
              <p className="text-slate-400">
                自动按 ChArUco 角点 ID 匹配同步左右图像共同可见角点，求解右目相对左目的旋转 R、平移 T、基线距离与极线校正矩阵。
              </p>
            </div>
            <div className="flex gap-2">
              <button
                disabled={busy || !matchedSession}
                onClick={() =>
                  void runAction(
                    () => api.solveStereo(matchedSession?.session_id),
                    "双目外参与极线校正标定完成！"
                  )
                }
                className="rounded-lg bg-sky-600 px-4 py-2 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
              >
                {busy ? "计算中..." : "运行双目标定"}
              </button>
              {workingBundle?.stereo && (
                <button
                  onClick={() => setStep("handeye")}
                  className="rounded-lg bg-emerald-600/80 px-3.5 py-2 font-medium text-white hover:bg-emerald-500"
                >
                  下一步：手眼标定 →
                </button>
              )}
            </div>
          </div>

          {workingBundle?.stereo ? (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-3 rounded-lg border border-slate-800 bg-slate-950/80 p-4 font-mono text-[11px]">
              <div>
                <div className="text-slate-400">双目基线 (Baseline)</div>
                <div className="mt-1 text-lg font-bold text-sky-300">
                  {workingBundle.stereo.baseline_mm} mm
                </div>
              </div>
              <div>
                <div className="text-slate-400">双目重投影误差 (RMS)</div>
                <div
                  className={`mt-1 text-lg font-bold ${
                    workingBundle.stereo.passed ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  {workingBundle.stereo.reprojection_error_px} px
                </div>
              </div>
              <div>
                <div className="text-slate-400">平移向量 T (m)</div>
                <div className="mt-1 text-slate-200">
                  [{workingBundle.stereo.translation_m.map((v) => v.toFixed(4)).join(", ")}]
                </div>
              </div>
            </div>
          ) : (
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 text-slate-500">
              尚未运行双目标定（如未完成单目内参，点击运行后将自动先计算单目内参）。
            </div>
          )}
        </div>
      )}

      {/* STEP 3 (Mono) / STEP 4 (Stereo): Hand-Eye Calibration */}
      {step === "handeye" && (
        <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold">
                步骤 {isMono ? 3 : 4} · 手眼外参标定 (ChArUco PnP · cv2.calibrateHandEye · AX=XB)
              </h3>
              <p className="text-slate-400">
                融合机械臂 6-DOF 稳定位姿与 ChArUco 标定板 PnP 位姿，求解相机到末端 / 基座的外参变换矩阵。
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {hasFactoryIntrinsics && (
                <label className="inline-flex items-center gap-1.5 rounded border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-1.5 text-[11px] text-emerald-200">
                  <input
                    type="checkbox"
                    checked={useFactoryIntrinsics}
                    onChange={(e) => setUseFactoryIntrinsics(e.target.checked)}
                  />
                  使用深度相机出厂内参（免单目标定）
                </label>
              )}
              {supportsJointZeroCal && (
                <label
                  title="利用通用机械臂正运动学 (FK) 与手眼样本联合辨识可观测关节的静态零点微差（限幅 ±7°），不影响 park 折叠限位。"
                  className="inline-flex items-center gap-1.5 rounded border border-sky-500/40 bg-sky-500/10 px-2.5 py-1.5 text-[11px] text-sky-200"
                >
                  <input
                    type="checkbox"
                    checked={optimizeJointZeroOffsets}
                    onChange={(e) => setOptimizeJointZeroOffsets(e.target.checked)}
                  />
                  联合补偿关节零点偏置 (通用 FK · ±7°)
                </label>
              )}
              <select
                value={handEyeMethod}
                onChange={(e) => setHandEyeMethod(e.target.value)}
                className="rounded border border-slate-700 bg-slate-950 px-2.5 py-2"
              >
                <option value="PARK">PARK (推荐)</option>
                <option value="TSAI">TSAI</option>
                <option value="HORAUD">HORAUD</option>
                <option value="DANIILIDIS">DANIILIDIS</option>
              </select>
              <button
                disabled={busy || !matchedSession}
                onClick={() =>
                  void runAction(
                    () =>
                      api.solveHandEye(
                        matchedSession?.session_id,
                        handEyeMethod,
                        useFactoryIntrinsics,
                        supportsJointZeroCal && optimizeJointZeroOffsets
                      ),
                    `手眼标定 (${handEyeMethod}${hasFactoryIntrinsics && useFactoryIntrinsics ? " · 出厂内参" : ""}${
                      supportsJointZeroCal && optimizeJointZeroOffsets ? " · 联合零点补偿" : ""
                    }) 计算完成！`
                  )
                }
                className="rounded-lg bg-sky-600 px-4 py-2 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
              >
                {busy ? "求解中..." : "运行手眼标定"}
              </button>
              {workingBundle?.hand_eye && (
                <button
                  onClick={() => setStep("verify")}
                  className="rounded-lg bg-emerald-600/80 px-3.5 py-2 font-medium text-white hover:bg-emerald-500"
                >
                  下一步：测试验证与保存 →
                </button>
              )}
            </div>
          </div>

          {workingBundle?.hand_eye ? (
            <div className="space-y-3 rounded-lg border border-slate-800 bg-slate-950/80 p-4 font-mono text-[11px]">
              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                <div>
                  <div className="text-slate-400">变换方向 & 算法</div>
                  <div className="mt-1 text-slate-100">
                    {workingBundle.hand_eye.parent_frame} → {workingBundle.hand_eye.child_frame} (
                    {workingBundle.hand_eye.method})
                  </div>
                </div>
                <div>
                  <div className="text-slate-400">位置一致性残差 (RMS)</div>
                  <div
                    className={`mt-1 text-base font-bold ${
                      workingBundle.hand_eye.passed ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {workingBundle.hand_eye.translation_consistency_mm} mm
                  </div>
                </div>
                <div>
                  <div className="text-slate-400">姿态一致性残差</div>
                  <div className="mt-1 text-base font-bold text-sky-300">
                    {workingBundle.hand_eye.rotation_consistency_deg}°
                  </div>
                </div>
              </div>
              <div className="text-slate-300">
                平移 [x, y, z] (m): [
                {workingBundle.hand_eye.translation_m.map((v) => v.toFixed(4)).join(", ")}]
              </div>
              <div className="text-slate-300">
                欧拉角 [roll, pitch, yaw] (rad): [
                {workingBundle.hand_eye.rotation_rpy_rad.map((v) => v.toFixed(4)).join(", ")}]
              </div>
              {workingBundle.hand_eye.joint_zero_offsets_rad &&
                workingBundle.hand_eye.joint_zero_offsets_rad.some((v) => Math.abs(v) > 1e-5) && (
                  <div className="rounded border border-sky-500/30 bg-sky-500/10 p-2.5 text-sky-200 space-y-1">
                    <div className="font-sans font-medium">
                      关节零点偏置联合补偿已辨识（保存激活后在 FK/IK 中对称生效，不影响 park 折叠限位）：
                    </div>
                    <div>
                      偏置 (°): [
                      {workingBundle.hand_eye.joint_zero_offsets_rad
                        .map((v, idx) => `J${idx + 1}:${((v * 180) / Math.PI >= 0 ? "+" : "")}${((v * 180) / Math.PI).toFixed(2)}°`)
                        .join("  ")}
                      ]
                    </div>
                    {workingBundle.hand_eye.uncompensated_translation_consistency_mm != null && (
                      <div className="text-emerald-300">
                        补偿前 → 补偿后：{workingBundle.hand_eye.uncompensated_translation_consistency_mm} mm /{" "}
                        {workingBundle.hand_eye.uncompensated_rotation_consistency_deg}° →{" "}
                        {workingBundle.hand_eye.translation_consistency_mm} mm /{" "}
                        {workingBundle.hand_eye.rotation_consistency_deg}°
                      </div>
                    )}
                  </div>
                )}
            </div>
          ) : (
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 text-slate-500">
              尚未求解手眼外参，请选择算法并点击“运行手眼标定”。
            </div>
          )}

          {/* Generic Configurable Tool Center Point (TCP) Offset */}
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3.5 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-xs font-semibold text-slate-200">
                  通用工具中心点 (TCP) 偏移（相对末端 end_link，原装夹爪默认全 0）
                </div>
                <div className="text-[11px] text-slate-400">
                  更换加长指垫、防滑胶套或吸盘时填写相对偏置即可立即在 FK/IK 中生效，且不会破坏腕部手眼标定。
                </div>
              </div>
              <div className="flex items-center gap-2">
                <button
                  disabled={busy}
                  onClick={() => {
                    const zeros: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
                    setTcpMmDeg(zeros);
                    void handleSaveTcpOffset(zeros);
                  }}
                  className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-300 hover:bg-slate-800 disabled:opacity-50"
                >
                  清零
                </button>
                <button
                  disabled={busy}
                  onClick={() => void handleSaveTcpOffset(tcpMmDeg)}
                  className="rounded bg-slate-700 px-3 py-1 text-[11px] font-medium text-white hover:bg-slate-600 disabled:opacity-50"
                >
                  应用 TCP 偏移
                </button>
              </div>
            </div>
            <div className="grid grid-cols-3 gap-2 md:grid-cols-6 text-[11px]">
              {(
                [
                  ["X (mm)", 0],
                  ["Y (mm)", 1],
                  ["Z (mm)", 2],
                  ["Roll (°)", 3],
                  ["Pitch (°)", 4],
                  ["Yaw (°)", 5],
                ] as const
              ).map(([lbl, idx]) => (
                <label key={lbl} className="space-y-1">
                  <span className="text-slate-400">{lbl}</span>
                  <input
                    type="number"
                    step={idx < 3 ? 0.5 : 0.5}
                    value={tcpMmDeg[idx]}
                    onChange={(e) => {
                      const next = [...tcpMmDeg] as [number, number, number, number, number, number];
                      next[idx] = Number(e.target.value);
                      setTcpMmDeg(next);
                    }}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono"
                  />
                </label>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* FINAL STEP: Verification, Persistence & History */}
      {step === "verify" && (
        <div className="space-y-5">
          <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold">
                  步骤 {isMono ? 4 : 5} · ChArUco 标定测试验证、持久化保存与生效
                </h3>
                <p className="text-slate-400">
                  {isMono
                    ? "综合检验单目内参重投影、手眼多视角一致性与实时画面 ChArUco 3D 反投；通过后落盘并立即同步至 WorldStateStore。"
                    : "综合检验左右单目重投影、双目极线对齐、手眼多视角一致性与实时画面 ChArUco 3D 反投；通过后落盘并立即同步至 WorldStateStore。"}
                </p>
              </div>
              <button
                disabled={busy || !matchedSession}
                onClick={() =>
                  void runAction(
                    () => api.verifyCalibration(matchedSession?.session_id),
                    "已完成全项 ChArUco 标定测试验证。"
                  )
                }
                className="rounded-lg bg-sky-600 px-4 py-2 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
              >
                {busy ? "验证中..." : "运行测试验证"}
              </button>
            </div>

            {workingBundle?.verification && (
              <div className="space-y-2">
                <div
                  className={`rounded-lg border px-3 py-2 font-medium ${
                    workingBundle.verification.passed
                      ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                      : "border-rose-500/40 bg-rose-500/10 text-rose-300"
                  }`}
                >
                  {workingBundle.verification.summary}
                </div>
                <table className="w-full text-left rounded-lg overflow-hidden border border-slate-800">
                  <thead className="bg-slate-950 text-slate-400">
                    <tr>
                      <th className="p-2.5">验证项</th>
                      <th className="p-2.5">实测值</th>
                      <th className="p-2.5">验收阈值</th>
                      <th className="p-2.5 text-right">结论</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800 bg-slate-950/60">
                    {workingBundle.verification.checks.map((c) => (
                      <tr key={c.name}>
                        <td className="p-2.5 text-slate-200">{c.name}</td>
                        <td className="p-2.5 font-mono text-sky-300">{c.value}</td>
                        <td className="p-2.5 font-mono text-slate-400">{c.threshold}</td>
                        <td className="p-2.5 text-right">
                          <span className={c.passed ? "text-emerald-400 font-semibold" : "text-rose-400 font-semibold"}>
                            {c.passed ? "PASS" : "FAIL"}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <div className="grid grid-cols-1 gap-2 md:grid-cols-3 border-t border-slate-800 pt-3">
              <input
                placeholder="自定义标定版本号（留空自动生成）"
                value={versionOverride}
                onChange={(e) => setVersionOverride(e.target.value)}
                className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono"
              />
              <input
                placeholder="备注（如：桌面重新固定相机后 ChArUco 标定）"
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5"
              />
              <button
                disabled={busy || !matchedSession}
                onClick={() =>
                  void runAction(
                    () =>
                      api.activateCalibration({
                        session_id: matchedSession?.session_id,
                        camera_id: selectedCameraId || undefined,
                        version_override: versionOverride || undefined,
                        notes,
                      }),
                    "标定数据已持久化保存并立即应用到 WorldStateStore！"
                  )
                }
                className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-2 font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
              >
                <Save className="h-4 w-4" /> 保存并应用到系统
              </button>
            </div>
          </div>

          {/* Persisted Calibration History */}
          <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold">
              <History className="h-4 w-4 text-sky-400" /> 已存储的历史标定记录
            </h3>
            {historyFeedback && (
              <div
                className={`rounded-lg border px-3 py-1.5 text-[11px] ${
                  historyFeedback.kind === "ok"
                    ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
                    : "border-rose-500/40 bg-rose-500/10 text-rose-200"
                }`}
              >
                {historyFeedback.text}
              </div>
            )}
            {!status?.history.length ? (
              <div className="text-slate-500">暂无已存储的标定版本，完成保存后将自动归档在此。</div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left">
                  <thead className="border-b border-slate-800 text-slate-400">
                    <tr>
                      <th className="p-2">版本号</th>
                      <th className="p-2">相机类型 / 数据源 / 模式</th>
                      <th className="p-2">单目/左目误差</th>
                      <th className="p-2">基线</th>
                      <th className="p-2">手眼误差</th>
                      <th className="p-2 text-right">操作</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {status.history.map((h) => {
                      const byCam = status.active_bundles_by_camera || {};
                      const activeCamIds = Object.entries(byCam)
                        .filter(([, b]) => b?.calibration_version === h.calibration_version)
                        .map(([cid]) => cid);
                      const isActiveSelected = activeBundle?.calibration_version === h.calibration_version;
                      const isActiveElsewhere = !isActiveSelected && activeCamIds.length > 0;
                      const isRowBusy = activatingVersion === h.calibration_version;
                      return (
                        <tr key={h.calibration_version}>
                          <td className="p-2 font-mono text-slate-200">{h.calibration_version}</td>
                          <td className="p-2 text-slate-400">
                            <span className="mr-1.5 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-sky-300">
                              {h.camera_mode === "monocular" ? "单目" : "双目"}
                            </span>
                            {h.source_type} · {h.hand_eye_mode}
                            {h.squares_x && h.squares_y ? ` · ChArUco ${h.squares_x}×${h.squares_y}` : ""}
                          </td>
                          <td className="p-2 font-mono">{h.mono_left_err_px ?? "-"} px</td>
                          <td className="p-2 font-mono">
                            {h.camera_mode === "monocular" ? "-" : `${h.stereo_baseline_mm ?? "-"} mm`}
                          </td>
                          <td className="p-2 font-mono">{h.hand_eye_err_mm ?? "-"} mm</td>
                          <td className="p-2 text-right">
                            {isActiveSelected ? (
                              <span className="text-emerald-400 font-semibold">当前生效</span>
                            ) : (
                              <div className="inline-flex items-center gap-2">
                                {isActiveElsewhere && (
                                  <span className="text-[10px] font-mono text-emerald-300">
                                    已在 {activeCamIds.join(",")} 生效
                                  </span>
                                )}
                                <button
                                  type="button"
                                  disabled={busy || activatingVersion !== null}
                                  onClick={async () => {
                                    setActivatingVersion(h.calibration_version);
                                    setHistoryFeedback(null);
                                    setBanner(null);
                                    try {
                                      const curCamObj = (status.cameras || []).find(
                                        (c) => c.camera_id === (selectedCameraId || status.selected_camera_id)
                                      );
                                      const targetCam =
                                        curCamObj && curCamObj.mount_mode === h.hand_eye_mode
                                          ? curCamObj.camera_id
                                          : undefined;
                                      const res = await api.activateHistoryCalibration(
                                        h.calibration_version,
                                        targetCam
                                      );
                                      const appliedCid = res.camera_id || targetCam || selectedCameraId;
                                      if (appliedCid) {
                                        setSelectedCameraId(appliedCid);
                                      }
                                      const okMsg = `已切换生效标定版本：${h.calibration_version}${appliedCid ? `（应用到相机 ${appliedCid}）` : ""}`;
                                      setHistoryFeedback({ kind: "ok", text: okMsg });
                                      setBanner({ kind: "ok", text: okMsg });
                                      await loadStatus(appliedCid || undefined);
                                      onRefreshGlobal();
                                    } catch (err) {
                                      const errMsg = `切换标定版本失败：${String(err)}`;
                                      setHistoryFeedback({ kind: "err", text: errMsg });
                                      setBanner({ kind: "err", text: errMsg });
                                    } finally {
                                      setActivatingVersion(null);
                                    }
                                  }}
                                  className="rounded bg-slate-800 px-2.5 py-1 text-sky-300 hover:bg-slate-700 disabled:opacity-50"
                                >
                                  {isRowBusy ? "切换中..." : "切换启用"}
                                </button>
                              </div>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

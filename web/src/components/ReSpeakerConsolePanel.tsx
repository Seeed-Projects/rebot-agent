import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Compass,
  Mic,
  MicOff,
  Radio,
  RefreshCw,
  Save,
  Sparkles,
} from "lucide-react";
import {
  api,
  type ReSpeakerDoaReading,
  type VoiceDevicesPayload,
  type VoiceHardwareStatus,
} from "../api/client";
import { VoiceStateIndicator } from "./VoiceStateIndicator";

const STATE_LABELS: Record<string, { label: string; cls: string }> = {
  idle: { label: "未监听", cls: "bg-slate-800 text-slate-300 border-slate-700" },
  awaiting_wake: { label: "待唤醒 (openWakeWord 本地监听)", cls: "bg-indigo-500/20 text-indigo-300 border-indigo-500/40" },
  woken: { label: "已唤醒！正在语音应答...", cls: "bg-emerald-500/25 text-emerald-200 border-emerald-400/60" },
  listening: { label: "ReSpeaker 监听中", cls: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40" },
  speech_detected: { label: "检测到人声，录音中...", cls: "bg-sky-500/20 text-sky-300 border-sky-500/50" },
  processing: { label: "语音识别 & 大模型思考中...", cls: "bg-violet-500/20 text-violet-300 border-violet-500/50" },
  speaking: { label: "正在语音播报（可随时说话打断）", cls: "bg-amber-500/20 text-amber-200 border-amber-500/50" },
  error: { label: "设备异常", cls: "bg-rose-500/20 text-rose-300 border-rose-500/50" },
};

interface Props {
  liveHwStatus?: VoiceHardwareStatus | null;
  onRefreshGlobal?: () => void;
  onOpenVoiceSettings?: () => void;
}

export const ReSpeakerConsolePanel: React.FC<Props> = ({
  liveHwStatus,
  onRefreshGlobal,
  onOpenVoiceSettings,
}) => {
  const [cfg, setCfg] = useState<Record<string, unknown>>({});
  const [devices, setDevices] = useState<VoiceDevicesPayload | null>(null);
  const [hwStatus, setHwStatus] = useState<VoiceHardwareStatus | null>(null);
  const [doaReading, setDoaReading] = useState<ReSpeakerDoaReading | null>(null);
  const [readingDoa, setReadingDoa] = useState(false);
  const [savingDevices, setSavingDevices] = useState(false);
  const [togglingSaveAudio, setTogglingSaveAudio] = useState(false);
  const [notice, setNotice] = useState<{ kind: "ok" | "err"; text: string } | null>(null);

  const historyPane = useRef<HTMLOListElement>(null);
  const followLatest = useRef(true);

  const updateHardwareStatus = useCallback((status: VoiceHardwareStatus) => {
    if (status.doa && (status.doa.available || status.doa.error)) {
      setDoaReading(status.doa);
    }
    setHwStatus((previous) => {
      if (status.turn_history) return status;
      const history = previous && previous.turns_count <= status.turns_count ? previous.turn_history ?? [] : [];
      if (!status.last_transcript || history.at(-1)?.id === status.turns_count) {
        return { ...status, turn_history: history };
      }
      const entry = { id: status.turns_count, transcript: status.last_transcript, reply: status.last_reply };
      return { ...status, turn_history: [...history, entry].slice(-30) };
    });
  }, []);

  const loadAll = useCallback(async () => {
    try {
      const [vc, dev] = await Promise.all([api.getVoiceConfig(), api.getVoiceDevices()]);
      setCfg(vc.config);
      setDevices(dev);
      updateHardwareStatus(dev.hardware);
      if (dev.hardware?.doa) {
        setDoaReading(dev.hardware.doa);
      }
    } catch (err) {
      setNotice({ kind: "err", text: `加载音频硬件配置失败：${String(err)}` });
    }
  }, [updateHardwareStatus]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  useEffect(() => {
    if (liveHwStatus) {
      updateHardwareStatus(liveHwStatus);
    }
  }, [liveHwStatus, updateHardwareStatus]);

  useEffect(() => {
    const intervalMs = hwStatus?.listening ? 1200 : 3500;
    const timer = setInterval(async () => {
      try {
        const st = await api.getVoiceHardwareStatus();
        updateHardwareStatus(st);
      } catch {
        // ignore transient poll error
      }
    }, intervalMs);
    const saveSttAudioEnabled = Boolean(cfg.save_stt_audio_enabled ?? false);
  const sttSavedCount = Number(hwStatus?.stt_saved_count ?? 0);
  const sttRecordingDir = hwStatus?.stt_recording_dir || String(cfg.save_stt_audio_dir || "data/stt_recordings");

  return () => clearInterval(timer);
  }, [hwStatus?.listening, updateHardwareStatus]);

  useEffect(() => {
    const pane = historyPane.current;
    if (pane && followLatest.current) pane.scrollTop = pane.scrollHeight;
  }, [hwStatus?.turns_count]);

  const handleSaveAudioDevices = async () => {
    setSavingDevices(true);
    setNotice(null);
    try {
      const res = await api.updateVoiceConfig({
        audio_input_device: String(cfg.audio_input_device || "auto"),
        audio_input_channel: String(cfg.audio_input_channel || "mono"),
        audio_output_device: String(cfg.audio_output_device || "auto"),
        save_stt_audio_enabled: Boolean(cfg.save_stt_audio_enabled ?? false),
      });
      setCfg(res.config);
      setNotice({ kind: "ok", text: "麦克风与扬声器设备选择已保存并持久化。" });
      onRefreshGlobal?.();
    } catch (err) {
      setNotice({ kind: "err", text: `保存音频设备失败：${String(err)}` });
    } finally {
      setSavingDevices(false);
    }
  };

  const toggleSaveSttAudio = async () => {
    const next = !Boolean(cfg.save_stt_audio_enabled ?? false);
    setTogglingSaveAudio(true);
    setNotice(null);
    try {
      const res = await api.updateVoiceConfig({ save_stt_audio_enabled: next });
      setCfg(res.config);
      const dirHint = String(res.config.save_stt_audio_dir || "data/stt_recordings");
      setNotice({
        kind: "ok",
        text: next
          ? `已开启 STT 录音保存（6ch 模式下同时保存原始 6ch WAV 到 ${dirHint}，实时生效）。`
          : "已关闭 STT 录音保存（不再落盘音频文件，实时生效）。",
      });
      onRefreshGlobal?.();
    } catch (err) {
      setNotice({ kind: "err", text: `切换录音保存开关失败：${String(err)}` });
    } finally {
      setTogglingSaveAudio(false);
    }
  };

  const toggleHardwareListening = async () => {
    setNotice(null);
    try {
      if (hwStatus?.listening) {
        const r = await api.stopVoiceHardware();
        updateHardwareStatus(r.hardware);
        setNotice({ kind: "ok", text: "已停止 ReSpeaker 实时语音监听。" });
      } else {
        await api.updateVoiceConfig({
          audio_input_device: String(cfg.audio_input_device || "auto"),
          audio_input_channel: String(cfg.audio_input_channel || "mono"),
          audio_output_device: String(cfg.audio_output_device || "auto"),
          save_stt_audio_enabled: Boolean(cfg.save_stt_audio_enabled ?? false),
        });
        const r = await api.startVoiceHardware("respeaker_live");
        updateHardwareStatus(r.hardware);
        const recHint = Boolean(cfg.save_stt_audio_enabled ?? false)
          ? "（已开启录音保存）"
          : "（未开启录音保存）";
        setNotice({ kind: "ok", text: `ReSpeaker 实时语音监听已开启${recHint}！现在可以直接对着麦克风说话。` });
      }
      onRefreshGlobal?.();
    } catch (err) {
      setNotice({ kind: "err", text: `切换硬件监听失败：${String(err)}` });
    }
  };

  const handleReadDoa = async () => {
    setReadingDoa(true);
    try {
      const reading = await api.getVoiceHardwareDoa(true);
      setDoaReading(reading);
      if (reading.available) {
        setNotice({
          kind: "ok",
          text: `ReSpeaker 方位角：${reading.adjusted_doa_deg ?? reading.doa_deg}°（${reading.speech_detected ? "检测到人声" : "当前静默"}）`,
        });
      } else {
        setNotice({ kind: "err", text: reading.error || "未能读取 ReSpeaker USB 方位角" });
      }
    } catch (err) {
      setNotice({ kind: "err", text: `读取方位角失败：${String(err)}` });
    } finally {
      setReadingDoa(false);
    }
  };

  const stateMeta = STATE_LABELS[hwStatus?.state || "idle"] || STATE_LABELS.idle;
  const rmsPct = Math.min(100, Math.round(((hwStatus?.current_rms || 0) / 3000) * 100));
  const thresholdPct = Math.min(100, Math.round((Number(cfg.vad_rms_threshold || 450) / 3000) * 100));
  const vadMode = hwStatus?.vad?.mode || String(cfg.vad_provider || "silero_vad");
  const isSileroVad = vadMode === "silero_vad";
  const vadProb = Number(hwStatus?.vad?.prob ?? 0);
  const vadThresholdVal = Number(cfg.vad_threshold ?? 0.5);
  const vadProbPct = Math.min(100, Math.round(vadProb * 100));
  const vadThresholdPct = Math.min(100, Math.round(vadThresholdVal * 100));
  const activeDoa = hwStatus?.doa?.available ? hwStatus.doa : doaReading;
  const doaAngle = activeDoa?.available ? (activeDoa.adjusted_doa_deg ?? activeDoa.doa_deg ?? null) : null;
  const wakeStatus = hwStatus?.wake_word ?? null;
  const isAcousticWake =
    wakeStatus?.mode === "openwakeword" ||
    wakeStatus?.mode === "sherpa_kws" ||
    wakeStatus?.mode === "livekit_kws";
  const wakeThresholdVal = Number(
    wakeStatus?.mode === "sherpa_kws"
      ? (cfg.sherpa_kws_threshold ?? 0.22)
      : wakeStatus?.mode === "livekit_kws"
        ? (cfg.livekit_kws_threshold ?? 0.3)
        : (cfg.wake_word_threshold ?? 0.5)
  );
  const wakePeakVal = Number(wakeStatus?.peak_score ?? 0);
  const wakePeakPct = Math.min(100, Math.round(wakePeakVal * 100));
  const wakeThresholdPct = Math.min(100, Math.round(wakeThresholdVal * 100));
  const selectedWakeModels =
    String(cfg.wake_word_provider || "") === "sherpa_kws"
      ? (Array.isArray(cfg.sherpa_kws_keywords)
          ? cfg.sherpa_kws_keywords.map(String)
          : ["你好MOSS", "Hello MOSS", "Hey MOSS"])
      : String(cfg.wake_word_provider || "") === "livekit_kws"
        ? (Array.isArray(cfg.livekit_kws_models) && cfg.livekit_kws_models.length > 0
            ? cfg.livekit_kws_models.map(String)
            : ["Hello MOSS", "Hey MOSS", "Hi MOSS", "你好 MOSS"])
        : Array.isArray(cfg.wake_word_models)
          ? cfg.wake_word_models.map(String)
          : ["hey_jarvis"];

  const saveSttAudioEnabled = Boolean(cfg.save_stt_audio_enabled ?? false);
  const sttSavedCount = Number(hwStatus?.stt_saved_count ?? 0);
  const sttRecordingDir = hwStatus?.stt_recording_dir || String(cfg.save_stt_audio_dir || "data/stt_recordings");

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4 text-xs space-y-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Radio className="h-4 w-4 text-sky-400" />
          <h3 className="text-sm font-semibold text-slate-100">ReSpeaker XVF3800 硬件语音控制台</h3>
          {devices?.respeaker_detected ? (
            <span className="rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300">
              已检测到 reSpeaker XVF3800
            </span>
          ) : (
            <span className="rounded-full border border-slate-700 bg-slate-800 px-2.5 py-0.5 text-[11px] text-slate-400">
              未检测到 ReSpeaker（使用系统默认音频）
            </span>
          )}
          <span className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${stateMeta.cls}`}>
            {stateMeta.label}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {onOpenVoiceSettings && (
            <button
              type="button"
              onClick={onOpenVoiceSettings}
              className="rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1.5 text-[11px] text-slate-200 hover:bg-slate-700"
            >
              STT / TTS 参数配置 →
            </button>
          )}
          <button
            type="button"
            onClick={() => void loadAll()}
            className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1.5 text-slate-200 hover:bg-slate-700"
          >
            <RefreshCw className="h-3.5 w-3.5" /> 刷新设备
          </button>
          <button
            type="button"
            role="switch"
            aria-checked={saveSttAudioEnabled}
            disabled={togglingSaveAudio}
            onClick={() => void toggleSaveSttAudio()}
            title={
              saveSttAudioEnabled
                ? `点击关闭 STT 录音保存（当前目录：${sttRecordingDir}）`
                : `点击开启 STT 录音保存（保存目录：${sttRecordingDir}，6ch 模式下含原始 6ch WAV）`
            }
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition-colors disabled:opacity-50 ${
              saveSttAudioEnabled
                ? "border-rose-500/50 bg-rose-500/15 text-rose-200 hover:bg-rose-500/25"
                : "border-slate-700 bg-slate-800/80 text-slate-300 hover:bg-slate-700"
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                saveSttAudioEnabled ? "bg-rose-400 animate-pulse" : "bg-slate-500"
              }`}
            />
            {saveSttAudioEnabled
              ? `保存录音: 开${sttSavedCount > 0 ? ` (${sttSavedCount}条)` : ""}`
              : "保存录音: 关"}
          </button>
          <button
            type="button"
            onClick={() => void toggleHardwareListening()}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-medium text-white ${
              hwStatus?.listening
                ? "bg-rose-600 hover:bg-rose-500"
                : "bg-emerald-600 hover:bg-emerald-500"
            }`}
          >
            {hwStatus?.listening ? (
              <>
                <MicOff className="h-3.5 w-3.5" /> 停止 ReSpeaker 监听
              </>
            ) : (
              <>
                <Mic className="h-3.5 w-3.5" /> 开启 ReSpeaker 实时语音对话
              </>
            )}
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

      <VoiceStateIndicator
        hw={hwStatus}
        variant="banner"
        wakeModelsHint={selectedWakeModels}
        sessionTimeoutSec={Number(cfg.wake_word_session_timeout_sec ?? 10)}
      />

      <div className="grid grid-cols-1 gap-3 md:grid-cols-12 items-end">
        <label className="md:col-span-4 space-y-1">
          <span className="text-slate-400">麦克风输入设备</span>
          <select
            value={String(cfg.audio_input_device || "auto")}
            onChange={(e) => setCfg({ ...cfg, audio_input_device: e.target.value })}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5"
          >
            <option value="auto">自动选择（优先 ReSpeaker XVF3800）</option>
            {(devices?.inputs || []).map((d) => (
              <option key={d.name} value={d.name}>
                {d.is_respeaker ? "★ [ReSpeaker] " : ""}
                {d.label}
              </option>
            ))}
          </select>
        </label>
        <label className="md:col-span-2 space-y-1">
          <span className="text-slate-400">采集声道</span>
          <select
            value={String(cfg.audio_input_channel || "mono")}
            onChange={(e) => setCfg({ ...cfg, audio_input_channel: e.target.value })}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5"
          >
            <option value="mono">默认单声道</option>
            <option value="6ch">6通道全双工 (IPDnet2 DOA + D&amp;S唤醒 + MVDR+PEM识别 · 67mm推荐)</option>
            <option value="dual">双路分离 (右唤醒 + 左AGC识别)</option>
            <option value="left">左声道 (非线性+AGC)</option>
            <option value="right">右声道 (线性波束)</option>
          </select>
        </label>
        <label className="md:col-span-4 space-y-1">
          <span className="text-slate-400">扬声器输出设备</span>
          <select
            value={String(cfg.audio_output_device || "auto")}
            onChange={(e) => setCfg({ ...cfg, audio_output_device: e.target.value })}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5"
          >
            <option value="auto">自动选择（优先 ReSpeaker 模拟输出）</option>
            {(devices?.outputs || []).map((d) => (
              <option key={d.name} value={d.name}>
                {d.is_respeaker ? "★ [ReSpeaker] " : ""}
                {d.label}
              </option>
            ))}
          </select>
        </label>
        <div className="md:col-span-2">
          <button
            type="button"
            disabled={savingDevices}
            onClick={() => void handleSaveAudioDevices()}
            className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
          >
            <Save className="h-3.5 w-3.5" /> {savingDevices ? "保存中..." : "保存音频设备"}
          </button>
        </div>
      </div>

      {/* Live DoA Compass + RMS Meter + Last Turns */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
        {/* ReSpeaker DoA Compass Card */}
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 font-medium text-slate-200">
              <Compass className="h-3.5 w-3.5 text-sky-400" /> 声源方位角 (DoA)
            </span>
            <button
              type="button"
              disabled={readingDoa}
              onClick={() => void handleReadDoa()}
              className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-slate-200 hover:bg-slate-700 disabled:opacity-50"
            >
              {readingDoa ? "读取中..." : "立即读取"}
            </button>
          </div>

          <div className="flex items-center gap-3">
            <svg viewBox="0 0 100 100" className="h-20 w-20 shrink-0" aria-label="ReSpeaker DoA 方位盘">
              <circle cx="50" cy="50" r="42" fill="#020617" stroke="#334155" strokeWidth="1.5" />
              <circle cx="50" cy="50" r="26" fill="none" stroke="#1e293b" strokeDasharray="3 3" strokeWidth="1" />
              <text x="50" y="16" textAnchor="middle" fill="#94a3b8" fontSize="8">0°</text>
              <text x="85" y="53" textAnchor="middle" fill="#94a3b8" fontSize="8">90°</text>
              <text x="50" y="90" textAnchor="middle" fill="#94a3b8" fontSize="8">180°</text>
              <text x="15" y="53" textAnchor="middle" fill="#94a3b8" fontSize="8">270°</text>
              {doaAngle !== null && (
                <g
                  transform={`rotate(${doaAngle} 50 50)`}
                  opacity={activeDoa?.speech_detected ? 1 : 0.45}
                >
                  <line
                    x1="50"
                    y1="50"
                    x2="50"
                    y2="14"
                    stroke={activeDoa?.speech_detected ? "#34d399" : "#38bdf8"}
                    strokeWidth="3"
                    strokeLinecap="round"
                  />
                  <circle
                    cx="50"
                    cy="14"
                    r="4"
                    fill={activeDoa?.speech_detected ? "#34d399" : "#38bdf8"}
                  />
                </g>
              )}
              <circle cx="50" cy="50" r="3.5" fill="#e2e8f0" />
            </svg>

            <div className="min-w-0 flex-1 space-y-1 text-[11px]">
              <div className="flex items-baseline gap-2">
                <span className="text-xl font-bold tabular-nums text-sky-300">
                  {doaAngle !== null ? `${doaAngle}°` : "--°"}
                </span>
                {activeDoa?.available && (
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                      activeDoa.speech_detected
                        ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                        : "bg-slate-800 text-slate-400 border border-slate-700"
                    }`}
                  >
                    {activeDoa.speech_detected ? "人声活跃" : doaAngle !== null ? "保持" : "静默"}
                  </span>
                )}
              </div>
              {activeDoa?.available ? (
                <div className="space-y-0.5 text-slate-400">
                  <div>
                    原始角度:{" "}
                    <span className="font-mono text-slate-300">
                      {activeDoa.doa_deg !== null && activeDoa.doa_deg !== undefined
                        ? `${activeDoa.doa_deg}°`
                        : "--°"}
                    </span>
                    {activeDoa.firmware_version ? ` · FW ${activeDoa.firmware_version}` : ""}
                  </div>
                  {activeDoa.vendor_id && (
                    <div className="font-mono text-[10px] text-slate-500">
                      USB {activeDoa.vendor_id}:{activeDoa.product_id || "auto"}
                    </div>
                  )}
                  {activeDoa.azimuth_deg && activeDoa.azimuth_deg.length > 0 && (
                    <div className="font-mono text-[10px] text-slate-400 truncate" title={activeDoa.azimuth_deg.join(", ")}>
                      波束: {activeDoa.azimuth_deg.map((d: number) => `${d}°`).join(" / ")}
                    </div>
                  )}
                </div>
              ) : (
                <p className="text-[10px] leading-4 text-slate-400 break-words">
                  {activeDoa?.error || "点击「立即读取」或在每次语音聆听结束后自动经 USB 更新 XVF3800 声源方位角。"}
                </p>
              )}
            </div>
          </div>

          {wakeStatus && isAcousticWake && (
            <div
              className={`rounded border px-2.5 py-1.5 text-[10px] space-y-1.5 ${
                wakeStatus.awake || hwStatus?.state === "woken"
                  ? "border-emerald-400/60 bg-emerald-500/15 text-emerald-100"
                  : "border-indigo-500/30 bg-indigo-500/10 text-indigo-200"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-1">
                <span className="font-medium">
                  <Sparkles className="inline h-3 w-3 mr-1" />
                  {hwStatus?.state === "woken"
                    ? `已唤醒 (${wakeStatus.last_wake_word}) · 应答「${wakeStatus.last_wake_reply || String(cfg.wake_word_reply_text || "我在，请说。")}」`
                    : wakeStatus.awake
                      ? `已唤醒 (${wakeStatus.last_wake_word})，请说指令 · 剩余 ${wakeStatus.awake_remaining_sec}s`
                      : wakeStatus.last_wake_word
                        ? `待唤醒 · 上次 ${wakeStatus.last_wake_word} (${wakeStatus.last_wake_score.toFixed(2)})`
                        : wakeStatus.mode === "livekit_kws"
                          ? "本地 LiveKit KWS (MOSS) 待唤醒"
                          : wakeStatus.mode === "sherpa_kws"
                            ? "本地 Sherpa-ONNX 中英多词待唤醒"
                            : "本地 openWakeWord 待唤醒"}
                </span>
                <span className="font-mono text-[10px] opacity-85">
                  累计 {wakeStatus.wake_count ?? 0} 次
                  {wakeStatus.last_wake_doa_deg != null ? ` · ${wakeStatus.last_wake_doa_deg}°` : ""}
                </span>
              </div>
              <div className="space-y-0.5">
                <div className="flex items-center justify-between text-[10px] opacity-80">
                  <span>
                    置信度峰值: <span className="font-mono">{wakePeakVal.toFixed(2)}</span> / 阈值{" "}
                    <span className="font-mono">{wakeThresholdVal.toFixed(2)}</span>
                  </span>
                </div>
                <div className="relative h-1.5 w-full overflow-hidden rounded-full bg-slate-900/90">
                  <div
                    className={`h-full rounded-full transition-all duration-150 ${
                      wakePeakVal >= wakeThresholdVal ? "bg-emerald-400" : "bg-indigo-400"
                    }`}
                    style={{ width: `${wakePeakPct}%` }}
                  />
                  <div
                    className="absolute top-0 bottom-0 w-0.5 bg-amber-300"
                    style={{ left: `${wakeThresholdPct}%` }}
                    title="唤醒词触发阈值"
                  />
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Live Silero VAD v6 + RMS Meter + Turn History */}
        <div className="lg:col-span-2 rounded-lg border border-slate-800 bg-slate-950/70 p-3 space-y-2">
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            {isSileroVad ? (
              <span>
                Silero VAD {hwStatus?.vad?.version || "v6"} 语音概率:{" "}
                <span className="font-mono text-slate-200">{vadProb.toFixed(2)}</span> / 阈值{" "}
                <span className="font-mono">{vadThresholdVal.toFixed(2)}</span> · RMS:{" "}
                <span className="font-mono">{hwStatus?.current_rms ?? 0}</span>
              </span>
            ) : (
              <span>实时收音电平 (RMS: {hwStatus?.current_rms ?? 0} / 触发阈值: {String(cfg.vad_rms_threshold || 450)})</span>
            )}
            <span>已完成对话轮次: {hwStatus?.turns_count ?? 0}</span>
          </div>
          {isSileroVad ? (
            <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className={`h-full rounded-full transition-all duration-150 ${
                  vadProb >= vadThresholdVal
                    ? "bg-gradient-to-r from-emerald-500 to-teal-300"
                    : "bg-gradient-to-r from-sky-600 to-sky-400"
                }`}
                style={{ width: `${vadProbPct}%` }}
              />
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-rose-400"
                style={{ left: `${vadThresholdPct}%` }}
                title="Silero VAD v6 触发阈值"
              />
            </div>
          ) : (
            <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full rounded-full bg-gradient-to-r from-emerald-500 via-sky-400 to-amber-400 transition-all duration-150"
                style={{ width: `${rmsPct}%` }}
              />
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-rose-400"
                style={{ left: `${thresholdPct}%` }}
                title="VAD 触发阈值"
              />
            </div>
          )}
          <ol
            ref={historyPane}
            aria-label="最近对话"
            tabIndex={0}
            onScroll={(e) => {
              const pane = e.currentTarget;
              followLatest.current = pane.scrollHeight - pane.scrollTop - pane.clientHeight < 12;
            }}
            className="h-28 min-h-0 overflow-y-scroll overscroll-y-contain [scrollbar-gutter:stable] [scrollbar-color:#64748b_#0f172a] divide-y divide-slate-800 text-xs leading-5"
          >
            {(hwStatus?.turn_history ?? []).map((turn) => (
              <li key={turn.id} className="py-1">
                {turn.transcript && (
                  <p className="flex gap-2 items-baseline">
                    <span className="w-10 shrink-0 text-sky-400">你</span>
                    <span className="whitespace-pre-wrap break-words min-w-0 flex-1">{turn.transcript}</span>
                    {turn.wake_word && (
                      <span className="shrink-0 rounded bg-indigo-500/20 px-1.5 py-0.2 text-[10px] text-indigo-300">
                        {turn.wake_word}
                      </span>
                    )}
                    {turn.doa_deg != null && (
                      <span className="shrink-0 rounded bg-sky-500/15 px-1.5 py-0.2 font-mono text-[10px] text-sky-300">
                        {turn.doa_deg}°
                      </span>
                    )}
                    {turn.first_voice_response_ms != null && (
                      <span
                        className="shrink-0 rounded bg-emerald-500/15 px-1.5 py-0.2 font-mono text-[10px] text-emerald-300"
                        title="说停到首字发声延迟"
                      >
                        {turn.first_voice_response_ms >= 1000
                          ? `${(turn.first_voice_response_ms / 1000).toFixed(2)}s`
                          : `${Math.round(turn.first_voice_response_ms)}ms`}
                      </span>
                    )}
                  </p>
                )}
                {turn.reply && (
                  <p className="flex gap-2">
                    <span
                      className={`w-10 shrink-0 ${
                        turn.kind === "task_step"
                          ? "text-violet-400"
                          : turn.kind === "task_result"
                            ? "text-amber-300"
                            : "text-emerald-400"
                      }`}
                    >
                      {turn.kind === "task_step" ? "步骤" : turn.kind === "task_result" ? "结果" : "机械臂"}
                    </span>
                    <span className="whitespace-pre-wrap break-words min-w-0">{turn.reply}</span>
                  </p>
                )}
              </li>
            ))}
          </ol>
          {hwStatus?.last_error && <div className="text-xs text-rose-300">异常：{hwStatus.last_error}</div>}
        </div>
      </div>
    </div>
  );
};

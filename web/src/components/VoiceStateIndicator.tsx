import React from "react";
import {
  AlertCircle,
  Loader2,
  Mic,
  MicOff,
  Radio,
  Sparkles,
  Volume2,
} from "lucide-react";
import type { VoiceHardwareStatus } from "../api/client";

export interface VoiceStateMeta {
  key: string;
  shortLabel: string;
  title: string;
  subtitle: string;
  pillCls: string;
  bannerCls: string;
  dotCls: string;
  pulse: boolean;
}

export function getVoiceStateMeta(
  hw: VoiceHardwareStatus | null | undefined,
  wakeModelsHint?: string[]
): VoiceStateMeta {
  const rawState = !hw || !hw.listening ? "idle" : hw.state || "listening";
  const wake = hw?.wake_word;
  const isOww =
    wake?.mode === "openwakeword" || wake?.mode === "sherpa_kws" || wake?.mode === "livekit_kws";
  const awakeSec = wake?.awake_remaining_sec ?? 0;
  const modelsText =
    wakeModelsHint && wakeModelsHint.length > 0
      ? wakeModelsHint.join(" / ")
      : wake?.last_wake_word || "唤醒词";

  switch (rawState) {
    case "awaiting_wake":
      return {
        key: "awaiting_wake",
        shortLabel: "等待唤醒",
        title: "等待唤醒中",
        subtitle: `请先说出唤醒词（${modelsText}）唤醒设备后再下达指令`,
        pillCls: "border-indigo-500/50 bg-indigo-500/15 text-indigo-200 hover:bg-indigo-500/25",
        bannerCls: "border-indigo-500/45 bg-indigo-500/10 text-indigo-100",
        dotCls: "bg-indigo-400",
        pulse: false,
      };
    case "woken":
      return {
        key: "woken",
        shortLabel: "已唤醒",
        title: "已唤醒 · 正在应答",
        subtitle: `正在播报唤醒应答「${wake?.last_wake_reply || "我在，请说。"}」，播完后即可说话`,
        pillCls: "border-emerald-400/60 bg-emerald-500/20 text-emerald-100 hover:bg-emerald-500/30",
        bannerCls: "border-emerald-400/55 bg-emerald-500/15 text-emerald-100",
        dotCls: "bg-emerald-300",
        pulse: true,
      };
    case "listening":
      return {
        key: "listening",
        shortLabel: isOww && awakeSec > 0 ? `聆听中 ${awakeSec.toFixed(0)}s` : "聆听中",
        title: isOww ? "正在聆听指令（已唤醒）" : "正在持续聆听中",
        subtitle:
          isOww && awakeSec > 0
            ? `请直接说出你的问题或指令 · 剩余等待窗口 ${awakeSec.toFixed(1)} 秒`
            : "麦克风就绪，请直接对着设备说话",
        pillCls: "border-emerald-500/60 bg-emerald-500/20 text-emerald-200 hover:bg-emerald-500/30",
        bannerCls: "border-emerald-500/55 bg-emerald-500/15 text-emerald-100",
        dotCls: "bg-emerald-400",
        pulse: true,
      };
    case "speech_detected":
      return {
        key: "speech_detected",
        shortLabel: "收音中",
        title: "检测到人声 · 正在收音",
        subtitle: "正在实时采集并上传语音，说完停顿片刻即可自动回复",
        pillCls: "border-sky-400/60 bg-sky-500/20 text-sky-200 hover:bg-sky-500/30",
        bannerCls: "border-sky-400/55 bg-sky-500/15 text-sky-100",
        dotCls: "bg-sky-400",
        pulse: true,
      };
    case "processing":
      return {
        key: "processing",
        shortLabel: "思考中",
        title: "语音识别 & 模型处理中",
        subtitle: "正在理解你的指令并生成回复或任务计划...",
        pillCls: "border-violet-400/60 bg-violet-500/20 text-violet-200 hover:bg-violet-500/30",
        bannerCls: "border-violet-400/55 bg-violet-500/15 text-violet-100",
        dotCls: "bg-violet-400",
        pulse: true,
      };
    case "speaking":
      return {
        key: "speaking",
        shortLabel: "播报中",
        title: "正在语音播报",
        subtitle: "设备正在说话，开启语音打断时随时开口即可打断",
        pillCls: "border-amber-400/60 bg-amber-500/20 text-amber-200 hover:bg-amber-500/30",
        bannerCls: "border-amber-400/55 bg-amber-500/15 text-amber-100",
        dotCls: "bg-amber-400",
        pulse: true,
      };
    case "error":
      return {
        key: "error",
        shortLabel: "语音异常",
        title: "语音设备异常",
        subtitle: hw?.last_error || "麦克风或音频服务出现异常，请检查设备连接",
        pillCls: "border-rose-500/60 bg-rose-500/20 text-rose-200 hover:bg-rose-500/30",
        bannerCls: "border-rose-500/55 bg-rose-500/15 text-rose-100",
        dotCls: "bg-rose-400",
        pulse: false,
      };
    default:
      return {
        key: "idle",
        shortLabel: "语音未开启",
        title: "语音监听未开启",
        subtitle: "前往「语音服务」点击「开启 ReSpeaker 实时语音对话」即可使用",
        pillCls: "border-slate-700 bg-slate-800/80 text-slate-300 hover:bg-slate-700/80",
        bannerCls: "border-slate-700/80 bg-slate-950/70 text-slate-300",
        dotCls: "bg-slate-500",
        pulse: false,
      };
  }
}

function StateIcon({ stateKey, className }: { stateKey: string; className?: string }) {
  switch (stateKey) {
    case "awaiting_wake":
      return <Sparkles className={className} />;
    case "woken":
    case "listening":
      return <Mic className={className} />;
    case "speech_detected":
      return <Radio className={className} />;
    case "processing":
      return <Loader2 className={`${className || ""} animate-spin`} />;
    case "speaking":
      return <Volume2 className={className} />;
    case "error":
      return <AlertCircle className={className} />;
    default:
      return <MicOff className={className} />;
  }
}

interface Props {
  hw: VoiceHardwareStatus | null | undefined;
  variant?: "pill" | "banner";
  wakeModelsHint?: string[];
  sessionTimeoutSec?: number;
  onClick?: () => void;
}

export const VoiceStateIndicator: React.FC<Props> = ({
  hw,
  variant = "pill",
  wakeModelsHint,
  sessionTimeoutSec = 10,
  onClick,
}) => {
  const meta = getVoiceStateMeta(hw, wakeModelsHint);

  if (variant === "pill") {
    return (
      <button
        type="button"
        onClick={onClick}
        title={`${meta.title}：${meta.subtitle}`}
        className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-semibold transition ${meta.pillCls}`}
      >
        <span className="relative flex h-2.5 w-2.5">
          {meta.pulse && (
            <span
              className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-75 ${meta.dotCls}`}
            />
          )}
          <span className={`relative inline-flex h-2.5 w-2.5 rounded-full ${meta.dotCls}`} />
        </span>
        <StateIcon stateKey={meta.key} className="h-3.5 w-3.5 shrink-0" />
        <span>语音：{meta.shortLabel}</span>
      </button>
    );
  }

  const isAcousticWake =
    hw?.wake_word?.mode === "openwakeword" ||
    hw?.wake_word?.mode === "sherpa_kws" ||
    hw?.wake_word?.mode === "livekit_kws";
  const awakeSec = hw?.wake_word?.awake_remaining_sec ?? 0;
  const showAwakeBar =
    meta.key === "listening" && isAcousticWake && awakeSec > 0 && sessionTimeoutSec > 0;
  const awakePct = Math.min(100, Math.max(0, Math.round((awakeSec / sessionTimeoutSec) * 100)));

  return (
    <div className={`rounded-xl border px-4 py-3 transition-colors ${meta.bannerCls}`}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          <div className="relative flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-slate-950/50 border border-current/25">
            {meta.pulse && (
              <span
                className={`absolute inset-0 rounded-full opacity-25 animate-ping ${meta.dotCls}`}
              />
            )}
            <StateIcon stateKey={meta.key} className="relative h-5 w-5" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm font-bold tracking-tight">{meta.title}</span>
              <span className="rounded-full bg-slate-950/40 px-2 py-0.5 text-[10px] font-mono uppercase opacity-90">
                {meta.key}
              </span>
            </div>
            <p className="mt-0.5 text-xs opacity-85 break-words">{meta.subtitle}</p>
          </div>
        </div>

        <div className="flex items-center gap-2 text-[11px] font-mono opacity-90">
          {isAcousticWake && (
            <span className="rounded-md bg-slate-950/40 px-2 py-1">
              模式: {meta.key === "awaiting_wake" ? "待唤醒" : meta.key === "listening" ? "已唤醒聆听" : meta.shortLabel}
            </span>
          )}
          {hw?.listening && (
            <span className="rounded-md bg-slate-950/40 px-2 py-1">
              RMS {Math.round(hw.current_rms)}
            </span>
          )}
        </div>
      </div>

      {showAwakeBar && (
        <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-950/50">
          <div
            className="h-full rounded-full bg-emerald-400 transition-all duration-300"
            style={{ width: `${awakePct}%` }}
          />
        </div>
      )}
    </div>
  );
};

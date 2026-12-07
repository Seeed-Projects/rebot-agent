import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Mic,
  MicOff,
  Radio,
  RefreshCw,
  Save,
  Volume2,
  Wand2,
} from "lucide-react";
import {
  api,
  type SttVendorPreset,
  type TtsVendorPreset,
  type VoiceDevicesPayload,
  type VoiceHardwareStatus,
} from "../api/client";

const STATE_LABELS: Record<string, { label: string; cls: string }> = {
  idle: { label: "未监听", cls: "bg-slate-800 text-slate-300 border-slate-700" },
  listening: { label: "ReSpeaker 监听中", cls: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40" },
  speech_detected: { label: "检测到人声，录音中...", cls: "bg-sky-500/20 text-sky-300 border-sky-500/50" },
  processing: { label: "语音识别 & 大模型思考中...", cls: "bg-violet-500/20 text-violet-300 border-violet-500/50" },
  speaking: { label: "正在语音播报（可随时说话打断）", cls: "bg-amber-500/20 text-amber-200 border-amber-500/50" },
  error: { label: "设备异常", cls: "bg-rose-500/20 text-rose-300 border-rose-500/50" },
};

export const VoicePage: React.FC = () => {
  const [cfg, setCfg] = useState<Record<string, unknown>>({});
  const [sttPresets, setSttPresets] = useState<SttVendorPreset[]>([]);
  const [ttsPresets, setTtsPresets] = useState<TtsVendorPreset[]>([]);
  const [sttKeyMasked, setSttKeyMasked] = useState("");
  const [ttsKeyMasked, setTtsKeyMasked] = useState("");
  const [hasSttKey, setHasSttKey] = useState(false);
  const [hasTtsKey, setHasTtsKey] = useState(false);

  const [sttApiKey, setSttApiKey] = useState("");
  const [ttsApiKey, setTtsApiKey] = useState("");
  const [useCustomSttUrl, setUseCustomSttUrl] = useState(false);
  const [useCustomTtsUrl, setUseCustomTtsUrl] = useState(false);
  const [sttCustomModel, setSttCustomModel] = useState(false);
  const [ttsCustomModel, setTtsCustomModel] = useState(false);
  const [ttsCustomVoice, setTtsCustomVoice] = useState(false);

  const [devices, setDevices] = useState<VoiceDevicesPayload | null>(null);
  const [hwStatus, setHwStatus] = useState<VoiceHardwareStatus | null>(null);
  const historyPane = useRef<HTMLOListElement>(null);
  const followLatest = useRef(true);

  useEffect(() => {
    const pane = historyPane.current;
    if (pane && followLatest.current) pane.scrollTop = pane.scrollHeight;
  }, [hwStatus?.turns_count]);

  const [healthStatus, setHealthStatus] = useState<Record<string, unknown> | null>(null);
  const [notice, setNotice] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [saving, setSaving] = useState(false);
  const [recording, setRecording] = useState(false);

  const [ttsText, setTtsText] = useState("你好，ReSpeaker 语音交互和机械臂系统已连接成功。");
  const [playTtsOnHw, setPlayTtsOnHw] = useState(true);
  const [audioSrc, setAudioSrc] = useState<string | null>(null);
  const previewAudio = useRef<HTMLAudioElement>(null);
  useEffect(() => {
    if (previewAudio.current) previewAudio.current.volume = Number(cfg.playback_volume_percent ?? 100) / 100;
  }, [audioSrc, cfg.playback_volume_percent]);
  const [testLog, setTestLog] = useState("");

  const updateHardwareStatus = (status: VoiceHardwareStatus) => {
    setHwStatus((previous) => {
      if (status.turn_history) return status;
      // Older servers expose only the last turn. Keep the turns seen by this page.
      const history = previous && previous.turns_count <= status.turns_count ? previous.turn_history ?? [] : [];
      if (!status.last_transcript || history.at(-1)?.id === status.turns_count) {
        return { ...status, turn_history: history };
      }
      const entry = { id: status.turns_count, transcript: status.last_transcript, reply: status.last_reply };
      return { ...status, turn_history: [...history, entry].slice(-30) };
    });
  };

  const loadAll = async () => {
    try {
      const [vc, dev] = await Promise.all([api.getVoiceConfig(), api.getVoiceDevices()]);
      const c = vc.config;
      setCfg(c);
      setSttKeyMasked(vc.stt_key_masked || "");
      setTtsKeyMasked(vc.tts_key_masked || "");
      setHasSttKey(Boolean(vc.has_stt_key));
      setHasTtsKey(Boolean(vc.has_tts_key));
      const sp = vc.stt_presets || [];
      const tp = vc.tts_presets || [];
      setSttPresets(sp);
      setTtsPresets(tp);
      setDevices(dev);
      updateHardwareStatus(dev.hardware);

      const sttP = sp.find((x) => x.vendor_id === String(c.stt_vendor || "mock"));
      const ttsP = tp.find((x) => x.vendor_id === String(c.tts_vendor || "mock"));
      const curSttUrl = String(c.remote_stt_base_url || "");
      const curTtsUrl = String(c.remote_tts_base_url || "");
      setUseCustomSttUrl(Boolean(sttP && (!sttP.url_optional || (curSttUrl && curSttUrl !== sttP.default_base_url))));
      setUseCustomTtsUrl(Boolean(ttsP && (!ttsP.url_optional || (curTtsUrl && curTtsUrl !== ttsP.default_base_url))));
      setSttCustomModel(Boolean(sttP && sttP.models.length > 0 && !sttP.models.includes(String(c.stt_model || ""))));
      setTtsCustomModel(Boolean(ttsP && ttsP.models.length > 0 && !ttsP.models.includes(String(c.tts_model || ""))));
      setTtsCustomVoice(
        Boolean(ttsP && ttsP.voices.length > 0 && !ttsP.voices.some((v) => v.id === String(c.tts_voice || "")))
      );
    } catch (err) {
      setNotice({ kind: "err", text: `加载语音配置失败：${String(err)}` });
    }
  };

  useEffect(() => {
    void loadAll();
  }, []);

  // Poll hardware mic RMS & status while listening
  useEffect(() => {
    if (!hwStatus?.listening) return;
    const timer = window.setInterval(async () => {
      try {
        const s = await api.getVoiceHardwareStatus();
        updateHardwareStatus(s);
      } catch {
        // ignore transient poll errors
      }
    }, 400);
    return () => window.clearInterval(timer);
  }, [hwStatus?.listening]);

  const activeSttPreset = sttPresets.find((p) => p.vendor_id === String(cfg.stt_vendor || "mock"));
  const activeTtsPreset = ttsPresets.find((p) => p.vendor_id === String(cfg.tts_vendor || "mock"));

  const handleSttVendorChange = (nextVendor: string) => {
    const p = sttPresets.find((x) => x.vendor_id === nextVendor);
    if (!p) return;
    setCfg({
      ...cfg,
      stt_vendor: p.vendor_id,
      stt_provider: p.stt_provider,
      stt_model: p.models[0] || "whisper-1",
      remote_stt_base_url: p.url_optional ? "" : p.default_base_url,
    });
    setSttApiKey("");
    setHasSttKey(false);
    setUseCustomSttUrl(!p.url_optional);
    setSttCustomModel(false);
  };

  const handleTtsVendorChange = (nextVendor: string) => {
    const p = ttsPresets.find((x) => x.vendor_id === nextVendor);
    if (!p) return;
    setCfg({
      ...cfg,
      tts_vendor: p.vendor_id,
      tts_provider: p.tts_provider,
      tts_model: p.models[0] || "tts-1",
      tts_voice: p.voices[0]?.id || "alloy",
      remote_tts_base_url: p.url_optional ? "" : p.default_base_url,
    });
    setTtsApiKey("");
    setHasTtsKey(false);
    setUseCustomTtsUrl(!p.url_optional);
    setTtsCustomModel(false);
    setTtsCustomVoice(false);
  };

  const handleSave = async () => {
    setSaving(true);
    setNotice(null);
    try {
      const payload: Record<string, unknown> = {
        ...cfg,
        remote_stt_base_url: useCustomSttUrl
          ? String(cfg.remote_stt_base_url || "").trim()
          : activeSttPreset?.default_base_url || "",
        remote_tts_base_url: useCustomTtsUrl
          ? String(cfg.remote_tts_base_url || "").trim()
          : activeTtsPreset?.default_base_url || "",
      };
      if (sttApiKey.trim()) payload.stt_api_key = sttApiKey.trim();
      if (ttsApiKey.trim()) payload.tts_api_key = ttsApiKey.trim();

      const res = await api.updateVoiceConfig(payload);
      setSttKeyMasked(res.stt_key_masked || "");
      setTtsKeyMasked(res.tts_key_masked || "");
      setHasSttKey(Boolean(res.has_stt_key));
      setHasTtsKey(Boolean(res.has_tts_key));
      setSttApiKey("");
      setTtsApiKey("");
      setNotice({ kind: "ok", text: "语音服务与 ReSpeaker 音频配置已保存并持久化！" });
      if (cfg.stt_vendor === "volcengine" || cfg.tts_vendor === "volcengine") {
        setHealthStatus(null);
      } else {
        setHealthStatus(await api.testVoiceServices());
      }
    } catch (err) {
      setNotice({ kind: "err", text: `保存失败：${String(err)}` });
    } finally {
      setSaving(false);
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
        // Ensure latest device & VAD config is saved before starting
        await api.updateVoiceConfig({
          audio_input_device: cfg.audio_input_device,
          audio_output_device: cfg.audio_output_device,
          vad_provider: "energy_vad",
          vad_rms_threshold: Number(cfg.vad_rms_threshold || 450),
          vad_silence_sec: Number(cfg.vad_silence_sec || 0.9),
          hardware_playback_enabled: Boolean(cfg.hardware_playback_enabled ?? true),
          playback_volume_percent: Number(cfg.playback_volume_percent ?? 100),
        });
        const r = await api.startVoiceHardware("respeaker_live");
        updateHardwareStatus(r.hardware);
        setNotice({
          kind: "ok",
          text: "ReSpeaker 实时语音对话已开启！现在可以直接对着麦克风说话。",
        });
      }
    } catch (err) {
      setNotice({ kind: "err", text: `切换硬件监听失败：${String(err)}` });
    }
  };

  const runMicRecordTest = async (runAgent: boolean) => {
    setRecording(true);
    setNotice(null);
    setTestLog(runAgent ? "正在通过 ReSpeaker 录音 3.5 秒，请说话（将执行完整对话与播报）..." : "正在通过 ReSpeaker 录音 3.5 秒，请说话...");
    try {
      const res = await api.recordTestVoiceHardware(3.5, runAgent);
      if (!res.ok) {
        setTestLog(`录音/识别失败：${res.error || "未知错误"}`);
        setNotice({ kind: "err", text: res.error || "录音测试失败" });
      } else {
        const lines = [
          `录音完成 (${res.audio_bytes} bytes · 音量 RMS=${res.rms})`,
          `STT (${res.provider}, ${res.latency_ms}ms) -> 「${res.transcript || "(未识别到文字)"}」`,
        ];
        if (res.reply) {
          lines.push(`机械臂回复 (${res.first_voice_response_ms ?? "-"}ms) -> 「${res.reply}」`);
        }
        setTestLog(lines.join("\n"));
        if (res.tts_chunks?.[0]?.audio_b64) {
          setAudioSrc(`data:${res.tts_chunks[0].mime_type};base64,${res.tts_chunks[0].audio_b64}`);
        }
      }
    } catch (err) {
      setTestLog(`测试出错：${String(err)}`);
    } finally {
      setRecording(false);
    }
  };

  const runHealth = async () => {
    const res = await api.testVoiceServices();
    setHealthStatus(res);
  };

  const runTtsTest = async () => {
    setAudioSrc(null);
    setTestLog("正在合成语音...");
    try {
      const res = await api.testVoiceTts(ttsText, playTtsOnHw);
      if (!res.ok) {
        setTestLog(`TTS 试听失败：${res.error || "未知错误"}`);
        setNotice({ kind: "err", text: res.error || "TTS 试听失败" });
        return;
      }
      setTestLog(
        `TTS 合成成功！首帧延迟 ${res.first_voice_response_ms ?? "-"} ms，共 ${res.chunks.length} 段音频${playTtsOnHw ? "（已从选定设备输出）" : ""}。`
      );
      if (res.chunks[0]?.audio_b64) {
        setAudioSrc(`data:${res.chunks[0].mime_type};base64,${res.chunks[0].audio_b64}`);
      }
    } catch (err) {
      setTestLog(`TTS 试听请求失败：${String(err)}`);
    }
  };

  const stateMeta = STATE_LABELS[hwStatus?.state || "idle"] || STATE_LABELS.idle;
  const rmsPct = Math.min(100, Math.round(((hwStatus?.current_rms || 0) / 3000) * 100));
  const thresholdPct = Math.min(100, Math.round((Number(cfg.vad_rms_threshold || 450) / 3000) * 100));

  return (
    <div className="space-y-5 text-xs">
      <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-4 py-2.5 text-amber-200">
        安全声明：语音停止指令仅作为辅助软停方式，绝不替代独立硬件急停及 SafetySupervisor 安全控制机制。
      </div>

      {notice && (
        <div
          className={`flex items-center gap-2 rounded-lg border px-3.5 py-2 ${
            notice.kind === "ok"
              ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
              : "border-rose-500/40 bg-rose-500/10 text-rose-200"
          }`}
        >
          {notice.kind === "ok" ? (
            <CheckCircle2 className="h-4 w-4 shrink-0" />
          ) : (
            <AlertCircle className="h-4 w-4 shrink-0" />
          )}
          <span>{notice.text}</span>
        </div>
      )}

      {/* 1. ReSpeaker XVF3800 Hardware Audio Live Control */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4 space-y-3.5">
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
            <button
              onClick={() => void loadAll()}
              className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1.5 text-slate-200 hover:bg-slate-700"
            >
              <RefreshCw className="h-3.5 w-3.5" /> 刷新设备
            </button>
            <button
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

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          <label className="space-y-1">
            <span className="text-slate-400">麦克风输入设备</span>
            <select
              value={String(cfg.audio_input_device || "auto")}
              onChange={(e) => setCfg({ ...cfg, audio_input_device: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5"
            >
              <option value="auto">
                自动选择（优先 ReSpeaker XVF3800）
              </option>
              {(devices?.inputs || []).map((d) => (
                <option key={d.name} value={d.name}>
                  {d.is_respeaker ? "★ [ReSpeaker] " : ""}
                  {d.label}
                </option>
              ))}
            </select>
          </label>
          <label className="space-y-1">
            <span className="text-slate-400">扬声器输出设备</span>
            <select
              value={String(cfg.audio_output_device || "auto")}
              onChange={(e) => setCfg({ ...cfg, audio_output_device: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5"
            >
              <option value="auto">
                自动选择（优先 ReSpeaker 模拟输出）
              </option>
              {(devices?.outputs || []).map((d) => (
                <option key={d.name} value={d.name}>
                  {d.is_respeaker ? "★ [ReSpeaker] " : ""}
                  {d.label}
                </option>
              ))}
            </select>
          </label>
        </div>

        {/* Live RMS Meter + Last Turn */}
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 space-y-2">
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <span>实时收音电平 (RMS: {hwStatus?.current_rms ?? 0} / 触发阈值: {String(cfg.vad_rms_threshold || 450)})</span>
            <span>已完成对话轮次: {hwStatus?.turns_count ?? 0}</span>
          </div>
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
                <p className="flex gap-2"><span className="w-10 shrink-0 text-sky-400">你</span><span className="whitespace-pre-wrap break-words min-w-0">{turn.transcript}</span></p>
                {turn.reply && <p className="flex gap-2"><span className="w-10 shrink-0 text-emerald-400">机械臂</span><span className="whitespace-pre-wrap break-words min-w-0">{turn.reply}</span></p>}
              </li>
            ))}
          </ol>
          {hwStatus?.last_error && <div className="text-xs text-rose-300">异常：{hwStatus.last_error}</div>}
        </div>
      </div>

      <section aria-labelledby="voice-settings" className="space-y-3">
        <header className="flex flex-wrap items-center justify-between gap-2">
          <h2 id="voice-settings" className="text-base font-semibold">语音配置</h2>
          <div className="flex flex-wrap gap-2">
            <button
              disabled={saving || !sttPresets.length}
              onClick={() => void handleSave()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-4 py-1.5 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
            >
              <Save className="h-3.5 w-3.5" /> {saving ? "保存中..." : "保存全部语音配置"}
            </button>
            <button
              onClick={() => void runHealth()}
              className="rounded-lg bg-slate-800 px-3 py-1.5 text-slate-200 hover:bg-slate-700"
            >
              服务连接检测
            </button>
          </div>
        </header>
          {healthStatus && (
            <pre className="max-h-56 overflow-auto rounded bg-slate-950 p-2.5 font-mono text-[11px] text-emerald-300">
              {JSON.stringify(healthStatus, null, 2)}
            </pre>
          )}
      {/* 2. STT & TTS Vendor Preset API Configuration */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* STT Card */}
        <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold">语音识别 (STT) 服务配置</h3>
            {hasSttKey && (
              <span className="rounded bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
                Key 已加密保存: {sttKeyMasked}
              </span>
            )}
          </div>

          <label className="block space-y-1">
            <span className="text-slate-300 font-medium">选择 STT 服务商</span>
            <select
              value={String(cfg.stt_vendor || "mock")}
              onChange={(e) => handleSttVendorChange(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2"
            >
              {sttPresets.map((p) => (
                <option key={p.vendor_id} value={p.vendor_id}>
                  {p.label}
                </option>
              ))}
            </select>
            {activeSttPreset && <p className="text-[11px] text-slate-400">{activeSttPreset.note}</p>}
          </label>

          {activeSttPreset && activeSttPreset.stt_provider !== "mock_stt" && (
            <>
              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                <label className="space-y-1">
                  <span className="text-slate-300">STT 模型</span>
                  {!sttCustomModel && activeSttPreset.models.length > 0 ? (
                    <select
                      value={String(cfg.stt_model || activeSttPreset.models[0])}
                      onChange={(e) => {
                        if (e.target.value === "__custom__") {
                          setSttCustomModel(true);
                        } else {
                          setCfg({ ...cfg, stt_model: e.target.value });
                        }
                      }}
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5"
                    >
                      {activeSttPreset.models.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                      <option value="__custom__">自定义模型名...</option>
                    </select>
                  ) : (
                    <input
                      value={String(cfg.stt_model || "")}
                      onChange={(e) => setCfg({ ...cfg, stt_model: e.target.value })}
                      placeholder="例如 whisper-1"
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono"
                    />
                  )}
                </label>

                <label className="space-y-1">
                  <span className="text-slate-300">
                    STT API Key {activeSttPreset.requires_api_key ? "(必填)" : "(选填)"}
                  </span>
                  <input
                    type="password"
                    value={sttApiKey}
                    onChange={(e) => setSttApiKey(e.target.value)}
                    placeholder={hasSttKey ? `已保存 (${sttKeyMasked})，留空不变` : "粘贴 STT API Key"}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5"
                  />
                </label>
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                  <span className="text-slate-400">
                    接口地址：
                    <span className="ml-1 font-mono text-sky-300">
                      {useCustomSttUrl
                        ? String(cfg.remote_stt_base_url || "请填写")
                        : activeSttPreset.default_base_url}
                    </span>
                  </span>
                  {activeSttPreset.url_optional && (
                    <label className="flex items-center gap-1.5 text-slate-300 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={useCustomSttUrl}
                        onChange={(e) => {
                          setUseCustomSttUrl(e.target.checked);
                          if (e.target.checked && !cfg.remote_stt_base_url) {
                            setCfg({ ...cfg, remote_stt_base_url: activeSttPreset.default_base_url });
                          }
                        }}
                      />
                      自定义 Base URL（选填）
                    </label>
                  )}
                </div>
                {useCustomSttUrl && (
                  <input
                    value={String(cfg.remote_stt_base_url || "")}
                    onChange={(e) => setCfg({ ...cfg, remote_stt_base_url: e.target.value })}
                    placeholder="https://api.openai.com/v1"
                    className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono"
                  />
                )}
              </div>
            </>
          )}
        </div>

        {/* TTS Card */}
        <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold">语音合成 (TTS) 服务配置</h3>
            {hasTtsKey && (
              <span className="rounded bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
                Key 已加密保存: {ttsKeyMasked}
              </span>
            )}
          </div>

          <label className="block space-y-1">
            <span className="text-slate-300 font-medium">选择 TTS 服务商</span>
            <select
              value={String(cfg.tts_vendor || "mock")}
              onChange={(e) => handleTtsVendorChange(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2"
            >
              {ttsPresets.map((p) => (
                <option key={p.vendor_id} value={p.vendor_id}>
                  {p.label}
                </option>
              ))}
            </select>
            {activeTtsPreset && <p className="text-[11px] text-slate-400">{activeTtsPreset.note}</p>}
          </label>

          {activeTtsPreset && activeTtsPreset.tts_provider !== "mock_tts" && (
            <>
              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                <label className="space-y-1">
                  <span className="text-slate-300">合成音色 (Voice)</span>
                  {!ttsCustomVoice && activeTtsPreset.voices.length > 0 ? (
                    <select
                      value={String(cfg.tts_voice || activeTtsPreset.voices[0].id)}
                      onChange={(e) => {
                        if (e.target.value === "__custom__") {
                          setTtsCustomVoice(true);
                        } else {
                          setCfg({ ...cfg, tts_voice: e.target.value });
                        }
                      }}
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5"
                    >
                      {activeTtsPreset.voices.map((v) => (
                        <option key={v.id} value={v.id}>
                          {v.label}
                        </option>
                      ))}
                      <option value="__custom__">自定义音色 ID...</option>
                    </select>
                  ) : (
                    <input
                      value={String(cfg.tts_voice || "")}
                      onChange={(e) => setCfg({ ...cfg, tts_voice: e.target.value })}
                      placeholder="例如 zh-CN-XiaoxiaoNeural / alloy"
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono"
                    />
                  )}
                </label>

                {activeTtsPreset.default_base_url && (
                  <label className="space-y-1">
                    <span className="text-slate-300">TTS 模型</span>
                    {!ttsCustomModel && activeTtsPreset.models.length > 0 ? (
                      <select
                        value={String(cfg.tts_model || activeTtsPreset.models[0])}
                        onChange={(e) => {
                          if (e.target.value === "__custom__") {
                            setTtsCustomModel(true);
                          } else {
                            setCfg({ ...cfg, tts_model: e.target.value });
                          }
                        }}
                        className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5"
                      >
                        {activeTtsPreset.models.map((m) => (
                          <option key={m} value={m}>
                            {m}
                          </option>
                        ))}
                        <option value="__custom__">自定义模型名...</option>
                      </select>
                    ) : (
                      <input
                        value={String(cfg.tts_model || "")}
                        onChange={(e) => setCfg({ ...cfg, tts_model: e.target.value })}
                        placeholder="例如 tts-1"
                        className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono"
                      />
                    )}
                  </label>
                )}
              </div>

              {activeTtsPreset.default_base_url && (
                <>
                  <label className="block space-y-1">
                    <span className="text-slate-300">
                      TTS API Key {activeTtsPreset.requires_api_key ? "(必填)" : "(选填)"}
                    </span>
                    <input
                      type="password"
                      value={ttsApiKey}
                      onChange={(e) => setTtsApiKey(e.target.value)}
                      placeholder={hasTtsKey ? `已保存 (${ttsKeyMasked})，留空不变` : "粘贴 TTS API Key"}
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5"
                    />
                  </label>

                  <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                      <span className="text-slate-400">
                        接口地址：
                        <span className="ml-1 font-mono text-sky-300">
                          {useCustomTtsUrl
                            ? String(cfg.remote_tts_base_url || "请填写")
                            : activeTtsPreset.default_base_url}
                        </span>
                      </span>
                      {activeTtsPreset.url_optional && (
                        <label className="flex items-center gap-1.5 text-slate-300 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={useCustomTtsUrl}
                            onChange={(e) => {
                              setUseCustomTtsUrl(e.target.checked);
                              if (e.target.checked && !cfg.remote_tts_base_url) {
                                setCfg({ ...cfg, remote_tts_base_url: activeTtsPreset.default_base_url });
                              }
                            }}
                          />
                          自定义 Base URL（选填）
                        </label>
                      )}
                    </div>
                    {useCustomTtsUrl && (
                      <input
                        value={String(cfg.remote_tts_base_url || "")}
                        onChange={(e) => setCfg({ ...cfg, remote_tts_base_url: e.target.value })}
                        placeholder="https://api.openai.com/v1"
                        className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono"
                      />
                    )}
                  </div>
                </>
              )}
            </>
          )}
        </div>
      </div>

      {/* VAD and playback settings share the configuration actions above. */}
        <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="text-sm font-semibold">VAD 灵敏度、唤醒词与播报策略</h3>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            <label className="space-y-1">
              <span className="text-slate-400">语言</span>
              <input
                value={String(cfg.language || "zh-CN")}
                onChange={(e) => setCfg({ ...cfg, language: e.target.value })}
                className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">人声触发阈值 (RMS)</span>
              <input
                type="number"
                min={100}
                max={3000}
                step={50}
                value={Number(cfg.vad_rms_threshold || 450)}
                onChange={(e) => setCfg({ ...cfg, vad_rms_threshold: Number(e.target.value) })}
                className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">静音断句时长 (秒)</span>
              <input
                type="number"
                min={0.4}
                max={3.0}
                step={0.1}
                value={Number(cfg.vad_silence_sec || 0.9)}
                onChange={(e) => setCfg({ ...cfg, vad_silence_sec: Number(e.target.value) })}
                className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono"
              />
            </label>
          </div>

          <label className="flex items-center gap-3 text-slate-300">
            播报音量
            <input type="range" min="0" max="100" value={Number(cfg.playback_volume_percent ?? 100)}
              onChange={(e) => setCfg({ ...cfg, playback_volume_percent: Number(e.target.value) })}
              className="max-w-64 flex-1 accent-sky-500" />
            <span className="w-10 text-right tabular-nums">{Number(cfg.playback_volume_percent ?? 100)}%</span>
          </label>
          <div className="space-y-1.5 pt-1 text-slate-300">
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={Boolean(cfg.hardware_playback_enabled ?? true)}
                onChange={(e) => setCfg({ ...cfg, hardware_playback_enabled: e.target.checked })}
              />
              对话回复直接通过选定扬声器（ReSpeaker / 本机）实时播报
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={Boolean(cfg.barge_in_enabled)}
                onChange={(e) => setCfg({ ...cfg, barge_in_enabled: e.target.checked })}
              />
              启用用户语音打断（Barge-in，播报时开口即打断）
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={Boolean(cfg.wake_word_enabled)}
                onChange={(e) => setCfg({ ...cfg, wake_word_enabled: e.target.checked })}
              />
              启用唤醒词门控（唤醒词：{Array.isArray(cfg.wake_words) ? cfg.wake_words.join(" / ") : "小臂"}）
            </label>
          </div>

        </div>

      </section>

        {/* Real Hardware Mic & TTS Verification */}
        <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="text-sm font-semibold">ReSpeaker 实机录音与语音播报测试</h3>

          <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="text-slate-300 font-medium">1. ReSpeaker 麦克风实测（先保存上方 STT 配置）</div>
            <div className="flex flex-wrap gap-2">
              <button
                disabled={recording}
                onClick={() => void runMicRecordTest(false)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-slate-100 hover:bg-slate-700 disabled:opacity-50"
              >
                <Mic className="h-3.5 w-3.5 text-sky-400" />
                {recording ? "正在录音识别..." : "录音 3.5 秒测试 STT"}
              </button>
              <button
                disabled={recording}
                onClick={() => void runMicRecordTest(true)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
              >
                <Wand2 className="h-3.5 w-3.5" />
                {recording ? "处理中..." : "录音 3.5 秒完整语音对话"}
              </button>
            </div>
          </div>

          <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <div className="flex items-center justify-between">
              <span className="text-slate-300 font-medium">2. 语音合成 (TTS) 试听</span>
              <label className="flex items-center gap-1.5 text-[11px] text-slate-400">
                <input
                  type="checkbox"
                  checked={playTtsOnHw}
                  onChange={(e) => setPlayTtsOnHw(e.target.checked)}
                />
                同时从选定扬声器播报
              </label>
            </div>
            <div className="flex gap-2">
              <input
                value={ttsText}
                onChange={(e) => setTtsText(e.target.value)}
                className="flex-1 rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5"
              />
              <button
                onClick={() => void runTtsTest()}
                className="inline-flex items-center gap-1 rounded-lg bg-sky-600 px-3 py-1.5 text-white hover:bg-sky-500"
              >
                <Volume2 className="h-3.5 w-3.5" /> 合成试听
              </button>
            </div>
            {audioSrc && <audio ref={previewAudio} controls autoPlay src={audioSrc} className="w-full pt-1" />}
          </div>

          {testLog && (
            <pre className="whitespace-pre-wrap rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-[11px] text-sky-300">
              {testLog}
            </pre>
          )}
        </div>
    </div>
  );
};

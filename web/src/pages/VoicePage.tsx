import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Compass,
  Download,
  Mic,
  Radio,
  Save,
  Sparkles,
  Trash2,
  Upload,
  Volume2,
  Wand2,
} from "lucide-react";
import {
  api,
  type LiveKitKwsCatalog,
  type SherpaKwsStatus,
  type SttVendorPreset,
  type TtsVendorPreset,
  type VadServiceStatus,
  type VoiceDevicesPayload,
  type VoiceHardwareStatus,
  type WakeWordModelsCatalog,
} from "../api/client";

const STATE_LABELS: Record<string, { label: string; cls: string }> = {
  idle: { label: "未监听", cls: "bg-slate-800 text-slate-300 border-slate-700" },
  awaiting_wake: { label: "待唤醒 (本地声学监听)", cls: "bg-indigo-500/20 text-indigo-300 border-indigo-500/40" },
  woken: { label: "已唤醒！正在语音应答...", cls: "bg-emerald-500/25 text-emerald-200 border-emerald-400/60" },
  listening: { label: "ReSpeaker 监听中", cls: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40" },
  speech_detected: { label: "检测到人声，录音中...", cls: "bg-sky-500/20 text-sky-300 border-sky-500/50" },
  processing: { label: "语音识别 & 大模型思考中...", cls: "bg-violet-500/20 text-violet-300 border-violet-500/50" },
  speaking: { label: "正在语音播报（可随时说话打断）", cls: "bg-amber-500/20 text-amber-200 border-amber-500/50" },
  error: { label: "设备异常", cls: "bg-rose-500/20 text-rose-300 border-rose-500/50" },
};

interface VoicePageProps {
  liveHwStatus?: VoiceHardwareStatus | null;
  onOpenHardware?: () => void;
}

export const VoicePage: React.FC<VoicePageProps> = ({ liveHwStatus, onOpenHardware }) => {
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
  const [vadStatus, setVadStatus] = useState<VadServiceStatus | null>(null);
  const [downloadingVad, setDownloadingVad] = useState(false);
  const [wakeCatalog, setWakeCatalog] = useState<WakeWordModelsCatalog | null>(null);
  const [sherpaStatus, setSherpaStatus] = useState<SherpaKwsStatus | null>(null);
  const [livekitCatalog, setLivekitCatalog] = useState<LiveKitKwsCatalog | null>(null);
  const [downloadingSherpa, setDownloadingSherpa] = useState(false);
  const [downloadingWake, setDownloadingWake] = useState(false);
  const [uploadingWake, setUploadingWake] = useState(false);
  const [uploadingLiveKit, setUploadingLiveKit] = useState(false);
  const [testingWake, setTestingWake] = useState(false);
  const [wakeWordsInput, setWakeWordsInput] = useState("");
  const [wakeModelsInput, setWakeModelsInput] = useState("");
  const [sherpaKeywordsInput, setSherpaKeywordsInput] = useState("你好MOSS, Hello MOSS, Hey MOSS, 嗨MOSS");
  const [livekitModelsInput, setLivekitModelsInput] = useState("");
  const [livekitThresholdsInput, setLivekitThresholdsInput] = useState("");
  const wakeFileRef = useRef<HTMLInputElement>(null);
  const livekitFileRef = useRef<HTMLInputElement>(null);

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
    setHwStatus(status);
  };

  const loadAll = async () => {
    try {
      const [vc, dev] = await Promise.all([api.getVoiceConfig(), api.getVoiceDevices()]);
      const c = vc.config;
      setCfg(c);
      setWakeWordsInput(Array.isArray(c.wake_words) ? c.wake_words.map(String).join(", ") : "小臂, rebot, 你好机械臂");
      setWakeModelsInput(Array.isArray(c.wake_word_models) ? c.wake_word_models.map(String).join(", ") : "hey_jarvis");
      setSherpaKeywordsInput(
        Array.isArray(c.sherpa_kws_keywords)
          ? c.sherpa_kws_keywords.map(String).join("\n")
          : "你好MOSS\nHello MOSS\nHey MOSS\n嗨MOSS"
      );
      setLivekitModelsInput(Array.isArray(c.livekit_kws_models) ? c.livekit_kws_models.map(String).join(", ") : "");
      const lkThrs = c.livekit_kws_model_thresholds as Record<string, number> | undefined;
      setLivekitThresholdsInput(
        lkThrs && typeof lkThrs === "object"
          ? Object.entries(lkThrs)
              .map(([k, v]) => `${k}=${v}`)
              .join(", ")
          : ""
      );
      if (vc.vad_status) {
        setVadStatus(vc.vad_status);
      }
      if (vc.wakeword_models_catalog) {
        setWakeCatalog(vc.wakeword_models_catalog);
      }
      if (vc.sherpa_kws_status) {
        setSherpaStatus(vc.sherpa_kws_status);
      }
      if (vc.livekit_kws_catalog) {
        setLivekitCatalog(vc.livekit_kws_catalog);
      }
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

  // Sync instant WebSocket hardware state pushes from App shell
  useEffect(() => {
    if (liveHwStatus) {
      updateHardwareStatus(liveHwStatus);
    }
  }, [liveHwStatus]);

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

  const parseListInput = (raw: string): string[] =>
    raw
      .split(/[,，\n]/)
      .map((s) => s.trim())
      .filter(Boolean);

  const parseThresholdMap = (raw: string): Record<string, number> => {
    const out: Record<string, number> = {};
    for (const part of raw.split(/[,，\n]/)) {
      const idx = part.indexOf("=");
      if (idx <= 0) continue;
      const k = part.slice(0, idx).trim();
      const v = Number(part.slice(idx + 1).trim());
      if (k && Number.isFinite(v) && v >= 0.01 && v <= 0.99) {
        out[k] = v;
      }
    }
    return out;
  };

  const selectedWakeModels = parseListInput(wakeModelsInput);
  const selectedLiveKitModels = parseListInput(livekitModelsInput);

  const toggleLiveKitModel = (modelId: string) => {
    const cur = parseListInput(livekitModelsInput);
    const exists = cur.includes(modelId);
    const next = exists ? cur.filter((x) => x !== modelId) : [...cur, modelId];
    setLivekitModelsInput(next.join(", "));
    setCfg({ ...cfg, livekit_kws_models: next });
  };

  const handleUploadLiveKitModel = async (file: File) => {
    setUploadingLiveKit(true);
    setNotice(null);
    try {
      const res = await api.uploadLiveKitKwsModel(file);
      setLivekitCatalog(res.catalog);
      setCfg({ ...cfg, wake_word_provider: "livekit_kws" });
      setNotice({ kind: "ok", text: `LiveKit 唤醒词模型「${res.model.filename}」上传成功！请点击保存生效。` });
    } catch (err) {
      setNotice({ kind: "err", text: `上传 LiveKit 模型失败：${String(err)}` });
    } finally {
      setUploadingLiveKit(false);
      if (livekitFileRef.current) livekitFileRef.current.value = "";
    }
  };

  const handleDeleteLiveKitModel = async (filename: string) => {
    setNotice(null);
    try {
      const res = await api.deleteLiveKitKwsModel(filename);
      setLivekitCatalog(res.catalog);
      const stem = filename.replace(/\.onnx$/i, "").replace(/\.int8$/i, "");
      const next = parseListInput(livekitModelsInput).filter((m) => m !== filename && m !== stem);
      setLivekitModelsInput(next.join(", "));
      setCfg({ ...cfg, livekit_kws_models: next });
      setNotice({ kind: "ok", text: `已删除 LiveKit 模型「${filename}」。` });
    } catch (err) {
      setNotice({ kind: "err", text: `删除 LiveKit 模型失败：${String(err)}` });
    }
  };

  const toggleWakeModel = (modelSpec: string) => {
    const cur = parseListInput(wakeModelsInput);
    const exists = cur.includes(modelSpec);
    const next = exists ? cur.filter((x) => x !== modelSpec) : [...cur, modelSpec];
    const finalList = next.length > 0 ? next : [modelSpec];
    setWakeModelsInput(finalList.join(", "));
    setCfg({ ...cfg, wake_word_models: finalList });
  };

  const handleDownloadWakeModels = async (models?: string[]) => {
    setDownloadingWake(true);
    setNotice(null);
    try {
      const targets = models && models.length > 0 ? models : parseListInput(wakeModelsInput);
      const res = await api.downloadWakeWordModels(targets);
      setWakeCatalog(res.catalog);
      setNotice({
        kind: "ok",
        text: `openWakeWord 模型已就绪（新下载: ${res.downloaded.join(", ") || "无"}；已存在: ${res.skipped.join(", ") || "无"}）。`,
      });
    } catch (err) {
      setNotice({ kind: "err", text: `下载唤醒词模型失败：${String(err)}` });
    } finally {
      setDownloadingWake(false);
    }
  };

  const handleUploadWakeModel = async (file: File) => {
    setUploadingWake(true);
    setNotice(null);
    try {
      const res = await api.uploadWakeWordModel(file);
      setWakeCatalog(res.catalog);
      const cur = parseListInput(wakeModelsInput);
      const next = cur.includes(res.model.filename) ? cur : [...cur, res.model.filename];
      setWakeModelsInput(next.join(", "));
      setCfg({ ...cfg, wake_word_models: next, wake_word_provider: "openwakeword" });
      setNotice({ kind: "ok", text: `自定义唤醒词模型「${res.model.filename}」上传成功并已加入配置！请点击保存生效。` });
    } catch (err) {
      setNotice({ kind: "err", text: `上传模型失败：${String(err)}` });
    } finally {
      setUploadingWake(false);
      if (wakeFileRef.current) wakeFileRef.current.value = "";
    }
  };

  const handleDeleteCustomWakeModel = async (filename: string) => {
    setNotice(null);
    try {
      const res = await api.deleteWakeWordModel(filename);
      setWakeCatalog(res.catalog);
      const next = parseListInput(wakeModelsInput).filter((m) => m !== filename && m !== filename.replace(/\.onnx$/i, ""));
      const finalList = next.length > 0 ? next : ["hey_jarvis"];
      setWakeModelsInput(finalList.join(", "));
      setCfg({ ...cfg, wake_word_models: finalList });
      setNotice({ kind: "ok", text: `已删除自定义模型「${filename}」。` });
    } catch (err) {
      setNotice({ kind: "err", text: `删除模型失败：${String(err)}` });
    }
  };

  const handleDownloadSherpaKws = async () => {
    setDownloadingSherpa(true);
    setNotice(null);
    try {
      const res = await api.downloadSherpaKwsModel(false);
      if (res.sherpa_kws_status) setSherpaStatus(res.sherpa_kws_status);
      setNotice({
        kind: "ok",
        text: res.downloaded
          ? `Sherpa-ONNX 中英双语模型下载完成 (${Math.round(res.size_bytes / 1024 / 1024)} MB)`
          : `Sherpa-ONNX 中英双语模型已就绪 (${Math.round(res.size_bytes / 1024 / 1024)} MB)`,
      });
    } catch (err) {
      setNotice({ kind: "err", text: `下载 Sherpa-ONNX 中英唤醒模型失败：${String(err)}` });
    } finally {
      setDownloadingSherpa(false);
    }
  };

  const runWakeWordMicTest = async () => {
    setTestingWake(true);
    setNotice(null);
    const provider = String(cfg.wake_word_provider || "openwakeword");
    const isSherpa = provider === "sherpa_kws";
    const isLiveKit = provider === "livekit_kws";
    const models = parseListInput(wakeModelsInput);
    const livekitModels = parseListInput(livekitModelsInput);
    const livekitModelThresholds = parseThresholdMap(livekitThresholdsInput);
    const keywords = parseListInput(sherpaKeywordsInput);
    const score = Number(cfg.sherpa_kws_score ?? 1.8);
    const threshold = isLiveKit
      ? Number(cfg.livekit_kws_threshold ?? 0.3)
      : isSherpa
        ? Number(cfg.sherpa_kws_threshold ?? 0.22)
        : Number(cfg.wake_word_threshold ?? 0.5);
    setTestLog(
      isLiveKit
        ? `正在通过 ReSpeaker 录音 3.0 秒测试 LiveKit KWS (MOSS) 唤醒词（模型：${livekitModels.length > 0 ? livekitModels.join(", ") : "目录全部模型"}，阈值：${threshold}）...`
        : isSherpa
          ? `正在通过 ReSpeaker 录音 3.0 秒测试 Sherpa-ONNX 中英唤醒词（词表：${keywords.join(" / ")}，boost=${score}，阈值=${threshold}）...`
          : `正在通过 ReSpeaker 录音 3.0 秒测试本地 openWakeWord 唤醒词（模型：${models.join(", ")}，阈值：${threshold}）...`
    );
    try {
      const res = await api.testWakeWord(
        isLiveKit
          ? {
              record_from_mic: true,
              duration_sec: 3.0,
              provider: "livekit_kws",
              models: livekitModels,
              threshold,
              model_thresholds: livekitModelThresholds,
            }
          : isSherpa
            ? {
                record_from_mic: true,
                duration_sec: 3.0,
                provider: "sherpa_kws",
                keywords: keywords.length > 0 ? keywords : ["你好MOSS", "Hello MOSS", "Hey MOSS", "嗨MOSS"],
                score,
                threshold,
              }
            : {
                record_from_mic: true,
                duration_sec: 3.0,
                provider: "openwakeword",
                models: models.length > 0 ? models : ["hey_jarvis"],
                threshold,
              }
      );
      if (!res.ok) {
        setTestLog(`唤醒词测试失败：${res.error || "未知错误"}`);
        setNotice({ kind: "err", text: res.error || "唤醒词测试失败" });
      } else {
        const scoreSummary = Object.entries(res.scores || {})
          .map(([k, v]) => `${k}=${Number(v).toFixed(3)}`)
          .join(" | ");
        const lines = [
          `本地唤醒词检测：${res.detected ? `✅ 已唤醒 (${res.model_name}, score=${Number(res.score ?? 0).toFixed(3)})` : `未触发唤醒 (最高分 ${Number(res.score ?? 0).toFixed(3)} < 阈值 ${res.threshold})`}`,
          `各模型峰值分数：${scoreSummary || "(无)"} · 音量 RMS=${res.rms}`,
        ];
        if (res.doa?.available) {
          lines.push(`声源方位角 DoA：${res.doa.adjusted_doa_deg ?? res.doa.doa_deg}° (${res.doa.speech_detected ? "检测到人声" : "静默"})`);
        }
        setTestLog(lines.join("\n"));
      }
    } catch (err) {
      setTestLog(`唤醒词测试出错：${String(err)}`);
    } finally {
      setTestingWake(false);
    }
  };

  const handleSave = async () => {
    setSaving(true);
    setNotice(null);
    try {
      const parsedWakeWords = parseListInput(wakeWordsInput);
      const parsedWakeModels = parseListInput(wakeModelsInput);
      const parsedSherpaKeywords = parseListInput(sherpaKeywordsInput);
      const rawSilence = Number(cfg.vad_silence_sec ?? 0.65);
      const clampedSilence = Number.isFinite(rawSilence) ? Math.min(3.0, Math.max(0.3, rawSilence)) : 0.65;
      const rawVadThreshold = Number(cfg.vad_threshold ?? 0.5);
      const clampedVadThreshold = Number.isFinite(rawVadThreshold)
        ? Math.min(0.95, Math.max(0.05, rawVadThreshold))
        : 0.5;
      const rawNeg = cfg.vad_neg_threshold;
      const parsedNeg =
        rawNeg === "" || rawNeg === null || rawNeg === undefined
          ? null
          : Math.min(clampedVadThreshold, Math.max(0.01, Number(rawNeg)));
      const payload: Record<string, unknown> = {
        ...cfg,
        vad_threshold: clampedVadThreshold,
        vad_neg_threshold: parsedNeg !== null && Number.isFinite(parsedNeg) ? parsedNeg : null,
        vad_silence_sec: clampedSilence,
        wake_words: parsedWakeWords.length > 0 ? parsedWakeWords : ["小臂", "rebot", "你好机械臂"],
        wake_word_models: parsedWakeModels.length > 0 ? parsedWakeModels : ["hey_jarvis"],
        sherpa_kws_keywords:
          parsedSherpaKeywords.length > 0
            ? parsedSherpaKeywords
            : ["你好MOSS", "Hello MOSS", "Hey MOSS", "嗨MOSS"],
        livekit_kws_models: parseListInput(livekitModelsInput),
        livekit_kws_model_thresholds: parseThresholdMap(livekitThresholdsInput),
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
      setCfg(res.config);
      if (res.vad_status) {
        setVadStatus(res.vad_status);
      }
      if (res.wakeword_models_catalog) {
        setWakeCatalog(res.wakeword_models_catalog);
      }
      if (res.sherpa_kws_status) {
        setSherpaStatus(res.sherpa_kws_status);
      }
      if (res.livekit_kws_catalog) {
        setLivekitCatalog(res.livekit_kws_catalog);
      }
      setSttKeyMasked(res.stt_key_masked || "");
      setTtsKeyMasked(res.tts_key_masked || "");
      setHasSttKey(Boolean(res.has_stt_key));
      setHasTtsKey(Boolean(res.has_tts_key));
      setSttApiKey("");
      setTtsApiKey("");
      setNotice({ kind: "ok", text: "语音服务、唤醒词与 ReSpeaker 配置已保存并持久化！" });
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
          `录音完成 (${res.audio_bytes} bytes · 音量 RMS=${res.rms}${res.doa?.available ? ` · DoA=${res.doa.adjusted_doa_deg ?? res.doa.doa_deg}°` : ""})`,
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

      {/* ReSpeaker Hardware Console moved to unified HardwarePage */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/75 px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          <Radio className="h-4 w-4 text-sky-400" />
          <span className="font-medium text-slate-100">ReSpeaker XVF3800 硬件语音控制台</span>
          <span className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${stateMeta.cls}`}>
            {stateMeta.label}
          </span>
          <span className="text-[11px] text-slate-400">
            {devices?.respeaker_detected ? "已检测到 ReSpeaker XVF3800" : "使用系统默认音频"} · 已移至「设备硬件」页统一管理
          </span>
        </div>
        {onOpenHardware && (
          <button
            type="button"
            onClick={onOpenHardware}
            className="rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1 font-medium text-sky-200 hover:bg-sky-500/25"
          >
            前往「设备硬件」控制麦阵与选设备 →
          </button>
        )}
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

      {/* VAD (Silero v6 / Energy), WakeWord (openWakeWord), DoA and playback settings */}
        <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold">VAD (Silero v6)、本地唤醒词 (LiveKit KWS / Sherpa-ONNX / openWakeWord)、DoA 与播报策略</h3>
            {String(cfg.vad_provider || "silero_vad") === "silero_vad" && (
              <div className="flex items-center gap-2 text-[11px]">
                <span
                  className={`rounded-full border px-2 py-0.5 ${
                    vadStatus?.ready
                      ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                      : "border-amber-500/40 bg-amber-500/15 text-amber-300"
                  }`}
                >
                  {vadStatus?.ready
                    ? `Silero VAD ${vadStatus.version || "v6"} ONNX 就绪`
                    : "Silero VAD v6 模型未下载"}
                </span>
                <button
                  type="button"
                  disabled={downloadingVad}
                  onClick={async () => {
                    setDownloadingVad(true);
                    setNotice(null);
                    try {
                      const res = await api.downloadVadModel(false);
                      if (res.vad_status) setVadStatus(res.vad_status);
                      setNotice({
                        kind: "ok",
                        text: res.downloaded
                          ? `Silero VAD ${res.version} ONNX 模型下载完成 (${Math.round(res.size_bytes / 1024)} KB)`
                          : `Silero VAD ${res.version} ONNX 模型已就绪 (${Math.round(res.size_bytes / 1024)} KB)`,
                      });
                    } catch (err) {
                      setNotice({ kind: "err", text: `下载 Silero VAD v6 模型失败：${String(err)}` });
                    } finally {
                      setDownloadingVad(false);
                    }
                  }}
                  className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2 py-0.5 text-slate-200 hover:bg-slate-700 disabled:opacity-50"
                >
                  <Download className="h-3 w-3" /> {downloadingVad ? "下载中..." : "检查/下载 v6 模型"}
                </button>
              </div>
            )}
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <label className="space-y-1">
              <span className="text-slate-400">VAD 引擎</span>
              <select
                value={String(cfg.vad_provider || "silero_vad")}
                onChange={(e) => setCfg({ ...cfg, vad_provider: e.target.value })}
                className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5"
              >
                <option value="silero_vad">Silero VAD v6 (ONNX 神经网络 · 推荐)</option>
                <option value="energy_vad">RMS 能量门限 (极轻量)</option>
                <option value="mock_vad">Mock VAD (仅离线测试)</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">语言</span>
              <input
                value={String(cfg.language || "zh-CN")}
                onChange={(e) => setCfg({ ...cfg, language: e.target.value })}
                className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5"
              />
            </label>
            {String(cfg.vad_provider || "silero_vad") === "silero_vad" ? (
              <>
                <label className="space-y-1">
                  <span className="text-slate-400">Silero 语音概率阈值 (0.05–0.95)</span>
                  <input
                    type="number"
                    min={0.05}
                    max={0.95}
                    step={0.05}
                    value={Number(cfg.vad_threshold ?? 0.5)}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setCfg({ ...cfg, vad_threshold: Number.isFinite(v) ? v : 0.5 });
                    }}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">静音断句时长 (秒 · 推荐 0.5–0.8)</span>
                  <input
                    type="number"
                    min={0.3}
                    max={3.0}
                    step={0.05}
                    value={Number(cfg.vad_silence_sec ?? 0.65)}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setCfg({ ...cfg, vad_silence_sec: Number.isFinite(v) ? v : 0.65 });
                    }}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono"
                  />
                </label>
              </>
            ) : (
              <>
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
                  <span className="text-slate-400">静音断句时长 (秒 · 推荐 0.5–0.8)</span>
                  <input
                    type="number"
                    min={0.3}
                    max={3.0}
                    step={0.05}
                    value={Number(cfg.vad_silence_sec ?? 0.65)}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setCfg({ ...cfg, vad_silence_sec: Number.isFinite(v) ? v : 0.65 });
                    }}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono"
                  />
                </label>
              </>
            )}
          </div>
          {String(cfg.vad_provider || "silero_vad") === "silero_vad" && (
            <div className="flex flex-wrap items-center gap-4 text-[11px] text-slate-400">
              <label className="flex items-center gap-2">
                <span>断句回滞阈值 (留空自动 = 触发阈值 − 0.15)</span>
                <input
                  type="number"
                  min={0.01}
                  max={0.95}
                  step={0.05}
                  placeholder={Math.max(0.01, Number(cfg.vad_threshold ?? 0.5) - 0.15).toFixed(2)}
                  value={cfg.vad_neg_threshold === null || cfg.vad_neg_threshold === undefined ? "" : String(cfg.vad_neg_threshold)}
                  onChange={(e) => {
                    const raw = e.target.value.trim();
                    setCfg({ ...cfg, vad_neg_threshold: raw === "" ? null : Number(raw) });
                  }}
                  className="w-24 rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-slate-200"
                />
              </label>
              <label className="flex items-center gap-1.5 text-slate-300">
                <input
                  type="checkbox"
                  checked={Boolean(cfg.vad_auto_download ?? true)}
                  onChange={(e) => setCfg({ ...cfg, vad_auto_download: e.target.checked })}
                />
                缺失模型时自动下载 Silero VAD v6 ONNX
              </label>
            </div>
          )}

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
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={Boolean(cfg.task_step_announce_enabled ?? true)}
                onChange={(e) => {
                  const next = e.target.checked;
                  setCfg({ ...cfg, task_step_announce_enabled: next });
                  if (hwStatus?.listening) {
                    void api.updateVoiceConfig({ task_step_announce_enabled: next });
                  }
                }}
              />
              执行多步骤复杂任务时，语音播报当前准备执行的步骤
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={Boolean(cfg.task_result_announce_enabled ?? true)}
                onChange={(e) => {
                  const next = e.target.checked;
                  setCfg({ ...cfg, task_result_announce_enabled: next });
                  if (hwStatus?.listening) {
                    void api.updateVoiceConfig({ task_result_announce_enabled: next });
                  }
                }}
              />
              任务执行完成后，自动语音播报最终执行结果（如桌面识别清单 / 视觉分析结果）
            </label>
            <div className="space-y-1.5 pt-1">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(cfg.save_stt_audio_enabled ?? false)}
                  onChange={(e) => {
                    const next = e.target.checked;
                    setCfg({ ...cfg, save_stt_audio_enabled: next });
                    if (hwStatus?.listening) {
                      void api.updateVoiceConfig({ save_stt_audio_enabled: next });
                    }
                  }}
                />
                保存每次送 STT 的音频切片（6ch 模式下同时保存原始 6ch WAV 与 manifest.jsonl，默认关闭）
              </label>
              {Boolean(cfg.save_stt_audio_enabled ?? false) && (
                <div className="pl-6 flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
                  <span>保存目录</span>
                  <input
                    value={String(cfg.save_stt_audio_dir ?? "data/stt_recordings")}
                    onChange={(e) => setCfg({ ...cfg, save_stt_audio_dir: e.target.value })}
                    placeholder="data/stt_recordings"
                    className="w-64 rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-slate-200"
                  />
                  {hwStatus?.stt_recording_dir && (
                    <span className="font-mono text-emerald-300/90">
                      本次会话已存 {hwStatus.stt_saved_count ?? 0} 条 ({hwStatus.stt_recording_dir})
                    </span>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* Local Wake Word (openWakeWord / Keyword) Configuration */}
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label className="flex items-center gap-2 font-medium text-slate-200 cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(cfg.wake_word_enabled)}
                  onChange={(e) => setCfg({ ...cfg, wake_word_enabled: e.target.checked })}
                />
                <Sparkles className="h-3.5 w-3.5 text-indigo-400" />
                启用唤醒词唤醒
              </label>

              <select
                value={String(cfg.wake_word_provider || "mock_wake")}
                onChange={(e) => setCfg({ ...cfg, wake_word_provider: e.target.value })}
                className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200"
              >
                <option value="livekit_kws">本地 Causal Conformer 唤醒 (LiveKit KWS · MOSS INT8 推荐)</option>
                <option value="sherpa_kws">本地中英多词唤醒 (Sherpa-ONNX KWS · Zipformer 免训练)</option>
                <option value="openwakeword">本地声学唤醒 (openWakeWord · ONNX)</option>
                <option value="mock_wake">文本关键词匹配 (STT 识别后过滤)</option>
              </select>
            </div>

            {String(cfg.wake_word_provider || "mock_wake") === "livekit_kws" ? (
              <div className="space-y-3 border-t border-slate-800 pt-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-slate-300 font-medium">LiveKit WakeWord v2 流式模型 (MOSS INT8)</span>
                    <span
                      className={`rounded-full border px-2 py-0.5 text-[10px] ${
                        livekitCatalog?.models_ready
                          ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                          : "border-amber-500/40 bg-amber-500/15 text-amber-300"
                      }`}
                    >
                      {livekitCatalog?.models_ready
                        ? `已就绪 ${livekitCatalog.models.length} 个模型 (${(livekitCatalog.total_size_bytes / 1024 / 1024).toFixed(1)} MB)`
                        : "目录暂无模型"}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <input
                      ref={livekitFileRef}
                      type="file"
                      accept=".onnx"
                      className="hidden"
                      onChange={(e) => {
                        const file = e.target.files?.[0];
                        if (file) void handleUploadLiveKitModel(file);
                      }}
                    />
                    <button
                      type="button"
                      disabled={uploadingLiveKit}
                      onClick={() => livekitFileRef.current?.click()}
                      className="inline-flex items-center gap-1 rounded bg-slate-800 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-slate-700 disabled:opacity-50"
                    >
                      <Upload className="h-3 w-3" />
                      {uploadingLiveKit ? "上传中..." : "上传 LiveKit .onnx"}
                    </button>
                    <button
                      type="button"
                      disabled={testingWake}
                      onClick={() => void runWakeWordMicTest()}
                      className="inline-flex items-center gap-1 rounded bg-indigo-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
                    >
                      <Mic className="h-3 w-3" />
                      {testingWake ? "录音检测中..." : "3秒录音测试唤醒"}
                    </button>
                  </div>
                </div>

                {(livekitCatalog?.models?.length || 0) > 0 && (
                  <div className="space-y-1">
                    <span className="text-slate-400 text-[11px]">
                      已安装模型（留空表示加载全部；点击可单选/取消）：
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      {(livekitCatalog?.models || []).map((m) => {
                        const active =
                          selectedLiveKitModels.length === 0 ||
                          selectedLiveKitModels.includes(m.id) ||
                          selectedLiveKitModels.includes(m.filename);
                        return (
                          <div
                            key={m.filename}
                            className={`inline-flex items-center gap-1.5 rounded-lg border px-2 py-1 text-[11px] ${
                              active
                                ? "border-indigo-400 bg-indigo-500/20 text-indigo-200"
                                : "border-slate-700 bg-slate-900 text-slate-400"
                            }`}
                          >
                            <button type="button" onClick={() => toggleLiveKitModel(m.id)} title={m.filename}>
                              {m.label}
                              <span className="ml-1 text-[9px] opacity-75">
                                ({(m.size_bytes / 1024 / 1024).toFixed(1)}M{m.is_int8 ? " INT8" : ""}
                                {m.bundled ? " 内置" : ""})
                              </span>
                            </button>
                            {!m.bundled && (
                              <button
                                type="button"
                                title="删除模型"
                                onClick={() => void handleDeleteLiveKitModel(m.filename)}
                                className="text-slate-400 hover:text-rose-400"
                              >
                                <Trash2 className="h-3 w-3" />
                              </button>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  <label className="space-y-1">
                    <span className="text-slate-400">
                      默认触发阈值 ({Number(cfg.livekit_kws_threshold ?? 0.3).toFixed(2)} · 推荐 0.30)
                    </span>
                    <input
                      type="range"
                      min={0.05}
                      max={0.95}
                      step={0.05}
                      value={Number(cfg.livekit_kws_threshold ?? 0.3)}
                      onChange={(e) => setCfg({ ...cfg, livekit_kws_threshold: Number(e.target.value) })}
                      className="w-full accent-indigo-500"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-slate-400">唤醒防抖冷却 (秒)</span>
                    <input
                      type="number"
                      min={0.5}
                      max={15}
                      step={0.5}
                      value={Number(cfg.wake_word_cooldown_sec ?? 2.0)}
                      onChange={(e) => setCfg({ ...cfg, wake_word_cooldown_sec: Number(e.target.value) })}
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-slate-400">唤醒后等待指令窗口 (秒)</span>
                    <input
                      type="number"
                      min={3}
                      max={60}
                      step={1}
                      value={Number(cfg.wake_word_session_timeout_sec ?? 10.0)}
                      onChange={(e) => setCfg({ ...cfg, wake_word_session_timeout_sec: Number(e.target.value) })}
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono"
                    />
                  </label>
                </div>

                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                  <label className="space-y-1">
                    <span className="text-slate-400">单模型阈值覆盖（可选，如 hello_moss=0.25, ni_hao_moss=0.45）</span>
                    <input
                      value={livekitThresholdsInput}
                      onChange={(e) => {
                        setLivekitThresholdsInput(e.target.value);
                        setCfg({ ...cfg, livekit_kws_model_thresholds: parseThresholdMap(e.target.value) });
                      }}
                      placeholder="hello_moss=0.25, hey_moss=0.35, ni_hao_moss=0.45"
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-slate-400">指定加载模型（留空自动加载目录全部 .onnx）</span>
                    <input
                      value={livekitModelsInput}
                      onChange={(e) => {
                        setLivekitModelsInput(e.target.value);
                        setCfg({ ...cfg, livekit_kws_models: parseListInput(e.target.value) });
                      }}
                      placeholder="留空加载全部，或填 hello_moss, hey_moss, ni_hao_moss"
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs"
                    />
                  </label>
                </div>

                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 items-end">
                  <label className="space-y-1">
                    <span className="text-slate-400">唤醒应答语（留空则仅播放双音提示音）</span>
                    <input
                      value={String(cfg.wake_word_reply_text ?? "我在，请说。")}
                      onChange={(e) => setCfg({ ...cfg, wake_word_reply_text: e.target.value })}
                      placeholder="我在，请说。"
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5"
                    />
                  </label>
                  <label className="flex items-center gap-2 pb-1.5 text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={Boolean(cfg.wake_word_reply_enabled ?? true)}
                      onChange={(e) => setCfg({ ...cfg, wake_word_reply_enabled: e.target.checked })}
                    />
                    唤醒后立即语音应答（缓存零延迟播报，播放期间自动防回声）
                  </label>
                </div>

                <p className="text-[11px] text-slate-400">
                  模型目录：{livekitCatalog?.models_dir || "data/models/livekit_kws"} · 在 ReSpeaker XVF3800 上推荐配合「双路分离 (dual)」声道（右声道裸线性波束给 LiveKit 唤醒，左声道硬件 AGC 给 VAD 与语音识别）。
                </p>
              </div>
            ) : String(cfg.wake_word_provider || "mock_wake") === "sherpa_kws" ? (
              <div className="space-y-3 border-t border-slate-800 pt-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-slate-300 font-medium">Sherpa-ONNX 中英双语唤醒模型 (Zipformer-3M)</span>
                    <span
                      className={`rounded-full border px-2 py-0.5 text-[10px] ${
                        sherpaStatus?.model_ready
                          ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                          : "border-amber-500/40 bg-amber-500/15 text-amber-300"
                      }`}
                    >
                      {sherpaStatus?.model_ready
                        ? `模型已就绪 (${Math.round((sherpaStatus.size_bytes || 0) / 1024 / 1024)} MB · ${sherpaStatus.use_int8 ? "int8" : "fp32"})`
                        : "模型未下载"}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      disabled={downloadingSherpa}
                      onClick={() => void handleDownloadSherpaKws()}
                      className="inline-flex items-center gap-1 rounded bg-indigo-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
                    >
                      <Download className="h-3 w-3" />
                      {downloadingSherpa ? "下载中..." : "检查/下载中英模型"}
                    </button>
                    <button
                      type="button"
                      disabled={testingWake}
                      onClick={() => void runWakeWordMicTest()}
                      className="inline-flex items-center gap-1 rounded bg-slate-800 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-slate-700 disabled:opacity-50"
                    >
                      <Mic className="h-3 w-3" />
                      {testingWake ? "录音检测中..." : "3秒录音测试唤醒"}
                    </button>
                  </div>
                </div>

                <label className="block space-y-1">
                  <span className="text-slate-400">
                    中英多唤醒词列表（每行或逗号分隔；支持自然文本如 <code className="text-indigo-300">你好MOSS</code>、<code className="text-indigo-300">Hey MOSS :1.6 #0.25</code> 或原生音素语法）
                  </span>
                  <textarea
                    rows={4}
                    value={sherpaKeywordsInput}
                    onChange={(e) => {
                      setSherpaKeywordsInput(e.target.value);
                      setCfg({ ...cfg, sherpa_kws_keywords: parseListInput(e.target.value) });
                    }}
                    placeholder={"你好MOSS\nHello MOSS\nHey MOSS\n嗨MOSS"}
                    className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs"
                  />
                </label>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
                  <label className="space-y-1">
                    <span className="text-slate-400">
                      关键词增益 Boost ({Number(cfg.sherpa_kws_score ?? 1.8).toFixed(1)})
                    </span>
                    <input
                      type="range"
                      min={0.5}
                      max={4.0}
                      step={0.1}
                      value={Number(cfg.sherpa_kws_score ?? 1.8)}
                      onChange={(e) => setCfg({ ...cfg, sherpa_kws_score: Number(e.target.value) })}
                      className="w-full accent-indigo-500"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-slate-400">
                      触发阈值 ({Number(cfg.sherpa_kws_threshold ?? 0.22).toFixed(2)})
                    </span>
                    <input
                      type="range"
                      min={0.05}
                      max={0.6}
                      step={0.01}
                      value={Number(cfg.sherpa_kws_threshold ?? 0.22)}
                      onChange={(e) => setCfg({ ...cfg, sherpa_kws_threshold: Number(e.target.value) })}
                      className="w-full accent-indigo-500"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-slate-400">唤醒防抖冷却 (秒)</span>
                    <input
                      type="number"
                      min={0.5}
                      max={15}
                      step={0.5}
                      value={Number(cfg.wake_word_cooldown_sec ?? 2.0)}
                      onChange={(e) => setCfg({ ...cfg, wake_word_cooldown_sec: Number(e.target.value) })}
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-slate-400">唤醒后等待指令窗口 (秒)</span>
                    <input
                      type="number"
                      min={3}
                      max={60}
                      step={1}
                      value={Number(cfg.wake_word_session_timeout_sec ?? 10.0)}
                      onChange={(e) => setCfg({ ...cfg, wake_word_session_timeout_sec: Number(e.target.value) })}
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono"
                    />
                  </label>
                </div>

                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 items-end">
                  <label className="space-y-1">
                    <span className="text-slate-400">唤醒应答语（留空则仅播放双音提示音）</span>
                    <input
                      value={String(cfg.wake_word_reply_text ?? "我在，请说。")}
                      onChange={(e) => setCfg({ ...cfg, wake_word_reply_text: e.target.value })}
                      placeholder="我在，请说。"
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5"
                    />
                  </label>
                  <label className="flex items-center gap-2 pb-1.5 text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={Boolean(cfg.wake_word_reply_enabled ?? true)}
                      onChange={(e) => setCfg({ ...cfg, wake_word_reply_enabled: e.target.checked })}
                    />
                    唤醒后立即语音应答（缓存零延迟播报，播放期间自动防回声）
                  </label>
                </div>

                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 items-center text-[11px]">
                  <label className="space-y-1">
                    <span className="text-slate-400">自定义 keywords.txt 路径（可选，留空按上方词表自动编译）</span>
                    <input
                      value={String(cfg.sherpa_kws_keywords_file ?? "")}
                      onChange={(e) => setCfg({ ...cfg, sherpa_kws_keywords_file: e.target.value })}
                      placeholder="例如: data/models/sherpa_kws/keywords_moss.txt"
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-slate-200"
                    />
                  </label>
                  <div className="space-y-1.5 pt-3 text-slate-400">
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={Boolean(cfg.sherpa_kws_use_int8 ?? true)}
                        onChange={(e) => setCfg({ ...cfg, sherpa_kws_use_int8: e.target.checked })}
                      />
                      使用 int8 量化模型（推荐，CPU 占用 &lt; 4%）
                    </label>
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={Boolean(cfg.wake_word_auto_download ?? true)}
                        onChange={(e) => setCfg({ ...cfg, wake_word_auto_download: e.target.checked })}
                      />
                      缺失模型时自动下载（目录：{sherpaStatus?.model_dir || "data/models/sherpa_kws"}）
                    </label>
                  </div>
                </div>
              </div>
            ) : String(cfg.wake_word_provider || "mock_wake") === "openwakeword" ? (
              <div className="space-y-3 border-t border-slate-800 pt-3">
                <div className="space-y-1.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-slate-300 font-medium">选择内置 openWakeWord 唤醒词模型</span>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        type="button"
                        disabled={downloadingWake}
                        onClick={() => void handleDownloadWakeModels()}
                        className="inline-flex items-center gap-1 rounded bg-indigo-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
                      >
                        <Download className="h-3 w-3" />
                        {downloadingWake ? "下载中..." : "下载已选模型"}
                      </button>
                      <input
                        ref={wakeFileRef}
                        type="file"
                        accept=".onnx"
                        className="hidden"
                        onChange={(e) => {
                          const file = e.target.files?.[0];
                          if (file) void handleUploadWakeModel(file);
                        }}
                      />
                      <button
                        type="button"
                        disabled={uploadingWake}
                        onClick={() => wakeFileRef.current?.click()}
                        className="inline-flex items-center gap-1 rounded bg-slate-800 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-slate-700 disabled:opacity-50"
                      >
                        <Upload className="h-3 w-3" />
                        {uploadingWake ? "上传中..." : "上传自定义 .onnx"}
                      </button>
                    </div>
                  </div>

                  <div className="flex flex-wrap gap-1.5">
                    {(wakeCatalog?.builtin || []).map((m) => {
                      const active = selectedWakeModels.includes(m.id) || selectedWakeModels.includes(m.filename);
                      return (
                        <button
                          key={m.id}
                          type="button"
                          onClick={() => toggleWakeModel(m.id)}
                          title={m.description}
                          className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] transition ${
                            active
                              ? "border-indigo-400 bg-indigo-500/20 text-indigo-200"
                              : "border-slate-700 bg-slate-900 text-slate-400 hover:border-slate-600 hover:text-slate-200"
                          }`}
                        >
                          <span>{m.label}</span>
                          <span
                            className={`rounded px-1 text-[9px] ${
                              m.installed ? "bg-emerald-500/20 text-emerald-300" : "bg-slate-800 text-slate-400"
                            }`}
                          >
                            {m.installed ? "已就绪" : "待下载"}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {(wakeCatalog?.custom?.length || 0) > 0 && (
                  <div className="space-y-1">
                    <span className="text-slate-400 text-[11px]">自定义唤醒词模型 (.onnx)</span>
                    <div className="flex flex-wrap gap-1.5">
                      {(wakeCatalog?.custom || []).map((cm) => {
                        const active = selectedWakeModels.includes(cm.filename) || selectedWakeModels.includes(cm.id);
                        return (
                          <div
                            key={cm.filename}
                            className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] ${
                              active
                                ? "border-emerald-400 bg-emerald-500/20 text-emerald-200"
                                : "border-slate-700 bg-slate-900 text-slate-300"
                            }`}
                          >
                            <button type="button" onClick={() => toggleWakeModel(cm.filename)}>
                              {cm.filename}
                            </button>
                            <button
                              type="button"
                              title="删除自定义模型"
                              onClick={() => void handleDeleteCustomWakeModel(cm.filename)}
                              className="text-slate-400 hover:text-rose-400"
                            >
                              <Trash2 className="h-3 w-3" />
                            </button>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                <label className="block space-y-1">
                  <span className="text-slate-400">已配置唤醒词模型（支持内置名或自定义 .onnx 路径，逗号分隔）</span>
                  <input
                    value={wakeModelsInput}
                    onChange={(e) => {
                      setWakeModelsInput(e.target.value);
                      setCfg({ ...cfg, wake_word_models: parseListInput(e.target.value) });
                    }}
                    placeholder="hey_jarvis, alexa, custom_rebot.onnx"
                    className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs"
                  />
                </label>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  <label className="space-y-1">
                    <span className="text-slate-400">
                      触发置信度阈值 ({Number(cfg.wake_word_threshold ?? 0.5).toFixed(2)})
                    </span>
                    <input
                      type="range"
                      min={0.05}
                      max={0.95}
                      step={0.05}
                      value={Number(cfg.wake_word_threshold ?? 0.5)}
                      onChange={(e) => setCfg({ ...cfg, wake_word_threshold: Number(e.target.value) })}
                      className="w-full accent-indigo-500"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-slate-400">唤醒防抖冷却 (秒)</span>
                    <input
                      type="number"
                      min={0.5}
                      max={15}
                      step={0.5}
                      value={Number(cfg.wake_word_cooldown_sec ?? 2.0)}
                      onChange={(e) => setCfg({ ...cfg, wake_word_cooldown_sec: Number(e.target.value) })}
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-slate-400">唤醒后等待指令窗口 (秒)</span>
                    <input
                      type="number"
                      min={3}
                      max={60}
                      step={1}
                      value={Number(cfg.wake_word_session_timeout_sec ?? 10.0)}
                      onChange={(e) => setCfg({ ...cfg, wake_word_session_timeout_sec: Number(e.target.value) })}
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono"
                    />
                  </label>
                </div>

                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 items-end">
                  <label className="space-y-1">
                    <span className="text-slate-400">唤醒应答语（留空则仅播放双音提示音）</span>
                    <input
                      value={String(cfg.wake_word_reply_text ?? "我在，请说。")}
                      onChange={(e) => setCfg({ ...cfg, wake_word_reply_text: e.target.value })}
                      placeholder="我在，请说。"
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5"
                    />
                  </label>
                  <label className="flex items-center gap-2 pb-1.5 text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={Boolean(cfg.wake_word_reply_enabled ?? true)}
                      onChange={(e) => setCfg({ ...cfg, wake_word_reply_enabled: e.target.checked })}
                    />
                    唤醒后立即语音应答（缓存零延迟播报，播放期间自动防回声）
                  </label>
                </div>

                <label className="flex items-center gap-2 text-[11px] text-slate-400">
                  <input
                    type="checkbox"
                    checked={Boolean(cfg.wake_word_auto_download ?? true)}
                    onChange={(e) => setCfg({ ...cfg, wake_word_auto_download: e.target.checked })}
                  />
                  首次使用时自动下载缺失的 openWakeWord ONNX 预训练模型（目录：{wakeCatalog?.models_dir || "data/wakeword_models"}）
                </label>
              </div>
            ) : (
              <label className="block space-y-1 border-t border-slate-800 pt-2.5">
                <span className="text-slate-400">文本唤醒词列表（逗号分隔，STT 识别结果包含任一词即可触发）</span>
                <input
                  value={wakeWordsInput}
                  onChange={(e) => {
                    setWakeWordsInput(e.target.value);
                    setCfg({ ...cfg, wake_words: parseListInput(e.target.value) });
                  }}
                  placeholder="小臂, rebot, 你好机械臂"
                  className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5"
                />
              </label>
            )}
          </div>

          {/* ReSpeaker DoA Settings */}
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 space-y-2.5">
            <label className="flex items-center gap-2 font-medium text-slate-200 cursor-pointer">
              <input
                type="checkbox"
                checked={Boolean(cfg.doa_enabled ?? true)}
                onChange={(e) => setCfg({ ...cfg, doa_enabled: e.target.checked })}
              />
              <Compass className="h-3.5 w-3.5 text-sky-400" />
              启用 ReSpeaker XVF3800 USB 声源方位角读取 (DoA)
            </label>
            <div className="grid grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="text-slate-400">安装角度偏移校准 (°)</span>
                <input
                  type="number"
                  min={-360}
                  max={360}
                  step={5}
                  value={Number(cfg.doa_angle_offset_deg ?? 0)}
                  onChange={(e) => setCfg({ ...cfg, doa_angle_offset_deg: Number(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">USB VID (默认 0x2886)</span>
                <input
                  value={`0x${Number(cfg.doa_usb_vid ?? 0x2886).toString(16)}`}
                  onChange={(e) => {
                    const parsed = Number.parseInt(e.target.value, 16);
                    if (!Number.isNaN(parsed)) setCfg({ ...cfg, doa_usb_vid: parsed });
                  }}
                  className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono"
                />
              </label>
            </div>
            <p className="text-[11px] text-slate-400">
              仅在每次语音聆听结束后自动经 USB 更新一次声源方位角，空闲、待唤醒与播报时段不再持续轮询。
            </p>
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
                disabled={recording || testingWake}
                onClick={() => void runMicRecordTest(true)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
              >
                <Wand2 className="h-3.5 w-3.5" />
                {recording ? "处理中..." : "录音 3.5 秒完整语音对话"}
              </button>
              <button
                disabled={recording || testingWake}
                onClick={() => void runWakeWordMicTest()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {testingWake ? "检测唤醒词..." : "录音 3 秒测试唤醒词"}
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

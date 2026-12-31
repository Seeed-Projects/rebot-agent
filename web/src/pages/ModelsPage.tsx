import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  Pencil,
  PlugZap,
  Plus,
  Sparkles,
  Trash2,
  Wifi,
  WifiOff,
  AlertCircle,
} from "lucide-react";
import { api, type LlmVendorPreset, type ModelProviderItem } from "../api/client";
import catalog from "../../../src/rebot_agent/models/llm_presets.json";
import { StatusBadge } from "../components/StatusBadge";

const PRIMARY_CAPABILITY_OPTIONS: Array<{ id: string; label: string; desc: string }> = [
  { id: "planning", label: "Pydantic AI 任务规划", desc: "驱动 Pydantic AI 多步骤 DAG 规划与工具编排" },
  { id: "chat", label: "Pydantic AI 对话", desc: "驱动 Pydantic AI 自然语言回复" },
  { id: "vision_semantic", label: "摄像头视觉 VLM", desc: "设备侧 vision_inspect 多模态识图（所有 Harness 共用）" },
];

const ADVANCED_CAPABILITY_OPTIONS: Array<{ id: string; label: string }> = [
  { id: "intent_fast", label: "快速意图 (兼容)" },
  { id: "replanning", label: "动态重规划 (兼容)" },
  { id: "vision_local", label: "本地轻量视觉" },
];

const CAPABILITY_OPTIONS: Array<{ id: string; label: string }> = [
  ...PRIMARY_CAPABILITY_OPTIONS.map(({ id, label }) => ({ id, label })),
  ...ADVANCED_CAPABILITY_OPTIONS,
];

const FALLBACK_PRESETS = catalog as LlmVendorPreset[];
const defaultPreset = FALLBACK_PRESETS.find((p) => p.vendor_id === "deepseek")!;

interface ModelsPageProps {
  embedded?: boolean;
  activeHarness?: string;
}

export const ModelsPage: React.FC<ModelsPageProps> = ({ embedded = false, activeHarness = "pydantic_ai" }) => {
  const [providers, setProviders] = useState<ModelProviderItem[]>([]);
  const [presets, setPresets] = useState<LlmVendorPreset[]>(FALLBACK_PRESETS);
  const [routing, setRouting] = useState<Record<string, string[]>>({});
  const [routingDraft, setRoutingDraft] = useState<Record<string, string>>({});
  const [savingRouting, setSavingRouting] = useState(false);
  const [online, setOnline] = useState(true);
  const [testResults, setTestResults] = useState<Record<string, { ok: boolean; text: string }>>({});
  const [notice, setNotice] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [saving, setSaving] = useState(false);

  // Add / Edit form state
  const [vendorId, setVendorId] = useState(defaultPreset.vendor_id);
  const [modelSelect, setModelSelect] = useState(defaultPreset.models[0]);
  const [customModel, setCustomModel] = useState("");
  const [useCustomUrl, setUseCustomUrl] = useState(false);
  const [customBaseUrl, setCustomBaseUrl] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [editingExistingId, setEditingExistingId] = useState<string | null>(null);
  const [existingMaskedKey, setExistingMaskedKey] = useState("");
  const [providerId, setProviderId] = useState(defaultPreset.default_provider_id);
  const [displayName, setDisplayName] = useState(defaultPreset.label);
  const [capabilities, setCapabilities] = useState<string[]>(defaultPreset.default_capabilities);
  const [isLocal, setIsLocal] = useState(false);
  const [promoteToRouting, setPromoteToRouting] = useState(true);
  const [showAdvancedId, setShowAdvancedId] = useState(false);
  const [showAdvancedCaps, setShowAdvancedCaps] = useState(false);

  const activePreset =
    presets.find((p) => p.vendor_id === vendorId) || presets[0] || FALLBACK_PRESETS[0];

  const syncRoutingState = (next: Record<string, string[]>) => {
    setRouting(next);
    const draft: Record<string, string> = {};
    for (const [k, list] of Object.entries(next)) {
      draft[k] = (list || []).join(", ");
    }
    setRoutingDraft(draft);
  };

  const load = async () => {
    try {
      const data = await api.getModels();
      setProviders(data.providers);
      syncRoutingState(data.routing);
      setOnline(data.network_online);
      if (data.presets && data.presets.length > 0) {
        setPresets(data.presets);
      }
    } catch (err) {
      setNotice({ kind: "err", text: `加载模型列表失败：${String(err)}` });
    }
  };

  useEffect(() => {
    void load();
  }, []);

  const applyVendorPreset = (nextVendorId: string, presetList = presets) => {
    const p = presetList.find((item) => item.vendor_id === nextVendorId) || presetList[0];
    if (!p) return;
    setVendorId(p.vendor_id);
    setEditingExistingId(null);
    setExistingMaskedKey("");
    setProviderId(p.default_provider_id);
    setDisplayName(p.label);
    setCapabilities([...p.default_capabilities]);
    setIsLocal(p.is_local);
    setApiKey("");
    if (p.models.length > 0) {
      setModelSelect(p.models[0]);
      setCustomModel("");
    } else {
      setModelSelect("__custom__");
      setCustomModel("");
    }
    setUseCustomUrl(!p.url_optional);
    setCustomBaseUrl(p.url_optional ? "" : p.default_base_url);
  };

  const startEditProvider = (p: ModelProviderItem) => {
    setNotice(null);
    const matchedPreset =
      presets.find((pr) => pr.vendor_id === p.vendor) ||
      presets.find((pr) => pr.default_base_url && pr.default_base_url === p.base_url) ||
      presets.find((pr) => pr.vendor_id === "custom_openai") ||
      presets[0];

    setVendorId(matchedPreset.vendor_id);
    setEditingExistingId(p.provider_id);
    setExistingMaskedKey(p.has_api_key ? p.api_key_masked : "");
    setProviderId(p.provider_id);
    setDisplayName(p.name);
    setCapabilities([...p.capabilities]);
    setIsLocal(p.is_local);
    setApiKey("");
    if (matchedPreset.models.includes(p.model_name)) {
      setModelSelect(p.model_name);
      setCustomModel("");
    } else {
      setModelSelect("__custom__");
      setCustomModel(p.model_name);
    }
    const isNonDefaultUrl = Boolean(p.base_url && p.base_url !== matchedPreset.default_base_url);
    setUseCustomUrl(!matchedPreset.url_optional || isNonDefaultUrl);
    setCustomBaseUrl(isNonDefaultUrl || !matchedPreset.url_optional ? p.base_url : "");
    setShowAdvancedId(true);
  };

  const toggleCapability = (cap: string) => {
    setCapabilities((prev) =>
      prev.includes(cap) ? prev.filter((c) => c !== cap) : [...prev, cap]
    );
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setNotice(null);
    const finalModel = modelSelect === "__custom__" ? customModel.trim() : modelSelect.trim();
    const finalUrl = useCustomUrl ? customBaseUrl.trim() : activePreset.default_base_url;
    const finalId = providerId.trim() || `${activePreset.vendor_id}-${Date.now()}`;

    if (!finalModel) {
      setNotice({ kind: "err", text: "请选择或填写模型名称。" });
      return;
    }
    if (!finalUrl && activePreset.kind !== "mock") {
      setNotice({ kind: "err", text: "请填写有效的 API Base URL。" });
      return;
    }
    if (activePreset.requires_api_key && !apiKey.trim() && !existingMaskedKey) {
      setNotice({ kind: "err", text: `${activePreset.label} 需要填写 API Key。` });
      return;
    }
    if (capabilities.length === 0) {
      setNotice({ kind: "err", text: "请至少勾选一项模型能力标签。" });
      return;
    }

    setSaving(true);
    try {
      await api.upsertModel({
        provider_id: finalId,
        name: displayName.trim() || `${activePreset.label} (${finalModel})`,
        vendor: activePreset.vendor_id,
        kind: activePreset.kind,
        base_url: finalUrl,
        api_key: apiKey.trim() || undefined,
        model_name: finalModel,
        capabilities,
        is_local: isLocal,
        priority: isLocal ? 5 : 10,
        timeout_sec: 20,
        enabled: true,
        promote_to_routing: promoteToRouting,
      });
      setNotice({
        kind: "ok",
        text: `已保存并持久化模型「${finalId}」(${finalModel})${promoteToRouting ? "，并已设为所选能力的优先主模型" : ""}！可点击上方「测试」验证连通性。`,
      });
      setApiKey("");
      setEditingExistingId(null);
      setExistingMaskedKey("");
      await load();
    } catch (err) {
      setNotice({ kind: "err", text: `保存失败：${String(err)}` });
    } finally {
      setSaving(false);
    }
  };

  const handleToggle = async (p: ModelProviderItem) => {
    await api.upsertModel({
      provider_id: p.provider_id,
      name: p.name,
      vendor: p.vendor || "",
      kind: p.kind,
      base_url: p.base_url,
      api_key_ref: p.api_key_ref,
      model_name: p.model_name,
      capabilities: p.capabilities,
      is_local: p.is_local,
      priority: p.priority,
      timeout_sec: p.timeout_sec,
      max_retries: p.max_retries,
      enabled: !p.enabled,
    });
    await load();
  };

  const handleTest = async (id: string) => {
    setTestResults((prev) => ({ ...prev, [id]: { ok: true, text: "正在测试连接..." } }));
    try {
      const r = await api.testModel(id);
      setTestResults((prev) => ({
        ...prev,
        [id]: { ok: r.ok, text: `${r.ok ? "连通正常" : "连接失败"} (${r.latency_ms}ms): ${r.message}` },
      }));
      await load();
    } catch (err) {
      setTestResults((prev) => ({ ...prev, [id]: { ok: false, text: `错误: ${String(err)}` } }));
    }
  };

  const toggleNetwork = async () => {
    await api.setNetworkMode(!online);
    await load();
  };

  const promotePrimaryForCap = (cap: string, pid: string) => {
    if (!pid) return;
    const rest = (routing[cap] || []).filter((x) => x !== pid);
    const nextChain = [pid, ...rest];
    setRouting((prev) => ({ ...prev, [cap]: nextChain }));
    setRoutingDraft((prev) => ({ ...prev, [cap]: nextChain.join(", ") }));
  };

  const saveRouting = async () => {
    setSavingRouting(true);
    setNotice(null);
    try {
      const payload: Record<string, string[]> = { ...routing };
      for (const [capId, raw] of Object.entries(routingDraft)) {
        payload[capId] = raw
          .split(",")
          .map((x) => x.trim())
          .filter(Boolean);
      }
      const res = await api.updateRouting(payload);
      syncRoutingState(res.routing || payload);
      setNotice({ kind: "ok", text: "任务路由优先级链已保存并持久化！" });
      await load();
    } catch (err) {
      setNotice({ kind: "err", text: `保存路由策略失败：${String(err)}` });
    } finally {
      setSavingRouting(false);
    }
  };

  const isPydanticAiActive = activeHarness === "pydantic_ai";

  return (
    <div className="space-y-5">
      {/* Dynamic Scope Banner eliminating Harness vs Model Pool ambiguity */}
      <div
        className={`rounded-xl border px-4 py-3 text-xs ${
          isPydanticAiActive
            ? "border-sky-500/35 bg-sky-500/10 text-sky-100"
            : "border-amber-500/40 bg-amber-500/10 text-amber-100"
        }`}
      >
        {isPydanticAiActive ? (
          <div>
            <span className="font-semibold text-sky-300">作用域说明（当前活跃引擎：Pydantic AI）：</span>
            下方配置的「任务规划 / 对话」主模型将直接驱动默认 <strong>Pydantic AI</strong> Harness；
            勾选「摄像头视觉 VLM」的模型用于设备侧摄像头画面语义描述。
          </div>
        ) : (
          <div>
            <span className="font-semibold text-amber-300">
              作用域说明（当前活跃引擎：{activeHarness}）：
            </span>
            外部 Agent（Claude Code / Codex / External）使用其自身的 CLI 认证或外部模型，<strong>不读取</strong>此处的对话/规划路由；
            本页当前仅用于驱动设备侧<strong>摄像头视觉分析工具（VLM `vision_semantic`）</strong>，以及日后切回 Pydantic AI 时复用。
          </div>
        )}
      </div>

      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div>
          <h2 className="text-base font-semibold">
            {embedded ? "内置模型池（Pydantic AI & 摄像头视觉 VLM）" : "本地与远端模型协同管理"}
          </h2>
          <p className="text-xs text-slate-400">
            支持 OpenAI、Claude、Gemini、DeepSeek、通义千问、硅基流动、本地 Ollama 等预设。API Key 由后端 Fernet 加密存储，配置自动持久化。
          </p>
        </div>
        <button
          onClick={toggleNetwork}
          className={`inline-flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs font-medium ${
            online
              ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
              : "border-amber-500/40 bg-amber-500/15 text-amber-200"
          }`}
        >
          {online ? <Wifi className="h-4 w-4" /> : <WifiOff className="h-4 w-4" />}
          {online ? "网络模式: 在线（云端+本地）" : "网络模式: 断网离线降级（仅本地）"}
        </button>
      </div>

      {notice && (
        <div
          className={`flex items-center gap-2 rounded-lg border px-3.5 py-2 text-xs ${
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

      {/* Providers List */}
      <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-800 text-slate-400">
            <tr>
              <th className="p-3">名称 / ID</th>
              <th className="p-3">位置 & 协议</th>
              <th className="p-3">模型 & Endpoint</th>
              <th className="p-3">API Key</th>
              <th className="p-3">健康状态</th>
              <th className="p-3 text-right">操作</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {providers.length === 0 ? (
              <tr>
                <td colSpan={6} className="p-6 text-center text-slate-400">
                  当前尚未配置模型 Provider，请在下方选择常用厂商快速添加。
                </td>
              </tr>
            ) : (
              providers.map((p) => (
                <tr key={p.provider_id} className="hover:bg-slate-800/30">
                  <td className="p-3">
                    <div className="font-medium text-slate-100">{p.name}</div>
                    <div className="font-mono text-[11px] text-slate-400">{p.provider_id}</div>
                  </td>
                  <td className="p-3">
                    <StatusBadge value={p.is_local ? "LOCAL" : "CLOUD"} />
                    <span className="ml-1.5 rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                      {p.kind}
                    </span>
                  </td>
                  <td className="p-3">
                    <div className="font-mono text-slate-200">{p.model_name}</div>
                    <div className="max-w-xs truncate text-[11px] text-slate-400">{p.base_url}</div>
                  </td>
                  <td className="p-3 font-mono text-slate-400">
                    {p.has_api_key ? (
                      <span className="text-emerald-300">{p.api_key_masked}</span>
                    ) : (
                      <span>{p.is_local || p.kind === "mock" ? "无需 Key" : "未设置"}</span>
                    )}
                  </td>
                  <td className="p-3">
                    <StatusBadge
                      value={p.enabled ? (p.health.healthy ? "SAFE_IDLE" : "FAULT_STOP") : "CANCELLED"}
                    />
                    {testResults[p.provider_id] && (
                      <div
                        className={`mt-1 max-w-xs text-[11px] ${
                          testResults[p.provider_id].ok ? "text-emerald-300" : "text-rose-300"
                        }`}
                      >
                        {testResults[p.provider_id].text}
                      </div>
                    )}
                  </td>
                  <td className="p-3 text-right whitespace-nowrap space-x-1.5">
                    <button
                      onClick={() => void handleTest(p.provider_id)}
                      className="inline-flex items-center gap-1 rounded bg-sky-600/20 px-2 py-1 text-sky-300 hover:bg-sky-600/35"
                    >
                      <PlugZap className="h-3.5 w-3.5" /> 测试
                    </button>
                    <button
                      onClick={() => startEditProvider(p)}
                      className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-1 text-slate-200 hover:bg-slate-700"
                    >
                      <Pencil className="h-3 w-3" /> 编辑
                    </button>
                    <button
                      onClick={() => void handleToggle(p)}
                      className="rounded bg-slate-800 px-2 py-1 text-slate-200 hover:bg-slate-700"
                    >
                      {p.enabled ? "禁用" : "启用"}
                    </button>
                    <button
                      onClick={async () => {
                        await api.deleteModel(p.provider_id);
                        await load();
                      }}
                      className="rounded bg-rose-500/15 p-1 text-rose-300 hover:bg-rose-500/30"
                      title="删除模型"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {/* Add / Edit Provider Form + Routing Strategy */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <form
          onSubmit={handleSave}
          className="space-y-3.5 rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs"
        >
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold">
              <Plus className="h-4 w-4 text-sky-400" />
              {editingExistingId ? `编辑模型 Provider (${editingExistingId})` : "快速添加大模型 Provider"}
            </h3>
            {editingExistingId && (
              <button
                type="button"
                onClick={() => applyVendorPreset(vendorId)}
                className="text-[11px] text-slate-400 hover:text-slate-200"
              >
                取消编辑 / 新建
              </button>
            )}
          </div>

          {/* Step 1: Vendor Selector */}
          <label className="block space-y-1">
            <span className="text-slate-300 font-medium">1. 选择模型服务商</span>
            <select
              value={vendorId}
              onChange={(e) => applyVendorPreset(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-slate-100"
            >
              {presets.map((p) => (
                <option key={p.vendor_id} value={p.vendor_id}>
                  {p.label}
                </option>
              ))}
            </select>
            <p className="text-[11px] text-slate-400">{activePreset.note}</p>
          </label>

          {/* Step 2: Model Selector + Custom Model */}
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            <label className="space-y-1">
              <span className="text-slate-300 font-medium">2. 选择模型</span>
              <select
                value={modelSelect}
                onChange={(e) => setModelSelect(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-slate-100"
              >
                {activePreset.models.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
                <option value="__custom__">自定义模型名称...</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-slate-300 font-medium">
                3. API Key {activePreset.requires_api_key ? "(必填)" : "(选填)"}
              </span>
              <input
                type="password"
                placeholder={
                  existingMaskedKey
                    ? `已保存 (${existingMaskedKey})，留空不变`
                    : activePreset.requires_api_key
                      ? "粘贴 API Key（后端加密存储）"
                      : "本地/无鉴权服务可留空"
                }
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2"
              />
            </label>
          </div>

          {modelSelect === "__custom__" && (
            <label className="block space-y-1">
              <span className="text-slate-400">自定义模型名称 / 接入点 ID</span>
              <input
                placeholder="例如 gpt-4.1 / claude-sonnet-4-20250514 / ep-2025xxxx"
                value={customModel}
                onChange={(e) => setCustomModel(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 font-mono"
                required
              />
            </label>
          )}

          {/* Optional Base URL Section */}
          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-[11px] text-slate-400">
                接口地址：
                <span className="ml-1 font-mono text-sky-300">
                  {useCustomUrl
                    ? customBaseUrl || "请填写下方自定义地址"
                    : activePreset.default_base_url || "需填写"}
                </span>
              </div>
              {activePreset.url_optional && (
                <label className="flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={useCustomUrl}
                    onChange={(e) => {
                      setUseCustomUrl(e.target.checked);
                      if (e.target.checked && !customBaseUrl) {
                        setCustomBaseUrl(activePreset.default_base_url);
                      }
                    }}
                  />
                  自定义 Base URL（代理/中转，选填）
                </label>
              )}
            </div>
            {useCustomUrl && (
              <input
                placeholder="https://your-proxy.example.com/v1"
                value={customBaseUrl}
                onChange={(e) => setCustomBaseUrl(e.target.value)}
                className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono"
                required={!activePreset.url_optional}
              />
            )}
          </div>

          {/* Capability Toggle Chips */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-slate-300 font-medium">适用用途（点击切换）</span>
              <button
                type="button"
                onClick={() => setShowAdvancedCaps((v) => !v)}
                className="text-[11px] text-slate-400 hover:text-sky-300 underline-offset-2 hover:underline"
              >
                {showAdvancedCaps ? "收起兼容标签" : "展开高级兼容标签"}
              </button>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {(showAdvancedCaps ? CAPABILITY_OPTIONS : PRIMARY_CAPABILITY_OPTIONS).map((cap) => {
                const active = capabilities.includes(cap.id);
                return (
                  <button
                    key={cap.id}
                    type="button"
                    onClick={() => toggleCapability(cap.id)}
                    className={`rounded-md border px-2.5 py-1 text-[11px] transition ${
                      active
                        ? "border-sky-500/60 bg-sky-500/20 text-sky-200 font-medium"
                        : "border-slate-700 bg-slate-950 text-slate-400 hover:border-slate-600"
                    }`}
                  >
                    {cap.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Optional ID & Display Name Collapsible */}
          <div>
            <button
              type="button"
              onClick={() => setShowAdvancedId((v) => !v)}
              className="text-[11px] text-slate-400 hover:text-sky-300 underline-offset-2 hover:underline"
            >
              {showAdvancedId ? "收起名称与高级标识" : "展开自定义显示名称 / Provider ID（选填）"}
            </button>
            {showAdvancedId && (
              <div className="mt-2 grid grid-cols-2 gap-2">
                <label className="space-y-1">
                  <span className="text-slate-400">Provider ID</span>
                  <input
                    value={providerId}
                    onChange={(e) => setProviderId(e.target.value)}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono"
                    required
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">显示名称</span>
                  <input
                    value={displayName}
                    onChange={(e) => setDisplayName(e.target.value)}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5"
                  />
                </label>
              </div>
            )}
          </div>

          {/* Bottom checkboxes & Submit */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 pt-3">
            <div className="space-y-1">
              <label className="flex items-center gap-2 text-emerald-300">
                <input
                  type="checkbox"
                  checked={promoteToRouting}
                  onChange={(e) => setPromoteToRouting(e.target.checked)}
                />
                <Sparkles className="h-3.5 w-3.5" /> 保存后设为所选能力的优先主模型
              </label>
              <label className="flex items-center gap-2 text-slate-400">
                <input
                  type="checkbox"
                  checked={isLocal}
                  onChange={(e) => setIsLocal(e.target.checked)}
                />
                本地模型（断网离线模式仍可用）
              </label>
            </div>
            <button
              type="submit"
              disabled={saving}
              className="rounded-lg bg-sky-600 px-4 py-2 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
            >
              {saving ? "保存中..." : editingExistingId ? "更新模型配置" : "保存并启用"}
            </button>
          </div>
        </form>

        {/* Routing Strategy */}
        <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
          <div>
            <h3 className="text-sm font-semibold">任务能力路由优先级链（自动降级顺序）</h3>
            <p className="mt-0.5 text-[11px] text-slate-400">
              每项能力按从左到右顺序调用；主模型超时或断网时自动降级到后面的模型。
            </p>
          </div>
          <div className="space-y-2.5">
            {(showAdvancedCaps ? CAPABILITY_OPTIONS : PRIMARY_CAPABILITY_OPTIONS).map((cap) => {
              const chain = routing[cap.id] || [];
              const capableProviders = providers.filter((p) => p.capabilities.includes(cap.id));
              return (
                <div key={cap.id} className="space-y-1 rounded-lg border border-slate-800/80 bg-slate-950/50 p-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-slate-200">
                      {cap.label}{" "}
                      <span className="font-mono text-[10px] text-sky-400">({cap.id})</span>
                    </span>
                    {capableProviders.length > 0 && (
                      <select
                        value={chain[0] || ""}
                        onChange={(e) => promotePrimaryForCap(cap.id, e.target.value)}
                        className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-200"
                      >
                        <option value="">快速选首选...</option>
                        {capableProviders.map((p) => (
                          <option key={p.provider_id} value={p.provider_id}>
                            首选: {p.provider_id} ({p.model_name})
                          </option>
                        ))}
                      </select>
                    )}
                  </div>
                  <input
                    value={routingDraft[cap.id] ?? chain.join(", ")}
                    placeholder="按逗号分隔填写 provider_id 降级顺序"
                    onChange={(e) => {
                      const raw = e.target.value;
                      setRoutingDraft((prev) => ({ ...prev, [cap.id]: raw }));
                      setRouting((prev) => ({
                        ...prev,
                        [cap.id]: raw
                          .split(",")
                          .map((x) => x.trim())
                          .filter(Boolean),
                      }));
                    }}
                    className="w-full rounded border border-slate-800 bg-slate-950 px-2.5 py-1 font-mono text-[11px]"
                  />
                </div>
              );
            })}
          </div>
          <button
            type="button"
            disabled={savingRouting}
            onClick={() => void saveRouting()}
            className="rounded-lg bg-slate-800 px-3.5 py-1.5 font-medium text-slate-100 hover:bg-slate-700 disabled:opacity-50"
          >
            {savingRouting ? "保存中..." : "保存路由策略"}
          </button>
        </div>
      </div>
    </div>
  );
};

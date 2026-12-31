import React, { useCallback, useEffect, useState } from "react";
import {
  BookOpen,
  CheckCircle2,
  Copy,
  Cpu,
  FileCode2,
  KeyRound,
  Layers,
  Pin,
  PlugZap,
  Plus,
  RefreshCw,
  Save,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
} from "lucide-react";
import {
  api,
  type AgentConfigPayload,
  type ContextPreviewPayload,
  type HarnessEntryItem,
  type McpStatusPayload,
  type MemorySnapshotPayload,
} from "../api/client";
import { ModelsPage } from "./ModelsPage";

type AgentSubTab = "harnesses" | "models" | "mcp_context" | "memory";

const MEMORY_CATEGORY_LABELS: Record<string, string> = {
  preferences: "用户偏好",
  workspace: "桌面与物品",
  lessons: "经验教训",
  notes: "通用备注",
};

export const AgentPage: React.FC<{ onRefreshGlobal?: () => void }> = ({ onRefreshGlobal }) => {
  const [subTab, setSubTab] = useState<AgentSubTab>("harnesses");
  const [agentCfg, setAgentCfg] = useState<AgentConfigPayload | null>(null);
  const [mcpStatus, setMcpStatus] = useState<McpStatusPayload | null>(null);
  const [ctxPreview, setCtxPreview] = useState<ContextPreviewPayload | null>(null);
  const [ctxText, setCtxText] = useState("把桌上的积木放到左侧收纳区");
  const [ctxChannel, setCtxChannel] = useState<"web" | "voice" | "cli">("web");
  const [expandedSec, setExpandedSec] = useState<string>("1_system_prompt");
  const [switchingId, setSwitchingId] = useState<string | null>(null);
  const [testingId, setTestingId] = useState<string | null>(null);
  const [banner, setBanner] = useState<{ kind: "ok" | "err"; text: string } | null>(null);

  // Per-harness editable fields
  const [editingHarness, setEditingHarness] = useState<string>("pydantic_ai");
  const [modelInput, setModelInput] = useState("");
  const [cliPathInput, setCliPathInput] = useState("");
  const [endpointInput, setEndpointInput] = useState("");
  const [apiKeyInput, setApiKeyInput] = useState("");

  // Dual-loop architecture settings (Layer 1 Foreground + Layer 2 Subagent)
  const [dualLoopEnabled, setDualLoopEnabled] = useState(true);
  const [fgModelInput, setFgModelInput] = useState("");
  const [fgMaxSteps, setFgMaxSteps] = useState(4);
  const [fgTimeoutSec, setFgTimeoutSec] = useState(20);
  const [subMaxSteps, setSubMaxSteps] = useState(20);
  const [subTimeoutSec, setSubTimeoutSec] = useState(120);

  // External MCP token creation
  const [tokenLabel, setTokenLabel] = useState("my-external-agent");
  const [tokenScope, setTokenScope] = useState<"read_only" | "standard" | "full_motion">("standard");
  const [newlyIssuedToken, setNewlyIssuedToken] = useState<string | null>(null);

  // Persistent Memory (MEMORY.md)
  const [memorySnap, setMemorySnap] = useState<MemorySnapshotPayload | null>(null);
  const [memSearch, setMemSearch] = useState("");
  const [memCatFilter, setMemCatFilter] = useState("");
  const [memNewContent, setMemNewContent] = useState("");
  const [memNewCat, setMemNewCat] = useState("preferences");
  const [memNewPinned, setMemNewPinned] = useState(false);
  const [memRawMode, setMemRawMode] = useState(false);
  const [memRawDraft, setMemRawDraft] = useState("");
  const [memBusy, setMemBusy] = useState(false);

  const loadMemory = useCallback(async (q = memSearch, cat = memCatFilter) => {
    try {
      const snap = await api.getMemory({ query: q.trim() || undefined, category: cat || undefined });
      setMemorySnap(snap);
      setMemRawDraft(snap.raw_markdown);
    } catch (err) {
      setBanner({ kind: "err", text: `加载 MEMORY.md 失败：${String(err)}` });
    }
  }, [memSearch, memCatFilter]);

  const loadAll = useCallback(async () => {
    try {
      const [ag, mcp] = await Promise.all([api.getAgentConfig(), api.getMcpStatus()]);
      setAgentCfg(ag);
      setMcpStatus(mcp);
      setDualLoopEnabled(ag.config.dual_loop_enabled !== false);
      setFgModelInput(ag.config.foreground_model || "");
      setFgMaxSteps(ag.config.foreground_max_steps ?? 4);
      setFgTimeoutSec(ag.config.foreground_timeout_sec ?? 20);
      setSubMaxSteps(ag.config.subagent_default_max_steps ?? 20);
      setSubTimeoutSec(ag.config.subagent_default_timeout_sec ?? 120);
      const selected = ag.harnesses.find((h) => h.harness_id === editingHarness) || ag.harnesses[0];
      if (selected) {
        setModelInput(selected.profile.model || "");
        setCliPathInput(selected.profile.cli_path || "");
        setEndpointInput(selected.profile.endpoint || "");
      }
    } catch (err) {
      setBanner({ kind: "err", text: `加载 Agent / MCP 配置失败：${String(err)}` });
    }
  }, [editingHarness]);

  const loadContextPreview = useCallback(async () => {
    try {
      const res = await api.getContextPreview({
        session_id: "web_debug",
        channel: ctxChannel,
        text: ctxText,
      });
      setCtxPreview(res);
    } catch (err) {
      setBanner({ kind: "err", text: `加载 Context 预览失败：${String(err)}` });
    }
  }, [ctxChannel, ctxText]);

  useEffect(() => {
    void loadAll();
    void loadContextPreview();
    void loadMemory("", "");
  }, [loadAll, loadContextPreview, loadMemory]);

  const selectHarnessForEdit = (h: HarnessEntryItem) => {
    setEditingHarness(h.harness_id);
    setModelInput(h.profile.model || "");
    setCliPathInput(h.profile.cli_path || "");
    setEndpointInput(h.profile.endpoint || "");
    setApiKeyInput("");
  };

  const handleSwitchHarness = async (harnessId: string) => {
    setSwitchingId(harnessId);
    setBanner(null);
    try {
      const res = await api.switchAgentHarness(harnessId, "cancel_active");
      setBanner({
        kind: "ok",
        text: `已热切换 Agent Harness：${res.previous_harness} -> ${res.active_harness}（新控制租约 epoch=${res.lease_epoch}，旧租约已立即失效）`,
      });
      await loadAll();
      onRefreshGlobal?.();
    } catch (err) {
      setBanner({ kind: "err", text: `切换失败：${String(err)}` });
    } finally {
      setSwitchingId(null);
    }
  };

  const handleTestHarness = async (harnessId: string) => {
    setTestingId(harnessId);
    setBanner(null);
    try {
      const res = await api.testAgentHarness(harnessId);
      setBanner({
        kind: res.ok ? "ok" : "err",
        text: `${res.health.display_name} 检测：${res.health.message}`,
      });
      await loadAll();
    } catch (err) {
      setBanner({ kind: "err", text: `检测失败：${String(err)}` });
    } finally {
      setTestingId(null);
    }
  };

  const handleSaveDualLoop = async () => {
    setBanner(null);
    try {
      await api.updateAgentConfig({
        dual_loop_enabled: dualLoopEnabled,
        foreground_model: fgModelInput.trim(),
        foreground_max_steps: fgMaxSteps,
        foreground_timeout_sec: fgTimeoutSec,
        subagent_default_max_steps: subMaxSteps,
        subagent_default_timeout_sec: subTimeoutSec,
      });
      setBanner({ kind: "ok", text: "已保存三层协同（Layer 1 主 Agent + Layer 2 Subagent）配置。" });
      await loadAll();
      onRefreshGlobal?.();
    } catch (err) {
      setBanner({ kind: "err", text: `保存双循环配置失败：${String(err)}` });
    }
  };

  const handleSaveProfile = async () => {
    setBanner(null);
    try {
      await api.updateAgentConfig({
        harnesses: {
          [editingHarness]: {
            model: modelInput,
            cli_path: cliPathInput,
            endpoint: endpointInput,
          },
        },
        harness_api_keys: apiKeyInput.trim() ? { [editingHarness]: apiKeyInput.trim() } : undefined,
      });
      setApiKeyInput("");
      setBanner({ kind: "ok", text: `已保存 ${editingHarness} 配置（API Key 仅加密存储，不回显明文）。` });
      await loadAll();
    } catch (err) {
      setBanner({ kind: "err", text: `保存配置失败：${String(err)}` });
    }
  };

  const handleCreateToken = async () => {
    setBanner(null);
    try {
      const res = await api.createMcpToken(tokenLabel, tokenScope);
      setNewlyIssuedToken(res.token);
      setBanner({
        kind: "ok",
        text: `已签发外部 MCP Token (${res.record.token_id}, scope=${res.record.scope})，请立即复制保存，页面刷新后不再显示明文。`,
      });
      await loadAll();
    } catch (err) {
      setBanner({ kind: "err", text: `签发 Token 失败：${String(err)}` });
    }
  };

  const handleRevokeToken = async (tokenId: string) => {
    setBanner(null);
    try {
      await api.revokeMcpToken(tokenId);
      setBanner({ kind: "ok", text: `已吊销 MCP Token ${tokenId}。` });
      await loadAll();
    } catch (err) {
      setBanner({ kind: "err", text: `吊销失败：${String(err)}` });
    }
  };

  const copyText = (txt: string) => {
    void navigator.clipboard?.writeText(txt);
    setBanner({ kind: "ok", text: "已复制到剪贴板。" });
  };

  return (
    <div className="space-y-5 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-bold text-slate-100">可插拔 Agent Harness · reBot MCP Server · Context Builder</h2>
          <p className="text-slate-400">
            多选一热切换外部 Agent Harness（切换时自动递增 ControlLease epoch 吊销旧租约），管理独立 MCP 接入，并实时检视 6 段式上下文。
          </p>
        </div>
        <button
          onClick={() => {
            void loadAll();
            void loadContextPreview();
          }}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-slate-200 hover:bg-slate-700"
        >
          <RefreshCw className="h-3.5 w-3.5" /> 刷新状态
        </button>
      </div>

      {/* Sub-Tabs unifying Harness, Built-in Model Pool (Pydantic AI / VLM), and MCP/Context */}
      <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/70 p-2">
        <button
          onClick={() => setSubTab("harnesses")}
          className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
            subTab === "harnesses"
              ? "border border-sky-500/40 bg-sky-500/20 text-sky-300"
              : "border border-transparent text-slate-400 hover:bg-slate-800 hover:text-slate-200"
          }`}
        >
          <Sparkles className="h-3.5 w-3.5" /> Agent 引擎 (Harness)
        </button>
        <button
          onClick={() => setSubTab("models")}
          className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
            subTab === "models"
              ? "border border-sky-500/40 bg-sky-500/20 text-sky-300"
              : "border border-transparent text-slate-400 hover:bg-slate-800 hover:text-slate-200"
          }`}
        >
          <Cpu className="h-3.5 w-3.5" /> 模型池 (Pydantic AI / 视觉 VLM)
        </button>
        <button
          onClick={() => setSubTab("mcp_context")}
          className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
            subTab === "mcp_context"
              ? "border border-sky-500/40 bg-sky-500/20 text-sky-300"
              : "border border-transparent text-slate-400 hover:bg-slate-800 hover:text-slate-200"
          }`}
        >
          <PlugZap className="h-3.5 w-3.5" /> MCP 服务与 6 段 Context
        </button>
        <button
          onClick={() => {
            setSubTab("memory");
            void loadMemory();
          }}
          className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
            subTab === "memory"
              ? "border border-sky-500/40 bg-sky-500/20 text-sky-300"
              : "border border-transparent text-slate-400 hover:bg-slate-800 hover:text-slate-200"
          }`}
        >
          <BookOpen className="h-3.5 w-3.5" /> 持久化记忆 (MEMORY.md)
          {memorySnap && memorySnap.total_entries > 0 && (
            <span className="rounded-full bg-teal-500/20 px-1.5 py-0.2 text-[10px] text-teal-300">
              {memorySnap.total_entries}
            </span>
          )}
        </button>
      </div>

      {banner && (
        <div
          className={`rounded-lg border px-3.5 py-2.5 ${
            banner.kind === "ok"
              ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
              : "border-rose-500/40 bg-rose-500/10 text-rose-200"
          }`}
        >
          {banner.text}
        </div>
      )}

      {/* TAB 1: Harness Selector Grid & Per-Harness Settings */}
      {subTab === "harnesses" && (
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-200">
            <Sparkles className="h-4 w-4 text-sky-400" /> Agent Harness 多选一热切换
          </h3>
          {agentCfg?.lease?.active_lease && (
            <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-[11px] text-emerald-300">
              ControlLease: {agentCfg.lease.active_lease.holder_id} · epoch #{agentCfg.lease.current_epoch}
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-4">
          {(agentCfg?.harnesses || []).map((h) => (
            <div
              key={h.harness_id}
              onClick={() => selectHarnessForEdit(h)}
              className={`cursor-pointer rounded-xl border p-4 transition space-y-2.5 ${
                h.active
                  ? "border-sky-500/60 bg-sky-500/10"
                  : editingHarness === h.harness_id
                    ? "border-slate-600 bg-slate-900/90"
                    : "border-slate-800 bg-slate-900/60 hover:border-slate-700"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="text-sm font-semibold text-slate-100">{h.display_name}</div>
                  <div className="font-mono text-[10px] text-slate-400">
                    {h.harness_id} · {h.health.version || "ready"}
                  </div>
                </div>
                {h.active ? (
                  <span className="inline-flex items-center gap-1 rounded-full bg-sky-500/20 px-2 py-0.5 text-[10px] font-semibold text-sky-300">
                    <CheckCircle2 className="h-3 w-3" /> 当前使用
                  </span>
                ) : (
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] ${
                      h.health.available ? "bg-emerald-500/15 text-emerald-300" : "bg-amber-500/15 text-amber-300"
                    }`}
                  >
                    {h.health.available ? "已就绪" : "不可用"}
                  </span>
                )}
              </div>

              <p className="text-[11px] text-slate-300 leading-relaxed">{h.description}</p>
              <div className="rounded bg-slate-950/70 px-2 py-1 text-[10px] text-slate-400">
                <div>模型：{h.health.model || "默认"}</div>
                <div className="truncate" title={h.health.message}>
                  状态：{h.health.message}
                </div>
              </div>

              <div className="flex gap-2 pt-1">
                <button
                  disabled={h.active || switchingId === h.harness_id}
                  onClick={(e) => {
                    e.stopPropagation();
                    void handleSwitchHarness(h.harness_id);
                  }}
                  className="flex-1 rounded-lg bg-sky-600 px-2.5 py-1.5 text-[11px] font-medium text-white hover:bg-sky-500 disabled:bg-slate-800 disabled:text-slate-500"
                >
                  {switchingId === h.harness_id ? "切换中..." : h.active ? "已激活" : "切换使用"}
                </button>
                <button
                  disabled={testingId === h.harness_id}
                  onClick={(e) => {
                    e.stopPropagation();
                    void handleTestHarness(h.harness_id);
                  }}
                  className="rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-[11px] text-slate-200 hover:bg-slate-700"
                >
                  {testingId === h.harness_id ? "..." : "探测"}
                </button>
              </div>
            </div>
          ))}
        </div>

        {/* Harness Profile Settings */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-sm font-semibold text-slate-200">
              配置选中的 Harness：<span className="font-mono text-sky-400">{editingHarness}</span>
            </div>
            {editingHarness === "pydantic_ai" ? (
              <button
                onClick={() => setSubTab("models")}
                className="inline-flex items-center gap-1 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1 text-[11px] font-medium text-sky-200 hover:bg-sky-500/25"
              >
                <Cpu className="h-3.5 w-3.5" /> 前往配置 Pydantic AI 模型池 →
              </button>
            ) : (
              <span className="text-[11px] text-slate-400">
                {editingHarness === "external_mcp"
                  ? "外部 Agent 自有模型与认证；仅在启用 HTTP+SSE 双向对话转发时填写 Bridge URL"
                  : "默认复用本机 CLI 登录态与模型（不读取模型池）；仅需显式覆盖时填写下方参数"}
              </span>
            )}
          </div>
          {editingHarness === "pydantic_ai" && (
            <div className="rounded-lg border border-sky-500/25 bg-sky-500/5 px-3 py-2 text-[11px] text-sky-200/90">
              <strong>Pydantic AI</strong> 默认直接使用「模型池 (Pydantic AI / 视觉 VLM)」中启用的主对话/规划模型（支持 OpenAI、DeepSeek、通义千问、Claude、Gemini、Ollama 及主备降级）；仅需临时覆盖单一模型名时才填写下方覆盖项。
            </div>
          )}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-4">
            <label className="space-y-1">
              <span className="text-slate-400">模型覆盖 (可选)</span>
              <input
                value={modelInput}
                onChange={(e) => setModelInput(e.target.value)}
                placeholder={
                  editingHarness === "pydantic_ai"
                    ? "留空复用「模型池」主模型"
                    : "留空使用本机 CLI 默认模型"
                }
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">CLI 路径 (claude/codex)</span>
              <input
                value={cliPathInput}
                onChange={(e) => setCliPathInput(e.target.value)}
                placeholder="claude 或 codex"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">外部 Bridge URL (external_mcp)</span>
              <input
                value={endpointInput}
                onChange={(e) => setEndpointInput(e.target.value)}
                placeholder="http://127.0.0.1:9000 (可选)"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">可选 API Key 覆盖（加密存储）</span>
              <input
                type="password"
                value={apiKeyInput}
                onChange={(e) => setApiKeyInput(e.target.value)}
                placeholder="留空不修改"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
              />
            </label>
          </div>
          <div className="flex justify-end">
            <button
              onClick={() => void handleSaveProfile()}
              className="rounded-lg bg-sky-600 px-4 py-1.5 font-medium text-white hover:bg-sky-500"
            >
              保存 Harness 配置
            </button>
          </div>
        </div>

        {/* Three-Layer Dual-Loop Orchestration Config */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-sm font-semibold text-slate-200">
                三层协同 · 前后台双循环配置（Layer 1 主交互 + Layer 2 执行 Subagent）
              </div>
              <div className="text-[11px] text-slate-400">
                主 Agent 固定走进程内轻量 Pydantic AI（只读 + subagent_control，默认复用模型池 chat/intent_fast 快路由），所有机械臂动作由上方激活的 Harness 作为后台 Subagent 独占执行。
              </div>
            </div>
            <label className="inline-flex items-center gap-2 text-xs text-slate-200 cursor-pointer">
              <input
                type="checkbox"
                checked={dualLoopEnabled}
                onChange={(e) => setDualLoopEnabled(e.target.checked)}
              />
              启用双循环隔离
            </label>
          </div>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-5">
            <label className="space-y-1 md:col-span-2">
              <span className="text-slate-400">Layer 1 主 Agent 模型覆盖（可选）</span>
              <input
                value={fgModelInput}
                onChange={(e) => setFgModelInput(e.target.value)}
                placeholder="留空自动走模型池 chat / intent_fast 快路由"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">前台步数 / 超时(s)</span>
              <div className="flex gap-1.5">
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={fgMaxSteps}
                  onChange={(e) => setFgMaxSteps(Number(e.target.value) || 4)}
                  title="范围：1–50 步"
                  className="w-1/2 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-slate-100"
                />
                <input
                  type="number"
                  min={5}
                  max={600}
                  value={fgTimeoutSec}
                  onChange={(e) => setFgTimeoutSec(Number(e.target.value) || 20)}
                  title="范围：5–600 秒"
                  className="w-1/2 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-slate-100"
                />
              </div>
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Subagent 步数上限 (1–300)</span>
              <input
                type="number"
                min={1}
                max={300}
                value={subMaxSteps}
                onChange={(e) => setSubMaxSteps(Number(e.target.value) || 20)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-slate-100"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Subagent 超时(s) (10–7200)</span>
              <input
                type="number"
                min={10}
                max={7200}
                value={subTimeoutSec}
                onChange={(e) => setSubTimeoutSec(Number(e.target.value) || 120)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-slate-100"
              />
            </label>
          </div>
          <div className="flex justify-end">
            <button
              onClick={() => void handleSaveDualLoop()}
              className="rounded-lg bg-violet-600 px-4 py-1.5 font-medium text-white hover:bg-violet-500"
            >
              保存双循环配置
            </button>
          </div>
        </div>
      </section>
      )}

      {/* TAB 2: Built-in Model Pool (Pydantic AI & Vision VLM) */}
      {subTab === "models" && (
        <ModelsPage embedded activeHarness={agentCfg?.active_harness || "pydantic_ai"} />
      )}

      {/* TAB 3: Standalone reBot MCP Server, Tokens & 6-Section Context Builder */}
      {subTab === "mcp_context" && (
      <>
      <section className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-200">
              <PlugZap className="h-4 w-4 text-emerald-400" /> 独立 reBot MCP Server
            </h3>
            <span
              className={`rounded-full px-2.5 py-0.5 text-[10px] font-medium ${
                mcpStatus?.running_http
                  ? "bg-emerald-500/20 text-emerald-300"
                  : "bg-slate-800 text-slate-300"
              }`}
            >
              {mcpStatus?.running_http ? "HTTP 运行中" : "进程内 / 待启 HTTP"}
            </span>
          </div>

          <div className="rounded-lg bg-slate-950/90 p-3 font-mono text-[11px] space-y-1 text-slate-300">
            <div>
              MCP Streamable HTTP: <span className="text-sky-300">{mcpStatus?.mcp_url || "-"}</span>
            </div>
            <div>已暴露原子工具数：{mcpStatus?.tools_exposed_count ?? 0}</div>
            <div>
              无前端独立启动：<span className="text-emerald-300">uv run rebot-agent mcp-server</span>
            </div>
            <div>
              无前端全系统命令行：<span className="text-emerald-300">uv run rebot-agent run --with-voice</span>
            </div>
          </div>

          {mcpStatus?.client_config_examples && (
            <div className="space-y-1">
              <div className="flex items-center justify-between text-slate-400">
                <span>外部 MCP 客户端配置片段 (Claude Code / Cursor / BYOA)</span>
                <button
                  onClick={() =>
                    copyText(JSON.stringify(mcpStatus.client_config_examples?.claude_code_mcp_json, null, 2))
                  }
                  className="inline-flex items-center gap-1 text-sky-400 hover:text-sky-300"
                >
                  <Copy className="h-3 w-3" /> 复制 JSON
                </button>
              </div>
              <pre className="max-h-40 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-2.5 font-mono text-[10px] text-slate-300">
                {JSON.stringify(mcpStatus.client_config_examples.claude_code_mcp_json, null, 2)}
              </pre>
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-200">
            <KeyRound className="h-4 w-4 text-amber-400" /> 外部 Agent MCP Token 管理（SHA-256 哈希落盘）
          </h3>

          <div className="flex flex-wrap gap-2">
            <input
              value={tokenLabel}
              onChange={(e) => setTokenLabel(e.target.value)}
              placeholder="Token 备注名称"
              className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
            />
            <select
              value={tokenScope}
              onChange={(e) => setTokenScope(e.target.value as "read_only" | "standard" | "full_motion")}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
            >
              <option value="read_only">read_only（仅查询）</option>
              <option value="standard">standard（受控技能与计划）</option>
              <option value="full_motion">full_motion（完整控制）</option>
            </select>
            <button
              onClick={() => void handleCreateToken()}
              className="rounded-lg bg-amber-600 px-3 py-1.5 font-medium text-white hover:bg-amber-500"
            >
              签发 Token
            </button>
          </div>

          {newlyIssuedToken && (
            <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5 space-y-1">
              <div className="flex items-center justify-between text-amber-200 font-medium">
                <span>新签发 Bearer Token（仅展示一次）：</span>
                <button
                  onClick={() => copyText(newlyIssuedToken)}
                  className="inline-flex items-center gap-1 text-amber-300 hover:underline"
                >
                  <Copy className="h-3 w-3" /> 复制
                </button>
              </div>
              <div className="break-all font-mono text-[11px] text-amber-100">{newlyIssuedToken}</div>
            </div>
          )}

          <div className="space-y-1.5 max-h-44 overflow-y-auto">
            {(mcpStatus?.tokens || []).length === 0 ? (
              <div className="text-slate-500">尚未签发外部 Agent Token。</div>
            ) : (
              (mcpStatus?.tokens || []).map((tok) => (
                <div
                  key={tok.token_id}
                  className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2"
                >
                  <div>
                    <div className="font-medium text-slate-200">
                      {tok.label}{" "}
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-sky-300">
                        {tok.scope}
                      </span>
                    </div>
                    <div className="font-mono text-[10px] text-slate-500">
                      {tok.token_id} · {tok.token_masked}
                    </div>
                  </div>
                  <button
                    onClick={() => void handleRevokeToken(tok.token_id)}
                    className="inline-flex items-center gap-1 rounded bg-rose-600/20 px-2 py-1 text-[11px] text-rose-300 hover:bg-rose-600/40"
                  >
                    <Trash2 className="h-3 w-3" /> 吊销
                  </button>
                </div>
              ))
            )}
          </div>
        </div>
      </section>

      {/* 3. 6-Section Context Builder Live Preview */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-200">
            <Layers className="h-4 w-4 text-violet-400" /> Context Builder 6 段式实时上下文检视
          </h3>
          {ctxPreview && (
            <div className="flex flex-wrap gap-2 font-mono text-[10px] text-slate-400">
              <span>snapshot: {ctxPreview.snapshot_id}</span>
              <span>~sys: {ctxPreview.approx_tokens.system_instructions} tok</span>
              <span>~turn: {ctxPreview.approx_tokens.dynamic_turn_context} tok</span>
              <span>~mcp_tools: {ctxPreview.approx_tokens.tool_schemas_mcp} tok</span>
            </div>
          )}
        </div>

        <div className="flex flex-wrap gap-2">
          <select
            value={ctxChannel}
            onChange={(e) => setCtxChannel(e.target.value as "web" | "voice" | "cli")}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
          >
            <option value="web">Web 通道</option>
            <option value="voice">Voice 语音通道</option>
            <option value="cli">CLI 命令通道</option>
          </select>
          <input
            value={ctxText}
            onChange={(e) => setCtxText(e.target.value)}
            placeholder="输入模拟指令预览生成的 6 段上下文..."
            className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-100"
          />
          <button
            onClick={() => void loadContextPreview()}
            className="inline-flex items-center gap-1 rounded-lg bg-violet-600 px-3.5 py-1.5 font-medium text-white hover:bg-violet-500"
          >
            <ShieldCheck className="h-3.5 w-3.5" /> 刷新上下文快照
          </button>
        </div>

        {ctxPreview && (
          <div className="space-y-2">
            {(
              [
                ["1_system_prompt", "1. System Prompt（身份、职责与行为/安全规则）"],
                ["2_tool_definitions", `2. Tool Definitions（能力、参数与使用条件 · ${ctxPreview.sections["2_tool_definitions"].count} 个工具）`],
                ["3_robot_state", "3. Robot State（机械臂姿态、夹爪、安全状态与设备健康）"],
                ["4_world_state", "4. World State（桌面环境、已发现目标、新鲜度与 DoA）"],
                ["5_task_context", "5. Task Context（活跃任务、步骤状态与历史验证反馈）"],
                ["6_user_instruction", "6. User Instruction（当前指令与相关历史对话）"],
              ] as const
            ).map(([key, title]) => {
              const isOpen = expandedSec === key;
              const val = ctxPreview.sections[key];
              return (
                <div key={key} className="rounded-lg border border-slate-800 bg-slate-950/70">
                  <button
                    onClick={() => setExpandedSec(isOpen ? "" : key)}
                    className="flex w-full items-center justify-between px-3 py-2 text-left font-medium text-slate-200 hover:bg-slate-900/60"
                  >
                    <span>{title}</span>
                    <span className="text-[10px] text-slate-400">{isOpen ? "收起" : "展开"}</span>
                  </button>
                  {isOpen && (
                    <pre className="max-h-64 overflow-auto border-t border-slate-800 p-3 font-mono text-[11px] text-slate-300 whitespace-pre-wrap">
                      {typeof val === "string" ? val : JSON.stringify(val, null, 2)}
                    </pre>
                  )}
                </div>
              );
            })}
            {ctxPreview.persistent_memory?.markdown && (
              <div className="rounded-lg border border-teal-500/30 bg-teal-500/5 p-3">
                <div className="mb-1 flex items-center justify-between text-[11px] font-medium text-teal-300">
                  <span>本轮自动召回的持久化记忆（MEMORY.md）</span>
                  <span>
                    {ctxPreview.persistent_memory.included_entries ?? 0}/{ctxPreview.persistent_memory.total_entries ?? 0} 条
                  </span>
                </div>
                <pre className="max-h-40 overflow-auto font-mono text-[11px] text-slate-300 whitespace-pre-wrap">
                  {ctxPreview.persistent_memory.markdown}
                </pre>
              </div>
            )}
          </div>
        )}
      </section>
      </>
      )}

      {/* TAB 4: Persistent Markdown Memory (MEMORY.md) */}
      {subTab === "memory" && (
        <section className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-100">
                <BookOpen className="h-4 w-4 text-teal-400" /> 持久化记忆（MEMORY.md · 跨 Harness 共享）
              </h3>
              <p className="mt-0.5 text-[11px] text-slate-400">
                文件路径：<span className="font-mono text-slate-300">{memorySnap?.path || "data/memory/MEMORY.md"}</span>
                {" · "}共 {memorySnap?.total_entries ?? 0} 条 / {memorySnap?.total_lines ?? 0} 行。支持外部编辑器直接修改并自动热重载；仅存偏好与经验，绝不替代实时传感坐标。
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                onClick={() => setMemRawMode((v) => !v)}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-[11px] text-slate-200 hover:bg-slate-700"
              >
                <FileCode2 className="h-3.5 w-3.5" /> {memRawMode ? "切回条目视图" : "直接编辑 MEMORY.md"}
              </button>
              <button
                onClick={() => void loadMemory()}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-[11px] text-slate-200 hover:bg-slate-700"
              >
                <RefreshCw className="h-3.5 w-3.5" /> 热重载
              </button>
              <button
                disabled={memBusy}
                onClick={async () => {
                  setMemBusy(true);
                  try {
                    const res = await api.clearMemory();
                    setMemorySnap(res.memory);
                    setMemRawDraft(res.memory.raw_markdown);
                    setBanner({ kind: "ok", text: "已清空 MEMORY.md 并恢复默认模板。" });
                  } catch (err) {
                    setBanner({ kind: "err", text: `清空失败：${String(err)}` });
                  } finally {
                    setMemBusy(false);
                  }
                }}
                className="inline-flex items-center gap-1 rounded-lg border border-rose-500/40 bg-rose-500/10 px-2.5 py-1.5 text-[11px] text-rose-300 hover:bg-rose-500/20 disabled:opacity-50"
              >
                <Trash2 className="h-3.5 w-3.5" /> 清空
              </button>
            </div>
          </div>

          {memRawMode ? (
            <div className="space-y-2.5">
              <textarea
                value={memRawDraft}
                onChange={(e) => setMemRawDraft(e.target.value)}
                rows={18}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 p-3 font-mono text-xs text-slate-200 focus:border-teal-500 focus:outline-none"
                placeholder="# ReBot Agent Persistent Memory..."
              />
              <div className="flex items-center justify-between">
                <span className="text-[11px] text-slate-400">
                  保存时自动执行密钥脱敏与原子写盘，Pydantic AI / Claude Code / Codex 下轮立即生效。
                </span>
                <button
                  disabled={memBusy}
                  onClick={async () => {
                    setMemBusy(true);
                    try {
                      const res = await api.saveMemoryRaw(memRawDraft);
                      setMemorySnap(res.memory);
                      setMemRawDraft(res.memory.raw_markdown);
                      setBanner({ kind: "ok", text: `已保存 MEMORY.md（解析出 ${res.memory.total_entries} 条记忆）。` });
                    } catch (err) {
                      setBanner({ kind: "err", text: `保存 MEMORY.md 失败：${String(err)}` });
                    } finally {
                      setMemBusy(false);
                    }
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-teal-600 px-3.5 py-1.5 font-medium text-white hover:bg-teal-500 disabled:opacity-50"
                >
                  <Save className="h-3.5 w-3.5" /> 保存 MEMORY.md
                </button>
              </div>
            </div>
          ) : (
            <>
              {/* Add Memory Form */}
              <div className="grid grid-cols-1 gap-2 rounded-lg border border-slate-800 bg-slate-950/60 p-3 md:grid-cols-12">
                <select
                  value={memNewCat}
                  onChange={(e) => setMemNewCat(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-200 md:col-span-2"
                >
                  <option value="preferences">用户偏好</option>
                  <option value="workspace">桌面与物品</option>
                  <option value="lessons">经验教训</option>
                  <option value="notes">通用备注</option>
                </select>
                <input
                  value={memNewContent}
                  onChange={(e) => setMemNewContent(e.target.value)}
                  placeholder="输入要长期记住的偏好或经验（例：蓝色陶瓷水杯易碎，放桌面右侧）"
                  className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-slate-200 md:col-span-7"
                />
                <label className="flex items-center gap-1.5 text-[11px] text-slate-300 md:col-span-1">
                  <input
                    type="checkbox"
                    checked={memNewPinned}
                    onChange={(e) => setMemNewPinned(e.target.checked)}
                    className="rounded border-slate-600"
                  />
                  置顶
                </label>
                <button
                  disabled={memBusy || !memNewContent.trim()}
                  onClick={async () => {
                    setMemBusy(true);
                    try {
                      const res = await api.saveMemoryEntry({
                        content: memNewContent.trim(),
                        category: memNewCat,
                        pinned: memNewPinned,
                      });
                      setMemNewContent("");
                      setMemNewPinned(false);
                      setMemorySnap(res.memory);
                      setMemRawDraft(res.memory.raw_markdown);
                      setBanner({
                        kind: "ok",
                        text: `已${res.deduplicated ? "去重更新" : "写入"} MEMORY.md：${res.entry.memory_id}`,
                      });
                    } catch (err) {
                      setBanner({ kind: "err", text: `写入失败：${String(err)}` });
                    } finally {
                      setMemBusy(false);
                    }
                  }}
                  className="inline-flex items-center justify-center gap-1 rounded-lg bg-teal-600 px-3 py-1.5 font-medium text-white hover:bg-teal-500 disabled:opacity-50 md:col-span-2"
                >
                  <Plus className="h-3.5 w-3.5" /> 记住
                </button>
              </div>

              {/* Filter & Search Bar */}
              <div className="flex flex-wrap items-center gap-2">
                <div className="relative flex-1 min-w-[200px]">
                  <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
                  <input
                    value={memSearch}
                    onChange={(e) => setMemSearch(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") void loadMemory(memSearch, memCatFilter);
                    }}
                    placeholder="按中英文关键词检索记忆..."
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 py-1.5 pl-8 pr-3 text-slate-200"
                  />
                </div>
                <select
                  value={memCatFilter}
                  onChange={(e) => {
                    const next = e.target.value;
                    setMemCatFilter(next);
                    void loadMemory(memSearch, next);
                  }}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-200"
                >
                  <option value="">全部分类</option>
                  <option value="preferences">用户偏好</option>
                  <option value="workspace">桌面与物品</option>
                  <option value="lessons">经验教训</option>
                  <option value="notes">通用备注</option>
                </select>
                <button
                  onClick={() => void loadMemory(memSearch, memCatFilter)}
                  className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-slate-200 hover:bg-slate-700"
                >
                  检索
                </button>
              </div>

              {/* Memory Entries List */}
              <div className="space-y-2">
                {(memorySnap?.entries || []).length === 0 ? (
                  <div className="rounded-lg border border-dashed border-slate-800 py-8 text-center text-slate-500">
                    暂无持久化记忆。可在上方添加，或直接对 Agent 说“记住我喜欢把水杯放右侧”。
                  </div>
                ) : (
                  (memorySnap?.entries || []).map((entry) => (
                    <div
                      key={entry.memory_id}
                      className="flex items-start justify-between gap-3 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2.5"
                    >
                      <div className="space-y-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="rounded bg-teal-500/15 px-1.5 py-0.5 text-[10px] font-medium text-teal-300">
                            {MEMORY_CATEGORY_LABELS[entry.category] || entry.category}
                          </span>
                          {entry.pinned && (
                            <span className="inline-flex items-center gap-0.5 rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-300">
                              <Pin className="h-2.5 w-2.5" /> 置顶
                            </span>
                          )}
                          <span className="font-mono text-[10px] text-slate-500">{entry.memory_id}</span>
                          <span className="text-[10px] text-slate-500">
                            {entry.updated_date} · source:{entry.source}
                          </span>
                        </div>
                        <p className="text-xs text-slate-200">{entry.content}</p>
                      </div>
                      <button
                        disabled={memBusy}
                        onClick={async () => {
                          setMemBusy(true);
                          try {
                            const res = await api.deleteMemoryEntry(entry.memory_id);
                            setMemorySnap(res.memory);
                            setMemRawDraft(res.memory.raw_markdown);
                            setBanner({ kind: "ok", text: `已删除记忆 ${entry.memory_id}` });
                          } catch (err) {
                            setBanner({ kind: "err", text: `删除失败：${String(err)}` });
                          } finally {
                            setMemBusy(false);
                          }
                        }}
                        className="rounded p-1 text-slate-500 hover:bg-rose-500/15 hover:text-rose-300"
                        title="删除该条记忆"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))
                )}
              </div>
            </>
          )}
        </section>
      )}
    </div>
  );
};

import React, { useEffect, useRef, useState } from "react";
import {
  BookOpen,
  CloudDownload,
  CloudUpload,
  Download,
  PackagePlus,
  Play,
  RefreshCw,
  Server,
  Trash2,
  Upload,
  Wrench,
} from "lucide-react";
import {
  api,
  type RemoteRegistryConfig,
  type RemoteSkillCatalogItem,
  type SkillCatalogDocItem,
  type SkillDocDetail,
  type SkillItem,
  type TeachingStatusPayload,
  type ToolItem,
} from "../api/client";
import { StatusBadge } from "../components/StatusBadge";

type SubTab = "tools" | "docs" | "installed" | "upload" | "hub";

const MODE_LABELS: Record<string, { label: string; style: string }> = {
  mock: { label: "仿真 MOCK", style: "bg-amber-500/15 text-amber-300 border-amber-500/40" },
  hardware: { label: "实机 HARDWARE", style: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40" },
  hybrid: { label: "混合 HYBRID", style: "bg-sky-500/15 text-sky-300 border-sky-500/40" },
};

const ORIGIN_LABELS: Record<string, string> = {
  builtin: "内置",
  uploaded: "Web 上传",
  remote: "技能服务器",
  local_dir: "本地目录",
};

export const SkillsPage: React.FC = () => {
  const [subTab, setSubTab] = useState<SubTab>("tools");
  const [tools, setTools] = useState<ToolItem[]>([]);
  const [selectedTool, setSelectedTool] = useState<ToolItem | null>(null);
  const [toolArgsText, setToolArgsText] = useState("{}");
  const [toolTestOut, setToolTestOut] = useState<Record<string, unknown> | null>(null);
  const [docCatalog, setDocCatalog] = useState<SkillCatalogDocItem[]>([]);
  const [selectedDoc, setSelectedDoc] = useState<SkillDocDetail | null>(null);
  const [newDocName, setNewDocName] = useState("");
  const [newDocDesc, setNewDocDesc] = useState("");
  const [newDocBody, setNewDocBody] = useState("# 新技能说明\n\n描述触发条件与步骤...");
  const [teachStatus, setTeachStatus] = useState<TeachingStatusPayload | null>(null);
  const [teachGoal, setTeachGoal] = useState("泡咖啡");
  const [teachMode, setTeachMode] = useState<"auto" | "waypoint">("auto");
  const [teachStepLabel, setTeachStepLabel] = useState("");
  const [teachWaitSec, setTeachWaitSec] = useState("5");
  const [teachLandmarkName, setTeachLandmarkName] = useState("");
  const [teachLandmarkKind, setTeachLandmarkKind] = useState<
    "pose" | "place_zone" | "recess_target" | "press_target" | "grasp_point" | "waypoint"
  >("pose");
  const [teachToolName, setTeachToolName] = useState("grasp_wrist_rgb");
  const [teachToolTarget, setTeachToolTarget] = useState("白色杯子");
  const [teachBusy, setTeachBusy] = useState(false);
  const [skillLmName, setSkillLmName] = useState("");
  const [skillLmKind, setSkillLmKind] = useState<
    "pose" | "place_zone" | "recess_target" | "press_target" | "grasp_point" | "waypoint"
  >("pose");
  const [lmBusy, setLmBusy] = useState(false);
  const [refineSegId, setRefineSegId] = useState("");
  const [refineDxCm, setRefineDxCm] = useState("0");
  const [refineDyCm, setRefineDyCm] = useState("0");
  const [refineDzCm, setRefineDzCm] = useState("0");
  const [refineYawDeg, setRefineYawDeg] = useState("0");
  const [refineSpeed, setRefineSpeed] = useState("");
  const [refineTrigger, setRefineTrigger] = useState("");
  const [optBusy, setOptBusy] = useState(false);
  const [skills, setSkills] = useState<SkillItem[]>([]);
  const [selected, setSelected] = useState<SkillItem | null>(null);
  const [paramsText, setParamsText] = useState("{}");
  const [testOutput, setTestOutput] = useState<Record<string, unknown> | null>(null);
  const [banner, setBanner] = useState<{ kind: "ok" | "err"; text: string } | null>(null);

  // Upload state
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [allowOverride, setAllowOverride] = useState(true);
  const [uploading, setUploading] = useState(false);

  // Remote Skill Hub state
  const [catalog, setCatalog] = useState<RemoteSkillCatalogItem[]>([]);
  const [catalogMeta, setCatalogMeta] = useState<{ name: string; sourceType: string; message?: string }>({
    name: "ReBot Skill Hub",
    sourceType: "",
  });
  const [regCfg, setRegCfg] = useState<RemoteRegistryConfig>({
    registry_url: "",
    publish_url: "",
    allow_remote_install: true,
    allow_upload_install: true,
    has_token: false,
    token_masked: "",
  });
  const [apiTokenInput, setApiTokenInput] = useState("");
  const [installingId, setInstallingId] = useState<string | null>(null);

  const loadSkills = async () => {
    const res = await api.getSkills();
    setSkills(res.skills);
    if (res.registry_config) {
      setRegCfg(res.registry_config);
    }
    setSelected((prev) => {
      if (!prev && res.skills.length > 0) return res.skills[0];
      if (prev) return res.skills.find((s) => s.skill_id === prev.skill_id) || res.skills[0] || null;
      return null;
    });
  };

  const loadCatalog = async () => {
    try {
      const res = await api.getRemoteSkillCatalog();
      setCatalog(res.skills);
      setRegCfg(res.config);
      setCatalogMeta({
        name: res.registry_name || "ReBot Skill Hub",
        sourceType: res.source_type,
        message: res.message,
      });
    } catch (err) {
      setBanner({ kind: "err", text: `刷新技能服务器失败：${String(err)}` });
    }
  };

  const loadToolsAndDocs = async () => {
    try {
      const [tRes, dRes, teachRes] = await Promise.all([
        api.getTools(),
        api.getSkillCatalog(),
        api.getTeachingStatus(),
      ]);
      setTools(tRes.tools);
      setDocCatalog(dRes.skills);
      setTeachStatus(teachRes);
      setSelectedTool((prev) => {
        if (!prev && tRes.tools.length > 0) return tRes.tools[0];
        if (prev) return tRes.tools.find((x) => x.name === prev.name) || tRes.tools[0] || null;
        return null;
      });
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    if (!teachStatus?.active) return;
    const timer = window.setInterval(() => {
      void api.getTeachingStatus().then(setTeachStatus).catch(() => {});
    }, 1000);
    return () => window.clearInterval(timer);
  }, [teachStatus?.active]);

  const handleTeachStart = async () => {
    setTeachBusy(true);
    try {
      const res = await api.startTeaching({
        goal: teachGoal.trim() || "自定义示教动作",
        teach_mode: teachMode,
      });
      setTeachStatus(res.teaching);
      setBanner({ kind: "ok", text: res.message || "已开启重力补偿示教，请开始拖动机械臂。" });
    } catch (err) {
      setBanner({ kind: "err", text: `开启示教失败：${String(err)}` });
    } finally {
      setTeachBusy(false);
    }
  };

  const runTeachOp = async (
    op: () => Promise<{ message?: string; teaching: TeachingStatusPayload }>,
    errPrefix: string,
    onSuccess?: () => void
  ) => {
    setTeachBusy(true);
    try {
      const r = await op();
      setTeachStatus(r.teaching);
      if (r.message) {
        setBanner({ kind: "ok", text: r.message });
      }
      onSuccess?.();
    } catch (err) {
      setBanner({ kind: "err", text: `${errPrefix}：${String(err)}` });
    } finally {
      setTeachBusy(false);
    }
  };

  const handleTeachFinish = async () => {
    setTeachBusy(true);
    try {
      const res = await api.finishTeaching({});
      setTeachStatus(res.teaching);
      setBanner({ kind: "ok", text: res.message || "示教技能已保存并热加载。" });
      await loadToolsAndDocs();
      const savedName = res.skill && typeof res.skill.skill_name === "string" ? res.skill.skill_name : "";
      if (savedName) {
        await handleOpenDoc(savedName);
      }
    } catch (err) {
      setBanner({ kind: "err", text: `保存示教技能失败：${String(err)}` });
    } finally {
      setTeachBusy(false);
    }
  };

  useEffect(() => {
    void loadSkills();
    void loadToolsAndDocs();
  }, []);

  const handleOpenDoc = async (name: string) => {
    try {
      const res = await api.getSkillDoc(name);
      setSelectedDoc(res.skill);
    } catch (err) {
      setBanner({ kind: "err", text: `加载 SKILL.md 失败：${String(err)}` });
    }
  };

  const handleCreateDoc = async () => {
    if (!newDocName.trim() || !newDocDesc.trim()) {
      setBanner({ kind: "err", text: "请填写技能名称和描述。" });
      return;
    }
    try {
      const res = await api.upsertSkillDoc({
        name: newDocName.trim(),
        description: newDocDesc.trim(),
        body: newDocBody,
      });
      setNewDocName("");
      setNewDocDesc("");
      setSelectedDoc(res.skill);
      setBanner({ kind: "ok", text: `已保存知识技能「${res.skill.name}」并同步至 Context Builder。` });
      await loadToolsAndDocs();
    } catch (err) {
      setBanner({ kind: "err", text: `保存 SKILL.md 失败：${String(err)}` });
    }
  };

  const handleTestTool = async () => {
    if (!selectedTool) return;
    try {
      const args = JSON.parse(toolArgsText || "{}") as Record<string, unknown>;
      const out = await api.testTool(selectedTool.name, args, true, false);
      setToolTestOut(out);
      await loadToolsAndDocs();
    } catch (err) {
      setToolTestOut({ ok: false, message: String(err) });
    }
  };

  useEffect(() => {
    if (subTab === "hub") {
      void loadCatalog();
    }
  }, [subTab]);

  const handleSelect = (skill: SkillItem) => {
    setSelected(skill);
    setTestOutput(null);
    const props =
      (skill.input_schema as { properties?: Record<string, { default?: unknown }> })?.properties || {};
    const defaults: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(props)) {
      if (v && "default" in v) defaults[k] = v.default;
    }
    setParamsText(JSON.stringify(defaults, null, 2));
  };

  const handleTest = async () => {
    if (!selected) return;
    try {
      const parsed = JSON.parse(paramsText || "{}");
      const out = await api.testSkill(selected.skill_id, parsed);
      setTestOutput(out);
      await loadSkills();
    } catch (err) {
      setTestOutput({ ok: false, message: String(err) });
    }
  };

  const handleUploadFile = async (file: File | null) => {
    if (!file) return;
    setUploading(true);
    setBanner(null);
    try {
      const res = await api.uploadInstallSkill(file, allowOverride);
      setBanner({
        kind: "ok",
        text: `安装成功并已热加载：${res.skill.name} (${res.skill.skill_id} v${res.skill.version})，无需重启即可测试或在“交互调试”中用自然语言触发！`,
      });
      await loadSkills();
      setSelected(res.skill);
      setSubTab("installed");
    } catch (err) {
      setBanner({ kind: "err", text: `上传安装失败：${String(err)}` });
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleUninstall = async (skill: SkillItem) => {
    setBanner(null);
    try {
      const res = await api.uninstallSkill(skill.skill_id);
      setBanner({
        kind: "ok",
        text: res.restored_builtin
          ? `已卸载外部覆盖版本「${skill.skill_id}」，并自动恢复内置技能。`
          : `已彻底卸载技能「${skill.name} (${skill.skill_id})」。`,
      });
      await loadSkills();
    } catch (err) {
      setBanner({ kind: "err", text: `卸载失败：${String(err)}` });
    }
  };

  const handlePublish = async (skill: SkillItem) => {
    setBanner(null);
    try {
      const res = await api.publishSkill(skill.skill_id);
      setBanner({ kind: "ok", text: `已将 ${res.filename} 发布至远端技能服务器。` });
    } catch (err) {
      setBanner({ kind: "err", text: `发布至服务器失败：${String(err)}` });
    }
  };

  const handleInstallRemote = async (skillId: string) => {
    setInstallingId(skillId);
    setBanner(null);
    try {
      const res = await api.installRemoteSkill(skillId, true);
      setBanner({
        kind: "ok",
        text: `已从技能服务器安装并热加载：${res.skill.name} (${res.skill.skill_id} v${res.skill.version})！`,
      });
      await Promise.all([loadSkills(), loadCatalog()]);
    } catch (err) {
      setBanner({ kind: "err", text: `从服务器安装失败：${String(err)}` });
    } finally {
      setInstallingId(null);
    }
  };

  const handleSaveHubConfig = async () => {
    setBanner(null);
    try {
      await api.updateRemoteSkillConfig({
        registry_url: regCfg.registry_url,
        publish_url: regCfg.publish_url,
        api_token: apiTokenInput || undefined,
      });
      setApiTokenInput("");
      setBanner({ kind: "ok", text: "远端技能服务器配置已保存。" });
      await loadCatalog();
    } catch (err) {
      setBanner({ kind: "err", text: `保存配置失败：${String(err)}` });
    }
  };

  return (
    <div className="space-y-4 text-xs">
      {/* Top Sub-Navigation */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-3">
        <div className="flex flex-wrap gap-2">
          <button
            onClick={() => setSubTab("tools")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
              subTab === "tools"
                ? "bg-sky-500/20 text-sky-300 border border-sky-500/40"
                : "text-slate-400 hover:bg-slate-800 hover:text-slate-200 border border-transparent"
            }`}
          >
            <Wrench className="h-3.5 w-3.5" /> 原子工具 / MCP ({tools.length})
          </button>
          <button
            onClick={() => setSubTab("docs")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
              subTab === "docs"
                ? "bg-sky-500/20 text-sky-300 border border-sky-500/40"
                : "text-slate-400 hover:bg-slate-800 hover:text-slate-200 border border-transparent"
            }`}
          >
            <BookOpen className="h-3.5 w-3.5" /> 知识技能 SKILL.md ({docCatalog.length})
          </button>
          <button
            onClick={() => setSubTab("installed")}
            className={`rounded-lg px-3 py-1.5 font-medium transition ${
              subTab === "installed"
                ? "bg-sky-500/20 text-sky-300 border border-sky-500/40"
                : "text-slate-400 hover:bg-slate-800 hover:text-slate-200 border border-transparent"
            }`}
          >
            可执行插件 ({skills.length})
          </button>
          <button
            onClick={() => setSubTab("upload")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
              subTab === "upload"
                ? "bg-sky-500/20 text-sky-300 border border-sky-500/40"
                : "text-slate-400 hover:bg-slate-800 hover:text-slate-200 border border-transparent"
            }`}
          >
            <PackagePlus className="h-3.5 w-3.5" /> 上传安装 (.zip)
          </button>
          <button
            onClick={() => setSubTab("hub")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
              subTab === "hub"
                ? "bg-sky-500/20 text-sky-300 border border-sky-500/40"
                : "text-slate-400 hover:bg-slate-800 hover:text-slate-200 border border-transparent"
            }`}
          >
            <Server className="h-3.5 w-3.5" /> 技能服务器 (Skill Hub)
          </button>
        </div>
        <div className="text-[11px] text-slate-400">
          支持热安装 / 覆盖内置 / 卸载自动还原，且所有上传代码强制经 AST 安全审计与 MotionGuard 门禁校验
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

      {/* TAB 0: Atomic Tools & MCP */}
      {subTab === "tools" && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-5">
          <div className="lg:col-span-3 rounded-xl border border-slate-800 bg-slate-900/70 overflow-hidden">
            <table className="w-full text-left">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="p-3">MCP 工具名 / 内部 ID</th>
                  <th className="p-3">执行模式</th>
                  <th className="p-3">安全 / DAG</th>
                  <th className="p-3 text-right">控制</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {tools.map((t) => (
                  <tr
                    key={t.name}
                    onClick={() => {
                      setSelectedTool(t);
                      setToolTestOut(null);
                      setToolArgsText("{}");
                    }}
                    className={`cursor-pointer hover:bg-slate-800/40 ${
                      selectedTool?.name === t.name ? "bg-sky-500/10" : ""
                    }`}
                  >
                    <td className="p-3">
                      <div className="flex items-center gap-1.5">
                        <span className="font-mono font-semibold text-sky-300">{t.name}</span>
                        {t.hardware_available === false && (
                          <span
                            className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[9px] font-medium text-amber-200"
                            title={t.hardware_status_reason || "缺少硬件依赖"}
                          >
                            {t.mcp_currently_exposed === false ? "缺硬件 · MCP已隐藏" : "硬件不可用"}
                          </span>
                        )}
                      </div>
                      <div className="text-[11px] text-slate-300">{t.title}</div>
                      <div className="font-mono text-[10px] text-slate-500">
                        {t.canonical_id} · 调用 {t.runtime.dispatch_count} 次
                      </div>
                      {t.required_hardware && t.required_hardware.length > 0 && (
                        <div className="mt-1 flex flex-wrap gap-1">
                          {t.required_hardware.map((hw) => {
                            const isMissing = (t.missing_hardware || []).includes(hw);
                            return (
                              <span
                                key={hw}
                                className={`rounded px-1.5 py-0.5 font-mono text-[9px] ${
                                  isMissing
                                    ? "bg-rose-500/20 text-rose-300 border border-rose-500/30"
                                    : "bg-slate-800 text-slate-300"
                                }`}
                              >
                                hw:{hw}
                              </span>
                            );
                          })}
                        </div>
                      )}
                    </td>
                    <td className="p-3 font-mono text-[10px]">
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-200">
                        {t.execution_mode}
                      </span>
                    </td>
                    <td className="p-3 space-y-1">
                      <StatusBadge value={t.safety_level} />
                      <div className="text-[10px] text-slate-400">
                        {t.can_use_in_plan ? "支持 DAG 步骤" : "仅直接调用"}
                      </div>
                    </td>
                    <td className="p-3 text-right space-x-1.5" onClick={(e) => e.stopPropagation()}>
                      <button
                        onClick={async () => {
                          await api.updateTool(t.name, { enabled: !t.enabled });
                          await loadToolsAndDocs();
                        }}
                        className={`rounded px-2 py-1 text-[10px] ${
                          t.enabled
                            ? "bg-emerald-500/20 text-emerald-300"
                            : "bg-slate-800 text-slate-400"
                        }`}
                      >
                        {t.enabled ? "已启用" : "已禁用"}
                      </button>
                      <button
                        onClick={async () => {
                          await api.updateTool(t.name, { mcp_exposed: !t.mcp_exposed });
                          await loadToolsAndDocs();
                        }}
                        className={`rounded px-2 py-1 text-[10px] ${
                          t.mcp_exposed
                            ? "bg-sky-500/20 text-sky-300"
                            : "bg-slate-800 text-slate-500"
                        }`}
                      >
                        {t.mcp_exposed ? "MCP 可见" : "MCP 隐藏"}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
            <h3 className="text-sm font-semibold text-slate-100">
              {selectedTool ? `工具详情与受控测试：${selectedTool.name}` : "选择左侧工具"}
            </h3>
            {selectedTool && (
              <>
                <p className="text-slate-300">{selectedTool.description}</p>
                {selectedTool.hardware_available === false && (
                  <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200">
                    当前硬件不满足运行条件：{selectedTool.hardware_status_reason || "缺少必需外设"}（可在「系统概览」调整硬件装配配置）。
                  </div>
                )}
                <div className="space-y-1">
                  <div className="text-[11px] text-slate-400">参数 JSON（经 ToolRuntime + MotionGuard + 后置核验执行）</div>
                  <textarea
                    rows={5}
                    value={toolArgsText}
                    onChange={(e) => setToolArgsText(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2 font-mono text-[11px] text-slate-100"
                  />
                </div>
                <button
                  onClick={() => void handleTestTool()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3.5 py-1.5 font-medium text-white hover:bg-sky-500"
                >
                  <Play className="h-3.5 w-3.5" /> 执行受控测试
                </button>
                {toolTestOut && (
                  <pre className="max-h-56 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-2.5 font-mono text-[10px] text-slate-300">
                    {JSON.stringify(toolTestOut, null, 2)}
                  </pre>
                )}
                <details className="rounded-lg border border-slate-800 bg-slate-950/60 p-2">
                  <summary className="cursor-pointer text-[11px] text-slate-400">查看 MCP Input JSON Schema</summary>
                  <pre className="mt-2 max-h-48 overflow-auto font-mono text-[10px] text-slate-400">
                    {JSON.stringify(selectedTool.input_schema, null, 2)}
                  </pre>
                </details>
              </>
            )}
          </div>
        </div>
      )}

      {/* TAB 0.5: SKILL.md Knowledge & Workflow Library */}
      {subTab === "docs" && (
        <div className="space-y-4">
          {/* Kinesthetic Teaching Console (Voice-first + Web fallback controls) */}
          <div className="rounded-xl border border-indigo-500/30 bg-indigo-950/20 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-sm font-semibold text-indigo-200">
                  拖动示教录制控制台（重力补偿 · 语音常开 + 界面兜底）
                </div>
                <div className="text-[11px] text-slate-400">
                  可全程语音对话（“打开示教功能 → 夹紧/松开/这里等5秒 → 好了教完了”），也可用下方按钮即时控制并热加载至本地 learned 技能库。
                </div>
              </div>
              <span
                className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] border ${
                  teachStatus?.active
                    ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
                    : "bg-slate-800 text-slate-400 border-slate-700"
                }`}
              >
                {teachStatus?.active
                  ? `${teachStatus.state} · ${teachStatus.elapsed_sec.toFixed(1)}s · ${teachStatus.sample_count}帧`
                  : "IDLE · 待机"}
              </span>
            </div>

            {!teachStatus?.active ? (
              <div className="space-y-2">
                <div className="flex flex-wrap items-center gap-2">
                  <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-[11px]">
                    <button
                      type="button"
                      onClick={() => setTeachMode("auto")}
                      className={`rounded-md px-2.5 py-1 transition ${
                        teachMode === "auto"
                          ? "bg-indigo-600 text-white font-medium"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                      title="统一入口：无 Tool 占位自动编译纯 L1 回放，插入 Tool 占位自动裁剪编译为分片轨迹 + Tool 混合 DAG"
                    >
                      普通示教（auto 自动分流）
                    </button>
                    <button
                      type="button"
                      onClick={() => setTeachMode("waypoint")}
                      className={`rounded-md px-2.5 py-1 transition ${
                        teachMode === "waypoint"
                          ? "bg-cyan-600 text-white font-medium"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                      title="纯打点编排模式：只采集技能空间地标、夹爪、等待与 Tool 步骤，不录制废轨迹"
                    >
                      打点编排（waypoint）
                    </button>
                  </div>
                  <input
                    value={teachGoal}
                    onChange={(e) => setTeachGoal(e.target.value)}
                    placeholder="要教的动作目标，如：泡咖啡 / 按开关 / 递纸巾"
                    className="min-w-[220px] flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-100"
                  />
                  <button
                    disabled={teachBusy}
                    onClick={() => void handleTeachStart()}
                    className="rounded-lg bg-indigo-600 px-3.5 py-1.5 font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
                  >
                    {teachMode === "waypoint" ? "开启打点编排示教" : "开启重力补偿示教"}
                  </button>
                </div>
              </div>
            ) : (
              <div className="space-y-2.5">
                <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-300">
                  <span>目标：<strong className="text-white">{teachStatus.goal}</strong></span>
                  <span
                    className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                      teachStatus.teach_mode === "waypoint"
                        ? "bg-cyan-500/20 text-cyan-200 border border-cyan-500/40"
                        : "bg-indigo-500/20 text-indigo-200 border border-indigo-500/40"
                    }`}
                  >
                    {teachStatus.teach_mode === "waypoint" ? "打点编排 waypoint" : "自动分流 auto"}
                  </span>
                  {teachStatus.arm_control_mode && (
                    <>
                      <span>·</span>
                      <span className="text-emerald-300">
                        {teachStatus.arm_control_mode === "mit"
                          ? "MIT 重力补偿"
                          : teachStatus.arm_control_mode === "posvel"
                            ? "位置模式 POS_VEL"
                            : teachStatus.arm_control_mode}
                      </span>
                    </>
                  )}
                  <span>·</span>
                  <span>
                    夹爪：{Math.round((teachStatus.gripper_open_ratio || 0) * 100)}%
                    （{teachStatus.gripper_compliant ? "可手掰柔顺" : "力矩夹持"}）
                  </span>
                  <span>·</span>
                  <span>地标：{teachStatus.landmarks_count || 0}</span>
                  <span>·</span>
                  <span>Tool步骤：{teachStatus.tool_steps_count || 0}</span>
                  <span>·</span>
                  <span>关键帧：{teachStatus.keyframes_count}</span>
                  {teachStatus.has_staged_approach && (
                    <span className="rounded bg-amber-500/20 border border-amber-500/40 px-1.5 py-0.5 text-[10px] text-amber-200">
                      已暂存双点预备位
                    </span>
                  )}
                  {teachStatus.active_tool_block && (
                    <span className="rounded bg-fuchsia-500/25 border border-fuchsia-400/50 px-2 py-0.5 text-[10px] font-medium text-fuchsia-200">
                      Tool 占位裁剪中：{teachStatus.active_tool_block.tool_name}
                    </span>
                  )}
                  {teachStatus.last_event && (
                    <span className="text-indigo-300">· {teachStatus.last_event}</span>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    disabled={teachBusy}
                    onClick={() =>
                      void runTeachOp(() => api.teachingGripper("close"), "闭合夹爪失败")
                    }
                    className="rounded-lg bg-slate-800 px-2.5 py-1 text-[11px] text-slate-100 hover:bg-slate-700 disabled:opacity-50"
                  >
                    夹紧/关闭夹爪
                  </button>
                  <button
                    disabled={teachBusy}
                    onClick={() =>
                      void runTeachOp(() => api.teachingGripper("open"), "打开夹爪失败")
                    }
                    className="rounded-lg bg-slate-800 px-2.5 py-1 text-[11px] text-slate-100 hover:bg-slate-700 disabled:opacity-50"
                  >
                    松开/打开夹爪
                  </button>
                  <button
                    disabled={teachBusy || Boolean(teachStatus.gripper_compliant)}
                    onClick={() =>
                      void runTeachOp(() => api.teachingGripper("release"), "释放夹爪失败")
                    }
                    className="rounded-lg bg-slate-800/80 px-2.5 py-1 text-[11px] text-indigo-200 hover:bg-slate-700 disabled:opacity-40"
                    title="释放夹爪夹持力矩，切换为可直接用手掰动开合的柔顺态"
                  >
                    释放手掰
                  </button>
                  <input
                    value={teachStepLabel}
                    onChange={(e) => setTeachStepLabel(e.target.value)}
                    placeholder="步骤标注（如：按按钮）"
                    className="w-36 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-100"
                  />
                  <button
                    disabled={teachBusy || !teachStepLabel.trim()}
                    onClick={() =>
                      void runTeachOp(
                        () => api.teachingMarkStep(teachStepLabel.trim()),
                        "步骤标注失败",
                        () => setTeachStepLabel("")
                      )
                    }
                    className="rounded-lg bg-sky-600/80 px-2.5 py-1 text-[11px] text-white hover:bg-sky-500 disabled:opacity-40"
                  >
                    打步骤标
                  </button>
                  <button
                    disabled={teachBusy}
                    onClick={() =>
                      void runTeachOp(
                        () => api.teachingMarkAnchor(teachStepLabel.trim() || "视觉锚点", teachStepLabel.trim()),
                        "记录视觉锚点失败",
                        () => setTeachStepLabel("")
                      )
                    }
                    className="rounded-lg bg-violet-600/80 px-2.5 py-1 text-[11px] text-white hover:bg-violet-500 disabled:opacity-40"
                    title="在抓物/按键前 15~20cm 悬停位抓拍清晰前景参考图作为 L2 视觉锚点"
                  >
                    记录视觉锚点
                  </button>
                  <input
                    value={teachWaitSec}
                    onChange={(e) => setTeachWaitSec(e.target.value)}
                    className="w-16 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-100"
                    type="number"
                    min="0.5"
                    step="0.5"
                  />
                  <button
                    disabled={teachBusy}
                    onClick={() => {
                      const sec = Number(teachWaitSec) || 3;
                      void runTeachOp(() => api.teachingAddWait(sec), "添加等待段失败");
                    }}
                    className="rounded-lg bg-amber-600/80 px-2.5 py-1 text-[11px] text-white hover:bg-amber-500 disabled:opacity-50"
                  >
                    加等待(秒)
                  </button>
                  {teachStatus.state === "RECORDING" ? (
                    <button
                      disabled={teachBusy}
                      onClick={() => void runTeachOp(() => api.teachingPause(), "暂停示教失败")}
                      className="rounded-lg bg-slate-700 px-2.5 py-1 text-[11px] text-slate-100 hover:bg-slate-600 disabled:opacity-50"
                    >
                      暂停锁稳
                    </button>
                  ) : (
                    <button
                      disabled={teachBusy}
                      onClick={() => void runTeachOp(() => api.teachingResume(), "恢复示教失败")}
                      className="rounded-lg bg-slate-700 px-2.5 py-1 text-[11px] text-slate-100 hover:bg-slate-600 disabled:opacity-50"
                    >
                      继续拖动
                    </button>
                  )}
                  <button
                    disabled={teachBusy}
                    onClick={() => void handleTeachFinish()}
                    className="rounded-lg bg-emerald-600 px-3 py-1 text-[11px] font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
                  >
                    教完了 · 编译保存 Skill
                  </button>
                  <button
                    disabled={teachBusy}
                    onClick={() => void runTeachOp(() => api.cancelTeaching(), "取消示教失败")}
                    className="rounded-lg bg-rose-600/20 px-2.5 py-1 text-[11px] text-rose-300 hover:bg-rose-600/40 disabled:opacity-50"
                  >
                    取消示教
                  </button>
                </div>

                {/* Skill-Scoped Landmark Marking & Mode-2 Tool Placeholder Controls */}
                <div className="flex flex-wrap items-center gap-2 rounded-lg border border-slate-800 bg-slate-950/60 p-2 text-[11px]">
                  <span className="font-medium text-cyan-300">技能打点：</span>
                  <input
                    value={teachLandmarkName}
                    onChange={(e) => setTeachLandmarkName(e.target.value)}
                    placeholder="地标名（如：咖啡机出水口）"
                    className="w-36 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
                  />
                  <select
                    value={teachLandmarkKind}
                    onChange={(e) =>
                      setTeachLandmarkKind(
                        e.target.value as
                          | "pose"
                          | "place_zone"
                          | "recess_target"
                          | "press_target"
                          | "grasp_point"
                          | "waypoint"
                      )
                    }
                    className="rounded border border-slate-700 bg-slate-900 px-1.5 py-1 text-slate-200"
                  >
                    <option value="pose">通用 pose</option>
                    <option value="place_zone">桌面放置 place_zone</option>
                    <option value="recess_target">凹槽 recess_target</option>
                    <option value="press_target">按钮 press_target</option>
                    <option value="grasp_point">抓取点 grasp_point</option>
                    <option value="waypoint">航点 waypoint</option>
                  </select>
                  <button
                    disabled={teachBusy}
                    onClick={() =>
                      void runTeachOp(
                        () => api.teachingLandmark({ action: "stage_approach" }),
                        "暂存双点预备位失败"
                      )
                    }
                    className="rounded bg-amber-600/30 border border-amber-500/40 px-2 py-1 text-amber-200 hover:bg-amber-600/50 disabled:opacity-40"
                    title="先在凹槽/按钮外侧安全点暂存双点预备位，再推进目标打点自动配对无碰撞进出"
                  >
                    记进出预备点
                  </button>
                  <button
                    disabled={teachBusy || !teachLandmarkName.trim()}
                    onClick={() =>
                      void runTeachOp(
                        () =>
                          api.teachingLandmark({
                            action: "mark",
                            name: teachLandmarkName.trim(),
                            kind: teachLandmarkKind,
                          }),
                        "空间打点失败",
                        () => setTeachLandmarkName("")
                      )
                    }
                    className="rounded bg-cyan-600 px-2.5 py-1 font-medium text-white hover:bg-cyan-500 disabled:opacity-40"
                  >
                    当前位置打点
                  </button>

                  <span className="mx-1 text-slate-700">|</span>
                  <span className="font-medium text-fuchsia-300">Tool 占位：</span>
                  <input
                    value={teachToolName}
                    onChange={(e) => setTeachToolName(e.target.value)}
                    placeholder="Tool名如 grasp_wrist_rgb"
                    className="w-28 rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-slate-100"
                  />
                  <input
                    value={teachToolTarget}
                    onChange={(e) => setTeachToolTarget(e.target.value)}
                    placeholder="target 参数（可选）"
                    className="w-24 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
                  />
                  {teachStatus.active_tool_block ? (
                    <button
                      disabled={teachBusy}
                      onClick={() =>
                        void runTeachOp(
                          () => api.teachingToolStep({ action: "end" }),
                          "结束 Tool 占位失败"
                        )
                      }
                      className="rounded bg-fuchsia-600 px-2.5 py-1 font-medium text-white hover:bg-fuchsia-500 disabled:opacity-40"
                    >
                      结束 Tool 占位（裁剪替换）
                    </button>
                  ) : (
                    <>
                      <button
                        disabled={teachBusy || !teachToolName.trim()}
                        onClick={() =>
                          void runTeachOp(
                            () =>
                              api.teachingToolStep({
                                action: "begin",
                                tool_name: teachToolName.trim(),
                                tool_params: teachToolTarget.trim() ? { target: teachToolTarget.trim() } : {},
                                label: teachToolTarget.trim()
                                  ? `调用 ${teachToolName.trim()} (${teachToolTarget.trim()})`
                                  : `调用 ${teachToolName.trim()}`,
                              }),
                            "开始 Tool 占位失败"
                          )
                        }
                        className="rounded bg-fuchsia-600/80 px-2.5 py-1 text-white hover:bg-fuchsia-500 disabled:opacity-40"
                        title="方式2：开始手拖占位区间，结束时自动裁掉手拖帧并替换为声明式 Tool 步骤"
                      >
                        开始 Tool 占位
                      </button>
                      {teachStatus.teach_mode === "waypoint" && (
                        <button
                          disabled={teachBusy || !teachToolName.trim()}
                          onClick={() =>
                            void runTeachOp(
                              () =>
                                api.teachingToolStep({
                                  action: "insert",
                                  tool_name: teachToolName.trim(),
                                  tool_params: teachToolTarget.trim() ? { target: teachToolTarget.trim() } : {},
                                  label: teachToolTarget.trim()
                                    ? `调用 ${teachToolName.trim()} (${teachToolTarget.trim()})`
                                    : `调用 ${teachToolName.trim()}`,
                                }),
                              "插入 Tool 步骤失败"
                            )
                          }
                          className="rounded bg-slate-800 px-2 py-1 text-fuchsia-200 hover:bg-slate-700 disabled:opacity-40"
                        >
                          直接插入 Tool
                        </button>
                      )}
                    </>
                  )}
                </div>
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-5">
          <div className="lg:col-span-2 space-y-3">
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 space-y-2">
              <div className="text-sm font-semibold text-slate-200">本地技能库 (builtin / custom / learned)</div>
              {docCatalog.map((d) => (
                <div
                  key={d.name}
                  onClick={() => void handleOpenDoc(d.name)}
                  className={`cursor-pointer rounded-lg border p-2.5 transition ${
                    selectedDoc?.name === d.name
                      ? "border-sky-500/50 bg-sky-500/10"
                      : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-semibold text-slate-100">{d.name}</span>
                    <div className="flex items-center gap-1">
                      {d.preferred && d.available !== false && (
                        <span
                          className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[9px] text-emerald-200"
                          title={`同能力族 (${d.capability_group || "default"}) 默认首选`}
                        >
                          默认首选
                        </span>
                      )}
                      {d.available === false && (
                        <span
                          className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[9px] text-amber-200"
                          title={d.unavailable_reason || "硬件不可用"}
                        >
                          硬件受限
                        </span>
                      )}
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-sky-300">
                        {d.origin} · {d.execution_type}
                      </span>
                    </div>
                  </div>
                  <div className="mt-1 text-[11px] text-slate-400">{d.description}</div>
                  {d.required_hardware && d.required_hardware.length > 0 && (
                    <div className="mt-1 flex flex-wrap gap-1">
                      {d.required_hardware.map((hw) => {
                        const isMissing = (d.missing_hardware || []).includes(hw);
                        return (
                          <span
                            key={hw}
                            className={`rounded px-1.5 py-0.5 font-mono text-[9px] ${
                              isMissing
                                ? "bg-rose-500/20 text-rose-300"
                                : "bg-slate-800 text-slate-400"
                            }`}
                          >
                            hw:{hw}
                          </span>
                        );
                      })}
                    </div>
                  )}
                </div>
              ))}
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 space-y-2">
              <div className="text-sm font-semibold text-slate-200">新建自定义 SKILL.md</div>
              <input
                value={newDocName}
                onChange={(e) => setNewDocName(e.target.value)}
                placeholder="技能名称，例如 desk-coffee-prep"
                className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
              />
              <input
                value={newDocDesc}
                onChange={(e) => setNewDocDesc(e.target.value)}
                placeholder="简要描述（注入 Context Builder Skill Catalog）"
                className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
              />
              <textarea
                rows={4}
                value={newDocBody}
                onChange={(e) => setNewDocBody(e.target.value)}
                className="w-full rounded border border-slate-700 bg-slate-950 p-2 font-mono text-[11px] text-slate-100"
              />
              <button
                onClick={() => void handleCreateDoc()}
                className="rounded-lg bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-500"
              >
                保存自定义 SKILL.md
              </button>
            </div>
          </div>

          <div className="lg:col-span-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
            {!selectedDoc ? (
              <div className="text-slate-400">点击左侧技能查看完整 SKILL.md 指导正文与可选 workflow.json。</div>
            ) : (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-sm font-bold text-slate-100">{selectedDoc.name}</div>
                    <div className="font-mono text-[10px] text-slate-400">
                      v{selectedDoc.version} · {selectedDoc.origin} · {selectedDoc.execution_type}
                    </div>
                  </div>
                  <div className="flex gap-2">
                    {selectedDoc.has_workflow && (
                      <button
                        onClick={async () => {
                          const r = await api.runSkillDocWorkflow(selectedDoc.name, {}, false);
                          setBanner({
                            kind: r.ok ? "ok" : "err",
                            text: `工作流提交结果：${String(r.message || r.status)}`,
                          });
                        }}
                        className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1 text-[11px] font-medium text-white hover:bg-emerald-500"
                      >
                        <Play className="h-3 w-3" /> 提交 workflow.json
                      </button>
                    )}
                    {selectedDoc.editable && (
                      <button
                        onClick={async () => {
                          await api.deleteSkillDoc(selectedDoc.name);
                          setSelectedDoc(null);
                          await loadToolsAndDocs();
                        }}
                        className="inline-flex items-center gap-1 rounded-lg bg-rose-600/20 px-2.5 py-1 text-[11px] text-rose-300 hover:bg-rose-600/40"
                      >
                        <Trash2 className="h-3 w-3" /> 删除
                      </button>
                    )}
                  </div>
                </div>
                <pre className="max-h-72 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-[11px] text-slate-200 whitespace-pre-wrap">
                  {selectedDoc.body}
                </pre>
                {selectedDoc.trajectory_summary && (
                  <div className="rounded-lg border border-indigo-500/30 bg-indigo-950/15 p-3 space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                      <span className="font-semibold text-indigo-200">
                        L2 视觉锚定与技能优化工作台（{selectedDoc.trajectory_summary.segments?.length || 0} 段 ·{" "}
                        {selectedDoc.trajectory_summary.total_duration_sec ?? 0}s）
                      </span>
                      <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
                        <span
                          className={`rounded border px-1.5 py-0.5 ${
                            selectedDoc.trajectory_summary.visual_alignment_mode &&
                            selectedDoc.trajectory_summary.visual_alignment_mode !== "off"
                              ? "border-violet-500/40 bg-violet-500/15 text-violet-200"
                              : "border-slate-700 bg-slate-900 text-slate-400"
                          }`}
                        >
                          视觉对准: {selectedDoc.trajectory_summary.visual_alignment_mode || "off"}
                        </span>
                        <span className="text-slate-400">
                          mode={selectedDoc.trajectory_summary.recorded_mode || "unknown"} · build=
                          {selectedDoc.trajectory_summary.arm_build || "sim"}
                        </span>
                      </div>
                    </div>

                    {/* Quick Optimization & Rollback Toolbar */}
                    <div className="flex flex-wrap items-center gap-2 border-y border-indigo-500/20 py-2">
                      <button
                        disabled={optBusy}
                        onClick={async () => {
                          setOptBusy(true);
                          try {
                            const r = await api.optimizeLearnedSkill(selectedDoc.name, {
                              mode: "simplify_transit",
                              drop_short_waits_sec: 2.2,
                            });
                            setBanner({ kind: "ok", text: r.message });
                            await handleOpenDoc(selectedDoc.name);
                            await loadToolsAndDocs();
                          } catch (err) {
                            setBanner({ kind: "err", text: `轨迹净化失败：${String(err)}` });
                          } finally {
                            setOptBusy(false);
                          }
                        }}
                        className="rounded-lg bg-indigo-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-indigo-500 disabled:opacity-40"
                        title="仅对自由转移段执行 RDP 保形化简 + Minimum-Jerk 平滑，并清理短犹豫停顿，保留精细抓取段"
                      >
                        一键净化平滑轨迹
                      </button>
                      <button
                        disabled={optBusy}
                        onClick={async () => {
                          const nextMode =
                            selectedDoc.trajectory_summary?.visual_alignment_mode === "off" ? "auto" : "off";
                          setOptBusy(true);
                          try {
                            const r = await api.refineLearnedSkill(selectedDoc.name, {
                              visual_alignment_mode: nextMode,
                            });
                            setBanner({ kind: "ok", text: r.message });
                            await handleOpenDoc(selectedDoc.name);
                            await loadToolsAndDocs();
                          } catch (err) {
                            setBanner({ kind: "err", text: `切换视觉模式失败：${String(err)}` });
                          } finally {
                            setOptBusy(false);
                          }
                        }}
                        className="rounded-lg bg-slate-800 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                      >
                        {selectedDoc.trajectory_summary.visual_alignment_mode === "off"
                          ? "开启 L2 视觉对准"
                          : "切回纯 L1（关视觉）"}
                      </button>
                      {(selectedDoc.trajectory_summary.refinement_history?.length || 0) > 0 && (
                        <button
                          disabled={optBusy}
                          onClick={async () => {
                            setOptBusy(true);
                            try {
                              const r = await api.rollbackLearnedSkill(selectedDoc.name);
                              setBanner({ kind: "ok", text: r.message });
                              await handleOpenDoc(selectedDoc.name);
                              await loadToolsAndDocs();
                            } catch (err) {
                              setBanner({ kind: "err", text: `撤销优化失败：${String(err)}` });
                            } finally {
                              setOptBusy(false);
                            }
                          }}
                          className="rounded-lg bg-amber-600/20 px-2.5 py-1 text-[11px] text-amber-200 hover:bg-amber-600/35 disabled:opacity-40"
                        >
                          撤销上次优化 ({selectedDoc.trajectory_summary.refinement_history?.length})
                        </button>
                      )}
                    </div>

                    {/* Segments List with Single-Segment Re-Teach & Delete Wait */}
                    {selectedDoc.trajectory_summary.segments && selectedDoc.trajectory_summary.segments.length > 0 && (
                      <div className="space-y-1">
                        {selectedDoc.trajectory_summary.segments.map((seg, idx) => (
                          <div
                            key={seg.segment_id || idx}
                            className="flex flex-wrap items-center justify-between gap-1.5 rounded border border-slate-800 bg-slate-950/70 px-2 py-1 text-[10px] text-slate-200"
                          >
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-mono text-slate-400">#{idx + 1}</span>
                              <span className="rounded bg-slate-800 px-1 py-0.5 font-mono text-[9px] text-sky-300">
                                {seg.kind === "motion" ? seg.segment_role || "transit" : seg.kind}
                              </span>
                              <span className="font-medium">{seg.title}</span>
                              {seg.duration_sec !== undefined && (
                                <span className="text-slate-400">{seg.duration_sec}s</span>
                              )}
                              {seg.anchor_id && (
                                <span className="rounded bg-violet-500/20 px-1 py-0.5 text-[9px] text-violet-200">
                                  锚点 {seg.anchor_id}
                                </span>
                              )}
                              {seg.speed_scale_override && (
                                <span className="rounded bg-sky-500/15 px-1 py-0.5 text-[9px] text-sky-200">
                                  {seg.speed_scale_override}x
                                </span>
                              )}
                              {seg.cartesian_bias_m &&
                                seg.cartesian_bias_m.some((v) => Math.abs(v) > 1e-4) && (
                                  <span className="rounded bg-emerald-500/15 px-1 py-0.5 font-mono text-[9px] text-emerald-200">
                                    Δ[
                                    {seg.cartesian_bias_m.map((v) => `${(v * 100).toFixed(1)}`).join(",")}
                                    ]cm
                                  </span>
                                )}
                            </div>
                            <div className="flex items-center gap-1">
                              {seg.kind === "motion" && (
                                <>
                                  <button
                                    disabled={optBusy}
                                    onClick={() => setRefineSegId(seg.segment_id)}
                                    className="rounded bg-slate-800 px-1.5 py-0.5 text-[9px] text-slate-300 hover:bg-slate-700"
                                  >
                                    选中微调
                                  </button>
                                  <button
                                    disabled={teachBusy || Boolean(teachStatus?.active)}
                                    onClick={() =>
                                      void runTeachOp(
                                        () => api.teachingReteachSegment(selectedDoc.name, seg.segment_id),
                                        "启动单段重教失败"
                                      )
                                    }
                                    className="rounded bg-indigo-600/30 px-1.5 py-0.5 text-[9px] text-indigo-200 hover:bg-indigo-600/50 disabled:opacity-40"
                                    title="安全移至该段起点锁稳，待手扶确认后仅重教这一段"
                                  >
                                    重教此段
                                  </button>
                                </>
                              )}
                              {seg.kind === "wait" && (
                                <button
                                  disabled={optBusy}
                                  onClick={async () => {
                                    setOptBusy(true);
                                    try {
                                      const r = await api.refineLearnedSkill(selectedDoc.name, {
                                        delete_segment_id: seg.segment_id,
                                      });
                                      setBanner({ kind: "ok", text: r.message });
                                      await handleOpenDoc(selectedDoc.name);
                                      await loadToolsAndDocs();
                                    } catch (err) {
                                      setBanner({ kind: "err", text: `删除等待段失败：${String(err)}` });
                                    } finally {
                                      setOptBusy(false);
                                    }
                                  }}
                                  className="rounded bg-rose-500/20 px-1.5 py-0.5 text-[9px] text-rose-300 hover:bg-rose-500/35"
                                >
                                  删此停顿
                                </button>
                              )}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Incremental Refinement Form (XYZ cm / Yaw / Speed / Trigger) */}
                    <div className="rounded border border-slate-800 bg-slate-950/60 p-2 space-y-1.5 text-[10px]">
                      <div className="text-slate-300 font-medium">
                        增量微调（免重录，目标段：{refineSegId || "全部运动段"}）
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <label className="text-slate-400">
                          ΔX(cm)
                          <input
                            type="number"
                            step="0.5"
                            value={refineDxCm}
                            onChange={(e) => setRefineDxCm(e.target.value)}
                            className="ml-1 w-14 rounded border border-slate-700 bg-slate-900 px-1 py-0.5 text-slate-100"
                          />
                        </label>
                        <label className="text-slate-400">
                          ΔY(cm)
                          <input
                            type="number"
                            step="0.5"
                            value={refineDyCm}
                            onChange={(e) => setRefineDyCm(e.target.value)}
                            className="ml-1 w-14 rounded border border-slate-700 bg-slate-900 px-1 py-0.5 text-slate-100"
                          />
                        </label>
                        <label className="text-slate-400">
                          ΔZ(cm)
                          <input
                            type="number"
                            step="0.5"
                            value={refineDzCm}
                            onChange={(e) => setRefineDzCm(e.target.value)}
                            className="ml-1 w-14 rounded border border-slate-700 bg-slate-900 px-1 py-0.5 text-slate-100"
                          />
                        </label>
                        <label className="text-slate-400">
                          偏航(°)
                          <input
                            type="number"
                            step="1"
                            value={refineYawDeg}
                            onChange={(e) => setRefineYawDeg(e.target.value)}
                            className="ml-1 w-12 rounded border border-slate-700 bg-slate-900 px-1 py-0.5 text-slate-100"
                          />
                        </label>
                        <label className="text-slate-400">
                          速度
                          <input
                            type="number"
                            step="0.05"
                            min="0.1"
                            max="1.0"
                            placeholder="如 0.5"
                            value={refineSpeed}
                            onChange={(e) => setRefineSpeed(e.target.value)}
                            className="ml-1 w-14 rounded border border-slate-700 bg-slate-900 px-1 py-0.5 text-slate-100"
                          />
                        </label>
                        <input
                          value={refineTrigger}
                          onChange={(e) => setRefineTrigger(e.target.value)}
                          placeholder="新增触发语（可选）"
                          className="w-28 rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-slate-100"
                        />
                        <button
                          disabled={optBusy}
                          onClick={async () => {
                            const dx = (Number(refineDxCm) || 0) / 100;
                            const dy = (Number(refineDyCm) || 0) / 100;
                            const dz = (Number(refineDzCm) || 0) / 100;
                            const yaw = Number(refineYawDeg) || 0;
                            const spd = refineSpeed.trim() ? Number(refineSpeed) : null;
                            const payload: Parameters<typeof api.refineLearnedSkill>[1] = {
                              segment_target: refineSegId || null,
                            };
                            if (Math.abs(dx) > 1e-5 || Math.abs(dy) > 1e-5 || Math.abs(dz) > 1e-5) {
                              payload.offset_xyz_m = [dx, dy, dz];
                            }
                            if (Math.abs(yaw) > 1e-3) {
                              payload.offset_yaw_deg = yaw;
                            }
                            if (spd !== null && !Number.isNaN(spd)) {
                              if (refineSegId) payload.segment_speed_scale = spd;
                              else payload.default_speed_scale = spd;
                            }
                            if (refineTrigger.trim()) {
                              payload.add_trigger_phrases = [refineTrigger.trim()];
                            }
                            setOptBusy(true);
                            try {
                              const r = await api.refineLearnedSkill(selectedDoc.name, payload);
                              setBanner({ kind: "ok", text: r.message });
                              setRefineDxCm("0");
                              setRefineDyCm("0");
                              setRefineDzCm("0");
                              setRefineYawDeg("0");
                              setRefineSpeed("");
                              setRefineTrigger("");
                              await handleOpenDoc(selectedDoc.name);
                              await loadToolsAndDocs();
                            } catch (err) {
                              setBanner({ kind: "err", text: `保存微调失败：${String(err)}` });
                            } finally {
                              setOptBusy(false);
                            }
                          }}
                          className="rounded bg-emerald-600 px-2 py-0.5 font-medium text-white hover:bg-emerald-500 disabled:opacity-40"
                        >
                          应用微调
                        </button>
                      </div>
                    </div>

                    {/* Keyframes Gallery with L2 Visual Anchor Badges */}
                    {selectedDoc.trajectory_summary.keyframes &&
                      selectedDoc.trajectory_summary.keyframes.some((k) => Boolean(k.image_url)) && (
                        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 pt-1">
                          {selectedDoc.trajectory_summary.keyframes
                            .filter((k) => Boolean(k.image_url))
                            .map((kf) => (
                              <div
                                key={kf.keyframe_id}
                                className={`rounded border bg-slate-950 p-1 ${
                                  kf.visual_anchor ? "border-violet-500/60" : "border-slate-800"
                                }`}
                              >
                                <img
                                  src={kf.image_url || ""}
                                  alt={kf.label || kf.trigger}
                                  className="h-20 w-full rounded object-cover"
                                />
                                <div className="mt-1 truncate text-[10px] text-slate-300">
                                  {kf.label || kf.trigger} ({kf.t_sec}s)
                                </div>
                                {kf.visual_anchor && (
                                  <div className="mt-0.5 truncate text-[9px] text-violet-300">
                                    L2 锚点 · {kf.visual_anchor.target_label || kf.visual_anchor.role || "anchor"} (
                                    {kf.visual_anchor.anchor_quality || "med"})
                                  </div>
                                )}
                              </div>
                            ))}
                        </div>
                      )}
                  </div>
                )}
                {/* Skill-Scoped Spatial Landmarks (`<skill_dir>/landmarks.json`) */}
                {(selectedDoc.editable || (selectedDoc.landmarks && selectedDoc.landmarks.length > 0)) && (
                  <div className="rounded-lg border border-cyan-500/30 bg-cyan-950/15 p-3 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                      <span className="font-semibold text-cyan-200">
                        技能空间地标（landmarks.json · {selectedDoc.landmarks?.length || 0} 个 · 归属本技能独立隔离）
                      </span>
                    </div>
                    {selectedDoc.landmarks && selectedDoc.landmarks.length > 0 ? (
                      <div className="space-y-1">
                        {selectedDoc.landmarks.map((lm) => {
                          const xyz = lm.ee_xyz_m || [
                            lm.ee_pose_base_link?.x ?? 0,
                            lm.ee_pose_base_link?.y ?? 0,
                            lm.ee_pose_base_link?.z ?? 0,
                          ];
                          const hasApp = Boolean(
                            lm.has_approach_joints || (lm.approach_joints_rad && lm.approach_joints_rad.length > 0)
                          );
                          return (
                            <div
                              key={lm.landmark_id}
                              className="flex flex-wrap items-center justify-between gap-1.5 rounded border border-slate-800 bg-slate-950/75 px-2.5 py-1.5 text-[10px]"
                            >
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span className="font-semibold text-slate-100">{lm.name}</span>
                                <span className="font-mono text-cyan-300">({lm.landmark_id})</span>
                                <span className="rounded bg-slate-800 px-1 py-0.5 font-mono text-[9px] text-slate-300">
                                  {lm.kind}
                                </span>
                                <span className="font-mono text-slate-400">
                                  ({xyz.map((v) => Number(v).toFixed(3)).join(", ")})m
                                </span>
                                {hasApp && (
                                  <span className="rounded bg-emerald-500/20 px-1 py-0.5 text-[9px] text-emerald-200">
                                    已录双点预备位
                                  </span>
                                )}
                                {lm.recorded_mode && (
                                  <span className="rounded bg-slate-800/80 px-1 py-0.5 font-mono text-[9px] text-slate-400">
                                    {lm.recorded_mode}/{lm.arm_build || "sim"}
                                  </span>
                                )}
                              </div>
                              <div className="flex items-center gap-1">
                                <button
                                  disabled={lmBusy}
                                  onClick={async () => {
                                    setLmBusy(true);
                                    try {
                                      const r = await api.gotoSkillLandmark(selectedDoc.name, lm.landmark_id, {
                                        landmark_phase: "approach_then_target",
                                        wait: true,
                                      });
                                      setBanner({
                                        kind: r.ok ? "ok" : "err",
                                        text: r.message || (r.ok ? `已前往地标「${lm.name}」。` : "前往地标失败。"),
                                      });
                                    } catch (err) {
                                      setBanner({ kind: "err", text: `前往地标失败：${String(err)}` });
                                    } finally {
                                      setLmBusy(false);
                                    }
                                  }}
                                  className="rounded bg-emerald-600/30 px-1.5 py-0.5 text-[9px] text-emerald-200 hover:bg-emerald-600/50 disabled:opacity-40"
                                >
                                  前往测试
                                </button>
                                {selectedDoc.editable && (
                                  <>
                                    <button
                                      disabled={lmBusy}
                                      onClick={async () => {
                                        setLmBusy(true);
                                        try {
                                          await api.setSkillLandmarkApproach(selectedDoc.name, lm.landmark_id);
                                          setBanner({ kind: "ok", text: `已将当前位姿设为「${lm.name}」双点预备位。` });
                                          await handleOpenDoc(selectedDoc.name);
                                        } catch (err) {
                                          setBanner({ kind: "err", text: `设置预备位失败：${String(err)}` });
                                        } finally {
                                          setLmBusy(false);
                                        }
                                      }}
                                      className="rounded bg-amber-600/25 px-1.5 py-0.5 text-[9px] text-amber-200 hover:bg-amber-600/45 disabled:opacity-40"
                                    >
                                      设当前位为预备位
                                    </button>
                                    <button
                                      disabled={lmBusy}
                                      onClick={async () => {
                                        setLmBusy(true);
                                        try {
                                          await api.deleteSkillLandmark(selectedDoc.name, lm.landmark_id);
                                          setBanner({ kind: "ok", text: `已删除地标「${lm.name}」。` });
                                          await handleOpenDoc(selectedDoc.name);
                                          await loadToolsAndDocs();
                                        } catch (err) {
                                          setBanner({ kind: "err", text: `删除地标失败：${String(err)}` });
                                        } finally {
                                          setLmBusy(false);
                                        }
                                      }}
                                      className="rounded bg-rose-600/20 px-1.5 py-0.5 text-[9px] text-rose-300 hover:bg-rose-600/40 disabled:opacity-40"
                                    >
                                      删除
                                    </button>
                                  </>
                                )}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    ) : (
                      <div className="text-[10px] text-slate-400">
                        本技能暂无空间地标；可在拖拽或常规姿态下直接补打至本技能目录。
                      </div>
                    )}
                    {selectedDoc.editable && (
                      <div className="flex flex-wrap items-center gap-1.5 pt-1 text-[10px]">
                        <input
                          value={skillLmName}
                          onChange={(e) => setSkillLmName(e.target.value)}
                          placeholder="补打/覆盖地标名（如：美式按钮）"
                          className="w-40 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-slate-100"
                        />
                        <select
                          value={skillLmKind}
                          onChange={(e) =>
                            setSkillLmKind(
                              e.target.value as
                                | "pose"
                                | "place_zone"
                                | "recess_target"
                                | "press_target"
                                | "grasp_point"
                                | "waypoint"
                            )
                          }
                          className="rounded border border-slate-700 bg-slate-950 px-1.5 py-1 text-slate-200"
                        >
                          <option value="pose">pose</option>
                          <option value="place_zone">place_zone</option>
                          <option value="recess_target">recess_target</option>
                          <option value="press_target">press_target</option>
                          <option value="grasp_point">grasp_point</option>
                          <option value="waypoint">waypoint</option>
                        </select>
                        <button
                          disabled={lmBusy || !skillLmName.trim()}
                          onClick={async () => {
                            setLmBusy(true);
                            try {
                              await api.markSkillLandmark(selectedDoc.name, {
                                name: skillLmName.trim(),
                                kind: skillLmKind,
                              });
                              setSkillLmName("");
                              setBanner({ kind: "ok", text: "已记录空间地标至本技能 landmarks.json。" });
                              await handleOpenDoc(selectedDoc.name);
                              await loadToolsAndDocs();
                            } catch (err) {
                              setBanner({ kind: "err", text: `补打地标失败：${String(err)}` });
                            } finally {
                              setLmBusy(false);
                            }
                          }}
                          className="rounded bg-cyan-600/80 px-2.5 py-1 text-white hover:bg-cyan-500 disabled:opacity-40"
                        >
                          当前位姿补打地标
                        </button>
                      </div>
                    )}
                  </div>
                )}

                {selectedDoc.workflow && (
                  <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                      <span className="font-semibold text-sky-300">
                        混合工作流 DAG 步骤链（
                        {Array.isArray((selectedDoc.workflow as { steps?: unknown[] }).steps)
                          ? ((selectedDoc.workflow as { steps?: unknown[] }).steps || []).length
                          : 0}{" "}
                        步）
                      </span>
                      {selectedDoc.pending_tools && selectedDoc.pending_tools.length > 0 && (
                        <span className="rounded bg-amber-500/20 border border-amber-500/40 px-1.5 py-0.5 text-[10px] text-amber-200">
                          待实装 Tool：{selectedDoc.pending_tools.join(", ")}
                        </span>
                      )}
                    </div>
                    {Array.isArray((selectedDoc.workflow as { steps?: unknown[] }).steps) && (
                      <div className="space-y-1">
                        {(
                          (selectedDoc.workflow as {
                            steps: Array<{
                              step_id?: string;
                              title?: string;
                              skill_id?: string;
                              tool?: string;
                              params?: Record<string, unknown>;
                            }>;
                          }).steps || []
                        ).map((st, idx) => {
                          const sid = String(st.skill_id || st.tool || "");
                          const isPending = Boolean(selectedDoc.pending_tools?.includes(sid));
                          const isGotoLm =
                            (sid === "arm.control" || sid === "arm_control") &&
                            st.params?.action === "goto_landmark";
                          const isReplay = sid === "learned.replay" || sid === "replay_learned_skill";
                          const isWait = sid === "timing.wait" || sid === "wait_for";
                          const isGrip = sid === "gripper.control" || sid === "gripper_control";
                          const badge = isGotoLm
                            ? { label: "前往地标", cls: "bg-cyan-500/20 text-cyan-200" }
                            : isReplay
                              ? { label: "轨迹分片", cls: "bg-indigo-500/20 text-indigo-200" }
                              : isWait
                                ? { label: "等待", cls: "bg-amber-500/20 text-amber-200" }
                                : isGrip
                                  ? { label: "夹爪", cls: "bg-emerald-500/20 text-emerald-200" }
                                  : { label: "Tool调用", cls: "bg-fuchsia-500/20 text-fuchsia-200" };
                          return (
                            <div
                              key={st.step_id || idx}
                              className="flex flex-wrap items-center justify-between gap-1.5 rounded border border-slate-800/80 bg-slate-900/70 px-2 py-1 text-[10px]"
                            >
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span className="font-mono text-slate-500">#{idx + 1}</span>
                                <span className={`rounded px-1.5 py-0.5 text-[9px] font-medium ${badge.cls}`}>
                                  {badge.label}
                                </span>
                                <span className="font-medium text-slate-100">{st.title || st.step_id}</span>
                                <span className="font-mono text-slate-400">({sid})</span>
                                {isPending && (
                                  <span className="rounded bg-amber-500/25 px-1 py-0.5 text-[9px] text-amber-200">
                                    待实装 Tool
                                  </span>
                                )}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}
                    <details className="pt-1">
                      <summary className="cursor-pointer text-[10px] text-slate-400">展开原始 workflow.json</summary>
                      <pre className="mt-2 max-h-56 overflow-auto font-mono text-[10px] text-slate-400">
                        {JSON.stringify(selectedDoc.workflow, null, 2)}
                      </pre>
                    </details>
                  </div>
                )}
              </>
            )}
          </div>
        </div>
        </div>
      )}

      {/* TAB 1: Installed Skills */}
      {subTab === "installed" && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-5">
          <div className="lg:col-span-3 space-y-2">
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 overflow-hidden">
              <table className="w-full text-left">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="p-3">技能 ID / 名称</th>
                    <th className="p-3">实现形态 / 来源</th>
                    <th className="p-3">安全 / 副作用</th>
                    <th className="p-3 text-right">操作</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {skills.map((s) => {
                    const modeMeta = MODE_LABELS[s.implementation_mode] || MODE_LABELS.mock;
                    return (
                      <tr
                        key={s.skill_id}
                        onClick={() => handleSelect(s)}
                        className={`cursor-pointer hover:bg-slate-800/40 ${
                          selected?.skill_id === s.skill_id ? "bg-sky-500/10" : ""
                        }`}
                      >
                        <td className="p-3">
                          <div className="font-medium text-slate-100">{s.name}</div>
                          <div className="font-mono text-[11px] text-slate-400">
                            {s.skill_id} · v{s.version} · 调用 {s.runtime.dispatch_count} 次
                          </div>
                        </td>
                        <td className="p-3 space-y-1">
                          <div>
                            <span
                              className={`inline-flex items-center rounded border px-1.5 py-0.5 text-[10px] font-medium ${modeMeta.style}`}
                            >
                              {modeMeta.label}
                            </span>
                          </div>
                          <div className="text-[11px] text-slate-400">
                            {ORIGIN_LABELS[s.origin] || s.origin}
                            {s.overrides_builtin && (
                              <span className="ml-1 text-sky-400">(已覆盖内置)</span>
                            )}
                          </div>
                        </td>
                        <td className="p-3 space-y-1">
                          <div>
                            <StatusBadge value={s.safety_level} />
                          </div>
                          <div className="text-[11px] text-slate-400">{s.side_effect_level}</div>
                        </td>
                        <td className="p-3 text-right">
                          <div className="inline-flex items-center gap-1.5">
                            <button
                              onClick={async (e) => {
                                e.stopPropagation();
                                await api.toggleSkill(s.skill_id, !s.enabled);
                                await loadSkills();
                              }}
                              className={`rounded px-2 py-1 font-medium ${
                                s.enabled
                                  ? "bg-emerald-500/20 text-emerald-300 hover:bg-emerald-500/30"
                                  : "bg-slate-800 text-slate-400 hover:bg-slate-700"
                              }`}
                            >
                              {s.enabled ? "已启用" : "已禁用"}
                            </button>
                            {s.removable && (
                              <button
                                title="卸载此技能"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  void handleUninstall(s);
                                }}
                                className="rounded bg-rose-500/15 p-1.5 text-rose-300 hover:bg-rose-500/30"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Right Detail & Safe Test Runner */}
          <div className="lg:col-span-2 space-y-4">
            {selected ? (
              <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-100">{selected.name}</h3>
                    <div className="text-[11px] text-slate-400">
                      作者: {selected.author} · 传输: {selected.transport}
                    </div>
                  </div>
                  <span
                    className={`rounded border px-2 py-0.5 text-[10px] font-medium ${
                      (MODE_LABELS[selected.implementation_mode] || MODE_LABELS.mock).style
                    }`}
                  >
                    {(MODE_LABELS[selected.implementation_mode] || MODE_LABELS.mock).label}
                  </span>
                </div>

                <p className="text-slate-300">{selected.description}</p>

                {selected.trigger_keywords.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1">
                    <span className="text-slate-400">自然语言触发词:</span>
                    {selected.trigger_keywords.map((kw) => (
                      <span
                        key={kw}
                        className="rounded bg-violet-500/15 px-1.5 py-0.5 text-[11px] text-violet-300"
                      >
                        {kw}
                      </span>
                    ))}
                  </div>
                )}

                <div className="flex flex-wrap gap-1.5">
                  {selected.required_resources.map((r) => (
                    <span
                      key={r}
                      className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-sky-300"
                    >
                      锁: {r}
                    </span>
                  ))}
                  <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                    超时: {selected.timeout_sec}s
                  </span>
                </div>

                {selected.removable && (
                  <div className="flex flex-wrap gap-2 border-t border-slate-800 pt-2.5">
                    <a
                      href={`/api/v1/skills/${encodeURIComponent(selected.skill_id)}/export`}
                      className="inline-flex items-center gap-1 rounded bg-slate-800 px-2.5 py-1 text-slate-200 hover:bg-slate-700"
                    >
                      <Download className="h-3.5 w-3.5" /> 导出 .zip
                    </a>
                    <button
                      onClick={() => void handlePublish(selected)}
                      className="inline-flex items-center gap-1 rounded bg-slate-800 px-2.5 py-1 text-sky-300 hover:bg-slate-700"
                    >
                      <CloudUpload className="h-3.5 w-3.5" /> 上传至服务器
                    </button>
                    <button
                      onClick={() => void handleUninstall(selected)}
                      className="inline-flex items-center gap-1 rounded bg-rose-500/15 px-2.5 py-1 text-rose-300 hover:bg-rose-500/30"
                    >
                      <Trash2 className="h-3.5 w-3.5" /> 卸载技能
                    </button>
                  </div>
                )}

                <div className="space-y-1.5 border-t border-slate-800 pt-2.5">
                  <div className="text-slate-400">独立测试参数 (JSON，自动经过安全状态门控)</div>
                  <textarea
                    rows={4}
                    value={paramsText}
                    onChange={(e) => setParamsText(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2 font-mono text-slate-200"
                  />
                  <button
                    onClick={handleTest}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-500"
                  >
                    <Play className="h-3.5 w-3.5" /> 安全门控下独立运行测试
                  </button>
                </div>

                {testOutput && (
                  <pre className="max-h-48 overflow-auto rounded-lg bg-slate-950 p-2.5 font-mono text-[11px] text-slate-200">
                    {JSON.stringify(testOutput, null, 2)}
                  </pre>
                )}

                <details className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
                  <summary className="cursor-pointer text-slate-300">查看 Input / Output Schema</summary>
                  <pre className="mt-2 max-h-44 overflow-auto font-mono text-[10px] text-slate-400">
                    {JSON.stringify(
                      { input: selected.input_schema, output: selected.output_schema },
                      null,
                      2
                    )}
                  </pre>
                </details>
              </div>
            ) : (
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-slate-400">
                请选择左侧技能查看详情。
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 2: Upload & Install .zip Skill Package */}
      {subTab === "upload" && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-5">
            <h3 className="text-sm font-semibold">通过 Web 上传安装新技能 (.zip)</h3>
            <p className="text-slate-400">
              上传包含 <code className="text-sky-300">skill.yaml</code> 与{" "}
              <code className="text-sky-300">skill.py</code> 的标准技能包。后端自动执行 Zip-Slip
              检查、AST 安全审计（禁止绕过 MotionGuard 或篡改安全状态）并热加载，无需重启服务。
            </p>

            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                const file = e.dataTransfer.files?.[0] || null;
                void handleUploadFile(file);
              }}
              className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-950/60 p-8 text-center hover:border-sky-500/60"
            >
              <Upload className="h-8 w-8 text-sky-400 mb-2" />
              <div className="text-sm font-medium text-slate-200">
                拖拽技能包 `.zip` 到此处，或点击下方按钮选择文件
              </div>
              <div className="mt-1 text-[11px] text-slate-400">
                可直接试传仓库内置示例包：examples/skill_hub/packages/*.zip
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept=".zip"
                className="hidden"
                onChange={(e) => void handleUploadFile(e.target.files?.[0] || null)}
              />
              <button
                disabled={uploading}
                onClick={() => fileInputRef.current?.click()}
                className="mt-4 rounded-lg bg-sky-600 px-4 py-2 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
              >
                {uploading ? "正在校验并热安装..." : "选择 .zip 技能包并安装"}
              </button>
            </div>

            <label className="flex items-center gap-2 text-slate-300">
              <input
                type="checkbox"
                checked={allowOverride}
                onChange={(e) => setAllowOverride(e.target.checked)}
              />
              允许覆盖同 ID 的已有技能（若覆盖内置模拟技能，卸载后将自动恢复原内置版本）
            </label>
          </div>

          <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-5">
            <h3 className="text-sm font-semibold">使用 AI Agent 快速开发你的机械臂技能</h3>
            <p className="text-slate-400">
              仓库已内置标准 Agent Skill（
              <code className="text-emerald-300">.agents/skills/develop-rebot-skill/SKILL.md</code>
              ）与脚手架工具。把本仓库交给任意 AI 编程 Agent，直接描述想要的新动作即可自动生成、安全校验并打包：
            </p>
            <pre className="overflow-auto rounded-lg bg-slate-950 p-3 font-mono text-[11px] text-sky-300">
{`# 1. 创建技能骨架
uv run rebot-agent skill init community.desk_tap \\
  --name "轻敲桌面提醒" --keywords "敲桌子,敲两下,提醒"

# 2. 本地 AST 安全审计 + Schema 校验
uv run rebot-agent skill validate my_skills/community_desk_tap

# 3. 打包成 .zip（然后在本页面上传，或发布到服务器）
uv run rebot-agent skill pack my_skills/community_desk_tap`}
            </pre>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-slate-300">
              安装成功后无需重启，切换到左侧 <strong>「交互调试」</strong>{" "}
              页面，直接说出技能的 <code>trigger_keywords</code> 或名称即可丝滑触发执行！
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: Remote Skill Server (Skill Hub) */}
      {subTab === "hub" && (
        <div className="space-y-4">
          <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold">远端技能服务器配置 (Skill Hub)</h3>
                <p className="text-[11px] text-slate-400">
                  支持任意符合开放协议（docs/skill_registry_protocol.md）的 HTTP(S) 服务器或本地
                  index.json 商店目录。下载时自动校验 SHA-256 与 AST 安全策略。
                </p>
              </div>
              <button
                onClick={loadCatalog}
                className="inline-flex items-center gap-1 rounded bg-slate-800 px-3 py-1.5 text-slate-200 hover:bg-slate-700"
              >
                <RefreshCw className="h-3.5 w-3.5" /> 刷新目录
              </button>
            </div>
            <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
              <input
                placeholder="技能目录地址 (index.json 或 https://.../index.json)"
                value={regCfg.registry_url}
                onChange={(e) => setRegCfg({ ...regCfg, registry_url: e.target.value })}
                className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono"
              />
              <input
                placeholder="技能上传发布接口 (预留，如 https://.../api/v1/skills/publish)"
                value={regCfg.publish_url}
                onChange={(e) => setRegCfg({ ...regCfg, publish_url: e.target.value })}
                className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono"
              />
              <div className="flex gap-2">
                <input
                  type="password"
                  placeholder={
                    regCfg.has_token ? `Token 已配置 (${regCfg.token_masked})` : "服务器 Token (可选)"
                  }
                  value={apiTokenInput}
                  onChange={(e) => setApiTokenInput(e.target.value)}
                  className="flex-1 rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5"
                />
                <button
                  onClick={handleSaveHubConfig}
                  className="rounded-lg bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-500"
                >
                  保存
                </button>
              </div>
            </div>
          </div>

          <div className="space-y-2">
            <div className="flex items-center justify-between text-slate-400">
              <span>
                当前商店：<strong className="text-slate-200">{catalogMeta.name}</strong> (
                {catalogMeta.sourceType || "unconfigured"})
              </span>
              {catalogMeta.message && <span className="text-amber-300">{catalogMeta.message}</span>}
            </div>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {catalog.map((item) => {
                const modeMeta = MODE_LABELS[item.implementation_mode] || MODE_LABELS.mock;
                return (
                  <div
                    key={item.skill_id}
                    className="flex flex-col justify-between space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4"
                  >
                    <div className="space-y-2">
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <div className="text-sm font-semibold text-slate-100">{item.name}</div>
                          <div className="font-mono text-[11px] text-slate-400">
                            {item.skill_id} · v{item.version} · by {item.author}
                          </div>
                        </div>
                        <span
                          className={`rounded border px-2 py-0.5 text-[10px] font-medium ${modeMeta.style}`}
                        >
                          {modeMeta.label}
                        </span>
                      </div>
                      <p className="text-slate-300">{item.description}</p>
                      <div className="flex flex-wrap gap-1">
                        {item.trigger_keywords.map((kw) => (
                          <span
                            key={kw}
                            className="rounded bg-violet-500/15 px-1.5 py-0.5 text-[10px] text-violet-300"
                          >
                            触发词: {kw}
                          </span>
                        ))}
                        {item.supported_models.map((m) => (
                          <span
                            key={m}
                            className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300"
                          >
                            {m}
                          </span>
                        ))}
                      </div>
                      {item.sha256 && (
                        <div className="font-mono text-[10px] text-slate-500">
                          SHA-256: {item.sha256.slice(0, 20)}...
                        </div>
                      )}
                    </div>

                    <div className="flex items-center justify-between border-t border-slate-800 pt-2.5">
                      <StatusBadge value={item.safety_level} />
                      <button
                        disabled={installingId === item.skill_id}
                        onClick={() => void handleInstallRemote(item.skill_id)}
                        className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium ${
                          item.installed && !item.update_available
                            ? "bg-emerald-500/20 text-emerald-300 hover:bg-emerald-500/30"
                            : "bg-sky-600 text-white hover:bg-sky-500"
                        }`}
                      >
                        <CloudDownload className="h-3.5 w-3.5" />
                        {installingId === item.skill_id
                          ? "安装中..."
                          : item.installed
                            ? item.update_available
                              ? `更新至 v${item.version}`
                              : "重新安装"
                            : "一键安装"}
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

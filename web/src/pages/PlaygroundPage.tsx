import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  Compass,
  Cpu,
  Mic,
  Send,
  Square,
  StopCircle,
  Volume2,
  Wrench,
  XCircle,
} from "lucide-react";
import { api, type SubagentJob, type SubagentStatusPayload } from "../api/client";

const PRESETS = [
  "看一下机械臂当前状态",
  "把桌上的积木放到左侧收纳区",
  "帮我整理一下桌面",
  "帮我把水杯拿过来",
  "现在做到哪一步了？",
  "帮我找到桌上的笔",
  "跟着我的手移动",
  "停止你现在正在执行的任务",
];

interface ToolCallEntry {
  tool_call_id?: string;
  tool_name?: string;
  args?: Record<string, unknown>;
  result?: Record<string, unknown> | null;
}

function findMatchingToolCallIndex(
  list: ToolCallEntry[],
  toolCallId?: string | null,
  toolName?: string | null
): number {
  const cid = String(toolCallId || "").trim();
  if (cid) {
    for (let j = list.length - 1; j >= 0; j--) {
      if (String(list[j].tool_call_id || "").trim() === cid && !list[j].result) {
        return j;
      }
    }
    for (let j = list.length - 1; j >= 0; j--) {
      if (String(list[j].tool_call_id || "").trim() === cid) {
        return j;
      }
    }
  }
  const pendingIndices: number[] = [];
  for (let j = 0; j < list.length; j++) {
    const entryCid = String(list[j].tool_call_id || "").trim();
    if (!list[j].result && (!cid || !entryCid)) {
      pendingIndices.push(j);
    }
  }
  if (pendingIndices.length === 0) return -1;
  const tname = String(toolName || "").trim();
  if (tname) {
    const byName = pendingIndices.find((j) => String(list[j].tool_name || "").trim() === tname);
    if (byName !== undefined) return byName;
  }
  return pendingIndices[0];
}

interface ChatMsg {
  role: "user" | "assistant";
  text: string;
  modality: string;
  harnessId?: string;
  controlMode?: string;
  toolCalls?: ToolCallEntry[];
  taskId?: string | null;
  subagentJobId?: string | null;
  needsConfirmation?: boolean;
  audioB64?: string;
}

function subagentBadgeStyle(state: string): { label: string; cls: string } {
  switch (state) {
    case "STARTING":
      return { label: "启动中", cls: "border-sky-500/40 bg-sky-500/15 text-sky-300" };
    case "RUNNING":
      return { label: "执行中", cls: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300" };
    case "STEERING":
      return { label: "纠偏调整中", cls: "border-amber-500/40 bg-amber-500/15 text-amber-300" };
    case "CANCELLING":
      return { label: "停稳中止中", cls: "border-rose-500/40 bg-rose-500/15 text-rose-300" };
    case "SUCCEEDED":
      return { label: "已完成", cls: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300" };
    case "CANCELLED":
      return { label: "已中止", cls: "border-amber-500/30 bg-amber-500/10 text-amber-300" };
    case "TIMED_OUT":
      return { label: "已超时", cls: "border-rose-500/30 bg-rose-500/10 text-rose-300" };
    case "FAILED":
      return { label: "失败", cls: "border-rose-500/40 bg-rose-500/15 text-rose-300" };
    default:
      return { label: state || "空闲", cls: "border-slate-700 bg-slate-800 text-slate-300" };
  }
}

export const PlaygroundPage: React.FC<{
  onRefresh: () => void;
  liveSubagent?: SubagentStatusPayload | null;
}> = ({ onRefresh, liveSubagent }) => {
  const [sessionId] = useState("web_debug");
  const [input, setInput] = useState("");
  const [steerInput, setSteerInput] = useState("");
  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [traces, setTraces] = useState<Array<Record<string, unknown>>>([]);
  const [activeHarness, setActiveHarness] = useState<string>("pydantic_ai");
  const [dualLoopEnabled, setDualLoopEnabled] = useState<boolean>(true);
  const [subagentSnap, setSubagentSnap] = useState<SubagentStatusPayload | null>(liveSubagent ?? null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [collapsedCards, setCollapsedCards] = useState<Record<string, boolean>>({});
  const [expandedStepKey, setExpandedStepKey] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const [subagentBusy, setSubagentBusy] = useState(false);

  const loadTraces = async () => {
    try {
      const [res, ag, sub] = await Promise.all([
        api.getTraces(sessionId),
        api.getAgentConfig(),
        api.getSubagentStatus(),
      ]);
      setTraces(res.traces);
      setActiveHarness(ag.active_harness);
      setDualLoopEnabled(ag.dual_loop_enabled !== false);
      setSubagentSnap(sub);
    } catch {
      // ignore transient error
    }
  };

  useEffect(() => {
    void loadTraces();
  }, []);

  useEffect(() => {
    if (liveSubagent) {
      setSubagentSnap(liveSubagent);
    }
  }, [liveSubagent]);

  // Fast poll while a Subagent job is actively running so step timings stay smooth even if WS lags
  useEffect(() => {
    if (!subagentSnap?.has_active) return;
    const timer = window.setInterval(async () => {
      try {
        const sub = await api.getSubagentStatus();
        setSubagentSnap(sub);
      } catch {
        // ignore transient poll error
      }
    }, 800);
    return () => window.clearInterval(timer);
  }, [subagentSnap?.has_active]);

  const allSubagentJobs = useMemo<SubagentJob[]>(() => {
    const list: SubagentJob[] = [];
    if (subagentSnap?.active_job) {
      list.push(subagentSnap.active_job);
    }
    for (const j of subagentSnap?.recent_jobs || []) {
      if (!list.some((x) => x.job_id === j.job_id)) {
        list.push(j);
      }
    }
    return list;
  }, [subagentSnap]);

  const jobsById = useMemo<Record<string, SubagentJob>>(() => {
    const map: Record<string, SubagentJob> = {};
    for (const j of allSubagentJobs) {
      map[j.job_id] = j;
    }
    return map;
  }, [allSubagentJobs]);

  const inspectedJob = useMemo<SubagentJob | null>(() => {
    if (selectedJobId && jobsById[selectedJobId]) {
      return jobsById[selectedJobId];
    }
    return subagentSnap?.active_job || allSubagentJobs[0] || null;
  }, [selectedJobId, jobsById, subagentSnap, allSubagentJobs]);

  const handleInterrupt = async () => {
    await api.interruptAgentSession(sessionId);
    setSending(false);
    await loadTraces();
  };

  const handleCancelSubagent = async () => {
    setSubagentBusy(true);
    try {
      const res = await api.cancelSubagent("交互调试页面一键中止");
      if (res.subagent) setSubagentSnap(res.subagent);
      await loadTraces();
      onRefresh();
    } finally {
      setSubagentBusy(false);
    }
  };

  const handleSteerSubagent = async () => {
    const hint = steerInput.trim();
    if (!hint) return;
    setSubagentBusy(true);
    try {
      const res = await api.steerSubagent(hint, subagentSnap?.active_job?.job_id);
      setSteerInput("");
      if (res.subagent) setSubagentSnap(res.subagent);
    } finally {
      setSubagentBusy(false);
    }
  };

  const sendText = async (textToSend: string, modality: "text" | "voice" = "text") => {
    const clean = textToSend.trim();
    if (!clean || sending) return;
    setSending(true);
    setInput("");
    setMessages((prev) => [...prev, { role: "user", text: clean, modality }]);

    try {
      if (modality === "voice") {
        const res = await api.interactVoice({
          transcript_hint: clean,
          session_id: sessionId,
          wait_for_completion: false,
        });
        const chunks = (res.tts_chunks as Array<{ audio_b64?: string }>) || [];
        const inter = (res.interaction as Record<string, unknown>) || {};
        const subId = (inter.subagent_job_id as string) || null;
        if (subId) setSelectedJobId(subId);
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            text: String(res.reply || ""),
            modality: "voice",
            harnessId: String(inter.harness_id || "pydantic_ai"),
            controlMode: String(inter.control_mode || ""),
            toolCalls: (inter.tool_calls as ToolCallEntry[]) || [],
            taskId: (inter.task_id as string) || null,
            subagentJobId: subId,
            needsConfirmation: Boolean(inter.needs_confirmation),
            audioB64: chunks[0]?.audio_b64,
          },
        ]);
      } else {
        // Streaming SSE directly to Layer-1 Main Agent (`/api/v1/interact/stream`, non-blocking!)
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            text: "",
            modality: "web",
            harnessId: dualLoopEnabled ? "pydantic_ai" : activeHarness,
            toolCalls: [],
          },
        ]);

        const resp = await fetch("/api/v1/interact/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text: clean,
            session_id: sessionId,
            wait_for_completion: false,
          }),
        });
        if (!resp.ok || !resp.body) {
          throw new Error(`HTTP ${resp.status}`);
        }
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buf = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop() || "";

          for (const line of lines) {
            if (!line.startsWith("data:")) continue;
            const raw = line.slice(5).trim();
            if (!raw) continue;
            let ev: Record<string, unknown>;
            try {
              ev = JSON.parse(raw) as Record<string, unknown>;
            } catch {
              continue;
            }
            const etype = String(ev.event_type || "");
            if (etype === "text_delta" && ev.text) {
              const delta = String(ev.text);
              setMessages((prev) =>
                prev.map((m, idx) => (idx === prev.length - 1 ? { ...m, text: m.text + delta } : m))
              );
            } else if (etype === "tool_call") {
              const tc: ToolCallEntry = {
                tool_call_id: ev.tool_call_id ? String(ev.tool_call_id) : "",
                tool_name: String(ev.tool_name || ""),
                args: (ev.tool_args as Record<string, unknown>) || {},
                result: null,
              };
              setMessages((prev) =>
                prev.map((m, idx) =>
                  idx === prev.length - 1 ? { ...m, toolCalls: [...(m.toolCalls || []), tc] } : m
                )
              );
            } else if (etype === "tool_result") {
              const resObj = (ev.tool_result as Record<string, unknown>) || {};
              const resCallId = ev.tool_call_id ? String(ev.tool_call_id) : "";
              const resToolName = ev.tool_name ? String(ev.tool_name) : "";
              const dispatchedId =
                resToolName === "subagent_control" && typeof resObj.job_id === "string"
                  ? resObj.job_id
                  : null;
              if (dispatchedId) {
                setSelectedJobId(dispatchedId);
              }
              setMessages((prev) =>
                prev.map((m, idx) => {
                  if (idx !== prev.length - 1) return m;
                  const list = [...(m.toolCalls || [])];
                  const matchIdx = findMatchingToolCallIndex(list, resCallId, resToolName);
                  if (matchIdx >= 0) {
                    list[matchIdx] = { ...list[matchIdx], result: resObj };
                  }
                  return {
                    ...m,
                    toolCalls: list,
                    subagentJobId: dispatchedId || m.subagentJobId,
                  };
                })
              );
            } else if (etype === "result" && ev.result && typeof ev.result === "object") {
              const r = ev.result as Record<string, unknown>;
              const subId = (r.subagent_job_id as string) || null;
              if (subId) setSelectedJobId(subId);
              setMessages((prev) =>
                prev.map((m, idx) =>
                  idx === prev.length - 1
                    ? {
                        ...m,
                        text: String(r.reply || m.text),
                        harnessId: String(r.harness_id || m.harnessId || activeHarness),
                        controlMode: String(r.control_mode || ""),
                        toolCalls: (r.tool_calls as ToolCallEntry[]) || m.toolCalls || [],
                        taskId: (r.task_id as string) || null,
                        subagentJobId: subId || m.subagentJobId,
                        needsConfirmation: Boolean(r.needs_confirmation),
                      }
                    : m
                )
              );
            }
          }
        }
      }
      await loadTraces();
      onRefresh();
    } catch (err) {
      setMessages((prev) => [...prev, { role: "assistant", text: `错误: ${String(err)}`, modality }]);
    } finally {
      setSending(false);
    }
  };

  const playAudio = (b64: string) => {
    const audio = new Audio(`data:audio/wav;base64,${b64}`);
    void audio.play();
  };

  const toggleCard = (jobId: string) => {
    setCollapsedCards((prev) => ({ ...prev, [jobId]: !prev[jobId] }));
  };

  const activeSub = subagentSnap?.active_job || null;

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-5 text-xs">
      {/* Left: Layer-1 Main Agent Dialogue + Inline Collapsible Subagent Cards */}
      <div className="lg:col-span-3 flex flex-col rounded-xl border border-slate-800 bg-slate-900/70">
        <div className="border-b border-slate-800 p-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="flex items-center gap-1.5 text-slate-300 font-medium">
              <Bot className="h-3.5 w-3.5 text-sky-400" />
              主 Agent 对话窗口（Layer 1 负责对话与状态，Layer 2 Subagent 统一控制机械臂）
            </span>
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 font-mono text-[10px] text-sky-300">
                主 Agent: {dualLoopEnabled ? "pydantic_ai (快路由)" : activeHarness}
              </span>
              <span className="rounded-full border border-violet-500/30 bg-violet-500/10 px-2 py-0.5 font-mono text-[10px] text-violet-300">
                Subagent: {activeHarness}
              </span>
              {activeSub && (
                <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] text-emerald-300 animate-pulse">
                  <Activity className="h-3 w-3" /> 执行中 · {activeSub.step_count}/{activeSub.max_steps}步
                </span>
              )}
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {PRESETS.map((p) => (
              <button
                key={p}
                onClick={() => void sendText(p, "text")}
                className="rounded-full border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-[11px] text-slate-200 hover:border-sky-500/50 hover:text-sky-300"
              >
                {p}
              </button>
            ))}
          </div>
        </div>

        <div className="flex-1 space-y-3 overflow-y-auto p-4 min-h-[360px] max-h-[58vh]">
          {messages.length === 0 && (
            <div className="text-slate-400 leading-relaxed">
              输入自然语言直接与 <strong>Layer 1 主 Agent</strong> 对话。涉及机械臂动作或视觉作业的指令将自动派发给后台 <strong>Layer 2 Execution Subagent</strong> 执行；执行过程中可随时继续提问（如「现在做到哪一步了？」）、补充纠偏提示或直接下发新指令替换。
            </div>
          )}
          {messages.map((m, i) => {
            const linkedJob = m.subagentJobId ? jobsById[m.subagentJobId] : null;
            const isCollapsed = m.subagentJobId ? Boolean(collapsedCards[m.subagentJobId]) : false;
            return (
              <div key={i} className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}>
                <div
                  className={`max-w-[90%] rounded-xl px-3.5 py-2.5 space-y-2 ${
                    m.role === "user"
                      ? "bg-sky-600/30 text-sky-100 border border-sky-500/40"
                      : "bg-slate-800/90 text-slate-100 border border-slate-700"
                  }`}
                >
                  <div className="flex flex-wrap items-center gap-1.5 text-[10px] text-slate-400">
                    <span>
                      {m.role === "user"
                        ? "用户"
                        : `主 Agent (${m.harnessId || (dualLoopEnabled ? "pydantic_ai" : activeHarness)})`}
                    </span>
                    <span>· {m.modality}</span>
                    {m.controlMode && (
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono ${
                          m.controlMode === "subagent"
                            ? "bg-violet-500/20 text-violet-300"
                            : m.controlMode === "plan_and_execute"
                              ? "bg-indigo-500/20 text-indigo-300"
                              : m.controlMode === "direct_tool"
                                ? "bg-emerald-500/20 text-emerald-300"
                                : "bg-slate-700 text-slate-300"
                        }`}
                      >
                        {m.controlMode}
                      </span>
                    )}
                  </div>

                  {/* Main Agent Tool Calls */}
                  {m.toolCalls && m.toolCalls.length > 0 && (
                    <div className="space-y-1">
                      {m.toolCalls.map((tc, idx) => (
                        <div
                          key={idx}
                          className="rounded-lg border border-slate-700/80 bg-slate-950/70 px-2.5 py-1.5 font-mono text-[10px]"
                        >
                          <div className="flex items-center gap-1 text-sky-300">
                            <Wrench className="h-3 w-3" />{" "}
                            {tc.tool_name === "subagent_control"
                              ? `Subagent 调度: ${String(tc.args?.action || "dispatch")}`
                              : `Tool: ${tc.tool_name}`}
                            {Boolean(tc.result?.status) && (
                              <span className="ml-auto rounded bg-slate-800 px-1.5 py-0.5 text-emerald-300">
                                {String(tc.result?.status)}
                              </span>
                            )}
                          </div>
                          {Boolean(tc.result?.job_id) && (
                            <div className="text-violet-300/90">
                              job_id: {String(tc.result?.job_id)}
                            </div>
                          )}
                          {Boolean(tc.result?.task_id) && (
                            <div className="text-slate-400">task_id: {String(tc.result?.task_id)}</div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}

                  <div className="whitespace-pre-wrap">
                    {m.text || (sending ? "主 Agent 思考中..." : "")}
                  </div>

                  {/* Inline Collapsible Live Subagent Execution Card (Linked with Right Panel) */}
                  {linkedJob && (
                    <div className="rounded-lg border border-violet-500/35 bg-slate-950/85 overflow-hidden">
                      <button
                        type="button"
                        onClick={() => {
                          toggleCard(linkedJob.job_id);
                          setSelectedJobId(linkedJob.job_id);
                        }}
                        className="w-full flex flex-wrap items-center gap-1.5 px-2.5 py-1.5 bg-violet-950/30 hover:bg-violet-950/50 text-left"
                      >
                        {isCollapsed ? (
                          <ChevronRight className="h-3.5 w-3.5 text-violet-300" />
                        ) : (
                          <ChevronDown className="h-3.5 w-3.5 text-violet-300" />
                        )}
                        <Cpu className="h-3 w-3 text-violet-400" />
                        <span className="font-semibold text-[11px] text-violet-200">
                          Subagent ({linkedJob.harness_id})
                        </span>
                        <span className="font-mono text-[10px] text-slate-400">{linkedJob.job_id}</span>
                        <span
                          className={`rounded-full border px-1.5 py-0.5 text-[9px] font-medium ${
                            subagentBadgeStyle(linkedJob.state).cls
                          }`}
                        >
                          {subagentBadgeStyle(linkedJob.state).label}
                        </span>
                        <span className="ml-auto font-mono text-[10px] text-slate-400">
                          {linkedJob.step_count}/{linkedJob.max_steps} 步 · {linkedJob.elapsed_sec}s
                        </span>
                      </button>

                      {!isCollapsed && (
                        <div className="p-2.5 space-y-1.5 border-t border-slate-800/80 text-[11px]">
                          <div className="text-slate-300">
                            <span className="text-slate-500">阶段：</span>
                            {linkedJob.current_phase || linkedJob.goal}
                          </div>
                          {linkedJob.steps.length > 0 && (
                            <div className="space-y-1 max-h-40 overflow-y-auto pr-1">
                              {linkedJob.steps.map((st) => (
                                <div
                                  key={`${linkedJob.job_id}-${st.seq}`}
                                  className="flex items-center gap-1.5 rounded bg-slate-900/90 px-2 py-1 font-mono text-[10px]"
                                >
                                  <span className="text-slate-500">#{st.seq}</span>
                                  <span className="text-sky-300">{st.tool_name}</span>
                                  <span className="truncate text-slate-300 flex-1" title={st.summary}>
                                    {st.summary}
                                  </span>
                                  <span
                                    className={
                                      st.status === "success"
                                        ? "text-emerald-400"
                                        : st.status === "failed"
                                          ? "text-rose-400"
                                          : "text-amber-300"
                                    }
                                  >
                                    {st.status === "running"
                                      ? "运行中"
                                      : st.duration_ms != null
                                        ? `${Math.round(st.duration_ms)}ms`
                                        : st.status}
                                  </span>
                                </div>
                              ))}
                            </div>
                          )}
                          {linkedJob.final_summary && (
                            <div className="rounded bg-emerald-950/30 border border-emerald-500/20 px-2 py-1 text-[11px] text-emerald-200">
                              结论：{linkedJob.final_summary}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )}

                  {m.audioB64 && (
                    <button
                      onClick={() => playAudio(m.audioB64!)}
                      className="inline-flex items-center gap-1 rounded bg-slate-700 px-2 py-0.5 text-[11px] text-sky-300"
                    >
                      <Volume2 className="h-3 w-3" /> 播放 TTS 反馈
                    </button>
                  )}
                  {(m.needsConfirmation || linkedJob?.needs_confirmation) && (
                    <div className="flex gap-2 pt-1">
                      <button
                        onClick={() => void sendText("确认", "text")}
                        className="rounded bg-emerald-600 px-2.5 py-1 text-[11px] font-medium text-white"
                      >
                        确认执行
                      </button>
                      <button
                        onClick={() => void sendText("取消", "text")}
                        className="rounded bg-rose-600 px-2.5 py-1 text-[11px] font-medium text-white"
                      >
                        取消
                      </button>
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        <div className="border-t border-slate-800 p-3 flex gap-2">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") void sendText(input, "text");
            }}
            placeholder={
              activeSub
                ? "后台机械臂正在执行，可直接问「现在到哪步了？」、补充纠偏或下新指令..."
                : "输入自然语言发给主 Agent，例如：帮我整理一下桌面..."
            }
            className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
          />
          {sending ? (
            <button
              onClick={() => void handleInterrupt()}
              className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-3.5 py-2 font-medium text-white hover:bg-rose-500"
            >
              <Square className="h-3.5 w-3.5" /> 中断
            </button>
          ) : (
            <button
              onClick={() => void sendText(input, "text")}
              className="inline-flex items-center gap-1 rounded-lg bg-sky-600 px-3.5 py-2 font-medium text-white hover:bg-sky-500"
            >
              <Send className="h-3.5 w-3.5" /> 发送主 Agent
            </button>
          )}
          <button
            disabled={sending}
            onClick={() => void sendText(input || "帮我找到桌上的笔", "voice")}
            className="inline-flex items-center gap-1 rounded-lg bg-violet-600 px-3.5 py-2 font-medium text-white hover:bg-violet-500 disabled:opacity-50"
          >
            <Mic className="h-3.5 w-3.5" /> 语音模拟
          </button>
        </div>
      </div>

      {/* Right: Dedicated Live Subagent Execution Panel + Main Agent Trace */}
      <div className="lg:col-span-2 flex flex-col gap-4">
        {/* Live Subagent Execution Tracker */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-100">
              <Cpu className="h-4 w-4 text-violet-400" /> Subagent 实时调用过程 (Layer 2)
            </h3>
            {activeSub && (
              <button
                disabled={subagentBusy}
                onClick={() => void handleCancelSubagent()}
                className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-rose-500 disabled:opacity-50"
              >
                <StopCircle className="h-3.5 w-3.5" /> 中止并停稳
              </button>
            )}
          </div>

          {allSubagentJobs.length > 1 && (
            <div className="flex flex-wrap gap-1">
              {allSubagentJobs.slice(0, 6).map((j) => {
                const isSel = inspectedJob?.job_id === j.job_id;
                return (
                  <button
                    key={j.job_id}
                    type="button"
                    onClick={() => setSelectedJobId(j.job_id)}
                    className={`rounded-md border px-2 py-0.5 font-mono text-[10px] transition ${
                      isSel
                        ? "border-violet-400 bg-violet-500/20 text-violet-200"
                        : "border-slate-800 bg-slate-950/70 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {j.job_id} · {subagentBadgeStyle(j.state).label}
                  </button>
                );
              })}
            </div>
          )}

          {!inspectedJob ? (
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-slate-400">
              当前暂无 Subagent 执行记录。向左侧主 Agent 下发机械臂动作或视觉任务后，这里会实时展示 Layer 2 Subagent 的每个 MCP 工具调用、参数、返回与耗时。
            </div>
          ) : (
            <div className="space-y-2.5">
              <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-3 space-y-1.5">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span
                    className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                      subagentBadgeStyle(inspectedJob.state).cls
                    }`}
                  >
                    {subagentBadgeStyle(inspectedJob.state).label}
                  </span>
                  <span className="font-mono text-[10px] text-violet-300">{inspectedJob.harness_id}</span>
                  <span className="font-mono text-[10px] text-slate-500">{inspectedJob.job_id}</span>
                  <span className="ml-auto inline-flex items-center gap-1 font-mono text-[10px] text-slate-400">
                    <Clock className="h-3 w-3" /> {inspectedJob.elapsed_sec}s
                  </span>
                </div>
                <div className="font-medium text-slate-100">{inspectedJob.goal}</div>
                <div className="text-[11px] text-slate-300">当前阶段：{inspectedJob.current_phase}</div>
                <div className="space-y-1 pt-0.5">
                  <div className="flex justify-between font-mono text-[10px] text-slate-400">
                    <span>步数预算</span>
                    <span>
                      {inspectedJob.step_count} / {inspectedJob.max_steps}
                    </span>
                  </div>
                  <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className="h-full bg-violet-500 transition-all"
                      style={{
                        width: `${Math.min(
                          100,
                          Math.round((inspectedJob.step_count / Math.max(1, inspectedJob.max_steps)) * 100)
                        )}%`,
                      }}
                    />
                  </div>
                </div>
                {inspectedJob.pending_hints.length > 0 && (
                  <div className="text-[10px] text-amber-300">
                    已注入纠偏：{inspectedJob.pending_hints.join(" / ")}
                  </div>
                )}
              </div>

              {/* Inline Steering Bar when Active */}
              {activeSub && activeSub.job_id === inspectedJob.job_id && (
                <div className="flex gap-1.5">
                  <input
                    value={steerInput}
                    onChange={(e) => setSteerInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") void handleSteerSubagent();
                    }}
                    placeholder="运行中纠偏提示，例如：往右偏 2 厘米..."
                    className="flex-1 rounded-lg border border-amber-500/30 bg-slate-950 px-2.5 py-1.5 text-[11px] text-slate-100"
                  />
                  <button
                    disabled={subagentBusy || !steerInput.trim()}
                    onClick={() => void handleSteerSubagent()}
                    className="inline-flex items-center gap-1 rounded-lg bg-amber-600 px-2.5 py-1.5 text-[11px] font-medium text-white hover:bg-amber-500 disabled:opacity-50"
                  >
                    <Compass className="h-3.5 w-3.5" /> 纠偏
                  </button>
                </div>
              )}

              {/* Step-by-Step MCP Tool Calls */}
              <div className="space-y-1.5 max-h-[28vh] overflow-y-auto pr-1">
                {inspectedJob.steps.length === 0 ? (
                  <div className="text-slate-500 text-[11px]">等待 Subagent 发出首个 MCP 工具调用...</div>
                ) : (
                  inspectedJob.steps.map((st) => {
                    const stepKey = `${inspectedJob.job_id}-${st.seq}`;
                    const open = expandedStepKey === stepKey;
                    return (
                      <div
                        key={stepKey}
                        className="rounded-lg border border-slate-800 bg-slate-950/80 overflow-hidden"
                      >
                        <button
                          type="button"
                          onClick={() => setExpandedStepKey(open ? null : stepKey)}
                          className="w-full flex items-center gap-1.5 px-2.5 py-1.5 text-left hover:bg-slate-900/80"
                        >
                          {st.status === "success" ? (
                            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                          ) : st.status === "failed" ? (
                            <XCircle className="h-3.5 w-3.5 text-rose-400 shrink-0" />
                          ) : (
                            <Activity className="h-3.5 w-3.5 text-amber-300 animate-pulse shrink-0" />
                          )}
                          <span className="font-mono text-[10px] text-slate-500">#{st.seq}</span>
                          <span className="font-mono text-[11px] text-sky-300 font-medium">
                            {st.tool_name}
                          </span>
                          <span className="truncate text-[10px] text-slate-300 flex-1" title={st.summary}>
                            {st.summary}
                          </span>
                          {st.duration_ms != null && (
                            <span className="font-mono text-[10px] text-slate-500">
                              {Math.round(st.duration_ms)}ms
                            </span>
                          )}
                        </button>
                        {open && (
                          <pre className="border-t border-slate-800/80 bg-slate-950 p-2 font-mono text-[10px] text-slate-400 overflow-auto max-h-40">
                            {JSON.stringify({ args: st.args, result: st.result }, null, 2)}
                          </pre>
                        )}
                      </div>
                    );
                  })
                )}
              </div>

              {inspectedJob.final_summary && (
                <div className="rounded-lg border border-emerald-500/25 bg-emerald-950/25 p-2.5 text-[11px] text-emerald-200">
                  <strong>执行总结：</strong>
                  {inspectedJob.final_summary}
                </div>
              )}
              {inspectedJob.error && inspectedJob.state !== "SUCCEEDED" && (
                <div className="rounded-lg border border-rose-500/30 bg-rose-950/30 p-2.5 text-[11px] text-rose-200">
                  <strong>中止/错误：</strong>
                  {inspectedJob.error}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Main Agent Trace Panel */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-2.5">
          <h3 className="text-sm font-semibold text-slate-200">主 Agent 对话链路与延迟追踪</h3>
          <div className="space-y-2 max-h-[26vh] overflow-y-auto pr-1">
            {traces.length === 0 ? (
              <div className="text-slate-400">发送指令后展示主 Agent 路由、工具调用与耗时统计。</div>
            ) : (
              [...traces].reverse().map((tr, idx) => (
                <div key={idx} className="rounded-lg border border-slate-800 bg-slate-950/80 p-2.5 space-y-1">
                  <div className="font-medium text-slate-200">{String(tr.user_text)}</div>
                  <pre className="overflow-auto font-mono text-[10px] text-slate-400">
                    {JSON.stringify(
                      {
                        harness_id: tr.harness_id,
                        control_mode: tr.control_mode,
                        subagent_job_id: tr.subagent_job_id,
                        task_id: tr.task_id,
                        latencies_ms: tr.latencies_ms,
                        tool_calls: tr.tool_calls,
                      },
                      null,
                      2
                    )}
                  </pre>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

import React, { useEffect, useState } from "react";
import { Mic, Send, Square, Volume2, Wrench } from "lucide-react";
import { api } from "../api/client";

const PRESETS = [
  "看一下机械臂当前状态",
  "把桌上的积木放到左侧收纳区",
  "帮我整理一下桌面",
  "帮我把水杯拿过来",
  "帮我找到桌上的笔",
  "跟着我的手移动",
  "我今天心情不太好",
  "停止你现在正在执行的任务",
];

interface ToolCallEntry {
  tool_name?: string;
  args?: Record<string, unknown>;
  result?: Record<string, unknown> | null;
}

interface ChatMsg {
  role: "user" | "assistant";
  text: string;
  modality: string;
  harnessId?: string;
  controlMode?: string;
  toolCalls?: ToolCallEntry[];
  taskId?: string | null;
  needsConfirmation?: boolean;
  audioB64?: string;
}

export const PlaygroundPage: React.FC<{ onRefresh: () => void }> = ({ onRefresh }) => {
  const [sessionId] = useState("web_debug");
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [traces, setTraces] = useState<Array<Record<string, unknown>>>([]);
  const [activeHarness, setActiveHarness] = useState<string>("pydantic_ai");
  const [sending, setSending] = useState(false);

  const loadTraces = async () => {
    try {
      const [res, ag] = await Promise.all([api.getTraces(sessionId), api.getAgentConfig()]);
      setTraces(res.traces);
      setActiveHarness(ag.active_harness);
    } catch {
      // ignore transient error
    }
  };

  useEffect(() => {
    void loadTraces();
  }, []);

  const handleInterrupt = async () => {
    await api.interruptAgentSession(sessionId);
    setSending(false);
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
          wait_for_completion: true,
        });
        const chunks = (res.tts_chunks as Array<{ audio_b64?: string }>) || [];
        const inter = (res.interaction as Record<string, unknown>) || {};
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            text: String(res.reply || ""),
            modality: "voice",
            harnessId: String(inter.harness_id || activeHarness),
            controlMode: String(inter.control_mode || ""),
            toolCalls: (inter.tool_calls as ToolCallEntry[]) || [],
            taskId: (inter.task_id as string) || null,
            needsConfirmation: Boolean(inter.needs_confirmation),
            audioB64: chunks[0]?.audio_b64,
          },
        ]);
      } else {
        // Streaming SSE via WebChannel (`/api/v1/interact/stream`)
        const assistantIdx = { current: -1 };
        setMessages((prev) => {
          assistantIdx.current = prev.length;
          return [
            ...prev,
            {
              role: "assistant",
              text: "",
              modality: "web",
              harnessId: activeHarness,
              toolCalls: [],
            },
          ];
        });

        const resp = await fetch("/api/v1/interact/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text: clean,
            session_id: sessionId,
            wait_for_completion: true,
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
              setMessages((prev) =>
                prev.map((m, idx) => {
                  if (idx !== prev.length - 1) return m;
                  const list = [...(m.toolCalls || [])];
                  for (let j = list.length - 1; j >= 0; j--) {
                    if (!list[j].result) {
                      list[j] = { ...list[j], result: resObj };
                      break;
                    }
                  }
                  return { ...m, toolCalls: list };
                })
              );
            } else if (etype === "result" && ev.result && typeof ev.result === "object") {
              const r = ev.result as Record<string, unknown>;
              setMessages((prev) =>
                prev.map((m, idx) =>
                  idx === prev.length - 1
                    ? {
                        ...m,
                        text: String(r.reply || m.text),
                        harnessId: String(r.harness_id || m.harnessId || activeHarness),
                        controlMode: String(r.control_mode || ""),
                        toolCalls: ((r.tool_calls as ToolCallEntry[]) || m.toolCalls || []),
                        taskId: (r.task_id as string) || null,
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

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-5 text-xs">
      {/* Chat & Voice Playground */}
      <div className="lg:col-span-3 flex flex-col rounded-xl border border-slate-800 bg-slate-900/70">
        <div className="border-b border-slate-800 p-3 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-slate-400">
              双模控制快捷测试（Direct Tool Calling & DAG Plan-and-Execute）
            </span>
            <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 font-mono text-[10px] text-sky-300">
              Harness: {activeHarness}
            </span>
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

        <div className="flex-1 space-y-3 overflow-y-auto p-4 min-h-[340px] max-h-[54vh]">
          {messages.length === 0 && (
            <div className="text-slate-400">
              输入自然语言或点击上方快捷指令，流式观察当前外部 Agent Harness 如何经 MCP 选择 Direct Tool Calling 或 DAG Plan-and-Execute 控制机械臂。
            </div>
          )}
          {messages.map((m, i) => (
            <div key={i} className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}>
              <div
                className={`max-w-[88%] rounded-xl px-3.5 py-2.5 space-y-1.5 ${
                  m.role === "user"
                    ? "bg-sky-600/30 text-sky-100 border border-sky-500/40"
                    : "bg-slate-800/90 text-slate-100 border border-slate-700"
                }`}
              >
                <div className="flex flex-wrap items-center gap-1.5 text-[10px] text-slate-400">
                  <span>{m.role === "user" ? "用户" : `ReBot (${m.harnessId || activeHarness})`}</span>
                  <span>· {m.modality}</span>
                  {m.controlMode && (
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono ${
                        m.controlMode === "plan_and_execute"
                          ? "bg-violet-500/20 text-violet-300"
                          : m.controlMode === "direct_tool"
                            ? "bg-emerald-500/20 text-emerald-300"
                            : "bg-slate-700 text-slate-300"
                      }`}
                    >
                      {m.controlMode}
                    </span>
                  )}
                </div>

                {m.toolCalls && m.toolCalls.length > 0 && (
                  <div className="space-y-1">
                    {m.toolCalls.map((tc, idx) => (
                      <div
                        key={idx}
                        className="rounded-lg border border-slate-700/80 bg-slate-950/70 px-2.5 py-1.5 font-mono text-[10px]"
                      >
                        <div className="flex items-center gap-1 text-sky-300">
                          <Wrench className="h-3 w-3" /> MCP Tool: {tc.tool_name}
                          {Boolean(tc.result?.status) && (
                            <span className="ml-auto rounded bg-slate-800 px-1.5 py-0.5 text-emerald-300">
                              {String(tc.result?.status)}
                            </span>
                          )}
                        </div>
                        {Boolean(tc.result?.task_id) && (
                          <div className="text-slate-400">task_id: {String(tc.result?.task_id)}</div>
                        )}
                      </div>
                    ))}
                  </div>
                )}

                <div className="whitespace-pre-wrap">{m.text || (sending ? "思考与调用工具中..." : "")}</div>

                {m.audioB64 && (
                  <button
                    onClick={() => playAudio(m.audioB64!)}
                    className="inline-flex items-center gap-1 rounded bg-slate-700 px-2 py-0.5 text-[11px] text-sky-300"
                  >
                    <Volume2 className="h-3 w-3" /> 播放 TTS 反馈
                  </button>
                )}
                {m.needsConfirmation && (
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
          ))}
        </div>

        <div className="border-t border-slate-800 p-3 flex gap-2">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") void sendText(input, "text");
            }}
            placeholder="输入自然语言指令，例如：帮我整理一下桌面..."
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
              <Send className="h-3.5 w-3.5" /> 流式发送
            </button>
          )}
          <button
            disabled={sending}
            onClick={() => void sendText(input || "帮我找到桌上的笔", "voice")}
            className="inline-flex items-center gap-1 rounded-lg bg-violet-600 px-3.5 py-2 font-medium text-white hover:bg-violet-500 disabled:opacity-50"
          >
            <Mic className="h-3.5 w-3.5" /> 语音通道
          </button>
        </div>
      </div>

      {/* Trace & Latency Panel */}
      <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
        <h3 className="text-sm font-semibold">全链路 Harness · MCP 工具调用与耗时追踪</h3>
        <div className="space-y-2.5 max-h-[64vh] overflow-y-auto pr-1">
          {traces.length === 0 ? (
            <div className="text-slate-400">发送指令后展示 Harness、控制模式、MCP Tool Calls、任务 ID 与延迟统计。</div>
          ) : (
            [...traces].reverse().map((tr, idx) => (
              <div key={idx} className="rounded-lg border border-slate-800 bg-slate-950/80 p-2.5 space-y-1">
                <div className="font-medium text-slate-200">{String(tr.user_text)}</div>
                <pre className="overflow-auto font-mono text-[10px] text-slate-400">
                  {JSON.stringify(
                    {
                      harness_id: tr.harness_id,
                      control_mode: tr.control_mode,
                      context_snapshot_id: tr.context_snapshot_id,
                      tool_calls: tr.tool_calls,
                      task_id: tr.task_id,
                      latencies_ms: tr.latencies_ms,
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
  );
};

import React, { useEffect, useState } from "react";
import { Mic, Send, Volume2 } from "lucide-react";
import { api } from "../api/client";

const PRESETS = [
  "把桌上的积木放到左侧收纳区",
  "帮我整理一下桌面",
  "帮我把水杯拿过来",
  "帮我找到桌上的笔",
  "跟着我的手移动",
  "我今天心情不太好",
  "停止你现在正在执行的任务",
];

interface ChatMsg {
  role: "user" | "assistant";
  text: string;
  modality: string;
  taskId?: string | null;
  needsConfirmation?: boolean;
  audioB64?: string;
}

export const PlaygroundPage: React.FC<{ onRefresh: () => void }> = ({ onRefresh }) => {
  const [sessionId] = useState("web_debug");
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [traces, setTraces] = useState<Array<Record<string, unknown>>>([]);
  const [sending, setSending] = useState(false);

  const loadTraces = async () => {
    const res = await api.getTraces(sessionId);
    setTraces(res.traces);
  };

  useEffect(() => {
    void loadTraces();
  }, []);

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
            taskId: (inter.task_id as string) || null,
            needsConfirmation: Boolean(inter.needs_confirmation),
            audioB64: chunks[0]?.audio_b64,
          },
        ]);
      } else {
        const res = await api.interactText({
          text: clean,
          session_id: sessionId,
          wait_for_completion: true,
        });
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            text: String(res.reply || ""),
            modality: "text",
            taskId: (res.task_id as string) || null,
            needsConfirmation: Boolean(res.needs_confirmation),
          },
        ]);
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
        <div className="border-b border-slate-800 p-3">
          <div className="mb-2 text-slate-400">典型业务指令快捷测试</div>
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

        <div className="flex-1 space-y-3 overflow-y-auto p-4 min-h-[340px] max-h-[52vh]">
          {messages.length === 0 && (
            <div className="text-slate-400">
              输入自然语言或点击上方典型场景按钮，测试意图路由、任务规划、高风险确认与物理后置核验闭环。
            </div>
          )}
          {messages.map((m, i) => (
            <div key={i} className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}>
              <div
                className={`max-w-[85%] rounded-xl px-3.5 py-2.5 ${
                  m.role === "user"
                    ? "bg-sky-600/30 text-sky-100 border border-sky-500/40"
                    : "bg-slate-800/90 text-slate-100 border border-slate-700"
                }`}
              >
                <div className="mb-0.5 text-[10px] text-slate-400">
                  {m.role === "user" ? "用户" : "ReBot Agent"} · {m.modality}
                </div>
                <div className="whitespace-pre-wrap">{m.text}</div>
                {m.audioB64 && (
                  <button
                    onClick={() => playAudio(m.audioB64!)}
                    className="mt-1.5 inline-flex items-center gap-1 rounded bg-slate-700 px-2 py-0.5 text-[11px] text-sky-300"
                  >
                    <Volume2 className="h-3 w-3" /> 播放 TTS 反馈
                  </button>
                )}
                {m.needsConfirmation && (
                  <div className="mt-2 flex gap-2">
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
          <button
            disabled={sending}
            onClick={() => void sendText(input, "text")}
            className="inline-flex items-center gap-1 rounded-lg bg-sky-600 px-3.5 py-2 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
          >
            <Send className="h-3.5 w-3.5" /> 文本
          </button>
          <button
            disabled={sending}
            onClick={() => void sendText(input || "帮我找到桌上的笔", "voice")}
            className="inline-flex items-center gap-1 rounded-lg bg-violet-600 px-3.5 py-2 font-medium text-white hover:bg-violet-500 disabled:opacity-50"
          >
            <Mic className="h-3.5 w-3.5" /> 语音流
          </button>
        </div>
      </div>

      {/* Trace & Latency Panel */}
      <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
        <h3 className="text-sm font-semibold">全链路推理、规划与耗时追踪</h3>
        <div className="space-y-2.5 max-h-[64vh] overflow-y-auto pr-1">
          {traces.length === 0 ? (
            <div className="text-slate-400">发送指令后展示意图分类、路由模型、任务 ID 与延迟统计。</div>
          ) : (
            [...traces].reverse().map((tr, idx) => (
              <div key={idx} className="rounded-lg border border-slate-800 bg-slate-950/80 p-2.5 space-y-1">
                <div className="font-medium text-slate-200">{String(tr.user_text)}</div>
                <pre className="overflow-auto font-mono text-[10px] text-slate-400">
                  {JSON.stringify(
                    {
                      intent: tr.intent,
                      planning: tr.planning,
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

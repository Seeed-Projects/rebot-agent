import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Bot,
  Camera,
  Cpu,
  ListChecks,
  MessageSquareCode,
  Mic,
  OctagonAlert,
  PlugZap,
  ShieldAlert,
  Wrench,
} from "lucide-react";
import {
  api,
  type SubagentJob,
  type SubagentStatusPayload,
  type SystemOverview,
  type VoiceHardwareStatus,
  type WorldPayload,
} from "./api/client";
import { StatusBadge } from "./components/StatusBadge";
import { VoiceStateIndicator, getVoiceStateMeta } from "./components/VoiceStateIndicator";
import { AgentPage } from "./pages/AgentPage";
import { CalibrationPage } from "./pages/CalibrationPage";
import { HardwarePage } from "./pages/HardwarePage";
import { OverviewPage } from "./pages/OverviewPage";
import { PlaygroundPage } from "./pages/PlaygroundPage";
import { SafetyLogsPage } from "./pages/SafetyLogsPage";
import { SkillsPage } from "./pages/SkillsPage";
import { TasksPage } from "./pages/TasksPage";
import { VoicePage } from "./pages/VoicePage";

type TabId = "overview" | "hardware" | "agent" | "voice" | "skills" | "calibration" | "tasks" | "playground" | "safety";

const NAV_ITEMS: Array<{ id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "overview", label: "系统概览", icon: Activity },
  { id: "hardware", label: "设备硬件", icon: Cpu },
  { id: "agent", label: "Agent 与 MCP", icon: PlugZap },
  { id: "voice", label: "语音通道", icon: Mic },
  { id: "skills", label: "工具与技能", icon: Wrench },
  { id: "calibration", label: "相机标定", icon: Camera },
  { id: "tasks", label: "任务管理", icon: ListChecks },
  { id: "playground", label: "交互调试", icon: MessageSquareCode },
  { id: "safety", label: "安全与日志", icon: ShieldAlert },
];

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabId>("overview");
  const [overview, setOverview] = useState<SystemOverview | null>(null);
  const [world, setWorld] = useState<WorldPayload | null>(null);
  const [voiceHw, setVoiceHw] = useState<VoiceHardwareStatus | null>(null);
  const [subagentStatus, setSubagentStatus] = useState<SubagentStatusPayload | null>(null);
  const [wsConnected, setWsConnected] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const [ov, w] = await Promise.all([api.getOverview(), api.getWorld()]);
      setOverview(ov);
      setWorld(w);
      if (ov.voice_hw) {
        setVoiceHw(ov.voice_hw);
      }
      if (ov.subagent) {
        setSubagentStatus(ov.subagent);
      }
    } catch {
      // Keep previous state during transient reconnect
    }
  }, []);

  useEffect(() => {
    void refresh();
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/events`);
    ws.onopen = () => setWsConnected(true);
    ws.onclose = () => setWsConnected(false);
    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.voice_hw) {
          setVoiceHw(msg.voice_hw as VoiceHardwareStatus);
        }
        if (msg.subagent) {
          setSubagentStatus(msg.subagent as SubagentStatusPayload);
        }
        if (msg.type === "event" && msg.event?.topic === "voice.hardware_state" && msg.event?.payload) {
          setVoiceHw(msg.event.payload as VoiceHardwareStatus);
          return;
        }
        if (
          msg.type === "event" &&
          typeof msg.event?.topic === "string" &&
          msg.event.topic.startsWith("agent.subagent_") &&
          msg.event?.payload?.job
        ) {
          const job = msg.event.payload.job as SubagentJob;
          const isTerminal = ["SUCCEEDED", "FAILED", "CANCELLED", "TIMED_OUT"].includes(job.state);
          setSubagentStatus((prev) => {
            const prevRecent = (prev?.recent_jobs || []).filter((j) => j.job_id !== job.job_id);
            return {
              has_active: !isTerminal,
              active_job: isTerminal ? null : job,
              recent_jobs: isTerminal ? [job, ...prevRecent].slice(0, 8) : prevRecent,
            };
          });
          return;
        }
        if (msg.type === "telemetry" || msg.type === "event") {
          void refresh();
        }
      } catch {
        // ignore malformed message
      }
    };
    const fallbackTimer = setInterval(() => void refresh(), 3000);
    return () => {
      clearInterval(fallbackTimer);
      ws.close();
    };
  }, [refresh]);

  const handleGlobalEstop = async () => {
    await api.triggerEstop("顶部全局软件急停按钮触发");
    await refresh();
  };

  const handleQuickHarnessSwitch = async (harnessId: string) => {
    try {
      await api.switchAgentHarness(harnessId, "cancel_active");
      await refresh();
    } catch {
      setTab("agent");
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Top Global Bar with Persistent Safety Status & E-STOP */}
      <header className="sticky top-0 z-20 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/95 px-5 py-3 backdrop-blur">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-sky-500/20 text-sky-400">
            <Bot className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight">ReBot Agent — Seeed reBot Arm B601</div>
            <div className="text-[11px] text-slate-400">
              具身智能机械臂框架 · {wsConnected ? "WebSocket 实时同步" : "轮询模式"}
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {overview?.agent && (
            <div className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/30 bg-sky-500/10 px-2.5 py-1 text-[11px] text-sky-200">
              <PlugZap className="h-3.5 w-3.5 text-sky-400" />
              <select
                value={overview.agent.active_harness}
                onChange={(e) => void handleQuickHarnessSwitch(e.target.value)}
                className="bg-transparent font-mono text-[11px] text-sky-200 focus:outline-none cursor-pointer"
                title="快速切换外部 Agent Harness"
              >
                {overview.agent.available_harnesses.map((hid) => (
                  <option key={hid} value={hid} className="bg-slate-900 text-slate-100">
                    {hid}
                  </option>
                ))}
              </select>
            </div>
          )}
          <VoiceStateIndicator hw={voiceHw} variant="pill" onClick={() => setTab("hardware")} />
          {overview && <StatusBadge value={overview.safety.state} />}
          <button
            onClick={handleGlobalEstop}
            className="inline-flex items-center gap-1.5 rounded-lg bg-red-600 px-3.5 py-1.5 text-xs font-bold text-white shadow-lg shadow-red-900/40 hover:bg-red-500"
          >
            <OctagonAlert className="h-4 w-4" /> 软件急停 E-STOP
          </button>
        </div>
      </header>

      <div className="flex flex-1 flex-col md:flex-row">
        {/* Sidebar Navigation */}
        <aside className="w-full md:w-52 border-b md:border-b-0 md:border-r border-slate-800 bg-slate-900/50 p-3">
          <nav className="flex md:flex-col gap-1 overflow-x-auto">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setTab(item.id)}
                  className={`flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium whitespace-nowrap transition ${
                    active
                      ? "bg-sky-500/20 text-sky-300 border border-sky-500/40"
                      : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200 border border-transparent"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  <span className="flex-1 text-left">{item.label}</span>
                  {(item.id === "hardware" || item.id === "voice") && voiceHw?.listening && (() => {
                    const vm = getVoiceStateMeta(voiceHw);
                    return (
                      <span
                        className={`inline-flex h-2 w-2 rounded-full ${vm.dotCls} ${vm.pulse ? "animate-pulse" : ""}`}
                        title={vm.title}
                      />
                    );
                  })()}
                </button>
              );
            })}
          </nav>
        </aside>

        {/* Main Workspace */}
        <main className="flex-1 p-5 overflow-y-auto">
          {tab === "overview" && (
            <OverviewPage
              overview={overview}
              world={world}
              onRefresh={refresh}
              onOpenAgent={() => setTab("agent")}
              onOpenHardware={() => setTab("hardware")}
            />
          )}
          {tab === "hardware" && (
            <HardwarePage
              overview={overview}
              liveVoiceHw={voiceHw}
              onRefresh={refresh}
              onOpenVoiceSettings={() => setTab("voice")}
            />
          )}
          {tab === "agent" && <AgentPage onRefreshGlobal={refresh} />}
          {tab === "voice" && (
            <VoicePage liveHwStatus={voiceHw} onOpenHardware={() => setTab("hardware")} />
          )}
          {tab === "skills" && <SkillsPage />}
          {tab === "calibration" && (
            <CalibrationPage onRefreshGlobal={refresh} onOpenHardware={() => setTab("hardware")} />
          )}
          {tab === "tasks" && <TasksPage />}
          {tab === "playground" && (
            <PlaygroundPage onRefresh={refresh} liveSubagent={subagentStatus} />
          )}
          {tab === "safety" && <SafetyLogsPage onRefresh={refresh} />}
        </main>
      </div>
    </div>
  );
};

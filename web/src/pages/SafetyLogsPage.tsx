import React, { useEffect, useState } from "react";
import { OctagonAlert, RotateCcw, ShieldCheck } from "lucide-react";
import { api, type LogEntry, type SafetyStatus } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";

export const SafetyLogsPage: React.FC<{ onRefresh: () => void }> = ({ onRefresh }) => {
  const [safety, setSafety] = useState<SafetyStatus | null>(null);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [category, setCategory] = useState("");
  const [level, setLevel] = useState("");
  const [search, setSearch] = useState("");
  const [feedback, setFeedback] = useState("");

  const load = async () => {
    const [s, l] = await Promise.all([
      api.getSafetyStatus(),
      api.getLogs({ category: category || undefined, level: level || undefined, search: search || undefined }),
    ]);
    setSafety(s);
    setLogs(l.logs);
  };

  useEffect(() => {
    void load();
  }, [category, level]);

  const handleReset = async () => {
    const res = await api.resetSafety();
    setFeedback(`${res.ok ? "复位成功" : "复位拒绝"}：${res.message}`);
    await load();
    onRefresh();
  };

  return (
    <div className="space-y-5 text-xs">
      {/* Safety Control Deck */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold">独立安全监督器 (SafetySupervisor)</h3>
            {safety && <StatusBadge value={safety.state} />}
          </div>

          {safety && (
            <div className="grid grid-cols-2 gap-2 rounded-lg bg-slate-950/80 p-3 font-mono text-[11px] text-slate-300">
              <div>监控频率: {safety.monitor_hz_target} Hz</div>
              <div>采样间隔: {safety.last_monitor_interval_ms} ms</div>
              <div>事件→停机命令: {safety.last_stop_metrics.event_to_stop_cmd_ms ?? "-"} ms</div>
              <div>事件→停稳静止: {safety.last_stop_metrics.event_to_rest_ms ?? "-"} ms</div>
              <div>停止距离: {safety.last_stop_metrics.stopping_distance_mm ?? "-"} mm</div>
              <div>运动资源封锁: {safety.motion_blocked ? "已封锁" : "放行"}</div>
            </div>
          )}

          <div className="flex flex-wrap gap-2">
            <button
              onClick={async () => {
                await api.softStop();
                setFeedback("已发送软件软停（等待停稳确认）。");
                await load();
                onRefresh();
              }}
              className="rounded-lg bg-amber-600 px-3 py-1.5 font-medium text-white hover:bg-amber-500"
            >
              软件软停 (Soft-Stop)
            </button>
            <button
              onClick={async () => {
                await api.triggerEstop();
                setFeedback("已触发软件急停锁存 (ESTOP_LATCHED)。");
                await load();
                onRefresh();
              }}
              className="inline-flex items-center gap-1 rounded-lg bg-red-600 px-3 py-1.5 font-semibold text-white hover:bg-red-500"
            >
              <OctagonAlert className="h-4 w-4" /> 紧急停止 (E-STOP)
            </button>
            <button
              onClick={handleReset}
              className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500"
            >
              <RotateCcw className="h-3.5 w-3.5" /> 人工授权复位
            </button>
          </div>

          {safety?.simulation_mode && (
            <div className="flex flex-wrap items-center gap-2 border-t border-slate-800 pt-2">
              <span className="text-slate-400">模拟障碍物注入:</span>
              <button
                onClick={async () => {
                  await api.simObstacle("inject", 0.24);
                  await load();
                  onRefresh();
                }}
                className="rounded bg-amber-500/20 px-2.5 py-1 text-amber-200 hover:bg-amber-500/30"
              >
                预警区 (0.24m)
              </button>
              <button
                onClick={async () => {
                  await api.simObstacle("inject", 0.1);
                  await load();
                  onRefresh();
                }}
                className="rounded bg-rose-500/20 px-2.5 py-1 text-rose-200 hover:bg-rose-500/30"
              >
                停机区 (0.10m)
              </button>
              <button
                onClick={async () => {
                  await api.simObstacle("clear");
                  await load();
                  onRefresh();
                }}
                className="rounded bg-slate-800 px-2.5 py-1 text-slate-200 hover:bg-slate-700"
              >
                清除障碍物
              </button>
            </div>
          )}

          {feedback && <div className="rounded bg-slate-950 p-2 text-sky-300">{feedback}</div>}
        </div>

        {/* Recent Safety Incidents */}
        <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="flex items-center gap-1.5 text-sm font-semibold">
            <ShieldCheck className="h-4 w-4 text-emerald-400" /> 安全状态迁移与告警事件
          </h3>
          <div className="max-h-60 space-y-1.5 overflow-y-auto pr-1">
            {(safety?.recent_incidents || []).length === 0 ? (
              <div className="text-slate-400">暂无安全异常事件。</div>
            ) : (
              [...(safety?.recent_incidents || [])].reverse().map((inc) => (
                <div key={inc.incident_id} className="rounded border border-slate-800 bg-slate-950/80 p-2">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-slate-300">
                      {inc.previous_state} → {inc.new_state}
                    </span>
                    <StatusBadge value={inc.new_state} />
                  </div>
                  <div className="mt-1 text-slate-400">
                    [{inc.source}] {inc.reason}
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Structured Redacted Logs */}
      <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold">系统 / 任务 / 模型 / 安全运行日志（已自动脱敏）</h3>
          <div className="flex flex-wrap gap-2">
            <select
              value={category}
              onChange={(e) => setCategory(e.target.value)}
              className="rounded border border-slate-700 bg-slate-950 px-2 py-1"
            >
              <option value="">全部分类</option>
              <option value="system">system</option>
              <option value="task">task</option>
              <option value="model">model</option>
              <option value="safety">safety</option>
              <option value="skill">skill</option>
            </select>
            <select
              value={level}
              onChange={(e) => setLevel(e.target.value)}
              className="rounded border border-slate-700 bg-slate-950 px-2 py-1"
            >
              <option value="">全部级别</option>
              <option value="INFO">INFO</option>
              <option value="WARNING">WARNING</option>
              <option value="ERROR">ERROR</option>
            </select>
            <input
              placeholder="关键字搜索..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") void load();
              }}
              className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1"
            />
            <button onClick={load} className="rounded bg-slate-800 px-3 py-1 hover:bg-slate-700">
              查询
            </button>
          </div>
        </div>
        <div className="max-h-72 overflow-y-auto rounded-lg bg-slate-950 p-2 font-mono text-[11px] space-y-1">
          {logs.map((entry, idx) => (
            <div key={idx} className="flex gap-2 border-b border-slate-900 pb-1">
              <span className="text-slate-500">{new Date(entry.timestamp * 1000).toLocaleTimeString()}</span>
              <span
                className={
                  entry.level === "ERROR"
                    ? "text-rose-400"
                    : entry.level === "WARNING"
                      ? "text-amber-300"
                      : "text-emerald-400"
                }
              >
                [{entry.level}]
              </span>
              <span className="text-sky-400">[{entry.category}]</span>
              <span className="text-slate-200 break-all">{entry.message}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

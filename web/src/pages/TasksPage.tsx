import React, { useEffect, useState } from "react";
import { CheckCircle2, Pause, Play, RefreshCw, XCircle } from "lucide-react";
import { api, type TaskRecord } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";

export const TasksPage: React.FC = () => {
  const [tasks, setTasks] = useState<TaskRecord[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [actionMsg, setActionMsg] = useState("");

  const load = async () => {
    const res = await api.getTasks();
    setTasks(res.tasks);
    if (!selectedId && res.tasks.length > 0) {
      setSelectedId(res.tasks[0].task_id);
    }
  };

  useEffect(() => {
    void load();
    const timer = setInterval(() => void load(), 1500);
    return () => clearInterval(timer);
  }, []);

  const selected = tasks.find((t) => t.task_id === selectedId) || tasks[0] || null;

  const act = async (fn: () => Promise<unknown>, label: string) => {
    try {
      await fn();
      setActionMsg(`已执行：${label}`);
      await load();
    } catch (err) {
      setActionMsg(`操作失败：${String(err)}`);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-5 text-xs">
      <div className="lg:col-span-2 space-y-2">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold">任务列表与执行历史</h3>
          <button
            onClick={load}
            className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-1 text-slate-300 hover:bg-slate-700"
          >
            <RefreshCw className="h-3.5 w-3.5" /> 刷新
          </button>
        </div>
        <div className="space-y-2 max-h-[68vh] overflow-y-auto pr-1">
          {tasks.length === 0 ? (
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-slate-400">
              暂无任务记录，可前往“交互调试”页面下发自然语言指令。
            </div>
          ) : (
            tasks.map((t) => (
              <div
                key={t.task_id}
                onClick={() => setSelectedId(t.task_id)}
                className={`cursor-pointer rounded-xl border p-3 transition ${
                  selected?.task_id === t.task_id
                    ? "border-sky-500/60 bg-sky-500/10"
                    : "border-slate-800 bg-slate-900/70 hover:bg-slate-800/50"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate font-medium text-slate-100">{t.goal}</span>
                  <StatusBadge value={t.state} />
                </div>
                <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-400">
                  <span className="font-mono">{t.task_id}</span>
                  <span>
                    来源: {t.source} · 进度 {Math.round(t.progress * 100)}%
                  </span>
                </div>
              </div>
            ))
          )}
        </div>
      </div>

      <div className="lg:col-span-3 space-y-4">
        {selected ? (
          <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <h3 className="text-base font-semibold text-slate-100">{selected.goal}</h3>
                <div className="mt-0.5 font-mono text-[11px] text-slate-400">
                  {selected.task_id} · 重规划次数: {selected.replan_count}
                </div>
              </div>
              <StatusBadge value={selected.state} />
            </div>

            {selected.failure_reason && (
              <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 text-rose-200">
                失败/中止原因：{selected.failure_reason}
              </div>
            )}

            {/* Controls */}
            <div className="flex flex-wrap gap-2">
              {selected.state === "AWAITING_CONFIRM" && (
                <>
                  <button
                    onClick={() => act(() => api.confirmTask(selected.task_id, true), "确认执行")}
                    className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5" /> 确认高风险操作
                  </button>
                  <button
                    onClick={() => act(() => api.confirmTask(selected.task_id, false), "拒绝执行")}
                    className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-3 py-1.5 font-medium text-white hover:bg-rose-500"
                  >
                    <XCircle className="h-3.5 w-3.5" /> 拒绝并取消
                  </button>
                </>
              )}
              {selected.state === "RUNNING" && (
                <button
                  onClick={() => act(() => api.pauseTask(selected.task_id), "暂停任务")}
                  className="inline-flex items-center gap-1 rounded-lg bg-amber-600 px-3 py-1.5 font-medium text-white hover:bg-amber-500"
                >
                  <Pause className="h-3.5 w-3.5" /> 暂停
                </button>
              )}
              {selected.state === "PAUSED" && (
                <button
                  onClick={() => act(() => api.resumeTask(selected.task_id), "安全恢复任务")}
                  className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500"
                >
                  <Play className="h-3.5 w-3.5" /> 安全恢复
                </button>
              )}
              {["RUNNING", "PAUSED", "READY", "AWAITING_CONFIRM"].includes(selected.state) && (
                <button
                  onClick={() => act(() => api.cancelTask(selected.task_id), "取消并停稳")}
                  className="inline-flex items-center gap-1 rounded-lg bg-rose-600/80 px-3 py-1.5 font-medium text-white hover:bg-rose-600"
                >
                  <XCircle className="h-3.5 w-3.5" /> 取消任务（停稳确认）
                </button>
              )}
            </div>
            {actionMsg && <div className="text-sky-300">{actionMsg}</div>}

            {/* DAG Steps Flow */}
            <div className="space-y-2.5">
              <div className="text-slate-400 font-medium">结构化 DAG 任务计划与后置核验流程</div>
              {selected.plan.steps.map((step, idx) => {
                const rec = selected.steps[step.step_id];
                return (
                  <div
                    key={step.step_id}
                    className="rounded-lg border border-slate-800 bg-slate-950/80 p-3 space-y-1"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="font-medium text-slate-100">
                        {idx + 1}. {step.title}{" "}
                        <span className="font-mono text-[11px] text-sky-400">({step.skill_id})</span>
                      </div>
                      <StatusBadge value={rec?.state || "PENDING"} />
                    </div>
                    <div className="flex flex-wrap gap-3 text-[11px] text-slate-400">
                      <span>依赖: {step.depends_on.length ? step.depends_on.join(", ") : "无"}</span>
                      <span>耗时: {rec?.duration_ms != null ? `${rec.duration_ms} ms` : "-"}</span>
                      {rec?.verification_outcome && (
                        <span className="text-emerald-300">传感核验: {rec.verification_outcome}</span>
                      )}
                      {rec?.error_code && rec.error_code !== "OK" && (
                        <span className="text-rose-300">错误码: {rec.error_code}</span>
                      )}
                    </div>
                    {rec?.message && <div className="text-[11px] text-slate-300">{rec.message}</div>}
                  </div>
                );
              })}
            </div>
          </div>
        ) : (
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-slate-400">
            请选择左侧任务查看 DAG 详情。
          </div>
        )}
      </div>
    </div>
  );
};

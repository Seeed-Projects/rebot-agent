import React from "react";
import { Cpu, PlugZap, RefreshCw, ShieldAlert, Wrench } from "lucide-react";
import { api, type SystemOverview, type WorldPayload } from "../api/client";
import { DeskMap } from "../components/DeskMap";
import { StatusBadge } from "../components/StatusBadge";

interface Props {
  overview: SystemOverview | null;
  world: WorldPayload | null;
  onRefresh: () => void;
  onOpenAgent?: () => void;
  onOpenHardware?: () => void;
}

export const OverviewPage: React.FC<Props> = ({
  overview,
  world,
  onRefresh,
  onOpenAgent,
  onOpenHardware,
}) => {
  if (!overview) {
    return <div className="p-6 text-slate-400">正在加载系统概览...</div>;
  }

  const activeTask = overview.active_tasks[0];
  const arm = overview.world_summary.arm;
  const hwProfile = overview.hardware_profile;
  const peripheralList = hwProfile ? Object.values(hwProfile.peripherals) : [];
  const installedCount = peripheralList.filter((p) => p.installed).length;
  const onlineCount = peripheralList.filter((p) => p.installed && p.status === "online").length;

  const handleResetScene = async () => {
    await api.simResetScene();
    onRefresh();
  };

  return (
    <div className="space-y-5">
      {/* Top KPI Cards */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
        <div
          onClick={onOpenHardware}
          className="cursor-pointer rounded-xl border border-slate-800 bg-slate-900/70 p-4 transition hover:border-sky-500/40"
        >
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>机械臂与外设状态</span>
            <Wrench className="h-4 w-4 text-sky-400" />
          </div>
          <div className="mt-2 flex items-center gap-2">
            <span className="text-lg font-semibold">{overview.system.arm_online ? "在线就绪" : "离线"}</span>
            <StatusBadge value={overview.system.is_simulation ? "SIMULATION" : "HARDWARE"} />
          </div>
          <div className="mt-1 text-xs text-slate-400">
            {overview.system.hardware_model} · 在线外设 {onlineCount}/{installedCount}
          </div>
          {!overview.system.arm_online && overview.system.arm_connect_error && (
            <div
              className="mt-1 truncate text-[11px] text-rose-300"
              title={overview.system.arm_connect_error}
            >
              离线原因：{overview.system.arm_connect_error}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>独立安全状态</span>
            <ShieldAlert className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 flex items-center gap-2">
            <StatusBadge value={overview.safety.state} />
            <span className="text-xs text-slate-400">{overview.safety.monitor_hz_target}Hz 独立监控</span>
          </div>
          <div className="mt-1 truncate text-xs text-slate-400" title={overview.safety.reason}>
            {overview.safety.reason}
          </div>
        </div>

        <div
          onClick={onOpenAgent}
          className="cursor-pointer rounded-xl border border-slate-800 bg-slate-900/70 p-4 transition hover:border-sky-500/40"
        >
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Agent 引擎 & 外设能力</span>
            <PlugZap className="h-4 w-4 text-sky-400" />
          </div>
          <div className="mt-2 flex items-center gap-2">
            <span className="font-mono text-base font-semibold text-sky-300">
              {overview.agent?.active_harness || "pydantic_ai"}
            </span>
            <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
              外设 {installedCount}/{peripheralList.length}
            </span>
          </div>
          <div className="mt-1 truncate text-xs text-slate-400">
            可用能力：{hwProfile?.available_capabilities.join(", ") || "-"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>系统资源占用</span>
            <Cpu className="h-4 w-4 text-violet-400" />
          </div>
          <div className="mt-2 text-lg font-semibold">
            RSS {overview.resources.process_rss_mb.toFixed(1)} MB
          </div>
          <div className="mt-1 text-xs text-slate-400">
            系统 CPU {overview.resources.system_cpu_percent}% · 内存 {overview.resources.system_memory_percent}%
          </div>
        </div>
      </div>

      {/* Quick Link Banner to Unified Hardware Devices Page */}
      {onOpenHardware && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-2.5 text-xs">
          <div className="flex flex-wrap items-center gap-2 text-slate-300">
            <Cpu className="h-4 w-4 text-sky-400 shrink-0" />
            <span>
              机械臂各关节位置/校零、USB 摄像头设备号预览与 ReSpeaker XVF3800 麦阵控制已统一归入「设备硬件」页。
            </span>
          </div>
          <button
            type="button"
            onClick={onOpenHardware}
            className="rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1 font-medium text-sky-200 hover:bg-sky-500/25"
          >
            打开设备硬件页 →
          </button>
        </div>
      )}

      {/* Main Split: 2D Desk Map + Active Task / Arm Telemetry */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div className="lg:col-span-2 space-y-3">
          <DeskMap world={world} onWorkspaceChanged={onRefresh} />
          {overview.system.is_simulation && (
            <div className="flex items-center justify-between rounded-lg border border-amber-500/30 bg-amber-500/10 px-4 py-2 text-xs text-amber-200">
              <span>
                当前处于桌面仿真模式（SIMULATION），Layer-1 真实硬件安全核验状态：
                {overview.safety.layer1_safety_record.verified ? "已核验" : "待实机核验"}。
              </span>
              <button
                onClick={handleResetScene}
                className="inline-flex items-center gap-1 rounded bg-amber-500/20 px-2.5 py-1 font-medium text-amber-100 hover:bg-amber-500/30"
              >
                <RefreshCw className="h-3.5 w-3.5" /> 重置模拟桌面
              </button>
            </div>
          )}
        </div>

        <div className="space-y-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h3 className="text-sm font-semibold text-slate-200">当前活跃任务</h3>
            {activeTask ? (
              <div className="mt-3 space-y-2 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-medium text-slate-100">{activeTask.goal}</span>
                  <StatusBadge value={activeTask.state} />
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full bg-sky-500 transition-all"
                    style={{ width: `${Math.round(activeTask.progress * 100)}%` }}
                  />
                </div>
                <div className="text-slate-400">进度 {Math.round(activeTask.progress * 100)}%</div>
              </div>
            ) : (
              <div className="mt-3 text-xs text-slate-400">当前无运行中任务，机械臂处于空闲待命状态。</div>
            )}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs space-y-2">
            <h3 className="text-sm font-semibold text-slate-200">机械臂与夹爪传感遥测</h3>
            <div className="grid grid-cols-3 gap-2 font-mono text-slate-300">
              <div>X: {arm.ee_pose.x.toFixed(3)}m</div>
              <div>Y: {arm.ee_pose.y.toFixed(3)}m</div>
              <div>Z: {arm.ee_pose.z.toFixed(3)}m</div>
            </div>
            <div className="flex items-center justify-between text-slate-400">
              <span>夹爪开度: {(overview.world_summary.gripper_feedback.open_ratio * 100).toFixed(0)}%</span>
              <span>
                持物观测:{" "}
                <strong
                  className={
                    overview.world_summary.gripper_feedback.is_holding_detected ? "text-emerald-400" : "text-slate-300"
                  }
                >
                  {overview.world_summary.gripper_feedback.is_holding_detected
                    ? overview.world_summary.gripper_feedback.held_object_hint || "已夹持"
                    : "空爪"}
                </strong>
              </span>
            </div>
            <div className="pt-1 border-t border-slate-800 flex items-center justify-between">
              <span className="text-slate-400">相机内外参标定状态:</span>
              {overview.calibration?.is_calibrated ? (
                <span className="rounded bg-emerald-500/20 px-2 py-0.5 font-medium text-emerald-300">
                  已标定 ({overview.calibration.active_bundle?.camera_mode === "monocular" ? "单目" : "双目"}) ·{" "}
                  {overview.calibration.active_bundle?.calibration_version}
                </span>
              ) : (
                <span className="rounded bg-amber-500/20 px-2 py-0.5 font-medium text-amber-200">
                  未标定（使用默认参数）
                </span>
              )}
            </div>
            <div className="pt-1 border-t border-slate-800">
              <div className="mb-1 text-slate-400">硬件资源锁状态:</div>
              <div className="flex flex-wrap gap-1.5">
                {Object.entries(overview.locks).map(([res, holder]) => (
                  <span
                    key={res}
                    className={`rounded px-2 py-0.5 font-mono text-[11px] ${
                      holder ? "bg-sky-500/20 text-sky-300" : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    {res}: {holder || "free"}
                  </span>
                ))}
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
            <h3 className="mb-2 text-sm font-semibold text-slate-200">核心延迟遥测 (P50 / P95)</h3>
            {Object.keys(overview.metrics).length === 0 ? (
              <div className="text-slate-400">执行交互或任务后自动采集单调时钟指标。</div>
            ) : (
              <div className="space-y-1.5 font-mono">
                {Object.values(overview.metrics)
                  .slice(0, 6)
                  .map((m) => (
                    <div key={m.name} className="flex justify-between text-slate-300">
                      <span className="truncate pr-2 text-slate-400">{m.name}</span>
                      <span>
                        {m.p50 ?? "-"} / {m.p95 ?? "-"} {m.unit}
                      </span>
                    </div>
                  ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

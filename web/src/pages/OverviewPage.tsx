import React, { useState } from "react";
import { Cpu, PlugZap, Plus, Radar, RefreshCw, RotateCcw, ShieldAlert, Trash2, Wrench } from "lucide-react";
import { api, type SystemOverview, type WorldPayload } from "../api/client";
import { ArmMotorsPanel } from "../components/ArmMotorsPanel";
import { DeskMap } from "../components/DeskMap";
import { StatusBadge } from "../components/StatusBadge";

interface Props {
  overview: SystemOverview | null;
  world: WorldPayload | null;
  onRefresh: () => void;
  onOpenAgent?: () => void;
}

export const OverviewPage: React.FC<Props> = ({ overview, world, onRefresh, onOpenAgent }) => {
  const [hwBusy, setHwBusy] = useState(false);
  const [hwNotice, setHwNotice] = useState<string | null>(null);
  const [customId, setCustomId] = useState("");
  const [customLabel, setCustomLabel] = useState("");
  const [customCaps, setCustomCaps] = useState("");

  if (!overview) {
    return <div className="p-6 text-slate-400">正在加载系统概览...</div>;
  }

  const activeTask = overview.active_tasks[0];
  const arm = overview.world_summary.arm;
  const hwProfile = overview.hardware_profile;
  const peripheralList = hwProfile ? Object.values(hwProfile.peripherals) : [];
  const installedCount = peripheralList.filter((p) => p.installed).length;

  const handleResetScene = async () => {
    await api.simResetScene();
    onRefresh();
  };

  const handleTogglePeripheral = async (pid: string, nextInstalled: boolean) => {
    setHwBusy(true);
    setHwNotice(null);
    try {
      const res = await api.updateHardwareProfile([{ peripheral_id: pid, installed: nextInstalled }]);
      const blocked = res.unavailable_tools.length;
      setHwNotice(
        `已${nextInstalled ? "启用装配" : "设为未装配"}「${pid}」；MCP 工具与 6 段 Context 已实时同步（当前受限工具 ${blocked} 个）。`
      );
      onRefresh();
    } catch (err) {
      setHwNotice(`更新外设失败：${String(err)}`);
    } finally {
      setHwBusy(false);
    }
  };

  const handleProbeHardware = async () => {
    setHwBusy(true);
    setHwNotice(null);
    try {
      await api.probeHardware();
      setHwNotice("已完成本机摄像头 / ReSpeaker 麦阵实时探测并同步硬件能力档案。");
      onRefresh();
    } catch (err) {
      setHwNotice(`探测失败：${String(err)}`);
    } finally {
      setHwBusy(false);
    }
  };

  const handleResetHardware = async () => {
    setHwBusy(true);
    setHwNotice(null);
    try {
      await api.resetHardwareProfile();
      setHwNotice("已恢复出厂默认硬件装配配置。");
      onRefresh();
    } finally {
      setHwBusy(false);
    }
  };

  const handleAddCustomPeripheral = async (e: React.FormEvent) => {
    e.preventDefault();
    const pid = customId.trim();
    if (!pid) return;
    setHwBusy(true);
    setHwNotice(null);
    try {
      const caps = customCaps
        .split(",")
        .map((c) => c.trim())
        .filter(Boolean);
      await api.updateHardwareProfile([
        {
          peripheral_id: pid,
          kind: "custom",
          label: customLabel.trim() || pid,
          installed: true,
          safety_critical: false,
          capabilities: caps.length > 0 ? caps : [pid],
        },
      ]);
      setCustomId("");
      setCustomLabel("");
      setCustomCaps("");
      setHwNotice(`已添加并装配自定义外设「${pid}」。`);
      onRefresh();
    } catch (err) {
      setHwNotice(`添加失败：${String(err)}`);
    } finally {
      setHwBusy(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Top KPI Cards */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>机械臂在线状态</span>
            <Wrench className="h-4 w-4 text-sky-400" />
          </div>
          <div className="mt-2 flex items-center gap-2">
            <span className="text-lg font-semibold">{overview.system.arm_online ? "在线就绪" : "离线"}</span>
            <StatusBadge value={overview.system.is_simulation ? "SIMULATION" : "HARDWARE"} />
          </div>
          <div className="mt-1 text-xs text-slate-400">
            {overview.system.hardware_model} · {overview.system.adapter}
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

      {/* Per-Motor Live Positions, Torque Control, Zero Calibration & Reconnect */}
      <ArmMotorsPanel onRefreshGlobal={onRefresh} />

      {/* Main Split: 2D Desk Map + Active Task / Arm Telemetry */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div className="lg:col-span-2 space-y-3">
          <DeskMap world={world} onWorkspaceChanged={onRefresh} />
          {overview.system.is_simulation && (
            <div className="flex items-center justify-between rounded-lg border border-amber-500/30 bg-amber-500/10 px-4 py-2 text-xs text-amber-200">
              <span>当前处于桌面仿真模式（SIMULATION），Layer-1 真实硬件安全核验状态：{overview.safety.layer1_safety_record.verified ? "已核验" : "待实机核验"}。</span>
              <button
                onClick={handleResetScene}
                className="inline-flex items-center gap-1 rounded bg-amber-500/20 px-2.5 py-1 font-medium text-amber-100 hover:bg-amber-500/30"
              >
                <RefreshCw className="h-3.5 w-3.5" /> 重置模拟桌面
              </button>
            </div>
          )}

          {/* Dynamic Hardware Attachment & Capability Profile Panel */}
          {hwProfile && (
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">
                    实际硬件装配与能力档案 (Hardware Profile)
                  </h3>
                  <p className="text-[11px] text-slate-400">
                    {hwProfile.summary_text} 未装配外设依赖的工具将自动从 MCP 隐藏，并在 ToolRuntime / DAG 校验门禁拦截。
                  </p>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    disabled={hwBusy}
                    onClick={() => void handleProbeHardware()}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-slate-700 disabled:opacity-50"
                  >
                    <Radar className="h-3.5 w-3.5 text-sky-400" /> 探测外设
                  </button>
                  <button
                    disabled={hwBusy}
                    onClick={() => void handleResetHardware()}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] text-slate-300 hover:bg-slate-700 disabled:opacity-50"
                  >
                    <RotateCcw className="h-3 w-3" /> 恢复默认
                  </button>
                </div>
              </div>

              {hwNotice && (
                <div className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-[11px] text-sky-200">
                  {hwNotice}
                </div>
              )}

              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 xl:grid-cols-3">
                {peripheralList.map((p) => {
                  const statusTone =
                    p.status === "online"
                      ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                      : p.status === "not_installed"
                        ? "border-slate-700 bg-slate-800/70 text-slate-400"
                        : "border-rose-500/40 bg-rose-500/10 text-rose-300";
                  return (
                    <div
                      key={p.peripheral_id}
                      className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 space-y-1.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div>
                          <div className="font-medium text-slate-100">{p.label}</div>
                          <div className="font-mono text-[10px] text-slate-500">{p.peripheral_id}</div>
                        </div>
                        <span className={`rounded-full border px-2 py-0.5 font-mono text-[10px] ${statusTone}`}>
                          {p.status}
                        </span>
                      </div>
                      <div className="flex flex-wrap gap-1">
                        {p.capabilities.map((cap) => (
                          <span
                            key={cap}
                            className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300"
                          >
                            {cap}
                          </span>
                        ))}
                      </div>
                      {p.reason && <div className="text-[10px] text-amber-300/90">{p.reason}</div>}
                      <div className="flex items-center justify-between pt-1 border-t border-slate-800/80">
                        <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer">
                          <input
                            type="checkbox"
                            disabled={hwBusy || p.peripheral_id === "arm"}
                            checked={p.installed}
                            onChange={(e) => void handleTogglePeripheral(p.peripheral_id, e.target.checked)}
                          />
                          <span>{p.installed ? "已装配" : "未装配"}</span>
                        </label>
                        {p.kind === "custom" && (
                          <button
                            disabled={hwBusy}
                            onClick={async () => {
                              await api.deleteHardwarePeripheral(p.peripheral_id);
                              onRefresh();
                            }}
                            className="text-rose-400 hover:text-rose-300"
                            title="删除自定义外设"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>

              <form onSubmit={(e) => void handleAddCustomPeripheral(e)} className="flex flex-wrap items-center gap-2 pt-1 border-t border-slate-800">
                <input
                  value={customId}
                  onChange={(e) => setCustomId(e.target.value)}
                  placeholder="自定义外设 ID，如 suction_cup"
                  className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-[11px] text-slate-100"
                />
                <input
                  value={customLabel}
                  onChange={(e) => setCustomLabel(e.target.value)}
                  placeholder="显示名称，如 真空吸盘"
                  className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] text-slate-100"
                />
                <input
                  value={customCaps}
                  onChange={(e) => setCustomCaps(e.target.value)}
                  placeholder="能力标签 (逗号分隔，留空同 ID)"
                  className="flex-1 min-w-[160px] rounded border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-[11px] text-slate-100"
                />
                <button
                  type="submit"
                  disabled={hwBusy || !customId.trim()}
                  className="inline-flex items-center gap-1 rounded bg-sky-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-sky-500 disabled:opacity-50"
                >
                  <Plus className="h-3 w-3" /> 添加外设
                </button>
              </form>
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
                <strong className={overview.world_summary.gripper_feedback.is_holding_detected ? "text-emerald-400" : "text-slate-300"}>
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

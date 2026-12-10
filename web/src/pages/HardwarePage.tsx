import React, { useState } from "react";
import { Cpu, Plus, Radar, RotateCcw, Trash2 } from "lucide-react";
import { api, type SystemOverview, type VoiceHardwareStatus } from "../api/client";
import { ArmMotorsPanel } from "../components/ArmMotorsPanel";
import { CameraDevicePanel } from "../components/CameraDevicePanel";
import { ReSpeakerConsolePanel } from "../components/ReSpeakerConsolePanel";

interface Props {
  overview: SystemOverview | null;
  liveVoiceHw: VoiceHardwareStatus | null;
  onRefresh: () => void;
  onOpenVoiceSettings?: () => void;
}

export const HardwarePage: React.FC<Props> = ({
  overview,
  liveVoiceHw,
  onRefresh,
  onOpenVoiceSettings,
}) => {
  const [hwBusy, setHwBusy] = useState(false);
  const [hwNotice, setHwNotice] = useState<string | null>(null);
  const [customId, setCustomId] = useState("");
  const [customLabel, setCustomLabel] = useState("");
  const [customCaps, setCustomCaps] = useState("");

  const hwProfile = overview?.hardware_profile ?? null;
  const peripheralList = hwProfile ? Object.values(hwProfile.peripherals) : [];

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
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold text-slate-100">
            <Cpu className="h-4 w-4 text-sky-400" /> 设备硬件状态与串口 / 外设配置
          </h2>
          <p className="text-xs text-slate-400">
            统一管理机械臂 CAN 电机、USB 摄像头与 ReSpeaker XVF3800 麦阵设备选择、实时遥测与外设装配清单（标定页、语音页与 MCP 工具自动复用此处配置）。
          </p>
        </div>
      </div>

      {/* (1) Arm Motors / Joint Live Positions, Serial Port & Zero Calibration */}
      <ArmMotorsPanel onRefreshGlobal={onRefresh} />

      {/* (2) USB Camera Device Selection, Capture Test & Live Stream Preview */}
      <CameraDevicePanel onRefreshGlobal={onRefresh} />

      {/* (3) ReSpeaker XVF3800 Hardware Audio Console, Device Selection & DoA */}
      <ReSpeakerConsolePanel
        liveHwStatus={liveVoiceHw}
        onRefreshGlobal={onRefresh}
        onOpenVoiceSettings={onOpenVoiceSettings}
      />

      {/* (4) Dynamic Hardware Attachment & Capability Profile */}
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
                type="button"
                disabled={hwBusy}
                onClick={() => void handleProbeHardware()}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-slate-700 disabled:opacity-50"
              >
                <Radar className="h-3.5 w-3.5 text-sky-400" /> 探测外设
              </button>
              <button
                type="button"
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
                        type="button"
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

          <form
            onSubmit={(e) => void handleAddCustomPeripheral(e)}
            className="flex flex-wrap items-center gap-2 pt-1 border-t border-slate-800"
          >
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
              placeholder="能力标签(逗号分隔)，如 suction"
              className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-[11px] text-slate-100"
            />
            <button
              type="submit"
              disabled={hwBusy || !customId.trim()}
              className="inline-flex items-center gap-1 rounded-lg bg-sky-600 px-3 py-1 font-medium text-white hover:bg-sky-500 disabled:opacity-50"
            >
              <Plus className="h-3.5 w-3.5" /> 添加外设
            </button>
          </form>
        </div>
      )}
    </div>
  );
};

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Crosshair,
  Gauge,
  Lock,
  PlugZap,
  Radar,
  RefreshCw,
  SlidersHorizontal,
  Unlock,
} from "lucide-react";
import { api, type ArmMotorsDiagnostics } from "../api/client";

interface Props {
  onRefreshGlobal: () => void;
}

export const ArmMotorsPanel: React.FC<Props> = ({ onRefreshGlobal }) => {
  const [diag, setDiag] = useState<ArmMotorsDiagnostics | null>(null);
  const [selectedPort, setSelectedPort] = useState<string>("auto");
  const [busy, setBusy] = useState(false);
  const [speedSaving, setSpeedSaving] = useState(false);
  const [speedDraft, setSpeedDraft] = useState<number | null>(null);
  const isDraggingSpeedRef = useRef(false);
  const [armSupportedConfirmed, setArmSupportedConfirmed] = useState(false);
  const [notice, setNotice] = useState<{ kind: "ok" | "err" | "warn"; text: string } | null>(null);

  const loadMotors = useCallback(async () => {
    try {
      const data = await api.getArmMotors();
      setDiag(data);
      if (data.speed_config && !isDraggingSpeedRef.current) {
        setSpeedDraft(data.speed_config.default_joint_velocity_rad_s);
      }
    } catch {
      // Keep previous snapshot during transient network hiccups
    }
  }, []);

  useEffect(() => {
    void loadMotors();
  }, [loadMotors]);

  // Poll faster during free-drive / zero calibration so manual joint movement updates smoothly
  useEffect(() => {
    const intervalMs = diag?.zero_mode ? 350 : 900;
    const timer = setInterval(() => void loadMotors(), intervalMs);
    return () => clearInterval(timer);
  }, [diag?.zero_mode, loadMotors]);

  const handleProbe = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const res = await api.probeArmMotors(selectedPort);
      setDiag(res.diagnostics);
      setNotice({ kind: "ok", text: "已完成零力矩只读探测并刷新各电机实时位置、力矩与温度。" });
      onRefreshGlobal();
    } catch (err) {
      setNotice({ kind: "err", text: String(err) });
    } finally {
      setBusy(false);
    }
  };

  const handleReconnect = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const res = await api.reconnectArm(selectedPort);
      setDiag(res.diagnostics);
      setNotice({ kind: res.ok ? "ok" : "err", text: res.message });
      onRefreshGlobal();
    } catch (err) {
      setNotice({ kind: "err", text: `重连失败：${String(err)}` });
    } finally {
      setBusy(false);
    }
  };

  const handleToggleTorque = async (enable: boolean) => {
    if (!enable && !armSupportedConfirmed) {
      setNotice({
        kind: "warn",
        text: "请先勾选下方安全确认框，确认机械臂已被扶稳或处于安全折叠位后再释放力矩。",
      });
      return;
    }
    setBusy(true);
    setNotice(null);
    try {
      const res = await api.setArmTorque(enable, armSupportedConfirmed);
      setDiag(res.diagnostics);
      setNotice({ kind: res.ok ? "ok" : "err", text: res.message });
      onRefreshGlobal();
    } catch (err) {
      setNotice({ kind: "err", text: `切换力矩状态失败：${String(err)}` });
    } finally {
      setBusy(false);
    }
  };

  const handleZeroJoints = async (joints: string[] | null, label: string) => {
    const confirmed = window.confirm(
      `确认执行【${label}】？\n\n` +
        `1. 校零过程中电机将保持失能（零力矩），请确认机械臂已扶稳或平放在目标零点姿态。\n` +
        `2. 当前各关节物理位置将被永久写入电机内部软件零位。\n\n` +
        `确定继续校零吗？`
    );
    if (!confirmed) return;

    setBusy(true);
    setNotice(null);
    try {
      const res = await api.zeroArmJoints(joints, true, selectedPort);
      setDiag(res.diagnostics);
      setNotice({ kind: res.ok ? "ok" : "err", text: res.message });
      onRefreshGlobal();
    } catch (err) {
      setNotice({ kind: "err", text: `校零失败：${String(err)}` });
    } finally {
      setBusy(false);
    }
  };

  const handleCalibrateGripper = async (endpoint: "closed" | "open") => {
    setBusy(true);
    setNotice(null);
    try {
      const res = await api.calibrateGripperEndpoint(endpoint);
      setDiag(res.diagnostics);
      setNotice({ kind: res.ok ? "ok" : "err", text: res.message });
      onRefreshGlobal();
    } catch (err) {
      setNotice({ kind: "err", text: `夹爪标定失败：${String(err)}` });
    } finally {
      setBusy(false);
    }
  };

  const handleCommitSpeed = async (targetRadS: number) => {
    setSpeedSaving(true);
    setNotice(null);
    try {
      const res = await api.updateArmSpeed(targetRadS);
      setDiag(res.diagnostics);
      setSpeedDraft(res.speed_config.default_joint_velocity_rad_s);
      setNotice({ kind: res.ok ? "ok" : "err", text: res.message });
      onRefreshGlobal();
    } catch (err) {
      setNotice({ kind: "err", text: `更新运动速度失败：${String(err)}` });
      if (diag?.speed_config) {
        setSpeedDraft(diag.speed_config.default_joint_velocity_rad_s);
      }
    } finally {
      isDraggingSpeedRef.current = false;
      setSpeedSaving(false);
    }
  };

  const motors = diag?.motors || [];
  const gripperMotor = motors.find((m) => m.name === "gripper");
  const speedCfg = diag?.speed_config;
  const minVel = speedCfg?.min_joint_velocity_rad_s ?? 0.1;
  const maxVel = speedCfg?.max_safe_joint_velocity_rad_s ?? 1.8;
  const activeVel = speedDraft ?? speedCfg?.default_joint_velocity_rad_s ?? 0.45;
  const activeDegS = (activeVel * 180) / Math.PI;
  const activePct = Math.round((activeVel / Math.max(maxVel, 0.01)) * 100);
  const speedPresets = [
    { label: "超慢", val: Math.min(maxVel, 0.25) },
    { label: "标准", val: Math.min(maxVel, 0.5) },
    { label: "较快", val: Math.min(maxVel, 0.9) },
    { label: "高速", val: Math.min(maxVel, 1.4) },
    { label: "上限", val: maxVel },
  ].filter((item, idx, arr) => idx === arr.findIndex((other) => Math.abs(other.val - item.val) < 0.01));

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs space-y-3">
      {/* Header & Connection Controls */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Gauge className="h-4 w-4 text-sky-400" />
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              各电机 / 关节实时位置状态与校零 (Motors & Zero Calibration)
            </h3>
            <p className="text-[11px] text-slate-400">
              实时监测 6 轴 + 夹爪位置/力矩/温度，支持零力矩手掰校零、单轴校零、夹爪开合标定与断线重连。
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {!diag?.is_simulation && (
            <select
              value={selectedPort}
              onChange={(e) => setSelectedPort(e.target.value)}
              disabled={busy}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-[11px] text-slate-200"
              title="选择达妙 USB-CAN 串口"
            >
              <option value="auto">auto (自动识别达妙 CAN)</option>
              {(diag?.available_ports || []).map((p) => (
                <option key={p.device} value={p.device}>
                  {p.device} · {p.manufacturer || p.product || "serial"}
                  {p.is_dm_candidate ? " [推荐 CAN]" : p.is_likely_non_can ? " [非CAN/摄像头]" : ""}
                </option>
              ))}
            </select>
          )}
          <button
            disabled={busy}
            onClick={() => void handleProbe()}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-slate-700 disabled:opacity-50"
            title="零力矩只读查询所有电机位置，绝不使能电机"
          >
            <Radar className="h-3.5 w-3.5 text-sky-400" /> 只读刷新
          </button>
          <button
            disabled={busy}
            onClick={() => void handleReconnect()}
            className="inline-flex items-center gap-1 rounded-lg border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-[11px] font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-50"
          >
            <PlugZap className="h-3.5 w-3.5" /> 重新连接
          </button>
        </div>
      </div>

      {/* Offline / Layer-1 Degraded Startup Alert */}
      {diag && (!diag.connected || diag.connect_error) && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-[11px] text-rose-200 space-y-1">
          <div className="flex items-center gap-1.5 font-semibold text-rose-100">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-rose-400" />
            <span>
              机械臂当前未连接（已降级安全启动，Web 控制台可用，所有实体运动指令均已拦截）
            </span>
          </div>
          {diag.connect_error && (
            <div className="font-mono text-[11px] text-rose-200/90 break-all">{diag.connect_error}</div>
          )}
          {diag.connect_error?.includes("Layer-1") && (
            <div className="text-amber-200">
              提示：仓库模板 <code className="rounded bg-slate-900 px-1">configs/hardware_b601_dm.yaml</code> 默认保持{" "}
              <code className="rounded bg-slate-900 px-1">verified: false</code>；实机联调请使用{" "}
              <code className="rounded bg-slate-900 px-1">uv run rebot-agent serve --config data/hardware_b601_dm_local.yaml</code>
              ，或直接点击上方「只读刷新」/下方「校零」（零力矩操作不受限制）。
            </div>
          )}
        </div>
      )}

      {/* Status Bar */}
      {diag && (
        <div className="flex flex-wrap items-center gap-2 text-[11px]">
          <span
            className={`rounded-full border px-2 py-0.5 font-mono ${
              diag.connected
                ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                : "border-rose-500/40 bg-rose-500/15 text-rose-300"
            }`}
          >
            总线: {diag.connected ? "ONLINE" : "OFFLINE"}
          </span>
          <span
            className={`rounded-full border px-2 py-0.5 font-mono ${
              diag.torque_enabled
                ? "border-sky-500/40 bg-sky-500/15 text-sky-300"
                : "border-amber-500/40 bg-amber-500/15 text-amber-200"
            }`}
          >
            力矩: {diag.torque_enabled ? "已使能锁定" : diag.zero_mode ? "已释放（自由校零中）" : "未使能"}
          </span>
          <span className="rounded-full border border-slate-700 bg-slate-800/80 px-2 py-0.5 font-mono text-slate-300">
            串口: {diag.serial_port || "auto"}
          </span>
          <span className="rounded-full border border-slate-700 bg-slate-800/80 px-2 py-0.5 font-mono text-slate-300">
            末端 FK: ({diag.ee_pose.x.toFixed(3)}, {diag.ee_pose.y.toFixed(3)}, {diag.ee_pose.z.toFixed(3)}) m
          </span>
        </div>
      )}

      {notice && (
        <div
          className={`rounded-lg border px-3 py-1.5 text-[11px] ${
            notice.kind === "ok"
              ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
              : notice.kind === "warn"
                ? "border-amber-500/40 bg-amber-500/10 text-amber-200"
                : "border-rose-500/40 bg-rose-500/10 text-rose-200"
          }`}
        >
          {notice.text}
        </div>
      )}

      {/* Per-Motor Live Table */}
      <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950/70">
        <table className="w-full text-left font-mono text-[11px]">
          <thead className="border-b border-slate-800 bg-slate-900/90 text-[10px] text-slate-400">
            <tr>
              <th className="px-2.5 py-2">关节 / 电机</th>
              <th className="px-2 py-2">ID / 型号</th>
              <th className="px-2 py-2">状态</th>
              <th className="px-2 py-2">角度 (deg)</th>
              <th className="px-2 py-2">弧度 (rad)</th>
              <th className="px-2 py-2 min-w-[120px]">行程限位</th>
              <th className="px-2 py-2">力矩 (Nm)</th>
              <th className="px-2 py-2">温度 (M/R)</th>
              <th className="px-2 py-2 text-right">单轴校零</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/80">
            {motors.length === 0 ? (
              <tr>
                <td colSpan={9} className="px-3 py-4 text-center text-slate-500">
                  正在读取电机状态...
                </td>
              </tr>
            ) : (
              motors.map((m) => {
                const span = Math.max(0.01, m.max_rad - m.min_rad);
                const pct = Math.max(0, Math.min(100, ((m.pos_rad - m.min_rad) / span) * 100));
                const statusClass = m.status_label.startsWith("FAULT")
                  ? "bg-rose-500/20 text-rose-300 border-rose-500/40"
                  : m.status_label === "ENABLED"
                    ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
                    : m.status_label === "DISABLED"
                      ? "bg-amber-500/15 text-amber-200 border-amber-500/30"
                      : "bg-slate-800 text-slate-400 border-slate-700";

                return (
                  <tr key={m.name} className="hover:bg-slate-900/50">
                    <td className="px-2.5 py-1.5 font-sans font-medium text-slate-100">
                      {m.label}
                      {!m.within_limits && (
                        <span className="ml-1.5 rounded bg-rose-500/20 px-1 py-0.5 text-[9px] text-rose-300">
                          超限
                        </span>
                      )}
                    </td>
                    <td className="px-2 py-1.5 text-slate-400">
                      {m.motor_id} <span className="text-slate-500">{m.model}</span>
                    </td>
                    <td className="px-2 py-1.5">
                      <span className={`rounded border px-1.5 py-0.5 text-[10px] ${statusClass}`}>
                        {m.status_label}
                      </span>
                    </td>
                    <td
                      className={`px-2 py-1.5 font-semibold ${
                        m.within_limits ? "text-sky-300" : "text-rose-300"
                      }`}
                    >
                      {m.pos_deg >= 0 ? "+" : ""}
                      {m.pos_deg.toFixed(2)}°
                    </td>
                    <td className="px-2 py-1.5 text-slate-300">
                      {m.pos_rad >= 0 ? "+" : ""}
                      {m.pos_rad.toFixed(4)}
                    </td>
                    <td className="px-2 py-1.5">
                      <div className="flex items-center gap-1.5">
                        <span className="text-[9px] text-slate-500">{m.min_rad.toFixed(2)}</span>
                        <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                          <div
                            className={`h-full transition-all ${
                              m.within_limits ? "bg-sky-500" : "bg-rose-500"
                            }`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                        <span className="text-[9px] text-slate-500">{m.max_rad.toFixed(2)}</span>
                      </div>
                    </td>
                    <td className="px-2 py-1.5 text-slate-300">
                      {m.torque_nm >= 0 ? "+" : ""}
                      {m.torque_nm.toFixed(2)}
                    </td>
                    <td className="px-2 py-1.5 text-slate-400">
                      {m.t_mos_c != null ? `${Math.round(m.t_mos_c)}°/${Math.round(m.t_rotor_c ?? 0)}°` : "-"}
                    </td>
                    <td className="px-2 py-1.5 text-right">
                      <button
                        disabled={busy}
                        onClick={() => void handleZeroJoints([m.name], `${m.label} (${m.name}) 单轴校零`)}
                        className="inline-flex items-center gap-1 rounded border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 font-sans text-[10px] text-amber-200 hover:bg-amber-500/20 disabled:opacity-50"
                      >
                        <Crosshair className="h-3 w-3" /> 校零
                      </button>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {/* Motion Speed Slider Control */}
      <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <SlidersHorizontal className="h-3.5 w-3.5 text-sky-400" />
            <span className="font-semibold text-slate-200">
              机械臂运动基准速度调节 (Joint Velocity)
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
            <span className="rounded border border-sky-500/40 bg-sky-500/15 px-2 py-0.5 text-sky-200 font-semibold">
              {activeVel.toFixed(2)} rad/s ({activeDegS.toFixed(1)}°/s · {activePct}%)
            </span>
            <span className="text-[10px] text-slate-400">
              安全范围: {minVel.toFixed(2)} ~ {maxVel.toFixed(2)} rad/s
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <input
            type="range"
            aria-label="机械臂基准关节速度"
            min={minVel}
            max={maxVel}
            step={0.05}
            disabled={speedSaving}
            value={Math.min(maxVel, Math.max(minVel, activeVel))}
            onPointerDown={() => {
              isDraggingSpeedRef.current = true;
            }}
            onChange={(e) => {
              isDraggingSpeedRef.current = true;
              setSpeedDraft(Number(e.target.value));
            }}
            onPointerUp={(e) => {
              const v = Number((e.target as HTMLInputElement).value);
              void handleCommitSpeed(v);
            }}
            onPointerCancel={() => {
              isDraggingSpeedRef.current = false;
            }}
            onKeyUp={(e) => {
              const v = Number((e.target as HTMLInputElement).value);
              void handleCommitSpeed(v);
            }}
            className="h-2 flex-1 min-w-[180px] cursor-pointer accent-sky-500"
          />
          <div className="flex flex-wrap items-center gap-1.5">
            {speedPresets.map((p) => {
              const selected = Math.abs(activeVel - p.val) < 0.02;
              return (
                <button
                  key={p.label}
                  type="button"
                  disabled={speedSaving}
                  onClick={() => {
                    setSpeedDraft(p.val);
                    void handleCommitSpeed(p.val);
                  }}
                  className={`rounded border px-2 py-1 font-mono text-[10px] transition ${
                    selected
                      ? "border-sky-400 bg-sky-500/20 text-sky-200"
                      : "border-slate-700 bg-slate-800/80 text-slate-300 hover:bg-slate-700"
                  } disabled:opacity-40`}
                >
                  {p.label} {p.val.toFixed(2)}
                </button>
              );
            })}
          </div>
        </div>

        <p className="text-[10px] text-slate-400">
          滑动松手即时生效并持久化，同时作用于普通关节/位姿运动及 NanoTrack 实时视觉跟拍（系统自动对齐电机限速与视觉伺服速率，受硬件安全上限保护）。
        </p>
      </div>

      {/* Zero Calibration & Torque Control Bar */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-slate-200">电机安全校零向导</span>
            <span className="text-[10px] text-slate-400">① 释放力矩 → ② 手摆折叠零位 → ③ 写入零点 → ④ 重新锁定</span>
          </div>
          <label className="flex items-center gap-2 text-[11px] text-amber-200/90 cursor-pointer">
            <input
              type="checkbox"
              checked={armSupportedConfirmed}
              onChange={(e) => setArmSupportedConfirmed(e.target.checked)}
            />
            <span>我已扶稳机械臂或已将其放于安全折叠位，释放力矩不会发生坠落碰撞</span>
          </label>
          <div className="flex flex-wrap items-center gap-2">
            {diag?.torque_enabled ? (
              <button
                disabled={busy || !armSupportedConfirmed}
                onClick={() => void handleToggleTorque(false)}
                className="inline-flex items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-500/15 px-2.5 py-1.5 text-[11px] font-medium text-amber-200 hover:bg-amber-500/25 disabled:opacity-40"
              >
                <Unlock className="h-3.5 w-3.5" /> 释放力矩（自由手掰）
              </button>
            ) : (
              <button
                disabled={busy}
                onClick={() => void handleToggleTorque(true)}
                className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1.5 text-[11px] font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-40"
              >
                <Lock className="h-3.5 w-3.5" /> 重新使能锁定
              </button>
            )}
            <button
              disabled={busy}
              onClick={() => void handleZeroJoints(null, "机械臂 6 轴全部校零 (J1–J6)")}
              className="inline-flex items-center gap-1 rounded-lg border border-rose-500/40 bg-rose-500/15 px-2.5 py-1.5 text-[11px] font-medium text-rose-200 hover:bg-rose-500/25 disabled:opacity-40"
            >
              <Crosshair className="h-3.5 w-3.5" /> 6 轴一键校零 (J1–J6)
            </button>
            {gripperMotor && (
              <button
                disabled={busy}
                onClick={() => void handleZeroJoints(["gripper"], "夹爪电机 (0x07) 校零")}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-[11px] text-slate-200 hover:bg-slate-700 disabled:opacity-40"
              >
                <RefreshCw className="h-3 w-3" /> 仅夹爪校零
              </button>
            )}
          </div>
        </div>

        {/* Gripper Closed/Open Endpoint One-Click Calibration */}
        <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-slate-200">夹爪行程端点一键标定（支持正/负行程）</span>
            {gripperMotor && (
              <span className="font-mono text-[11px] text-sky-300">
                当前 G = {gripperMotor.pos_rad >= 0 ? "+" : ""}
                {gripperMotor.pos_rad.toFixed(4)} rad
              </span>
            )}
          </div>
          <div className="flex flex-wrap gap-3 font-mono text-[11px] text-slate-400">
            <span>
              闭合位 (0%):{" "}
              <strong className="text-slate-200">
                {diag ? `${diag.gripper_closed_rad >= 0 ? "+" : ""}${diag.gripper_closed_rad.toFixed(4)} rad` : "-"}
              </strong>
            </span>
            <span>
              张开位 (100%):{" "}
              <strong className="text-slate-200">
                {diag ? `${diag.gripper_open_rad >= 0 ? "+" : ""}${diag.gripper_open_rad.toFixed(4)} rad` : "-"}
              </strong>
            </span>
          </div>
          <p className="text-[10px] text-slate-400">
            在「释放力矩」状态下，用手将夹爪完全并拢点击「设为闭合位」，再完全拉开点击「设为张开位」，即时生效并自动持久化。
          </p>
          <div className="flex flex-wrap items-center gap-2">
            <button
              disabled={busy || !gripperMotor}
              onClick={() => void handleCalibrateGripper("closed")}
              className="rounded-lg border border-sky-500/40 bg-sky-500/15 px-2.5 py-1.5 text-[11px] font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-40"
            >
              将当前位置设为闭合位 (0%)
            </button>
            <button
              disabled={busy || !gripperMotor}
              onClick={() => void handleCalibrateGripper("open")}
              className="rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1.5 text-[11px] font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-40"
            >
              将当前位置设为张开位 (100%)
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

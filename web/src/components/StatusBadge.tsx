import React from "react";

const COLORS: Record<string, string> = {
  SAFE_IDLE: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
  SAFE_ACTIVE: "bg-sky-500/15 text-sky-300 border-sky-500/40",
  WARNING: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  FAULT_STOP: "bg-rose-500/20 text-rose-300 border-rose-500/50",
  ESTOP_LATCHED: "bg-red-600/25 text-red-200 border-red-500/70 animate-pulse",
  RECOVERY_REQUIRED: "bg-orange-500/20 text-orange-300 border-orange-500/50",
  SUCCEEDED: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
  RUNNING: "bg-sky-500/15 text-sky-300 border-sky-500/40",
  FAILED: "bg-rose-500/20 text-rose-300 border-rose-500/40",
  CANCELLED: "bg-slate-500/20 text-slate-300 border-slate-500/40",
  PREEMPTED_BY_SAFETY: "bg-red-600/25 text-red-200 border-red-500/60",
  AWAITING_CONFIRM: "bg-amber-500/20 text-amber-200 border-amber-500/50",
  PAUSED: "bg-purple-500/20 text-purple-200 border-purple-500/50",
};

export const StatusBadge: React.FC<{ value: string; className?: string }> = ({ value, className = "" }) => {
  const style = COLORS[value] || "bg-slate-800 text-slate-300 border-slate-700";
  return (
    <span className={`inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium ${style} ${className}`}>
      {value}
    </span>
  );
};

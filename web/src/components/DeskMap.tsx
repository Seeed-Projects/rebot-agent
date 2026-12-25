import React, { useEffect, useRef, useState } from "react";
import { Pencil, Plus, RotateCcw, Save, Trash2, X } from "lucide-react";
import {
  api,
  type DeskZoneConfig,
  type KeepOutZoneConfig,
  type PerceivedObject,
  type WorldPayload,
} from "../api/client";

interface DeskRectZone {
  id: string;
  label: string;
  // Stored in physical desk coordinates (origin = desk front-left, meters):
  // x1 < x2 (left -> right along desk width), y1 < y2 (front -> back along desk depth)
  x1: number;
  x2: number;
  y1: number;
  y2: number;
  zMin: number;
  zMax: number;
  centerZ: number;
}

type DragAction =
  | { kind: "base" }
  | { kind: "zone-move"; zoneId: string; offsetDx: number; offsetDy: number }
  | { kind: "zone-resize"; zoneId: string; corner: "nw" | "ne" | "sw" | "se" }
  | { kind: "keepout-move"; zoneId: string; offsetRx: number; offsetRy: number }
  | { kind: "keepout-resize"; zoneId: string; corner: "nw" | "ne" | "sw" | "se" };

interface PlacedLabel {
  obj: PerceivedObject;
  cx: number;
  cy: number;
  lx: number;
  ly: number;
  boxW: number;
}

const ZONE_PRESETS: Array<{ idPrefix: string; label: string; widthM: number; depthM: number }> = [
  { idPrefix: "book_zone", label: "书本区", widthM: 0.24, depthM: 0.18 },
  { idPrefix: "temp_storage", label: "临时收纳区", widthM: 0.20, depthM: 0.18 },
  { idPrefix: "stationery_zone", label: "文具区", widthM: 0.18, depthM: 0.12 },
  { idPrefix: "drink_zone", label: "饮品杯垫区", widthM: 0.18, depthM: 0.18 },
  { idPrefix: "custom_zone", label: "自定义区域", widthM: 0.18, depthM: 0.16 },
];

const snap05cm = (m: number) => Math.round(m * 200) / 200;
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

interface NumericCmInputProps {
  valueCm: number;
  minCm: number;
  maxCm: number;
  step?: number;
  decimals?: number;
  onCommitCm: (cm: number) => void;
}

const NumericCmInput: React.FC<NumericCmInputProps> = ({
  valueCm,
  minCm,
  maxCm,
  step = 1,
  decimals = 1,
  onCommitCm,
}) => {
  const fmt = (v: number) => (decimals === 0 ? String(Math.round(v)) : String(Number(v.toFixed(decimals))));
  const [text, setText] = useState(fmt(valueCm));
  const [focused, setFocused] = useState(false);

  useEffect(() => {
    if (!focused) {
      setText(fmt(valueCm));
    }
  }, [valueCm, focused]);

  const commit = (raw: string) => {
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) {
      setText(fmt(valueCm));
      return;
    }
    const clamped = clamp(parsed, minCm, maxCm);
    onCommitCm(clamped);
    setText(fmt(clamped));
  };

  return (
    <input
      type="number"
      min={minCm}
      max={maxCm}
      step={step}
      value={text}
      onFocus={() => setFocused(true)}
      onChange={(e) => {
        const raw = e.target.value;
        setText(raw);
        const parsed = Number(raw);
        if (raw.trim() !== "" && Number.isFinite(parsed) && parsed >= minCm && parsed <= maxCm) {
          onCommitCm(parsed);
        }
      }}
      onBlur={() => {
        setFocused(false);
        commit(text);
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter") {
          commit(text);
          (e.currentTarget as HTMLInputElement).blur();
        }
      }}
      className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono"
    />
  );
};

function worldZonesToDeskRects(
  zones: Record<string, DeskZoneConfig>,
  base: { desk_x_m: number; desk_y_m: number }
): DeskRectZone[] {
  return Object.entries(zones || {}).map(([id, z]) => {
    // base_link +Y is desk left (-desk_x); base_link +X is desk back (+desk_y)
    const x1 = base.desk_x_m - z.bounds.y_max;
    const x2 = base.desk_x_m - z.bounds.y_min;
    const y1 = base.desk_y_m + z.bounds.x_min;
    const y2 = base.desk_y_m + z.bounds.x_max;
    return {
      id,
      label: z.label,
      x1: Math.min(x1, x2),
      x2: Math.max(x1, x2),
      y1: Math.min(y1, y2),
      y2: Math.max(y1, y2),
      zMin: z.bounds.z_min,
      zMax: z.bounds.z_max,
      centerZ: z.center[2] ?? 0.05,
    };
  });
}

function deskRectsToWorldZones(
  rects: DeskRectZone[],
  base: { desk_x_m: number; desk_y_m: number }
): Record<string, DeskZoneConfig> {
  const out: Record<string, DeskZoneConfig> = {};
  for (const r of rects) {
    const x_min = Number((r.y1 - base.desk_y_m).toFixed(4));
    const x_max = Number((r.y2 - base.desk_y_m).toFixed(4));
    const y_min = Number((base.desk_x_m - r.x2).toFixed(4));
    const y_max = Number((base.desk_x_m - r.x1).toFixed(4));
    out[r.id] = {
      label: r.label.trim() || r.id,
      center: [
        Number(((x_min + x_max) / 2).toFixed(4)),
        Number(((y_min + y_max) / 2).toFixed(4)),
        Number(r.centerZ.toFixed(4)),
      ],
      bounds: {
        x_min,
        x_max,
        y_min,
        y_max,
        z_min: r.zMin,
        z_max: r.zMax,
      },
    };
  }
  return out;
}

function layoutObjectLabels(
  objects: PerceivedObject[],
  robotToSvg: (rx: number, ry: number) => [number, number],
  width: number,
  height: number
): PlacedLabel[] {
  const placed: PlacedLabel[] = [];
  const mapped = objects
    .map((obj) => {
      const [sx, sy] = robotToSvg(obj.pose.x, obj.pose.y);
      return { obj, sx, sy };
    })
    .sort((a, b) => a.sx - b.sx);

  for (const { obj, sx, sy } of mapped) {
    const cx = clamp(sx, 20, width - 20);
    const cy = clamp(sy, 24, height - 24);
    const boxW = Math.max(44, obj.label.length * 10 + 12);
    const candidates: Array<[number, number]> = [
      [0, -20],
      [0, 22],
      [-boxW * 0.65, -18],
      [boxW * 0.65, -18],
      [-boxW * 0.65, 22],
      [boxW * 0.65, 22],
      [0, -38],
      [0, 38],
    ];
    let bestX = cx;
    let bestY = cy - 20;
    for (const [dx, dy] of candidates) {
      const tx = clamp(cx + dx, boxW / 2 + 6, width - boxW / 2 - 6);
      const ty = clamp(cy + dy, 16, height - 12);
      const overlaps = placed.some(
        (p) => Math.abs(p.lx - tx) < (p.boxW + boxW) / 2 + 4 && Math.abs(p.ly - ty) < 18
      );
      if (!overlaps) {
        bestX = tx;
        bestY = ty;
        break;
      }
    }
    placed.push({ obj, cx, cy, lx: bestX, ly: bestY, boxW });
  }
  return placed;
}

interface Props {
  world: WorldPayload | null;
  onWorkspaceChanged?: () => void;
}

export const DeskMap: React.FC<Props> = ({ world, onWorkspaceChanged }) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [editing, setEditing] = useState(false);
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState<{ kind: "ok" | "err"; text: string } | null>(null);

  const [deskSurface, setDeskSurface] = useState({ width_m: 1.2, depth_m: 0.75 });
  const [armBase, setArmBase] = useState({ desk_x_m: 0.6, desk_y_m: 0.08 });
  const [zones, setZones] = useState<DeskRectZone[]>([]);
  const [keepOutZones, setKeepOutZones] = useState<KeepOutZoneConfig[]>([]);
  const [selectedZoneId, setSelectedZoneId] = useState<string | null>(null);
  const [selectedKeepOutId, setSelectedKeepOutId] = useState<string | null>(null);
  const [drag, setDrag] = useState<DragAction | null>(null);

  // Sync from live backend payload ONLY when not actively editing
  useEffect(() => {
    if (!world || editing) return;
    const ds = world.desk_surface || { width_m: 1.2, depth_m: 0.75 };
    const ab = world.arm_base || { desk_x_m: ds.width_m / 2, desk_y_m: 0.08 };
    setDeskSurface(ds);
    setArmBase(ab);
    setZones(worldZonesToDeskRects(world.snapshot.desk_zones || {}, ab));
    setKeepOutZones(
      (world.keep_out_zones || []).map((kz) => ({
        ...kz,
        z_min: kz.z_min ?? 0.05,
        z_max: kz.z_max ?? 0.6,
      }))
    );
  }, [world, editing]);

  if (!world) {
    return (
      <div className="flex h-64 items-center justify-center rounded-xl border border-slate-800 bg-slate-900/60 text-sm text-slate-400">
        等待世界状态快照...
      </div>
    );
  }

  // --- STRICT 1:1 ISOTROPIC PROPORTIONAL SCALING ---
  const W = 720;
  const H = 430;
  const padLeft = 52;
  const padRight = 54;
  const padTop = 34;
  const padBottom = 46;
  const availW = W - padLeft - padRight;
  const availH = H - padTop - padBottom;

  const deskW = Math.max(0.4, deskSurface.width_m);
  const deskD = Math.max(0.35, deskSurface.depth_m);
  // Single uniform scale factor for BOTH axes -> guarantees 1:1 true proportions & circular reach rings!
  const pxPerMeter = Math.min(availW / deskW, availH / deskD);

  const deskPxW = deskW * pxPerMeter;
  const deskPxH = deskD * pxPerMeter;
  const deskLeftPx = padLeft + (availW - deskPxW) / 2;
  const deskTopPx = padTop + (availH - deskPxH) / 2;
  const deskBottomPx = deskTopPx + deskPxH;

  const deskToSvgX = (dx: number) => deskLeftPx + dx * pxPerMeter;
  const deskToSvgY = (dy: number) => deskBottomPx - dy * pxPerMeter;
  const svgToDesk = (clientX: number, clientY: number): [number, number] | null => {
    const svg = svgRef.current;
    if (!svg) return null;
    const ctm = svg.getScreenCTM();
    let sx: number;
    let sy: number;
    if (ctm) {
      const pt = new DOMPoint(clientX, clientY).matrixTransform(ctm.inverse());
      sx = pt.x;
      sy = pt.y;
    } else {
      const rect = svg.getBoundingClientRect();
      sx = ((clientX - rect.left) * W) / rect.width;
      sy = ((clientY - rect.top) * H) / rect.height;
    }
    return [(sx - deskLeftPx) / pxPerMeter, (deskBottomPx - sy) / pxPerMeter];
  };

  const robotToSvg = (rx: number, ry: number): [number, number] => [
    deskToSvgX(armBase.desk_x_m - ry),
    deskToSvgY(armBase.desk_y_m + rx),
  ];

  const armReach = world.arm_reach || {
    recommended_reach_m: 0.55,
    max_reach_m: 0.767,
    deadzone_radius_m: 0.1,
  };
  const baseSvgX = deskToSvgX(armBase.desk_x_m);
  const baseSvgY = deskToSvgY(armBase.desk_y_m);
  const maxReachPx = armReach.max_reach_m * pxPerMeter;
  const recReachPx = armReach.recommended_reach_m * pxPerMeter;
  const deadzonePx = armReach.deadzone_radius_m * pxPerMeter;

  const snap = world.snapshot;
  const arm = snap.arm;
  const [eeSvgX, eeSvgY] = robotToSvg(arm.ee_pose.x, arm.ee_pose.y);
  const labels = layoutObjectLabels(Object.values(snap.objects || {}), robotToSvg, W, H);

  // Check if all 4 corners of a zone are within max arm reach
  const zoneExceedsReach = (z: DeskRectZone) => {
    const corners: Array<[number, number]> = [
      [z.x1, z.y1],
      [z.x2, z.y1],
      [z.x1, z.y2],
      [z.x2, z.y2],
    ];
    return corners.some(
      ([cx, cy]) => Math.hypot(cx - armBase.desk_x_m, cy - armBase.desk_y_m) > armReach.max_reach_m
    );
  };

  // --- Pointer Interaction Handlers (Drag Base / Drag Zone / Resize Zone) ---

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!editing || !drag) return;
    const pt = svgToDesk(e.clientX, e.clientY);
    if (!pt) return;
    const [dx, dy] = pt;

    if (drag.kind === "base") {
      setArmBase({
        desk_x_m: snap05cm(clamp(dx, 0.04, deskW - 0.04)),
        desk_y_m: snap05cm(clamp(dy, 0.04, deskD - 0.04)),
      });
      return;
    }

    if (drag.kind === "zone-move") {
      setZones((prev) =>
        prev.map((z) => {
          if (z.id !== drag.zoneId) return z;
          const zw = z.x2 - z.x1;
          const zd = z.y2 - z.y1;
          const nx1 = snap05cm(clamp(dx - drag.offsetDx, 0.0, Math.max(0, deskW - zw)));
          const ny1 = snap05cm(clamp(dy - drag.offsetDy, 0.0, Math.max(0, deskD - zd)));
          return { ...z, x1: nx1, x2: nx1 + zw, y1: ny1, y2: ny1 + zd };
        })
      );
      return;
    }

    if (drag.kind === "zone-resize") {
      const minSize = 0.06;
      setZones((prev) =>
        prev.map((z) => {
          if (z.id !== drag.zoneId) return z;
          let { x1, x2, y1, y2 } = z;
          if (drag.corner === "nw" || drag.corner === "sw") {
            x1 = snap05cm(clamp(dx, 0, x2 - minSize));
          } else {
            x2 = snap05cm(clamp(dx, x1 + minSize, deskW));
          }
          if (drag.corner === "nw" || drag.corner === "ne") {
            y2 = snap05cm(clamp(dy, y1 + minSize, deskD));
          } else {
            y1 = snap05cm(clamp(dy, 0, y2 - minSize));
          }
          return { ...z, x1, x2, y1, y2 };
        })
      );
      return;
    }

    // Robot base_link coordinates corresponding to pointer (dx, dy)
    const rxPtr = dy - armBase.desk_y_m;
    const ryPtr = armBase.desk_x_m - dx;

    if (drag.kind === "keepout-move") {
      setKeepOutZones((prev) =>
        prev.map((kz) => {
          if (kz.zone_id !== drag.zoneId) return kz;
          const spanX = kz.x_max - kz.x_min;
          const spanY = kz.y_max - kz.y_min;
          const nxMin = snap05cm(rxPtr - drag.offsetRx);
          const nyMin = snap05cm(ryPtr - drag.offsetRy);
          return {
            ...kz,
            x_min: nxMin,
            x_max: Number((nxMin + spanX).toFixed(4)),
            y_min: nyMin,
            y_max: Number((nyMin + spanY).toFixed(4)),
          };
        })
      );
      return;
    }

    if (drag.kind === "keepout-resize") {
      const minSize = 0.06;
      setKeepOutZones((prev) =>
        prev.map((kz) => {
          if (kz.zone_id !== drag.zoneId) return kz;
          let { x_min, x_max, y_min, y_max } = kz;
          // Desk left = base_link +Y (y_max); desk right = base_link -Y (y_min)
          // Desk back = base_link +X (x_max); desk front = base_link -X (x_min)
          if (drag.corner === "nw" || drag.corner === "sw") {
            y_max = snap05cm(Math.max(y_min + minSize, ryPtr));
          } else {
            y_min = snap05cm(Math.min(y_max - minSize, ryPtr));
          }
          if (drag.corner === "nw" || drag.corner === "ne") {
            x_max = snap05cm(Math.max(x_min + minSize, rxPtr));
          } else {
            x_min = snap05cm(Math.min(x_max - minSize, rxPtr));
          }
          return { ...kz, x_min, x_max, y_min, y_max };
        })
      );
    }
  };

  const handlePointerUp = () => {
    setDrag(null);
  };

  const enterEditMode = () => {
    setNotice(null);
    setEditing(true);
    if (!selectedZoneId && zones.length > 0) {
      setSelectedZoneId(zones[0].id);
    }
  };

  const cancelEditMode = () => {
    setEditing(false);
    setDrag(null);
    setNotice(null);
    setSelectedKeepOutId(null);
    const ds = world.desk_surface || { width_m: 1.2, depth_m: 0.75 };
    const ab = world.arm_base || { desk_x_m: ds.width_m / 2, desk_y_m: 0.08 };
    setDeskSurface(ds);
    setArmBase(ab);
    setZones(worldZonesToDeskRects(world.snapshot.desk_zones || {}, ab));
    setKeepOutZones(
      (world.keep_out_zones || []).map((kz) => ({
        ...kz,
        z_min: kz.z_min ?? 0.05,
        z_max: kz.z_max ?? 0.6,
      }))
    );
  };

  const handleAddKeepOut = () => {
    let idx = 1;
    let zid = "custom_keep_out";
    while (keepOutZones.some((kz) => kz.zone_id === zid)) {
      idx += 1;
      zid = `custom_keep_out_${idx}`;
    }
    const newKz: KeepOutZoneConfig = {
      zone_id: zid,
      label: idx > 1 ? `避障禁区 ${idx}` : "避障禁区",
      x_min: 0.45,
      x_max: 0.65,
      y_min: -0.2,
      y_max: 0.2,
      z_min: 0.05,
      z_max: 0.6,
    };
    setKeepOutZones((prev) => [...prev, newKz]);
    setSelectedZoneId(null);
    setSelectedKeepOutId(zid);
  };

  const handleDeleteKeepOut = (zoneId: string) => {
    setKeepOutZones((prev) => prev.filter((kz) => kz.zone_id !== zoneId));
    if (selectedKeepOutId === zoneId) setSelectedKeepOutId(null);
  };

  const handleAddZone = (preset: (typeof ZONE_PRESETS)[number]) => {
    let idx = 1;
    let zid = preset.idPrefix;
    while (zones.some((z) => z.id === zid)) {
      idx += 1;
      zid = `${preset.idPrefix}_${idx}`;
    }
    const w = Math.min(preset.widthM, deskW * 0.5);
    const d = Math.min(preset.depthM, deskD * 0.5);
    // Place near center-front of arm reachable area
    const cx = clamp(armBase.desk_x_m + (zones.length % 2 === 0 ? -0.18 : 0.18), w / 2 + 0.02, deskW - w / 2 - 0.02);
    const cy = clamp(armBase.desk_y_m + 0.30, d / 2 + 0.02, deskD - d / 2 - 0.02);
    const newZone: DeskRectZone = {
      id: zid,
      label: idx > 1 ? `${preset.label} ${idx}` : preset.label,
      x1: snap05cm(cx - w / 2),
      x2: snap05cm(cx + w / 2),
      y1: snap05cm(cy - d / 2),
      y2: snap05cm(cy + d / 2),
      zMin: 0.02,
      zMax: 0.25,
      centerZ: 0.05,
    };
    setZones((prev) => [...prev, newZone]);
    setSelectedZoneId(zid);
  };

  const handleDeleteZone = (zid: string) => {
    setZones((prev) => prev.filter((z) => z.id !== zid));
    if (selectedZoneId === zid) setSelectedZoneId(null);
  };

  const handleSaveLayout = async () => {
    setSaving(true);
    setNotice(null);
    try {
      const clampedBase = {
        desk_x_m: clamp(armBase.desk_x_m, 0.02, deskW - 0.02),
        desk_y_m: clamp(armBase.desk_y_m, 0.02, deskD - 0.02),
      };
      const deskZonesPayload = deskRectsToWorldZones(zones, clampedBase);
      await api.updateWorkspace({
        desk_surface: { width_m: deskW, depth_m: deskD },
        arm_base: clampedBase,
        keep_out_zones: keepOutZones,
        desk_zones: deskZonesPayload,
      });
      setEditing(false);
      setSelectedKeepOutId(null);
      setNotice({ kind: "ok", text: "桌面尺寸、基座位置、避障禁区与功能分区已保存并实时生效！" });
      onWorkspaceChanged?.();
    } catch (err) {
      setNotice({ kind: "err", text: `保存失败：${String(err)}` });
    } finally {
      setSaving(false);
    }
  };

  const handleResetDefault = async () => {
    setSaving(true);
    setNotice(null);
    try {
      await api.resetWorkspace();
      setEditing(false);
      setSelectedZoneId(null);
      setSelectedKeepOutId(null);
      setNotice({ kind: "ok", text: "已恢复默认桌面尺寸、基座、禁区与分区布局。" });
      onWorkspaceChanged?.();
    } catch (err) {
      setNotice({ kind: "err", text: `恢复默认失败：${String(err)}` });
    } finally {
      setSaving(false);
    }
  };

  const selectedZone = zones.find((z) => z.id === selectedZoneId) || null;
  const selectedKeepOut = keepOutZones.find((kz) => kz.zone_id === selectedKeepOutId) || null;

  // Grid ticks every 0.1m (10 cm)
  const xTicks: number[] = [];
  for (let x = 0; x <= deskW + 1e-6; x += 0.1) xTicks.push(Number(x.toFixed(2)));
  const yTicks: number[] = [];
  for (let y = 0; y <= deskD + 1e-6; y += 0.1) yTicks.push(Number(y.toFixed(2)));

  // Safe workspace bounds in desk coords
  const sb = world.workspace_bounds;
  const sbX1 = deskToSvgX(armBase.desk_x_m - sb.y_max);
  const sbX2 = deskToSvgX(armBase.desk_x_m - sb.y_min);
  const sbY1 = deskToSvgY(armBase.desk_y_m + sb.x_max);
  const sbY2 = deskToSvgY(armBase.desk_y_m + sb.x_min);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5 space-y-3 text-xs">
      {/* Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-semibold text-slate-100">
            办公桌面 2D 俯视图（严格 1:1 等比例 · {(deskW * 100).toFixed(0)} × {(deskD * 100).toFixed(0)} cm）
          </span>
          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-sky-300">
            10 cm = {(0.1 * pxPerMeter).toFixed(0)} px
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {!editing ? (
            <button
              onClick={enterEditMode}
              className="inline-flex items-center gap-1 rounded-lg bg-sky-600/90 px-2.5 py-1 font-medium text-white hover:bg-sky-500"
            >
              <Pencil className="h-3.5 w-3.5" /> 编辑桌面 / 基座 / 区域
            </button>
          ) : (
            <>
              <button
                disabled={saving}
                onClick={() => void handleSaveLayout()}
                className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-2.5 py-1 font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
              >
                <Save className="h-3.5 w-3.5" /> {saving ? "保存中..." : "保存布局"}
              </button>
              <button
                onClick={cancelEditMode}
                className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1 text-slate-200 hover:bg-slate-700"
              >
                <X className="h-3.5 w-3.5" /> 取消
              </button>
              <button
                disabled={saving}
                onClick={() => void handleResetDefault()}
                className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1 text-amber-300 hover:bg-slate-700"
              >
                <RotateCcw className="h-3.5 w-3.5" /> 恢复默认
              </button>
            </>
          )}
        </div>
      </div>

      {notice && (
        <div
          className={`rounded-lg border px-3 py-1.5 ${
            notice.kind === "ok"
              ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
              : "border-rose-500/40 bg-rose-500/10 text-rose-200"
          }`}
        >
          {notice.text}
        </div>
      )}

      {/* Interactive 1:1 Isotropic SVG Canvas */}
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="xMidYMid meet"
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerLeave={handlePointerUp}
        className={`w-full select-none rounded-lg border bg-slate-950/95 ${
          editing ? "border-sky-500/50 cursor-crosshair" : "border-slate-800"
        }`}
      >
        <defs>
          <clipPath id="desk-surface-clip">
            <rect x={deskLeftPx} y={deskTopPx} width={deskPxW} height={deskPxH} rx={6} />
          </clipPath>
          <radialGradient id="arm-max-reach-grad" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.16" />
            <stop offset="72%" stopColor="#38bdf8" stopOpacity="0.10" />
            <stop offset="100%" stopColor="#6366f1" stopOpacity="0.04" />
          </radialGradient>
          <radialGradient id="arm-rec-reach-grad" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#10b981" stopOpacity="0.22" />
            <stop offset="85%" stopColor="#0ea5e9" stopOpacity="0.12" />
            <stop offset="100%" stopColor="#0ea5e9" stopOpacity="0.05" />
          </radialGradient>
        </defs>

        {/* Physical Desk Surface */}
        <rect
          x={deskLeftPx}
          y={deskTopPx}
          width={deskPxW}
          height={deskPxH}
          rx={6}
          fill="#0f172a"
          stroke="#475569"
          strokeWidth={1.6}
        />

        {/* Top & Right Real-World Dimension Rulers */}
        <g fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
          <line x1={deskLeftPx} y1={deskTopPx - 12} x2={deskLeftPx + deskPxW} y2={deskTopPx - 12} stroke="#475569" strokeWidth={1} />
          <text x={deskLeftPx + deskPxW / 2} y={deskTopPx - 16} textAnchor="middle">
            桌面宽度: {(deskW * 100).toFixed(0)} cm
          </text>
          <line x1={deskLeftPx + deskPxW + 12} y1={deskTopPx} x2={deskLeftPx + deskPxW + 12} y2={deskBottomPx} stroke="#475569" strokeWidth={1} />
          <text
            x={deskLeftPx + deskPxW + 24}
            y={deskTopPx + deskPxH / 2}
            textAnchor="middle"
            transform={`rotate(90 ${deskLeftPx + deskPxW + 24} ${deskTopPx + deskPxH / 2})`}
          >
            桌面深度: {(deskD * 100).toFixed(0)} cm
          </text>
        </g>

        {/* Clipped Desk Contents (10cm grid, Arm Reach Shadow, Safe Bounds, Keep-Outs, Editable Zones) */}
        <g clipPath="url(#desk-surface-clip)">
          {/* True 10cm x 10cm Square Grid */}
          {xTicks.map((x) => (
            <line
              key={`gx-${x}`}
              x1={deskToSvgX(x)}
              y1={deskTopPx}
              x2={deskToSvgX(x)}
              y2={deskBottomPx}
              stroke="rgba(148, 163, 184, 0.09)"
              strokeWidth={1}
            />
          ))}
          {yTicks.map((y) => (
            <line
              key={`gy-${y}`}
              x1={deskLeftPx}
              y1={deskToSvgY(y)}
              x2={deskLeftPx + deskPxW}
              y2={deskToSvgY(y)}
              stroke="rgba(148, 163, 184, 0.09)"
              strokeWidth={1}
            />
          ))}

          {/* Shaded Arm Activity Range (1:1 True Circles centered on draggable B601 Base) */}
          <circle
            cx={baseSvgX}
            cy={baseSvgY}
            r={maxReachPx}
            fill="url(#arm-max-reach-grad)"
            stroke="rgba(99, 102, 241, 0.45)"
            strokeWidth={1.2}
            strokeDasharray="6 4"
          />
          <circle
            cx={baseSvgX}
            cy={baseSvgY}
            r={recReachPx}
            fill="url(#arm-rec-reach-grad)"
            stroke="rgba(56, 189, 248, 0.45)"
            strokeWidth={1.1}
          />
          {/* Base Inner Deadzone Ring */}
          <circle
            cx={baseSvgX}
            cy={baseSvgY}
            r={deadzonePx}
            fill="rgba(15, 23, 42, 0.55)"
            stroke="rgba(148, 163, 184, 0.35)"
            strokeDasharray="3 3"
          />
          {/* Reach Radius Labels */}
          <text
            x={baseSvgX}
            y={baseSvgY - recReachPx + 12}
            textAnchor="middle"
            fill="#7dd3fc"
            fillOpacity={0.75}
            fontSize="8.5"
          >
            推荐作业半径 {(armReach.recommended_reach_m * 100).toFixed(0)}cm
          </text>
          {baseSvgY - maxReachPx + 12 > deskTopPx + 8 && (
            <text
              x={baseSvgX}
              y={baseSvgY - maxReachPx + 12}
              textAnchor="middle"
              fill="#a5b4fc"
              fillOpacity={0.75}
              fontSize="8.5"
            >
              最大臂展 {(armReach.max_reach_m * 100).toFixed(1)}cm
            </text>
          )}

          {/* Safe Workspace Bounds */}
          <rect
            x={Math.min(sbX1, sbX2)}
            y={Math.min(sbY1, sbY2)}
            width={Math.abs(sbX2 - sbX1)}
            height={Math.abs(sbY2 - sbY1)}
            fill="none"
            stroke="rgba(16, 185, 129, 0.35)"
            strokeDasharray="4 4"
            rx={4}
          />

          {/* Keep-Out Zones (relative to arm base; selectable, draggable, resizable & deletable in edit mode) */}
          {keepOutZones.map((kz) => {
            const x1 = deskToSvgX(armBase.desk_x_m - kz.y_max);
            const x2 = deskToSvgX(armBase.desk_x_m - kz.y_min);
            const y1 = deskToSvgY(armBase.desk_y_m + kz.x_max);
            const y2 = deskToSvgY(armBase.desk_y_m + kz.x_min);
            const rx = Math.min(x1, x2);
            const ry = Math.min(y1, y2);
            const rw = Math.max(4, Math.abs(x2 - x1));
            const rh = Math.max(4, Math.abs(y2 - y1));
            const isSelected = editing && selectedKeepOutId === kz.zone_id;
            return (
              <g key={kz.zone_id}>
                <rect
                  x={rx}
                  y={ry}
                  width={rw}
                  height={rh}
                  fill={isSelected ? "rgba(244, 63, 94, 0.24)" : "rgba(244, 63, 94, 0.13)"}
                  stroke={isSelected ? "#fb7185" : "rgba(244, 63, 94, 0.45)"}
                  strokeWidth={isSelected ? 2 : 1.1}
                  rx={4}
                  style={{ cursor: editing ? "move" : "default" }}
                  onPointerDown={(e) => {
                    if (!editing) return;
                    e.stopPropagation();
                    const pt = svgToDesk(e.clientX, e.clientY);
                    if (!pt) return;
                    const rxPtr = pt[1] - armBase.desk_y_m;
                    const ryPtr = armBase.desk_x_m - pt[0];
                    setSelectedZoneId(null);
                    setSelectedKeepOutId(kz.zone_id);
                    setDrag({
                      kind: "keepout-move",
                      zoneId: kz.zone_id,
                      offsetRx: rxPtr - kz.x_min,
                      offsetRy: ryPtr - kz.y_min,
                    });
                  }}
                />
                <text
                  x={rx + 6}
                  y={ry + 12}
                  fill="#fda4af"
                  fontSize="8.5"
                  fontWeight={isSelected ? 700 : 500}
                  style={{ pointerEvents: "none" }}
                >
                  禁区: {kz.label}
                </text>
                {isSelected &&
                  (
                    [
                      ["nw", rx, ry, "nwse-resize"],
                      ["ne", rx + rw, ry, "nesw-resize"],
                      ["sw", rx, ry + rh, "nesw-resize"],
                      ["se", rx + rw, ry + rh, "nwse-resize"],
                    ] as const
                  ).map(([corner, hx, hy, cursor]) => (
                    <rect
                      key={corner}
                      x={hx - 4.5}
                      y={hy - 4.5}
                      width={9}
                      height={9}
                      rx={2}
                      fill="#fb7185"
                      stroke="#0f172a"
                      strokeWidth={1.2}
                      style={{ cursor }}
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        setDrag({ kind: "keepout-resize", zoneId: kz.zone_id, corner });
                      }}
                    />
                  ))}
              </g>
            );
          })}

          {/* Editable Desk Functional Zones */}
          {zones.map((z) => {
            const rx = deskToSvgX(z.x1);
            const ry = deskToSvgY(z.y2);
            const rw = (z.x2 - z.x1) * pxPerMeter;
            const rh = (z.y2 - z.y1) * pxPerMeter;
            const isSelected = editing && selectedZoneId === z.id;
            const outOfReach = zoneExceedsReach(z);
            const strokeColor = outOfReach
              ? "#f59e0b"
              : isSelected
                ? "#38bdf8"
                : "rgba(56, 189, 248, 0.45)";
            return (
              <g key={z.id}>
                <rect
                  x={rx}
                  y={ry}
                  width={Math.max(4, rw)}
                  height={Math.max(4, rh)}
                  rx={5}
                  fill={
                    outOfReach
                      ? "rgba(245, 158, 11, 0.12)"
                      : isSelected
                        ? "rgba(56, 189, 248, 0.18)"
                        : "rgba(56, 189, 248, 0.08)"
                  }
                  stroke={strokeColor}
                  strokeWidth={isSelected ? 2 : 1.1}
                  strokeDasharray={outOfReach ? "4 3" : undefined}
                  style={{ cursor: editing ? "move" : "default" }}
                  onPointerDown={(e) => {
                    if (!editing) return;
                    e.stopPropagation();
                    const pt = svgToDesk(e.clientX, e.clientY);
                    if (!pt) return;
                    setSelectedKeepOutId(null);
                    setSelectedZoneId(z.id);
                    setDrag({
                      kind: "zone-move",
                      zoneId: z.id,
                      offsetDx: pt[0] - z.x1,
                      offsetDy: pt[1] - z.y1,
                    });
                  }}
                />
                <text
                  x={rx + 6}
                  y={ry + 13}
                  fill={outOfReach ? "#fcd34d" : "#bae6fd"}
                  fontSize="9.5"
                  fontWeight={isSelected ? 700 : 500}
                  style={{ pointerEvents: "none" }}
                >
                  {z.label}
                </text>
                {rh > 26 && (
                  <text
                    x={rx + 6}
                    y={ry + 24}
                    fill="#94a3b8"
                    fontSize="8"
                    fontFamily="monospace"
                    style={{ pointerEvents: "none" }}
                  >
                    {((z.x2 - z.x1) * 100).toFixed(0)}×{((z.y2 - z.y1) * 100).toFixed(0)}cm
                    {outOfReach ? " · 超臂展" : ""}
                  </text>
                )}

                {/* 4 Corner Resize Handles when Selected in Edit Mode */}
                {isSelected &&
                  (
                    [
                      ["nw", rx, ry, "nwse-resize"],
                      ["ne", rx + rw, ry, "nesw-resize"],
                      ["sw", rx, ry + rh, "nesw-resize"],
                      ["se", rx + rw, ry + rh, "nwse-resize"],
                    ] as const
                  ).map(([corner, hx, hy, cursor]) => (
                    <rect
                      key={corner}
                      x={hx - 4.5}
                      y={hy - 4.5}
                      width={9}
                      height={9}
                      rx={2}
                      fill="#38bdf8"
                      stroke="#0f172a"
                      strokeWidth={1.2}
                      style={{ cursor }}
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        setDrag({ kind: "zone-resize", zoneId: z.id, corner });
                      }}
                    />
                  ))}
              </g>
            );
          })}
        </g>

        {/* Left & Bottom cm Axis Labels */}
        <g fill="#64748b" fontSize="8" fontFamily="monospace">
          {xTicks
            .filter((_, i) => i % 2 === 0)
            .map((x) => (
              <text key={`lx-${x}`} x={deskToSvgX(x)} y={deskBottomPx + 13} textAnchor="middle">
                {Math.round(x * 100)}
              </text>
            ))}
          {yTicks
            .filter((_, i) => i % 2 === 0)
            .map((y) => (
              <text key={`ly-${y}`} x={deskLeftPx - 7} y={deskToSvgY(y) + 3} textAnchor="end">
                {Math.round(y * 100)}
              </text>
            ))}
          <text x={deskLeftPx - 24} y={deskTopPx + 8} textAnchor="middle" fill="#475569">
            cm
          </text>
        </g>

        {/* Arm Link from Base to End-Effector */}
        <line
          x1={baseSvgX}
          y1={baseSvgY}
          x2={eeSvgX}
          y2={eeSvgY}
          stroke="#38bdf8"
          strokeWidth={3}
          strokeLinecap="round"
          strokeOpacity={0.85}
          style={{ pointerEvents: "none" }}
        />

        {/* Draggable B601 Robot Base */}
        <g
          style={{ cursor: editing ? "grab" : "default" }}
          onPointerDown={(e) => {
            if (!editing) return;
            e.stopPropagation();
            setDrag({ kind: "base" });
          }}
        >
          <title>{`B601 基座 · 距左 ${(armBase.desk_x_m * 100).toFixed(1)}cm, 距前 ${(armBase.desk_y_m * 100).toFixed(1)}cm`}</title>
          {editing && (
            <circle
              cx={baseSvgX}
              cy={baseSvgY}
              r={15}
              fill="rgba(56, 189, 248, 0.16)"
              stroke="#38bdf8"
              strokeDasharray="3 2"
            />
          )}
          <circle cx={baseSvgX} cy={baseSvgY} r={9.5} fill="#1e293b" stroke="#e2e8f0" strokeWidth={2} />
          <circle cx={baseSvgX} cy={baseSvgY} r={3} fill="#38bdf8" />
          <text
            x={baseSvgX}
            y={baseSvgY + 21}
            textAnchor="middle"
            fill="#e2e8f0"
            fontSize="9"
            fontWeight={600}
            style={{ pointerEvents: "none" }}
          >
            {editing ? "拖动 B601 基座" : "B601 基座"}
          </text>
        </g>

        {/* Tabletop Objects with Non-Overlapping Labels */}
        {!editing &&
          labels.map(({ obj, cx, cy, lx, ly, boxW }) => {
            const fill = obj.fragile ? "#f59e0b" : "#a78bfa";
            return (
              <g key={obj.object_id}>
                <title>
                  {`${obj.label} (${obj.object_id}) · 区域: ${obj.zone || "未分区"} · base_link (${obj.pose.x.toFixed(2)}, ${obj.pose.y.toFixed(2)}, ${obj.pose.z.toFixed(2)})m`}
                </title>
                <line x1={cx} y1={cy} x2={lx} y2={ly} stroke={fill} strokeWidth={1} strokeOpacity={0.55} />
                <circle cx={cx} cy={cy} r={5.5} fill={fill} stroke="#f8fafc" strokeWidth={1.2} />
                <rect
                  x={lx - boxW / 2}
                  y={ly - 8}
                  width={boxW}
                  height={15}
                  rx={4}
                  fill="rgba(15, 23, 42, 0.92)"
                  stroke={fill}
                  strokeWidth={0.9}
                />
                <text x={lx} y={ly + 3} textAnchor="middle" fill="#f8fafc" fontSize="9">
                  {obj.label}
                </text>
              </g>
            );
          })}

        {/* End Effector */}
        <circle
          cx={eeSvgX}
          cy={eeSvgY}
          r={6}
          fill={snap.gripper_feedback.is_holding_detected ? "#10b981" : "#0ea5e9"}
          stroke="#ffffff"
          strokeWidth={1.8}
          style={{ pointerEvents: "none" }}
        />

        {/* Bottom-Right True Scale Bar (20 cm) */}
        <g transform={`translate(${W - 20 - 0.2 * pxPerMeter}, ${H - 18})`}>
          <line x1={0} y1={0} x2={0.2 * pxPerMeter} y2={0} stroke="#94a3b8" strokeWidth={2} />
          <line x1={0} y1={-4} x2={0} y2={4} stroke="#94a3b8" strokeWidth={1.5} />
          <line x1={0.2 * pxPerMeter} y1={-4} x2={0.2 * pxPerMeter} y2={4} stroke="#94a3b8" strokeWidth={1.5} />
          <text x={0.1 * pxPerMeter} y={-5} textAnchor="middle" fill="#94a3b8" fontSize="8.5" fontFamily="monospace">
            20 cm (1:1)
          </text>
        </g>
      </svg>

      {/* Edit Mode Inspector Controls */}
      {editing && (
        <div className="space-y-3 rounded-lg border border-sky-500/30 bg-slate-950/80 p-3">
          {/* 1. Desk Size & Arm Base Numeric Inputs */}
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
            <label className="space-y-1">
              <span className="text-slate-400">桌面宽度 (左右 cm)</span>
              <NumericCmInput
                valueCm={deskSurface.width_m * 100}
                minCm={40}
                maxCm={300}
                step={5}
                decimals={0}
                onCommitCm={(cm) => {
                  const w = clamp(cm / 100, 0.4, 3.0);
                  setDeskSurface((s) => ({ ...s, width_m: w }));
                  setArmBase((b) => ({ ...b, desk_x_m: clamp(b.desk_x_m, 0.04, w - 0.04) }));
                  setZones((prev) =>
                    prev.map((z) => {
                      const zw = Math.min(z.x2 - z.x1, w);
                      const nx1 = clamp(z.x1, 0, Math.max(0, w - zw));
                      return { ...z, x1: snap05cm(nx1), x2: snap05cm(nx1 + zw) };
                    })
                  );
                }}
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">桌面深度 (前后 cm)</span>
              <NumericCmInput
                valueCm={deskSurface.depth_m * 100}
                minCm={35}
                maxCm={200}
                step={5}
                decimals={0}
                onCommitCm={(cm) => {
                  const d = clamp(cm / 100, 0.35, 2.0);
                  setDeskSurface((s) => ({ ...s, depth_m: d }));
                  setArmBase((b) => ({ ...b, desk_y_m: clamp(b.desk_y_m, 0.04, d - 0.04) }));
                  setZones((prev) =>
                    prev.map((z) => {
                      const zd = Math.min(z.y2 - z.y1, d);
                      const ny1 = clamp(z.y1, 0, Math.max(0, d - zd));
                      return { ...z, y1: snap05cm(ny1), y2: snap05cm(ny1 + zd) };
                    })
                  );
                }}
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">基座距左 (cm，可拖动)</span>
              <NumericCmInput
                valueCm={armBase.desk_x_m * 100}
                minCm={4}
                maxCm={Math.round(deskW * 100) - 4}
                step={1}
                onCommitCm={(cm) =>
                  setArmBase((b) => ({
                    ...b,
                    desk_x_m: clamp(cm / 100, 0.04, deskW - 0.04),
                  }))
                }
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">基座距前 (cm，可拖动)</span>
              <NumericCmInput
                valueCm={armBase.desk_y_m * 100}
                minCm={4}
                maxCm={Math.round(deskD * 100) - 4}
                step={1}
                onCommitCm={(cm) =>
                  setArmBase((b) => ({
                    ...b,
                    desk_y_m: clamp(cm / 100, 0.04, deskD - 0.04),
                  }))
                }
              />
            </label>
          </div>

          {/* 2. Quick-Add Zone Presets */}
          <div className="flex flex-wrap items-center gap-1.5 border-t border-slate-800 pt-2.5">
            <span className="text-slate-400 mr-1">新增区域:</span>
            {ZONE_PRESETS.map((p) => (
              <button
                key={p.idPrefix}
                onClick={() => handleAddZone(p)}
                className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-200 hover:border-sky-500/60 hover:text-sky-300"
              >
                <Plus className="h-3 w-3" /> {p.label}
              </button>
            ))}
          </div>

          {/* 2.5 Keep-Out Zones Management (One-Click Select / Delete / Add) */}
          <div className="flex flex-wrap items-center gap-1.5 border-t border-slate-800 pt-2.5">
            <span className="text-rose-300/90 mr-1">避障禁区:</span>
            {keepOutZones.length === 0 ? (
              <span className="text-slate-500">当前无禁区（点击右侧可新增，或点上方「恢复默认」还原）</span>
            ) : (
              keepOutZones.map((kz) => {
                const active = selectedKeepOutId === kz.zone_id;
                return (
                  <span
                    key={kz.zone_id}
                    className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 ${
                      active
                        ? "border-rose-400 bg-rose-500/20 text-rose-100"
                        : "border-rose-500/40 bg-rose-500/10 text-rose-200"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedZoneId(null);
                        setSelectedKeepOutId(kz.zone_id);
                      }}
                      className="hover:underline"
                    >
                      {kz.label}
                    </button>
                    <button
                      type="button"
                      title={`删除禁区「${kz.label}」`}
                      onClick={() => handleDeleteKeepOut(kz.zone_id)}
                      className="ml-0.5 rounded p-0.5 text-rose-300 hover:bg-rose-500/30 hover:text-white"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </span>
                );
              })
            )}
            <button
              type="button"
              onClick={handleAddKeepOut}
              className="inline-flex items-center gap-1 rounded border border-rose-500/40 bg-slate-900 px-2 py-0.5 text-rose-200 hover:border-rose-400 hover:bg-rose-500/15"
            >
              <Plus className="h-3 w-3" /> 新增避障禁区
            </button>
          </div>

          {/* 3. Selected Keep-Out Zone OR Selected Desk Zone Fine-Grained Editor */}
          {selectedKeepOut ? (
            <div className="space-y-2 border-t border-slate-800 pt-2.5">
              <div className="flex items-center justify-between">
                <span className="font-medium text-rose-300">
                  已选避障禁区：{selectedKeepOut.label} ({selectedKeepOut.zone_id}) — 可在图上拖动/缩放，或直接删除后点击「保存布局」
                </span>
                <button
                  type="button"
                  onClick={() => handleDeleteKeepOut(selectedKeepOut.zone_id)}
                  className="inline-flex items-center gap-1 rounded bg-rose-500/20 px-2 py-1 text-rose-200 hover:bg-rose-500/35"
                >
                  <Trash2 className="h-3.5 w-3.5" /> 删除禁区
                </button>
              </div>
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
                <label className="space-y-1">
                  <span className="text-slate-400">禁区名称</span>
                  <input
                    value={selectedKeepOut.label}
                    onChange={(e) =>
                      setKeepOutZones((prev) =>
                        prev.map((kz) =>
                          kz.zone_id === selectedKeepOut.zone_id ? { ...kz, label: e.target.value } : kz
                        )
                      )
                    }
                    className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">前向 X 起 (cm)</span>
                  <NumericCmInput
                    valueCm={selectedKeepOut.x_min * 100}
                    minCm={-80}
                    maxCm={120}
                    step={1}
                    onCommitCm={(cm) =>
                      setKeepOutZones((prev) =>
                        prev.map((kz) =>
                          kz.zone_id === selectedKeepOut.zone_id
                            ? { ...kz, x_min: Number((cm / 100).toFixed(4)) }
                            : kz
                        )
                      )
                    }
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">前向 X 止 (cm)</span>
                  <NumericCmInput
                    valueCm={selectedKeepOut.x_max * 100}
                    minCm={-80}
                    maxCm={120}
                    step={1}
                    onCommitCm={(cm) =>
                      setKeepOutZones((prev) =>
                        prev.map((kz) =>
                          kz.zone_id === selectedKeepOut.zone_id
                            ? { ...kz, x_max: Number((cm / 100).toFixed(4)) }
                            : kz
                        )
                      )
                    }
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">左右 Y 范围右端 (cm)</span>
                  <NumericCmInput
                    valueCm={selectedKeepOut.y_min * 100}
                    minCm={-100}
                    maxCm={100}
                    step={1}
                    onCommitCm={(cm) =>
                      setKeepOutZones((prev) =>
                        prev.map((kz) =>
                          kz.zone_id === selectedKeepOut.zone_id
                            ? { ...kz, y_min: Number((cm / 100).toFixed(4)) }
                            : kz
                        )
                      )
                    }
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">左右 Y 范围左端 (cm)</span>
                  <NumericCmInput
                    valueCm={selectedKeepOut.y_max * 100}
                    minCm={-100}
                    maxCm={100}
                    step={1}
                    onCommitCm={(cm) =>
                      setKeepOutZones((prev) =>
                        prev.map((kz) =>
                          kz.zone_id === selectedKeepOut.zone_id
                            ? { ...kz, y_max: Number((cm / 100).toFixed(4)) }
                            : kz
                        )
                      )
                    }
                  />
                </label>
              </div>
            </div>
          ) : selectedZone ? (
            <div className="space-y-2 border-t border-slate-800 pt-2.5">
              <div className="flex items-center justify-between">
                <span className="font-medium text-sky-300">
                  已选区域：{selectedZone.label} ({selectedZone.id}) — 可在图上直接拖动位置或拖拽四角缩放
                </span>
                <button
                  onClick={() => handleDeleteZone(selectedZone.id)}
                  className="inline-flex items-center gap-1 rounded bg-rose-500/15 px-2 py-1 text-rose-300 hover:bg-rose-500/30"
                >
                  <Trash2 className="h-3.5 w-3.5" /> 删除区域
                </button>
              </div>
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
                <label className="space-y-1">
                  <span className="text-slate-400">区域名称</span>
                  <input
                    value={selectedZone.label}
                    onChange={(e) =>
                      setZones((prev) =>
                        prev.map((z) => (z.id === selectedZone.id ? { ...z, label: e.target.value } : z))
                      )
                    }
                    className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">宽度 (左右 cm)</span>
                  <NumericCmInput
                    valueCm={(selectedZone.x2 - selectedZone.x1) * 100}
                    minCm={6}
                    maxCm={Math.round(deskW * 100)}
                    step={1}
                    onCommitCm={(cm) => {
                      const nw = clamp(cm / 100, 0.06, deskW);
                      setZones((prev) =>
                        prev.map((z) => {
                          if (z.id !== selectedZone.id) return z;
                          const cx = (z.x1 + z.x2) / 2;
                          const x1 = clamp(cx - nw / 2, 0, deskW - nw);
                          return { ...z, x1: snap05cm(x1), x2: snap05cm(x1 + nw) };
                        })
                      );
                    }}
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">长度/深度 (前后 cm)</span>
                  <NumericCmInput
                    valueCm={(selectedZone.y2 - selectedZone.y1) * 100}
                    minCm={6}
                    maxCm={Math.round(deskD * 100)}
                    step={1}
                    onCommitCm={(cm) => {
                      const nd = clamp(cm / 100, 0.06, deskD);
                      setZones((prev) =>
                        prev.map((z) => {
                          if (z.id !== selectedZone.id) return z;
                          const cy = (z.y1 + z.y2) / 2;
                          const y1 = clamp(cy - nd / 2, 0, deskD - nd);
                          return { ...z, y1: snap05cm(y1), y2: snap05cm(y1 + nd) };
                        })
                      );
                    }}
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">中心距左 (cm)</span>
                  <NumericCmInput
                    valueCm={((selectedZone.x1 + selectedZone.x2) / 2) * 100}
                    minCm={0}
                    maxCm={Math.round(deskW * 100)}
                    step={1}
                    onCommitCm={(cm) => {
                      const cx = cm / 100;
                      setZones((prev) =>
                        prev.map((z) => {
                          if (z.id !== selectedZone.id) return z;
                          const w = z.x2 - z.x1;
                          const x1 = clamp(cx - w / 2, 0, deskW - w);
                          return { ...z, x1: snap05cm(x1), x2: snap05cm(x1 + w) };
                        })
                      );
                    }}
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">中心距前 (cm)</span>
                  <NumericCmInput
                    valueCm={((selectedZone.y1 + selectedZone.y2) / 2) * 100}
                    minCm={0}
                    maxCm={Math.round(deskD * 100)}
                    step={1}
                    onCommitCm={(cm) => {
                      const cy = cm / 100;
                      setZones((prev) =>
                        prev.map((z) => {
                          if (z.id !== selectedZone.id) return z;
                          const d = z.y2 - z.y1;
                          const y1 = clamp(cy - d / 2, 0, deskD - d);
                          return { ...z, y1: snap05cm(y1), y2: snap05cm(y1 + d) };
                        })
                      );
                    }}
                  />
                </label>
              </div>
            </div>
          ) : (
            <div className="border-t border-slate-800 pt-2 text-slate-400">
              点击图上任意功能区域可选中编辑尺寸/名称或删除；直接拖动 B601 基座可调整机械臂安装位置。
            </div>
          )}
        </div>
      )}

      {/* Legend Bar */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-slate-400">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-violet-400 border border-white/70" /> 普通物体
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-amber-500 border border-white/70" /> 易碎/液体物体
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-sky-500 border border-white" /> 机械臂末端（夹持变绿）
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-4 rounded-sm border border-sky-400/60 bg-sky-500/20" /> 推荐活动范围 ({(armReach.recommended_reach_m * 100).toFixed(0)}cm)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-4 rounded-sm border border-dashed border-indigo-400/70 bg-indigo-500/15" /> 最大臂展 ({(armReach.max_reach_m * 100).toFixed(1)}cm)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-4 rounded-sm border border-rose-400/70 bg-rose-500/15" /> 避障禁区
        </span>
      </div>
    </div>
  );
};

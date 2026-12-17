"""SkillOptimizer: Reversible post-teaching trajectory cleanup, verbal refinement,
partial segment replacement, and versioned rollback for learned trajectory skills.

Capabilities:
  1. `optimize_trajectory`: RDP obstacle-envelope-preserving waypoint simplification +
     C2 minimum-jerk trajectory re-planning on free-space `transit` segments (fixing
     jittery/detoured A->B demonstrations while preserving delicate `interaction` paths),
     plus optional accidental short-wait pruning.
  2. `refine`: Persistent verbal/UI incremental tuning (bounded per-segment Cartesian XYZ
     and yaw offsets, per-segment or global speed scale, wait durations, L2 visual alignment
     mode toggle, target query edits, trigger phrase additions, segment deletion).
  3. `replace_segment`: Seamless single-segment replacement after safe `re_teach_segment`.
  4. `rollback`: One-click restore of any previous revision snapshot from `revisions/`.
"""

from __future__ import annotations

import json
import logging
import math
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from rebot_agent.core.config import ArmLimitsConfig, TeachingConfig
from rebot_agent.robot_runtime.teaching.codec import (
    decode_trajectory_frames,
    encode_trajectory_frames,
    resample_segment_uniform,
    smooth_endpoint_preserving,
)
from rebot_agent.robot_runtime.teaching.compiler import (
    build_trigger_phrases,
    render_learned_skill_markdown,
    render_learned_workflow,
)
from rebot_agent.robot_runtime.teaching.models import (
    KeyframeAnchor,
    LearnedSegment,
    LearnedTrajectoryV1,
    RefinementRecord,
    TeachSampleFrame,
    TrajectoryOptimizationReport,
)

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.skills.manager import SkillManager

logger = logging.getLogger("rebot_agent.robot_runtime.teaching.optimizer")

_MAX_REVISIONS = 10
_PER_EDIT_MAX_OFFSET_M = 0.05
_CUMULATIVE_MAX_OFFSET_M = 0.10
_PER_EDIT_MAX_YAW_DEG = 15.0
_CUMULATIVE_MAX_YAW_DEG = 25.0


# ---------------------------------------------------------------------------
# Pure Joint-Space RDP Simplification & Minimum-Jerk Re-Planning Helpers
# ---------------------------------------------------------------------------


def _point_to_segment_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-12:
        return float(np.linalg.norm(pt - a))
    t = float(np.clip(np.dot(pt - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(pt - proj))


def rdp_joint_waypoints(q_mat: np.ndarray, tol_rad: float = 0.06) -> list[int]:
    """Ramer-Douglas-Peucker simplification in joint space preserving obstacle-avoidance inflections."""
    n = int(q_mat.shape[0])
    if n <= 2:
        return list(range(n))

    keep = [False] * n
    keep[0] = True
    keep[n - 1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 <= i0 + 1:
            continue
        a = q_mat[i0]
        b = q_mat[i1]
        max_d = -1.0
        best_idx = -1
        for k in range(i0 + 1, i1):
            d = _point_to_segment_dist(q_mat[k], a, b)
            if d > max_d:
                max_d = d
                best_idx = k
        if max_d > tol_rad and best_idx > 0:
            keep[best_idx] = True
            stack.append((i0, best_idx))
            stack.append((best_idx, i1))
    return [i for i, flag in enumerate(keep) if flag]


def build_min_jerk_piecewise(
    waypoints_qg: np.ndarray,
    *,
    fps: float,
    dof: int,
    max_joint_vel_rad_s: float = 0.60,
    min_leg_duration_sec: float = 0.25,
) -> tuple[np.ndarray, float]:
    """Generate smooth C2 zero-endpoint-velocity minimum-jerk frames connecting joint waypoints."""
    wps = np.asarray(waypoints_qg, dtype=np.float64)
    if wps.shape[0] <= 1:
        return wps.copy(), 0.0

    chunks: list[np.ndarray] = []
    total_dur = 0.0
    for leg in range(wps.shape[0] - 1):
        p0 = wps[leg]
        p1 = wps[leg + 1]
        delta_q = float(np.max(np.abs(p1[:dof] - p0[:dof])))
        # Min-jerk peak speed is 1.875 * |dq| / T
        leg_dur = max(min_leg_duration_sec, (1.875 * delta_q) / max(0.08, float(max_joint_vel_rad_s)))
        n_steps = max(2, int(math.ceil(leg_dur * fps)) + 1)
        u = np.linspace(0.0, 1.0, n_steps, dtype=np.float64)
        s = (10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5)[:, None]
        seg = p0[None, :] + s * (p1 - p0)[None, :]
        if chunks:
            seg = seg[1:]  # avoid duplicate boundary knot
        chunks.append(seg)
        total_dur += leg_dur

    out = np.vstack(chunks)
    out[:, dof] = np.clip(out[:, dof], 0.0, 1.0)
    return out, total_dur


def _trajectory_metrics(frames: np.ndarray, segments: list[LearnedSegment], dof: int, fps: float) -> tuple[float, float]:
    """Compute total joint-space path length (rad) and peak acceleration (rad/s^2) across motion segments."""
    if frames.shape[0] < 2:
        return 0.0, 0.0
    dt = 1.0 / max(10.0, float(fps))
    total_path = 0.0
    peak_acc = 0.0
    for seg in segments:
        if seg.kind != "motion":
            continue
        fs = max(0, int(seg.frame_start or 0))
        fe = min(frames.shape[0], int(seg.frame_end or 0))
        if fe - fs < 2:
            continue
        q = frames[fs:fe, :dof]
        dq = np.diff(q, axis=0)
        total_path += float(np.sum(np.linalg.norm(dq, axis=1)))
        if q.shape[0] >= 3:
            ddq = np.diff(dq, axis=0) / (dt * dt)
            peak_acc = max(peak_acc, float(np.max(np.abs(ddq))))
    return total_path, peak_acc


def _match_segments(
    segments: list[LearnedSegment],
    target: str | None,
    *,
    kind_filter: str | None = None,
) -> list[LearnedSegment]:
    pool = [s for s in segments if (kind_filter is None or s.kind == kind_filter)]
    if not target or target.strip().lower() in ("all", "全部", "*"):
        return pool
    t = target.strip().lower()
    # Exact segment_id match
    exact = [s for s in pool if s.segment_id.lower() == t]
    if exact:
        return exact
    # Ordinal Chinese/digit match ("1", "第1段", "第一段")
    cn_map = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    num_match: int | None = None
    if t.isdigit():
        num_match = int(t)
    else:
        for ch, val in cn_map.items():
            if f"第{ch}" in t:
                num_match = val
                break
        if num_match is None:
            digits = "".join(c for c in t if c.isdigit())
            if digits and ("第" in t or "段" in t or "步" in t):
                num_match = int(digits)
    if num_match is not None and 1 <= num_match <= len(segments):
        cand = segments[num_match - 1]
        if kind_filter is None or cand.kind == kind_filter:
            return [cand]
    # Substring match against title / annotation / segment_id
    return [
        s
        for s in pool
        if t in s.title.lower() or t in s.annotation.lower() or t in s.segment_id.lower()
    ]


class SkillOptimizer:
    """Reversible optimizer, verbal refiner, and segment replacer for learned trajectory skills."""

    def __init__(
        self,
        skill_manager: SkillManager,
        teaching_cfg: TeachingConfig,
        arm_limits: ArmLimitsConfig,
    ) -> None:
        self._skill_manager = skill_manager
        self._cfg = teaching_cfg
        self._limits = arm_limits

    def _load(self, skill_name: str) -> tuple[Path, str, list[str], LearnedTrajectoryV1]:
        entry, raw = self._skill_manager.load_learned_trajectory(skill_name)
        traj = LearnedTrajectoryV1.model_validate(raw)
        skill_dir = Path(entry.path)
        description = entry.description or f"通过人工拖动示教习得的本地技能「{traj.display_title}」。"
        triggers = list(entry.trigger_phrases or build_trigger_phrases(traj.goal))
        return skill_dir, description, triggers, traj

    def _write_revision_backup(
        self,
        skill_dir: Path,
        traj: LearnedTrajectoryV1,
        *,
        description: str,
        triggers: list[str],
        op_kind: Literal["refine", "optimize", "re_teach_segment", "delete_segment", "rollback"],
        summary: str,
        patch: dict[str, Any],
    ) -> RefinementRecord:
        rev_id = f"rev_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        rev_dir = skill_dir / "revisions"
        rev_dir.mkdir(parents=True, exist_ok=True)
        backup_rel = f"revisions/{rev_id}.json"
        backup_payload = {
            "revision_id": rev_id,
            "description": description,
            "trigger_phrases": triggers,
            "trajectory": traj.model_dump(),
        }
        (skill_dir / backup_rel).write_text(
            json.dumps(backup_payload, ensure_ascii=False),
            encoding="utf-8",
        )
        # Prune oldest backup files beyond _MAX_REVISIONS
        existing = sorted(rev_dir.glob("rev_*.json"), key=lambda p: p.stat().st_mtime)
        for old in existing[:-_MAX_REVISIONS]:
            try:
                old.unlink()
            except OSError:
                pass
        return RefinementRecord(
            revision_id=rev_id,
            op_kind=op_kind,
            summary=summary,
            patch=patch,
            backup_rel_path=backup_rel,
        )

    def _clamp_frames_to_limits(self, frames: np.ndarray, dof: int) -> tuple[np.ndarray, list[str]]:
        out = frames.copy()
        warnings: list[str] = []
        jmin = np.asarray(self._limits.joint_min_rad[:dof], dtype=np.float64)
        jmax = np.asarray(self._limits.joint_max_rad[:dof], dtype=np.float64)
        for j in range(dof):
            clipped = np.clip(out[:, j], float(jmin[j]), float(jmax[j]))
            if not np.allclose(clipped, out[:, j], atol=1e-5):
                warnings.append(f"J{j + 1} 优化轨迹已自动限幅在安全软限位内。")
            out[:, j] = clipped
        out[:, dof] = np.clip(out[:, dof], 0.0, 1.0)
        return out, warnings

    def _repack_and_persist(
        self,
        *,
        skill_name: str,
        traj: LearnedTrajectoryV1,
        segment_frame_chunks: dict[str, np.ndarray],
        description: str,
        triggers: list[str],
        record: RefinementRecord,
    ) -> LearnedTrajectoryV1:
        dof = int(traj.dof)
        fps = max(10.0, float(traj.fps))
        master_list: list[np.ndarray] = []
        cursor = 0
        new_segments: list[LearnedSegment] = []
        wait_params: dict[str, float] = {}
        wait_idx = 0
        total_dur = 0.0

        for seg in traj.segments:
            if seg.kind == "motion":
                chunk = segment_frame_chunks.get(seg.segment_id)
                if chunk is None or chunk.shape[0] == 0:
                    continue
                f_start = cursor
                f_end = cursor + int(chunk.shape[0])
                master_list.append(chunk)
                cursor = f_end
                dt = 1.0 / fps
                dur = round(max(0.15, (chunk.shape[0] - 1) * dt), 2)
                max_vel = (
                    float(np.max(np.abs(np.diff(chunk[:, :dof], axis=0)) / dt))
                    if chunk.shape[0] > 1
                    else 0.0
                )
                new_segments.append(
                    seg.model_copy(
                        update={
                            "frame_start": f_start,
                            "frame_end": f_end,
                            "duration_sec": dur,
                            "max_joint_vel_rad_s": round(max_vel, 3),
                        }
                    )
                )
                total_dur += dur
            elif seg.kind == "wait":
                wait_idx += 1
                pname = seg.param_name or f"wait_{wait_idx}_sec"
                wait_params[pname] = round(max(0.1, float(seg.duration_sec)), 2)
                new_segments.append(seg.model_copy(update={"param_name": pname}))
                total_dur += float(seg.duration_sec)
            else:
                new_segments.append(seg)
                total_dur += float(seg.duration_sec or 0.5)

        if master_list:
            all_frames = np.vstack(master_list)
        else:
            q0 = traj.start_joints_rad[:dof] if len(traj.start_joints_rad) >= dof else [0.0] * dof
            all_frames = np.array([[*q0, float(traj.start_gripper_open_ratio)]], dtype=np.float64)

        all_frames, lim_warnings = self._clamp_frames_to_limits(all_frames, dof)
        history = [*traj.refinement_history, record][-_MAX_REVISIONS:]

        updated = traj.model_copy(
            update={
                "segments": new_segments,
                "frames_encoded": encode_trajectory_frames(all_frames),
                "start_joints_rad": [round(float(v), 5) for v in all_frames[0, :dof]],
                "end_joints_rad": [round(float(v), 5) for v in all_frames[-1, :dof]],
                "has_gripper_actions": any(s.kind == "gripper" for s in new_segments),
                "wait_parameters": wait_params,
                "total_duration_sec": round(total_dur, 2),
                "refinement_history": history,
                "safety_check": {
                    **(traj.safety_check or {}),
                    "frame_count": int(all_frames.shape[0]),
                    "segment_count": len(new_segments),
                    "warnings": lim_warnings,
                },
            }
        )

        wf = render_learned_workflow(updated, default_speed_scale=self._cfg.default_replay_speed_scale)
        md = render_learned_skill_markdown(
            updated,
            description=description,
            triggers=triggers,
            default_speed_scale=self._cfg.default_replay_speed_scale,
        )
        self._skill_manager.save_learned_trajectory(
            skill_name,
            updated.model_dump(),
            workflow_payload=wf,
            skill_md_text=md,
            notify=True,
        )
        return updated

    # -----------------------------------------------------------------------
    # 1. Trajectory Cleanup & Transit Smoothing Optimization
    # -----------------------------------------------------------------------

    def optimize_trajectory(
        self,
        skill_name: str,
        *,
        mode: Literal["simplify_transit", "direct_transit", "smooth_all"] = "simplify_transit",
        segment_target: str | None = None,
        simplify_tol_rad: float = 0.06,
        drop_short_waits_sec: float | None = None,
    ) -> TrajectoryOptimizationReport:
        """Clean up jitter, detours, and accidental hesitation pauses while preserving obstacle envelopes."""
        skill_dir, description, triggers, traj = self._load(skill_name)
        dof = int(traj.dof)
        fps = max(10.0, float(traj.fps))
        frames = decode_trajectory_frames(traj.frames_encoded)
        frames_before = int(frames.shape[0])
        path_before, acc_before = _trajectory_metrics(frames, traj.segments, dof, fps)

        targeted_segs = _match_segments(traj.segments, segment_target, kind_filter="motion")
        targeted_ids = {s.segment_id for s in targeted_segs}

        chunks: dict[str, np.ndarray] = {}
        optimized_ids: list[str] = []
        warnings: list[str] = []

        for seg in traj.segments:
            if seg.kind != "motion":
                continue
            fs = max(0, int(seg.frame_start or 0))
            fe = min(frames.shape[0], int(seg.frame_end or 0))
            seg_arr = frames[fs:fe].copy()
            if seg_arr.shape[0] < 3 or seg.segment_id not in targeted_ids:
                chunks[seg.segment_id] = seg_arr
                continue

            is_interaction = seg.segment_role == "interaction" or seg.anchor_id is not None
            if mode == "direct_transit":
                if is_interaction and not segment_target:
                    # Never blind-straighten delicate interaction segments unless explicitly requested
                    chunks[seg.segment_id] = smooth_endpoint_preserving(seg_arr, window=5)
                else:
                    wps = np.vstack([seg_arr[0], seg_arr[-1]])
                    new_arr, _dur = build_min_jerk_piecewise(wps, fps=fps, dof=dof, max_joint_vel_rad_s=0.60)
                    chunks[seg.segment_id] = new_arr
                    optimized_ids.append(seg.segment_id)
            elif mode == "simplify_transit":
                if is_interaction and not segment_target:
                    # Preserve contact/interaction path geometry; only gentle de-jitter
                    chunks[seg.segment_id] = smooth_endpoint_preserving(seg_arr, window=5)
                    optimized_ids.append(seg.segment_id)
                else:
                    wp_idxs = rdp_joint_waypoints(seg_arr[:, :dof], tol_rad=max(0.015, float(simplify_tol_rad)))
                    wps = seg_arr[wp_idxs]
                    new_arr, _dur = build_min_jerk_piecewise(wps, fps=fps, dof=dof, max_joint_vel_rad_s=0.60)
                    chunks[seg.segment_id] = new_arr
                    optimized_ids.append(seg.segment_id)
            else:  # smooth_all
                chunks[seg.segment_id] = smooth_endpoint_preserving(seg_arr, window=7)
                optimized_ids.append(seg.segment_id)

        # Optional pruning of accidental short hesitation waits
        waits_removed = 0
        kept_segments = list(traj.segments)
        if drop_short_waits_sec is not None and drop_short_waits_sec > 0.0:
            filtered: list[LearnedSegment] = []
            for seg in kept_segments:
                if seg.kind == "wait" and seg.duration_sec <= float(drop_short_waits_sec) and not seg.annotation:
                    waits_removed += 1
                    continue
                filtered.append(seg)
            kept_segments = filtered

        if not optimized_ids and waits_removed == 0:
            return TrajectoryOptimizationReport(
                skill_name=skill_name,
                mode=mode,
                revision_id="",
                frames_before=frames_before,
                frames_after=frames_before,
                path_length_before_rad=round(path_before, 3),
                path_length_after_rad=round(path_before, 3),
                peak_accel_before_rad_s2=round(acc_before, 2),
                peak_accel_after_rad_s2=round(acc_before, 2),
                message="未找到符合条件的可优化轨迹段。",
            )

        rec = self._write_revision_backup(
            skill_dir,
            traj,
            description=description,
            triggers=triggers,
            op_kind="optimize",
            summary=f"轨迹优化({mode})：优化 {len(optimized_ids)} 段，清理 {waits_removed} 个短暂停顿",
            patch={
                "mode": mode,
                "segment_target": segment_target,
                "simplify_tol_rad": simplify_tol_rad,
                "drop_short_waits_sec": drop_short_waits_sec,
            },
        )
        updated = self._repack_and_persist(
            skill_name=skill_name,
            traj=traj.model_copy(update={"segments": kept_segments}),
            segment_frame_chunks=chunks,
            description=description,
            triggers=triggers,
            record=rec,
        )
        new_frames = decode_trajectory_frames(updated.frames_encoded)
        path_after, acc_after = _trajectory_metrics(new_frames, updated.segments, dof, fps)
        red_pct = ((path_before - path_after) / path_before * 100.0) if path_before > 1e-4 else 0.0

        return TrajectoryOptimizationReport(
            skill_name=skill_name,
            mode=mode,
            revision_id=rec.revision_id,
            segments_optimized=optimized_ids,
            waits_removed=waits_removed,
            frames_before=frames_before,
            frames_after=int(new_frames.shape[0]),
            path_length_before_rad=round(path_before, 3),
            path_length_after_rad=round(path_after, 3),
            path_reduction_pct=round(red_pct, 1),
            peak_accel_before_rad_s2=round(acc_before, 2),
            peak_accel_after_rad_s2=round(acc_after, 2),
            warnings=warnings,
            message=(
                f"已优化技能「{updated.display_title}」（{len(optimized_ids)} 段轨迹平滑净化"
                + (f"，移除 {waits_removed} 个多余短停顿" if waits_removed else "")
                + f"，关节路径缩短 {red_pct:.1f}%，峰值加速度 {acc_before:.1f} → {acc_after:.1f} rad/s²；可随时撤销）。"
            ),
        )

    # -----------------------------------------------------------------------
    # 2. Persistent Verbal / UI Incremental Refinement
    # -----------------------------------------------------------------------

    def refine(
        self,
        skill_name: str,
        *,
        segment_target: str | None = None,
        offset_xyz_m: list[float] | None = None,
        offset_yaw_deg: float | None = None,
        reset_offsets: bool = False,
        segment_speed_scale: float | None = None,
        default_speed_scale: float | None = None,
        wait_overrides: dict[str, float] | None = None,
        visual_alignment_mode: Literal["auto", "required", "off"] | None = None,
        verify_mode: Literal["auto", "proprioceptive", "vlm", "off"] | None = None,
        target_query: str | None = None,
        add_trigger_phrases: list[str] | None = None,
        delete_segment_id: str | None = None,
        grip_force: Literal["soft", "normal", "firm"] | None = None,
        max_torque_nm: float | None = None,
    ) -> dict[str, Any]:
        """Apply bounded persistent refinements to an existing learned skill with full rollback backup."""
        skill_dir, description, triggers, traj = self._load(skill_name)
        frames = decode_trajectory_frames(traj.frames_encoded)
        segments = [s.model_copy(deep=True) for s in traj.segments]
        keyframes = [k.model_copy(deep=True) for k in traj.keyframes]
        changes: list[str] = []
        warnings: list[str] = []

        # Optional segment deletion (e.g., deleting an accidental wait segment)
        if delete_segment_id:
            del_matches = _match_segments(segments, delete_segment_id)
            if not del_matches:
                raise ValueError(f"未找到要删除的步骤段 '{delete_segment_id}'。")
            del_ids = {s.segment_id for s in del_matches}
            remaining = [s for s in segments if s.segment_id not in del_ids]
            if not remaining:
                raise ValueError("不能删除技能的最后一个有效步骤段。")
            segments = remaining
            changes.append(f"删除步骤段 {', '.join(sorted(del_ids))}")

        # Segment-level Cartesian XYZ / Yaw bias & per-segment speed override
        if offset_xyz_m is not None or offset_yaw_deg is not None or reset_offsets or segment_speed_scale is not None:
            matched = _match_segments(segments, segment_target, kind_filter="motion")
            if not matched:
                # If no explicit target given and skill has interaction segments, prefer interaction segments for offsets
                matched = [s for s in segments if s.kind == "motion"]
            if not matched:
                raise ValueError(f"未找到可微调的运动段（target={segment_target!r}）。")
            if offset_xyz_m is not None:
                if len(offset_xyz_m) != 3:
                    raise ValueError("offset_xyz_m 必须为长度 3 的 [dx, dy, dz] 米制向量。")
                step_xyz = [
                    float(np.clip(float(v), -_PER_EDIT_MAX_OFFSET_M, _PER_EDIT_MAX_OFFSET_M))
                    for v in offset_xyz_m
                ]
                if any(abs(float(a) - b) > 1e-5 for a, b in zip(offset_xyz_m, step_xyz, strict=True)):
                    warnings.append(f"单次空间微调已安全限幅至 ±{_PER_EDIT_MAX_OFFSET_M * 100:.0f}cm。")
            else:
                step_xyz = None

            step_yaw = (
                float(np.clip(float(offset_yaw_deg), -_PER_EDIT_MAX_YAW_DEG, _PER_EDIT_MAX_YAW_DEG))
                if offset_yaw_deg is not None
                else None
            )

            for seg in matched:
                if reset_offsets:
                    seg.cartesian_bias_m = [0.0, 0.0, 0.0]
                    seg.yaw_bias_deg = 0.0
                if step_xyz is not None:
                    cur = list(seg.cartesian_bias_m[:3]) + [0.0] * max(0, 3 - len(seg.cartesian_bias_m))
                    seg.cartesian_bias_m = [
                        round(float(np.clip(cur[i] + step_xyz[i], -_CUMULATIVE_MAX_OFFSET_M, _CUMULATIVE_MAX_OFFSET_M)), 4)
                        for i in range(3)
                    ]
                if step_yaw is not None:
                    seg.yaw_bias_deg = round(
                        float(np.clip(seg.yaw_bias_deg + step_yaw, -_CUMULATIVE_MAX_YAW_DEG, _CUMULATIVE_MAX_YAW_DEG)),
                        2,
                    )
                if segment_speed_scale is not None:
                    seg.speed_scale_override = round(float(np.clip(segment_speed_scale, 0.1, 1.0)), 2)

            if reset_offsets:
                changes.append("重置段级空间偏置")
            if step_xyz is not None:
                changes.append(
                    f"调整 {', '.join(s.segment_id for s in matched)} 偏置 Δxyz="
                    f"[{step_xyz[0] * 100:+.1f}, {step_xyz[1] * 100:+.1f}, {step_xyz[2] * 100:+.1f}]cm"
                )
            if step_yaw is not None:
                changes.append(f"调整偏航 {step_yaw:+.1f}°")
            if segment_speed_scale is not None:
                changes.append(f"设置 {', '.join(s.segment_id for s in matched)} 速度倍率为 {segment_speed_scale:.2f}x")

        # Global speed scale
        new_default_speed = traj.default_speed_scale
        if default_speed_scale is not None:
            new_default_speed = round(float(np.clip(default_speed_scale, 0.1, 1.0)), 2)
            changes.append(f"默认回放速度调整为 {new_default_speed:.2f}x")

        # Persistent wait overrides
        if wait_overrides:
            for key, sec in wait_overrides.items():
                val = round(max(0.2, min(300.0, float(sec))), 2)
                hit = False
                for seg in segments:
                    if seg.kind == "wait" and (seg.param_name == key or seg.segment_id == key or key in seg.title):
                        seg.duration_sec = val
                        hit = True
                if not hit:
                    # Apply to first wait segment if user passed generic key like "wait"
                    first_wait = next((s for s in segments if s.kind == "wait"), None)
                    if first_wait is not None:
                        first_wait.duration_sec = val
                        hit = True
                if hit:
                    changes.append(f"等待 {key} 更新为 {val:g}s")

        # Visual alignment / post-verify policy toggles & target query update
        new_vis_mode = traj.visual_alignment_mode
        if visual_alignment_mode is not None:
            new_vis_mode = visual_alignment_mode
            changes.append(f"视觉对准模式设为 {visual_alignment_mode}")

        new_ver_mode = traj.verify_mode
        if verify_mode is not None:
            new_ver_mode = verify_mode
            changes.append(f"动作后验收模式设为 {verify_mode}")

        if target_query is not None and target_query.strip():
            tq = target_query.strip()
            for kf in keyframes:
                if isinstance(kf.visual_anchor, dict):
                    kf.visual_anchor["target_query"] = tq
            changes.append(f"视觉锚点目标更新为「{tq}」")

        # Gripper force preset / torque limit overrides on gripper segments
        if grip_force is not None or max_torque_nm is not None:
            g_matches = _match_segments(segments, segment_target, kind_filter="gripper")
            if not g_matches:
                # Default to closing gripper segments (or all gripper segments if none explicitly close)
                g_matches = [
                    s for s in segments
                    if s.kind == "gripper" and (s.gripper_action == "close" or (s.target_open_ratio is not None and s.target_open_ratio < 0.5))
                ] or [s for s in segments if s.kind == "gripper"]
            if not g_matches:
                raise ValueError(f"未找到可调整力度的夹爪步骤段（target={segment_target!r}）。")
            clamped_tq = (
                round(max(0.15, min(2.20, float(max_torque_nm))), 3)
                if max_torque_nm is not None
                else None
            )
            for seg in g_matches:
                if grip_force is not None:
                    seg.grip_force = grip_force
                    if clamped_tq is None:
                        seg.max_torque_nm = None
                if clamped_tq is not None:
                    seg.max_torque_nm = clamped_tq
            ids_str = ", ".join(s.segment_id for s in g_matches)
            if clamped_tq is not None:
                changes.append(f"设置 {ids_str} 夹爪力矩上限为 {clamped_tq:.2f} Nm")
            elif grip_force is not None:
                changes.append(f"设置 {ids_str} 夹取力度档位为 {grip_force}")

        new_triggers = list(triggers)
        if add_trigger_phrases:
            new_triggers = build_trigger_phrases(traj.goal, extra=[*new_triggers, *add_trigger_phrases])
            changes.append(f"新增触发语：{', '.join(add_trigger_phrases)}")

        if not changes:
            return {
                "ok": False,
                "skill_name": skill_name,
                "message": "未提供任何有效的微调参数。",
            }

        summary = "；".join(changes)
        rec = self._write_revision_backup(
            skill_dir,
            traj,
            description=description,
            triggers=triggers,
            op_kind="delete_segment" if delete_segment_id and len(changes) == 1 else "refine",
            summary=summary,
            patch={
                "segment_target": segment_target,
                "offset_xyz_m": offset_xyz_m,
                "offset_yaw_deg": offset_yaw_deg,
                "segment_speed_scale": segment_speed_scale,
                "default_speed_scale": default_speed_scale,
                "wait_overrides": wait_overrides,
                "visual_alignment_mode": visual_alignment_mode,
                "grip_force": grip_force,
                "max_torque_nm": max_torque_nm,
                "verify_mode": verify_mode,
                "target_query": target_query,
                "add_trigger_phrases": add_trigger_phrases,
                "delete_segment_id": delete_segment_id,
            },
        )

        # Build frame chunks map for remaining motion segments
        chunks: dict[str, np.ndarray] = {}
        for seg in segments:
            if seg.kind == "motion":
                fs = max(0, int(seg.frame_start or 0))
                fe = min(frames.shape[0], int(seg.frame_end or 0))
                chunks[seg.segment_id] = frames[fs:fe].copy()

        updated = self._repack_and_persist(
            skill_name=skill_name,
            traj=traj.model_copy(
                update={
                    "segments": segments,
                    "keyframes": keyframes,
                    "visual_alignment_mode": new_vis_mode,
                    "verify_mode": new_ver_mode,
                    "default_speed_scale": new_default_speed,
                }
            ),
            segment_frame_chunks=chunks,
            description=description,
            triggers=new_triggers,
            record=rec,
        )
        return {
            "ok": True,
            "skill_name": skill_name,
            "revision_id": rec.revision_id,
            "changes": changes,
            "warnings": warnings,
            "trajectory_summary": {
                "segment_count": len(updated.segments),
                "total_duration_sec": updated.total_duration_sec,
                "visual_alignment_mode": updated.visual_alignment_mode,
                "verify_mode": updated.verify_mode,
                "default_speed_scale": updated.default_speed_scale,
                "trigger_phrases": new_triggers,
            },
            "message": f"已保存对「{updated.display_title}」的微调：{summary}（版本 {rec.revision_id}，可随时撤销）。",
        }

    # -----------------------------------------------------------------------
    # 3. Single-Segment Replacement (used by Safe Partial Segment Re-Teaching)
    # -----------------------------------------------------------------------

    def replace_segment(
        self,
        skill_name: str,
        segment_id: str,
        *,
        new_samples: list[TeachSampleFrame],
        new_keyframes: list[KeyframeAnchor] | None = None,
        new_keyframe_jpegs: dict[str, bytes] | None = None,
    ) -> dict[str, Any]:
        """Splice a freshly re-taught motion segment into an existing learned skill seamlessly."""
        if len(new_samples) < 2:
            raise ValueError("单段重教采样帧不足，无法替换原轨迹段。")
        skill_dir, description, triggers, traj = self._load(skill_name)
        dof = int(traj.dof)
        fps = max(10.0, float(traj.fps))
        frames = decode_trajectory_frames(traj.frames_encoded)

        matched = _match_segments(traj.segments, segment_id, kind_filter="motion")
        if not matched:
            raise ValueError(f"在技能 '{skill_name}' 中未找到运动段 '{segment_id}'。")
        target_seg = matched[0]

        ordered = sorted(new_samples, key=lambda s: s.t_sec)
        t_arr = np.array([float(s.t_sec) for s in ordered], dtype=np.float64)
        q_arr = np.array(
            [[float(v) for v in (s.joints_rad[:dof] + [0.0] * max(0, dof - len(s.joints_rad)))] for s in ordered],
            dtype=np.float64,
        )
        g_arr = np.array([max(0.0, min(1.0, float(s.gripper_open_ratio))) for s in ordered], dtype=np.float64)
        combined = smooth_endpoint_preserving(np.column_stack([q_arr, g_arr]), window=5)
        resampled, new_dur = resample_segment_uniform(
            t_arr,
            combined,
            fps=fps,
            min_duration_sec=0.30,
            max_nominal_vel_rad_s=0.70,
            dof=dof,
        )

        # Save any newly captured keyframes (e.g., updated anchor snapshot during re-teach)
        keyframes = [k.model_copy(deep=True) for k in traj.keyframes]
        if new_keyframes and new_keyframe_jpegs:
            kf_dir = skill_dir / "keyframes"
            kf_dir.mkdir(parents=True, exist_ok=True)
            for kf in new_keyframes:
                raw_jpg = new_keyframe_jpegs.get(kf.keyframe_id)
                if raw_jpg:
                    fname = f"rt_{uuid.uuid4().hex[:6]}_{kf.keyframe_id}.jpg"
                    (kf_dir / fname).write_bytes(raw_jpg)
                    keyframes.append(kf.model_copy(update={"image_rel_path": f"keyframes/{fname}"}))

        chunks: dict[str, np.ndarray] = {}
        for seg in traj.segments:
            if seg.kind != "motion":
                continue
            if seg.segment_id == target_seg.segment_id:
                chunks[seg.segment_id] = resampled
            else:
                fs = max(0, int(seg.frame_start or 0))
                fe = min(frames.shape[0], int(seg.frame_end or 0))
                chunks[seg.segment_id] = frames[fs:fe].copy()

        # Reset stale Cartesian bias on the newly re-taught segment
        segments = [
            (
                s.model_copy(update={"cartesian_bias_m": [0.0, 0.0, 0.0], "yaw_bias_deg": 0.0})
                if s.segment_id == target_seg.segment_id
                else s.model_copy(deep=True)
            )
            for s in traj.segments
        ]

        rec = self._write_revision_backup(
            skill_dir,
            traj,
            description=description,
            triggers=triggers,
            op_kind="re_teach_segment",
            summary=f"局部重教并替换步骤段「{target_seg.title}」({target_seg.segment_id})，新时长 {new_dur:.2f}s",
            patch={"segment_id": target_seg.segment_id, "new_frames": int(resampled.shape[0])},
        )
        updated = self._repack_and_persist(
            skill_name=skill_name,
            traj=traj.model_copy(update={"segments": segments, "keyframes": keyframes}),
            segment_frame_chunks=chunks,
            description=description,
            triggers=triggers,
            record=rec,
        )
        return {
            "ok": True,
            "skill_name": skill_name,
            "segment_id": target_seg.segment_id,
            "segment_title": target_seg.title,
            "revision_id": rec.revision_id,
            "new_frames": int(resampled.shape[0]),
            "total_duration_sec": updated.total_duration_sec,
            "message": (
                f"已完成局部重教并替换「{updated.display_title}」的步骤「{target_seg.title}」"
                f"（版本 {rec.revision_id}，不满意可随时撤销回滚）。"
            ),
        }

    # -----------------------------------------------------------------------
    # 4. One-Click Rollback
    # -----------------------------------------------------------------------

    def rollback(self, skill_name: str, *, revision_id: str | None = None) -> dict[str, Any]:
        """Restore the previous (or specified) revision snapshot of a learned skill."""
        skill_dir, _desc, _trigs, traj = self._load(skill_name)
        if not traj.refinement_history:
            return {
                "ok": False,
                "skill_name": skill_name,
                "message": f"技能「{traj.display_title}」暂无可撤销的历史优化记录。",
            }

        target_rec: RefinementRecord | None = None
        if revision_id:
            target_rec = next((r for r in reversed(traj.refinement_history) if r.revision_id == revision_id), None)
        else:
            target_rec = traj.refinement_history[-1]

        if target_rec is None or not target_rec.backup_rel_path:
            return {
                "ok": False,
                "skill_name": skill_name,
                "message": f"未找到指定历史版本 '{revision_id}' 的快照文件。",
            }

        backup_path = (skill_dir / target_rec.backup_rel_path).resolve()
        if skill_dir.resolve() not in backup_path.parents or not backup_path.is_file():
            return {
                "ok": False,
                "skill_name": skill_name,
                "message": f"历史快照文件丢失：{target_rec.backup_rel_path}",
            }

        backup_raw = json.loads(backup_path.read_text(encoding="utf-8"))
        prev_traj = LearnedTrajectoryV1.model_validate(backup_raw["trajectory"])
        prev_desc = str(backup_raw.get("description") or f"示教习得技能「{prev_traj.display_title}」。")
        prev_triggers = list(backup_raw.get("trigger_phrases") or build_trigger_phrases(prev_traj.goal))

        wf = render_learned_workflow(prev_traj, default_speed_scale=self._cfg.default_replay_speed_scale)
        md = render_learned_skill_markdown(
            prev_traj,
            description=prev_desc,
            triggers=prev_triggers,
            default_speed_scale=self._cfg.default_replay_speed_scale,
        )
        self._skill_manager.save_learned_trajectory(
            skill_name,
            prev_traj.model_dump(),
            workflow_payload=wf,
            skill_md_text=md,
            notify=True,
        )
        return {
            "ok": True,
            "skill_name": skill_name,
            "rolled_back_revision": target_rec.revision_id,
            "reverted_summary": target_rec.summary,
            "remaining_revisions": len(prev_traj.refinement_history),
            "message": f"已撤销优化「{target_rec.summary}」，技能「{prev_traj.display_title}」已恢复至上一版本。",
        }

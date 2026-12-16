"""DemoSegmenter: converts raw kinesthetic drag samples + events into semantic executable segments.

Automatically extracts:
- Smooth endpoint-preserving motion segments (with leading/trailing idle trimming)
- Discrete gripper open/close/set segments
- Explicit user-requested waits AND automatically detected dwell/wait intervals (e.g., waiting for coffee)
- Static joint-limit pre-check against configured arm_limits
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from rebot_agent.core.config import ArmLimitsConfig, TeachingConfig
from rebot_agent.robot_runtime.teaching.codec import (
    encode_trajectory_frames,
    resample_segment_uniform,
    smooth_endpoint_preserving,
)
from rebot_agent.robot_runtime.teaching.models import (
    KeyframeAnchor,
    LearnedSegment,
    LearnedTrajectoryV1,
    TeachEvent,
    TeachSampleFrame,
)


@dataclass
class _TimelineBreak:
    t_start: float
    t_end: float
    kind: Literal["gripper", "wait"]
    title: str
    gripper_action: Literal["open", "close", "half", "set"] | None = None
    target_open_ratio: float | None = None
    expect_holding: bool = False
    duration_sec: float = 0.0
    annotation: str = ""


def _ratio_to_gripper_action(ratio: float) -> Literal["open", "close", "half", "set"]:
    if ratio <= 0.15:
        return "close"
    if ratio >= 0.85:
        return "open"
    if 0.40 <= ratio <= 0.60:
        return "half"
    return "set"


class DemoSegmenter:
    """Deterministic segmentation and compression pipeline for kinesthetic demonstrations."""

    def __init__(self, teaching_cfg: TeachingConfig, arm_limits: ArmLimitsConfig) -> None:
        self._cfg = teaching_cfg
        self._limits = arm_limits

    def segment(
        self,
        *,
        skill_name: str,
        display_title: str,
        goal: str,
        samples: list[TeachSampleFrame],
        events: list[TeachEvent],
        keyframes: list[KeyframeAnchor],
        recorded_mode: Literal["hardware", "simulation"],
        recorded_adapter: str,
        arm_build: Literal["dm", "rs", "sim"],
        calibration_version: str | None = None,
    ) -> tuple[LearnedTrajectoryV1, list[str]]:
        """Segment raw demonstration frames + events into a validated `LearnedTrajectoryV1`."""
        warnings: list[str] = []
        dof = int(self._limits.dof)

        if not samples:
            raise ValueError("未采集到任何示教关节帧，无法保存技能。")

        # 1. Normalize sample matrices
        ordered_samples = sorted(samples, key=lambda s: s.t_sec)
        ordered_events = sorted(events, key=lambda e: e.t_sec)
        t_arr = np.array([float(s.t_sec) for s in ordered_samples], dtype=np.float64)
        q_arr = np.array(
            [
                [float(v) for v in (s.joints_rad[:dof] + [0.0] * max(0, dof - len(s.joints_rad)))]
                for s in ordered_samples
            ],
            dtype=np.float64,
        )
        g_arr = np.array([max(0.0, min(1.0, float(s.gripper_open_ratio))) for s in ordered_samples], dtype=np.float64)

        # 2. Trim dead leading/trailing idle tails while keeping all discrete events in bounds
        i_start, i_end = self._trim_idle_bounds(t_arr, q_arr, g_arr, ordered_events)
        t_arr = t_arr[i_start : i_end + 1]
        q_arr = q_arr[i_start : i_end + 1]
        g_arr = g_arr[i_start : i_end + 1]
        t_min, t_max = float(t_arr[0]), float(t_arr[-1])

        # 3. Collect explicit annotations for enriching segment titles
        annotations = [e for e in ordered_events if e.kind == "annotation" and e.label.strip()]

        # 4. Collect discrete breakpoints: explicit gripper/wait + implicit gripper transitions + implicit dwells
        breaks = self._extract_breakpoints(t_arr, q_arr, g_arr, ordered_events)

        # 5. Build chronological segments & master frame buffer (N x (dof + 1))
        master_frames: list[np.ndarray] = []
        frame_cursor = 0
        segments: list[LearnedSegment] = []
        wait_parameters: dict[str, float] = {}
        motion_idx = 0
        gripper_idx = 0
        wait_idx = 0
        total_duration = 0.0

        def _nearest_annotation(t_a: float, t_b: float) -> str:
            hits = [a.label.strip() for a in annotations if (t_a - 0.5) <= a.t_sec <= (t_b + 0.5)]
            return "；".join(dict.fromkeys(hits)) if hits else ""

        def _attached_keyframes(t_a: float, t_b: float) -> list[str]:
            return [kf.keyframe_id for kf in keyframes if (t_a - 0.35) <= kf.t_sec <= (t_b + 0.35)]

        def _emit_motion_span(span_start_t: float, span_end_t: float) -> None:
            nonlocal frame_cursor, motion_idx, total_duration
            mask = (t_arr >= span_start_t - 1e-6) & (t_arr <= span_end_t + 1e-6)
            idxs = np.where(mask)[0]
            if idxs.size < 2:
                return
            seg_t = t_arr[idxs]
            seg_q = q_arr[idxs]
            seg_g = g_arr[idxs]
            excursion = float(np.max(np.ptp(seg_q, axis=0)))
            if excursion < float(self._cfg.min_motion_delta_rad):
                return

            combined = np.column_stack([seg_q, seg_g])
            smoothed = smooth_endpoint_preserving(combined, window=5)
            resampled, dur = resample_segment_uniform(
                seg_t,
                smoothed,
                fps=float(self._cfg.replay_fps),
                min_duration_sec=0.30,
                max_nominal_vel_rad_s=0.70,
                dof=dof,
            )
            if resampled.shape[0] < 2:
                return
            # Preserve exact gripper values across the segment boundary without overshoot
            resampled[:, dof] = np.clip(resampled[:, dof], 0.0, 1.0)

            dt = 1.0 / float(self._cfg.replay_fps)
            max_vel = (
                float(np.max(np.abs(np.diff(resampled[:, :dof], axis=0)) / dt))
                if resampled.shape[0] > 1
                else 0.0
            )
            motion_idx += 1
            f_start = frame_cursor
            f_end = frame_cursor + int(resampled.shape[0])
            master_frames.append(resampled)
            frame_cursor = f_end
            total_duration += dur

            ann = _nearest_annotation(span_start_t, span_end_t)
            title = ann if ann else f"轨迹运动段 {motion_idx}"
            segments.append(
                LearnedSegment(
                    segment_id=f"motion_{motion_idx}",
                    kind="motion",
                    title=title,
                    segment_role="transit",
                    frame_start=f_start,
                    frame_end=f_end,
                    duration_sec=round(dur, 2),
                    max_joint_vel_rad_s=round(max_vel, 3),
                    annotation=ann,
                    keyframe_ids=_attached_keyframes(span_start_t, span_end_t),
                )
            )

        cursor_t = t_min
        for brk in breaks:
            if brk.t_start > cursor_t:
                _emit_motion_span(cursor_t, brk.t_start)
            ann = brk.annotation or _nearest_annotation(brk.t_start, brk.t_end)
            if brk.kind == "gripper":
                gripper_idx += 1
                ratio = 0.0 if brk.target_open_ratio is None else max(0.0, min(1.0, float(brk.target_open_ratio)))
                action = brk.gripper_action or _ratio_to_gripper_action(ratio)
                action_zh = {"open": "张开夹爪", "close": "闭合夹紧", "half": "半开夹爪", "set": f"夹爪调至 {ratio:.0%}"}[
                    action
                ]
                title = f"{ann}（{action_zh}）" if ann and action_zh not in ann else (ann or action_zh)
                segments.append(
                    LearnedSegment(
                        segment_id=f"gripper_{gripper_idx}",
                        kind="gripper",
                        title=title,
                        segment_role="gripper",
                        gripper_action=action,
                        target_open_ratio=round(ratio, 3),
                        expect_holding=bool(brk.expect_holding or action == "close"),
                        duration_sec=0.5,
                        annotation=ann,
                        keyframe_ids=_attached_keyframes(brk.t_start, brk.t_end),
                    )
                )
                total_duration += 0.5
            elif brk.kind == "wait":
                wait_idx += 1
                dur = round(max(0.3, float(brk.duration_sec)), 2)
                param_name = f"wait_{wait_idx}_sec"
                wait_parameters[param_name] = dur
                title = ann if ann else f"{brk.title}（{dur:g}秒）"
                segments.append(
                    LearnedSegment(
                        segment_id=f"wait_{wait_idx}",
                        kind="wait",
                        title=title,
                        segment_role="wait",
                        duration_sec=dur,
                        param_name=param_name,
                        annotation=ann,
                        keyframe_ids=_attached_keyframes(brk.t_start, brk.t_end),
                    )
                )
                total_duration += dur
            cursor_t = max(cursor_t, brk.t_end)

        if cursor_t < t_max:
            _emit_motion_span(cursor_t, t_max)

        if not segments:
            raise ValueError(
                "示教期间未检测到有效机械臂位移、夹爪开合或等待步骤，请拖动机械臂示范动作后再保存。"
            )

        # 6. Concatenate master frames and run strict static joint-limit pre-check
        if master_frames:
            all_frames = np.vstack(master_frames)
        else:
            # Pure gripper/wait skill: store initial reference pose as 1 frame
            all_frames = np.array([[*q_arr[0].tolist(), float(g_arr[0])]], dtype=np.float64)

        all_frames, limit_warnings, within_limits = self._validate_and_clamp_limits(all_frames, dof=dof)
        warnings.extend(limit_warnings)

        encoded = encode_trajectory_frames(all_frames)
        start_q = [round(float(v), 5) for v in all_frames[0, :dof]]
        end_q = [round(float(v), 5) for v in all_frames[-1, :dof]]

        traj = LearnedTrajectoryV1(
            skill_name=skill_name,
            display_title=display_title,
            goal=goal,
            recorded_mode=recorded_mode,
            recorded_adapter=recorded_adapter,
            arm_build=arm_build,
            dof=dof,
            calibration_version=calibration_version,
            fps=float(self._cfg.replay_fps),
            total_duration_sec=round(total_duration, 2),
            start_joints_rad=start_q,
            end_joints_rad=end_q,
            start_gripper_open_ratio=round(float(g_arr[0]), 3),
            has_gripper_actions=any(s.kind == "gripper" for s in segments),
            wait_parameters=wait_parameters,
            segments=segments,
            frames_encoded=encoded,
            keyframes=keyframes,
            safety_check={
                "within_joint_limits": within_limits,
                "frame_count": int(all_frames.shape[0]),
                "segment_count": len(segments),
                "warnings": list(warnings),
            },
        )
        return traj, warnings

    def _trim_idle_bounds(
        self,
        t_arr: np.ndarray,
        q_arr: np.ndarray,
        g_arr: np.ndarray,
        events: list[TeachEvent],
    ) -> tuple[int, int]:
        n = len(t_arr)
        if n <= 2:
            return 0, n - 1
        thresh = float(self._cfg.min_motion_delta_rad) * 0.6

        q0 = q_arr[0]
        g0 = g_arr[0]
        i_start = 0
        for i in range(1, n):
            if float(np.max(np.abs(q_arr[i] - q0))) >= thresh or abs(float(g_arr[i] - g0)) >= 0.06:
                i_start = max(0, i - 1)
                break

        q_last = q_arr[-1]
        g_last = g_arr[-1]
        i_end = n - 1
        for i in range(n - 2, -1, -1):
            if float(np.max(np.abs(q_arr[i] - q_last))) >= thresh or abs(float(g_arr[i] - g_last)) >= 0.06:
                i_end = min(n - 1, i + 1)
                break

        # Never trim past explicit gripper / wait / annotation / visual_anchor events
        action_events = [e for e in events if e.kind in ("gripper", "explicit_wait", "annotation", "visual_anchor")]
        if action_events:
            ev_min = min(e.t_sec for e in action_events)
            ev_max = max(e.t_sec for e in action_events)
            for idx in range(n):
                if t_arr[idx] >= ev_min - 0.1:
                    i_start = min(i_start, idx)
                    break
            for idx in range(n - 1, -1, -1):
                if t_arr[idx] <= ev_max + 0.1:
                    i_end = max(i_end, idx)
                    break

        if i_end <= i_start:
            return 0, n - 1
        return i_start, i_end

    def _extract_breakpoints(
        self,
        t_arr: np.ndarray,
        q_arr: np.ndarray,
        g_arr: np.ndarray,
        events: list[TeachEvent],
    ) -> list[_TimelineBreak]:
        breaks: list[_TimelineBreak] = []
        explicit_gripper_times: list[float] = []
        explicit_wait_times: list[float] = []

        # 1. Explicit user/tool events
        for ev in events:
            if ev.kind == "gripper":
                ratio = ev.payload.get("open_ratio")
                act = ev.payload.get("action")
                r_val = float(ratio) if ratio is not None else (0.0 if act == "close" else (0.5 if act == "half" else 1.0))
                act_lit: Literal["open", "close", "half", "set"] = (
                    act if act in ("open", "close", "half", "set") else _ratio_to_gripper_action(r_val)
                )
                breaks.append(
                    _TimelineBreak(
                        t_start=ev.t_sec,
                        t_end=ev.t_sec,
                        kind="gripper",
                        title=ev.label or f"夹爪 {act_lit}",
                        gripper_action=act_lit,
                        target_open_ratio=r_val,
                        expect_holding=bool(ev.payload.get("is_holding_detected") or act_lit == "close"),
                        annotation=ev.label,
                    )
                )
                explicit_gripper_times.append(ev.t_sec)
            elif ev.kind == "explicit_wait":
                dur = max(0.3, float(ev.payload.get("duration_sec", 3.0)))
                breaks.append(
                    _TimelineBreak(
                        t_start=ev.t_sec,
                        t_end=ev.t_sec,
                        kind="wait",
                        title=ev.label or "等待",
                        duration_sec=dur,
                        annotation=ev.label,
                    )
                )
                explicit_wait_times.append(ev.t_sec)

        # 2. Implicit gripper transitions observed directly in telemetry (both instant steps & smooth manual hand-pinches)
        n = len(t_arr)
        if n >= 2:
            committed_g = float(g_arr[0])
            explicit_sorted = sorted(explicit_gripper_times)
            exp_idx = 0
            i = 1
            while i < n:
                ti = float(t_arr[i])
                # Sync baseline whenever timeline passes an explicit voice/UI gripper event
                while exp_idx < len(explicit_sorted) and ti > explicit_sorted[exp_idx] + 0.45:
                    committed_g = float(g_arr[i])
                    exp_idx += 1

                delta_from_committed = float(g_arr[i]) - committed_g
                if abs(delta_from_committed) >= 0.18:
                    direction = 1.0 if delta_from_committed > 0 else -1.0
                    t_stroke_start = ti
                    best_idx = i
                    best_g = float(g_arr[i])
                    quiet_since: float | None = None
                    j = i + 1
                    while j < n:
                        gj = float(g_arr[j])
                        dg_step = gj - float(g_arr[j - 1])
                        # Track furthest excursion in this pinch/release direction
                        if (direction > 0 and gj >= best_g) or (direction < 0 and gj <= best_g):
                            best_g = gj
                            best_idx = j
                        # Reversal past hysteresis threshold ends current stroke at its peak
                        if direction * (gj - best_g) <= -0.06:
                            break
                        if abs(dg_step) <= 0.015:
                            if quiet_since is None:
                                quiet_since = float(t_arr[j - 1])
                            elif float(t_arr[j]) - quiet_since >= 0.12:
                                break
                        else:
                            quiet_since = None
                        j += 1

                    t_emit = float(t_arr[best_idx])
                    r_val = max(0.0, min(1.0, best_g))
                    overlaps_explicit = any(
                        (et - 1.30) <= t_emit <= (et + 0.60) or abs(t_stroke_start - et) <= 0.80
                        for et in explicit_gripper_times
                    )
                    if not overlaps_explicit and abs(r_val - committed_g) >= 0.18:
                        act_lit = _ratio_to_gripper_action(r_val)
                        breaks.append(
                            _TimelineBreak(
                                t_start=t_emit,
                                t_end=t_emit,
                                kind="gripper",
                                title=f"手掰夹爪 {act_lit}",
                                gripper_action=act_lit,
                                target_open_ratio=r_val,
                                expect_holding=(act_lit == "close"),
                            )
                        )
                        explicit_gripper_times.append(t_emit)
                    committed_g = r_val
                    i = max(best_idx + 1, j)
                else:
                    i += 1

        # 3. Implicit deliberate dwell / wait intervals (e.g., waiting after pressing coffee button)
        dwell_min = float(self._cfg.dwell_min_sec)
        dwell_pos_tol = max(0.02, float(self._cfg.min_motion_delta_rad) * 0.9)
        vel_thresh = float(self._cfg.dwell_vel_threshold_rad_s)
        idx = 0
        while idx < n - 1:
            anchor_q = q_arr[idx]
            anchor_g = g_arr[idx]
            j = idx + 1
            while j < n:
                dt_step = max(1e-4, float(t_arr[j] - t_arr[j - 1]))
                inst_vel = float(np.max(np.abs(q_arr[j] - q_arr[j - 1]))) / dt_step
                drift = float(np.max(np.abs(q_arr[j] - anchor_q)))
                g_drift = abs(float(g_arr[j] - anchor_g))
                if drift <= dwell_pos_tol and inst_vel <= vel_thresh * 2.5 and g_drift < 0.06:
                    j += 1
                else:
                    break
            end_idx = j - 1
            dur = float(t_arr[end_idx] - t_arr[idx])
            # Only treat interior dwells (not leading/trailing edge) that don't duplicate an explicit wait
            if dur >= dwell_min and idx > 0 and end_idx < n - 1:
                t_a, t_b = float(t_arr[idx]), float(t_arr[end_idx])
                overlaps_explicit = any((t_a - 0.5) <= wt <= (t_b + 0.5) for wt in explicit_wait_times)
                overlaps_gripper = any((t_a + 0.15) < gt < (t_b - 0.15) for gt in explicit_gripper_times)
                if not overlaps_explicit and not overlaps_gripper:
                    breaks.append(
                        _TimelineBreak(
                            t_start=t_a,
                            t_end=t_b,
                            kind="wait",
                            title="动作驻留等待",
                            duration_sec=round(dur, 2),
                        )
                    )
            idx = max(idx + 1, j)

        breaks.sort(key=lambda b: (b.t_start, 0 if b.kind == "gripper" else 1))
        return breaks

    def _validate_and_clamp_limits(
        self,
        frames: np.ndarray,
        *,
        dof: int,
    ) -> tuple[np.ndarray, list[str], bool]:
        out = frames.copy()
        warnings: list[str] = []
        within = True
        jmin = np.asarray(self._limits.joint_min_rad[:dof], dtype=np.float64)
        jmax = np.asarray(self._limits.joint_max_rad[:dof], dtype=np.float64)
        for j in range(dof):
            col = out[:, j]
            min_v = float(np.min(col))
            max_v = float(np.max(col))
            if min_v < float(jmin[j]) or max_v > float(jmax[j]):
                excess = max(float(jmin[j]) - min_v, max_v - float(jmax[j]))
                if excess > 0.12:
                    within = False
                warnings.append(
                    f"J{j + 1} 示教轨迹轻微超出软限位 [{jmin[j]:.2f}, {jmax[j]:.2f}] rad"
                    f"（偏差 {math.degrees(excess):.1f}°），已自动限幅至安全区间。"
                )
                out[:, j] = np.clip(col, float(jmin[j]), float(jmax[j]))
        out[:, dof] = np.clip(out[:, dof], 0.0, 1.0)
        return out, warnings, within

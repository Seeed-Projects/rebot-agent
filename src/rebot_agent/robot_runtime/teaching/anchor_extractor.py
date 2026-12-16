"""L2 Selective Visual Anchor Extraction & Post-Action Verification Binding.

Extracts clear pre-approach foreground visual anchors from:
  1. Explicit user-marked anchors (`trigger == "visual_anchor"`), or
  2. Automatic pre-grasp / pre-interaction look-back from the 2Hz rolling camera buffer
     (0.6s..4.5s prior to `gripper(close)` / interaction annotation, selecting sharp,
     low-blur frames backed off from the target).

Selective L2 vs L1 rule:
  - Pure non-grasping / non-anchored skills (e.g., waving, drawing, patrolling) receive
    ZERO visual anchors and `visual_alignment_mode = "off"` so they execute smoothly as L1.
  - Interactive / grasping skills with valid foreground anchors receive `visual_alignment_mode = "auto"`
    and automatically split long approach segments at the anchor posture into:
      `transit` (cleanable free-space move to hover pose) -> `interaction` (visually aligned & SE(3)-warped).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from rebot_agent.core.config import TeachingConfig
from rebot_agent.robot_runtime.teaching.codec import decode_trajectory_frames
from rebot_agent.robot_runtime.teaching.models import (
    KeyframeAnchor,
    LearnedSegment,
    LearnedTrajectoryV1,
    PostVerifySpec,
    VisualAnchorSpec,
)
from rebot_agent.vision.visual_anchor import (
    compute_image_sharpness,
    extract_foreground_anchor_signature,
)

if TYPE_CHECKING:
    from rebot_agent.vision.detectors import UnifiedObjectDetector
    from rebot_agent.vision.fastsam import FastSamSegmenter

logger = logging.getLogger("rebot_agent.robot_runtime.teaching.anchor_extractor")

_INTERACTION_ANNOTATION_KEYWORDS: tuple[str, ...] = (
    "抓",
    "拿",
    "夹",
    "按",
    "按钮",
    "按键",
    "开关",
    "插",
    "对准",
    "杯",
    "瓶",
    "pick",
    "grasp",
    "grab",
    "press",
    "button",
    "align",
    "cup",
    "bottle",
)


@dataclass
class RollingCameraFrame:
    """In-memory 2Hz rolling snapshot captured during kinesthetic recording for look-back anchor extraction."""

    t_sec: float
    joints_rad: list[float]
    ee_pose_base_link: dict[str, float]
    jpeg_bytes: bytes
    sharpness: float = 0.0


def _infer_target_query(label: str, goal: str) -> str:
    """Infer a concise target query from step label or overall goal for detector-assisted anchoring."""
    combined = f"{label} {goal}".strip()
    if not combined:
        return ""
    # Prefer known concrete nouns if mentioned
    for token in (
        "咖啡杯", "马克杯", "水杯", "杯子", "保温杯", "瓶子", "水瓶", "饮料瓶",
        "手机", "鼠标", "键盘", "遥控器", "剪刀", "苹果", "香蕉", "碗", "书", "玩偶",
        "按钮", "按键", "开关", "cup", "mug", "bottle", "phone", "button",
    ):
        if token in combined.lower():
            return token
    clean = label.strip()
    return clean if clean and clean not in ("示教起点", "示教终点", "夹爪夹紧", "夹爪闭合", "视觉锚点") else ""


def _decode_jpeg_bgr(raw: bytes | None) -> np.ndarray | None:
    if not raw:
        return None
    buf = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    return img


def _ee_dist_m(p_a: dict[str, float], p_b: dict[str, float]) -> float:
    if not p_a or not p_b:
        return 0.0
    dx = float(p_a.get("x", 0.0)) - float(p_b.get("x", 0.0))
    dy = float(p_a.get("y", 0.0)) - float(p_b.get("y", 0.0))
    dz = float(p_a.get("z", 0.0)) - float(p_b.get("z", 0.0))
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _joint_dist_rad(q_a: list[float], q_b: list[float]) -> float:
    if not q_a or not q_b:
        return 0.0
    n = min(len(q_a), len(q_b))
    return float(np.linalg.norm(np.asarray(q_a[:n], dtype=np.float64) - np.asarray(q_b[:n], dtype=np.float64)))


def _closest_frame_index(seg_frames: np.ndarray, q_ref: list[float], dof: int) -> int:
    if seg_frames.shape[0] <= 1 or len(q_ref) < dof:
        return 0
    target = np.asarray(q_ref[:dof], dtype=np.float64)
    dists = np.linalg.norm(seg_frames[:, :dof] - target[None, :], axis=1)
    return int(np.argmin(dists))


class VisualAnchorExtractor:
    """Binds selective L2 foreground visual anchors and post-action verification specs at compile time."""

    def __init__(
        self,
        config: TeachingConfig,
        *,
        detector: UnifiedObjectDetector | None = None,
        segmenter: FastSamSegmenter | None = None,
    ) -> None:
        self._cfg = config
        self._detector = detector
        self._segmenter = segmenter

    def enrich_trajectory(
        self,
        *,
        trajectory: LearnedTrajectoryV1,
        keyframe_jpegs: dict[str, bytes],
        rolling_frames: list[RollingCameraFrame] | None = None,
    ) -> tuple[LearnedTrajectoryV1, dict[str, bytes], list[str]]:
        """Extract L2 anchors & post-verify specs selectively; pure non-grasping skills stay clean L1."""
        warnings: list[str] = []
        jpegs = dict(keyframe_jpegs)
        keyframes = [kf.model_copy(deep=True) for kf in trajectory.keyframes]
        segments = [seg.model_copy(deep=True) for seg in trajectory.segments]
        frames = decode_trajectory_frames(trajectory.frames_encoded) if trajectory.frames_encoded else np.zeros((0, trajectory.dof + 1))
        dof = int(trajectory.dof)
        rolling = sorted(rolling_frames or [], key=lambda f: f.t_sec)

        # 1. Attach proprioceptive PostVerifySpec on closing gripper segments.
        #    Only enforce `check_gripper_holding=True` when the demonstration actually held an object
        #    (measured open_ratio > 0.10 preventing full jaw closure, or explicit holding feedback),
        #    so closing fingers into a fist to press a button never falsely trips GRASP_EMPTY!
        kf_by_id = {kf.keyframe_id: kf for kf in keyframes}
        for seg in segments:
            if seg.kind == "gripper" and seg.gripper_action == "close":
                measured_ratio = seg.target_open_ratio
                for kid in seg.keyframe_ids:
                    kf = kf_by_id.get(kid)
                    if kf is not None and kf.trigger.startswith("gripper_"):
                        measured_ratio = kf.gripper_open_ratio
                        break
                actually_held = bool(
                    (measured_ratio is not None and float(measured_ratio) > 0.10)
                    or (seg.expect_holding and measured_ratio is None)
                )
                seg.verify_spec = PostVerifySpec(
                    enabled=True,
                    check_gripper_holding=actually_held,
                    expected_open_ratio=round(float(measured_ratio), 3) if measured_ratio is not None else None,
                    verify_prompt=f"检查机械臂是否成功完成了「{seg.title}」并稳稳夹住目标。",
                )

        if not self._cfg.visual_alignment_enabled:
            updated = trajectory.model_copy(
                update={
                    "segments": segments,
                    "keyframes": keyframes,
                    "visual_alignment_mode": "off",
                    "verify_mode": self._cfg.post_verify_mode,
                }
            )
            return updated, jpegs, warnings

        # 2. Identify interaction targets that warrant L2 visual anchoring (Selective L2 vs L1!)
        manual_anchor_kfs = [kf for kf in keyframes if kf.trigger == "visual_anchor" and jpegs.get(kf.keyframe_id)]
        close_seg_indices = [
            idx
            for idx, seg in enumerate(segments)
            if seg.kind == "gripper" and seg.gripper_action == "close" and seg.expect_holding
        ]
        annotated_interaction_indices = [
            idx
            for idx, seg in enumerate(segments)
            if seg.kind == "motion"
            and seg.annotation
            and any(kw in seg.annotation.lower() for kw in _INTERACTION_ANNOTATION_KEYWORDS)
            and any(jpegs.get(kid) for kid in seg.keyframe_ids)
        ]

        if not manual_anchor_kfs and not close_seg_indices and not annotated_interaction_indices:
            # Pure non-grasping / non-anchored motion skill -> fast L1 passthrough!
            updated = trajectory.model_copy(
                update={
                    "segments": segments,
                    "keyframes": keyframes,
                    "visual_alignment_mode": "off",
                    "verify_mode": "off" if not trajectory.has_gripper_actions else self._cfg.post_verify_mode,
                }
            )
            return updated, jpegs, warnings

        anchor_seq = 0
        used_manual_kf_ids: set[str] = set()
        used_motion_seg_ids: set[str] = set()

        def _next_kf_id() -> str:
            existing_nums = []
            for k in keyframes:
                tail = k.keyframe_id.removeprefix("kf_")
                if tail.isdigit():
                    existing_nums.append(int(tail))
            nxt = (max(existing_nums) if existing_nums else len(keyframes)) + 1
            return f"kf_{nxt:03d}"

        def _build_anchor_spec(
            *,
            kf: KeyframeAnchor,
            img_bgr: np.ndarray,
            role: str,
            target_query: str,
            target_seg_ids: list[str],
        ) -> VisualAnchorSpec:
            nonlocal anchor_seq
            anchor_seq += 1
            sig = extract_foreground_anchor_signature(
                img_bgr,
                target_query=target_query,
                detector=self._detector,
                segmenter=self._segmenter,
            )
            return VisualAnchorSpec(
                anchor_id=f"anc_{anchor_seq:03d}",
                keyframe_id=kf.keyframe_id,
                role=role,  # type: ignore[arg-type]
                target_segment_ids=list(target_seg_ids),
                alignment_strategy="auto",
                target_query=target_query or sig.get("target_label", ""),
                target_label=sig.get("target_label") or target_query or kf.label,
                ref_bbox_norm=sig.get("ref_bbox_norm"),
                ref_fg_polygon_norm=list(sig.get("ref_fg_polygon_norm") or []),
                ref_hsv_hist=list(sig.get("ref_hsv_hist") or []),
                ref_image_rel_path=kf.image_rel_path,
                ref_joints_rad=list(kf.joints_rad[:dof]),
                ref_ee_pose_base_link=dict(kf.ee_pose_base_link),
                nominal_depth_m=0.22,
                anchor_quality=sig.get("anchor_quality", "medium"),
                feature_count=int(sig.get("feature_count", 0)),
                max_correction_xy_m=float(self._cfg.visual_align_max_xy_m),
                max_correction_z_m=float(self._cfg.visual_align_max_z_m),
                max_correction_yaw_deg=float(self._cfg.visual_align_max_yaw_deg),
                convergence_px=float(self._cfg.visual_align_convergence_px),
                on_align_failure=self._cfg.visual_align_on_failure,
            )

        def _pick_lookback_frame(
            *,
            t_interaction: float,
            q_interaction: list[float],
            ee_interaction: dict[str, float],
        ) -> RollingCameraFrame | None:
            if not rolling:
                return None
            cands = [rf for rf in rolling if (t_interaction - 4.8) <= rf.t_sec <= (t_interaction - 0.5)]
            if not cands:
                return None
            best_score = -1.0
            best_rf: RollingCameraFrame | None = None
            for rf in cands:
                ee_d = _ee_dist_m(rf.ee_pose_base_link, ee_interaction)
                q_d = _joint_dist_rad(rf.joints_rad, q_interaction)
                # Prefer backed-off pre-approach poses (~6..22cm EE distance or 0.12..0.85 rad joint distance)
                if ee_d > 1e-4:
                    dist_score = max(0.0, 1.0 - abs(ee_d - 0.14) / 0.16) if 0.03 <= ee_d <= 0.30 else 0.15
                else:
                    dist_score = max(0.0, 1.0 - abs(q_d - 0.35) / 0.45) if 0.05 <= q_d <= 1.0 else 0.15
                sharp = rf.sharpness
                if sharp <= 0.0:
                    img = _decode_jpeg_bgr(rf.jpeg_bytes)
                    sharp = compute_image_sharpness(img) if img is not None else 0.0
                sharp_score = min(1.0, sharp / 120.0)
                score = 0.60 * dist_score + 0.40 * sharp_score
                if score > best_score:
                    best_score = score
                    best_rf = rf
            return best_rf

        def _split_and_bind_motion_segment(
            seg_list: list[LearnedSegment],
            seg_idx: int,
            *,
            anchor_kf: KeyframeAnchor,
            anchor_spec: VisualAnchorSpec,
            extra_owned_seg_ids: list[str],
        ) -> tuple[list[LearnedSegment], int]:
            """Split a long approach motion segment at the anchor posture into transit -> anchored interaction."""
            seg = seg_list[seg_idx]
            f_start = int(seg.frame_start or 0)
            f_end = int(seg.frame_end or 0)
            n_frames = f_end - f_start
            if frames.shape[0] == 0 or n_frames <= 0:
                seg.anchor_id = anchor_spec.anchor_id
                seg.segment_role = "interaction"
                anchor_spec.target_segment_ids = [seg.segment_id, *extra_owned_seg_ids]
                return seg_list, 0

            seg_arr = frames[f_start:f_end]
            rel_idx = _closest_frame_index(seg_arr, anchor_kf.joints_rad, dof)

            # Split into transit (0..rel_idx) + anchored approach (rel_idx..end) when anchor is well inside segment
            if rel_idx >= 5 and (n_frames - rel_idx) >= 4:
                fps = max(10.0, float(trajectory.fps))
                split_abs = f_start + rel_idx
                dur_a = round(max(0.2, (rel_idx + 1) / fps), 2)
                dur_b = round(max(0.2, (n_frames - rel_idx) / fps), 2)

                seg_transit = seg.model_copy(
                    update={
                        "segment_id": f"{seg.segment_id}_transit",
                        "title": f"{seg.title}（过渡到预对准位）",
                        "segment_role": "transit",
                        "frame_start": f_start,
                        "frame_end": split_abs + 1,
                        "duration_sec": dur_a,
                        "anchor_id": None,
                    }
                )
                seg_approach = seg.model_copy(
                    update={
                        "segment_id": f"{seg.segment_id}_approach",
                        "title": f"{seg.title}（视觉对准逼近）",
                        "segment_role": "interaction",
                        "frame_start": split_abs,
                        "frame_end": f_end,
                        "duration_sec": dur_b,
                        "anchor_id": anchor_spec.anchor_id,
                        "keyframe_ids": list(dict.fromkeys([anchor_kf.keyframe_id, *seg.keyframe_ids])),
                    }
                )
                anchor_spec.target_segment_ids = [seg_approach.segment_id, *extra_owned_seg_ids]
                new_list = [*seg_list[:seg_idx], seg_transit, seg_approach, *seg_list[seg_idx + 1 :]]
                return new_list, 1

            seg.anchor_id = anchor_spec.anchor_id
            seg.segment_role = "interaction"
            if anchor_kf.keyframe_id not in seg.keyframe_ids:
                seg.keyframe_ids.insert(0, anchor_kf.keyframe_id)
            anchor_spec.target_segment_ids = [seg.segment_id, *extra_owned_seg_ids]
            return seg_list, 0

        # 3. Bind anchors for each closing gripper interaction
        idx = 0
        while idx < len(segments):
            seg = segments[idx]
            if seg.kind == "gripper" and seg.gripper_action == "close" and seg.expect_holding:
                # Find immediately preceding motion segment (if any)
                prev_motion_idx = idx - 1 if (idx > 0 and segments[idx - 1].kind == "motion") else None
                # Match the actual gripper_close keyframe (NEVER hijack 'start' at park pose or 'end'!)
                grip_kf = next(
                    (
                        kf_by_id[k]
                        for k in seg.keyframe_ids
                        if k in kf_by_id and kf_by_id[k].trigger.startswith("gripper_")
                    ),
                    None,
                )
                t_int = grip_kf.t_sec if grip_kf is not None else float(trajectory.total_duration_sec)
                q_int = (
                    list(grip_kf.joints_rad)
                    if (grip_kf is not None and grip_kf.joints_rad)
                    else (
                        [float(v) for v in frames[int(segments[prev_motion_idx].frame_end or 1) - 1, :dof]]
                        if (prev_motion_idx is not None and frames.shape[0] > 0)
                        else list(trajectory.start_joints_rad[:dof])
                    )
                )
                ee_int = dict(grip_kf.ee_pose_base_link) if grip_kf is not None else {}

                # Priority A: explicit manual visual_anchor keyframe within 8s before grasp
                chosen_kf: KeyframeAnchor | None = None
                chosen_role = "manual"
                prior_manuals = [
                    mk
                    for mk in manual_anchor_kfs
                    if mk.keyframe_id not in used_manual_kf_ids and (t_int - 8.5) <= mk.t_sec <= (t_int + 0.5)
                ]
                if prior_manuals:
                    chosen_kf = sorted(prior_manuals, key=lambda mk: abs(t_int - mk.t_sec))[0]
                    used_manual_kf_ids.add(chosen_kf.keyframe_id)
                    chosen_role = "manual"
                elif self._cfg.auto_extract_pre_approach_anchors:
                    # Priority B: look-back clear pre-approach frame from rolling 2Hz camera buffer
                    lb = _pick_lookback_frame(t_interaction=t_int, q_interaction=q_int, ee_interaction=ee_int)
                    if lb is not None:
                        kf_id = _next_kf_id()
                        chosen_kf = KeyframeAnchor(
                            keyframe_id=kf_id,
                            t_sec=lb.t_sec,
                            trigger="pre_approach",
                            label=f"预对准锚点（{seg.title}）",
                            joints_rad=list(lb.joints_rad[:dof]),
                            ee_pose_base_link=dict(lb.ee_pose_base_link),
                            gripper_open_ratio=1.0,
                            calibration_version=trajectory.calibration_version,
                        )
                        keyframes.append(chosen_kf)
                        kf_by_id[kf_id] = chosen_kf
                        jpegs[kf_id] = lb.jpeg_bytes
                        chosen_role = "pre_approach"

                if chosen_kf is not None:
                    img_bgr = _decode_jpeg_bgr(jpegs.get(chosen_kf.keyframe_id))
                    if img_bgr is not None:
                        query = _infer_target_query(chosen_kf.label or seg.title, trajectory.goal)
                        # Owned segments: approach motion -> gripper close -> optional short lift (<2.5s)
                        extra_owned = [seg.segment_id]
                        if idx + 1 < len(segments) and segments[idx + 1].kind == "motion":
                            nxt = segments[idx + 1]
                            if nxt.duration_sec <= 3.0:
                                extra_owned.append(nxt.segment_id)
                        spec = _build_anchor_spec(
                            kf=chosen_kf,
                            img_bgr=img_bgr,
                            role=chosen_role,
                            target_query=query,
                            target_seg_ids=extra_owned,
                        )
                        # Only activate automatic look-back anchors when the camera actually captured
                        # usable foreground features or a detected object (manual anchors always activate).
                        if chosen_role != "manual" and spec.ref_bbox_norm is None and spec.feature_count < 10:
                            warnings.append(
                                f"步骤「{seg.title}」前自动抓拍画面纹理过少（{spec.feature_count} 特征点），"
                                "暂按 L1 轨迹模式执行；如需 L2 视觉对准，请在示教悬停时说「记录锚点」。"
                            )
                            idx += 1
                            continue
                        seg.anchor_id = spec.anchor_id
                        seg.segment_role = "gripper"
                        if len(extra_owned) > 1:
                            segments[idx + 1].anchor_id = spec.anchor_id
                            segments[idx + 1].segment_role = "interaction"

                        shift = 0
                        if prev_motion_idx is not None and segments[prev_motion_idx].segment_id not in used_motion_seg_ids:
                            segments, shift = _split_and_bind_motion_segment(
                                segments,
                                prev_motion_idx,
                                anchor_kf=chosen_kf,
                                anchor_spec=spec,
                                extra_owned_seg_ids=extra_owned,
                            )
                            used_motion_seg_ids.add(segments[prev_motion_idx + shift].segment_id)

                        chosen_kf.visual_anchor = spec.model_dump()
                        if spec.anchor_quality == "low":
                            warnings.append(
                                f"锚点「{chosen_kf.label or spec.anchor_id}」纹理特征偏弱，建议在示教时于目标上方 15~20cm 处停顿 1 秒或说「记录锚点」。"
                            )
                        idx += shift
            idx += 1

        # 4. Bind any remaining explicit manual visual_anchor keyframes (e.g., button-press skills without gripper!)
        for mk in manual_anchor_kfs:
            if mk.keyframe_id in used_manual_kf_ids:
                continue
            img_bgr = _decode_jpeg_bgr(jpegs.get(mk.keyframe_id))
            if img_bgr is None:
                continue
            # Find the motion segment closest to or immediately following this manual anchor
            target_idx: int | None = None
            best_dist = float("inf")
            for s_idx, seg in enumerate(segments):
                if seg.kind != "motion" or seg.anchor_id is not None:
                    continue
                if mk.keyframe_id in seg.keyframe_ids:
                    target_idx = s_idx
                    break
                if frames.shape[0] > 0 and seg.frame_start is not None and seg.frame_end is not None:
                    seg_arr = frames[seg.frame_start : seg.frame_end]
                    if seg_arr.shape[0] > 0 and len(mk.joints_rad) >= dof:
                        d = float(np.min(np.linalg.norm(seg_arr[:, :dof] - np.asarray(mk.joints_rad[:dof]), axis=1)))
                        if d < best_dist:
                            best_dist = d
                            target_idx = s_idx
            if target_idx is None:
                continue
            query = _infer_target_query(mk.label or segments[target_idx].title, trajectory.goal)
            spec = _build_anchor_spec(
                kf=mk,
                img_bgr=img_bgr,
                role="manual",
                target_query=query,
                target_seg_ids=[segments[target_idx].segment_id],
            )
            segments, _shift = _split_and_bind_motion_segment(
                segments,
                target_idx,
                anchor_kf=mk,
                anchor_spec=spec,
                extra_owned_seg_ids=[],
            )
            mk.visual_anchor = spec.model_dump()
            used_manual_kf_ids.add(mk.keyframe_id)

        # 5. Bind annotated non-gripper interaction segments (e.g., "按咖啡机按钮") ONLY when an explicit
        #    pre-approach rolling frame exists (never hijack `start`/`end` or close-contact frames).
        has_any_anchor = any(kf.visual_anchor for kf in keyframes)
        if not has_any_anchor and annotated_interaction_indices and rolling:
            for s_idx in annotated_interaction_indices:
                if s_idx >= len(segments):
                    continue
                seg = segments[s_idx]
                if seg.kind != "motion" or seg.anchor_id is not None:
                    continue
                kf_hit = next(
                    (
                        kf_by_id[k]
                        for k in seg.keyframe_ids
                        if k in kf_by_id
                        and kf_by_id[k].trigger not in ("start", "end")
                        and jpegs.get(k)
                    ),
                    None,
                )
                if kf_hit is None:
                    continue
                lb = _pick_lookback_frame(
                    t_interaction=kf_hit.t_sec,
                    q_interaction=list(kf_hit.joints_rad[:dof]),
                    ee_interaction=dict(kf_hit.ee_pose_base_link),
                )
                if lb is None:
                    continue
                img_bgr = _decode_jpeg_bgr(lb.jpeg_bytes)
                if img_bgr is None:
                    continue
                kf_id = _next_kf_id()
                anc_kf = KeyframeAnchor(
                    keyframe_id=kf_id,
                    t_sec=lb.t_sec,
                    trigger="pre_approach",
                    label=f"预对准锚点（{seg.title}）",
                    joints_rad=list(lb.joints_rad[:dof]),
                    ee_pose_base_link=dict(lb.ee_pose_base_link),
                    gripper_open_ratio=1.0,
                    calibration_version=trajectory.calibration_version,
                )
                keyframes.append(anc_kf)
                kf_by_id[kf_id] = anc_kf
                jpegs[kf_id] = lb.jpeg_bytes
                query = _infer_target_query(seg.annotation or kf_hit.label, trajectory.goal)
                spec = _build_anchor_spec(
                    kf=anc_kf,
                    img_bgr=img_bgr,
                    role="pre_approach",
                    target_query=query,
                    target_seg_ids=[seg.segment_id],
                )
                if spec.ref_bbox_norm is None and spec.feature_count < 10:
                    continue
                seg.anchor_id = spec.anchor_id
                seg.segment_role = "interaction"
                anc_kf.visual_anchor = spec.model_dump()
                has_any_anchor = True

        keyframes.sort(key=lambda k: k.t_sec)
        final_mode = "auto" if has_any_anchor else "off"
        updated = trajectory.model_copy(
            update={
                "segments": segments,
                "keyframes": keyframes,
                "visual_alignment_mode": final_mode,
                "verify_mode": self._cfg.post_verify_mode,
            }
        )
        return updated, jpegs, warnings

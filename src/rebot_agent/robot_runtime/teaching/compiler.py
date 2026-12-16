"""DemoToSkillCompiler: compiles a segmented `LearnedTrajectoryV1` into a hot-loadable Local Skill.

Produces a zero-dynamic-code declarative skill bundle under `data/skills/learned/<slug>/`:
- `SKILL.md`        (YAML frontmatter + rich human/Agent Markdown guide + parameter table)
- `workflow.json`   (Executable DAG invoking `learned.replay` with parameter overrides)
- `trajectory.json` (Format-3 compressed segmented trajectory + keyframe anchors)
- `keyframes/*.jpg` (Optional camera frames captured at grasp/button/annotation moments)
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal

import yaml

from rebot_agent.robot_runtime.landmarks import SpatialLandmark
from rebot_agent.robot_runtime.teaching.models import (
    CompiledLearnedSkill,
    KeyframeAnchor,
    LearnedSegment,
    LearnedTrajectoryV1,
    TeachEvent,
    TeachSampleFrame,
)

logger = logging.getLogger("rebot_agent.robot_runtime.teaching.compiler")

SemanticEnricher = Callable[[dict[str, Any]], Awaitable[dict[str, Any] | None]]

_CANONICAL_TO_MCP_BUILTIN: dict[str, str] = {
    "arm.control": "arm_control",
    "gripper.control": "gripper_control",
    "timing.wait": "wait_for",
    "learned.replay": "replay_learned_skill",
    "interaction.control": "interaction_control",
    "vision.inspect": "vision_inspect",
    "vision.track": "nano_track",
}


def classify_compiled_style(
    traj: LearnedTrajectoryV1,
) -> Literal["l1_trajectory", "hybrid_trajectory_tools", "hybrid_waypoint_tools"]:
    """Determine whether a taught trajectory compiles to pure L1 or a multi-step hybrid DAG."""
    has_tool = any(s.kind == "tool_call" for s in traj.segments)
    has_lm = any(s.kind == "landmark_move" for s in traj.segments)
    has_motion = any(s.kind == "motion" for s in traj.segments)
    if traj.teach_mode == "waypoint" or (has_lm and not has_motion):
        return "hybrid_waypoint_tools"
    if has_tool:
        return "hybrid_trajectory_tools"
    return "l1_trajectory"

_ZH_SLUG_MAP: list[tuple[str, str]] = [
    ("泡咖啡", "make-coffee"),
    ("冲咖啡", "make-coffee"),
    ("做咖啡", "make-coffee"),
    ("煮咖啡", "make-coffee"),
    ("咖啡", "make-coffee"),
    ("泡茶", "make-tea"),
    ("倒水", "pour-water"),
    ("接水", "fill-water"),
    ("拿杯子", "pick-cup"),
    ("端杯子", "serve-cup"),
    ("递纸巾", "hand-tissue"),
    ("拿纸巾", "hand-tissue"),
    ("按开关", "press-switch"),
    ("按按钮", "press-button"),
    ("开灯", "turn-on-light"),
    ("关灯", "turn-off-light"),
    ("敲桌", "tap-desk"),
    ("挥手", "wave-hand"),
    ("递东西", "hand-over"),
    ("收拾", "tidy-action"),
    ("整理", "tidy-action"),
]


def slugify_skill_name(raw_name: str, *, fallback_prefix: str = "learned-skill") -> str:
    """Convert a Chinese or English task goal into a clean filesystem- & SkillManager-safe ASCII slug."""
    text = (raw_name or "").strip()
    if not text:
        return f"{fallback_prefix}-{uuid.uuid4().hex[:6]}"

    # Direct ASCII-safe slug
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{1,63}", text):
        return text.lower()

    # Known Chinese domain phrase mapping
    for zh_kw, en_slug in _ZH_SLUG_MAP:
        if zh_kw in text:
            return en_slug

    # Extract any ASCII words if mixed (e.g. "测试 coffee demo")
    ascii_tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    if ascii_tokens:
        joined = "-".join(ascii_tokens)[:48].strip("-")
        if len(joined) >= 2:
            return joined

    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:6]
    return f"{fallback_prefix}-{digest}"


def build_trigger_phrases(goal: str, extra: list[str] | None = None) -> list[str]:
    """Generate concise Chinese/English trigger phrases from the taught goal."""
    clean = re.sub(r"^(?:请|帮我|给我|麻烦|你能|可以|现在|再去|去)+", "", (goal or "").strip())
    clean = re.sub(r"[。！？!?.,，\s]+$", "", clean).strip()
    phrases: list[str] = []
    if clean:
        phrases.append(clean)
        # Strip colloquial measure words like "个"/"一下"/"一杯" for broader recall
        stripped = re.sub(r"(?:一个|一杯|一下|个|杯)", "", clean).strip()
        if stripped and stripped != clean:
            phrases.append(stripped)
        if not clean.startswith("帮我"):
            phrases.append(f"帮我{clean}")
    for item in extra or []:
        s = str(item or "").strip()
        if s and s not in phrases:
            phrases.append(s)
    return list(dict.fromkeys(phrases))[:8]


class DemoToSkillCompiler:
    """Compiles segmented demonstration trajectories into `data/skills/learned/<slug>/`."""

    def __init__(
        self,
        *,
        learned_skills_dir: Path,
        data_dir: Path,
        default_replay_speed_scale: float = 0.65,
        archive_raw_episode: bool = False,
        semantic_enricher: SemanticEnricher | None = None,
    ) -> None:
        self._learned_dir = learned_skills_dir
        self._data_dir = data_dir
        self._default_speed = max(0.1, min(1.0, float(default_replay_speed_scale)))
        self._archive_raw_episode = bool(archive_raw_episode)
        self._semantic_enricher = semantic_enricher

    def _resolve_unique_slug(self, base_slug: str, *, overwrite: bool) -> str:
        if overwrite or not (self._learned_dir / base_slug).exists():
            return base_slug
        for idx in range(2, 100):
            cand = f"{base_slug}-{idx}"
            if not (self._learned_dir / cand).exists():
                return cand
        return f"{base_slug}-{uuid.uuid4().hex[:4]}"

    async def compile_and_save(
        self,
        *,
        trajectory: LearnedTrajectoryV1,
        keyframe_jpegs: dict[str, bytes],
        raw_samples: list[TeachSampleFrame] | None = None,
        raw_events: list[TeachEvent] | None = None,
        explicit_slug: str | None = None,
        explicit_description: str | None = None,
        explicit_triggers: list[str] | None = None,
        overwrite: bool = True,
        warnings: list[str] | None = None,
        landmarks: list[SpatialLandmark] | None = None,
        available_tool_resolver: Callable[[str], bool] | None = None,
    ) -> CompiledLearnedSkill:
        """Optionally enrich metadata via LLM, persist skill artifacts, and return summary."""
        all_warnings = list(warnings or [])
        base_slug = slugify_skill_name(explicit_slug or trajectory.skill_name or trajectory.goal)
        display_title = trajectory.display_title or trajectory.goal or base_slug
        triggers = build_trigger_phrases(trajectory.goal, extra=explicit_triggers)
        description = (explicit_description or "").strip()

        # Optional multimodal LLM/VLM semantic enrichment via ModelRouter (fails soft to deterministic compiler)
        enriched_seg_titles: dict[str, str] = {}
        enriched_anchor_targets: dict[str, dict[str, Any]] = {}
        if self._semantic_enricher is not None and not explicit_description:
            try:
                # Select up to 3 representative keyframe JPEGs (anchor -> gripper -> start/end)
                rep_kfs: list[KeyframeAnchor] = []
                for trig_pref in ("visual_anchor", "pre_approach", "gripper_close", "annotation", "start", "end"):
                    for kf in trajectory.keyframes:
                        if kf.trigger == trig_pref and keyframe_jpegs.get(kf.keyframe_id) and kf not in rep_kfs:
                            rep_kfs.append(kf)
                            if len(rep_kfs) >= 3:
                                break
                    if len(rep_kfs) >= 3:
                        break
                kf_images_b64 = [
                    {
                        "keyframe_id": kf.keyframe_id,
                        "trigger": kf.trigger,
                        "label": kf.label,
                        "jpeg_b64": base64.b64encode(keyframe_jpegs[kf.keyframe_id]).decode("ascii"),
                    }
                    for kf in rep_kfs
                ]
                enriched = await self._semantic_enricher(
                    {
                        "goal": trajectory.goal,
                        "display_title": display_title,
                        "suggested_slug": base_slug,
                        "segments": [
                            {
                                "id": s.segment_id,
                                "kind": s.kind,
                                "role": s.segment_role,
                                "title": s.title,
                                "duration_sec": s.duration_sec,
                            }
                            for s in trajectory.segments
                        ],
                        "keyframes": kf_images_b64,
                    }
                )
                if isinstance(enriched, dict):
                    if not explicit_slug and enriched.get("slug"):
                        cand = slugify_skill_name(str(enriched["slug"]))
                        if cand:
                            base_slug = cand
                    if enriched.get("description"):
                        description = str(enriched["description"]).strip()
                    if isinstance(enriched.get("trigger_phrases"), list):
                        triggers = build_trigger_phrases(
                            trajectory.goal,
                            extra=[str(x) for x in enriched["trigger_phrases"]] + list(explicit_triggers or []),
                        )
                    if isinstance(enriched.get("segment_titles"), dict):
                        enriched_seg_titles = {
                            str(k): str(v).strip()
                            for k, v in enriched["segment_titles"].items()
                            if str(v).strip()
                        }
                    if isinstance(enriched.get("anchor_targets"), dict):
                        enriched_anchor_targets = {
                            str(k): v
                            for k, v in enriched["anchor_targets"].items()
                            if isinstance(v, dict)
                        }
            except Exception as exc:
                logger.debug("Semantic skill enrichment skipped (fallback to deterministic): %s", exc)

        slug = self._resolve_unique_slug(base_slug, overwrite=overwrite)
        if not description:
            seg_summary = " → ".join(s.title for s in trajectory.segments[:6])
            if len(trajectory.segments) > 6:
                seg_summary += f" 等共 {len(trajectory.segments)} 步"
            trig_hint = f"（触发语：{' / '.join(triggers[:4])}）" if triggers else ""
            description = (
                f"通过人工拖动示教习得的本地技能「{display_title}」{trig_hint}。"
                f"按示教分段安全执行：{seg_summary}。"
            )

        # Update trajectory skill_name to resolved final slug and persist keyframes
        dest = self._learned_dir / slug
        dest.mkdir(parents=True, exist_ok=True)
        kf_dir = dest / "keyframes"

        saved_keyframes: list[KeyframeAnchor] = []
        keyframes_saved = 0
        for kf in trajectory.keyframes:
            raw_jpg = keyframe_jpegs.get(kf.keyframe_id)
            img_rel = kf.image_rel_path
            if raw_jpg:
                kf_dir.mkdir(parents=True, exist_ok=True)
                fname = f"{kf.keyframe_id}_{re.sub(r'[^a-z0-9_]+', '', kf.trigger.lower()) or 'snap'}.jpg"
                (kf_dir / fname).write_bytes(raw_jpg)
                img_rel = f"keyframes/{fname}"
                keyframes_saved += 1

            va = dict(kf.visual_anchor) if isinstance(kf.visual_anchor, dict) else None
            if va is not None:
                if img_rel:
                    va["ref_image_rel_path"] = img_rel
                meta_hit = enriched_anchor_targets.get(kf.keyframe_id)
                if meta_hit:
                    if meta_hit.get("target_query") and not va.get("target_query"):
                        va["target_query"] = str(meta_hit["target_query"]).strip()
                    if meta_hit.get("verify_prompt"):
                        va["verify_prompt"] = str(meta_hit["verify_prompt"]).strip()

            saved_keyframes.append(
                kf.model_copy(
                    update={
                        "image_rel_path": img_rel,
                        "visual_anchor": va,
                    }
                )
            )

        updated_segments = []
        for seg in trajectory.segments:
            upd: dict[str, Any] = {}
            if seg.segment_id in enriched_seg_titles:
                upd["title"] = enriched_seg_titles[seg.segment_id]
            if seg.verify_spec is not None:
                # Attach post-action reference image if an end/gripper keyframe was saved
                ref_post_rel = seg.verify_spec.ref_post_image_rel_path
                if not ref_post_rel:
                    for skf in saved_keyframes:
                        if skf.keyframe_id in seg.keyframe_ids and skf.image_rel_path:
                            ref_post_rel = skf.image_rel_path
                            break
                if ref_post_rel != seg.verify_spec.ref_post_image_rel_path:
                    upd["verify_spec"] = seg.verify_spec.model_copy(
                        update={"ref_post_image_rel_path": ref_post_rel}
                    )
            updated_segments.append(seg.model_copy(update=upd) if upd else seg)

        final_traj = trajectory.model_copy(
            update={
                "skill_name": slug,
                "display_title": display_title,
                "default_speed_scale": trajectory.default_speed_scale or self._default_speed,
                "segments": updated_segments,
                "keyframes": saved_keyframes,
            }
        )

        # Write trajectory.json
        (dest / "trajectory.json").write_text(
            json.dumps(final_traj.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Persist skill-scoped spatial landmarks (`<skill_dir>/landmarks.json`) when present
        saved_landmarks = list(landmarks or [])
        if saved_landmarks:
            lm_payload = {
                "schema_version": "1.0",
                "skill_name": slug,
                "updated_at_wall": time.time(),
                "landmarks": [lm.model_dump() for lm in saved_landmarks],
            }
            (dest / "landmarks.json").write_text(
                json.dumps(lm_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        # Build & write executable workflow.json (auto-dispatches pure L1 vs multi-step hybrid DAG)
        compiled_style = classify_compiled_style(final_traj)
        workflow = render_learned_workflow(
            final_traj,
            default_speed_scale=self._default_speed,
            landmarks=saved_landmarks,
        )
        (dest / "workflow.json").write_text(
            json.dumps(workflow, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Detect future/unregistered tools referenced by hybrid workflow steps (allowed to save with warning)
        pending_tools: list[str] = []
        if available_tool_resolver is not None:
            for st in workflow.get("steps") or []:
                if not isinstance(st, dict):
                    continue
                tname = str(st.get("skill_id") or "").strip()
                if tname and not available_tool_resolver(tname) and tname not in pending_tools:
                    pending_tools.append(tname)
        if pending_tools:
            all_warnings.append(
                f"混合工作流引用了尚未注册的 Tool（{', '.join(pending_tools)}）：技能已保存，"
                "待实现并注册对应 Tool 后即可运行；当前运行会被 PlanValidator 安全拦截。"
            )

        # Build & write SKILL.md
        md_text = render_learned_skill_markdown(
            final_traj,
            description=description,
            triggers=triggers,
            default_speed_scale=self._default_speed,
            keyframes_saved=keyframes_saved,
            landmarks=saved_landmarks,
            workflow=workflow,
            pending_tools=pending_tools,
            compiled_style=compiled_style,
        )
        (dest / "SKILL.md").write_text(md_text, encoding="utf-8")

        # Optional L3 raw episode archive (LeRobot-compatible schema reservation)
        episode_id = f"ep_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        episode_path_str: str | None = None
        if self._archive_raw_episode and raw_samples:
            ep_dir = self._data_dir / "datasets" / "demos" / slug
            ep_dir.mkdir(parents=True, exist_ok=True)
            ep_file = ep_dir / f"{episode_id}.json"
            ep_payload = {
                "schema": "rebot_demo_episode_v1",
                "episode_id": episode_id,
                "skill_name": slug,
                "task": final_traj.goal,
                "recorded_at_wall": final_traj.recorded_at_wall,
                "recorded_mode": final_traj.recorded_mode,
                "arm_build": final_traj.arm_build,
                "calibration_version": final_traj.calibration_version,
                "frames": [
                    {
                        "timestamp": s.t_sec,
                        "observation.state": [*s.joints_rad, s.gripper_open_ratio],
                        "observation.ee_pose": [*s.ee_pose_xyz, *s.ee_pose_rpy],
                        "observation.torques": s.joint_torques_nm,
                    }
                    for s in raw_samples
                ],
                "events": [e.model_dump() for e in (raw_events or [])],
                "keyframes": [k.model_dump() for k in saved_keyframes],
                "landmarks": [lm.model_dump() for lm in saved_landmarks],
            }
            ep_file.write_text(json.dumps(ep_payload, ensure_ascii=False), encoding="utf-8")
            episode_path_str = str(ep_file)

        anchors = final_traj.visual_anchors()
        wf_steps = workflow.get("steps") or []
        return CompiledLearnedSkill(
            skill_name=slug,
            display_title=display_title,
            description=description,
            trigger_phrases=triggers,
            skill_dir=str(dest),
            recorded_mode=final_traj.recorded_mode,
            compiled_style=compiled_style,
            segment_count=len(final_traj.segments),
            motion_segments=sum(1 for s in final_traj.segments if s.kind == "motion"),
            gripper_segments=sum(1 for s in final_traj.segments if s.kind == "gripper"),
            wait_segments=sum(1 for s in final_traj.segments if s.kind == "wait"),
            tool_call_segments=sum(1 for s in final_traj.segments if s.kind == "tool_call"),
            landmark_segments=sum(1 for s in final_traj.segments if s.kind == "landmark_move"),
            wait_parameters=dict(final_traj.wait_parameters),
            keyframes_saved=keyframes_saved,
            landmarks_saved=len(saved_landmarks),
            workflow_steps_count=len(wf_steps),
            pending_tools=pending_tools,
            visual_anchors_count=len(anchors),
            visual_alignment_mode=final_traj.visual_alignment_mode,
            total_duration_sec=final_traj.total_duration_sec,
            warnings=all_warnings,
            episode_id=episode_id,
            episode_archive_path=episode_path_str,
        )


def _bind_tool_step_params(
    seg: LearnedSegment,
    defaults: dict[str, Any],
) -> dict[str, Any]:
    """Expand a `tool_call` segment's static params + `{{param}}` workflow template bindings."""
    step_params = dict(seg.tool_params)
    for param_key, wf_param_name in seg.param_bindings.items():
        clean_wf = str(wf_param_name).strip()
        if not clean_wf:
            continue
        if clean_wf not in defaults:
            defaults[clean_wf] = step_params.get(param_key, "")
        step_params[param_key] = f"{{{{{clean_wf}}}}}"
    return step_params


def render_learned_workflow(
    traj: LearnedTrajectoryV1,
    *,
    default_speed_scale: float = 0.65,
    landmarks: list[SpatialLandmark] | None = None,
) -> dict[str, Any]:
    """Build declarative `workflow.json` payload synchronized with `traj` (L1 or Hybrid DAG)."""
    _ = landmarks  # Reserved for future metadata validation; landmarks bind by skill_name + landmark_id
    eff_speed = float(traj.default_speed_scale or default_speed_scale)
    style = classify_compiled_style(traj)

    # Style 1: Pure L1 / L2 single-step trajectory replay (100% backwards compatible)
    if style == "l1_trajectory":
        return {
            "goal": f"执行已学习技能：{traj.display_title}",
            "priority": 55,
            "defaults": {
                "speed_scale": eff_speed,
                "wait_scale": 1.0,
                "wait_overrides": {},
                "return_posture": "keep",
                "visual_alignment": traj.visual_alignment_mode,
                "verify_after_action": traj.verify_mode,
            },
            "steps": [
                {
                    "step_id": f"replay_{re.sub(r'[^a-zA-Z0-9_]+', '_', traj.skill_name)}",
                    "title": f"执行习得动作：{traj.display_title}",
                    "skill_id": "learned.replay",
                    "params": {
                        "skill_name": traj.skill_name,
                        "speed_scale": "{{speed_scale}}",
                        "wait_scale": "{{wait_scale}}",
                        "wait_overrides": "{{wait_overrides}}",
                        "return_posture": "{{return_posture}}",
                        "visual_alignment": "{{visual_alignment}}",
                        "verify_after_action": "{{verify_after_action}}",
                    },
                    "depends_on": [],
                    "on_failure": "abort",
                    "expected_postconditions": [],
                }
            ],
        }

    # Style 2: Hybrid Trajectory + Tool Placeholder DAG (Mode-2 cropped spans -> alternating slices + tool steps)
    if style == "hybrid_trajectory_tools":
        defaults: dict[str, Any] = {
            "speed_scale": eff_speed,
            "wait_scale": 1.0,
            "wait_overrides": {},
            "return_posture": "keep",
            "visual_alignment": "off",
            "verify_after_action": traj.verify_mode,
        }
        steps: list[dict[str, Any]] = []
        slice_buf: list[LearnedSegment] = []
        prev_step_id: str | None = None
        slice_idx = 0
        tool_idx = 0
        saw_tool = False

        def _flush_slice(*, is_final: bool) -> None:
            nonlocal slice_idx, prev_step_id
            if not slice_buf:
                return
            slice_idx += 1
            seg_ids = [s.segment_id for s in slice_buf]
            step_id = f"replay_slice_{slice_idx}"
            title_parts = [s.title for s in slice_buf[:2]]
            slice_title = " → ".join(title_parts) + (f" 等 {len(slice_buf)} 段" if len(slice_buf) > 2 else "")
            step_params: dict[str, Any] = {
                "skill_name": traj.skill_name,
                "segment_ids": seg_ids,
                "speed_scale": "{{speed_scale}}",
                "wait_scale": "{{wait_scale}}",
                "wait_overrides": "{{wait_overrides}}",
                "return_posture": "{{return_posture}}" if is_final else "keep",
                "visual_alignment": "{{visual_alignment}}",
                "verify_after_action": "{{verify_after_action}}",
                "preserve_gripper_state": True if saw_tool else False,
            }
            if saw_tool:
                step_params["handover_clearance_z_m"] = 0.05
            steps.append(
                {
                    "step_id": step_id,
                    "title": f"轨迹分片 {slice_idx}：{slice_title}",
                    "skill_id": "learned.replay",
                    "params": step_params,
                    "depends_on": [prev_step_id] if prev_step_id else [],
                    "on_failure": "abort",
                    "expected_postconditions": [],
                }
            )
            prev_step_id = step_id
            slice_buf.clear()

        for seg in traj.segments:
            if seg.kind == "tool_call":
                _flush_slice(is_final=False)
                tool_idx += 1
                t_name = str(seg.tool_name or "").strip() or f"tool_{tool_idx}"
                safe_t = re.sub(r"[^a-zA-Z0-9_]+", "_", t_name).strip("_") or "tool"
                step_id = f"tool_{tool_idx}_{safe_t}"
                steps.append(
                    {
                        "step_id": step_id,
                        "title": seg.title or f"调用工具 {t_name}",
                        "skill_id": t_name,
                        "params": _bind_tool_step_params(seg, defaults),
                        "depends_on": [prev_step_id] if prev_step_id else [],
                        "on_failure": "abort",
                        "expected_postconditions": [],
                    }
                )
                prev_step_id = step_id
                saw_tool = True
            elif seg.kind == "landmark_move":
                _flush_slice(is_final=False)
                lm_ref = seg.landmark_id or seg.landmark_name or ""
                step_id = f"landmark_{len(steps) + 1}"
                steps.append(
                    {
                        "step_id": step_id,
                        "title": seg.title or f"前往地标「{lm_ref}」",
                        "skill_id": "arm.control",
                        "params": {
                            "action": "goto_landmark",
                            "skill_name": traj.skill_name,
                            "landmark": lm_ref,
                            "landmark_phase": seg.landmark_phase,
                            "speed_scale": "{{speed_scale}}",
                        },
                        "depends_on": [prev_step_id] if prev_step_id else [],
                        "on_failure": "abort",
                        "expected_postconditions": [],
                    }
                )
                prev_step_id = step_id
            else:
                slice_buf.append(seg)

        _flush_slice(is_final=True)
        return {
            "goal": f"执行混合技能：{traj.display_title}",
            "priority": 55,
            "defaults": defaults,
            "steps": steps,
        }

    # Style 3: Pure Waypoint + Tool DAG (zero raw hand-drag replay jitter)
    wp_defaults: dict[str, Any] = {
        "speed_scale": eff_speed,
    }
    wp_steps: list[dict[str, Any]] = []
    prev_id: str | None = None
    for idx, seg in enumerate(traj.segments, start=1):
        deps = [prev_id] if prev_id else []
        if seg.kind == "landmark_move":
            lm_ref = seg.landmark_id or seg.landmark_name or ""
            safe_lm = re.sub(r"[^a-zA-Z0-9_]+", "_", lm_ref).strip("_") or f"lm_{idx}"
            sid = f"goto_{idx}_{safe_lm}"
            wp_steps.append(
                {
                    "step_id": sid,
                    "title": seg.title or f"前往地标「{seg.landmark_name or lm_ref}」",
                    "skill_id": "arm.control",
                    "params": {
                        "action": "goto_landmark",
                        "skill_name": traj.skill_name,
                        "landmark": lm_ref,
                        "landmark_phase": seg.landmark_phase,
                        "speed_scale": "{{speed_scale}}",
                    },
                    "depends_on": deps,
                    "on_failure": "abort",
                    "expected_postconditions": [],
                }
            )
            prev_id = sid
        elif seg.kind == "gripper":
            g_act = seg.gripper_action or "set"
            g_params: dict[str, Any] = {"action": g_act}
            if g_act == "set" and seg.target_open_ratio is not None:
                g_params["open_ratio"] = seg.target_open_ratio
            if seg.grip_force:
                g_params["grip_force"] = seg.grip_force
            sid = f"gripper_{idx}_{g_act}"
            wp_steps.append(
                {
                    "step_id": sid,
                    "title": seg.title or f"夹爪 {g_act}",
                    "skill_id": "gripper.control",
                    "params": g_params,
                    "depends_on": deps,
                    "on_failure": "abort",
                    "expected_postconditions": [],
                }
            )
            prev_id = sid
        elif seg.kind == "wait":
            w_params: dict[str, Any] = {"reason": seg.title or "技能等待"}
            if seg.param_name:
                wp_defaults[seg.param_name] = seg.duration_sec
                w_params["seconds"] = f"{{{{{seg.param_name}}}}}"
            else:
                w_params["seconds"] = seg.duration_sec
            sid = f"wait_{idx}"
            wp_steps.append(
                {
                    "step_id": sid,
                    "title": seg.title or f"等待 {seg.duration_sec:g} 秒",
                    "skill_id": "timing.wait",
                    "params": w_params,
                    "depends_on": deps,
                    "on_failure": "abort",
                    "expected_postconditions": [],
                }
            )
            prev_id = sid
        elif seg.kind == "tool_call":
            t_name = str(seg.tool_name or "").strip() or f"tool_{idx}"
            safe_t = re.sub(r"[^a-zA-Z0-9_]+", "_", t_name).strip("_") or "tool"
            sid = f"tool_{idx}_{safe_t}"
            wp_steps.append(
                {
                    "step_id": sid,
                    "title": seg.title or f"调用工具 {t_name}",
                    "skill_id": t_name,
                    "params": _bind_tool_step_params(seg, wp_defaults),
                    "depends_on": deps,
                    "on_failure": "abort",
                    "expected_postconditions": [],
                }
            )
            prev_id = sid
        elif seg.kind == "motion":
            sid = f"replay_{idx}"
            wp_steps.append(
                {
                    "step_id": sid,
                    "title": seg.title or f"轨迹段 {idx}",
                    "skill_id": "learned.replay",
                    "params": {
                        "skill_name": traj.skill_name,
                        "segment_ids": [seg.segment_id],
                        "speed_scale": "{{speed_scale}}",
                        "preserve_gripper_state": True,
                        "visual_alignment": "off",
                        "return_posture": "keep",
                    },
                    "depends_on": deps,
                    "on_failure": "abort",
                    "expected_postconditions": [],
                }
            )
            prev_id = sid

    return {
        "goal": f"执行打点编排技能：{traj.display_title}",
        "priority": 55,
        "defaults": wp_defaults,
        "steps": wp_steps,
    }


def render_learned_skill_markdown(
    traj: LearnedTrajectoryV1,
    *,
    description: str,
    triggers: list[str],
    default_speed_scale: float = 0.65,
    keyframes_saved: int | None = None,
    landmarks: list[SpatialLandmark] | None = None,
    workflow: dict[str, Any] | None = None,
    pending_tools: list[str] | None = None,
    compiled_style: str | None = None,
) -> str:
    """Render `SKILL.md` frontmatter + body reflecting L1/L2, hybrid tools, and skill-scoped landmarks."""
    slug = traj.skill_name
    display_title = traj.display_title
    eff_speed = float(traj.default_speed_scale or default_speed_scale)
    style = compiled_style or classify_compiled_style(traj)
    saved_landmarks = list(landmarks or [])
    pending = list(pending_tools or [])
    anchors = traj.visual_anchors()
    kf_count = (
        keyframes_saved
        if keyframes_saved is not None
        else sum(1 for k in traj.keyframes if k.image_rel_path)
    )
    req_hw = ["arm", "gripper"] if traj.has_gripper_actions else ["arm"]
    params_meta: dict[str, Any] = {
        "speed_scale": {
            "type": "number",
            "default": eff_speed,
            "range": [0.1, 1.0],
            "description": "运动/回放速度安全倍率（默认保守值，仍受硬件安全上限约束）",
        },
    }
    if style != "hybrid_waypoint_tools":
        params_meta["wait_scale"] = {
            "type": "number",
            "default": 1.0,
            "range": [0.1, 3.0],
            "description": "全局等待时长缩放倍率",
        }
        params_meta["visual_alignment"] = {
            "type": "string",
            "default": "off" if style == "hybrid_trajectory_tools" else traj.visual_alignment_mode,
            "enum": ["auto", "required", "off"],
            "description": "L2 视觉锚点对准模式（auto：有锚点时自动视觉对准；off：纯 L1 轨迹回放）",
        }
        params_meta["verify_after_action"] = {
            "type": "string",
            "default": traj.verify_mode,
            "enum": ["auto", "proprioceptive", "vlm", "off"],
            "description": "动作后真实传感闭环验收模式",
        }
    for wkey, wval in traj.wait_parameters.items():
        params_meta[wkey] = {
            "type": "number",
            "default": wval,
            "description": f"示教等待段 {wkey} 默认秒数",
        }
    for seg in traj.segments:
        if seg.kind == "tool_call":
            for p_key, wf_param in seg.param_bindings.items():
                if wf_param and wf_param not in params_meta:
                    params_meta[wf_param] = {
                        "type": "string",
                        "default": seg.tool_params.get(p_key, ""),
                        "description": f"传递给 `{seg.tool_name}.{p_key}` 的工作流参数",
                    }

    # Collect required tools from compiled workflow steps
    required_tools: list[str] = []
    wf_steps = (workflow or {}).get("steps") or []
    if wf_steps:
        for st in wf_steps:
            raw_t = str(st.get("skill_id") or "").strip()
            if not raw_t:
                continue
            mcp_t = _CANONICAL_TO_MCP_BUILTIN.get(raw_t, raw_t)
            if mcp_t not in required_tools:
                required_tools.append(mcp_t)
    if not required_tools:
        required_tools = ["replay_learned_skill"]

    tags = ["learned", "kinesthetic_teaching", traj.arm_build]
    if style == "hybrid_trajectory_tools":
        tags.append("hybrid_workflow")
    elif style == "hybrid_waypoint_tools":
        tags.extend(["hybrid_workflow", "waypoint_workflow"])
    elif anchors and traj.visual_alignment_mode != "off":
        tags.append("l2_visual_anchor")

    frontmatter = {
        "name": slug,
        "description": description,
        "version": f"1.{len(traj.refinement_history)}.0",
        "execution_type": "learned_trajectory",
        "compiled_style": style,
        "recorded_mode": traj.recorded_mode,
        "tags": tags,
        "trigger_phrases": triggers,
        "required_tools": required_tools,
        "required_hardware": req_hw,
        "parameters": params_meta,
        "status": "active",
    }

    seg_lines = []
    for i, seg in enumerate(traj.segments, start=1):
        extra = ""
        if seg.kind == "motion":
            n_f = (seg.frame_end or 0) - (seg.frame_start or 0)
            role_tag = "交互段" if seg.segment_role == "interaction" else "转移段"
            anc_tag = f"，锚点 `{seg.anchor_id}`" if seg.anchor_id else ""
            bias_tag = (
                f"，偏置 Δ={[round(v * 100, 1) for v in seg.cartesian_bias_m]}cm"
                if any(abs(v) > 1e-4 for v in seg.cartesian_bias_m)
                else ""
            )
            spd_tag = f"，速度 {seg.speed_scale_override:g}x" if seg.speed_scale_override else ""
            extra = f"（{role_tag}，{n_f} 帧 / 约 {seg.duration_sec:g}s{anc_tag}{bias_tag}{spd_tag}）"
        elif seg.kind == "gripper":
            ratio = 0.0 if seg.target_open_ratio is None else seg.target_open_ratio
            extra = f"（夹爪动作：{seg.gripper_action}，目标开合 {ratio:.0%}）"
        elif seg.kind == "wait":
            extra = f"（可调等待：{seg.duration_sec:g}s，参数 `{seg.param_name}`）"
        elif seg.kind == "tool_call":
            bind_txt = f"，绑定参数 {seg.param_bindings}" if seg.param_bindings else ""
            pend_tag = " [待实装]" if (seg.tool_name and seg.tool_name in pending) else ""
            extra = f"（Tool 调用：`{seg.tool_name}`{pend_tag}，参数 `{seg.tool_params}`{bind_txt}）"
        elif seg.kind == "landmark_move":
            extra = f"（前往本技能地标：`{seg.landmark_id or seg.landmark_name}`，阶段 `{seg.landmark_phase}`）"
        seg_lines.append(f"{i}. **{seg.title}** (`{seg.segment_id}`) {extra}")

    mode_note = (
        "真机重力补偿实录（B601 实机校验可用）"
        if traj.recorded_mode == "hardware"
        else "仿真模式录制（默认仅限仿真环境回放，切勿直接盲目上真机）"
    )
    if style == "hybrid_waypoint_tools":
        exec_note = f"混合工作流 · 打点地标 + Tool 编排（共 {len(wf_steps)} 步 DAG，{len(saved_landmarks)} 个技能地标，零原始手拖抖动）"
    elif style == "hybrid_trajectory_tools":
        exec_note = f"混合工作流 · 分片 L1 轨迹 + Tool 占位替换（共 {len(wf_steps)} 步 DAG，已自动裁剪占位手拖帧）"
    elif anchors and traj.visual_alignment_mode != "off":
        exec_note = f"L2 视觉锚定已启用（{len(anchors)} 个前景锚点，模式 `{traj.visual_alignment_mode}`，免标定可用）"
    else:
        exec_note = "L1 纯轨迹回放模式（无抓取/无锚点动作，零视觉阻塞）"

    body_lines = [
        f"# {display_title}（示教习得技能）",
        "",
        f"- **原始目标**：{traj.goal}",
        f"- **录制模式**：{mode_note}（适配器：`{traj.recorded_adapter}`，构型：`{traj.arm_build}`）",
        f"- **编译模式**：{exec_note}",
        f"- **预计时长**：约 {traj.total_duration_sec:g} 秒（含 {len(traj.segments)} 个语义段，{kf_count} 张关键帧快照）",
        f"- **推荐触发语**：{', '.join(triggers) if triggers else display_title}",
        "",
        "## 动作分段明细",
        *seg_lines,
        "",
    ]

    if saved_landmarks:
        body_lines.append("## 技能空间地标（landmarks.json）")
        body_lines.append("| 地标 ID | 名称 | 类型 | base_link 位姿 (m) | 双点预备位 |")
        body_lines.append("|---|---|---|---|---|")
        for lm in saved_landmarks:
            p = lm.ee_pose_base_link
            pos_str = f"({p.get('x', 0.0):.3f}, {p.get('y', 0.0):.3f}, {p.get('z', 0.0):.3f})"
            app_str = "已录双点" if lm.approach_joints_rad else f"偏移 {lm.approach_offset_m}"
            body_lines.append(f"| `{lm.landmark_id}` | {lm.name} | `{lm.kind}` | {pos_str} | {app_str} |")
        body_lines.append("")

    if pending:
        body_lines.extend(
            [
                "## 待实装 Tool 提示",
                f"- 本混合工作流引用了尚未注册的 Tool：`{', '.join(pending)}`。",
                "- 技能文件与空间地标已保存就绪；待对应 Tool 注册上线后，直接调用 `run_workflow` 即可运行。",
                "",
            ]
        )

    body_lines.extend(
        [
            "## 调用、微调与持续优化",
            f"- 直接执行：`skill_manage(action=\"run_workflow\", skill_name=\"{slug}\", wait=true)`",
            f"- 调速或改等待时长：`replay_learned_skill(skill_name=\"{slug}\", speed_scale=0.5, wait_overrides={{\"wait_1_sec\": 10.0}}, wait=true)`",
            f"- 轨迹净化平滑（去抖/优化 A→B 绕弯）：`teach_skill(action=\"optimize\", skill_name=\"{slug}\", optimize_mode=\"simplify_transit\")`",
            f"- 口头增量微调（偏置/单段调速/新增触发语）：`teach_skill(action=\"refine\", skill_name=\"{slug}\", ...)`",
            f"- 局部单段重教（免重头录制）：`teach_skill(action=\"re_teach_segment\", skill_name=\"{slug}\", segment_id=\"...\")`",
            f"- 撤销上次优化：`teach_skill(action=\"rollback_refine\", skill_name=\"{slug}\")`",
            "",
            "## 安全约束",
            "- 回放与地标运动全程经 `SafetySupervisor.execute_guarded_motion()` 门禁保护，属于 `PHYSICAL_STATE_CHANGE` 动作，失败后严禁盲目重试。",
            "- 随时支持语音「停止 / 别动」软停停稳或「急停」立即断电锁死。",
        ]
    )
    body = "\n".join(body_lines)
    return (
        "---\n"
        + yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False).strip()
        + "\n---\n\n"
        + body.strip()
        + "\n"
    )

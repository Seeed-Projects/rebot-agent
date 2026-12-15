"""DemoToSkillCompiler: compiles a segmented `LearnedTrajectoryV1` into a hot-loadable Local Skill.

Produces a zero-dynamic-code declarative skill bundle under `data/skills/learned/<slug>/`:
- `SKILL.md`        (YAML frontmatter + rich human/Agent Markdown guide + parameter table)
- `workflow.json`   (Executable DAG invoking `learned.replay` with parameter overrides)
- `trajectory.json` (Format-3 compressed segmented trajectory + keyframe anchors)
- `keyframes/*.jpg` (Optional camera frames captured at grasp/button/annotation moments)
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import yaml

from rebot_agent.robot_runtime.teaching.models import (
    CompiledLearnedSkill,
    KeyframeAnchor,
    LearnedTrajectoryV1,
    TeachEvent,
    TeachSampleFrame,
)

logger = logging.getLogger("rebot_agent.robot_runtime.teaching.compiler")

SemanticEnricher = Callable[[dict[str, Any]], Awaitable[dict[str, Any] | None]]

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
    ) -> CompiledLearnedSkill:
        """Optionally enrich metadata via LLM, persist skill artifacts, and return summary."""
        all_warnings = list(warnings or [])
        base_slug = slugify_skill_name(explicit_slug or trajectory.skill_name or trajectory.goal)
        display_title = trajectory.display_title or trajectory.goal or base_slug
        triggers = build_trigger_phrases(trajectory.goal, extra=explicit_triggers)
        description = (explicit_description or "").strip()

        # Optional semantic enrichment via ModelRouter (fails soft to deterministic compiler)
        if self._semantic_enricher is not None and not explicit_description:
            try:
                enriched = await self._semantic_enricher(
                    {
                        "goal": trajectory.goal,
                        "display_title": display_title,
                        "suggested_slug": base_slug,
                        "segments": [
                            {"id": s.segment_id, "kind": s.kind, "title": s.title, "duration_sec": s.duration_sec}
                            for s in trajectory.segments
                        ],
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
            if raw_jpg:
                kf_dir.mkdir(parents=True, exist_ok=True)
                fname = f"{kf.keyframe_id}_{re.sub(r'[^a-z0-9_]+', '', kf.trigger.lower()) or 'snap'}.jpg"
                (kf_dir / fname).write_bytes(raw_jpg)
                saved_keyframes.append(kf.model_copy(update={"image_rel_path": f"keyframes/{fname}"}))
                keyframes_saved += 1
            else:
                saved_keyframes.append(kf)

        final_traj = trajectory.model_copy(
            update={
                "skill_name": slug,
                "display_title": display_title,
                "keyframes": saved_keyframes,
            }
        )

        # Write trajectory.json
        (dest / "trajectory.json").write_text(
            json.dumps(final_traj.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Build & write executable workflow.json (zero dynamic Python code; composable DAG step!)
        workflow = {
            "goal": f"执行已学习技能：{display_title}",
            "priority": 55,
            "defaults": {
                "speed_scale": self._default_speed,
                "wait_scale": 1.0,
                "wait_overrides": {},
                "return_posture": "keep",
            },
            "steps": [
                {
                    "step_id": f"replay_{re.sub(r'[^a-zA-Z0-9_]+', '_', slug)}",
                    "title": f"执行习得动作：{display_title}",
                    "skill_id": "learned.replay",
                    "params": {
                        "skill_name": slug,
                        "speed_scale": "{{speed_scale}}",
                        "wait_scale": "{{wait_scale}}",
                        "wait_overrides": "{{wait_overrides}}",
                        "return_posture": "{{return_posture}}",
                    },
                    "depends_on": [],
                    "on_failure": "abort",
                    "expected_postconditions": [],
                }
            ],
        }
        (dest / "workflow.json").write_text(
            json.dumps(workflow, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Build & write SKILL.md
        req_hw = ["arm", "gripper"] if final_traj.has_gripper_actions else ["arm"]
        params_meta: dict[str, Any] = {
            "speed_scale": {
                "type": "number",
                "default": self._default_speed,
                "range": [0.1, 1.0],
                "description": "回放速度安全倍率（默认保守值，越大越快，仍受硬件安全上限约束）",
            },
            "wait_scale": {
                "type": "number",
                "default": 1.0,
                "range": [0.1, 3.0],
                "description": "全局等待时长缩放倍率",
            },
        }
        for wkey, wval in final_traj.wait_parameters.items():
            params_meta[wkey] = {
                "type": "number",
                "default": wval,
                "description": f"示教等待段 {wkey} 默认秒数（可通过 wait_overrides 覆盖）",
            }

        frontmatter = {
            "name": slug,
            "description": description,
            "version": "1.0.0",
            "execution_type": "learned_trajectory",
            "recorded_mode": final_traj.recorded_mode,
            "tags": ["learned", "kinesthetic_teaching", final_traj.arm_build],
            "trigger_phrases": triggers,
            "required_tools": ["replay_learned_skill"],
            "required_hardware": req_hw,
            "parameters": params_meta,
            "status": "active",
        }

        seg_lines = []
        for i, seg in enumerate(final_traj.segments, start=1):
            extra = ""
            if seg.kind == "motion":
                n_f = (seg.frame_end or 0) - (seg.frame_start or 0)
                extra = f"（轨迹运动，{n_f} 帧 / 约 {seg.duration_sec:g}s）"
            elif seg.kind == "gripper":
                extra = f"（夹爪动作：{seg.gripper_action}，目标开合 {seg.target_open_ratio:.0%}）"
            elif seg.kind == "wait":
                extra = f"（可调等待：{seg.duration_sec:g}s，参数 `{seg.param_name}`）"
            seg_lines.append(f"{i}. **{seg.title}** {extra}")

        mode_note = (
            "真机重力补偿实录（B601 实机校验可用）"
            if final_traj.recorded_mode == "hardware"
            else "仿真模式录制（默认仅限仿真环境回放，切勿直接盲目上真机）"
        )
        body = "\n".join(
            [
                f"# {display_title}（示教习得技能）",
                "",
                f"- **原始目标**：{final_traj.goal}",
                f"- **录制模式**：{mode_note}（适配器：`{final_traj.recorded_adapter}`，构型：`{final_traj.arm_build}`）",
                f"- **预计时长**：约 {final_traj.total_duration_sec:g} 秒（含 {len(final_traj.segments)} 个语义段，{keyframes_saved} 张关键帧快照）",
                f"- **推荐触发语**：{', '.join(triggers) if triggers else display_title}",
                "",
                "## 动作分段明细",
                *seg_lines,
                "",
                "## 调用与组合方式",
                f"- 直接执行：`skill_manage(action=\"run_workflow\", skill_name=\"{slug}\", wait=true)`",
                f"- 调速或改等待时长：`replay_learned_skill(skill_name=\"{slug}\", speed_scale=0.5, wait_overrides={{\"wait_1_sec\": 10.0}}, wait=true)`",
                f"- 多技能 DAG 组合：在 `plan_execute(action=\"submit\")` 步骤中使用 `skill_id: \"learned.replay\"` 与 `params: {{\"skill_name\": \"{slug}\"}}`，可自由串联视觉感知、声源转向与情绪表达。",
                "",
                "## 安全约束",
                "- 回放全程经 `SafetySupervisor.execute_guarded_motion()` 门禁保护，属于 `PHYSICAL_STATE_CHANGE` 动作，失败后严禁盲目重试。",
                "- 随时支持语音「停止 / 别动」软停停稳或「急停」立即断电锁死。",
            ]
        )
        md_text = (
            "---\n"
            + yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False).strip()
            + "\n---\n\n"
            + body.strip()
            + "\n"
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
            }
            ep_file.write_text(json.dumps(ep_payload, ensure_ascii=False), encoding="utf-8")
            episode_path_str = str(ep_file)

        return CompiledLearnedSkill(
            skill_name=slug,
            display_title=display_title,
            description=description,
            trigger_phrases=triggers,
            skill_dir=str(dest),
            recorded_mode=final_traj.recorded_mode,
            segment_count=len(final_traj.segments),
            motion_segments=sum(1 for s in final_traj.segments if s.kind == "motion"),
            gripper_segments=sum(1 for s in final_traj.segments if s.kind == "gripper"),
            wait_segments=sum(1 for s in final_traj.segments if s.kind == "wait"),
            wait_parameters=dict(final_traj.wait_parameters),
            keyframes_saved=keyframes_saved,
            total_duration_sec=final_traj.total_duration_sec,
            warnings=all_warnings,
            episode_id=episode_id,
            episode_archive_path=episode_path_str,
        )

"""Unified SkillManager: manages Agent Skills (SKILL.md + workflow.json + resources)
and synchronizes existing .zip AST-audited Python BaseSkill packages.

Supports:
- Progressive disclosure (`get_catalog` -> `load_skill` -> `read_resource` / `run_workflow`)
- Builtin (`skills/builtin/`), custom (`data/skills/custom/`), and future learned (`data/skills/learned/`) dirs
- Full backwards compatibility with `SkillRegistry`, `SkillPackageManager`, and `RemoteSkillRegistryClient`
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from rebot_agent.core.config import AppConfig
from rebot_agent.core.event_bus import EventBus
from rebot_agent.planner.plan_schema import FailureAction, PlanStep, TaskPlan
from rebot_agent.planner.reference_resolver import collect_references, validate_reference_syntax
from rebot_agent.robot_runtime.skills.loader import load_self_contained_skill
from rebot_agent.robot_runtime.skills.models import (
    SkillCatalogItem,
    SkillEntry,
    SkillLifecycleStatus,
)
from rebot_agent.robot_runtime.tools.registry import ToolRegistry, canonical_to_mcp_name
from rebot_agent.skills.package_manager import SkillPackageManager
from rebot_agent.skills.registry import SkillRegistry

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.hardware_profile import HardwareProfileManager

logger = logging.getLogger("rebot_agent.robot_runtime.skills")

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)
_SKILL_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_INTERNAL_RESOURCE_DIRS = frozenset({"__pycache__", "motions", "assets", "scripts", "models", "keyframes", "tests"})
_BLOCKED_RESOURCE_SUFFIXES = frozenset({".py", ".pyc", ".pyo", ".so", ".onnx", ".pt", ".bin", ".zip"})
_PACKAGE_BUILTIN_SKILLS_DIR = Path(__file__).resolve().parents[4] / "skills" / "builtin"


_FORBIDDEN_WORKFLOW_TOOLS = frozenset(
    {
        "plan_execute",
        "runtime.plan_execute",
        "drag_mode",
        "runtime.drag_mode",
        "teach_skill",
        "runtime.teach_skill",
        "reset_safety",
        "runtime.reset_safety",
        "emergency_stop",
        "runtime.emergency_stop",
        "soft_stop",
        "runtime.soft_stop",
        "skill_manage",
        "runtime.skill_manage",
    }
)


def _load_skill_landmarks_summary(skill_dir: Path) -> list[dict[str, Any]]:
    lm_file = skill_dir / "landmarks.json"
    if not lm_file.is_file():
        return []
    try:
        raw = json.loads(lm_file.read_text(encoding="utf-8"))
    except Exception:
        return []
    items = raw.get("landmarks") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        p = item.get("ee_pose_base_link") or {}
        out.append(
            {
                "landmark_id": str(item.get("landmark_id") or ""),
                "name": str(item.get("name") or ""),
                "aliases": [str(a) for a in (item.get("aliases") or []) if str(a).strip()],
                "kind": str(item.get("kind") or "pose"),
                "recorded_mode": str(item.get("recorded_mode") or ""),
                "arm_build": str(item.get("arm_build") or ""),
                "has_approach_joints": bool(item.get("approach_joints_rad")),
                "approach_offset_m": list(item.get("approach_offset_m") or [0.0, 0.0, 0.0]),
                "ee_xyz_m": [
                    round(float(p.get("x", 0.0)), 4),
                    round(float(p.get("y", 0.0)), 4),
                    round(float(p.get("z", 0.0)), 4),
                ],
                "gripper_open_ratio": round(float(item.get("gripper_open_ratio", 1.0)), 3),
                "notes": str(item.get("notes") or ""),
            }
        )
    return out


def _is_exposed_resource(skill_dir: Path, candidate: Path) -> bool:
    """Return True iff `candidate` is a safe document/workflow resource readable via `read_resource`."""
    base = skill_dir.resolve()
    resolved = candidate.resolve()
    if base not in resolved.parents or not resolved.is_file():
        return False
    rel = resolved.relative_to(base)
    if rel.name == "SKILL.md":
        return False
    if any(part.startswith(".") or part in _INTERNAL_RESOURCE_DIRS for part in rel.parts[:-1]):
        return False
    if rel.name.startswith(".") or rel.suffix.lower() in _BLOCKED_RESOURCE_SUFFIXES:
        return False
    return True


def _max_py_mtime(skill_dir: Path) -> float:
    latest = 0.0
    for pyf in skill_dir.rglob("*.py"):
        if "__pycache__" in pyf.parts:
            continue
        try:
            latest = max(latest, pyf.stat().st_mtime)
        except OSError:
            continue
    return latest


def parse_skill_markdown(raw_text: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter + Markdown body from a SKILL.md document."""
    match = _FRONTMATTER_RE.match(raw_text.lstrip("\ufeff"))
    if not match:
        return {}, raw_text.strip()
    fm_raw, body = match.group(1), match.group(2)
    try:
        meta = yaml.safe_load(fm_raw) or {}
        if not isinstance(meta, dict):
            meta = {}
    except Exception:
        meta = {}
    return meta, body.strip()


class SkillManager:
    """Canonical source of truth for Robot Skills (knowledge, workflows, and plugins)."""

    def __init__(
        self,
        config: AppConfig,
        skill_registry: SkillRegistry,
        tool_registry: ToolRegistry,
        package_manager: SkillPackageManager,
        event_bus: EventBus,
        *,
        root_dir: Path | None = None,
        data_dir: Path | None = None,
        hardware_profile: HardwareProfileManager | None = None,
        defer_refresh: bool = False,
    ) -> None:
        self._config = config
        self._skill_registry = skill_registry
        self._tool_registry = tool_registry
        self._package_manager = package_manager
        self._event_bus = event_bus
        self._hardware_profile = hardware_profile
        self._root_dir = root_dir or Path.cwd()
        self._data_dir = data_dir or (self._root_dir / config.system.data_dir)
        self._lock = threading.RLock()
        self._doc_skills: dict[str, SkillEntry] = {}
        self._disabled_docs: set[str] = set()
        # Maps directory skill name -> (registered skill_id, resolved skill_dir, max_py_mtime, origin)
        self._dir_backed_skills: dict[str, tuple[str, Path, float, str]] = {}
        self._load_errors: dict[str, str] = {}
        self._ensure_dirs()
        if not defer_refresh:
            self.refresh(notify=False)

    @property
    def load_errors(self) -> dict[str, str]:
        """Most recent directory skill load/AST-audit errors keyed by skill directory name."""
        with self._lock:
            return dict(self._load_errors)

    def set_hardware_profile(self, hardware_profile: HardwareProfileManager) -> None:
        self._hardware_profile = hardware_profile

    @property
    def custom_skills_dir(self) -> Path:
        return self._data_dir / "skills" / "custom"

    @property
    def learned_skills_dir(self) -> Path:
        return self._data_dir / "skills" / "learned"

    def _library_dirs(self) -> list[tuple[str, Path]]:
        dirs: list[tuple[str, Path]] = []
        builtin_dir = self._root_dir / "skills" / "builtin"
        if not builtin_dir.is_dir() and _PACKAGE_BUILTIN_SKILLS_DIR.is_dir():
            builtin_dir = _PACKAGE_BUILTIN_SKILLS_DIR
        dirs.append(("builtin", builtin_dir))
        dirs.append(("custom", self.custom_skills_dir))
        dirs.append(("learned", self.learned_skills_dir))

        for raw in self._config.skills.library_dirs:
            p = Path(raw)
            if not p.is_absolute():
                # Redirect data/* relative paths into configured data_dir so tests stay isolated in tmp_path!
                if raw.startswith("data/"):
                    p = self._data_dir / raw[len("data/") :]
                else:
                    p = self._root_dir / p
            if all(existing.resolve() != p.resolve() for _, existing in dirs):
                origin = "learned" if "learned" in p.parts else ("builtin" if "builtin" in p.parts else "custom")
                dirs.append((origin, p))
        return dirs

    def _ensure_dirs(self) -> None:
        self.custom_skills_dir.mkdir(parents=True, exist_ok=True)
        self.learned_skills_dir.mkdir(parents=True, exist_ok=True)

    def refresh(self, *, notify: bool = True) -> list[str]:
        """Scan filesystem skill libraries, register self-contained vertical skill packages, and sync tools."""
        scanned: dict[str, SkillEntry] = {}
        new_dir_backed: dict[str, tuple[str, Path, float, str]] = {}
        load_errors: dict[str, str] = {}
        for origin, base_dir in self._library_dirs():
            if not base_dir.exists() or not base_dir.is_dir():
                continue
            for skill_dir in sorted(p for p in base_dir.iterdir() if p.is_dir()):
                md_file = skill_dir / "SKILL.md"
                if not md_file.exists():
                    continue
                try:
                    entry, backed_record = self._load_skill_dir(skill_dir, origin=origin)
                    scanned[entry.name] = entry
                    if backed_record is not None:
                        new_dir_backed[entry.name] = backed_record
                except Exception as exc:
                    load_errors[skill_dir.name] = str(exc)
                    logger.warning("Failed to load skill from %s: %s", skill_dir, exc)

        with self._lock:
            prev_backed = dict(self._dir_backed_skills)
            self._doc_skills = scanned
            self._dir_backed_skills = new_dir_backed
            self._load_errors = load_errors

        # Unregister any directory-backed vertical skill whose folder was deleted from disk
        active_sids = {rec[0] for rec in new_dir_backed.values()}
        for old_name, (old_sid, _old_dir, _old_mtime, old_origin) in prev_backed.items():
            if old_name not in new_dir_backed and old_sid not in active_sids:
                if self._skill_registry.get(old_sid) is not None:
                    cur_manifest = self._skill_registry.get_manifest(old_sid)
                    if cur_manifest.origin == old_origin:
                        self._skill_registry.unregister(old_sid, restore_builtin=True)

        self._tool_registry.sync_from_skill_registry(notify=notify)
        if notify:
            self._event_bus.publish_threadsafe(
                "runtime.skills_changed",
                {"count": len(self.get_catalog(enabled_only=False))},
                source="skill_manager",
                priority=55,
            )
        return sorted(scanned.keys())

    def _load_skill_dir(
        self,
        skill_dir: Path,
        *,
        origin: str,
    ) -> tuple[SkillEntry, tuple[str, Path, float, str] | None]:
        raw = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
        meta, body = parse_skill_markdown(raw)
        name = str(meta.get("name") or skill_dir.name).strip()
        description = str(meta.get("description") or f"Skill '{name}'").strip()
        version = str(meta.get("version") or "0.1.0")
        tags = [str(t) for t in (meta.get("tags") or [])]
        capability_group = str(meta.get("capability_group") or "").strip()
        if not capability_group and "grasp" in [t.lower() for t in tags]:
            capability_group = "grasp"
        trigger_phrases = [str(p).strip() for p in (meta.get("trigger_phrases") or []) if str(p).strip()]
        parameters = dict(meta.get("parameters") or {}) if isinstance(meta.get("parameters"), dict) else {}
        recorded_mode = str(meta.get("recorded_mode") or "").strip()
        required_tools = [str(t) for t in (meta.get("required_tools") or [])]
        required_hardware = [str(h) for h in (meta.get("required_hardware") or [])]

        workflow: dict[str, Any] | None = None
        wf_path = skill_dir / "workflow.json"
        if wf_path.exists():
            workflow = json.loads(wf_path.read_text(encoding="utf-8"))

        # Self-contained vertical skill package support: SKILL.md frontmatter `entry_point`
        # (or optional fallback `skill.yaml` `entry_point`) loads & registers a BaseSkill in-place.
        entry_point = str(meta.get("entry_point") or "").strip()
        if not entry_point and (skill_dir / "skill.yaml").is_file():
            try:
                yaml_meta = yaml.safe_load((skill_dir / "skill.yaml").read_text(encoding="utf-8")) or {}
                if isinstance(yaml_meta, dict):
                    entry_point = str(yaml_meta.get("entry_point") or "").strip()
            except Exception:
                entry_point = ""

        backed_skill_id: str | None = None
        backed_tool_name: str | None = None
        backed_record: tuple[str, Path, float, str] | None = None
        if entry_point:
            resolved_dir = skill_dir.resolve()
            py_mtime = _max_py_mtime(resolved_dir)
            prev = self._dir_backed_skills.get(name)
            reuse_existing = (
                prev is not None
                and prev[1] == resolved_dir
                and prev[2] == py_mtime
                and self._skill_registry.get(prev[0]) is not None
            )
            if reuse_existing:
                assert prev is not None
                sid = prev[0]
            else:
                skill_obj = load_self_contained_skill(
                    resolved_dir,
                    entry_point,
                    skill_name=name,
                    audit_ast=True,
                    reload=(prev is not None),
                )
                manifest = skill_obj.manifest()
                sid = manifest.skill_id
                existing = self._skill_registry.get(sid)
                if existing is not None:
                    cur_meta = self._skill_registry.get_manifest(sid)
                    # Never clobber an uploaded/remote .zip override when refreshing a builtin directory
                    if origin == "builtin" and cur_meta.origin not in ("builtin", origin):
                        pass
                    else:
                        was_enabled = cur_meta.enabled
                        self._skill_registry.register(
                            skill_obj,
                            overwrite=True,
                            origin=origin,
                            tags=tags or None,
                        )
                        if not was_enabled:
                            self._skill_registry.set_enabled(sid, False)
                else:
                    self._skill_registry.register(
                        skill_obj,
                        overwrite=False,
                        origin=origin,
                        tags=tags or None,
                    )

            backed_skill_id = sid
            backed_tool_name = self._skill_registry.get_manifest(sid).tool_name or canonical_to_mcp_name(sid)
            if backed_tool_name not in required_tools:
                required_tools.append(backed_tool_name)
            backed_record = (sid, resolved_dir, py_mtime, origin)

        default_exec_type = (
            "tool_plugin"
            if backed_skill_id is not None
            else ("workflow" if workflow is not None else "knowledge")
        )
        execution_type = str(meta.get("execution_type") or default_exec_type)
        if backed_skill_id is not None and execution_type == "knowledge":
            execution_type = "tool_plugin"

        raw_status = str(meta.get("status") or "active").lower()
        try:
            status = SkillLifecycleStatus(raw_status)
        except ValueError:
            status = SkillLifecycleStatus.ACTIVE
        if name in self._disabled_docs:
            status = SkillLifecycleStatus.DISABLED
        if backed_skill_id is not None and self._skill_registry.get(backed_skill_id) is not None:
            if not self._skill_registry.get_manifest(backed_skill_id).enabled:
                status = SkillLifecycleStatus.DISABLED

        resources: list[str] = []
        for f in sorted(skill_dir.rglob("*")):
            if _is_exposed_resource(skill_dir, f):
                resources.append(f.relative_to(skill_dir).as_posix())

        landmarks_summary = _load_skill_landmarks_summary(skill_dir)

        return (
            SkillEntry(
                name=name,
                description=description,
                version=version,
                origin=origin,
                execution_type=execution_type,
                status=status,
                tags=tags,
                capability_group=capability_group,
                trigger_phrases=trigger_phrases,
                parameters=parameters,
                recorded_mode=recorded_mode,
                required_tools=required_tools,
                required_hardware=required_hardware,
                has_workflow=workflow is not None,
                landmarks_count=len(landmarks_summary),
                backed_tool_name=backed_tool_name,
                backed_skill_id=backed_skill_id,
                editable=(origin in ("custom", "learned")),
                body=body,
                path=str(skill_dir),
                workflow=workflow,
                landmarks=landmarks_summary,
                resources=resources,
            ),
            backed_record,
        )

    def _effective_skill_hardware(self, entry: SkillEntry) -> list[str]:
        """Combine explicit required_hardware with transitive requirements from tools & workflow steps."""
        caps: list[str] = list(dict.fromkeys(entry.required_hardware))
        tool_names = list(entry.required_tools)
        if entry.workflow and isinstance(entry.workflow.get("steps"), list):
            for st in entry.workflow["steps"]:
                if isinstance(st, dict):
                    t = st.get("skill_id") or st.get("tool")
                    if t:
                        tool_names.append(str(t))
        for tname in tool_names:
            reg = self._tool_registry.get(tname)
            if reg is not None:
                for hw in reg.spec.required_hardware:
                    if hw not in caps:
                        caps.append(hw)
        return caps

    def _annotate_hardware_status(self, entry: SkillEntry, hw_snap: Any | None = None) -> SkillEntry:
        eff_hw = self._effective_skill_hardware(entry)
        updates: dict[str, Any] = {"required_hardware": eff_hw}
        dependencies = list(entry.required_tools)
        for step in (entry.workflow or {}).get("steps", []):
            if isinstance(step, dict) and (ref := step.get("skill_id") or step.get("tool")):
                dependencies.append(str(ref))
        missing_tools = [
            t for t in dict.fromkeys(dependencies)
            if not ((dep := self._tool_registry.get(t)) and dep.spec.enabled)
        ]
        if missing_tools:
            updates["available"] = False
            updates["missing_hardware"] = []
            updates["unavailable_reason"] = f"依赖未注册工具 {missing_tools}（当前模式不可用或已禁用）"
            return entry.model_copy(update=updates)
        if self._hardware_profile is not None and eff_hw:
            chk = self._hardware_profile.evaluate_requirements(eff_hw, snap=hw_snap)
            updates["available"] = chk.satisfied
            updates["missing_hardware"] = list(chk.missing_capabilities)
            updates["unavailable_reason"] = "；".join(chk.reasons) if not chk.satisfied else ""
        else:
            updates["available"] = True
            updates["missing_hardware"] = []
            updates["unavailable_reason"] = ""
        return entry.model_copy(update=updates)

    def _synthesized_plugin_skills(self) -> list[SkillEntry]:
        """Expose dynamically installed .zip Python BaseSkill packages in the unified Skill catalog."""
        with self._lock:
            doc_backed_ids = {
                entry.backed_skill_id for entry in self._doc_skills.values() if entry.backed_skill_id
            }
        items: list[SkillEntry] = []
        for m in self._skill_registry.list_manifests(enabled_only=False):
            if m.origin == "builtin" and not m.skill_id.startswith("example."):
                continue
            # Self-contained vertical skill packages already have a canonical SKILL.md catalog entry
            if m.skill_id in doc_backed_ids and m.origin in ("builtin", "custom", "learned"):
                continue
            tool_name = m.tool_name or canonical_to_mcp_name(m.skill_id)
            kw_line = (
                f"触发关键词：{', '.join(m.trigger_keywords)}\n"
                if m.trigger_keywords
                else ""
            )
            body = (
                f"# {m.name}\n\n"
                f"{m.description}\n\n"
                f"{kw_line}"
                f"## 调用方式\n"
                f"直接调用 MCP 工具 `{tool_name}`（内部 skill_id: `{m.skill_id}`），"
                f"或在 `plan_execute(action=\"submit\")` 步骤中使用 `skill_id: \"{m.skill_id}\"`。\n"
            )
            items.append(
                SkillEntry(
                    name=m.skill_id,
                    description=f"{m.name}: {m.description}",
                    version=m.version,
                    origin="zip_plugin" if m.origin != "builtin" else "builtin",
                    execution_type="tool_plugin",
                    status=(
                        SkillLifecycleStatus.ACTIVE
                        if m.enabled
                        else SkillLifecycleStatus.DISABLED
                    ),
                    tags=list(m.tags),
                    capability_group="grasp" if "grasp" in [t.lower() for t in m.tags] else "",
                    required_tools=[tool_name],
                    required_hardware=m.effective_required_hardware(),
                    has_workflow=False,
                    backed_tool_name=tool_name,
                    backed_skill_id=m.skill_id,
                    editable=False,
                    body=body,
                )
            )
        return items

    @staticmethod
    def _matches_strategy_token(item: SkillCatalogItem, token: str) -> bool:
        norm = token.strip().lower()
        if not norm:
            return False
        candidates = {item.name.lower()}
        if item.backed_skill_id:
            candidates.add(item.backed_skill_id.lower())
        if item.backed_tool_name:
            candidates.add(item.backed_tool_name.lower())
        for tool_ref in item.required_tools:
            ref = str(tool_ref).strip().lower()
            if ref:
                candidates.add(ref)
        lower_tags = {t.lower() for t in item.tags}
        if norm in ("rgbd", "depth"):
            return "rgbd" in lower_tags or "manipulation.grasp_rgbd" in candidates
        if norm in ("wrist_rgb", "mono_rgb"):
            return "wrist_rgb" in lower_tags or "manipulation.grasp_wrist_rgb" in candidates
        return norm in candidates

    def _preferred_names_by_group(self, items: list[SkillCatalogItem]) -> set[str]:
        groups: dict[str, list[SkillCatalogItem]] = {}
        for item in items:
            if item.capability_group and item.available and item.status == SkillLifecycleStatus.ACTIVE:
                groups.setdefault(item.capability_group, []).append(item)
        preferred: set[str] = set()
        for group_name, candidates in groups.items():
            chosen: SkillCatalogItem | None = None
            if group_name == "grasp":
                pref = str(self._config.grasp.preferred_strategy or "auto").strip()
                if pref and pref.lower() != "auto":
                    for cand in candidates:
                        if self._matches_strategy_token(cand, pref):
                            chosen = cand
                            break
                if chosen is None:
                    for token in self._config.grasp.strategy_priority:
                        for cand in candidates:
                            if self._matches_strategy_token(cand, str(token)):
                                chosen = cand
                                break
                        if chosen is not None:
                            break
            if chosen is None:
                chosen = sorted(candidates, key=lambda x: (x.origin, x.name))[0]
            preferred.add(chosen.name)
        return preferred

    def get_catalog(self, *, enabled_only: bool = True) -> list[SkillCatalogItem]:
        """Return lightweight Skill Catalog for Context Builder injection (with live hardware status)."""
        with self._lock:
            entries = list(self._doc_skills.values())
        entries.extend(self._synthesized_plugin_skills())
        hw_snap = self._hardware_profile.snapshot() if self._hardware_profile is not None else None
        result: list[SkillCatalogItem] = []
        for entry in entries:
            if enabled_only and entry.status != SkillLifecycleStatus.ACTIVE:
                continue
            annotated = self._annotate_hardware_status(entry, hw_snap=hw_snap)
            result.append(SkillCatalogItem.model_validate(annotated.model_dump()))
        preferred_names = self._preferred_names_by_group(result)
        result = [
            item.model_copy(update={"preferred": item.name in preferred_names})
            for item in result
        ]
        result.sort(key=lambda x: (x.origin, x.name))
        return result

    def load_skill(self, name: str) -> SkillEntry | None:
        clean = name.strip()
        hw_snap = self._hardware_profile.snapshot() if self._hardware_profile is not None else None
        found: SkillEntry | None = None
        with self._lock:
            if clean in self._doc_skills:
                found = self._annotate_hardware_status(
                    self._doc_skills[clean].model_copy(deep=True), hw_snap=hw_snap
                )
        if found is None:
            for plugin in self._synthesized_plugin_skills():
                if plugin.name == clean or plugin.backed_tool_name == clean:
                    found = self._annotate_hardware_status(plugin, hw_snap=hw_snap)
                    break
        if found is not None and found.capability_group:
            preferred_names = {c.name for c in self.get_catalog(enabled_only=True) if c.preferred}
            found = found.model_copy(update={"preferred": found.name in preferred_names})
        return found

    def read_resource(self, skill_name: str, rel_path: str) -> str:
        """Read a safe document resource inside a skill directory (blocks traversal & internal code/assets)."""
        entry = self.load_skill(skill_name)
        if entry is None or not entry.path:
            raise KeyError(f"Skill '{skill_name}' not found or has no local directory.")
        base = Path(entry.path).resolve()
        candidate = (base / rel_path).resolve()
        if base not in candidate.parents:
            raise ValueError(f"Path traversal blocked: '{rel_path}' escapes skill directory.")
        if not candidate.exists() or not candidate.is_file():
            raise FileNotFoundError(f"Resource '{rel_path}' not found in skill '{skill_name}'.")
        if not _is_exposed_resource(base, candidate):
            raise ValueError(
                f"Resource '{rel_path}' in skill '{skill_name}' is internal implementation/asset data "
                "and cannot be read via read_resource."
            )
        return candidate.read_text(encoding="utf-8")

    def load_learned_trajectory(self, skill_name: str) -> tuple[SkillEntry, dict[str, Any]]:
        """Load the `trajectory.json` asset for a learned trajectory skill."""
        entry = self.load_skill(skill_name)
        if entry is None or not entry.path:
            raise KeyError(f"Learned skill '{skill_name}' not found.")
        traj_path = Path(entry.path) / "trajectory.json"
        if not traj_path.is_file():
            raise FileNotFoundError(f"Skill '{skill_name}' does not contain a trajectory.json file.")
        raw = json.loads(traj_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid trajectory.json format in skill '{skill_name}'.")
        return entry, raw

    def save_learned_trajectory(
        self,
        skill_name: str,
        traj_payload: dict[str, Any],
        *,
        workflow_payload: dict[str, Any] | None = None,
        skill_md_text: str | None = None,
        notify: bool = True,
    ) -> Path:
        """Atomically persist updated learned skill assets (`trajectory.json`, `workflow.json`, `SKILL.md`)."""
        entry = self.load_skill(skill_name)
        if entry is None or not entry.path:
            raise KeyError(f"Learned skill '{skill_name}' not found.")
        base = Path(entry.path)
        if not base.is_dir():
            raise FileNotFoundError(f"Learned skill directory missing: {base}")

        def _atomic_write(path: Path, text: str) -> None:
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(path)

        traj_path = base / "trajectory.json"
        _atomic_write(traj_path, json.dumps(traj_payload, ensure_ascii=False, indent=2))
        if workflow_payload is not None:
            _atomic_write(base / "workflow.json", json.dumps(workflow_payload, ensure_ascii=False, indent=2))
        if skill_md_text is not None:
            _atomic_write(base / "SKILL.md", skill_md_text)

        self.refresh(notify=notify)
        return traj_path

    def list_learned_revisions(self, skill_name: str) -> list[dict[str, Any]]:
        """List saved rollback revision records for a learned trajectory skill."""
        _entry, raw = self.load_learned_trajectory(skill_name)
        hist = raw.get("refinement_history")
        return [dict(item) for item in hist if isinstance(item, dict)] if isinstance(hist, list) else []

    def resolve_keyframe_path(self, skill_name: str, filename: str) -> Path:
        """Safely resolve a JPEG keyframe inside `<skill_dir>/keyframes/` (blocks traversal)."""
        entry = self.load_skill(skill_name)
        if entry is None or not entry.path:
            raise KeyError(f"Skill '{skill_name}' not found.")
        kf_base = (Path(entry.path) / "keyframes").resolve()
        candidate = (kf_base / filename).resolve()
        if kf_base not in candidate.parents or not candidate.is_file():
            raise FileNotFoundError(f"Keyframe '{filename}' not found in skill '{skill_name}'.")
        if candidate.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            raise ValueError(f"Unsupported keyframe image type: '{filename}'.")
        return candidate

    def match_learned_skill_by_text(self, utterance: str) -> SkillCatalogItem | None:
        """Match an active learned/custom skill against natural language via trigger phrases or name."""
        text = (utterance or "").strip().lower()
        if not text:
            return None
        best: tuple[int, SkillCatalogItem] | None = None
        for item in self.get_catalog(enabled_only=True):
            if item.origin not in ("learned", "custom") and item.execution_type != "learned_trajectory":
                continue
            score = 0
            if item.name.lower() in text:
                score = max(score, len(item.name) + 10)
            for phrase in item.trigger_phrases:
                p = phrase.strip().lower()
                if p and len(p) >= 2 and p in text:
                    score = max(score, len(p) + 6)
            if score > 0 and (best is None or score > best[0]):
                best = (score, item)
        return best[1] if best is not None else None

    def save_doc_skill(
        self,
        *,
        name: str,
        description: str,
        body: str,
        version: str = "0.1.0",
        tags: list[str] | None = None,
        trigger_phrases: list[str] | None = None,
        parameters: dict[str, Any] | None = None,
        recorded_mode: str = "",
        required_tools: list[str] | None = None,
        required_hardware: list[str] | None = None,
        workflow: dict[str, Any] | None = None,
        origin: str = "custom",
    ) -> SkillEntry:
        """Create or update a custom/learned SKILL.md (+ optional workflow.json) skill on disk."""
        clean = name.strip()
        if not _SKILL_NAME_RE.match(clean):
            raise ValueError(f"Invalid skill name '{name}'. Use letters, digits, '.', '_', or '-'.")
        parent = self.learned_skills_dir if origin == "learned" else self.custom_skills_dir
        dest = parent / clean
        dest.mkdir(parents=True, exist_ok=True)

        frontmatter: dict[str, Any] = {
            "name": clean,
            "description": description.strip(),
            "version": version.strip() or "0.1.0",
            "execution_type": "workflow" if workflow is not None else "knowledge",
            "tags": list(tags or []),
            "required_tools": list(required_tools or []),
            "required_hardware": list(required_hardware or []),
            "status": "active",
        }
        if trigger_phrases:
            frontmatter["trigger_phrases"] = [str(p).strip() for p in trigger_phrases if str(p).strip()]
        if parameters:
            frontmatter["parameters"] = dict(parameters)
        if recorded_mode:
            frontmatter["recorded_mode"] = recorded_mode

        md_content = (
            "---\n"
            + yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False).strip()
            + "\n---\n\n"
            + body.strip()
            + "\n"
        )
        (dest / "SKILL.md").write_text(md_content, encoding="utf-8")
        wf_path = dest / "workflow.json"
        if workflow is not None:
            wf_path.write_text(json.dumps(workflow, ensure_ascii=False, indent=2), encoding="utf-8")
        elif wf_path.exists():
            wf_path.unlink()

        self.refresh(notify=True)
        loaded = self.load_skill(clean)
        assert loaded is not None
        return loaded

    def validate_workflow_draft(
        self,
        workflow: dict[str, Any],
        *,
        skill_name: str,
        candidate_landmarks: list[str] | None = None,
    ) -> dict[str, Any]:
        """Static structural validation for a hybrid workflow draft (Scene D).

        Hard `errors` block saving (cycles, missing step_ids, invalid `$ref`, forbidden meta-tools).
        Soft `pending_tools` and `missing_landmarks` allow saving so users can register future tools
        or mark missing landmarks afterwards; `PlanValidator` still fails closed at execution time.
        """
        errors: list[str] = []
        pending_tools: list[str] = []
        missing_landmarks: list[str] = []
        required_tools: list[str] = []

        raw_steps = workflow.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            return {
                "valid": False,
                "errors": ["workflow.steps 必须是非空步骤列表。"],
                "pending_tools": [],
                "missing_landmarks": [],
                "required_tools": [],
            }

        step_ids: dict[str, dict[str, Any]] = {}
        alias_map: dict[str, str] = {}
        for idx, st in enumerate(raw_steps, start=1):
            if not isinstance(st, dict):
                errors.append(f"第 {idx} 步格式无效（必须为 JSON 对象）。")
                continue
            sid = str(st.get("step_id") or st.get("id") or f"wf_s{idx}").strip()
            if not sid:
                errors.append(f"第 {idx} 步缺少 step_id。")
                continue
            if sid in step_ids:
                errors.append(f"存在重复的 step_id: '{sid}'。")
            step_ids[sid] = st
            save_as = str(st.get("save_as") or "").strip()
            if save_as:
                alias_map[save_as] = sid

        # Kahn's DAG acyclicity & dependency validation
        in_degree = {sid: 0 for sid in step_ids}
        adj: dict[str, list[str]] = {sid: [] for sid in step_ids}
        for sid, st in step_ids.items():
            for dep in st.get("depends_on") or []:
                dep_s = str(dep).strip()
                if dep_s not in step_ids:
                    errors.append(f"步骤 '{sid}' 依赖了不存在的前置步骤 '{dep_s}'。")
                else:
                    adj[dep_s].append(sid)
                    in_degree[sid] += 1

        q = deque([sid for sid, deg in in_degree.items() if deg == 0])
        visited = 0
        while q:
            cur = q.popleft()
            visited += 1
            for nxt in adj[cur]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    q.append(nxt)
        if visited != len(step_ids):
            errors.append("工作流依赖图存在环路（DAG cycle）。")

        # Known landmarks for this skill (existing + candidate draft landmarks to absorb)
        known_lm_keys: set[str] = {k.strip().lower() for k in (candidate_landmarks or []) if str(k).strip()}
        existing_entry = self.load_skill(skill_name)
        if existing_entry is not None:
            for lm in existing_entry.landmarks:
                for key_f in (lm.get("landmark_id"), lm.get("name"), *(lm.get("aliases") or [])):
                    if key_f and str(key_f).strip():
                        known_lm_keys.add(str(key_f).strip().lower())

        for sid, st in step_ids.items():
            tool_raw = str(st.get("skill_id") or st.get("tool") or "").strip()
            if not tool_raw:
                errors.append(f"步骤 '{sid}' 缺少 skill_id / tool。")
                continue
            if tool_raw in _FORBIDDEN_WORKFLOW_TOOLS:
                errors.append(f"步骤 '{sid}' 禁止在工作流内嵌套调用控制/元工具 '{tool_raw}'。")
                continue

            reg = self._tool_registry.get(tool_raw)
            if reg is None:
                canon = self._tool_registry.resolve_canonical_skill_id(tool_raw)
                reg = self._tool_registry.get(canon)
            if reg is None:
                if tool_raw not in pending_tools:
                    pending_tools.append(tool_raw)
                if tool_raw not in required_tools:
                    required_tools.append(tool_raw)
            else:
                if reg.spec.name not in required_tools:
                    required_tools.append(reg.spec.name)

            params = st.get("params") or st.get("args") or {}
            if isinstance(params, dict):
                for ref_expr in collect_references(params):
                    ok_ref, ref_msg = validate_reference_syntax(ref_expr)
                    if not ok_ref:
                        errors.append(f"步骤 '{sid}' 引用语法错误：{ref_msg}")
                        continue
                    src = ref_expr.split(".")[1] if ref_expr.startswith("$steps.") else alias_map.get(ref_expr.split(".")[0], ref_expr.split(".")[0])
                    if src not in step_ids:
                        errors.append(f"步骤 '{sid}' 引用了未知前置步骤/别名 '{src}'（{ref_expr}）。")

                # Check landmark references for arm.control / arm_control(action="goto_landmark")
                if tool_raw in ("arm.control", "arm_control") and str(params.get("action") or "") == "goto_landmark":
                    lm_ref = str(params.get("landmark") or "").strip()
                    ref_skill = str(params.get("skill_name") or "").strip()
                    if lm_ref and not (lm_ref.startswith("{{") and lm_ref.endswith("}}")):
                        if not ref_skill or ref_skill == skill_name:
                            if lm_ref.lower() not in known_lm_keys and lm_ref not in missing_landmarks:
                                missing_landmarks.append(lm_ref)

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "pending_tools": pending_tools,
            "missing_landmarks": missing_landmarks,
            "required_tools": required_tools,
        }

    def delete_doc_skill(self, name: str) -> bool:
        entry = self.load_skill(name)
        if entry is None:
            raise KeyError(f"Skill '{name}' not found.")
        if not entry.editable or not entry.path:
            raise ValueError(f"Skill '{name}' is built-in or plugin-managed and cannot be deleted here.")
        shutil.rmtree(Path(entry.path), ignore_errors=False)
        self._disabled_docs.discard(name)
        self.refresh(notify=True)
        return True

    def set_doc_skill_enabled(self, name: str, enabled: bool) -> SkillEntry:
        entry = self.load_skill(name)
        if entry is None:
            raise KeyError(f"Skill '{name}' not found.")
        if entry.backed_skill_id:
            self._skill_registry.set_enabled(entry.backed_skill_id, enabled)
            self.refresh(notify=True)
            refreshed = self.load_skill(name)
            assert refreshed is not None
            return refreshed
        if enabled:
            self._disabled_docs.discard(name)
        else:
            self._disabled_docs.add(name)
        self.refresh(notify=True)
        refreshed = self.load_skill(name)
        assert refreshed is not None
        return refreshed

    def build_workflow_plan(
        self,
        skill_name: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> TaskPlan:
        """Convert a Skill's workflow.json into a validated TaskPlan ready for TaskExecutor."""
        entry = self.load_skill(skill_name)
        if entry is None:
            raise KeyError(f"Skill '{skill_name}' not found.")
        if entry.status != SkillLifecycleStatus.ACTIVE:
            raise ValueError(f"Skill '{skill_name}' is not active (status={entry.status.value}).")
        if not entry.workflow or not isinstance(entry.workflow.get("steps"), list):
            raise ValueError(f"Skill '{skill_name}' does not provide an executable workflow.json.")

        wf = entry.workflow
        overrides = dict(params or {})

        def _substitute(val: Any) -> Any:
            if isinstance(val, str) and val.startswith("{{") and val.endswith("}}"):
                key = val[2:-2].strip()
                return overrides.get(key, wf.get("defaults", {}).get(key, val))
            if isinstance(val, dict):
                return {k: _substitute(v) for k, v in val.items()}
            if isinstance(val, list):
                return [_substitute(v) for v in val]
            return val

        steps: list[PlanStep] = []
        for idx, raw_step in enumerate(wf["steps"], start=1):
            sub = _substitute(raw_step)
            on_fail_raw = str(sub.get("on_failure", "reperceive_and_replan"))
            try:
                on_fail = FailureAction(on_fail_raw)
            except ValueError:
                on_fail = FailureAction.REPERCEIVE_AND_REPLAN
            step_skill_id = str(sub.get("skill_id") or sub.get("tool") or "")
            step_params = dict(sub.get("params") or sub.get("args") or {})
            # Auto-bind skill-scoped landmarks when a workflow's goto_landmark step omits `skill_name`
            if (
                step_skill_id in ("arm.control", "arm_control")
                and str(step_params.get("action") or "") == "goto_landmark"
                and not str(step_params.get("skill_name") or "").strip()
            ):
                step_params["skill_name"] = entry.name
            steps.append(
                PlanStep(
                    step_id=str(sub.get("step_id") or sub.get("id") or f"wf_s{idx}"),
                    title=str(sub.get("title") or sub.get("step_id") or f"Step {idx}"),
                    skill_id=step_skill_id,
                    params=step_params,
                    depends_on=[str(d) for d in (sub.get("depends_on") or [])],
                    save_as=sub.get("save_as"),
                    condition=sub.get("condition"),
                    expected_postconditions=[str(c) for c in (sub.get("expected_postconditions") or [])],
                    on_failure=on_fail,
                    allow_parallel=bool(sub.get("allow_parallel", False)),
                )
            )
        return TaskPlan(
            goal=str(wf.get("goal") or entry.description),
            source="skill_workflow",
            priority=int(wf.get("priority", 55)),
            steps=steps,
            metadata={"skill_name": entry.name, "skill_version": entry.version},
        )

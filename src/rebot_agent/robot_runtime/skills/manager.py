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
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from rebot_agent.core.config import AppConfig
from rebot_agent.core.event_bus import EventBus
from rebot_agent.planner.plan_schema import FailureAction, PlanStep, TaskPlan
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
        self._ensure_dirs()
        self.refresh(notify=False)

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
        """Scan filesystem skill libraries and sync with installed Python skill packages."""
        scanned: dict[str, SkillEntry] = {}
        for origin, base_dir in self._library_dirs():
            if not base_dir.exists() or not base_dir.is_dir():
                continue
            for skill_dir in sorted(p for p in base_dir.iterdir() if p.is_dir()):
                md_file = skill_dir / "SKILL.md"
                if not md_file.exists():
                    continue
                try:
                    entry = self._load_skill_dir(skill_dir, origin=origin)
                    scanned[entry.name] = entry
                except Exception as exc:
                    logger.warning("Failed to load SKILL.md from %s: %s", skill_dir, exc)

        with self._lock:
            self._doc_skills = scanned

        self._tool_registry.sync_from_skill_registry(notify=notify)
        if notify:
            self._event_bus.publish_threadsafe(
                "runtime.skills_changed",
                {"count": len(self.get_catalog(enabled_only=False))},
                source="skill_manager",
                priority=55,
            )
        return sorted(scanned.keys())

    def _load_skill_dir(self, skill_dir: Path, *, origin: str) -> SkillEntry:
        raw = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
        meta, body = parse_skill_markdown(raw)
        name = str(meta.get("name") or skill_dir.name).strip()
        description = str(meta.get("description") or f"Skill '{name}'").strip()
        version = str(meta.get("version") or "0.1.0")
        tags = [str(t) for t in (meta.get("tags") or [])]
        required_tools = [str(t) for t in (meta.get("required_tools") or [])]
        required_hardware = [str(h) for h in (meta.get("required_hardware") or [])]

        workflow: dict[str, Any] | None = None
        wf_path = skill_dir / "workflow.json"
        if wf_path.exists():
            workflow = json.loads(wf_path.read_text(encoding="utf-8"))

        execution_type = str(
            meta.get("execution_type")
            or ("workflow" if workflow is not None else "knowledge")
        )
        raw_status = str(meta.get("status") or "active").lower()
        try:
            status = SkillLifecycleStatus(raw_status)
        except ValueError:
            status = SkillLifecycleStatus.ACTIVE
        if name in self._disabled_docs:
            status = SkillLifecycleStatus.DISABLED

        resources: list[str] = []
        for f in sorted(skill_dir.rglob("*")):
            if f.is_file() and f.name != "SKILL.md" and "__pycache__" not in f.parts:
                resources.append(f.relative_to(skill_dir).as_posix())

        return SkillEntry(
            name=name,
            description=description,
            version=version,
            origin=origin,
            execution_type=execution_type,
            status=status,
            tags=tags,
            required_tools=required_tools,
            required_hardware=required_hardware,
            has_workflow=workflow is not None,
            editable=(origin in ("custom", "learned")),
            body=body,
            path=str(skill_dir),
            workflow=workflow,
            resources=resources,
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
        missing_tools = [t for t in entry.required_tools if self._tool_registry.get(t) is None]
        if missing_tools:
            updates["available"] = False
            updates["missing_hardware"] = []
            updates["unavailable_reason"] = f"依赖未注册工具 {missing_tools}（当前模式不可用）"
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
        items: list[SkillEntry] = []
        for m in self._skill_registry.list_manifests(enabled_only=False):
            if m.origin == "builtin" and not m.skill_id.startswith("example."):
                continue
            tool_name = canonical_to_mcp_name(m.skill_id)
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
        result.sort(key=lambda x: (x.origin, x.name))
        return result

    def load_skill(self, name: str) -> SkillEntry | None:
        clean = name.strip()
        hw_snap = self._hardware_profile.snapshot() if self._hardware_profile is not None else None
        with self._lock:
            if clean in self._doc_skills:
                return self._annotate_hardware_status(
                    self._doc_skills[clean].model_copy(deep=True), hw_snap=hw_snap
                )
        for plugin in self._synthesized_plugin_skills():
            if plugin.name == clean or plugin.backed_tool_name == clean:
                return self._annotate_hardware_status(plugin, hw_snap=hw_snap)
        return None

    def read_resource(self, skill_name: str, rel_path: str) -> str:
        """Read a resource file inside a skill directory with strict path-traversal protection."""
        entry = self.load_skill(skill_name)
        if entry is None or not entry.path:
            raise KeyError(f"Skill '{skill_name}' not found or has no local directory.")
        base = Path(entry.path).resolve()
        candidate = (base / rel_path).resolve()
        if base not in candidate.parents:
            raise ValueError(f"Path traversal blocked: '{rel_path}' escapes skill directory.")
        if not candidate.exists() or not candidate.is_file():
            raise FileNotFoundError(f"Resource '{rel_path}' not found in skill '{skill_name}'.")
        return candidate.read_text(encoding="utf-8")

    def save_doc_skill(
        self,
        *,
        name: str,
        description: str,
        body: str,
        version: str = "0.1.0",
        tags: list[str] | None = None,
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

        frontmatter = {
            "name": clean,
            "description": description.strip(),
            "version": version.strip() or "0.1.0",
            "execution_type": "workflow" if workflow is not None else "knowledge",
            "tags": list(tags or []),
            "required_tools": list(required_tools or []),
            "required_hardware": list(required_hardware or []),
            "status": "active",
        }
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
            steps.append(
                PlanStep(
                    step_id=str(sub.get("step_id") or sub.get("id") or f"wf_s{idx}"),
                    title=str(sub.get("title") or sub.get("step_id") or f"Step {idx}"),
                    skill_id=str(sub.get("skill_id") or sub.get("tool") or ""),
                    params=dict(sub.get("params") or sub.get("args") or {}),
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

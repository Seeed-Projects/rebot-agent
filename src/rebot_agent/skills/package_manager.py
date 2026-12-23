"""Dynamic Skill Package Manager: standard .zip package format, Zip-Slip protection,
AST static safety auditing, hot-install/override/uninstall, persistence, scaffolding, and packing.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
import logging
import re
import shutil
import sys
import tempfile
import time
import types
import zipfile
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

from rebot_agent.core.config import AppConfig
from rebot_agent.core.event_bus import EventBus
from rebot_agent.skills.registry import SkillRegistry
from rebot_agent.skills.sdk import BaseSkill, SkillManifest
from rebot_agent.skills.sdk.scaffold import render_templates

logger = logging.getLogger("rebot_agent.skills.package_manager")

_SKILL_ID_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")

_FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__"}
_FORBIDDEN_ATTR_CALLS = {
    ("os", "system"),
    ("os", "popen"),
    ("subprocess", "run"),
    ("subprocess", "Popen"),
    ("subprocess", "call"),
    ("subprocess", "check_call"),
    ("subprocess", "check_output"),
}
_FORBIDDEN_SAFETY_ATTRS = {
    "stop",
    "reset_safety",
    "unblock_motion",
    "_estop_latched",
    "_state",
    "_motion_blocked",
    "clear_estop_latch",
}
_ROBOT_MOTION_METHODS = {"move_pose", "move_joints", "set_gripper", "home"}


class SkillPackageMeta(BaseModel):
    """Standard `skill.yaml` metadata manifest for installable skill packages."""

    skill_id: str
    name: str
    description: str
    version: str = "0.1.0"
    author: str = "community"
    category: str = "manipulation"
    implementation_mode: str = "mock"  # mock | hardware | hybrid
    entry_point: str = "skill:CustomSkill"  # module_rel_path:ClassName
    tags: list[str] = Field(default_factory=list)
    trigger_keywords: list[str] = Field(default_factory=list)
    supported_models: list[str] = Field(default_factory=lambda: ["B601-DM", "B601-RS", "mock"])
    min_framework_version: str = "0.1.0"

    @field_validator("skill_id")
    @classmethod
    def _validate_skill_id(cls, val: str) -> str:
        clean = val.strip()
        if not _SKILL_ID_RE.match(clean):
            raise ValueError(
                f"Invalid skill_id '{val}'. Use dotted lowercase identifiers like 'community.desk_tap'."
            )
        return clean

    @field_validator("implementation_mode")
    @classmethod
    def _validate_mode(cls, val: str) -> str:
        if val not in ("mock", "hardware", "hybrid"):
            raise ValueError("implementation_mode must be 'mock', 'hardware', or 'hybrid'.")
        return val


class PackageValidationReport(BaseModel):
    valid: bool
    meta: SkillPackageMeta | None = None
    manifest: SkillManifest | None = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    sha256: str = ""


def audit_skill_source_ast(source: str, filename: str = "skill.py") -> tuple[list[str], list[str]]:
    """Static AST security & robotics safety audit for uploaded/remote skill Python code."""
    errors: list[str] = []
    warnings: list[str] = []
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return [f"{filename}: Python syntax error at line {exc.lineno}: {exc.msg}"], []

    uses_robot_motion = False
    uses_guarded_motion = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                errors.append(
                    f"{filename}:{node.lineno}: Forbidden dynamic execution call '{node.func.id}()'."
                )
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if isinstance(node.func.value, ast.Name):
                    pair = (node.func.value.id, attr)
                    if pair in _FORBIDDEN_ATTR_CALLS:
                        errors.append(
                            f"{filename}:{node.lineno}: Forbidden OS/subprocess call '{pair[0]}.{pair[1]}()'."
                        )
                if attr == "execute_guarded_motion":
                    uses_guarded_motion = True
                if attr in _ROBOT_MOTION_METHODS and isinstance(node.func.value, ast.Attribute):
                    if node.func.value.attr == "robot":
                        uses_robot_motion = True
                if attr in _FORBIDDEN_SAFETY_ATTRS:
                    errors.append(
                        f"{filename}:{node.lineno}: Skill code is forbidden from calling/accessing '{attr}'."
                    )
        elif isinstance(node, ast.Attribute):
            if node.attr == "execute_guarded_motion":
                uses_guarded_motion = True
            if node.attr in _FORBIDDEN_SAFETY_ATTRS and (
                isinstance(node.value, ast.Attribute) and node.value.attr in ("safety", "robot")
            ):
                errors.append(
                    f"{filename}:{node.lineno}: Tampering with safety/robot internal '{node.attr}' is forbidden."
                )

    if uses_robot_motion and not uses_guarded_motion:
        errors.append(
            f"{filename}: Direct robot motion call detected without 'ctx.safety.execute_guarded_motion()'. "
            "All physical motion primitives MUST pass through SafetySupervisor MotionGuard."
        )

    return errors, warnings


def _safe_dir_name(skill_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]", "_", skill_id)


def _extract_zip_safely(zip_bytes: bytes, dest_dir: Path, max_bytes: int) -> Path:
    """Safely extract a skill .zip archive preventing Zip-Slip and zip bombs."""
    if len(zip_bytes) > max_bytes:
        raise ValueError(f"Package size {len(zip_bytes)} bytes exceeds limit of {max_bytes} bytes.")

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        total_uncompressed = sum(info.file_size for info in zf.infolist())
        if total_uncompressed > max_bytes * 5:
            raise ValueError("Uncompressed package size exceeds safety limit.")

        dest_resolved = dest_dir.resolve()
        for info in zf.infolist():
            member = Path(info.filename)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError(f"Zip-Slip blocked: unsafe archive path '{info.filename}'.")
            target = (dest_dir / member).resolve()
            if dest_resolved not in target.parents and target != dest_resolved:
                raise ValueError(f"Zip-Slip blocked: archive path escapes target '{info.filename}'.")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(info.filename))

    # Support archives that wrap files inside a single top-level folder
    if (dest_dir / "skill.yaml").exists():
        return dest_dir
    subdirs = [p for p in dest_dir.iterdir() if p.is_dir() and not p.name.startswith("__")]
    if len(subdirs) == 1 and (subdirs[0] / "skill.yaml").exists():
        return subdirs[0]
    return dest_dir


_INSTALLED_SKILL_NAMESPACE = "_rebot_installed_skill"


def _entry_rel_path(entry_point: str) -> Path | None:
    if ":" not in entry_point:
        return None
    mod_part, _ = entry_point.split(":", 1)
    clean = mod_part.strip().strip(".")
    if not clean:
        return None
    return Path(*clean.split(".")).with_suffix(".py")


def _is_dev_test_path(rel_path: Path, entry_rel: Path | None) -> bool:
    """Return True for developer test files (`tests/`, `test_*.py`, `*_test.py`) outside `entry_point`."""
    if entry_rel is not None and rel_path == entry_rel:
        return False
    if "tests" in rel_path.parts[:-1]:
        return True
    name = rel_path.name
    return name.startswith("test_") or name.endswith("_test.py")


def _load_skill_instance(pkg_dir: Path, meta: SkillPackageMeta) -> BaseSkill[Any, Any]:
    """Dynamically load and instantiate a BaseSkill subclass from a package directory.

    Mounts `pkg_dir` under a private virtual package (`_rebot_installed_skill.<id>_<ns>`) so
    skill-private helper modules/scripts (`from .helper import ...`, `from .scripts.calc import ...`)
    work cleanly with zero cross-skill `sys.modules` collisions.
    """
    if ":" not in meta.entry_point:
        raise ValueError(f"Invalid entry_point '{meta.entry_point}'; expected 'module:ClassName'.")
    mod_part, cls_name = (p.strip() for p in meta.entry_point.split(":", 1))
    clean_mod = mod_part.strip(".")
    if not clean_mod or ".." in clean_mod.split("."):
        raise ValueError(f"Invalid entry_point module '{mod_part}'.")

    base = pkg_dir.resolve()
    rel_parts = clean_mod.split(".")
    py_file = base.joinpath(*rel_parts).with_suffix(".py").resolve()
    if not py_file.exists() or base not in py_file.parents:
        raise FileNotFoundError(f"Entry module '{'/'.join(rel_parts)}.py' not found in skill package.")

    root_mod = sys.modules.get(_INSTALLED_SKILL_NAMESPACE)
    if root_mod is None:
        root_mod = types.ModuleType(_INSTALLED_SKILL_NAMESPACE)
        root_mod.__path__ = []  # type: ignore[attr-defined]
        sys.modules[_INSTALLED_SKILL_NAMESPACE] = root_mod

    pkg_key = re.sub(r"[^a-zA-Z0-9_]+", "_", meta.skill_id).strip("_") or "skill"
    if pkg_key[0].isdigit():
        pkg_key = f"s_{pkg_key}"
    pkg_full = f"{_INSTALLED_SKILL_NAMESPACE}.{pkg_key}_{time.time_ns()}"
    pkg_mod = types.ModuleType(pkg_full)
    pkg_mod.__path__ = [str(base)]  # type: ignore[attr-defined]
    pkg_mod.__package__ = pkg_full
    pkg_mod.__file__ = str(base / "__init__.py")
    sys.modules[pkg_full] = pkg_mod

    parent_pkg = pkg_full
    for idx, sub in enumerate(rel_parts[:-1]):
        sub_full = f"{parent_pkg}.{sub}"
        sub_dir = base.joinpath(*rel_parts[: idx + 1])
        sub_mod = types.ModuleType(sub_full)
        sub_mod.__path__ = [str(sub_dir)]  # type: ignore[attr-defined]
        sub_mod.__package__ = sub_full
        sys.modules[sub_full] = sub_mod
        parent_pkg = sub_full

    full_mod_name = f"{pkg_full}.{clean_mod}"
    spec = importlib.util.spec_from_file_location(full_mod_name, py_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Python module spec from '{py_file}'.")

    module = importlib.util.module_from_spec(spec)
    module.__package__ = parent_pkg
    sys.modules[full_mod_name] = module
    old_sys_path = list(sys.path)
    sys.path.insert(0, str(base))
    try:
        spec.loader.exec_module(module)
    except Exception:
        prefix = pkg_full + "."
        for k in [name for name in sys.modules if name == pkg_full or name.startswith(prefix)]:
            sys.modules.pop(k, None)
        raise
    finally:
        sys.path[:] = old_sys_path

    cls = getattr(module, cls_name, None)
    if cls is None or not isinstance(cls, type) or not issubclass(cls, BaseSkill):
        raise TypeError(f"Entry class '{cls_name}' in '{'/'.join(rel_parts)}.py' must subclass BaseSkill.")
    instance = cls()
    manifest = instance.manifest()
    if manifest.skill_id != meta.skill_id:
        raise ValueError(
            f"skill.yaml skill_id '{meta.skill_id}' does not match class manifest skill_id '{manifest.skill_id}'."
        )
    return instance


class SkillPackageManager:
    """Handles installation, validation, persistence, export, packing, and uninstallation of skills."""

    def __init__(
        self,
        config: AppConfig,
        registry: SkillRegistry,
        event_bus: EventBus,
        *,
        root_dir: Path | None = None,
    ) -> None:
        self._config = config
        self._registry = registry
        self._event_bus = event_bus
        self._root_dir = root_dir or Path.cwd()
        inst_path = Path(config.skills.installed_dir)
        if not inst_path.is_absolute():
            inst_path = self._root_dir / inst_path
        self._installed_dir = inst_path
        self._installed_dir.mkdir(parents=True, exist_ok=True)

    @property
    def installed_dir(self) -> Path:
        return self._installed_dir

    def validate_directory(
        self,
        pkg_dir: Path,
        *,
        ignore_dev_tests: bool = False,
    ) -> PackageValidationReport:
        errors: list[str] = []
        warnings: list[str] = []

        yaml_path = pkg_dir / "skill.yaml"
        if not yaml_path.exists():
            return PackageValidationReport(
                valid=False,
                errors=["Missing required 'skill.yaml' manifest in package root."],
            )

        try:
            raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            meta = SkillPackageMeta.model_validate(raw)
        except Exception as exc:
            return PackageValidationReport(valid=False, errors=[f"Invalid skill.yaml: {exc}"])

        base = pkg_dir.resolve()
        entry_rel = _entry_rel_path(meta.entry_point)
        py_files = [
            pyf
            for pyf in sorted(base.rglob("*.py"))
            if "__pycache__" not in pyf.parts
            and not (ignore_dev_tests and _is_dev_test_path(pyf.relative_to(base), entry_rel))
        ]
        if not py_files:
            errors.append("No Python (.py) source files found in skill package.")
        for pyf in py_files:
            rel = pyf.relative_to(base).as_posix()
            errs, warns = audit_skill_source_ast(pyf.read_text(encoding="utf-8"), rel)
            errors.extend(errs)
            warnings.extend(warns)

        if errors:
            return PackageValidationReport(valid=False, meta=meta, errors=errors, warnings=warnings)

        try:
            skill_obj = _load_skill_instance(pkg_dir, meta)
            manifest = skill_obj.manifest()
        except Exception as exc:
            return PackageValidationReport(
                valid=False,
                meta=meta,
                errors=[f"Failed to load skill entry_point '{meta.entry_point}': {exc}"],
                warnings=warnings,
            )

        return PackageValidationReport(
            valid=True,
            meta=meta,
            manifest=manifest,
            warnings=warnings,
        )

    def install_from_zip_bytes(
        self,
        zip_bytes: bytes,
        *,
        origin: str = "uploaded",
        source_url: str = "",
        expected_sha256: str | None = None,
        allow_override: bool = True,
    ) -> dict[str, Any]:
        """Validate, persistently install, and hot-register a skill from .zip bytes."""
        actual_sha = hashlib.sha256(zip_bytes).hexdigest()
        if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}. Package rejected."
            )

        max_bytes = int(self._config.skills.max_package_size_mb * 1024 * 1024)
        with tempfile.TemporaryDirectory(prefix="rebot_skill_stage_") as tmp:
            stage_root = _extract_zip_safely(zip_bytes, Path(tmp), max_bytes=max_bytes)
            return self.install_from_directory(
                stage_root,
                origin=origin,
                source_url=source_url,
                sha256=actual_sha,
                allow_override=allow_override,
            )

    def install_from_directory(
        self,
        src_dir: Path,
        *,
        origin: str = "local_dir",
        source_url: str = "",
        sha256: str = "",
        allow_override: bool = True,
    ) -> dict[str, Any]:
        """Validate, copy into persistent installed_dir, and hot-load into SkillRegistry."""
        # Uploaded/remote .zip archives must pass 100% AST audit across every contained .py file;
        # local developer folders may co-locate `tests/` or `test_*.py`, which are stripped on install.
        strip_dev_tests = origin == "local_dir"
        report = self.validate_directory(src_dir, ignore_dev_tests=strip_dev_tests)
        if not report.valid or report.meta is None:
            raise ValueError("Skill package validation failed: " + "; ".join(report.errors))

        meta = report.meta
        entry_rel = _entry_rel_path(meta.entry_point)
        src_resolved = src_dir.resolve()
        target_dir = self._installed_dir / _safe_dir_name(meta.skill_id)
        if target_dir.exists():
            shutil.rmtree(target_dir)

        def _copy_ignore(cur_dir: str, names: list[str]) -> set[str]:
            ignored: set[str] = set()
            cur_path = Path(cur_dir).resolve()
            for name in names:
                if name in {"__pycache__", ".git", ".pytest_cache"} or name.endswith(".pyc"):
                    ignored.add(name)
                    continue
                if strip_dev_tests:
                    rel = (cur_path / name).relative_to(src_resolved)
                    if (
                        (name == "tests" and (cur_path / name).is_dir() and (entry_rel is None or "tests" not in entry_rel.parts))
                        or _is_dev_test_path(rel, entry_rel)
                    ):
                        ignored.add(name)
            return ignored

        shutil.copytree(src_dir, target_dir, ignore=_copy_ignore)

        install_meta = {
            "skill_id": meta.skill_id,
            "version": meta.version,
            "origin": origin,
            "source_url": source_url,
            "sha256": sha256,
            "installed_at": time.time(),
        }
        (target_dir / ".install_meta.json").write_text(
            json.dumps(install_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        skill_obj = _load_skill_instance(target_dir, meta)
        manifest = self._registry.register(
            skill_obj,
            overwrite=allow_override,
            origin=origin,
            implementation_mode=meta.implementation_mode,
            author=meta.author,
            tags=meta.tags,
            trigger_keywords=meta.trigger_keywords,
            removable=True,
        )
        self._event_bus.publish_threadsafe(
            "skill.installed",
            {
                "skill_id": manifest.skill_id,
                "version": manifest.version,
                "origin": origin,
                "implementation_mode": manifest.implementation_mode,
                "overrides_builtin": manifest.overrides_builtin,
            },
            source="skill_package_manager",
            priority=70,
        )
        return {
            "ok": True,
            "skill": manifest.model_dump(),
            "warnings": report.warnings,
            "sha256": sha256,
            "install_path": str(target_dir),
        }

    def load_installed_skills(self) -> list[str]:
        """Auto-load all persisted installed skill packages on AgentRuntime startup."""
        loaded: list[str] = []
        if not self._installed_dir.exists():
            return loaded

        for pkg_dir in sorted(self._installed_dir.iterdir()):
            if not pkg_dir.is_dir() or not (pkg_dir / "skill.yaml").exists():
                continue
            try:
                report = self.validate_directory(pkg_dir)
                if not report.valid or report.meta is None:
                    logger.warning("Skipping invalid installed skill in %s: %s", pkg_dir, report.errors)
                    continue
                meta = report.meta
                origin = "uploaded"
                meta_file = pkg_dir / ".install_meta.json"
                if meta_file.exists():
                    info = json.loads(meta_file.read_text(encoding="utf-8"))
                    origin = str(info.get("origin", "uploaded"))

                skill_obj = _load_skill_instance(pkg_dir, meta)
                self._registry.register(
                    skill_obj,
                    overwrite=True,
                    origin=origin,
                    implementation_mode=meta.implementation_mode,
                    author=meta.author,
                    tags=meta.tags,
                    trigger_keywords=meta.trigger_keywords,
                    removable=True,
                )
                loaded.append(meta.skill_id)
            except Exception as exc:
                logger.warning("Failed to auto-load installed skill from %s: %s", pkg_dir, exc)
        return loaded

    def uninstall(self, skill_id: str) -> dict[str, Any]:
        """Uninstall a dynamically installed skill and restore overridden built-in if any."""
        manifest = self._registry.get_manifest(skill_id)
        if not manifest.removable:
            raise ValueError(
                f"Skill '{skill_id}' is a built-in core skill and cannot be uninstalled (disable it instead)."
            )

        target_dir = self._installed_dir / _safe_dir_name(skill_id)
        if target_dir.exists():
            shutil.rmtree(target_dir)

        unreg = self._registry.unregister(skill_id, restore_builtin=True)
        self._event_bus.publish_threadsafe(
            "skill.uninstalled",
            {"skill_id": skill_id, "restored_builtin": unreg["restored_builtin"]},
            source="skill_package_manager",
            priority=70,
        )
        return {
            "ok": True,
            "skill_id": skill_id,
            "removed": unreg["removed"],
            "restored_builtin": unreg["restored_builtin"],
        }

    def export_installed_zip(self, skill_id: str) -> tuple[bytes, str]:
        """Pack an installed skill directory into downloadable .zip bytes."""
        target_dir = self._installed_dir / _safe_dir_name(skill_id)
        if not target_dir.exists() or not (target_dir / "skill.yaml").exists():
            raise FileNotFoundError(f"Installed package for '{skill_id}' not found on disk.")
        meta = SkillPackageMeta.model_validate(
            yaml.safe_load((target_dir / "skill.yaml").read_text(encoding="utf-8")) or {}
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(target_dir.rglob("*")):
                if (
                    item.is_dir()
                    or "__pycache__" in item.parts
                    or item.name == ".install_meta.json"
                    or item.suffix == ".pyc"
                ):
                    continue
                zf.write(item, arcname=str(item.relative_to(target_dir)))
        filename = f"{_safe_dir_name(meta.skill_id)}-{meta.version}.zip"
        return buf.getvalue(), filename

    @staticmethod
    def pack_directory(src_dir: Path, output_zip: Path | None = None) -> tuple[Path, str, SkillPackageMeta]:
        """Validate and pack a developer skill folder into a distributable .zip archive."""
        yaml_path = src_dir / "skill.yaml"
        if not yaml_path.exists():
            raise FileNotFoundError(f"Missing 'skill.yaml' in {src_dir}")
        meta = SkillPackageMeta.model_validate(
            yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        )
        base = src_dir.resolve()
        entry_rel = _entry_rel_path(meta.entry_point)
        for pyf in sorted(base.rglob("*.py")):
            if "__pycache__" in pyf.parts:
                continue
            rel = pyf.relative_to(base)
            if _is_dev_test_path(rel, entry_rel):
                continue
            errs, _ = audit_skill_source_ast(pyf.read_text(encoding="utf-8"), rel.as_posix())
            if errs:
                raise ValueError("AST safety audit failed:\n" + "\n".join(errs))

        _load_skill_instance(src_dir, meta)

        out_path = output_zip or (src_dir.parent / f"{_safe_dir_name(meta.skill_id)}-{meta.version}.zip")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(base.rglob("*")):
                if item.is_dir():
                    continue
                rel = item.relative_to(base)
                if (
                    "__pycache__" in rel.parts
                    or ".pytest_cache" in rel.parts
                    or any(part.startswith(".") for part in rel.parts)
                    or item.suffix == ".pyc"
                    or _is_dev_test_path(rel, entry_rel)
                ):
                    continue
                zf.write(item, arcname=rel.as_posix())

        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        return out_path, sha, meta

    @staticmethod
    def scaffold_skill(
        target_dir: Path,
        *,
        skill_id: str,
        name: str,
        description: str = "自定义机械臂扩展技能",
        author: str = "developer",
        category: str = "manipulation",
        implementation_mode: str = "mock",
        trigger_keywords: list[str] | None = None,
    ) -> Path:
        """Scaffold a ready-to-develop, testable, packable skill package directory."""
        cls_name = "".join(part.capitalize() for part in re.split(r"[._-]+", skill_id)) + "Skill"
        keywords = trigger_keywords or [name]
        meta = SkillPackageMeta(
            skill_id=skill_id,
            name=name,
            description=description,
            version="0.1.0",
            author=author,
            category=category,
            implementation_mode=implementation_mode,
            entry_point=f"skill:{cls_name}",
            tags=[category, "custom"],
            trigger_keywords=keywords,
        )

        if target_dir.exists() and any(target_dir.iterdir()):
            raise FileExistsError(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "skill.yaml").write_text(
            yaml.safe_dump(meta.model_dump(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        render_templates(
            "skill", target_dir, cls_name=cls_name, skill_id=skill_id, name=name, description=description,
            category=category, implementation_mode=implementation_mode, keywords=keywords,
            message=f"已完成技能：{name}", target_dir=target_dir,
        )
        return target_dir

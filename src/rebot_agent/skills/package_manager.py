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
import zipfile
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

from rebot_agent.core.config import AppConfig
from rebot_agent.core.event_bus import EventBus
from rebot_agent.skills.registry import SkillRegistry
from rebot_agent.skills.sdk import BaseSkill, SkillManifest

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


def _load_skill_instance(pkg_dir: Path, meta: SkillPackageMeta) -> BaseSkill[Any, Any]:
    """Dynamically load and instantiate a BaseSkill subclass from a package directory."""
    if ":" not in meta.entry_point:
        raise ValueError(f"Invalid entry_point '{meta.entry_point}'; expected 'module:ClassName'.")
    mod_part, cls_name = meta.entry_point.split(":", 1)
    py_rel = mod_part.replace(".", "/") + ".py"
    py_file = (pkg_dir / py_rel).resolve()
    if not py_file.exists() or pkg_dir.resolve() not in py_file.parents:
        raise FileNotFoundError(f"Entry module '{py_rel}' not found in skill package.")

    unique_mod = f"rebot_installed_skill_{_safe_dir_name(meta.skill_id).replace('.', '_')}_{time.time_ns()}"
    spec = importlib.util.spec_from_file_location(unique_mod, py_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Python module spec from '{py_file}'.")

    module = importlib.util.module_from_spec(spec)
    sys.modules[unique_mod] = module
    old_sys_path = list(sys.path)
    sys.path.insert(0, str(pkg_dir.resolve()))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = old_sys_path

    cls = getattr(module, cls_name, None)
    if cls is None or not isinstance(cls, type) or not issubclass(cls, BaseSkill):
        raise TypeError(f"Entry class '{cls_name}' in '{py_rel}' must subclass BaseSkill.")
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

    def validate_directory(self, pkg_dir: Path) -> PackageValidationReport:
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

        py_files = sorted(pkg_dir.rglob("*.py"))
        if not py_files:
            errors.append("No Python (.py) source files found in skill package.")
        for pyf in py_files:
            if "__pycache__" in pyf.parts or pyf.name.startswith("test_"):
                continue
            errs, warns = audit_skill_source_ast(pyf.read_text(encoding="utf-8"), pyf.name)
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
        report = self.validate_directory(src_dir)
        if not report.valid or report.meta is None:
            raise ValueError("Skill package validation failed: " + "; ".join(report.errors))

        meta = report.meta
        target_dir = self._installed_dir / _safe_dir_name(meta.skill_id)
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.copytree(
            src_dir,
            target_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", ".pytest_cache"),
        )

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
        for pyf in sorted(src_dir.rglob("*.py")):
            if "__pycache__" in pyf.parts or pyf.name.startswith("test_"):
                continue
            errs, _ = audit_skill_source_ast(pyf.read_text(encoding="utf-8"), pyf.name)
            if errs:
                raise ValueError("AST safety audit failed:\n" + "\n".join(errs))

        _load_skill_instance(src_dir, meta)

        out_path = output_zip or (src_dir.parent / f"{_safe_dir_name(meta.skill_id)}-{meta.version}.zip")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(src_dir.rglob("*")):
                if (
                    item.is_dir()
                    or "__pycache__" in item.parts
                    or item.name.startswith(".")
                    or item.suffix == ".pyc"
                ):
                    continue
                zf.write(item, arcname=str(item.relative_to(src_dir)))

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

        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "skill.yaml").write_text(
            yaml.safe_dump(meta.model_dump(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        (target_dir / "skill.py").write_text(
            f'''"""Custom ReBot Arm skill: {name} ({skill_id})."""

from __future__ import annotations

import asyncio
import time

from pydantic import BaseModel, Field

from rebot_agent.hardware.base import MotionCommand, MotionCommandType
from rebot_agent.skills.sdk import (
    BaseSkill,
    HardwareResource,
    SafetyLevel,
    SideEffectLevel,
    SkillContext,
    SkillErrorCode,
    SkillManifest,
    SkillResult,
)


class {cls_name}Input(BaseModel):
    speed_scale: float = Field(default=0.5, ge=0.1, le=0.8, description="运动速度倍率")


class {cls_name}Output(BaseModel):
    summary: str


class {cls_name}(BaseSkill[{cls_name}Input, {cls_name}Output]):
    input_model = {cls_name}Input
    output_model = {cls_name}Output

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="{skill_id}",
            name="{name}",
            description="{description}",
            version="0.1.0",
            category="{category}",
            preconditions=["safety_ready"],
            expected_postconditions=["action_completed"],
            required_resources=[HardwareResource.ARM_MOTION],
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            timeout_sec=12.0,
            cancellable=True,
            concurrent_allowed=False,
            implementation_mode="{implementation_mode}",
            trigger_keywords={keywords!r},
        )

    async def execute(self, ctx: SkillContext, params: {cls_name}Input) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        target_joints = [0.0, -0.35, 0.70, 0.0, 0.55, 0.0]

        if ctx.cancel_event.is_set():
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.CANCELLED,
                message="Skill cancelled before motion.",
                started_at=started,
                finished_at=time.monotonic(),
            )

        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_JOINTS,
            target_joints_rad=target_joints,
            speed_scale=params.speed_scale,
        )
        verdict, res = await asyncio.to_thread(
            ctx.safety.execute_guarded_motion,
            cmd,
            lambda spd: ctx.robot.move_joints(
                target_joints, speed_scale=spd, cancel_event=ctx.cancel_event
            ),
        )
        if not verdict.allowed:
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.SAFETY_BLOCKED,
                message=verdict.reason,
                started_at=started,
                finished_at=time.monotonic(),
            )
        if res is None or not res.ok:
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.HARDWARE_ERROR,
                message=res.message if res else "Motion failed",
                started_at=started,
                finished_at=time.monotonic(),
            )

        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message="已完成技能：{name}",
            output={{"summary": "已完成技能：{name}"}},
            started_at=started,
            finished_at=time.monotonic(),
            first_motion_at=res.first_motion_at,
        )
''',
            encoding="utf-8",
        )
        (target_dir / "README.md").write_text(
            f"# {name} (`{skill_id}`)\n\n"
            f"{description}\n\n"
            "## 本地校验与打包\n\n"
            "```bash\n"
            f"uv run rebot-agent skill validate {target_dir}\n"
            f"uv run rebot-agent skill pack {target_dir}\n"
            "```\n",
            encoding="utf-8",
        )
        return target_dir

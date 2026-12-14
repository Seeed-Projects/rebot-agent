"""Isolated package loader & AST safety gate for self-contained vertical skill directories.

A self-contained skill directory (e.g. `skills/builtin/b601-emotion/` or
`data/skills/custom/<name>/`) co-locates:
- `SKILL.md` (progressive-disclosure prompt & YAML frontmatter declaring `entry_point`)
- Python modules (`skill.py`, helper modules such as `player.py`)
- Skill-local data assets (e.g. `motions/`, `assets/`)

Each skill directory is mounted under a private virtual namespace package
(`_rebot_skill_pkg.<safe_name>`) so relative imports (`from .player import ...`)
work natively with zero `sys.path` mutation and zero module-name collisions across skills.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import types
from pathlib import Path
from typing import Any

from rebot_agent.skills.package_manager import audit_skill_source_ast
from rebot_agent.skills.sdk import BaseSkill

SKILL_PACKAGE_NAMESPACE = "_rebot_skill_pkg"


def safe_package_key(name: str) -> str:
    """Convert any skill directory name (e.g. 'b601-emotion') into a valid Python identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"skill_{cleaned}"
    return cleaned


def _ensure_virtual_package(skill_dir: Path, package_key: str, *, reload: bool = False) -> str:
    resolved = skill_dir.resolve()
    root_mod = sys.modules.get(SKILL_PACKAGE_NAMESPACE)
    if root_mod is None:
        root_mod = types.ModuleType(SKILL_PACKAGE_NAMESPACE)
        root_mod.__path__ = []  # type: ignore[attr-defined]
        sys.modules[SKILL_PACKAGE_NAMESPACE] = root_mod

    pkg_full = f"{SKILL_PACKAGE_NAMESPACE}.{package_key}"
    if reload:
        prefix = pkg_full + "."
        for mod_name in [k for k in sys.modules if k == pkg_full or k.startswith(prefix)]:
            sys.modules.pop(mod_name, None)

    pkg_mod = sys.modules.get(pkg_full)
    if pkg_mod is None:
        pkg_mod = types.ModuleType(pkg_full)
        pkg_mod.__path__ = [str(resolved)]  # type: ignore[attr-defined]
        pkg_mod.__package__ = pkg_full
        pkg_mod.__file__ = str(resolved / "__init__.py")
        sys.modules[pkg_full] = pkg_mod
    return pkg_full


def load_skill_module(
    skill_dir: Path,
    module_rel: str,
    *,
    package_key: str | None = None,
    reload: bool = False,
) -> types.ModuleType:
    """Load a Python module from inside a self-contained skill directory in an isolated namespace."""
    base = skill_dir.resolve()
    clean_rel = module_rel.strip().strip(".")
    if not clean_rel or ".." in clean_rel.split("."):
        raise ValueError(f"Invalid skill module reference '{module_rel}'.")

    rel_parts = clean_rel.split(".")
    py_file = (base.joinpath(*rel_parts).with_suffix(".py")).resolve()
    if base not in py_file.parents or not py_file.is_file():
        raise FileNotFoundError(
            f"Skill module '{clean_rel}' ({py_file.name}) not found inside '{skill_dir}'."
        )

    pkg_key = safe_package_key(package_key or base.name)
    pkg_full = _ensure_virtual_package(base, pkg_key, reload=reload)

    # Ensure intermediate subpackages exist if module_rel is dotted (e.g. 'sub.skill')
    parent_pkg = pkg_full
    for sub in rel_parts[:-1]:
        sub_full = f"{parent_pkg}.{sub}"
        if sub_full not in sys.modules:
            sub_dir = base.joinpath(*rel_parts[: rel_parts.index(sub) + 1])
            sub_mod = types.ModuleType(sub_full)
            sub_mod.__path__ = [str(sub_dir)]  # type: ignore[attr-defined]
            sub_mod.__package__ = sub_full
            sys.modules[sub_full] = sub_mod
        parent_pkg = sub_full

    full_mod_name = f"{pkg_full}.{clean_rel}"
    if not reload and full_mod_name in sys.modules:
        return sys.modules[full_mod_name]

    spec = importlib.util.spec_from_file_location(full_mod_name, py_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot build module spec for '{py_file}'.")

    module = importlib.util.module_from_spec(spec)
    module.__package__ = parent_pkg
    sys.modules[full_mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(full_mod_name, None)
        raise
    return module


def audit_skill_directory_ast(skill_dir: Path) -> tuple[list[str], list[str]]:
    """Run static AST security & robotics safety audit across all non-test .py files in a skill dir."""
    errors: list[str] = []
    warnings: list[str] = []
    base = skill_dir.resolve()
    for pyf in sorted(base.rglob("*.py")):
        if "__pycache__" in pyf.parts or pyf.name.startswith("test_"):
            continue
        rel = pyf.relative_to(base).as_posix()
        errs, warns = audit_skill_source_ast(pyf.read_text(encoding="utf-8"), rel)
        errors.extend(errs)
        warnings.extend(warns)
    return errors, warnings


def load_self_contained_skill(
    skill_dir: Path,
    entry_point: str,
    *,
    skill_name: str | None = None,
    audit_ast: bool = True,
    reload: bool = False,
) -> BaseSkill[Any, Any]:
    """Validate, load, and instantiate a `BaseSkill` from a self-contained skill directory.

    Args:
        skill_dir: Root folder of the skill (containing `SKILL.md` and Python source).
        entry_point: `'module:ClassName'` (e.g. `'skill:EmotionPlaySkill'`).
        skill_name: Optional canonical directory skill name used for namespace isolation.
        audit_ast: Enforce static AST safety checks on all Python source files before execution.
        reload: Force reload of cached skill modules (e.g. when source files changed on disk).
    """
    if ":" not in entry_point:
        raise ValueError(f"Invalid entry_point '{entry_point}'; expected 'module:ClassName'.")

    if audit_ast:
        errors, _ = audit_skill_directory_ast(skill_dir)
        if errors:
            raise ValueError("AST safety audit failed: " + "; ".join(errors))

    mod_rel, cls_name = (p.strip() for p in entry_point.split(":", 1))
    module = load_skill_module(
        skill_dir,
        mod_rel,
        package_key=skill_name or skill_dir.name,
        reload=reload,
    )
    cls = getattr(module, cls_name, None)
    if cls is None or not isinstance(cls, type) or not issubclass(cls, BaseSkill):
        raise TypeError(
            f"Entry point '{entry_point}' in '{skill_dir}' must reference a BaseSkill subclass."
        )
    return cls()

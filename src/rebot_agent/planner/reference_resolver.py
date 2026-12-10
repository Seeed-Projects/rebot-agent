"""Safe, eval-free variable reference resolver for DAG plans and Blackboard state.

Supports BOTH:
1. Legacy syntax:  "$steps.<step_id>.output.<key[.subkey]>"
2. v0.2 DSL syntax: {"$ref": "<save_as_or_step_id>.<key[.subkey]>"}
"""

from __future__ import annotations

import re
from typing import Any

_REF_PATH_RE = re.compile(r"^[a-zA-Z0-9_.\-]+$")


def is_reference_value(value: Any) -> bool:
    """Return True if value contains a dynamic reference placeholder."""
    if isinstance(value, str) and value.startswith("$"):
        return True
    if isinstance(value, dict):
        if set(value.keys()) == {"$ref"} and isinstance(value["$ref"], str):
            return True
        return any(is_reference_value(v) for v in value.values())
    if isinstance(value, list):
        return any(is_reference_value(v) for v in value)
    return False


def collect_references(value: Any) -> list[str]:
    """Collect all reference strings from a nested params structure for static validation."""
    refs: list[str] = []
    if isinstance(value, str) and value.startswith("$"):
        refs.append(value)
    elif isinstance(value, dict):
        if set(value.keys()) == {"$ref"} and isinstance(value["$ref"], str):
            refs.append(value["$ref"])
        else:
            for v in value.values():
                refs.extend(collect_references(v))
    elif isinstance(value, list):
        for v in value:
            refs.extend(collect_references(v))
    return refs


def validate_reference_syntax(ref_expr: str) -> tuple[bool, str]:
    """Validate reference expression syntax without executing arbitrary code."""
    clean = ref_expr.strip()
    if not clean:
        return False, "Empty reference expression."
    if clean.startswith("$steps."):
        parts = clean.split(".")
        if len(parts) < 4 or parts[2] != "output":
            return False, f"Invalid legacy step reference '{clean}'; expected '$steps.<step_id>.output.<key>'."
        if not all(_REF_PATH_RE.match(p) for p in parts[1:]):
            return False, f"Unsafe characters in reference '{clean}'."
        return True, "OK"
    if clean.startswith("$"):
        return False, f"Unsupported reference prefix in '{clean}'."
    parts = clean.split(".")
    if len(parts) < 2:
        return False, f"Invalid $ref path '{clean}'; expected '<alias_or_step_id>.<field>'."
    if not all(_REF_PATH_RE.match(p) for p in parts):
        return False, f"Unsafe characters in $ref path '{clean}'."
    return True, "OK"


def _walk_path(root: Any, keys: list[str]) -> Any:
    cur = root
    for key in keys:
        if isinstance(cur, dict):
            if key not in cur:
                return None
            cur = cur[key]
        elif isinstance(cur, list):
            try:
                idx = int(key)
                cur = cur[idx]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return cur


def resolve_ref_expression(
    ref_expr: str,
    *,
    step_outputs: dict[str, dict[str, Any]],
    blackboard: dict[str, Any] | None = None,
) -> Any:
    """Resolve a single legacy '$steps.*' or '$ref' path against blackboard and step outputs."""
    clean = ref_expr.strip()
    bb = blackboard or {}
    if clean.startswith("$steps."):
        parts = clean.split(".")
        if len(parts) >= 4 and parts[2] == "output":
            return _walk_path(step_outputs.get(parts[1], {}), parts[3:])
        return None

    parts = clean.split(".")
    if not parts:
        return None
    head, tail = parts[0], parts[1:]

    # 1. Try explicit blackboard key (populated by save_as or step_id)
    if head in bb:
        val = _walk_path(bb[head], tail)
        if val is not None:
            return val
        # Convenience: allow '<alias>.<key>' or '<alias>.data.<key>' transparently
        if tail and tail[0] == "data":
            val = _walk_path(bb[head], tail[1:])
            if val is not None:
                return val

    # 2. Fallback to step_outputs[step_id]
    if head in step_outputs:
        base = step_outputs[head]
        if tail and tail[0] in ("data", "output"):
            val = _walk_path(base, tail[1:])
            if val is not None:
                return val
        return _walk_path(base, tail)

    return None


def resolve_params(
    params: dict[str, Any],
    step_outputs: dict[str, dict[str, Any]],
    blackboard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Recursively resolve all dynamic references in a step params dictionary."""

    def _resolve_value(val: Any) -> Any:
        if isinstance(val, str) and val.startswith("$steps."):
            return resolve_ref_expression(val, step_outputs=step_outputs, blackboard=blackboard)
        if isinstance(val, dict):
            if set(val.keys()) == {"$ref"} and isinstance(val["$ref"], str):
                return resolve_ref_expression(val["$ref"], step_outputs=step_outputs, blackboard=blackboard)
            return {k: _resolve_value(v) for k, v in val.items()}
        if isinstance(val, list):
            return [_resolve_value(v) for v in val]
        return val

    return {k: _resolve_value(v) for k, v in params.items()}

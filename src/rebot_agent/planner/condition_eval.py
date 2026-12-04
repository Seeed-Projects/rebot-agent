"""Whitelist AST evaluator for PlanStep.condition (strictly no Python eval())."""

from __future__ import annotations

import ast
import operator
from typing import Any

_COMPARE_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b if b is not None else False,
    ast.NotIn: lambda a, b: a not in b if b is not None else True,
}

_ALLOWED_NODES = (
    ast.Expression,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.UnaryOp,
    ast.Not,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Name,
    ast.Attribute,
    ast.Subscript,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Load,
)


def _normalize_expr(expr: str) -> str:
    # Support JSON-friendly null/true/false aliases alongside Python None/True/False
    return (
        expr.replace(" null", " None")
        .replace("==null", "==None")
        .replace("!=null", "!=None")
        .replace(" true", " True")
        .replace(" false", " False")
    )


def validate_condition_expression(expr: str) -> tuple[bool, str]:
    """Validate that a condition expression only uses whitelisted AST nodes."""
    if not expr or not expr.strip():
        return True, "OK"
    try:
        tree = ast.parse(_normalize_expr(expr), mode="eval")
    except SyntaxError as exc:
        return False, f"Condition syntax error: {exc}"

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            return False, f"Disallowed AST node in condition: {type(node).__name__}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False, f"Access to private attribute '{node.attr}' is forbidden."
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            return False, f"Access to private identifier '{node.id}' is forbidden."
    return True, "OK"


def _eval_node(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id == "null":
            return None
        if node.id == "true":
            return True
        if node.id == "false":
            return False
        return env.get(node.id)
    if isinstance(node, ast.List):
        return [_eval_node(el, env) for el in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(el, env) for el in node.elts)
    if isinstance(node, ast.Attribute):
        base = _eval_node(node.value, env)
        if base is None:
            return None
        if isinstance(base, dict):
            return base.get(node.attr)
        return getattr(base, node.attr, None)
    if isinstance(node, ast.Subscript):
        base = _eval_node(node.value, env)
        key = _eval_node(node.slice, env)
        if base is None:
            return None
        try:
            return base[key]
        except (KeyError, IndexError, TypeError):
            return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not bool(_eval_node(node.operand, env))
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(bool(_eval_node(v, env)) for v in node.values)
        if isinstance(node.op, ast.Or):
            return any(bool(_eval_node(v, env)) for v in node.values)
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env)
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            right = _eval_node(comparator, env)
            op_fn = _COMPARE_OPS.get(type(op))
            if op_fn is None:
                raise ValueError(f"Unsupported comparison operator: {type(op).__name__}")
            if not op_fn(left, right):
                return False
            left = right
        return True
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def evaluate_condition(expr: str | None, env: dict[str, Any]) -> bool:
    """Safely evaluate a validated condition expression against read-only state."""
    if not expr or not expr.strip():
        return True
    ok, msg = validate_condition_expression(expr)
    if not ok:
        raise ValueError(msg)
    tree = ast.parse(_normalize_expr(expr), mode="eval")
    return bool(_eval_node(tree, env))

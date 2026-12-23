"""Render the packaged SDK examples with validated identifiers."""

import keyword
import re
from importlib.resources import files
from pathlib import Path


def render_templates(kind: str, destination: Path, **fields: object) -> None:
    for template in files(__package__).joinpath("templates", kind).iterdir():
        if template.name.endswith(".tpl"):
            text = template.read_text(encoding="utf-8").format(**fields)
            (destination / template.name.removesuffix(".tpl")).write_text(text, encoding="utf-8")


def scaffold_tool(root: Path, name: str) -> Path:
    if not re.fullmatch("[a-z][a-z0-9_]{0,63}", name) or keyword.iskeyword(name):
        raise ValueError("Use a lowercase Python identifier of at most 64 characters.")
    destination = root / "src/rebot_agent/tools/builtin" / name
    destination.mkdir(parents=True, exist_ok=False)
    render_templates("tool", destination, name=name)
    return destination

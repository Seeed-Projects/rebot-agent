"""Deterministic discovery. User data and skill libraries never enter this import path."""

import logging
import re
from importlib import import_module
from pathlib import Path

from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.lifecycle import Lifecycle
from rebot_agent.robot_runtime.capabilities.provider import Provider

logger = logging.getLogger(__name__)
_ROOT = Path(__file__).resolve().parents[2] / "tools"


class CapabilityLoader:
    def __init__(self, context: CapabilityContext):
        self.context = context
        self.lifecycle = Lifecycle(context)
        self.providers: list[Provider] = []
        self.unavailable: dict[str, str] = {}

    def discover(self) -> None:
        self.providers.clear()
        for group in ("builtin", "simulation") if self.context.simulation else ("builtin",):
            for path in sorted((_ROOT / group).glob("*/provider.py")):
                name = path.parent.name
                if not name.isidentifier() or path.resolve() != path:
                    continue
                module = import_module(f"rebot_agent.tools.{group}.{name}.provider")
                provider = module.provider
                if not isinstance(provider, Provider):
                    raise TypeError(f"Invalid provider in {path}")
                if provider.enabled(self.context):
                    self.providers.append(provider)

    def register_all(self) -> None:
        self.unavailable.clear()
        pending = {}
        identifiers = set()
        for p in self.providers:
            if not p.canonical_id or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", p.tool_name):
                raise ValueError(f"Invalid provider identifiers {p}")
            for key in {p.canonical_id, p.tool_name}:
                if key in identifiers or self.context.registry.get(key):
                    raise ValueError(f"Duplicate capability ID or name: {key}")
                identifiers.add(key)
            pending[p.canonical_id] = p

        aliases = {p.tool_name: p.canonical_id for p in self.providers}
        try:
            while pending:
                for key, p in list(pending.items()):
                    missing = [
                        dep
                        for dep in p.requires
                        if not ((entry := self.context.registry.get(dep)) and entry.spec.enabled)
                    ]
                    if any(aliases.get(dep, dep) in pending for dep in missing):
                        continue
                    if missing:
                        self.unavailable[key] = f"Missing dependencies: {missing}"
                    else:
                        self.lifecycle.activate(p)
                    del pending[key]
                    break
                else:
                    for key in pending:
                        self.unavailable[key] = f"Dependency cycle involving {sorted(pending)}"
                    break
            for key, reason in self.unavailable.items():
                logger.warning("Skipping %s: %s", key, reason)
        except Exception:
            self.lifecycle.close()
            raise


def extensions(kind: str):
    """Agent-only hooks come from trusted provider siblings, never from remote metadata."""
    for path in sorted(_ROOT.glob(f"*/*/{kind}.py")):
        group, package = path.parent.parts[-2:]
        if (
            group in {"builtin", "simulation"}
            and package.isidentifier()
            and path.resolve() == path
            and path.with_name("provider.py").is_file()
        ):
            yield import_module(f"rebot_agent.tools.{group}.{package}.{kind}")

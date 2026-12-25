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
        self._dynamically_disabled: set[str] = set()

    def discover(self) -> None:
        self.providers.clear()
        for path in sorted((_ROOT / "builtin").glob("*/provider.py")):
            name = path.parent.name
            if not name.isidentifier() or path.resolve() != path:
                continue
            module = import_module(f"rebot_agent.tools.builtin.{name}.provider")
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

    def sync_dynamic_providers(self) -> dict[str, list[str]]:
        """Hot-register newly enabled builtin providers and toggle dynamic enablement at runtime.

        Called after runtime topology preset switches or camera modality changes so tools whose
        `provider.enabled(ctx)` predicate flips (e.g. `grasp_rgbd`, `place_rgbd`, `grasp_wrist_rgb`)
        become immediately callable without restarting the server. Never overrides manual user
        toggles on unrelated tools.
        """
        activated: list[str] = []
        enabled_tools: list[str] = []
        disabled_tools: list[str] = []
        discovered: list[Provider] = []
        for path in sorted((_ROOT / "builtin").glob("*/provider.py")):
            name = path.parent.name
            if not name.isidentifier() or path.resolve() != path:
                continue
            module = import_module(f"rebot_agent.tools.builtin.{name}.provider")
            provider = module.provider
            if isinstance(provider, Provider):
                discovered.append(provider)

        for p in discovered:
            should_enable = bool(p.enabled(self.context))
            entry = self.context.registry.get(p.canonical_id) or self.context.registry.get(p.tool_name)
            if should_enable:
                if entry is None:
                    missing = [
                        dep
                        for dep in p.requires
                        if not ((dep_e := self.context.registry.get(dep)) and dep_e.spec.enabled)
                    ]
                    if not missing:
                        self.lifecycle.activate(p)
                        self.providers.append(p)
                        self._dynamically_disabled.discard(p.canonical_id)
                        activated.append(p.tool_name)
                elif p.canonical_id in self._dynamically_disabled and not entry.spec.enabled:
                    self.context.registry.set_enabled(entry.spec.name, True)
                    self._dynamically_disabled.discard(p.canonical_id)
                    enabled_tools.append(entry.spec.name)
            elif entry is not None and entry.spec.enabled:
                self.context.registry.set_enabled(entry.spec.name, False)
                self._dynamically_disabled.add(p.canonical_id)
                disabled_tools.append(entry.spec.name)
        return {
            "activated": activated,
            "enabled": enabled_tools,
            "disabled": disabled_tools,
        }


def extensions(kind: str):
    """Agent-only hooks come from trusted provider siblings, never from remote metadata."""
    for path in sorted((_ROOT / "builtin").glob(f"*/{kind}.py")):
        package = path.parent.name
        if (
            package.isidentifier()
            and path.resolve() == path
            and path.with_name("provider.py").is_file()
        ):
            yield import_module(f"rebot_agent.tools.builtin.{package}.{kind}")

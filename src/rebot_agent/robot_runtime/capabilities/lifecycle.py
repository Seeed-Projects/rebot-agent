"""Release provider resources in reverse dependency order, including on startup failure."""

from contextlib import ExitStack

from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.provider import Provider


class Lifecycle:
    def __init__(self, context: CapabilityContext):
        self.context = context
        self._resources = ExitStack()

    def activate(self, provider: Provider) -> None:
        if provider.close:
            self._resources.callback(provider.close, self.context)
        provider.register(self.context)
        entry = self.context.registry.get(provider.canonical_id)
        if not entry or (entry.spec.name, entry.spec.canonical_id) != (
            provider.tool_name,
            provider.canonical_id,
        ):
            raise ValueError(f"Provider registration mismatch for {provider.canonical_id}")

    def close(self) -> None:
        self._resources.close()

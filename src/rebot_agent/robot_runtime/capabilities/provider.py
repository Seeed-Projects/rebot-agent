"""One trusted provider owns exactly one public tool."""

from collections.abc import Callable
from dataclasses import dataclass

from rebot_agent.robot_runtime.capabilities.context import CapabilityContext


@dataclass(frozen=True)
class Provider:
    canonical_id: str
    tool_name: str
    register: Callable[[CapabilityContext], None]
    requires: tuple[str, ...] = ()
    enabled: Callable[[CapabilityContext], bool] = lambda ctx: True
    close: Callable[[CapabilityContext], None] | None = None

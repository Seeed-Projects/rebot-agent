"""Dependencies available to trusted, in-tree providers only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


@dataclass(frozen=True)
class CapabilityContext:
    runtime: RobotRuntime

    @property
    def registry(self):
        return self.runtime.tool_registry

    @property
    def simulation(self) -> bool:
        return self.runtime.robot.is_simulation

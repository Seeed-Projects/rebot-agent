from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import WaitForSkill


def register(ctx: CapabilityContext) -> None:
    rt = ctx.runtime
    rt.skills.register(WaitForSkill())


provider = Provider("timing.wait", "wait_for", register)

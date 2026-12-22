from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import PlaceObjectSkill


def register(ctx: CapabilityContext) -> None:
    rt = ctx.runtime
    rt.skills.register(PlaceObjectSkill())


provider = Provider("sim.place_object", "place_object", register)

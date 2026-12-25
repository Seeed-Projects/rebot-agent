from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import PlaceAtTargetSkill


def register(ctx: CapabilityContext) -> None:
    rt = ctx.runtime
    rt.skills.register(PlaceAtTargetSkill(landmarks=rt.landmarks))


provider = Provider(
    "manipulation.place_at_target",
    "place_at_target",
    register,
)

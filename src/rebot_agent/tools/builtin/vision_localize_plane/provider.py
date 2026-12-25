from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register as register_tool


def register(ctx: CapabilityContext) -> None:
    register_tool(ctx.runtime, ctx.registry)


provider = Provider(
    "runtime.vision_localize_plane",
    "vision_localize_plane",
    register,
)

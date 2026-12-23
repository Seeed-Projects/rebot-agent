from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register

provider = Provider(
    "runtime.vision_localize_3d",
    "vision_localize_3d",
    lambda ctx: register(ctx.runtime, ctx.registry),
)

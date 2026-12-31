from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register

provider = Provider(
    "runtime.vision_triangulate_rgb",
    "vision_triangulate_rgb",
    lambda ctx: register(ctx.runtime, ctx.registry),
)

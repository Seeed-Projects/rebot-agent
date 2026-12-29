from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register

provider = Provider(
    "runtime.vision_localize_rgbd",
    "vision_localize_rgbd",
    lambda ctx: register(ctx.runtime, ctx.registry),
)

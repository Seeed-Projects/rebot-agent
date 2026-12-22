from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register

provider = Provider(
    "runtime.vision_segment", "vision_segment", lambda ctx: register(ctx.runtime, ctx.registry)
)

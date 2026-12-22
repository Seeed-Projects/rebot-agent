from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register

provider = Provider(
    "runtime.tracking_control", "tracking_control", lambda ctx: register(ctx.runtime, ctx.registry)
)

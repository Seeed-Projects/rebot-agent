from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register

provider = Provider(
    "runtime.landmark_manage", "landmark_manage", lambda ctx: register(ctx.runtime, ctx.registry)
)

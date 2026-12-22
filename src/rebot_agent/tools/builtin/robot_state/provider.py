from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register

provider = Provider("runtime.robot_state", "robot_state", lambda ctx: register(ctx.runtime, ctx.registry))

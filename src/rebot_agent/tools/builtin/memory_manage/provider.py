from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register

provider = Provider("runtime.memory_manage", "memory_manage", lambda ctx: register(ctx.runtime, ctx.registry))

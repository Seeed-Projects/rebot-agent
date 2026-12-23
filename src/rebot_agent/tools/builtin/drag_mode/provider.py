from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register

provider = Provider("runtime.drag_mode", "drag_mode", lambda ctx: register(ctx.runtime, ctx.registry))

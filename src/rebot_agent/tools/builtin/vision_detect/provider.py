from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register

provider = Provider("runtime.vision_detect", "vision_detect", lambda ctx: register(ctx.runtime, ctx.registry))

from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register

provider = Provider("runtime.teach_skill", "teach_skill", lambda ctx: register(ctx.runtime, ctx.registry))

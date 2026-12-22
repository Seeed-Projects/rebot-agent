from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register

provider = Provider("runtime.skill_manage", "skill_manage", lambda ctx: register(ctx.runtime, ctx.registry))

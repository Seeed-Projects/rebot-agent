from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register

provider = Provider("runtime.plan_execute", "plan_execute", lambda ctx: register(ctx.runtime, ctx.registry))

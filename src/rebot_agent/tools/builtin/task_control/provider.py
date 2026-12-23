from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register

provider = Provider("runtime.task_control", "task_control", lambda ctx: register(ctx.runtime, ctx.registry))

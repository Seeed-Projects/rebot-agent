from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import register

provider = Provider(
    "runtime.camera_capture", "camera_capture", lambda ctx: register(ctx.runtime, ctx.registry)
)

from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.provider import Provider
from rebot_agent.robot_runtime.tools.models import ToolSpec

from .tool import Input, Output, handle


def register(ctx: CapabilityContext) -> None:
    spec = ToolSpec(
        name="{name}",
        canonical_id="runtime.{name}",
        title="{name}",
        description="Return a greeting without moving the robot.",
        output_schema=Output.model_json_schema(),
        trigger_keywords=["{name}"],
        guidance="Call {name} with an optional greeting.",
    )
    ctx.registry.register_native(spec, handle, input_model=Input, overwrite=False)


provider = Provider("runtime.{name}", "{name}", register)

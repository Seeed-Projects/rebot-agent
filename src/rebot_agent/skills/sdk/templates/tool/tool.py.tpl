from typing import Any

from pydantic import BaseModel, Field

from rebot_agent.robot_runtime.lease import CallerContext
from rebot_agent.robot_runtime.tools.models import ToolCallResult


class Input(BaseModel):
    greeting: str = Field(default="Hello", max_length=80)


class Output(BaseModel):
    message: str


async def handle(args: dict[str, Any], caller: CallerContext) -> ToolCallResult:
    output = Output(message=args["greeting"])
    return ToolCallResult(ok=True, message=output.message, data=output.model_dump())

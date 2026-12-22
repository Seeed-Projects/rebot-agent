from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import ArmControlSkill


def register(ctx: CapabilityContext) -> None:
    rt = ctx.runtime
    rt.skills.register(ArmControlSkill(landmark_manager=rt.landmarks))


provider = Provider("arm.control", "arm_control", register)

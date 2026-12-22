from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import RgbdGraspSkill


def register(ctx: CapabilityContext) -> None:
    rt = ctx.runtime
    rt.skills.register(
        RgbdGraspSkill(
            rt.calibration,
            rt.config.grasp.rgbd,
            rt.grasp_backends,
            detector=rt.object_detector,
        )
    )


provider = Provider(
    "manipulation.grasp_rgbd",
    "grasp_rgbd",
    register,
    enabled=lambda ctx: not ctx.simulation and ctx.runtime.config.grasp.is_rgbd_enabled(),
)

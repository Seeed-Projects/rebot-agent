from rebot_agent.manipulation.student6d import Student6DGraspRunner
from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import PickObjectSkill


def register(ctx: CapabilityContext) -> None:
    rt = ctx.runtime
    rt.grasp_backends.register(Student6DGraspRunner(rt.config, root_dir=rt.root_dir))
    rt.skills.register(
        PickObjectSkill(
            rt.calibration,
            rt.config.grasp,
            rt.grasp_backends,
            detector=rt.object_detector,
            vision_verifier=rt._vision_verifier,
        )
    )


provider = Provider(
    "manipulation.pick_object",
    "pick_object",
    register,
    enabled=lambda ctx: not ctx.simulation and ctx.runtime.config.grasp.enabled,
)

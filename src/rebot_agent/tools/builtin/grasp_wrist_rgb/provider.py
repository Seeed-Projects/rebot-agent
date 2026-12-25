from rebot_agent.manipulation.student6d import Student6DGraspRunner
from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import WristRgbGraspSkill


def register(ctx: CapabilityContext) -> None:
    rt = ctx.runtime
    rt.grasp_backends.register(Student6DGraspRunner(rt.config, root_dir=rt.root_dir))
    rt.skills.register(
        WristRgbGraspSkill(
            rt.calibration,
            rt.config.grasp,
            rt.grasp_backends,
            detector=rt.object_detector,
            vision_verifier=rt._vision_verifier,
            cameras=rt.cameras,
        )
    )


provider = Provider(
    "manipulation.grasp_wrist_rgb",
    "grasp_wrist_rgb",
    register,
    enabled=lambda ctx: ctx.runtime.config.grasp.is_wrist_rgb_enabled(),
)

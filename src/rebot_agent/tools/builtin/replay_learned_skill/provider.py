from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import LearnedTrajectoryReplaySkill


def register(ctx: CapabilityContext) -> None:
    rt = ctx.runtime
    rt.skills.register(
        LearnedTrajectoryReplaySkill(
            rt.skill_manager,
            calibration=rt.calibration,
            model_name=rt.config.hardware.model_name,
            detector=rt.object_detector,
            vision_verifier=rt._vision_verifier,
            default_hfov_deg=rt.config.vision.default_hfov_deg,
            allow_nominal_urdf_fallback=rt.config.vision.allow_nominal_urdf_fallback,
        )
    )


provider = Provider("learned.replay", "replay_learned_skill", register)

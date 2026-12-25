from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import NanoTrackSkill


def register(ctx: CapabilityContext) -> None:
    rt = ctx.runtime
    rt.skills.register(
        NanoTrackSkill(
            rt.calibration,
            rt.config.hardware.model_name,
            models_dir=rt.vision_models_dir,
            detector=rt.object_detector,
            session=rt.tracking_session,
            default_hfov_deg=rt.config.vision.default_hfov_deg,
            allow_nominal_urdf_fallback=rt.config.vision.allow_nominal_urdf_fallback,
            cameras=rt.cameras,
        )
    )


provider = Provider("tracking.nanotrack", "track_visual_target", register)

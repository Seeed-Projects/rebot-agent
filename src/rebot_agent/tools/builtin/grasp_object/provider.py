from rebot_agent.manipulation import CalibratedRgbGraspBackend, Rgbd3DGraspBackend
from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import GraspObjectSkill


def register(ctx: CapabilityContext) -> None:
    rt = ctx.runtime
    rgbd_cfg = rt.config.grasp.rgbd
    rt.grasp_backends.register(
        Rgbd3DGraspBackend(
            rgbd_cfg,
            detector=rt.object_detector,
            segmenter=rt.segmenter,
        ),
        overwrite=True,
    )
    rt.grasp_backends.register(
        CalibratedRgbGraspBackend(
            rt.config.grasp,
            detector=rt.object_detector,
            segmenter=rt.segmenter,
            cameras=rt.cameras,
            calibration_service=rt.calibration,
        ),
        overwrite=True,
    )
    rt.skills.register(
        GraspObjectSkill(
            rt.calibration,
            rt.config.grasp,
            rt.grasp_backends,
            camera_source_resolver=lambda: rt.depth_cameras.get_source(rgbd_cfg.camera_peripheral_id),
            detector=rt.object_detector,
            vision_verifier=rt._vision_verifier,
            cameras=rt.cameras,
        )
    )


provider = Provider(
    "manipulation.grasp_object",
    "grasp_object",
    register,
    enabled=lambda ctx: (
        ctx.runtime.config.grasp.is_rgbd_enabled()
        or ctx.runtime.config.grasp.is_wrist_rgb_enabled()
    ),
)

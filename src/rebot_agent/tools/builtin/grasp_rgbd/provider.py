from rebot_agent.manipulation import Rgbd3DGraspBackend
from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import RgbdGraspSkill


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
    rt.skills.register(
        RgbdGraspSkill(
            rt.calibration,
            rgbd_cfg,
            rt.grasp_backends,
            camera_source_resolver=lambda: rt.depth_cameras.get_source(rgbd_cfg.camera_peripheral_id),
            detector=rt.object_detector,
            cameras=rt.cameras,
        )
    )


provider = Provider(
    "manipulation.grasp_rgbd",
    "grasp_rgbd",
    register,
    enabled=lambda ctx: ctx.runtime.config.grasp.is_rgbd_enabled(),
)

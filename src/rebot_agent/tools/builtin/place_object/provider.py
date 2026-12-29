from rebot_agent.manipulation import Rgbd3DPlaceBackend
from rebot_agent.robot_runtime.capabilities.context import CapabilityContext
from rebot_agent.robot_runtime.capabilities.provider import Provider

from .tool import PlaceObjectSkill


def register(ctx: CapabilityContext) -> None:
    rt = ctx.runtime
    rgbd_cfg = rt.config.grasp.rgbd
    rt.grasp_backends.register(
        Rgbd3DPlaceBackend(
            rgbd_cfg,
            detector=rt.object_detector,
            segmenter=rt.segmenter,
        ),
        overwrite=True,
    )
    rt.skills.register(
        PlaceObjectSkill(
            rt.calibration,
            rt.config.grasp,
            rt.grasp_backends,
            camera_source_resolver=lambda: rt.depth_cameras.get_source(rgbd_cfg.camera_peripheral_id),
            detector=rt.object_detector,
            landmarks=rt.landmarks,
            cameras=rt.cameras,
        )
    )


provider = Provider(
    "manipulation.place_object",
    "place_object",
    register,
)

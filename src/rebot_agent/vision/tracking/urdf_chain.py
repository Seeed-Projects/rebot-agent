"""Backwards-compatible re-export of URDFKinematicChain from `rebot_agent.vision.kinematics`."""

from rebot_agent.vision.kinematics import (
    JointSpec,
    URDFKinematicChain,
    axis_angle_transform,
    make_transform,
    rpy_to_matrix,
)

__all__ = [
    "JointSpec",
    "URDFKinematicChain",
    "axis_angle_transform",
    "make_transform",
    "rpy_to_matrix",
]

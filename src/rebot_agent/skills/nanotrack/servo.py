"""Frame-rate three-channel IBVS adapted from camera_holder/control/ibvs.py."""

import math

import numpy as np

from .urdf_chain import URDFKinematicChain


def deadband(value: float, threshold: float) -> float:
    return math.copysign(max(0.0, abs(value) - threshold), value)


def joint_step(
    chain: URDFKinematicChain,
    q: np.ndarray,
    rect: tuple[int, int, int, int],
    reference_height: int,
    intrinsics: tuple[float, float, float, float],
    dt: float,
    keep_scale: bool,
) -> np.ndarray:
    x, y, width, height = rect
    fx, fy, cx, cy = intrinsics
    yaw = math.atan((x + width / 2 - cx) / fx)
    pitch = math.atan((y + height / 2 - cy) / fy)
    scale = math.log(height / reference_height)
    twist = np.array(
        [
            -0.45 * deadband(scale, 0.04) if keep_scale else 0.0,
            -0.9 * deadband(pitch, math.radians(1)),
            0.9 * deadband(yaw, math.radians(1)),
        ]
    )
    jacobian = chain.task_jacobian(q)
    velocity = chain.dls_solve(jacobian, twist, lam=0.1)
    # Preserve the solved direction while bounding angular speed and the per-frame displacement.
    velocity /= max(1.0, float(np.max(np.abs(velocity))) / 0.25)
    target = q.copy()
    target[: len(velocity)] += velocity * min(dt, 0.08)
    return target

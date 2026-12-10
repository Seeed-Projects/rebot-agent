"""Simulation-only 3D pick-and-place skills (registered ONLY when `robot.is_simulation` is True)."""

from rebot_agent.skills.simulation.pick_place import (
    LocateObjectInput,
    LocateObjectOutput,
    LocateObjectSkill,
    PickObjectInput,
    PickObjectOutput,
    PickObjectSkill,
    PlaceObjectInput,
    PlaceObjectOutput,
    PlaceObjectSkill,
)

__all__ = [
    "LocateObjectInput",
    "LocateObjectOutput",
    "LocateObjectSkill",
    "PickObjectInput",
    "PickObjectOutput",
    "PickObjectSkill",
    "PlaceObjectInput",
    "PlaceObjectOutput",
    "PlaceObjectSkill",
]

"""Built-in production/hybrid robotic skills organized cleanly by domain.

- `arm.py`: `ArmControlSkill` (`arm.control` -> MCP `arm_control`)
- `gripper.py`: `GripperControlSkill` (`gripper.control` -> MCP `gripper_control`)
- `interaction.py`: `InteractionControlSkill` (`interaction.control` -> MCP `interaction_control`)
- `vision.py`: `VisionInspectSkill` (`vision.inspect` -> MCP `vision_inspect`)
- `tracking/`: `NanoTrackSkill` (`tracking.visual_target` -> MCP `track_visual_target`)
"""

from rebot_agent.skills.builtin.arm import ArmControlInput, ArmControlOutput, ArmControlSkill
from rebot_agent.skills.builtin.gripper import (
    GripperControlInput,
    GripperControlOutput,
    GripperControlSkill,
)
from rebot_agent.skills.builtin.interaction import (
    InteractionControlInput,
    InteractionControlOutput,
    InteractionControlSkill,
)
from rebot_agent.skills.builtin.tracking.skill import NanoTrackSkill, TrackInput, TrackOutput
from rebot_agent.skills.builtin.vision import (
    VisionInspectInput,
    VisionInspectOutput,
    VisionInspectSkill,
)

__all__ = [
    "ArmControlInput",
    "ArmControlOutput",
    "ArmControlSkill",
    "GripperControlInput",
    "GripperControlOutput",
    "GripperControlSkill",
    "InteractionControlInput",
    "InteractionControlOutput",
    "InteractionControlSkill",
    "NanoTrackSkill",
    "TrackInput",
    "TrackOutput",
    "VisionInspectInput",
    "VisionInspectOutput",
    "VisionInspectSkill",
]

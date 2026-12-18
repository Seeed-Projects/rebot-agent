"""Core built-in robotic primitive skills (`src/rebot_agent/skills/builtin/`).

Architecture boundary ("Core Primitives + Self-Contained Vertical Skill Packages"):
- Core primitives live here and are registered directly by `RobotRuntime`:
  - `arm.py`: `ArmControlSkill` (`arm.control` -> MCP `arm_control`)
  - `gripper.py`: `GripperControlSkill` (`gripper.control` -> MCP `gripper_control`)
  - `interaction.py`: `InteractionControlSkill` (`interaction.control` -> MCP `interaction_control`, ReSpeaker DoA)
  - `vision.py`: `VisionInspectSkill` (`vision.inspect` -> MCP `vision_inspect`)
  - `tracking/`: `NanoTrackSkill` (`tracking.nanotrack` -> MCP `track_visual_target`)
- Self-contained vertical skill packages (e.g. `skills/builtin/b601-emotion/` containing
  `SKILL.md` + `entry_point` + `skill.py` + `motions/`) are auto-discovered, AST-audited,
  and registered by `SkillManager`.
"""

from rebot_agent.skills.builtin.arm import ArmControlInput, ArmControlOutput, ArmControlSkill
from rebot_agent.skills.builtin.grasp import PickObjectInput, PickObjectOutput, PickObjectSkill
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
from rebot_agent.skills.builtin.learned_replay import (
    LearnedReplayInput,
    LearnedReplayOutput,
    LearnedTrajectoryReplaySkill,
)
from rebot_agent.skills.builtin.timing import WaitForInput, WaitForOutput, WaitForSkill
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
    "LearnedReplayInput",
    "LearnedReplayOutput",
    "LearnedTrajectoryReplaySkill",
    "NanoTrackSkill",
    "PickObjectInput",
    "PickObjectOutput",
    "PickObjectSkill",
    "TrackInput",
    "TrackOutput",
    "VisionInspectInput",
    "VisionInspectOutput",
    "VisionInspectSkill",
    "WaitForInput",
    "WaitForOutput",
    "WaitForSkill",
]

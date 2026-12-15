"""Kinesthetic teaching, segmentation, and Demo-to-Skill compilation subsystem."""

from rebot_agent.robot_runtime.teaching.codec import (
    TRAJ_ENCODING,
    compute_replay_frame_dt,
    decode_trajectory_frames,
    encode_trajectory_frames,
    resample_segment_uniform,
    smooth_endpoint_preserving,
)
from rebot_agent.robot_runtime.teaching.compiler import (
    DemoToSkillCompiler,
    build_trigger_phrases,
    slugify_skill_name,
)
from rebot_agent.robot_runtime.teaching.manager import TeachSessionManager
from rebot_agent.robot_runtime.teaching.models import (
    CompiledLearnedSkill,
    KeyframeAnchor,
    LearnedSegment,
    LearnedTrajectoryV1,
    TeachEvent,
    TeachSampleFrame,
    TeachSessionSnapshot,
    TeachSessionState,
)
from rebot_agent.robot_runtime.teaching.segmenter import DemoSegmenter

__all__ = [
    "CompiledLearnedSkill",
    "DemoSegmenter",
    "DemoToSkillCompiler",
    "KeyframeAnchor",
    "LearnedSegment",
    "LearnedTrajectoryV1",
    "TRAJ_ENCODING",
    "TeachEvent",
    "TeachSampleFrame",
    "TeachSessionManager",
    "TeachSessionSnapshot",
    "TeachSessionState",
    "build_trigger_phrases",
    "compute_replay_frame_dt",
    "decode_trajectory_frames",
    "encode_trajectory_frames",
    "resample_segment_uniform",
    "slugify_skill_name",
    "smooth_endpoint_preserving",
]

"""Kinesthetic teaching, segmentation, and Demo-to-Skill compilation subsystem."""

from rebot_agent.robot_runtime.teaching.anchor_extractor import (
    RollingCameraFrame,
    VisualAnchorExtractor,
)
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
    render_learned_skill_markdown,
    render_learned_workflow,
    slugify_skill_name,
)
from rebot_agent.robot_runtime.teaching.manager import TeachSessionManager
from rebot_agent.robot_runtime.teaching.models import (
    AnchorAlignmentReport,
    CompiledLearnedSkill,
    KeyframeAnchor,
    LearnedSegment,
    LearnedTrajectoryV1,
    PostVerifySpec,
    RefinementRecord,
    TeachEvent,
    TeachSampleFrame,
    TeachSessionSnapshot,
    TeachSessionState,
    TrajectoryOptimizationReport,
    VerificationReport,
    VisualAnchorSpec,
)
from rebot_agent.robot_runtime.teaching.optimizer import SkillOptimizer
from rebot_agent.robot_runtime.teaching.segmenter import DemoSegmenter

__all__ = [
    "AnchorAlignmentReport",
    "CompiledLearnedSkill",
    "DemoSegmenter",
    "DemoToSkillCompiler",
    "KeyframeAnchor",
    "LearnedSegment",
    "LearnedTrajectoryV1",
    "PostVerifySpec",
    "RefinementRecord",
    "RollingCameraFrame",
    "SkillOptimizer",
    "TRAJ_ENCODING",
    "TeachEvent",
    "TeachSampleFrame",
    "TeachSessionManager",
    "TeachSessionSnapshot",
    "TeachSessionState",
    "TrajectoryOptimizationReport",
    "VerificationReport",
    "VisualAnchorExtractor",
    "VisualAnchorSpec",
    "build_trigger_phrases",
    "compute_replay_frame_dt",
    "decode_trajectory_frames",
    "encode_trajectory_frames",
    "render_learned_skill_markdown",
    "render_learned_workflow",
    "resample_segment_uniform",
    "slugify_skill_name",
    "smooth_endpoint_preserving",
]

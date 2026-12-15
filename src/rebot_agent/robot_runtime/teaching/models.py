"""Pydantic data models for kinesthetic teaching sessions, segmented trajectories, and keyframes."""

from __future__ import annotations

import time
import uuid
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class TeachSessionState(StrEnum):
    IDLE = "IDLE"
    RECORDING = "RECORDING"
    PAUSED = "PAUSED"
    COMPILING = "COMPILING"
    FAILED = "FAILED"


class TeachSampleFrame(BaseModel):
    """Single live robot telemetry sample captured during kinesthetic drag-teaching."""

    t_sec: float  # Relative monotonic seconds since recording started
    joints_rad: list[float]
    ee_pose_xyz: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    ee_pose_rpy: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    gripper_open_ratio: float = 1.0
    gripper_holding: bool = False
    joint_torques_nm: list[float] = Field(default_factory=list)


class TeachEvent(BaseModel):
    """Discrete semantic or actuation event logged on the teaching timeline."""

    t_sec: float
    kind: Literal["gripper", "annotation", "explicit_wait", "keyframe", "pause", "resume"]
    label: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


class KeyframeAnchor(BaseModel):
    """Visual + kinematic snapshot captured at key moments (foundation for L2 visual anchoring & L3 VLA)."""

    keyframe_id: str
    t_sec: float
    trigger: str  # start | gripper_close | gripper_open | annotation | explicit_wait | post_dwell | end
    image_rel_path: str = ""  # e.g. keyframes/kf_001_start.jpg (empty if camera unavailable)
    label: str = ""
    joints_rad: list[float] = Field(default_factory=list)
    ee_pose_base_link: dict[str, float] = Field(default_factory=dict)
    gripper_open_ratio: float = 1.0
    calibration_version: str | None = None
    # Reserved for L2 visual anchoring / relative offset adaptation
    visual_anchor: dict[str, Any] | None = None


class LearnedSegment(BaseModel):
    """Semantic executable segment produced by DemoSegmenter."""

    segment_id: str
    kind: Literal["motion", "gripper", "wait"]
    title: str
    # Motion segment fields
    frame_start: int | None = None
    frame_end: int | None = None
    max_joint_vel_rad_s: float = 0.0
    # Gripper segment fields
    gripper_action: Literal["open", "close", "half", "set"] | None = None
    target_open_ratio: float | None = None
    expect_holding: bool = False
    # Wait / dwell segment fields
    duration_sec: float = 0.0
    param_name: str | None = None  # e.g. "wait_1_sec" (overridable via replay params)
    # Shared provenance
    annotation: str = ""
    keyframe_ids: list[str] = Field(default_factory=list)


class LearnedTrajectoryV1(BaseModel):
    """Serialized trajectory asset stored in `data/skills/learned/<slug>/trajectory.json`."""

    schema_version: str = "1.0"
    skill_name: str
    display_title: str
    goal: str
    recorded_at_wall: float = Field(default_factory=time.time)
    recorded_mode: Literal["hardware", "simulation"] = "simulation"
    recorded_adapter: str = "mock_b601_desktop"
    arm_build: Literal["dm", "rs", "sim"] = "sim"
    dof: int = 6
    calibration_version: str | None = None
    fps: float = 30.0
    total_duration_sec: float = 0.0
    start_joints_rad: list[float] = Field(default_factory=list)
    end_joints_rad: list[float] = Field(default_factory=list)
    start_gripper_open_ratio: float = 1.0
    has_gripper_actions: bool = False
    wait_parameters: dict[str, float] = Field(default_factory=dict)
    segments: list[LearnedSegment] = Field(default_factory=list)
    frames_encoded: dict[str, Any] = Field(default_factory=dict)
    keyframes: list[KeyframeAnchor] = Field(default_factory=list)
    safety_check: dict[str, Any] = Field(default_factory=dict)


class TeachSessionSnapshot(BaseModel):
    """Compact live state snapshot exposed to Context Builder, MCP, Web UI, and CLI."""

    active: bool = False
    session_id: str | None = None
    state: TeachSessionState = TeachSessionState.IDLE
    goal: str = ""
    suggested_name: str = ""
    elapsed_sec: float = 0.0
    sample_count: int = 0
    events_count: int = 0
    keyframes_count: int = 0
    gripper_open_ratio: float = 1.0
    gripper_compliant: bool = False
    arm_control_mode: str = ""
    gravity_comp_active: bool = False
    last_event: str = ""
    recent_annotations: list[str] = Field(default_factory=list)
    last_saved_skill: dict[str, Any] | None = None
    error: str = ""


class CompiledLearnedSkill(BaseModel):
    """Result returned by DemoToSkillCompiler after saving a learned skill to disk."""

    skill_name: str
    display_title: str
    description: str
    trigger_phrases: list[str] = Field(default_factory=list)
    skill_dir: str
    recorded_mode: Literal["hardware", "simulation"]
    segment_count: int
    motion_segments: int
    gripper_segments: int
    wait_segments: int
    wait_parameters: dict[str, float] = Field(default_factory=dict)
    keyframes_saved: int = 0
    total_duration_sec: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    episode_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    episode_archive_path: str | None = None

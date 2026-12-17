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
    kind: Literal[
        "gripper",
        "annotation",
        "explicit_wait",
        "keyframe",
        "visual_anchor",
        "landmark_mark",
        "tool_block_start",
        "tool_block_end",
        "tool_step",
        "pause",
        "resume",
    ]
    label: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


class VisualAnchorSpec(BaseModel):
    """L2 foreground-isolated visual anchor bound to one or more local interaction segments."""

    anchor_id: str
    keyframe_id: str = ""
    role: Literal["manual", "pre_approach", "pre_grasp", "post_verify"] = "pre_approach"
    target_segment_ids: list[str] = Field(default_factory=list)
    alignment_strategy: Literal[
        "auto",
        "detector_masked_ibvs",
        "feature_ibvs",
        "template_ibvs",
        "disabled",
    ] = "auto"
    target_query: str = ""
    target_label: str = ""
    ref_bbox_norm: tuple[float, float, float, float] | None = None
    ref_fg_polygon_norm: list[tuple[float, float]] = Field(default_factory=list)
    ref_hsv_hist: list[float] = Field(default_factory=list)
    ref_image_rel_path: str = ""
    ref_joints_rad: list[float] = Field(default_factory=list)
    ref_ee_pose_base_link: dict[str, float] = Field(default_factory=dict)
    nominal_depth_m: float = Field(default=0.22, ge=0.05, le=1.20)
    anchor_quality: Literal["high", "medium", "low"] = "medium"
    feature_count: int = 0
    max_correction_xy_m: float = Field(default=0.15, ge=0.01, le=0.30)
    max_correction_z_m: float = Field(default=0.08, ge=0.01, le=0.20)
    max_correction_yaw_deg: float = Field(default=25.0, ge=0.0, le=60.0)
    convergence_px: float = Field(default=8.0, ge=1.0, le=40.0)
    on_align_failure: Literal["abort", "fallback_l1"] = "abort"
    verify_prompt: str = ""


class PostVerifySpec(BaseModel):
    """Closed-loop post-action physical verification contract (Hard Invariant #3)."""

    enabled: bool = True
    check_gripper_holding: bool = False
    expected_open_ratio: float | None = None
    ref_post_image_rel_path: str = ""
    verify_prompt: str = ""


class RefinementRecord(BaseModel):
    """Audit entry for reversible post-teaching optimization, offset refinement, or segment re-teach."""

    revision_id: str = Field(default_factory=lambda: f"rev_{uuid.uuid4().hex[:8]}")
    applied_at_wall: float = Field(default_factory=time.time)
    op_kind: Literal["refine", "optimize", "re_teach_segment", "delete_segment", "rollback"] = "refine"
    summary: str = ""
    patch: dict[str, Any] = Field(default_factory=dict)
    backup_rel_path: str = ""


class AnchorAlignmentReport(BaseModel):
    """Structured telemetry emitted for each visual anchor alignment run during replay."""

    anchor_id: str
    segment_id: str = ""
    ok: bool
    skipped: bool = False
    fallback_used: bool = False
    method: str = ""
    geometry_source: str = ""
    iterations: int = 0
    final_error_px: float = 0.0
    confidence: float = 0.0
    ee_delta_xyz_m: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    ee_delta_yaw_deg: float = 0.0
    duration_sec: float = 0.0
    message: str = ""


class VerificationReport(BaseModel):
    """Structured post-action sensory verification report (never substituted by SkillReceipt)."""

    segment_id: str
    ok: bool
    mode: str = "proprioceptive"
    gripper_checked: bool = False
    gripper_passed: bool = True
    visual_checked: bool = False
    visual_passed: bool = True
    vlm_checked: bool = False
    vlm_passed: bool = True
    measured_open_ratio: float | None = None
    is_holding_detected: bool | None = None
    confidence: float = 1.0
    observation: str = ""


class TrajectoryOptimizationReport(BaseModel):
    """Before/after quantitative summary for learned trajectory cleanup & smoothing."""

    skill_name: str
    mode: str
    revision_id: str
    segments_optimized: list[str] = Field(default_factory=list)
    waits_removed: int = 0
    frames_before: int = 0
    frames_after: int = 0
    path_length_before_rad: float = 0.0
    path_length_after_rad: float = 0.0
    path_reduction_pct: float = 0.0
    peak_accel_before_rad_s2: float = 0.0
    peak_accel_after_rad_s2: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    message: str = ""


class KeyframeAnchor(BaseModel):
    """Visual + kinematic snapshot captured at key moments (foundation for L2 visual anchoring & L3 VLA)."""

    keyframe_id: str
    t_sec: float
    trigger: str  # start | visual_anchor | pre_approach | gripper_close | gripper_open | annotation | explicit_wait | post_dwell | end
    image_rel_path: str = ""  # e.g. keyframes/kf_001_start.jpg (empty if camera unavailable)
    label: str = ""
    joints_rad: list[float] = Field(default_factory=list)
    ee_pose_base_link: dict[str, float] = Field(default_factory=dict)
    gripper_open_ratio: float = 1.0
    calibration_version: str | None = None
    # L2 visual anchoring metadata (kept as dict for schema v1.0 backwards compatibility)
    visual_anchor: dict[str, Any] | None = None

    def parsed_visual_anchor(self) -> VisualAnchorSpec | None:
        if not self.visual_anchor:
            return None
        try:
            return VisualAnchorSpec.model_validate(self.visual_anchor)
        except Exception:
            return None


class LearnedSegment(BaseModel):
    """Semantic executable segment produced by DemoSegmenter."""

    segment_id: str
    kind: Literal["motion", "gripper", "wait", "tool_call", "landmark_move"]
    title: str
    segment_role: Literal["transit", "interaction", "gripper", "wait", "tool_call", "landmark"] = "transit"
    # Motion segment fields
    frame_start: int | None = None
    frame_end: int | None = None
    max_joint_vel_rad_s: float = 0.0
    speed_scale_override: float | None = Field(default=None, ge=0.1, le=1.0)
    # Gripper segment fields
    gripper_action: Literal["open", "close", "half", "set"] | None = None
    target_open_ratio: float | None = None
    grip_force: Literal["soft", "normal", "firm"] | None = None
    max_torque_nm: float | None = Field(default=None, ge=0.15, le=2.20)
    expect_holding: bool = False
    # Wait / dwell segment fields
    duration_sec: float = 0.0
    param_name: str | None = None  # e.g. "wait_1_sec" (overridable via replay params)
    # Hybrid Tool call segment fields (Mode-2 placeholder replacement / explicit tool step)
    tool_name: str | None = None
    tool_params: dict[str, Any] = Field(default_factory=dict)
    param_bindings: dict[str, str] = Field(default_factory=dict)
    preserve_gripper_state: bool = True
    # Waypoint / skill-scoped spatial landmark move fields
    landmark_id: str | None = None
    landmark_name: str | None = None
    landmark_phase: Literal["approach_then_target", "target", "approach", "retract"] = "approach_then_target"
    # L2 visual anchoring, persistent verbal offset & post-action verification
    anchor_id: str | None = None
    cartesian_bias_m: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    yaw_bias_deg: float = 0.0
    verify_spec: PostVerifySpec | None = None
    # Shared provenance
    annotation: str = ""
    keyframe_ids: list[str] = Field(default_factory=list)


class LearnedTrajectoryV1(BaseModel):
    """Serialized trajectory asset stored in `data/skills/learned/<slug>/trajectory.json`."""

    schema_version: str = "1.1"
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
    # L2 selective visual alignment, post-action verification & optimization history
    teach_mode: Literal["auto", "trajectory", "waypoint"] = "auto"
    visual_alignment_mode: Literal["auto", "required", "off"] = "auto"
    verify_mode: Literal["auto", "proprioceptive", "vlm", "off"] = "auto"
    default_speed_scale: float | None = Field(default=None, ge=0.1, le=1.0)
    refinement_history: list[RefinementRecord] = Field(default_factory=list)

    def visual_anchors(self) -> list[VisualAnchorSpec]:
        """Return all valid parsed VisualAnchorSpecs attached to keyframes."""
        out: list[VisualAnchorSpec] = []
        for kf in self.keyframes:
            spec = kf.parsed_visual_anchor()
            if spec is not None:
                out.append(spec)
        return out

    def visual_anchor_map(self) -> dict[str, VisualAnchorSpec]:
        return {spec.anchor_id: spec for spec in self.visual_anchors()}


class TeachSessionSnapshot(BaseModel):
    """Compact live state snapshot exposed to Context Builder, MCP, Web UI, and CLI."""

    active: bool = False
    session_id: str | None = None
    state: TeachSessionState = TeachSessionState.IDLE
    mode: Literal["new_skill", "re_teach_segment"] = "new_skill"
    teach_mode: Literal["auto", "trajectory", "waypoint"] = "auto"
    target_skill_name: str | None = None
    target_segment_id: str | None = None
    goal: str = ""
    suggested_name: str = ""
    elapsed_sec: float = 0.0
    sample_count: int = 0
    events_count: int = 0
    keyframes_count: int = 0
    anchors_count: int = 0
    landmarks_count: int = 0
    tool_steps_count: int = 0
    active_tool_block: dict[str, Any] | None = None
    has_staged_approach: bool = False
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
    tool_call_segments: int = 0
    landmark_segments: int = 0
    landmarks_saved: int = 0
    workflow_steps_count: int = 1
    compiled_style: Literal["l1_trajectory", "hybrid_trajectory_tools", "hybrid_waypoint_tools"] = "l1_trajectory"
    pending_tools: list[str] = Field(default_factory=list)
    wait_parameters: dict[str, float] = Field(default_factory=dict)
    keyframes_saved: int = 0
    visual_anchors_count: int = 0
    visual_alignment_mode: str = "off"
    total_duration_sec: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    episode_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    episode_archive_path: str | None = None

"""Layered YAML + environment configuration models for rebot-agent."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class SystemConfig(BaseModel):
    name: str = "rebot-agent-desktop"
    mode: str = "simulation"  # simulation | hardware
    target_platform: str = "pc_mock"
    host: str = "0.0.0.0"
    port: int = 8000
    data_dir: str = "data"
    sqlite_path: str = "data/rebot_agent.db"
    log_level: str = "INFO"


class Layer1SafetyRecord(BaseModel):
    verified: bool = False
    estop_wiring: str = "UNVERIFIED"
    sto_verified: bool = False
    driver_torque_protection_verified: bool = False
    mechanical_limits_verified: bool = False
    tested_stop_time_ms: float | None = None
    tested_stop_distance_mm: float | None = None
    notes: str = ""


class ArmLimitsConfig(BaseModel):
    dof: int = 6
    max_reach_m: float = 0.767
    recommended_reach_m: float = 0.55
    rated_payload_kg: float = 1.5
    repeatability_mm: float = 0.2
    joint_min_rad: list[float] = Field(
        default_factory=lambda: [-2.96, -1.75, -2.62, -2.96, -2.09, -3.14]
    )
    joint_max_rad: list[float] = Field(
        default_factory=lambda: [2.96, 1.75, 2.62, 2.96, 2.09, 3.14]
    )
    max_joint_velocity_rad_s: float = 1.8
    max_ee_speed_m_s: float = 0.45
    max_joint_torque_nm: float = 12.0


class SettlingConfig(BaseModel):
    velocity_threshold_rad_s: float = 0.02
    hold_duration_sec: float = 0.08
    confirm_timeout_sec: float = 1.5


class PeripheralConfig(BaseModel):
    """Declarative hardware attachment entry describing actual robot peripherals."""

    peripheral_id: str
    kind: str = "custom"  # arm | gripper | camera | mic_array | obstacle_sensor | force_sensor | end_effector | custom
    label: str = ""
    installed: bool = True
    safety_critical: bool = False
    capabilities: list[str] = Field(default_factory=list)
    sensor_id: str | None = None
    driver: str = ""
    auto_probe: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


def default_hardware_peripherals() -> list[PeripheralConfig]:
    """Default desktop simulation peripheral inventory (backwards-compatible full kit)."""
    return [
        PeripheralConfig(
            peripheral_id="arm",
            kind="arm",
            label="6-DOF 机械臂本体",
            installed=True,
            safety_critical=True,
            capabilities=["arm", "arm_motion"],
            sensor_id="arm_controller",
            driver="b601_arm",
        ),
        PeripheralConfig(
            peripheral_id="gripper",
            kind="gripper",
            label="并行夹爪",
            installed=True,
            safety_critical=False,
            capabilities=["gripper"],
            driver="b601_gripper",
        ),
        PeripheralConfig(
            peripheral_id="camera",
            kind="camera",
            label="RGB / 深度摄像头",
            installed=True,
            safety_critical=True,
            capabilities=["camera", "rgb_camera", "depth_camera", "wrist_camera", "fixed_camera"],
            sensor_id="rgbd_camera",
            driver="usb_camera",
            auto_probe=True,
        ),
        PeripheralConfig(
            peripheral_id="obstacle_sensor",
            kind="obstacle_sensor",
            label="近场避障传感器",
            installed=True,
            safety_critical=True,
            capabilities=["obstacle_sensor"],
            sensor_id="obstacle_sensor",
            driver="tof_obstacle",
        ),
        PeripheralConfig(
            peripheral_id="mic_array",
            kind="mic_array",
            label="ReSpeaker 麦阵 (DoA)",
            installed=True,
            safety_critical=False,
            capabilities=["mic_array", "mic_array_doa"],
            driver="respeaker_xvf3800",
            auto_probe=True,
        ),
        PeripheralConfig(
            peripheral_id="force_sensor",
            kind="force_sensor",
            label="末端六维力矩传感器",
            installed=False,
            safety_critical=False,
            capabilities=["force_sensor"],
            driver="optional_ft_sensor",
        ),
    ]


class HardwareConfig(BaseModel):
    adapter: str = "mock"
    model_name: str = "Seeed-reBot-Arm-B601-DM"
    driver_version: str = "mock-sim-1.0"
    transport: dict[str, Any] = Field(default_factory=dict)
    simulation_only_unless_layer1_verified: bool = True
    layer1_safety_record: Layer1SafetyRecord = Field(default_factory=Layer1SafetyRecord)
    arm_limits: ArmLimitsConfig = Field(default_factory=ArmLimitsConfig)
    settling: SettlingConfig = Field(default_factory=SettlingConfig)
    peripherals: list[PeripheralConfig] = Field(default_factory=default_hardware_peripherals)


class CalibrationConfig(BaseModel):
    camera_to_base_version: str = "desk-cam-calib-v1.0"
    camera_frame: str = "camera_color_optical_frame"
    base_frame: str = "base_link"
    translation_m: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation_rpy_rad: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    valid: bool = True
    hand_eye_mode: str = ""  # "" | "eye_in_hand" | "eye_to_hand"
    hand_eye_matrix_4x4: list[list[float]] | None = None
    allow_nominal_extrinsics: bool = False
    nominal_hand_eye_xyz_m: list[float] | None = None
    nominal_hand_eye_rpy_rad: list[float] | None = None
    nominal_hand_eye_matrix_4x4: list[list[float]] | None = None
    per_camera: dict[str, dict[str, Any]] = Field(default_factory=dict)
    joint_zero_offsets_rad: list[float] = Field(default_factory=list)
    tcp_offset_xyz_rpy: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


class SafetyConfig(BaseModel):
    monitor_hz: float = 60.0
    watchdog_timeout_sec: float = 2.0
    sensor_ttl_sec: float = 1.5
    obstacle_warning_distance_m: float = 0.30
    obstacle_stop_distance_m: float = 0.15
    human_min_distance_m: float = 0.22
    warning_speed_scale: float = 0.30
    collision_torque_threshold_nm: float = 10.5
    collision_torque_thresholds_nm: list[float] | None = None
    collision_torque_debounce_ticks: int = 1
    high_risk_payload_kg: float = 0.8
    require_confirmation_for_fragile: bool = True


class WorldConfig(BaseModel):
    object_ttl_sec: float = 8.0
    arm_ttl_sec: float = 1.0
    obstacle_ttl_sec: float = 1.0
    human_ttl_sec: float = 2.0


class ModelProviderConfig(BaseModel):
    provider_id: str
    name: str
    vendor: str = ""  # openai | anthropic | gemini | deepseek | dashscope | siliconflow | zhipu | volcengine | ollama | custom_openai
    kind: str = "mock"  # mock | openai_compat | anthropic
    base_url: str = ""
    api_key_ref: str = ""
    model_name: str = ""
    capabilities: list[str] = Field(default_factory=list)
    is_local: bool = True
    priority: int = 10
    timeout_sec: float = 10.0
    max_retries: int = 1
    enabled: bool = True
    extra_params: dict[str, Any] = Field(default_factory=dict)


class ModelsConfig(BaseModel):
    default_timeout_sec: float = 15.0
    circuit_breaker_failures: int = 3
    circuit_breaker_cooldown_sec: float = 30.0
    providers: list[ModelProviderConfig] = Field(default_factory=list)
    routing: dict[str, list[str]] = Field(default_factory=dict)


class VoiceConfig(BaseModel):
    vad_provider: str = "silero_vad"  # silero_vad (Silero VAD v6 ONNX) | energy_vad | mock_vad
    vad_threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    vad_neg_threshold: float | None = Field(default=None, ge=0.01, le=0.95)
    vad_model_path: str = ""
    vad_auto_download: bool = True
    vad_rms_threshold: float = 450.0
    vad_silence_sec: float = 0.65
    wake_word_provider: str = "mock_wake"  # mock_wake | openwakeword | sherpa_kws | livekit_kws
    wake_words: list[str] = Field(default_factory=lambda: ["小臂", "rebot", "你好机械臂"])
    wake_word_models: list[str] = Field(default_factory=lambda: ["hey_jarvis"])
    wake_word_threshold: float = Field(default=0.5, ge=0.05, le=0.99)
    wake_word_cooldown_sec: float = Field(default=2.0, ge=0.2, le=30.0)
    wake_word_session_timeout_sec: float = Field(default=10.0, ge=2.0, le=60.0)
    wake_word_models_dir: str = ""
    wake_word_auto_download: bool = True
    wake_word_reply_enabled: bool = True
    wake_word_reply_text: str = "我在，请说。"
    wake_word_enabled: bool = False
    sherpa_kws_keywords: list[str] = Field(
        default_factory=lambda: ["你好MOSS", "Hello MOSS", "Hey MOSS", "嗨MOSS"]
    )
    sherpa_kws_keywords_file: str = ""
    sherpa_kws_model_dir: str = ""
    sherpa_kws_score: float = Field(default=1.8, ge=0.1, le=10.0)
    sherpa_kws_threshold: float = Field(default=0.22, ge=0.01, le=0.99)
    sherpa_kws_use_int8: bool = True
    livekit_kws_models: list[str] = Field(default_factory=list)
    livekit_kws_models_dir: str = ""
    livekit_kws_threshold: float = Field(default=0.30, ge=0.01, le=0.99)
    livekit_kws_model_thresholds: dict[str, float] = Field(default_factory=dict)
    livekit_kws_num_threads: int = Field(default=1, ge=1, le=8)
    doa_enabled: bool = True
    doa_provider: str = "respeaker_usb"  # respeaker_usb | ipdnet2_onnx (auto-enabled in audio_input_channel='6ch')
    doa_onnx_model_path: str = ""
    doa_mse_threshold: float | None = Field(default=None, ge=0.02, le=0.95)
    doa_flip_sign: bool = False
    doa_onnx_num_threads: int = Field(default=2, ge=1, le=8)
    doa_barge_in_enabled: bool = True
    doa_barge_in_frames: int = Field(default=3, ge=1, le=10)
    doa_barge_in_window_frames: int = Field(default=5, ge=1, le=12)
    doa_barge_in_mse_threshold: float = Field(default=0.18, ge=0.02, le=0.50)
    doa_barge_in_max_spread_deg: float = Field(default=35.0, ge=5.0, le=180.0)
    doa_barge_in_min_kws_rms: float = Field(default=80.0, ge=0.0, le=5000.0)
    doa_barge_in_grace_sec: float = Field(default=0.40, ge=0.0, le=3.0)
    doa_usb_vid: int = 0x2886
    doa_usb_pid: int | None = None
    doa_poll_interval_sec: float = Field(default=0.25, ge=0.05, le=5.0)
    doa_angle_offset_deg: float = Field(default=0.0, ge=-360.0, le=360.0)
    stt_vendor: str = "mock"
    stt_provider: str = "mock_stt"
    stt_model: str = "whisper-1"
    tts_vendor: str = "mock"
    tts_provider: str = "mock_tts"
    tts_model: str = "tts-1"
    tts_voice: str = "zh-CN-XiaoxiaoNeural"
    barge_in_enabled: bool = True
    barge_in_mode: str = "speech"  # speech (360-deg DOA/VAD speech barge-in) | wake_word (wake-word-only barge-in during TTS)
    soft_stop_keywords: list[str] = Field(
        default_factory=lambda: ["停", "停止", "别动", "停下", "stop", "cancel"]
    )
    language: str = "zh-CN"
    remote_stt_base_url: str = ""
    remote_tts_base_url: str = ""
    stt_api_key_ref: str = "VOICE_STT_API_KEY"
    tts_api_key_ref: str = "VOICE_TTS_API_KEY"
    audio_input_device: str = "auto"
    audio_input_channel: str = "mono"  # mono | left | right | dual | 6ch (6ch: CH3..6->IPDnet2 DOA + D&S->KWS + MVDR+PEM->VAD/STT)
    audio_6ch_speech_source: str = "mvdr_pem"  # mvdr_pem (S9c: MVDR+PEM+linear AGC+retro 4ch) | mvdr | ds (legacy D&S+tanh) | ch1 (XVF3800 8,0)
    audio_6ch_speech_gain: float = Field(default=4.5, ge=0.5, le=12.0)
    audio_6ch_speech_hpf_hz: float = Field(default=90.0, ge=0.0, le=400.0)
    audio_6ch_pem_floor: float = Field(default=0.28, ge=0.05, le=1.0)
    audio_6ch_retro_preroll_ms: int = Field(default=450, ge=0, le=1000)
    audio_output_device: str = "auto"
    hardware_playback_enabled: bool = True
    playback_volume_percent: int = Field(default=100, ge=0, le=100)
    task_step_announce_enabled: bool = True
    task_result_announce_enabled: bool = True
    save_stt_audio_enabled: bool = False
    save_stt_audio_dir: str = "data/stt_recordings"

    @field_validator("vad_silence_sec", mode="before")
    @classmethod
    def _clamp_vad_silence_sec(cls, value: Any) -> float:
        if value is None:
            return 0.65
        return max(0.3, min(3.0, float(value)))

    @field_validator("vad_threshold", mode="before")
    @classmethod
    def _clamp_vad_threshold(cls, value: Any) -> float:
        if value is None:
            return 0.5
        return max(0.05, min(0.95, float(value)))

    @property
    def effective_vad_neg_threshold(self) -> float:
        if self.vad_neg_threshold is not None:
            return max(0.01, min(float(self.vad_threshold), float(self.vad_neg_threshold)))
        return max(0.01, round(float(self.vad_threshold) - 0.15, 4))

    @property
    def active_stt_key_ref(self) -> str:
        return "VOLCENGINE_STT_API_KEY" if self.stt_provider == "volcengine_stt" else self.stt_api_key_ref

    @property
    def active_tts_key_ref(self) -> str:
        return "VOLCENGINE_TTS_API_KEY" if self.tts_provider == "volcengine_tts" else self.tts_api_key_ref


class BoundingBox3D(BaseModel):
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    def contains(self, x: float, y: float, z: float) -> bool:
        return (
            self.x_min <= x <= self.x_max
            and self.y_min <= y <= self.y_max
            and self.z_min <= z <= self.z_max
        )


class KeepOutZone(BoundingBox3D):
    zone_id: str
    label: str


class DeskZone(BaseModel):
    label: str
    center: list[float]
    bounds: BoundingBox3D


class DeskSurfaceConfig(BaseModel):
    width_m: float = Field(default=1.20, ge=0.40, le=3.00)  # Left-to-right physical desk width
    depth_m: float = Field(default=0.75, ge=0.35, le=2.00)  # Front-to-back physical desk depth


class ArmBasePlacement(BaseModel):
    desk_x_m: float = Field(default=0.60, ge=0.0, le=3.00)  # Distance from desk left edge
    desk_y_m: float = Field(default=0.08, ge=0.0, le=2.00)  # Distance from desk front edge


class WorkspaceConfig(BaseModel):
    frame_id: str = "base_link"
    unit: str = "m"
    desk_surface: DeskSurfaceConfig = Field(default_factory=DeskSurfaceConfig)
    arm_base: ArmBasePlacement = Field(default_factory=ArmBasePlacement)
    safe_workspace_bounds: BoundingBox3D = Field(
        default_factory=lambda: BoundingBox3D(
            x_min=0.12, x_max=0.58, y_min=-0.42, y_max=0.42, z_min=0.02, z_max=0.55
        )
    )
    keep_out_zones: list[KeepOutZone] = Field(default_factory=list)
    desk_zones: dict[str, DeskZone] = Field(default_factory=dict)


class SkillsConfig(BaseModel):
    installed_dir: str = "data/installed_skills"
    library_dirs: list[str] = Field(
        default_factory=lambda: ["skills/builtin", "data/skills/custom", "data/skills/learned"]
    )
    allow_upload_install: bool = True
    allow_remote_install: bool = True
    max_package_size_mb: float = 10.0
    registry_url: str = "examples/skill_hub/index.json"  # 可配置为 http(s)://skill-hub.example.com/index.json
    registry_publish_url: str = ""  # 预留远端上传地址，如 https://skill-hub.example.com/api/v1/skills/publish
    registry_api_key_ref: str = "SKILL_REGISTRY_TOKEN"


class HarnessProfileConfig(BaseModel):
    enabled: bool = True
    model: str = ""  # Empty: PydanticAI uses ModelRouter primary; Claude/Codex use CLI default
    cli_path: str = ""  # Optional override path for claude / codex binary
    api_key_ref: str = ""  # Optional SecretStore key reference (never plaintext)
    endpoint: str = ""  # Optional remote External Agent Bridge URL
    timeout_sec: float = 60.0
    extra_args: list[str] = Field(default_factory=list)


class AgentConfig(BaseModel):
    active_harness: str = "pydantic_ai"  # pydantic_ai | claude_code | codex | external_mcp
    dual_loop_enabled: bool = True  # Layer 1 foreground chat/orchestrator + Layer 2 execution subagent
    foreground_model: str = ""  # Empty: auto-select ModelRouter chat/intent_fast primary
    foreground_max_steps: int = Field(default=4, ge=1, le=20)
    foreground_timeout_sec: float = Field(default=20.0, ge=5.0, le=120.0)
    subagent_default_max_steps: int = Field(default=20, ge=1, le=60)
    subagent_default_timeout_sec: float = Field(default=120.0, ge=10.0, le=600.0)
    prefer_plan_for_multi_step: bool = True
    local_fast_stop_enabled: bool = True
    wakeup_on_replan: bool = True
    wakeup_on_task_failure: bool = False
    max_history_turns: int = 12
    sandbox_dir: str = "data/agent_sandboxes"
    gateway_host: str = "127.0.0.1"
    gateway_port: int = 8002
    harnesses: dict[str, HarnessProfileConfig] = Field(
        default_factory=lambda: {
            "pydantic_ai": HarnessProfileConfig(enabled=True),
            "claude_code": HarnessProfileConfig(enabled=True, cli_path="claude"),
            "codex": HarnessProfileConfig(enabled=True, cli_path="codex"),
            "external_mcp": HarnessProfileConfig(enabled=True),
        }
    )


class McpServerConfig(BaseModel):
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8001
    mount_path: str = "/mcp"
    allow_external_clients: bool = True
    default_external_scope: str = "standard"  # read_only | standard | full_motion
    token_store_file: str = "data/mcp_tokens.yaml"
    tool_visibility_policy: str = "hide_not_installed"  # hide_not_installed | show_all | hide_all_unavailable


class ContextConfig(BaseModel):
    max_history_turns: int = 10
    include_disabled_tools: bool = False
    include_safety_sim_tools: bool = False
    max_recent_tasks: int = 5
    max_recent_receipts: int = 8
    system_prompt_override: str = ""


class MemoryConfig(BaseModel):
    enabled: bool = True
    file_path: str = "memory/MEMORY.md"  # Relative to system.data_dir unless absolute
    max_prompt_lines: int = Field(default=120, ge=10, le=500)
    max_prompt_chars: int = Field(default=3600, ge=400, le=20000)
    max_entries: int = Field(default=200, ge=20, le=2000)
    auto_inject_into_context: bool = True


class VisionConfig(BaseModel):
    """Configuration for offline/edge object & face detection, FastSAM segmentation, NanoTrack, and IBVS visual servoing."""

    models_dir: str = "data/models"
    default_hfov_deg: float = Field(default=78.0, ge=30.0, le=140.0)
    yolo_conf_thresh: float = Field(default=0.30, ge=0.05, le=0.95)
    yolo_iou_thresh: float = Field(default=0.45, ge=0.10, le=0.90)
    face_conf_thresh: float = Field(default=0.65, ge=0.10, le=0.99)
    fastsam_model_path: str = ""
    fastsam_auto_download: bool = True
    fastsam_imgsz: int = Field(default=1024, ge=320, le=1536)
    fastsam_conf_thresh: float = Field(default=0.40, ge=0.05, le=0.95)
    fastsam_iou_thresh: float = Field(default=0.70, ge=0.10, le=0.95)
    fastsam_max_masks: int = Field(default=20, ge=1, le=50)
    fastsam_min_area_ratio: float = Field(default=0.002, ge=0.0, le=0.50)
    nanotrack_score_thresh: float = Field(default=0.60, ge=0.10, le=0.95)
    nanotrack_appearance_thresh: float = Field(default=0.55, ge=0.0, le=0.90)
    default_tracking_speed_scale: float = Field(default=0.30, ge=0.05, le=1.0)
    lost_timeout_sec: float = Field(default=8.0, ge=1.0, le=60.0)
    allow_nominal_urdf_fallback: bool = True


class TeachingConfig(BaseModel):
    """Configuration for kinesthetic drag-teaching, L2 visual anchoring, optimization, and skill compilation."""

    enabled: bool = True
    sample_hz: float = Field(default=25.0, ge=5.0, le=50.0)
    replay_fps: float = Field(default=30.0, ge=10.0, le=50.0)
    max_duration_sec: float = Field(default=180.0, ge=10.0, le=600.0)
    dwell_min_sec: float = Field(default=1.5, ge=0.4, le=30.0)
    dwell_vel_threshold_rad_s: float = Field(default=0.04, ge=0.005, le=0.25)
    min_motion_delta_rad: float = Field(default=0.025, ge=0.005, le=0.2)
    capture_keyframes: bool = True
    max_keyframes: int = Field(default=16, ge=2, le=64)
    default_replay_speed_scale: float = Field(default=0.65, ge=0.1, le=1.0)
    park_before_teach: bool = True
    keep_voice_awake_during_teach: bool = True
    archive_raw_episode: bool = False  # Reserved for L3 LeRobot/RLDS imitation-learning episode export
    # L2 Visual Anchoring, Trajectory Cleanup & Closed-Loop Verification
    rolling_camera_hz: float = Field(default=2.0, ge=0.5, le=5.0)
    rolling_camera_window_sec: float = Field(default=8.0, ge=2.0, le=20.0)
    auto_extract_pre_approach_anchors: bool = True
    auto_clean_transit_jitter: bool = True
    visual_alignment_enabled: bool = True
    visual_align_max_xy_m: float = Field(default=0.15, ge=0.02, le=0.30)
    visual_align_max_z_m: float = Field(default=0.08, ge=0.02, le=0.20)
    visual_align_max_yaw_deg: float = Field(default=25.0, ge=0.0, le=60.0)
    visual_align_max_iters: int = Field(default=18, ge=3, le=40)
    visual_align_timeout_sec: float = Field(default=8.0, ge=1.0, le=30.0)
    visual_align_convergence_px: float = Field(default=8.0, ge=1.0, le=40.0)
    visual_align_on_failure: Literal["abort", "fallback_l1"] = "abort"
    post_verify_mode: Literal["auto", "proprioceptive", "vlm", "off"] = "auto"
    vlm_enrich_keyframes: bool = True


class RgbdGraspConfig(BaseModel):
    """Configuration for RGB-D depth-based 3D grasping & placement (wrist, global, and dual RGB-D)."""

    enabled: bool = False
    backend: str = "rgbd_3d"
    place_backend: str = "rgbd_place_3d"
    camera_peripheral_id: str = "desk_rgbd_camera"
    mount_mode: Literal["eye_in_hand", "eye_to_hand", "auto"] = "eye_to_hand"
    preferred_mount: Literal["auto", "eye_to_hand", "eye_in_hand"] = "auto"
    dual_rgbd_wrist_refine: bool = True
    require_calibration: bool = True
    min_depth_m: float = Field(default=0.15, ge=0.05, le=1.0)
    max_depth_m: float = Field(default=1.50, ge=0.30, le=5.0)
    approach_offset_z_m: float = Field(default=0.08, ge=0.02, le=0.25)
    default_speed_scale: float = Field(default=0.45, ge=0.05, le=1.0)
    default_grip_force: Literal["soft", "normal", "firm"] = "normal"
    default_lift_height_m: float = Field(default=0.12, ge=0.02, le=0.25)
    default_release_clearance_m: float = Field(default=0.008, ge=0.0, le=0.05)
    default_retract_height_m: float = Field(default=0.10, ge=0.02, le=0.25)
    default_timeout_sec: float = Field(default=30.0, ge=5.0, le=120.0)
    max_telemetry_age_ms: float = Field(default=150.0, ge=20.0, le=1000.0)
    post_verify_mode: Literal["proprioception", "proprioception_plus_vision"] = "proprioception"
    refine_at_approach: bool = True
    refine_max_xy_m: float = Field(default=0.035, ge=0.005, le=0.10)
    refine_max_z_m: float = Field(default=0.025, ge=0.005, le=0.10)
    obs_preset_eye_in_hand: str = "look_desk"
    obs_preset_eye_to_hand: str = "home"
    floor_z_m: float = Field(default=0.005, ge=0.0, le=0.20)
    max_jaw_opening_mm: float = Field(default=80.0, ge=25.0, le=120.0)

    def required_hardware(self) -> list[str]:
        if self.mount_mode == "auto":
            caps = ["arm", "gripper", "depth_camera"]
            if self.require_calibration:
                caps.append("depth_camera_calibrated")
            return caps
        mount_cap = "wrist_camera" if self.mount_mode == "eye_in_hand" else "fixed_camera"
        depth_mount_cap = (
            "wrist_depth_camera" if self.mount_mode == "eye_in_hand" else "fixed_depth_camera"
        )
        caps = ["arm", "gripper", mount_cap, "depth_camera", depth_mount_cap]
        if self.require_calibration:
            caps.append(
                "eye_in_hand_calibrated"
                if self.mount_mode == "eye_in_hand"
                else "eye_to_hand_calibrated"
            )
            caps.append("depth_camera_calibrated")
        return caps


class GraspConfig(BaseModel):
    enabled: bool = False
    wrist_rgb_enabled: bool | None = None
    preferred_strategy: str = "auto"  # "auto" | skill name | canonical_id | tool_name
    strategy_priority: list[str] = Field(
        default_factory=lambda: [
            "manipulation.grasp_rgbd",
            "manipulation.grasp_wrist_rgb",
        ]
    )
    rgbd: RgbdGraspConfig = Field(default_factory=RgbdGraspConfig)
    backend: str = "student6d"
    inference_backend: Literal["auto", "rknn", "onnx"] = "auto"
    auto_download: bool = False
    models_dir: str = ""
    model_repo: str = "mjq2020/reBot-arm"
    model_release_tag: str = "models-v0.1.0"
    model_variant: Literal["student6d_clutter"] = "student6d_clutter"
    tracker_variant: Literal["fastsam", "mobilesam", "none"] = "fastsam"
    download_mirror_url: str = ""
    download_timeout_sec: float = Field(default=300.0, ge=10.0, le=3600.0)
    model_dir: str = ""
    tracker_dir: str = ""
    tracker_backend: str = "auto"
    trackers_root: str = ""
    profile_path: str = ""
    urdf_path: str = ""
    z_cal_file: str = ""
    floor_z_m: float | None = Field(
        default=None, ge=0.0, allow_inf_nan=False, strict=True,
        description="B601-DM 名义抓取配置的工具最低点高度（base_link，米）。留空沿用工作区 z_min。",
    )
    hfov_deg: float = Field(default=60.0, ge=38.0, le=86.0)
    crop_zoom: float = Field(default=1.0, ge=1.0, le=4.0)
    crop_y_bias: float = Field(default=0.0, ge=-1.0, le=1.0)
    rotate_180: bool = False
    move_speed: float = Field(default=0.22, ge=0.05, le=0.55)
    default_speed_scale: float = Field(default=0.5, ge=0.05, le=1.0)
    default_grip_force: Literal["soft", "normal", "firm"] = "normal"
    trip_torque_nm: float = Field(default=0.28, ge=0.10, le=2.20)
    hold_min_torque_ratio: float = Field(default=0.25, ge=0.05, le=1.0)
    min_object_width_m: float = Field(default=0.0048, ge=0.0, le=0.04)
    max_jaw_opening_mm: float = Field(default=80.0, ge=25.0, le=80.0)
    jaw_close_speed: float = Field(default=2.0, ge=0.2, le=4.0)
    auto_jaw_width: bool = True
    auto_jaw_yaw: bool = True
    reach_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    enable_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    max_reproj_jump_px: float = Field(default=48.0, ge=1.0, le=160.0)
    max_lost_steps: int = Field(default=15, ge=0, le=60)
    max_reproj_jumps: int = Field(default=3, ge=1, le=20)
    default_lift_height_m: float = Field(default=0.14, ge=0.02, le=0.25)
    pinch_confirm_ticks: int = Field(default=2, ge=1, le=20)
    hold_confirm_ticks: int = Field(default=5, ge=1, le=30)
    slip_confirm_ticks: int = Field(default=3, ge=1, le=20)
    empty_close_confirm_ticks: int = Field(default=10, ge=2, le=50)
    max_hold_opening_drop_m: float = Field(default=0.002, ge=0.0005, le=0.02)
    stalled_timeout_sec: float = Field(default=3.0, ge=0.5, le=30.0)
    default_timeout_sec: float = Field(default=25.0, ge=3.0, le=120.0)
    max_frame_age_sec: float = Field(default=0.35, ge=0.05, le=2.0)
    max_telemetry_age_ms: float = Field(default=150.0, ge=20.0, le=1000.0)
    sync_tracker: bool = False
    skip_policy_self_test: bool = False
    trace_dir: str = ""
    post_verify_mode: Literal["proprioception", "proprioception_plus_vision"] = "proprioception"
    dry_run_steps: int = Field(default=5, ge=1, le=100)

    @field_validator("model_repo", "model_release_tag")
    @classmethod
    def validate_release_field(cls, value: str, info) -> str:
        pattern = r"[\w.-]+/[\w.-]+" if info.field_name == "model_repo" else r"[\w.+-]+"
        if not re.fullmatch(pattern, value) or ".." in value or "." in value.split("/"):
            raise ValueError(f"Invalid {info.field_name}")
        return value

    def is_wrist_rgb_enabled(self) -> bool:
        return self.enabled if self.wrist_rgb_enabled is None else self.wrist_rgb_enabled

    def is_rgbd_enabled(self) -> bool:
        return self.rgbd.enabled


class AppConfig(BaseModel):
    grasp: GraspConfig = Field(default_factory=GraspConfig)
    system: SystemConfig = Field(default_factory=SystemConfig)
    workspace_config: str = "configs/workspace_desk.yaml"
    workspace: WorkspaceConfig = Field(default_factory=WorkspaceConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    world: WorldConfig = Field(default_factory=WorldConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    mcp: McpServerConfig = Field(default_factory=McpServerConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    teaching: TeachingConfig = Field(default_factory=TeachingConfig)


def _load_yaml_with_extends(path: Path, root_dir: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}
    extends = raw.pop("extends", None)
    if extends:
        parent_path = Path(extends)
        if not parent_path.is_absolute():
            parent_path = root_dir / parent_path
        base = _load_yaml_with_extends(parent_path, root_dir)
        return _deep_merge(base, raw)
    return raw


def load_config(config_path: str | Path | None = None, root_dir: str | Path | None = None) -> AppConfig:
    """Load AppConfig from YAML with optional `extends` and workspace file."""
    base_dir = Path(root_dir) if root_dir is not None else Path.cwd()
    env_path = os.getenv("REBOT_CONFIG_PATH")
    target = Path(config_path or env_path or "configs/default.yaml")
    if not target.is_absolute():
        target = base_dir / target

    raw = _load_yaml_with_extends(target, base_dir)
    ws_rel = raw.get("workspace_config", "configs/workspace_desk.yaml")
    ws_path = Path(ws_rel)
    if not ws_path.is_absolute():
        ws_path = base_dir / ws_path
    if ws_path.exists():
        with ws_path.open("r", encoding="utf-8") as fh:
            raw["workspace"] = yaml.safe_load(fh) or {}

    return AppConfig.model_validate(raw)

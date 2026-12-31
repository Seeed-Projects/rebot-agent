"""FastAPI application providing REST APIs, WebSocket telemetry/audio streams,
SQLite persistence, secret redaction, and production static frontend hosting.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rebot_agent.api.storage import SqliteRepository
from rebot_agent.api.ws_hub import WebSocketHub
from rebot_agent.calibration.camera import list_usb_video_devices
from rebot_agent.calibration.models import (
    ArucoDictionaryName,
    CalibrationCaptureRequest,
    CameraMode,
    EyeToHandBoardOrientation,
    HandEyeMode,
)
from rebot_agent.core.config import (
    ArmBasePlacement,
    BoundingBox3D,
    DeskSurfaceConfig,
    DeskZone,
    KeepOutZone,
    ModelProviderConfig,
    WorkspaceConfig,
)
from rebot_agent.core.event_bus import Event
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.hardware.mock_robot import MockRobotAdapter
from rebot_agent.models.presets import LLM_VENDOR_PRESETS, STT_VENDOR_PRESETS, TTS_VENDOR_PRESETS
from rebot_agent.robot_runtime.lease import CallerContext, LeaseScope
from rebot_agent.robot_runtime.services.captures import resolve_captures_dir
from rebot_agent.voice.audio_io import list_audio_devices
from rebot_agent.voice.livekit_kws import (
    LiveKitKwsWakeWordProvider,
    delete_livekit_kws_model,
    list_livekit_kws_models,
    save_livekit_kws_model,
)
from rebot_agent.voice.providers import pcm16_rms
from rebot_agent.voice.sherpa_kws import (
    SherpaKwsWakeWordProvider,
    download_sherpa_kws_model,
    sherpa_kws_status,
)
from rebot_agent.voice.silero_vad import download_silero_vad_model
from rebot_agent.voice.wakeword import (
    OpenWakeWordProvider,
    delete_custom_wakeword_model,
    download_openwakeword_models,
    list_openwakeword_models,
    save_custom_wakeword_model,
)

logger = logging.getLogger("rebot_agent.api")


# --- Request DTOs ---


class ProviderUpsertBody(BaseModel):
    provider_id: str
    name: str
    vendor: str = ""
    kind: str = "openai_compat"
    base_url: str = ""
    api_key_ref: str = ""
    api_key: str | None = Field(default=None, description="仅写入，后端加密存储，绝不明文回传")
    model_name: str = ""
    capabilities: list[str] = Field(default_factory=lambda: ["chat", "planning"])
    is_local: bool = False
    priority: int = 10
    timeout_sec: float = 15.0
    max_retries: int = 1
    enabled: bool = True
    extra_params: dict[str, Any] = Field(default_factory=dict)
    promote_to_routing: bool = False


class RoutingUpdateBody(BaseModel):
    routing: dict[str, list[str]]


class NetworkModeBody(BaseModel):
    online: bool


class VoiceConfigUpdateBody(BaseModel):
    vad_provider: str | None = None
    vad_threshold: float | None = Field(default=None, ge=0.05, le=0.95)
    vad_neg_threshold: float | None = Field(default=None, ge=0.01, le=0.95)
    vad_model_path: str | None = None
    vad_auto_download: bool | None = None
    vad_rms_threshold: float | None = None
    vad_silence_sec: float | None = Field(default=None, ge=0.3, le=3.0)
    wake_word_provider: str | None = None
    wake_words: list[str] | None = None
    wake_word_models: list[str] | None = None
    wake_word_threshold: float | None = Field(default=None, ge=0.05, le=0.99)
    wake_word_cooldown_sec: float | None = Field(default=None, ge=0.2, le=30.0)
    wake_word_session_timeout_sec: float | None = Field(default=None, ge=2.0, le=60.0)
    wake_word_models_dir: str | None = None
    wake_word_auto_download: bool | None = None
    wake_word_reply_enabled: bool | None = None
    wake_word_reply_text: str | None = None
    wake_word_enabled: bool | None = None
    sherpa_kws_keywords: list[str] | None = None
    sherpa_kws_keywords_file: str | None = None
    sherpa_kws_model_dir: str | None = None
    sherpa_kws_score: float | None = Field(default=None, ge=0.1, le=10.0)
    sherpa_kws_threshold: float | None = Field(default=None, ge=0.01, le=0.99)
    sherpa_kws_use_int8: bool | None = None
    livekit_kws_models: list[str] | None = None
    livekit_kws_models_dir: str | None = None
    livekit_kws_threshold: float | None = Field(default=None, ge=0.01, le=0.99)
    livekit_kws_model_thresholds: dict[str, float] | None = None
    livekit_kws_num_threads: int | None = Field(default=None, ge=1, le=8)
    doa_enabled: bool | None = None
    doa_provider: str | None = None
    doa_onnx_model_path: str | None = None
    doa_mse_threshold: float | None = Field(default=None, ge=0.02, le=0.95)
    doa_flip_sign: bool | None = None
    doa_onnx_num_threads: int | None = Field(default=None, ge=1, le=8)
    doa_barge_in_enabled: bool | None = None
    doa_barge_in_frames: int | None = Field(default=None, ge=1, le=10)
    doa_barge_in_window_frames: int | None = Field(default=None, ge=1, le=12)
    doa_barge_in_mse_threshold: float | None = Field(default=None, ge=0.02, le=0.50)
    doa_barge_in_max_spread_deg: float | None = Field(default=None, ge=5.0, le=180.0)
    doa_barge_in_min_kws_rms: float | None = Field(default=None, ge=0.0, le=5000.0)
    doa_barge_in_grace_sec: float | None = Field(default=None, ge=0.0, le=3.0)
    doa_usb_vid: int | None = None
    doa_usb_pid: int | None = None
    doa_poll_interval_sec: float | None = Field(default=None, ge=0.05, le=5.0)
    doa_angle_offset_deg: float | None = Field(default=None, ge=-360.0, le=360.0)
    stt_vendor: str | None = None
    stt_provider: str | None = None
    stt_model: str | None = None
    tts_vendor: str | None = None
    tts_provider: str | None = None
    tts_model: str | None = None
    tts_voice: str | None = None
    barge_in_enabled: bool | None = None
    barge_in_mode: str | None = None
    language: str | None = None
    remote_stt_base_url: str | None = None
    remote_tts_base_url: str | None = None
    stt_api_key: str | None = None
    tts_api_key: str | None = None
    audio_input_device: str | None = None
    audio_input_channel: str | None = None
    audio_6ch_speech_source: str | None = None
    audio_6ch_speech_gain: float | None = Field(default=None, ge=0.5, le=12.0)
    audio_6ch_speech_hpf_hz: float | None = Field(default=None, ge=0.0, le=400.0)
    audio_6ch_pem_floor: float | None = Field(default=None, ge=0.05, le=1.0)
    audio_6ch_retro_preroll_ms: int | None = Field(default=None, ge=0, le=1000)
    audio_output_device: str | None = None
    hardware_playback_enabled: bool | None = None
    playback_volume_percent: int | None = Field(default=None, ge=0, le=100)
    task_step_announce_enabled: bool | None = None
    task_result_announce_enabled: bool | None = None
    save_stt_audio_enabled: bool | None = None
    save_stt_audio_dir: str | None = None


class WakeWordDownloadBody(BaseModel):
    models: list[str] = Field(default_factory=list)


class WakeWordTestBody(BaseModel):
    audio_b64: str = ""
    record_from_mic: bool = False
    duration_sec: float = Field(default=3.0, ge=1.0, le=10.0)
    provider: str | None = None
    models: list[str] | None = None
    keywords: list[str] | None = None
    score: float | None = Field(default=None, ge=0.1, le=10.0)
    threshold: float | None = Field(default=None, ge=0.01, le=0.99)
    model_thresholds: dict[str, float] | None = None


class VoiceTestSttBody(BaseModel):
    audio_b64: str = ""
    hint_text: str | None = None


class VoiceTestTtsBody(BaseModel):
    text: str = "你好，桌面机械臂语音系统工作正常。"
    play_on_hardware: bool = False


class HardwareVoiceStartBody(BaseModel):
    session_id: str = "respeaker_live"


class HardwareRecordTestBody(BaseModel):
    duration_sec: float = Field(default=3.5, ge=1.0, le=12.0)
    run_agent: bool = False
    session_id: str = "respeaker_test"


class SkillToggleBody(BaseModel):
    enabled: bool


class SkillTestBody(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)


class RemoteRegistryConfigBody(BaseModel):
    registry_url: str | None = None
    publish_url: str | None = None
    api_token: str | None = None


class RemoteInstallBody(BaseModel):
    skill_id: str
    allow_override: bool = True


class InteractTextBody(BaseModel):
    text: str
    session_id: str = "default"
    auto_confirm: bool = False
    wait_for_completion: bool = False


class InteractVoiceBody(BaseModel):
    audio_b64: str = ""
    transcript_hint: str | None = None
    session_id: str = "default"
    auto_confirm: bool = False
    wait_for_completion: bool = False


class ConfirmTaskBody(BaseModel):
    approved: bool


class SafetyActionBody(BaseModel):
    operator: str = "web_operator"
    reason: str = "Operator triggered via Web console"


class SimObstacleBody(BaseModel):
    action: str = "inject"  # inject | clear
    distance_m: float = 0.10


class CameraConfigUpdateBody(BaseModel):
    camera_mode: str | None = None
    source_type: str | None = None
    left_device: int | None = Field(default=None, ge=0, le=64)
    right_device: int | None = Field(default=None, ge=0, le=64)
    depth_camera_id: str | None = None
    depth_driver: str | None = None
    depth_serial: str | None = None
    width: int | None = Field(default=None, ge=160, le=3840)
    height: int | None = Field(default=None, ge=120, le=2160)
    fps: int | None = Field(default=None, ge=1, le=60)
    draw_corners_overlay: bool | None = None
    squares_x: int | None = None
    squares_y: int | None = None
    square_size_m: float | None = None
    marker_size_m: float | None = None
    aruco_dict: str | None = None
    min_charuco_corners: int | None = None


class CameraCaptureBody(BaseModel):
    camera: str = "auto"
    view: str = "primary"
    device: int | None = Field(default=None, ge=0, le=64)
    include_depth_preview: bool = False
    max_width: int = Field(default=640, ge=160, le=1920)
    jpeg_quality: int = Field(default=80, ge=30, le=95)
    save_snapshot: bool = True
    include_base64: bool = False
    draw_corners_overlay: bool = False


class MultiCameraUpdateBody(BaseModel):
    label: str | None = None
    installed: bool | None = None
    mount: str | None = None  # wrist | fixed | observer
    modality: str | None = None  # rgb | rgbd | stereo
    driver: str | None = None
    device: int | None = Field(default=None, ge=0, le=64)
    right_device: int | None = Field(default=None, ge=0, le=64)
    serial_number: str | None = None
    camera_name: str | None = None
    width: int | None = Field(default=None, ge=160, le=3840)
    height: int | None = Field(default=None, ge=120, le=2160)
    fps: int | None = Field(default=None, ge=1, le=90)
    min_depth_m: float | None = Field(default=None, ge=0.02, le=5.0)
    max_depth_m: float | None = Field(default=None, ge=0.10, le=15.0)


class CameraPresetApplyBody(BaseModel):
    preset_id: str


class CrossCameraVerifyBody(BaseModel):
    camera_a_id: str
    camera_b_id: str
    max_translation_diff_mm: float = Field(default=8.0, ge=1.0, le=50.0)
    max_rotation_diff_deg: float = Field(default=3.5, ge=0.5, le=25.0)


class SingleCaptureBody(BaseModel):
    session_id: str | None = None
    camera_id: str | None = None
    squares_x: int = 7
    squares_y: int = 5
    square_size_m: float = 0.030
    marker_size_m: float = 0.022
    aruco_dict: ArucoDictionaryName = ArucoDictionaryName.DICT_5X5_100
    min_charuco_corners: int = 6
    camera_mode: CameraMode | None = None
    hand_eye_mode: HandEyeMode = HandEyeMode.EYE_IN_HAND


class EyeToHandBoardActionBody(BaseModel):
    action: str  # prepare_load | clamp_board | preview_face_up | release_board
    camera_id: str | None = None
    board_orientation: EyeToHandBoardOrientation = EyeToHandBoardOrientation.FACE_LEFT
    board_center_x_m: float = Field(default=0.34, ge=0.18, le=0.45)
    board_center_y_m: float = Field(default=0.0, ge=-0.20, le=0.20)
    speed_scale: float = Field(default=0.35, ge=0.15, le=0.6)
    confirm_holding_board: bool = False


class SolveCalibrationBody(BaseModel):
    session_id: str | None = None
    eye: str = "both"
    method: str = "PARK"
    use_factory_intrinsics: bool = True
    optimize_joint_zero_offsets: bool = False


class TcpOffsetUpdateBody(BaseModel):
    tcp_offset_xyz_rpy: list[float] = Field(min_length=6, max_length=6)


class ActivateCalibrationBody(BaseModel):
    session_id: str | None = None
    camera_id: str | None = None
    version_override: str | None = None
    notes: str = ""


class WorkspaceUpdateBody(BaseModel):
    desk_surface: DeskSurfaceConfig | None = None
    arm_base: ArmBasePlacement | None = None
    safe_workspace_bounds: BoundingBox3D | None = None
    keep_out_zones: list[KeepOutZone] | None = None
    desk_zones: dict[str, DeskZone] | None = None


class HarnessSwitchBody(BaseModel):
    harness_id: str
    task_policy: str = "cancel_active"  # cancel_active | keep_running
    reason: str = "web_console_switch"


class AgentConfigUpdateBody(BaseModel):
    dual_loop_enabled: bool | None = None
    foreground_model: str | None = None
    foreground_max_steps: int | None = Field(default=None, ge=1, le=50)
    foreground_timeout_sec: float | None = Field(default=None, ge=5.0, le=600.0)
    subagent_default_max_steps: int | None = Field(default=None, ge=1, le=300)
    subagent_default_timeout_sec: float | None = Field(default=None, ge=10.0, le=7200.0)
    prefer_plan_for_multi_step: bool | None = None
    local_fast_stop_enabled: bool | None = None
    wakeup_on_replan: bool | None = None
    wakeup_on_task_failure: bool | None = None
    max_history_turns: int | None = None
    harnesses: dict[str, dict[str, Any]] | None = None
    harness_api_keys: dict[str, str] | None = Field(
        default=None, description="仅写入，后端加密存储，绝不明文回传"
    )


class SubagentCancelBody(BaseModel):
    job_id: str | None = None
    reason: str = "Web 控制台手动中止"
    stop_robot: bool = True


class SubagentSteerBody(BaseModel):
    hint: str
    job_id: str | None = None


class McpTokenCreateBody(BaseModel):
    label: str = "external-agent"
    scope: str = "standard"  # read_only | standard | full_motion


class ToolUpdateBody(BaseModel):
    enabled: bool | None = None
    mcp_exposed: bool | None = None


class TeachStartBody(BaseModel):
    goal: str = "自定义示教动作"
    skill_name: str | None = None
    teach_mode: Literal["auto", "trajectory", "waypoint"] = "auto"
    kp: float | None = None
    kd: float | None = None
    capture_keyframes: bool | None = None


class DragModeActionBody(BaseModel):
    action: Literal[
        "enter",
        "exit",
        "pause",
        "resume",
        "set_payload",
        "weigh_payload",
        "clear_payload",
        "release_gripper",
        "status",
    ] = "status"
    park_first: bool = True
    payload_kg: float | None = Field(default=None, ge=0.0, le=1.20)
    auto_weigh: bool = False
    keep_gripper_locked: bool | None = None
    keep_paused: bool = False
    kp: float | None = Field(default=None, ge=0.0, le=10.0)
    kd: float | None = Field(default=None, ge=0.0, le=5.0)


class TeachGripperBody(BaseModel):
    action: str = "close"  # open | close | half | set | release
    open_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    label: str = ""


class TeachMarkBody(BaseModel):
    label: str


class TeachAnchorBody(BaseModel):
    label: str = ""
    target_query: str = ""


class TeachReteachSegmentBody(BaseModel):
    skill_name: str
    segment_id: str
    kp: float | None = None
    kd: float | None = None


class LearnedSkillOptimizeBody(BaseModel):
    mode: Literal["simplify_transit", "direct_transit", "smooth_all"] = "simplify_transit"
    segment_target: str | None = None
    simplify_tol_rad: float = Field(default=0.06, ge=0.015, le=0.25)
    drop_short_waits_sec: float | None = Field(default=None, ge=0.3, le=10.0)


class LearnedSkillRefineBody(BaseModel):
    segment_target: str | None = None
    offset_xyz_m: list[float] | None = None
    offset_yaw_deg: float | None = Field(default=None, ge=-15.0, le=15.0)
    reset_offsets: bool = False
    segment_speed_scale: float | None = Field(default=None, ge=0.1, le=1.0)
    default_speed_scale: float | None = Field(default=None, ge=0.1, le=1.0)
    wait_overrides: dict[str, float] | None = None
    visual_alignment_mode: Literal["auto", "required", "off"] | None = None
    verify_mode: Literal["auto", "proprioceptive", "vlm", "off"] | None = None
    target_query: str | None = None
    add_trigger_phrases: list[str] | None = None
    delete_segment_id: str | None = None
    grip_force: Literal["soft", "normal", "firm"] | None = None
    max_torque_nm: float | None = Field(default=None, ge=0.15, le=2.20)


class LearnedSkillRollbackBody(BaseModel):
    revision_id: str | None = None


class TeachWaitBody(BaseModel):
    duration_sec: float = Field(default=3.0, ge=0.3, le=300.0)
    label: str = ""


class TeachFinishBody(BaseModel):
    skill_name: str | None = None
    description: str | None = None
    trigger_phrases: list[str] | None = None
    overwrite: bool = True
    compile_mode: Literal["auto", "trajectory", "waypoint"] | None = None


class TeachLandmarkBody(BaseModel):
    action: Literal["mark", "stage_approach", "set_approach"] = "mark"
    name: str = ""
    kind: Literal["pose", "place_zone", "recess_target", "press_target", "grasp_point", "waypoint"] = "pose"
    landmark_phase: Literal["approach_then_target", "target", "approach", "retract"] = "approach_then_target"
    aliases: list[str] = Field(default_factory=list)
    approach_offset_m: list[float] | None = None
    retract_offset_m: list[float] | None = None
    notes: str = ""
    overwrite: bool = True


class TeachToolStepBody(BaseModel):
    action: Literal["begin", "end", "insert"] = "begin"
    tool_name: str = ""
    tool_params: dict[str, Any] = Field(default_factory=dict)
    param_bindings: dict[str, str] = Field(default_factory=dict)
    label: str = ""


class LandmarkMarkBody(BaseModel):
    name: str
    kind: Literal["pose", "place_zone", "recess_target", "press_target", "grasp_point", "waypoint"] = "pose"
    aliases: list[str] = Field(default_factory=list)
    approach_offset_m: list[float] | None = None
    retract_offset_m: list[float] | None = None
    notes: str = ""
    overwrite: bool = True


class LandmarkGotoBody(BaseModel):
    landmark_phase: Literal["approach_then_target", "target", "approach", "retract"] = "approach_then_target"
    speed_scale: float = Field(default=0.5, ge=0.1, le=1.0)
    apply_gripper: bool = False
    allow_cross_mode: bool = False
    wait: bool = True


class TeachCancelBody(BaseModel):
    reason: str = "web_cancelled"


class TeachMockDragBody(BaseModel):
    joints_rad: list[float] | None = None
    pose_xyz: list[float] | None = None
    gripper_open_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    step_label: str = ""


class ToolInvokeBody(BaseModel):
    arguments: dict[str, Any] = Field(default_factory=dict)
    wait: bool = False
    auto_confirm: bool = False
    caller_id: str = "api_client"


class ToolTestBody(BaseModel):
    arguments: dict[str, Any] = Field(default_factory=dict)
    wait: bool = True
    auto_confirm: bool = False


class SkillDocUpsertBody(BaseModel):
    name: str
    description: str
    body: str
    version: str = "0.1.0"
    tags: list[str] = Field(default_factory=list)
    required_tools: list[str] = Field(default_factory=list)
    required_hardware: list[str] = Field(default_factory=list)
    workflow: dict[str, Any] | None = None
    origin: str = "custom"


class HardwareProfileUpdateBody(BaseModel):
    peripherals: list[dict[str, Any]] = Field(default_factory=list)
    replace_all: bool = False


class MemoryEntryUpsertBody(BaseModel):
    content: str
    category: str = "preferences"
    pinned: bool = False
    memory_id: str | None = None
    source: str = "web"


class MemoryRawUpdateBody(BaseModel):
    raw_markdown: str


class SkillWorkflowRunBody(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)
    wait: bool = False
    auto_confirm: bool = False


class ArmReconnectBody(BaseModel):
    serial_port: str | None = None


class ArmProbeBody(BaseModel):
    serial_port: str | None = None


class ArmTorqueBody(BaseModel):
    enabled: bool
    confirm_arm_supported: bool = False


class ArmZeroBody(BaseModel):
    joints: list[str] | None = None
    confirm_zero: bool = False
    serial_port: str | None = None


class GripperCalibBody(BaseModel):
    endpoint: str  # "closed" | "open"
    rad: float | None = None


class ArmSpeedBody(BaseModel):
    default_joint_velocity_rad_s: float = Field(ge=0.05, le=3.0)


def create_app(
    runtime: AgentRuntime | None = None,
    *,
    config_path: str | Path | None = None,
    root_dir: str | Path | None = None,
    start_mcp_http: bool = False,
) -> FastAPI:
    base_dir = Path(root_dir) if root_dir is not None else Path.cwd()
    rt = runtime or AgentRuntime(config_path=config_path, root_dir=base_dir)
    voice_channel = rt.voice_channel
    voice = voice_channel.pipeline
    audio_hw = voice_channel.audio_hw

    sqlite_path = Path(rt.config.system.sqlite_path)
    if not sqlite_path.is_absolute():
        sqlite_path = base_dir / sqlite_path
    repo = SqliteRepository(sqlite_path)
    ws_hub = WebSocketHub()

    async def _on_bus_event(event: Event) -> None:
        await ws_hub.broadcast({"type": "event", "event": event.model_dump()})
        if event.topic.startswith("task."):
            tid = event.payload.get("task_id")
            if tid:
                rec = rt.executor.get_task(tid)
                if rec:
                    await repo.upsert_task(rec.model_dump())
        elif event.topic.startswith("safety."):
            await repo.save_safety_incident(event.payload)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await repo.init()
        try:
            await rt.start(start_mcp_http=start_mcp_http)
        except Exception:
            await repo.close()
            raise
        unsub = rt.event_bus.subscribe("*", _on_bus_event)

        async def _telemetry_pusher() -> None:
            while True:
                await asyncio.sleep(0.5)
                if ws_hub.client_count > 0:
                    await ws_hub.broadcast(
                        {
                            "type": "telemetry",
                            "safety": rt.safety.status_snapshot(),
                            "world": rt.world.snapshot().model_dump(),
                            "resources": rt.metrics.system_resources(),
                            "locks": rt.executor.resource_locks_snapshot(),
                            "voice_hw": audio_hw.status_snapshot(),
                            "subagent": rt.agent_gateway.subagents.status_snapshot(),
                            "teaching": rt.teaching.status_snapshot(),
                            "agent": {
                                "active_harness": rt.agent_gateway.active_harness_id,
                                "dual_loop_enabled": rt.agent_gateway.config.dual_loop_enabled,
                                "lease_epoch": rt.leases.current_epoch,
                            },
                        }
                    )

        pusher_task = asyncio.create_task(_telemetry_pusher())
        try:
            yield
        finally:
            pusher_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pusher_task
            unsub()
            await rt.stop()
            await repo.close()

    app = FastAPI(
        title="ReBot Agent — Seeed reBot Arm Embodied AI Framework",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.runtime = rt
    app.state.voice_channel = voice_channel
    app.state.voice = voice
    app.state.audio_hw = audio_hw
    app.state.repo = repo
    app.state.ws_hub = ws_hub

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- 1. System Overview & World State ---

    @app.get("/api/v1/system/overview")
    async def get_overview() -> dict[str, Any]:
        hw_snap = rt.hardware_profile.refresh_world_snapshot()
        world = rt.world.snapshot()
        safety = rt.safety.status_snapshot()
        providers = rt.models.list_providers()
        active = rt.executor.active_tasks()
        return {
            "system": {
                "name": rt.config.system.name,
                "mode": rt.config.system.mode,
                "target_platform": rt.config.system.target_platform,
                "adapter": rt.robot.adapter_name,
                "arm_online": rt.robot.is_online(),
                "arm_connect_error": rt.robot_runtime.robot_connect_error,
                "torque_enabled": bool(getattr(rt.robot, "_torque_enabled", rt.robot.is_online())),
                "zero_mode": bool(getattr(rt.robot, "_zero_mode", False)),
                "is_simulation": rt.robot.is_simulation,
                "hardware_model": rt.config.hardware.model_name,
                "driver_version": rt.config.hardware.driver_version,
                "network_online": rt.models.network_online,
            },
            "hardware_profile": hw_snap.model_dump(),
            "safety": safety,
            "active_tasks": [t.model_dump() for t in active],
            "models_summary": {
                "total": len(providers),
                "enabled": sum(1 for p in providers if p["enabled"]),
                "healthy": sum(1 for p in providers if p["enabled"] and p["health"]["healthy"]),
                "providers": providers,
            },
            "world_summary": {
                "objects_count": len(world.objects),
                "calibration_version": world.calibration_version,
                "calibration_valid": world.calibration_valid,
                "arm": world.arm.model_dump(),
                "gripper_feedback": world.gripper_feedback.model_dump(),
                "obstacles": [o.model_dump() for o in world.obstacles],
                "sensors": {k: v.model_dump() for k, v in world.sensors.items()},
            },
            "resources": rt.metrics.system_resources(),
            "metrics": rt.metrics.all_summaries(),
            "counters": rt.metrics.counters(),
            "locks": rt.executor.resource_locks_snapshot(),
            "voice_hw": audio_hw.status_snapshot(),
            "subagent": rt.agent_gateway.subagents.status_snapshot(),
            "agent": {
                "active_harness": rt.agent_gateway.active_harness_id,
                "dual_loop_enabled": rt.agent_gateway.config.dual_loop_enabled,
                "available_harnesses": rt.agent_gateway.registry.list_ids(),
                "lease_epoch": rt.leases.current_epoch,
                "mcp": rt.mcp_server.status_snapshot(),
            },
            "calibration": (
                lambda st: {
                    "is_calibrated": st["is_calibrated"],
                    "camera_mode": st["camera_mode"],
                    "board_type": st["board_type"],
                    "active_bundle": st["active_bundle"],
                    "stages": st["stages"],
                }
            )(rt.calibration.status_summary()),
        }

    @app.get("/api/v1/world")
    async def get_world() -> dict[str, Any]:
        ws = rt.config.workspace
        limits = rt.config.hardware.arm_limits
        return {
            "snapshot": rt.world.snapshot().model_dump(),
            "desk_surface": ws.desk_surface.model_dump(),
            "arm_base": ws.arm_base.model_dump(),
            "arm_reach": {
                "recommended_reach_m": limits.recommended_reach_m,
                "max_reach_m": limits.max_reach_m,
                "deadzone_radius_m": 0.10,
            },
            "workspace_bounds": ws.safe_workspace_bounds.model_dump(),
            "keep_out_zones": [z.model_dump() for z in ws.keep_out_zones],
            "locks": rt.executor.resource_locks_snapshot(),
        }

    @app.put("/api/v1/workspace")
    async def update_workspace(body: WorkspaceUpdateBody) -> dict[str, Any]:
        cur = rt.config.workspace.model_copy(deep=True)
        desk_surface = body.desk_surface or cur.desk_surface
        arm_base = body.arm_base or cur.arm_base

        # Clamp arm base strictly onto the desk surface
        clamped_base = ArmBasePlacement(
            desk_x_m=round(max(0.02, min(desk_surface.width_m - 0.02, arm_base.desk_x_m)), 4),
            desk_y_m=round(max(0.02, min(desk_surface.depth_m - 0.02, arm_base.desk_y_m)), 4),
        )

        # Normalize desk zone centers to match their bounds
        zones_in = body.desk_zones if body.desk_zones is not None else cur.desk_zones
        normalized_zones: dict[str, DeskZone] = {}
        for zid, z in zones_in.items():
            b = z.bounds
            x_min, x_max = min(b.x_min, b.x_max), max(b.x_min, b.x_max)
            y_min, y_max = min(b.y_min, b.y_max), max(b.y_min, b.y_max)
            z_min, z_max = min(b.z_min, b.z_max), max(b.z_min, b.z_max)
            if (x_max - x_min) < 0.04 or (y_max - y_min) < 0.04:
                raise HTTPException(
                    status_code=400,
                    detail=f"区域 '{z.label}' ({zid}) 长宽至少需大于 4cm。",
                )
            cx = round((x_min + x_max) / 2.0, 4)
            cy = round((y_min + y_max) / 2.0, 4)
            cz = round(z.center[2] if len(z.center) >= 3 else 0.05, 4)
            normalized_zones[zid] = DeskZone(
                label=z.label.strip() or zid,
                center=[cx, cy, cz],
                bounds=BoundingBox3D(
                    x_min=round(x_min, 4),
                    x_max=round(x_max, 4),
                    y_min=round(y_min, 4),
                    y_max=round(y_max, 4),
                    z_min=round(z_min, 4),
                    z_max=round(z_max, 4),
                ),
            )

        # Normalize optional keep-out zones (supports deleting, editing, or adding obstacle keep-out zones)
        if body.keep_out_zones is not None:
            normalized_keep_outs: list[KeepOutZone] = []
            seen_kz_ids: set[str] = set()
            for idx_k, kz in enumerate(body.keep_out_zones):
                kx_min, kx_max = min(kz.x_min, kz.x_max), max(kz.x_min, kz.x_max)
                ky_min, ky_max = min(kz.y_min, kz.y_max), max(kz.y_min, kz.y_max)
                kz_min, kz_max = min(kz.z_min, kz.z_max), max(kz.z_min, kz.z_max)
                if (kx_max - kx_min) < 0.04 or (ky_max - ky_min) < 0.04:
                    raise HTTPException(
                        status_code=400,
                        detail=f"禁区 '{kz.label}' ({kz.zone_id}) 长宽至少需大于 4cm。",
                    )
                kz_id = (kz.zone_id or "").strip() or f"keep_out_{idx_k + 1}"
                if kz_id in seen_kz_ids:
                    kz_id = f"{kz_id}_{idx_k + 1}"
                seen_kz_ids.add(kz_id)
                normalized_keep_outs.append(
                    KeepOutZone(
                        zone_id=kz_id,
                        label=(kz.label or "").strip() or kz_id,
                        x_min=round(kx_min, 4),
                        x_max=round(kx_max, 4),
                        y_min=round(ky_min, 4),
                        y_max=round(ky_max, 4),
                        z_min=round(kz_min, 4),
                        z_max=round(kz_max, 4),
                    )
                )
        else:
            normalized_keep_outs = list(cur.keep_out_zones)

        updated = WorkspaceConfig(
            frame_id=cur.frame_id,
            unit=cur.unit,
            desk_surface=desk_surface,
            arm_base=clamped_base,
            safe_workspace_bounds=body.safe_workspace_bounds or cur.safe_workspace_bounds,
            keep_out_zones=normalized_keep_outs,
            desk_zones=normalized_zones,
        )
        rt.save_workspace_layout(updated)
        rt.log_buffer.record(
            level="INFO",
            category="system",
            message=(
                f"Updated workspace layout: desk={desk_surface.width_m:.2f}x{desk_surface.depth_m:.2f}m, "
                f"base=({clamped_base.desk_x_m:.2f}, {clamped_base.desk_y_m:.2f})m, "
                f"zones={len(normalized_zones)}, keep_outs={len(normalized_keep_outs)}"
            ),
        )
        return {"ok": True, "world": await get_world()}

    @app.post("/api/v1/workspace/reset")
    async def reset_workspace() -> dict[str, Any]:
        rt.reset_workspace_layout()
        return {"ok": True, "world": await get_world()}

    # --- 2. Model Provider & Routing Management ---

    @app.get("/api/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "network_online": rt.models.network_online,
            "providers": rt.models.list_providers(),
            "routing": rt.models.routing_table(),
            "presets": LLM_VENDOR_PRESETS,
        }

    @app.post("/api/v1/models")
    async def create_or_update_model(body: ProviderUpsertBody) -> dict[str, Any]:
        preset_map = {p["vendor_id"]: p for p in LLM_VENDOR_PRESETS}
        preset = preset_map.get(body.vendor)
        existing = rt.models.get_provider(body.provider_id)

        resolved_base_url = body.base_url.strip()
        if not resolved_base_url and preset:
            resolved_base_url = str(preset.get("default_base_url", ""))
        resolved_kind = body.kind
        if preset and body.kind not in ("mock",):
            resolved_kind = str(preset.get("kind", body.kind))

        default_key_ref = f"MODEL_KEY_{body.provider_id.upper().replace('-', '_')}"
        key_ref = body.api_key_ref or (existing.config.api_key_ref if existing else "") or default_key_ref
        if body.api_key is not None and body.api_key.strip():
            rt.secrets.set_secret(key_ref, body.api_key.strip())
        has_saved_key = rt.secrets.has_secret(key_ref)

        cfg = ModelProviderConfig(
            provider_id=body.provider_id.strip(),
            name=body.name.strip() or body.provider_id.strip(),
            vendor=body.vendor or (existing.config.vendor if existing else ""),
            kind=resolved_kind,
            base_url=resolved_base_url,
            api_key_ref=key_ref if (body.api_key_ref or body.api_key or has_saved_key) else "",
            model_name=body.model_name.strip(),
            capabilities=body.capabilities,
            is_local=body.is_local,
            priority=body.priority,
            timeout_sec=body.timeout_sec,
            max_retries=body.max_retries,
            enabled=body.enabled,
            extra_params=body.extra_params,
        )
        rt.models.upsert_provider(cfg)
        if body.promote_to_routing and cfg.enabled and cfg.capabilities:
            rt.models.promote_provider_in_routing(cfg.provider_id, cfg.capabilities)
        rt.save_models_config()
        rt.log_buffer.record(
            level="INFO",
            category="model",
            message=(
                f"Updated model provider '{cfg.provider_id}' "
                f"(vendor={cfg.vendor or cfg.kind}, model={cfg.model_name}, local={cfg.is_local})"
            ),
        )
        return {
            "ok": True,
            "providers": rt.models.list_providers(),
            "routing": rt.models.routing_table(),
        }

    @app.put("/api/v1/models/routing")
    async def update_routing(body: RoutingUpdateBody) -> dict[str, Any]:
        updated = rt.models.update_routing(body.routing)
        rt.save_models_config()
        return {"ok": True, "routing": updated}

    @app.put("/api/v1/models/{provider_id}")
    async def update_model(provider_id: str, body: ProviderUpsertBody) -> dict[str, Any]:
        body.provider_id = provider_id
        return await create_or_update_model(body)

    @app.delete("/api/v1/models/{provider_id}")
    async def delete_model(provider_id: str) -> dict[str, Any]:
        if not rt.models.remove_provider(provider_id):
            raise HTTPException(status_code=404, detail="Provider not found")
        rt.save_models_config()
        return {
            "ok": True,
            "providers": rt.models.list_providers(),
            "routing": rt.models.routing_table(),
        }

    @app.post("/api/v1/models/{provider_id}/test")
    async def test_model(provider_id: str) -> dict[str, Any]:
        try:
            return await rt.models.test_provider(provider_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/models/network-mode")
    async def set_network_mode(body: NetworkModeBody) -> dict[str, Any]:
        rt.models.set_network_online(body.online)
        rt.log_buffer.record(
            level="WARNING" if not body.online else "INFO",
            category="model",
            message=f"Network mode switched to {'ONLINE' if body.online else 'OFFLINE'}",
        )
        return {"ok": True, "network_online": rt.models.network_online}

    # --- 3. Voice Service Management & ReSpeaker Hardware Audio ---

    @app.get("/api/v1/voice/config")
    async def get_voice_config() -> dict[str, Any]:
        cfg = voice.config
        return {
            "config": cfg.model_dump(),
            "stt_key_masked": rt.secrets.get_masked(cfg.active_stt_key_ref),
            "tts_key_masked": rt.secrets.get_masked(cfg.active_tts_key_ref),
            "has_stt_key": rt.secrets.has_secret(cfg.active_stt_key_ref),
            "has_tts_key": rt.secrets.has_secret(cfg.active_tts_key_ref),
            "is_speaking": voice.is_speaking,
            "stt_presets": STT_VENDOR_PRESETS,
            "tts_presets": TTS_VENDOR_PRESETS,
            "hardware": audio_hw.status_snapshot(),
            "vad_status": voice.vad_provider.health_info(),
            "wakeword_models_catalog": list_openwakeword_models(voice.wake_word_models_dir),
            "sherpa_kws_status": sherpa_kws_status(
                voice.sherpa_kws_models_dir,
                model_dir=cfg.sherpa_kws_model_dir,
                root_dir=base_dir,
                use_int8=cfg.sherpa_kws_use_int8,
            ),
            "livekit_kws_catalog": list_livekit_kws_models(voice.livekit_kws_models_dir),
        }

    @app.put("/api/v1/voice/config")
    async def update_voice_config(body: VoiceConfigUpdateBody) -> dict[str, Any]:
        updates = body.model_dump(exclude_none=True)
        if "doa_usb_pid" in body.model_fields_set and body.doa_usb_pid is None:
            updates["doa_usb_pid"] = None
        if "doa_mse_threshold" in body.model_fields_set and body.doa_mse_threshold is None:
            updates["doa_mse_threshold"] = None
        if "vad_neg_threshold" in body.model_fields_set and body.vad_neg_threshold is None:
            updates["vad_neg_threshold"] = None
        stt_key = updates.pop("stt_api_key", None)
        tts_key = updates.pop("tts_api_key", None)
        prev_cfg = voice.config
        updated = voice.update_config(updates)
        if stt_key is not None and stt_key.strip():
            rt.secrets.set_secret(updated.active_stt_key_ref, stt_key.strip())
        if tts_key is not None and tts_key.strip():
            rt.secrets.set_secret(updated.active_tts_key_ref, tts_key.strip())
        rt.save_voice_config(updated)
        if audio_hw._listening and (
            updated.audio_input_device != prev_cfg.audio_input_device
            or updated.audio_input_channel != prev_cfg.audio_input_channel
            or updated.doa_provider != prev_cfg.doa_provider
            or updated.doa_onnx_model_path != prev_cfg.doa_onnx_model_path
            or (
                updated.audio_input_channel == "6ch"
                and (
                    updated.audio_6ch_speech_source != prev_cfg.audio_6ch_speech_source
                    or updated.audio_6ch_speech_gain != prev_cfg.audio_6ch_speech_gain
                    or updated.audio_6ch_speech_hpf_hz != prev_cfg.audio_6ch_speech_hpf_hz
                    or updated.audio_6ch_pem_floor != prev_cfg.audio_6ch_pem_floor
                    or updated.audio_6ch_retro_preroll_ms != prev_cfg.audio_6ch_retro_preroll_ms
                )
            )
        ):
            active_sess = audio_hw._session_id or "respeaker_live"
            try:
                await voice_channel.stop_hardware_listening()
                await voice_channel.start_hardware_listening(session_id=active_sess)
            except Exception as exc:
                logger.warning("Failed to hot-restart hardware audio capture after device/channel change: %s", exc)
        rt.log_buffer.record(
            level="INFO",
            category="voice",
            message=(
                f"Updated voice config: stt={updated.stt_vendor}/{updated.stt_model}, "
                f"tts={updated.tts_vendor}/{updated.tts_voice}, vad={updated.vad_provider}, "
                f"wake={updated.wake_word_provider}(enabled={updated.wake_word_enabled}), "
                f"channel={updated.audio_input_channel}, doa={updated.doa_enabled}"
            ),
        )
        return {
            "ok": True,
            "config": updated.model_dump(),
            "stt_key_masked": rt.secrets.get_masked(updated.active_stt_key_ref),
            "tts_key_masked": rt.secrets.get_masked(updated.active_tts_key_ref),
            "has_stt_key": rt.secrets.has_secret(updated.active_stt_key_ref),
            "has_tts_key": rt.secrets.has_secret(updated.active_tts_key_ref),
            "vad_status": voice.vad_provider.health_info(),
            "wakeword_models_catalog": list_openwakeword_models(voice.wake_word_models_dir),
            "sherpa_kws_status": sherpa_kws_status(
                voice.sherpa_kws_models_dir,
                model_dir=updated.sherpa_kws_model_dir,
                root_dir=base_dir,
                use_int8=updated.sherpa_kws_use_int8,
            ),
            "livekit_kws_catalog": list_livekit_kws_models(voice.livekit_kws_models_dir),
        }

    @app.post("/api/v1/voice/vad/download")
    async def download_vad_model_endpoint(force: bool = Query(default=False)) -> dict[str, Any]:
        try:
            res = await asyncio.to_thread(
                download_silero_vad_model, voice.vad_model_path, force=force
            )
            rt.log_buffer.record(
                level="INFO",
                category="voice",
                message=(
                    f"Silero VAD {res['version']} model ready at {res['model_path']} "
                    f"(downloaded={res['downloaded']}, bytes={res['size_bytes']})"
                ),
            )
            return {**res, "vad_status": voice.vad_provider.health_info()}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"下载 Silero VAD v6 模型失败: {exc}") from exc

    @app.get("/api/v1/voice/devices")
    async def get_voice_devices() -> dict[str, Any]:
        devices = await asyncio.to_thread(list_audio_devices)
        return {**devices, "hardware": audio_hw.status_snapshot()}

    @app.get("/api/v1/voice/hardware/status")
    async def get_voice_hardware_status() -> dict[str, Any]:
        return audio_hw.status_snapshot()

    @app.get("/api/v1/voice/hardware/doa")
    async def get_voice_hardware_doa(
        include_azimuth: bool = Query(default=False, description="是否同时读取 4 路波束方位角 AEC_AZIMUTH_VALUES"),
    ) -> dict[str, Any]:
        reading = await audio_hw.read_doa(cfg=voice.config, include_azimuth=include_azimuth)
        return reading.model_dump()

    @app.get("/api/v1/voice/wakeword/models")
    async def get_wakeword_models() -> dict[str, Any]:
        cfg = voice.config
        return {
            **list_openwakeword_models(voice.wake_word_models_dir),
            "wake_word_enabled": cfg.wake_word_enabled,
            "wake_word_provider": cfg.wake_word_provider,
            "selected_models": list(cfg.wake_word_models),
            "threshold": cfg.wake_word_threshold,
            "cooldown_sec": cfg.wake_word_cooldown_sec,
            "session_timeout_sec": cfg.wake_word_session_timeout_sec,
            "sherpa_kws_status": sherpa_kws_status(
                voice.sherpa_kws_models_dir,
                model_dir=cfg.sherpa_kws_model_dir,
                root_dir=base_dir,
                use_int8=cfg.sherpa_kws_use_int8,
            ),
            "livekit_kws_catalog": list_livekit_kws_models(voice.livekit_kws_models_dir),
        }

    @app.post("/api/v1/voice/wakeword/sherpa/download")
    async def download_sherpa_kws_endpoint(force: bool = Query(default=False)) -> dict[str, Any]:
        cfg = voice.config
        try:
            res = await asyncio.to_thread(
                download_sherpa_kws_model,
                voice.sherpa_kws_models_dir,
                force=force,
            )
            rt.log_buffer.record(
                level="INFO",
                category="voice",
                message=(
                    f"Sherpa-ONNX KWS model {res['model_id']} ready at {res['model_dir']} "
                    f"(downloaded={res['downloaded']}, bytes={res['size_bytes']})"
                ),
            )
            return {
                **res,
                "sherpa_kws_status": sherpa_kws_status(
                    voice.sherpa_kws_models_dir,
                    model_dir=cfg.sherpa_kws_model_dir,
                    root_dir=base_dir,
                    use_int8=cfg.sherpa_kws_use_int8,
                ),
            }
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"下载 Sherpa-ONNX 中英唤醒模型失败: {exc}") from exc

    @app.post("/api/v1/voice/wakeword/models/download")
    async def download_wakeword_models_endpoint(body: WakeWordDownloadBody) -> dict[str, Any]:
        targets = body.models or list(voice.config.wake_word_models)
        try:
            res = await asyncio.to_thread(
                download_openwakeword_models, targets, voice.wake_word_models_dir
            )
            rt.log_buffer.record(
                level="INFO",
                category="voice",
                message=f"Downloaded openWakeWord models: downloaded={res['downloaded']}, skipped={res['skipped']}",
            )
            return {**res, "catalog": list_openwakeword_models(voice.wake_word_models_dir)}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"下载 openWakeWord 模型失败: {exc}") from exc

    @app.post("/api/v1/voice/wakeword/models/upload")
    async def upload_wakeword_model_endpoint(
        file: Annotated[UploadFile, File(...)],
    ) -> dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="请提供 .onnx 唤醒词模型文件。")
        content = await file.read()
        try:
            saved = await asyncio.to_thread(
                save_custom_wakeword_model, voice.wake_word_models_dir, file.filename, content
            )
            rt.log_buffer.record(
                level="INFO",
                category="voice",
                message=f"Uploaded custom openWakeWord model '{saved['filename']}' ({saved['size_bytes']} bytes)",
            )
            return {
                "ok": True,
                "model": saved,
                "catalog": list_openwakeword_models(voice.wake_word_models_dir),
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/v1/voice/wakeword/models/{filename}")
    async def delete_wakeword_model_endpoint(filename: str) -> dict[str, Any]:
        try:
            removed = await asyncio.to_thread(
                delete_custom_wakeword_model, voice.wake_word_models_dir, filename
            )
            if not removed:
                raise HTTPException(status_code=404, detail=f"未找到自定义模型 '{filename}'。")
            return {"ok": True, "removed": filename, "catalog": list_openwakeword_models(voice.wake_word_models_dir)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/voice/wakeword/livekit/upload")
    async def upload_livekit_kws_model_endpoint(
        file: Annotated[UploadFile, File(...)],
    ) -> dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="请提供 LiveKit v2 .onnx 唤醒词模型文件。")
        content = await file.read()
        try:
            saved = await asyncio.to_thread(
                save_livekit_kws_model, voice.livekit_kws_models_dir, file.filename, content
            )
            rt.log_buffer.record(
                level="INFO",
                category="voice",
                message=f"Uploaded LiveKit KWS model '{saved['filename']}' ({saved['size_bytes']} bytes)",
            )
            return {
                "ok": True,
                "model": saved,
                "catalog": list_livekit_kws_models(voice.livekit_kws_models_dir),
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/v1/voice/wakeword/livekit/{filename}")
    async def delete_livekit_kws_model_endpoint(filename: str) -> dict[str, Any]:
        try:
            removed = await asyncio.to_thread(
                delete_livekit_kws_model, voice.livekit_kws_models_dir, filename
            )
            if not removed:
                raise HTTPException(status_code=404, detail=f"未找到 LiveKit 模型 '{filename}'。")
            return {
                "ok": True,
                "removed": filename,
                "catalog": list_livekit_kws_models(voice.livekit_kws_models_dir),
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/voice/wakeword/test")
    async def test_wakeword_endpoint(body: WakeWordTestBody) -> dict[str, Any]:
        cfg = voice.config
        try:
            doa_dump: dict[str, Any] | None = None
            if body.record_from_mic:
                wav_bytes = await audio_hw.record_clip(
                    duration_sec=body.duration_sec,
                    input_device=cfg.audio_input_device,
                    input_channel=cfg.audio_input_channel,
                    dual_role="kws",
                )
                if cfg.doa_enabled:
                    doa_dump = (await audio_hw.read_doa(cfg=cfg)).model_dump()
            elif body.audio_b64:
                wav_bytes = base64.b64decode(body.audio_b64)
            else:
                raise ValueError("请提供 audio_b64 或设置 record_from_mic=true。")

            rms = round(pcm16_rms(wav_bytes[44:] if wav_bytes[:4] == b"RIFF" else wav_bytes), 1)
            eff_provider = (body.provider or cfg.wake_word_provider or "openwakeword").strip()
            if eff_provider == "livekit_kws":
                models = body.models if body.models is not None else list(cfg.livekit_kws_models)
                threshold = body.threshold if body.threshold is not None else cfg.livekit_kws_threshold
                model_thresholds = (
                    body.model_thresholds
                    if body.model_thresholds is not None
                    else dict(cfg.livekit_kws_model_thresholds)
                )
                if (
                    body.models is None
                    and body.threshold is None
                    and body.model_thresholds is None
                    and isinstance(voice.wake_provider, LiveKitKwsWakeWordProvider)
                ):
                    detector: Any = voice.wake_provider
                else:
                    detector = LiveKitKwsWakeWordProvider(
                        models=models,
                        threshold=threshold,
                        model_thresholds=model_thresholds,
                        cooldown_sec=cfg.wake_word_cooldown_sec,
                        models_dir=cfg.livekit_kws_models_dir,
                        default_models_dir=voice.livekit_kws_models_dir,
                        root_dir=base_dir,
                        num_threads=cfg.livekit_kws_num_threads,
                    )
            elif eff_provider == "sherpa_kws":
                keywords = body.keywords if body.keywords is not None else list(cfg.sherpa_kws_keywords)
                score = body.score if body.score is not None else cfg.sherpa_kws_score
                threshold = body.threshold if body.threshold is not None else cfg.sherpa_kws_threshold
                if (
                    body.keywords is None
                    and body.score is None
                    and body.threshold is None
                    and isinstance(voice.wake_provider, SherpaKwsWakeWordProvider)
                ):
                    detector = voice.wake_provider
                else:
                    detector = SherpaKwsWakeWordProvider(
                        keywords=keywords,
                        keywords_file=cfg.sherpa_kws_keywords_file,
                        keywords_score=score,
                        keywords_threshold=threshold,
                        cooldown_sec=cfg.wake_word_cooldown_sec,
                        model_dir=cfg.sherpa_kws_model_dir,
                        models_dir=voice.sherpa_kws_models_dir,
                        root_dir=base_dir,
                        use_int8=cfg.sherpa_kws_use_int8,
                        auto_download=cfg.wake_word_auto_download,
                    )
            else:
                models = body.models if body.models is not None else list(cfg.wake_word_models)
                threshold = body.threshold if body.threshold is not None else cfg.wake_word_threshold
                if (
                    body.models is None
                    and body.threshold is None
                    and isinstance(voice.wake_provider, OpenWakeWordProvider)
                ):
                    detector = voice.wake_provider
                else:
                    detector = OpenWakeWordProvider(
                        models=models,
                        threshold=threshold,
                        cooldown_sec=cfg.wake_word_cooldown_sec,
                        models_dir=voice.wake_word_models_dir,
                        root_dir=base_dir,
                        auto_download=cfg.wake_word_auto_download,
                    )
            match = await asyncio.to_thread(detector.detect_audio_clip, wav_bytes)
            result: dict[str, Any] = {
                "ok": True,
                "provider": eff_provider,
                **match.model_dump(),
                "rms": rms,
                "audio_bytes": len(wav_bytes),
            }
            if doa_dump is not None:
                result["doa"] = doa_dump
            return result
        except Exception as exc:
            return {"ok": False, "error": rt.secrets.redact_text(str(exc))}

    @app.post("/api/v1/voice/hardware/start")
    async def start_voice_hardware(body: HardwareVoiceStartBody) -> dict[str, Any]:
        try:
            snap = await voice_channel.start_hardware_listening(session_id=body.session_id)
            return {"ok": True, "hardware": snap}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/voice/hardware/stop")
    async def stop_voice_hardware() -> dict[str, Any]:
        snap = await voice_channel.stop_hardware_listening()
        return {"ok": True, "hardware": snap}

    @app.post("/api/v1/voice/hardware/record-test")
    async def record_test_voice_hardware(body: HardwareRecordTestBody) -> dict[str, Any]:
        cfg = voice.config
        try:
            wav_bytes = await audio_hw.record_clip(
                duration_sec=body.duration_sec,
                input_device=cfg.audio_input_device,
                input_channel=cfg.audio_input_channel,
            )
            rms = round(pcm16_rms(wav_bytes[44:]), 1)
            doa_dump = (await audio_hw.read_doa(cfg=cfg)).model_dump() if cfg.doa_enabled else None
            stt_res = await voice.transcribe(wav_bytes, strict=True)
            result: dict[str, Any] = {
                "ok": True,
                "transcript": stt_res.text,
                "provider": stt_res.provider,
                "latency_ms": stt_res.latency_ms,
                "rms": rms,
                "audio_bytes": len(wav_bytes),
            }
            if doa_dump is not None:
                result["doa"] = doa_dump
            if body.run_agent and stt_res.text:
                doa_deg = (
                    int(doa_dump["adjusted_doa_deg"])
                    if isinstance(doa_dump, dict)
                    and doa_dump.get("available")
                    and doa_dump.get("adjusted_doa_deg") is not None
                    else None
                )
                interaction = await rt.handle_user_input(
                    stt_res.text,
                    session_id=body.session_id,
                    modality="voice",
                    wait_for_completion=False,
                    doa_deg=doa_deg,
                )
                reply = str(interaction.get("reply", ""))
                chunks, first_ms = await voice.synthesize_chunks(reply, strict=True)
                chunk_dicts = [c.model_dump() for c in chunks]
                if cfg.hardware_playback_enabled:
                    await audio_hw.play_tts_chunks(chunk_dicts, output_device=cfg.audio_output_device, volume_percent=cfg.playback_volume_percent)
                result["reply"] = reply
                result["tts_chunks"] = chunk_dicts
                result["first_voice_response_ms"] = first_ms
            return result
        except Exception as exc:
            return {"ok": False, "error": rt.secrets.redact_text(str(exc))}

    @app.get("/api/v1/voice/test")
    async def test_voice_services() -> dict[str, Any]:
        res = await voice.test_services()
        if voice.config.doa_enabled:
            res["doa"] = (await audio_hw.read_doa(cfg=voice.config)).model_dump()
        else:
            res["doa"] = {"available": False, "enabled": False, "message": "DoA 方位检测已关闭"}
        return res

    @app.post("/api/v1/voice/test-stt")
    async def test_voice_stt(body: VoiceTestSttBody) -> dict[str, Any]:
        audio = base64.b64decode(body.audio_b64) if body.audio_b64 else b""
        try:
            res = await voice.transcribe(audio, hint_text=body.hint_text, strict=bool(audio))
            return {"ok": True, **res.model_dump()}
        except Exception as exc:
            return {"ok": False, "error": rt.secrets.redact_text(str(exc)), "text": "", "provider": voice.config.stt_provider, "latency_ms": 0}

    @app.post("/api/v1/voice/test-tts")
    async def test_voice_tts(body: VoiceTestTtsBody) -> dict[str, Any]:
        try:
            chunks, first_ms = await voice.synthesize_chunks(body.text, strict=True)
            chunk_dicts = [c.model_dump() for c in chunks]
            if body.play_on_hardware:
                await audio_hw.play_tts_chunks(
                    chunk_dicts, output_device=voice.config.audio_output_device, volume_percent=voice.config.playback_volume_percent
                )
            return {
                "ok": True,
                "chunks": chunk_dicts,
                "first_voice_response_ms": first_ms,
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": rt.secrets.redact_text(str(exc)),
                "chunks": [],
                "first_voice_response_ms": None,
            }

    @app.post("/api/v1/voice/barge-in")
    async def voice_barge_in() -> dict[str, Any]:
        interrupted = voice.interrupt_tts() or audio_hw.stop_playback()
        return {"ok": True, "interrupted": interrupted}

    # --- 3.5 Pluggable Agent Harness, MCP Server, Context Builder & Atomic Tools ---

    @app.get("/api/v1/agent/config")
    async def get_agent_config() -> dict[str, Any]:
        return await rt.agent_gateway.status_snapshot()

    @app.put("/api/v1/agent/harness")
    async def switch_agent_harness(body: HarnessSwitchBody) -> dict[str, Any]:
        try:
            res = await rt.agent_gateway.switch_harness(
                body.harness_id,
                task_policy=body.task_policy,
                reason=body.reason,
            )
            rt.log_buffer.record(
                level="INFO",
                category="agent",
                message=(
                    f"Switched Agent Harness: {res['previous_harness']} -> {res['active_harness']} "
                    f"(epoch={res['lease_epoch']}, policy={body.task_policy})"
                ),
            )
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/v1/agent/config")
    async def update_agent_config(body: AgentConfigUpdateBody) -> dict[str, Any]:
        rt.agent_gateway.update_config(
            updates={
                "dual_loop_enabled": body.dual_loop_enabled,
                "foreground_model": body.foreground_model,
                "foreground_max_steps": body.foreground_max_steps,
                "foreground_timeout_sec": body.foreground_timeout_sec,
                "subagent_default_max_steps": body.subagent_default_max_steps,
                "subagent_default_timeout_sec": body.subagent_default_timeout_sec,
                "prefer_plan_for_multi_step": body.prefer_plan_for_multi_step,
                "local_fast_stop_enabled": body.local_fast_stop_enabled,
                "wakeup_on_replan": body.wakeup_on_replan,
                "wakeup_on_task_failure": body.wakeup_on_task_failure,
                "max_history_turns": body.max_history_turns,
            },
            harness_updates=body.harnesses,
            harness_api_keys=body.harness_api_keys,
        )
        return {"ok": True, **(await rt.agent_gateway.status_snapshot())}

    @app.get("/api/v1/agent/subagent")
    async def get_subagent_status() -> dict[str, Any]:
        return rt.agent_gateway.subagents.status_snapshot()

    @app.post("/api/v1/agent/subagent/cancel")
    async def cancel_subagent_job(body: SubagentCancelBody | None = None) -> dict[str, Any]:
        req = body or SubagentCancelBody()
        res = await rt.agent_gateway.subagents.cancel(
            job_id=req.job_id,
            reason=req.reason,
            stop_robot=req.stop_robot,
        )
        return {**res, "subagent": rt.agent_gateway.subagents.status_snapshot()}

    @app.post("/api/v1/agent/subagent/steer")
    async def steer_subagent_job(body: SubagentSteerBody) -> dict[str, Any]:
        res = await rt.agent_gateway.subagents.steer(body.hint, job_id=body.job_id)
        return {**res, "subagent": rt.agent_gateway.subagents.status_snapshot()}

    @app.post("/api/v1/agent/harnesses/{harness_id}/test")
    async def test_agent_harness(harness_id: str) -> dict[str, Any]:
        adapter = rt.agent_gateway.registry.get(harness_id)
        if adapter is None:
            raise HTTPException(status_code=404, detail=f"Unknown harness '{harness_id}'")
        prof = rt.agent_gateway.config.harnesses.get(harness_id)
        from rebot_agent.core.config import HarnessProfileConfig

        health = await adapter.health_check(prof or HarnessProfileConfig())
        return {"ok": health.ready, "health": health.model_dump()}

    @app.post("/api/v1/agent/sessions/{session_id}/interrupt")
    async def interrupt_agent_session(session_id: str) -> dict[str, Any]:
        await rt.agent_gateway.interrupt_session(session_id, reason="web_interrupt")
        return {"ok": True, "session_id": session_id}

    @app.get("/api/v1/context/preview")
    async def preview_agent_context(
        session_id: str = Query(default="web_debug"),
        channel: str = Query(default="web"),
        text: str = Query(default=""),
    ) -> dict[str, Any]:
        return await rt.agent_gateway.preview_context(
            session_id=session_id,
            channel=channel,
            user_text=text,
        )

    @app.get("/api/v1/mcp/status")
    async def get_mcp_status() -> dict[str, Any]:
        return {
            **rt.mcp_server.status_snapshot(),
            "tokens": rt.mcp_server.tokens.list_external_tokens(),
        }

    @app.get("/api/v1/mcp/tokens")
    async def list_mcp_tokens() -> dict[str, Any]:
        return {"tokens": rt.mcp_server.tokens.list_external_tokens()}

    @app.post("/api/v1/mcp/tokens")
    async def create_mcp_token(body: McpTokenCreateBody) -> dict[str, Any]:
        try:
            scope = LeaseScope(body.scope)
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail="scope must be read_only, standard, or full_motion"
            ) from exc
        raw_token, meta = rt.mcp_server.tokens.issue_external_token(label=body.label, scope=scope)
        rt.log_buffer.record(
            level="INFO",
            category="mcp",
            message=f"Issued external MCP token '{meta['token_id']}' (label={meta['label']}, scope={scope.value})",
        )
        return {
            "ok": True,
            "token": raw_token,  # Shown ONCE on creation; only SHA-256 hash stored on disk
            "record": meta,
            "mcp_url": rt.mcp_server.mcp_url,
        }

    @app.delete("/api/v1/mcp/tokens/{token_id}")
    async def revoke_mcp_token(token_id: str) -> dict[str, Any]:
        removed = rt.mcp_server.tokens.revoke_external_token(token_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Token '{token_id}' not found")
        return {"ok": True, "revoked": token_id}

    @app.get("/api/v1/hardware/profile")
    async def get_hardware_profile() -> dict[str, Any]:
        snap = rt.hardware_profile.refresh_world_snapshot()
        return {
            "hardware_profile": snap.model_dump(),
            "unavailable_tools": rt.tool_registry.list_unavailable_for_hardware(),
            "tool_visibility_policy": rt.config.mcp.tool_visibility_policy,
        }

    @app.put("/api/v1/hardware/profile")
    async def update_hardware_profile(body: HardwareProfileUpdateBody) -> dict[str, Any]:
        try:
            snap = rt.hardware_profile.update_peripherals(
                body.peripherals, replace_all=body.replace_all
            )
            rt.log_buffer.record(
                level="INFO",
                category="hardware",
                message=f"Updated hardware profile: {snap.summary_text}",
            )
            return {
                "ok": True,
                "hardware_profile": snap.model_dump(),
                "unavailable_tools": rt.tool_registry.list_unavailable_for_hardware(),
            }
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/v1/hardware/profile/{peripheral_id}")
    async def delete_hardware_peripheral(peripheral_id: str) -> dict[str, Any]:
        try:
            snap = rt.hardware_profile.remove_peripheral(peripheral_id)
            return {
                "ok": True,
                "hardware_profile": snap.model_dump(),
                "unavailable_tools": rt.tool_registry.list_unavailable_for_hardware(),
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/hardware/probe")
    async def probe_hardware_peripherals() -> dict[str, Any]:
        return rt.hardware_profile.probe_peripherals(
            camera_manager=rt.calibration.camera,
            voice_config=voice.config,
        )

    @app.post("/api/v1/hardware/profile/reset")
    async def reset_hardware_profile() -> dict[str, Any]:
        snap = rt.hardware_profile.reset_to_default()
        await asyncio.to_thread(rt.robot_runtime.cameras.connect_all)
        rt.robot_runtime.capabilities.sync_dynamic_providers()
        if rt.config.calibration.allow_nominal_extrinsics:
            rt.calibration.load_persisted_calibration()
        rt.skill_manager.refresh(notify=True)
        return {
            "ok": True,
            "hardware_profile": snap.model_dump(),
            "unavailable_tools": rt.tool_registry.list_unavailable_for_hardware(),
        }

    # --- 3.65 Per-Motor Telemetry, Zero Calibration & Reconnect ---

    @app.get("/api/v1/hardware/arm/motors")
    async def get_arm_motors() -> dict[str, Any]:
        diag = await asyncio.to_thread(rt.robot.read_motor_diagnostics)
        if not diag.get("connect_error") and rt.robot_runtime.robot_connect_error:
            diag["connect_error"] = rt.robot_runtime.robot_connect_error
        diag["safety_state"] = rt.safety.state.value
        diag["layer1_verified"] = bool(rt.config.hardware.layer1_safety_record.verified)
        return diag

    @app.post("/api/v1/hardware/arm/probe")
    async def probe_arm_motors(body: ArmProbeBody | None = None) -> dict[str, Any]:
        port = body.serial_port if body is not None else None
        try:
            diag = await asyncio.to_thread(rt.robot.probe_read_only, serial_port=port)
            if not diag.get("connect_error") and rt.robot_runtime.robot_connect_error:
                diag["connect_error"] = rt.robot_runtime.robot_connect_error
            diag["safety_state"] = rt.safety.state.value
            diag["layer1_verified"] = bool(rt.config.hardware.layer1_safety_record.verified)
            return {"ok": True, "diagnostics": diag}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"只读探测电机状态失败：{exc}") from exc

    @app.post("/api/v1/hardware/arm/reconnect")
    async def reconnect_arm(body: ArmReconnectBody | None = None) -> dict[str, Any]:
        port = body.serial_port if body is not None else None
        return await rt.robot_runtime.reconnect_robot(serial_port=port)

    @app.post("/api/v1/hardware/arm/torque")
    async def set_arm_torque(body: ArmTorqueBody) -> dict[str, Any]:
        if not body.enabled and not body.confirm_arm_supported:
            raise HTTPException(
                status_code=400,
                detail="释放电机力矩前必须确认机械臂已被扶稳或处于安全折叠位（confirm_arm_supported=true）。",
            )
        try:
            if not body.enabled:
                await rt.executor.soft_stop_all(reason="Operator disabled motor torque for zero calibration")
                rt.safety.block_motion("Motor torque disabled for zero calibration")
            res = await asyncio.to_thread(rt.robot.set_torque_enabled, body.enabled)
            if body.enabled and res.get("ok"):
                rt.robot_runtime.robot_connect_error = None
                rt.safety.unblock_motion()
                if rt.safety.state.value in ("FAULT_STOP", "RECOVERY_REQUIRED"):
                    try:
                        reset_ok, reset_msg = await asyncio.to_thread(
                            rt.safety.reset_safety,
                            operator="torque_reenable",
                            reason="Operator re-enabled motor torque after zero calibration",
                        )
                        res["safety_reset_ok"] = reset_ok
                        res["safety_reset_message"] = reset_msg
                        if not reset_ok:
                            logger.warning("Safety reset after torque re-enable returned False: %s", reset_msg)
                    except Exception as exc:
                        logger.warning("Safety reset after torque re-enable raised error: %s", exc)
                        res["safety_reset_ok"] = False
                        res["safety_reset_message"] = str(exc)
                res["safety_state"] = rt.safety.state.value
            rt.hardware_profile.refresh_world_snapshot()
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/hardware/arm/zero")
    async def zero_arm_joints(body: ArmZeroBody) -> dict[str, Any]:
        if not body.confirm_zero:
            raise HTTPException(
                status_code=400,
                detail="执行电机校零前必须显式确认（confirm_zero=true），并确保机械臂已摆正至零点姿态。",
            )
        try:
            await rt.executor.soft_stop_all(reason="Operator requested joint zero calibration")
            rt.safety.block_motion("Zero calibration in progress (motors disabled)")
            res = await asyncio.to_thread(
                rt.robot.zero_joints,
                body.joints,
                serial_port=body.serial_port,
            )
            rt.world.update_arm_state(rt.robot.read_arm_state())
            rt.world.update_gripper_feedback(rt.robot.read_gripper_feedback())
            await rt.event_bus.publish(
                "hardware.zero_calibrated",
                {
                    "ok": res.get("ok", False),
                    "zeroed_joints": res.get("zeroed_joints", []),
                },
                source="api",
            )
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"校零失败：{exc}") from exc

    @app.post("/api/v1/hardware/arm/gripper-calibration")
    async def calibrate_gripper(body: GripperCalibBody) -> dict[str, Any]:
        if body.endpoint not in ("closed", "open"):
            raise HTTPException(status_code=400, detail="endpoint 必须为 'closed' 或 'open'。")
        try:
            res = await asyncio.to_thread(
                rt.robot.calibrate_gripper_endpoint,
                body.endpoint,
                rad=body.rad,
            )
            rt.world.update_gripper_feedback(rt.robot.read_gripper_feedback())
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/v1/hardware/arm/speed")
    async def update_arm_speed(body: ArmSpeedBody) -> dict[str, Any]:
        try:
            res = await asyncio.to_thread(
                rt.robot.set_motion_speed_config,
                default_joint_velocity_rad_s=body.default_joint_velocity_rad_s,
            )
            if not res.get("ok"):
                raise HTTPException(status_code=400, detail=str(res.get("message") or "速度更新失败"))
            diag = res.get("diagnostics")
            if isinstance(diag, dict):
                if not diag.get("connect_error") and rt.robot_runtime.robot_connect_error:
                    diag["connect_error"] = rt.robot_runtime.robot_connect_error
                diag["safety_state"] = rt.safety.state.value
                diag["layer1_verified"] = bool(rt.config.hardware.layer1_safety_record.verified)
            scfg = res.get("speed_config") or {}
            rt.log_buffer.record(
                level="INFO",
                category="hardware",
                message=(
                    f"Updated arm baseline joint speed: "
                    f"{scfg.get('default_joint_velocity_rad_s')} rad/s "
                    f"(max_safe={scfg.get('max_safe_joint_velocity_rad_s')} rad/s)"
                ),
            )
            await rt.event_bus.publish(
                "hardware.speed_updated",
                {"speed_config": scfg},
                source="api",
            )
            return res
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- 3.66 USB Camera Device Configuration & Live Snapshot Capture ---

    @app.get("/api/v1/hardware/camera")
    async def get_hardware_camera() -> dict[str, Any]:
        hw_snap = rt.hardware_profile.refresh_world_snapshot()
        cam_p = hw_snap.peripherals.get("camera")
        usb_devices = await asyncio.to_thread(list_usb_video_devices)
        depth_devices = await asyncio.to_thread(rt.robot_runtime.depth_cameras.discover_devices)
        depth_status = rt.robot_runtime.depth_cameras.status_snapshot()
        return {
            "camera_config": rt.calibration.camera.config.model_dump(),
            "camera_stats": rt.calibration.camera.get_live_stream_stats(),
            "usb_devices": usb_devices,
            "depth_cameras": [d.model_dump() for d in depth_devices],
            "depth_status": depth_status,
            "camera_installed": bool(cam_p.installed) if cam_p else False,
            "camera_status": cam_p.status if cam_p else "not_installed",
            "is_simulation": bool(rt.robot.is_simulation),
        }

    @app.put("/api/v1/hardware/camera")
    async def update_hardware_camera(body: CameraConfigUpdateBody) -> dict[str, Any]:
        updates = body.model_dump(exclude_none=True)
        try:
            cfg = rt.calibration.update_camera_config(updates)
            if hasattr(rt.robot, "_usb_cam_cache_at"):
                rt.robot._usb_cam_cache_at = 0.0  # type: ignore[attr-defined]
            rt.hardware_profile.probe_peripherals(
                camera_manager=rt.calibration.camera,
                voice_config=voice.config,
            )
            hw_snap = rt.hardware_profile.refresh_world_snapshot()
            cam_p = hw_snap.peripherals.get("camera")
            usb_devices = await asyncio.to_thread(list_usb_video_devices)
            depth_devices = await asyncio.to_thread(rt.robot_runtime.depth_cameras.discover_devices)
            depth_status = rt.robot_runtime.depth_cameras.status_snapshot()
            rt.log_buffer.record(
                level="INFO",
                category="hardware",
                message=(
                    f"Updated camera config: source={cfg.source_type.value}, "
                    f"left_device={cfg.left_device}, depth_driver={cfg.depth_driver or 'auto'}, "
                    f"{cfg.width}x{cfg.height}@{cfg.fps}fps"
                ),
            )
            return {
                "ok": True,
                "camera_config": cfg.model_dump(),
                "camera_stats": rt.calibration.camera.get_live_stream_stats(),
                "usb_devices": usb_devices,
                "depth_cameras": [d.model_dump() for d in depth_devices],
                "depth_status": depth_status,
                "camera_installed": bool(cam_p.installed) if cam_p else False,
                "camera_status": cam_p.status if cam_p else "not_installed",
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _sync_legacy_calibration_camera(preferred_camera_id: str | None = None) -> None:
        """Keep legacy `StereoCameraManager` aligned with the primary installed camera peripheral."""
        periphs = [p for p in rt.hardware_profile.list_peripheral_configs() if p.kind == "camera" and p.installed]
        if not periphs:
            return
        target = None
        if preferred_camera_id:
            target = next((p for p in periphs if p.peripheral_id == preferred_camera_id), None)
        if target is None:
            target = next((p for p in periphs if p.peripheral_id == "camera"), periphs[0])
        if preferred_camera_id and target.peripheral_id != preferred_camera_id:
            return
        # Only sync legacy camera_config when modifying the primary wrist/default camera (or when it's the sole camera)
        if preferred_camera_id and preferred_camera_id != "camera" and len(periphs) > 1:
            return

        meta = dict(target.metadata or {})
        caps = set(target.capabilities or [])
        drv = (target.driver or "").strip().lower()
        mount = str(meta.get("mount") or ("fixed" if "fixed_camera" in caps and "wrist_camera" not in caps else "wrist")).strip().lower()
        is_depth = "depth_camera" in caps or any(
            tok in drv for tok in ("realsense", "orbbec", "ros2_rgbd", "mujoco_rgbd", "mock_rgbd", "rgbd_camera")
        )
        updates: dict[str, Any] = {
            "width": int(meta.get("width", 640)),
            "height": int(meta.get("height", 480)),
            "fps": max(1, min(60, int(meta.get("fps", 30)))),
        }
        if is_depth:
            if drv == "mujoco_wrist_rgbd" or (drv == "mujoco_rgbd" and mount == "wrist"):
                src_type = "mujoco_wrist_rgbd"
            elif drv == "mujoco_overhead_rgbd" or (drv == "mujoco_rgbd" and mount != "wrist"):
                src_type = "mujoco_overhead_rgbd"
            elif drv == "mock_rgbd":
                src_type = "mock_rgbd"
            elif "realsense" in drv or drv == "rgbd_camera":
                src_type = "realsense_rgbd"
            else:
                src_type = "depth_camera"
            updates.update(
                {
                    "source_type": src_type,
                    "camera_mode": "monocular",
                    "depth_camera_id": target.peripheral_id,
                    "depth_driver": drv or "realsense_d405",
                    "depth_serial": str(meta.get("serial_number") or ""),
                }
            )
        else:
            if drv in ("usb_sbs", "stereo_sbs"):
                src_type = "usb_sbs"
            elif drv in ("usb_dual", "stereo_dual"):
                src_type = "usb_dual"
            elif drv == "mujoco_wrist" or (drv == "mujoco_camera" and mount == "wrist"):
                src_type = "mujoco_wrist"
            elif drv == "mujoco_overhead" or (drv == "mujoco_camera" and mount != "wrist"):
                src_type = "mujoco_overhead"
            elif drv == "mujoco_side":
                src_type = "mujoco_side"
            elif drv == "mock_stereo":
                src_type = "mock_stereo"
            elif drv in ("mock_mono", "mock_rgb"):
                src_type = "mock_mono"
            else:
                src_type = "usb_mono"
            updates["source_type"] = src_type
            updates["camera_mode"] = "stereo" if src_type in ("usb_sbs", "usb_dual", "mock_stereo") else "monocular"
            if meta.get("device") is not None and str(meta.get("device")).strip() != "":
                updates["left_device"] = int(meta["device"])
            if meta.get("right_device") is not None and str(meta.get("right_device")).strip() != "":
                updates["right_device"] = int(meta["right_device"])
        try:
            rt.calibration.update_camera_config(updates, reconfigure_depth=False)
        except Exception as exc:
            logger.debug("Legacy calibration camera sync skipped: %s", exc)

    async def _build_hardware_cameras_payload() -> dict[str, Any]:
        from rebot_agent.robot_runtime.hardware_profile import CAMERA_TOPOLOGY_PRESETS

        hw_snap = rt.hardware_profile.refresh_world_snapshot()
        usb_devices = await asyncio.to_thread(list_usb_video_devices)
        depth_devices = await asyncio.to_thread(rt.robot_runtime.depth_cameras.discover_devices)
        hub_snap = rt.robot_runtime.cameras.status_snapshot()
        cam_periphs = [
            p.model_dump()
            for p in rt.hardware_profile.list_peripheral_configs()
            if p.kind == "camera"
        ]
        conflicts = rt.hardware_profile.detect_camera_conflicts()
        return {
            "camera_topology": hw_snap.camera_topology.model_dump() if hw_snap.camera_topology else None,
            "cameras": hub_snap["cameras"],
            "peripherals": cam_periphs,
            "presets": CAMERA_TOPOLOGY_PRESETS,
            "usb_devices": usb_devices,
            "depth_cameras": [d.model_dump() for d in depth_devices],
            "depth_status": hub_snap["depth"],
            "conflicts": conflicts,
            "is_simulation": bool(rt.robot.is_simulation),
        }

    @app.get("/api/v1/hardware/cameras")
    async def list_hardware_cameras() -> dict[str, Any]:
        return await _build_hardware_cameras_payload()

    @app.put("/api/v1/hardware/cameras/{camera_id}")
    async def update_single_hardware_camera(
        camera_id: str, body: MultiCameraUpdateBody
    ) -> dict[str, Any]:
        existing = next(
            (p for p in rt.hardware_profile.list_peripheral_configs() if p.peripheral_id == camera_id),
            None,
        )
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Camera peripheral '{camera_id}' not found.")

        was_depth = "depth_camera" in (existing.capabilities or [])
        was_installed = bool(existing.installed)
        meta = dict(existing.metadata or {})
        caps = [c for c in (existing.capabilities or []) if c not in ("wrist_camera", "fixed_camera", "depth_camera", "stereo_camera")]
        if "camera" not in caps:
            caps.append("camera")
        if "rgb_camera" not in caps:
            caps.append("rgb_camera")

        mount = (body.mount or str(meta.get("mount") or ("fixed" if "fixed_camera" in existing.capabilities else "wrist"))).strip().lower()
        meta["mount"] = mount
        if mount == "wrist":
            caps.append("wrist_camera")
        elif mount in ("fixed", "global", "overhead", "desk"):
            caps.append("fixed_camera")

        modality = (body.modality or ("rgbd" if was_depth else "rgb")).strip().lower()
        if modality == "rgbd":
            caps.append("depth_camera")
        elif modality == "stereo":
            caps.append("stereo_camera")

        if body.device is not None:
            meta["device"] = int(body.device)
        if body.right_device is not None:
            meta["right_device"] = int(body.right_device)
        if body.serial_number is not None:
            meta["serial_number"] = body.serial_number.strip()
        if body.camera_name is not None:
            meta["camera_name"] = body.camera_name.strip()
        if body.width is not None:
            meta["width"] = int(body.width)
        if body.height is not None:
            meta["height"] = int(body.height)
        if body.fps is not None:
            meta["fps"] = int(body.fps)
        if body.min_depth_m is not None:
            meta["min_depth_m"] = round(float(body.min_depth_m), 3)
        if body.max_depth_m is not None:
            meta["max_depth_m"] = round(float(body.max_depth_m), 3)
        if (
            meta.get("min_depth_m") is not None
            and meta.get("max_depth_m") is not None
            and float(meta["max_depth_m"]) <= float(meta["min_depth_m"])
        ):
            raise HTTPException(status_code=400, detail="最大深度量程 max_depth_m 必须大于最小深度量程 min_depth_m。")

        update_row: dict[str, Any] = {
            "peripheral_id": camera_id,
            "kind": "camera",
            "capabilities": list(dict.fromkeys(caps)),
            "metadata": meta,
        }
        if body.label is not None:
            update_row["label"] = body.label
        if body.installed is not None:
            update_row["installed"] = bool(body.installed)
        if body.driver is not None:
            update_row["driver"] = body.driver.strip()

        modality_or_install_changed = (was_depth != (modality == "rgbd")) or (
            body.installed is not None and bool(body.installed) != was_installed
        )
        try:
            rt.hardware_profile.update_peripherals(
                [update_row],
                replace_all=False,
                sync_grasp_overrides=modality_or_install_changed,
            )
            await asyncio.to_thread(rt.robot_runtime.cameras.connect_all)
            _sync_legacy_calibration_camera(camera_id)
            provider_sync = (
                rt.robot_runtime.capabilities.sync_dynamic_providers()
                if modality_or_install_changed
                else {"activated": [], "enabled": [], "disabled": []}
            )
            if rt.config.calibration.allow_nominal_extrinsics:
                rt.calibration.load_persisted_calibration()
            if not rt.robot.is_simulation:
                await asyncio.to_thread(
                    rt.hardware_profile.probe_peripherals,
                    camera_manager=rt.calibration.camera,
                    voice_config=voice.config,
                )
            rt.skill_manager.refresh(notify=True)
            payload = await _build_hardware_cameras_payload()
            rt.log_buffer.record(
                level="INFO",
                category="hardware",
                message=(
                    f"Updated camera '{camera_id}': modality={modality}, driver={update_row.get('driver', existing.driver)}, "
                    f"device={meta.get('device')}, serial={meta.get('serial_number') or 'auto'}, "
                    f"{meta.get('width', 640)}x{meta.get('height', 480)}@{meta.get('fps', 30)}fps"
                ),
            )
            return {
                "ok": True,
                "camera_id": camera_id,
                "provider_sync": provider_sync,
                **payload,
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/hardware/cameras/apply-preset")
    async def apply_hardware_camera_preset(body: CameraPresetApplyBody) -> dict[str, Any]:
        try:
            rt.hardware_profile.apply_camera_topology_preset(body.preset_id)
            await asyncio.to_thread(rt.robot_runtime.cameras.connect_all)
            _sync_legacy_calibration_camera()
            provider_sync = rt.robot_runtime.capabilities.sync_dynamic_providers()
            if rt.config.calibration.allow_nominal_extrinsics:
                rt.calibration.load_persisted_calibration()
            if not rt.robot.is_simulation:
                await asyncio.to_thread(
                    rt.hardware_profile.probe_peripherals,
                    camera_manager=rt.calibration.camera,
                    voice_config=voice.config,
                )
            rt.skill_manager.refresh(notify=True)
            payload = await _build_hardware_cameras_payload()
            rt.log_buffer.record(
                level="INFO",
                category="hardware",
                message=(
                    f"Applied camera topology preset: {body.preset_id} "
                    f"(activated={provider_sync['activated']}, enabled={provider_sync['enabled']}, disabled={provider_sync['disabled']})"
                ),
            )
            return {
                "ok": True,
                "preset_id": body.preset_id,
                "provider_sync": provider_sync,
                **payload,
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    _active_mjpeg_streams: dict[str, asyncio.Event] = {}

    def _claim_mjpeg_channel(channel: str) -> asyncio.Event:
        prev = _active_mjpeg_streams.get(channel)
        if prev is not None:
            prev.set()
        stop_evt = asyncio.Event()
        _active_mjpeg_streams[channel] = stop_evt
        return stop_evt

    def _release_mjpeg_channel(channel: str, stop_evt: asyncio.Event) -> None:
        if _active_mjpeg_streams.get(channel) is stop_evt:
            _active_mjpeg_streams.pop(channel, None)

    def _render_offline_stream_jpeg(camera_id: str, reason: str) -> bytes:
        import cv2
        import numpy as np

        canvas = np.full((360, 640, 3), 20, dtype=np.uint8)
        cv2.putText(
            canvas,
            f"Camera '{camera_id or 'auto'}' Offline",
            (28, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (96, 165, 250),
            2,
            cv2.LINE_AA,
        )
        msg = (reason or "No live frame available").encode("ascii", errors="ignore").decode("ascii").strip()
        if not msg:
            msg = "Check USB /dev/videoN or RealSense connection"
        cv2.putText(
            canvas,
            msg[:76],
            (28, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (180, 195, 210),
            1,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        return buf.tobytes() if ok else b""

    @app.get("/api/v1/hardware/camera/stream")
    async def stream_hardware_camera_by_id(
        request: Request,
        camera_id: str | None = None,
        fps: int = Query(default=15, ge=1, le=30),
        max_frames: int | None = Query(default=None, ge=1, le=1000),
    ) -> StreamingResponse:
        channel = f"hardware:{(camera_id or 'auto').strip()}"
        stop_evt = _claim_mjpeg_channel(channel)

        async def _mjpeg_gen():
            frames_sent = 0
            try:
                while not stop_evt.is_set():
                    if await request.is_disconnected():
                        break
                    t_frame = time.monotonic()
                    src = (
                        rt.robot_runtime.cameras.resolve_camera(camera_id or "auto", purpose="inspect")
                        if camera_id
                        else None
                    )
                    live = False
                    err_reason = ""
                    if src is not None:
                        jpeg, _w, _h, meta = await asyncio.to_thread(
                            src.capture_jpeg, max_width=640, jpeg_quality=78
                        )
                        live = bool(jpeg and meta.get("live", True))
                        err_reason = str(meta.get("error") or "")
                    else:
                        jpeg, meta = await asyncio.to_thread(
                            rt.calibration.camera.render_preview_jpeg, draw_corners=False
                        )
                        live = bool(jpeg and meta.get("live", False))
                        err_reason = str(meta.get("error") or "")
                    if stop_evt.is_set() or await request.is_disconnected():
                        break
                    if not jpeg:
                        jpeg = await asyncio.to_thread(
                            _render_offline_stream_jpeg, camera_id or "camera", err_reason
                        )
                    if jpeg:
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                            + jpeg
                            + b"\r\n"
                        )
                        frames_sent += 1
                        if max_frames is not None and frames_sent >= max_frames:
                            break
                    elapsed = time.monotonic() - t_frame
                    target_wait = (1.0 / max(1, fps)) if live else 0.85
                    wait_sec = max(0.02, target_wait - elapsed)
                    try:
                        await asyncio.wait_for(stop_evt.wait(), timeout=wait_sec)
                        break
                    except TimeoutError:
                        pass
            except asyncio.CancelledError:
                return
            finally:
                _release_mjpeg_channel(channel, stop_evt)

        return StreamingResponse(
            _mjpeg_gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/v1/hardware/camera/depth-preview")
    async def get_hardware_camera_depth_preview(
        camera_id: str | None = None,
        max_width: int = 640,
    ) -> Response:
        jpeg_bytes = b""
        meta: dict[str, Any] = {}
        if camera_id:
            src = rt.robot_runtime.cameras.resolve_camera(camera_id, purpose="localize_rgbd", require_depth=True)
            if src is not None:
                jpeg_bytes, meta = await asyncio.to_thread(
                    src.render_depth_preview_jpeg,
                    max_width=max(160, min(1280, int(max_width))),
                )
        if not jpeg_bytes:
            jpeg_bytes, meta = await asyncio.to_thread(
                rt.calibration.camera.render_depth_preview_jpeg,
                camera_id=camera_id,
                max_width=max(160, min(1280, int(max_width))),
            )
        if not jpeg_bytes:
            raise HTTPException(
                status_code=503,
                detail=str(meta.get("error") or "当前未获取到有效深度预览帧。"),
            )
        return Response(
            content=jpeg_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/v1/hardware/camera/capture")
    async def capture_hardware_camera(body: CameraCaptureBody | None = None) -> dict[str, Any]:
        payload = (body or CameraCaptureBody()).model_dump(exclude_none=True)
        res = await rt.robot_runtime.call_tool(
            "camera_capture",
            payload,
            caller=CallerContext(
                caller_id="web_camera_capture",
                caller_type="web",
                scope=LeaseScope.READ_ONLY,
                trusted_internal=True,
            ),
        )
        out = res.model_dump()
        cam_key = str(payload.get("camera") or "auto")
        src = rt.robot_runtime.cameras.resolve_camera(cam_key, purpose="inspect")
        out["camera_stats"] = (
            src.get_live_stream_stats() if src is not None else rt.calibration.camera.get_live_stream_stats()
        )
        return out

    @app.get("/api/v1/hardware/camera/captures/{filename}")
    async def get_camera_capture_file(filename: str) -> Response:
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ".." in filename
            or not filename.endswith((".jpg", ".png"))
        ):
            raise HTTPException(status_code=400, detail="Invalid capture filename.")
        captures_dir = resolve_captures_dir(rt).resolve()
        target = (captures_dir / filename).resolve()
        if target.parent != captures_dir or not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Capture file not found.")
        media_type = "image/png" if filename.endswith(".png") else "image/jpeg"
        return Response(
            content=target.read_bytes(),
            media_type=media_type,
            headers={"Cache-Control": "no-cache"},
        )

    # --- 3.7 Persistent Markdown Memory (MEMORY.md) ---

    @app.get("/api/v1/memory")
    async def get_memory(
        query: str = Query(default=""),
        category: str = Query(default=""),
    ) -> dict[str, Any]:
        snap = rt.memory.snapshot()
        payload = snap.model_dump()
        if query.strip() or category.strip():
            payload["entries"] = [
                e.model_dump() for e in rt.memory.search(query=query, category=category)
            ]
        return payload

    @app.post("/api/v1/memory/entries")
    async def upsert_memory_entry(body: MemoryEntryUpsertBody) -> dict[str, Any]:
        try:
            res = rt.memory.save_entry(
                content=body.content,
                category=body.category,
                source=body.source or "web",
                pinned=body.pinned,
                memory_id=body.memory_id,
            )
            rt.log_buffer.record(
                level="INFO",
                category="memory",
                message=f"Saved MEMORY.md entry '{res['entry']['memory_id']}' ({res['entry']['category']})",
            )
            return {"ok": True, **res, "memory": rt.memory.snapshot().model_dump()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/v1/memory/entries/{memory_id}")
    async def delete_memory_entry(memory_id: str) -> dict[str, Any]:
        res = rt.memory.delete_entry(memory_id=memory_id)
        if not res["deleted"]:
            raise HTTPException(status_code=404, detail=f"Memory entry '{memory_id}' not found.")
        return {"ok": True, **res, "memory": rt.memory.snapshot().model_dump()}

    @app.put("/api/v1/memory/raw")
    async def save_memory_raw(body: MemoryRawUpdateBody) -> dict[str, Any]:
        snap = rt.memory.save_raw_markdown(body.raw_markdown)
        rt.log_buffer.record(
            level="INFO",
            category="memory",
            message=f"Saved raw MEMORY.md ({snap.total_entries} entries, {snap.total_lines} lines)",
        )
        return {"ok": True, "memory": snap.model_dump()}

    @app.delete("/api/v1/memory")
    async def clear_memory_all() -> dict[str, Any]:
        snap = rt.memory.clear_all()
        rt.log_buffer.record(level="INFO", category="memory", message="Cleared MEMORY.md to default template")
        return {"ok": True, "memory": snap.model_dump()}

    @app.get("/api/v1/tools")
    async def list_tools() -> dict[str, Any]:
        return {
            "tools": rt.tool_registry.list_with_status(
                visibility_policy=rt.config.mcp.tool_visibility_policy
            ),
            "mcp_url": rt.mcp_server.mcp_url,
            "tool_visibility_policy": rt.config.mcp.tool_visibility_policy,
            "hardware_profile": rt.hardware_profile.refresh_world_snapshot().model_dump(),
        }

    @app.patch("/api/v1/tools/{tool_name}")
    async def update_tool(tool_name: str, body: ToolUpdateBody) -> dict[str, Any]:
        try:
            spec = None
            if body.enabled is not None:
                spec = rt.tool_registry.set_enabled(tool_name, body.enabled)
            if body.mcp_exposed is not None:
                spec = rt.tool_registry.set_mcp_exposed(tool_name, body.mcp_exposed)
            if spec is None:
                entry = rt.tool_registry.get(tool_name)
                if entry is None:
                    raise KeyError(f"Tool '{tool_name}' not found.")
                spec = entry.spec
            return {"ok": True, "tool": spec.model_dump()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/tools/{tool_name}/invoke")
    async def invoke_tool(tool_name: str, body: ToolInvokeBody) -> dict[str, Any]:
        res = await rt.robot_runtime.call_tool(
            tool_name,
            body.arguments,
            caller=CallerContext(
                caller_id=body.caller_id,
                caller_type="api",
                scope=LeaseScope.FULL_MOTION,
                trusted_internal=True,
            ),
            wait=body.wait,
            auto_confirm=body.auto_confirm,
        )
        return res.model_dump()

    @app.post("/api/v1/tools/{tool_name}/test")
    async def test_tool(tool_name: str, body: ToolTestBody) -> dict[str, Any]:
        res = await rt.robot_runtime.call_tool(
            tool_name,
            body.arguments,
            caller=CallerContext(
                caller_id="web_tool_tester",
                caller_type="web",
                scope=LeaseScope.FULL_MOTION,
                trusted_internal=True,
            ),
            wait=body.wait,
            auto_confirm=body.auto_confirm,
        )
        return res.model_dump()

    # --- 4. Skills Registry, SKILL.md Knowledge Library, Dynamic Package Install & Remote Skill Hub ---

    @app.get("/api/v1/skills/catalog")
    async def list_skill_catalog(include_disabled: bool = Query(default=True)) -> dict[str, Any]:
        items = rt.skill_manager.get_catalog(enabled_only=not include_disabled)
        return {"skills": [c.model_dump() for c in items]}

    @app.get("/api/v1/skills/docs/{skill_name}")
    async def get_skill_doc(skill_name: str) -> dict[str, Any]:
        entry = rt.skill_manager.load_skill(skill_name)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Skill '{skill_name}' not found.")
        payload = entry.model_dump()
        # Surface any pending (unregistered) tools referenced by hybrid workflow steps
        pending_tools: list[str] = []
        if entry.workflow and isinstance(entry.workflow.get("steps"), list):
            for st in entry.workflow["steps"]:
                if not isinstance(st, dict):
                    continue
                tname = str(st.get("skill_id") or st.get("tool") or "").strip()
                if not tname:
                    continue
                canon = rt.tool_registry.resolve_canonical_skill_id(tname)
                if rt.tool_registry.get(tname) is None and rt.tool_registry.get(canon) is None:
                    if tname not in pending_tools:
                        pending_tools.append(tname)
        payload["pending_tools"] = pending_tools
        if entry.execution_type == "learned_trajectory" or entry.origin == "learned":
            try:
                _e, raw_traj = rt.skill_manager.load_learned_trajectory(skill_name)
                payload["trajectory_summary"] = {
                    "recorded_mode": raw_traj.get("recorded_mode"),
                    "recorded_adapter": raw_traj.get("recorded_adapter"),
                    "arm_build": raw_traj.get("arm_build"),
                    "total_duration_sec": raw_traj.get("total_duration_sec"),
                    "default_speed_scale": raw_traj.get("default_speed_scale"),
                    "visual_alignment_mode": raw_traj.get("visual_alignment_mode") or "off",
                    "verify_mode": raw_traj.get("verify_mode") or "auto",
                    "wait_parameters": raw_traj.get("wait_parameters") or {},
                    "refinement_history": raw_traj.get("refinement_history") or [],
                    "segments": raw_traj.get("segments") or [],
                    "keyframes": [
                        {
                            "keyframe_id": kf.get("keyframe_id"),
                            "t_sec": kf.get("t_sec"),
                            "trigger": kf.get("trigger"),
                            "label": kf.get("label"),
                            "visual_anchor": kf.get("visual_anchor"),
                            "image_url": (
                                f"/api/v1/skills/catalog/{skill_name}/keyframes/{Path(str(kf['image_rel_path'])).name}"
                                if kf.get("image_rel_path")
                                else None
                            ),
                        }
                        for kf in (raw_traj.get("keyframes") or [])
                        if isinstance(kf, dict)
                    ],
                }
            except Exception:
                pass
        return {"skill": payload}

    @app.get("/api/v1/skills/catalog/{skill_name}/keyframes/{filename}")
    async def get_skill_keyframe_image(skill_name: str, filename: str) -> Response:
        try:
            kf_path = rt.skill_manager.resolve_keyframe_path(skill_name, filename)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        media = "image/png" if kf_path.suffix.lower() == ".png" else "image/jpeg"
        return Response(content=kf_path.read_bytes(), media_type=media)

    # --- 4.5 Kinesthetic Teaching & Unlimited Free-Drag / Zero-Gravity APIs ---

    @app.get("/api/v1/arm/drag-mode")
    async def get_drag_mode_status() -> dict[str, Any]:
        res = await rt.robot_runtime.call_tool("drag_mode", {"action": "status"})
        return {
            "ok": res.ok,
            "message": res.message,
            "drag_mode": res.data if isinstance(res.data, dict) else {},
        }

    @app.post("/api/v1/arm/drag-mode")
    async def control_drag_mode(body: DragModeActionBody) -> dict[str, Any]:
        payload = body.model_dump(exclude_none=True)
        res = await rt.agent_gateway.invoke_drag_mode_action(payload)
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=str(res.get("message") or "拖拽模式操作失败。"))
        return res

    @app.get("/api/v1/teaching/status")
    async def get_teaching_status() -> dict[str, Any]:
        return rt.teaching.status_snapshot()

    @app.post("/api/v1/teaching/start")
    async def start_teaching_session(body: TeachStartBody) -> dict[str, Any]:
        await rt.agent_gateway.subagents.cancel(reason="web_teaching_start", stop_robot=True)
        res = await rt.teaching.start_session(
            goal=body.goal,
            skill_name=body.skill_name,
            teach_mode=body.teach_mode,
            kp=body.kp,
            kd=body.kd,
            capture_keyframes=body.capture_keyframes,
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=str(res.get("message") or "无法开启示教模式。"))
        return res

    @app.post("/api/v1/teaching/gripper")
    async def teaching_control_gripper(body: TeachGripperBody) -> dict[str, Any]:
        act = body.action if body.action in ("open", "close", "half", "set", "release") else "close"
        res = await rt.teaching.control_gripper(
            act,  # type: ignore[arg-type]
            open_ratio=body.open_ratio,
            label=body.label,
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=str(res.get("message") or "示教夹爪控制失败。"))
        return res

    @app.post("/api/v1/teaching/mark")
    async def teaching_mark_step(body: TeachMarkBody) -> dict[str, Any]:
        res = await rt.teaching.mark_step(body.label)
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=str(res.get("message") or "步骤标注失败。"))
        return res

    @app.post("/api/v1/teaching/anchor")
    async def teaching_mark_anchor(body: TeachAnchorBody | None = None) -> dict[str, Any]:
        req = body or TeachAnchorBody()
        res = await rt.teaching.mark_anchor(label=req.label, target_query=req.target_query)
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=str(res.get("message") or "记录视觉锚点失败。"))
        return res

    @app.post("/api/v1/teaching/landmark")
    async def teaching_landmark(body: TeachLandmarkBody) -> dict[str, Any]:
        if body.action == "stage_approach":
            res = await rt.teaching.stage_landmark_approach()
        elif body.action == "set_approach":
            res = await rt.teaching.set_landmark_approach(body.name)
        else:
            res = await rt.teaching.mark_landmark(
                name=body.name,
                kind=body.kind,
                aliases=body.aliases,
                approach_offset_m=body.approach_offset_m,
                retract_offset_m=body.retract_offset_m,
                notes=body.notes,
                overwrite=body.overwrite,
                landmark_phase=body.landmark_phase,
            )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=str(res.get("message") or "示教空间打点失败。"))
        return res

    @app.post("/api/v1/teaching/tool-step")
    async def teaching_tool_step(body: TeachToolStepBody) -> dict[str, Any]:
        if body.action == "end":
            res = await rt.teaching.end_tool_step(label=body.label)
        elif body.action == "insert":
            res = await rt.teaching.insert_tool_step(
                tool_name=body.tool_name,
                tool_params=body.tool_params,
                param_bindings=body.param_bindings,
                label=body.label,
            )
        else:
            res = await rt.teaching.begin_tool_step(
                tool_name=body.tool_name,
                tool_params=body.tool_params,
                param_bindings=body.param_bindings,
                label=body.label,
            )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=str(res.get("message") or "示教 Tool 步骤操作失败。"))
        return res

    @app.post("/api/v1/teaching/re-teach-segment")
    async def teaching_reteach_segment(body: TeachReteachSegmentBody) -> dict[str, Any]:
        await rt.agent_gateway.subagents.cancel(reason="web_teaching_reteach", stop_robot=True)
        res = await rt.teaching.start_segment_reteach(
            skill_name=body.skill_name,
            segment_id=body.segment_id,
            kp=body.kp,
            kd=body.kd,
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=str(res.get("message") or "启动单段重教失败。"))
        return res

    @app.post("/api/v1/skills/learned/{skill_name}/optimize")
    async def optimize_learned_skill(skill_name: str, body: LearnedSkillOptimizeBody | None = None) -> dict[str, Any]:
        req = body or LearnedSkillOptimizeBody()
        try:
            return await rt.teaching.optimize_skill(
                skill_name,
                mode=req.mode,
                segment_target=req.segment_target,
                simplify_tol_rad=req.simplify_tol_rad,
                drop_short_waits_sec=req.drop_short_waits_sec,
            )
        except (KeyError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/skills/learned/{skill_name}/refine")
    async def refine_learned_skill(skill_name: str, body: LearnedSkillRefineBody) -> dict[str, Any]:
        try:
            res = await rt.teaching.refine_skill(
                skill_name,
                segment_target=body.segment_target,
                offset_xyz_m=body.offset_xyz_m,
                offset_yaw_deg=body.offset_yaw_deg,
                reset_offsets=body.reset_offsets,
                segment_speed_scale=body.segment_speed_scale,
                default_speed_scale=body.default_speed_scale,
                wait_overrides=body.wait_overrides,
                visual_alignment_mode=body.visual_alignment_mode,
                verify_mode=body.verify_mode,
                target_query=body.target_query,
                add_trigger_phrases=body.add_trigger_phrases,
                delete_segment_id=body.delete_segment_id,
                grip_force=body.grip_force,
                max_torque_nm=body.max_torque_nm,
            )
            if not res.get("ok"):
                raise HTTPException(status_code=400, detail=str(res.get("message") or "微调未生效。"))
            return res
        except (KeyError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/skills/learned/{skill_name}/rollback")
    async def rollback_learned_skill(
        skill_name: str, body: LearnedSkillRollbackBody | None = None
    ) -> dict[str, Any]:
        req = body or LearnedSkillRollbackBody()
        try:
            res = await rt.teaching.rollback_skill(skill_name, revision_id=req.revision_id)
            if not res.get("ok"):
                raise HTTPException(status_code=400, detail=str(res.get("message") or "无法撤销优化。"))
            return res
        except (KeyError, FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/teaching/wait")
    async def teaching_add_wait(body: TeachWaitBody) -> dict[str, Any]:
        res = await rt.teaching.add_wait(body.duration_sec, label=body.label)
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=str(res.get("message") or "添加等待段失败。"))
        return res

    @app.post("/api/v1/teaching/pause")
    async def teaching_pause() -> dict[str, Any]:
        res = await rt.teaching.pause_session()
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=str(res.get("message") or "暂停示教失败。"))
        return res

    @app.post("/api/v1/teaching/resume")
    async def teaching_resume() -> dict[str, Any]:
        res = await rt.teaching.resume_session()
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=str(res.get("message") or "恢复示教失败。"))
        return res

    @app.post("/api/v1/teaching/finish")
    async def teaching_finish(body: TeachFinishBody | None = None) -> dict[str, Any]:
        req = body or TeachFinishBody()
        res = await rt.teaching.finish_session(
            skill_name=req.skill_name,
            description=req.description,
            trigger_phrases=req.trigger_phrases,
            overwrite=req.overwrite,
            compile_mode=req.compile_mode,
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=str(res.get("message") or "编译保存示教技能失败。"))
        return res

    @app.post("/api/v1/teaching/cancel")
    async def teaching_cancel(body: TeachCancelBody | None = None) -> dict[str, Any]:
        req = body or TeachCancelBody()
        return await rt.teaching.cancel_session(reason=req.reason)

    @app.post("/api/v1/teaching/mock-drag")
    async def teaching_mock_drag(body: TeachMockDragBody) -> dict[str, Any]:
        res = await rt.teaching.record_mock_drag(
            joints_rad=body.joints_rad,
            pose_xyz=body.pose_xyz,
            gripper_open_ratio=body.gripper_open_ratio,
            step_label=body.step_label,
        )
        if not res.get("ok"):
            raise HTTPException(status_code=400, detail=str(res.get("message") or "仿真虚拟拖动失败。"))
        return res

    @app.post("/api/v1/skills/docs")
    async def upsert_skill_doc(body: SkillDocUpsertBody) -> dict[str, Any]:
        try:
            entry = rt.skill_manager.save_doc_skill(
                name=body.name,
                description=body.description,
                body=body.body,
                version=body.version,
                tags=body.tags,
                required_tools=body.required_tools,
                required_hardware=body.required_hardware,
                workflow=body.workflow,
                origin=body.origin,
            )
            return {"ok": True, "skill": entry.model_dump()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/v1/skills/docs/{skill_name}")
    async def delete_skill_doc(skill_name: str) -> dict[str, Any]:
        try:
            rt.skill_manager.delete_doc_skill(skill_name)
            return {"ok": True, "deleted": skill_name}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/skills/docs/{skill_name}/run")
    async def run_skill_doc_workflow(skill_name: str, body: SkillWorkflowRunBody) -> dict[str, Any]:
        res = await rt.robot_runtime.call_tool(
            "skill_manage",
            {"action": "run_workflow", "skill_name": skill_name, "params": body.params, "wait": body.wait},
            caller=CallerContext(
                caller_id="web_skill_runner",
                caller_type="web",
                scope=LeaseScope.FULL_MOTION,
                trusted_internal=True,
            ),
            auto_confirm=body.auto_confirm,
        )
        return res.model_dump()

    # --- Skill-Scoped Spatial Landmarks & Draft Staging APIs ---

    @app.get("/api/v1/landmarks/draft")
    async def get_draft_landmarks() -> dict[str, Any]:
        drafts = rt.landmarks.load_draft_landmarks()
        return {
            "scope": "draft",
            "landmarks": [lm.model_dump() for lm in drafts],
            "has_staged_approach": rt.landmarks.peek_staged_approach() is not None,
        }

    @app.post("/api/v1/landmarks/stage-approach")
    async def stage_landmark_approach() -> dict[str, Any]:
        if rt.teaching.is_active:
            res = await rt.teaching.stage_landmark_approach()
            if not res.get("ok"):
                raise HTTPException(status_code=400, detail=str(res.get("message") or "暂存预备位失败。"))
            return res
        staged = await asyncio.to_thread(rt.landmarks.stage_approach_from_robot, rt.robot)
        return {"ok": True, "staged_approach": staged, "message": "已暂存双点无碰撞进出预备位。"}

    @app.post("/api/v1/landmarks/mark")
    async def mark_draft_landmark(body: LandmarkMarkBody) -> dict[str, Any]:
        if rt.teaching.is_active:
            res = await rt.teaching.mark_landmark(
                name=body.name,
                kind=body.kind,
                aliases=body.aliases,
                approach_offset_m=body.approach_offset_m,
                retract_offset_m=body.retract_offset_m,
                notes=body.notes,
                overwrite=body.overwrite,
            )
            if not res.get("ok"):
                raise HTTPException(status_code=400, detail=str(res.get("message") or "打点失败。"))
            return res
        try:
            lm = await asyncio.to_thread(
                rt.landmarks.capture_from_robot,
                rt.robot,
                rt.world,
                name=body.name,
                kind=body.kind,
                aliases=body.aliases,
                approach_offset_m=body.approach_offset_m,
                retract_offset_m=body.retract_offset_m,
                notes=body.notes,
                consume_staged_approach=True,
            )
            saved = await asyncio.to_thread(rt.landmarks.upsert_draft_landmark, lm, overwrite=body.overwrite)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "scope": "draft", "landmark": saved.model_dump()}

    @app.delete("/api/v1/landmarks/draft/{landmark_id}")
    async def delete_draft_landmark(landmark_id: str) -> dict[str, Any]:
        deleted = await asyncio.to_thread(rt.landmarks.delete_draft_landmark, landmark_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Draft landmark '{landmark_id}' not found.")
        return {"ok": True, "deleted": landmark_id}

    @app.get("/api/v1/skills/{skill_name}/landmarks")
    async def get_skill_landmarks(skill_name: str) -> dict[str, Any]:
        entry = rt.skill_manager.load_skill(skill_name)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Skill '{skill_name}' not found.")
        lms = rt.landmarks.load_skill_landmarks(skill_name)
        return {
            "skill_name": skill_name,
            "landmarks": [lm.model_dump() for lm in lms],
            "has_staged_approach": rt.landmarks.peek_staged_approach() is not None,
        }

    @app.post("/api/v1/skills/{skill_name}/landmarks/mark")
    async def mark_skill_landmark(skill_name: str, body: LandmarkMarkBody) -> dict[str, Any]:
        try:
            lm = await asyncio.to_thread(
                rt.landmarks.capture_from_robot,
                rt.robot,
                rt.world,
                name=body.name,
                kind=body.kind,
                aliases=body.aliases,
                approach_offset_m=body.approach_offset_m,
                retract_offset_m=body.retract_offset_m,
                notes=body.notes,
                consume_staged_approach=True,
            )
            saved = await asyncio.to_thread(
                rt.landmarks.upsert_skill_landmark,
                skill_name,
                lm,
                overwrite=body.overwrite,
            )
            rt.skill_manager.refresh(notify=True)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "skill_name": skill_name, "landmark": saved.model_dump()}

    @app.post("/api/v1/skills/{skill_name}/landmarks/{landmark_id}/set-approach")
    async def set_skill_landmark_approach(skill_name: str, landmark_id: str) -> dict[str, Any]:
        try:
            updated = await asyncio.to_thread(
                rt.landmarks.set_approach_from_robot,
                rt.robot,
                landmark_id,
                skill_name=skill_name,
            )
            rt.skill_manager.refresh(notify=True)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "skill_name": skill_name, "landmark": updated.model_dump()}

    @app.delete("/api/v1/skills/{skill_name}/landmarks/{landmark_id}")
    async def delete_skill_landmark(skill_name: str, landmark_id: str) -> dict[str, Any]:
        try:
            deleted = await asyncio.to_thread(rt.landmarks.delete_skill_landmark, skill_name, landmark_id)
            if not deleted:
                raise HTTPException(status_code=404, detail=f"Landmark '{landmark_id}' not found in '{skill_name}'.")
            rt.skill_manager.refresh(notify=True)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"ok": True, "skill_name": skill_name, "deleted": landmark_id}

    @app.post("/api/v1/skills/{skill_name}/landmarks/{landmark_id}/goto")
    async def goto_skill_landmark(
        skill_name: str, landmark_id: str, body: LandmarkGotoBody | None = None
    ) -> dict[str, Any]:
        req = body or LandmarkGotoBody()
        res = await rt.robot_runtime.call_tool(
            "arm_control",
            {
                "action": "goto_landmark",
                "skill_name": skill_name,
                "landmark": landmark_id,
                "landmark_phase": req.landmark_phase,
                "speed_scale": req.speed_scale,
                "apply_gripper": req.apply_gripper,
                "allow_cross_mode": req.allow_cross_mode,
            },
            caller=CallerContext(
                caller_id="web_landmark_goto",
                caller_type="web",
                scope=LeaseScope.FULL_MOTION,
                trusted_internal=True,
            ),
            wait=req.wait,
        )
        return res.model_dump()

    @app.get("/api/v1/skills")
    async def list_skills() -> dict[str, Any]:
        return {
            "skills": rt.skills.list_with_status(),
            "registry_config": rt.remote_skills.config_summary(),
        }

    @app.post("/api/v1/skills/install/upload")
    async def upload_install_skill(
        file: Annotated[UploadFile, File(...)],
        allow_override: Annotated[bool, Form()] = True,
    ) -> dict[str, Any]:
        if not rt.config.skills.allow_upload_install:
            raise HTTPException(status_code=403, detail="Web upload installation is disabled.")
        if not file.filename or not file.filename.lower().endswith(".zip"):
            raise HTTPException(status_code=400, detail="请上传标准 .zip 技能包文件。")
        raw = await file.read()
        try:
            res = rt.skill_packages.install_from_zip_bytes(
                raw,
                origin="uploaded",
                source_url=f"upload://{file.filename}",
                allow_override=allow_override,
            )
            rt.skill_manager.refresh(notify=True)
            rt.log_buffer.record(
                level="INFO",
                category="skill",
                message=f"Uploaded & installed skill '{res['skill']['skill_id']}' v{res['skill']['version']}",
            )
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"安装失败: {exc}") from exc

    @app.get("/api/v1/skills/remote/catalog")
    async def get_remote_skill_catalog() -> dict[str, Any]:
        try:
            catalog = await rt.remote_skills.fetch_catalog()
            return {**catalog, "config": rt.remote_skills.config_summary()}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"拉取技能服务器目录失败: {exc}") from exc

    @app.put("/api/v1/skills/remote/config")
    async def update_remote_skill_config(body: RemoteRegistryConfigBody) -> dict[str, Any]:
        summary = rt.remote_skills.update_config(
            registry_url=body.registry_url,
            publish_url=body.publish_url,
            api_token=body.api_token,
        )
        return {"ok": True, "config": summary}

    @app.post("/api/v1/skills/install/remote")
    async def install_remote_skill(body: RemoteInstallBody) -> dict[str, Any]:
        try:
            res = await rt.remote_skills.install_from_remote(
                body.skill_id, allow_override=body.allow_override
            )
            rt.skill_manager.refresh(notify=True)
            rt.log_buffer.record(
                level="INFO",
                category="skill",
                message=f"Installed remote skill '{res['skill']['skill_id']}' v{res['skill']['version']}",
            )
            return res
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"从服务器安装失败: {exc}") from exc

    @app.get("/api/v1/skills/{skill_id:path}/export")
    async def export_skill_package(skill_id: str) -> Response:
        try:
            data, filename = rt.skill_packages.export_installed_zip(skill_id)
            return Response(
                content=data,
                media_type="application/zip",
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/skills/{skill_id:path}/publish")
    async def publish_skill_package(skill_id: str) -> dict[str, Any]:
        try:
            return await rt.remote_skills.publish_installed_skill(skill_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"上传技能包至服务器失败: {exc}") from exc

    @app.post("/api/v1/skills/{skill_id:path}/test")
    async def test_skill(skill_id: str, body: SkillTestBody) -> dict[str, Any]:
        res = await rt.skills.test_skill(
            skill_id,
            body.params,
            world=rt.world,
            robot=rt.robot,
            safety=rt.safety,
            observation=rt.observation,
            event_bus=rt.event_bus,
            metrics=rt.metrics,
        )
        return res.model_dump()

    @app.patch("/api/v1/skills/{skill_id:path}")
    async def toggle_skill(skill_id: str, body: SkillToggleBody) -> dict[str, Any]:
        try:
            manifest = rt.skills.set_enabled(skill_id, body.enabled)
            return {"ok": True, "skill": manifest.model_dump()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/v1/skills/{skill_id:path}")
    async def uninstall_skill(skill_id: str) -> dict[str, Any]:
        try:
            res = rt.skill_packages.uninstall(skill_id)
            rt.skill_manager.refresh(notify=True)
            rt.log_buffer.record(
                level="INFO",
                category="skill",
                message=f"Uninstalled skill '{skill_id}' (restored_builtin={res['restored_builtin']})",
            )
            return res
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- 5. Task Planning, Execution & History Management ---

    @app.get("/api/v1/tasks")
    async def list_tasks(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        live = [t.model_dump() for t in rt.executor.list_tasks(limit=limit)]
        live_ids = {t["task_id"] for t in live}
        persisted = [t for t in await repo.list_tasks(limit=limit) if t["task_id"] not in live_ids]
        combined = sorted(live + persisted, key=lambda x: x.get("created_at", 0), reverse=True)[:limit]
        return {"tasks": combined}

    @app.get("/api/v1/tasks/{task_id}")
    async def get_task(task_id: str) -> dict[str, Any]:
        rec = rt.executor.get_task(task_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Task not found")
        return rec.model_dump()

    @app.post("/api/v1/tasks/{task_id}/cancel")
    async def cancel_task(task_id: str) -> dict[str, Any]:
        try:
            rec = await rt.executor.cancel_task(task_id, reason="Cancelled via Web Console")
            return rec.model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/tasks/{task_id}/pause")
    async def pause_task(task_id: str) -> dict[str, Any]:
        try:
            rec = await rt.executor.pause_task(task_id)
            return rec.model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/tasks/{task_id}/resume")
    async def resume_task(task_id: str) -> dict[str, Any]:
        try:
            ok, msg, rec = await rt.executor.resume_task(task_id)
            return {"ok": ok, "message": msg, "task": rec.model_dump()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/tasks/{task_id}/confirm")
    async def confirm_task(task_id: str, body: ConfirmTaskBody) -> dict[str, Any]:
        try:
            rec = await rt.executor.confirm_task(task_id, approved=body.approved)
            return rec.model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --- 6. Interactive Debugging (Text & Voice) ---

    @app.post("/api/v1/interact/text")
    async def interact_text(body: InteractTextBody) -> dict[str, Any]:
        return await rt.handle_user_input(
            body.text,
            session_id=body.session_id,
            modality="text",
            auto_confirm=body.auto_confirm,
            wait_for_completion=body.wait_for_completion,
        )

    @app.post("/api/v1/interact/stream")
    async def interact_stream(body: InteractTextBody) -> StreamingResponse:
        return StreamingResponse(
            rt.web_channel.stream_sse(
                body.text,
                session_id=body.session_id,
                auto_confirm=body.auto_confirm,
                wait_for_completion=body.wait_for_completion,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    @app.post("/api/v1/interact/voice")
    async def interact_voice(body: InteractVoiceBody) -> dict[str, Any]:
        audio = base64.b64decode(body.audio_b64) if body.audio_b64 else b""
        return await voice_channel.process_voice_turn(
            audio_bytes=audio,
            transcript_hint=body.transcript_hint,
            session_id=body.session_id,
            auto_confirm=body.auto_confirm,
            wait_for_completion=body.wait_for_completion,
        )

    @app.get("/api/v1/interact/traces/{session_id}")
    async def get_traces(session_id: str) -> dict[str, Any]:
        return {
            "session_id": session_id,
            "traces": rt.conversations.get_traces(session_id),
            "history": [t.model_dump() for t in rt.conversations.get_history(session_id)],
        }

    # --- 7. Safety Supervision & Structured Redacted Logs ---

    @app.get("/api/v1/safety/status")
    async def get_safety_status() -> dict[str, Any]:
        persisted_incidents = await repo.list_safety_incidents(limit=50)
        snap = rt.safety.status_snapshot()
        snap["persisted_incidents"] = persisted_incidents
        return snap

    @app.post("/api/v1/safety/soft-stop")
    async def safety_soft_stop(body: SafetyActionBody) -> dict[str, Any]:
        stopped = await rt.executor.soft_stop_all(reason=f"Soft-stop by {body.operator}: {body.reason}")
        return {
            "ok": True,
            "stopped_tasks": [t.task_id for t in stopped],
            "safety": rt.safety.status_snapshot(),
        }

    @app.post("/api/v1/safety/estop")
    async def safety_estop(body: SafetyActionBody) -> dict[str, Any]:
        incident = rt.safety.trigger_estop(f"web:{body.operator}", body.reason)
        return {
            "ok": True,
            "incident": incident.model_dump(),
            "safety": rt.safety.status_snapshot(),
        }

    @app.post("/api/v1/safety/reset")
    async def safety_reset(body: SafetyActionBody) -> dict[str, Any]:
        # In simulation mode, release virtual hardware E-Stop only if explicitly cleared or simulated
        ok, msg = rt.safety.reset_safety(operator=body.operator, reason=body.reason)
        return {"ok": ok, "message": msg, "safety": rt.safety.status_snapshot()}

    @app.post("/api/v1/safety/sim-obstacle")
    async def sim_obstacle(body: SimObstacleBody) -> dict[str, Any]:
        if not isinstance(rt.robot, MockRobotAdapter):
            raise HTTPException(status_code=400, detail="Only available in simulation mode.")
        if body.action == "clear":
            rt.robot.clear_obstacles()
        else:
            rt.robot.inject_obstacle(body.distance_m)
        await asyncio.sleep(0.05)
        return {"ok": True, "safety": rt.safety.status_snapshot()}

    @app.post("/api/v1/safety/sim-reset-scene")
    async def sim_reset_scene() -> dict[str, Any]:
        if not isinstance(rt.robot, MockRobotAdapter):
            raise HTTPException(status_code=400, detail="Only available in simulation mode.")
        rt.robot.inject_hardware_estop(False)
        rt.robot.reset_scene()
        rt.safety.reset_safety(operator="sim_reset", reason="scene_reset")
        await asyncio.to_thread(rt.observation.observe_objects, replace_all=True)
        return {"ok": True, "world": rt.world.snapshot().model_dump(), "safety": rt.safety.status_snapshot()}

    @app.get("/api/v1/logs")
    async def get_logs(
        category: str | None = None,
        level: str | None = None,
        search: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        entries = rt.log_buffer.query(category=category, level=level, search=search, limit=limit)
        return {"logs": [e.model_dump() for e in entries]}

    # --- 7.5 Monocular/Stereo Camera Preview & ChArUco Intrinsics / Stereo / Hand-Eye Calibration ---

    @app.get("/api/v1/calibration/status")
    async def get_calibration_status(camera_id: str | None = None) -> dict[str, Any]:
        return rt.calibration.status_summary(camera_id=camera_id)

    @app.put("/api/v1/calibration/camera/config")
    async def update_calibration_camera_config(body: CameraConfigUpdateBody) -> dict[str, Any]:
        updates = body.model_dump(exclude_none=True)
        try:
            cfg = rt.calibration.update_camera_config(updates)
            return {"ok": True, "camera_config": cfg.model_dump()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/calibration/board/image")
    async def get_charuco_board_image(download: bool = True) -> Response:
        cfg = rt.calibration.camera.config
        png_bytes = await asyncio.to_thread(rt.calibration.generate_board_png)
        disposition = "attachment" if download else "inline"
        filename = f"charuco_{cfg.squares_x}x{cfg.squares_y}_{cfg.aruco_dict.value}.png"
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Content-Disposition": f'{disposition}; filename="{filename}"'},
        )

    @app.get("/api/v1/calibration/camera/frame")
    async def get_calibration_camera_frame(
        overlay: bool | None = None, camera_id: str | None = None
    ) -> Response:
        jpeg, _ = await asyncio.to_thread(
            rt.calibration.render_preview_jpeg, camera_id=camera_id, draw_corners=overlay
        )
        return Response(content=jpeg, media_type="image/jpeg")

    @app.get("/api/v1/calibration/camera/stream")
    async def stream_calibration_camera(
        request: Request,
        overlay: bool | None = None,
        camera_id: str | None = None,
        max_frames: int | None = Query(default=None, ge=1, le=1000),
    ) -> StreamingResponse:
        channel = "calibration:preview"
        stop_evt = _claim_mjpeg_channel(channel)

        async def _mjpeg_gen():
            frames_sent = 0
            try:
                while not stop_evt.is_set():
                    if await request.is_disconnected():
                        break
                    t_frame = time.monotonic()
                    fps = max(1, min(15, rt.calibration.camera.config.fps))
                    jpeg, meta = await asyncio.to_thread(
                        rt.calibration.render_preview_jpeg,
                        camera_id=camera_id,
                        draw_corners=overlay,
                    )
                    if stop_evt.is_set() or await request.is_disconnected():
                        break
                    if jpeg:
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                            + jpeg
                            + b"\r\n"
                        )
                        frames_sent += 1
                        if max_frames is not None and frames_sent >= max_frames:
                            break
                    elapsed = time.monotonic() - t_frame
                    target_wait = (1.0 / fps) if meta.get("live", False) else 0.75
                    wait_sec = max(0.02, target_wait - elapsed)
                    try:
                        await asyncio.wait_for(stop_evt.wait(), timeout=wait_sec)
                        break
                    except TimeoutError:
                        pass
            except asyncio.CancelledError:
                return
            finally:
                _release_mjpeg_channel(channel, stop_evt)

        return StreamingResponse(
            _mjpeg_gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/v1/calibration/eye-to-hand/board-action")
    async def eye_to_hand_board_action(body: EyeToHandBoardActionBody) -> dict[str, Any]:
        try:
            res = await rt.calibration.eye_to_hand_board_action(
                action=body.action,
                camera_id=body.camera_id,
                board_orientation=body.board_orientation,
                board_center_x_m=body.board_center_x_m,
                board_center_y_m=body.board_center_y_m,
                speed_scale=body.speed_scale,
                confirm_holding_board=body.confirm_holding_board,
            )
            rt.log_buffer.record(
                level="INFO",
                category="system",
                message=(
                    f"Eye-to-Hand board action '{body.action}' completed "
                    f"(camera={res.get('camera_id')}, orientation={body.board_orientation.value}, "
                    f"stage={res.get('stage')})"
                ),
            )
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/v1/calibration/capture/auto")
    async def start_auto_calibration_capture(body: CalibrationCaptureRequest) -> dict[str, Any]:
        try:
            sess = await rt.calibration.start_auto_capture(body)
            rt.log_buffer.record(
                level="INFO",
                category="system",
                message=(
                    f"Started automated ChArUco calibration capture "
                    f"({sess.camera_mode.value}, {body.num_samples} samples, {body.hand_eye_mode.value})"
                ),
            )
            return {"ok": True, "session": sess.model_dump()}
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/v1/calibration/capture/cancel")
    async def cancel_auto_calibration_capture() -> dict[str, Any]:
        sess = await rt.calibration.cancel_capture()
        return {"ok": True, "session": sess.model_dump() if sess else None}

    @app.post("/api/v1/calibration/capture/single")
    async def capture_single_calibration_sample(body: SingleCaptureBody) -> dict[str, Any]:
        try:
            sess, sample = await rt.calibration.capture_single_sample(
                session_id=body.session_id,
                camera_id=body.camera_id,
                squares_x=body.squares_x,
                squares_y=body.squares_y,
                square_size_m=body.square_size_m,
                marker_size_m=body.marker_size_m,
                aruco_dict=body.aruco_dict,
                min_charuco_corners=body.min_charuco_corners,
                camera_mode=body.camera_mode,
                hand_eye_mode=body.hand_eye_mode,
            )
            return {"ok": True, "session": sess.model_dump(), "sample": sample.model_dump()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/calibration/sessions/{session_id}")
    async def get_calibration_session(session_id: str) -> dict[str, Any]:
        try:
            sess = rt.calibration.get_session(session_id)
            return {"session": sess.model_dump()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/v1/calibration/sessions/{session_id}/samples/{sample_id}")
    async def delete_calibration_sample(session_id: str, sample_id: str) -> dict[str, Any]:
        try:
            sess = rt.calibration.delete_sample(session_id, sample_id)
            return {"ok": True, "session": sess.model_dump()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/calibration/sessions/{session_id}/samples/{sample_id}/preview")
    async def get_sample_preview(session_id: str, sample_id: str) -> Response:
        try:
            data = rt.calibration.get_sample_preview_jpeg(session_id, sample_id)
            return Response(content=data, media_type="image/jpeg")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/calibration/solve/monocular")
    async def solve_calibration_monocular(body: SolveCalibrationBody) -> dict[str, Any]:
        try:
            return await rt.calibration.run_monocular_calibration(body.session_id, eye=body.eye)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/calibration/solve/stereo")
    async def solve_calibration_stereo(body: SolveCalibrationBody) -> dict[str, Any]:
        try:
            return await rt.calibration.run_stereo_calibration(body.session_id)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/calibration/solve/hand-eye")
    async def solve_calibration_hand_eye(body: SolveCalibrationBody) -> dict[str, Any]:
        try:
            return await rt.calibration.run_hand_eye_calibration(
                body.session_id,
                method=body.method,
                use_factory_intrinsics=body.use_factory_intrinsics,
                optimize_joint_zero_offsets=body.optimize_joint_zero_offsets,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/v1/calibration/tcp")
    async def update_calibration_tcp_offset(body: TcpOffsetUpdateBody) -> dict[str, Any]:
        try:
            applied = rt.calibration.update_tcp_offset(body.tcp_offset_xyz_rpy)
            return {"ok": True, "tcp_offset_xyz_rpy": applied}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/calibration/verify")
    async def verify_calibration_endpoint(body: SolveCalibrationBody) -> dict[str, Any]:
        try:
            return await rt.calibration.run_verification(body.session_id)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/calibration/activate")
    async def activate_calibration_endpoint(body: ActivateCalibrationBody) -> dict[str, Any]:
        try:
            res = await rt.calibration.activate_calibration(
                body.session_id,
                camera_id=body.camera_id,
                version_override=body.version_override,
                notes=body.notes,
            )
            rt.hardware_profile.refresh_world_snapshot()
            rt.log_buffer.record(
                level="INFO",
                category="system",
                message=f"Activated calibration '{res['bundle']['calibration_version']}' for camera '{res.get('camera_id')}'",
            )
            return res
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/v1/calibration/active/{camera_id}")
    async def clear_camera_calibration_endpoint(camera_id: str) -> dict[str, Any]:
        try:
            res = await rt.calibration.clear_camera_calibration(camera_id)
            rt.hardware_profile.refresh_world_snapshot()
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/calibration/verify-cross-camera")
    async def verify_cross_camera_calibration_endpoint(body: CrossCameraVerifyBody) -> dict[str, Any]:
        try:
            return await rt.calibration.verify_cross_camera_consistency(
                body.camera_a_id,
                body.camera_b_id,
                max_translation_diff_mm=body.max_translation_diff_mm,
                max_rotation_diff_deg=body.max_rotation_diff_deg,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/calibration/history/{version}/activate")
    async def activate_history_calibration(
        version: str, camera_id: str | None = None
    ) -> dict[str, Any]:
        try:
            res = await rt.calibration.activate_history_version(version, camera_id=camera_id)
            rt.hardware_profile.refresh_world_snapshot()
            rt.skill_manager.refresh(notify=True)
            rt.log_buffer.record(
                level="INFO",
                category="system",
                message=(
                    f"Activated historical calibration '{res['bundle']['calibration_version']}' "
                    f"for camera '{res.get('camera_id')}'"
                ),
            )
            return res
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/calibration/export")
    async def export_active_calibration() -> Response:
        try:
            raw_json = rt.calibration.storage.export_active_json()
            return Response(
                content=raw_json.encode("utf-8"),
                media_type="application/json",
                headers={"Content-Disposition": 'attachment; filename="rebot_active_calibration.json"'},
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --- 8. WebSocket Real-Time Event & Audio Channels ---

    @app.websocket("/ws/events")
    async def ws_events(ws: WebSocket) -> None:
        await ws_hub.connect(ws)
        try:
            await ws.send_json(
                {
                    "type": "init",
                    "safety": rt.safety.status_snapshot(),
                    "world": rt.world.snapshot().model_dump(),
                    "voice_hw": audio_hw.status_snapshot(),
                    "recent_events": [e.model_dump() for e in rt.event_bus.recent_events(limit=30)],
                }
            )
            while True:
                msg = await ws.receive_text()
                if msg == "ping":
                    await ws.send_json({"type": "pong"})
        except WebSocketDisconnect:
            await ws_hub.disconnect(ws)
        except Exception:
            await ws_hub.disconnect(ws)

    @app.websocket("/ws/audio")
    async def ws_audio(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                data = await ws.receive_json()
                kind = data.get("type", "voice_turn")
                if kind == "barge_in":
                    interrupted = voice.interrupt_tts()
                    await ws.send_json({"type": "barge_in_ack", "interrupted": interrupted})
                    continue
                audio_b64 = data.get("audio_b64", "")
                audio = base64.b64decode(audio_b64) if audio_b64 else b""
                turn_res = await voice_channel.process_voice_turn(
                    audio_bytes=audio,
                    transcript_hint=data.get("transcript_hint"),
                    session_id=data.get("session_id", "web_voice"),
                    auto_confirm=bool(data.get("auto_confirm", False)),
                    wait_for_completion=bool(data.get("wait_for_completion", False)),
                )
                await ws.send_json({"type": "voice_result", **turn_res})
        except WebSocketDisconnect:
            return
        except Exception as exc:
            with contextlib.suppress(Exception):
                await ws.send_json({"type": "error", "message": str(exc)})

    @app.websocket("/ws/agent")
    async def ws_agent(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                data = await ws.receive_json()
                kind = str(data.get("type") or "turn")
                session_id = str(data.get("session_id") or "web_debug")
                if kind == "interrupt":
                    await rt.agent_gateway.interrupt_session(session_id, reason="ws_interrupt")
                    await ws.send_json({"type": "interrupt_ack", "session_id": session_id})
                    continue

                async def _send_ev(ev: Any) -> None:
                    await ws.send_json({"type": "stream_event", "event": ev.model_dump()})

                res = await rt.agent_gateway.handle_turn(
                    str(data.get("text") or ""),
                    session_id=session_id,
                    channel="web",
                    auto_confirm=bool(data.get("auto_confirm", False)),
                    wait_for_completion=bool(data.get("wait_for_completion", False)),
                    on_event=_send_ev,
                )
                await ws.send_json({"type": "turn_result", "result": res.model_dump()})
        except WebSocketDisconnect:
            return
        except Exception as exc:
            with contextlib.suppress(Exception):
                await ws.send_json({"type": "error", "message": str(exc)})

    # --- 9. Production Static Web UI Serving (Single-Process Edge Deployment) ---

    web_dist = base_dir / "web" / "dist"
    if web_dist.exists() and (web_dist / "index.html").exists():
        assets_dir = web_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="web_assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/") or full_path.startswith("ws/"):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = web_dist / full_path
            if full_path and candidate.exists() and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(web_dist / "index.html")

    return app

export interface SystemOverview {
  system: {
    name: string;
    mode: string;
    target_platform: string;
    adapter: string;
    arm_online: boolean;
    arm_connect_error?: string | null;
    torque_enabled?: boolean;
    zero_mode?: boolean;
    is_simulation: boolean;
    hardware_model: string;
    driver_version: string;
    network_online: boolean;
  };
  safety: SafetyStatus;
  hardware_profile?: HardwareProfileSnapshot;
  active_tasks: TaskRecord[];
  models_summary: {
    total: number;
    enabled: number;
    healthy: number;
    providers: ModelProviderItem[];
  };
  world_summary: {
    objects_count: number;
    calibration_version: string | null;
    calibration_valid: boolean;
    arm: ArmState;
    gripper_feedback: GripperFeedback;
    obstacles: ObstacleInfo[];
    sensors: Record<string, SensorHealth>;
  };
  resources: {
    uptime_sec: number;
    process_cpu_percent: number;
    process_rss_mb: number;
    system_cpu_percent: number;
    system_memory_percent: number;
    system_memory_available_mb: number;
  };
  metrics: Record<string, MetricSummary>;
  counters: Record<string, number>;
  locks: Record<string, string | null>;
  voice_hw?: VoiceHardwareStatus;
  subagent?: SubagentStatusPayload;
  agent?: {
    active_harness: string;
    dual_loop_enabled?: boolean;
    available_harnesses: string[];
    lease_epoch: number;
    mcp?: McpStatusPayload;
  };
  calibration?: {
    is_calibrated: boolean;
    camera_mode?: CameraMode;
    board_type?: string;
    active_bundle: CalibrationBundle | null;
    stages: CalibrationStages;
  };
}

export type CameraMode = "monocular" | "stereo";
export type EyeToHandBoardOrientation = "face_left" | "face_right" | "keep_current";

export interface EyeToHandBoardActionResult {
  ok: boolean;
  action: "prepare_load" | "clamp_board" | "preview_face_up" | "release_board";
  stage: "ready_to_insert" | "clamped_let_go" | "preview_ready" | "released";
  camera_id?: string;
  board_orientation?: EyeToHandBoardOrientation;
  gripper_open_ratio?: number;
  gripper_torque_nm?: number | null;
  gripper_max_torque_nm?: number | null;
  is_holding_detected?: boolean;
  roll_deg?: number;
  preview_pose?: Record<string, unknown>;
  detected_valid?: boolean;
  corners_count?: number;
  markers_count?: number;
  camera_live?: boolean;
  message: string;
}
export type CameraSourceType =
  | "mock_stereo"
  | "usb_sbs"
  | "usb_dual"
  | "mock_mono"
  | "usb_mono"
  | "mujoco_wrist"
  | "mujoco_overhead"
  | "mujoco_side"
  | "realsense_rgbd"
  | "depth_camera"
  | "mujoco_wrist_rgbd"
  | "mujoco_overhead_rgbd"
  | "mock_rgbd";

export interface DepthCameraDeviceInfo {
  driver: string;
  model: string;
  serial_number: string;
  name: string;
  usb_port?: string;
  firmware_version?: string;
  min_depth_m: number;
  max_depth_m: number;
  sdk_available: boolean;
  capabilities: string[];
  metadata?: Record<string, unknown>;
}

export interface DepthCameraDriverSpec {
  driver_id: string;
  label: string;
  aliases: string[];
  is_simulation: boolean;
}

export interface DepthCameraStatusSnapshot {
  primary_camera_id: string | null;
  cameras: Record<string, Record<string, unknown>>;
  registered_drivers: DepthCameraDriverSpec[];
}

export interface CalibrationStages {
  camera_mode?: CameraMode;
  has_samples: boolean;
  mono_left_done: boolean;
  mono_right_done: boolean;
  stereo_done: boolean;
  hand_eye_done: boolean;
  verified: boolean;
}

export interface CameraStreamConfig {
  camera_mode: CameraMode;
  source_type: CameraSourceType;
  left_device: number;
  right_device: number;
  depth_camera_id?: string;
  depth_driver?: string;
  depth_serial?: string;
  width: number;
  height: number;
  fps: number;
  draw_corners_overlay: boolean;
  squares_x: number;
  squares_y: number;
  square_size_m: number;
  marker_size_m: number;
  aruco_dict: string;
  min_charuco_corners: number;
}

export interface CapturedSample {
  sample_id: string;
  index: number;
  captured_at: number;
  left_corners_found: boolean;
  right_corners_found: boolean;
  left_corners_count: number;
  right_corners_count: number;
  left_markers_count?: number;
  right_markers_count?: number;
  arm_ee_pose: Record<string, number>;
  settled_elapsed_ms: number;
  notes: string;
}

export interface MonoIntrinsics {
  camera_role: string;
  image_width: number;
  image_height: number;
  camera_matrix: number[][];
  dist_coeffs: number[];
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  reprojection_error_px: number;
  used_samples: number;
  passed: boolean;
}

export interface StereoResult {
  rotation_matrix: number[][];
  translation_m: number[];
  baseline_mm: number;
  reprojection_error_px: number;
  used_samples: number;
  passed: boolean;
}

export interface HandEyeResult {
  mode: "eye_in_hand" | "eye_to_hand";
  method: string;
  parent_frame: string;
  child_frame: string;
  translation_m: number[];
  rotation_rpy_rad: number[];
  transform_4x4: number[][];
  translation_consistency_mm: number;
  rotation_consistency_deg: number;
  used_samples: number;
  passed: boolean;
  joint_zero_offsets_rad?: number[];
  joint_zero_offset_indices?: number[];
  uncompensated_translation_consistency_mm?: number | null;
  uncompensated_rotation_consistency_deg?: number | null;
}

export interface CalibrationVerification {
  verified_at: number;
  passed: boolean;
  checks: Array<{ name: string; passed: boolean; value: string; threshold: string }>;
  mono_left_error_px: number | null;
  mono_right_error_px: number | null;
  stereo_epipolar_error_px: number | null;
  stereo_baseline_mm: number | null;
  hand_eye_position_std_mm: number | null;
  hand_eye_rotation_std_deg: number | null;
  live_board_detected: boolean;
  live_board_pose_base_m: number[] | null;
  summary: string;
}

export interface CalibrationBundle {
  calibration_version: string;
  created_at: number;
  updated_at: number;
  session_id: string;
  camera_mode: CameraMode;
  source_type: string;
  is_simulation: boolean;
  board_type: string;
  squares_x: number;
  squares_y: number;
  square_size_m: number;
  marker_size_m: number;
  aruco_dict: string;
  min_charuco_corners: number;
  hand_eye_mode: "eye_in_hand" | "eye_to_hand";
  mono_left: MonoIntrinsics | null;
  mono_right: MonoIntrinsics | null;
  stereo: StereoResult | null;
  hand_eye: HandEyeResult | null;
  verification: CalibrationVerification | null;
  tcp_offset_xyz_rpy?: number[];
  is_calibrated: boolean;
  notes: string;
}

export interface CalibrationSession {
  session_id: string;
  name: string;
  created_at: number;
  camera_mode: CameraMode;
  board_type: string;
  squares_x: number;
  squares_y: number;
  square_size_m: number;
  marker_size_m: number;
  aruco_dict: string;
  min_charuco_corners: number;
  hand_eye_mode: "eye_in_hand" | "eye_to_hand";
  source_type: string;
  target_samples: number;
  status: string;
  progress: number;
  message: string;
  samples: CapturedSample[];
  bundle: CalibrationBundle | null;
}

export interface UsbVideoDevice {
  index: number;
  path: string;
  name?: string;
  is_capture?: boolean;
  is_depth_camera?: boolean;
  label: string;
}

export interface CameraLiveStats {
  configured_width: number;
  configured_height: number;
  configured_fps: number;
  actual_width: number;
  actual_height: number;
  has_live_frame: boolean;
  reported_fps: number;
  measured_fps: number;
  fourcc: string;
  stream_active: boolean;
  last_frame_age_sec: number | null;
}

export interface HardwareCameraStatus {
  camera_config: CameraStreamConfig;
  camera_stats?: CameraLiveStats;
  usb_devices: UsbVideoDevice[];
  depth_cameras?: DepthCameraDeviceInfo[];
  depth_status?: DepthCameraStatusSnapshot;
  camera_installed: boolean;
  camera_status: string;
  is_simulation?: boolean;
}

export interface CameraCaptureToolResponse {
  ok: boolean;
  status: string;
  error_code: string;
  message: string;
  latency_ms?: number;
  camera_stats?: CameraLiveStats;
  data: {
    source?: string;
    camera_mode?: string;
    view?: string;
    device?: number | null;
    width?: number;
    height?: number;
    capture_width?: number;
    capture_height?: number;
    reported_fps?: number;
    measured_fps?: number;
    fourcc?: string;
    mime_type?: string;
    bytes_size?: number;
    live?: boolean;
    captured_at?: number;
    saved_path?: string | null;
    filename?: string | null;
    preview_url?: string | null;
    data_url?: string | null;
    usb_devices?: UsbVideoDevice[];
  };
}

export interface CameraNodeStatus {
  camera_id: string;
  label: string;
  mount: string;
  mount_mode: string;
  modality: string;
  driver: string;
  status: string;
  calibration_valid: boolean;
  calibration_version: string;
  calibration_source: string;
  hand_eye_mode: string;
  has_depth: boolean;
  reason?: string;
}

export interface TaskCapabilityStatus {
  status: "available" | "needs_calibration" | "unsupported";
  reason: string;
  preferred_camera_id?: string | null;
  refine_camera_id?: string | null;
}

export interface CameraTopologySnapshot {
  topology_id: string;
  topology_label: string;
  cameras: CameraNodeStatus[];
  routing_defaults: Record<string, string | null>;
  task_capabilities: Record<string, TaskCapabilityStatus>;
  summary_text: string;
}

export interface CameraTopologyPreset {
  preset_id: string;
  label: string;
  description: string;
  wrist: { installed: boolean; modality: string; driver_hw: string; driver_sim: string };
  global: { installed: boolean; modality: string; driver_hw: string; driver_sim: string };
}

export interface CameraConflictWarning {
  code: string;
  severity: "error" | "warning";
  camera_ids: string[];
  device?: number;
  serial_number?: string;
  vendor?: string;
  message: string;
}

export interface MultiCameraLiveStats {
  camera_id?: string;
  driver?: string;
  mount_mode?: string;
  modality?: string;
  online?: boolean;
  configured_width?: number;
  configured_height?: number;
  configured_fps?: number;
  actual_width?: number;
  actual_height?: number;
  has_live_frame?: boolean;
  reported_fps?: number;
  measured_fps?: number;
  fourcc?: string;
  stream_active?: boolean;
  device?: number | null;
  right_device?: number | null;
  serial_number?: string;
  min_depth_m?: number;
  max_depth_m?: number;
}

export interface MultiHardwareCameraEntry {
  camera_id: string;
  label: string;
  mount_mode: string;
  mount_role: string;
  modality: string;
  driver: string;
  has_depth: boolean;
  is_stereo?: boolean;
  online: boolean;
  is_simulation: boolean;
  descriptor?: {
    device_index?: number | null;
    right_device_index?: number | null;
    serial_number?: string;
    camera_name?: string;
    width?: number;
    height?: number;
    fps?: number;
    metadata?: Record<string, unknown>;
  };
  stats?: MultiCameraLiveStats;
  health?: {
    sensor_id?: string;
    status?: string;
    fps?: number;
    error_message?: string;
  };
}

export interface MultiCameraProviderSync {
  activated: string[];
  enabled: string[];
  disabled: string[];
}

export interface MultiHardwareCamerasPayload {
  camera_topology: CameraTopologySnapshot | null;
  cameras: Record<string, MultiHardwareCameraEntry>;
  peripherals: Array<{
    peripheral_id: string;
    label: string;
    installed: boolean;
    driver: string;
    capabilities: string[];
    metadata: Record<string, unknown>;
  }>;
  presets: CameraTopologyPreset[];
  usb_devices: UsbVideoDevice[];
  depth_cameras: DepthCameraDeviceInfo[];
  depth_status?: {
    primary_camera_id?: string | null;
    registered_drivers?: DepthCameraDriverSpec[];
  };
  conflicts?: CameraConflictWarning[];
  is_simulation: boolean;
}

export interface CalibrationCameraItem {
  camera_id: string;
  label: string;
  mount_mode: "eye_in_hand" | "eye_to_hand" | "observer";
  mount_role: string;
  modality: string;
  driver: string;
  has_depth: boolean;
  online: boolean;
  calibration_valid: boolean;
  calibration_version: string;
  calibration_source: string;
  hand_eye_mode: string;
  has_charuco_bundle: boolean;
}

export interface CrossCameraConsistencyReport {
  ok: boolean;
  passed: boolean;
  camera_a_id: string;
  camera_b_id: string;
  translation_diff_mm: number;
  rotation_diff_deg: number;
  summary: string;
}

export interface CalibrationStatusPayload {
  is_calibrated: boolean;
  selected_camera_id?: string;
  cameras?: CalibrationCameraItem[];
  active_bundles_by_camera?: Record<string, CalibrationBundle>;
  camera_mode: CameraMode;
  board_type: string;
  has_factory_intrinsics?: boolean;
  factory_intrinsics?: {
    width: number;
    height: number;
    fx: number;
    fy: number;
    cx: number;
    cy: number;
    dist_coeffs: number[];
    distortion_model?: string;
  } | null;
  supports_joint_zero_calibration?: boolean;
  calibratable_joint_indices?: number[];
  active_joint_zero_offsets_rad?: number[];
  tcp_offset_xyz_rpy?: number[];
  active_bundle: CalibrationBundle | null;
  stages: CalibrationStages;
  capturing: boolean;
  current_session: CalibrationSession | null;
  camera_config: CameraStreamConfig;
  aruco_dicts: string[];
  usb_devices: UsbVideoDevice[];
  history: Array<{
    calibration_version: string;
    updated_at: number;
    camera_mode?: CameraMode;
    source_type: string;
    board_type?: string;
    squares_x?: number;
    squares_y?: number;
    aruco_dict?: string;
    hand_eye_mode: string;
    mono_left_err_px: number | null;
    stereo_baseline_mm: number | null;
    hand_eye_err_mm: number | null;
    verified: boolean;
  }>;
  sessions: Array<{
    session_id: string;
    name: string;
    created_at: number;
    samples_count: number;
    camera_mode?: CameraMode;
    hand_eye_mode: string;
    status: string;
  }>;
}

export interface MetricSummary {
  name: string;
  unit: string;
  count: number;
  p50: number | null;
  p95: number | null;
  max: number | null;
  mean: number | null;
}

export interface Pose3D {
  x: number;
  y: number;
  z: number;
  frame_id: string;
  unit: string;
  source: string;
  calibration_version?: string | null;
}

export interface PerceivedObject {
  object_id: string;
  category: string;
  label: string;
  pose: Pose3D;
  confidence: number;
  fragile: boolean;
  mass_kg: number;
  zone: string | null;
}

export interface ArmState {
  joint_positions_rad: number[];
  joint_velocities_rad_s: number[];
  joint_torques_nm: number[];
  ee_pose: Pose3D;
  gripper_open_ratio: number;
  is_moving: boolean;
  controller_stopped: boolean;
  mode: string;
}

export interface GripperFeedback {
  open_ratio: number;
  contact_force_n: number;
  is_holding_detected: boolean;
  held_object_hint: string | null;
}

export interface ObstacleInfo {
  obstacle_id: string;
  source: string;
  distance_m: number;
  severity: string;
}

export interface SensorHealth {
  sensor_id: string;
  status: string;
  fps: number;
  error_message: string;
}

export interface DeskZoneConfig {
  label: string;
  center: number[];
  bounds: { x_min: number; x_max: number; y_min: number; y_max: number; z_min: number; z_max: number };
}

export interface WorldSnapshot {
  calibration_version: string | null;
  calibration_valid: boolean;
  objects: Record<string, PerceivedObject>;
  arm: ArmState;
  gripper_feedback: GripperFeedback;
  obstacles: ObstacleInfo[];
  sensors: Record<string, SensorHealth>;
  desk_zones: Record<string, DeskZoneConfig>;
}

export interface KeepOutZoneConfig {
  zone_id: string;
  label: string;
  x_min: number;
  x_max: number;
  y_min: number;
  y_max: number;
  z_min: number;
  z_max: number;
}

export interface WorldPayload {
  snapshot: WorldSnapshot;
  desk_surface: { width_m: number; depth_m: number };
  arm_base: { desk_x_m: number; desk_y_m: number };
  arm_reach: { recommended_reach_m: number; max_reach_m: number; deadzone_radius_m: number };
  workspace_bounds: { x_min: number; x_max: number; y_min: number; y_max: number; z_min: number; z_max: number };
  keep_out_zones: KeepOutZoneConfig[];
  locks: Record<string, string | null>;
}

export interface LlmVendorPreset {
  vendor_id: string;
  label: string;
  kind: string;
  default_base_url: string;
  url_optional: boolean;
  requires_api_key: boolean;
  is_local: boolean;
  default_provider_id: string;
  default_capabilities: string[];
  models: string[];
  note: string;
}

export interface SttVendorPreset {
  vendor_id: string;
  label: string;
  stt_provider: string;
  default_base_url: string;
  url_optional: boolean;
  requires_api_key: boolean;
  models: string[];
  note: string;
}

export interface TtsVendorPreset {
  vendor_id: string;
  label: string;
  tts_provider: string;
  default_base_url: string;
  url_optional: boolean;
  requires_api_key: boolean;
  models: string[];
  voices: Array<{ id: string; label: string }>;
  note: string;
}

export interface AudioDeviceInfo {
  name: string;
  label: string;
  state: string;
  is_respeaker: boolean;
}

export interface ReSpeakerDoaReading {
  available: boolean;
  doa_deg: number | null;
  adjusted_doa_deg: number | null;
  speech_detected: boolean;
  azimuth_rad: number[];
  azimuth_deg: number[];
  firmware_version: string | null;
  vendor_id: string | null;
  product_id: string | null;
  sampled_at: number;
  wall_time: number;
  error: string;
}

export interface WakeWordLiveStatus {
  mode: string;
  awake: boolean;
  awake_remaining_sec: number;
  wake_count?: number;
  peak_score?: number;
  last_wake_word: string;
  last_wake_score: number;
  last_scores: Record<string, number>;
  last_wake_at: number | null;
  last_wake_doa_deg: number | null;
  last_wake_reply?: string;
}

export interface WakeWordBuiltinModel {
  id: string;
  label: string;
  phrase: string;
  filename: string;
  description: string;
  installed: boolean;
  path: string;
  size_bytes: number;
}

export interface WakeWordCustomModel {
  id: string;
  filename: string;
  path: string;
  size_bytes: number;
}

export interface WakeWordModelsCatalog {
  openwakeword_installed: boolean;
  feature_models_ready: boolean;
  models_dir: string;
  builtin: WakeWordBuiltinModel[];
  custom: WakeWordCustomModel[];
}

export interface SherpaKwsStatus {
  installed: boolean;
  model_ready: boolean;
  model_id: string;
  model_dir: string;
  use_int8: boolean;
  size_bytes: number;
  has_en_phone: boolean;
}

export interface LiveKitKwsModelItem {
  id: string;
  label: string;
  filename: string;
  path: string;
  size_bytes: number;
  is_int8: boolean;
  bundled?: boolean;
}

export interface LiveKitKwsCatalog {
  installed: boolean;
  models_ready: boolean;
  models_dir: string;
  bundled_dir?: string;
  using_bundled?: boolean;
  models: LiveKitKwsModelItem[];
  total_size_bytes: number;
}

export interface VadLiveStatus {
  mode: string;
  version?: string;
  prob: number;
  peak_prob: number;
  error?: string;
}

export interface VadServiceStatus {
  provider: string;
  version?: string;
  ok: boolean;
  ready?: boolean;
  loaded?: boolean;
  threshold?: number;
  neg_threshold?: number;
  threshold_rms?: number;
  model_path?: string;
  auto_download?: boolean;
  message?: string;
}

export interface VoiceHardwareStatus {
  listening: boolean;
  state: string;
  session_id: string;
  input_device: string;
  input_channel?: string;
  output_device: string;
  current_rms: number;
  peak_rms: number;
  vad?: VadLiveStatus;
  last_transcript: string;
  last_reply: string;
  last_error: string;
  turns_count: number;
  turn_history?: Array<{
    id: number;
    transcript: string;
    reply: string;
    kind?: "dialogue" | "task_step" | "task_result" | string;
    task_id?: string;
    doa_deg?: number | null;
    wake_word?: string | null;
    first_voice_response_ms?: number | null;
    latencies_ms?: Record<string, number | null>;
  }>;
  doa?: ReSpeakerDoaReading;
  wake_word?: WakeWordLiveStatus;
  stt_recording_dir?: string;
  stt_saved_count?: number;
  updated_at: number;
}

export interface VoiceDevicesPayload {
  supported: boolean;
  tools: Record<string, boolean>;
  respeaker_detected: boolean;
  recommended_input: string;
  recommended_output: string;
  inputs: AudioDeviceInfo[];
  outputs: AudioDeviceInfo[];
  hardware: VoiceHardwareStatus;
}

export interface ModelProviderItem {
  provider_id: string;
  name: string;
  vendor?: string;
  kind: string;
  base_url: string;
  api_key_ref: string;
  api_key_masked: string;
  has_api_key: boolean;
  model_name: string;
  capabilities: string[];
  is_local: boolean;
  priority: number;
  timeout_sec: number;
  max_retries: number;
  enabled: boolean;
  health: {
    healthy: boolean;
    circuit_open: boolean;
    consecutive_failures: number;
    total_calls: number;
    total_failures: number;
    last_latency_ms: number | null;
    last_error: string;
  };
}

export interface SkillItem {
  skill_id: string;
  name: string;
  description: string;
  version: string;
  category: string;
  input_schema: Record<string, unknown>;
  output_schema: Record<string, unknown>;
  preconditions: string[];
  expected_postconditions: string[];
  required_resources: string[];
  safety_level: string;
  side_effect_level: string;
  timeout_sec: number;
  cancellable: boolean;
  concurrent_allowed: boolean;
  transport: string;
  enabled: boolean;
  implementation_mode: string; // mock | hardware | hybrid
  origin: string; // builtin | uploaded | remote | local_dir
  author: string;
  tags: string[];
  trigger_keywords: string[];
  removable: boolean;
  overrides_builtin: boolean;
  runtime: {
    status: string;
    dispatch_count: number;
    last_error: string;
  };
}

export interface RemoteSkillCatalogItem {
  skill_id: string;
  name: string;
  version: string;
  description: string;
  author: string;
  category: string;
  implementation_mode: string;
  safety_level: string;
  tags: string[];
  trigger_keywords: string[];
  supported_models: string[];
  download_url: string;
  sha256: string;
  installed: boolean;
  overrides_builtin: boolean;
  installed_version: string | null;
  update_available: boolean;
}

export interface RemoteRegistryConfig {
  registry_url: string;
  publish_url: string;
  allow_remote_install: boolean;
  allow_upload_install: boolean;
  has_token: boolean;
  token_masked: string;
}

export interface PlanStep {
  step_id: string;
  title: string;
  skill_id: string;
  params: Record<string, unknown>;
  depends_on: string[];
  condition?: string | null;
  expected_postconditions: string[];
  on_failure: string;
}

export interface StepRecord {
  step_id: string;
  title: string;
  skill_id: string;
  state: string;
  attempts: number;
  duration_ms: number | null;
  error_code: string | null;
  message: string;
  verification_outcome: string | null;
  output: Record<string, unknown>;
}

export interface TaskRecord {
  task_id: string;
  goal: string;
  source: string;
  priority: number;
  state: string;
  progress: number;
  failure_reason: string;
  confirmation_prompt: string;
  replan_count: number;
  created_at: number;
  plan: {
    plan_id: string;
    goal: string;
    steps: PlanStep[];
  };
  steps: Record<string, StepRecord>;
}

export interface SafetyIncident {
  incident_id: string;
  timestamp: number;
  previous_state: string;
  new_state: string;
  severity: string;
  source: string;
  reason: string;
  event_to_stop_cmd_ms?: number | null;
  event_to_rest_ms?: number | null;
  stopping_distance_mm?: number | null;
}

export interface SafetyStatus {
  state: string;
  reason: string;
  estop_latched: boolean;
  motion_blocked: boolean;
  motion_block_reason: string;
  hardware_estop_active: boolean;
  monitor_hz_target: number;
  last_monitor_interval_ms: number;
  monitor_heartbeat_age_ms: number;
  last_stop_metrics: {
    event_to_stop_cmd_ms: number | null;
    event_to_rest_ms: number | null;
    stopping_distance_mm: number | null;
  };
  watchdog_ages_sec: Record<string, number>;
  layer1_safety_record: {
    verified: boolean;
    estop_wiring: string;
    sto_verified: boolean;
    driver_torque_protection_verified: boolean;
    mechanical_limits_verified: boolean;
    notes?: string;
  };
  simulation_mode: boolean;
  recent_incidents: SafetyIncident[];
}

export interface LogEntry {
  timestamp: number;
  level: string;
  category: string;
  logger_name: string;
  message: string;
  details: Record<string, unknown>;
}

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options?.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return (await res.json()) as T;
}

export const api = {
  getOverview: () => request<SystemOverview>("/api/v1/system/overview"),
  getWorld: () => request<WorldPayload>("/api/v1/world"),
  updateWorkspace: (payload: {
    desk_surface?: { width_m: number; depth_m: number };
    arm_base?: { desk_x_m: number; desk_y_m: number };
    safe_workspace_bounds?: {
      x_min: number;
      x_max: number;
      y_min: number;
      y_max: number;
      z_min: number;
      z_max: number;
    };
    keep_out_zones?: KeepOutZoneConfig[];
    desk_zones?: Record<string, DeskZoneConfig>;
  }) =>
    request<{ ok: boolean; world: WorldPayload }>("/api/v1/workspace", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  resetWorkspace: () =>
    request<{ ok: boolean; world: WorldPayload }>("/api/v1/workspace/reset", {
      method: "POST",
    }),
  getModels: () =>
    request<{
      network_online: boolean;
      providers: ModelProviderItem[];
      routing: Record<string, string[]>;
      presets?: LlmVendorPreset[];
    }>("/api/v1/models"),
  upsertModel: (payload: Record<string, unknown>) =>
    request<{ ok: boolean; providers: ModelProviderItem[]; routing: Record<string, string[]> }>(
      "/api/v1/models",
      { method: "POST", body: JSON.stringify(payload) }
    ),
  deleteModel: (id: string) => request(`/api/v1/models/${encodeURIComponent(id)}`, { method: "DELETE" }),
  testModel: (id: string) =>
    request<{ ok: boolean; message: string; latency_ms: number }>(
      `/api/v1/models/${encodeURIComponent(id)}/test`,
      { method: "POST" }
    ),
  updateRouting: (routing: Record<string, string[]>) =>
    request<{ ok: boolean; routing: Record<string, string[]> }>("/api/v1/models/routing", {
      method: "PUT",
      body: JSON.stringify({ routing }),
    }),
  setNetworkMode: (online: boolean) =>
    request("/api/v1/models/network-mode", { method: "POST", body: JSON.stringify({ online }) }),

  getVoiceConfig: () =>
    request<{
      config: Record<string, unknown>;
      stt_key_masked: string;
      tts_key_masked: string;
      has_stt_key?: boolean;
      has_tts_key?: boolean;
      is_speaking: boolean;
      stt_presets?: SttVendorPreset[];
      tts_presets?: TtsVendorPreset[];
      hardware?: VoiceHardwareStatus;
      vad_status?: VadServiceStatus;
      wakeword_models_catalog?: WakeWordModelsCatalog;
      sherpa_kws_status?: SherpaKwsStatus;
      livekit_kws_catalog?: LiveKitKwsCatalog;
    }>("/api/v1/voice/config"),
  updateVoiceConfig: (payload: Record<string, unknown>) =>
    request<{
      ok: boolean;
      config: Record<string, unknown>;
      stt_key_masked: string;
      tts_key_masked: string;
      has_stt_key?: boolean;
      has_tts_key?: boolean;
      vad_status?: VadServiceStatus;
      wakeword_models_catalog?: WakeWordModelsCatalog;
      sherpa_kws_status?: SherpaKwsStatus;
      livekit_kws_catalog?: LiveKitKwsCatalog;
    }>("/api/v1/voice/config", { method: "PUT", body: JSON.stringify(payload) }),
  downloadVadModel: (force = false) =>
    request<{
      ok: boolean;
      version: string;
      model_path: string;
      downloaded: boolean;
      size_bytes: number;
      vad_status?: VadServiceStatus;
    }>(`/api/v1/voice/vad/download?force=${force ? "true" : "false"}`, { method: "POST" }),
  getVoiceDevices: () => request<VoiceDevicesPayload>("/api/v1/voice/devices"),
  getVoiceHardwareStatus: () => request<VoiceHardwareStatus>("/api/v1/voice/hardware/status"),
  getVoiceHardwareDoa: (include_azimuth = false) =>
    request<ReSpeakerDoaReading>(`/api/v1/voice/hardware/doa?include_azimuth=${include_azimuth ? "true" : "false"}`),
  getWakeWordModels: () =>
    request<
      WakeWordModelsCatalog & {
        wake_word_enabled: boolean;
        wake_word_provider: string;
        selected_models: string[];
        threshold: number;
        cooldown_sec: number;
        session_timeout_sec: number;
      }
    >("/api/v1/voice/wakeword/models"),
  downloadWakeWordModels: (models: string[] = []) =>
    request<{
      ok: boolean;
      models_dir: string;
      downloaded: string[];
      skipped: string[];
      unknown: string[];
      catalog: WakeWordModelsCatalog;
    }>("/api/v1/voice/wakeword/models/download", {
      method: "POST",
      body: JSON.stringify({ models }),
    }),
  downloadSherpaKwsModel: (force = false) =>
    request<{
      ok: boolean;
      downloaded: boolean;
      model_id: string;
      model_dir: string;
      size_bytes: number;
      sherpa_kws_status?: SherpaKwsStatus;
    }>(`/api/v1/voice/wakeword/sherpa/download?force=${force ? "true" : "false"}`, {
      method: "POST",
    }),
  uploadWakeWordModel: async (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/v1/voice/wakeword/models/upload", { method: "POST", body: fd });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    }
    return (await res.json()) as { ok: boolean; model: WakeWordCustomModel; catalog: WakeWordModelsCatalog };
  },
  deleteWakeWordModel: (filename: string) =>
    request<{ ok: boolean; removed: string; catalog: WakeWordModelsCatalog }>(
      `/api/v1/voice/wakeword/models/${encodeURIComponent(filename)}`,
      { method: "DELETE" }
    ),
  uploadLiveKitKwsModel: async (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/v1/voice/wakeword/livekit/upload", { method: "POST", body: fd });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    }
    return (await res.json()) as { ok: boolean; model: LiveKitKwsModelItem; catalog: LiveKitKwsCatalog };
  },
  deleteLiveKitKwsModel: (filename: string) =>
    request<{ ok: boolean; removed: string; catalog: LiveKitKwsCatalog }>(
      `/api/v1/voice/wakeword/livekit/${encodeURIComponent(filename)}`,
      { method: "DELETE" }
    ),
  testWakeWord: (payload: {
    record_from_mic?: boolean;
    duration_sec?: number;
    audio_b64?: string;
    provider?: string;
    models?: string[];
    keywords?: string[];
    score?: number;
    threshold?: number;
    model_thresholds?: Record<string, number>;
  }) =>
    request<{
      ok: boolean;
      error?: string;
      detected?: boolean;
      model_name?: string;
      score?: number;
      threshold?: number;
      scores?: Record<string, number>;
      rms?: number;
      audio_bytes?: number;
      doa?: ReSpeakerDoaReading;
    }>("/api/v1/voice/wakeword/test", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  startVoiceHardware: (session_id = "respeaker_live") =>
    request<{ ok: boolean; hardware: VoiceHardwareStatus }>("/api/v1/voice/hardware/start", {
      method: "POST",
      body: JSON.stringify({ session_id }),
    }),
  stopVoiceHardware: () =>
    request<{ ok: boolean; hardware: VoiceHardwareStatus }>("/api/v1/voice/hardware/stop", {
      method: "POST",
    }),
  recordTestVoiceHardware: (duration_sec = 3.5, run_agent = false) =>
    request<{
      ok: boolean;
      error?: string;
      transcript?: string;
      provider?: string;
      latency_ms?: number;
      rms?: number;
      audio_bytes?: number;
      reply?: string;
      tts_chunks?: Array<{ audio_b64: string; mime_type: string; text_segment: string }>;
      first_voice_response_ms?: number | null;
      doa?: ReSpeakerDoaReading;
    }>("/api/v1/voice/hardware/record-test", {
      method: "POST",
      body: JSON.stringify({ duration_sec, run_agent }),
    }),
  testVoiceServices: () => request<Record<string, unknown>>("/api/v1/voice/test"),
  testVoiceStt: (hint_text: string) =>
    request<{ ok?: boolean; error?: string; text: string; latency_ms: number; provider: string }>(
      "/api/v1/voice/test-stt",
      {
        method: "POST",
        body: JSON.stringify({ hint_text }),
      }
    ),
  testVoiceTts: (text: string, play_on_hardware = false) =>
    request<{
      ok: boolean;
      error?: string;
      chunks: Array<{ audio_b64: string; mime_type: string; text_segment: string }>;
      first_voice_response_ms: number | null;
    }>("/api/v1/voice/test-tts", {
      method: "POST",
      body: JSON.stringify({ text, play_on_hardware }),
    }),

  getSkills: () => request<{ skills: SkillItem[]; registry_config?: RemoteRegistryConfig }>("/api/v1/skills"),
  toggleSkill: (skill_id: string, enabled: boolean) =>
    request(`/api/v1/skills/${encodeURIComponent(skill_id)}`, {
      method: "PATCH",
      body: JSON.stringify({ enabled }),
    }),
  testSkill: (skill_id: string, params: Record<string, unknown>) =>
    request<Record<string, unknown>>(`/api/v1/skills/${encodeURIComponent(skill_id)}/test`, {
      method: "POST",
      body: JSON.stringify({ params }),
    }),
  uploadInstallSkill: async (file: File, allowOverride = true) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("allow_override", String(allowOverride));
    const res = await fetch("/api/v1/skills/install/upload", { method: "POST", body: fd });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    }
    return (await res.json()) as { ok: boolean; skill: SkillItem; warnings: string[]; sha256: string };
  },
  uninstallSkill: (skill_id: string) =>
    request<{ ok: boolean; skill_id: string; removed: boolean; restored_builtin: boolean }>(
      `/api/v1/skills/${encodeURIComponent(skill_id)}`,
      { method: "DELETE" }
    ),
  publishSkill: (skill_id: string) =>
    request<{ ok: boolean; filename: string; server_response: unknown }>(
      `/api/v1/skills/${encodeURIComponent(skill_id)}/publish`,
      { method: "POST" }
    ),
  getRemoteSkillCatalog: () =>
    request<{
      registry_name?: string;
      registry_url: string;
      source_type: string;
      message?: string;
      skills: RemoteSkillCatalogItem[];
      config: RemoteRegistryConfig;
    }>("/api/v1/skills/remote/catalog"),
  updateRemoteSkillConfig: (payload: { registry_url?: string; publish_url?: string; api_token?: string }) =>
    request<{ ok: boolean; config: RemoteRegistryConfig }>("/api/v1/skills/remote/config", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  installRemoteSkill: (skill_id: string, allow_override = true) =>
    request<{ ok: boolean; skill: SkillItem; warnings: string[] }>("/api/v1/skills/install/remote", {
      method: "POST",
      body: JSON.stringify({ skill_id, allow_override }),
    }),

  getTasks: () => request<{ tasks: TaskRecord[] }>("/api/v1/tasks"),
  cancelTask: (id: string) => request<TaskRecord>(`/api/v1/tasks/${id}/cancel`, { method: "POST" }),
  pauseTask: (id: string) => request<TaskRecord>(`/api/v1/tasks/${id}/pause`, { method: "POST" }),
  resumeTask: (id: string) =>
    request<{ ok: boolean; message: string; task: TaskRecord }>(`/api/v1/tasks/${id}/resume`, { method: "POST" }),
  confirmTask: (id: string, approved: boolean) =>
    request<TaskRecord>(`/api/v1/tasks/${id}/confirm`, {
      method: "POST",
      body: JSON.stringify({ approved }),
    }),

  interactText: (payload: { text: string; session_id: string; auto_confirm?: boolean; wait_for_completion?: boolean }) =>
    request<Record<string, unknown>>("/api/v1/interact/text", { method: "POST", body: JSON.stringify(payload) }),
  interactVoice: (payload: { transcript_hint: string; session_id: string; auto_confirm?: boolean; wait_for_completion?: boolean }) =>
    request<Record<string, unknown>>("/api/v1/interact/voice", { method: "POST", body: JSON.stringify(payload) }),
  getTraces: (session_id: string) =>
    request<{ traces: Array<Record<string, unknown>>; history: Array<Record<string, unknown>> }>(
      `/api/v1/interact/traces/${encodeURIComponent(session_id)}`
    ),

  getSafetyStatus: () => request<SafetyStatus>("/api/v1/safety/status"),
  softStop: (reason = "Web 软停") =>
    request("/api/v1/safety/soft-stop", { method: "POST", body: JSON.stringify({ operator: "web_user", reason }) }),
  triggerEstop: (reason = "Web 紧急停止") =>
    request("/api/v1/safety/estop", { method: "POST", body: JSON.stringify({ operator: "web_user", reason }) }),
  resetSafety: (reason = "现场已确认安全，执行复位") =>
    request<{ ok: boolean; message: string; safety: SafetyStatus }>("/api/v1/safety/reset", {
      method: "POST",
      body: JSON.stringify({ operator: "web_user", reason }),
    }),
  simObstacle: (action: "inject" | "clear", distance_m = 0.1) =>
    request("/api/v1/safety/sim-obstacle", { method: "POST", body: JSON.stringify({ action, distance_m }) }),
  simResetScene: () => request("/api/v1/safety/sim-reset-scene", { method: "POST" }),
  getLogs: (params?: { category?: string; level?: string; search?: string }) => {
    const qs = new URLSearchParams();
    if (params?.category) qs.set("category", params.category);
    if (params?.level) qs.set("level", params.level);
    if (params?.search) qs.set("search", params.search);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request<{ logs: LogEntry[] }>(`/api/v1/logs${suffix}`);
  },

  // Monocular / Stereo Camera & ChArUco Hand-Eye Calibration
  getCalibrationStatus: (camera_id?: string) => {
    const qs = camera_id ? `?camera_id=${encodeURIComponent(camera_id)}` : "";
    return request<CalibrationStatusPayload>(`/api/v1/calibration/status${qs}`);
  },
  updateCalibrationCamera: (payload: Partial<CameraStreamConfig>) =>
    request<{ ok: boolean; camera_config: CameraStreamConfig }>("/api/v1/calibration/camera/config", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  startAutoCapture: (payload: {
    num_samples: number;
    camera_id?: string;
    camera_mode?: CameraMode;
    squares_x: number;
    squares_y: number;
    square_size_m: number;
    marker_size_m: number;
    aruco_dict: string;
    min_charuco_corners?: number;
    hand_eye_mode: "eye_in_hand" | "eye_to_hand";
    board_orientation?: EyeToHandBoardOrientation;
    board_center_x_m?: number;
    board_center_y_m?: number;
    settle_wait_sec: number;
    speed_scale: number;
    require_both_corners?: boolean;
  }) =>
    request<{ ok: boolean; session: CalibrationSession }>("/api/v1/calibration/capture/auto", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  eyeToHandBoardAction: (payload: {
    action: "prepare_load" | "clamp_board" | "preview_face_up" | "release_board";
    camera_id?: string;
    board_orientation?: EyeToHandBoardOrientation;
    board_center_x_m?: number;
    board_center_y_m?: number;
    speed_scale?: number;
    confirm_holding_board?: boolean;
  }) =>
    request<EyeToHandBoardActionResult>("/api/v1/calibration/eye-to-hand/board-action", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  cancelAutoCapture: () =>
    request<{ ok: boolean; session: CalibrationSession | null }>("/api/v1/calibration/capture/cancel", {
      method: "POST",
    }),
  captureSingleSample: (payload: {
    session_id?: string;
    camera_id?: string;
    camera_mode?: CameraMode;
    squares_x: number;
    squares_y: number;
    square_size_m: number;
    marker_size_m: number;
    aruco_dict: string;
    min_charuco_corners?: number;
    hand_eye_mode: "eye_in_hand" | "eye_to_hand";
  }) =>
    request<{ ok: boolean; session: CalibrationSession; sample: CapturedSample }>(
      "/api/v1/calibration/capture/single",
      { method: "POST", body: JSON.stringify(payload) }
    ),
  loadCalibrationSession: (session_id: string) =>
    request<{ session: CalibrationSession }>(`/api/v1/calibration/sessions/${encodeURIComponent(session_id)}`),
  deleteCalibrationSample: (session_id: string, sample_id: string) =>
    request<{ ok: boolean; session: CalibrationSession }>(
      `/api/v1/calibration/sessions/${encodeURIComponent(session_id)}/samples/${encodeURIComponent(sample_id)}`,
      { method: "DELETE" }
    ),
  solveMonocular: (session_id?: string, eye: "left" | "right" | "both" = "both") =>
    request<{ ok: boolean; mono_left?: MonoIntrinsics; mono_right?: MonoIntrinsics }>(
      "/api/v1/calibration/solve/monocular",
      { method: "POST", body: JSON.stringify({ session_id, eye }) }
    ),
  solveStereo: (session_id?: string) =>
    request<{ ok: boolean; stereo: StereoResult }>("/api/v1/calibration/solve/stereo", {
      method: "POST",
      body: JSON.stringify({ session_id }),
    }),
  solveHandEye: (
    session_id?: string,
    method = "PARK",
    use_factory_intrinsics = true,
    optimize_joint_zero_offsets = false
  ) =>
    request<{
      ok: boolean;
      used_factory_intrinsics?: boolean;
      mono_left?: MonoIntrinsics;
      hand_eye: HandEyeResult;
    }>("/api/v1/calibration/solve/hand-eye", {
      method: "POST",
      body: JSON.stringify({
        session_id,
        method,
        use_factory_intrinsics,
        optimize_joint_zero_offsets,
      }),
    }),
  updateCalibrationTcpOffset: (tcp_offset_xyz_rpy: number[]) =>
    request<{ ok: boolean; tcp_offset_xyz_rpy: number[] }>("/api/v1/calibration/tcp", {
      method: "PUT",
      body: JSON.stringify({ tcp_offset_xyz_rpy }),
    }),
  verifyCalibration: (session_id?: string) =>
    request<{ ok: boolean; verification: CalibrationVerification }>("/api/v1/calibration/verify", {
      method: "POST",
      body: JSON.stringify({ session_id }),
    }),
  activateCalibration: (payload: {
    session_id?: string;
    camera_id?: string;
    version_override?: string;
    notes?: string;
  }) =>
    request<{ ok: boolean; camera_id?: string; saved_path: string; bundle: CalibrationBundle }>(
      "/api/v1/calibration/activate",
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),
  clearCameraCalibration: (camera_id: string) =>
    request<{ ok: boolean; camera_id: string; removed: boolean }>(
      `/api/v1/calibration/active/${encodeURIComponent(camera_id)}`,
      { method: "DELETE" }
    ),
  verifyCrossCameraCalibration: (payload: {
    camera_a_id: string;
    camera_b_id: string;
    max_translation_diff_mm?: number;
    max_rotation_diff_deg?: number;
  }) =>
    request<CrossCameraConsistencyReport>("/api/v1/calibration/verify-cross-camera", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  activateHistoryCalibration: (version: string, camera_id?: string) => {
    const qs = camera_id ? `?camera_id=${encodeURIComponent(camera_id)}` : "";
    return request<{ ok: boolean; camera_id?: string; bundle: CalibrationBundle }>(
      `/api/v1/calibration/history/${encodeURIComponent(version)}/activate${qs}`,
      { method: "POST" }
    );
  },

  // --- Pluggable Agent Harness, MCP Server, Context Builder, Tools & SKILL.md ---
  getAgentConfig: () => request<AgentConfigPayload>("/api/v1/agent/config"),
  switchAgentHarness: (harness_id: string, task_policy: "cancel_active" | "keep_running" = "cancel_active") =>
    request<{
      ok: boolean;
      previous_harness: string;
      active_harness: string;
      lease_epoch: number | null;
      stopped_tasks: string[];
      health: HarnessHealthItem;
    }>("/api/v1/agent/harness", {
      method: "PUT",
      body: JSON.stringify({ harness_id, task_policy }),
    }),
  updateAgentConfig: (payload: {
    dual_loop_enabled?: boolean;
    foreground_model?: string;
    foreground_max_steps?: number;
    foreground_timeout_sec?: number;
    subagent_default_max_steps?: number;
    subagent_default_timeout_sec?: number;
    prefer_plan_for_multi_step?: boolean;
    local_fast_stop_enabled?: boolean;
    wakeup_on_replan?: boolean;
    wakeup_on_task_failure?: boolean;
    harnesses?: Record<string, Record<string, unknown>>;
    harness_api_keys?: Record<string, string>;
  }) =>
    request<{ ok: boolean } & AgentConfigPayload>("/api/v1/agent/config", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  getSubagentStatus: () => request<SubagentStatusPayload>("/api/v1/agent/subagent"),
  cancelSubagent: (reason = "Web 控制台手动中止", job_id?: string) =>
    request<{ ok: boolean; cancelled: boolean; message: string; subagent: SubagentStatusPayload }>(
      "/api/v1/agent/subagent/cancel",
      {
        method: "POST",
        body: JSON.stringify({ reason, job_id, stop_robot: true }),
      }
    ),
  steerSubagent: (hint: string, job_id?: string) =>
    request<{ ok: boolean; status: string; message: string; subagent: SubagentStatusPayload }>(
      "/api/v1/agent/subagent/steer",
      {
        method: "POST",
        body: JSON.stringify({ hint, job_id }),
      }
    ),
  testAgentHarness: (harness_id: string) =>
    request<{ ok: boolean; health: HarnessHealthItem }>(
      `/api/v1/agent/harnesses/${encodeURIComponent(harness_id)}/test`,
      { method: "POST" }
    ),
  interruptAgentSession: (session_id: string) =>
    request<{ ok: boolean; session_id: string }>(
      `/api/v1/agent/sessions/${encodeURIComponent(session_id)}/interrupt`,
      { method: "POST" }
    ),
  getContextPreview: (params?: { session_id?: string; channel?: string; text?: string }) => {
    const qs = new URLSearchParams();
    if (params?.session_id) qs.set("session_id", params.session_id);
    if (params?.channel) qs.set("channel", params.channel);
    if (params?.text) qs.set("text", params.text);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request<ContextPreviewPayload>(`/api/v1/context/preview${suffix}`);
  },
  getMcpStatus: () => request<McpStatusPayload>("/api/v1/mcp/status"),
  createMcpToken: (label: string, scope: "read_only" | "standard" | "full_motion" = "standard") =>
    request<{ ok: boolean; token: string; record: McpTokenRecord; mcp_url: string }>("/api/v1/mcp/tokens", {
      method: "POST",
      body: JSON.stringify({ label, scope }),
    }),
  revokeMcpToken: (token_id: string) =>
    request<{ ok: boolean; revoked: string }>(`/api/v1/mcp/tokens/${encodeURIComponent(token_id)}`, {
      method: "DELETE",
    }),
  getTools: () =>
    request<{
      tools: ToolItem[];
      mcp_url: string;
      tool_visibility_policy?: string;
      hardware_profile?: HardwareProfileSnapshot;
    }>("/api/v1/tools"),
  getHardwareProfile: () =>
    request<{
      hardware_profile: HardwareProfileSnapshot;
      unavailable_tools: UnavailableToolItem[];
      tool_visibility_policy?: string;
    }>("/api/v1/hardware/profile"),
  updateHardwareProfile: (peripherals: Array<Record<string, unknown>>, replace_all = false) =>
    request<{
      ok: boolean;
      hardware_profile: HardwareProfileSnapshot;
      unavailable_tools: UnavailableToolItem[];
    }>("/api/v1/hardware/profile", {
      method: "PUT",
      body: JSON.stringify({ peripherals, replace_all }),
    }),
  deleteHardwarePeripheral: (peripheral_id: string) =>
    request<{
      ok: boolean;
      hardware_profile: HardwareProfileSnapshot;
      unavailable_tools: UnavailableToolItem[];
    }>(`/api/v1/hardware/profile/${encodeURIComponent(peripheral_id)}`, {
      method: "DELETE",
    }),
  probeHardware: () =>
    request<{
      ok: boolean;
      probe_results: Record<string, unknown>;
      hardware_profile: HardwareProfileSnapshot;
    }>("/api/v1/hardware/probe", { method: "POST" }),
  resetHardwareProfile: () =>
    request<{
      ok: boolean;
      hardware_profile: HardwareProfileSnapshot;
      unavailable_tools: UnavailableToolItem[];
    }>("/api/v1/hardware/profile/reset", { method: "POST" }),
  getArmMotors: () => request<ArmMotorsDiagnostics>("/api/v1/hardware/arm/motors"),
  probeArmMotors: (serial_port?: string) =>
    request<{ ok: boolean; diagnostics: ArmMotorsDiagnostics }>("/api/v1/hardware/arm/probe", {
      method: "POST",
      body: JSON.stringify({ serial_port: serial_port || null }),
    }),
  reconnectArm: (serial_port?: string) =>
    request<{
      ok: boolean;
      connected: boolean;
      connect_error?: string | null;
      safety_state?: string;
      message: string;
      diagnostics: ArmMotorsDiagnostics;
    }>("/api/v1/hardware/arm/reconnect", {
      method: "POST",
      body: JSON.stringify({ serial_port: serial_port || null }),
    }),
  setArmTorque: (enabled: boolean, confirm_arm_supported: boolean) =>
    request<{
      ok: boolean;
      torque_enabled: boolean;
      zero_mode: boolean;
      message: string;
      diagnostics: ArmMotorsDiagnostics;
    }>("/api/v1/hardware/arm/torque", {
      method: "POST",
      body: JSON.stringify({ enabled, confirm_arm_supported }),
    }),
  zeroArmJoints: (joints: string[] | null, confirm_zero: boolean, serial_port?: string) =>
    request<{
      ok: boolean;
      zeroed_joints: string[];
      errors?: string[];
      message: string;
      diagnostics: ArmMotorsDiagnostics;
    }>("/api/v1/hardware/arm/zero", {
      method: "POST",
      body: JSON.stringify({ joints, confirm_zero, serial_port: serial_port || null }),
    }),
  calibrateGripperEndpoint: (endpoint: "closed" | "open", rad?: number) =>
    request<{
      ok: boolean;
      endpoint: string;
      value_rad: number;
      gripper_closed_rad: number;
      gripper_open_rad: number;
      message: string;
      diagnostics: ArmMotorsDiagnostics;
    }>("/api/v1/hardware/arm/gripper-calibration", {
      method: "POST",
      body: JSON.stringify({ endpoint, rad: rad ?? null }),
    }),
  updateArmSpeed: (default_joint_velocity_rad_s: number) =>
    request<{
      ok: boolean;
      speed_config: ArmMotionSpeedConfig;
      message: string;
      diagnostics: ArmMotorsDiagnostics;
    }>("/api/v1/hardware/arm/speed", {
      method: "PUT",
      body: JSON.stringify({ default_joint_velocity_rad_s }),
    }),
  getHardwareCamera: () => request<HardwareCameraStatus>("/api/v1/hardware/camera"),
  getHardwareCameras: () => request<MultiHardwareCamerasPayload>("/api/v1/hardware/cameras"),
  updateHardwareCameraById: (
    camera_id: string,
    payload: {
      label?: string;
      installed?: boolean;
      mount?: string;
      modality?: string;
      driver?: string;
      device?: number;
      right_device?: number;
      serial_number?: string;
      camera_name?: string;
      width?: number;
      height?: number;
      fps?: number;
      min_depth_m?: number;
      max_depth_m?: number;
    }
  ) =>
    request<
      MultiHardwareCamerasPayload & {
        ok: boolean;
        camera_id: string;
        provider_sync?: MultiCameraProviderSync;
      }
    >(`/api/v1/hardware/cameras/${encodeURIComponent(camera_id)}`, {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  applyHardwareCameraPreset: (preset_id: string) =>
    request<
      MultiHardwareCamerasPayload & {
        ok: boolean;
        preset_id: string;
        provider_sync?: MultiCameraProviderSync;
      }
    >("/api/v1/hardware/cameras/apply-preset", {
      method: "POST",
      body: JSON.stringify({ preset_id }),
    }),
  updateHardwareCamera: (payload: Partial<CameraStreamConfig>) =>
    request<HardwareCameraStatus & { ok: boolean }>("/api/v1/hardware/camera", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  captureHardwareCamera: (payload?: {
    camera?: string;
    view?: "primary" | "left" | "right" | "stereo";
    device?: number | null;
    include_depth_preview?: boolean;
    max_width?: number;
    jpeg_quality?: number;
    save_snapshot?: boolean;
    include_base64?: boolean;
    draw_corners_overlay?: boolean;
  }) =>
    request<CameraCaptureToolResponse>("/api/v1/hardware/camera/capture", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    }),
  getMemory: (params?: { query?: string; category?: string }) => {
    const qs = new URLSearchParams();
    if (params?.query) qs.set("query", params.query);
    if (params?.category) qs.set("category", params.category);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request<MemorySnapshotPayload>(`/api/v1/memory${suffix}`);
  },
  saveMemoryEntry: (payload: {
    content: string;
    category?: string;
    pinned?: boolean;
    memory_id?: string;
  }) =>
    request<{ ok: boolean; action: string; deduplicated: boolean; entry: MemoryEntryItem; memory: MemorySnapshotPayload }>(
      "/api/v1/memory/entries",
      { method: "POST", body: JSON.stringify(payload) }
    ),
  deleteMemoryEntry: (memory_id: string) =>
    request<{ ok: boolean; deleted: boolean; removed_count: number; memory: MemorySnapshotPayload }>(
      `/api/v1/memory/entries/${encodeURIComponent(memory_id)}`,
      { method: "DELETE" }
    ),
  saveMemoryRaw: (raw_markdown: string) =>
    request<{ ok: boolean; memory: MemorySnapshotPayload }>("/api/v1/memory/raw", {
      method: "PUT",
      body: JSON.stringify({ raw_markdown }),
    }),
  clearMemory: () =>
    request<{ ok: boolean; memory: MemorySnapshotPayload }>("/api/v1/memory", { method: "DELETE" }),
  updateTool: (tool_name: string, payload: { enabled?: boolean; mcp_exposed?: boolean }) =>
    request<{ ok: boolean; tool: ToolItem }>(`/api/v1/tools/${encodeURIComponent(tool_name)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  testTool: (tool_name: string, argumentsObj: Record<string, unknown>, wait = true, auto_confirm = false) =>
    request<Record<string, unknown>>(`/api/v1/tools/${encodeURIComponent(tool_name)}/test`, {
      method: "POST",
      body: JSON.stringify({ arguments: argumentsObj, wait, auto_confirm }),
    }),
  getSkillCatalog: () => request<{ skills: SkillCatalogDocItem[] }>("/api/v1/skills/catalog"),
  getSkillDoc: (skill_name: string) =>
    request<{ skill: SkillDocDetail }>(`/api/v1/skills/docs/${encodeURIComponent(skill_name)}`),
  upsertSkillDoc: (payload: {
    name: string;
    description: string;
    body: string;
    version?: string;
    tags?: string[];
    required_tools?: string[];
    required_hardware?: string[];
    workflow?: Record<string, unknown> | null;
  }) =>
    request<{ ok: boolean; skill: SkillDocDetail }>("/api/v1/skills/docs", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteSkillDoc: (skill_name: string) =>
    request<{ ok: boolean; deleted: string }>(`/api/v1/skills/docs/${encodeURIComponent(skill_name)}`, {
      method: "DELETE",
    }),
  runSkillDocWorkflow: (skill_name: string, params: Record<string, unknown> = {}, wait = false) =>
    request<Record<string, unknown>>(`/api/v1/skills/docs/${encodeURIComponent(skill_name)}/run`, {
      method: "POST",
      body: JSON.stringify({ params, wait }),
    }),
  // Kinesthetic Teaching & Demo-to-Skill
  getTeachingStatus: () => request<TeachingStatusPayload>("/api/v1/teaching/status"),
  startTeaching: (payload: {
    goal: string;
    skill_name?: string;
    teach_mode?: "auto" | "trajectory" | "waypoint";
  }) =>
    request<{ ok: boolean; message: string; teaching: TeachingStatusPayload }>("/api/v1/teaching/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  teachingLandmark: (payload: {
    action: "mark" | "stage_approach" | "set_approach";
    name?: string;
    kind?: "pose" | "place_zone" | "recess_target" | "press_target" | "grasp_point" | "waypoint";
    landmark_phase?: "approach_then_target" | "target" | "approach" | "retract";
    notes?: string;
  }) =>
    request<{ ok: boolean; message: string; teaching: TeachingStatusPayload }>("/api/v1/teaching/landmark", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  teachingToolStep: (payload: {
    action: "begin" | "end" | "insert";
    tool_name?: string;
    tool_params?: Record<string, unknown>;
    param_bindings?: Record<string, string>;
    label?: string;
  }) =>
    request<{ ok: boolean; message: string; teaching: TeachingStatusPayload }>("/api/v1/teaching/tool-step", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getSkillLandmarks: (skill_name: string) =>
    request<{ skill_name: string; landmarks: SkillLandmarkSummary[]; has_staged_approach?: boolean }>(
      `/api/v1/skills/${encodeURIComponent(skill_name)}/landmarks`
    ),
  markSkillLandmark: (
    skill_name: string,
    payload: {
      name: string;
      kind?: "pose" | "place_zone" | "recess_target" | "press_target" | "grasp_point" | "waypoint";
      notes?: string;
      overwrite?: boolean;
    }
  ) =>
    request<{ ok: boolean; skill_name: string; landmark: SkillLandmarkSummary }>(
      `/api/v1/skills/${encodeURIComponent(skill_name)}/landmarks/mark`,
      { method: "POST", body: JSON.stringify(payload) }
    ),
  setSkillLandmarkApproach: (skill_name: string, landmark_id: string) =>
    request<{ ok: boolean; skill_name: string; landmark: SkillLandmarkSummary }>(
      `/api/v1/skills/${encodeURIComponent(skill_name)}/landmarks/${encodeURIComponent(landmark_id)}/set-approach`,
      { method: "POST" }
    ),
  deleteSkillLandmark: (skill_name: string, landmark_id: string) =>
    request<{ ok: boolean; skill_name: string; deleted: string }>(
      `/api/v1/skills/${encodeURIComponent(skill_name)}/landmarks/${encodeURIComponent(landmark_id)}`,
      { method: "DELETE" }
    ),
  gotoSkillLandmark: (
    skill_name: string,
    landmark_id: string,
    payload: {
      landmark_phase?: "approach_then_target" | "target" | "approach" | "retract";
      speed_scale?: number;
      apply_gripper?: boolean;
      allow_cross_mode?: boolean;
      wait?: boolean;
    } = {}
  ) =>
    request<{ ok: boolean; status?: string; message?: string }>(
      `/api/v1/skills/${encodeURIComponent(skill_name)}/landmarks/${encodeURIComponent(landmark_id)}/goto`,
      { method: "POST", body: JSON.stringify(payload) }
    ),
  teachingGripper: (action: "open" | "close" | "half" | "set" | "release", label = "", open_ratio?: number) =>
    request<{ ok: boolean; message: string; teaching: TeachingStatusPayload }>("/api/v1/teaching/gripper", {
      method: "POST",
      body: JSON.stringify({ action, label, open_ratio }),
    }),
  teachingMarkStep: (label: string) =>
    request<{ ok: boolean; message: string; teaching: TeachingStatusPayload }>("/api/v1/teaching/mark", {
      method: "POST",
      body: JSON.stringify({ label }),
    }),
  teachingMarkAnchor: (label = "", target_query = "") =>
    request<{ ok: boolean; message: string; teaching: TeachingStatusPayload }>("/api/v1/teaching/anchor", {
      method: "POST",
      body: JSON.stringify({ label, target_query }),
    }),
  teachingReteachSegment: (skill_name: string, segment_id: string) =>
    request<{ ok: boolean; message: string; teaching: TeachingStatusPayload }>("/api/v1/teaching/re-teach-segment", {
      method: "POST",
      body: JSON.stringify({ skill_name, segment_id }),
    }),
  optimizeLearnedSkill: (
    skill_name: string,
    payload: {
      mode?: "simplify_transit" | "direct_transit" | "smooth_all";
      segment_target?: string | null;
      simplify_tol_rad?: number;
      drop_short_waits_sec?: number | null;
    } = {}
  ) =>
    request<{ ok: boolean; message: string; revision_id?: string; path_reduction_pct?: number }>(
      `/api/v1/skills/learned/${encodeURIComponent(skill_name)}/optimize`,
      { method: "POST", body: JSON.stringify(payload) }
    ),
  refineLearnedSkill: (
    skill_name: string,
    payload: {
      segment_target?: string | null;
      offset_xyz_m?: number[] | null;
      offset_yaw_deg?: number | null;
      reset_offsets?: boolean;
      segment_speed_scale?: number | null;
      default_speed_scale?: number | null;
      wait_overrides?: Record<string, number> | null;
      visual_alignment_mode?: "auto" | "required" | "off" | null;
      verify_mode?: "auto" | "proprioceptive" | "vlm" | "off" | null;
      target_query?: string | null;
      add_trigger_phrases?: string[] | null;
      delete_segment_id?: string | null;
    }
  ) =>
    request<{ ok: boolean; message: string; revision_id?: string }>(
      `/api/v1/skills/learned/${encodeURIComponent(skill_name)}/refine`,
      { method: "POST", body: JSON.stringify(payload) }
    ),
  rollbackLearnedSkill: (skill_name: string, revision_id?: string) =>
    request<{ ok: boolean; message: string; rolled_back_revision?: string }>(
      `/api/v1/skills/learned/${encodeURIComponent(skill_name)}/rollback`,
      { method: "POST", body: JSON.stringify({ revision_id: revision_id || null }) }
    ),
  teachingAddWait: (duration_sec: number, label = "") =>
    request<{ ok: boolean; message: string; teaching: TeachingStatusPayload }>("/api/v1/teaching/wait", {
      method: "POST",
      body: JSON.stringify({ duration_sec, label }),
    }),
  teachingPause: () =>
    request<{ ok: boolean; message: string; teaching: TeachingStatusPayload }>("/api/v1/teaching/pause", {
      method: "POST",
    }),
  teachingResume: () =>
    request<{ ok: boolean; message: string; teaching: TeachingStatusPayload }>("/api/v1/teaching/resume", {
      method: "POST",
    }),
  finishTeaching: (
    payload: {
      skill_name?: string;
      description?: string;
      overwrite?: boolean;
      compile_mode?: "auto" | "trajectory" | "waypoint";
    } = {}
  ) =>
    request<{ ok: boolean; message: string; skill?: Record<string, unknown>; teaching: TeachingStatusPayload }>(
      "/api/v1/teaching/finish",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    ),
  cancelTeaching: (reason = "web_cancelled") =>
    request<{ ok: boolean; message: string; teaching: TeachingStatusPayload }>("/api/v1/teaching/cancel", {
      method: "POST",
      body: JSON.stringify({ reason }),
    }),
  teachingMockDrag: (payload: {
    joints_rad?: number[];
    pose_xyz?: number[];
    gripper_open_ratio?: number;
    step_label?: string;
  }) =>
    request<{ ok: boolean; teaching: TeachingStatusPayload }>("/api/v1/teaching/mock-drag", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};

export interface HarnessHealthItem {
  harness_id: string;
  display_name: string;
  available: boolean;
  ready: boolean;
  version: string;
  model: string;
  message: string;
  details: Record<string, unknown>;
}

export interface HarnessEntryItem {
  harness_id: string;
  display_name: string;
  description: string;
  active: boolean;
  profile: {
    enabled: boolean;
    model: string;
    cli_path: string;
    api_key_ref: string;
    endpoint: string;
    timeout_sec: number;
    extra_args: string[];
  };
  has_api_key: boolean;
  api_key_masked: string;
  health: HarnessHealthItem;
  capabilities: Record<string, unknown>;
}

export interface ControlLeaseSnapshot {
  current_epoch: number;
  active_lease: {
    lease_id: string;
    holder_id: string;
    holder_type: string;
    epoch: number;
    scope: string;
    issued_at: number;
    reason: string;
  } | null;
}

export interface SubagentStepTrace {
  seq: number;
  tool_call_id: string;
  tool_name: string;
  args: Record<string, unknown>;
  result: Record<string, unknown> | null;
  summary: string;
  status: "running" | "success" | "failed" | string;
  started_at: number;
  finished_at: number | null;
  duration_ms: number | null;
}

export interface SubagentJob {
  job_id: string;
  parent_session_id: string;
  worker_session_id: string;
  harness_id: string;
  goal: string;
  channel: string;
  state:
    | "IDLE"
    | "STARTING"
    | "RUNNING"
    | "STEERING"
    | "CANCELLING"
    | "SUCCEEDED"
    | "FAILED"
    | "CANCELLED"
    | "TIMED_OUT"
    | string;
  current_phase: string;
  step_count: number;
  max_steps: number;
  timeout_sec: number;
  steps: SubagentStepTrace[];
  pending_hints: string[];
  active_robot_task_id: string | null;
  control_mode: string;
  needs_confirmation: boolean;
  confirmation_prompt: string;
  needs_clarification: boolean;
  final_summary: string;
  error: string;
  adapter_meta: Record<string, unknown>;
  started_at_wall: number;
  updated_at_wall: number;
  finished_at_wall: number | null;
  elapsed_sec: number;
}

export interface SubagentStatusPayload {
  has_active: boolean;
  active_job: SubagentJob | null;
  recent_jobs: SubagentJob[];
}

export interface AgentConfigPayload {
  active_harness: string;
  dual_loop_enabled?: boolean;
  foreground_model?: string;
  mcp_url: string;
  lease: ControlLeaseSnapshot;
  config: {
    active_harness: string;
    dual_loop_enabled?: boolean;
    foreground_model?: string;
    foreground_max_steps?: number;
    foreground_timeout_sec?: number;
    subagent_default_max_steps?: number;
    subagent_default_timeout_sec?: number;
    prefer_plan_for_multi_step: boolean;
    local_fast_stop_enabled: boolean;
    wakeup_on_replan: boolean;
    wakeup_on_task_failure: boolean;
    max_history_turns: number;
  };
  harnesses: HarnessEntryItem[];
  subagent?: SubagentStatusPayload;
}

export interface McpTokenRecord {
  token_id: string;
  label: string;
  scope: string;
  token_masked: string;
  created_at: number;
}

export interface McpStatusPayload {
  enabled: boolean;
  running_http: boolean;
  host: string;
  port: number;
  mount_path: string;
  mcp_url: string;
  tools_exposed_count: number;
  allow_external_clients: boolean;
  lease: ControlLeaseSnapshot;
  external_tokens_count: number;
  tokens?: McpTokenRecord[];
  client_config_examples?: Record<string, unknown>;
}

export interface PeripheralStatusItem {
  peripheral_id: string;
  kind: string;
  label: string;
  installed: boolean;
  status: "online" | "degraded" | "offline" | "not_installed" | "uncalibrated" | string;
  safety_critical: boolean;
  capabilities: string[];
  sensor_id?: string | null;
  driver: string;
  reason: string;
  details: Record<string, unknown>;
  source: string;
  sampled_at: number;
}

export interface HardwareProfileSnapshot {
  hardware_model: string;
  adapter: string;
  is_simulation: boolean;
  calibration_valid: boolean;
  calibration_version?: string | null;
  installed_capabilities: string[];
  available_capabilities: string[];
  unavailable_capabilities: Record<
    string,
    { status: string; reason: string; peripheral_id: string; label?: string }
  >;
  peripherals: Record<string, PeripheralStatusItem>;
  summary_text: string;
}

export interface UnavailableToolItem {
  name: string;
  canonical_id: string;
  title: string;
  required_hardware: string[];
  missing_hardware: string[];
  hidden_from_mcp: boolean;
  reason: string;
}

export interface ToolItem {
  name: string;
  canonical_id: string;
  title: string;
  description: string;
  category: string;
  input_schema: Record<string, unknown>;
  output_schema: Record<string, unknown>;
  execution_mode: "request_response" | "async_job" | "persistent_service";
  safety_level: string;
  side_effect_level: string;
  required_resources: string[];
  required_hardware?: string[];
  optional_hardware?: string[];
  hardware_available?: boolean;
  missing_hardware?: string[];
  hardware_status_reason?: string;
  mcp_currently_exposed?: boolean;
  can_use_in_plan: boolean;
  mcp_exposed: boolean;
  enabled: boolean;
  origin: string;
  runtime: {
    dispatch_count: number;
    last_status: string;
    last_error: string;
    last_latency_ms: number | null;
  };
}

export interface SkillCatalogDocItem {
  name: string;
  description: string;
  version: string;
  origin: string;
  execution_type: string;
  status: string;
  tags: string[];
  capability_group?: string;
  preferred?: boolean;
  trigger_phrases?: string[];
  parameters?: Record<string, unknown>;
  recorded_mode?: string;
  required_tools: string[];
  required_hardware?: string[];
  available?: boolean;
  missing_hardware?: string[];
  unavailable_reason?: string;
  has_workflow: boolean;
  landmarks_count?: number;
  backed_tool_name?: string | null;
  backed_skill_id?: string | null;
  editable: boolean;
}

export interface SkillLandmarkSummary {
  landmark_id: string;
  name: string;
  aliases?: string[];
  kind: string;
  recorded_mode?: string;
  arm_build?: string;
  has_approach_joints?: boolean;
  approach_joints_rad?: number[] | null;
  approach_offset_m?: number[];
  ee_xyz_m?: number[];
  ee_pose_base_link?: { x?: number; y?: number; z?: number };
  gripper_open_ratio?: number;
  notes?: string;
}

export interface LearnedTrajectorySummary {
  recorded_mode?: string;
  recorded_adapter?: string;
  arm_build?: string;
  total_duration_sec?: number;
  default_speed_scale?: number | null;
  visual_alignment_mode?: "auto" | "required" | "off";
  verify_mode?: "auto" | "proprioceptive" | "vlm" | "off";
  wait_parameters?: Record<string, number>;
  refinement_history?: Array<{
    revision_id: string;
    op_kind: string;
    summary: string;
    applied_at_wall?: number;
  }>;
  segments?: Array<{
    segment_id: string;
    kind: string;
    segment_role?: string;
    title: string;
    duration_sec?: number;
    param_name?: string | null;
    gripper_action?: string | null;
    anchor_id?: string | null;
    speed_scale_override?: number | null;
    cartesian_bias_m?: number[];
    yaw_bias_deg?: number;
  }>;
  keyframes?: Array<{
    keyframe_id: string;
    t_sec: number;
    trigger: string;
    label?: string;
    visual_anchor?: {
      anchor_id?: string;
      role?: string;
      target_label?: string;
      target_query?: string;
      anchor_quality?: string;
      feature_count?: number;
      target_segment_ids?: string[];
    } | null;
    image_url?: string | null;
  }>;
}

export interface SkillDocDetail extends SkillCatalogDocItem {
  body: string;
  path: string;
  workflow: Record<string, unknown> | null;
  landmarks?: SkillLandmarkSummary[];
  pending_tools?: string[];
  resources: string[];
  trajectory_summary?: LearnedTrajectorySummary;
}

export interface TeachingStatusPayload {
  active: boolean;
  session_id: string | null;
  state: string;
  mode?: "new_skill" | "re_teach_segment";
  teach_mode?: "auto" | "trajectory" | "waypoint";
  target_skill_name?: string | null;
  target_segment_id?: string | null;
  goal: string;
  suggested_name: string;
  elapsed_sec: number;
  sample_count: number;
  events_count: number;
  keyframes_count: number;
  anchors_count?: number;
  landmarks_count?: number;
  tool_steps_count?: number;
  active_tool_block?: {
    tool_name: string;
    label?: string;
    started_t_sec?: number;
    tool_params?: Record<string, unknown>;
  } | null;
  has_staged_approach?: boolean;
  gripper_open_ratio: number;
  gripper_compliant?: boolean;
  arm_control_mode?: string;
  gravity_comp_active: boolean;
  last_event: string;
  recent_annotations: string[];
  last_saved_skill: Record<string, unknown> | null;
  error: string;
}

export interface MemoryEntryItem {
  memory_id: string;
  category: string;
  content: string;
  updated_date: string;
  source: string;
  pinned: boolean;
  is_manual: boolean;
}

export interface MemorySnapshotPayload {
  enabled: boolean;
  path: string;
  exists: boolean;
  raw_markdown: string;
  entries: MemoryEntryItem[];
  total_entries: number;
  total_lines: number;
  total_chars: number;
  categories: Record<string, string>;
  mtime: number;
}

export interface ContextPreviewPayload {
  snapshot_id: string;
  built_at_wall: number;
  channel: string;
  session_id: string;
  sections: {
    "1_system_prompt": string;
    "2_tool_definitions": {
      count: number;
      usage_guide: string;
      tools: Array<Record<string, unknown>>;
    };
    "3_robot_state": Record<string, unknown>;
    "4_world_state": Record<string, unknown>;
    "5_task_context": Record<string, unknown>;
    "6_user_instruction": Record<string, unknown>;
  };
  skill_catalog: Array<Record<string, unknown>>;
  persistent_memory?: {
    enabled?: boolean;
    path?: string;
    total_entries?: number;
    included_entries?: number;
    truncated?: boolean;
    markdown?: string;
  };
  approx_tokens: {
    system_instructions: number;
    dynamic_turn_context: number;
    tool_schemas_mcp: number;
  };
}

export interface SerialPortCandidate {
  device: string;
  by_id?: string | null;
  vid: string;
  pid: string;
  manufacturer: string;
  product: string;
  is_dm_candidate: boolean;
  is_likely_non_can: boolean;
}

export interface ArmMotorItem {
  name: string;
  label: string;
  motor_id: string;
  model: string;
  online: boolean;
  status_code?: number | null;
  status_label: string;
  pos_rad: number;
  pos_deg: number;
  vel_rad_s: number;
  torque_nm: number;
  t_mos_c?: number | null;
  t_rotor_c?: number | null;
  min_rad: number;
  max_rad: number;
  within_limits: boolean;
}

export interface ArmMotionSpeedConfig {
  default_joint_velocity_rad_s: number;
  default_joint_velocity_deg_s: number;
  min_joint_velocity_rad_s: number;
  max_safe_joint_velocity_rad_s: number;
  hard_limit_joint_velocity_rad_s: number;
  speed_percent: number;
}

export interface ArmMotorsDiagnostics {
  adapter: string;
  is_simulation: boolean;
  connected: boolean;
  torque_enabled: boolean;
  zero_mode: boolean;
  layer1_verified?: boolean;
  safety_state?: string;
  connect_error?: string | null;
  serial_port?: string | null;
  available_ports: SerialPortCandidate[];
  gripper_closed_rad: number;
  gripper_open_rad: number;
  gripper_open_ratio: number;
  speed_config?: ArmMotionSpeedConfig;
  ee_pose: {
    x: number;
    y: number;
    z: number;
    roll: number;
    pitch: number;
    yaw: number;
  };
  motors: ArmMotorItem[];
}

# 公共数据结构定义规范 (Shared Data Structures)

> **文档定位**：本文件汇总 `rebot-agent` 跨模块共享的核心 Pydantic v2 数据模型、枚举类型、坐标系换算规范、时间基准规范与状态机定义。  
> **多 Agent 变更规则**：新增可选字段（带默认值）属于向后兼容变更；修改或删除已有字段名、类型、枚举值属于 **Breaking Change**，必须先经 Coordinator 审批并同步更新前后端及测试。

---

## 1. 全局基础规范（坐标系、单位、时间戳）

### 1.1 物理单位标准（严禁混用）
| 物理量 | 标准单位 | 命名后缀约定 | 示例 |
|---|---|---|---|
| 位置 / 长度 / 半径 | 米 (`m`) | `_m` | `x`, `width_m=1.20`, `max_reach_m=0.767` |
| 标定误差 / 停止距离 | 毫米 (`mm`) | `_mm` | `baseline_mm`, `stopping_distance_mm` |
| 角度 / 关节角 | 弧度 (`rad`) | `_rad` | `roll`, `joint_positions_rad` |
| 关节角速度 | 弧度/秒 (`rad/s`) | `_rad_s` | `joint_velocities_rad_s` |
| 关节力矩 | 牛·米 (`Nm`) | `_nm` | `joint_torques_nm`, `max_joint_torque_nm` |
| 质量 / 负载 | 千克 (`kg`) | `_kg` | `mass_kg`, `rated_payload_kg` |
| 延迟 / 超时 / 时长 | 毫秒 (`ms`) 或秒 (`s`) | `_ms` / `_sec` | `latency_ms`, `timeout_sec`, `ttl_sec` |

### 1.2 三大坐标系与精确换算公式
1. **`base_link`（机械臂基座坐标系，所有物理运动规划与安全的唯一真相坐标）**
   - 原点：B601 基座中心桌面投影点。
   - `+X`：机械臂正前方（指向办公桌后沿/显示器方向）。
   - `+Y`：机械臂左侧。
   - `+Z`：竖直向上（桌面高度 `z = 0.0`）。
2. **`camera_color_optical_frame` / `camera_left_optical_frame`（相机光学坐标系）**
   - 必须通过有效 `CalibrationTransform` 且 `calibration_version` 严格匹配后，才可转换到 `base_link`。
3. **办公桌面 2D 物理坐标系（`DeskSurfaceConfig` + `ArmBasePlacement`，用于 1:1 俯视图编辑）**
   - 原点：办公桌**前左角**。
   - `desk_x` ∈ `[0, width_m]`：从左向右。
   - `desk_y` ∈ `[0, depth_m]`：从前向后（用户侧 → 显示器侧）。
   - **与 `base_link` 的精确互转公式**（前后端必须严格一致）：
     ```text
     robot_x = desk_y - arm_base.desk_y_m
     robot_y = arm_base.desk_x_m - desk_x

     desk_x  = arm_base.desk_x_m - robot_y
     desk_y  = arm_base.desk_y_m + robot_x
     ```

### 1.3 双时间口径规范（严禁混用）
- **`time.monotonic()`（单调时钟）**：用于所有 **TTL 新鲜度判定、动作先后顺序校验（`post_obs.sampled_at >= action_finished_at`）、看门狗超时、安全停机/停稳耗时计量与性能基准指标**。
  - 字段命名：`sampled_at`、`captured_at`、`started_at`、`finished_at`、`action_started_at`、`action_finished_at`、`monotonic_ts`。
- **`time.time()`（UTC Unix 挂钟时间）**：仅用于 **UI 展示、SQLite 日志记录与文件归档排序**。
  - 字段命名：`wall_time`、`timestamp`、`created_at`、`updated_at`。

---

## 2. 分层配置模型 (`src/rebot_agent/core/config.py`)

| 模型类 | 关键字段与默认值 | 说明 |
|---|---|---|
| `SystemConfig` | `name`, `mode="simulation"`, `target_platform="pc_mock"`, `host`, `port=8000`, `data_dir="data"`, `sqlite_path`, `log_level` | 运行模式仅允许 `"simulation"` 或 `"hardware"` |
| `Layer1SafetyRecord` | `verified=False`, `estop_wiring`, `sto_verified`, `driver_torque_protection_verified`, `mechanical_limits_verified`, `tested_stop_time_ms`, `tested_stop_distance_mm` | 实机安全核验登记；`verified=False` 时实机适配器拒绝运动 |
| `ArmLimitsConfig` | `dof=6`, `max_reach_m=0.767`, `recommended_reach_m=0.55`, `rated_payload_kg=1.5`, `joint_min_rad[6]`, `joint_max_rad[6]`, `max_joint_velocity_rad_s=1.8`, `max_ee_speed_m_s=0.45`, `max_joint_torque_nm=12.0` | B601-DM / RS 运动学与动力学边界 |
| `SettlingConfig` | `velocity_threshold_rad_s=0.02`, `hold_duration_sec=0.08`, `confirm_timeout_sec=1.5` | 取消/停止后的停稳确认判定参数 |
| `DeskSurfaceConfig` | `width_m=1.20` (`[0.40, 3.00]`), `depth_m=0.75` (`[0.35, 2.00]`) | 物理桌面长宽（1:1 地图缩放基准） |
| `ArmBasePlacement` | `desk_x_m=0.60`, `desk_y_m=0.08` | 机械臂基座在桌面上的安装坐标 |
| `BoundingBox3D` | `x_min, x_max, y_min, y_max, z_min, z_max` + `contains(x, y, z) -> bool` | 3D 轴对齐包围盒（`base_link`） |
| `KeepOutZone` | 继承 `BoundingBox3D` + `zone_id`, `label` | 避障禁区（如显示器、用户胸前安全缓冲区） |
| `DeskZone` | `label`, `center: list[float]`, `bounds: BoundingBox3D` | 桌面功能分区（要求两两无歧义、长宽 ≥ 4cm） |
| `WorkspaceConfig` | `frame_id="base_link"`, `unit="m"`, `desk_surface`, `arm_base`, `safe_workspace_bounds`, `keep_out_zones`, `desk_zones` | 完整桌面工作区布局（可热持久化至 `workspace_desk_custom.yaml`） |
| `ModelProviderConfig` | `provider_id`, `name`, `vendor=""`, `kind="mock"\|"openai_compat"\|"anthropic"`, `base_url`, `api_key_ref`, `model_name`, `capabilities: list[str]`, `is_local`, `priority`, `timeout_sec`, `max_retries`, `enabled`, `extra_params` | 严禁在此模型中存放明文 API Key，仅存 `api_key_ref` |
| `VoiceConfig` | `vad_provider="silero_vad"`, `vad_threshold=0.5`, `vad_neg_threshold=None`, `vad_model_path=""`, `vad_auto_download=True`, `vad_rms_threshold=450.0`, `vad_silence_sec=0.65`, `wake_word_enabled`, `wake_words`, `stt_vendor`, `stt_provider`, `stt_model`, `tts_vendor`, `tts_provider`, `tts_model`, `tts_voice`, `remote_stt_base_url`, `remote_tts_base_url`, `stt_api_key_ref`, `tts_api_key_ref`, `audio_input_device="auto"`, `audio_output_device="auto"`, `hardware_playback_enabled=True`, `barge_in_enabled=True` | 语音服务及 ReSpeaker XVF3800 音频设备配置（默认 Silero VAD v6 ONNX） |
| `SkillsConfig` | `installed_dir="data/installed_skills"`, `allow_upload_install=True`, `allow_remote_install=True`, `max_package_size_mb=10.0`, `registry_url`, `registry_publish_url`, `registry_api_key_ref` | 动态技能包安装与远端技能商店配置 |
| `AppConfig` | 聚合 `system`, `hardware`, `calibration`, `safety`, `world`, `models`, `voice`, `workspace`, `skills` | 顶层强类型配置树 |

---

## 3. 世界状态与传感观测模型 (`src/rebot_agent/world/models.py`)

> **核心不变量**：`SkillReceipt`（技能声称的结果）与传感器观测（`objects`、`arm`、`gripper_feedback`、`obstacles`）严格分离存放，验证器只能信任动作结束时间戳之后的新观测。

| 模型类 | 关键字段 | 职责与约束 |
|---|---|---|
| `Pose3D` | `x, y, z, roll=0, pitch=0, yaw=0`, `frame_id="base_link"`, `unit="m"`, `sampled_at`, `wall_time`, `source`, `calibration_version: str \| None` | 所有空间坐标必须显式带坐标系、单位与标定版本 |
| `CalibrationTransform` | `version`, `camera_frame`, `base_frame`, `translation_m[3]`, `rotation_rpy_rad[3]`, `valid: bool`, `hand_eye_mode`, `hand_eye_matrix_4x4`, `calibration_source`, `intrinsics_k` | 完整 6-DoF SE(3) 变换：支持 `eye_in_hand`（动态 $T_{\text{base\_ee}}(t) \cdot T_{\text{ee\_cam}}$）与 `eye_to_hand`（静态 $T_{\text{base\_cam}}$），按 `camera_id` 独立隔离多路标定 |
| `PerceivedObject` | `object_id`, `category`, `label`, `pose: Pose3D`, `dimensions_m[3]`, `mass_kg`, `confidence`, `graspable`, `fragile`, `zone: str \| None`, `sampled_at`, `ttl_sec=8.0` | 提供 `is_fresh(now_monotonic, max_age_sec)` |
| `ArmState` | `joint_positions_rad[6]`, `joint_velocities_rad_s[6]`, `joint_torques_nm[6]`, `ee_pose: Pose3D`, `gripper_open_ratio`, `is_moving`, `controller_stopped`, `mode`, `sampled_at` | `SafetySupervisor` 停稳确认和碰撞力矩检测的直接依据 |
| `GripperFeedback` | `open_ratio`, `contact_force_n`, `is_holding_detected`, `held_object_hint`, `torque_nm`, `max_torque_nm`, `temperature_c`, `thermal_derated`, `sampled_at`, `source` | 独立于抓取技能回执的夹爪物理传感状态（含实时力矩、限幅上限与温控降额状态） |
| `ObstacleInfo` | `obstacle_id`, `source`, `distance_m`, `direction_vec[3]`, `severity: "info"\|"warning"\|"critical"`, `sampled_at`, `ttl_sec=1.0` | 障碍物距离（≤0.30m 预警减速，≤0.15m 触发急停/故障停机） |
| `HumanState` | `detected`, `hand_pose: Pose3D \| None`, `min_distance_m: float \| None`, `sampled_at` | 人手追踪目标与人机最小安全距离输入 |
| `SensorHealth` | `sensor_id`, `status: "online"\|"degraded"\|"offline"`, `fps`, `last_heartbeat`, `error_message` | 传感器健康态（`offline` 触发安全保护） |
| `SkillReceipt` | `receipt_id`, `task_id`, `step_id`, `skill_id`, `reported_success`, `reported_output`, `action_started_at`, `action_finished_at` | 仅作审计回执，绝不作为物理真值覆盖观测 |
| `ActiveTaskSummary` | `task_id`, `goal`, `state`, `current_step_id`, `progress` | 供意图路由与界面感知当前执行中任务 |
| `WorldSnapshot` | `captured_at`, `calibration_version`, `calibration_valid`, `objects: dict[str, PerceivedObject]`, `objects_updated_at`, `arm`, `gripper_feedback`, `obstacles`, `human`, `sensors`, `active_task`, `recent_receipts`, `desk_zones` | 不可变只读世界快照，提供 `is_fresh(domain, max_age_sec)` 与 `find_object(query)` |

---

## 4. 意图理解与模型协同模型

### 4.1 意图模型 (`src/rebot_agent/intent/schemas.py`)
- **`IntentType` (StrEnum)**：`STOP_CANCEL` | `SIMPLE_CONTROL` | `EMOTION` | `COMPLEX_TASK` | `CHAT` | `CLARIFICATION_NEEDED` | `CONFIRMATION_REPLY`
- **`IntentResult`**：`intent_type`, `confidence`, `fast_path: bool`, `goal`, `action`, `target_object`, `target_zone`, `emotion`, `constraints: dict`, `priority`, `clarification_question`, `confirmed: bool | None`, `route_source: "rule"|"local_slm"|"cloud_llm"`, `latency_ms`
- **`ConversationTurn`**：`role: "user"|"assistant"`, `text`, `modality: "text"|"voice"`, `timestamp`, `intent_type`, `task_id`
- **`PendingClarification`**：`original_text`, `missing_slot: "target_object"|"target_zone"|"confirm_task"`, `task_id`, `partial_intent`, `created_at`

### 4.2 模型协同模型 (`src/rebot_agent/models/base.py`)
- **`ModelCapability` (StrEnum)**：`intent_fast` | `chat` | `planning` | `replanning` | `vision_local` | `vision_semantic`
- **`ChatMessage`**：`role: "system"|"user"|"assistant"`, `content: str`
- **`ModelRequest`**：`capability: ModelCapability`, `messages: list[ChatMessage]`, `temperature=0.2`, `max_tokens=1024`, `json_mode=False`, `context: dict`
- **`ModelResponse`**：`provider_id`, `model_name`, `content`, `parsed_json: dict | None`, `latency_ms`, `prompt_tokens`, `completion_tokens`, `is_local`, `fallback_used`, `raw_metadata`

---

## 5. 任务规划与确定性执行状态机模型

### 5.1 规划 DAG 模型 (`src/rebot_agent/planner/plan_schema.py`)
- **`FailureAction` (StrEnum)**：`abort` | `retry_safe_only` | `reperceive_and_replan` | `ask_user` | `skip`
- **`PlanStep`**：`step_id`, `title`, `skill_id`, `params: dict`, `depends_on: list[str]`, `condition: str | None`（仅白名单 AST 表达式）, `expected_postconditions: list[str]`, `on_failure: FailureAction`, `max_retries=0`, `timeout_sec`, `requires_confirmation=False`, `allow_parallel=False`
- **`TaskPlan`**：`plan_id`, `goal`, `source: "fast_path"|"llm_planner"|"replan"`, `priority=50`, `steps: list[PlanStep]`, `max_replan_attempts=2`, `requires_user_confirmation=False`, `confirmation_prompt`, `created_at`, `metadata`

### 5.2 执行记录与验证模型 (`src/rebot_agent/executor/{engine,verifier}.py`)
- **`TaskState` (StrEnum)**：`PENDING`, `VALIDATING`, `AWAITING_CONFIRM`, `READY`, `RUNNING`, `PAUSED`, `REPLANNING`, `CANCELLING`, `CANCELLED`, `PREEMPTED_BY_SAFETY`, `SUCCEEDED`, `FAILED`
- **`StepState` (StrEnum)**：`PENDING`, `WAITING_DEPS`, `ACQUIRING_LOCKS`, `PRECHECK`, `EXECUTING`, `VERIFYING`, `SUCCEEDED`, `FAILED`, `SKIPPED`, `CANCELLED`, `ABORTED`
- **`StepExecutionRecord`**：`step_id`, `title`, `skill_id`, `state`, `attempts`, `started_at`, `finished_at`, `duration_ms`, `error_code`, `message`, `output`, `verification_outcome`
- **`TaskRecord`**：`task_id`, `goal`, `source`, `priority`, `state`, `plan: TaskPlan`, `steps: dict[str, StepExecutionRecord]`, `validation_errors`, `validation_warnings`, `confirmation_prompt`, `replan_count`, `failure_reason`, `progress` (`0.0..1.0`)
- **`VerificationResult`**：`passed: bool`, `outcome: "verified"|"empty_grasp_conflict"|"target_not_in_zone"|"stale_evidence"|"skill_failed"|"failed"`, `reason`, `should_reperceive: bool`, `allow_replan: bool`

```mermaid
stateDiagram-v2
    [*] --> PENDING
    PENDING --> VALIDATING
    VALIDATING --> FAILED: 静态校验未通过
    VALIDATING --> AWAITING_CONFIRM: 高风险/易碎待确认
    VALIDATING --> READY: 校验通过
    AWAITING_CONFIRM --> READY: 用户确认
    AWAITING_CONFIRM --> CANCELLED: 用户拒绝/取消
    READY --> RUNNING
    RUNNING --> PAUSED: pause_task
    PAUSED --> RUNNING: resume_task(安全复核通过)
    RUNNING --> REPLANNING: object_shifted / 可恢复失败
    REPLANNING --> RUNNING: 新计划校验通过
    REPLANNING --> FAILED: 重规划达上限或失败
    RUNNING --> CANCELLING: cancel_task / soft_stop
    CANCELLING --> CANCELLED: 停稳确认通过并释放锁
    CANCELLING --> PREEMPTED_BY_SAFETY: 停稳超时 -> FAULT_STOP
    RUNNING --> PREEMPTED_BY_SAFETY: SafetySupervisor 抢占
    RUNNING --> SUCCEEDED: 全部步骤核验通过
    RUNNING --> FAILED: 不可恢复失败 / 空抓冲突
```

---

## 6. 技能插件 SDK 模型 (`src/rebot_agent/skills/sdk/`)

- **`SafetyLevel`**：`read_only` | `low_risk` | `medium_risk` | `high_risk`
- **`SideEffectLevel`**：`none` | `reversible` | `physical_state_change`（**禁止自动盲目重试**） | `critical`
- **`HardwareResource`**：`arm_motion` | `gripper` | `rgbd_camera` | `audio_out`
- **`SkillErrorCode`**：`OK`, `INVALID_PARAMS`, `PRECONDITION_FAILED`, `RESOURCE_BUSY`, `SAFETY_BLOCKED`, `SAFETY_PREEMPTED`, `CALIBRATION_INVALID`, `CANCELLED`, `TIMEOUT`, `OBJECT_NOT_FOUND`, `IK_UNREACHABLE`, `POSTCONDITION_FAILED`, `GRASP_EMPTY`, `HARDWARE_ERROR`, `INTERNAL_ERROR`
- **`SkillManifest`**：`skill_id`, `name`, `description`, `version`, `category`, `input_schema`, `output_schema`, `preconditions`, `expected_postconditions`, `required_resources`, `safety_level`, `side_effect_level`, `timeout_sec`, `cancellable`, `concurrent_allowed`, `requires_confirmation`, `transport`, `enabled`, `implementation_mode` (`"mock"|"hardware"|"hybrid"`), `origin` (`"builtin"|"uploaded"|"remote"|"local_dir"`), `author`, `tags`, `trigger_keywords`, `removable`, `overrides_builtin`
- **`SkillResult`**：`ok`, `error_code`, `message`, `output: dict`, `started_at`, `finished_at`, `first_motion_at`, `metadata`
- **`SkillContext` (dataclass)**：`world`, `robot`, `safety`, `observation`, `event_bus`, `cancel_event: threading.Event`, `metrics`, `task_id`, `step_id`, `step_outputs: dict[str, dict]`

---

## 7. 安全监督与硬件控制模型

### 7.1 安全状态机模型 (`src/rebot_agent/safety/states.py`)
- **`SafetyState` (8 态)**：`BOOTING` | `SELF_CHECK` | `SAFE_IDLE` | `SAFE_ACTIVE` | `WARNING` | `FAULT_STOP` | `ESTOP_LATCHED` | `RECOVERY_REQUIRED`
- **`SafetyVerdict`**：`allowed: bool`, `state: SafetyState`, `reason`, `effective_speed_scale: float`, `requires_user_confirmation: bool`, `details: dict`
- **`SafetyIncident`**：`incident_id`, `timestamp`, `monotonic_ts`, `previous_state`, `new_state`, `severity: "info"|"warning"|"fault"|"estop"`, `source`, `reason`, `event_to_stop_cmd_ms`, `event_to_rest_ms`, `stopping_distance_mm`, `details`
- **`SettlingResult`**：`settled: bool`, `reason`, `elapsed_ms`, `last_max_joint_vel_rad_s`, `fault_triggered: bool`

```mermaid
stateDiagram-v2
    [*] --> BOOTING
    BOOTING --> SELF_CHECK: start()
    SELF_CHECK --> SAFE_IDLE: 自检通过
    SAFE_IDLE --> SAFE_ACTIVE: 运动执行中
    SAFE_ACTIVE --> SAFE_IDLE: 运动完成
    SAFE_ACTIVE --> WARNING: 障碍物预警(<=0.30m)降速
    WARNING --> SAFE_ACTIVE: 障碍物清除
    SAFE_IDLE --> FAULT_STOP: 传感器/看门狗/碰撞/停稳超时
    SAFE_ACTIVE --> FAULT_STOP: 障碍停机(<=0.15m)/超矩/失联
    WARNING --> FAULT_STOP: 障碍逼近停机区
    SAFE_IDLE --> ESTOP_LATCHED: 软件/硬件急停
    SAFE_ACTIVE --> ESTOP_LATCHED: 急停旁路抢占
    FAULT_STOP --> ESTOP_LATCHED: 触发急停
    FAULT_STOP --> SELF_CHECK: 故障清除 + reset_safety()人工授权
    ESTOP_LATCHED --> SELF_CHECK: 解除急停 + reset_safety()人工授权
```

### 7.2 硬件运动模型 (`src/rebot_agent/hardware/base.py`)
- **`MotionCommandType`**：`move_pose` | `move_joints` | `set_gripper` | `home` | `park` | `emotion` | `track_step` | `replay_trajectory`
- **`MotionCommand`**：`command_type`, `target_pose: Pose3D | None`, `target_joints_rad: list[float] | None`, `gripper_open_ratio: float | None`, `speed_scale=1.0`, `estimated_payload_kg=0.0`, `requires_calibration_check=False`, `metadata`
- **`MotionResult`**：`ok: bool`, `message`, `sdk_returned_at`, `first_motion_at`, `stopping_distance_mm`, `details`

---

## 8. 语音交互与单目/双目 ChArUco 标定模型

### 8.1 语音模型 (`src/rebot_agent/voice/base.py` & `audio_io.py`)
- **`SttResult`**：`text`, `confidence`, `language`, `latency_ms`, `provider`
- **`TtsChunk`**：`seq`, `audio_b64`, `mime_type` (`"audio/wav"` 或 `"audio/mpeg"`), `text_segment`, `is_final`, `first_chunk_latency_ms`
- **`HardwareAudioStatus` (dict)**：`listening: bool`, `state: "idle"|"listening"|"speech_detected"|"processing"|"speaking"|"error"`, `session_id`, `input_device`, `output_device`, `current_rms`, `peak_rms`, `last_transcript`, `last_reply`, `last_error`, `turns_count`, `updated_at`

### 8.2 单目/双目 ChArUco 与手眼标定模型 (`src/rebot_agent/calibration/models.py`)
- **`CameraMode`**：`monocular` | `stereo`
- **`StereoCameraSourceType`（别名 `CameraSourceType`）**：`mock_mono` | `usb_mono` | `mock_stereo` | `usb_sbs` | `usb_dual`
- **`ArucoDictionaryName`**：`DICT_4X4_50..1000` | `DICT_5X5_50..1000`（默认 `DICT_5X5_100`） | `DICT_6X6_50..1000` | `DICT_7X7_50..1000` | `DICT_ARUCO_ORIGINAL`
- **`HandEyeMode`**：`eye_in_hand` | `eye_to_hand`
- **`CameraStreamConfig`**（持久化至 `data/calibrations/camera_config.json`）：`camera_mode`, `source_type`, `left_device`, `right_device`, `width=640`, `height=480`, `fps=15`, `draw_corners_overlay=True`, `squares_x=7`, `squares_y=5`, `square_size_m=0.030`, `marker_size_m=0.022`, `aruco_dict="DICT_5X5_100"`, `min_charuco_corners=6`
- **`CalibrationCaptureRequest`**：`num_samples` (`4..50`), `camera_mode`, `squares_x`, `squares_y`, `square_size_m`, `marker_size_m`, `aruco_dict`, `min_charuco_corners`, `hand_eye_mode`, `settle_wait_sec`, `speed_scale`, `require_both_corners`, `session_name`
- **`CalibrationBundle`**（持久化至 `data/calibrations/active_calibration.json`）：聚合 `calibration_version`, `camera_mode`, `source_type`, `is_simulation`, `board_type="charuco"`, `squares_x`, `squares_y`, `square_size_m`, `marker_size_m`, `aruco_dict`, `hand_eye_mode`, `mono_left: MonoIntrinsicsResult`, `mono_right: MonoIntrinsicsResult | None`, `stereo: StereoCalibrationResult | None`, `hand_eye: HandEyeCalibrationResult`, `verification: CalibrationVerificationReport`, `is_calibrated: bool`

---

## 9. 事件总线与 WebSocket 帧格式 (`src/rebot_agent/core/event_bus.py` & `api/app.py`)

### 9.1 `Event` 结构
```json
{
  "event_id": "a1b2c3d4e5f6",
  "topic": "task.updated",
  "source": "executor",
  "priority": 50,
  "timestamp": 1764840000.123,
  "monotonic_ts": 4123.456,
  "payload": {}
}
```

### 9.2 WebSocket `/ws/events` 推送帧类型
| `type` 字段 | 频率/触发条件 | 载荷结构 |
|---|---|---|
| `"init"` | 客户端建连时推 1 次 | `{"type": "init", "safety": ..., "world": ..., "tasks": [...]}` |
| `"telemetry"` | 2Hz 周期广播 | `{"type": "telemetry", "safety": ..., "world": ..., "resources": ..., "locks": ..., "voice_hw": ..., "subagent": ...}` |
| `"event"` | 任意 `EventBus` 事件实时转发 | `{"type": "event", "event": <Event>}` |
| `"pong"` | 收到文本 `"ping"` 时响应 | `{"type": "pong"}` |

---

## 10. 三层协同双循环数据模型 (`src/rebot_agent/agent/models.py`)

- **`SubagentState` (StrEnum)**：`IDLE | STARTING | RUNNING | STEERING | CANCELLING | SUCCEEDED | FAILED | CANCELLED | TIMED_OUT`
- **`SubagentStepTrace`**：`seq`, `tool_call_id`, `tool_name`, `args`, `result`, `summary`, `status` (`running | success | failed`), `started_at`, `finished_at`, `duration_ms`
- **`SubagentJob`**：`job_id`, `parent_session_id`, `worker_session_id`, `harness_id`, `goal`, `channel`, `state: SubagentState`, `current_phase`, `step_count`, `max_steps`, `timeout_sec`, `steps: list[SubagentStepTrace]`, `pending_hints: list[str]`, `active_robot_task_id`, `control_mode`, `needs_confirmation`, `confirmation_prompt`, `needs_clarification`, `final_summary`, `error`, `adapter_meta`, `started_at_wall`, `started_at_mono`, `updated_at_wall`, `finished_at_wall`, `elapsed_sec`
- **`AgentTurnResult` 增量字段**（向后兼容默认值 `None`）：`subagent_job_id: str | None = None`、`subagent: dict[str, Any] | None = None`、`control_mode` 新增 `"subagent"` 与 `"teaching"`。

---

## 11. 拖动示教与习得技能数据模型 (`src/rebot_agent/robot_runtime/teaching/models.py`)

- **`TeachSessionState` (StrEnum)**：`IDLE | RECORDING | PAUSED | COMPILING | FAILED`
- **`TeachSampleFrame`**：`t_sec`（单调相对秒）、`joints_rad[6]`、`ee_pose_xyz[3]`、`ee_pose_rpy[3]`、`gripper_open_ratio`、`gripper_holding`、`joint_torques_nm[6]`
- **`TeachEvent`**：`t_sec`、`kind`（`gripper | annotation | explicit_wait | keyframe | visual_anchor | landmark_mark | tool_block_start | tool_block_end | tool_step | pause | resume`）、`label`、`payload`
- **`VisualAnchorSpec`**：L2 前景隔离视觉锚点（`anchor_id`、`role`、`target_segment_ids`、`alignment_strategy`、`target_query`/`target_label`、`ref_bbox_norm`、`ref_fg_polygon_norm`、`ref_hsv_hist`、`ref_image_rel_path`、`ref_joints_rad`、`anchor_quality`、`max_correction_xy_m`/`z_m`/`yaw_deg`、`on_align_failure`）
- **`PostVerifySpec`**：动作后真实传感闭环验收契约（`check_gripper_holding`、`expected_open_ratio`、`ref_post_image_rel_path`、`verify_prompt`）
- **`RefinementRecord`**：可回滚优化/微调/单段重教历史条目（`revision_id`、`op_kind`、`summary`、`patch`、`backup_rel_path`）
- **`KeyframeAnchor`**：`keyframe_id`、`t_sec`、`trigger`、`image_rel_path`（`keyframes/*.jpg`）、`joints_rad`、`ee_pose_base_link`、`gripper_open_ratio`、`calibration_version`、`visual_anchor`（序列化 `VisualAnchorSpec`）
- **`LearnedSegment`**：`segment_id`、`kind`（`motion | gripper | wait | tool_call | landmark_move`）、`segment_role`（`transit | interaction | gripper | wait | tool_call | landmark`）、`title`、`frame_start`/`frame_end`、`speed_scale_override`、`gripper_action`/`target_open_ratio`、`duration_sec`/`param_name`、`tool_name`/`tool_params`/`param_bindings`/`preserve_gripper_state`、`landmark_id`/`landmark_name`/`landmark_phase`、`anchor_id`、`cartesian_bias_m`、`yaw_bias_deg`、`verify_spec`、`annotation`、`keyframe_ids`
- **`LearnedTrajectoryV1`**：落盘至 `data/skills/learned/<slug>/trajectory.json`（兼容 v1.0 / v1.1），含 `recorded_mode`、`arm_build`、`teach_mode`（`auto | trajectory | waypoint`）、`fps`、`start_joints_rad`、`end_joints_rad`、`wait_parameters`、`segments`、`frames_encoded`、`keyframes`、`visual_alignment_mode`（`auto | required | off`）、`verify_mode`、`default_speed_scale`、`refinement_history`、`safety_check`
- **`TeachSessionSnapshot`**：`active`、`session_id`、`state`、`mode`（`new_skill | re_teach_segment`）、`teach_mode`（`auto | trajectory | waypoint`）、`target_skill_name`、`target_segment_id`、`goal`、`suggested_name`、`elapsed_sec`、`sample_count`、`events_count`、`keyframes_count`、`anchors_count`、`landmarks_count`、`tool_steps_count`、`active_tool_block`、`has_staged_approach`、`gripper_open_ratio`、`gripper_compliant`、`arm_control_mode`、`gravity_comp_active`、`last_event`、`recent_annotations`、`last_saved_skill`、`error`
- **`CompiledLearnedSkill`**：`compiled_style`（`l1_trajectory | hybrid_trajectory_tools | hybrid_waypoint_tools`）、`tool_call_segments`、`landmark_segments`、`landmarks_saved`、`workflow_steps_count`、`pending_tools: list[str]` 等编译回执字段

---

## 12. 技能内空间地标数据模型 (`src/rebot_agent/robot_runtime/landmarks.py`)

- **`SpatialLandmark`**：随对应技能独立存放在 `<skill_dir>/landmarks.json`（或非示教期暂存 `<data_dir>/landmarks_draft.yaml`），严禁跨技能串联覆盖：
  - 身份与分类：`landmark_id`（ASCII slug）、`name`、`aliases: list[str]`、`kind`（`pose | place_zone | recess_target | press_target | grasp_point | waypoint`）
  - 精确 6-DoF 目标位姿：`joints_rad: list[float]`、`ee_pose_base_link: {x, y, z, roll, pitch, yaw}`（`base_link` 米/弧度）、`gripper_open_ratio`
  - 无碰撞安全进出预备位：`approach_joints_rad` / `approach_ee_pose_base_link`（实录双点优先）、`approach_offset_m`（开放桌面类 `place_zone`/`grasp_point` 默认 `[0, 0, 0.08]`，凹槽/按钮类 `recess_target`/`press_target` 默认 `[0, 0, 0]` 防碰撞顶盖）、`retract_offset_m`
  - Hard Invariant #8 诚实隔离字段：`recorded_mode`（`hardware | simulation`）、`arm_build`（`dm | rs | sim`）、`recorded_adapter`、`calibration_version`、`captured_while_moving`、`notes`、`created_at_wall`、`updated_at_wall`

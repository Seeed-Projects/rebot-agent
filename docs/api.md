# ReBot Agent API 接口文档

服务默认监听 `http://0.0.0.0:8000`，同时提供交互式 Swagger 文档 `/docs` 与 OpenAPI Schema `/openapi.json`。

> **敏感凭据安全策略**：所有模型及语音服务的 `api_key` 仅接受写入（由后端 `SecretStore` 使用 Fernet 加密存储），查询接口仅返回脱敏掩码（如 `sk-****1234`），且日志全局自动脱敏。

## 1. 系统概览与世界状态

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/system/overview` | 机械臂在线状态、安全态、活跃任务、模型健康、CPU/RAM 与单调时钟指标 |
| `GET` | `/api/v1/world` | 完整 `WorldSnapshot`、物理桌面尺寸（`desk_surface`）、机械臂基座位置（`arm_base`）、活动半径（`arm_reach`）、工作空间边界、禁区列表与硬件资源锁状态 |
| `PUT` | `/api/v1/workspace` | 更新物理桌面尺寸、机械臂基座位置以及各桌面功能区域（增/删/改/拖动/调整长宽，自动持久化至 `workspace_desk_custom.yaml` 并热同步至 `WorldStateStore`） |
| `POST` | `/api/v1/workspace/reset` | 恢复默认桌面布局（清除自定义覆盖文件并重新加载 `configs/workspace_desk.yaml`） |

## 2. 模型与路由管理

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/models` | 获取已注册模型列表（API Key 已脱敏）、健康/熔断状态、路由表、网络模式及内置厂商预设（OpenAI / Claude / Gemini / DeepSeek / 通义千问 / 硅基流动 / 智谱 / 豆包 / Ollama 等） |
| `POST` | `/api/v1/models` | 新增或更新模型 Provider（支持 `openai_compat` / 原生 `anthropic` / `mock`，官方 Base URL 可选填自动补全，支持 `promote_to_routing` 一键置顶并自动持久化至 `models_custom.yaml`） |
| `PUT` | `/api/v1/models/{provider_id}` | 更新指定模型 Provider 配置或启停状态 |
| `DELETE` | `/api/v1/models/{provider_id}` | 删除模型 Provider 并同步持久化 |
| `POST` | `/api/v1/models/{provider_id}/test` | 测试模型连通性与响应延迟 |
| `PUT` | `/api/v1/models/routing` | 更新各能力（`intent_fast`/`chat`/`planning`/`replanning`/`vision_*`）的降级路由链并持久化 |
| `POST` | `/api/v1/models/network-mode` | 切换在线/断网离线模拟模式（`{"online": false}`） |

## 3. 语音服务管理与 ReSpeaker 硬件音频

语音配置中的 `stt_vendor`、`tts_vendor` 可分别设为 `volcengine`。在豆包语音新版控制台开通流式识别 2.0（小时版 `volc.seedasr.sauc.duration`、并发版 `volc.seedasr.sauc.concurrent`，通过 WebSocket 一句话识别），或开通录音文件识别极速版（`volc.bigasr.auc_turbo`）或语音合成 2.0（`seed-tts-2.0`），将语音 API Key 填入相应密钥栏。两项均已授权时可填写同一把 Key。服务连接检测使用一秒合成静音和“测试”二字验证所选火山资源，会产生 API 调用。

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/voice/config` | 查询 VAD / 唤醒词 / STT / TTS 配置、脱敏密钥状态、厂商预设目录及 ReSpeaker 硬件监听状态 |
| `PUT` | `/api/v1/voice/config` | 更新 STT/TTS 厂商预设、模型/音色、可选自定义 Base URL、加密 API Key、VAD 参数及输入输出设备，并持久化至 `voice_custom.yaml` |
| `GET` | `/api/v1/voice/devices` | 枚举本机 PulseAudio/PipeWire 麦克风与扬声器设备（自动识别并优先推荐 `reSpeaker XVF3800`） |
| `POST` | `/api/v1/voice/hardware/start` | 开启 ReSpeaker 实时持续监听 + VAD 自动断句 + STT/LLM/TTS 闭环播报 |
| `POST` | `/api/v1/voice/hardware/stop` | 停止 ReSpeaker 监听与本机扬声器播报 |
| `GET` | `/api/v1/voice/hardware/status` | 查询 ReSpeaker 实时收音 RMS 电平、当前状态、声源方位角 DoA、唤醒词状态、最近识别与回复 |
| `GET` | `/api/v1/voice/hardware/doa` | 通过 USB 控制接口实时读取 ReSpeaker XVF3800 声源方位角 (`DOA_VALUE` 0–359°)、`speech_detected`、固件版本与可选 4 路波束角 (`?include_azimuth=true`) |
| `POST` | `/api/v1/voice/hardware/record-test` | 从 ReSpeaker 录制数秒音频执行真实 STT 识别（附带 DoA 方位，可选触发完整 Agent 对话与扬声器播报） |
| `GET` | `/api/v1/voice/wakeword/models` | 列出 openWakeWord 内置预训练模型（含本地安装状态）、已上传自定义 `.onnx` 模型及当前唤醒词配置 |
| `POST` | `/api/v1/voice/wakeword/models/download` | 下载 openWakeWord 共享 ONNX 特征模型及指定内置唤醒词模型至 `data/wakeword_models` |
| `POST` | `/api/v1/voice/wakeword/models/upload` | 上传自定义训练的 `.onnx` 唤醒词模型（经 ONNX Runtime 格式校验后热生效） |
| `DELETE` | `/api/v1/voice/wakeword/models/{filename}` | 删除已上传的自定义 `.onnx` 唤醒词模型 |
| `POST` | `/api/v1/voice/wakeword/test` | 使用音频 Base64 或 ReSpeaker 现场录音测试本地 openWakeWord 唤醒词得分与触发状态 |
| `GET` | `/api/v1/voice/test` | 批量检测 VAD / WakeWord / DoA / STT / TTS 服务健康与连通性 |
| `POST` | `/api/v1/voice/test-stt` | 测试语音识别 |
| `POST` | `/api/v1/voice/test-tts` | 测试流式语音合成（支持 `edge_tts` / OpenAI 兼容 TTS / Mock，并可选 `play_on_hardware` 直出扬声器） |
| `POST` | `/api/v1/voice/barge-in` | 主动打断正在播报的 TTS 流及本机扬声器输出 |

## 4. 技能注册中心与动态包管理

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/skills` | 获取全部技能元数据（版本、实现形态 `mock/hardware/hybrid`、来源、Schema、安全等级、调用计数）及商店配置 |
| `PATCH` | `/api/v1/skills/{skill_id}` | 启用或禁用指定技能（`{"enabled": true/false}`） |
| `POST` | `/api/v1/skills/{skill_id}/test` | 在安全状态门控下独立测试单个技能（急停/故障态自动拒绝运动技能） |
| `POST` | `/api/v1/skills/install/upload` | Web 上传 `.zip` 技能包（`multipart/form-data`），自动执行 Zip-Slip 检查、AST 安全审计并热加载 |
| `DELETE` | `/api/v1/skills/{skill_id}` | 卸载动态安装的技能（若曾覆盖内置模拟技能则自动恢复内置版本） |
| `GET` | `/api/v1/skills/{skill_id}/export` | 导出已安装技能为标准 `.zip` 技能包 |
| `POST` | `/api/v1/skills/{skill_id}/publish` | 上传已安装技能 `.zip` 至已配置的远端技能服务器 |
| `GET` | `/api/v1/skills/remote/catalog` | 拉取远端/本地技能服务器目录（`index.json`）及安装/更新状态 |
| `PUT` | `/api/v1/skills/remote/config` | 配置远端技能服务器地址（`registry_url`）、发布地址（`publish_url`）与脱敏 Token |
| `POST` | `/api/v1/skills/install/remote` | 从远端技能服务器下载、校验 SHA-256、执行 AST 审计并热安装 |

## 5. 任务管理

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/tasks` | 查询活跃任务与 SQLite WAL 持久化历史任务 |
| `GET` | `/api/v1/tasks/{task_id}` | 查询单个任务的 DAG 计划、各步骤状态、耗时与后置核验结果 |
| `POST` | `/api/v1/tasks/{task_id}/cancel` | 取消任务（涉及运动时自动进入 `CANCELLING` 并执行停稳确认） |
| `POST` | `/api/v1/tasks/{task_id}/pause` | 暂停执行中的任务 |
| `POST` | `/api/v1/tasks/{task_id}/resume` | 经安全状态复核后恢复暂停任务 |
| `POST` | `/api/v1/tasks/{task_id}/confirm` | 确认或拒绝处于 `AWAITING_CONFIRM` 的高风险任务（`{"approved": true}`） |

## 6. 交互调试

| 方法 | 路径 | 说明 |
|---|---|---|
| `POST` | `/api/v1/interact/text` | 文本指令交互（支持 `session_id` 多轮对话、歧义追问与高风险确认） |
| `POST` | `/api/v1/interact/voice` | 语音交互（返回 STT、Agent 执行结果、TTS 音频块与首帧响应耗时） |
| `GET` | `/api/v1/interact/traces/{session_id}` | 获取会话历史与全链路推理/规划/延迟 Trace |

## 7. 安全与日志

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/safety/status` | 获取安全状态机、监控频率、最近停止指标、看门狗与 Layer-1 核验记录 |
| `POST` | `/api/v1/safety/soft-stop` | 软件软停全部活跃任务（带停稳确认） |
| `POST` | `/api/v1/safety/estop` | 触发软件急停锁存（`ESTOP_LATCHED`），立即抢占停止 |
| `POST` | `/api/v1/safety/reset` | 人工授权安全复位（故障源已清除时经自检回 `SAFE_IDLE`，不自动恢复原运动） |
| `POST` | `/api/v1/safety/sim-obstacle` | （仅模拟模式）注入或清除模拟障碍物 |
| `POST` | `/api/v1/safety/sim-reset-scene` | （仅模拟模式）重置模拟桌面物体与安全态 |
| `GET` | `/api/v1/logs` | 按 `category` / `level` / `search` 查询已脱敏结构化日志 |

## 7.5 单目 / 双目相机预览与 ChArUco 内外参 / 手眼标定

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/calibration/status` | 获取是否已标定、当前单目/双目模式、ChArUco 参数、当前生效标定参数、各阶段状态、可选 ArUco 字典、本机 `/dev/video*` 设备及历史记录 |
| `PUT` | `/api/v1/calibration/camera/config` | 切换相机类型（单目 `monocular` / 双目 `stereo`）、数据源（`usb_mono` / `mock_mono` / `usb_sbs` / `usb_dual` / `mock_stereo`）与 ChArUco 标定板参数（`squares_x` / `squares_y` / `square_size_m` / `marker_size_m` / `aruco_dict`），并持久化至 `data/calibrations/camera_config.json` |
| `GET` | `/api/v1/calibration/board/image` | 生成并下载与当前 ChArUco 参数完全匹配的可打印 PNG 标定板 |
| `GET` | `/api/v1/calibration/camera/stream` | 实时单目/双目 MJPEG 视频流（支持 `?overlay=true` 叠加 ChArUco 角点与 ArUco 标记检测） |
| `GET` | `/api/v1/calibration/camera/frame` | 单帧单目/双目 JPEG 预览图 |
| `POST` | `/api/v1/calibration/capture/auto` | 启动机械臂自动多角度 ChArUco 稳定采集（支持单目/双目、可配置张数、手眼模式、到位稳定防抖延时、速度） |
| `POST` | `/api/v1/calibration/capture/cancel` | 中止当前自动采集 |
| `POST` | `/api/v1/calibration/capture/single` | 手动单张 ChArUco 拍照采集 |
| `DELETE` | `/api/v1/calibration/sessions/{sid}/samples/{id}` | 删除异常/模糊采集样本 |
| `POST` | `/api/v1/calibration/solve/monocular` | 基于 ChArUco 角点执行单目（或双目左右）内参标定 (`cv2.calibrateCamera`) |
| `POST` | `/api/v1/calibration/solve/stereo` | （双目模式）按 ChArUco 角点 ID 匹配共同可见角点执行双目外参与极线校正标定 (`cv2.stereoCalibrate` + `stereoRectify`) |
| `POST` | `/api/v1/calibration/solve/hand-eye` | 基于 ChArUco PnP 执行手眼标定 (`cv2.calibrateHandEye`，支持 Eye-in-Hand / Eye-to-Hand 与 PARK/TSAI/HORAUD/DANIILIDIS) |
| `POST` | `/api/v1/calibration/verify` | 执行全项标定测试验证（单目模式验证内参+手眼+实时 ChArUco 3D 反投；双目模式额外验证右目内参与双目极线残差） |
| `POST` | `/api/v1/calibration/activate` | 持久化保存标定结果并立即生效同步至 `WorldStateStore` |
| `POST` | `/api/v1/calibration/history/{version}/activate` | 切换启用历史标定版本 |
| `GET` | `/api/v1/calibration/export` | 导出当前生效标定参数 JSON 文件 |

## 8. WebSocket 实时通道

- **`WS /ws/events`**：连接后推送 `init` 初始快照；随后实时广播全部 `EventBus` 事件（`task.*`、`safety.*`、`model.*`、`voice.*`）及 2Hz 遥测快照（`type: "telemetry"`）。
- **`WS /ws/audio`**：支持发送 `{"type": "voice_turn", "transcript_hint": "...", "audio_b64": "..."}` 或 `{"type": "barge_in"}`，实时返回 `voice_result`（含 TTS 分块音频）。

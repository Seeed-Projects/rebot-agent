# ReBot Agent API 接口文档

服务默认监听 `http://0.0.0.0:8000`，同时提供交互式 Swagger 文档 `/docs` 与 OpenAPI Schema `/openapi.json`。

> **敏感凭据安全策略**：所有模型及语音服务的 `api_key` 仅接受写入（由后端 `SecretStore` 使用 Fernet 加密存储），查询接口仅返回脱敏掩码（如 `sk-****1234`），且日志全局自动脱敏。

## 1. 系统概览与世界状态

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/system/overview` | 机械臂在线状态、安全态、活跃任务、`hardware_profile` 实时硬件档案、模型健康、CPU/RAM 与单调时钟指标 |
| `GET` | `/api/v1/hardware/profile` | 获取实际硬件装配与能力档案（各外设 `installed` / `status` / `capabilities`、可用/不可用能力、`unavailable_tools` 与 `tool_visibility_policy`） |
| `PUT` | `/api/v1/hardware/profile` | 更新外设装配状态（启停摄像头/夹爪/避障/麦阵或新增自定义外设如 `suction_cup`），持久化至 `data/hardware_profile_custom.yaml` 并热刷新 MCP 工具列表与安全监控 |
| `DELETE` | `/api/v1/hardware/profile/{peripheral_id}` | 删除自定义外设（内置 `arm` 不可删除） |
| `POST` | `/api/v1/hardware/probe` | 主动探测本机 USB 摄像头与 ReSpeaker 麦阵实际连接状态 |
| `POST` | `/api/v1/hardware/profile/reset` | 恢复 `configs/default.yaml` 默认硬件装配清单 |
| `GET` | `/api/v1/world` | 完整 `WorldSnapshot`（含 `hardware_profile`）、物理桌面尺寸（`desk_surface`）、机械臂基座位置（`arm_base`）、活动半径（`arm_reach`）、工作空间边界、禁区列表与硬件资源锁状态 |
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
| `PUT` | `/api/v1/voice/config` | 更新 STT/TTS 厂商预设、模型/音色、可选自定义 Base URL、加密 API Key、VAD 参数（含 Silero VAD v6 阈值/回滞）及输入输出设备，并持久化至 `voice_custom.yaml` |
| `POST` | `/api/v1/voice/vad/download` | 检查并下载 Silero VAD v6 ONNX 模型至 `data/models/vad/silero_vad_v6.onnx` |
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

## 4. 工具管理、SKILL.md 知识技能与动态插件包

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/tools` | 获取全部已注册原子工具（含 `required_hardware`、`hardware_available`、`missing_hardware`、`mcp_currently_exposed`、执行模式、安全等级与调用计数） |
| `PATCH` | `/api/v1/tools/{tool_name}` | 启用/禁用工具或切换是否暴露至 reBot MCP Server（`{"enabled": true, "mcp_exposed": true}`） |
| `POST` | `/api/v1/tools/{tool_name}/test` | 经统一 `ToolRuntime` 与安全门控独立测试单个原子工具 |
| `GET` | `/api/v1/skills/catalog` | 获取渐进式技能目录（内置 `skills/builtin/` + 自定义 `data/skills/custom/` + 习得 `data/skills/learned/` + 已安装插件） |
| `GET` | `/api/v1/skills/docs/{skill_name}` | 读取指定技能完整 `SKILL.md` 正文、附属资源列表与 `workflow.json` |
| `POST` | `/api/v1/skills/docs` | 新建或更新自定义 `SKILL.md`（可选附带 `workflow.json` 声明式 DAG） |
| `DELETE` | `/api/v1/skills/docs/{skill_name}` | 删除自定义/习得技能文档（内置技能禁止删除） |
| `POST` | `/api/v1/skills/docs/{skill_name}/run` | 将指定技能的 `workflow.json` 提交至确定性 DAG 执行器运行 |
| `GET` | `/api/v1/skills` | 获取全部底层 `BaseSkill` 元数据（版本、实现形态 `mock/hardware/hybrid`、来源、Schema、安全等级）及商店配置 |
| `PATCH` | `/api/v1/skills/{skill_id}` | 启用或禁用指定技能（`{"enabled": true/false}`） |
| `POST` | `/api/v1/skills/{skill_id}/test` | 在安全状态门控下独立测试单个技能（急停/故障态自动拒绝运动技能） |
| `POST` | `/api/v1/skills/install/upload` | Web 上传 `.zip` 技能包（`multipart/form-data`），自动执行 Zip-Slip 检查、AST 安全审计并热加载 |
| `DELETE` | `/api/v1/skills/{skill_id}` | 卸载动态安装的技能（若曾覆盖内置模拟技能则自动恢复内置版本） |
| `GET` | `/api/v1/skills/{skill_id}/export` | 导出已安装技能为标准 `.zip` 技能包 |
| `POST` | `/api/v1/skills/{skill_id}/publish` | 上传已安装技能 `.zip` 至已配置的远端技能服务器 |
| `GET` | `/api/v1/skills/remote/catalog` | 拉取远端/本地技能服务器目录（`index.json`）及安装/更新状态 |
| `PUT` | `/api/v1/skills/remote/config` | 配置远端技能服务器地址（`registry_url`）、发布地址（`publish_url`）与脱敏 Token |
| `POST` | `/api/v1/skills/install/remote` | 从远端技能服务器下载、校验 SHA-256、执行 AST 审计并热安装 |

## 4.5 可插拔 Agent Harness、MCP Server 与 6 段式 Context Builder

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/agent/config` | 获取当前活跃 Harness、所有可用 Harness 健康状态（`pydantic_ai` / `claude_code` / `codex` / `external_mcp`）、MCP 地址与当前 ControlLease |
| `PUT` | `/api/v1/agent/harness` | 安全 5 步热切换活跃 Agent Harness（推进 ControlLease Epoch 围栏、中断旧会话并持久化至 `data/agent_custom.yaml`） |
| `PUT` | `/api/v1/agent/config` | 更新 Agent 网关策略、三层双循环配置（`dual_loop_enabled`、`foreground_model`、`foreground_max_steps`、`foreground_timeout_sec`、`subagent_default_max_steps`、`subagent_default_timeout_sec`）及各 Harness 专属配置（可选写入加密 `harness_api_keys`，绝不落盘明文） |
| `POST` | `/api/v1/agent/harnesses/{harness_id}/test` | 检测指定 Harness 连通性、CLI 版本或外部 Bridge 健康状态 |
| `POST` | `/api/v1/agent/sessions/{session_id}/interrupt` | 立即中断指定会话的前台主 Agent 与关联后台 Subagent 轮次 |
| `GET` | `/api/v1/agent/subagent` | 获取 Layer 2 后台执行 Subagent 的当前活跃任务（含实时 MCP 步骤流）与最近历史记录 |
| `POST` | `/api/v1/agent/subagent/steer` | 向运行中的后台 Subagent 注入实时纠偏提示（`{"hint": "...", "job_id": "..."}`） |
| `POST` | `/api/v1/agent/subagent/cancel` | 一键原子中止后台 Subagent 并执行机械臂停稳确认（`{"reason": "...", "stop_robot": true}`） |
| `GET` | `/api/v1/context/preview` | 实时预览 6 段式 Context Builder 上下文（`1_system_prompt`..`6_user_instruction`、`skill_catalog` 与估算 Token 数） |
| `GET` | `/api/v1/mcp/status` | 查询独立 reBot MCP Server 地址、暴露工具数、ControlLease 快照及接入片段 |
| `GET` | `/api/v1/mcp/tokens` | 列出已签发的外部 BYOA MCP Token 元数据（绝不返回明文） |
| `POST` | `/api/v1/mcp/tokens` | 签发外部 MCP Bearer Token（`read_only` / `standard` / `full_motion`；明文仅返回一次，落盘仅存 SHA-256 哈希） |
| `DELETE` | `/api/v1/mcp/tokens/{token_id}` | 立即吊销外部 MCP Token |
| `GET` | `/api/v1/memory` | 读取 `data/memory/MEMORY.md` 持久化记忆快照（支持 `?query=` 中英文相关性检索与 `?category=` 分类过滤，自动热重载外部手动修改） |
| `POST` | `/api/v1/memory/entries` | 新增或按相似度自动去重更新单条持久化记忆（支持 `preferences` / `workspace` / `lessons` / `notes` 与 `pinned` 置顶，自动脱敏密钥） |
| `DELETE` | `/api/v1/memory/entries/{memory_id}` | 删除指定持久化记忆条目 |
| `PUT` | `/api/v1/memory/raw` | 直接保存原始 `MEMORY.md` Markdown 内容（经密钥脱敏后原子写盘） |
| `DELETE` | `/api/v1/memory` | 清空 `MEMORY.md` 并恢复干净模板 |

> **独立无前端服务端口**：
> - `RobotMcpServer` 默认运行于 `:8001/mcp`（Streamable HTTP，支持 `robot://state`、`robot://world`、`robot://skills`、`robot://hardware`、`robot://memory` 资源，按 `tool_visibility_policy` 动态裁剪工具列表，并暴露 `read_memory` / `save_memory` / `delete_memory` 记忆工具）或 `--transport stdio`，控制面暴露 `/runtime/{health,state,hardware-profile,hardware-probe,memory,soft-stop,estop,doa,leases,leases/acquire,events}` 供跨进程网关调用。
> - 独立 `AgentGateway` 可通过 `rebot-agent gateway --port 8002` 无前端运行，暴露 `/gateway/{health,turn,turn/stream,interrupt,harness,context/preview,soft-stop,estop}`。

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
| `POST` | `/api/v1/interact/text` | 文本指令交互（经 `AgentGateway` → 活跃 Harness → MCP 执行，支持 `session_id` 多轮对话、歧义追问与高风险确认） |
| `POST` | `/api/v1/interact/stream` | 流式 SSE 文本交互（实时推送 `tool_call`、`tool_result`、`text_delta`、`turn_complete` 与最终 `result`） |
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

## 7.6 机械臂各电机位置状态、安全校零与断线重连

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/hardware/arm/motors` | 读取 6 轴关节 + 夹爪实时角度 (`deg`/`rad`)、速度、力矩、MOS/线圈温度、限位状态、串口列表与离线报错详情 |
| `POST` | `/api/v1/hardware/arm/probe` | 零力矩只读探测电机总线（绝不使能电机；串口降级离线或 Layer-1 未核验时也可安全读取） |
| `POST` | `/api/v1/hardware/arm/reconnect` | 指定或自动识别串口重新连接机械臂，并在安全自检通过后恢复 `SafetySupervisor` |
| `POST` | `/api/v1/hardware/arm/torque` | 切换电机力矩使能状态（释放力矩进入自由手掰校零模式需 `confirm_arm_supported=true`；重新使能采用零跳变锁定） |
| `POST` | `/api/v1/hardware/arm/zero` | 电机零力矩安全校零（需 `confirm_zero=true`；支持全 6 轴、单轴或夹爪写入硬件零点） |
| `POST` | `/api/v1/hardware/arm/gripper-calibration` | 将当前实测（或指定）夹爪弧度标定为 `closed` (0%) 或 `open` (100%) 端点并持久化（原生支持正/负开合方向） |

## 7.7 拖动示教、不限时自由拖拽与本地习得技能接口

| Method | Path | 说明 |
|---|---|---|
| `GET` | `/api/v1/arm/drag-mode` | 查询独立自由拖拽/零重力模式状态（`active`, `paused`, `payload_kg`, `is_holding_object`, `elapsed_sec`, `timeout_sec=null`） |
| `POST` | `/api/v1/arm/drag-mode` | 控制独立自由拖拽/零重力模式（`action`: `enter`/`exit`/`pause`/`resume`/`weigh_payload`/`set_payload`/`clear_payload`/`release_gripper`/`status`；支持 `payload_kg`/`auto_weigh`/`keep_gripper_locked`，无超时限制） |
| `GET` | `/api/v1/teaching/status` | 获取当前拖动示教状态快照（录制态、帧数、时长、步骤标注、夹爪状态、最近保存技能） |
| `POST` | `/api/v1/teaching/start` | 停稳已有任务并经 `SafetySupervisor` 切入重力补偿示教模式（`goal`, 可选 `skill_name`/`teach_mode: "auto"|"trajectory"|"waypoint"`/`kp`/`kd`） |
| `POST` | `/api/v1/teaching/gripper` | 示教期间安全控制夹爪开合（`open`/`close`/`half`/`set`/`release`，保持力矩防掉落并记录关键帧） |
| `POST` | `/api/v1/teaching/mark` | 记录当前时间点的语义步骤标注并抓拍可选关键帧 |
| `POST` | `/api/v1/teaching/anchor` | 主动记录当前悬停位的 L2 前景预对准视觉锚点（`label`, `target_query`） |
| `POST` | `/api/v1/teaching/landmark` | 示教期间零运动记录归属本技能的 6-DoF 空间地标（`action: "mark"|"stage_approach"|"set_approach"`） |
| `POST` | `/api/v1/teaching/tool-step` | 示教期间开启/结束方式 2 手拖占位自动裁剪或零跨度插入声明式 Tool 步骤（`action: "begin"|"end"|"insert"`） |
| `POST` | `/api/v1/teaching/wait` | 插入显式参数化等待段（`duration_sec`） |
| `POST` | `/api/v1/teaching/pause` / `/resume` | 原地锁稳暂停示教 / 恢复重力补偿继续录制 |
| `POST` | `/api/v1/teaching/finish` | 锁稳机械臂、按需裁剪占位帧、自动分流编译为纯 L1 或多步混合 DAG（`workflow.json` + `<slug>/landmarks.json`）并热加载入 `SkillCatalog`（支持可选 `compile_mode`） |
| `POST` | `/api/v1/teaching/cancel` | 安全退出重力补偿并丢弃未保存缓冲 |
| `POST` | `/api/v1/teaching/re-teach-segment` | 安全局部单段重教：移至指定段起点并锁稳在 `PAUSED` 态，待手扶确认 `resume` 后仅重录替换该段 |
| `POST` | `/api/v1/teaching/mock-drag` | 仅仿真模式：模拟人工拖动关节/位姿以验证端到端示教流程 |
| `POST` | `/api/v1/skills/learned/{skill_name}/optimize` | 一键轨迹净化平滑（RDP 关键航点保形化简 + Minimum-Jerk 重规划自由转移段，可选删短停顿） |
| `POST` | `/api/v1/skills/learned/{skill_name}/refine` | 免重录增量微调（段级 XYZ/Yaw 偏置、单段/全局调速、改等待、开关 L2 视觉对准、追加触发语、删冗余段） |
| `POST` | `/api/v1/skills/learned/{skill_name}/rollback` | 从 `revisions/` 版本快照一键撤销最近一次（或指定版本）技能优化/微调 |
| `GET` | `/api/v1/skills/catalog/{skill_name}/keyframes/{filename}` | 安全读取习得技能的关键帧 JPEG/PNG 缩略图 |
| `GET` | `/api/v1/skills/{skill_name}/landmarks` | 读取指定技能目录内 `landmarks.json` 的空间地标列表 |
| `POST` | `/api/v1/skills/{skill_name}/landmarks/mark` | 零运动采样当前 6-DoF 位姿并写入指定技能的 `landmarks.json`（自动消费已暂存的双点预备位） |
| `POST` | `/api/v1/skills/{skill_name}/landmarks/{landmark_id}/set-approach` | 将当前 6-DoF 位姿绑定为该技能指定地标的双点无碰撞进出预备位 |
| `DELETE` | `/api/v1/skills/{skill_name}/landmarks/{landmark_id}` | 删除指定技能内的空间地标 |
| `POST` | `/api/v1/skills/{skill_name}/landmarks/{landmark_id}/goto` | 经 `SafetySupervisor` 安全前往指定技能的 6-DoF 地标（`landmark_phase: "approach_then_target"|"target"|"approach"|"retract"`） |
| `GET` / `POST` / `DELETE` | `/api/v1/landmarks/draft`、`/api/v1/landmarks/mark`、`/api/v1/landmarks/stage-approach`、`/api/v1/landmarks/draft/{landmark_id}` | 非示教态临时草稿地标管理与双点进出预备位暂存（编排新技能时可由 `save_workflow` 自动打包迁入该技能 `landmarks.json`） |

## 8. WebSocket 实时通道

- **`WS /ws/events`**：连接后推送 `init` 初始快照；随后实时广播全部 `EventBus` 事件（`task.*`、`safety.*`、`model.*`、`voice.*`、`agent.*`、`teaching.*`、`drag_mode.*`）及 2Hz 遥测快照（`type: "telemetry"`，含 `teaching` 字段）。
- **`WS /ws/audio`**：支持发送 `{"type": "voice_turn", "transcript_hint": "...", "audio_b64": "..."}` 或 `{"type": "barge_in"}`，经 `VoiceChannel` 实时返回 `voice_result`（含 TTS 分块音频）。
- **`WS /ws/agent`**：交互式 Agent 流式通道，发送 `{"type": "turn", "text": "...", "session_id": "..."}` 或 `{"type": "interrupt", "session_id": "..."}`，实时推送 `stream_event`（`text_delta` / `tool_call` / `tool_result` / `turn_complete`）与最终 `turn_result`。

# 代码目录划分与多 Agent 模块归属规范

> **适用对象**：人类开发者及并行协同的 AI Coding Agents（Subagents / Swarms / 多 Worktree 开发）。  
> **核心目标**：明确每个目录的职责边界、读写权限、禁止跨界行为与并发修改策略，最大化并行吞吐、最小化合并冲突。

---

## 1. 仓库顶层目录全景

```text
vibe_rebot/
├── AGENTS.md                  # AI Agent 入口指引（必读索引与红线约束）
├── README.md                  # 英文项目主文档（含英文软件架构框图与快速上手）
├── README_ZH.md               # 中文完整项目文档（含中文软件架构框图与快速上手）
├── pyproject.toml             # Python 依赖（含 mcp, pydantic-ai-slim）、CLI 入口、Ruff & Pytest 配置
├── .env.example               # 环境变量模板（真实密钥禁止提交至 Git）
├── configs/                   # 静态出厂 YAML 配置模板（受版本控制）
├── skills/builtin/            # 内置技能库：知识/工作流技能 + 自包含垂类技能包（如 b601-emotion/ 含 SKILL.md、skill.py、player.py、motions/）
├── data/                      # 运行时持久化目录（用户数据，测试严禁直接读写！）
├── docs/                      # 工程治理与接口规范文档（含 architecture_diagram.html 与 assets/architecture_{en,zh}.svg）
├── examples/                  # 示例远端技能商店（Skill Hub）及示例插件包
├── scripts/                   # 独立可执行脚本（模拟 Demo、10项指标基准压测）
├── skill_templates/           # 第三方技能开发脚手架与独立验证测试
├── .agents/skills/            # 面向 AI Agent 的工程 Skill（如 develop-rebot-skill）
├── src/rebot_agent/           # Python 后端核心源码（按解耦架构域分包）
├── tests/                     # 自动化测试套件（unit / integration / scenarios）
└── web/                       # 可选 React + TypeScript + Vite Web 管理控制台
```

---

## 2. Python 后端目录划分 (`src/rebot_agent/`)

```text
src/rebot_agent/
├── __init__.py
├── main.py                    # 统一 CLI 入口：
│                              #   serve | run | chat | cmd | mcp-server | gateway | voice-channel | skill | voice
│
├── core/                      # [底座层] 配置、密钥、日志、事件总线、单调时钟指标、顶层 Facade
│   ├── config.py              # Pydantic 分层配置（含 AgentConfig / McpServerConfig / ContextConfig）
│   ├── secrets.py             # Fernet 静态加密 SecretStore & 全局脱敏（含 rbt_ses_/rbt_ext_ Token）
│   ├── logging.py             # 脱敏日志处理器与环形内存日志缓冲
│   ├── event_bus.py           # 带单调 sequence 的异步 + 线程安全发布/订阅 EventBus
│   ├── stop_keywords.py       # 零 LLM 确定性停机词归一化分类器（急停/软停，防停靠位等误伤）
│   ├── metrics.py             # 单调时钟延迟直方图、计数器与 CPU/RAM 采样
│   └── runtime.py             # AgentRuntime 一体化组合 Facade（装配 RobotRuntime + MCP + Gateway + Channels）
│
├── robot_runtime/             # [统一设备侧运行时 · 零 Web / 零 Agent 依赖]
│   ├── runtime.py             # 无前端 RobotRuntime（硬件/安全/世界/标定/HardwareProfile/SkillLandmark/Tool/Skill/DAG 执行器）
│   ├── lease.py               # ControlLeaseManager（独占控制租约 + Epoch 围栏仲裁）
│   ├── hardware_profile.py    # HardwareProfileManager（实际外设装配清单、USB探测、能力评估、动态门控与持久化）
│   ├── landmarks.py           # SkillLandmarkManager & SpatialLandmark（技能内 <skill_dir>/landmarks.json、双点预备位与草稿吸收）
│   ├── tools/                 # 原子工具与能力管理（严禁暴露 reset_safety）
│   │   ├── models.py          # ToolSpec（含 required_hardware / optional_hardware）、ToolExecutionMode、ToolCallResult
│   │   ├── registry.py        # ToolRegistry（原生工具 + SkillRegistry 自动热同步 + 按硬件可见性策略裁剪）
│   │   ├── runtime.py         # ToolRuntime（硬件硬门控 HARDWARE_UNAVAILABLE + Direct Tool Calling/DAG 共享安全流水线）
│   │   ├── state_tools.py     # robot_state（robot / world / safety / hardware / capabilities / all）
│   │   ├── camera_tools.py    # camera_capture（实时抓拍 JPEG + MCP 原生 ImageContent + 本地快照保存）
│   │   ├── vision_tools.py    # vision_detect（YuNet/YOLO/VLM 三级检测）& vision_segment（FastSAM 实例分割）
│   │   ├── tracking_tools.py  # tracking_control（无锁实时跟拍构图/距离/换目标/暂停/停止）
│   │   ├── landmark_tools.py  # landmark_manage（零运动 6-DoF 空间打点、双点预备位与草稿/技能地标管理）
│   │   ├── teach_tools.py     # teach_skill（auto/waypoint 示教分流、技能打点、方式2 Tool 占位、局部重教、优化/微调/回滚）
│   │   ├── drag_tools.py      # drag_mode（不限时自由拖拽/零重力、重物 0.5s 称重与防上飘负载补偿）
│   │   ├── task_tools.py      # task_control（status / list / pause / resume / cancel / confirm / soft_stop）
│   │   ├── plan_tools.py      # plan_execute（submit / replace_remaining）
│   │   ├── skill_tools.py     # skill_manage（list / load / read_resource / run_workflow / save_workflow / delete）
│   │   ├── memory_tools.py    # memory_manage（read / save / delete）
│   │   └── builtin_tools.py   # 聚合注册入口
│   ├── teaching/              # 技能自学习、方式2占位裁剪、三态混合编译与持续优化子系统（详见 docs/skill_self_learning.md）
│   │   ├── models.py          # TeachSessionSnapshot、TeachEvent、LearnedSegment(含 tool_call/landmark_move)、LearnedTrajectoryV1、CompiledLearnedSkill
│   │   ├── codec.py           # 25Hz 轨迹帧二进制压缩编解码（防 JSON 膨胀）与安全读取
│   │   ├── segmenter.py       # DemoSegmenter（方式2 Tool 占位自动裁剪、夹爪/等待切分、waypoint 零轨迹分段与软限位预检）
│   │   ├── anchor_extractor.py # （可选显式启用）L2 抓取前悬停帧检索、FastSAM 前景掩码分割与多尺度特征锚点提取
│   │   ├── compiler.py        # DemoToSkillCompiler（纯 L1 / 轨迹+Tool / 纯打点+Tool 三态编译 + landmarks.json + pending_tools 提示）
│   │   ├── optimizer.py       # SkillOptimizer（RDP 保形抽稀 + Minimum-Jerk 平滑、增量微调与 revisions/ 回滚）
│   │   └── manager.py         # TeachSessionManager（25Hz 采样 + 会话地标/Tool 占位管理 + 安全停靠切 MIT + 单段重教）
│   └── skills/                # 渐进式 SKILL.md + 自包含垂类技能包 + 混合 workflow.json + landmarks.json + 插件统一管理
│       ├── models.py          # SkillCatalogItem（含 required_hardware / available / landmarks_count）、SkillEntry
│       ├── loader.py          # 自包含垂类包隔离命名空间加载器 (`_rebot_skill_pkg.<name>`) 与 AST 安全审计门禁
│       └── manager.py         # SkillManager（目录扫描、静态工作流/地标校验、save_workflow、资源隔离、工作流转 DAG）
│
├── mcp_server/                # [独立 Robot MCP Server & 跨进程客户端]
│   ├── auth.py                # McpTokenManager（临时会话 Token + 外部 SHA-256 哈希 Token 持久化）
│   ├── server.py              # RobotMcpServer（Starlette /mcp Streamable HTTP、stdio、/runtime/* 控制面）
│   └── client.py              # RobotMcpClient（跨进程 MCP + /runtime/* 异步客户端）
│
├── context/                   # [显式 6 段式 Context Builder]
│   ├── models.py              # AgentContextBundle（6 段结构、MEMORY.md 召回块、动态快照渲染、Token 估算预览）
│   ├── prompts.py             # System Prompt 模板（双模控制 + 安全/硬件/记忆物理边界 + 语音/文本通道风格）
│   ├── state_source.py        # LocalRobotStateSource 与 McpRobotStateSource 抽象状态源
│   └── builder.py             # ContextBuilder（无状态按轮组装 6 段上下文 + Skill Catalog + MEMORY.md 召回）
│
├── memory/                    # [纯 Markdown 持久化记忆层 (MEMORY.md)]
│   └── store.py               # MemoryStore（人类可直接编辑热重载、CJK+英文混合召回、Token 预算裁剪、去重与密钥脱敏）
│
├── agent/                     # [三层协同双循环 Agent 编排层]
│   ├── models.py              # AgentStreamEvent、AgentTurnResult、HarnessHealth、SubagentJob、SubagentStepTrace
│   ├── base_adapter.py        # AgentAdapter ABC 与 HarnessRegistry（支持预算/工具裁剪/角色路由）
│   ├── subagent.py            # Layer 2 SubagentManager（单活调度、实时步骤进度、Steering、停稳取消）与 ForegroundSubagentToolset
│   ├── gateway.py             # AgentGateway（Layer 1 轻量主交互 + Layer 2 Subagent 读写分离、5步热切换、零LLM停机）
│   ├── http_server.py         # 独立无前端 AgentGateway HTTP/SSE 服务（:8002，含 /agent/subagent/*）
│   └── adapters/
│       ├── pydantic_ai_adapter.py    # 默认 Harness：Pydantic AI + OpenAI Responses API 兼容 + CancellationToken 真中断 + 预算管控
│       ├── claude_code_adapter.py    # Claude Code CLI（空沙箱 / --tools "" / --strict-mcp-config / stream-json）
│       ├── codex_adapter.py          # Codex CLI（read-only 沙箱 / env 注入 REBOT_MCP_TOKEN / JSONL）
│       └── external_bridge_adapter.py # External Agent（BYOA 纯 MCP / 可选 HTTP+SSE Bridge 转发）
│
├── channels/                  # [多通道统一适配层 · 无前端即可独立运行]
│   ├── base.py                # ChannelMessage、AgentChannelTarget（本地直连 / 远程 HTTP+SSE）
│   ├── voice_channel.py       # 独立 VoiceChannel（对接任意本地/外部 Agent、本地急停直达、DoA 绑定）
│   ├── cli_channel.py         # 无前端 CliChannel（单次 cmd 与交互 REPL + /harness /hardware /memory /context /stop 等命令）
│   └── web_channel.py         # Web SSE 流式通道适配器
│
├── world/                     # [真相源层] 世界状态、坐标变换与 UtteranceDoaRecord
├── hardware/                  # [L6 硬件抽象层] Mock / Seeed B601-DM·RS（POS_VEL默认 + 停靠位切换MIT+g(q) + 200Hz夹爪力控）/ 可选 ROS 2
├── safety/                    # [独立安全监督层] 60Hz 独立线程、MotionGuard（含示教门禁与夹爪力矩上限）、Watchdog（严禁导入上层）
├── calibration/               # [单目 / 双目与手眼标定层]
├── vision/                    # [设备侧视觉检测、实例分割与眼在手上伺服层]
│   ├── models.py              # DetectionResult、SegmentMask、TrackingTarget 等视觉公共模型
│   ├── detectors.py           # YuNet 人脸 / YOLO / VLM 三级目标检测器
│   ├── fastsam.py             # FastSAM ONNX 实例分割器（支持点/框/全图前景提取）
│   ├── nanotrack.py           # ONNX NanoTrack 实时单目标跟踪器
│   ├── ibvs.py                # 眼在手上基础图像视觉伺服（IBVS）控制律
│   ├── tracking_session.py    # 无锁连续视觉跟拍会话管理
│   ├── kinematics.py          # 相机-末端近似几何/免标定 Jacobian 步进与安全位姿限幅
│   └── visual_anchor.py       # L2 抗背景变化前景视觉锚点匹配、目标存在性判别与免标定对准伺服
├── skills/                    # [底层 BaseSkill SDK、ObservationAdapter、.zip AST 审计包管理与 Remote Hub]
│   ├── builtin/               # 7 大底座原语技能（实机 & 仿真通用；垂类自包含技能包见仓库顶层 skills/builtin/）
│   │   ├── arm.py             # arm.control -> arm_control（home / park / look_desk / look_forward / move_relative / move_joints / move_to_pose / goto_landmark）
│   │   ├── gripper.py         # gripper.control -> gripper_control（open / close / half / set + grip_force: soft/normal/firm 力控档位）
│   │   ├── timing.py          # timing.wait -> wait_for（50ms 级可取消标准等待原语）
│   │   ├── interaction.py     # interaction.control -> interaction_control（turn_to_speaker / get_sound_direction）
│   │   ├── vision.py          # vision.inspect -> vision_inspect（USB 摄像头抓拍 + VLM 识图 / 桌面观测）
│   │   ├── learned_replay.py  # learned.replay -> replay_learned_skill（全量/segment_ids 分片回放、交接保夹持与仿真/真机安全隔离）
│   │   └── tracking/          # tracking.nanotrack -> track_visual_target（真实 ONNX NanoTrack 眼在手上伺服）
│   └── simulation/            # 仅在仿真模式 (is_simulation=True) 注册的 3D 取放模拟技能
│       └── pick_place.py      # sim.locate_object / sim.pick_object / sim.place_object
├── models/                    # [多模型 BYOM 路由层] OpenAI 兼容 / Anthropic / 熔断降级（供 Pydantic AI 与 VLM 复用）
├── intent/                    # [多轮会话管理与兼容路由]
├── planner/                   # [DAG 规划与静态校验] TaskPlan、reference_resolver ($ref)、condition_eval、PlanValidator
├── executor/                  # [确定性 DAG 执行层] TaskExecutor（支持 blackboard & 乐观锁重规划）、ResourceLock、Verifier
├── voice/                     # [底层音频驱动与 STT/TTS/VAD/唤醒词/ReSpeaker DoA 管线]
└── api/                       # [可选 Web 服务接口与持久化层] FastAPI REST/SSE/WS、SQLite WAL、静态前端托管
```

---

## 3. Web 前端目录划分 (`web/src/`)

```text
web/src/
├── main.tsx / index.css
├── App.tsx                    # 顶层导航（8 大页面）、顶部 Harness 快捷切换栏、全局 WS 与急停栏
├── api/client.ts              # 统一 TypeScript 类型定义与 REST/SSE/WS 客户端封装
├── components/
│   ├── DeskMap.tsx            # 1:1 等比例交互式办公桌面俯视图
│   └── StatusBadge.tsx        # 统一状态徽章组件
└── pages/
    ├── OverviewPage.tsx       # 1. 系统概览（含实际硬件装配与能力档案 Hardware Profile 面板）
    ├── AgentPage.tsx          # 2. Agent 与 MCP（Harness 切换 | 模型池 | MCP 与 6 段 Context | 持久化记忆 MEMORY.md 4 子页）
    ├── ModelsPage.tsx         #    └ 嵌入 AgentPage 子页的模型池组件（按当前 Harness 动态标注作用范围）
    ├── VoicePage.tsx          # 3. 语音服务（VoiceChannel / ReSpeaker / STT / TTS / 唤醒词）
    ├── SkillsPage.tsx         # 4. 工具与技能（原子工具 / auto·waypoint 示教与 Tool 占位 / 技能内 landmarks.json / 混合 DAG 视图 / 优化回滚 / .zip 插件）
    ├── CalibrationPage.tsx    # 5. 相机标定
    ├── TasksPage.tsx          # 6. 任务管理（DAG 步骤与状态）
    ├── PlaygroundPage.tsx     # 7. 交互调试（SSE 流式回复、Tool Call 卡片、控制模式徽章）
    └── SafetyLogsPage.tsx     # 8. 安全与日志
```

---

## 4. 配置与运行时持久化目录边界 (`configs/` vs `data/`)

| 目录/文件 | 归属 | Git 追踪 | 用途与说明 |
|---|---|---|---|
| `configs/default.yaml` | 出厂默认 | 是 | 含 `agent`、`mcp_server`、`context`、`skills.library_dirs` 等默认配置 |
| `skills/builtin/*/SKILL.md` | 出厂默认 | 是 | 内置渐进式技能文档与 `workflow.json`（如 `pick-and-place`、`tidy-desk`、`desk-inspection`） |
| `data/agent_custom.yaml` | 运行时热持久化 | **否** | 活跃 Agent Harness 与各 Harness 非敏感配置（API Key 仅存 `api_key_ref`） |
| `data/hardware_profile_custom.yaml` | 运行时热持久化 | **否** | 实际硬件外设装配清单与自定义外设覆盖（含安装状态、安全关键标识与提供能力） |
| `data/memory/MEMORY.md` | 运行时热持久化 | **否** | 人类可读/可直接编辑的跨 Harness 持久化记忆（用户偏好、桌面物品习惯、操作教训；自动脱敏零密钥） |
| `data/mcp_tokens.yaml` | 运行时热持久化 | **否** | 外部 MCP Token 的 SHA-256 哈希元数据（**严禁落盘明文 Token**） |
| `data/skills/{custom,learned}/` | 运行时热持久化 | **否** | 用户对话编排与示教习得技能包（`SKILL.md`、`workflow.json`、`trajectory.json`、`landmarks.json`、`keyframes/`、`revisions/`） |
| `data/landmarks_draft.yaml` | 运行时热持久化 | **否** | 非示教态（如自由拖拽）临时暂存的 6-DoF 草稿空间地标，创建新技能时由 `save_workflow` 自动打包迁入 `<skill_dir>/landmarks.json` |
| `data/secrets.enc` & `.master_key` | 运行时生成 | **否** | Fernet 加密密钥库（严禁提交或泄露） |
| `data/{workspace_desk,models,voice}_custom.yaml` | 运行时热持久化 | **否** | 桌面布局、模型路由、语音设备自定义覆盖 |
| `data/rebot_agent.db` | 运行时生成 | **否** | SQLite WAL 持久化数据库 |
| `data/calibrations/` & `data/installed_skills/` | 运行时热持久化 | **否** | 标定结果与动态 `.zip` 插件 |

> **测试红线**：所有单元测试、集成测试、场景测试和基准脚本**必须**将 `cfg.system.data_dir`、`cfg.system.sqlite_path`、`cfg.skills.installed_dir` 隔离到 `tmp_path` 或 `tempfile.TemporaryDirectory()`，**严禁**读写仓库根目录下的 `data/`。

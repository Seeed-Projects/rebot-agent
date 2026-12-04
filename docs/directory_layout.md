# 代码目录划分与多 Agent 模块归属规范

> **适用对象**：人类开发者及并行协同的 AI Coding Agents（Subagents / Swarms / 多 Worktree 开发）。  
> **核心目标**：明确每个目录的职责边界、读写权限、禁止跨界行为与并发修改策略，最大化并行吞吐、最小化合并冲突。

---

## 1. 仓库顶层目录全景

```text
vibe_rebot/
├── AGENTS.md                  # AI Agent 入口指引（必读索引与红线约束）
├── README.md                  # 项目快速上手与运行说明
├── pyproject.toml             # Python 依赖、CLI 入口、Ruff & Pytest 配置
├── .env.example               # 环境变量模板（真实密钥禁止提交至 Git）
├── configs/                   # 静态出厂 YAML 配置模板（受版本控制）
├── data/                      # 运行时持久化目录（用户数据，测试严禁直接读写！）
├── docs/                      # 工程治理与接口规范文档
├── examples/                  # 示例远端技能商店（Skill Hub）及示例插件包
├── scripts/                   # 独立可执行脚本（模拟 Demo、10项指标基准压测）
├── skill_templates/           # 第三方技能开发脚手架与独立验证测试
├── .agents/skills/            # 面向 AI Agent 的工程 Skill（如 develop-rebot-skill）
├── src/rebot_agent/           # Python 后端核心源码（按架构层分包）
├── tests/                     # 自动化测试套件（unit / integration / scenarios）
└── web/                       # React + TypeScript + Vite Web 管理控制台
```

---

## 2. Python 后端目录划分 (`src/rebot_agent/`)

```text
src/rebot_agent/
├── __init__.py
├── main.py                    # CLI 入口：rebot-agent serve | skill {init,validate,pack,install,uninstall,list,publish}
│
├── core/                      # [底座层] 配置、密钥、日志、事件总线、单调时钟指标、运行时总控
│   ├── config.py              # Pydantic 分层配置模型（AppConfig 及各子域配置）
│   ├── secrets.py             # Fernet 静态加密 SecretStore & 全局文本脱敏
│   ├── logging.py             # 脱敏日志处理器与环形内存日志缓冲
│   ├── event_bus.py           # 异步 + 线程安全发布/订阅 EventBus
│   ├── metrics.py             # 单调时钟延迟直方图、计数器与 CPU/RAM 采样
│   └── runtime.py             # AgentRuntime 顶层生命周期装配与 YAML 热持久化管理
│
├── world/                     # [真相源层] 世界状态与坐标变换
│   ├── models.py              # Pose3D、CalibrationTransform、PerceivedObject、ArmState、WorldSnapshot 等
│   └── state_store.py         # 线程安全 WorldStateStore（TTL、分区解析、动态桌面热更新、回执分离）
│
├── hardware/                  # [L6 硬件抽象层] 机械臂与传感器驱动适配
│   ├── base.py                # RobotAdapter 抽象基类、MotionCommand、MotionResult
│   ├── mock_robot.py          # 桌面仿真机械臂与故障注入（空抓/位移/停稳超时/障碍/急停）
│   ├── rebot_b601.py          # Seeed reBot Arm B601-DM(24V) / B601-RS(48V) 实机适配与 Layer-1 门禁
│   └── ros2_bridge.py         # 可选 ROS 2 / MoveIt 2 桥接适配器
│
├── safety/                    # [独立安全监督层] 最高优先级，完全独立于 LLM
│   ├── states.py              # SafetyState (8态)、SafetyVerdict、SafetyIncident、SettlingResult
│   ├── watchdog.py            # 多源心跳监控器（超时 Fail-Closed）
│   ├── motion_guard.py        # 同步运动门禁（工作空间/禁区/关节/负载/标定/人机距离/Layer-1）
│   └── supervisor.py          # 60Hz 独立监控线程、旁路急停、停稳确认、人工授权复位
│
├── calibration/               # [双目与手眼标定层]
│   ├── models.py              # 标定会话、单目/双目/手眼/验证报告及 CalibrationBundle 模型
│   ├── camera.py              # USB 单口并排 / 双口双目 / 仿真双目采集与 MJPEG 实时流
│   ├── solvers.py             # OpenCV 单目内参、双目外参极线、Eye-in-Hand/Eye-to-Hand 求解与验证
│   ├── storage.py             # 标定样本图像与 active_calibration.json / 历史版本持久化
│   └── service.py             # 自动化多角度停稳采图与 5 阶段标定状态机服务
│
├── skills/                    # [技能抽象与动态包生态层]
│   ├── sdk.py                 # BaseSkill、SkillManifest、SkillContext、SkillResult、错误码与安全等级
│   ├── registry.py            # SkillRegistry（注册/启停/覆盖回退/关键词匹配/LLM Tool Schema/安全门控测试）
│   ├── observation.py         # ObservationAdapter（动作后独立视觉与夹爪采样，绝不混用技能回执）
│   ├── package_manager.py     # .zip 技能包校验、Zip-Slip 防护、AST 安全审计、热安装/卸载/打包/脚手架
│   ├── remote_registry.py     # 远端技能商店（Skill Hub）拉取、SHA-256 校验安装与发布客户端
│   ├── contracts/             # 技能契约定义（如 grasp_plugin.py 抓取插件契约）
│   ├── mock/                  # 11 个内置桌面仿真技能（感知/操作/追踪/情绪/安全仿真）
│   ├── bridges/               # 异构传输桥接（HTTP-RPC、只读信息 MCP）
│   └── examples/              # 第三方技能参考实现（如 desk_greeting_skill.py）
│
├── models/                    # [多模型协同层]
│   ├── base.py                # BaseModelProvider、ModelCapability、ModelRequest、ModelResponse
│   ├── presets.py             # 常用 LLM / STT / TTS 服务商预设目录（官方 URL 与推荐模型/音色）
│   ├── health.py              # ProviderHealthState 与熔断器状态
│   ├── mock_provider.py       # 零依赖离线 Mock 推理 Provider
│   ├── openai_compat.py       # 通用 OpenAI 兼容 Provider（OpenAI/Gemini/DeepSeek/Qwen/Ollama 等）
│   ├── anthropic_provider.py  # 原生 Anthropic Claude Messages API Provider
│   └── router.py              # ModelRouter（能力优先级路由、重试熔断、断网本地降级、状态导出）
│
├── intent/                    # [交互与意图理解层]
│   ├── schemas.py             # IntentType、IntentResult、ConversationTurn、PendingClarification
│   ├── conversation.py        # 多轮对话上下文、待澄清/待确认槽位与全链路 Trace 记录
│   └── router.py              # 双轨路由（软停抢占 → 槽位恢复 → 规则/热装技能 Fast Path → SLM/LLM）
│
├── planner/                   # [自主任务规划与静态校验层]
│   ├── plan_schema.py         # FailureAction、PlanStep、TaskPlan (DAG)
│   ├── condition_eval.py      # 禁用 eval 的白名单 AST 条件求值器
│   ├── validator.py           # PlanValidator（DAG 判环、参数 Schema、标定门禁、副作用禁盲重）
│   └── planner.py             # TaskPlanner（单步快路径构造、LLM 结构化规划与动态重规划）
│
├── executor/                  # [确定性任务执行层]
│   ├── resource_lock.py       # 硬件互斥锁管理器（ARM_MOTION / GRIPPER / RGBD_CAMERA / AUDIO_OUT）
│   ├── verifier.py            # PostConditionVerifier（动作后物理核验、空抓冲突、位移重规划判定）
│   └── engine.py              # TaskExecutor（Task/Step FSM、优先级队列、停稳取消、安全抢占）
│
├── voice/                     # [实时语音交互与硬件音频层]
│   ├── base.py                # VadProvider / WakeWordProvider / SttProvider / TtsProvider 抽象接口
│   ├── providers.py           # EnergyVAD、KeywordWake、OpenAI兼容 STT/TTS、Edge-TTS、Mock 实现
│   ├── pipeline.py            # VoicePipeline（流式合成、Barge-in 打断、辅助软停与降级回退）
│   └── audio_io.py            # HardwareAudioController（ReSpeaker XVF3800 采音、VAD 断句与扬声器播报）
│
└── api/                       # [L2 服务接口与持久化层]
    ├── ws_hub.py              # WebSocket 连接池与广播中心
    ├── storage.py             # SQLite WAL 异步仓储（任务记录、安全事件日志）
    └── app.py                 # FastAPI 应用工厂、全部 REST/WS 路由与前端静态产物托管
```

---

## 3. Web 前端目录划分 (`web/src/`)

```text
web/src/
├── main.tsx                   # React 应用挂载入口
├── index.css                  # TailwindCSS 全局样式
├── App.tsx                    # 顶层导航框架、全局 WebSocket 订阅与全局急停栏
├── api/
│   └── client.ts              # 统一 TypeScript 类型定义与 REST/WS 客户端封装（唯一后端调用入口）
├── components/
│   ├── DeskMap.tsx            # 严格 1:1 等比例交互式办公桌面俯视图（尺寸/基座/臂展阴影/分区编辑）
│   └── StatusBadge.tsx        # 统一状态徽章组件（安全态/任务态/本地云端/实现形态）
└── pages/
    ├── OverviewPage.tsx       # 1. 系统概览（在线态、安全态、标定状态、1:1 桌面地图、10项指标）
    ├── ModelsPage.tsx         # 2. 模型管理（多厂商下拉预设、官方地址免填、能力路由与断网模拟）
    ├── VoicePage.tsx          # 3. 语音服务（ReSpeaker 实时控制台、STT/TTS 预设 API、实机录音与试听）
    ├── SkillsPage.tsx         # 4. 技能管理（内置/热装状态、上传 .zip、远端商店安装/发布、独立测试）
    ├── CalibrationPage.tsx    # 5. 相机标定（双目 MJPEG 预览、自动稳定采图、5 阶段标定与历史切换）
    ├── TasksPage.tsx          # 6. 任务管理（活跃与历史任务、DAG 步骤状态、暂停/恢复/取消/确认）
    ├── PlaygroundPage.tsx     # 7. 交互调试（多轮文本/语音交互、高风险确认、推理/延迟 Trace）
    └── SafetyLogsPage.tsx     # 8. 安全与日志（急停/软停/授权复位、障碍仿真、脱敏日志筛选）
```

---

## 4. 配置与运行时持久化目录边界 (`configs/` vs `data/`)

| 目录 | 归属 | Git 追踪 | 用途与说明 |
|---|---|---|---|
| `configs/default.yaml` | 出厂默认 | 是 | 默认桌面仿真启动配置 |
| `configs/workspace_desk.yaml` | 出厂默认 | 是 | 默认物理桌面尺寸、基座位置、禁区与功能分区 |
| `configs/hardware_b601_dm.yaml` | 出厂模板 | 是 | Seeed B601-DM (24V 达妙电机) 硬件参数覆盖 |
| `configs/hardware_b601_rs.yaml` | 出厂模板 | 是 | Seeed B601-RS (48V 灵足电机) 硬件参数覆盖 |
| `configs/rk3588_edge.yaml` | 出厂模板 | 是 | RK3588 边缘低资源配置覆盖 |
| `data/rebot_agent.db` | 运行时生成 | **否** | SQLite WAL 持久化数据库（任务/安全事件） |
| `data/secrets.enc` & `.master_key` | 运行时生成 | **否** | Fernet 加密密钥库（严禁提交或泄露） |
| `data/workspace_desk_custom.yaml` | 运行时热持久化 | **否** | Web 编辑保存的自定义桌面尺寸/基座/分区 |
| `data/models_custom.yaml` | 运行时热持久化 | **否** | Web 保存的自定义模型配置与路由表（仅存 `api_key_ref`） |
| `data/voice_custom.yaml` | 运行时热持久化 | **否** | Web 保存的自定义语音与 ReSpeaker 设备配置（不含明文 Key） |
| `data/calibrations/` | 运行时热持久化 | **否** | 标定样本图像、`active_calibration.json` 与历史归档 |
| `data/installed_skills/` | 运行时热持久化 | **否** | 动态热安装的第三方技能包与 `installed_index.json` |

> **测试红线**：所有单元测试、集成测试和场景测试**必须**将 `cfg.system.data_dir`、`cfg.system.sqlite_path`、`cfg.skills.installed_dir` 隔离到 `tmp_path` 或 `tempfile.mkdtemp()`，**严禁**读写仓库根目录下的 `data/`。

---

## 5. 多 Agent 并行开发模块归属矩阵（Ownership Map）

在多 Agent / 多 Worktree 协同模式下，推荐按以下 **9 个独立归属域（Domain）** 切分任务，避免同时修改高冲突共享文件：

| 归属域 | 负责目录（独占写权限） | 允许只读依赖的契约文件 | 最低回归测试集 |
|---|---|---|---|
| **D1 · Core & Config** | `src/rebot_agent/core/`、`configs/` | 无（最底层） | `tests/unit/test_phase1_foundation.py` |
| **D2 · Safety** | `src/rebot_agent/safety/` | `core/config.py`, `world/models.py`, `hardware/base.py` | `test_phase1_foundation.py` + `test_2a_pick_and_place.py` + `S7` |
| **D3 · Hardware** | `src/rebot_agent/hardware/` | `core/config.py`, `world/models.py` | `test_phase1_foundation.py` + `test_2a_pick_and_place.py` |
| **D4 · World & Calibration** | `src/rebot_agent/world/`、`src/rebot_agent/calibration/` | `core/`, `hardware/base.py`, `safety/supervisor.py` | `test_camera_calibration.py` + `test_workspace_layout.py` |
| **D5 · Skills Ecosystem** | `src/rebot_agent/skills/`、`skill_templates/`、`examples/` | `core/`, `world/`, `safety/supervisor.py` | `test_skill_package_lifecycle.py` + `starter_skill/test_skill.py` |
| **D6 · Models, Intent & Planner** | `src/rebot_agent/models/`、`intent/`、`planner/` | `core/`, `world/models.py`, `skills/registry.py`, `safety/supervisor.py` | `test_phase2b_models_and_skills.py` + `test_models_and_voice_presets.py` + `S1-S5, S8` |
| **D7 · Executor** | `src/rebot_agent/executor/` | `core/`, `world/`, `planner/`, `skills/`, `safety/` | `test_2a_pick_and_place.py` + `test_nine_scenarios.py` |
| **D8 · Voice & ReSpeaker** | `src/rebot_agent/voice/` | `core/`, `models/presets.py` | `test_api_and_voice.py` + `test_models_and_voice_presets.py` |
| **D9 · API & Web UI** | `src/rebot_agent/api/`、`web/src/`、`docs/api.md` | 各域公开 Service/Model 接口 | `tests/integration/` + `cd web && pnpm typecheck && pnpm build` |

### 高冲突共享文件（Hot Files）修改协调规则
以下 4 个文件属于跨模块集成枢纽，**同一时刻只允许 1 个 Agent（通常由 Coordinator 或集成 Worker）负责合入修改**：
1. `src/rebot_agent/core/config.py`
2. `src/rebot_agent/core/runtime.py`
3. `src/rebot_agent/api/app.py`
4. `web/src/api/client.ts`

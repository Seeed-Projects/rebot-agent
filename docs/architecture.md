# ReBot Agent 系统架构设计文档

> **文档定位**：本文件为 `rebot-agent` 的系统总体架构真相源（Single Source of Truth）。多 Agent 并行开发前，请先阅读本文件以及配套文档：[代码目录划分](./directory_layout.md)、[公共数据结构定义](./data_structures.md)、[模块间接口定义](./module_interfaces.md)、[测试规范定义](./testing_standards.md)、[多 Agent 协同开发规范](./multi_agent_workflow.md)。

---

## 1. 架构目标与三大严格解耦

`rebot-agent` 是面向办公桌面场景与 **Seeed Studio reBot Arm B601（DM 达妙 24V / RS 灵足 48V，6+1 自由度）** 设计的具身智能机械臂 Agent 框架，运行于 x86_64 PC 或边缘端 **RK3588 + 算力棒**，核心遵循三大严格解耦原则：

1. **大模型推理与物理运动控制解耦**：LLM 仅负责意图分类、自然语言对话、生成结构化 `TaskPlan (DAG)` 及异常重规划，绝不直接调用硬件接口、执行任意代码或绕过安全校验。
2. **任务规划与确定性执行解耦**：所有任务计划（包含简单指令构造的单步 Fast Path 计划）统一经过 `PlanValidator` 静态校验后，交由独立于 LLM 的确定性 `TaskExecutor` 按 DAG + 层级状态机调度，并经 `PostConditionVerifier` 基于动作后新传感观测闭环核验。
3. **安全监督与业务逻辑解耦**：`SafetySupervisor` 运行于独立高优先级监控线程（目标 50–100Hz，默认 60Hz），直接旁路任务队列与事件总线调用 `RobotAdapter.emergency_stop()`；任何机械臂运动原语必须通过同步 `MotionGuard` 门禁。

---

## 2. 整体软件框架图

### 2.1 Mermaid 分层架构图

```mermaid
flowchart TB
    subgraph L1["L1 · 交互与管理入口"]
        WebUI["Web 控制台 (web/src: 8大页面 + 1:1 交互式桌面编辑器)"]
        ReSpeaker["ReSpeaker XVF3800 硬件麦阵 / 扬声器 (audio_io.py)"]
        TextCLI["文本 / CLI 入口 (main.py: serve / skill)"]
    end

    subgraph L2["L2 · 服务通信与持久化层 (api/)"]
        FastAPI["FastAPI REST API & 前端静态托管 (app.py)"]
        WsHub["WebSocket Hub (/ws/events, /ws/audio)"]
        SQLite["SQLite WAL 任务/安全事件存储 (storage.py)"]
    end

    subgraph L3["L3 · 交互、意图与多模型协同层"]
        VoicePipe["VoicePipeline (VAD / 唤醒词 / STT / 流式TTS / Barge-in)"]
        VoiceProv["语音引擎: OpenAI Whisper/TTS · 硅基流动 · Groq · Edge-TTS · Mock"]
        Intent["ConversationManager & IntentRouter (多轮追问 / 快速路径 / 软停)"]
        ModelRouter["ModelRouter & CircuitBreaker (能力路由 / 熔断降级 / 断网离线)"]
        Providers["LLM Providers: OpenAI兼容(OpenAI/Gemini/DeepSeek/Qwen/Ollama) · 原生Claude · Mock"]
    end

    subgraph L4["L4 · 规划校验与确定性执行层"]
        Planner["TaskPlanner (结构化 DAG 生成 & 动态重规划)"]
        Validator["PlanValidator (DAG无环 / Schema / 标定 / 副作用禁盲重 / 白名单AST)"]
        Executor["TaskExecutor (Task & Step FSM / 停稳确认取消 / 优先级调度)"]
        Locks["ResourceLockManager (ARM / GRIPPER / CAMERA / AUDIO 互斥锁)"]
        Verifier["PostConditionVerifier (动作后传感观测核验 / 空抓识别 / 位移重规划)"]
    end

    subgraph L5["L5 · 世界状态、相机标定与技能生态层"]
        World["WorldStateStore (TTL / 标定版本校验 / 动态桌面布局 / 回执观测分离)"]
        Obs["ObservationAdapter (动作后视觉与夹爪独立采样)"]
        Calib["CalibrationService (USB双目流 / 自动稳定采图 / 单目·双目·手眼标定)"]
        SkillReg["SkillRegistry & PackageManager (热安装.zip / AST安全审计 / Remote Skill Hub)"]
        Skills["技能实现: 内置11技能 / 热装插件 / HTTP-RPC / 只读MCP(禁运动)"]
    end

    subgraph Safety["独立安全监督层 (safety/ · 60Hz 独立高优线程)"]
        SafetySup["SafetySupervisor (8状态安全机 / 停稳确认 / 人工授权复位)"]
        Watchdog["WatchdogMonitor (心跳超时 Fail-Closed)"]
        Guard["MotionGuard (工作空间 / 禁区 / 关节负载 / 标定 / 人机距离 / Layer-1门禁)"]
        Layer1["Layer-1 物理急停与底层驱动保护边界 (软件不可替代)"]
    end

    subgraph L6["L6 · 硬件抽象与实机适配层 (hardware/)"]
        Adapter["RobotAdapter 统一接口 (base.py)"]
        MockHW["MockRobotAdapter (桌面仿真与故障注入)"]
        B601HW["ReBotB601Adapter (B601-DM 24V / B601-RS 48V)"]
        Ros2HW["Ros2RobotAdapter (可选 MoveIt 2 桥接)"]
    end

    subgraph Core["横切公共底座 (core/ & configs/ & data/)"]
        CoreBox["AgentRuntime · 分层YAML与用户热持久化 · Fernet密钥脱敏 · EventBus · 单调时钟Metrics"]
    end

    WebUI <--> FastAPI
    WebUI <--> WsHub
    ReSpeaker <--> VoicePipe
    TextCLI --> FastAPI
    FastAPI --> Intent
    FastAPI --> VoicePipe
    FastAPI --> Calib
    FastAPI --> SkillReg
    FastAPI <--> SQLite

    VoicePipe --> VoiceProv
    VoicePipe --> Intent
    Intent --> ModelRouter
    ModelRouter --> Providers

    Intent -->|"复杂任务"| Planner
    Intent -->|"简单控制/情绪/热装技能: 单步Plan"| Validator
    Intent -->|"用户软停: 立即抢占"| Executor
    Planner --> ModelRouter
    Planner --> World
    Planner --> SkillReg
    Planner --> Validator
    Validator --> Executor

    Executor --> Locks
    Executor --> SkillReg
    Executor --> Obs
    Executor --> Verifier
    Obs --> World
    Verifier --> World
    Verifier -->|"物体位移触发重规划"| Planner

    Calib -->|"激活标定同步"| World
    Calib -->|"自动采图经安全门禁"| Guard
    SkillReg --> Skills
    Skills -->|"所有运动原语经同步门禁"| Guard
    Guard --> Adapter
    Adapter --> MockHW
    Adapter --> B601HW
    Adapter --> Ros2HW
    Adapter -.->|"传感遥测"| Obs

    SafetySup --> Watchdog
    SafetySup --> Guard
    SafetySup -.->|"最高优先级旁路急停"| Adapter
    SafetySup -.->|"同步抢占中止任务"| Executor
    Layer1 -.->|"硬件急停状态反馈"| SafetySup

    CoreBox -.-> FastAPI
    CoreBox -.-> Executor
    CoreBox -.-> SafetySup
```

### 2.2 终端直读全景结构图（ASCII 视图）

```text
+===================================================================================================+
|                              L1 · 交互入口与 Web 管理调试台                                        |
|  [Web 前端 web/src/ (React+TS+Vite)]           [ReSpeaker XVF3800 麦阵/音箱]    [CLI main.py]      |
|   概览(1:1交互桌面图) | 模型预设 | 语音控制台 | 技能商店 | 双目标定 | 任务DAG | 调试 | 安全日志    |
+===============================================+===================================================+
                                                | REST (/api/v1/*) & WS (/ws/events, /ws/audio)
+===============================================v===================================================+
|                              L2 · 服务通信与持久化层 (api/)                                        |
|   FastAPI App (app.py, 单进程托管前端)  <--->  WebSocketHub (ws_hub.py)  <--->  SQLite WAL (storage.py)
+===============================================+===================================================+
                                                |
+-----------------------------------------------v---------------------------------+   +=============================+
|                     L3 · 交互、意图与多模型协同层                                |   | 独立安全监督层 (safety/)     |
|                                                                                 |   | [独立高优线程 50-100Hz]        |
|  HardwareAudioController (audio_io.py) <-> VoicePipeline (voice/pipeline.py)    |   |                             |
|   └─ PulseAudio采音 / RMS VAD / Barge-in / OpenAI·硅基流动·Groq·Edge-TTS·Mock   |   | SafetySupervisor            |
|        │                                                                        |   |  (supervisor.py)            |
|        v                                                                        |   |  · 8状态安全状态机           |
|  ConversationManager + IntentRouter (intent/) <──────> ModelRouter (models/)    |   |  · 监控周期/停机/停稳计量    |
|   · 多轮上下文 & 歧义追问                                · 厂商预设 & 能力路由    |   |  · wait_until_settled 停稳   |
|   · 软停指令 ────────────────────────────┐              · 熔断降级 & 断网离线    |   |  · 人工显式授权复位          |
|   · 简单控制/情绪/热装技能 (Fast Path) ──┼────┐         ├─ OpenAICompat(云/本地) |   |                             |
|   · 复杂任务目标 ───────────────────────┐│    │         ├─ AnthropicProvider    |   | WatchdogMonitor             |
+-----------------------------------------┼┼----+         └─ MockProvider (离线)  |   |  (watchdog.py)              |
                                          ││    │                                 |   |  · 心跳超时 Fail-Closed     |
+-----------------------------------------vv----v---------------------------------+   |                             |
|                     L4 · 规划校验与确定性执行层                                   |   | MotionGuard                 |
|                                                                                 |   |  (motion_guard.py)          |
|  TaskPlanner (planner/planner.py) ──────────> PlanValidator (validator.py)      |   |  · 工作空间/禁区/关节/负载   |
|   · 结构化 DAG 生成 (plan_schema.py)           · DAG无环 / Schema / 标定预检     |   |  · 人机安全距离 / 标定版本   |
|   · 物体位移触发动态重规划 <──────────────┐    · 物理副作用禁盲重 / 白名单AST     |   |  · Layer-1 实机核验阻断门禁  |
|                                          │              │                       |   |                             |
|  TaskExecutor (executor/engine.py) <─────┼──────────────┘                       |   |                             |
|   · Task/Step 状态机 & 优先级队列         │     <==[同步抢占回调: 强制中止]=======+===+                             |
|   · 运动中取消: CANCELLING -> 封锁运动 -> 软停 -> 停稳确认 -> 放锁 (超时转故障)    |   |                             |
|   · ResourceLockManager: ARM_MOTION / GRIPPER / RGBD_CAMERA / AUDIO_OUT 互斥锁   |   |                             |
|   · PostConditionVerifier (verifier.py): 仅信动作后新观测                         |   |                             |
|       ├─ 正常放置 -> SUCCEEDED                                                  |   |                             |
|       ├─ 夹空冲突 (empty_grasp_conflict) -> 停后续搬运 + 重感知 + 禁重试         |   |                             |
|       └─ 目标位移 (object_shifted) ──────┘                                      |   |                             |
+-------------------------+-----------------------+------------------+------------+   |                             |
                          │                       │                  │                |                             |
+-------------------------v-----------------------v------------------v------------+   |                             |
|               L5 · 世界状态、相机标定与技能插件生态层                             |   |                             |
|                                                                                 |   |                             |
|  WorldStateStore (world/)   CalibrationService (calibration/)   Skills (skills/)|   |                             |
|   · 物体/臂/爪/障碍/人体+TTL  · USB双目/MJPEG实时流               · SkillRegistry |   |                             |
|   · 动态桌面尺寸/基座/分区    · 自动多角度停稳采图                · .zip热安装/AST |   |                             |
|   · 标定版本强制校验          · 单目/双目/手眼求解与验证          · Remote Hub    |   |                             |
|   · 回执与传感观测严格分离    · JSON持久化并同步World             · Mock/RPC/MCP  |   |                             |
+-------------------------+-----------------------+------------------+------------+   |                             |
                          │ 传感观测              │ 采图运动          │ 技能运动原语   | 旁路急停直达 (不经队列/LLM)  |
                          │                       └────────┬─────────┘                |                             |
+-------------------------+--------------------------------v----------------------+   |                             |
|                     L6 · 硬件抽象与实机适配层 (hardware/) [MotionGuard 同步门禁]<====+                             |
|                                                                                 |   |                             |
|  RobotAdapter 统一接口 (base.py)  <========[直接调用 emergency_stop()]===========+===+                             |
|   ├─ MockRobotAdapter   (mock_robot.py)   : 桌面仿真 + 空抓/位移/减速/障碍/急停注入|                               |
|   ├─ ReBotB601Adapter   (rebot_b601.py)   : Seeed B601-DM(24V) / RS(48V) SDK    |   +-----------------------------+
|   └─ Ros2RobotAdapter   (ros2_bridge.py)  : 可选 MoveIt 2 / Actions 桥接         |   | Layer-1 硬件物理安全边界     |
+=================================================================================+   | 实体急停/STO/电机限流/限位   |
                                                                                      | (软件绝不替代硬件保护)       |
+=================================================================================+   +=============================+
|           横切公共底座 (core/ & configs/ & data/)                                 |
|  AgentRuntime · 分层YAML与自定义热持久化(workspace/models/voice_custom.yaml) · Fernet密钥脱敏(secrets.py)
|  脱敏日志缓冲(logging.py) · 线程安全事件总线(event_bus.py) · 单调时钟指标采集(metrics.py)
+=================================================================================+
```

---

## 3. 五大核心运行通路

1. **复杂任务主通路**：`用户(ReSpeaker 语音 / 文本) → IntentRouter → WorldState(新鲜度校验) → TaskPlanner(ModelRouter) → PlanValidator → TaskExecutor → SkillRegistry → MotionGuard → RobotAdapter → ObservationAdapter → PostConditionVerifier → 语音(TTS)/Web 反馈`。
2. **简单指令与热装技能快速通路（Fast Path）**：`IntentRouter` 命中规则、热装技能 `trigger_keywords` 或本地 SLM 后跳过远端复杂规划，直接构造单步 `TaskPlan`，**同样强制经过 `PlanValidator` 与 `MotionGuard`** 后执行；用户软停指令则直接抢占 `TaskExecutor` 并进入停稳确认流程。
3. **物理观测闭环与防盲重通路**：技能回执（`SkillReceipt`）与物理观测（`ObservationAdapter`）严格分离；抓取后若观测显示物体仍在原位（`empty_grasp_conflict`）则立即终止后续搬运且绝不重试；若观测到物体移至桌面新坐标（`object_shifted`）则触发重感知与动态重规划。
4. **独立安全旁路抢占通路**：`SafetySupervisor` 运行在独立 60Hz 监控线程，检测到障碍物停机区侵入、碰撞超矩、传感器失联、看门狗超时、停稳超时或急停信号时，直接旁路 `EventBus` 与任务队列调用 `RobotAdapter.emergency_stop()` 并同步抢占 `TaskExecutor`，解除后须人工授权复位并通过自检才回到 `SAFE_IDLE`。
5. **相机标定与工作区热更新通路**：
   - `CalibrationService` 驱动 USB 双目流 → 经 `SafetySupervisor.execute_guarded_motion` 自动多角度稳定采集 → OpenCV 求解单目/双目/手眼 → 验证后持久化至 `data/calibrations/` 并同步刷新 `WorldStateStore.calibration`（Eye-to-Hand 更新静态 `camera_to_base`，Eye-in-Hand 仅更新版本号与有效标记）。
   - Web 1:1 交互式 `DeskMap` 修改桌面长宽、机械臂基座与功能分区 → `PUT /api/v1/workspace` → 写入 `data/workspace_desk_custom.yaml` 并热更新 `WorldStateStore` 区域映射。

---

## 4. 代码模块与架构层级映射

| 架构层 | 源码目录 / 关键文件 | 核心职责 |
|---|---|---|
| L1 交互与前端 | `web/src/`、`src/rebot_agent/main.py` | 8 大管理调试页面、1:1 交互式桌面编辑器、CLI (`serve` / `skill`) |
| L2 服务与存储 | `src/rebot_agent/api/{app,ws_hub,storage}.py` | REST API、`/ws/events` 与 `/ws/audio`、SQLite WAL、前端静态托管 |
| L3 语音、意图与模型 | `voice/`、`intent/`、`models/` | ReSpeaker 硬件音频回路、流式语音与打断、多轮澄清与快速路由、多厂商 LLM 预设与路由熔断 |
| L4 规划与执行 | `planner/`、`executor/` | 结构化 DAG 规划与静态校验、确定性状态机调度、资源互斥锁、动作后核验 |
| L5 世界状态、标定与技能 | `world/`、`calibration/`、`skills/` | 世界状态与动态桌面工作区、5 阶段双目/手眼标定、Skill SDK 与 `.zip` 热装/AST 审计/远端商店 |
| L6 硬件抽象 | `hardware/{base,mock_robot,rebot_b601,ros2_bridge}.py` | 屏蔽 Mock、Seeed B601-DM/RS SDK 与可选 ROS 2 差异 |
| 独立安全监督层 | `safety/{supervisor,motion_guard,watchdog,states}.py` | 独立线程安全监控、同步运动门禁、急停旁路抢占、停稳确认与授权复位 |
| 横切公共底座 | `core/{runtime,config,secrets,logging,event_bus,metrics}.py`、`configs/` | 生命周期总控、YAML 分层配置与热持久化、Fernet 密钥脱敏、事件总线、单调时钟指标 |

---

## 5. 技术选型与取舍依据

| 维度 | 最终方案 | 取舍说明 |
|---|---|---|
| 核心运行时 | Python 3.11+ (`asyncio` + `Pydantic v2`) | 兼容 `reBotArm_control_py`、FastAPI 与 RK3588 边缘部署；实时控制律保留在底层 SDK/固件 |
| ROS 2 定位 | 可选适配层 (`Ros2RobotAdapter`) | 不将 ROS 2 设为强依赖，便于跨平台部署与无 ROS CI；需要 MoveIt 2 时零侵入启用 |
| 任务模型 | 结构化 DAG + 确定性 FSM | 支持顺序、条件分支（白名单 AST 非 `eval`）、受控并行、暂停/取消与动态重规划 |
| 技能接入 | 统一 `BaseSkill` + 分层传输 + `.zip` 热装 | 高频本地能力走进程内插件；异构 C++/Python 服务走 `HttpRpcSkill`；外部信息工具可选 `McpReadOnlyToolSkill`（严禁 MCP 接入实时运动与安全链路） |
| 语音硬件 I/O | PulseAudio/PipeWire (`pactl`/`parecord`/`paplay`/`ffmpeg`) + `edge-tts` / OpenAI 兼容 API | 零 C 编译依赖、避免独占 ALSA 锁冲突、原生兼容 ReSpeaker XVF3800 硬件 AEC 与毫秒级子进程抢占打断 |
| 持久化与前端 | FastAPI + WebSocket + SQLite WAL + YAML 热覆盖 + React/Vite | 单进程静态托管前端，低内存占用，无外部数据库运维负担 |

---

## 6. 模块间依赖方向约束（多 Agent 禁止循环依赖规则）

为了支持多个 Agent 并行开发而不引入隐式耦合或循环依赖，模块 `import` 必须严格遵守以下**单向分层依赖图**：

```mermaid
flowchart LR
    API["api/"] --> CORE["core/runtime.py"]
    API --> VOICE["voice/"]
    CORE --> INTENT["intent/"]
    CORE --> PLANNER["planner/"]
    CORE --> EXEC["executor/"]
    CORE --> CALIB["calibration/"]
    VOICE --> MODELS["models/presets.py"]
    INTENT --> MODELS
    PLANNER --> MODELS
    PLANNER --> SKILLS["skills/"]
    EXEC --> PLANNER
    EXEC --> SKILLS
    EXEC --> SAFETY["safety/"]
    CALIB --> SAFETY
    CALIB --> WORLD["world/"]
    SKILLS --> SAFETY
    SKILLS --> WORLD
    SAFETY --> HW["hardware/"]
    SAFETY --> WORLD
    HW --> WORLD
    WORLD --> CFG["core/config.py"]
    MODELS --> CFG
```

### 硬性禁止规则（Static Import Invariants）
1. **`safety/` 严禁导入** `models/`、`intent/`、`planner/`、`executor/`、`voice/`、`api/` —— 安全层必须完全独立于 LLM 与业务编排。
2. **`hardware/` 严禁导入** `safety/`、`skills/`、`planner/`、`executor/`、`api/` —— 硬件层只依赖 `core/config.py` 与 `world/models.py`。
3. **`world/` 严禁导入** `executor/`、`planner/`、`skills/`、`api/`、`hardware/` —— 世界状态只作为被动真相源被写入与读取。
4. **`skills/` 严禁绕过 `SafetySupervisor.execute_guarded_motion()` 直接调用 `RobotAdapter` 运动方法**（由 `SkillPackageManager` AST 审计器强制拦截）。
5. **非 `api/` 层不得依赖 FastAPI / HTTP Request 对象** —— 所有业务逻辑保持纯 Python 可独立单元测试。

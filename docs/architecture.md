# ReBot Agent 系统架构设计文档

> **文档定位**：本文件为 `rebot-agent` 的系统总体架构真相源（Single Source of Truth）。多 Agent 并行开发前，请先阅读本文件以及配套文档：[技能自学习系统指南](./skill_self_learning.md)、[代码目录划分](./directory_layout.md)、[公共数据结构定义](./data_structures.md)、[模块间接口定义](./module_interfaces.md)、[测试规范定义](./testing_standards.md)、[多 Agent 协同开发规范](./multi_agent_workflow.md)。

---

## 1. 架构目标与四大严格解耦

`rebot-agent` 是面向办公桌面场景与 **Seeed Studio reBot Arm B601（DM 达妙 24V / RS 灵足 48V，6+1 自由度）** 设计的具身智能机械臂 Agent 框架，支持无前端纯 CLI 运行、多进程拆分部署与 Web 控制台一体化运行，核心遵循四大严格解耦原则：

1. **三层协同与严格读写分离（Layer 0 / Layer 1 / Layer 2）**：
   - **Layer 0（语音实时接入与零 LLM 停机旁路）**：`HardwareAudioController` 并发完成流式 STT，在 `<1ms` 内通过 `core/stop_keywords.py` 归一化拦截明确急停/软停指令；开启 `openWakeWord` 时严格执行唤醒词门控（唤醒窗口过期后须先喊 `Hey Jarvis` 再说「停止」或新指令）；`playback_lock` 仅包裹实际播音流，彻底消除长任务阻塞语音与 ASR 超时。
   - **Layer 1（前台主交互 Agent Loop）**：固定使用进程内轻量 `PydanticAIAdapter`（快慢路由分层：默认复用 `ModelRouter` 的 `chat/intent_fast` 快路由，限制单轮 `foreground_max_steps=4`），持有只读状态/记忆/零运动地标工具（`robot_state`、`task_control`、`memory_manage`、`landmark_manage`）、`subagent_control(dispatch|status|steer|cancel)` 以及直通安全控制集（`teach_control` 示教生命周期与方式 2 Tool 占位、`drag_mode` 不限时零重力拖拽与重物称重，配合 `<50ms` 中文语音直通快路径），负责自然语言对话、实时汇报后台 Subagent 阶段进度与任务调度，**绝不直接调用常规自主运动写工具**。
   - **Layer 2（后台 Execution Subagent Loop & 可插拔 Harness）**：由 `AgentGateway.subagents`（`SubagentManager`）单活调度，直接复用当前激活的外部/内置可插拔 **Agent Harness**（`Pydantic AI`、`Claude Code`、`Codex`、`External Agent`），独占全部 reBot MCP 写工具与 `ControlLease` Epoch 围栏；支持超时/步数硬预算、`CancellationToken` 毫秒级真中断、运行中 `steer` 纠偏以及新任务自动替换并停稳（`CANCELLING → soft_stop → wait_until_settled`）。
2. **多交互通道与核心运行时解耦**：**VoiceChannel**（ReSpeaker / VAD / 唤醒词 / STT / 流式 TTS / Barge-in）、**CliChannel**（无前端交互终端 `run`/`chat`/`cmd`）与 **WebChannel**（可选 React + FastAPI Web 控制台）统一通过 `AgentChannelTarget`（本地直连或远程 HTTP+SSE）接入 `AgentGateway`，无需 Web 前端即可完整运行系统。
3. **显式 6 段式 Context Builder + 双模控制（Direct Tool Calling + Plan-and-Execute DAG）**：每次会话轮次由 `ContextBuilder` 显式装配 **System Prompt / Tool Definitions / Robot State / World State / Task Context / User Instruction** 六段上下文与渐进式 Skill Catalog；设备侧 `RobotRuntime` 同时支持 **Direct Tool Calling（直接工具调用）** 与 **Plan-and-Execute（保留并增强的确定性 DAG 编排，支持 `save_as` + `$ref` 与乐观锁部分重规划）**，两条通路共享同一套 `PlanValidator`、`ResourceLockManager`、`MotionGuard`、`SkillReceipt`/`ObservationAdapter` 分离核验及停稳取消机制。
4. **独立安全监督最高优先级解耦**：`SafetySupervisor` 运行于独立 60Hz 高优线程，直接旁路 Agent、MCP、任务队列与事件总线调用 `RobotAdapter.emergency_stop()`；任何机械臂运动原语必须通过同步 `MotionGuard` 门禁，且安全复位（`reset_safety`）严禁暴露给任何 Agent/MCP 工具。

---

## 2. 整体软件框架图

### 2.1 Mermaid 分层与可拆分架构图

```mermaid
flowchart TB
    subgraph Channels["交互通道层 (channels/ · Layer 0 实时接入 · 可无前端独立运行)"]
        VoiceCh["VoiceChannel (Layer 0: openWakeWord严格门控 / 并发STT / 零LLM停机旁路 / 流式TTS)"]
        CliCh["CliChannel (cli_channel.py · rebot-agent run / chat / cmd)"]
        WebCh["WebChannel & 可选 Web 控制台 (web/src + api/app.py :8000 · 交互调试双视图)"]
    end

    subgraph AgentPlane["三层协同双循环 Agent 编排层 (agent/ + context/ · 可独立运行于 :8002)"]
        Gateway["AgentGateway (Layer 1 主交互 Agent: 轻量 Pydantic AI · 只读 + subagent/teach/drag/landmark 直通)"]
        SubMgr["SubagentManager (Layer 2 单活调度 · 自动替换停稳 · Steering · 进度事件)"]
        CtxBuilder["ContextBuilder (6段式上下文: System / Role-Scoped Tools / Robot / World / Task+Subagent / User)"]
        Adapters["Layer 2 可插拔 Harness (独占完整 reBot MCP 写权)"]
        PAI["Pydantic AI (默认 · Responses API / ModelRouter BYOM · 真中断)"]
        CC["Claude Code CLI (空沙箱 / --tools '' / --strict-mcp-config)"]
        Codex["Codex CLI (read-only沙箱 / env注入 REBOT_MCP_TOKEN)"]
        Ext["External Agent (BYOA MCP / 可选 HTTP+SSE Bridge)"]
    end

    subgraph McpBoundary["设备侧 reBot MCP Server 协议与控制面边界 (mcp_server/ · 可独立运行于 :8001/mcp 或 stdio)"]
        McpSrv["RobotMcpServer (Streamable HTTP + Bearer鉴权 + /runtime/* 无前端控制面 + robot://landmarks)"]
        TokenMgr["McpTokenManager (会话临时Token + 外部SHA-256哈希Token · 零明文落盘)"]
    end

    subgraph RobotRT["统一设备运行时 reBot Runtime (robot_runtime/ · 无Web/无Agent依赖)"]
        Lease["ControlLeaseManager (独占租约 + Epoch 围栏防旧Harness越权)"]
        HwProfile["HardwareProfileManager (实际硬件外设装配/探测/能力档案 · 持久化与动态门控)"]
        ToolMgr["ToolRegistry & ToolRuntime (26+ 原生工具含 teach_skill/drag_mode/landmark_manage + 技能热同步)"]
        TeachSys["Skill Self-Learning & Drag (auto/waypoint 分流 / 方式2 Tool 占位裁剪 / 技能内 landmarks.json / 优化回滚 / 重物拖拽)"]
        SkillMgr["SkillManager (SKILL.md + landmarks.json + 混合 workflow.json + save_workflow 对话编排 + .zip插件)"]
        Direct["Direct Tool Calling (单步工具 / arm goto_landmark / timing.wait / learned.replay 分片回放)"]
        DAG["Plan-and-Execute DAG (submit_plan / run_workflow / save_as+$ref / 只读感知原生工具安全桥接)"]
        Executor["TaskExecutor + ResourceLockManager + PostConditionVerifier"]
        VisionMod["Device Vision & IBVS (vision/: YuNet/YOLO / FastSAM / NanoTrack / 免标定 L2 视觉锚点伺服)"]
        World["WorldStateStore (TTL / 标定校验 / 动态桌面 / DoA绑定) & CalibrationService"]
    end

    subgraph Safety["独立安全监督层 (safety/ · 60Hz 独立高优线程 · 严禁导入上层)"]
        SafetySup["SafetySupervisor (8态安全机 / 停稳确认 / 示教与拖拽模式门控 / 人工授权复位)"]
        Guard["MotionGuard (工作空间 / 禁区 / 碰撞与夹爪力矩上限 / 标定 / 人机距离 / 示教阻断 / Layer-1门禁)"]
        Watchdog["WatchdogMonitor (心跳超时 Fail-Closed)"]
    end

    subgraph Hardware["硬件抽象层 (hardware/)"]
        Adapter["RobotAdapter (Mock / MujocoB601Adapter HTTP桥接·零mujoco依赖 / ReBotB601Adapter POS_VEL↔MIT+g(q) / ROS2)"]
    end

    subgraph OptionalSim["可选独立 MuJoCo 仿真进程 (sim/ · 仅 --extra sim 按需启动 · 真机零依赖)"]
        MjSim["rebot-agent sim-mujoco (:8765 · 500Hz C¹ 物理 · 332000147 v2.0 支架 34.46° · 原生3D窗 + 独立 spawn EGL 三路相机)"]
    end

    VoiceCh <-->|"本地或 HTTP+SSE"| Gateway
    CliCh <-->|"本地或 HTTP+SSE"| Gateway
    WebCh <-->|"REST / SSE / WS"| Gateway
    VoiceCh -.->|"明确本地急停/软停直达"| SafetySup

    Gateway <--> CtxBuilder
    Gateway <-->|"subagent_control (dispatch/status/steer/cancel)"| SubMgr
    SubMgr <-->|"Layer 2 后台单活执行"| Adapters
    Gateway -.->|"只读 MCP + teach_control / drag_mode / landmark_manage 直通"| McpSrv
    Adapters --> PAI
    Adapters --> CC
    Adapters --> Codex
    Adapters --> Ext

    PAI <-->|"MCP Streamable HTTP / In-Memory"| McpSrv
    CC <-->|"MCP HTTP"| McpSrv
    Codex <-->|"MCP HTTP"| McpSrv
    Ext <-->|"MCP HTTP (BYOA)"| McpSrv
    CtxBuilder -.->|"Local / McpRobotStateSource"| McpSrv

    McpSrv --> TokenMgr
    McpSrv --> Lease
    McpSrv --> HwProfile
    McpSrv --> ToolMgr
    ToolMgr --> HwProfile
    ToolMgr --> TeachSys
    ToolMgr --> SkillMgr
    ToolMgr --> Direct
    ToolMgr --> DAG
    TeachSys -->|"保存/优化/回滚至 data/skills/learned/"| SkillMgr
    TeachSys -->|"L2 前景锚点提取"| VisionMod
    TeachSys -.->|"停靠位切入/退出 MIT 重力补偿"| SafetySup
    Direct --> Executor
    DAG --> Executor
    Executor --> VisionMod
    Executor --> World
    Executor -->|"所有运动必经同步门禁"| Guard
    Guard --> Adapter
    SafetySup --> Watchdog
    SafetySup --> Guard
    SafetySup -.->|"最高优旁路急停 / 示教切模式"| Adapter
    SafetySup -.->|"同步抢占中止任务"| Executor
    Adapter <-.->|"本地 HTTP/MJPEG (:8765 · 零 mujoco 导入)"| MjSim
```

### 2.2 支持的四种运行拓扑

1. **一体化开发/边缘模式**：`uv run rebot-agent serve` —— 单进程同时运行 `RobotRuntime` + `RobotMcpServer(:8001/mcp)` + `AgentGateway` + `VoiceChannel` + 可选 React Web 控制台 (`:8000`)。
2. **完全无前端 CLI 模式**：`uv run rebot-agent run`（交互终端）或 `uv run rebot-agent cmd "看一下机械臂当前状态"`（单次执行）—— 零 FastAPI Web 后端、零浏览器依赖。
3. **进程级解耦分布式模式**：
   - 终端 1（设备侧运行时 + MCP）：`uv run rebot-agent mcp-server --port 8001`（或 `--transport stdio` 给外部 CLI 直连）
   - 终端 2（独立 Agent 网关）：`uv run rebot-agent gateway --mcp-url http://127.0.0.1:8001/mcp --mcp-token <TOKEN> --port 8002`
   - 终端 3（语音通道）：`uv run rebot-agent voice-channel --gateway-url http://127.0.0.1:8002`
   - 终端 4（命令行控制）：`uv run rebot-agent chat --gateway-url http://127.0.0.1:8002`
4. **无实机 MuJoCo B601-DM 物理仿真模式（可选 `--extra sim`，真机零依赖）**：
   - 终端 1（独立仿真进程）：`uv run --extra sim rebot-agent sim-mujoco`（提供原生 3D 窗、独立 `spawn` EGL 三路相机渲染与 `:8765` 监控页；无显示器可加 `--headless`）
   - 终端 2（主框架 + Web 控制台）：`uv run rebot-agent serve --config configs/sim_mujoco_b601_dm.yaml`（主进程零 `mujoco` 导入，复用全套实机同款 Tool / Skill / VLM 链路）

---

## 3. 六大核心运行通路

1. **三层协同双循环控制通路（Layer 0 → Layer 1 → Layer 2 → MCP）**：`Channel (Layer 0 并发 STT / 停机旁路) → AgentGateway Layer 1 主交互 Agent（轻量 Pydantic AI，只读 MCP + subagent/teach/drag 直通）→ SubagentManager 派发 Layer 2 后台单活 Subagent（当前激活 Harness，独占完整 reBot MCP 写权）→ Direct Tool Calling / Plan-and-Execute DAG → PlanValidator → TaskExecutor → MotionGuard → RobotAdapter → ObservationAdapter → PostConditionVerifier`；执行期间主 Agent 随时可响应「现在做到哪步了」、`steer` 纠偏或自动替换旧任务并停稳。
2. **Plan-and-Execute DAG 通路（多步与混合技能编排）**：`Layer 2 Subagent → MCP plan_execute(submit) 或 skill_manage(run_workflow / save_workflow) → PlanValidator(DAG判环/Schema/逐步硬件依赖+按需标定校验/$ref校验/副作用禁盲重/只读感知原生工具白名单校验) → TaskExecutor(依赖/互斥锁/黑板变量解析/原生工具安全桥接/后置核验) → 若物体位移发 task.replan_required 事件并支持 replace_remaining 乐观锁替换`。
3. **本地零 LLM 停止与安全旁路抢占通路**：语音（`openWakeWord` 开启时需先唤醒再说停机词）/CLI/Web 发出明确停止或急停指令时，Layer 0 经 `core/stop_keywords.py` 归一化拦截，绕过 LLM 直接中断前台、取消后台 Subagent（`adapter.interrupt()` + `CancellationToken`）并触发 `soft_stop`（经 `CANCELLING → wait_until_settled → 放锁`）或 `SafetySupervisor.trigger_estop()`；60Hz 独立线程检测到障碍物/碰撞/看门狗超时时直接旁路调用 `RobotAdapter.emergency_stop()`。
4. **Harness 安全热切换通路**：`Web / CLI 切换 Harness → 递增会话代次并 interrupt 旧 Harness → 按策略安全停稳或保留运行任务 → ControlLeaseManager.acquire() 推进 Epoch（立即令旧 Harness 的运动调用返回 LEASE_REVOKED）→ 持久化 data/agent_custom.yaml`。
5. **物理观测闭环、技能生态与相机标定通路**：技能回执与 `ObservationAdapter` 传感观测严格分离；`SkillManager` 统一管理内置/自定义/习得目录的 `SKILL.md` + `workflow.json` 并与 `.zip` AST 审计插件热同步；`CalibrationService` 驱动单目/双目与手眼标定并热同步至 `WorldStateStore`。
6. **技能自学习、空间地标、混合工作流编排与不限时自由拖拽通路**（详见专题文档 [docs/skill_self_learning.md](./skill_self_learning.md)）：
   - **安全切模式与看门狗保活（防掉臂）**：B601-DM 正常运动默认采用电机内部 `POS_VEL` 闭环；进入示教（`teach_skill`）或自由拖拽（`drag_mode`）前强制先折叠回 `park([0,0,0,0,0,0])`，再在 `_mode_io_lock` 总线保护下逐臂关节失能 → 切换 `MIT` → 强制重使能并校验 `status_code != 0`（各总线阶段同步刷新 `_last_telemetry_at` 防止 2.0s 看门狗误报）→ 启动 200Hz `MIT + Pinocchio g(q)` 零重力补偿；退出时先在 MIT 原地锁稳并折叠回 `park`，再原子切回使能态 `POS_VEL`。
   - **四场景技能自学习与方式 2 占位裁剪**：统一示教入口（`teach_mode="auto"`）自动分流——简单拖动编译为纯 L1 单步 `learned.replay`（`visual_alignment="off"`）；途中插入方式 2 手拖占位（`begin_tool_step ... end_tool_step`）自动裁掉占位手拖帧并编译为「分片 `learned.replay(preserve_gripper_state=True)` + 声明式 Tool」混合 DAG；显式 `teach_mode="waypoint"`（「开启打点示教」）忽略手拖废轨迹直接编译为 `arm.control(goto_landmark) + gripper.control + timing.wait + Tool` 多步 DAG；纯文本/对话可通过 `skill_manage(save_workflow)` 直接编排并自动吸收草稿地标（兼容未实装未来 Tool 的 `pending_tools` 告警与 `PlanValidator` 运行期 Fail-Closed 保护）。
   - **技能内空间地标（`<skill_dir>/landmarks.json`）与持续优化**：通过零运动工具 `landmark_manage` 随时采点并支持双点无碰撞预备位（`stage_approach`），地标严格归属到对应技能目录下（不同技能同名隔离、删技能连带清理，强制仿真/真机与 DM/RS 构型隔离）；已学技能支持 RDP+Minimum-Jerk 一键优化、免重录微调、安全单段重教与 `revisions/` 版本回滚，并兼容显式 `mark_anchor` L2 视觉锚点与 200Hz 夹爪力控档位（`soft/normal/firm` + 温度降额）。
   - **不限时自由拖拽与重物负载补偿**：`drag_mode` 无超时录制开销，支持 `payload_kg` 手动指定或 0.5s 静止自动称重（`estimate_payload_kg`），带重物进入默认保持夹爪锁定（`keep_gripper_locked=True`），松爪/开爪/退出/急停自动清零负载补偿杜绝上飘。

---

## 4. 代码模块与架构层级映射

| 架构层 | 源码目录 / 关键文件 | 核心职责 |
|---|---|---|
| 交互通道层 | `channels/{base,voice_channel,cli_channel,web_channel}.py`、`main.py` | 统一 `AgentChannelTarget`，提供无前端 CLI、独立 VoiceChannel、Web SSE 通道 |
| 可插拔 Agent 与双循环层 | `agent/{gateway,subagent,base_adapter,models,http_server}.py`、`agent/adapters/*` | `AgentGateway`、Layer 1 主交互 Agent（含 `teach_control`/`drag_mode`/`landmark_manage` 及 `<50ms` 语音快路径）、Layer 2 `SubagentManager`、热切换、`PydanticAI` / `ClaudeCode` / `Codex` / `ExternalBridge` 适配器 |
| 6 段上下文层 | `context/{builder,models,prompts,state_source}.py` | 显式组装 6 段式 `AgentContextBundle`、本地/远程 MCP 状态源、草稿地标摘要与 `MEMORY.md` 相关性记忆召回 |
| 持久化记忆层 | `memory/store.py` | 纯 Markdown `data/memory/MEMORY.md` 持久化存储、热重载、CJK+英文相关性召回、近似去重与密钥脱敏 |
| MCP 边界层 | `mcp_server/{server,auth,client}.py` | 独立 Streamable HTTP / stdio MCP 服务、Bearer 鉴权、SHA-256 Token 管理、`robot://landmarks` 资源与 `/runtime/*` 无前端控制面 |
| 统一设备运行时 | `robot_runtime/{runtime,lease,hardware_profile,landmarks}.py`、`robot_runtime/{tools,skills,teaching}/*` | 无前端 `RobotRuntime`、`ControlLeaseManager`、`HardwareProfileManager`、`SkillLandmarkManager`、`ToolRegistry`/`ToolRuntime`、`SkillManager`（含 `save_workflow`）、`TeachSessionManager`、`DemoSegmenter`、`DemoToSkillCompiler`、`SkillOptimizer`、`teach_tools`/`drag_tools`/`landmark_tools` |
| 设备视觉与伺服 | `vision/{detectors,fastsam,nanotrack,ibvs,tracking_session,kinematics,visual_anchor}.py` | YuNet/YOLO/VLM 检测、FastSAM 实例分割、NanoTrack 跟拍、可选免标定 L2 视觉锚点前景匹配与眼在手上 IBVS 伺服 |
| 规划与执行底座 | `planner/{plan_schema,reference_resolver,condition_eval,validator,planner}.py`、`executor/*` | 结构化 DAG、`save_as`+`$ref`、只读/感知原生工具安全桥接、乐观锁重规划、资源互斥锁、后置传感核验 |
| 语音、模型与技能底座 | `voice/`、`models/`、`tools/builtin/*/tool.py`、`world/`、`calibration/` | ReSpeaker 音频管线、BYOM 多厂商 LLM 路由、内置原子能力（含 `goto_landmark`、`timing.wait`、力控夹爪与分片习得回放）、`.zip` AST 审计、世界状态与相机标定 |
| 硬件抽象层 | `hardware/{base,kinematics,mock_robot,mujoco_b601,rebot_b601,ros2_bridge}.py`、`hardware/cameras/*` | `RobotAdapter` 抽象、共享 `B601Kinematics`、Mock、**MuJoCo 纯 HTTP 桥接（零 `mujoco` 导入）**、Seeed B601-DM/RS 真机驱动、**多厂商深度相机适配层 (`DepthCameraAdapter`/`DepthCameraRegistry`/`DepthCameraManager`：RealSense D405·D4xx / Orbbec / ROS 2 / MuJoCo / Mock)** |
| 可选独立仿真进程 | `sim/mujoco_server.py`、`assets/mujoco/`、`configs/sim_mujoco_b601_dm.yaml` | 仅 `--extra sim` 按需启用：500Hz C¹ 物理步进、真实 332000147 v2.0 腕部支架（34.46° 倾角）、原生 3D 窗 + 独立 `spawn` EGL 三路相机渲染与 `:8765` 监控页（主进程与真机零依赖） |
| 独立安全监督层 | `safety/{supervisor,motion_guard,watchdog,states}.py` | 60Hz 独立安全线程、同步运动门禁（含示教/拖拽阻断与夹爪安全力矩上限）、急停旁路抢占、停稳确认与人工授权复位（区分 `not_installed` 与 `offline`） |
| 可选 Web 控制台 | `api/{app,ws_hub,storage}.py`、`web/src/` | FastAPI REST/SSE/WS、SQLite WAL、8 大 Web 管理页面（含 `auto/waypoint` 示教、打点与 Tool 占位控件、技能内 `landmarks.json` 面板、混合 DAG 步骤链及轨迹优化工作台） |

---

## 5. 模块间依赖方向约束（Static Import Invariants）

1. **`safety/` 严禁导入** `models/`、`intent/`、`planner/`、`executor/`、`voice/`、`api/`、`agent/`、`channels/`、`mcp_server/`、`context/`、`robot_runtime/`、`memory/`。
2. **`hardware/` 严禁导入** `safety/`、`skills/`、`planner/`、`executor/`、`api/`、`agent/`、`mcp_server/`。
3. **`robot_runtime/` 与 `mcp_server/` 严禁导入** `api/`、`agent/`、`channels/` —— 保证设备侧运行时与 MCP Server 可完全无前端、无 Agent 独立启动。
4. **所有机械臂运动原语必须经 `SafetySupervisor.execute_guarded_motion()`**；`reset_safety` / `clear_estop_latch` 严禁注册为 Agent 可调用 MCP 工具。
5. **非 `api/` 层不得依赖 FastAPI / Web UI**；所有密钥严禁明文落盘或出现在日志/响应中。


## 能力发现与生命周期

`RobotRuntime` 先建立安全监督、硬件适配器、共享服务、执行器和注册表，再通过 `CapabilityLoader` 统一按目录名扫描 `tools/builtin/` 下受信任的 Provider（已彻底移除独立 simulation-only Tool/Skill，所有生产能力在实机与 MuJoCo 仿真间完全一致）。启用条件先于冲突检查生效；感知原语按几何原理分离（`vision_localize_rgbd` / `vision_triangulate_rgb` / `vision_localize_plane`），执行动作按任务统一为 `manipulation.grasp_object`（`grasp_object`）与 `manipulation.place_object`（`place_object`），由 `HardwareProfileManager` 按安装位/模态/标定自动门控，并在工具内部按 `camera_topology` 与 `grasp.strategy_priority` 自动路由与降级。

重复 ID 或名称会阻止启动。依赖缺失或成环时跳过受影响的 Provider 并记录原因，其他能力仍可使用。关闭时先停止任务，再按注册顺序的逆序释放 Provider 资源。状态快照、任务取消、安全停机和计划提交由运行时服务与执行器持有，公开工具可以单独移除。

技能库随后扫描 `SKILL.md`，根据工具注册、启用状态与硬件快照标记可用性。自包含 Python 技能和上传包经过 AST 审计后进入 SkillRegistry。ToolRegistry 同步其参数和公开名称，供 MCP、Agent 上下文及 Web 使用。外部数据目录不参与 Provider 发现。详见[开发指南](skill_sdk_guide.md)。

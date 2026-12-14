# ReBot Agent 系统架构设计文档

> **文档定位**：本文件为 `rebot-agent` 的系统总体架构真相源（Single Source of Truth）。多 Agent 并行开发前，请先阅读本文件以及配套文档：[代码目录划分](./directory_layout.md)、[公共数据结构定义](./data_structures.md)、[模块间接口定义](./module_interfaces.md)、[测试规范定义](./testing_standards.md)、[多 Agent 协同开发规范](./multi_agent_workflow.md)。

---

## 1. 架构目标与四大严格解耦

`rebot-agent` 是面向办公桌面场景与 **Seeed Studio reBot Arm B601（DM 达妙 24V / RS 灵足 48V，6+1 自由度）** 设计的具身智能机械臂 Agent 框架，支持无前端纯 CLI 运行、多进程拆分部署与 Web 控制台一体化运行，核心遵循四大严格解耦原则：

1. **三层协同与严格读写分离（Layer 0 / Layer 1 / Layer 2）**：
   - **Layer 0（语音实时接入与零 LLM 停机旁路）**：`HardwareAudioController` 并发完成流式 STT，在 `<1ms` 内通过 `core/stop_keywords.py` 归一化拦截明确急停/软停指令；开启 `openWakeWord` 时严格执行唤醒词门控（唤醒窗口过期后须先喊 `Hey Jarvis` 再说「停止」或新指令）；`playback_lock` 仅包裹实际播音流，彻底消除长任务阻塞语音与 ASR 超时。
   - **Layer 1（前台主交互 Agent Loop）**：固定使用进程内轻量 `PydanticAIAdapter`（快慢路由分层：默认复用 `ModelRouter` 的 `chat/intent_fast` 快路由，限制单轮 `foreground_max_steps=4`），仅持有只读状态/记忆工具（`robot_state`、`task_control`、`memory_manage`）与 `subagent_control(dispatch|status|steer|cancel)`，负责自然语言对话、实时汇报后台 Subagent 阶段进度与任务调度，**绝不直接调用机械臂物理写工具**。
   - **Layer 2（后台 Execution Subagent Loop & 可插拔 Harness）**：由 `AgentGateway.subagents`（`SubagentManager`）单活调度，直接复用当前激活的外部/内置可插拔 **Agent Harness**（`Pydantic AI`、`Claude Code`、`Codex`、`External Agent`），独占全部 Robot MCP 写工具与 `ControlLease` Epoch 围栏；支持超时/步数硬预算、`CancellationToken` 毫秒级真中断、运行中 `steer` 纠偏以及新任务自动替换并停稳（`CANCELLING → soft_stop → wait_until_settled`）。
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
        Gateway["AgentGateway (Layer 1 主交互 Agent: 轻量 Pydantic AI · 只读 + subagent_control)"]
        SubMgr["SubagentManager (Layer 2 单活调度 · 自动替换停稳 · Steering · 进度事件)"]
        CtxBuilder["ContextBuilder (6段式上下文: System / Role-Scoped Tools / Robot / World / Task+Subagent / User)"]
        Adapters["Layer 2 可插拔 Harness (独占完整 Robot MCP 写权)"]
        PAI["Pydantic AI (默认 · Responses API / ModelRouter BYOM · 真中断)"]
        CC["Claude Code CLI (空沙箱 / --tools '' / --strict-mcp-config)"]
        Codex["Codex CLI (read-only沙箱 / env注入 REBOT_MCP_TOKEN)"]
        Ext["External Agent (BYOA MCP / 可选 HTTP+SSE Bridge)"]
    end

    subgraph McpBoundary["设备侧 MCP 协议与控制面边界 (mcp_server/ · 可独立运行于 :8001/mcp 或 stdio)"]
        McpSrv["RobotMcpServer (Streamable HTTP + Bearer鉴权 + /runtime/* 无前端控制面)"]
        TokenMgr["McpTokenManager (会话临时Token + 外部SHA-256哈希Token · 零明文落盘)"]
    end

    subgraph RobotRT["统一设备运行时 RobotRuntime (robot_runtime/ · 无Web/无Agent依赖)"]
        Lease["ControlLeaseManager (独占租约 + Epoch 围栏防旧Harness越权)"]
        HwProfile["HardwareProfileManager (实际硬件外设装配/探测/能力档案 · 持久化与动态门控)"]
        ToolMgr["ToolRegistry & ToolRuntime (21+ 原生工具 + 技能自动同步 · 硬件可见性与执行门禁)"]
        SkillMgr["SkillManager (SKILL.md 渐进加载 + 传递硬件依赖计算 + workflow.json + .zip插件)"]
        Direct["Direct Tool Calling (单步工具 -> PlanValidator -> TaskExecutor)"]
        DAG["Plan-and-Execute DAG (submit_plan / save_as+$ref / replace_remaining_plan)"]
        Executor["TaskExecutor + ResourceLockManager + PostConditionVerifier"]
        World["WorldStateStore (TTL / 标定校验 / 动态桌面 / DoA绑定) & CalibrationService"]
    end

    subgraph Safety["独立安全监督层 (safety/ · 60Hz 独立高优线程 · 严禁导入上层)"]
        SafetySup["SafetySupervisor (8态安全机 / 停稳确认 / 人工授权复位)"]
        Guard["MotionGuard (工作空间 / 禁区 / 关节负载 / 标定 / 人机距离 / Layer-1门禁)"]
        Watchdog["WatchdogMonitor (心跳超时 Fail-Closed)"]
    end

    subgraph Hardware["硬件抽象层 (hardware/)"]
        Adapter["RobotAdapter (MockRobotAdapter / ReBotB601Adapter DM·RS / Ros2RobotAdapter)"]
    end

    VoiceCh <-->|"本地或 HTTP+SSE"| Gateway
    CliCh <-->|"本地或 HTTP+SSE"| Gateway
    WebCh <-->|"REST / SSE / WS"| Gateway
    VoiceCh -.->|"明确本地急停/软停直达"| SafetySup

    Gateway <--> CtxBuilder
    Gateway <-->|"subagent_control (dispatch/status/steer/cancel)"| SubMgr
    SubMgr <-->|"Layer 2 后台单活执行"| Adapters
    Gateway -.->|"仅只读 MCP 工具 (robot_state/task_control/memory_manage)"| McpSrv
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
    ToolMgr --> SkillMgr
    ToolMgr --> Direct
    ToolMgr --> DAG
    Direct --> Executor
    DAG --> Executor
    Executor --> World
    Executor -->|"所有运动必经同步门禁"| Guard
    Guard --> Adapter
    SafetySup --> Watchdog
    SafetySup --> Guard
    SafetySup -.->|"最高优旁路急停"| Adapter
    SafetySup -.->|"同步抢占中止任务"| Executor
```

### 2.2 支持的三种运行拓扑

1. **一体化开发/边缘模式**：`uv run rebot-agent serve` —— 单进程同时运行 `RobotRuntime` + `RobotMcpServer(:8001/mcp)` + `AgentGateway` + `VoiceChannel` + 可选 React Web 控制台 (`:8000`)。
2. **完全无前端 CLI 模式**：`uv run rebot-agent run`（交互终端）或 `uv run rebot-agent cmd "看一下机械臂当前状态"`（单次执行）—— 零 FastAPI Web 后端、零浏览器依赖。
3. **进程级解耦分布式模式**：
   - 终端 1（设备侧运行时 + MCP）：`uv run rebot-agent mcp-server --port 8001`（或 `--transport stdio` 给外部 CLI 直连）
   - 终端 2（独立 Agent 网关）：`uv run rebot-agent gateway --mcp-url http://127.0.0.1:8001/mcp --mcp-token <TOKEN> --port 8002`
   - 终端 3（语音通道）：`uv run rebot-agent voice-channel --gateway-url http://127.0.0.1:8002`
   - 终端 4（命令行控制）：`uv run rebot-agent chat --gateway-url http://127.0.0.1:8002`

---

## 3. 五大核心运行通路

1. **三层协同双循环控制通路（Layer 0 → Layer 1 → Layer 2 → MCP）**：`Channel (Layer 0 并发 STT / 停机旁路) → AgentGateway Layer 1 主交互 Agent（轻量 Pydantic AI，只读 MCP + subagent_control）→ SubagentManager 派发 Layer 2 后台单活 Subagent（当前激活 Harness，独占完整 Robot MCP 写权）→ Direct Tool Calling / Plan-and-Execute DAG → PlanValidator → TaskExecutor → MotionGuard → RobotAdapter → ObservationAdapter → PostConditionVerifier`；执行期间主 Agent 随时可响应「现在做到哪步了」、`steer` 纠偏或自动替换旧任务并停稳。
2. **Plan-and-Execute DAG 通路（多步编排）**：`Layer 2 Subagent → MCP plan_execute(submit) (或 skill_manage run_workflow) → PlanValidator(DAG判环/Schema/逐步硬件依赖+按需标定校验/$ref校验/副作用禁盲重) → TaskExecutor(依赖/互斥锁/黑板变量解析/后置核验) → 若物体位移发 task.replan_required 事件并支持 replace_remaining 乐观锁替换`。
3. **本地零 LLM 停止与安全旁路抢占通路**：语音（`openWakeWord` 开启时需先唤醒再说停机词）/CLI/Web 发出明确停止或急停指令时，Layer 0 经 `core/stop_keywords.py` 归一化拦截，绕过 LLM 直接中断前台、取消后台 Subagent（`adapter.interrupt()` + `CancellationToken`）并触发 `soft_stop`（经 `CANCELLING → wait_until_settled → 放锁`）或 `SafetySupervisor.trigger_estop()`；60Hz 独立线程检测到障碍物/碰撞/看门狗超时时直接旁路调用 `RobotAdapter.emergency_stop()`。
4. **Harness 安全热切换通路**：`Web / CLI 切换 Harness → 递增会话代次并 interrupt 旧 Harness → 按策略安全停稳或保留运行任务 → ControlLeaseManager.acquire() 推进 Epoch（立即令旧 Harness 的运动调用返回 LEASE_REVOKED）→ 持久化 data/agent_custom.yaml`。
5. **物理观测闭环、技能生态与相机标定通路**：技能回执与 `ObservationAdapter` 传感观测严格分离；`SkillManager` 统一管理内置/自定义/习得目录的 `SKILL.md` + `workflow.json` 并与 `.zip` AST 审计插件热同步；`CalibrationService` 驱动单目/双目与手眼标定并热同步至 `WorldStateStore`。

---

## 4. 代码模块与架构层级映射

| 架构层 | 源码目录 / 关键文件 | 核心职责 |
|---|---|---|
| 交互通道层 | `channels/{base,voice_channel,cli_channel,web_channel}.py`、`main.py` | 统一 `AgentChannelTarget`，提供无前端 CLI、独立 VoiceChannel、Web SSE 通道 |
| 可插拔 Agent 与双循环层 | `agent/{gateway,subagent,base_adapter,models,http_server}.py`、`agent/adapters/*` | `AgentGateway`、Layer 1 主交互 Agent、Layer 2 `SubagentManager`、热切换、`PydanticAI`（含 OpenAI Responses API & 真中断）/ `ClaudeCode` / `Codex` / `ExternalBridge` 适配器 |
| 6 段上下文层 | `context/{builder,models,prompts,state_source}.py` | 显式组装 6 段式 `AgentContextBundle`、本地/远程 MCP 状态源与 `MEMORY.md` 相关性记忆召回 |
| 持久化记忆层 | `memory/store.py` | 纯 Markdown `data/memory/MEMORY.md` 持久化存储、热重载、CJK+英文相关性召回、近似去重与密钥脱敏 |
| MCP 边界层 | `mcp_server/{server,auth,client}.py` | 独立 Streamable HTTP / stdio MCP 服务、Bearer 鉴权、SHA-256 Token 管理与 `/runtime/*` 控制面 |
| 统一设备运行时 | `robot_runtime/{runtime,lease,hardware_profile}.py`、`robot_runtime/{tools,skills}/*` | 无前端 `RobotRuntime`、`ControlLeaseManager`、`HardwareProfileManager`、`ToolRegistry`/`ToolRuntime`、`SkillManager` |
| 规划与执行底座 | `planner/{plan_schema,reference_resolver,condition_eval,validator,planner}.py`、`executor/*` | 结构化 DAG、`save_as`+`$ref`、乐观锁重规划、资源互斥锁、后置传感核验 |
| 语音、模型与生态 | `voice/`、`models/`、`skills/`、`world/`、`calibration/` | ReSpeaker 音频管线、BYOM 多厂商 LLM 路由（供 Pydantic AI 与视觉 VLM 复用）、Skill SDK & `.zip` 审计、世界状态与相机标定 |
| 独立安全监督层 | `safety/{supervisor,motion_guard,watchdog,states}.py` | 60Hz 独立安全线程、同步运动门禁、急停旁路抢占、停稳确认与人工授权复位（区分 `not_installed` 与 `offline`） |
| 可选 Web 控制台 | `api/{app,ws_hub,storage}.py`、`web/src/` | FastAPI REST/SSE/WS、SQLite WAL、8 大 Web 管理页面（模型池收敛至「Agent 与 MCP」子页，概览内置硬件装配档案面板） |

---

## 5. 模块间依赖方向约束（Static Import Invariants）

1. **`safety/` 严禁导入** `models/`、`intent/`、`planner/`、`executor/`、`voice/`、`api/`、`agent/`、`channels/`、`mcp_server/`、`context/`、`robot_runtime/`、`memory/`。
2. **`hardware/` 严禁导入** `safety/`、`skills/`、`planner/`、`executor/`、`api/`、`agent/`、`mcp_server/`。
3. **`robot_runtime/` 与 `mcp_server/` 严禁导入** `api/`、`agent/`、`channels/` —— 保证设备侧运行时与 MCP Server 可完全无前端、无 Agent 独立启动。
4. **所有机械臂运动原语必须经 `SafetySupervisor.execute_guarded_motion()`**；`reset_safety` / `clear_estop_latch` 严禁注册为 Agent 可调用 MCP 工具。
5. **非 `api/` 层不得依赖 FastAPI / Web UI**；所有密钥严禁明文落盘或出现在日志/响应中。

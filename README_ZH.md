<div align="center">

# ReBot Agent

**面向 Seeed Studio reBot Arm B601（DM 达妙 / RS 灵足，6+1 自由度）的具身智能机械臂 Agent 框架**

[English](./README.md) | **简体中文**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](#环境要求与安装)
[![MCP Streamable HTTP & stdio](https://img.shields.io/badge/Protocol-MCP%20HTTP%20%26%20stdio-0284C7)](#整体软件架构)
[![Pydantic AI | Claude Code | Codex](https://img.shields.io/badge/Harnesses-Pydantic%20AI%20%7C%20Claude%20Code%20%7C%20Codex-2563EB)](#核心特性)
[![Safety 60Hz Isolated](https://img.shields.io/badge/Safety-60Hz%20独立安全监督-DC2626)](#不可违背的安全红线)

</div>

面向办公桌面场景与 **Seeed Studio reBot Arm B601** 设计的模块化、工程落地级具身智能机械臂 Agent 框架，围绕**外部可插拔 Agent Harness**、标准化 **reBot MCP Server** 边界、**动态硬件能力门控**、**双模控制（Direct Tool Calling + 确定性 Plan-and-Execute DAG）**、**解耦多通道交互（Voice / 无前端 CLI / 可选 Web 控制台）**与**独立 60Hz 安全监督**构建。

> [!IMPORTANT]
> **默认仿真运行与实机物理安全边界**  
> 当前默认运行在 **桌面仿真模式（`SIMULATION`）**，所有机械臂、摄像头、避障与急停能力通过 `MockRobotAdapter` 与标准接口隔离。仿真测试或基准通过**不代表**真实机械臂已满足物理安全认证或已完成真实标定；接入真实 B601 硬件前请务必完成 [docs/real_hardware_integration.md](./docs/real_hardware_integration.md) 中的 Layer-1 物理急停与机械限位人工核验。

---

## 整体软件架构

![ReBot Agent 整体软件架构模块框图](./docs/assets/architecture_zh.svg)

> 交互式中英双语缩放浏览页：[docs/architecture_diagram.html](./docs/architecture_diagram.html) · 完整架构设计文档：[docs/architecture.md](./docs/architecture.md)

### 四大严格解耦原则

1. **外部可插拔 Agent Harness 与设备执行解耦（MCP 通信边界）**：不再维护封闭自研主循环，默认内置 **Pydantic AI**（复用模型池 BYOM 路由），支持在 CLI 或 Web 中热切换至 **Claude Code CLI**、**Codex CLI** 或 **外部 MCP 客户端（BYOA / Bridge）**；所有 Agent 统一经独立 **reBot MCP Server**（`Streamable HTTP` 与 `stdio`）调用受控工具，并由 `ControlLeaseManager` Epoch 围栏仲裁控制权。
2. **多交互通道与核心运行时解耦（支持完全无前端运行）**：`VoiceChannel`（ReSpeaker DoA / openWakeWord / VAD / 流式 STT & TTS / 随时打断）、`CliChannel`（`rebot-agent run` / `chat` / `cmd`）与可选 React `WebConsole` 均通过统一 `AgentChannelTarget`（本地直连或远程 HTTP+SSE）接入 `AgentGateway`，零浏览器依赖即可跑通全套系统。
3. **显式 6 段式 Context Builder + 双模设备运行时**：每轮交互显式装配 **System Prompt · Tool Definitions · Robot State（含实时硬件档案）· World State · Task Context · User Instruction** 六段上下文。设备侧 `RobotRuntime` 同时支持 **Direct Tool Calling（直接工具调用）** 与 **Plan-and-Execute（确定性 DAG 编排）**，共用同一套 `HardwareProfileManager`、`PlanValidator`、`ResourceLockManager`、`MotionGuard`、`ObservationAdapter` 与 `PostConditionVerifier`。
4. **独立 60Hz 安全监督最高优先级解耦**：`safety/` 运行于独立高优线程且**严禁导入任何上层包**，强制所有运动原语经同步 `MotionGuard` 门禁，紧急情况直接旁路 Agent/MCP/任务队列调用 `RobotAdapter.emergency_stop()`，运动中取消必经停稳确认，且 `reset_safety` 严禁暴露给任何 Agent/MCP 工具。

---

## 核心特性

- **可插拔外部 Agent Harness 与安全 5 步热切换**：支持在 `pydantic_ai`（默认）、`claude_code`（空沙箱、`--tools ""`、`--strict-mcp-config`）、`codex`（只读沙箱、`REBOT_MCP_TOKEN` 环境变量注入）与 `external_mcp`（BYOA / HTTP+SSE Bridge）之间热切换，并预留未来本地离线 LLM Harness 槽位。切换时自动递增 `ControlLease` Epoch，令旧 Harness 后续运动调用立即返回 `LEASE_REVOKED`。
- **动态硬件装配与能力感知门控（`HardwareProfileManager`）**：适配带/不带摄像头、夹爪、ReSpeaker 麦阵、避障传感器、力控传感器或自定义末端（如真空吸盘 `suction_cup`）等不同硬件搭配：
  - **无摄像头不误报故障**：`SafetySupervisor` 严格区分 `not_installed` 与 `offline`，未装摄像头或未装避障的机械臂稳定保持 `SAFE_IDLE`。
  - **MCP 动态工具裁剪（`hide_not_installed`）**：依赖未装配外设的工具会从 MCP `list_tools()` 动态隐藏；已装配但离线/未标定工具保持可见并附加 `[当前不可用: ...]` 提示，强行调用返回结构化 `HARDWARE_UNAVAILABLE`。
  - **DAG 按需标定与逐步校验**：`PlanValidator` 按步骤校验硬件需求且仅对视觉依赖步骤强校验 `camera_calibrated`，无摄像头/未标定机械臂仍可顺畅执行 `arm.home`、`arm.move_to_pose`、`emotion.express` 等纯运动 DAG。
  - **全链路实时发现与热持久化**：通过 `get_hardware_profile` 工具、MCP 资源 `robot://hardware`、`/api/v1/hardware/*`、CLI `/hardware` 统一管理，配置热持久化至 `data/hardware_profile_custom.yaml`。
- **双模控制（Direct Tool Calling + 确定性 DAG Plan-and-Execute）**：单步原子调用与多步 DAG（`submit_plan` / `run_skill_workflow`，支持 `$ref` / `$steps.<id>.output.<k>`、环路静态检查、`PHYSICAL_STATE_CHANGE` 禁盲重、资源互斥锁、乐观锁部分重规划 `replace_remaining_plan` 及 `SkillReceipt`/`ObservationAdapter` 分离后置核验）全部共用同一条安全执行链路。
- **显式 6 段式 Context Builder 与 `MEMORY.md` 持久化记忆**：按轮装配带 Token 预算估算的 6 段上下文（`LocalRobotStateSource` 与远程 `McpRobotStateSource` 快照完全等价），并从人类可直接编辑热重载的 `data/memory/MEMORY.md` 中按中英文相关性自动召回用户偏好、物体习惯与操作教训（通过 `read_memory` / `save_memory` / `delete_memory` MCP 工具与 `robot://memory` 跨 Pydantic AI / Claude Code / Codex / BYOA 共享，内置近似去重与密钥脱敏，绝不替代实时传感坐标）。
- **独立 Voice Channel 与 ReSpeaker 硬件音频管线**：支持 ReSpeaker XVF3800 USB 声源定位（DoA）、本地 `openWakeWord` ONNX 唤醒词、VAD、流式 STT/TTS（OpenAI 兼容 / 火山引擎豆包语音 / Edge TTS / Mock）、播报打断（Barge-in）及本地零 LLM 停止/急停直达旁路。
- **技能自学习、技能内空间地标、混合工作流编排与 200Hz 夹爪力控**（详见 [docs/skill_self_learning.md](./docs/skill_self_learning.md)）：
  - **四场景统一自学习与方式 2 占位自动裁剪（`teach_skill` + `landmark_manage` + `skill_manage`）**：默认 `teach_mode="auto"` 统一入口——简单拖动自动编译为纯 L1 单步回放（`visual_alignment="off"`）；途中说出「准备调用某 Tool … 夹好了继续」自动裁剪占位手拖帧并编译为「分片 `learned.replay` + Tool」混合 DAG；显式「开启打点示教」（`teach_mode="waypoint"`）零废轨迹直接编译为 `goto_landmark + gripper + wait_for + Tool` 多步 DAG；亦支持对话直接 `save_workflow` 编排并兼容未实装未来 Tool（`pending_tools` 提示 + `PlanValidator` 运行期 Fail-Closed 保护）。
  - **技能内 6-DoF 空间地标（`<skill_dir>/landmarks.json`）与持续优化**：零运动随时采点，地标随技能独立隔离存储（不同技能同名互不冲突、删技能连带清理），支持 `stage_approach` 双点无碰撞进出（防撞咖啡机顶盖/按钮面板）与仿真/真机及 DM/RS 严格隔离；已学技能支持一键 RDP+Minimum-Jerk 轨迹净化、免重录微调、安全局部单段重教与 `revisions/` 版本回滚。
  - **B601-DM 防掉臂混合控、不限时重物拖拽与 200Hz 夹爪力控**：正常自主运动默认 `POS_VEL`；进出示教/拖拽强制先回 `park` 再原子切 `POS_VEL ↔ MIT + Pinocchio g(q)` 并保活 2.0s 看门狗；不限时 `drag_mode` 支持手动 `payload_kg` 或 0.5s 静止自动称重，松爪自动清零防上飘；`gripper_control` 支持 `soft/normal/firm` 三档力控（硬上限 `2.20 Nm`）与温升线性降额保护。
- **渐进式技能库与 AST 安全审计 `.zip` 插件生态**：统一管理 `SKILL.md` + 声明式 `workflow.json`（自动传递推导所需硬件）与 `.zip` 动态技能插件（Zip-Slip 检查、AST 静态安全审计、SHA-256 远端 Skill Hub 安装发布、热覆盖恢复）及 AI 技能开发 Skill（`.agents/skills/develop-rebot-skill/SKILL.md`）。
- **可选 8 页面 React Web 控制台与单/双目相机标定**：
  1. **系统概览**：2D 等比例交互桌面态势图 + **实际硬件装配与能力档案**交互面板（外设开关、USB 探测、增删自定义外设）
  2. **Agent 与 MCP**：聚合为 4 个清晰子标签——**Agent 引擎（Harness 切换）** · **模型池（Pydantic AI / 视觉 VLM，带活跃 Harness 作用范围横幅）** · **MCP Token 签发与 6 段 Context 实时预览** · **持久化记忆（`MEMORY.md` 条目检索与源码直编）**
  3. **语音服务**：ReSpeaker DoA、openWakeWord 唤醒词、STT/TTS 厂商预设与收音测试
  4. **工具与技能**：原子工具（含 `hw:<cap>` 硬件依赖与 `缺硬件 · MCP已隐藏` 徽章）· `SKILL.md` 知识技能 · `.zip` 动态插件
  5. **相机标定**：单/双目 USB 实时预览、机械臂自动多角度采集、ChArUco 内参/双目/手眼标定与验证落盘
  6. **任务管理**：DAG 步骤进度、暂停/取消/高风险确认
  7. **交互调试**：SSE 流式回复、实时 Tool Call 卡片与控制模式徽章
  8. **安全与日志**：8 态安全监控、软件急停/人工授权复位与脱敏结构化日志

---

## 环境要求与安装

- **Python** `>= 3.11` 与 [`uv`](https://docs.astral.sh/uv/)
- **Node.js** `>= 20` 与 `pnpm` *（可选——仅在需要构建或开发 Web 前端时安装）*

```bash
# 1. 安装 Python 后端与测试依赖
uv sync --locked --extra dev
# 其他边缘设备仅部署运行环境时使用（已含 SOCKS 代理支持）：
# uv sync --locked

# 2. 复制环境变量模板（可选：默认模拟模式无需任何 API Key 即可完整运行）
cp .env.example .env

# 3. （可选）构建 Web 管理前端（构建产物由 FastAPI 单进程自动托管）
cd web && pnpm install && pnpm build && cd ..
```

---

## 快速启动（三种运行拓扑）

### 方式 A：一体化启动（含可选 Web 管理控制台）

```bash
uv run rebot-agent serve --config configs/default.yaml
```

- **Web 控制台**：`http://localhost:8000`（全部 8 个管理与调试页面）
- **交互式 API 文档（Swagger）**：`http://localhost:8000/docs`
- **独立 reBot MCP Server**：`http://127.0.0.1:8001/mcp`

> 前端热更新开发模式：终端 1 启动 `uv run rebot-agent serve`，终端 2 执行 `cd web && pnpm dev` 并访问 `http://localhost:5173`。

### 方式 B：纯无前端 CLI 运行（零 Web 后端 / 零浏览器依赖）

```bash
# 一键启动交互式无前端终端（内置命令：/hardware /memory /harness /context /state /tools /skills /tasks /stop /estop）
uv run rebot-agent run

# 单次命令行控制（支持 --json 输出结构化结果）
uv run rebot-agent cmd "看一下当前机械臂状态和硬件装配情况" --json
```

在无前端 REPL 中可直接动态演练外设装卸与能力门控：

```text
You> /hardware                   # 查看已装配外设、可用能力与受限工具
You> /hardware disable camera    # 切换为无摄像头配置（视觉工具立即从 MCP 隐藏）
You> /hardware probe             # 主动探测本机 USB 摄像头与 ReSpeaker XVF3800
You> /hardware enable camera     # 重新启用摄像头
You> /hardware reset             # 恢复 configs/default.yaml 默认硬件配置
```

### 方式 C：多进程完全解耦部署

可将设备运行时、Agent 网关、语音通道与 CLI 拆分为独立进程（或分布部署于边缘端与主机端）：

```bash
# 终端 1 — 设备侧 reBot Runtime + 安全监督 + 独立 reBot MCP Server
uv run rebot-agent mcp-server --port 8001
# （亦支持 `--transport stdio` 直接对接外部 CLI MCP 客户端）

# 终端 2 — 独立 Agent Gateway + 6 段式 Context Builder
uv run rebot-agent gateway \
  --mcp-url http://127.0.0.1:8001/mcp \
  --mcp-token <终端1输出的Token> \
  --port 8002

# 终端 3 — 独立 Voice Channel（ReSpeaker 对接本机或外部 Agent）
uv run rebot-agent voice-channel --agent-url http://127.0.0.1:8002

# 终端 4 — 远程无前端 CLI 客户端
uv run rebot-agent chat --gateway-url http://127.0.0.1:8002
```

### 方式 D：无实机 MuJoCo B601-DM 物理仿真调试（可选 `--extra sim`，真机部署零依赖）

当本机没有真实 B601 机械臂与 USB 摄像头时，可将 MuJoCo 作为**独立仿真进程**启动，通过 Web 控制台（`:8000`）、VLM 与全套实机同款 Tool/Skill 进行端到端测试；部署到真机时无需安装 `mujoco`。

```bash
# 终端 1 — 安装并启动独立 MuJoCo B601-DM 3D 物理仿真窗口 + 多相机监控页 (http://127.0.0.1:8765)
uv run --extra sim rebot-agent sim-mujoco
# 无显示器服务器可加 --headless（仅 EGL 离屏渲染 + 浏览器监控页）：
# uv run --extra sim rebot-agent sim-mujoco --headless

# 终端 2 — 启动完整 ReBot Agent 框架 + Web 控制台 (http://localhost:8000，主进程零 mujoco 依赖)
uv run rebot-agent serve --config configs/sim_mujoco_b601_dm.yaml
```

### 常见问题：清理占用串口 / 端口的残留 `rebot-agent` 旧进程

如果之前用 `Ctrl+Z` 挂起（而非 `Ctrl+C` 正常退出）了 `rebot-agent`，残留的挂起进程（状态为 `T`/`Tl`）会继续占住旧的 `/dev/ttyACM*` 串口句柄或 `8000`/`8001` 端口，导致设备号漂移（如 `/dev/ttyACM0` → `/dev/ttyACM2`）或重连机械臂通信失败。

```bash
# 1. 查看全部 rebot-agent 进程（重点留意状态为 T/Tl 的挂起进程）及串口占用
ps -eo pid,stat,etime,args | grep "[r]ebot-agent"
lsof /dev/ttyACM* /dev/ttyUSB* 2>/dev/null

# 2. 优先向正常运行的实例发送 Ctrl+C 信号优雅退出（实机会先平滑回停靠位再断力矩）
pkill -INT -f "[r]ebot-agent"

# 3. 仅强杀被 Ctrl+Z 挂起（状态 T）的残留旧进程，不影响当前正常运行的实例
ps -eo pid,stat,args | awk '$2 ~ /^T/ && /[r]ebot-agent/ {print $1}' | xargs -r kill -9

# 4. 或手动按 PID 强杀指定旧进程 / 清理全部 rebot-agent 进程
#    （实机安全提示：确认机械臂已处于安全停靠位、未悬空后再执行 kill -9）
kill -9 <PID1> <PID2> ...
# pkill -9 -f "[r]ebot-agent"
```

---

## 配置模板说明

| 配置文件 | 说明 |
|---|---|
| `configs/default.yaml` | 默认轻量模拟配置（开箱即用、无需 API Key，含 `hardware.peripherals` 与 `mcp.tool_visibility_policy: hide_not_installed`） |
| `configs/sim_mujoco_b601_dm.yaml` | **MuJoCo B601-DM 物理仿真统一配置**（对接 `rebot-agent sim-mujoco` HTTP 桥接，主进程零 `mujoco` 依赖；启动后在 Web「设备硬件」动态切换任意仿真摄像头拓扑） |
| `configs/workspace_desk.yaml` | 办公桌面物理尺寸、安全工作空间、禁区与互不重叠功能分区 |
| `configs/hardware_b601_dm.yaml` | **Seeed reBot Arm B601-DM 实机统一配置**（24V 达妙电机，1.5kg 额定负载）；启动后在 Web 控制台「设备硬件」动态选择摄像头拓扑（单腕部 RGB / 双 RGB / 腕部 D405 / 全局深度 / 双深度 / 无摄像头），自动持久化至 `data/hardware_profile_custom.yaml` |
| `configs/hardware_b601_rs.yaml` | **Seeed reBot Arm B601-RS 实机统一配置**（48V 灵足电机，2.5kg 额定负载；摄像头拓扑同样在 Web「设备硬件」动态配置） |

运行时用户覆盖（`data/hardware_profile_custom.yaml`、`data/agent_custom.yaml`、`data/models_custom.yaml`、`data/voice_custom.yaml`、`data/workspace_desk_custom.yaml`）自动持久化至 `data/` 目录；API Key 仅存于 Fernet 加密 `SecretStore`，外部 MCP Token 仅落盘 SHA-256 哈希，零明文泄露。

---

## 自动化测试、静态检查与性能基线

```bash
# Python 静态代码检查
uv run ruff check src tests scripts examples

# 全量自动化测试（单元 + 集成 + 2A/S1–S9 场景 + 动态硬件门控 + 技能模板）
uv run pytest tests -v

# 采集 10 项单调时钟核心性能指标基线（输出 data/benchmark_report.json）
uv run python scripts/run_benchmarks.py

# 端到端交互式模拟 Demo
uv run python scripts/run_mock_demo.py

# Web 前端类型检查与生产构建
cd web && pnpm typecheck && pnpm build
```

---

## 不可违背的安全红线

1. **安全层严格隔离**：`src/rebot_agent/safety/` 严禁导入 `models/`、`intent/`、`planner/`、`executor/`、`voice/`、`api/`、`agent/`、`channels/`、`mcp_server/`、`context/`、`robot_runtime/`。
2. **运动必经同步门禁**：所有机械臂运动原语必须经 `SafetySupervisor.execute_guarded_motion()`；`reset_safety` 严禁暴露给任何 Agent/MCP。
3. **非幂等禁盲重 & 回执观测分离**：`PHYSICAL_STATE_CHANGE` 技能绝不盲目重试；`SkillReceipt` 绝不替代 `ObservationAdapter` 动作后新传感观测。
4. **运动中取消必经停稳确认**：`CANCELLING → block_motion → soft_stop → wait_until_settled → 放锁`（超时升级进 `FAULT_STOP`）。
5. **敏感凭据零明文泄露**：API Key 仅存加密 `SecretStore`，MCP 外部 Token 仅落盘 SHA-256 哈希，日志全局自动脱敏。

---

## 目录速览与工程文档索引

```text
vibe_rebot/
├── README.md / README_ZH.md     # 双语项目总览（英文主文档 / 中文文档）
├── AGENTS.md                    # AI Coding Agent 开发入口与 8 条硬红线
├── configs/                     # 出厂 YAML 配置模板（default、B601-DM/RS、MuJoCo、桌面）
├── skills/builtin/              # 内置渐进式 SKILL.md 文档与 workflow.json 声明式工作流
├── src/rebot_agent/
│   ├── agent/                   # AgentGateway、独立 :8002 服务、Pydantic AI / Claude Code / Codex / 外部适配器
│   ├── channels/                # 解耦 VoiceChannel、CliChannel、WebChannel
│   ├── context/                 # 显式 6 段式 ContextBuilder 与本地/MCP 状态源
│   ├── memory/                  # 人类可直接编辑的 MEMORY.md 持久化记忆库（热重载、中英混合召回、密钥脱敏）
│   ├── mcp_server/              # 独立 RobotMcpServer（:8001/mcp 与 stdio）、SHA-256 鉴权、RobotMcpClient
│   ├── robot_runtime/           # 无前端 RobotRuntime、ControlLease、HardwareProfileManager、工具与技能管理
│   ├── safety/                  # 独立 60Hz SafetySupervisor、MotionGuard、WatchdogMonitor
│   ├── planner/ & executor/     # 确定性 DAG 校验器（$ref、硬件/按需标定门控）与 TaskExecutor
│   ├── hardware/ & calibration/ # Mock / Seeed B601 / ROS 2 适配器与单/双目 ChArUco 手眼标定
│   ├── voice/ & models/ & api/  # ReSpeaker 音频管线、BYOM 模型路由（Pydantic AI / VLM）、可选 FastAPI
├── web/                         # 可选 8 页面 React + TypeScript + Vite 控制台
├── tests/                       # 单元、集成、无前端 MCP、硬件能力门控与 2A/S1–S9 场景测试
└── docs/                        # 工程规范文档与双语矢量架构图
```

### 工程文档索引（含多 Agent 协同开发规范）

- [AI Agent 开发入口指引 (AGENTS.md)](./AGENTS.md)
- [系统架构设计文档](./docs/architecture.md) · [交互式双语架构框图](./docs/architecture_diagram.html)
- [技能自学习系统指南（框架 · 原理 · 使用）](./docs/skill_self_learning.md)
- [代码目录划分与多 Agent 模块归属](./docs/directory_layout.md)
- [公共数据结构定义规范](./docs/data_structures.md)
- [模块间接口定义与调用契约](./docs/module_interfaces.md)
- [REST / SSE / WebSocket / MCP API 接口文档](./docs/api.md)
- [测试规范与质量门禁定义](./docs/testing_standards.md)
- [多 Agent 协同开发规范](./docs/multi_agent_workflow.md)
- [技能插件开发与动态安装指南 (Skill SDK)](./docs/skill_sdk_guide.md) · [AI 编程 Agent 技能开发指南 (SKILL.md)](./.agents/skills/develop-rebot-skill/SKILL.md)
- [远端技能服务器协议规范 (Skill Hub Protocol)](./docs/skill_registry_protocol.md)
- [模型 Provider 开发指南](./docs/model_provider_guide.md)
- [真实机械臂接入与安全验证指南](./docs/real_hardware_integration.md)
- [摄像头拓扑组合、能力边界与 3D 测高原理指南](./docs/camera_topologies.md)
- [已知限制与后续演进计划](./docs/limitations_and_roadmap.md)


## 新增能力

内置 Tool 通过命令创建独立目录，增删后重启。知识或工作流技能在 `skills/builtin/<slug>/SKILL.md` 中声明 `required_tools`。外部插件审计和热安装见[开发指南](docs/skill_sdk_guide.md)。

```bash
uv run rebot-agent tool init my_tool
uv run rebot-agent skill init community.my_skill
uv run rebot-agent skill validate my_skills/community_my_skill
uv run rebot-agent skill pack my_skills/community_my_skill
```

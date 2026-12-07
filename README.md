# ReBot Agent — Seeed reBot Arm 具身智能机械臂 Agent 框架

面向办公桌面场景与 **Seeed Studio reBot Arm B601（DM 达妙电机 / RS 灵足电机，6+1 自由度）** 的模块化、可扩展、工程落地级具身智能机械臂 Agent 框架。

> [!IMPORTANT]
> 当前默认运行在 **桌面仿真模式（`SIMULATION`）**，所有机械臂、深度相机、避障与急停能力通过 `MockRobotAdapter` 与标准接口隔离。模拟验证通过不代表真实机械臂已满足物理安全认证；接入真实 B601 硬件前请务必阅读 [docs/real_hardware_integration.md](./docs/real_hardware_integration.md)。

## 核心特性

- **双轨低延迟意图理解**：规则 + 本地 SLM 快速路径（Fast Path 单步计划同样经过静态 `PlanValidator`）+ 远端/本地大模型复杂规划；支持多轮上下文、歧义追问与运行期并发中断。
- **本地小模型与远端大模型协同**：统一 `ModelProvider`（OpenAI Compatible / Mock）与 `ModelRouter`，内置超时重试、熔断器、降级链与断网离线运行。
- **结构化 DAG 规划 + 确定性执行引擎**：规划与执行彻底解耦；内置硬件资源互斥锁、非幂等物理副作用禁盲重（`PHYSICAL_STATE_CHANGE`）、**技能回执与传感观测严格分离**、标定版本校验、动态重规划及**运动中取消停稳确认（Settling Confirmation）**。
- **独立高优先级安全监督器（`SafetySupervisor`）**：独立线程持续监控（目标 50–100Hz），同步运动门禁 `MotionGuard`、看门狗、障碍物预警/停机、碰撞检测、急停原子锁存与人工授权复位。
- **标准化 Skill SDK 与灵活技能包生态**：支持进程内插件、`.zip` 技能包**热安装/卸载/覆盖内置**、远端技能服务器（Skill Hub）SHA-256 校验安装与发布、AST 静态安全审计、HTTP-RPC 桥接、只读信息类 MCP 桥接及面向 AI Agent 的开发 Skill（`.agents/skills/develop-rebot-skill/SKILL.md`）。
- **全功能 Web 管理与调试平台**：8 大页面（系统概览含 2D 办公桌面态势图与标定状态、模型管理、语音服务、技能管理、**相机标定（USB 双目实时预览 + 机械臂自动多角度稳定采集 + 单目/双目/手眼标定 + 验证落盘）**、任务管理 DAG 视图、交互调试、安全与日志），API Key 后端 Fernet 加密脱敏存储，支持 FastAPI 单进程静态托管（兼容 PC 与 RK3588）。

## 环境要求与安装

- Python `>= 3.11` 与 `uv`
- Node.js `>= 20` 与 `pnpm`（如需开发或重新构建 Web 前端）

```bash
# 1. 安装 Python 后端与测试依赖
uv sync --locked --extra dev
# 其他设备仅部署运行环境时使用 uv sync --locked（包含 SOCKS 代理支持）

# 2. 复制环境变量模板（可选：默认模拟模式无需外部 API Key 即可完整运行）
cp .env.example .env

# 3. 构建 Web 管理前端（构建产物将由 FastAPI 自动托管）
cd web && pnpm install && pnpm build && cd ..
```

## 快速启动

### 1. 启动后端服务与 Web 管理控制台

```bash
uv run rebot-agent serve --config configs/default.yaml
```

打开浏览器访问 `http://localhost:8000` 即可使用全部 7 个管理与调试页面；API 文档位于 `http://localhost:8000/docs`。

> 开发前端热更新模式：在一个终端启动后端 `uv run rebot-agent serve`，另一个终端执行 `cd web && pnpm dev` 并访问 `http://localhost:5173`。

### 2. 运行端到端交互式模拟 Demo

```bash
uv run python scripts/run_mock_demo.py
```

### 3. 运行全套自动化测试与 10 项指标基准压测

```bash
# 全量单元测试 + API/WS 集成测试 + 2A 验收 + 9 大业务与故障场景测试
uv run pytest tests/unit tests/integration tests/scenarios -v

# 采集单调时钟 10 项核心指标基线并输出 data/benchmark_report.json
uv run python scripts/run_benchmarks.py
```

## 配置模板说明

- `configs/default.yaml`：默认桌面仿真配置（开箱即用，无需 API Key）
- `configs/workspace_desk.yaml`：办公桌面安全工作空间、禁区与互不重叠功能分区
- `configs/hardware_b601_dm.yaml`：Seeed reBot Arm B601-DM（24V 达妙电机，1.5kg 标称负载）
- `configs/hardware_b601_rs.yaml`：Seeed reBot Arm B601-RS（48V 灵足电机，2.5kg 标称负载）
- `configs/rk3588_edge.yaml`：RK3588 + 算力棒边缘低资源配置

## 工程文档索引（含多 Agent 协同开发规范）

- [AI Agent 开发入口指引 (AGENTS.md)](./AGENTS.md)
- [系统架构设计文档](./docs/architecture.md)
- [代码目录划分与多 Agent 模块归属](./docs/directory_layout.md)
- [公共数据结构定义规范](./docs/data_structures.md)
- [模块间接口定义与调用契约](./docs/module_interfaces.md)
- [测试规范与质量门禁定义](./docs/testing_standards.md)
- [多 Agent 协同开发规范](./docs/multi_agent_workflow.md)
- [API 接口文档](./docs/api.md)
- [技能插件开发与动态安装指南 (Skill SDK & AI Agent)](./docs/skill_sdk_guide.md)
- [远端技能服务器协议规范 (Skill Hub Protocol)](./docs/skill_registry_protocol.md)
- [模型 Provider 开发指南](./docs/model_provider_guide.md)
- [真实机械臂接入与安全验证指南](./docs/real_hardware_integration.md)
- [已知限制与后续演进计划](./docs/limitations_and_roadmap.md)
- [AI 编程 Agent 技能开发指南 (SKILL.md)](./.agents/skills/develop-rebot-skill/SKILL.md)

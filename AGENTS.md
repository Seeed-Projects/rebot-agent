# AGENTS.md — ReBot Agent 开发与多 Agent 协同入口指南

本文件为所有在本仓库工作的 AI Coding Agents（及人类工程师）提供快速启动上下文、规范文档索引、质量门禁命令与不可违背的系统红线。

## 1. 必读工程规范文档（按需查阅）

| 文档 | 内容与用途 |
|---|---|
| [docs/architecture.md](./docs/architecture.md) | 系统整体分层架构（Mermaid + ASCII）、六大运行通路与模块依赖方向约束 |
| [docs/skill_self_learning.md](./docs/skill_self_learning.md) | **技能自学习系统指南**：四场景自动分流、技能内 `landmarks.json`、方式 2 Tool 占位裁剪、防掉臂原理与全通道使用手册 |
| [docs/directory_layout.md](./docs/directory_layout.md) | 完整代码目录划分、配置/运行时数据边界及 **9 大多 Agent 并行归属域（Ownership Map）** |
| [docs/data_structures.md](./docs/data_structures.md) | 全部公共 Pydantic 模型、枚举、坐标系精确换算公式、双时间口径与状态机图 |
| [docs/module_interfaces.md](./docs/module_interfaces.md) | 模块间 Python ABC / Facade 签名、线程/异步边界、EventBus Topic 表与契约演进流程 |
| [docs/testing_standards.md](./docs/testing_standards.md) | 测试金字塔、数据目录隔离铁律、2A/S1–S9 验收矩阵、10 项基准指标与合并门禁 |
| [docs/multi_agent_workflow.md](./docs/multi_agent_workflow.md) | 多 Agent 协同开发流程（Contract-First）、高冲突文件协调规则与标准任务 Brief 模板 |
| [docs/api.md](./docs/api.md) | FastAPI REST API 与 WebSocket (`/ws/events`, `/ws/audio`) 完整接口文档 |
| [docs/skill_sdk_guide.md](./docs/skill_sdk_guide.md) | 第三方技能插件开发、AST 安全审计、`.zip` 热安装与发布指南 |
| [docs/real_hardware_integration.md](./docs/real_hardware_integration.md) | Seeed reBot Arm B601-DM/RS 实机接入与 Layer-1 物理安全核验清单 |

> 如需开发新的机械臂技能插件，请优先阅读项目内置 Agent Skill：[.agents/skills/develop-rebot-skill/SKILL.md](./.agents/skills/develop-rebot-skill/SKILL.md)。

普通 Tool 用 `uv run rebot-agent tool init my_tool` 创建。仅修改 `src/rebot_agent/tools/builtin/<name>/`，声明 Provider、依赖与安全属性（所有 Tool 与 Skill 统一适配实机与 MuJoCo 仿真，不再设独立 simulation-only Tool）。业务 Skill 放在 `skills/builtin/<slug>/`，通过 `required_tools` 声明依赖。外部可安装包用 `uv run rebot-agent skill init community.my_skill` 创建，模板位于 `src/rebot_agent/skills/sdk/templates/`。禁止新增集中注册清单或跨 Tool 实现导入。

## 2. 不可违背的 8 条红线（Hard Invariants）

1. **安全独立最高优**：`safety/` 严禁导入 `models/`、`intent/`、`planner/`、`executor/`、`voice/`、`api/`。
2. **运动必经同步门禁**：所有机械臂运动原语必须经 `SafetySupervisor.execute_guarded_motion()`，严禁直调 `RobotAdapter` 运动方法。
3. **非幂等物理动作禁盲重 & 回执观测分离**：`PHYSICAL_STATE_CHANGE` 技能绝不盲目重试；`SkillReceipt` 绝不替代 `ObservationAdapter` 的动作后新传感观测。
4. **标定版本与坐标系校验不可绕过**：所有 `base_link` 坐标单位为 `m`；桌面 2D ↔ `base_link` 必须遵循 `docs/data_structures.md §1.2`。
5. **运动中取消必经停稳确认**：`CANCELLING → block_motion → soft_stop → wait_until_settled → 放锁`（超时进 `FAULT_STOP`）。
6. **密钥零明文泄露**：API Key 仅存 `SecretStore`（Fernet 加密），绝不出现在 `configs/`、`data/*_custom.yaml`、响应或日志中。
7. **测试严禁读写根目录 `data/`**：测试必须用 `tmp_path` 或 `tempfile.mkdtemp()` 隔离 `data_dir`、`sqlite_path`、`installed_dir`。
8. **仿真与实机诚实隔离**：Mock 通过不得宣称实机安全或真实标定通过；`layer1_safety_record.verified == False` 时拒绝实机运动。

## 3. 常用开发与全量验证命令

```bash
# 启动后端 + Web 控制台 (http://localhost:8000)
uv run rebot-agent serve --config configs/default.yaml

# Python 静态检查
uv run ruff check src skills tests scripts examples

# 全量自动化测试（单元 + 集成 + 2A/S1-S9 场景 + 技能模板）
uv run pytest tests -v

# 10 项单调时钟核心性能指标基线
uv run python scripts/run_benchmarks.py

# 前端类型检查与生产构建
cd web && pnpm typecheck && pnpm build
```

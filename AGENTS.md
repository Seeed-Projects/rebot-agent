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
| [docs/camera_topologies.md](./docs/camera_topologies.md) | **摄像头拓扑组合与 3D 测高原理指南**：9 种摄像头组合全景对比表、任务能力矩阵、四大 3D 定位/测高原理与选型建议 |

> 如需开发或修改机械臂 Skill / Tool，请优先阅读项目内置 Agent Skill：[.agents/skills/develop-rebot-skill/SKILL.md](./.agents/skills/develop-rebot-skill/SKILL.md)。

## 2. Skill / Tool 独立解耦开发原则（零框架侵入）

基于本仓库使用 AI Agent 开发、修改或删除任何 Skill / Tool 时，必须严格遵守以下两条解耦规范：

1. **零框架侵入（只增删改自身目录）**：
   - 新增、修改或删除某个 Skill / Tool 时，**只允许操作该能力自己所属的目录**（及对应的独立测试文件），严禁修改框架无关核心代码（`robot_runtime/`、`agent/`、`mcp_server/`、`api/`、`safety/`、`configs/`、全局 `scripts/` 等）。
   - 禁止新增集中注册清单，禁止跨 Tool / 跨 Skill 互相导入实现（受 `tests/test_capabilities.py` 与 `tests/integration/test_capability_directories.py` 自动化门禁约束）；删除该目录即可干净移除能力且不影响系统启动。
   - 所有内置 Tool 与 Skill 统一适配实机与 MuJoCo 仿真，不再设独立 simulation-only Tool / Skill。
2. **私有脚本与代码就地内聚（Co-location）**：
   - 凡是**只与当前 Skill（或当前 Tool）有关**的辅助 Python 模块、计算/处理脚本、动作/配置资产与说明文档，**一律放在该 Skill / Tool 自己的目录内**（例如 `helper.py`、`scripts/`、`assets/`、`motions/`、`workflow.json`），统一通过包内相对导入调用（`from .helper import ...`、`from .scripts.xxx import ...`）。
   - 严禁把某个 Skill 专用的脚本或工具函数散落放到仓库根目录 `scripts/` 或 `src/rebot_agent/` 公共模块中。

### 能力形态与唯一允许改动目录速查

| 能力形态 | 唯一改动目录 / 脚手架 | 私有脚本与资产位置 | 独立测试位置 |
|---|---|---|---|
| 纯知识 / 工作流 / 示教型业务 Skill | `skills/builtin/<slug>/`（或运行时 `data/skills/custom/<slug>/`） | 同目录下 `SKILL.md`、`workflow.json`、`landmarks.json`、参考文档 | `tests/unit/test_<slug>.py` |
| 自带专用 Python 代码与资产的垂直自包含 Skill（范例：[b601-emotion](./skills/builtin/b601-emotion/)） | `skills/builtin/<slug>/`（`SKILL.md` frontmatter 声明 `entry_point: "skill:MySkill"`） | 同目录下 `skill.py`、`helper.py`、`scripts/`、`assets/`（相对导入，经 AST 审计加载） | `tests/unit/test_<slug>.py` |
| 外部可分发 `.zip` 热安装 Skill 包 | `uv run rebot-agent skill init community.<name>`（仅改生成的 `<pkg>/` 目录） | 同包内 `skill.yaml`、`skill.py`、`helper.py`、`scripts/`、`assets/`（支持相对导入与跨包隔离） | `<pkg>/tests/test_skill.py`（打包/安装时自动剥离） |
| 底层受信任原子 Tool | `uv run rebot-agent tool init <name>`（仅改 `src/rebot_agent/tools/builtin/<name>/`） | 同目录下 `provider.py`、`tool.py`、可选 `intent.py` 及私有辅助模块（相对导入 `level <= 1`，禁跨 Tool 导入） | `tests/unit/test_<name>.py` |

## 3. 不可违背的 8 条红线（Hard Invariants）

1. **安全独立最高优**：`safety/` 严禁导入 `models/`、`intent/`、`planner/`、`executor/`、`voice/`、`api/`。
2. **运动必经同步门禁**：所有机械臂运动原语必须经 `SafetySupervisor.execute_guarded_motion()`，严禁直调 `RobotAdapter` 运动方法。
3. **非幂等物理动作禁盲重 & 回执观测分离**：`PHYSICAL_STATE_CHANGE` 技能绝不盲目重试；`SkillReceipt` 绝不替代 `ObservationAdapter` 的动作后新传感观测。
4. **标定版本与坐标系校验不可绕过**：所有 `base_link` 坐标单位为 `m`；桌面 2D ↔ `base_link` 必须遵循 `docs/data_structures.md §1.2`。
5. **运动中取消必经停稳确认**：`CANCELLING → block_motion → soft_stop → wait_until_settled → 放锁`（超时进 `FAULT_STOP`）。
6. **密钥零明文泄露**：API Key 仅存 `SecretStore`（Fernet 加密），绝不出现在 `configs/`、`data/*_custom.yaml`、响应或日志中。
7. **测试严禁读写根目录 `data/`**：测试必须用 `tmp_path` 或 `tempfile.mkdtemp()` 隔离 `data_dir`、`sqlite_path`、`installed_dir`。
8. **仿真与实机诚实隔离**：Mock 通过不得宣称实机安全或真实标定通过；`layer1_safety_record.verified == False` 时拒绝实机运动。

## 4. 常用开发与全量验证命令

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

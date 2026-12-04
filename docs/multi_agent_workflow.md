# 多 Agent 协同开发规范 (Multi-Agent Engineering Workflow)

> **适用场景**：使用多个并行 AI Coding Agents（如 Swarm、Subagents、多 Git Worktree 并行开发的 Claude / Codex / Antigravity）或多人团队同时开发 `rebot-agent` 的不同功能模块。

---

## 1. 多 Agent 协作总原则

1. **文档即契约（Docs-as-Contract）**：开始写代码前，所有参与 Agent 必须以 [architecture.md](./architecture.md)、[directory_layout.md](./directory_layout.md)、[data_structures.md](./data_structures.md)、[module_interfaces.md](./module_interfaces.md) 和 [testing_standards.md](./testing_standards.md) 为唯一契约基准。
2. **契约先行，实现并行（Contract-First, Parallel Implementation）**：跨模块需求必须拆为两个阶段：
   - **Phase A（契约冻结，由 Coordinator 单点完成）**：定义或更新 Pydantic Schema、ABC 方法签名、REST/WS DTO 并在文档同步；
   - **Phase B（并行实现，多 Worker 分域执行）**：各 Worker 在各自独立 Worktree / 分支内仅修改所属归属域（见 [directory_layout.md §5](./directory_layout.md)），互不踩踏；
   - **Phase C（集成装配与验证，由 Coordinator / Verifier 完成）**：统一合入 `core/runtime.py`、`api/app.py`、`web/src/api/client.ts` 等高冲突枢纽文件，跑通全量门禁。
3. **写权限隔离（Exclusive Write Ownership）**：同一时刻禁止两个并行 Agent 修改同一个文件；高冲突枢纽文件（Hot Files）仅由 Coordinator 或指定的集成 Agent 负责修改。
4. **独立验证不盲信（Independent Verification）**：编写代码的 Agent 必须自跑本域测试；合入前必须运行全量 `ruff` + `pytest` + `pnpm typecheck && pnpm build`。

---

## 2. 八条不可违背的系统红线（All-Agent Hard Invariants）

任何 Agent 在任何任务中均**严禁违背**以下 8 条红线：

1. **安全最高优先级**：严禁让 LLM、技能插件、语音指令或 Web 接口绕过 `SafetySupervisor` / `MotionGuard`；严禁让 `safety/` 依赖 `models/`、`planner/`、`intent/` 或 `api/`。
2. **所有机械臂运动必经 `execute_guarded_motion()`**：技能、标定采图或脚本均不得直接调用 `robot.move_pose()` / `robot.move_joints()` / `robot.set_gripper()` / `robot.home()`。
3. **物理副作用禁盲目重试**：`SideEffectLevel.PHYSICAL_STATE_CHANGE` 或 `CRITICAL` 动作在结果不明确时绝不自动重试；回执（`SkillReceipt`）绝不覆盖传感器观测（`ObservationAdapter`）。
4. **标定版本与坐标系强制校验**：禁止屏蔽 `CalibrationTransform` 的 `valid` 与 `calibration_version` 校验；所有 `base_link` 坐标单位统一为米（`m`），桌面 2D 换算遵循 `data_structures.md §1.2`。
5. **停稳确认不可跳过**：取消运动中任务必须经 `CANCELLING → block_motion → soft_stop → wait_until_settled → 放锁`；超时必须转入 `FAULT_STOP`。
6. **密钥零明文暴露**：API Key / Token 仅经 `SecretStore` Fernet 加密存储，绝不写入 `configs/`、`data/*_custom.yaml`、HTTP 响应或日志明文。
7. **测试严禁污染 `data/`**：自动化测试必须使用 `tmp_path` 或 `tempfile.mkdtemp()` 隔离 `data_dir`、`sqlite_path`、`installed_dir`。
8. **严禁混淆仿真与实机**：Mock 仿真通过不得宣称真实 B601 硬件安全或标定已验证；`layer1_safety_record.verified == False` 时实机运动必须保持阻断。

---

## 3. 典型并行任务切分模板

### 示例 1：新增一项机械臂实体能力（如视觉抓取 V2 / 桌面写字 / 物体分类）
- **Worker-1（技能与契约域 `skills/`）**：实现 `BaseSkill` 子类、Pydantic 输入输出模型、单元测试与安全审计自检，确保全部运动走 `ctx.safety.execute_guarded_motion()`。
- **Worker-2（意图与规划域 `intent/`, `planner/`）**：扩展意图匹配或规划 Prompt/校验规则，补充规划单测。
- **Worker-3（前端展示域 `web/src/pages/`）**：基于约定好的 API Schema 编写/扩展页面组件。
- **Coordinator（枢纽装配）**：将新路由挂载到 `api/app.py`、`web/src/api/client.ts`，合入分支并运行全量门禁。

### 示例 2：接入真实 B601 硬件驱动与感知 SDK
- **Worker-1（硬件域 `hardware/rebot_b601.py`）**：对接真实 CAN/串口驱动与状态遥测，严格保留 Layer-1 安全核验门禁与停稳反馈字段。
- **Worker-2（标定与视觉域 `calibration/`, `skills/observation.py`）**：接入真实 RGB-D / 双目深度检测与 `CalibrationTransform` 坐标转换。
- **Worker-3（安全回归域 `tests/`）**：编写基于 Mock 故障注入与硬件契约测试，核验 10 项单调时钟基准指标。

---

## 4. 高冲突共享文件（Hot Files）协调策略

| 文件 | 冲突原因 | 协调做法 |
|---|---|---|
| `src/rebot_agent/core/config.py` | 多个子系统新增配置字段 | 在 Phase A 统一先加好 Config 子模型并提交，Worker 只读使用 |
| `src/rebot_agent/core/runtime.py` | 新子系统挂载与生命周期启停 | Worker 在自己包内封装好独立 Service 类，由 Coordinator 统一在 `runtime.py` 注入 |
| `src/rebot_agent/api/app.py` | 新增 REST/WS 路由集中注册 | 推荐新子域路由先写成独立 `APIRouter`（如 `api/routers/<domain>.py`），由 Coordinator 一行 `app.include_router(...)` 挂载 |
| `web/src/api/client.ts` | 前后端接口类型集中声明 | Phase A 先冻结 TS Interface，或按域拆出类型文件再由 `client.ts` 汇总导出 |

---

## 5. 标准 Agent 任务派发 Brief 模板

Coordinator 向 Worker 下发任务时，建议包含以下 6 个固定段，消除歧义：

```markdown
### 任务目标
<一句话描述要交付的能力与边界>

### 独占可写路径（Write Scope）
- `src/rebot_agent/<domain>/...`
- `tests/<layer>/test_<feature>.py`

### 禁止修改路径（Read-Only / Out of Scope）
- `src/rebot_agent/safety/*`、`src/rebot_agent/api/app.py`（除非显式授权）
- `data/*`（严禁修改用户运行期持久化数据）

### 遵循契约
- 参考 `docs/data_structures.md` 与 `docs/module_interfaces.md` 中的 `<ClassName>`
- 遵守 `docs/multi_agent_workflow.md` 全部 8 条系统红线

### 完成定义（Definition of Done）
1. 业务逻辑与边界异常处理实现完整；
2. 补充覆盖正向路径与异常路径的隔离测试（使用 `tmp_path`）；
3. 实际运行 `uv run ruff check ...` 与 `uv run pytest ...` 全部通过。

### 交付汇报格式
返回：改动文件清单、接口/行为变更摘要、实测命令与结果、遗留风险或需 Coordinator 在 Hot Files 完成的挂接点。
```

---

## 6. Agent 交付前自检清单（Handoff Checklist）

在向 Coordinator 或用户汇报完成前，每个 Agent 必须逐项确认：
- [ ] 是否严格限定在自身 Write Scope 内，无多余无关改动？
- [ ] 是否遵守了 6.1 依赖方向规则（无循环导入、`safety/` 零业务依赖）？
- [ ] 若新增运动逻辑，是否全部经过 `SafetySupervisor.execute_guarded_motion()`？
- [ ] 若新增密钥/凭据字段，是否经 `SecretStore` 加密且未写入明文 YAML/响应/日志？
- [ ] 若新增测试，是否完全隔离到 `tmp_path`，不依赖外网与实机，且未污染 `data/`？
- [ ] 若修改了公开数据结构或 REST/WS 接口，是否同步更新了 `docs/data_structures.md` / `docs/module_interfaces.md` / `docs/api.md`？
- [ ] 是否已实跑 `ruff` / `pytest` / `pnpm typecheck && pnpm build` 并记录真实通过结果？

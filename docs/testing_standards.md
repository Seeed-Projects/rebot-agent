# 测试规范与质量门禁定义 (Testing Standards)

> **文档定位**：本文件为 `rebot-agent` 的自动化测试分层、隔离规则、必过验收矩阵、静态检查与多 Agent 交付门禁标准。任何 Agent 或开发者在声称任务完成前，**必须实际执行并验证**对应门禁命令通过。

---

## 1. 测试金字塔与目录划分

| 测试层级 | 目录 / 路径 | 覆盖目标 | 典型耗时 | 依赖外部网络/硬件？ |
|---|---|---|---|---|
| **L0 · 静态检查与类型校验** | `ruff`、`tsc --noEmit`、`vite build` | 代码风格、未用变量、Import 排序、Bugbear 规范、前端 TS 类型与打包 | < 5s | 否 |
| **L1 · 单元测试 (Unit)** | `tests/unit/` | 配置加载与扩展、Fernet 密钥加密脱敏、世界状态标定校验、安全状态机/停稳确认、白名单 AST 求值、DAG 静态校验、模型熔断与离线降级 | < 2s | 否 |
| **L2 · 集成测试 (Integration)** | `tests/integration/` | FastAPI REST & WebSocket、密钥不泄露、双目/手眼标定 5 阶段、技能包 AST 审计/热装/卸载/远端商店、1:1 工作区布局热更新与重启持久化、LLM/Voice 多厂商预设持久化 | < 8s | 否 |
| **L3 · 业务与故障场景 (Scenarios)** | `tests/scenarios/` | Phase 2A 3 项硬验收（含空抓防盲重、运动中取消停稳确认）与 S1–S9 九大强制业务/安全/断网/并发场景 | < 8s | 否 |
| **L4 · 第三方模板自检** | `skill_templates/starter_skill/test_skill.py` | 保证官方技能脚手架始终能通过校验、打包、热装并安全执行 | < 2s | 否 |
| **L5 · 性能基准回归 (Benchmarks)** | `scripts/run_benchmarks.py` | 基于 `time.monotonic()` 采集 10 项核心时延/频率指标并输出 `data/benchmark_report.json` | < 10s | 否 |
| **L6 · 实机/真接口验证（手工门禁）** | 见 [real_hardware_integration.md](./real_hardware_integration.md) | 真实 B601 Layer-1 安全核验、真实 USB 双目实拍标定、ReSpeaker XVF3800 实音对话与真实云端 LLM 联调 | 人工实测 | **是（禁止用模拟结果冒充）** |

---

## 2. 不可违背的测试编写铁律

### 2.1 数据目录严格隔离（最高频踩坑点！）
- 所有涉及 `AgentRuntime`、`create_app`、`CalibrationService`、`SkillPackageManager` 或 `SecretStore` 的测试，**必须**重定向持久化路径至 `tmp_path` 或 `tempfile.mkdtemp()`：
  ```python
  cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
  cfg.system.data_dir = str(tmp_path / "data")
  cfg.system.sqlite_path = str(tmp_path / "data" / "test.db")
  cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
  ```
- **严禁**测试读取或修改仓库根目录的 `data/`（用户真实运行期保存的标定、桌面布局、模型/语音配置、加密密钥都存在这里；未隔离会导致测试既污染用户数据，又被用户自定义布局干扰而随机失败）。

### 2.2 零外网 / 零硬件依赖的确定性原则
- `tests/` 下全部自动化测试必须在**完全断网、无实体机械臂、无 USB 相机、无真实 API Key** 的环境下稳定 100% 通过。
- 涉及硬件运动时，可将 `motion_step_delay_sec=0.005` 加速仿真，但**不得**跳过 `SafetySupervisor`、`MotionGuard`、`PlanValidator` 或 `PostConditionVerifier`。
- 涉及 `time.sleep` 或轮询等待时，必须设明确上限超时，优先使用 `await rt.executor.wait_for_task(task_id, timeout=...)` 等事件驱动等待。

### 2.3 敏感信息零泄露测试要求
- 凡新增或修改接收 `api_key` / `token` / `secret` 的接口或持久化逻辑，**必须**在测试中传入可识别的伪密钥（如 `"sk-test-secret-998877"`），并断言：
  1. HTTP 响应文本中不含明文密钥；
  2. 持久化 YAML / JSON / SQLite 文件中不含明文密钥；
  3. `/api/v1/logs` 日志输出中不含明文密钥；
  4. 查询接口仅返回掩码（含 `"****"`）和 `has_*_key: True`。

### 2.4 模拟与实机诚实边界
- 任何在 `MockRobotAdapter` / `mock_stereo` / `MockModelProvider` 下通过的测试，只能在文档与报告中标注为 **「仿真/模拟验证通过」**，绝不能声称真实 B601 硬件、真实手眼精度或 Layer-1 物理安全已通过。

---

## 3. 必过核心验收矩阵

### 3.1 Phase 2A 单物体取放 3 项硬验收 (`tests/scenarios/test_2a_pick_and_place.py`)
| 编号 | 验收场景 | 核心断言 |
|---|---|---|
| **2A-1** | 正常取放闭环 | 放置后经 `ObservationAdapter` 重新采样确认目标积木坐标落入 `left_storage` 后，任务才标记 `SUCCEEDED` |
| **2A-2** | 夹空但插件谎报成功 | 注入空抓故障 → `PostConditionVerifier` 检出 `empty_grasp_conflict` → 中止后续搬运/放置 → 触发重感知 → `pick` 下发次数**严格等于 1**（`dispatch_count == 1`，绝不盲目重试） |
| **2A-3a** | 运动中取消并停稳 | 取消运动中任务 → 立即封锁运动 → 在停稳确认前并发提交第二个运动指令必须**零下发** → 停稳后放锁，后续指令正常接受 |
| **2A-3b** | 运动中取消停稳超时 | 控制器停止反馈超时 → 立即进入 `FAULT_STOP` → 保持运动封锁 → 直至故障清除且人工授权 `reset_safety()` 自检通过后才回到 `SAFE_IDLE` |
| **2A-4** | 抓取契约与标定门禁 | 标定失效或 `calibration_version` 失配时在世界状态、规划校验与 `MotionGuard` 均被阻断 |

### 3.2 S1–S9 九大强制业务与异常场景 (`tests/scenarios/test_nine_scenarios.py`)
| 编号 | 场景名称 | 核心断言 |
|---|---|---|
| **S1** | 简单指令快速通路 | 点头/复位/找笔/追踪/安慰走 `fast_path`，云端规划模型 `call_count == 0`，仍经 `PlanValidator` |
| **S2** | 复杂任务「整理桌面」闭环 | 遇易碎水杯暂停在 `AWAITING_CONFIRM` → 人工确认后全流程执行完毕并后置核验通过 |
| **S3** | 多轮歧义澄清与多技能协作 | 缺目标/缺区域主动追问，补全槽位后继续执行 |
| **S4** | 物理副作用技能失败防盲重 | `PHYSICAL_STATE_CHANGE` 技能即使计划写了 `max_retries > 0`，也会被 `PlanValidator` 剥离并不盲重 |
| **S5** | 目标物体中途位移重规划 | 物体移动触发 `object_shifted` → 重感知更新世界状态 → `TaskPlanner` 动态重规划并成功 |
| **S6** | 并发交互与运行中用户取消 | 执行长任务期间主对话通道不阻塞，用户发出停止后完成停稳确认退出 |
| **S7** | 安全事件抢占与受控恢复 | 障碍物逼近先降速（`WARNING`）再停机（`FAULT_STOP`）；急停后须人工显式复位且不自动续跑原动作 |
| **S8** | 模型不可用与断网离线降级 | 切换离线模式后自动跳过云端 Provider，本地/规则兜底任务仍可正常执行 |
| **S9** | 硬件资源冲突与互斥并发控制 | 同需 `ARM_MOTION` 的两个任务严格串行加锁，不发生并发运动冲突 |

### 3.3 10 项单调时钟性能基准指标 (`scripts/run_benchmarks.py`)
修改执行引擎、安全监控、路由或语音管线后，应运行 `uv run python scripts/run_benchmarks.py` 核对以下 10 项指标（均基于 `time.monotonic()`）：
1. `intent_fast_path_ms`（简单意图分类耗时）
2. `planning_latency_ms`（复杂任务规划耗时）
3. `validation_latency_ms`（静态计划校验耗时）
4. `cmd_to_first_motion_ms`（指令到首次运动下发延迟）
5. `safety_monitor_period_ms`（独立安全监控线程周期）
6. `safety_event_to_stop_cmd_ms`（安全事件到停机命令延迟）
7. `safety_event_to_rest_ms`（安全事件到停稳静止延迟）
8. `cancel_to_settled_ms`（用户取消到停稳确认延迟）
9. `first_voice_response_ms`（语音输入结束到首帧 TTS 音频延迟）
10. `model_latency_*_ms`（各能力模型推理延迟）

---

## 4. 变更类型 → 必跑测试映射表

| 修改范围 | 必跑命令 |
|---|---|
| 任意 Python 源码或测试 | `uv run ruff check src tests scripts skill_templates examples` |
| `core/`、`safety/`、`hardware/` | `uv run pytest tests/unit tests/scenarios -v` |
| `models/`、`intent/`、`planner/`、`executor/` | `uv run pytest tests/unit tests/scenarios tests/integration/test_models_and_voice_presets.py -v` |
| `world/`、`calibration/` | `uv run pytest tests/integration/test_camera_calibration.py tests/integration/test_workspace_layout.py -v` |
| `skills/`、`skill_templates/`、`examples/` | `uv run pytest tests/integration/test_skill_package_lifecycle.py skill_templates/starter_skill/test_skill.py -v` |
| `voice/`、`api/` | `uv run pytest tests/integration -v` |
| `web/src/` | `cd web && pnpm typecheck && pnpm build` |
| **合并主干 / 交付前全量门禁（强制）** | 见下方第 5 节一键命令 |

---

## 5. 合并前全量质量门禁命令

每个功能里程碑合入前，必须**零错误**通过以下 3 条命令：

```bash
# 1. Python 静态代码规范与导入/Bugbear 检查
uv run ruff check src tests scripts skill_templates examples

# 2. 全量单元测试 + 集成测试 + 2A/S1-S9 场景测试 + 技能脚手架测试
uv run pytest tests skill_templates/starter_skill/test_skill.py -v

# 3. 前端 TypeScript 严格类型检查与生产构建（生成 FastAPI 静态托管产物）
cd web && pnpm typecheck && pnpm build
```

---

## 6. 新增功能测试补充清单

新增任何功能模块时，开发者/Agent 必须同步补充测试，至少覆盖：
- **正向主路径（Happy Path）**：验证完整输入→处理→状态变更→持久化→重启恢复闭环；
- **异常与边界校验（Negative / Edge Path）**：非法参数返回 `400/422`、越界钳位、超时/断网/未标定/急停状态下安全拒绝；
- **并发或状态一致性（如涉及状态机/锁/线程）**：验证不丢状态、不死锁、不绕过安全门禁。

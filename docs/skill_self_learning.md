# ReBot Agent 技能自学习系统指南（框架 · 原理 · 使用）

> **文档定位**：本文件全面阐述 ReBot Agent 的**机械臂技能自学习与混合工作流编排体系**，涵盖系统框架、四大场景自动分流原理、技能内 6-DoF 空间地标（`landmarks.json`）、方式 2 手拖占位自动裁剪、B601-DM 防掉臂重力补偿与力控底层，以及语音 / Web / MCP / REST 全通道实操手册。  
> **关联规范**：[系统总体架构](./architecture.md) · [公共数据结构](./data_structures.md) · [模块接口契约](./module_interfaces.md) · [REST / MCP API](./api.md) · [真实机械臂接入清单](./real_hardware_integration.md)

---

## 1. 设计理念与能力闭环

传统机械臂示教存在一个经典两难：
- **纯 L1 轨迹回放**操作简单（拖一遍即可），但一旦物体位置发生较大变化就无法泛化；
- **纯端到端模仿学习（ACT / Diffusion Policy）**需要几十至上百条真机演示及较强算力微调，难以满足「教一次就会」的桌面即时学习体验；
- **纯腕部视觉伺服（L2 特征点对齐）**在光照变化、弱纹理桌面或遮挡环境下稳定性受限。

ReBot Agent 采用**「工具组合 + 技能内空间地标 + 轻量示教自动分流」**的渐进式自学习架构，让系统既保持简单动作「零负担一次教会」，又能把复杂长流程清晰编排为可泛化的多步混合工作流：

1. **能力边界诚实自省**：用户提出未学过的复合任务（如「帮我泡个咖啡」）时，Agent 先检索 `Skill Catalog`，无匹配技能且无法靠基础原子工具可靠完成时，**绝不盲目乱动**，而是主动请求人工示范：「这个动作我不会，你可以尝试教我一次。」
2. **统一示教入口 + 自动分流**：默认进入示教无需提前做复杂选择；简单拖动自动编译为单步 L1 技能，中途插入 Tool 占位自动裁剪编译为「分片轨迹 + Tool」混合 DAG，也支持显式进入纯打点编排（`waypoint`）或直接对话口述编排（`save_workflow`）。
3. **即时热加载与自然语言复用**：示教或编排完成即刻落盘至 `data/skills/{learned,custom}/<slug>/` 并热刷新 `SkillCatalog`，下一句自然语言（通过 `trigger_phrases`）即可直接调用。
4. **持续免重录演化**：已学技能支持一键轨迹净化平滑、免重录口头微调（坐标偏置/调速/等待/抓取力度）、局部单段安全重教、版本快照回滚，以及逐步把占位 Tool 升级为真机视觉抓取 Tool。

---

## 2. 技能自学习整体框架

### 2.1 分层架构与数据流图

```mermaid
flowchart TB
    subgraph L0["Layer 0 · 多通道接入与零延迟安全旁路"]
        Voice["语音通道 (ReSpeaker DoA / openWakeWord / 并发 STT / TTS)"]
        WebUI["Web 控制台 (SkillsPage 示教面板 / 地标面板 / DAG 视图)"]
        CLI["无前端 CLI (rebot-agent run / chat / cmd)"]
        FastStop["零 LLM 停机分类器 (core/stop_keywords.py)"]
    end

    subgraph L1["Layer 1 · 前台主交互与零延迟语音快路径 (agent/gateway.py)"]
        GW["AgentGateway (Pydantic AI 轻量前台)"]
        VoiceFP["示教/拖拽/打点语音快路径 (<50ms 零 LLM 拦截)<br/>开启打点示教 · 记进出预备点 · 记住这里叫XX · 准备调用Tool/夹好了 · 控夹爪 · 加等待 · 教完了"]
        FGTools["Layer-1 授权工具集<br/>teach_control · drag_mode · landmark_manage · subagent_control"]
    end

    subgraph L2["Layer 2 · 后台执行 Subagent (agent/subagent.py)"]
        SubMgr["SubagentManager (单活调度 · 独占 MCP 写权 · ControlLease Epoch)"]
    end

    subgraph RT["设备侧技能自学习与混合执行运行时 (robot_runtime/ · 零 Web/Agent 依赖)"]
        TeachMgr["TeachSessionManager (25Hz 关节采样 · 事件时间线 · 会话地标缓存 · Tool 占位管理)"]
        Segmenter["DemoSegmenter (方式2占位区间自动裁剪 · 夹爪/等待切分 · 25Hz 保形平滑)"]
        Compiler["DemoToSkillCompiler (三态分流编译 · SKILL.md / workflow.json / trajectory.json / landmarks.json)"]
        Optimizer["SkillOptimizer (RDP+Minimum-Jerk 净化 · 增量微调 · 局部单段重教 · revisions/ 回滚)"]
        LMStore["SkillLandmarkManager (<skill_dir>/landmarks.json 隔离存取 · landmarks_draft.yaml 草稿吸收)"]
        SkillMgr["SkillManager (目录热发现 · 静态 DAG/地标校验 · save_workflow · build_workflow_plan)"]
        Exec["PlanValidator + TaskExecutor<br/>(DAG 依赖 · 资源锁 · 只读/感知原生工具安全桥接 · 后置传感核验)"]
    end

    subgraph Primitives["底层技能原语 (skills/builtin/)"]
        Arm["arm.control (含 goto_landmark 双点安全进出)"]
        Grip["gripper.control (200Hz MIT 力控: soft/normal/firm)"]
        Wait["timing.wait (MCP wait_for · 50ms 级可取消)"]
        Replay["learned.replay (全轨迹 / segment_ids 分片回放 · 交接保夹持)"]
        Future["未来自定义/真机插件 Tool (如 pick_object / place_object)"]
    end

    subgraph SafetyHW["独立安全监督 (60Hz) 与硬件驱动 (safety/ · hardware/)"]
        Safety["SafetySupervisor + MotionGuard<br/>(严禁导入上层 · 示教阻断自主运动 · 仿真/真机与 DM/RS 隔离 · 力矩硬上限)"]
        B601["ReBotB601Adapter / MockRobotAdapter<br/>(POS_VEL 默认 · 停靠位切 MIT+Pinocchio g(q) · 重物称重 · 切模式看门狗保活)"]
    end

    Voice --> FastStop
    Voice & WebUI & CLI --> GW
    FastStop -.->|"急停 / 示教软停锁稳"| Safety
    GW --> VoiceFP & FGTools
    GW <--> SubMgr
    VoiceFP & FGTools --> TeachMgr & LMStore
    SubMgr --> SkillMgr & Exec
    TeachMgr --> Segmenter --> Compiler --> SkillMgr
    TeachMgr <--> LMStore
    Compiler --> LMStore
    Optimizer <--> SkillMgr
    SkillMgr --> Exec
    Exec --> Arm & Grip & Wait & Replay & Future
    Arm & Grip & Replay -->|"所有运动必经同步门禁"| Safety
    TeachMgr -.->|"enter_teach_mode / exit_teach_mode"| Safety
    Safety --> B601
```

### 2.2 核心模块分工表

| 模块路径 | 核心职责 |
|---|---|
| `src/rebot_agent/robot_runtime/landmarks.py` | `SpatialLandmark` 模型与 `SkillLandmarkManager`：管理技能内 `<skill_dir>/landmarks.json`、临时草稿 `<data_dir>/landmarks_draft.yaml`、零运动瞬时采点、双点预备位配对及草稿吸收 |
| `src/rebot_agent/tools/builtin/landmark_manage/tool.py` | 原生零运动 MCP 工具 `landmark_manage`（`mark / stage_approach / set_approach / list / get / delete`） |
| `src/rebot_agent/robot_runtime/teaching/models.py` | `TeachSampleFrame`、`TeachEvent`、`LearnedSegment`（含 `tool_call` / `landmark_move`）、`LearnedTrajectoryV1`、`TeachSessionSnapshot`、`CompiledLearnedSkill` |
| `src/rebot_agent/robot_runtime/teaching/manager.py` | `TeachSessionManager`：重力补偿示教全生命周期、25Hz 采样、会话地标缓存、方式 2 占位起止与单段重教 |
| `src/rebot_agent/robot_runtime/teaching/segmenter.py` | `DemoSegmenter`：占位区间自动裁剪、手掰/指令夹爪提取、显式/隐式驻留等待提取、`waypoint` 零轨迹分段与软限位预检 |
| `src/rebot_agent/robot_runtime/teaching/compiler.py` | `DemoToSkillCompiler`：按 `l1_trajectory` / `hybrid_trajectory_tools` / `hybrid_waypoint_tools` 三态生成 `workflow.json`、`SKILL.md`、`trajectory.json`、`landmarks.json` 与 `pending_tools` 告警 |
| `src/rebot_agent/robot_runtime/teaching/optimizer.py` | `SkillOptimizer`：RDP 保形抽稀 + Minimum-Jerk 转移段重规划、免重录微调、局部单段重教与 `revisions/` 版本回滚 |
| `src/rebot_agent/robot_runtime/teaching/anchor_extractor.py` | （可选显式启用）L2 前景视觉锚点提取与 2Hz 环形相机回溯 |
| `src/rebot_agent/tools/builtin/arm_control/tool.py` | `arm.control` 扩展 `action="goto_landmark"`（双点无碰撞进出、撤离与仿真/真机隔离校验） |
| `src/rebot_agent/tools/builtin/wait_for/tool.py` | `timing.wait`（MCP `wait_for`）50ms 轮询可取消标准等待原语 |
| `src/rebot_agent/tools/builtin/replay_learned_skill/tool.py` | `learned.replay`（MCP `replay_learned_skill`）：支持全量或 `segment_ids` 分片回放、`preserve_gripper_state` 保夹持、`handover_clearance_z_m` 交接净空与温升保护 |
| `src/rebot_agent/robot_runtime/skills/manager.py` & `src/rebot_agent/tools/builtin/skill_manage/tool.py` | `skill_manage(save_workflow / delete / load / run_workflow)`：场景 D 对话直接编排、静态 DAG/地标校验、草稿地标吸收及 `landmarks` 摘要透出 |
| `src/rebot_agent/planner/validator.py` & `executor/engine.py` | `TaskExecutor.set_native_tool_bridge()`：无反向导入地将只读/感知原生工具安全桥接至 `workflow.json` DAG，并阻断控制/元工具嵌套 |
| `src/rebot_agent/agent/gateway.py` & `subagent.py` | Layer 1 前台工具白名单（含 `landmark_manage`）与 `<50ms` 中文语音直通快路径 |
| `src/rebot_agent/hardware/rebot_b601.py` | B601-DM 停靠位安全切 `POS_VEL ↔ MIT+Pinocchio g(q)`、200Hz 夹爪实时力控、重物 0.5s 静止称重与切模式看门狗保活 |

---

## 3. 四大技能学习场景与自动分流原理

系统围绕「简单任务零心智负担、复杂任务清晰组合泛化」设计了 4 种无缝衔接的技能创建场景：

```mermaid
flowchart LR
    Entry1["统一示教入口<br/>teach_skill(start, teach_mode='auto')"] --> Check1{"途中是否插入<br/>Tool 占位段？"}
    Check1 -->|"否（仅拖动+夹爪+等待）"| SceneA["场景 A · 纯 L1 单步回放<br/>workflow.json = 1 步 learned.replay<br/>(visual_alignment='off')"]
    Check1 -->|"是（begin_tool_step ... end_tool_step）"| SceneB["场景 B · 分片轨迹 + Tool 混合 DAG<br/>自动裁剪占位手拖帧<br/>learned.replay(分片1) → Tool → learned.replay(分片2)"]

    Entry2["打点编排入口<br/>teach_skill(start, teach_mode='waypoint')<br/>语音「开启打点示教，教 XX」"] --> SceneC["场景 C · 纯地标 + Tool 多步 DAG<br/>忽略中间手拖废轨迹<br/>goto_landmark → gripper → wait_for → Tool<br/>保存 &lt;slug&gt;/landmarks.json"]

    Entry3["对话/文本直接编排<br/>skill_manage(action='save_workflow')"] --> SceneD["场景 D · 对话声明式混合技能<br/>自动吸收草稿地标至 &lt;slug&gt;/landmarks.json<br/>支持引用未来待实装 Tool (pending_tools 提示)"]
```

### 场景选型速查表（尤其是场景 B vs 场景 C）

| 维度 | 场景 A：简单 L1 | 场景 B：轨迹 + Tool 混合 | 场景 C：纯打点 + Tool 编排 | 场景 D：对话直接编排 |
|---|---|---|---|---|
| **适用任务** | 挥手、按单个固定开关、固定位置取放 | **中间需要连续特色路径**（如绕障弧线、倒水倾倒曲线、擦拭轨迹），其中某一段换成视觉抓取等 Tool | **点到点设备操作**（如抓杯 → 放咖啡机出水口 → 按美式键 → 等 60s → 端到上菜区），不关心中间怎么走 | 已有工具/地标，想直接用自然语言组合或快速拼装跨技能长流程 |
| **进入方式** | 「开启示教，教 XX」（默认 `auto`） | 「开启示教，教 XX」（默认 `auto`），途中用 Tool 占位 | 「开启打点示教，教 XX」（`teach_mode="waypoint"`） | 对话直接说步骤，Agent 调 `skill_manage(save_workflow)` |
| **手拖原始轨迹** | 完整平滑保留 | **仅保留占位段之外**，占位区间帧自动裁剪丢弃 | **全部忽略**，彻底零手拖晃动抖动 | 无原始轨迹（可引用已有习得技能分片） |
| **编译风格 (`compiled_style`)** | `l1_trajectory` | `hybrid_trajectory_tools` | `hybrid_waypoint_tools` | `workflow` (`custom` 自定义技能) |
| **生成落盘目录** | `data/skills/learned/<slug>/` | `data/skills/learned/<slug>/` | `data/skills/learned/<slug>/`（含 `landmarks.json`） | `data/skills/custom/<slug>/`（含 `landmarks.json`） |

---

## 4. 核心子系统原理解析

### 4.1 硬件混合控与防掉臂零重力示教（B601-DM）

Seeed reBot Arm B601-DM（达妙 24V 6 轴 + `0x07` 夹爪）采用**「双模式按需安全切换」**：
- **正常自主运动默认 `POS_VEL` 位置速度闭环**：刚度高、定位精准、不依赖主机高频力矩环。
- **示教 / 自由拖拽专用 `MIT + Pinocchio g(q)` 零重力补偿**：
  1. **防掉臂硬规则**：进入示教或拖拽前，若当前不在 `park([0, 0, 0, 0, 0, 0])`，强制先经 `SafetySupervisor` 平滑折叠回 `park`（支撑安全态），**绝不允许在半空悬举时直接失能切模式**。
  2. **原子切模式与看门狗保活**：`_switch_arm_mode_at_park()` 在 `_mode_io_lock` 保护下仅逐个失能 `joint1..joint6`（不动夹爪 `0x07`，确保重物不掉落）→ 写控制模式寄存器（失败自动重试 1 次）→ 强制 `enable()` 并核验 `status_code != 0`；在每次有效 CAN 总线操作后刷新 `_last_telemetry_at`，消除 2.0s 看门狗在切换期间擦边误报。
  3. **退出无缝回切**：结束示教或拖拽时，先在 MIT 下原地高刚度锁稳 → 平滑回 `park` → 原子切回使能态 `POS_VEL`。
  4. **不限时自由拖拽与重物称重 (`drag_mode`)**：无 180s 录制超时限制，支持手动指定 `payload_kg`（`0~1.2 kg`）或 0.5s 静止自动称重（`estimate_payload_kg`），带重物进入默认保持夹爪锁定，一旦松爪/开爪/退出/急停立刻将负载前馈清零，杜绝轻载上飘。

### 4.2 技能内空间地标（Skill-Scoped `landmarks.json`）与双点防撞

每个技能的空间地标独立保存在 `<skill_dir>/landmarks.json` 中，遵循四大原则：
1. **严格归属隔离**：不同技能可以各自拥有名为「放置点」或「按钮」的地标，执行 `arm_control(action="goto_landmark", skill_name="make-coffee", landmark="放置点")` 时只在该技能目录下查找，互不串扰；删除技能时整目录连带清理；导出/迁移技能完全自包含。
2. **零运动随时打点**：`landmark_manage(action="mark")` 只读取实时关节角、FK 位姿（`base_link` 米制）与夹爪开合度，不抢占运动锁，因此在 `teach_skill`、`drag_mode` 或正常运动微调期间均可随时零打断打点。
   - **示教期间打点**：暂存于会话缓存，编译时随技能落盘至 `data/skills/learned/<slug>/landmarks.json`；
   - **非示教期指定 `skill_name` 打点**：直接写入/更新该已有技能的 `landmarks.json`；
   - **非示教期未指定 `skill_name` 打点**：暂存到 `data/landmarks_draft.yaml`，后续调用 `skill_manage(save_workflow)` 创建新技能时自动打包迁入该新技能并清理草稿引用。
3. **按类型智能防撞 + 双点无碰撞预备位**：
   - `place_zone` / `grasp_point`（开放桌面）：未录双点时默认 `approach_offset_m = [0.0, 0.0, 0.08]`（正上方 `+8 cm` 垂直进出）；
   - `recess_target` / `press_target`（咖啡机出水口凹槽、机器按钮面板）：**绝不默认从正上方下压**（避免撞坏顶盖），默认 `approach_offset_m = [0.0, 0.0, 0.0]`；推荐先在凹槽外侧安全点调用 `stage_approach`（「记进出预备点」），再推入槽内打地标，系统自动配对精确 6 轴 `approach_joints_rad`，运行时按 `approach → target` 直线安全进出，撤离时按 `retract` 退回外侧安全点。
4. **Hard Invariant #8 诚实隔离**：每个地标均记录 `recorded_mode`（`hardware | simulation`）与 `arm_build`（`dm | rs | sim`）。仿真地标默认禁止直接在真机执行（报 `SAFETY_BLOCKED`），RS 与 DM 构型地标禁止跨机型盲跑（报 `PRECONDITION_FAILED`）。

### 4.3 方式 2 手拖占位自动裁剪与三态编译

在复杂混合示教中，如果某一步未来要交给专门的真机 Tool（例如 `pick_object` 视觉抓取白色杯子），用户无需中途暂停或切回自主模式，只需使用**方式 2（手拖占位自动裁剪）**：

1. **录制期**：拖到杯前说「准备调用 `pick_object` 抓白色杯子」→ 写入 `tool_block_start(t_start)` → 人类正常手拖抓起杯子并抬起到安全位置 → 说「夹好了继续」→ 写入 `tool_block_end(t_end)` → 继续手拖后面的放置与按键动作。
2. **裁剪分段期（`DemoSegmenter`）**：
   - 收集全部 `[t_start, t_end]` 占位区间（若结束示教时尚未闭合则自动收口并告警）；
   - **严格丢弃**区间内所有原始运动帧、手掰夹爪变化与驻留停顿，同步更新区间结束后的夹爪基准态（防止占位内手捏夹爪导致区间外误生成额外夹爪段）；
   - 在时间线原位置插入 1 条 `LearnedSegment(kind="tool_call", tool_name=..., tool_params=..., param_bindings=...)`。
3. **三态编译期（`DemoToSkillCompiler`）**：
   - **纯 L1**（`l1_trajectory`）：输出 1 步 `learned.replay`；
   - **混合轨迹 + Tool**（`hybrid_trajectory_tools`）：在每个 `tool_call` 前后将相邻轨迹段切片为 `learned.replay(segment_ids=[...], preserve_gripper_state=True, handover_clearance_z_m=0.05, visual_alignment="off")`，与 Tool 步骤用 `depends_on` 串联，且支持参数模板绑定（如 `param_bindings={"target": "cup"}` → `target: "{{cup}}"`）；
   - **纯打点编排**（`hybrid_waypoint_tools`）：直接编译为 `arm.control(goto_landmark)` + `gripper.control` + `timing.wait` + `<tool_name>` 线性 DAG。
4. **兼容未来尚未实装的 Tool（Fail-Closed 门禁）**：
   - 编译与 `save_workflow` 允许引用尚未实现的真机 Tool（如 `pick_object`），返回 `pending_tools: ["pick_object"]` 告警并在 `SKILL.md` 与 Web UI 标注「待实装 Tool」；
   - 在对应 Tool 注册上线前，若强行 `run_workflow`，`PlanValidator` 会严格拒绝执行；待后续把真机 `pick_object` 插件安装或注册上线后，**无需重教或修改技能文件即可直接运行**。

### 4.4 产物目录结构

```text
data/skills/learned/make-coffee/          # （场景 D 自定义技能则在 data/skills/custom/<slug>/）
├── SKILL.md                              # YAML frontmatter（触发语/参数/所需工具）+ 步骤与地标说明表
├── workflow.json                         # 声明式可执行 DAG（纯 L1 单步 或 多步混合 DAG）
├── trajectory.json                       # 压缩分段关节轨迹（Base64 + zlib）与微调历史
├── landmarks.json                        # 本技能独享的 6-DoF 空间地标与双点预备位（有打点时生成）
├── keyframes/                            # 可选示教关键帧 JPEG 快照
└── revisions/                            # 优化/微调/单段重教自动备份快照（一键回滚用）
```

### 4.5 原生工具安全 DAG 桥接

`workflow.json` 步骤默认调用 `SkillRegistry` 中所有已注册的 `BaseSkill`（含内置 `arm.control`、`gripper.control`、`timing.wait`、`learned.replay` 及未来安装的 `.zip` 技能插件）。为支持「先看一眼再动作」的混合工作流，`RobotRuntime` 通过 `TaskExecutor.set_native_tool_bridge()` 无反向导入地桥接白名单只读/感知原生工具：
- **允许编排入 DAG 的原生工具**：`vision_detect`、`vision_segment`、`camera_capture`、`landmark_manage`、`robot_state`；
- **严禁嵌套入 DAG 的控制/元工具**（保存与运行双层拦截）：`plan_execute`、`drag_mode`、`teach_skill`、`reset_safety`、`emergency_stop`、`soft_stop`、`skill_manage`。

---

## 5. 全通道使用指南

### 5.1 语音指令速查表（Layer 1 零延迟快路径）

| 阶段 | 推荐自然中文说法 | 触发动作 |
|---|---|---|
| **开启普通示教** | 「开启示教，教挥手」/「打开示教功能，我来教你」 | `teach_skill(action="start", teach_mode="auto")` |
| **开启打点编排示教** | 「开启打点示教，教泡咖啡」/「打开编排示教，教定点搬运」 | `teach_skill(action="start", teach_mode="waypoint")` |
| **暂存双点进出预备位** | 「记进出预备点」/「记预备点」/「记外侧预备点」 | `stage_approach`（示教/拖拽/待机均可用） |
| **记录命名空间地标** | 「记住这里叫咖啡机出水口」/「打点美式按钮」/「把当前位置记为上菜区」 | `mark_landmark` / `landmark_manage(mark)`（自动推断 `recess_target` / `press_target` / `place_zone` 等） |
| **开启 Tool 占位（方式 2）** | 「准备调用 `pick_object` 抓白色杯子」/「这一步用抓取工具抓杯子」 | `teach_skill(action="begin_tool_step", ...)` |
| **结束 Tool 占位** | 「夹好了继续」/「工具步骤结束」/「抓好了」/「继续下一步」 | `teach_skill(action="end_tool_step")`（不会误结束整个示教） |
| **示教中控制夹爪** | 「夹紧」/「关闭夹爪」/「松开」/「打开夹爪」/「半开」/「释放夹爪」 | `teach_skill(action="gripper", ...)` |
| **插入可调等待** | 「这里等 5 秒」/「等待六十秒」 | `teach_skill(action="add_wait", wait_sec=...)` |
| **记录 L2 视觉锚点（可选）** | 「记录锚点」/「打视觉锚点」 | `teach_skill(action="mark_anchor")` |
| **暂停锁稳 / 恢复 / 保存 / 放弃** | 「停 / 别动」（暂停锁稳）·「继续」·「教完了 / 保存技能」·「取消示教」 | `pause / resume / finish / cancel` |
| **不限时自由拖拽** | 「进入拖拽模式」·「带重物进入拖拽」·「称重」·「退出拖拽模式」 | `drag_mode(enter / weigh_payload / exit)` |

### 5.2 四种典型实战操作剧本

#### 剧本 A：简单动作零负担一次学会（纯 L1）
1. 说「开启示教，教挥手」→ 机械臂回 `park` 并切入 MIT 零重力；
2. 用手拖机械臂挥动几下；
3. 说「教完了」→ 自动编译为 1 步 `learned.replay`（`visual_alignment="off"`）；
4. 立即说「帮我挥挥手」即可复现。

#### 剧本 B：复杂轨迹 + 方式 2 Tool 占位（以「泡咖啡」为例）
1. 说「开启示教，教泡咖啡」；
2. 拖到桌面杯子附近，说「准备调用 `pick_object` 抓白色杯子」→ 系统进入占位裁剪区；
3. 手拖夹起杯子并抬离桌面，说「夹好了继续」→ 退出占位裁剪区（区间内手拖帧编译时自动裁掉）；
4. 手拖把杯子沿平滑弧线送入咖啡机出水口，说「松开」，退出来按一下按钮，说「等 60 秒」；
5. 说「教完了」→ 自动编译为 `replay_slice_1 → pick_object(target="{{cup}}") → replay_slice_2(preserve_gripper_state=True)`；若 `pick_object` 尚未实现，系统会明确提示 `pending_tools: ["pick_object"]`，等你后续实现并注册该真机 Tool 后直接可用。

#### 剧本 C：纯打点编排（`waypoint` 模式，零手拖抖动）
1. 说「开启打点示教，教定点搬运」；
2. 拖到凹槽外侧说「记进出预备点」→ 推进凹槽目标点说「记住这里叫咖啡机出水口」→ 说「夹紧」；
3. 拖到上菜区说「记住这里叫上菜区」→ 说「松开」；
4. 说「教完了」→ 忽略所有中间手拖晃动轨迹，直接编译为 `arm.control(goto_landmark)` + `gripper.control` 的干净多步 DAG，且地标独立保存在 `data/skills/learned/<slug>/landmarks.json`。

#### 剧本 D：自由拖拽打点 + 对话直接编排（`save_workflow`）
1. 说「进入拖拽模式」→ 拖到美式按钮说「记住这里叫美式按钮」→ 拖到杯垫说「记住这里叫杯垫」→ 说「退出拖拽模式」（此时两点暂存于草稿区）；
2. 对 Agent 说：「帮我创建一个叫 `coffee-button-serve` 的技能：先去美式按钮，等 30 秒，再去杯垫」；
3. Agent 调用 `skill_manage(action="save_workflow", ...)`，自动将草稿区的两个地标打包迁入 `data/skills/custom/coffee-button-serve/landmarks.json` 并生成可执行的 `SKILL.md` + `workflow.json`。

### 5.3 Web 控制台操作说明

在 Web 控制台进入 **「工具与技能 → 知识技能 SKILL.md」** 页：
- **示教录制控制台**：
  - 顶部切换 `普通示教（auto 自动分流）` 或 `打点编排（waypoint）`；
  - 录制中可实时查看 `MIT 重力补偿 / 夹爪态 / 地标数 / Tool 步骤数 / 已暂存预备位 / Tool 占位裁剪中` 状态徽章，并通过按钮一键执行夹爪、打点、记预备点、开始/结束/插入 Tool 占位、加等待与编译保存。
- **技能详情面板**：
  - **技能空间地标（`landmarks.json`）**：查看该技能私有地标坐标与双点预备位状态，支持一键「前往测试」「设当前位为预备位」「当前位姿补打地标」「删除」；
  - **混合工作流 DAG 步骤链**：可视化展示每步类型徽章（`[前往地标]`、`[轨迹分片]`、`[Tool调用]`、`[夹爪]`、`[等待]`）以及 `[待实装 Tool]` 提示；
  - **轨迹优化工作台**：一键净化平滑轨迹（RDP + Minimum-Jerk）、段级 XYZ/Yaw 偏置微调、单段安全重教与撤销回滚。

### 5.4 MCP 工具与 REST API 速查

- **MCP 工具**：
  - `teach_skill(action="start|status|gripper|mark_step|mark_landmark|stage_approach|begin_tool_step|end_tool_step|insert_tool_step|add_wait|pause|resume|finish|cancel|optimize|refine|re_teach_segment|rollback_refine", ...)`
  - `landmark_manage(action="mark|stage_approach|set_approach|list|get|delete", name=..., skill_name=..., kind=...)`
  - `skill_manage(action="list|load|read_resource|run_workflow|save_workflow|delete", ...)`
  - `arm_control(action="goto_landmark", skill_name=..., landmark=..., landmark_phase="approach_then_target", ...)`
  - `wait_for(seconds=..., reason=...)`
  - `replay_learned_skill(skill_name=..., segment_ids=[...], preserve_gripper_state=true, ...)`
  - MCP 资源：`robot://landmarks`（及无前端控制面 `GET /runtime/landmarks`）
- **核心 REST 接口**（完整说明见 [api.md](./api.md) §7.7）：
  - `POST /api/v1/teaching/start`（含 `teach_mode`）、`POST /api/v1/teaching/landmark`、`POST /api/v1/teaching/tool-step`、`POST /api/v1/teaching/finish`（含 `compile_mode`）
  - `GET /api/v1/skills/{skill_name}/landmarks`、`POST /api/v1/skills/{skill_name}/landmarks/mark`、`POST /api/v1/skills/{skill_name}/landmarks/{id}/set-approach`、`DELETE /api/v1/skills/{skill_name}/landmarks/{id}`、`POST /api/v1/skills/{skill_name}/landmarks/{id}/goto`
  - `GET /api/v1/landmarks/draft`、`POST /api/v1/landmarks/mark`、`POST /api/v1/landmarks/stage-approach`

---

## 6. 安全边界与后续演进

### 6.1 不可违背的安全约束
1. **Layer-1 真机核验门禁**：`layer1_safety_record.verified == False` 时拒绝一切实机运动与重力补偿进入。
2. **仿真与真机诚实隔离**：仿真录制的轨迹和地标在真机上默认被 `SAFETY_BLOCKED` 拦截；DM 与 RS 构型禁止跨机型回放。
3. **非幂等物理动作严禁盲重**：`arm.control`、`gripper.control`、`learned.replay` 均为 `PHYSICAL_STATE_CHANGE`，遇错或空抓立即中止汇报，绝不盲目重试。
4. **随时停稳优先**：任何运动、回放或 `wait_for` 等待均支持语音/Web/CLI 软停（停稳确认后才放锁）与 60Hz 独立急停旁路。

### 6.2 下一步演进方向
- **真机基础操作 Tool 实装**：逐步补充实机 `pick_object`、`place_object`、`press_button` 等闭环感知-抓取插件，上线后即可自动激活现有混合工作流中的 `pending_tools`；
- **受限 `skill.py`（Code-as-Policies）执行器**：在声明式 `workflow.json` 之外，为复杂分支/循环/视觉反馈任务提供 AST 沙箱受限 Python 技能编排；
- **L3 模仿学习演进**：`DemoToSkillCompiler` 已预留 `data/datasets/demos/<slug>/ep_*.json`（含时间序列状态、力矩、事件、关键帧与地标）归档接口，未来可直接对接多演示采集与 ACT / Diffusion Policy 轻量策略微调。

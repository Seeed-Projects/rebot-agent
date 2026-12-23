# 技能插件开发与动态安装指南（Skill SDK + AI Agent 辅助开发）

`rebot-agent` 支持 **技能包热安装、卸载、覆盖内置与远端技能商店分发**，同时内置 AI Agent 开发 Skill，方便其他开发者借助 AI 编程 Agent（如 Antigravity / Claude Code / Codex / Cursor）快速开发新机械臂技能，并通过 Web 界面或服务器一键丝滑上线。

---

## 目录式能力开发（零框架侵入 & 私有代码内聚）

开发或修改任何 Tool / Skill 时请遵守两条铁律：**① 只增删改自己目录，严禁改动框架无关核心代码或新增集中注册清单；② 只与本 Skill/Tool 有关的辅助脚本、模块、数据资产一律放在本目录内（用相对导入 `from .helper import ...`），严禁散落到根目录 `scripts/` 或 `src/rebot_agent/` 公共模块。**

在仓库根目录运行 `uv run rebot-agent tool init my_tool`。命令只创建 `src/rebot_agent/tools/builtin/my_tool/`，拒绝覆盖已有目录。示例通过 Pydantic 生成参数 Schema，默认是只读问候工具。

1. 在 `src/rebot_agent/tools/builtin/my_tool/` 内实现 `tool.py`、私有辅助模块（包内相对导入 `level <= 1`）与 `provider.py`，导出 `provider = Provider("runtime.my_tool", "my_tool", register)`。注册时设置 ToolSpec 的资源、硬件、安全等级、副作用、执行模式与 MCP 策略。物理动作采用 BaseSkill、执行器与同步运动门禁。
2. `requires` 使用规范 ID 元组，`enabled(ctx)` 处理模式与配置，`close(ctx)` 释放资源。共享能力通过 `ctx.runtime` 获取，禁止导入其他工具实现。调用其他工具须经 ToolRuntime。
3. `guidance` 提供调用说明，`trigger_keywords` 声明触发词，`intent_examples` 将语句映射到参数。复杂匹配可添加 `intent.py`，导出 `canonical_id`、整数 `priority` 和 `match(ctx)`，可选 `respond(ctx, tname, payload, call_id)`。数字小的规则优先，同优先级冲突时追问。
4. 新增业务技能只需创建 `skills/builtin/<slug>/SKILL.md`：纯知识/编排型可同目录添加 `workflow.json`、`landmarks.json` 与参考文档；若需要技能专用 Python 代码/脚本与资产，可参考 `skills/builtin/b601-emotion/` 在 `SKILL.md` frontmatter 声明 `entry_point: "skill:MySkill"`，并把 `skill.py`、`helper.py`、`scripts/`、`assets/` 全放本目录（通过相对导入调用，经 AST 安全审计隔离加载）。删除目录后重启即可干净移除，不留框架残留。

```yaml
---
name: greet
description: 使用问候工具
required_tools: [runtime.my_tool]
required_hardware: []
---
```

受信任的内置工具在启动时发现。第三方插件走下方独立的安装流程。旧插件未声明 `SkillManifest.tool_name` 时仍由点分 ID 生成名称。AST 审计不能替代对插件来源和代码的人工审查。

## 1. 接入形态选择指南

| 能力特征 | 推荐接入方式 | 说明 |
|---|---|---|
| 桌面操作、深度夹取、追踪、情绪、办公互动 | **标准可安装技能包 (`.zip` / `BaseSkill`)** | 支持 Web 上传热安装、卸载、覆盖内置及远端商店分发，零网络开销 |
| 独立 C++ / Python 推理或控制进程 | `HttpRpcSkill` (`skills/bridges/http_rpc_bridge.py`) | 进程隔离、独立依赖环境，统一超时与错误码映射 |
| 外部办公/查询工具（日历、天气、知识库） | `McpReadOnlyToolSkill` (`skills/bridges/mcp_bridge.py`) | 强制 `READ_ONLY` 与零硬件资源，**严禁将 MCP 用于机械臂实时运动或安全控制** |
| MoveIt 2 / 已有 ROS 2 动作服务 | `Ros2RobotAdapter` | 通过硬件抽象层隔离 ROS 2 依赖 |

---

## 2. 使用 AI Agent 丝滑开发一个新技能（推荐流程）

仓库已内置标准 Agent Skill 与模板：
- AI 编程 Agent 指南：`.agents/skills/develop-rebot-skill/SKILL.md`
- 可拷贝参考模板：`src/rebot_agent/skills/sdk/templates/skill/`

### 操作步骤

1. **让 AI Agent 开发技能**：在你的 AI 编程工具中打开本仓库，直接下达需求，例如：
   > “请按照 `.agents/skills/develop-rebot-skill/SKILL.md` 帮我开发一个机械臂画爱心 / 递名片 / 敲桌提醒的技能，通过校验并打包成 `.zip`。”

2. **或使用 CLI 一键脚手架开发**：
   ```bash
   # 创建标准技能包目录（自动生成 skill.yaml + skill.py + README.md）
   uv run rebot-agent skill init community.my_action \
     --name "我的桌面动作" \
     --description "执行安全桌面交互动作" \
     --keywords "做个动作,我的动作" \
     --mode hybrid

   # 执行 Manifest + AST 安全审计 + 入口加载校验
   uv run rebot-agent skill validate my_skills/community_my_action

   # 打包成标准 .zip（同时输出 SHA-256 校验值）
   uv run rebot-agent skill pack my_skills/community_my_action
   ```

3. **上传安装并立即使用（无需重启服务）**：
   - **Web 上传安装**：打开 `http://localhost:8000` → **技能管理** → **上传安装 (.zip)** → 拖入生成的 `.zip` 文件。
   - **本地 CLI 安装**：`uv run rebot-agent skill install my_skills/community.my_action-0.1.0.zip`
   - **发布至远端服务器**：`uv run rebot-agent skill publish <file.zip> --url https://your-hub/api/v1/skills/publish --token <TOKEN>`（协议详见 [skill_registry_protocol.md](./skill_registry_protocol.md)）
   - **丝滑对话使用**：安装完成后无需重启，打开 **交互调试** 页面直接说出你在 `trigger_keywords` 中配置的关键词（如“帮我敲两下桌子”），或通过大模型自由规划调用，立即生效！

4. **覆盖内置技能与无损卸载**：
   - 若你用自定义插件替换内置技能（例如设置 `skill_id: emotion.play` 或 `vision.inspect`），上传勾选“允许覆盖”即可热替换，无需修改框架核心代码；
   - 后续在 Web 界面点击 **卸载**（或执行 `uv run rebot-agent skill uninstall <skill_id>`），系统会自动删除外部包并**恢复原始内置技能**。

---

## 3. 必须遵守的 4 条物理安全与 AST 审计红线

所有上传或远端安装的 `.zip` 技能包在加载前均强制经过 `SkillPackageManager` 的 **Zip-Slip 检查与 AST 静态安全审计**：

1. **禁止绕过 `SafetySupervisor`**：任何 `ctx.robot.move_pose` / `move_joints` / `set_gripper` / `home` 调用必须包裹在 `ctx.safety.execute_guarded_motion(cmd, dispatch_fn)` 中。
2. **禁止危险动态调用与篡改安全态**：严禁调用 `eval`、`exec`、`os.system`、`subprocess.*`，严禁访问 `ctx.safety.stop`、`reset_safety`、`unblock_motion`、`_estop_latched` 等安全内部状态。
3. **如实声明 `side_effect_level` 与 `implementation_mode`**：物理状态变更动作标记 `PHYSICAL_STATE_CHANGE`（自动禁止盲目重试）；模拟/真机/混合如实标记 `mock` / `hardware` / `hybrid`。
4. **不以插件返回值替代物理核验**：技能仅返回回执（`SkillResult`），执行器会在动作结束后通过 `ObservationAdapter` 重新采样夹爪与相机观测并由 `PostConditionVerifier` 判定成败；外部深度抓取插件须通过 `skills/contracts/grasp_plugin.py` 校验契约。

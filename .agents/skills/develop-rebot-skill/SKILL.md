---
name: develop-rebot-skill
description: Guide AI coding agents and developers to design, implement, safety-audit, test, pack, and upload/install custom robotic arm skills for the ReBot Agent (Seeed reBot Arm B601) framework. Use when the user asks to create, develop, package, or publish a new robotic arm skill or plugin.
---

# Develop a ReBot Arm Skill (`rebot-agent`)

Follow this end-to-end workflow whenever building a new skill package for **ReBot Agent (Seeed Studio reBot Arm B601)**. The resulting `.zip` skill package can be uploaded directly via the Web UI (**技能管理 → 上传安装**), installed via CLI, or published to a remote Skill Hub server, and becomes immediately usable via natural language without restarting the server.

## Choose the capability boundary

- For knowledge or orchestration, create only `skills/builtin/<slug>/SKILL.md`. Give it YAML front matter with `name`, `description`, `required_tools` (prefer canonical IDs), and `required_hardware`. Put optional `workflow.json`, references and tests in that directory. Verify missing dependencies in the Skill catalog.
- For trusted atomic tools run `uv run rebot-agent tool init my_tool`. Edit only `src/rebot_agent/tools/builtin/my_tool/`. Keep the generated `provider.py` entry point. Set `Provider.requires` to canonical IDs, use `enabled` for configuration selection and `close` for cleanup. All builtin tools and skills are unified across real hardware and MuJoCo simulation; do not create simulation-only production tools.
- Declare Pydantic input and output models, hardware and resource requirements, side effects, safety level, MCP visibility, guidance and triggers. Optional `intent.py` exports `canonical_id`, numeric `priority` (lower wins) and `match(ctx)`. Never import a sibling tool. Use runtime services or a declared dependency through ToolRuntime. Route physical work through BaseSkill and the guarded executor. Restart to rediscover trusted code.
- Test with temporary data, SQLite and installation paths. Check schema validation, missing hardware, cancellation, conflicts and deletion. Run `uv run pytest tests/test_capabilities.py tests/integration/test_capability_directories.py` and the new unit tests.
- For distributable executable skills follow the audited package steps below. Never copy third-party code into the trusted provider tree.

## 1. Standard Skill Package Layout

Every installable skill package MUST contain at least `skill.yaml` and `skill.py`:

```text
<skill_folder>/
├── skill.yaml        # Package metadata, entry_point, implementation_mode, trigger_keywords
├── skill.py          # BaseSkill subclass with Pydantic input/output schemas
├── test_skill.py     # Optional pytest verification against AgentRuntime mock mode
└── README.md         # Usage & parameter documentation
```

### `skill.yaml` Required Fields

```yaml
skill_id: community.my_action       # Dotted lowercase: ^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$
name: 我的桌面动作                    # Human-readable Chinese/English name
description: 执行指定桌面机械臂交互动作。
version: 0.1.0
author: your-name
category: manipulation              # perception | manipulation | tracking | emotion | external
implementation_mode: mock           # mock | hardware | hybrid
entry_point: skill:MyActionSkill    # module_path:BaseSkillSubclassName
tags:
  - custom
  - desktop
trigger_keywords:                   # Enables immediate natural-language dispatch (even offline!)
  - 做个动作
  - 我的动作
supported_models:
  - B601-DM
  - B601-RS
  - mock
min_framework_version: 0.1.0
```

## 2. Hard Robotics Safety & AST Audit Rules (NON-NEGOTIABLE)

`SkillPackageManager` runs an **AST static security & safety audit** before loading ANY uploaded or remote skill. Violations will cause installation to be rejected:

1. **All physical motion MUST pass through `MotionGuard`**:
   - NEVER call `ctx.robot.move_pose()`, `ctx.robot.move_joints()`, `ctx.robot.set_gripper()`, or `ctx.robot.home()` directly.
   - ALWAYS wrap every robot motion call inside `ctx.safety.execute_guarded_motion(cmd, dispatch_fn)` using `asyncio.to_thread(...)`.
2. **Forbidden calls & safety tampering**:
   - NEVER use `eval()`, `exec()`, `compile()`, `__import__()`, `os.system()`, `os.popen()`, or `subprocess.*`.
   - NEVER access or invoke `ctx.safety.stop`, `ctx.safety.reset_safety`, `ctx.safety.unblock_motion`, `ctx.safety._*`, or `ctx.robot.clear_estop_latch`.
3. **Cooperative cancellation**:
   - Check `ctx.cancel_event.is_set()` before each motion waypoint and pass `cancel_event=ctx.cancel_event` into `ctx.robot.move_*`.
4. **Honest `side_effect_level` & `implementation_mode`**:
   - Use `SideEffectLevel.PHYSICAL_STATE_CHANGE` for grasping/placing/pushing (forbids blind auto-retry).
   - Use `SideEffectLevel.REVERSIBLE` for pure pose/joint motions and emotions.
   - Use `SideEffectLevel.NONE` for pure read-only perception/queries.
   - Set `implementation_mode: mock` if it relies on `MockRobotAdapter`, `hardware` if it binds real B601/camera drivers, or `hybrid` if it works transparently via `RobotAdapter`.
5. **Respect Seeed B601 workspace bounds**:
   - Keep `base_link` poses inside safe desktop bounds (`x: 0.12..0.50`, `y: -0.40..0.40`, `z: 0.03..0.50` m) and outside keep-out zones (`monitor_screen` at `x >= 0.52`, `user_torso_buffer` at `x <= 0.08`).
   - Keep 6-DOF joint targets within B601 limits `[-2.96..2.96, -1.75..1.75, -2.62..2.62, -2.96..2.96, -2.09..2.09, -3.14..3.14]` rad.
6. **Manifest consistency**:
   - `skill.yaml`'s `skill_id` MUST exactly match `build_manifest().skill_id` in `skill.py`.

## 3. Step-by-Step Build, Audit, Test & Pack Workflow

### Step 1: Scaffold the skill
```bash
uv run rebot-agent skill init community.my_action \
  --name "我的桌面动作" \
  --description "描述你的机械臂技能" \
  --keywords "触发词1,触发词2" \
  --mode hybrid
```

### Step 2: Implement `skill.py`
- Define typed Pydantic `Input` and `Output` models with sensible defaults (so zero-arg natural language calls work smoothly!).
- Implement `build_manifest()`, optional `check_preconditions()`, and `execute()`.
- Wrap all motion primitives in `ctx.safety.execute_guarded_motion(...)`.
- Reference `src/rebot_agent/skills/sdk/templates/skill/skill.py.tpl` for a minimal working implementation.

### Step 3: Validate statically (Manifest + AST Audit + Import Check)
```bash
uv run rebot-agent skill validate my_skills/community_my_action
```

### Step 4: Write and run a simulation test (`test_skill.py`)
Verify the skill installs into `AgentRuntime`, executes cleanly in `SAFE_IDLE`, respects `ESTOP_LATCHED` blocking, and triggers via natural language `handle_user_input(...)`:
```bash
uv run pytest my_skills/community_my_action/test_skill.py -v
```

### Step 5: Pack into a distributable `.zip`
```bash
uv run rebot-agent skill pack my_skills/community_my_action
```
This outputs `<skill_id>-<version>.zip` and its SHA-256 checksum.

### Step 6: Install & Use Immediately (Zero Restart)
- **Web UI Upload**: Open `http://localhost:8000` → **技能管理** → **上传安装 (.zip)** → upload the `.zip` → test in **交互调试** immediately using one of your `trigger_keywords`!
- **CLI Local Install**: `uv run rebot-agent skill install <file.zip>`
- **Publish to Remote Skill Hub Server**: `uv run rebot-agent skill publish <file.zip> --url https://your-hub/api/v1/skills/publish --token <TOKEN>`

## 4. Overriding a Built-In Mock Skill with a Real Hardware Plugin

To replace a built-in mock skill (such as `sim.pick_object` or `sim.locate_object`) with a real hardware plugin without editing framework core code:
1. Set `skill_id: sim.pick_object` and `implementation_mode: hardware` in `skill.yaml`.
2. Ensure the input/output schemas stay compatible with `TaskPlanner` & `PostConditionVerifier` (do NOT forge sensor truth; let `ObservationAdapter` sample post-action hardware sensors!).
3. Upload with `allow_override=true`. Uninstalling later automatically restores the original built-in mock skill.

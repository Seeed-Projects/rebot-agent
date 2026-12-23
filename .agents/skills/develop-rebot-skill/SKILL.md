---
name: develop-rebot-skill
description: Guide AI coding agents and developers to design, implement, modify, safety-audit, test, pack, and install decoupled robotic arm skills or builtin tools for the ReBot Agent (Seeed reBot Arm B601) framework without modifying unrelated framework code. Use when the user asks to create, develop, edit, package, or publish a robotic arm skill, tool, or plugin.
---

# Develop a ReBot Arm Skill or Tool (`rebot-agent`)

Follow this workflow whenever creating, modifying, or removing a **Skill** or **Tool** in **ReBot Agent (Seeed Studio reBot Arm B601)**.

## 0. Mandatory Decoupling & Co-location Rules (READ FIRST)

Every skill or tool change MUST strictly follow these three architectural rules:

1. **Zero framework intrusion — ONLY touch your own directory**:
   - Adding, editing, or removing a skill or tool MUST NOT modify unrelated framework core files (`src/rebot_agent/robot_runtime/`, `agent/`, `mcp_server/`, `api/`, `safety/`, `configs/`, global `scripts/`, etc.).
   - NEVER add entries to any central registration list — discovery is fully automatic from directories (`skills/builtin/<slug>/`, `data/skills/custom/<slug>/`, `src/rebot_agent/tools/builtin/<name>/`, or hot-installed `.zip` packages).
   - NEVER import sibling tools or sibling skills directly (`rebot_agent.tools.*` or another skill's code). Cross-tool calls MUST go through `ToolRuntime` / declared `Provider.requires` canonical IDs.
   - Deleting the skill/tool directory alone MUST cleanly remove the capability without breaking startup or other capabilities.
2. **Co-locate ALL skill-private scripts, helpers, and assets inside the skill's own folder**:
   - If a helper module, calculation/processing script, motion/data file, template, or reference document is ONLY used by this skill (or tool), put it **strictly inside that skill's (or tool's) own folder** (e.g. `helper.py`, `scripts/calc.py`, `assets/`, `motions/`, `references/`).
   - Import skill-private Python code using **package-relative imports** (`from .helper import ...`, `from .scripts.calc import ...`). Both self-contained repo skills (`skills/builtin/<slug>/`) and `.zip` skill packages mount each skill inside an isolated virtual Python package so relative imports work cleanly with zero `sys.modules` collisions across skills.
   - NEVER scatter single-skill scripts into top-level `scripts/` or shared `src/rebot_agent/` modules.
3. **Unified across real hardware and MuJoCo simulation**:
   - All builtin tools and skills work transparently across physical B601 hardware and MuJoCo simulation via `RobotAdapter` + `SafetySupervisor`. NEVER create simulation-only production tools or skills.

---

## 1. Choose the Capability Boundary & Exact Directory

| Use Case | Where to Work (ONLY touch this folder) | Private Scripts & Assets | Unit Tests |
|---|---|---|---|
| **A. Knowledge / Workflow / Orchestration Skill** | `skills/builtin/<slug>/` (or runtime `data/skills/custom/<slug>/`) | `SKILL.md` + optional `workflow.json`, `landmarks.json`, `references/` in the same folder | `tests/unit/test_<slug>.py` |
| **B. Self-contained Vertical Executable Skill in Repo** (reference: `skills/builtin/b601-emotion/`) | `skills/builtin/<slug>/` (or `data/skills/custom/<slug>/`) | `SKILL.md` (with `entry_point: "skill:MySkill"`) + `skill.py` + private `helper.py` / `scripts/` / `assets/` in the same folder | `tests/unit/test_<slug>.py` |
| **C. Distributable `.zip` Hot-Installable Skill Package** | `uv run rebot-agent skill init community.<name>` → `<pkg_dir>/` | `skill.yaml` + `skill.py` + private `helper.py` / `scripts/` / `assets/` in `<pkg_dir>/` | `<pkg_dir>/tests/test_skill.py` (auto-excluded when packing/installing) |
| **D. Trusted Built-in Atomic Tool** | `uv run rebot-agent tool init <name>` → `src/rebot_agent/tools/builtin/<name>/` | `provider.py` + `tool.py` + optional `intent.py` + private helpers in the same folder (`from .xxx import ...`, `level <= 1`) | `tests/unit/test_<name>.py` |

### Path A & B: Self-Contained Repo Skill (`skills/builtin/<slug>/`)

- **Knowledge / workflow skill**: Create only `skills/builtin/<slug>/SKILL.md` with YAML front matter (`name`, `description`, `required_tools` using canonical IDs, `required_hardware`) plus optional `workflow.json` and docs in the same folder.
- **Executable vertical skill with private code** (modeled after `skills/builtin/b601-emotion/`):
  ```text
  skills/builtin/<slug>/
  ├── SKILL.md          # YAML frontmatter declares `execution_type: tool_plugin` & `entry_point: "skill:MySkill"`
  ├── skill.py          # BaseSkill subclass; imports local helpers via `from .helper import ...`
  ├── helper.py         # Skill-only Python helper module (stays inside this folder!)
  ├── scripts/          # Optional skill-only Python subpackage (`from .scripts.calc import ...`)
  └── assets/           # Optional skill-only data files (auto-hidden from LLM `read_resource`)
  ```
  - `SkillManager` auto-discovers `entry_point`, runs static AST safety audit on all `.py` files in the folder, mounts the folder under an isolated namespace package (`_rebot_skill_pkg.<slug>`), and registers the `BaseSkill` with zero edits to framework code.
  - Because every `.py` inside `skills/builtin/<slug>/` is AST-audited at load time, place pytest tests for repo builtin skills in `tests/unit/test_<slug>.py` (using `tmp_path` isolation).

### Path D: Built-in Atomic Tool (`src/rebot_agent/tools/builtin/<name>/`)

1. Run `uv run rebot-agent tool init my_tool`. Edit **only** `src/rebot_agent/tools/builtin/my_tool/`.
2. Keep the generated `provider.py` exporting `provider = Provider(canonical_id, tool_name, register, requires=..., enabled=..., close=...)`.
3. Put any tool-private helper modules inside `src/rebot_agent/tools/builtin/my_tool/` and import them with single-level relative imports (`from .helper import ...`; `tests/test_capabilities.py` enforces `node.level <= 1` and forbids importing `rebot_agent.tools.*`).
4. Declare Pydantic input/output models, hardware/resource requirements, safety level, side effects, MCP visibility, guidance, and trigger keywords. Optional `intent.py` exports `canonical_id`, numeric `priority` (lower wins), and `match(ctx)`. Route all physical robot motion through `BaseSkill` and `SafetySupervisor.execute_guarded_motion()`.
5. Verify decoupling and contracts:
   ```bash
   uv run pytest tests/test_capabilities.py tests/integration/test_capability_directories.py tests/unit/test_my_tool.py -v
   ```

---

## 2. Standard Installable `.zip` Skill Package Layout (Path C)

For distributable skills that can be hot-installed via Web UI (**技能管理 → 上传安装**), CLI, or Skill Hub with zero server restart:

```text
<skill_folder>/
├── skill.yaml            # Package metadata, entry_point, implementation_mode, trigger_keywords
├── skill.py              # BaseSkill subclass with Pydantic input/output schemas
├── helper.py             # Optional skill-only Python helper (`from .helper import ...`)
├── scripts/              # Optional skill-only subpackage (`from .scripts.traj import ...`)
├── assets/               # Optional skill-only data files (included in .zip)
├── tests/                # Optional standalone pytest tests (auto-excluded from .zip & runtime install!)
│   └── test_skill.py
└── README.md             # Usage & parameter documentation
```

### `skill.yaml` Required Fields

```yaml
skill_id: community.my_action       # Dotted lowercase: ^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$
name: 我的桌面动作                    # Human-readable Chinese/English name
description: 执行指定桌面机械臂交互动作。
version: 0.1.0
author: your-name
category: manipulation              # perception | manipulation | tracking | emotion | external
implementation_mode: hybrid         # mock | hardware | hybrid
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

---

## 3. Hard Robotics Safety & AST Audit Rules (NON-NEGOTIABLE)

`SkillPackageManager` and `load_self_contained_skill` run an **AST static security & safety audit** across every runtime `.py` file inside the skill directory before loading ANY skill. Violations reject loading/installation:

1. **All physical motion MUST pass through `MotionGuard`**:
   - NEVER call `ctx.robot.move_pose()`, `ctx.robot.move_joints()`, `ctx.robot.set_gripper()`, or `ctx.robot.home()` directly.
   - ALWAYS wrap every robot motion call inside `ctx.safety.execute_guarded_motion(cmd, dispatch_fn)` using `asyncio.to_thread(...)`.
   - **Tip for skill-local helpers**: Because AST audit runs per file, keep skill-local helper scripts (`helper.py`, `scripts/*.py`) pure math/trajectory/data logic, and perform `ctx.safety.execute_guarded_motion(...)` + `ctx.robot.move_*` together in `skill.py` (or ensure any helper invoking `ctx.robot.move_*` wraps it with `execute_guarded_motion` in the same file).
2. **Forbidden calls & safety tampering**:
   - NEVER use `eval()`, `exec()`, `compile()`, `__import__()`, `os.system()`, `os.popen()`, or `subprocess.*`.
   - NEVER access or invoke `ctx.safety.stop`, `ctx.safety.reset_safety`, `ctx.safety.unblock_motion`, `ctx.safety._*`, or `ctx.robot.clear_estop_latch`.
3. **Cooperative cancellation**:
   - Check `ctx.cancel_event.is_set()` before each motion waypoint and pass `cancel_event=ctx.cancel_event` into `ctx.robot.move_*`.
4. **Honest `side_effect_level` & `implementation_mode`**:
   - Use `SideEffectLevel.PHYSICAL_STATE_CHANGE` for grasping/placing/pushing (forbids blind auto-retry).
   - Use `SideEffectLevel.REVERSIBLE` for pure pose/joint motions and emotions.
   - Use `SideEffectLevel.NONE` for pure read-only perception/queries.
   - Set `implementation_mode: hybrid` if it works transparently across real B601 + MuJoCo via `RobotAdapter`, `hardware` if it binds physical B601/camera drivers directly, or `mock` for pure mock-only testing.
5. **Respect Seeed B601 workspace bounds**:
   - Keep `base_link` poses inside safe desktop bounds (`x: 0.12..0.50`, `y: -0.40..0.40`, `z: 0.03..0.50` m) and outside keep-out zones (`monitor_screen` at `x >= 0.52`, `user_torso_buffer` at `x <= 0.08`).
   - Keep 6-DOF joint targets within B601 limits `[-2.80..2.80, -3.14..0.0, -3.14..0.0, -1.87..1.57, -1.57..1.57, -3.14..3.14]` rad (DM) or configured `arm_limits`.
6. **Manifest consistency**:
   - `skill.yaml`'s `skill_id` MUST exactly match `build_manifest().skill_id` in `skill.py`.

---

## 4. Step-by-Step Build, Audit, Test & Pack Workflow (Path C)

### Step 1: Scaffold the skill
```bash
uv run rebot-agent skill init community.my_action \
  --name "我的桌面动作" \
  --description "描述你的机械臂技能" \
  --keywords "触发词1,触发词2" \
  --mode hybrid
```

### Step 2: Implement `skill.py` (and optional skill-private helpers)
- Define typed Pydantic `Input` and `Output` models with sensible defaults (so zero-arg natural language calls work smoothly).
- Implement `build_manifest()`, optional `check_preconditions()`, and `execute()`.
- Put any skill-only math/trajectory/helper modules inside `<skill_folder>/` (e.g. `helper.py` or `scripts/calc.py`) and import them with relative imports (`from .helper import ...`).
- Wrap all motion primitives in `ctx.safety.execute_guarded_motion(...)`.
- Reference `src/rebot_agent/skills/sdk/templates/skill/skill.py.tpl` or `skills/builtin/b601-emotion/` for working examples.

### Step 3: Validate statically (Manifest + AST Audit + Isolated Import Check)
```bash
uv run rebot-agent skill validate my_skills/community_my_action
```

### Step 4: Write and run an isolated simulation test (`tests/test_skill.py`)
Place tests in `my_skills/community_my_action/tests/test_skill.py` (always isolate `data_dir`, `sqlite_path`, and `installed_dir` with `tmp_path`; NEVER read/write root `data/`). Verify installation into `AgentRuntime`, execution in `SAFE_IDLE`, `ESTOP_LATCHED` blocking, and natural-language dispatch:
```bash
uv run pytest my_skills/community_my_action/tests/test_skill.py -v
```
`rebot-agent skill pack` and `skill install <dir>` automatically strip `tests/` and `test_*.py` from the runtime package, while auditing 100% of shipped runtime `.py` files.

### Step 5: Pack into a distributable `.zip`
```bash
uv run rebot-agent skill pack my_skills/community_my_action
```
This outputs `<skill_id>-<version>.zip` and its SHA-256 checksum.

### Step 6: Install & Use Immediately (Zero Restart)
- **Web UI Upload**: Open `http://localhost:8000` → **技能管理** → **上传安装 (.zip)** → upload the `.zip` → test in **交互调试** immediately using one of your `trigger_keywords`.
- **CLI Local Install**: `uv run rebot-agent skill install <file.zip>`
- **Publish to Remote Skill Hub Server**: `uv run rebot-agent skill publish <file.zip> --url https://your-hub/api/v1/skills/publish --token <TOKEN>`

---

## 5. Overriding a Built-In Skill with a Custom Plugin

To override an existing built-in skill (such as `emotion.play`, `vision.inspect`, or `manipulation.grasp_wrist_rgb`) without editing framework core code:
1. Set matching `skill_id` and `implementation_mode` (`hybrid` or `hardware`) in `skill.yaml`.
2. Keep input/output schemas compatible with callers & `PostConditionVerifier` (do NOT forge sensor truth; let `ObservationAdapter` sample post-action sensors).
3. Upload with `allow_override=true`. Uninstalling later automatically restores the original built-in skill.

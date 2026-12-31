<div align="center">

# ReBot Agent

**Embodied AI Desktop Robotic Arm Agent Framework for Seeed Studio reBot Arm B601 (DM / RS, 6+1 DoF)**

**English** | [简体中文](./README_ZH.md)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](#requirements--installation)
[![MCP Streamable HTTP & stdio](https://img.shields.io/badge/Protocol-MCP%20HTTP%20%26%20stdio-0284C7)](#software-architecture)
[![Pydantic AI | Claude Code | Codex](https://img.shields.io/badge/Harnesses-Pydantic%20AI%20%7C%20Claude%20Code%20%7C%20Codex-2563EB)](#key-features)
[![Safety 60Hz Isolated](https://img.shields.io/badge/Safety-60Hz%20Isolated%20Supervisor-DC2626)](#safety-hard-invariants)

</div>

A modular, engineering-grade embodied AI robotic arm framework built around **pluggable external Agent Harnesses**, a standardized **reBot MCP Server** boundary, **dynamic hardware capability gating**, **dual-mode execution** (Direct Tool Calling + deterministic Plan-and-Execute DAG), **decoupled multi-channel interaction** (Voice / Headless CLI / Optional Web Console), and an **isolated 60Hz Safety Supervisor**.

> [!IMPORTANT]
> **Simulation Default & Physical Hardware Safety Boundary**  
> By default, `rebot-agent` runs in **Desktop Simulation Mode (`SIMULATION`)** via `MockRobotAdapter`. Passing simulation tests or benchmarks does **not** certify physical safety or real camera calibration. Before energizing a real Seeed Studio reBot Arm B601, you must complete Layer-1 physical E-Stop and mechanical limit verification as documented in [docs/real_hardware_integration.md](./docs/real_hardware_integration.md).

---

## Software Architecture

![ReBot Agent Overall Software Architecture](./docs/assets/architecture_en.svg)

> Interactive bilingual viewer with zoom controls: [docs/architecture_diagram.html](./docs/architecture_diagram.html) · Full architecture specification: [docs/architecture.md](./docs/architecture.md)

### Four Strict Decoupling Principles

1. **Pluggable External Agent Harnesses over MCP Boundary**: No closed, custom LLM loop. Defaults to **Pydantic AI** (reusing the BYOM Model Pool), with hot-switching to **Claude Code CLI**, **Codex CLI**, or **External MCP Clients (BYOA / Bridge)** via a standalone **reBot MCP Server** (`Streamable HTTP` & `stdio`), fenced by `ControlLeaseManager` epochs.
2. **Decoupled Multi-Channel Interaction (Zero-Frontend Capable)**: `VoiceChannel` (ReSpeaker DoA / openWakeWord / VAD / streaming STT & TTS / barge-in), `CliChannel` (`rebot-agent run` / `chat` / `cmd`), and the optional React `WebConsole` all connect to `AgentGateway` through a unified `AgentChannelTarget` (in-process or remote HTTP+SSE). The entire system runs headless with zero Web dependencies.
3. **Explicit 6-Section Context Builder + Dual-Mode Device Runtime**: Every turn explicitly assembles **System Prompt · Tool Definitions · Robot State (+ Live Hardware Profile) · World State · Task Context · User Instruction**. Device-side `RobotRuntime` supports both **Direct Tool Calling** and **Plan-and-Execute (deterministic DAG)**, sharing one `HardwareProfileManager`, `PlanValidator`, `ResourceLockManager`, `MotionGuard`, `ObservationAdapter`, and `PostConditionVerifier`.
4. **Independent 60Hz Safety Supervisor**: Runs in a dedicated high-priority thread (`safety/` has **zero imports** from upper layers), enforces synchronous `MotionGuard` gates, bypasses Agents/MCP/queues directly to `RobotAdapter.emergency_stop()`, confirms physical settling on cancellation, and strictly excludes `reset_safety` from MCP tools.

---

## Key Features

- **Pluggable Agent Harnesses & Safe Hot-Switching**: Switch between `pydantic_ai` (default), `claude_code` (empty sandbox, `--tools ""`, `--strict-mcp-config`), `codex` (read-only sandbox, `REBOT_MCP_TOKEN` env injection), and `external_mcp` (BYOA / HTTP+SSE Bridge) via CLI or Web UI. A 5-step switch increments the `ControlLease` epoch so stale harnesses immediately receive `LEASE_REVOKED` on motion calls.
- **Dynamic Hardware Attachment & Capability-Aware Gating (`HardwareProfileManager`)**: Robotic arm deployments vary in peripherals (with or without RGB/stereo camera, gripper, ReSpeaker mic array, obstacle sensor, force sensor, or custom end-effectors like `suction_cup`):
  - **Zero False Safety Faults**: `SafetySupervisor` distinguishes `not_installed` vs `offline` on `safety_critical` sensors—camera-less arms stay safely in `SAFE_IDLE`.
  - **Dynamic MCP Tool Visibility (`hide_not_installed`)**: Tools requiring uninstalled hardware are dynamically hidden from MCP `list_tools()`; installed-but-offline/uncalibrated tools stay visible with explicit warning suffixes and reject with structured `HARDWARE_UNAVAILABLE`.
  - **Selective DAG Calibration Gating**: `PlanValidator` validates per-step hardware dependencies and enforces `camera_calibrated` only on vision-dependent steps, so camera-less/uncalibrated arms still execute pure-motion DAGs (`arm.home`, `arm.move_to_pose`, `emotion.express`).
  - **Live Hardware Discovery**: Exposed via `get_hardware_profile` tool, MCP resource `robot://hardware`, `/api/v1/hardware/*`, CLI `/hardware`, and persisted in `data/hardware_profile_custom.yaml`.
- **Dual-Mode Control (Direct Tool Calling + Plan-and-Execute DAG)**: Single atomic tool calls (`home_arm`, `get_robot_state`, `detect_objects`, etc.) and multi-step DAG plans (`submit_plan` / `run_skill_workflow`) both pass through static validation (`$ref` / `$steps.<id>.output.<k>`, cycle check, no blind retry on `PHYSICAL_STATE_CHANGE`), hardware resource locks, optimistic-lock replanning (`replace_remaining_plan`), and sensor-backed post-condition verification (`SkillReceipt` never replaces `ObservationAdapter`).
- **Explicit 6-Section Context Builder & Persistent `MEMORY.md`**: Builds deterministic, token-budgeted context snapshots (matching identically between `LocalRobotStateSource` and remote `McpRobotStateSource`), injecting live hardware availability, unavailable tool lists, progressive `SKILL.md` catalogs, channel-aware formatting, and query-recalled persistent memory from human-editable `data/memory/MEMORY.md` (shared across Pydantic AI, Claude Code, Codex, and BYOA via `read_memory` / `save_memory` / `delete_memory` MCP tools and `robot://memory`, with near-duplicate upsert, secret redaction, and strict separation from live physical sensing).
- **Voice Channel & ReSpeaker Hardware Pipeline**: Standalone `VoiceChannel` supporting ReSpeaker XVF3800 USB DoA, local `openWakeWord` ONNX wake-word detection, VAD, streaming STT/TTS (OpenAI-compatible / Volcengine / Edge TTS / Mock), barge-in interruption, and zero-LLM local stop/E-Stop bypass.
- **Skill Self-Learning, Skill-Scoped Landmarks, Hybrid Workflows & 200Hz Gripper Force Control** *(full guide: [docs/skill_self_learning.md](./docs/skill_self_learning.md))*:
  - **4-Scene Unified Learning & Mode-2 Placeholder Auto-Cropping (`teach_skill` + `landmark_manage` + `skill_manage`)**: Default `teach_mode="auto"` auto-dispatches simple drags into single-step L1 `learned.replay` (`visual_alignment="off"`), while Mode-2 hand-drag Tool placeholders (`begin_tool_step ... end_tool_step`) automatically crop raw frames and compile alternating sliced `learned.replay(preserve_gripper_state=True)` + declarative Tool DAGs. Explicit `teach_mode="waypoint"` compiles zero-jitter `goto_landmark + gripper + wait_for + Tool` DAGs; dialogue `save_workflow` composes hybrid skills directly and tolerates future unregistered tools (`pending_tools` warning on save, strict Fail-Closed enforcement in `PlanValidator` at run time).
  - **Skill-Scoped 6-DoF Landmarks (`<skill_dir>/landmarks.json`) & Non-Destructive Optimization**: Zero-motion live landmark capture isolated per skill (with two-point collision-free `stage_approach`, kind-aware overhang safety defaults, and strict sim-vs-hardware & DM/RS isolation), plus one-click RDP+Minimum-Jerk cleanup, verbal `refine`, single-segment `re_teach_segment`, and `revisions/` rollback.
  - **Drop-Proof Hybrid B601-DM Control, Unlimited Payload Drag & 200Hz Gripper Force Control**: Normal motion runs in `POS_VEL` and safely folds to `park` before atomically switching to enabled `MIT + Pinocchio g(q)` with watchdog keep-alive; unlimited `drag_mode` supports manual `payload_kg` or 0.5s auto-weighing with anti-float clear on release; `gripper_control` provides `soft/normal/firm` force presets (`2.20 Nm` ceiling) and thermal derating.
- **Progressive Skill Library & AST-Audited Plugin Ecosystem**: Combines progressive `SKILL.md` + declarative `workflow.json` (with automatic transitive hardware dependency inference) and hot-installable `.zip` skill packages with Zip-Slip checks, AST static security auditing, SHA-256 remote Skill Hub support, and an AI skill-authoring guide (`.agents/skills/develop-rebot-skill/SKILL.md`).
- **Optional 8-Page React Web Console & ChArUco Calibration**:
  1. **Overview** (2D interactive desk map + live **Hardware Profile** editor & USB probe)
  2. **Agent & MCP** (4 converged sub-tabs: **Agent Harnesses** · **Model Pool [Pydantic AI / Camera VLM]** with active-harness scope banner · **MCP Tokens & Live 6-Section Context Preview** · **Persistent Memory (`MEMORY.md`)** with structured CRUD & raw Markdown editor)
  3. **Voice Service** (ReSpeaker DoA, openWakeWord, STT/TTS presets)
  4. **Tools & Skills** (Atomic MCP tools with hardware availability/hidden badges · `SKILL.md` docs · `.zip` plugins)
  5. **Camera Calibration** (Mono/Stereo USB preview, automated multi-pose capture, ChArUco intrinsic/stereo/hand-eye calibration)
  6. **Task Management** (Live DAG step monitor, pause/cancel/confirm)
  7. **Interactive Playground** (SSE streaming replies & Tool Call cards)
  8. **Safety & Logs** (8-state safety machine, E-Stop / Operator Reset, redacted logs)

---

## Requirements & Installation

- **Python** `>= 3.11` and [`uv`](https://docs.astral.sh/uv/)
- **Node.js** `>= 20` and `pnpm` *(optional — only needed to build or develop the Web Console)*

```bash
# 1. Install Python backend & dev/test dependencies
uv sync --locked --extra dev
# For runtime-only edge deployment (includes SOCKS proxy support):
# uv sync --locked

# 2. Copy environment template (optional: default simulation mode runs without any API key)
cp .env.example .env

# 3. (Optional) Build the Web Management Console (served automatically by FastAPI)
cd web && pnpm install && pnpm build && cd ..
```

---

## Quick Start (Three Deployment Topologies)

### Mode A: All-in-One with Optional Web Console

```bash
uv run rebot-agent serve --config configs/default.yaml
```

- **Web Console**: `http://localhost:8000` (8 management & debugging pages)
- **Interactive API Docs (Swagger)**: `http://localhost:8000/docs`
- **Standalone reBot MCP Server**: `http://127.0.0.1:8001/mcp`

> For hot-reloading frontend development: run `uv run rebot-agent serve` in terminal 1, then `cd web && pnpm dev` in terminal 2 and open `http://localhost:5173`.

### Mode B: Pure Headless CLI (Zero Web Frontend / Zero Browser)

```bash
# Interactive headless REPL (built-in commands: /hardware /memory /harness /context /state /tools /skills /tasks /stop /estop)
uv run rebot-agent run

# Single-shot command execution (supports structured --json output)
uv run rebot-agent cmd "Check current robot arm state and hardware profile" --json
```

Dynamic hardware management directly in the headless REPL:

```text
You> /hardware                   # Inspect installed peripherals, capabilities & gated tools
You> /hardware disable camera    # Switch to a camera-less arm (hides vision tools from MCP immediately)
You> /hardware probe             # Probe local USB cameras & ReSpeaker XVF3800
You> /hardware enable camera     # Re-enable camera peripheral
You> /hardware reset             # Restore default hardware profile from configs/default.yaml
```

### Mode C: Multi-Process Decoupled Deployment

Run each architectural plane as an independent OS process (or across host/edge machines):

```bash
# Terminal 1 — Device-side reBot Runtime + Safety + reBot MCP Server
uv run rebot-agent mcp-server --port 8001
# (Or use `--transport stdio` for direct external CLI MCP integration)

# Terminal 2 — Standalone Agent Gateway + 6-Section Context Builder
uv run rebot-agent gateway \
  --mcp-url http://127.0.0.1:8001/mcp \
  --mcp-token <TOKEN_FROM_TERMINAL_1> \
  --port 8002

# Terminal 3 — Standalone Voice Channel (ReSpeaker -> local or external Agent)
uv run rebot-agent voice-channel --agent-url http://127.0.0.1:8002

# Terminal 4 — Remote Headless CLI Client
uv run rebot-agent chat --gateway-url http://127.0.0.1:8002
```

### Mode D: Hardware-Free MuJoCo B601-DM Physics Simulation (Optional `--extra sim`, Zero Real-Robot Dependency)

Test the full Web console (`:8000`), VLM vision inspection, IK control, and unified production tools/skills without a physical arm or camera. Real-robot deployments do **not** install or import `mujoco`.

```bash
# Terminal 1 — Launch standalone MuJoCo B601-DM 3D viewer + multi-camera monitor (http://127.0.0.1:8765)
uv run --extra sim rebot-agent sim-mujoco
# For headless servers (EGL offscreen rendering + browser monitor only):
# uv run --extra sim rebot-agent sim-mujoco --headless

# Terminal 2 — Launch full ReBot Agent framework + Web console (http://localhost:8000, zero mujoco import)
uv run rebot-agent serve --config configs/sim_mujoco_b601_dm.yaml
```

### Troubleshooting: Cleaning Up Stale / Suspended `rebot-agent` Processes

Suspending `rebot-agent` with `Ctrl+Z` instead of stopping it cleanly with `Ctrl+C` leaves stopped (`T`/`Tl`) background processes holding `/dev/ttyACM*` serial handles or ports `8000`/`8001`, which can cause serial port drift (e.g. `/dev/ttyACM0` → `/dev/ttyACM2`) or bus/port conflicts on reconnect.

```bash
# 1. Inspect all rebot-agent processes (look for T/Tl suspended states) and serial port holders
ps -eo pid,stat,etime,args | grep "[r]ebot-agent"
lsof /dev/ttyACM* /dev/ttyUSB* 2>/dev/null

# 2. Gracefully stop a running instance first (lets a physical arm park before releasing torque)
pkill -INT -f "[r]ebot-agent"

# 3. Force-kill ONLY Ctrl+Z suspended (state T) stale processes without touching an active instance
ps -eo pid,stat,args | awk '$2 ~ /^T/ && /[r]ebot-agent/ {print $1}' | xargs -r kill -9

# 4. Or force-kill specific stale PIDs / all rebot-agent processes
#    (hardware safety: ensure the physical arm is already parked before using kill -9)
kill -9 <PID1> <PID2> ...
# pkill -9 -f "[r]ebot-agent"
```

---

## Configuration Templates

| File | Description |
|---|---|
| `configs/default.yaml` | Default lightweight mock config (out-of-the-box, zero API keys, declares `hardware.peripherals` and `mcp.tool_visibility_policy: hide_not_installed`) |
| `configs/sim_mujoco_b601_dm.yaml` | **Unified MuJoCo B601-DM physics simulation config** (connects over local HTTP bridge to `rebot-agent sim-mujoco`; switch camera topologies dynamically in Web UI **Hardware & Devices** without extra YAML files) |
| `configs/workspace_desk.yaml` | Desk geometry, safe workspace envelope, forbidden zones, and non-overlapping functional zones |
| `configs/hardware_b601_dm.yaml` | **Unified Seeed reBot Arm B601-DM real hardware config** (24V Damiao motors, 1.5 kg rated payload). Choose any camera topology (wrist RGB, dual RGB, wrist D405, global RGB-D, dual RGB-D, or camera-free) dynamically in Web UI **Hardware & Devices** — automatically persisted to `data/hardware_profile_custom.yaml`. |
| `configs/hardware_b601_rs.yaml` | **Unified Seeed reBot Arm B601-RS real hardware config** (48V RobStride motors, 2.5 kg rated payload; camera topology configured dynamically in Web UI) |

Runtime user overrides (`data/hardware_profile_custom.yaml`, `data/agent_custom.yaml`, `data/models_custom.yaml`, `data/voice_custom.yaml`, `data/workspace_desk_custom.yaml`) persist automatically under `data/`. API keys and MCP tokens are never written in plaintext (`Fernet` encrypted `SecretStore` and SHA-256 token hashes only).

---

## Testing, Linting & Benchmarks

```bash
# Static lint check
uv run ruff check src tests scripts examples

# Full automated test suite (unit + integration + 2A / S1–S9 scenarios + hardware gating + starter skill)
uv run pytest tests -v

# 10-metric monotonic-clock benchmark baseline (outputs data/benchmark_report.json)
uv run python scripts/run_benchmarks.py

# End-to-end interactive mock demo
uv run python scripts/run_mock_demo.py

# Web frontend TypeScript check & production build
cd web && pnpm typecheck && pnpm build
```

---

## Safety Hard Invariants

1. **Isolated Safety Layer**: `src/rebot_agent/safety/` strictly forbids importing `models/`, `intent/`, `planner/`, `executor/`, `voice/`, `api/`, `agent/`, `channels/`, `mcp_server/`, `context/`, or `robot_runtime/`.
2. **Mandatory Motion Gate**: Every robotic arm motion primitive passes synchronously through `SafetySupervisor.execute_guarded_motion()`; `reset_safety` is never exposed to Agents/MCP.
3. **No Blind Retry & Receipt/Observation Separation**: `PHYSICAL_STATE_CHANGE` skills are never blindly retried; `SkillReceipt` never substitutes for fresh `ObservationAdapter` sensing.
4. **Settling Confirmation on Cancel**: Active motion cancellation always executes `CANCELLING → block_motion → soft_stop → wait_until_settled → unlock` (escalating to `FAULT_STOP` on timeout).
5. **Zero Plaintext Secrets**: API keys live exclusively in encrypted `SecretStore`; external MCP tokens are persisted strictly as SHA-256 hashes; logs auto-redact secrets globally.

---

## Project Structure & Documentation Index

```text
vibe_rebot/
├── README.md / README_ZH.md     # Bilingual overview (English / Chinese)
├── AGENTS.md                    # AI coding agent quick-start & 8 hard invariants
├── configs/                     # Factory YAML templates (default, B601-DM/RS, MuJoCo, desk)
├── skills/builtin/              # Built-in progressive SKILL.md docs & workflow.json DAGs
├── src/rebot_agent/
│   ├── agent/                   # AgentGateway, standalone :8002 server, Pydantic AI / Claude Code / Codex / External adapters
│   ├── channels/                # Decoupled VoiceChannel, CliChannel, WebChannel
│   ├── context/                 # Explicit 6-section ContextBuilder & Local/MCP state sources
│   ├── memory/                  # Human-editable MEMORY.md persistent memory store (hot-reload, CJK+EN recall, secret scrubbing)
│   ├── mcp_server/              # Standalone RobotMcpServer (:8001/mcp & stdio), SHA-256 auth, RobotMcpClient
│   ├── robot_runtime/           # Headless RobotRuntime, ControlLease, HardwareProfileManager, Tools & SkillManager
│   ├── safety/                  # Isolated 60Hz SafetySupervisor, MotionGuard, WatchdogMonitor
│   ├── planner/ & executor/     # Deterministic DAG validator ($ref, hardware/calib gating) & TaskExecutor
│   ├── hardware/ & calibration/ # Mock / Seeed B601 / ROS 2 adapters & Mono/Stereo ChArUco calibration
│   ├── voice/ & models/ & api/  # ReSpeaker audio pipeline, BYOM ModelRouter (Pydantic AI / VLM), optional FastAPI
├── web/                         # Optional 8-page React + TypeScript + Vite console
├── tests/                       # Unit, integration, MCP/headless, hardware-gating & 2A/S1–S9 scenario tests
└── docs/                        # Engineering specifications & bilingual SVG architecture diagrams
```

### Engineering Documentation *(in-depth specs primarily written in Chinese)*

- [AI Agent Development Guide (AGENTS.md)](./AGENTS.md)
- [System Architecture Specification](./docs/architecture.md) · [Interactive Architecture Diagram](./docs/architecture_diagram.html)
- [Skill Self-Learning Guide (Framework · Principles · Usage)](./docs/skill_self_learning.md)
- [Directory Layout & Multi-Agent Ownership Map](./docs/directory_layout.md)
- [Data Structures & Coordinate Transforms](./docs/data_structures.md)
- [Module Interfaces & EventBus Contracts](./docs/module_interfaces.md)
- [REST / SSE / WebSocket / MCP API Reference](./docs/api.md)
- [Testing Standards & Quality Gates](./docs/testing_standards.md)
- [Multi-Agent Collaborative Workflow](./docs/multi_agent_workflow.md)
- [Skill Plugin SDK & Hot-Install Guide](./docs/skill_sdk_guide.md) · [AI Skill Authoring Guide (SKILL.md)](./.agents/skills/develop-rebot-skill/SKILL.md)
- [Remote Skill Hub Protocol](./docs/skill_registry_protocol.md)
- [Model Provider Integration Guide](./docs/model_provider_guide.md)
- [Real Hardware Integration & Layer-1 Safety Checklist](./docs/real_hardware_integration.md)
- [Known Limitations & Roadmap](./docs/limitations_and_roadmap.md)


## Adding a capability

Create one trusted tool directory with the CLI below. Restart the runtime after adding or deleting a tool. Knowledge and workflow skills live in `skills/builtin/<slug>/SKILL.md` and declare canonical IDs in `required_tools`. See the [SDK guide](docs/skill_sdk_guide.md) for audited installable packages and dependency rules.

```bash
uv run rebot-agent tool init my_tool
uv run rebot-agent skill init community.my_skill
uv run rebot-agent skill validate my_skills/community_my_skill
uv run rebot-agent skill pack my_skills/community_my_skill
```

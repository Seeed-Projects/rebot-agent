# ReBot skills

Each `builtin/<slug>/SKILL.md` declares its name, description, required tools and hardware in YAML front matter. Prefer canonical IDs when an MCP name is shared across modes. Optional workflows and resources stay beside the document. An executable package such as `b601-emotion` declares an audited entry point.

Atomic providers live in `src/rebot_agent/tools/`. See the [SDK guide](../docs/skill_sdk_guide.md) for scaffolding, safety checks and packaging.

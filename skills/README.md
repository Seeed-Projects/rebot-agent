# ReBot Skills

Each `builtin/<slug>/SKILL.md` declares its `name`, `description`, `required_tools`, and `required_hardware` in YAML front matter. Prefer canonical IDs when an MCP name is shared across modes.

## Decoupling & Co-location Rules

1. **Zero framework intrusion**: Adding, modifying, or deleting a skill MUST touch only its own directory (`skills/builtin/<slug>/` or `data/skills/custom/<slug>/`) — never modify unrelated framework core files or add central registration tables.
2. **Keep skill-only code & assets inside the skill folder**: Put optional `workflow.json`, `landmarks.json`, private Python modules/scripts (`skill.py`, `helper.py`, `scripts/`), and data assets (`motions/`, `assets/`) strictly inside that skill's directory, using package-relative imports (`from .helper import ...`). See [`builtin/b601-emotion/`](./builtin/b601-emotion/) for a complete self-contained executable skill example.

Atomic tool providers live in `src/rebot_agent/tools/builtin/<name>/`. See [`AGENTS.md`](../AGENTS.md), [`.agents/skills/develop-rebot-skill/SKILL.md`](../.agents/skills/develop-rebot-skill/SKILL.md), and [`docs/skill_sdk_guide.md`](../docs/skill_sdk_guide.md) for scaffolding, AST safety checks, and `.zip` packaging.

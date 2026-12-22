# Web capability management

Use `pnpm typecheck` and `pnpm build` from this directory. The console reads `GET /api/v1/tools` for names, canonical IDs, schemas, hardware status and MCP visibility. Keep those fields distinct. A visible management row may represent an offline tool.

Add providers under `src/rebot_agent/tools/builtin/` and skills under `skills/builtin/`. Restart after changing trusted Python packages. Refresh the catalog after plugin installation, removal or enablement changes. Show the server's reason when a skill is unavailable. Ordinary capabilities require no UI registration.

See the [SDK guide](../docs/skill_sdk_guide.md) and [API reference](../docs/api.md).

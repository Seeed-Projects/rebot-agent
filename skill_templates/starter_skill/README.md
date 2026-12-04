# 标准技能开发模板 (`custom.starter_wave`)

复制本目录即可开发你自己的机械臂技能，或者直接让 AI 编程 Agent 阅读 `.agents/skills/develop-rebot-skill/SKILL.md` 自动生成。

```bash
# 1. 静态校验（Manifest + AST 安全审计 + 入口加载）
uv run rebot-agent skill validate skill_templates/starter_skill

# 2. 打包为可上传的 .zip 文件
uv run rebot-agent skill pack skill_templates/starter_skill
```

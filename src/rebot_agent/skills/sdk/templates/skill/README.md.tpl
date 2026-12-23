# {name} (`{skill_id}`)

{description}

- 本技能专用的辅助模块、脚本（如 `helper.py`、`scripts/`）与数据资产请全部放在本目录内，并使用包内相对导入（`from .helper import ...`），严禁修改框架无关核心文件。
- 独立开发测试可放在本目录 `tests/`（或 `test_*.py`），执行 `pack` 与本地目录安装时会自动剥离测试文件。

```bash
uv run rebot-agent skill validate "{target_dir}"
uv run rebot-agent skill pack "{target_dir}"
```

# 远端技能服务器协议规范（ReBot Skill Hub Protocol v1.0）

为支持机械臂技能从自建/云端服务器发现、下载安装、版本升级及开发者上传发布，`rebot-agent` 预留了轻量、开放、静态托管友好的 **Skill Hub 协议**。

只要后端服务（甚至是纯 Nginx / OSS / GitHub Pages 静态目录 + 可选上传 API）满足下述规范，客户端在 `configs/default.yaml` 或 Web「技能管理 → 技能服务器」中填入地址即可无缝对接。

---

## 1. 技能目录索引接口（拉取商店列表）

- **请求**：`GET {registry_url}`（例如 `https://hub.example.com/index.json`）
- **可选鉴权**：`Authorization: Bearer <SKILL_REGISTRY_TOKEN>`（由后端 `SecretStore` 注入）
- **响应 JSON**：

```json
{
  "registry_name": "Seeed ReBot Official Skill Hub",
  "protocol_version": "1.0",
  "skills": [
    {
      "skill_id": "community.desk_tap",
      "name": "轻敲桌面提醒",
      "version": "0.1.0",
      "description": "在安全工作空间内轻幅度上下点触提醒用户休息。",
      "author": "rebot-community",
      "category": "emotion",
      "implementation_mode": "hybrid",
      "safety_level": "low_risk",
      "tags": ["reminder", "office"],
      "trigger_keywords": ["敲桌子", "敲两下", "桌面提醒"],
      "supported_models": ["B601-DM", "B601-RS", "mock"],
      "download_url": "packages/community.desk_tap-0.1.0.zip",
      "sha256": "<64-char hex sha256>",
      "min_framework_version": "0.1.0"
    }
  ]
}
```

- `download_url` 支持绝对 `https://...` URL 或相对于 `index.json` 的相对路径。
- 客户端下载 `.zip` 后**强制校验 `sha256`**，并执行 **Zip-Slip 防护 + AST 安全审计 + `BaseSkill` 入口校验**，全部通过后才持久化到 `data/installed_skills/` 并热注册。

---

## 2. 技能包上传发布接口（预留，供用户发布技能至服务器）

- **请求**：`POST {registry_publish_url}`（例如 `https://hub.example.com/api/v1/skills/publish`）
- **鉴权**：`Authorization: Bearer <TOKEN>`
- **请求体**：`multipart/form-data`
  - `package`: `.zip` 技能压缩包二进制文件
  - `skill_id` / `version` / `name` / `description`: 元数据字段
- **期望响应**（`HTTP 200 / 201`）：

```json
{
  "ok": true,
  "skill_id": "community.desk_tap",
  "version": "0.1.0",
  "sha256": "...",
  "download_url": "https://hub.example.com/packages/community.desk_tap-0.1.0.zip"
}
```

> **服务端建议校验**：服务端收到上传包后，建议同样执行一次 `rebot-agent skill validate`（校验 `skill.yaml` 与 AST 安全规则）、计算 `sha256`、审核 `implementation_mode`（`hardware` / `mock` / `hybrid`）后再写入 `index.json`。

---

## 3. 标准技能包 `.zip` 结构

```text
community.desk_tap-0.1.0.zip
├── skill.yaml        # 必选：技能元信息、入口类、实现模式与触发关键词
├── skill.py          # 必选：继承 BaseSkill 的技能实现
├── test_skill.py     # 可选：pytest 单元测试
└── README.md         # 可选：说明文档
```

## 4. 本地开箱体验示例商店

项目内置了一套完全符合本协议的本地示例商店 `examples/skill_hub/`（默认已配置在 `configs/default.yaml` 中）：

- `examples/skill_hub/index.json`
- `examples/skill_hub/packages/community.desk_tap-0.1.0.zip`（轻敲桌面提醒）
- `examples/skill_hub/packages/community.stretch_break-0.1.0.zip`（伸展放松互动）

后续上线正式服务器时，只需把 `skills.registry_url` 与 `skills.registry_publish_url` 改为正式 HTTP(S) 地址即可。

# 模型 Provider 开发与配置指南

`rebot-agent` 通过 `BaseModelProvider` 与 `ModelRouter` 统一纳管本地小模型、本地视觉/多模态模型、远端大模型及离线模拟模型，支持动态路由、熔断器、失败降级与断网本地运行。

## 1. 直接配置 OpenAI Compatible 服务（免写代码）

大多数本地与远端推理服务均兼容 OpenAI `/v1/chat/completions` 接口，直接在 `configs/*.yaml` 或 Web“模型管理”页面配置即可：

- **Ollama（PC / 边缘）**：`base_url: http://127.0.0.1:11434/v1`，`is_local: true`
- **vLLM / llama.cpp server**：`base_url: http://127.0.0.1:8001/v1`，`is_local: true`
- **RK3588 RKLLM Server**：`base_url: http://127.0.0.1:8080/v1`，`is_local: true`（见 `configs/rk3588_edge.yaml`）
- **OpenAI / DeepSeek / 通义千问 DashScope**：填写对应 `base_url`、`model_name` 与 `api_key_ref`（在 `.env` 或 Web 后台录入加密存储），`is_local: false`

## 2. 路由能力标签（`ModelCapability`）

| 能力标签 | 典型用途 | 推荐路由策略 |
|---|---|---|
| `intent_fast` | 意图分类与槽位识别 | 优先本地 SLM（低延迟） |
| `chat` | 日常闲聊与情绪陪伴 | 本地优先，远端兜底 |
| `planning` | 复杂多步 DAG 规划（如整理桌面） | 优先远端高能力模型，断网降级本地模型与确定性规则 |
| `replanning` | 执行失败或物体位移后的动态重规划 | 同 `planning` |
| `vision_local` | 实时视觉感知与检测 | 强制本地视觉模型 |
| `vision_semantic` | 复杂场景语义理解 | 远端 VLM 优先，本地多模态降级 |

## 3. 编写自定义模型 Provider

若需接入非 OpenAI 协议的专有 NPU/SDK 推理引擎（如原生 RKNN Python 推理），继承 `BaseModelProvider`（`src/rebot_agent/models/base.py`）：

```python
from rebot_agent.models.base import BaseModelProvider, ModelRequest, ModelResponse

class CustomRknnProvider(BaseModelProvider):
    async def complete(self, request: ModelRequest) -> ModelResponse:
        # 调用本地 NPU / 专有 SDK 完成推理，返回 ModelResponse
        ...

    async def test_connection(self) -> tuple[bool, str, float]:
        return True, "RKNN NPU 模型已加载", 1.2
```

在 `ModelRouter.upsert_provider()` 工厂分支注册该 `kind`，即可自动获得超时控制、熔断器、降级链、Web 连通性测试及延迟遥测能力。

"""OpenAI-compatible Model Provider (supports OpenAI, Gemini, DeepSeek, Qwen, SiliconFlow, Ollama, vLLM, RKLLM)."""

from __future__ import annotations

import time
from typing import Any

import httpx

from rebot_agent.core.config import ModelProviderConfig
from rebot_agent.core.secrets import SecretStore
from rebot_agent.models.anthropic_provider import extract_json_object
from rebot_agent.models.base import BaseModelProvider, ModelRequest, ModelResponse


class OpenAICompatibleProvider(BaseModelProvider):
    """Generic async OpenAI `/v1/chat/completions` provider for cloud & local endpoints."""

    def __init__(self, config: ModelProviderConfig, secrets: SecretStore) -> None:
        super().__init__(config)
        self._secrets = secrets

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        api_key = self._secrets.get_secret(self.config.api_key_ref) if self.config.api_key_ref else None
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _endpoint(self, suffix: str) -> str:
        base = self.config.base_url.rstrip("/")
        return f"{base}{suffix}"

    def _generation_params(self, max_tokens: int, temperature: float | None = None) -> dict[str, Any]:
        if self.config.vendor == "openai" and self.config.model_name.startswith("gpt-6"):
            return {"max_completion_tokens": max_tokens}
        params: dict[str, Any] = {"max_tokens": max_tokens}
        if temperature is not None:
            params["temperature"] = temperature
        return params

    async def complete(self, request: ModelRequest) -> ModelResponse:
        if not self.config.base_url:
            raise RuntimeError(f"Provider '{self.provider_id}' has empty base_url.")

        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": [m.model_dump() for m in request.messages],
            **self._generation_params(request.max_tokens, request.temperature),
            **self.config.extra_params,
        }
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}

        t0 = time.monotonic()
        async with httpx.AsyncClient(timeout=self.config.timeout_sec) as client:
            resp = await client.post(
                self._endpoint("/chat/completions"),
                headers=self._headers(),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.monotonic() - t0) * 1000.0

        choices = data.get("choices") or []
        content = choices[0]["message"]["content"] if choices else ""
        usage = data.get("usage") or {}
        parsed_json = extract_json_object(content) if request.json_mode and content else None

        return ModelResponse(
            provider_id=self.provider_id,
            model_name=self.config.model_name,
            content=content,
            parsed_json=parsed_json,
            latency_ms=round(latency_ms, 2),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            is_local=self.config.is_local,
        )

    async def test_connection(self) -> tuple[bool, str, float]:
        if not self.config.base_url:
            return False, "base_url 未配置", 0.0
        t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=min(self.config.timeout_sec, 8.0)) as client:
                resp = await client.get(self._endpoint("/models"), headers=self._headers())
                # Some compatible gateways do not implement GET /models; fallback to tiny chat ping
                if resp.status_code in (404, 405):
                    resp = await client.post(
                        self._endpoint("/chat/completions"),
                        headers=self._headers(),
                        json={
                            "model": self.config.model_name,
                            "messages": [{"role": "user", "content": "ping"}],
                            **self._generation_params(4),
                        },
                    )
            latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
            if resp.status_code < 400:
                return True, f"连接成功 (HTTP {resp.status_code})", latency_ms
            return False, f"服务返回 HTTP {resp.status_code}: {resp.text[:160]}", latency_ms
        except Exception as exc:
            latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
            return False, self._secrets.redact_text(f"连接失败: {exc}"), latency_ms

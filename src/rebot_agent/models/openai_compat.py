"""OpenAI-compatible Model Provider (supports OpenAI, Gemini, DeepSeek, Qwen, SiliconFlow, Ollama, vLLM, RKLLM)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from rebot_agent.core.config import ModelProviderConfig
from rebot_agent.core.secrets import SecretStore
from rebot_agent.models.anthropic_provider import extract_json_object
from rebot_agent.models.base import BaseModelProvider, ModelRequest, ModelResponse

_REAL_ASYNC_CLIENT = httpx.AsyncClient


class OpenAICompatibleProvider(BaseModelProvider):
    """Generic async OpenAI `/v1/chat/completions` provider for cloud & local endpoints."""

    def __init__(self, config: ModelProviderConfig, secrets: SecretStore) -> None:
        super().__init__(config)
        self._secrets = secrets
        self._http_client: httpx.AsyncClient | None = None
        self._http_loop: asyncio.AbstractEventLoop | None = None

    def _get_http_client(self, timeout: float) -> tuple[httpx.AsyncClient, bool]:
        """Return (client, should_close), reusing a keep-alive pool unless httpx.AsyncClient is patched."""
        cls = httpx.AsyncClient
        if not isinstance(cls, type) or cls is not _REAL_ASYNC_CLIENT:
            return cls(timeout=timeout), True
        loop = asyncio.get_running_loop()
        if self._http_client is None or self._http_client.is_closed or self._http_loop is not loop:
            self._http_client = cls(
                timeout=timeout,
                limits=httpx.Limits(
                    max_keepalive_connections=8,
                    max_connections=16,
                    keepalive_expiry=60.0,
                ),
            )
            self._http_loop = loop
        return self._http_client, False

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

    @staticmethod
    def _serialize_messages(request: ModelRequest) -> list[dict[str, Any]]:
        serialized: list[dict[str, Any]] = [m.model_dump() for m in request.messages]
        if not request.images_b64:
            return serialized
        target_idx = next(
            (idx for idx in range(len(serialized) - 1, -1, -1) if serialized[idx].get("role") == "user"),
            None,
        )
        if target_idx is None:
            serialized.append({"role": "user", "content": ""})
            target_idx = len(serialized) - 1
        text_content = str(serialized[target_idx].get("content") or "")
        blocks: list[dict[str, Any]] = [{"type": "text", "text": text_content}]
        for b64 in request.images_b64:
            if not b64:
                continue
            url = b64 if b64.startswith("data:") else f"data:image/jpeg;base64,{b64}"
            blocks.append({"type": "image_url", "image_url": {"url": url}})
        serialized[target_idx]["content"] = blocks
        return serialized

    async def complete(self, request: ModelRequest) -> ModelResponse:
        if not self.config.base_url:
            raise RuntimeError(f"Provider '{self.provider_id}' has empty base_url.")

        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": self._serialize_messages(request),
            **self._generation_params(request.max_tokens, request.temperature),
            **self.config.extra_params,
        }
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}

        t0 = time.monotonic()
        client, should_close = self._get_http_client(self.config.timeout_sec)
        try:
            resp = await client.post(
                self._endpoint("/chat/completions"),
                headers=self._headers(),
                json=payload,
                timeout=self.config.timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
        finally:
            if should_close:
                await client.aclose()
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

    async def stream_complete(self, request: ModelRequest) -> AsyncIterator[str]:
        if not self.config.base_url:
            raise RuntimeError(f"Provider '{self.provider_id}' has empty base_url.")

        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": self._serialize_messages(request),
            "stream": True,
            **self._generation_params(request.max_tokens, request.temperature),
            **self.config.extra_params,
        }
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}

        client, should_close = self._get_http_client(self.config.timeout_sec)
        try:
            async with client.stream(
                "POST",
                self._endpoint("/chat/completions"),
                headers=self._headers(),
                json=payload,
                timeout=self.config.timeout_sec,
            ) as resp:
                resp.raise_for_status()
                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if not body or body == "[DONE]":
                        break
                    try:
                        chunk = json.loads(body)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content")
                    if isinstance(text, str) and text:
                        yield text
        finally:
            if should_close:
                await client.aclose()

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

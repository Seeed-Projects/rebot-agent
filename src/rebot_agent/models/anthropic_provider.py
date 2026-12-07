"""Native Anthropic Claude Messages API provider (`kind="anthropic"`)."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx

from rebot_agent.core.config import ModelProviderConfig
from rebot_agent.core.secrets import SecretStore
from rebot_agent.models.base import BaseModelProvider, ModelRequest, ModelResponse


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse raw JSON or JSON fenced inside ```json ... ``` blocks."""
    raw = text.strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if match:
        try:
            parsed = json.loads(match.group(1))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


class AnthropicProvider(BaseModelProvider):
    """Async Anthropic Claude `/v1/messages` provider."""

    DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
    ANTHROPIC_VERSION = "2023-06-01"

    def __init__(self, config: ModelProviderConfig, secrets: SecretStore) -> None:
        super().__init__(config)
        self._secrets = secrets

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": self.ANTHROPIC_VERSION,
        }
        api_key = self._secrets.get_secret(self.config.api_key_ref) if self.config.api_key_ref else None
        if api_key:
            headers["x-api-key"] = api_key
        return headers

    def _endpoint(self, suffix: str) -> str:
        base = (self.config.base_url or self.DEFAULT_BASE_URL).rstrip("/")
        return f"{base}{suffix}"

    async def complete(self, request: ModelRequest) -> ModelResponse:
        system_parts: list[str] = []
        messages: list[dict[str, str]] = []
        for msg in request.messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                role = "assistant" if msg.role == "assistant" else "user"
                messages.append({"role": role, "content": msg.content})
        if not messages:
            messages = [{"role": "user", "content": "Hello"}]

        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "max_tokens": request.max_tokens,
            "messages": messages,
        }
        if not self.config.model_name.startswith(("claude-opus-5-", "claude-sonnet-5-", "claude-haiku-5-")):
            payload["temperature"] = request.temperature
        payload.update(self.config.extra_params)
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        t0 = time.monotonic()
        async with httpx.AsyncClient(timeout=self.config.timeout_sec) as client:
            resp = await client.post(
                self._endpoint("/messages"),
                headers=self._headers(),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.monotonic() - t0) * 1000.0

        content_blocks = data.get("content") or []
        text_parts = [
            str(b.get("text", ""))
            for b in content_blocks
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        content = "\n".join(p for p in text_parts if p).strip()
        usage = data.get("usage") or {}
        parsed_json = extract_json_object(content) if request.json_mode else None

        return ModelResponse(
            provider_id=self.provider_id,
            model_name=self.config.model_name,
            content=content,
            parsed_json=parsed_json,
            latency_ms=round(latency_ms, 2),
            prompt_tokens=int(usage.get("input_tokens", 0)),
            completion_tokens=int(usage.get("output_tokens", 0)),
            is_local=self.config.is_local,
        )

    async def test_connection(self) -> tuple[bool, str, float]:
        api_key = self._secrets.get_secret(self.config.api_key_ref) if self.config.api_key_ref else None
        if not api_key:
            return False, "请先填写 Anthropic API Key", 0.0
        t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=min(self.config.timeout_sec, 8.0)) as client:
                resp = await client.get(self._endpoint("/models"), headers=self._headers())
            latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
            if resp.status_code < 400:
                return True, f"Claude 连接成功 (HTTP {resp.status_code})", latency_ms
            return False, f"Claude 返回 HTTP {resp.status_code}: {resp.text[:160]}", latency_ms
        except Exception as exc:
            latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
            return False, self._secrets.redact_text(f"连接失败: {exc}"), latency_ms

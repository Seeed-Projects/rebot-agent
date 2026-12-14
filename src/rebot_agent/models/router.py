"""ModelRouter: dynamic local/cloud routing, circuit breaking, offline degradation, and audit metrics."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from rebot_agent.core.config import AppConfig, ModelProviderConfig
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.core.secrets import SecretStore
from rebot_agent.models.anthropic_provider import AnthropicProvider
from rebot_agent.models.base import (
    BaseModelProvider,
    ModelCapability,
    ModelRequest,
    ModelResponse,
)
from rebot_agent.models.health import ProviderHealthState
from rebot_agent.models.mock_provider import MockModelProvider
from rebot_agent.models.openai_compat import OpenAICompatibleProvider

logger = logging.getLogger("rebot_agent.models.router")


class ModelRouter:
    """Routes requests across local SLMs, remote LLMs, and mock fallbacks with resilience."""

    def __init__(
        self,
        config: AppConfig,
        secrets: SecretStore,
        event_bus: EventBus,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self._config = config
        self._secrets = secrets
        self._event_bus = event_bus
        self._metrics = metrics

        self._providers: dict[str, BaseModelProvider] = {}
        self._health: dict[str, ProviderHealthState] = {}
        self._routing: dict[str, list[str]] = {
            k: list(v) for k, v in config.models.routing.items()
        }
        self._network_online: bool = True

        for pcfg in config.models.providers:
            self.upsert_provider(pcfg)

    @property
    def network_online(self) -> bool:
        return self._network_online

    def set_network_online(self, online: bool) -> None:
        """Toggle network availability (used by health monitor or offline simulation tests)."""
        self._network_online = online

    def upsert_provider(self, cfg: ModelProviderConfig) -> None:
        if cfg.kind == "openai_compat":
            provider: BaseModelProvider = OpenAICompatibleProvider(cfg, self._secrets)
        elif cfg.kind == "anthropic":
            provider = AnthropicProvider(cfg, self._secrets)
        else:
            provider = MockModelProvider(cfg)
        self._providers[cfg.provider_id] = provider
        if cfg.provider_id not in self._health:
            self._health[cfg.provider_id] = ProviderHealthState(
                cfg.provider_id,
                failure_threshold=self._config.models.circuit_breaker_failures,
                cooldown_sec=self._config.models.circuit_breaker_cooldown_sec,
            )
        else:
            # Updating provider config/key/model should clear any stale circuit-breaker cooldown.
            self._health[cfg.provider_id].reset()

    def promote_provider_in_routing(self, provider_id: str, capabilities: list[str]) -> dict[str, list[str]]:
        """Prepend provider_id to the routing chain of each capability it supports."""
        for cap in capabilities:
            cur = [pid for pid in self._routing.get(cap, []) if pid != provider_id]
            self._routing[cap] = [provider_id, *cur]
        return self.routing_table()

    def export_state(self) -> dict[str, Any]:
        """Export non-secret providers & routing for YAML persistence."""
        return {
            "providers": [p.config.model_dump() for p in self._providers.values()],
            "routing": self.routing_table(),
        }

    def load_state(self, providers: list[ModelProviderConfig], routing: dict[str, list[str]]) -> None:
        """Replace active providers and routing from persisted config."""
        self._providers.clear()
        self._health.clear()
        for pcfg in providers:
            self.upsert_provider(pcfg)
        self._routing = {k: list(v) for k, v in routing.items()}

    def remove_provider(self, provider_id: str) -> bool:
        removed = self._providers.pop(provider_id, None) is not None
        self._health.pop(provider_id, None)
        for cap, order in self._routing.items():
            self._routing[cap] = [pid for pid in order if pid != provider_id]
        return removed

    def get_provider(self, provider_id: str) -> BaseModelProvider | None:
        return self._providers.get(provider_id)

    def update_routing(self, routing: dict[str, list[str]]) -> dict[str, list[str]]:
        self._routing = {k: list(v) for k, v in routing.items()}
        return dict(self._routing)

    def list_providers(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for pid, provider in self._providers.items():
            cfg = provider.config
            rows.append(
                {
                    **cfg.model_dump(),
                    "api_key_masked": self._secrets.get_masked(cfg.api_key_ref) if cfg.api_key_ref else "",
                    "has_api_key": self._secrets.has_secret(cfg.api_key_ref) if cfg.api_key_ref else False,
                    "health": self._health[pid].to_dict(),
                }
            )
        return rows

    def routing_table(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in self._routing.items()}

    def _candidate_chain(self, capability: ModelCapability, *, prefer_local: bool = False) -> list[BaseModelProvider]:
        configured_order = self._routing.get(capability.value, [])
        seen: set[str] = set()
        candidates: list[BaseModelProvider] = []

        for pid in configured_order:
            prov = self._providers.get(pid)
            if prov is None or not prov.config.enabled:
                continue
            if not self._network_online and not prov.config.is_local:
                continue
            if capability.value not in prov.config.capabilities:
                continue
            candidates.append(prov)
            seen.add(pid)

        # Append any remaining enabled capable providers sorted by priority
        extras = [
            p
            for pid, p in self._providers.items()
            if pid not in seen
            and p.config.enabled
            and capability.value in p.config.capabilities
            and (self._network_online or p.config.is_local)
        ]
        extras.sort(key=lambda p: p.config.priority)
        candidates.extend(extras)

        if prefer_local:
            candidates.sort(key=lambda p: (0 if p.config.is_local else 1))
        return candidates

    def primary_provider(
        self, capability: ModelCapability, *, prefer_local: bool = False
    ) -> BaseModelProvider | None:
        """Return the highest-priority currently healthy provider for a capability."""
        for provider in self._candidate_chain(capability, prefer_local=prefer_local):
            if self._health[provider.provider_id].is_available():
                return provider
        return None

    def primary_is_local(self, capability: ModelCapability, *, prefer_local: bool = False) -> bool:
        prov = self.primary_provider(capability, prefer_local=prefer_local)
        return bool(prov is not None and prov.config.is_local)

    async def complete(
        self,
        request: ModelRequest,
        *,
        prefer_local: bool = False,
    ) -> ModelResponse:
        candidates = self._candidate_chain(request.capability, prefer_local=prefer_local)
        if not candidates:
            raise RuntimeError(
                f"No available model provider for capability '{request.capability.value}' "
                f"(network_online={self._network_online})."
            )

        errors: list[str] = []
        primary_id = candidates[0].provider_id

        for idx, provider in enumerate(candidates):
            health = self._health[provider.provider_id]
            if not health.is_available():
                errors.append(f"{provider.provider_id}: circuit_open")
                continue

            max_tries = 1 + max(0, provider.config.max_retries)
            for attempt in range(max_tries):
                t0 = time.monotonic()
                try:
                    resp = await asyncio.wait_for(
                        provider.complete(request),
                        timeout=provider.config.timeout_sec,
                    )
                    dur_ms = (time.monotonic() - t0) * 1000.0
                    health.record_success(dur_ms)
                    resp.fallback_used = provider.provider_id != primary_id or idx > 0
                    if self._metrics is not None:
                        self._metrics.observe(f"model_latency_{request.capability.value}_ms", dur_ms, unit="ms")
                    await self._event_bus.publish(
                        "model.completed",
                        {
                            "provider_id": provider.provider_id,
                            "model_name": provider.config.model_name,
                            "capability": request.capability.value,
                            "latency_ms": round(dur_ms, 2),
                            "is_local": provider.config.is_local,
                            "fallback_used": resp.fallback_used,
                        },
                        source="model_router",
                        priority=40,
                    )
                    return resp
                except Exception as exc:
                    safe_err = self._secrets.redact_text(str(exc))
                    health.record_failure(safe_err)
                    errors.append(f"{provider.provider_id}(try {attempt + 1}): {safe_err}")
                    logger.warning(
                        "Model provider %s failed for %s: %s",
                        provider.provider_id,
                        request.capability.value,
                        safe_err,
                    )
                    if not health.is_available():
                        break
                    if attempt + 1 < max_tries:
                        await asyncio.sleep(0.05 * (attempt + 1))

        raise RuntimeError(
            f"All providers failed for '{request.capability.value}': " + "; ".join(errors)
        )

    async def stream_complete(
        self,
        request: ModelRequest,
        *,
        prefer_local: bool = False,
    ) -> AsyncIterator[str]:
        """Stream incremental text tokens from the highest-priority healthy provider."""
        candidates = self._candidate_chain(request.capability, prefer_local=prefer_local)
        if not candidates:
            raise RuntimeError(
                f"No available model provider for capability '{request.capability.value}' "
                f"(network_online={self._network_online})."
            )

        errors: list[str] = []
        primary_id = candidates[0].provider_id

        for idx, provider in enumerate(candidates):
            health = self._health[provider.provider_id]
            if not health.is_available():
                errors.append(f"{provider.provider_id}: circuit_open")
                continue

            max_tries = 1 + max(0, provider.config.max_retries)
            for attempt in range(max_tries):
                t0 = time.monotonic()
                emitted_any = False
                first_token_ms: float | None = None
                try:
                    async with asyncio.timeout(provider.config.timeout_sec):
                        async for delta in provider.stream_complete(request):
                            if not delta:
                                continue
                            if not emitted_any:
                                emitted_any = True
                                first_token_ms = round((time.monotonic() - t0) * 1000.0, 2)
                                if self._metrics is not None:
                                    self._metrics.observe(
                                        f"model_ttft_{request.capability.value}_ms",
                                        first_token_ms,
                                        unit="ms",
                                    )
                            yield delta
                    dur_ms = (time.monotonic() - t0) * 1000.0
                    health.record_success(dur_ms)
                    fallback_used = provider.provider_id != primary_id or idx > 0
                    if self._metrics is not None:
                        self._metrics.observe(
                            f"model_latency_{request.capability.value}_ms", dur_ms, unit="ms"
                        )
                    await self._event_bus.publish(
                        "model.completed",
                        {
                            "provider_id": provider.provider_id,
                            "model_name": provider.config.model_name,
                            "capability": request.capability.value,
                            "latency_ms": round(dur_ms, 2),
                            "first_token_ms": first_token_ms,
                            "is_local": provider.config.is_local,
                            "fallback_used": fallback_used,
                            "streamed": True,
                        },
                        source="model_router",
                        priority=40,
                    )
                    return
                except Exception as exc:
                    safe_err = self._secrets.redact_text(str(exc))
                    health.record_failure(safe_err)
                    errors.append(f"{provider.provider_id}(try {attempt + 1}): {safe_err}")
                    logger.warning(
                        "Model provider %s stream failed for %s: %s",
                        provider.provider_id,
                        request.capability.value,
                        safe_err,
                    )
                    if emitted_any:
                        raise RuntimeError(
                            f"Stream interrupted mid-response from '{provider.provider_id}': {safe_err}"
                        ) from exc
                    if not health.is_available():
                        break
                    if attempt + 1 < max_tries:
                        await asyncio.sleep(0.05 * (attempt + 1))

        raise RuntimeError(
            f"All providers failed for '{request.capability.value}': " + "; ".join(errors)
        )

    async def test_provider(self, provider_id: str) -> dict[str, Any]:
        provider = self._providers.get(provider_id)
        if provider is None:
            raise KeyError(f"Provider '{provider_id}' not found.")
        ok, msg, latency_ms = await provider.test_connection()
        if ok:
            self._health[provider_id].record_success(latency_ms)
        else:
            self._health[provider_id].record_failure(msg)
        return {
            "provider_id": provider_id,
            "ok": ok,
            "message": msg,
            "latency_ms": latency_ms,
            "health": self._health[provider_id].to_dict(),
        }

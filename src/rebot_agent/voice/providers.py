"""Built-in local/mock, Edge-TTS, and OpenAI-compatible remote voice providers."""

from __future__ import annotations

import asyncio
import base64
import io
import math
import struct
import threading
import time
import wave
from collections.abc import AsyncIterator
from typing import Any

import httpx

from rebot_agent.core.secrets import SecretStore
from rebot_agent.voice.base import (
    SttProvider,
    SttResult,
    TtsChunk,
    TtsProvider,
    VadProvider,
    WakeWordProvider,
)

_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _generate_tone_wav_b64(duration_sec: float = 0.08, freq_hz: float = 520.0, rate: int = 16000) -> str:
    """Generate a valid minimal WAV tone clip (for offline/mock TTS browser playback & tests)."""
    n_samples = max(1, int(rate * duration_sec))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(4000 * math.sin(2.0 * math.pi * freq_hz * i / rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def pcm16_rms(pcm_bytes: bytes) -> float:
    """Compute RMS energy of 16-bit signed little-endian PCM bytes."""
    if len(pcm_bytes) < 4:
        return 0.0
    count = len(pcm_bytes) // 2
    samples = struct.unpack(f"<{count}h", pcm_bytes[: count * 2])
    return math.sqrt(sum(s * s for s in samples) / max(1, count))


class EnergyVadProvider(VadProvider):
    """Lightweight RMS energy VAD for 16-bit PCM audio (RK3588 & PC friendly)."""

    def __init__(self, threshold_rms: float = 450.0) -> None:
        self._threshold = threshold_rms

    @property
    def name(self) -> str:
        return "energy_vad"

    @property
    def threshold_rms(self) -> float:
        return self._threshold

    def is_speech(self, pcm_bytes: bytes) -> bool:
        return pcm16_rms(pcm_bytes) >= self._threshold

    def health_info(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "ok": True,
            "ready": True,
            "threshold_rms": self._threshold,
            "message": f"RMS 能量 VAD 就绪 (阈值 {self._threshold:.0f})",
        }


class MockVadProvider(VadProvider):
    @property
    def name(self) -> str:
        return "mock_vad"

    def is_speech(self, pcm_bytes: bytes) -> bool:
        return len(pcm_bytes) > 0 and any(b != 0 for b in pcm_bytes[:64])

    def health_info(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "ok": True,
            "ready": True,
            "message": "Mock VAD 就绪",
        }


class KeywordWakeWordProvider(WakeWordProvider):
    @property
    def name(self) -> str:
        return "mock_wake"

    def detect(self, transcript: str, wake_words: list[str]) -> tuple[bool, str]:
        text = transcript.strip()
        low = text.lower()
        for w in wake_words:
            wl = w.strip().lower()
            if wl and wl in low:
                idx = low.find(wl)
                cleaned = (text[:idx] + text[idx + len(w) :]).strip(" ，,。!！:：")
                return True, cleaned or text
        return False, text


class MockSttProvider(SttProvider):
    """Offline mock STT supporting UTF-8 simulated audio payloads or explicit hint_text."""

    @property
    def name(self) -> str:
        return "mock_stt"

    async def transcribe(
        self, audio_bytes: bytes, *, language: str = "zh-CN", hint_text: str | None = None
    ) -> SttResult:
        t0 = time.monotonic()
        if hint_text:
            text = hint_text.strip()
        else:
            try:
                decoded = audio_bytes.decode("utf-8").strip()
                text = decoded if decoded.isprintable() and decoded else "帮我整理一下桌面"
            except UnicodeDecodeError:
                text = "帮我整理一下桌面"
        return SttResult(
            text=text,
            confidence=0.96,
            language=language,
            latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
            provider=self.name,
        )

    async def test_connection(self) -> tuple[bool, str, float]:
        return True, "Mock 本地 STT 就绪", 0.4


async def _check_voice_response(resp: httpx.Response, service: str) -> None:
    if resp.status_code == 429:
        await resp.aread()
        try:
            payload = resp.json()
        except ValueError:
            payload = None
        error = payload.get("error") if isinstance(payload, dict) else None
        code = error.get("code") if isinstance(error, dict) else None
        if code in ("credit_balance_exhausted", "insufficient_quota"):
            raise RuntimeError(f"{service} 服务额度不足（HTTP 429，{code}），请检查该 Key 所属项目的余额和额度。")
        raise RuntimeError(f"{service} 服务返回 HTTP 429，请检查请求频率和项目额度。")
    resp.raise_for_status()


class OpenAICompatSttProvider(SttProvider):
    """OpenAI-compatible `/audio/transcriptions` provider (OpenAI Whisper, SiliconFlow, Groq, local Whisper)."""

    def __init__(
        self,
        base_url: str,
        api_key_ref: str,
        secrets: SecretStore,
        model: str = "whisper-1",
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key_ref = api_key_ref
        self._secrets = secrets
        self._model = model or "whisper-1"
        self._http_client: httpx.AsyncClient | None = None
        self._http_loop: asyncio.AbstractEventLoop | None = None

    def _get_http_client(self, timeout: float = 25.0) -> tuple[httpx.AsyncClient, bool]:
        cls = httpx.AsyncClient
        if not isinstance(cls, type) or cls is not _REAL_ASYNC_CLIENT:
            return cls(timeout=timeout), True
        loop = asyncio.get_running_loop()
        if self._http_client is None or self._http_client.is_closed or self._http_loop is not loop:
            self._http_client = cls(
                timeout=timeout,
                limits=httpx.Limits(max_keepalive_connections=6, max_connections=12, keepalive_expiry=60.0),
            )
            self._http_loop = loop
        return self._http_client, False

    @property
    def name(self) -> str:
        return "openai_compat_stt"

    def _headers(self) -> dict[str, str]:
        key = self._secrets.get_secret(self._api_key_ref) if self._api_key_ref else None
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def transcribe(
        self, audio_bytes: bytes, *, language: str = "zh-CN", hint_text: str | None = None
    ) -> SttResult:
        if not self._base_url:
            raise RuntimeError("STT API Base URL 未配置，请在语音服务页选择厂商或填写地址。")
        if not audio_bytes:
            if hint_text:
                # Text-only smoke test without microphone audio
                return SttResult(
                    text=hint_text.strip(),
                    confidence=0.95,
                    language=language,
                    latency_ms=0.5,
                    provider=f"{self.name} (hint)",
                )
            raise RuntimeError("未收到音频数据，请使用 ReSpeaker 录音或提供测试音频。")

        t0 = time.monotonic()
        files = {"file": ("audio.wav", audio_bytes, "audio/wav")}
        data: dict[str, str] = {"model": self._model}
        if language:
            data["language"] = language.split("-")[0]
        client, should_close = self._get_http_client(25.0)
        try:
            resp = await client.post(
                f"{self._base_url}/audio/transcriptions",
                headers=self._headers(),
                files=files,
                data=data,
                timeout=25.0,
            )
            await _check_voice_response(resp, "STT")
            payload = resp.json()
        finally:
            if should_close:
                await client.aclose()
        return SttResult(
            text=str(payload.get("text", "")).strip(),
            confidence=0.95,
            language=language,
            latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
            provider=f"{self.name}:{self._model}",
        )

    async def test_connection(self) -> tuple[bool, str, float]:
        if not self._base_url:
            return False, "STT API Base URL 未配置", 0.0
        t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(f"{self._base_url}/models", headers=self._headers())
            ms = round((time.monotonic() - t0) * 1000.0, 2)
            if resp.status_code < 400:
                return True, f"连接成功 ({self._model}, HTTP {resp.status_code})", ms
            if resp.status_code in (401, 403):
                return False, f"鉴权失败 (HTTP {resp.status_code})，请检查 STT API Key", ms
            return False, f"服务返回 HTTP {resp.status_code}: {resp.text[:120]}", ms
        except Exception as exc:
            return False, self._secrets.redact_text(str(exc)), round((time.monotonic() - t0) * 1000.0, 2)


class MockTtsProvider(TtsProvider):
    """Streaming offline Mock TTS producing valid browser-playable WAV chunks."""

    @property
    def name(self) -> str:
        return "mock_tts"

    async def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> AsyncIterator[TtsChunk]:
        t0 = time.monotonic()
        segments = [seg.strip() for seg in text.replace("。", "。|").split("|") if seg.strip()]
        if not segments:
            segments = [text or "收到"]

        for idx, seg in enumerate(segments):
            if cancel_event is not None and cancel_event.is_set():
                return
            await asyncio.sleep(0.004)
            first_ms = round((time.monotonic() - t0) * 1000.0, 3) if idx == 0 else None
            yield TtsChunk(
                seq=idx,
                audio_b64=_generate_tone_wav_b64(duration_sec=0.05, freq_hz=480.0 + idx * 40.0),
                mime_type="audio/wav",
                text_segment=seg,
                is_final=(idx == len(segments) - 1),
                first_chunk_latency_ms=first_ms,
            )

    async def test_connection(self) -> tuple[bool, str, float]:
        return True, "Mock 流式 TTS 就绪", 0.4


class EdgeTtsProvider(TtsProvider):
    """Free Microsoft Edge neural TTS (no API key required, great Chinese voices)."""

    def __init__(self, voice: str = "zh-CN-XiaoxiaoNeural") -> None:
        self._voice = voice or "zh-CN-XiaoxiaoNeural"

    @property
    def name(self) -> str:
        return "edge_tts"

    async def synthesize_audio_stream(
        self,
        text: str,
        *,
        preferred_format: str = "pcm",
        cancel_event: threading.Event | None = None,
    ) -> AsyncIterator[tuple[bytes, str]]:
        import edge_tts

        _ = preferred_format
        clean = text.strip() or "收到"
        communicate = edge_tts.Communicate(clean, voice=self._voice)
        yielded = False
        async for event in communicate.stream():
            if cancel_event is not None and cancel_event.is_set():
                return
            if event.get("type") == "audio":
                chunk_bytes = event.get("data")
                if isinstance(chunk_bytes, (bytes, bytearray)) and chunk_bytes:
                    yielded = True
                    yield bytes(chunk_bytes), "audio/mpeg"
        if not yielded:
            raise RuntimeError("Edge TTS 未返回音频数据。")

    async def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> AsyncIterator[TtsChunk]:
        clean = text.strip() or "收到"
        t0 = time.monotonic()
        buf = bytearray()
        async for raw, _mime in self.synthesize_audio_stream(clean, cancel_event=cancel_event):
            buf.extend(raw)
        if cancel_event is not None and cancel_event.is_set():
            return
        if not buf:
            raise RuntimeError("Edge TTS 未返回音频数据。")
        first_ms = round((time.monotonic() - t0) * 1000.0, 3)
        yield TtsChunk(
            seq=0,
            audio_b64=base64.b64encode(bytes(buf)).decode("ascii"),
            mime_type="audio/mpeg",
            text_segment=clean,
            is_final=True,
            first_chunk_latency_ms=first_ms,
        )

    async def test_connection(self) -> tuple[bool, str, float]:
        t0 = time.monotonic()
        try:
            import edge_tts

            comm = edge_tts.Communicate("测试", voice=self._voice)
            got_audio = False
            async for ev in comm.stream():
                if ev.get("type") == "audio" and ev.get("data"):
                    got_audio = True
                    break
            ms = round((time.monotonic() - t0) * 1000.0, 2)
            if got_audio:
                return True, f"Edge TTS 就绪 ({self._voice})", ms
            return False, "Edge TTS 未返回音频", ms
        except Exception as exc:
            return False, f"Edge TTS 不可用: {exc}", round((time.monotonic() - t0) * 1000.0, 2)


class OpenAICompatTtsProvider(TtsProvider):
    """OpenAI-compatible `/audio/speech` streaming TTS provider (OpenAI, SiliconFlow CosyVoice, custom)."""

    def __init__(
        self,
        base_url: str,
        api_key_ref: str,
        secrets: SecretStore,
        model: str = "tts-1",
        voice: str = "alloy",
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key_ref = api_key_ref
        self._secrets = secrets
        self._model = model or "tts-1"
        self._voice = voice or "alloy"
        self._http_client: httpx.AsyncClient | None = None
        self._http_loop: asyncio.AbstractEventLoop | None = None

    def _get_http_client(self, timeout: float = 25.0) -> tuple[httpx.AsyncClient, bool]:
        cls = httpx.AsyncClient
        if not isinstance(cls, type) or cls is not _REAL_ASYNC_CLIENT:
            return cls(timeout=timeout), True
        loop = asyncio.get_running_loop()
        if self._http_client is None or self._http_client.is_closed or self._http_loop is not loop:
            self._http_client = cls(
                timeout=timeout,
                limits=httpx.Limits(max_keepalive_connections=6, max_connections=12, keepalive_expiry=60.0),
            )
            self._http_loop = loop
        return self._http_client, False

    @property
    def name(self) -> str:
        return "openai_compat_tts"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        key = self._secrets.get_secret(self._api_key_ref) if self._api_key_ref else None
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    async def synthesize_audio_stream(
        self,
        text: str,
        *,
        preferred_format: str = "pcm",
        cancel_event: threading.Event | None = None,
    ) -> AsyncIterator[tuple[bytes, str]]:
        if not self._base_url:
            raise RuntimeError("TTS API Base URL 未配置，请在语音服务页选择厂商或填写地址。")
        _ = preferred_format
        mime_type = "audio/mpeg"
        client, should_close = self._get_http_client(25.0)
        try:
            async with client.stream(
                "POST",
                f"{self._base_url}/audio/speech",
                headers=self._headers(),
                json={
                    "model": self._model,
                    "voice": self._voice,
                    "input": text,
                    "response_format": "mp3",
                },
                timeout=25.0,
            ) as resp:
                await _check_voice_response(resp, "TTS")
                ct = resp.headers.get("content-type", "")
                if "wav" in ct:
                    mime_type = "audio/wav"
                elif "mpeg" in ct or "mp3" in ct:
                    mime_type = "audio/mpeg"
                async for raw in resp.aiter_bytes(chunk_size=4096):
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    if raw:
                        yield raw, mime_type
        finally:
            if should_close:
                await client.aclose()

    async def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> AsyncIterator[TtsChunk]:
        t0 = time.monotonic()
        buf = bytearray()
        mime_type = "audio/mpeg"
        async for raw, ct in self.synthesize_audio_stream(text, cancel_event=cancel_event):
            mime_type = ct
            buf.extend(raw)
        if cancel_event is not None and cancel_event.is_set():
            return
        first_ms = round((time.monotonic() - t0) * 1000.0, 3)
        yield TtsChunk(
            seq=0,
            audio_b64=base64.b64encode(bytes(buf)).decode("ascii"),
            mime_type=mime_type,
            text_segment=text,
            is_final=True,
            first_chunk_latency_ms=first_ms,
        )

    async def test_connection(self) -> tuple[bool, str, float]:
        if not self._base_url:
            return False, "TTS API Base URL 未配置", 0.0
        t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(f"{self._base_url}/models", headers=self._headers())
            ms = round((time.monotonic() - t0) * 1000.0, 2)
            if resp.status_code < 400:
                return True, f"连接成功 ({self._model} / {self._voice}, HTTP {resp.status_code})", ms
            if resp.status_code in (401, 403):
                return False, f"鉴权失败 (HTTP {resp.status_code})，请检查 TTS API Key", ms
            return False, f"服务返回 HTTP {resp.status_code}: {resp.text[:120]}", ms
        except Exception as exc:
            return False, self._secrets.redact_text(str(exc)), round((time.monotonic() - t0) * 1000.0, 2)

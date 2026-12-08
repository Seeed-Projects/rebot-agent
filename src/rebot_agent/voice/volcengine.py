"""Volcengine Doubao Speech V3 providers using the speech console API key."""

from __future__ import annotations

import asyncio
import base64
import gzip
import io
import json
import logging
import threading
import time
import uuid
import wave
from abc import abstractmethod
from collections.abc import AsyncIterator
from contextlib import suppress
from urllib.parse import urlsplit

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from rebot_agent.core.secrets import SecretStore
from rebot_agent.voice.audio_io import pcm_to_wav_bytes
from rebot_agent.voice.base import LiveSttSession, SttProvider, SttResult, TtsChunk, TtsProvider

logger = logging.getLogger("rebot_agent.voice.volcengine")

_REAL_ASYNC_CLIENT = httpx.AsyncClient
_SAUC_RESOURCES = ("volc.seedasr.sauc.duration", "volc.seedasr.sauc.concurrent")
_LIVE_CHUNK_BYTES = 6400  # 200ms at 16kHz 16-bit mono PCM


class _VolcengineSpeech:
    def __init__(self, base_url: str, key_ref: str, secrets: SecretStore, resource: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.key_ref = key_ref
        self.secrets = secrets
        self.resource = resource
        self._http_client: httpx.AsyncClient | None = None
        self._http_loop: asyncio.AbstractEventLoop | None = None

    def _get_http_client(self, timeout: float = 30.0) -> tuple[httpx.AsyncClient, bool]:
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

    def headers(self) -> dict[str, str]:
        key = self.secrets.get_secret(self.key_ref)
        if not key:
            raise RuntimeError("请先保存火山引擎豆包语音新版控制台的 API Key。")
        return {"X-Api-Key": key, "X-Api-Resource-Id": self.resource, "X-Api-Request-Id": str(uuid.uuid4())}

    @abstractmethod
    async def _probe(self) -> None: ...

    async def test_connection(self) -> tuple[bool, str, float]:
        start = time.monotonic()
        try:
            await self._probe()
        except Exception as exc:
            return False, self.secrets.redact_text(str(exc)), round((time.monotonic() - start) * 1000, 2)
        return True, f"火山引擎语音资源可用（{self.resource}）", round((time.monotonic() - start) * 1000, 2)


def _asr_packet(kind: int, flags: int, serialization: int, payload: bytes) -> bytes:
    compressed = gzip.compress(payload)
    header = bytes((0x11, kind << 4 | flags, serialization << 4 | 1, 0))
    return header + len(compressed).to_bytes(4, "big") + compressed


def _asr_response(frame: bytes) -> tuple[bool, dict]:
    if len(frame) < 8:
        raise ValueError("火山 ASR 响应头不完整。")
    kind, flags = frame[1] >> 4, frame[1] & 15
    offset = (frame[0] & 15) * 4
    if kind == 15:
        code = int.from_bytes(frame[offset : offset + 4], "big")
        raise RuntimeError(f"火山 ASR 返回错误码 {code}。")
    if kind != 9:
        raise ValueError(f"火山 ASR 返回未知消息类型 {kind}。")
    if flags & 1:
        offset += 4  # signed sequence number
    size = int.from_bytes(frame[offset : offset + 4], "big")
    data = frame[offset + 4 :]
    if len(data) != size:
        raise ValueError("火山 ASR 响应长度不匹配。")
    if frame[2] & 15 == 1:
        data = gzip.decompress(data)
    return bool(flags & 2), json.loads(data)


class VolcengineLiveSttSession(LiveSttSession):
    """Real-time streaming SAUC session uploading PCM over WS while the user is still speaking."""

    def __init__(self, provider: VolcengineSttProvider, *, language: str = "zh-CN") -> None:
        self._provider = provider
        self._language = language
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._buf = bytearray()
        self._closed = False
        self._finish_mono: float | None = None
        self._task: asyncio.Task[str] = asyncio.create_task(
            self._run(), name="volcengine-live-asr"
        )

    def feed_pcm(self, pcm16_16k: bytes) -> None:
        if self._closed or not pcm16_16k:
            return
        self._buf.extend(pcm16_16k)
        while len(self._buf) >= _LIVE_CHUNK_BYTES:
            chunk = bytes(self._buf[:_LIVE_CHUNK_BYTES])
            del self._buf[:_LIVE_CHUNK_BYTES]
            self._queue.put_nowait(chunk)

    async def _run(self) -> str:
        config = {
            "user": {"uid": "rebot"},
            "audio": {
                "format": "pcm",
                "codec": "raw",
                "rate": 16000,
                "bits": 16,
                "channel": 1,
                "language": self._language,
            },
            "request": {
                "model_name": "bigmodel",
                "enable_itn": True,
                "enable_punc": True,
            },
        }
        parsed = urlsplit(self._provider.base_url)
        ws_base = parsed._replace(
            scheme={"https": "wss", "http": "ws"}.get(parsed.scheme, parsed.scheme)
        ).geturl()
        last_text = ""

        try:
            async with (
                asyncio.timeout(35.0),
                connect(
                    ws_base + "/sauc/bigmodel_async",
                    additional_headers=self._provider.headers(),
                ) as ws,
            ):
                await ws.send(_asr_packet(1, 0, 1, json.dumps(config).encode()))

                async def send_loop() -> None:
                    while True:
                        item = await self._queue.get()
                        if item is None:
                            tail = bytes(self._buf)
                            self._buf.clear()
                            await ws.send(_asr_packet(2, 2, 0, tail))
                            return
                        await ws.send(_asr_packet(2, 0, 0, item))

                sender = asyncio.create_task(send_loop())
                try:
                    while True:
                        final, payload = _asr_response(await ws.recv())
                        res = payload.get("result")
                        if isinstance(res, dict) and isinstance(res.get("text"), str):
                            last_text = res["text"]
                        if final:
                            return last_text
                finally:
                    sender.cancel()
                    with suppress(asyncio.CancelledError):
                        await sender
        except InvalidStatus as exc:
            response = exc.response
            reason = self._provider.secrets.redact_text(response.headers.get("X-Api-Message", "")[:240])
            raise RuntimeError(
                f"火山实时 ASR WebSocket 握手失败（HTTP {response.status_code}，{self._provider.resource}）：{reason}"
            ) from exc

    async def finish(self) -> SttResult:
        if not self._closed:
            self._closed = True
            self._finish_mono = time.monotonic()
            self._queue.put_nowait(None)
        t_ref = self._finish_mono if self._finish_mono is not None else time.monotonic()
        try:
            text = await asyncio.wait_for(self._task, timeout=12.0)
        except TimeoutError as exc:
            self._task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._task
            raise RuntimeError("等待火山实时 ASR 最终识别结果超时。") from exc
        return SttResult(
            text=text.strip(),
            language=self._language,
            provider=f"{self._provider.name}:live",
            latency_ms=round((time.monotonic() - t_ref) * 1000.0, 2),
        )

    async def abort(self) -> None:
        self._closed = True
        self._buf.clear()
        if not self._task.done():
            self._task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await self._task


class VolcengineSttProvider(_VolcengineSpeech, SttProvider):
    name = "volcengine_stt"

    @property
    def supports_live_stream(self) -> bool:
        return self.resource in _SAUC_RESOURCES

    def start_live_stream(self, *, language: str = "zh-CN") -> LiveSttSession:
        if not self.supports_live_stream:
            raise NotImplementedError(f"Resource '{self.resource}' does not support live SAUC streaming.")
        return VolcengineLiveSttSession(self, language=language)

    async def _probe(self) -> None:
        await self.transcribe(pcm_to_wav_bytes(bytes(32000)))

    async def _stream_wav(self, audio: bytes, language: str) -> SttResult:
        with wave.open(io.BytesIO(audio), "rb") as wav:
            if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (16000, 2, 1):
                raise ValueError("流式语音识别需要 16 kHz、16 位、单声道 WAV 录音。")
            pcm = wav.readframes(wav.getnframes())
        if not pcm:
            raise ValueError("流式语音识别收到空录音。")
        config = {
            "user": {"uid": "rebot"},
            "audio": {
                "format": "pcm",
                "codec": "raw",
                "rate": 16000,
                "bits": 16,
                "channel": 1,
                "language": language,
            },
            "request": {"model_name": "bigmodel"},
        }
        parsed = urlsplit(self.base_url)
        url = parsed._replace(
            scheme={"https": "wss", "http": "ws"}.get(parsed.scheme, parsed.scheme)
        ).geturl()
        start = time.monotonic()
        try:
            async with (
                asyncio.timeout(30 + len(pcm) / 32000),
                connect(url + "/sauc/bigmodel_nostream", additional_headers=self.headers()) as ws,
            ):
                await ws.send(_asr_packet(1, 0, 1, json.dumps(config).encode()))

                async def send_audio() -> None:
                    for offset in range(0, len(pcm), 6400):
                        last = offset + 6400 >= len(pcm)
                        await ws.send(_asr_packet(2, 2 if last else 0, 0, pcm[offset : offset + 6400]))

                sender = asyncio.create_task(send_audio())
                try:
                    while True:
                        final, payload = _asr_response(await ws.recv())
                        if final:
                            return SttResult(
                                text=payload["result"]["text"],
                                language=language,
                                provider=self.name,
                                latency_ms=round((time.monotonic() - start) * 1000, 2),
                            )
                finally:
                    sender.cancel()
                    with suppress(asyncio.CancelledError):
                        await sender
        except InvalidStatus as exc:
            response = exc.response
            reason = self.secrets.redact_text(response.headers.get("X-Api-Message", "")[:240])
            raise RuntimeError(
                f"火山 ASR WebSocket 握手失败（HTTP {response.status_code}，{self.resource}）：{reason}"
            ) from exc
        except TimeoutError as exc:
            raise RuntimeError("等待火山 ASR 最终识别结果超时。") from exc

    async def transcribe(
        self, audio_bytes: bytes, *, language: str = "zh-CN", hint_text: str | None = None
    ) -> SttResult:
        if not audio_bytes:
            raise ValueError("火山引擎录音识别需要音频，请使用录音测试。")
        if self.resource in _SAUC_RESOURCES:
            return await self._stream_wav(audio_bytes, language)
        headers = self.headers()
        headers["X-Api-Sequence"] = "-1"
        payload = {
            "user": {"uid": "rebot"},
            "audio": {"data": base64.b64encode(audio_bytes).decode("ascii"), "language": language},
            "request": {"model_name": "bigmodel"},
        }
        start = time.monotonic()
        client, should_close = self._get_http_client(30.0)
        try:
            resp = await client.post(
                f"{self.base_url}/auc/bigmodel/recognize/flash",
                headers=headers,
                json=payload,
                timeout=30.0,
            )
        finally:
            if should_close:
                await client.aclose()
        if resp.is_error:
            detail = self.secrets.redact_text(resp.headers.get("X-Api-Message", "")[:240])
            raise RuntimeError(f"火山录音文件识别失败（HTTP {resp.status_code}，{self.resource}）：{detail}")
        code = resp.headers.get("X-Api-Status-Code")
        if code in ("20000003", "45000002"):
            return SttResult(
                text="",
                language=language,
                provider=self.name,
                latency_ms=round((time.monotonic() - start) * 1000, 2),
            )
        if code != "20000000":
            raise RuntimeError(f"火山引擎识别失败（状态码 {code or '缺失'}），请检查资源授权和音频格式。")
        return SttResult(
            text=resp.json()["result"]["text"],
            language=language,
            provider=self.name,
            latency_ms=round((time.monotonic() - start) * 1000, 2),
        )


class VolcengineTtsProvider(_VolcengineSpeech, TtsProvider):
    name = "volcengine_tts"

    def __init__(self, base_url: str, key_ref: str, secrets: SecretStore, resource: str, voice: str) -> None:
        super().__init__(base_url, key_ref, secrets, resource)
        self.voice = voice

    async def _probe(self) -> None:
        async for _ in self.synthesize_stream("测试"):
            pass

    async def synthesize_audio_stream(
        self,
        text: str,
        *,
        preferred_format: str = "pcm",
        cancel_event: threading.Event | None = None,
    ) -> AsyncIterator[tuple[bytes, str]]:
        """Stream raw audio bytes per SSE frame immediately (defaults to zero-decode 24kHz PCM)."""
        fmt = "pcm" if preferred_format == "pcm" else "mp3"
        mime_type = "audio/pcm;rate=24000" if fmt == "pcm" else "audio/mpeg"
        payload = {
            "user": {"uid": "rebot"},
            "req_params": {
                "text": text,
                "speaker": self.voice,
                "audio_params": {"format": fmt, "sample_rate": 24000},
            },
        }
        yielded_any = False
        client, should_close = self._get_http_client(30.0)
        try:
            async with client.stream(
                "POST",
                f"{self.base_url}/tts/unidirectional/sse",
                headers=self.headers(),
                json=payload,
                timeout=30.0,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:])
                    if event["code"] == 20000000:
                        break
                    if event["code"] != 0:
                        raise RuntimeError(
                            f"火山引擎合成失败（{self.resource}，状态码 {event['code']}）："
                            + self.secrets.redact_text(str(event.get("message", ""))[:240])
                        )
                    if event.get("data"):
                        chunk = base64.b64decode(event["data"], validate=True)
                        if chunk:
                            yielded_any = True
                            yield chunk, mime_type
                else:
                    raise RuntimeError("火山引擎合成流提前结束，请重新试听。")
        finally:
            if should_close:
                await client.aclose()
        if not yielded_any:
            raise RuntimeError("火山引擎合成完成，但未返回音频。")

    async def synthesize_stream(
        self, text: str, *, cancel_event: threading.Event | None = None
    ) -> AsyncIterator[TtsChunk]:
        audio = bytearray()
        start = time.monotonic()
        first_ms = None
        async for raw, _mime in self.synthesize_audio_stream(
            text, preferred_format="mp3", cancel_event=cancel_event
        ):
            if first_ms is None:
                first_ms = round((time.monotonic() - start) * 1000, 2)
            audio.extend(raw)
        if cancel_event is not None and cancel_event.is_set():
            return
        if not audio:
            raise RuntimeError("火山引擎合成完成，但未返回音频。")
        yield TtsChunk(
            seq=0,
            audio_b64=base64.b64encode(audio).decode("ascii"),
            mime_type="audio/mpeg",
            text_segment=text,
            is_final=True,
            first_chunk_latency_ms=first_ms,
        )

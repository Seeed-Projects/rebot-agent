"""Volcengine Doubao Speech V3 providers using the speech console API key."""

from __future__ import annotations

import asyncio
import base64
import gzip
import io
import json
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
from rebot_agent.voice.base import SttProvider, SttResult, TtsChunk, TtsProvider


class _VolcengineSpeech:
    def __init__(self, base_url: str, key_ref: str, secrets: SecretStore, resource: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.key_ref = key_ref
        self.secrets = secrets
        self.resource = resource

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


class VolcengineSttProvider(_VolcengineSpeech, SttProvider):
    name = "volcengine_stt"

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
        if self.resource in ("volc.seedasr.sauc.duration", "volc.seedasr.sauc.concurrent"):
            return await self._stream_wav(audio_bytes, language)
        headers = self.headers()
        headers["X-Api-Sequence"] = "-1"
        payload = {
            "user": {"uid": "rebot"},
            "audio": {"data": base64.b64encode(audio_bytes).decode("ascii"), "language": language},
            "request": {"model_name": "bigmodel"},
        }
        start = time.monotonic()
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{self.base_url}/auc/bigmodel/recognize/flash", headers=headers, json=payload
            )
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

    async def synthesize_stream(
        self, text: str, *, cancel_event: threading.Event | None = None
    ) -> AsyncIterator[TtsChunk]:
        payload = {
            "user": {"uid": "rebot"},
            "req_params": {
                "text": text,
                "speaker": self.voice,
                "audio_params": {"format": "mp3", "sample_rate": 24000},
            },
        }
        audio = bytearray()
        start = time.monotonic()
        first_ms = None
        async with httpx.AsyncClient(timeout=30) as client:
            async with client.stream(
                "POST", f"{self.base_url}/tts/unidirectional/sse", headers=self.headers(), json=payload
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
                        audio.extend(base64.b64decode(event["data"], validate=True))
                        if first_ms is None:
                            first_ms = round((time.monotonic() - start) * 1000, 2)
                else:
                    raise RuntimeError("火山引擎合成流提前结束，请重新试听。")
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

"""Live capture must continue while a conversation turn waits for the network."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from rebot_agent.core.config import VoiceConfig
from rebot_agent.voice.audio_io import FRAME_BYTES, HardwareAudioController


async def test_capture_second_utterance_while_first_is_processing(monkeypatch: pytest.MonkeyPatch):
    reader = asyncio.StreamReader()
    proc = SimpleNamespace(stdout=reader, returncode=0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    calls = []

    async def turn(_runtime, *, audio_bytes, **kwargs):
        calls.append(audio_bytes)
        if len(calls) == 1:
            started.set()
            await release.wait()
        else:
            finished.set()
        kwargs["on_reply"](str(len(calls)), "收到")
        return {"woken": True, "transcript": str(len(calls)), "reply": "收到", "tts_chunks": []}

    pipeline = SimpleNamespace(config=VoiceConfig(vad_silence_sec=0.4), process_voice_turn=turn)
    hw = HardwareAudioController(Mock())
    hw._listening = True
    capture = asyncio.create_task(hw._listen_loop(Mock(), pipeline, "", "", "test"))
    try:
        silence = bytes(FRAME_BYTES)
        for index in (1, 2):
            voice = (1000 * index).to_bytes(2, "little") * (FRAME_BYTES // 2)
            reader.feed_data(voice * 16 + silence * 15)
            if index == 1:
                await asyncio.wait_for(started.wait(), 2)
        # The input level must reflect the second utterance before the first turn completes.
        for _ in range(50):
            await asyncio.sleep(0)
            if hw.status_snapshot()["peak_rms"] > 1000:
                break
        assert hw.status_snapshot()["peak_rms"] > 1000
        release.set()
        await asyncio.wait_for(finished.wait(), 2)
        assert [t["transcript"] for t in hw.status_snapshot()["turn_history"]] == ["1", "2"]
    finally:
        capture.cancel()
        with pytest.raises(asyncio.CancelledError):
            await capture

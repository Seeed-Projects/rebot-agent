"""VoiceChannel: standalone voice gateway module decoupled from AgentRuntime.

Consolidates ReSpeaker XVF3800 hardware audio I/O, openWakeWord, DoA utterance binding,
VAD, streaming STT, streaming sentence-split TTS, Barge-in, and two-tier local stop fast-path:
- Soft stop ("停止/停下/别动/stop/cancel") -> zero-LLM local stop + interrupt active Agent turn
- Emergency stop ("急停/紧急停止/emergency stop") -> direct bypass to SafetySupervisor.trigger_estop()

Works seamlessly with ANY `AgentChannelTarget` (local `AgentGateway`, standalone `rebot-agent gateway`,
or user-owned external Agent Bridge).
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rebot_agent.channels.base import AgentChannelTarget, ChannelKind, ChannelMessage
from rebot_agent.core.config import VoiceConfig
from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.core.secrets import SecretStore
from rebot_agent.voice.audio_io import HardwareAudioController, list_audio_devices
from rebot_agent.voice.pipeline import VoicePipeline
from rebot_agent.world.models import UtteranceDoaRecord

logger = logging.getLogger("rebot_agent.channels.voice")

_ESTOP_KEYWORDS = ("紧急停止", "急停", "emergency stop", "e-stop", "estop")


class _TargetRuntimeShim:
    """Thin adapter letting existing VoicePipeline & HardwareAudioController drive ANY AgentChannelTarget.

    Eliminates direct coupling between `voice/` and `AgentRuntime`, so VoiceChannel can run
    in its own process or talk to external Agents with zero changes to low-level audio drivers.
    """

    def __init__(
        self,
        target: AgentChannelTarget,
        *,
        conversations: Any = None,
        executor: Any = None,
        summarizer: Callable[..., str] | None = None,
    ) -> None:
        self._target = target
        self.conversations = conversations
        self.executor = executor
        self._summarizer = summarizer

    def summarize_task_result(self, task: Any, *, default_reply: str = "") -> str:
        if self._summarizer is not None:
            return self._summarizer(task, default_reply=default_reply)
        goal = getattr(task, "goal", "当前任务")
        state = getattr(getattr(task, "state", None), "value", str(getattr(task, "state", "")))
        if state == "SUCCEEDED":
            return f"任务“{goal}”已执行完成。"
        if state == "FAILED":
            return f"任务“{goal}”未能完成：{getattr(task, 'failure_reason', '')}"
        return default_reply or f"任务“{goal}”状态：{state}。"

    async def handle_user_input(
        self,
        text: str,
        *,
        session_id: str = "default",
        modality: str = "voice",
        auto_confirm: bool = False,
        wait_for_completion: bool = False,
        on_reply_delta: Callable[[str], Any] | None = None,
        utterance_id: str | None = None,
        doa_deg: int | None = None,
        wake_word: str | None = None,
    ) -> dict[str, Any]:
        clean = text.strip()
        low = clean.lower()

        # Bind utterance_id <-> DoA to Robot Runtime (local or cross-process!)
        utt_id = utterance_id or f"utt_{uuid.uuid4().hex[:10]}"
        if doa_deg is not None:
            try:
                await self._target.report_utterance_doa(
                    UtteranceDoaRecord(
                        utterance_id=utt_id,
                        doa_deg=doa_deg,
                        adjusted_doa_deg=doa_deg,
                        speech_detected=True,
                        sampled_at=time.monotonic(),
                    )
                )
            except Exception as exc:
                logger.debug("Failed to report utterance DoA: %s", exc)

        # Tier-1 local bypass: explicit emergency stop goes straight to SafetySupervisor
        if any(k in low for k in _ESTOP_KEYWORDS):
            await self._target.interrupt_session(session_id, reason="voice_estop")
            await self._target.trigger_emergency_stop(
                source="voice_channel_estop",
                reason=f"语音紧急停止指令: {clean}",
            )
            return {
                "session_id": session_id,
                "reply": "已立即触发紧急停止并锁定运动，请确认现场安全后人工复位。",
                "intent": {"intent_type": "STOP_CANCEL", "route_source": "voice_local_estop"},
                "task_id": None,
                "task": None,
                "needs_confirmation": False,
                "needs_clarification": False,
                "reply_streamed": False,
                "trace": {"modality": "voice", "utterance_id": utt_id},
            }

        msg = ChannelMessage(
            channel=ChannelKind.VOICE,
            session_id=session_id,
            text=clean,
            utterance_id=utt_id,
            doa_deg=doa_deg,
            wake_word=wake_word,
            auto_confirm=auto_confirm,
            wait_for_completion=wait_for_completion,
        )
        res = await self._target.submit_turn(msg, on_reply_delta=on_reply_delta)
        return res.model_dump()


class VoiceChannel:
    """Cohesive, standalone Voice Channel connecting audio hardware / Web audio to any Agent target."""

    def __init__(
        self,
        *,
        config: VoiceConfig,
        secrets: SecretStore,
        event_bus: EventBus,
        target: AgentChannelTarget,
        metrics: MetricsCollector | None = None,
        data_dir: Path | None = None,
        root_dir: Path | None = None,
        conversations: Any = None,
        executor: Any = None,
        summarizer: Callable[..., str] | None = None,
    ) -> None:
        self.pipeline = VoicePipeline(
            config,
            secrets,
            event_bus,
            metrics,
            data_dir=data_dir,
            root_dir=root_dir,
        )
        self.audio_hw = HardwareAudioController(event_bus)
        self._target = target
        self._shim = _TargetRuntimeShim(
            target,
            conversations=conversations,
            executor=executor,
            summarizer=summarizer,
        )

    @property
    def target(self) -> AgentChannelTarget:
        return self._target

    def set_target(self, target: AgentChannelTarget) -> None:
        """Hot-repoint VoiceChannel to another local Gateway or remote external Agent Bridge."""
        self._target = target
        self._shim = _TargetRuntimeShim(
            target,
            conversations=self._shim.conversations,
            executor=self._shim.executor,
            summarizer=self._shim._summarizer,
        )

    @property
    def config(self) -> VoiceConfig:
        return self.pipeline.config

    def update_config(self, updates: dict[str, Any]) -> VoiceConfig:
        return self.pipeline.update_config(updates)

    def status_snapshot(self) -> dict[str, Any]:
        return self.audio_hw.status_snapshot()

    def list_devices(self) -> dict[str, Any]:
        return list_audio_devices()

    async def start_hardware_listening(self, *, session_id: str = "respeaker_live") -> dict[str, Any]:
        return await self.audio_hw.start_listening(
            self._shim,  # type: ignore[arg-type]
            self.pipeline,
            session_id=session_id,
        )

    async def stop_hardware_listening(self) -> dict[str, Any]:
        return await self.audio_hw.stop_listening()

    async def close(self) -> None:
        await self.audio_hw.stop_listening()
        self.audio_hw.close()

    async def barge_in(self, *, session_id: str | None = None) -> bool:
        interrupted = self.pipeline.interrupt_tts() or self.audio_hw.stop_playback()
        if session_id:
            await self._target.interrupt_session(session_id, reason="voice_barge_in")
        return interrupted

    async def process_voice_turn(
        self,
        *,
        audio_bytes: bytes = b"",
        transcript_hint: str | None = None,
        session_id: str = "default",
        auto_confirm: bool = False,
        wait_for_completion: bool = False,
        synthesize: bool = True,
        doa_deg: int | None = None,
    ) -> dict[str, Any]:
        """Process a single voice utterance (audio bytes or transcript hint) through the bound Agent."""
        if doa_deg is not None:
            utt_id = f"utt_{uuid.uuid4().hex[:10]}"
            try:
                await self._target.report_utterance_doa(
                    UtteranceDoaRecord(
                        utterance_id=utt_id,
                        doa_deg=doa_deg,
                        adjusted_doa_deg=doa_deg,
                        speech_detected=True,
                        sampled_at=time.monotonic(),
                    )
                )
            except Exception:
                pass
        return await self.pipeline.process_voice_turn(
            self._shim,  # type: ignore[arg-type]
            audio_bytes=audio_bytes,
            transcript_hint=transcript_hint,
            session_id=session_id,
            auto_confirm=auto_confirm,
            wait_for_completion=wait_for_completion,
            synthesize=synthesize,
            doa_deg=doa_deg,
        )

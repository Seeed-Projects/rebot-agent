"""Pluggable voice interaction subsystem (VAD, WakeWord/openWakeWord, ReSpeaker DoA, STT, TTS, streaming & barge-in)."""

from rebot_agent.voice.respeaker_doa import (
    DEFAULT_VID,
    PARAMETERS,
    ReSpeakerDevice,
    ReSpeakerDoaReader,
    ReSpeakerDoaReading,
    find_respeaker,
)
from rebot_agent.voice.silero_vad import (
    SILERO_VAD_MODEL_FILENAME,
    SILERO_VAD_MODEL_URL,
    SILERO_VAD_VERSION,
    SileroVadProvider,
    download_silero_vad_model,
    ensure_silero_vad_model,
    resolve_silero_model_path,
)
from rebot_agent.voice.wakeword import (
    OWW_BUILTIN_MODELS,
    OpenWakeWordProvider,
    delete_custom_wakeword_model,
    download_openwakeword_models,
    list_openwakeword_models,
    save_custom_wakeword_model,
)

__all__ = [
    "DEFAULT_VID",
    "OWW_BUILTIN_MODELS",
    "OpenWakeWordProvider",
    "PARAMETERS",
    "ReSpeakerDevice",
    "ReSpeakerDoaReader",
    "ReSpeakerDoaReading",
    "SILERO_VAD_MODEL_FILENAME",
    "SILERO_VAD_MODEL_URL",
    "SILERO_VAD_VERSION",
    "SileroVadProvider",
    "delete_custom_wakeword_model",
    "download_openwakeword_models",
    "download_silero_vad_model",
    "ensure_silero_vad_model",
    "find_respeaker",
    "list_openwakeword_models",
    "resolve_silero_model_path",
    "save_custom_wakeword_model",
]

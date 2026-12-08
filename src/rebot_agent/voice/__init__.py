"""Pluggable voice interaction subsystem (VAD, WakeWord/openWakeWord, ReSpeaker DoA, STT, TTS, streaming & barge-in)."""

from rebot_agent.voice.respeaker_doa import (
    DEFAULT_VID,
    PARAMETERS,
    ReSpeakerDevice,
    ReSpeakerDoaReader,
    ReSpeakerDoaReading,
    find_respeaker,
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
    "delete_custom_wakeword_model",
    "download_openwakeword_models",
    "find_respeaker",
    "list_openwakeword_models",
    "save_custom_wakeword_model",
]

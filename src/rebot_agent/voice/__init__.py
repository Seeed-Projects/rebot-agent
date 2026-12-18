"""Pluggable voice interaction subsystem (VAD, WakeWord/openWakeWord, ReSpeaker DoA, STT, TTS, streaming & barge-in)."""

from rebot_agent.voice.respeaker_doa import (
    DEFAULT_VID,
    PARAMETERS,
    ReSpeakerDevice,
    ReSpeakerDoaReader,
    ReSpeakerDoaReading,
    find_respeaker,
)
from rebot_agent.voice.sherpa_kws import (
    SHERPA_KWS_DEFAULT_MODEL_ID,
    SHERPA_KWS_DEFAULT_URL,
    SherpaKwsWakeWordProvider,
    compile_sherpa_keywords,
    download_sherpa_kws_model,
    is_sherpa_onnx_installed,
    resolve_sherpa_kws_model_dir,
    sherpa_kws_status,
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
    "SHERPA_KWS_DEFAULT_MODEL_ID",
    "SHERPA_KWS_DEFAULT_URL",
    "SILERO_VAD_MODEL_FILENAME",
    "SILERO_VAD_MODEL_URL",
    "SILERO_VAD_VERSION",
    "SherpaKwsWakeWordProvider",
    "SileroVadProvider",
    "compile_sherpa_keywords",
    "delete_custom_wakeword_model",
    "download_openwakeword_models",
    "download_sherpa_kws_model",
    "download_silero_vad_model",
    "ensure_silero_vad_model",
    "find_respeaker",
    "is_sherpa_onnx_installed",
    "list_openwakeword_models",
    "resolve_sherpa_kws_model_dir",
    "resolve_silero_model_path",
    "save_custom_wakeword_model",
    "sherpa_kws_status",
]

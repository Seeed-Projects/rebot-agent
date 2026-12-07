"""Curated vendor presets for LLM, STT, and TTS services."""

from __future__ import annotations

import json
from importlib.resources import files
from typing import Any

LLM_VENDOR_PRESETS: list[dict[str, Any]] = json.loads(
    files("rebot_agent.models").joinpath("llm_presets.json").read_text(encoding="utf-8")
)

STT_VENDOR_PRESETS: list[dict[str, Any]] = [
    {
        "vendor_id": "volcengine",
        "label": "火山引擎（豆包语音识别）",
        "stt_provider": "volcengine_stt",
        "default_base_url": "https://openspeech.bytedance.com/api/v3",
        "url_optional": True,
        "requires_api_key": True,
        "models": ["volc.seedasr.sauc.duration", "volc.seedasr.sauc.concurrent", "volc.bigasr.auc_turbo"],
        "note": "流式识别 2.0 按小时选 duration，按并发选 concurrent；录音文件极速版选 auc_turbo。",
    },
    {
        "vendor_id": "openai",
        "label": "OpenAI Whisper (官方)",
        "stt_provider": "openai_compat_stt",
        "default_base_url": "https://api.openai.com/v1",
        "url_optional": True,
        "requires_api_key": True,
        "models": ["gpt-4o-mini-transcribe", "whisper-1"],
        "note": "默认直连 OpenAI 官方语音识别接口，可选填代理 Base URL。",
    },
    {
        "vendor_id": "siliconflow",
        "label": "硅基流动 SiliconFlow (SenseVoice / TeleSpeech)",
        "stt_provider": "openai_compat_stt",
        "default_base_url": "https://api.siliconflow.cn/v1",
        "url_optional": True,
        "requires_api_key": True,
        "models": ["FunAudioLLM/SenseVoiceSmall", "TeleAI/TeleSpeechASR"],
        "note": "国内直连、中文识别准确率高且支持免费/低价额度。",
    },
    {
        "vendor_id": "groq",
        "label": "Groq Whisper (极速)",
        "stt_provider": "openai_compat_stt",
        "default_base_url": "https://api.groq.com/openai/v1",
        "url_optional": True,
        "requires_api_key": True,
        "models": ["whisper-large-v3-turbo", "whisper-large-v3"],
        "note": "超低延迟 Whisper 推理，需填写 Groq API Key。",
    },
    {
        "vendor_id": "custom_openai",
        "label": "自定义 OpenAI 兼容 STT (本地 Whisper / 中转)",
        "stt_provider": "openai_compat_stt",
        "default_base_url": "http://127.0.0.1:8001/v1",
        "url_optional": False,
        "requires_api_key": False,
        "models": ["whisper-1"],
        "note": "适用于自建 faster-whisper-server 或第三方兼容 /audio/transcriptions 服务。",
    },
    {
        "vendor_id": "mock",
        "label": "本地离线模拟 (Mock STT)",
        "stt_provider": "mock_stt",
        "default_base_url": "",
        "url_optional": True,
        "requires_api_key": False,
        "models": ["mock-stt"],
        "note": "仅用于无真实语音服务时的文字提示测试。",
    },
]

TTS_VENDOR_PRESETS: list[dict[str, Any]] = [
    {
        "vendor_id": "volcengine",
        "label": "火山引擎（豆包语音合成 2.0）",
        "tts_provider": "volcengine_tts",
        "default_base_url": "https://openspeech.bytedance.com/api/v3",
        "url_optional": True,
        "requires_api_key": True,
        "models": ["seed-tts-2.0"],
        "voices": [{"id": "zh_female_vv_uranus_bigtts", "label": "Vivi 2.0"}],
        "note": "填写豆包语音新版控制台的 API Key，并开通豆包语音合成 2.0资源。",
    },
    {
        "vendor_id": "edge_tts",
        "label": "微软 Edge TTS (免 Key · 中文自然音色推荐)",
        "tts_provider": "edge_tts",
        "default_base_url": "",
        "url_optional": True,
        "requires_api_key": False,
        "models": ["edge-neural"],
        "voices": [
            {"id": "zh-CN-XiaoxiaoNeural", "label": "晓晓 (中文女声 · 温暖自然)"},
            {"id": "zh-CN-YunxiNeural", "label": "云希 (中文男声 · 阳光清晰)"},
            {"id": "zh-CN-XiaoyiNeural", "label": "晓伊 (中文女声 · 活泼亲切)"},
            {"id": "zh-CN-YunjianNeural", "label": "云健 (中文男声 · 沉稳播音)"},
            {"id": "en-US-JennyNeural", "label": "Jenny (English Female)"},
        ],
        "note": "免费免 API Key，联网即可合成自然流式中文语音并在 ReSpeaker/本机扬声器播报。",
    },
    {
        "vendor_id": "openai",
        "label": "OpenAI TTS (官方)",
        "tts_provider": "openai_compat_tts",
        "default_base_url": "https://api.openai.com/v1",
        "url_optional": True,
        "requires_api_key": True,
        "models": ["gpt-4o-mini-tts", "tts-1", "tts-1-hd"],
        "voices": [
            {"id": "alloy", "label": "Alloy"},
            {"id": "nova", "label": "Nova"},
            {"id": "shimmer", "label": "Shimmer"},
            {"id": "echo", "label": "Echo"},
            {"id": "onyx", "label": "Onyx"},
            {"id": "coral", "label": "Coral"},
        ],
        "note": "默认直连 OpenAI 官方 TTS 接口，可选填代理 Base URL。",
    },
    {
        "vendor_id": "siliconflow",
        "label": "硅基流动 CosyVoice2",
        "tts_provider": "openai_compat_tts",
        "default_base_url": "https://api.siliconflow.cn/v1",
        "url_optional": True,
        "requires_api_key": True,
        "models": ["FunAudioLLM/CosyVoice2-0.5B"],
        "voices": [
            {"id": "FunAudioLLM/CosyVoice2-0.5B:anna", "label": "Anna (清晰女声)"},
            {"id": "FunAudioLLM/CosyVoice2-0.5B:alex", "label": "Alex (沉稳男声)"},
            {"id": "FunAudioLLM/CosyVoice2-0.5B:bella", "label": "Bella (温柔女声)"},
            {"id": "FunAudioLLM/CosyVoice2-0.5B:benjamin", "label": "Benjamin (自然男声)"},
        ],
        "note": "国内直连，支持与硅基流动 LLM / STT 共用 API Key。",
    },
    {
        "vendor_id": "custom_openai",
        "label": "自定义 OpenAI 兼容 TTS (中转 / 本地 Kokoro / GPT-SoVITS)",
        "tts_provider": "openai_compat_tts",
        "default_base_url": "http://127.0.0.1:8880/v1",
        "url_optional": False,
        "requires_api_key": False,
        "models": ["tts-1"],
        "voices": [
            {"id": "alloy", "label": "alloy (默认)"},
        ],
        "note": "适用于任意兼容 /audio/speech 的本地或第三方语音合成接口。",
    },
    {
        "vendor_id": "mock",
        "label": "本地离线模拟 (Mock 提示音)",
        "tts_provider": "mock_tts",
        "default_base_url": "",
        "url_optional": True,
        "requires_api_key": False,
        "models": ["mock-tts"],
        "voices": [{"id": "tone", "label": "蜂鸣提示音"}],
        "note": "仅生成短蜂鸣 WAV，用于离线功能测试。",
    },
]

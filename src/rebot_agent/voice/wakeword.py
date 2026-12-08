"""Local acoustic wake-word detection using openWakeWord (ONNX Runtime).

Supports:
- Pretrained openWakeWord built-in models (e.g., hey_jarvis, alexa, hey_mycroft, hey_rhasspy, timer, weather)
- Custom user-trained `.onnx` wake-word models stored in `models_dir` or referenced by path
- Streaming 16kHz 16-bit mono PCM detection (80ms / 1280-sample framing) and standalone WAV/PCM clip detection
- Proxy-friendly ONNX-only model downloading via httpx
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
import re
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from rebot_agent.voice.base import WakeWordMatch, WakeWordProvider
from rebot_agent.voice.providers import KeywordWakeWordProvider

logger = logging.getLogger("rebot_agent.voice.wakeword")

OWW_SAMPLE_RATE = 16000
OWW_CHUNK_SAMPLES = 1280  # 80 ms at 16 kHz
OWW_CHUNK_BYTES = OWW_CHUNK_SAMPLES * 2  # 2560 bytes (int16)
OWW_WARMUP_FRAMES = 5  # openWakeWord zeros predictions for first 5 frames after init/reset
MAX_CUSTOM_MODEL_BYTES = 50 * 1024 * 1024

OWW_FEATURE_MODEL_URLS: dict[str, tuple[str, str]] = {
    "melspectrogram": (
        "melspectrogram.onnx",
        "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx",
    ),
    "embedding": (
        "embedding_model.onnx",
        "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.onnx",
    ),
}

OWW_BUILTIN_MODELS: list[dict[str, str]] = [
    {
        "id": "hey_jarvis",
        "label": "Hey Jarvis",
        "phrase": "Hey Jarvis",
        "filename": "hey_jarvis_v0.1.onnx",
        "url": "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/hey_jarvis_v0.1.onnx",
        "description": "英文常用唤醒词「Hey Jarvis」（官方预训练 ONNX）",
    },
    {
        "id": "alexa",
        "label": "Alexa",
        "phrase": "Alexa",
        "filename": "alexa_v0.1.onnx",
        "url": "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/alexa_v0.1.onnx",
        "description": "英文唤醒词「Alexa」（官方预训练 ONNX）",
    },
    {
        "id": "hey_mycroft",
        "label": "Hey Mycroft",
        "phrase": "Hey Mycroft",
        "filename": "hey_mycroft_v0.1.onnx",
        "url": "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/hey_mycroft_v0.1.onnx",
        "description": "英文唤醒词「Hey Mycroft」（官方预训练 ONNX）",
    },
    {
        "id": "hey_rhasspy",
        "label": "Hey Rhasspy",
        "phrase": "Hey Rhasspy",
        "filename": "hey_rhasspy_v0.1.onnx",
        "url": "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/hey_rhasspy_v0.1.onnx",
        "description": "英文唤醒词「Hey Rhasspy」（官方预训练 ONNX）",
    },
    {
        "id": "timer",
        "label": "Timer",
        "phrase": "Set a timer",
        "filename": "timer_v0.1.onnx",
        "url": "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/timer_v0.1.onnx",
        "description": "英文快捷词「Timer」（官方预训练 ONNX）",
    },
    {
        "id": "weather",
        "label": "Weather",
        "phrase": "What's the weather",
        "filename": "weather_v0.1.onnx",
        "url": "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/weather_v0.1.onnx",
        "description": "英文快捷词「Weather」（官方预训练 ONNX）",
    },
]

_BUILTIN_BY_ID: dict[str, dict[str, str]] = {m["id"]: m for m in OWW_BUILTIN_MODELS}
_BUILTIN_FILENAMES: set[str] = {m["filename"] for m in OWW_BUILTIN_MODELS}
_INTERNAL_FILENAMES: set[str] = {
    "melspectrogram.onnx",
    "embedding_model.onnx",
    "silero_vad.onnx",
    *{m["filename"] for m in OWW_BUILTIN_MODELS},
}


def _oww_package_models_dir() -> Path | None:
    try:
        import openwakeword

        return Path(openwakeword.__file__).resolve().parent / "resources" / "models"
    except Exception:
        return None


def is_openwakeword_installed() -> bool:
    try:
        import onnxruntime  # noqa: F401
        import openwakeword  # noqa: F401

        return True
    except Exception:
        return False


def normalize_builtin_id(spec: str) -> str | None:
    """Match a built-in openWakeWord model identifier (e.g., 'hey_jarvis', 'Hey Jarvis', 'hey_jarvis_v0.1.onnx')."""
    cleaned = spec.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned.endswith(".onnx"):
        cleaned = cleaned[:-5]
    if cleaned.endswith("_v0.1"):
        cleaned = cleaned[:-5]
    return cleaned if cleaned in _BUILTIN_BY_ID else None


def _sanitize_model_filename(filename: str) -> str:
    base = Path(filename).name.strip()
    if not base or base in (".", "..") or "/" in filename or "\\" in filename:
        raise ValueError("非法模型文件名。")
    if not base.lower().endswith(".onnx"):
        raise ValueError("自定义唤醒词模型仅支持 .onnx 格式文件。")
    if not re.fullmatch(r"[A-Za-z0-9._\-\u4e00-\u9fff]+", base):
        raise ValueError("模型文件名包含不支持的特殊字符。")
    if base.lower() in ("melspectrogram.onnx", "embedding_model.onnx", "silero_vad.onnx"):
        raise ValueError(f"不能覆盖内部特征模型文件: {base}")
    return base


def _download_file(url: str, target_path: Path, *, timeout_sec: float = 90.0) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".part")
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout_sec) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        if chunk:
                            fh.write(chunk)
        os.replace(tmp_path, target_path)
        return target_path
    except Exception:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()
        raise


def _locate_existing_file(filename: str, models_dir: Path) -> Path | None:
    local = models_dir / filename
    if local.is_file() and local.stat().st_size > 0:
        return local
    pkg_dir = _oww_package_models_dir()
    if pkg_dir is not None:
        pkg_candidate = pkg_dir / filename
        if pkg_candidate.is_file() and pkg_candidate.stat().st_size > 0:
            return pkg_candidate
    return None


def ensure_feature_models(models_dir: Path, *, auto_download: bool = True) -> tuple[Path, Path]:
    """Ensure melspectrogram.onnx and embedding_model.onnx exist locally."""
    resolved: dict[str, Path] = {}
    for key, (filename, url) in OWW_FEATURE_MODEL_URLS.items():
        found = _locate_existing_file(filename, models_dir)
        if found is None:
            if not auto_download:
                raise FileNotFoundError(
                    f"缺少 openWakeWord 共享特征模型 {filename}，请先点击下载模型或开启自动下载。"
                )
            logger.info("Downloading openWakeWord feature model %s -> %s", filename, models_dir)
            found = _download_file(url, models_dir / filename)
        resolved[key] = found
    return resolved["melspectrogram"], resolved["embedding"]


def download_openwakeword_models(
    model_ids: list[str] | None,
    models_dir: Path,
) -> dict[str, Any]:
    """Download required openWakeWord ONNX feature extractors and selected built-in models."""
    melspec_path, emb_path = ensure_feature_models(models_dir, auto_download=True)
    targets = model_ids if model_ids else [m["id"] for m in OWW_BUILTIN_MODELS]
    downloaded: list[str] = []
    skipped: list[str] = []
    unknown: list[str] = []

    for spec in targets:
        bid = normalize_builtin_id(spec)
        if bid is None:
            unknown.append(spec)
            continue
        meta = _BUILTIN_BY_ID[bid]
        existing = _locate_existing_file(meta["filename"], models_dir)
        if existing is not None:
            skipped.append(bid)
            continue
        logger.info("Downloading openWakeWord model '%s' -> %s", bid, models_dir / meta["filename"])
        _download_file(meta["url"], models_dir / meta["filename"])
        downloaded.append(bid)

    return {
        "ok": True,
        "models_dir": str(models_dir),
        "feature_models": [str(melspec_path), str(emb_path)],
        "downloaded": downloaded,
        "skipped": skipped,
        "unknown": unknown,
    }


def list_openwakeword_models(models_dir: Path) -> dict[str, Any]:
    """Enumerate built-in openWakeWord models, local installation state, and custom .onnx models."""
    melspec = _locate_existing_file("melspectrogram.onnx", models_dir)
    emb = _locate_existing_file("embedding_model.onnx", models_dir)

    builtin: list[dict[str, Any]] = []
    for meta in OWW_BUILTIN_MODELS:
        found = _locate_existing_file(meta["filename"], models_dir)
        builtin.append(
            {
                "id": meta["id"],
                "label": meta["label"],
                "phrase": meta["phrase"],
                "filename": meta["filename"],
                "description": meta["description"],
                "installed": found is not None,
                "path": str(found) if found is not None else "",
                "size_bytes": found.stat().st_size if found is not None else 0,
            }
        )

    custom: list[dict[str, Any]] = []
    if models_dir.is_dir():
        for item in sorted(models_dir.glob("*.onnx")):
            if item.name in _INTERNAL_FILENAMES or not item.is_file():
                continue
            custom.append(
                {
                    "id": item.stem,
                    "filename": item.name,
                    "path": str(item),
                    "size_bytes": item.stat().st_size,
                }
            )

    return {
        "openwakeword_installed": is_openwakeword_installed(),
        "feature_models_ready": melspec is not None and emb is not None,
        "models_dir": str(models_dir),
        "builtin": builtin,
        "custom": custom,
    }


def save_custom_wakeword_model(models_dir: Path, filename: str, content: bytes) -> dict[str, Any]:
    """Persist a user-uploaded custom `.onnx` wake-word model into `models_dir`."""
    safe_name = _sanitize_model_filename(filename)
    if not content:
        raise ValueError("上传的模型文件为空。")
    if len(content) > MAX_CUSTOM_MODEL_BYTES:
        raise ValueError(f"模型文件超过大小限制 ({MAX_CUSTOM_MODEL_BYTES // (1024 * 1024)} MB)。")

    models_dir.mkdir(parents=True, exist_ok=True)
    dest = (models_dir / safe_name).resolve()
    if dest.parent != models_dir.resolve():
        raise ValueError("非法模型保存路径。")

    tmp = dest.with_suffix(".onnx.part")
    tmp.write_bytes(content)
    try:
        # Validate ONNX model format if onnxruntime is available
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            ort.InferenceSession(str(tmp), sess_options=opts, providers=["CPUExecutionProvider"])
        except ImportError:
            pass
        os.replace(tmp, dest)
    except Exception as exc:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
        raise ValueError(f"无效的 ONNX 模型文件: {exc}") from exc

    return {
        "id": dest.stem,
        "filename": dest.name,
        "path": str(dest),
        "size_bytes": dest.stat().st_size,
    }


def delete_custom_wakeword_model(models_dir: Path, filename: str) -> bool:
    """Remove a previously uploaded custom `.onnx` model from `models_dir`."""
    safe_name = _sanitize_model_filename(filename)
    if safe_name in _INTERNAL_FILENAMES:
        raise ValueError("不能删除内置或共享特征模型。")
    target = (models_dir / safe_name).resolve()
    if target.parent != models_dir.resolve() or not target.is_file():
        return False
    target.unlink()
    return True


def resolve_wakeword_model_specs(
    specs: list[str],
    models_dir: Path,
    *,
    root_dir: Path | None = None,
    auto_download: bool = True,
) -> list[tuple[str, Path]]:
    """Resolve configured wake-word model names/paths to concrete `.onnx` file paths."""
    cleaned_specs = [s.strip() for s in specs if s and s.strip()]
    if not cleaned_specs:
        cleaned_specs = ["hey_jarvis"]

    resolved: list[tuple[str, Path]] = []
    seen_paths: set[Path] = set()

    for spec in cleaned_specs:
        # 1. Explicit existing file path (absolute, relative to root_dir, or inside models_dir)
        candidates: list[Path] = [Path(spec)]
        if not Path(spec).is_absolute():
            candidates.append(models_dir / spec)
            if not spec.lower().endswith(".onnx"):
                candidates.append(models_dir / f"{spec}.onnx")
            if root_dir is not None:
                candidates.append(root_dir / spec)

        matched_file: Path | None = None
        for cand in candidates:
            if cand.is_file() and cand.suffix.lower() == ".onnx":
                matched_file = cand.resolve()
                break

        if matched_file is not None:
            if matched_file not in seen_paths:
                seen_paths.add(matched_file)
                resolved.append((matched_file.stem, matched_file))
            continue

        # 2. Built-in openWakeWord model identifier
        bid = normalize_builtin_id(spec)
        if bid is not None:
            meta = _BUILTIN_BY_ID[bid]
            found = _locate_existing_file(meta["filename"], models_dir)
            if found is None:
                if not auto_download:
                    raise FileNotFoundError(
                        f"内置唤醒词模型 '{bid}' 尚未下载（缺少 {meta['filename']}），"
                        "请先在语音页面点击「下载唤醒词模型」或开启自动下载。"
                    )
                logger.info("Downloading openWakeWord model '%s' -> %s", bid, models_dir)
                found = _download_file(meta["url"], models_dir / meta["filename"])
            found_resolved = found.resolve()
            if found_resolved not in seen_paths:
                seen_paths.add(found_resolved)
                resolved.append((bid, found_resolved))
            continue

        raise FileNotFoundError(
            f"未找到唤醒词模型 '{spec}'。请填写内置模型名（{', '.join(_BUILTIN_BY_ID)}）"
            f"或有效的自定义 .onnx 文件路径（或将其上传到 {models_dir}）。"
        )

    return resolved


def decode_audio_to_pcm16_16k(audio_bytes: bytes) -> bytes:
    """Decode WAV or raw 16kHz 16-bit mono PCM bytes into canonical 16kHz int16 mono PCM."""
    if not audio_bytes:
        return b""
    if audio_bytes[:4] == b"RIFF" and len(audio_bytes) >= 44:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sampwidth != 2:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes (expected 16-bit PCM)")
        samples = np.frombuffer(frames, dtype=np.int16)
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
        if framerate != OWW_SAMPLE_RATE and len(samples) > 1:
            target_len = max(1, int(round(len(samples) * OWW_SAMPLE_RATE / framerate)))
            old_idx = np.linspace(0.0, len(samples) - 1, num=len(samples))
            new_idx = np.linspace(0.0, len(samples) - 1, num=target_len)
            samples = np.interp(new_idx, old_idx, samples.astype(np.float32)).astype(np.int16)
        return samples.tobytes()

    # Raw 16kHz 16-bit mono PCM (trim trailing odd byte if any)
    usable = len(audio_bytes) - (len(audio_bytes) % 2)
    return audio_bytes[:usable]


def _default_model_factory(
    *,
    model_paths: list[str],
    melspec_model_path: str,
    embedding_model_path: str,
) -> Any:
    try:
        from openwakeword.model import Model
    except ImportError as exc:
        raise RuntimeError("未安装 openwakeword，请执行 uv add openwakeword 后重试。") from exc

    return Model(
        wakeword_models=list(model_paths),
        inference_framework="onnx",
        melspec_model_path=melspec_model_path,
        embedding_model_path=embedding_model_path,
    )


class OpenWakeWordProvider(WakeWordProvider):
    """Local acoustic wake-word detector powered by openWakeWord (ONNX Runtime)."""

    def __init__(
        self,
        *,
        models: list[str] | None = None,
        threshold: float = 0.5,
        cooldown_sec: float = 2.0,
        models_dir: str | Path = "data/wakeword_models",
        root_dir: Path | None = None,
        auto_download: bool = True,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._model_specs = [m.strip() for m in (models or ["hey_jarvis"]) if m and m.strip()]
        if not self._model_specs:
            self._model_specs = ["hey_jarvis"]
        self._threshold = max(0.05, min(0.99, float(threshold)))
        self._cooldown_sec = max(0.2, float(cooldown_sec))
        self._root_dir = root_dir
        mdir = Path(models_dir)
        if not mdir.is_absolute() and root_dir is not None:
            mdir = root_dir / mdir
        self._models_dir = mdir
        self._auto_download = auto_download
        self._model_factory = model_factory or _default_model_factory

        self._lock = threading.Lock()
        self._model: Any = None
        self._loaded_names: list[str] = []
        self._resolved_files: list[str] = []
        self._name_aliases: dict[str, str] = {}
        self._pcm_buffer = bytearray()
        self._last_trigger_mono: float | None = None
        self._last_scores: dict[str, float] = {}
        self._last_error: str = ""
        self._keyword_fallback = KeywordWakeWordProvider()

    @property
    def name(self) -> str:
        return "openwakeword"

    @property
    def supports_audio_stream(self) -> bool:
        return True

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def models_dir(self) -> Path:
        return self._models_dir

    @property
    def configured_models(self) -> list[str]:
        return list(self._model_specs)

    def _ensure_loaded_locked(self) -> Any:
        if self._model is not None:
            return self._model

        if self._model_factory is _default_model_factory:
            melspec_path, emb_path = ensure_feature_models(
                self._models_dir, auto_download=self._auto_download
            )
            resolved = resolve_wakeword_model_specs(
                self._model_specs,
                self._models_dir,
                root_dir=self._root_dir,
                auto_download=self._auto_download,
            )
            paths = [str(p) for _, p in resolved]
            self._resolved_files = paths
            self._loaded_names = [display for display, _ in resolved]
            # openWakeWord names models loaded by path after their filename stem (e.g. hey_jarvis_v0.1)
            self._name_aliases = {p.stem: display for display, p in resolved}
            self._model = self._model_factory(
                model_paths=paths,
                melspec_model_path=str(melspec_path),
                embedding_model_path=str(emb_path),
            )
        else:
            self._resolved_files = list(self._model_specs)
            self._loaded_names = list(self._model_specs)
            self._name_aliases = {m: m for m in self._model_specs}
            self._model = self._model_factory(
                model_paths=list(self._model_specs),
                melspec_model_path="",
                embedding_model_path="",
            )
        self._last_error = ""
        return self._model

    def ensure_loaded(self) -> None:
        with self._lock:
            try:
                self._ensure_loaded_locked()
            except Exception as exc:
                self._last_error = str(exc)
                raise

    def reset_stream(self) -> None:
        with self._lock:
            self._pcm_buffer.clear()
            if self._model is not None and hasattr(self._model, "reset"):
                with contextlib.suppress(Exception):
                    self._model.reset()

    def _normalize_scores(self, raw_scores: dict[str, Any]) -> dict[str, float]:
        normalized: dict[str, float] = {}
        for k, v in raw_scores.items():
            display = self._name_aliases.get(str(k), str(k))
            score = round(float(v), 4)
            if display not in normalized or score > normalized[display]:
                normalized[display] = score
        return normalized

    def detect_audio_chunk(self, pcm16_bytes: bytes) -> WakeWordMatch:
        """Feed streaming 16kHz 16-bit mono PCM bytes and return wake-word match status."""
        if not pcm16_bytes:
            return WakeWordMatch(threshold=self._threshold, scores=dict(self._last_scores))

        with self._lock:
            try:
                model = self._ensure_loaded_locked()
            except Exception as exc:
                self._last_error = str(exc)
                raise

            self._pcm_buffer.extend(pcm16_bytes)
            best_name = ""
            best_score = 0.0
            latest_scores = dict(self._last_scores)

            while len(self._pcm_buffer) >= OWW_CHUNK_BYTES:
                frame = bytes(self._pcm_buffer[:OWW_CHUNK_BYTES])
                del self._pcm_buffer[:OWW_CHUNK_BYTES]
                samples = np.frombuffer(frame, dtype=np.int16)
                raw_pred = model.predict(samples)
                scores = self._normalize_scores(raw_pred or {})
                latest_scores = scores
                self._last_scores = scores

                if scores:
                    top_name, top_score = max(scores.items(), key=lambda kv: kv[1])
                    if top_score >= best_score:
                        best_name, best_score = top_name, top_score

                    now = time.monotonic()
                    cooldown_ok = (
                        self._last_trigger_mono is None
                        or (now - self._last_trigger_mono) >= self._cooldown_sec
                    )
                    if top_score >= self._threshold and cooldown_ok:
                        self._last_trigger_mono = now
                        self._pcm_buffer.clear()
                        if hasattr(model, "reset"):
                            with contextlib.suppress(Exception):
                                model.reset()
                        return WakeWordMatch(
                            detected=True,
                            model_name=top_name,
                            score=top_score,
                            threshold=self._threshold,
                            scores=scores,
                        )

            return WakeWordMatch(
                detected=False,
                model_name=best_name,
                score=best_score,
                threshold=self._threshold,
                scores=latest_scores,
            )

    def detect_audio_clip(self, audio_bytes: bytes) -> WakeWordMatch:
        """Run openWakeWord over a standalone WAV or raw 16kHz PCM16 audio clip."""
        pcm = decode_audio_to_pcm16_16k(audio_bytes)
        if len(pcm) < 2:
            return WakeWordMatch(threshold=self._threshold)

        with self._lock:
            try:
                model = self._ensure_loaded_locked()
            except Exception as exc:
                self._last_error = str(exc)
                raise

            if hasattr(model, "reset"):
                with contextlib.suppress(Exception):
                    model.reset()

            # Prepend silent warm-up frames so openWakeWord's 5-frame init suppression
            # never masks a wake word spoken right at the start of a clip.
            warmup = np.zeros(OWW_CHUNK_SAMPLES, dtype=np.int16)
            for _ in range(OWW_WARMUP_FRAMES):
                model.predict(warmup)

            # Pad end to multiple of OWW_CHUNK_BYTES
            rem = len(pcm) % OWW_CHUNK_BYTES
            if rem:
                pcm = pcm + bytes(OWW_CHUNK_BYTES - rem)

            peak_scores: dict[str, float] = {}
            for offset in range(0, len(pcm), OWW_CHUNK_BYTES):
                chunk = np.frombuffer(pcm[offset : offset + OWW_CHUNK_BYTES], dtype=np.int16)
                scores = self._normalize_scores(model.predict(chunk) or {})
                for k, v in scores.items():
                    if k not in peak_scores or v > peak_scores[k]:
                        peak_scores[k] = v

            if hasattr(model, "reset"):
                with contextlib.suppress(Exception):
                    model.reset()
            self._pcm_buffer.clear()

            if not peak_scores:
                return WakeWordMatch(threshold=self._threshold)
            top_name, top_score = max(peak_scores.items(), key=lambda kv: kv[1])
            return WakeWordMatch(
                detected=top_score >= self._threshold,
                model_name=top_name,
                score=top_score,
                threshold=self._threshold,
                scores=peak_scores,
            )

    def detect(self, transcript: str, wake_words: list[str]) -> tuple[bool, str]:
        """Fallback text-based detection (used only when audio_bytes is absent, e.g. text hint tests)."""
        phrases: list[str] = []
        for spec in self._model_specs:
            bid = normalize_builtin_id(spec)
            if bid and bid in _BUILTIN_BY_ID:
                phrases.append(_BUILTIN_BY_ID[bid]["phrase"])
                phrases.append(bid)
            else:
                stem = Path(spec).stem
                phrases.append(stem.replace("_", " "))
                phrases.append(stem)
        phrases.extend(wake_words)
        return self._keyword_fallback.detect(transcript, phrases)

    def health_info(self) -> dict[str, Any]:
        installed = is_openwakeword_installed()
        catalog = list_openwakeword_models(self._models_dir)
        ready = False
        err = self._last_error
        if installed:
            try:
                # Check if configured models exist locally without forcing a network download on health check
                melspec = _locate_existing_file("melspectrogram.onnx", self._models_dir)
                emb = _locate_existing_file("embedding_model.onnx", self._models_dir)
                resolve_wakeword_model_specs(
                    self._model_specs,
                    self._models_dir,
                    root_dir=self._root_dir,
                    auto_download=False,
                )
                ready = melspec is not None and emb is not None
                if not ready and not err:
                    err = "缺少共享特征模型（melspectrogram.onnx / embedding_model.onnx），首次启动将自动下载或可点击立即下载。"
            except Exception as exc:
                ready = False
                err = str(exc)
        else:
            err = "未安装 openwakeword / onnxruntime。"

        return {
            "provider": self.name,
            "ok": installed and (ready or self._auto_download),
            "ready": ready,
            "models": list(self._model_specs),
            "threshold": self._threshold,
            "cooldown_sec": self._cooldown_sec,
            "models_dir": str(self._models_dir),
            "feature_models_ready": catalog["feature_models_ready"],
            "message": "openWakeWord 本地 ONNX 唤醒词就绪" if ready else (err or "等待下载模型"),
        }

"""Local Silero VAD v6 (ONNX Runtime) voice activity detector.

Runs the official `snakers4/silero-vad` v6 ONNX model (`silero_vad.onnx`) purely with
`onnxruntime` + `numpy` (zero PyTorch dependency, ~0.1 ms / 32 ms frame on CPU / RK3588).

Inference contract (exact match with `snakers4/silero-vad` v6 `OnnxWrapper`):
- Sample rate: 16000 Hz (512 samples / 32 ms per chunk, 64-sample context) or 8000 Hz (256 samples, 32-sample context)
- Inputs:
    - `input`: float32 `[1, context_size + chunk_samples]` normalized to `[-1.0, 1.0]`
    - `state`: float32 `[2, 1, 128]` recurrent LSTM state
    - `sr`: int64 scalar `16000` (or `8000`)
- Outputs:
    - `output`: float32 `[1, 1]` speech probability in `[0.0, 1.0]`
    - `stateN`: float32 `[2, 1, 128]` updated recurrent LSTM state
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
import threading
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from rebot_agent.voice.base import VadProvider

logger = logging.getLogger("rebot_agent.voice.silero_vad")

SILERO_VAD_VERSION = "v6.3"
SILERO_VAD_MODEL_FILENAME = "silero_vad_v6.onnx"
SILERO_VAD_MODEL_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/src/silero_vad/data/silero_vad.onnx"
)
SILERO_VAD_MODEL_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"

SILERO_SAMPLE_RATE = 16000
SILERO_CHUNK_SAMPLES = 512  # 32 ms at 16 kHz
SILERO_CHUNK_BYTES = SILERO_CHUNK_SAMPLES * 2  # 1024 bytes (16-bit s16le mono)
SILERO_CONTEXT_SAMPLES = 64  # 4 ms context window at 16 kHz
SILERO_STATE_SHAPE = (2, 1, 128)


def is_onnxruntime_installed() -> bool:
    try:
        import onnxruntime  # noqa: F401

        return True
    except Exception:
        return False


def resolve_silero_model_path(
    *,
    model_path: str | Path = "",
    models_dir: str | Path = "data/models/vad",
    root_dir: Path | None = None,
) -> Path:
    """Resolve the local filesystem path for the Silero VAD v6 ONNX model."""
    raw = str(model_path or "").strip()
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else ((root_dir / p) if root_dir is not None else p)
    mdir = Path(models_dir)
    if not mdir.is_absolute() and root_dir is not None:
        mdir = root_dir / mdir
    return mdir / SILERO_VAD_MODEL_FILENAME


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
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError("下载的 Silero VAD v6 模型文件为空。")
        os.replace(tmp_path, target_path)
        return target_path
    except Exception:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()
        raise


def ensure_silero_vad_model(
    target_path: Path,
    *,
    auto_download: bool = True,
    url: str = SILERO_VAD_MODEL_URL,
) -> Path:
    """Return local path to Silero VAD v6 ONNX model, downloading it once if allowed."""
    if target_path.is_file() and target_path.stat().st_size > 0:
        return target_path
    if not auto_download:
        raise FileNotFoundError(
            f"缺少 Silero VAD {SILERO_VAD_VERSION} 模型文件 {target_path}，请先下载模型或开启自动下载。"
        )
    logger.info("Downloading Silero VAD %s ONNX model -> %s", SILERO_VAD_VERSION, target_path)
    return _download_file(url, target_path)


def download_silero_vad_model(
    target_path: Path,
    *,
    force: bool = False,
    url: str = SILERO_VAD_MODEL_URL,
) -> dict[str, Any]:
    """Explicitly download (or verify) the Silero VAD v6 ONNX model file."""
    already_exists = target_path.is_file() and target_path.stat().st_size > 0
    if already_exists and not force:
        return {
            "ok": True,
            "version": SILERO_VAD_VERSION,
            "model_path": str(target_path),
            "downloaded": False,
            "size_bytes": target_path.stat().st_size,
        }
    path = _download_file(url, target_path)
    return {
        "ok": True,
        "version": SILERO_VAD_VERSION,
        "model_path": str(path),
        "downloaded": True,
        "size_bytes": path.stat().st_size,
    }


def _decode_audio_to_pcm16_mono(audio_bytes: bytes, *, target_rate: int = SILERO_SAMPLE_RATE) -> bytes:
    """Decode WAV or raw 16-bit s16le PCM bytes into mono int16 PCM at target_rate."""
    if not audio_bytes:
        return b""
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            rate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sampwidth != 2:
            raise ValueError(f"Silero VAD 仅支持 16-bit PCM WAV，当前位深为 {sampwidth * 8}-bit。")
        samples = np.frombuffer(raw, dtype=np.int16)
        if channels > 1:
            usable = (len(samples) // channels) * channels
            samples = samples[:usable].reshape(-1, channels).mean(axis=1).astype(np.int16)
        if rate != target_rate and len(samples) > 1:
            new_len = max(1, int(round(len(samples) * target_rate / rate)))
            old_x = np.linspace(0.0, 1.0, len(samples), endpoint=False)
            new_x = np.linspace(0.0, 1.0, new_len, endpoint=False)
            samples = np.interp(new_x, old_x, samples.astype(np.float32)).astype(np.int16)
        return samples.tobytes()

    usable = len(audio_bytes) - (len(audio_bytes) % 2)
    return audio_bytes[:usable]


def _default_session_factory(model_path: str) -> Any:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("未安装 onnxruntime，无法加载 Silero VAD v6 模型。") from exc

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    available = ort.get_available_providers()
    providers = ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else None
    return ort.InferenceSession(model_path, providers=providers, sess_options=opts)


class SileroVadProvider(VadProvider):
    """Streaming & clip-level Silero VAD v6 detector powered by ONNX Runtime."""

    def __init__(
        self,
        *,
        threshold: float = 0.5,
        neg_threshold: float | None = None,
        model_path: str | Path = "",
        models_dir: str | Path = "data/models/vad",
        root_dir: Path | None = None,
        auto_download: bool = True,
        sample_rate: int = SILERO_SAMPLE_RATE,
        session_factory: Callable[[str], Any] | None = None,
    ) -> None:
        if sample_rate not in (8000, 16000):
            raise ValueError(f"Silero VAD v6 仅支持 8000Hz 或 16000Hz，收到 {sample_rate}Hz。")
        self._sample_rate = int(sample_rate)
        self._chunk_samples = 512 if self._sample_rate == 16000 else 256
        self._chunk_bytes = self._chunk_samples * 2
        self._context_samples = 64 if self._sample_rate == 16000 else 32

        self._threshold = max(0.05, min(0.95, float(threshold)))
        if neg_threshold is None:
            self._neg_threshold = max(0.01, round(self._threshold - 0.15, 4))
        else:
            self._neg_threshold = max(0.01, min(self._threshold, float(neg_threshold)))

        self._model_path = resolve_silero_model_path(
            model_path=model_path,
            models_dir=models_dir,
            root_dir=root_dir,
        )
        self._auto_download = bool(auto_download)
        self._session_factory = session_factory or _default_session_factory

        self._lock = threading.Lock()
        self._session: Any = None
        self._last_error: str = ""
        self._sr_tensor = np.array(self._sample_rate, dtype=np.int64)

        # Streaming LSTM state & frame alignment buffer (used by process_stream_chunk)
        self._state = np.zeros(SILERO_STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros((1, self._context_samples), dtype=np.float32)
        self._pcm_buffer = bytearray()
        self._last_prob: float = 0.0

    @property
    def name(self) -> str:
        return "silero_vad"

    @property
    def version(self) -> str:
        return SILERO_VAD_VERSION

    @property
    def supports_speech_prob(self) -> bool:
        return True

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def neg_threshold(self) -> float:
        return self._neg_threshold

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def last_prob(self) -> float:
        return self._last_prob

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def last_error(self) -> str:
        return self._last_error

    def _ensure_loaded_locked(self) -> Any:
        if self._session is not None:
            return self._session
        if self._session_factory is _default_session_factory:
            resolved = ensure_silero_vad_model(
                self._model_path,
                auto_download=self._auto_download,
            )
            self._session = self._session_factory(str(resolved))
        else:
            self._session = self._session_factory(str(self._model_path))
        self._last_error = ""
        return self._session

    def ensure_loaded(self) -> None:
        with self._lock:
            try:
                self._ensure_loaded_locked()
            except Exception as exc:
                self._last_error = str(exc)
                raise

    def reset_stream(self) -> None:
        with self._lock:
            self._state = np.zeros(SILERO_STATE_SHAPE, dtype=np.float32)
            self._context = np.zeros((1, self._context_samples), dtype=np.float32)
            self._pcm_buffer.clear()
            self._last_prob = 0.0

    def _run_step(
        self,
        session: Any,
        chunk_bytes: bytes,
        state: np.ndarray,
        context: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        pcm = np.frombuffer(chunk_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        audio = pcm.reshape(1, self._chunk_samples)
        x = np.concatenate([context, audio], axis=1).astype(np.float32, copy=False)
        ort_inputs = {
            "input": x,
            "state": state,
            "sr": self._sr_tensor,
        }
        out, new_state = session.run(None, ort_inputs)
        prob = float(np.asarray(out, dtype=np.float32).reshape(-1)[0])
        prob = max(0.0, min(1.0, prob))
        return prob, np.asarray(new_state, dtype=np.float32), x[:, -self._context_samples :]

    def process_stream_chunk(self, pcm16_bytes: bytes) -> float:
        """Feed streaming 16kHz 16-bit mono PCM bytes and return Silero v6 speech probability [0.0, 1.0].

        Arbitrary capture frame sizes (e.g., 30 ms / 960 bytes) are buffered cleanly into exact
        512-sample (32 ms / 1024-byte) Silero v6 windows while maintaining recurrent LSTM state
        and the 64-sample acoustic context window across frames.
        """
        if not pcm16_bytes:
            return self._last_prob

        with self._lock:
            try:
                session = self._ensure_loaded_locked()
            except Exception as exc:
                self._last_error = str(exc)
                raise

            self._pcm_buffer.extend(pcm16_bytes)
            ran = False
            peak_prob = 0.0
            while len(self._pcm_buffer) >= self._chunk_bytes:
                chunk = bytes(self._pcm_buffer[: self._chunk_bytes])
                del self._pcm_buffer[: self._chunk_bytes]
                prob, self._state, self._context = self._run_step(
                    session, chunk, self._state, self._context
                )
                self._last_prob = prob
                if prob > peak_prob:
                    peak_prob = prob
                ran = True

            return peak_prob if ran else self._last_prob

    def score_audio_clip(self, audio_bytes: bytes) -> float:
        """Evaluate a standalone WAV or raw PCM16 clip without disturbing live streaming state."""
        pcm = _decode_audio_to_pcm16_mono(audio_bytes, target_rate=self._sample_rate)
        if len(pcm) < 2:
            return 0.0

        with self._lock:
            try:
                session = self._ensure_loaded_locked()
            except Exception as exc:
                self._last_error = str(exc)
                raise

            rem = len(pcm) % self._chunk_bytes
            if rem:
                pcm = pcm + bytes(self._chunk_bytes - rem)

            state = np.zeros(SILERO_STATE_SHAPE, dtype=np.float32)
            context = np.zeros((1, self._context_samples), dtype=np.float32)
            peak_prob = 0.0
            for offset in range(0, len(pcm), self._chunk_bytes):
                chunk = pcm[offset : offset + self._chunk_bytes]
                prob, state, context = self._run_step(session, chunk, state, context)
                if prob > peak_prob:
                    peak_prob = prob
            return peak_prob

    def speech_probability(self, pcm_bytes: bytes) -> float:
        return self.score_audio_clip(pcm_bytes)

    def is_speech(self, pcm_bytes: bytes) -> bool:
        return self.score_audio_clip(pcm_bytes) >= self._threshold

    def health_info(self) -> dict[str, Any]:
        installed = is_onnxruntime_installed()
        ready = self._model_path.is_file() and self._model_path.stat().st_size > 0
        loaded = self._session is not None
        err = self._last_error
        if not installed and not err:
            err = "未安装 onnxruntime，无法运行 Silero VAD v6。"
        elif not ready and not err:
            err = (
                f"缺少 Silero VAD {SILERO_VAD_VERSION} 模型文件 ({self._model_path.name})，"
                "首次监听将自动下载或可点击立即下载。"
            )
        return {
            "provider": self.name,
            "version": SILERO_VAD_VERSION,
            "ok": installed and (ready or self._auto_download),
            "ready": ready,
            "loaded": loaded,
            "threshold": self._threshold,
            "neg_threshold": self._neg_threshold,
            "model_path": str(self._model_path),
            "auto_download": self._auto_download,
            "onnxruntime_installed": installed,
            "message": f"Silero VAD {SILERO_VAD_VERSION} 本地 ONNX 模型就绪" if ready else (err or "等待下载模型"),
        }

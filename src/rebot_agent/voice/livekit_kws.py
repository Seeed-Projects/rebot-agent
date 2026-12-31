"""Local streaming wake-word detection using LiveKit WakeWord v2 stateful ONNX models.

Runs one self-contained Causal Conformer ONNX model per wake word purely with
`onnxruntime` + `numpy` (zero extra runtime dependencies):
- Sample rate: 16 kHz mono PCM (80 ms / 1280-sample chunks, float32 in [-1.0, 1.0])
- Each model maintains internal streaming state tensors warmed up on 2.0 s of silence
- Supports safe INT8 quantized models (e.g. MOSS `hello_moss.int8.onnx`, `hey_moss.int8.onnx`,
  `hi_moss.int8.onnx`, `ni_hao_moss.int8.onnx`) as well as FP32 `.onnx` models
- Supports global threshold plus per-model threshold overrides (e.g. `hello_moss=0.25`)
- Disables ONNX Runtime KleidiAI (`mlas.disable_kleidiai=1`) for ARM64 (RK3588/RK3576) safety
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from rebot_agent.voice.base import WakeWordMatch, WakeWordProvider
from rebot_agent.voice.providers import KeywordWakeWordProvider
from rebot_agent.voice.wakeword import decode_audio_to_pcm16_16k

logger = logging.getLogger("rebot_agent.voice.livekit_kws")

LIVEKIT_KWS_SAMPLE_RATE = 16000
LIVEKIT_KWS_FRAME_SAMPLES = 1280  # 80 ms at 16 kHz
LIVEKIT_KWS_FRAME_BYTES = LIVEKIT_KWS_FRAME_SAMPLES * 2  # 2560 bytes (int16)
LIVEKIT_KWS_WARMUP_FRAMES = 25  # 2.0 s silence warmup matching livekit-wakeword training
LIVEKIT_KWS_CLIP_TAIL_PAD_SAMPLES = int(LIVEKIT_KWS_SAMPLE_RATE * 0.4)  # 400 ms trailing pad
MAX_LIVEKIT_MODEL_BYTES = 80 * 1024 * 1024
BUNDLED_LIVEKIT_KWS_ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "livekit_kws"

# onnxruntime >= 1.27 on arm64 runs batch-1 convs through KleidiAI kernels that return wrong scores
_DISABLE_KLEIDIAI_KEY = "mlas.disable_kleidiai"

_FRIENDLY_LABELS: dict[str, str] = {
    "hello_moss": "Hello MOSS",
    "hey_moss": "Hey MOSS",
    "hi_moss": "Hi MOSS",
    "ni_hao_moss": "你好 MOSS",
    "你好_moss": "你好 MOSS",
}


def is_onnxruntime_installed() -> bool:
    try:
        import onnxruntime  # noqa: F401

        return True
    except Exception:
        return False


def canonical_model_id(spec: str | Path) -> str:
    """Normalize a model filename/path/id to its canonical stem (stripping `.onnx` and `.int8`)."""
    raw = str(spec).strip()
    if not raw:
        return ""
    stem = Path(raw).name
    if stem.lower().endswith(".onnx"):
        stem = stem[:-5]
    if stem.lower().endswith(".int8"):
        stem = stem[:-5]
    return stem


def friendly_model_label(model_id: str) -> str:
    cid = canonical_model_id(model_id)
    if cid.lower() in _FRIENDLY_LABELS:
        return _FRIENDLY_LABELS[cid.lower()]
    return cid.replace("_", " ").strip() or model_id


def _sanitize_livekit_filename(filename: str) -> str:
    base = Path(filename).name.strip()
    if not base or base in (".", "..") or "/" in filename or "\\" in filename:
        raise ValueError("非法模型文件名。")
    if not base.lower().endswith(".onnx"):
        raise ValueError("LiveKit 唤醒词模型仅支持 .onnx 格式文件。")
    if not re.fullmatch(r"[A-Za-z0-9._\-\u4e00-\u9fff]+", base):
        raise ValueError("模型文件名包含不支持的特殊字符。")
    return base


def _build_session_options(*, num_threads: int = 1) -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(num_threads))
    opts.inter_op_num_threads = 1
    with contextlib.suppress(RuntimeError):
        opts.add_session_config_entry(_DISABLE_KLEIDIAI_KEY, "1")
    return opts


def _default_session_factory(model_path: str, *, num_threads: int = 1) -> Any:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("未安装 onnxruntime，无法运行 LiveKit 唤醒词模型。") from exc

    opts = _build_session_options(num_threads=num_threads)
    available = ort.get_available_providers()
    providers = ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else None
    session = ort.InferenceSession(model_path, providers=providers, sess_options=opts)
    input_names = {i.name for i in session.get_inputs()}
    if "chunk" not in input_names:
        raise ValueError(
            f"{Path(model_path).name} 不是有效的 LiveKit v2 流式唤醒模型（缺少 'chunk' 输入张量）。"
        )
    return session


def resolve_livekit_models_dir(
    *,
    models_dir: str | Path = "",
    default_models_dir: Path | None = None,
    root_dir: Path | None = None,
) -> Path:
    """Resolve the writable LiveKit KWS models directory (supporting `~`, `$ENV`, and `REBOT_LIVEKIT_KWS_MODELS_DIR`)."""
    base_root = Path(root_dir) if root_dir is not None else Path.cwd()
    raw = str(models_dir or "").strip() or os.environ.get("REBOT_LIVEKIT_KWS_MODELS_DIR", "").strip()
    if raw:
        p = Path(os.path.expandvars(raw)).expanduser()
        return p if p.is_absolute() else (base_root / p)
    if default_models_dir is not None:
        return Path(default_models_dir)
    return base_root / "data" / "models" / "livekit_kws"


def _scan_livekit_dir(target_dir: Path, *, bundled: bool) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not target_dir.is_dir():
        return items
    for item in sorted(target_dir.glob("*.onnx")):
        if not item.is_file():
            continue
        cid = canonical_model_id(item.name)
        items.append(
            {
                "id": cid,
                "label": friendly_model_label(cid),
                "filename": item.name,
                "path": str(item),
                "size_bytes": item.stat().st_size,
                "is_int8": ".int8." in item.name.lower(),
                "bundled": bundled,
            }
        )
    return items


def list_livekit_kws_models(
    models_dir: Path,
    *,
    include_bundled_fallback: bool = True,
) -> dict[str, Any]:
    """Enumerate installed LiveKit v2 streaming `.onnx` wake-word models.

    Uses `models_dir` when it contains user/runtime `.onnx` files; otherwise falls back to the
    package-bundled MOSS INT8 models in `src/rebot_agent/voice/assets/livekit_kws/`.
    """
    models = _scan_livekit_dir(models_dir, bundled=False)
    using_bundled = False
    if not models and include_bundled_fallback and BUNDLED_LIVEKIT_KWS_ASSETS_DIR.is_dir():
        models = _scan_livekit_dir(BUNDLED_LIVEKIT_KWS_ASSETS_DIR, bundled=True)
        using_bundled = len(models) > 0
    total_size = sum(int(m["size_bytes"]) for m in models)
    return {
        "installed": is_onnxruntime_installed(),
        "models_ready": len(models) > 0,
        "models_dir": str(models_dir),
        "bundled_dir": str(BUNDLED_LIVEKIT_KWS_ASSETS_DIR),
        "using_bundled": using_bundled,
        "models": models,
        "total_size_bytes": total_size,
    }


def save_livekit_kws_model(models_dir: Path, filename: str, content: bytes) -> dict[str, Any]:
    """Validate and save an uploaded LiveKit v2 `.onnx` wake-word model into `models_dir`."""
    safe_name = _sanitize_livekit_filename(filename)
    if not content:
        raise ValueError("上传的模型文件为空。")
    if len(content) > MAX_LIVEKIT_MODEL_BYTES:
        raise ValueError(f"模型文件超过大小限制 ({MAX_LIVEKIT_MODEL_BYTES // (1024 * 1024)} MB)。")

    models_dir.mkdir(parents=True, exist_ok=True)
    dest = (models_dir / safe_name).resolve()
    if dest.parent != models_dir.resolve():
        raise ValueError("非法模型保存路径。")

    tmp = dest.with_suffix(".onnx.part")
    tmp.write_bytes(content)
    try:
        if is_onnxruntime_installed():
            _default_session_factory(str(tmp), num_threads=1)
        os.replace(tmp, dest)
    except Exception as exc:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
        raise ValueError(f"无效的 LiveKit v2 ONNX 模型文件: {exc}") from exc

    cid = canonical_model_id(dest.name)
    return {
        "id": cid,
        "label": friendly_model_label(cid),
        "filename": dest.name,
        "path": str(dest),
        "size_bytes": dest.stat().st_size,
        "is_int8": ".int8." in dest.name.lower(),
    }


def delete_livekit_kws_model(models_dir: Path, filename: str) -> bool:
    """Remove a `.onnx` model from `models_dir`."""
    safe_name = _sanitize_livekit_filename(filename)
    target = (models_dir / safe_name).resolve()
    if target.parent != models_dir.resolve() or not target.is_file():
        return False
    target.unlink()
    return True


def resolve_livekit_model_paths(
    specs: list[str] | None,
    models_dir: Path,
    *,
    root_dir: Path | None = None,
    include_bundled_fallback: bool = True,
) -> list[tuple[str, Path]]:
    """Resolve configured model specs (or auto-discover all `*.onnx` in `models_dir` or bundled assets)."""
    cleaned = [s.strip() for s in (specs or []) if s and s.strip()]
    if not cleaned:
        search_dirs = [models_dir]
        if include_bundled_fallback and BUNDLED_LIVEKIT_KWS_ASSETS_DIR.is_dir():
            search_dirs.append(BUNDLED_LIVEKIT_KWS_ASSETS_DIR)
        for scan_dir in search_dirs:
            if not scan_dir.is_dir():
                continue
            discovered: list[tuple[str, Path]] = []
            seen_ids: set[str] = set()
            # Prefer `.int8.onnx` over fp32 if both exist for the same wake word
            all_files = sorted(
                scan_dir.glob("*.onnx"),
                key=lambda p: (0 if ".int8." in p.name.lower() else 1, p.name),
            )
            for path in all_files:
                if not path.is_file():
                    continue
                cid = canonical_model_id(path.name)
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                discovered.append((cid, path.resolve()))
            if discovered:
                return discovered
        return []

    resolved: list[tuple[str, Path]] = []
    seen_paths: set[Path] = set()
    for spec in cleaned:
        p = Path(os.path.expandvars(spec)).expanduser()
        candidates: list[Path] = [p]
        if not p.is_absolute():
            candidates.append(models_dir / p)
            if not spec.lower().endswith(".onnx"):
                candidates.append(models_dir / f"{spec}.int8.onnx")
                candidates.append(models_dir / f"{spec}.onnx")
            if root_dir is not None:
                candidates.append(root_dir / p)
            if include_bundled_fallback and BUNDLED_LIVEKIT_KWS_ASSETS_DIR.is_dir():
                candidates.append(BUNDLED_LIVEKIT_KWS_ASSETS_DIR / p)
                if not spec.lower().endswith(".onnx"):
                    candidates.append(BUNDLED_LIVEKIT_KWS_ASSETS_DIR / f"{spec}.int8.onnx")
                    candidates.append(BUNDLED_LIVEKIT_KWS_ASSETS_DIR / f"{spec}.onnx")

        matched: Path | None = None
        for cand in candidates:
            if cand.is_file() and cand.suffix.lower() == ".onnx":
                matched = cand.resolve()
                break
        if matched is None:
            raise FileNotFoundError(
                f"未找到 LiveKit 唤醒词模型 '{spec}'（搜索目录：{models_dir} / {BUNDLED_LIVEKIT_KWS_ASSETS_DIR}）。"
            )
        if matched not in seen_paths:
            seen_paths.add(matched)
            resolved.append((canonical_model_id(matched.name), matched))
    return resolved


class _LiveKitStream:
    """Per-model stateful ONNX streaming runner matching `livekit.wakeword.model._Stream`."""

    def __init__(self, session: Any, *, warmup_frames: int = LIVEKIT_KWS_WARMUP_FRAMES) -> None:
        self._session = session
        self._state_names = [o.name.removesuffix("_out") for o in session.get_outputs()[1:]]
        self._state: dict[str, np.ndarray] = {
            i.name: np.zeros(i.shape, np.int64 if "int64" in i.type else np.float32)
            for i in session.get_inputs()
            if i.name != "chunk"
        }
        if warmup_frames > 0:
            zero_chunk = np.zeros((1, LIVEKIT_KWS_FRAME_SAMPLES), dtype=np.float32)
            for _ in range(warmup_frames):
                self.step(zero_chunk)
        self._warm_state: dict[str, np.ndarray] = {k: v.copy() for k, v in self._state.items()}

    def step(self, chunk: np.ndarray) -> float:
        out = self._session.run(None, {"chunk": chunk, **self._state})
        self._state = dict(zip(self._state_names, out[1:], strict=False))
        return float(np.asarray(out[0]).reshape(-1)[0])

    def reset(self) -> None:
        self._state = {k: v.copy() for k, v in self._warm_state.items()}


class LiveKitKwsWakeWordProvider(WakeWordProvider):
    """Local streaming multi-model wake-word detector backed by LiveKit WakeWord v2 ONNX."""

    def __init__(
        self,
        *,
        models: list[str] | None = None,
        threshold: float = 0.30,
        model_thresholds: dict[str, float] | None = None,
        cooldown_sec: float = 2.0,
        models_dir: str | Path = "",
        default_models_dir: Path | None = None,
        root_dir: Path | None = None,
        num_threads: int = 1,
        session_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._root_dir = Path(root_dir) if root_dir is not None else Path.cwd()
        self._models_dir = resolve_livekit_models_dir(
            models_dir=models_dir,
            default_models_dir=default_models_dir,
            root_dir=self._root_dir,
        )
        self._model_specs = [m.strip() for m in (models or []) if m and m.strip()]
        self._threshold = max(0.01, min(0.99, float(threshold)))
        self._model_thresholds: dict[str, float] = {}
        for k, v in (model_thresholds or {}).items():
            cid = canonical_model_id(k)
            if cid:
                self._model_thresholds[cid.lower()] = max(0.01, min(0.99, float(v)))
        self._cooldown_sec = max(0.2, float(cooldown_sec))
        self._num_threads = max(1, int(num_threads))
        self._session_factory = session_factory or _default_session_factory

        self._lock = threading.RLock()
        self._streams: dict[str, _LiveKitStream] = {}
        self._resolved_files: list[str] = []
        self._pcm_buf = bytearray()
        self._last_trigger_mono: float | None = None
        self._last_scores: dict[str, float] = {}
        self._last_error: str = ""
        self._text_fallback = KeywordWakeWordProvider()

    @property
    def name(self) -> str:
        return "livekit_kws"

    @property
    def supports_audio_stream(self) -> bool:
        return True

    @property
    def models_dir(self) -> Path:
        return self._models_dir

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def model_thresholds(self) -> dict[str, float]:
        return dict(self._model_thresholds)

    @property
    def loaded_models(self) -> list[str]:
        return list(self._streams.keys())

    def threshold_for(self, model_name: str) -> float:
        cid = canonical_model_id(model_name).lower()
        return self._model_thresholds.get(cid, self._threshold)

    def _ensure_loaded_locked(self) -> dict[str, _LiveKitStream]:
        if self._streams:
            return self._streams

        if self._session_factory is _default_session_factory:
            resolved = resolve_livekit_model_paths(
                self._model_specs,
                self._models_dir,
                root_dir=self._root_dir,
            )
            if not resolved:
                raise FileNotFoundError(
                    f"未在 {self._models_dir} 找到任何 LiveKit v2 唤醒词模型（*.onnx），"
                    "请先上传或放置模型文件。"
                )
            streams: dict[str, _LiveKitStream] = {}
            files: list[str] = []
            for model_id, path in resolved:
                sess = self._session_factory(str(path), num_threads=self._num_threads)
                streams[model_id] = _LiveKitStream(sess)
                files.append(str(path))
            self._streams = streams
            self._resolved_files = files
        else:
            specs = self._model_specs or ["hello_moss"]
            streams = {}
            for spec in specs:
                cid = canonical_model_id(spec) or spec
                sess = self._session_factory(spec, num_threads=self._num_threads)
                streams[cid] = _LiveKitStream(sess)
            self._streams = streams
            self._resolved_files = list(specs)

        self._last_error = ""
        logger.info(
            "Loaded %d LiveKit KWS model(s): %s (thr=%.2f)",
            len(self._streams),
            ", ".join(self._streams.keys()),
            self._threshold,
        )
        return self._streams

    def ensure_loaded(self) -> None:
        with self._lock:
            try:
                self._ensure_loaded_locked()
            except Exception as exc:
                self._last_error = str(exc)
                raise

    def reset_stream(self) -> None:
        with self._lock:
            self._pcm_buf.clear()
            for stream in self._streams.values():
                stream.reset()

    def detect_audio_chunk(self, pcm16_bytes: bytes) -> WakeWordMatch:
        """Feed streaming 16kHz 16-bit mono PCM bytes and return wake-word match status."""
        if not pcm16_bytes:
            return WakeWordMatch(threshold=self._threshold, scores=dict(self._last_scores))

        with self._lock:
            try:
                streams = self._ensure_loaded_locked()
            except Exception as exc:
                self._last_error = str(exc)
                raise

            self._pcm_buf.extend(pcm16_bytes)
            best_name = ""
            best_score = 0.0
            latest_scores = dict(self._last_scores)

            while len(self._pcm_buf) >= LIVEKIT_KWS_FRAME_BYTES:
                frame = bytes(self._pcm_buf[:LIVEKIT_KWS_FRAME_BYTES])
                del self._pcm_buf[:LIVEKIT_KWS_FRAME_BYTES]
                chunk = (
                    np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
                ).reshape(1, LIVEKIT_KWS_FRAME_SAMPLES)

                scores: dict[str, float] = {}
                for name, stream in streams.items():
                    scores[name] = round(stream.step(chunk), 4)
                latest_scores = scores
                self._last_scores = scores

                if not scores:
                    continue
                top_name, top_score = max(scores.items(), key=lambda kv: kv[1])
                if top_score >= best_score:
                    best_name, best_score = top_name, top_score

                # Pick highest-scoring model that clears its own effective threshold
                hits = [
                    (name, sc, self.threshold_for(name))
                    for name, sc in scores.items()
                    if sc >= self.threshold_for(name)
                ]
                if hits:
                    hit_name, hit_score, hit_thr = max(hits, key=lambda item: item[1])
                    now = time.monotonic()
                    cooldown_ok = (
                        self._last_trigger_mono is None
                        or (now - self._last_trigger_mono) >= self._cooldown_sec
                    )
                    if cooldown_ok:
                        self._last_trigger_mono = now
                        self._pcm_buf.clear()
                        for stream in streams.values():
                            stream.reset()
                        return WakeWordMatch(
                            detected=True,
                            model_name=hit_name,
                            score=hit_score,
                            threshold=hit_thr,
                            scores=scores,
                        )

            return WakeWordMatch(
                detected=False,
                model_name=best_name,
                score=best_score,
                threshold=self.threshold_for(best_name) if best_name else self._threshold,
                scores=latest_scores,
            )

    def detect_audio_clip(self, audio_bytes: bytes) -> WakeWordMatch:
        """Run LiveKit KWS over a standalone WAV or raw 16kHz PCM16 audio clip."""
        pcm = decode_audio_to_pcm16_16k(audio_bytes)
        if len(pcm) < 2:
            return WakeWordMatch(threshold=self._threshold)

        with self._lock:
            try:
                streams = self._ensure_loaded_locked()
            except Exception as exc:
                self._last_error = str(exc)
                raise

            for stream in streams.values():
                stream.reset()

            raw_samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            pad = np.zeros(LIVEKIT_KWS_CLIP_TAIL_PAD_SAMPLES, dtype=np.float32)
            samples = np.concatenate([raw_samples, pad])
            rem = len(samples) % LIVEKIT_KWS_FRAME_SAMPLES
            if rem:
                samples = np.concatenate(
                    [samples, np.zeros(LIVEKIT_KWS_FRAME_SAMPLES - rem, dtype=np.float32)]
                )

            peak_scores: dict[str, float] = {name: 0.0 for name in streams}
            for offset in range(0, len(samples), LIVEKIT_KWS_FRAME_SAMPLES):
                chunk = samples[offset : offset + LIVEKIT_KWS_FRAME_SAMPLES].reshape(
                    1, LIVEKIT_KWS_FRAME_SAMPLES
                )
                for name, stream in streams.items():
                    sc = round(stream.step(chunk), 4)
                    if sc > peak_scores[name]:
                        peak_scores[name] = sc

            for stream in streams.values():
                stream.reset()
            self._pcm_buf.clear()

            if not peak_scores:
                return WakeWordMatch(threshold=self._threshold)

            hits = [
                (name, sc, self.threshold_for(name))
                for name, sc in peak_scores.items()
                if sc >= self.threshold_for(name)
            ]
            if hits:
                hit_name, hit_score, hit_thr = max(hits, key=lambda item: item[1])
                return WakeWordMatch(
                    detected=True,
                    model_name=hit_name,
                    score=hit_score,
                    threshold=hit_thr,
                    scores=peak_scores,
                )

            top_name, top_score = max(peak_scores.items(), key=lambda kv: kv[1])
            return WakeWordMatch(
                detected=False,
                model_name=top_name,
                score=top_score,
                threshold=self.threshold_for(top_name),
                scores=peak_scores,
            )

    def detect(self, transcript: str, wake_words: list[str]) -> tuple[bool, str]:
        """Fallback text-based detection when raw audio bytes are absent."""
        phrases: list[str] = []
        model_ids = list(self._streams.keys()) or [canonical_model_id(s) for s in self._model_specs]
        for mid in model_ids:
            if mid:
                phrases.append(friendly_model_label(mid))
                phrases.append(mid.replace("_", " "))
        phrases.extend(wake_words)
        return self._text_fallback.detect(transcript, phrases)

    def health_info(self) -> dict[str, Any]:
        catalog = list_livekit_kws_models(self._models_dir)
        installed = bool(catalog["installed"])
        ready = False
        err = self._last_error
        resolved_names: list[str] = []
        if installed:
            try:
                resolved = resolve_livekit_model_paths(
                    self._model_specs,
                    self._models_dir,
                    root_dir=self._root_dir,
                )
                resolved_names = [name for name, _ in resolved]
                ready = len(resolved) > 0
                if not ready and not err:
                    err = f"未在 {self._models_dir} 找到任何 LiveKit v2 .onnx 模型文件。"
            except Exception as exc:
                ready = False
                err = str(exc)
        else:
            err = "未安装 onnxruntime。"

        return {
            "provider": self.name,
            "ok": installed and (ready or bool(self._streams)),
            "ready": ready,
            "loaded": bool(self._streams),
            "models": resolved_names or list(self._model_specs),
            "threshold": self._threshold,
            "model_thresholds": dict(self._model_thresholds),
            "cooldown_sec": self._cooldown_sec,
            "models_dir": str(self._models_dir),
            "total_size_bytes": catalog["total_size_bytes"],
            "message": (
                f"LiveKit KWS 就绪（{len(resolved_names)} 个模型：{', '.join(resolved_names)}）"
                if ready
                else (err or "等待模型文件")
            ),
        }

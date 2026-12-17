"""Local bilingual (Chinese + English) streaming wake-word detection using Sherpa-ONNX KWS.

Supports:
- Official pre-trained Zipformer Transducer bilingual KWS model
  (`sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20`, ~5.4 MB int8)
- Custom fine-tuned Sherpa-ONNX KWS model directories (`encoder*.onnx`, `decoder*.onnx`,
  `joiner*.onnx`, `tokens.txt`, optional `en.phone`)
- Multi-phrase Chinese / English / mixed wake words (e.g. "你好MOSS", "Hello MOSS",
  "Hey MOSS", "嗨MOSS") automatically compiled to `tokens.txt` phonemes (with Mandarin
  third-tone sandhi and American/British AO1/AA1 variants), plus raw Sherpa-ONNX
  phoneme syntax (`n ǐ h ǎo M AO1 S :1.8 #0.20 @你好MOSS`) and explicit `keywords_file`
- Streaming 16kHz 16-bit mono PCM detection and standalone WAV/PCM clip detection
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from rebot_agent.voice.base import WakeWordMatch, WakeWordProvider
from rebot_agent.voice.providers import KeywordWakeWordProvider
from rebot_agent.voice.wakeword import decode_audio_to_pcm16_16k

logger = logging.getLogger("rebot_agent.voice.sherpa_kws")

SHERPA_KWS_SAMPLE_RATE = 16000
SHERPA_KWS_CHUNK_SAMPLES = 1280  # 80 ms at 16 kHz (matches OWW_CHUNK_BYTES)
SHERPA_KWS_CHUNK_BYTES = SHERPA_KWS_CHUNK_SAMPLES * 2
SHERPA_KWS_DEFAULT_MODEL_ID = "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
SHERPA_KWS_DEFAULT_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
    "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20.tar.bz2"
)

_ZH_INITIAL_RE = re.compile(r"^(zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw])(.+)$")
_TONE3_TO_TONE2 = str.maketrans("ǎěǐǒǔǚ", "áéíóúǘ")
_TONE3_CHARS = frozenset("ǎěǐǒǔǚ")
_CJK_OR_EN_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z][A-Za-z'\-]*")

# Common Chinese-accented English fallback transliterations for mixed-language wake names
_EN_ZH_ACCENT_VARIANTS: dict[str, list[list[str]]] = {
    "MOSS": [["M", "OW1", "S"], ["m", "ò", "s", "ī"], ["m", "ō", "s", "ī"]],
}


def is_sherpa_onnx_installed() -> bool:
    try:
        import sherpa_onnx  # noqa: F401

        return True
    except Exception:
        return False


def resolve_sherpa_kws_model_dir(
    *,
    model_dir: str = "",
    models_dir: Path | None = None,
    root_dir: Path | None = None,
    model_id: str = SHERPA_KWS_DEFAULT_MODEL_ID,
) -> Path:
    base_root = root_dir or Path.cwd()
    raw = (model_dir or "").strip()
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else (base_root / p)
    base_models = models_dir if models_dir is not None else (base_root / "data" / "models" / "sherpa_kws")
    return base_models / model_id


def find_sherpa_kws_artifacts(model_dir: Path, *, use_int8: bool = True) -> dict[str, Path] | None:
    """Locate tokens.txt, encoder, decoder, joiner ONNX files (and optional en.phone) in model_dir."""
    if not model_dir.is_dir():
        return None
    tokens = model_dir / "tokens.txt"
    if not tokens.is_file():
        return None

    def _pick(prefix: str, prefer_int8: bool) -> Path | None:
        cands = sorted(model_dir.glob(f"{prefix}*.onnx"))
        if not cands:
            return None
        # Prefer chunk-16 over chunk-8 if multiple exist (better accuracy at ~0.03 RTF)
        chunk16 = [p for p in cands if "chunk-16" in p.name]
        pool = chunk16 or cands
        int8_list = [p for p in pool if ".int8." in p.name]
        fp32_list = [p for p in pool if ".int8." not in p.name]
        if prefer_int8 and int8_list:
            return int8_list[0]
        if not prefer_int8 and fp32_list:
            return fp32_list[0]
        return pool[0]

    encoder = _pick("encoder", use_int8)
    decoder = _pick("decoder", False)
    joiner = _pick("joiner", use_int8)
    if not (encoder and decoder and joiner):
        return None

    artifacts: dict[str, Path] = {
        "tokens": tokens,
        "encoder": encoder,
        "decoder": decoder,
        "joiner": joiner,
    }
    en_phone = model_dir / "en.phone"
    if en_phone.is_file():
        artifacts["en_phone"] = en_phone
    return artifacts


def download_sherpa_kws_model(
    models_dir: Path,
    *,
    model_id: str = SHERPA_KWS_DEFAULT_MODEL_ID,
    url: str = SHERPA_KWS_DEFAULT_URL,
    force: bool = False,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    """Download and safely extract the official Sherpa-ONNX bilingual KWS model archive."""
    models_dir.mkdir(parents=True, exist_ok=True)
    target_dir = models_dir / model_id
    if not force and find_sherpa_kws_artifacts(target_dir) is not None:
        size = sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file())
        return {
            "ok": True,
            "downloaded": False,
            "model_id": model_id,
            "model_dir": str(target_dir),
            "size_bytes": size,
        }

    archive_tmp = models_dir / f"{model_id}.tar.bz2.part"
    try:
        logger.info("Downloading Sherpa-ONNX KWS model %s -> %s", model_id, target_dir)
        with httpx.Client(follow_redirects=True, timeout=timeout_sec) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with archive_tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        if chunk:
                            fh.write(chunk)

        models_root_resolved = models_dir.resolve()
        with tarfile.open(archive_tmp, mode="r:bz2") as tf:
            for member in tf.getmembers():
                dest = (models_dir / member.name).resolve()
                if not (dest == models_root_resolved or models_root_resolved in dest.parents):
                    raise ValueError(f"Unsafe tar member path: {member.name}")
            tf.extractall(path=models_dir)
    finally:
        with contextlib.suppress(OSError):
            if archive_tmp.exists():
                archive_tmp.unlink()

    if find_sherpa_kws_artifacts(target_dir) is None:
        raise RuntimeError(f"下载解压完成但未在 {target_dir} 找到完整的 Sherpa-ONNX KWS 模型文件。")

    size = sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file())
    return {
        "ok": True,
        "downloaded": True,
        "model_id": model_id,
        "model_dir": str(target_dir),
        "size_bytes": size,
    }


def sherpa_kws_status(
    models_dir: Path,
    *,
    model_dir: str = "",
    root_dir: Path | None = None,
    use_int8: bool = True,
) -> dict[str, Any]:
    resolved = resolve_sherpa_kws_model_dir(
        model_dir=model_dir,
        models_dir=models_dir,
        root_dir=root_dir,
    )
    artifacts = find_sherpa_kws_artifacts(resolved, use_int8=use_int8)
    size_bytes = (
        sum(p.stat().st_size for p in artifacts.values() if p.is_file())
        if artifacts is not None
        else 0
    )
    return {
        "installed": is_sherpa_onnx_installed(),
        "model_ready": artifacts is not None,
        "model_id": resolved.name,
        "model_dir": str(resolved),
        "use_int8": use_int8,
        "size_bytes": size_bytes,
        "has_en_phone": bool(artifacts and "en_phone" in artifacts),
    }


def load_tokens_set(tokens_path: Path) -> set[str]:
    tokens: set[str] = set()
    for line in tokens_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts:
            tokens.add(parts[0])
    return tokens


def load_en_phone_lexicon(en_phone_path: Path | None, valid_tokens: set[str]) -> dict[str, list[list[str]]]:
    lexicon: dict[str, list[list[str]]] = {}
    if en_phone_path is None or not en_phone_path.is_file():
        return lexicon
    for line in en_phone_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        word = parts[0].upper()
        # Strip alternate pronunciation suffix like HELLO(2)
        base_word = re.sub(r"\(\d+\)$", "", word)
        phones = parts[1:]
        if all(p in valid_tokens for p in phones):
            bucket = lexicon.setdefault(base_word, [])
            if phones not in bucket and len(bucket) < 3:
                bucket.append(phones)
    return lexicon


def _split_zh_syllable(syllable: str, valid_tokens: set[str]) -> list[str] | None:
    s = syllable.strip().lower().replace("v", "ü")
    if not s:
        return None
    if s in valid_tokens:
        return [s]
    m = _ZH_INITIAL_RE.match(s)
    if m:
        ini, fin = m.group(1), m.group(2)
        if ini in valid_tokens and fin in valid_tokens:
            return [ini, fin]
        # Handle j/q/x/y ü -> u normalization
        fin_u = fin.replace("ü", "u").replace("ǘ", "ú").replace("ǚ", "ǔ").replace("ǜ", "ù")
        if ini in valid_tokens and fin_u in valid_tokens:
            return [ini, fin_u]
        # Handle zero-tone fallback (strip tone marks)
        if ini in valid_tokens:
            plain = fin_u.translate(
                str.maketrans("āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ", "aaaaeeeeiiiioooouuuuüüüü")
            )
            if plain in valid_tokens:
                return [ini, plain]
    return None


def _chinese_word_to_token_variants(chars: list[str], valid_tokens: set[str]) -> list[list[str]]:
    """Convert consecutive Chinese characters to token sequences (including 3rd-tone sandhi)."""
    if not chars:
        return [[]]
    try:
        from pypinyin import Style, pinyin

        raw = pinyin("".join(chars), style=Style.TONE, heteronym=False, errors="ignore")
        syllables = [item[0] for item in raw if item and item[0]]
    except Exception:
        return []

    if len(syllables) != len(chars):
        return []

    base_seq: list[str] = []
    per_char_sylls: list[str] = []
    for syl in syllables:
        toks = _split_zh_syllable(syl, valid_tokens)
        if not toks:
            return []
        base_seq.extend(toks)
        per_char_sylls.append(syl)

    variants: list[list[str]] = [base_seq]

    # Mandarin 3rd-tone sandhi: two consecutive 3rd tones (e.g. nǐ hǎo -> ní hǎo)
    sandhi_sylls = list(per_char_sylls)
    changed = False
    for idx in range(len(sandhi_sylls) - 1):
        if any(c in _TONE3_CHARS for c in sandhi_sylls[idx]) and any(
            c in _TONE3_CHARS for c in sandhi_sylls[idx + 1]
        ):
            sandhi_sylls[idx] = sandhi_sylls[idx].translate(_TONE3_TO_TONE2)
            changed = True
    if changed:
        sandhi_seq: list[str] = []
        ok = True
        for syl in sandhi_sylls:
            toks = _split_zh_syllable(syl, valid_tokens)
            if not toks:
                ok = False
                break
            sandhi_seq.extend(toks)
        if ok and sandhi_seq not in variants:
            variants.append(sandhi_seq)

    return variants


def _english_word_to_token_variants(
    word: str,
    lexicon: dict[str, list[list[str]]],
    valid_tokens: set[str],
) -> list[list[str]]:
    upper = word.upper()
    variants: list[list[str]] = []
    for seq in lexicon.get(upper, []):
        if seq not in variants:
            variants.append(list(seq))
        # Add American/British AO1 <-> AA1 vowel variant
        if "AO1" in seq:
            alt = ["AA1" if p == "AO1" else p for p in seq]
            if all(p in valid_tokens for p in alt) and alt not in variants:
                variants.append(alt)
        if "AH0" in seq and upper == "HELLO":
            alt = ["EH0" if p == "AH0" else p for p in seq]
            if all(p in valid_tokens for p in alt) and alt not in variants:
                variants.append(alt)

    for extra in _EN_ZH_ACCENT_VARIANTS.get(upper, []):
        if all(p in valid_tokens for p in extra) and extra not in variants:
            variants.append(list(extra))

    return variants[:4]


def _extract_inline_modifiers(raw_line: str) -> tuple[str, list[str], str]:
    """Extract optional Sherpa-ONNX inline `:boost`, `#threshold`, `@label` from a phrase."""
    parts = raw_line.strip().split()
    text_parts: list[str] = []
    modifiers: list[str] = []
    label = ""
    for part in parts:
        if part.startswith("@") and len(part) > 1:
            label = part[1:]
        elif re.fullmatch(r":\d+(?:\.\d+)?", part) or re.fullmatch(r"#\d+(?:\.\d+)?", part):
            modifiers.append(part)
        else:
            text_parts.append(part)
    return " ".join(text_parts), modifiers, label


def compile_sherpa_keywords(
    phrases: list[str],
    *,
    tokens_path: Path,
    en_phone_path: Path | None = None,
    default_boost: float | None = None,
    default_threshold: float | None = None,
) -> tuple[str, list[str]]:
    """Compile human-readable zh/en phrases or raw Sherpa phoneme lines into keywords.txt content.

    Returns `(keywords_txt_content, skipped_phrases)`.
    """
    valid_tokens = load_tokens_set(tokens_path)
    lexicon = load_en_phone_lexicon(en_phone_path, valid_tokens)

    compiled_lines: list[str] = []
    seen_lines: set[str] = set()
    skipped: list[str] = []

    for raw in phrases:
        line = (raw or "").strip()
        if not line or line.startswith("#"):
            continue

        body, modifiers, explicit_label = _extract_inline_modifiers(line)
        if not body:
            continue

        has_boost = any(m.startswith(":") for m in modifiers)
        has_thr = any(m.startswith("#") for m in modifiers)
        eff_mods = list(modifiers)
        if not has_boost and default_boost is not None:
            eff_mods.append(f":{default_boost:.2f}")
        if not has_thr and default_threshold is not None:
            eff_mods.append(f"#{default_threshold:.2f}")

        # 1. Raw pre-tokenized Sherpa-ONNX phoneme line (every token already in tokens.txt)
        raw_tokens = body.split()
        if raw_tokens and all(tok in valid_tokens for tok in raw_tokens):
            label = explicit_label or "_".join(raw_tokens[:4])
            out = " ".join([*raw_tokens, *eff_mods, f"@{label}"])
            if out not in seen_lines:
                seen_lines.add(out)
                compiled_lines.append(out)
            continue

        # 2. Human-readable Chinese / English / mixed phrase
        pieces = _CJK_OR_EN_TOKEN_RE.findall(body)
        if not pieces:
            skipped.append(line)
            continue

        # Group consecutive CJK characters so 3rd-tone sandhi applies across word boundaries
        segments: list[tuple[str, list[str]]] = []
        for piece in pieces:
            is_cjk = "\u4e00" <= piece[0] <= "\u9fff"
            if is_cjk:
                if segments and segments[-1][0] == "zh":
                    segments[-1][1].append(piece)
                else:
                    segments.append(("zh", [piece]))
            else:
                segments.append(("en", [piece]))

        seg_variants: list[list[list[str]]] = []
        ok = True
        for kind, items in segments:
            if kind == "zh":
                vars_for_seg = _chinese_word_to_token_variants(items, valid_tokens)
            else:
                vars_for_seg = _english_word_to_token_variants(items[0], lexicon, valid_tokens)
            if not vars_for_seg:
                ok = False
                break
            seg_variants.append(vars_for_seg)

        if not ok or not seg_variants:
            skipped.append(line)
            continue

        # Cartesian product across segments (capped at 12 pronunciation variants per phrase)
        combos: list[list[str]] = [[]]
        for vars_for_seg in seg_variants:
            next_combos: list[list[str]] = []
            for prefix in combos:
                for v in vars_for_seg:
                    next_combos.append([*prefix, *v])
                    if len(next_combos) >= 12:
                        break
                if len(next_combos) >= 12:
                    break
            combos = next_combos

        clean_label = explicit_label or re.sub(r"[\s,，。！？!?]+", "_", body.strip()).strip("_")
        for seq in combos:
            out = " ".join([*seq, *eff_mods, f"@{clean_label}"])
            if out not in seen_lines:
                seen_lines.add(out)
                compiled_lines.append(out)

    return ("\n".join(compiled_lines) + ("\n" if compiled_lines else "")), skipped


class SherpaKwsWakeWordProvider(WakeWordProvider):
    """Streaming local bilingual (zh/en) wake-word detector backed by Sherpa-ONNX KeywordSpotter."""

    def __init__(
        self,
        *,
        keywords: list[str] | None = None,
        keywords_file: str = "",
        keywords_score: float = 1.8,
        keywords_threshold: float = 0.22,
        cooldown_sec: float = 2.0,
        model_dir: str = "",
        models_dir: Path | None = None,
        root_dir: Path | None = None,
        use_int8: bool = True,
        num_threads: int = 2,
        auto_download: bool = True,
        spotter_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._root_dir = Path(root_dir) if root_dir is not None else Path.cwd()
        self._models_dir = (
            Path(models_dir) if models_dir is not None else (self._root_dir / "data" / "models" / "sherpa_kws")
        )
        self._model_dir_override = (model_dir or "").strip()
        self._keywords = [k.strip() for k in (keywords or []) if k and k.strip()]
        if not self._keywords:
            self._keywords = ["你好MOSS", "Hello MOSS", "Hey MOSS", "嗨MOSS"]
        self._keywords_file_override = (keywords_file or "").strip()
        self._keywords_score = max(0.1, min(10.0, float(keywords_score)))
        self._keywords_threshold = max(0.01, min(0.99, float(keywords_threshold)))
        self._cooldown_sec = max(0.2, float(cooldown_sec))
        self._use_int8 = bool(use_int8)
        self._num_threads = max(1, int(num_threads))
        self._auto_download = bool(auto_download)
        self._spotter_factory = spotter_factory

        self._lock = threading.RLock()
        self._spotter: Any = None
        self._stream: Any = None
        self._pcm_buf = bytearray()
        self._last_trigger_mono: float = 0.0
        self._compiled_keywords_path: Path | None = None
        self._skipped_phrases: list[str] = []
        self._loaded_model_dir: Path | None = None
        self._load_error: str = ""
        self._text_fallback = KeywordWakeWordProvider()

    @property
    def name(self) -> str:
        return "sherpa_kws"

    @property
    def supports_audio_stream(self) -> bool:
        return True

    @property
    def models_dir(self) -> Path:
        return self._models_dir

    @property
    def threshold(self) -> float:
        return self._keywords_threshold

    def detect(self, transcript: str, wake_words: list[str]) -> tuple[bool, str]:
        return self._text_fallback.detect(transcript, wake_words)

    def _resolve_keywords_file(self, artifacts: dict[str, Path]) -> Path:
        if self._keywords_file_override:
            p = Path(self._keywords_file_override)
            resolved = p if p.is_absolute() else (self._root_dir / p)
            if not resolved.is_file():
                raise FileNotFoundError(f"指定的 Sherpa-ONNX 关键词文件不存在: {resolved}")
            self._skipped_phrases = []
            return resolved

        content, skipped = compile_sherpa_keywords(
            self._keywords,
            tokens_path=artifacts["tokens"],
            en_phone_path=artifacts.get("en_phone"),
            default_boost=self._keywords_score,
            default_threshold=self._keywords_threshold,
        )
        self._skipped_phrases = skipped
        if not content.strip():
            raise RuntimeError(
                f"无法将唤醒词 {self._keywords} 转换为有效音素序列，请检查词表或直接提供 keywords.txt。"
            )
        self._models_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix="keywords_", suffix=".txt", dir=str(self._models_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
            dest = self._models_dir / "_active_keywords.txt"
            os.replace(tmp_name, dest)
            self._compiled_keywords_path = dest
            return dest
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise

    def ensure_loaded(self) -> Any:
        with self._lock:
            if self._spotter is not None:
                return self._spotter

            if self._spotter_factory is not None:
                self._spotter = self._spotter_factory(
                    keywords=list(self._keywords),
                    keywords_score=self._keywords_score,
                    keywords_threshold=self._keywords_threshold,
                )
                self._stream = self._spotter.create_stream()
                self._load_error = ""
                return self._spotter

            try:
                import sherpa_onnx
            except Exception as exc:
                self._load_error = "未安装 sherpa-onnx，请执行 uv add sherpa-onnx pypinyin 后重试。"
                raise RuntimeError(self._load_error) from exc

            target_dir = resolve_sherpa_kws_model_dir(
                model_dir=self._model_dir_override,
                models_dir=self._models_dir,
                root_dir=self._root_dir,
            )
            artifacts = find_sherpa_kws_artifacts(target_dir, use_int8=self._use_int8)
            if artifacts is None:
                if self._auto_download and not self._model_dir_override:
                    download_sherpa_kws_model(self._models_dir)
                    artifacts = find_sherpa_kws_artifacts(target_dir, use_int8=self._use_int8)
                if artifacts is None:
                    self._load_error = (
                        f"未找到 Sherpa-ONNX KWS 模型文件 ({target_dir})，请先在语音页面点击「下载中英唤醒模型」。"
                    )
                    raise FileNotFoundError(self._load_error)

            kw_file = self._resolve_keywords_file(artifacts)
            try:
                spotter = sherpa_onnx.KeywordSpotter(
                    tokens=str(artifacts["tokens"]),
                    encoder=str(artifacts["encoder"]),
                    decoder=str(artifacts["decoder"]),
                    joiner=str(artifacts["joiner"]),
                    num_threads=self._num_threads,
                    keywords_file=str(kw_file),
                    keywords_score=self._keywords_score,
                    keywords_threshold=self._keywords_threshold,
                    provider="cpu",
                )
            except Exception as exc:
                self._load_error = str(exc)
                raise RuntimeError(f"初始化 Sherpa-ONNX KeywordSpotter 失败: {exc}") from exc

            self._spotter = spotter
            self._stream = spotter.create_stream()
            self._loaded_model_dir = target_dir
            self._load_error = ""
            logger.info(
                "Loaded Sherpa-ONNX KWS (%s, int8=%s, keywords=%s)",
                target_dir.name,
                self._use_int8,
                self._keywords,
            )
            return self._spotter

    def reset_stream(self) -> None:
        with self._lock:
            self._pcm_buf.clear()
            if self._spotter is not None and self._stream is not None:
                with contextlib.suppress(Exception):
                    self._spotter.reset_stream(self._stream)

    def detect_audio_chunk(self, pcm16_bytes: bytes) -> WakeWordMatch:
        if not pcm16_bytes:
            return WakeWordMatch(threshold=self._keywords_threshold)

        with self._lock:
            spotter = self.ensure_loaded()
            if self._stream is None:
                self._stream = spotter.create_stream()
            self._pcm_buf.extend(pcm16_bytes)

            best_label = ""
            while len(self._pcm_buf) >= SHERPA_KWS_CHUNK_BYTES:
                chunk_raw = bytes(self._pcm_buf[:SHERPA_KWS_CHUNK_BYTES])
                del self._pcm_buf[:SHERPA_KWS_CHUNK_BYTES]
                samples = np.frombuffer(chunk_raw, dtype=np.int16).astype(np.float32) / 32768.0
                self._stream.accept_waveform(SHERPA_KWS_SAMPLE_RATE, samples)
                while spotter.is_ready(self._stream):
                    spotter.decode_stream(self._stream)
                hit = str(spotter.get_result(self._stream) or "").strip()
                if hit:
                    best_label = hit
                    spotter.reset_stream(self._stream)
                    break

            if best_label:
                now = time.monotonic()
                if (now - self._last_trigger_mono) >= self._cooldown_sec:
                    self._last_trigger_mono = now
                    self._pcm_buf.clear()
                    return WakeWordMatch(
                        detected=True,
                        model_name=best_label,
                        score=1.0,
                        threshold=self._keywords_threshold,
                        scores={best_label: 1.0},
                    )

            return WakeWordMatch(
                detected=False,
                model_name="",
                score=0.0,
                threshold=self._keywords_threshold,
                scores={},
            )

    def detect_audio_clip(self, audio_bytes: bytes) -> WakeWordMatch:
        pcm = decode_audio_to_pcm16_16k(audio_bytes)
        if not pcm:
            return WakeWordMatch(threshold=self._keywords_threshold)

        with self._lock:
            spotter = self.ensure_loaded()
            stream = spotter.create_stream()
            raw_samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            pad = np.zeros(int(0.4 * SHERPA_KWS_SAMPLE_RATE), dtype=np.float32)
            samples = np.concatenate([pad, raw_samples, pad])

            detected_label = ""
            step = SHERPA_KWS_CHUNK_SAMPLES
            for start in range(0, len(samples), step):
                stream.accept_waveform(SHERPA_KWS_SAMPLE_RATE, samples[start : start + step])
                while spotter.is_ready(stream):
                    spotter.decode_stream(stream)
                hit = str(spotter.get_result(stream) or "").strip()
                if hit:
                    detected_label = hit
                    break

            if not detected_label:
                stream.accept_waveform(
                    SHERPA_KWS_SAMPLE_RATE,
                    np.zeros(int(0.5 * SHERPA_KWS_SAMPLE_RATE), dtype=np.float32),
                )
                if hasattr(stream, "input_finished"):
                    stream.input_finished()
                while spotter.is_ready(stream):
                    spotter.decode_stream(stream)
                detected_label = str(spotter.get_result(stream) or "").strip()

            if detected_label:
                return WakeWordMatch(
                    detected=True,
                    model_name=detected_label,
                    score=1.0,
                    threshold=self._keywords_threshold,
                    scores={detected_label: 1.0},
                )
            return WakeWordMatch(
                detected=False,
                model_name="",
                score=0.0,
                threshold=self._keywords_threshold,
                scores={},
            )

    def health_info(self) -> dict[str, Any]:
        status = sherpa_kws_status(
            self._models_dir,
            model_dir=self._model_dir_override,
            root_dir=self._root_dir,
            use_int8=self._use_int8,
        )
        ok = bool(status["installed"] and (status["model_ready"] or self._spotter is not None))
        err = self._load_error
        if not ok and not err:
            if not status["installed"]:
                err = "未安装 sherpa-onnx。"
            elif not status["model_ready"]:
                err = "Sherpa-ONNX 中英双语唤醒模型尚未下载。"
        return {
            "provider": self.name,
            "ok": ok,
            "installed": status["installed"],
            "model_ready": status["model_ready"],
            "loaded": self._spotter is not None,
            "model_id": status["model_id"],
            "model_dir": status["model_dir"],
            "use_int8": self._use_int8,
            "keywords": list(self._keywords),
            "keywords_file": self._keywords_file_override,
            "skipped_phrases": list(self._skipped_phrases),
            "score": self._keywords_score,
            "threshold": self._keywords_threshold,
            "cooldown_sec": self._cooldown_sec,
            "error": err,
        }

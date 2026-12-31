"""Zero-PyTorch streaming 67mm IPDnet2 ONNX DoA engine, MVDR+PEM beamformer, and D&S KWS splitter.

Designed for ReSpeaker XVF3800 6-channel full-duplex capture (16 kHz, s16le):
  - CH1 (idx 0): (8, 0) XVF3800 processed beam (NS + AEC + AES + AGC, optional fallback)
  - CH2 (idx 1): (5, 0) Aligned far-end playback reference (MUX_FAR_END_SYSDELAY)
  - CH3..CH6 (idx 2..5): (7, 0..3) 4-mic linear AEC residuals ->
      * IPDnet2 ONNX DoA (100 ms)
      * Delay-and-Sum beamformer -> LiveKit KWS (80 ms, un-AGC'd reference scale)
      * Diagonal-loaded MVDR (online R_nn) + Phase-Coherence Soft Mask (PEM)
        + 90 Hz HPF + Speech-Gated Linear AGC + 4ch Retroactive Pre-roll -> Silero VAD & Cloud STT
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rebot_agent.voice.respeaker_doa import ReSpeakerDoaReading

logger = logging.getLogger("rebot_agent.voice.ipdnet2_doa")

SAMPLE_RATE = 16000
SPEED_OF_SOUND = 343.0
USB_6CH_CHANNELS = 6
RAW_MIC_INDICES = (2, 3, 4, 5)  # CH3..CH6

# Default 67mm production square mic geometry (meters)
DEFAULT_67MM_MIC_POS = np.array(
    [
        [0.0335, -0.0335, 0.0],
        [0.0335, 0.0335, 0.0],
        [-0.0335, 0.0335, 0.0],
        [-0.0335, -0.0335, 0.0],
    ],
    dtype=np.float32,
)

# onnxruntime >= 1.27 on arm64 runs batch-1 convs through KleidiAI kernels that can return wrong values
_DISABLE_KLEIDIAI_KEY = "mlas.disable_kleidiai"

BUNDLED_VOICE_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_DOA_MODEL_FILENAME = "ipdnet2_67mm_stream_int8.onnx"
DEFAULT_DOA_MODEL_REL = Path("data") / "models" / "doa" / DEFAULT_DOA_MODEL_FILENAME
BUNDLED_DOA_MODEL_PATH = BUNDLED_VOICE_ASSETS_DIR / DEFAULT_DOA_MODEL_FILENAME
BUNDLED_DOA_META_PATH = BUNDLED_VOICE_ASSETS_DIR / "stream_meta.npz"
_DEFAULT_DOA_MODEL_FILENAMES = (
    DEFAULT_DOA_MODEL_FILENAME,
    "ipdnet2_stream_int8.onnx",
    "ipdnet2_stream_fp32.onnx",
)


def _repo_root_hint() -> Path | None:
    parents = Path(__file__).resolve().parents
    return parents[3] if len(parents) > 3 else None


def resolve_doa_model_path(
    model_path: str | Path = "",
    *,
    root_dir: Path | None = None,
    data_dir: Path | None = None,
) -> Path:
    """Resolve IPDnet2 streaming ONNX model path with portable fallbacks.

    Search order:
      1. Explicit `model_path` (or `REBOT_DOA_MODEL_PATH` env var when omitted), supporting
         `~` and `$ENV` expansion plus relative lookup against `root_dir`, `data_dir`,
         editable repo root, and bundled `voice/assets/`.
      2. Custom/runtime overrides in `<data_dir>/models/doa/` and `<root_dir>/data/models/doa/`.
      3. Package-bundled default model `src/rebot_agent/voice/assets/ipdnet2_67mm_stream_int8.onnx`.
    """
    base_root = Path(root_dir) if root_dir is not None else Path.cwd()
    eff_data_dir = Path(data_dir) if data_dir is not None else None
    repo_root = _repo_root_hint() if root_dir is None else None

    raw = str(model_path or "").strip() or os.environ.get("REBOT_DOA_MODEL_PATH", "").strip()
    if raw:
        expanded = Path(os.path.expandvars(raw)).expanduser()
        if expanded.is_absolute():
            return expanded

        explicit_candidates: list[Path] = []
        norm_raw = raw.replace("\\", "/")
        if eff_data_dir is not None:
            if norm_raw.startswith("data/"):
                explicit_candidates.append(eff_data_dir / norm_raw[len("data/") :])
            explicit_candidates.append(eff_data_dir / "models" / "doa" / expanded)
        explicit_candidates.append(base_root / expanded)
        if repo_root is not None:
            explicit_candidates.append(repo_root / expanded)
        explicit_candidates.append(BUNDLED_VOICE_ASSETS_DIR / expanded)

        for cand in explicit_candidates:
            if cand.is_file():
                return cand
        return base_root / expanded

    search_dirs: list[Path] = []
    if eff_data_dir is not None:
        search_dirs.append(eff_data_dir / "models" / "doa")
    search_dirs.append(base_root / "data" / "models" / "doa")
    if repo_root is not None and eff_data_dir is None:
        search_dirs.append(repo_root / "data" / "models" / "doa")
    search_dirs.append(BUNDLED_VOICE_ASSETS_DIR)

    seen_dirs: set[Path] = set()
    for d in search_dirs:
        try:
            key = d.resolve()
        except OSError:
            key = d
        if key in seen_dirs:
            continue
        seen_dirs.add(key)
        for fname in _DEFAULT_DOA_MODEL_FILENAMES:
            cand = d / fname
            if cand.is_file():
                return cand

    return BUNDLED_DOA_MODEL_PATH


def map_doa_angle(raw_deg: float, *, offset_deg: float = 0.0, flip_sign: bool = False) -> float:
    deg = -float(raw_deg) if flip_sign else float(raw_deg)
    return (deg + float(offset_deg)) % 360.0


@dataclass(slots=True)
class IPDnet2DoaStep:
    raw_azi_deg: float
    adjusted_azi_deg: float
    mse: float
    speech_detected: bool
    infer_ms: float
    tracks: list[tuple[float, float]]


def _default_ort_session_factory(model_path: str, *, num_threads: int = 2) -> Any:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("未安装 onnxruntime，无法运行 IPDnet2 ONNX DoA 模型。") from exc

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(num_threads))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    with contextlib.suppress(RuntimeError):
        opts.add_session_config_entry(_DISABLE_KLEIDIAI_KEY, "1")
    available = ort.get_available_providers()
    providers = ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else None
    return ort.InferenceSession(model_path, sess_options=opts, providers=providers)


class IPDnet2ONNXDoaEngine:
    """Zero-PyTorch, drift-free dual-slot streaming IPDnet2 ONNX inference engine on CPU."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        meta_path: str | Path | None = None,
        mse_thresh: float | None = None,
        num_threads: int = 2,
        dual_slot: bool = True,
        half_period_frames: int = 15,
        fn_sample_len: int = 50,
        angle_offset_deg: float = 0.0,
        flip_sign: bool = False,
        session_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.onnx_path = Path(os.path.expandvars(str(onnx_path))).expanduser()
        if meta_path is not None:
            self.meta_path = Path(os.path.expandvars(str(meta_path))).expanduser()
        else:
            sibling_meta = self.onnx_path.parent / "stream_meta.npz"
            self.meta_path = sibling_meta if sibling_meta.is_file() else BUNDLED_DOA_META_PATH
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"未找到 IPDnet2 ONNX 模型文件: {self.onnx_path}")
        if not self.meta_path.is_file():
            raise FileNotFoundError(f"未找到 IPDnet2 元数据文件: {self.meta_path}")

        meta = np.load(self.meta_path)
        self.template_ri = meta["template_ri"].astype(np.float32)  # (360, 512, 3)
        self.azi_grid_deg = meta["azi_grid_deg"].astype(np.float32)  # (360,)
        self.mic_pos = (
            meta["mic_pos"].astype(np.float32) if "mic_pos" in meta else DEFAULT_67MM_MIC_POS.copy()
        )
        self.mse_thresh = float(mse_thresh if mse_thresh is not None else float(meta["mse_thresh"]))
        self.num_mambas = int(meta["num_mambas"])
        self.fs = int(meta["fs"])
        self.nfft = int(meta["nfft"])
        self.hop_len = int(meta["hop_len"])  # 320
        self.win_len = self.nfft             # 512
        self.overlap = self.win_len - self.hop_len  # 192
        self.frames_per_chunk = 5            # 5 * 320 = 1600 samples = 100 ms
        self.chunk_samples = self.frames_per_chunk * self.hop_len

        self.dual_slot = bool(dual_slot)
        self.half_period = max(5, int(half_period_frames))
        self.fn_sample_len = max(10, int(fn_sample_len))
        self.fn_alpha = (self.fn_sample_len - 1.0) / (self.fn_sample_len + 1.0)
        self.angle_offset_deg = float(angle_offset_deg)
        self.flip_sign = bool(flip_sign)

        n = np.arange(self.win_len, dtype=np.float32)
        self.window = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / self.win_len)).astype(np.float32)

        self._tpl_flat = self.template_ri.reshape(self.template_ri.shape[0], -1)  # (360, 1536)
        self._tpl_norm2 = np.sum(self._tpl_flat * self._tpl_flat, axis=-1)        # (360,)
        self._feat_dim = self._tpl_flat.shape[1]

        factory = session_factory or _default_ort_session_factory
        self.sess = factory(str(self.onnx_path), num_threads=num_threads)
        self.reset_state()

    def _new_slot(self) -> dict[str, Any]:
        return {
            "age": 0,
            "enc": np.zeros((256, 8, 4), dtype=np.float32),
            "conv": np.zeros((self.num_mambas, 16, 192, 3), dtype=np.float32),
            "ssm": np.zeros((self.num_mambas, 16, 192, 16), dtype=np.float32),
            "mu": 0.0,
            "fidx": 0,
        }

    def reset_state(self) -> None:
        self.stft_tail = np.zeros((self.overlap, 4), dtype=np.float32)
        self.slots = [self._new_slot(), self._new_slot()] if self.dual_slot else [self._new_slot()]
        self.step_cnt = 0

    def _compute_raw_stft(self, chunk_4ch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if chunk_4ch.shape != (self.chunk_samples, 4):
            raise ValueError(f"Expected ({self.chunk_samples}, 4), got {chunk_4ch.shape}")
        buf = np.concatenate([self.stft_tail, chunk_4ch], axis=0)  # (1792, 4)
        self.stft_tail = buf[-self.overlap :].copy()

        frames = np.stack(
            [buf[t * self.hop_len : t * self.hop_len + self.win_len] for t in range(self.frames_per_chunk)],
            axis=0,
        )  # (5, 512, 4)
        frames = frames * self.window[None, :, None]
        spec = np.fft.rfft(frames, n=self.nfft, axis=1)[:, 1:, :]  # (5, 256, 4)
        spec = spec.transpose(2, 1, 0)  # (4, 256, 5)
        real = spec.real.astype(np.float32, copy=False)
        imag = spec.imag.astype(np.float32, copy=False)
        mag = np.sqrt(real * real + imag * imag)
        return real, imag, mag

    def _step_slot(
        self,
        slot: dict[str, Any],
        real: np.ndarray,
        imag: np.ndarray,
        mag: np.ndarray,
    ) -> np.ndarray:
        mu = float(slot["mu"])
        fidx = int(slot["fidx"])
        mus = np.empty((1, 1, self.frames_per_chunk), dtype=np.float32)
        for t in range(self.frames_per_chunk):
            mean_t = float(mag[:, :, t].mean())
            if fidx < self.fn_sample_len:
                mu = (mu * fidx + mean_t) / (fidx + 1)
            else:
                mu = self.fn_alpha * mu + (1.0 - self.fn_alpha) * mean_t
            mus[0, 0, t] = mu
            fidx += 1
        slot["mu"] = mu
        slot["fidx"] = fidx

        denom = mus + 1e-6
        feat = np.concatenate([real / denom, imag / denom], axis=0)[None, ...].astype(np.float32)
        pred_ipd, n_enc, n_conv, n_ssm = self.sess.run(
            None,
            {
                "stft_chunk": feat,
                "enc_state": slot["enc"],
                "conv_states": slot["conv"],
                "ssm_states": slot["ssm"],
            },
        )
        slot["enc"] = n_enc
        slot["conv"] = n_conv
        slot["ssm"] = n_ssm
        slot["age"] = int(slot["age"]) + 1
        return pred_ipd

    def _decode_doa(self, pred_ipd: np.ndarray) -> list[tuple[float, float]]:
        p = pred_ipd[0, 0]  # (512, 3, S)
        n_src = p.shape[-1]
        p_flat = p.reshape(-1, n_src).T  # (S, 1536)
        p_norm2 = np.sum(p_flat * p_flat, axis=-1, keepdims=True)  # (S, 1)
        dot = p_flat @ self._tpl_flat.T  # (S, 360)
        mse_all = (p_norm2 + self._tpl_norm2[None, :] - 2.0 * dot) / float(self._feat_dim)
        best_idx = np.argmin(mse_all, axis=-1)
        best_mse = mse_all[np.arange(n_src), best_idx]
        best_azi = self.azi_grid_deg[best_idx]
        order = np.argsort(best_mse)
        return [(float(best_azi[i]) % 360.0, float(best_mse[i])) for i in order]

    def push_and_infer(
        self,
        chunk_4ch: np.ndarray,
        *,
        angle_offset_deg: float | None = None,
        flip_sign: bool | None = None,
        mse_thresh: float | None = None,
    ) -> IPDnet2DoaStep:
        """Process 100ms (1600x4) float32 audio and return structured DoA + speech activity."""
        t0 = time.perf_counter()
        real, imag, mag = self._compute_raw_stft(chunk_4ch)

        if not self.dual_slot:
            pred = self._step_slot(self.slots[0], real, imag, mag)
        else:
            if self.step_cnt > 0 and self.step_cnt % self.half_period == 0:
                reset_idx = (self.step_cnt // self.half_period) % 2
                self.slots[reset_idx] = self._new_slot()

            p0 = self._step_slot(self.slots[0], real, imag, mag)
            p1 = self._step_slot(self.slots[1], real, imag, mag)
            pred = p0 if int(self.slots[0]["age"]) >= int(self.slots[1]["age"]) else p1

        self.step_cnt += 1
        tracks = self._decode_doa(pred)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        use_offset = self.angle_offset_deg if angle_offset_deg is None else float(angle_offset_deg)
        use_flip = self.flip_sign if flip_sign is None else bool(flip_sign)
        use_thresh = self.mse_thresh if mse_thresh is None else float(mse_thresh)

        raw_deg, best_mse = tracks[0]
        adj_deg = map_doa_angle(raw_deg, offset_deg=use_offset, flip_sign=use_flip)
        return IPDnet2DoaStep(
            raw_azi_deg=raw_deg,
            adjusted_azi_deg=adj_deg,
            mse=best_mse,
            speech_detected=(best_mse < use_thresh),
            infer_ms=infer_ms,
            tracks=tracks,
        )


class StreamingDelayAndSum:
    """Low-latency streaming 50%-overlap Hann STFT Delay-and-Sum beamformer for 4-mic array.

    Maintains constant 32ms internal buffer (nfft=512, hop=256 @ 16kHz) so any arbitrary input
    chunk length L (e.g., 480 samples = 30ms) always produces exact length L output samples.
    """

    def __init__(
        self,
        mic_pos: np.ndarray = DEFAULT_67MM_MIC_POS,
        *,
        fs: int = SAMPLE_RATE,
        nfft: int = 512,
        hop: int = 256,
        speed: float = SPEED_OF_SOUND,
    ) -> None:
        self.mic_pos = mic_pos.astype(np.float64)
        self.n_mics = self.mic_pos.shape[0]
        self.fs = fs
        self.nfft = nfft
        self.hop = hop
        self.speed = speed

        # Periodic Hann window has exact 1.0 COLA at 50% overlap (hop = nfft // 2)
        n = np.arange(nfft, dtype=np.float64)
        self.win = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / nfft)).astype(np.float32)
        self._win_col = self.win[:, None]
        freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)

        azi_rad = np.deg2rad(np.arange(360, dtype=np.float64))
        u_vecs = np.stack([np.cos(azi_rad), np.sin(azi_rad), np.zeros_like(azi_rad)], axis=-1)
        proj = np.einsum("gd,md->gm", u_vecs, self.mic_pos) / speed
        phase = -2.0 * np.pi * freqs[None, :, None] * proj[:, None, :]
        self.steer = (np.exp(1j * phase) / float(self.n_mics)).astype(np.complex64)
        self.reset()

    def reset(self) -> None:
        # Invariant: len(_in_buf) + len(_out_buf) == nfft (512) -> always >= L output samples ready
        self._in_buf = np.zeros((self.hop, self.n_mics), dtype=np.float32)
        self._ola_tail = np.zeros(self.hop, dtype=np.float32)
        self._out_buf = np.zeros(self.hop, dtype=np.float32)

    def process(self, raw4_f32: np.ndarray, steer_deg: float | None) -> np.ndarray:
        """Process `(L, 4)` float32 audio and return exact `(L,)` float32 beamformed mono audio."""
        n_in = len(raw4_f32)
        if n_in == 0:
            return np.zeros(0, dtype=np.float32)

        self._in_buf = np.concatenate([self._in_buf, raw4_f32.astype(np.float32, copy=False)], axis=0)
        deg_idx = int(round(float(steer_deg))) % 360 if steer_deg is not None else None
        steer_vec = self.steer[deg_idx] if deg_idx is not None else None

        produced: list[np.ndarray] = []
        while len(self._in_buf) >= self.nfft:
            frame = self._in_buf[: self.nfft] * self._win_col
            if steer_vec is None:
                y_frame = frame[:, 0]
            else:
                spec = np.fft.rfft(frame, axis=0)
                y_frame = np.fft.irfft(np.sum(spec * steer_vec, axis=1), n=self.nfft).astype(np.float32)
            produced.append(self._ola_tail + y_frame[: self.hop])
            self._ola_tail = y_frame[self.hop :].copy()
            self._in_buf = self._in_buf[self.hop :]

        if produced:
            self._out_buf = np.concatenate([self._out_buf, *produced], axis=0)

        out = self._out_buf[:n_in].copy()
        self._out_buf = self._out_buf[n_in:]
        return out


class _StreamingBiquadHPF:
    """Zero-dependency 2nd-order Butterworth high-pass filter (Direct Form II Transposed)."""

    def __init__(self, cutoff_hz: float = 120.0, *, fs: float = float(SAMPLE_RATE)) -> None:
        self.cutoff_hz = max(0.0, float(cutoff_hz))
        self.fs = float(fs)
        self._z1 = 0.0
        self._z2 = 0.0
        if self.cutoff_hz > 0.0 and self.cutoff_hz < self.fs * 0.45:
            w0 = 2.0 * math.pi * self.cutoff_hz / self.fs
            c = math.cos(w0)
            s = math.sin(w0)
            alpha = s / math.sqrt(2.0)
            a0 = 1.0 + alpha
            self._b0 = ((1.0 + c) * 0.5) / a0
            self._b1 = -(1.0 + c) / a0
            self._b2 = self._b0
            self._a1 = (-2.0 * c) / a0
            self._a2 = (1.0 - alpha) / a0
            self._enabled = True
        else:
            self._b0 = 1.0
            self._b1 = 0.0
            self._b2 = 0.0
            self._a1 = 0.0
            self._a2 = 0.0
            self._enabled = False

    def reset(self) -> None:
        self._z1 = 0.0
        self._z2 = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        if not self._enabled or len(x) == 0:
            return x
        b0, b1, b2, a1, a2 = self._b0, self._b1, self._b2, self._a1, self._a2
        z1, z2 = self._z1, self._z2
        y = np.empty(len(x), dtype=np.float32)
        for i, xi_val in enumerate(x.tolist()):
            yi = b0 * xi_val + z1
            z1 = b1 * xi_val - a1 * yi + z2
            z2 = b2 * xi_val - a2 * yi
            y[i] = yi
        self._z1 = z1
        self._z2 = z2
        return y


class SpeechGatedLinearAGC:
    """Speech-gated slow linear AGC + transparent soft-knee limiter (linear below -2.8 dBFS).

    Avoids sample-wise `tanh` harmonic distortion on normal speech while freezing gain during
    non-speech frames so mechanical arm motor noise is never pumped up during silence.
    """

    def __init__(
        self,
        *,
        target_rms: float = 0.13,
        min_gain: float = 1.0,
        max_gain: float = 9.0,
        init_gain: float = 4.5,
        attack_alpha: float = 0.12,
        release_alpha: float = 0.025,
        knee: float = 0.72,
    ) -> None:
        self.target_rms = float(target_rms)
        self.min_gain = float(min_gain)
        self.max_gain = max(self.min_gain, float(max_gain))
        self.init_gain = float(np.clip(init_gain, self.min_gain, self.max_gain))
        self.attack_alpha = float(attack_alpha)
        self.release_alpha = float(release_alpha)
        self.knee = float(knee)
        self.gain = self.init_gain
        self._noise_rms = 0.005

    def reset(self) -> None:
        self.gain = self.init_gain
        self._noise_rms = 0.005

    def apply_fixed(self, x: np.ndarray, gain: float | None = None) -> np.ndarray:
        """Apply gain + transparent soft-knee limiter without mutating adaptive AGC state."""
        if len(x) == 0:
            return x
        g = self.gain if gain is None else float(gain)
        y = (x * g).astype(np.float32, copy=True)
        abs_y = np.abs(y)
        over = abs_y > self.knee
        if np.any(over):
            headroom = 0.98 - self.knee
            excess = (abs_y[over] - self.knee) / headroom
            y[over] = np.sign(y[over]) * (self.knee + headroom * np.tanh(excess))
        return y

    def process(self, x: np.ndarray, *, speech_active: bool) -> np.ndarray:
        if len(x) == 0:
            return x
        rms = float(np.sqrt(np.mean(x * x))) + 1e-7
        if not speech_active:
            self._noise_rms = 0.96 * self._noise_rms + 0.04 * rms
        elif rms > max(self._noise_rms * 1.4, 0.004):
            desired = float(np.clip(self.target_rms / rms, self.min_gain, self.max_gain))
            alpha = self.attack_alpha if desired < self.gain else self.release_alpha
            self.gain = (1.0 - alpha) * self.gain + alpha * desired
        return self.apply_fixed(x, self.gain)


class StreamingMVDRBeamformer:
    """Causal 4-mic STFT MVDR beamformer with online R_nn, WNG protection, and optional PEM soft mask.

    On the 67mm ReSpeaker XVF3800 array, arm motor noise and nonlinear loudspeaker residual echo are
    strongly low-rank (84-98% energy in top-2 spatial eigenmodes) and CH6 often runs +3.5-4.6 dB hotter.
    Updating the 4x4 noise spatial covariance R_nn on non-speech frames lets diagonal-loaded MVDR place
    deep distortionless spatial nulls on both interferers while preserving unity gain toward the speaker.
    """

    def __init__(
        self,
        mic_pos: np.ndarray = DEFAULT_67MM_MIC_POS,
        *,
        fs: int = SAMPLE_RATE,
        nfft: int = 512,
        hop: int = 256,
        speed: float = SPEED_OF_SOUND,
        rnn_alpha: float = 0.96,
        diag_load_low: float = 0.06,
        diag_load_high: float = 0.025,
        wng_max_norm2: float = 2.8,
        enable_pem: bool = True,
        pem_floor: float = 0.28,
        pem_power: float = 0.65,
        pem_min_hz: float = 380.0,
    ) -> None:
        self.mic_pos = mic_pos.astype(np.float64)
        self.n_mics = self.mic_pos.shape[0]
        self.fs = fs
        self.nfft = nfft
        self.hop = hop
        self.n_bins = nfft // 2 + 1
        self.rnn_alpha = float(rnn_alpha)
        self.wng_max_norm2 = float(wng_max_norm2)
        self.enable_pem = bool(enable_pem)
        self.pem_floor = float(np.clip(pem_floor, 0.05, 1.0))
        self.pem_power = float(pem_power)

        n = np.arange(nfft, dtype=np.float64)
        self.win = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / nfft)).astype(np.float32)
        self._win_col = self.win[:, None]
        self.freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)

        # Array propagation steering vector a(f, theta) = exp(+j * 2*pi*f * (u·p_m)/c)
        azi_rad = np.deg2rad(np.arange(360, dtype=np.float64))
        u_vecs = np.stack([np.cos(azi_rad), np.sin(azi_rad), np.zeros_like(azi_rad)], axis=-1)
        proj = np.einsum("gd,md->gm", u_vecs, self.mic_pos) / speed
        phase = 2.0 * np.pi * self.freqs[None, :, None] * proj[:, None, :]
        self.a_vec = np.exp(1j * phase).astype(np.complex64)  # (360, F, 4)

        self._diag_load = np.where(self.freqs < 400.0, diag_load_low, diag_load_high).astype(np.float32)
        self._pem_mask_bins = self.freqs >= float(pem_min_hz)
        self._eye4 = np.eye(self.n_mics, dtype=np.complex64)[None, :, :]
        self.reset()

    def reset(self) -> None:
        self._in_buf4 = np.zeros((self.hop, self.n_mics), dtype=np.float32)
        self._ola_tail = np.zeros(self.hop, dtype=np.float32)
        self._out_buf = np.zeros(self.hop, dtype=np.float32)
        self._rnn = (np.eye(self.n_mics, dtype=np.complex64)[None, :, :] * 1e-6).repeat(self.n_bins, axis=0)
        self._rnn_count = 0
        self._w_smooth: np.ndarray | None = None
        self._pem_coh_smooth = np.ones(self.n_bins, dtype=np.float32)

    def _solve_mvdr_conj(self, steer_deg: float | None, rnn: np.ndarray, rnn_count: int) -> np.ndarray:
        """Compute conjugate MVDR weights w^H of shape (F, 4) satisfying w^H a = 1."""
        if steer_deg is None:
            # Before DOA locks, inverse-variance weighting suppresses hotter channels (e.g. CH6)
            diag_var = np.real(np.diagonal(rnn, axis1=1, axis2=2)) + 1e-9
            inv_v = 1.0 / diag_var
            return (inv_v / np.sum(inv_v, axis=1, keepdims=True)).astype(np.complex64)

        deg_idx = int(round(float(steer_deg))) % 360
        a = self.a_vec[deg_idx]  # (F, 4)
        if rnn_count < 8:
            return (np.conj(a) / float(self.n_mics)).astype(np.complex64)

        tr = np.real(np.trace(rnn, axis1=1, axis2=2)).astype(np.float32)
        load = (self._diag_load * (tr / float(self.n_mics)) + 1e-9)[:, None, None]
        R_reg = rnn + load * self._eye4
        z = np.linalg.solve(R_reg, a[:, :, None])[..., 0]
        denom = np.maximum(np.real(np.sum(np.conj(a) * z, axis=1, keepdims=True)), 1e-12)
        w = z / denom

        # White Noise Gain (WNG) clamp: pull back toward D&S if ||w||^2 exceeds limit
        norm2 = np.sum(np.abs(w) ** 2, axis=1, keepdims=True)
        excess = norm2 > self.wng_max_norm2
        if np.any(excess):
            w_ds = a / float(self.n_mics)
            ratio = np.sqrt(self.wng_max_norm2 / np.maximum(norm2, 1e-9))
            w = np.where(excess, ratio * w + (1.0 - ratio) * w_ds, w)
            g = np.sum(np.conj(w) * a, axis=1, keepdims=True)
            w = w / np.where(np.abs(g) > 1e-9, np.conj(g), 1.0)
        return np.conj(w).astype(np.complex64)

    def process(
        self,
        raw4_f32: np.ndarray,
        *,
        steer_deg: float | None,
        update_noise: bool,
    ) -> np.ndarray:
        """Process `(L, 4)` float32 audio and return exact `(L,)` float32 MVDR(+PEM) mono audio."""
        n_in = len(raw4_f32)
        if n_in == 0:
            return np.zeros(0, dtype=np.float32)

        self._in_buf4 = np.concatenate([self._in_buf4, raw4_f32.astype(np.float32, copy=False)], axis=0)
        produced: list[np.ndarray] = []

        while len(self._in_buf4) >= self.nfft:
            frame4 = self._in_buf4[: self.nfft] * self._win_col
            X = np.fft.rfft(frame4, axis=0).astype(np.complex64)  # (F, 4)

            if update_noise:
                cov = np.einsum("fi,fj->fij", X, np.conj(X))
                if self._rnn_count == 0:
                    self._rnn = cov.copy()
                else:
                    a_eff = min(self.rnn_alpha, self._rnn_count / (self._rnn_count + 1.0))
                    self._rnn = a_eff * self._rnn + (1.0 - a_eff) * cov
                self._rnn_count += 1

            w_new = self._solve_mvdr_conj(steer_deg, self._rnn, self._rnn_count)
            self._w_smooth = w_new.copy() if self._w_smooth is None else (0.65 * self._w_smooth + 0.35 * w_new)
            Y = np.sum(X * self._w_smooth, axis=1)

            if self.enable_pem and steer_deg is not None:
                deg_idx = int(round(float(steer_deg))) % 360
                aligned = X * np.conj(self.a_vec[deg_idx])
                coh_num = np.abs(np.sum(aligned, axis=1)) ** 2
                coh_den = float(self.n_mics) * np.sum(np.abs(aligned) ** 2, axis=1) + 1e-12
                coh = np.clip(coh_num / coh_den, 0.0, 1.0).astype(np.float32)
                self._pem_coh_smooth = 0.55 * self._pem_coh_smooth + 0.45 * coh
                g_pem = np.where(
                    self._pem_mask_bins,
                    np.maximum(self.pem_floor, np.power(self._pem_coh_smooth, self.pem_power)),
                    1.0,
                )
                Y = Y * g_pem

            y_frame = np.fft.irfft(Y, n=self.nfft).astype(np.float32)
            produced.append(self._ola_tail + y_frame[: self.hop])
            self._ola_tail = y_frame[self.hop :].copy()
            self._in_buf4 = self._in_buf4[self.hop :]

        if produced:
            self._out_buf = np.concatenate([self._out_buf, *produced], axis=0)
        out = self._out_buf[:n_in].copy()
        self._out_buf = self._out_buf[n_in:]
        return out

    def rebeamform_block(self, raw4_f32: np.ndarray, steer_deg: float) -> np.ndarray:
        """Statelessly re-beamform a buffered 4ch pre-roll block using the current frozen R_nn
        and a newly locked target `steer_deg`, without mutating live streaming STFT state.
        """
        n_in = len(raw4_f32)
        if n_in == 0:
            return np.zeros(0, dtype=np.float32)

        w_conj = self._solve_mvdr_conj(steer_deg, self._rnn, self._rnn_count)
        deg_idx = int(round(float(steer_deg))) % 360
        a_conj = np.conj(self.a_vec[deg_idx])

        # Pad front/back by `hop` so exact 50%-overlap COLA covers every sample in [0, n_in)
        pad_tail = (self.hop - (n_in % self.hop)) % self.hop + self.hop
        padded = np.concatenate(
            [
                np.zeros((self.hop, self.n_mics), dtype=np.float32),
                raw4_f32.astype(np.float32, copy=False),
                np.zeros((pad_tail, self.n_mics), dtype=np.float32),
            ],
            axis=0,
        )
        out = np.zeros(len(padded), dtype=np.float32)
        pem_coh = np.ones(self.n_bins, dtype=np.float32)

        for start in range(0, len(padded) - self.nfft + 1, self.hop):
            frame4 = padded[start : start + self.nfft] * self._win_col
            X = np.fft.rfft(frame4, axis=0).astype(np.complex64)
            Y = np.sum(X * w_conj, axis=1)
            if self.enable_pem:
                aligned = X * a_conj
                coh_num = np.abs(np.sum(aligned, axis=1)) ** 2
                coh_den = float(self.n_mics) * np.sum(np.abs(aligned) ** 2, axis=1) + 1e-12
                coh = np.clip(coh_num / coh_den, 0.0, 1.0).astype(np.float32)
                pem_coh = 0.55 * pem_coh + 0.45 * coh
                g_pem = np.where(
                    self._pem_mask_bins,
                    np.maximum(self.pem_floor, np.power(pem_coh, self.pem_power)),
                    1.0,
                )
                Y = Y * g_pem
            out[start : start + self.nfft] += np.fft.irfft(Y, n=self.nfft).astype(np.float32)

        return out[self.hop : self.hop + n_in].copy()


@dataclass(slots=True)
class Frame6ChResult:
    speech_pcm: bytes
    kws_pcm: bytes
    ref_rms: float
    doa_step: IPDnet2DoaStep | None
    doa_reading: ReSpeakerDoaReading | None
    doa_speech_streak: int
    steer_deg: float | None
    ch1_rms: float = 0.0


class ReSpeaker6ChProcessor:
    """Unified 6-channel soft-splitter:
    - CH3..6 -> IPDnet2 ONNX DOA + D&S -> KWS
    - CH3..6 -> MVDR(R_nn) + PEM + 90Hz HPF + Speech-Gated Linear AGC (default `mvdr_pem`) -> VAD/STT
      (also supports `mvdr`, legacy `ds` + tanh, or `ch1` onboard processed beam).
    """

    def __init__(
        self,
        doa_engine: IPDnet2ONNXDoaEngine,
        *,
        hold_sec: float = 1.5,
        angle_offset_deg: float = 0.0,
        flip_sign: bool = False,
        mse_thresh: float | None = None,
        speech_source: str = "mvdr_pem",
        speech_gain: float = 4.5,
        speech_hpf_hz: float = 90.0,
        pem_floor: float = 0.28,
    ) -> None:
        self.doa_engine = doa_engine
        self.beamformer = StreamingDelayAndSum(mic_pos=doa_engine.mic_pos)
        self.hold_sec = max(0.1, float(hold_sec))
        self.angle_offset_deg = float(angle_offset_deg)
        self.flip_sign = bool(flip_sign)
        self.mse_thresh = mse_thresh
        src = str(speech_source or "mvdr_pem").strip().lower()
        if src not in ("mvdr_pem", "mvdr", "ds", "ch1"):
            src = "mvdr_pem"
        self.speech_source = src
        self.speech_gain = max(0.5, min(12.0, float(speech_gain)))
        self.speech_hpf = _StreamingBiquadHPF(cutoff_hz=speech_hpf_hz, fs=float(SAMPLE_RATE))
        self.speech_mvdr: StreamingMVDRBeamformer | None = (
            StreamingMVDRBeamformer(
                mic_pos=doa_engine.mic_pos,
                enable_pem=(src == "mvdr_pem"),
                pem_floor=pem_floor,
            )
            if src in ("mvdr_pem", "mvdr")
            else None
        )
        self.speech_agc = SpeechGatedLinearAGC(
            target_rms=0.13,
            min_gain=1.0,
            max_gain=max(9.0, self.speech_gain),
            init_gain=self.speech_gain,
        )

        self._doa_buf = np.zeros((0, 4), dtype=np.float32)
        self._doa_speech_streak = 0
        self._recent_steps: deque[tuple[float, float, bool]] = deque(maxlen=12)
        self._last_active_raw_deg: float | None = None
        self._last_active_mono: float = 0.0
        self._samples_since_speech: int = SAMPLE_RATE  # starts ready for initial R_nn warmup
        self._smoothed_raw_deg: float | None = None
        self._smoothed_adj_deg: float | None = None
        self._smooth_alpha: float = 0.35
        self._last_step: IPDnet2DoaStep | None = None
        self._last_reading: ReSpeakerDoaReading | None = None

    @property
    def doa_speech_streak(self) -> int:
        return self._doa_speech_streak

    @property
    def last_active_raw_deg(self) -> float | None:
        return self._last_active_raw_deg

    @property
    def last_reading(self) -> ReSpeakerDoaReading | None:
        return self._last_reading

    @property
    def last_step(self) -> IPDnet2DoaStep | None:
        return self._last_step

    def clear_barge_history(self) -> None:
        self._recent_steps.clear()
        self._doa_speech_streak = 0

    def eval_barge_cluster(
        self,
        *,
        required_frames: int = 3,
        window_frames: int | None = None,
        max_mse: float = 0.18,
        max_spread_deg: float = 35.0,
    ) -> tuple[bool, float | None, float, float]:
        """Check whether at least `required_frames` of the last `window_frames` 100ms steps form a tight
        high-confidence human speech cluster (e.g. 3-of-5 sliding window resists momentary motor spikes).

        Returns:
            (triggered, cluster_mean_deg, cluster_max_mse, cluster_spread_deg)
        """
        n_req = max(1, int(required_frames))
        win_n = n_req if window_frames is None else max(n_req, int(window_frames))
        if len(self._recent_steps) < n_req:
            return False, None, 1.0, 360.0
        window = list(self._recent_steps)[-win_n:]
        good = [(deg % 360.0, mse) for deg, mse, det in window if det and mse < float(max_mse)]
        if len(good) < n_req:
            worst_mse = max(mse for _deg, mse, _det in window)
            return False, None, worst_mse, 360.0

        # Exact circular-arc cluster search: any cluster of arc <= max_spread_deg (<180°)
        # starts at one of its members `anchor` with all members in [0, max_spread_deg] CCW.
        best_cluster: list[tuple[float, float]] | None = None
        best_key: tuple[float, float] = (1e9, 1e9)
        min_spread_seen = 360.0

        for anchor_deg, _anchor_mse in good:
            rel = sorted(
                (((deg - anchor_deg) % 360.0, deg, mse) for deg, mse in good),
                key=lambda item: item[0],
            )
            if len(rel) >= n_req:
                span_k = rel[n_req - 1][0]
                if span_k < min_spread_seen:
                    min_spread_seen = span_k
            in_arc = [(deg, mse) for off, deg, mse in rel if off <= float(max_spread_deg)]
            if len(in_arc) >= n_req:
                # Pick the n_req lowest-MSE frames inside this tight angular arc
                chosen = sorted(in_arc, key=lambda item: item[1])[:n_req]
                c_degs = [d for d, _m in chosen]
                c_spread = 0.0
                for i in range(len(c_degs)):
                    for j in range(i + 1, len(c_degs)):
                        diff = abs(((c_degs[i] - c_degs[j] + 180.0) % 360.0) - 180.0)
                        if diff > c_spread:
                            c_spread = diff
                c_max_mse = max(m for _d, m in chosen)
                key = (c_max_mse, c_spread)
                if key < best_key:
                    best_key = key
                    best_cluster = chosen

        if best_cluster is None:
            return False, None, max(m for _d, m in good), min_spread_seen

        degs = [d for d, _m in best_cluster]
        sin_m = sum(math.sin(math.radians(d)) for d in degs) / len(degs)
        cos_m = sum(math.cos(math.radians(d)) for d in degs) / len(degs)
        mean_deg = math.degrees(math.atan2(sin_m, cos_m)) % 360.0
        return True, mean_deg, best_key[0], best_key[1]

    def reset(self) -> None:
        self.doa_engine.reset_state()
        self.beamformer.reset()
        if self.speech_mvdr is not None:
            self.speech_mvdr.reset()
        self.speech_hpf.reset()
        self.speech_agc.reset()
        self._doa_buf = np.zeros((0, 4), dtype=np.float32)
        self._doa_speech_streak = 0
        self._recent_steps.clear()
        self._last_active_raw_deg = None
        self._last_active_mono = 0.0
        self._samples_since_speech = SAMPLE_RATE
        self._smoothed_raw_deg = None
        self._smoothed_adj_deg = None
        self._last_step = None
        self._last_reading = None

    def rebeamform_preroll(
        self,
        raw_6ch_pcm16: bytes,
        steer_deg: float | None = None,
    ) -> bytes:
        """Retroactively re-beamform buffered raw 6ch pre-roll audio toward a locked raw DOA angle.

        Eliminates unsteered onset audio (when speech starts after >1.5s silence or during DOA
        barge-in) using the frozen pre-utterance MVDR R_nn + PEM + HPF + current AGC gain.
        Returns empty bytes when re-beamforming is not applicable (e.g. `ch1` or no DOA yet).
        """
        if self.speech_source == "ch1":
            return b""
        use_steer = self._last_active_raw_deg if steer_deg is None else float(steer_deg)
        if use_steer is None:
            return b""
        usable = (len(raw_6ch_pcm16) // (USB_6CH_CHANNELS * 2)) * (USB_6CH_CHANNELS * 2)
        if usable <= 0:
            return b""

        arr = np.frombuffer(raw_6ch_pcm16[:usable], dtype=np.int16).reshape(-1, USB_6CH_CHANNELS)
        raw4_f32 = arr[:, list(RAW_MIC_INDICES)].astype(np.float32) / 32768.0

        local_hpf = _StreamingBiquadHPF(cutoff_hz=self.speech_hpf.cutoff_hz, fs=float(SAMPLE_RATE))
        if self.speech_mvdr is not None:
            bf_f32 = self.speech_mvdr.rebeamform_block(raw4_f32, use_steer)
            clean_f32 = local_hpf.process(bf_f32)
            speech_f32 = self.speech_agc.apply_fixed(clean_f32)
        else:
            # Legacy `ds` mode retroactive pass with a fresh stateless D&S beamformer
            local_ds = StreamingDelayAndSum(mic_pos=self.doa_engine.mic_pos)
            bf_f32 = local_ds.process(raw4_f32, use_steer)
            clean_f32 = local_hpf.process(bf_f32)
            speech_f32 = np.tanh(clean_f32 * self.speech_gain).astype(np.float32)

        speech_i16 = np.round(np.clip(speech_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
        return speech_i16.tobytes()

    @staticmethod
    def _circular_ema(prev_deg: float | None, new_deg: float, alpha: float) -> float:
        if prev_deg is None or alpha >= 1.0:
            return float(new_deg) % 360.0
        delta = ((float(new_deg) - float(prev_deg) + 180.0) % 360.0) - 180.0
        return (float(prev_deg) + float(alpha) * delta) % 360.0

    def process_frame(
        self,
        raw_6ch_pcm16: bytes,
        *,
        angle_offset_deg: float | None = None,
        flip_sign: bool | None = None,
        mse_thresh: float | None = None,
    ) -> Frame6ChResult:
        usable = (len(raw_6ch_pcm16) // (USB_6CH_CHANNELS * 2)) * (USB_6CH_CHANNELS * 2)
        if usable <= 0:
            return Frame6ChResult(b"", b"", 0.0, None, None, self._doa_speech_streak, None)

        arr = np.frombuffer(raw_6ch_pcm16[:usable], dtype=np.int16).reshape(-1, USB_6CH_CHANNELS)
        ch1_col = arr[:, 0].astype(np.float32)
        ch1_rms = float(np.sqrt(np.mean(ch1_col * ch1_col))) if len(ch1_col) else 0.0
        ref_col = arr[:, 1].astype(np.float32)
        ref_rms = float(np.sqrt(np.mean(ref_col * ref_col))) if len(ref_col) else 0.0

        raw4_f32 = arr[:, list(RAW_MIC_INDICES)].astype(np.float32) / 32768.0
        self._doa_buf = np.concatenate([self._doa_buf, raw4_f32], axis=0)

        use_offset = self.angle_offset_deg if angle_offset_deg is None else float(angle_offset_deg)
        use_flip = self.flip_sign if flip_sign is None else bool(flip_sign)
        use_thresh = self.mse_thresh if mse_thresh is None else float(mse_thresh)

        latest_step: IPDnet2DoaStep | None = None
        latest_reading: ReSpeakerDoaReading | None = None
        chunk_n = self.doa_engine.chunk_samples
        while len(self._doa_buf) >= chunk_n:
            chunk = self._doa_buf[:chunk_n]
            self._doa_buf = self._doa_buf[chunk_n:]
            step = self.doa_engine.push_and_infer(
                chunk,
                angle_offset_deg=use_offset,
                flip_sign=use_flip,
                mse_thresh=use_thresh,
            )
            latest_step = step
            self._last_step = step
            self._recent_steps.append((step.adjusted_azi_deg, step.mse, step.speech_detected))
            step_now = time.monotonic()
            if step.speech_detected:
                # Snap immediately on fresh utterance (>0.8s silence) or confident new speaker jump (>35°);
                # otherwise apply circular EMA smoothing to suppress ±3-5° frame jitter without wraparound jump.
                stale = self._smoothed_raw_deg is None or (step_now - self._last_active_mono) > 0.8
                raw_jump = (
                    abs(((step.raw_azi_deg - self._smoothed_raw_deg + 180.0) % 360.0) - 180.0)
                    if self._smoothed_raw_deg is not None
                    else 0.0
                )
                alpha = 1.0 if (stale or (raw_jump > 35.0 and step.mse < 0.14)) else self._smooth_alpha
                self._smoothed_raw_deg = self._circular_ema(self._smoothed_raw_deg, step.raw_azi_deg, alpha)
                self._smoothed_adj_deg = map_doa_angle(
                    self._smoothed_raw_deg, offset_deg=use_offset, flip_sign=use_flip
                )
                self._doa_speech_streak += 1
                self._last_active_raw_deg = self._smoothed_raw_deg
                self._last_active_mono = step_now
            else:
                self._doa_speech_streak = 0

            # Hold last valid smoothed speech angle during silence (just like realtime_compare --plot
            # and hardware ReSpeaker DOA_VALUE) so the UI compass never flashes random noise angles.
            eff_thresh = self.doa_engine.mse_thresh if use_thresh is None else float(use_thresh)
            disp_raw = round(self._smoothed_raw_deg) % 360 if self._smoothed_raw_deg is not None else None
            disp_adj = round(self._smoothed_adj_deg) % 360 if self._smoothed_adj_deg is not None else None
            active_tracks = [round(a, 1) for a, m in step.tracks if m < eff_thresh]
            if not active_tracks and disp_raw is not None:
                active_tracks = [float(disp_raw)]
            latest_reading = ReSpeakerDoaReading(
                available=True,
                doa_deg=disp_raw,
                adjusted_doa_deg=disp_adj,
                speech_detected=step.speech_detected,
                azimuth_deg=active_tracks,
                azimuth_rad=[round(math.radians(a), 4) for a in active_tracks],
                firmware_version=f"ipdnet2_onnx(mse={step.mse:.3f},{step.infer_ms:.1f}ms)",
                error="",
            )
            self._last_reading = latest_reading

        now_mono = time.monotonic()
        steer_deg: float | None = None
        if self._last_active_raw_deg is not None and (now_mono - self._last_active_mono) <= self.hold_sec:
            steer_deg = self._last_active_raw_deg

        speech_now = bool(self._last_step is not None and self._last_step.speech_detected)
        if speech_now:
            self._samples_since_speech = 0
        else:
            self._samples_since_speech = min(SAMPLE_RATE * 10, self._samples_since_speech + len(raw4_f32))
        # Freeze R_nn during active speech + 150ms hangover so target speech never leaks into noise covariance
        safe_noise_update = (not speech_now) and (self._samples_since_speech >= int(0.15 * SAMPLE_RATE))

        kws_f32 = self.beamformer.process(raw4_f32, steer_deg)
        kws_i16 = np.round(np.clip(kws_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
        if self.speech_mvdr is not None:
            mvdr_f32 = self.speech_mvdr.process(
                raw4_f32,
                steer_deg=steer_deg,
                update_noise=safe_noise_update,
            )
            speech_clean = self.speech_hpf.process(mvdr_f32)
            speech_f32 = self.speech_agc.process(speech_clean, speech_active=speech_now)
            speech_i16 = np.round(np.clip(speech_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
            speech_pcm = speech_i16.tobytes()
        elif self.speech_source == "ds":
            speech_clean = self.speech_hpf.process(kws_f32)
            speech_f32 = np.tanh(speech_clean * self.speech_gain)
            speech_i16 = np.round(np.clip(speech_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
            speech_pcm = speech_i16.tobytes()
        else:
            speech_pcm = np.ascontiguousarray(arr[:, 0]).tobytes()
        return Frame6ChResult(
            speech_pcm=speech_pcm,
            kws_pcm=kws_i16.tobytes(),
            ref_rms=ref_rms,
            doa_step=latest_step,
            doa_reading=latest_reading,
            doa_speech_streak=self._doa_speech_streak,
            steer_deg=steer_deg,
            ch1_rms=ch1_rms,
        )

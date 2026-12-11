"""NanoTrack Siamese single-object tracker with RKNN NPU / ONNX CPU / OpenCV fallback,
core-region HSV dual-gate anti-drift verification, and global Re-ID re-acquisition.

Extracted from `/data/rebot_ws/camera_holder/backend/src/rebot_trackcam/trackers/nanotrack_rknn.py`.
"""

from __future__ import annotations

import inspect
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rebot_agent.vision.models import BUNDLED_TRACKING_ASSETS_DIR

logger = logging.getLogger("rebot_agent.vision.nanotrack")


def restore_std_logging() -> None:
    """Undo rknn-toolkit-lite2's global logging level renaming (INFO->I, WARNING->W)."""
    for name, level in (
        ("CRITICAL", logging.CRITICAL),
        ("ERROR", logging.ERROR),
        ("WARNING", logging.WARNING),
        ("INFO", logging.INFO),
        ("DEBUG", logging.DEBUG),
        ("NOTSET", logging.NOTSET),
    ):
        logging.addLevelName(level, name)


def _softmax_fg(cls_tensor: np.ndarray) -> np.ndarray:
    """Convert `(1, 2, H, W)` classification logits to `(H, W)` foreground probabilities."""
    logits = cls_tensor[0]
    m = np.max(logits, axis=0, keepdims=True)
    e = np.exp(logits - m)
    probs = e / np.sum(e, axis=0, keepdims=True)
    return probs[1]


def _get_subwindow(
    im: np.ndarray,
    pos: np.ndarray,
    model_sz: int,
    original_sz: float,
    avg_chans: np.ndarray,
) -> np.ndarray:
    """Standard SiamFC / NanoTrack square crop with mean-color border padding."""
    sz = max(float(original_sz), 1.0)
    im_h, im_w = im.shape[:2]
    c = (sz + 1.0) * 0.5
    context_xmin = math.floor(float(pos[0]) - c + 0.5)
    context_xmax = int(context_xmin + round(sz) - 1)
    context_ymin = math.floor(float(pos[1]) - c + 0.5)
    context_ymax = int(context_ymin + round(sz) - 1)

    left_pad = int(max(0, -context_xmin))
    top_pad = int(max(0, -context_ymin))
    right_pad = int(max(0, context_xmax - im_w + 1))
    bottom_pad = int(max(0, context_ymax - im_h + 1))

    context_xmin += left_pad
    context_xmax += left_pad
    context_ymin += top_pad
    context_ymax += top_pad

    if any((top_pad, bottom_pad, left_pad, right_pad)):
        padded = cv2.copyMakeBorder(
            im,
            top_pad,
            bottom_pad,
            left_pad,
            right_pad,
            cv2.BORDER_CONSTANT,
            value=[float(v) for v in avg_chans],
        )
        patch = padded[context_ymin : context_ymax + 1, context_xmin : context_xmax + 1]
    else:
        patch = im[context_ymin : context_ymax + 1, context_xmin : context_xmax + 1]

    if patch.size == 0:
        patch = np.full((model_sz, model_sz, 3), avg_chans, dtype=np.uint8)
    elif patch.shape[0] != model_sz or patch.shape[1] != model_sz:
        patch = cv2.resize(patch, (model_sz, model_sz), interpolation=cv2.INTER_LINEAR)
    return patch


@dataclass
class TrackStepResult:
    ok: bool
    bbox_xyxy: tuple[float, float, float, float] | None
    confidence: float
    inference_ms: float
    label: str = "NanoTrack"
    backend_active: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class NanoTrackEngine:
    """Generic any-object Siamese tracker with HSV anti-drift and global Re-ID."""

    EXEMPLAR_SIZE = 127
    INSTANCE_SIZE = 255
    CONTEXT_AMOUNT = 0.5
    STRIDE = 16

    def __init__(
        self,
        models_dir: Path | None = None,
        *,
        score_thresh: float = 0.60,
        appearance_thresh: float = 0.55,
        window_influence: float = 0.455,
        penalty_k: float = 0.138,
        size_lr: float = 0.348,
        prefer_cv2_nano: bool = False,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else BUNDLED_TRACKING_ASSETS_DIR
        self.score_thresh = float(score_thresh)
        self.appearance_thresh = float(appearance_thresh)
        self.window_influence = float(window_influence)
        self.penalty_k = float(penalty_k)
        self.size_lr = float(size_lr)

        self._mode: str = "unloaded"  # rknn | onnx | cv2_dnn | cv2_nano
        self.active_backend: str = "unloaded"
        self._initialized: bool = False

        self._rknn_z: Any = None
        self._rknn_x: Any = None
        self._rknn_head: Any = None
        self._ort_z: Any = None
        self._ort_x: Any = None
        self._ort_head: Any = None
        self._dnn_backbone: Any = None
        self._dnn_head: Any = None
        self._dnn_head_out_names: list[str] = []
        self._cv_tracker: Any = None
        self._cv_backbone_path: Path | None = None
        self._cv_head_path: Path | None = None

        self._center_pos = np.array([0.0, 0.0], dtype=np.float64)
        self._size = np.array([0.0, 0.0], dtype=np.float64)
        self._last_good_size = np.array([0.0, 0.0], dtype=np.float64)
        self._avg_chans = np.array([128.0, 128.0, 128.0], dtype=np.float64)
        self._zf: np.ndarray | None = None
        self._window: np.ndarray | None = None
        self._points: np.ndarray | None = None
        self._score_size: int = 0

        # Anti-drift appearance signature (anchored to initial target) + global Re-ID state
        self._ref_hs: np.ndarray | None = None
        self._ref_v: np.ndarray | None = None
        self._ref_mean_sat: float = 0.0
        self._bp_hist: np.ndarray | None = None
        self._lost_frames: int = 0
        self._sweep_idx: int = 0

        self._load_models(prefer_cv2_nano=prefer_cv2_nano)

    def _candidate_dirs(self) -> list[Path]:
        dirs: list[Path] = []
        for cand in (
            self.models_dir / "nanotrack",
            self.models_dir,
            BUNDLED_TRACKING_ASSETS_DIR,
        ):
            if cand.is_dir() and all(cand.resolve() != d.resolve() for d in dirs):
                dirs.append(cand)
        return dirs

    def _load_models(self, *, prefer_cv2_nano: bool = False) -> None:
        dirs = self._candidate_dirs()

        # Respect explicit cv2.TrackerNano_create monkeypatches in tests or explicit preference
        cv2_fn = getattr(cv2, "TrackerNano_create", None)
        cv2_monkeypatched = cv2_fn is not None and inspect.isfunction(cv2_fn)
        if prefer_cv2_nano or cv2_monkeypatched:
            for d in dirs:
                ob = d / "nanotrack_backbone_sim.onnx"
                oh = d / "nanotrack_head_sim.onnx"
                if ob.is_file() and oh.is_file() and cv2_fn is not None:
                    self._cv_backbone_path = ob
                    self._cv_head_path = oh
                    self._mode = "cv2_nano"
                    self.active_backend = "OpenCV Nano"
                    return

        # 1. Try RK3588 NPU via rknn-toolkit-lite2 (3-subgraph FP16)
        for d in dirs:
            rz = d / "backbone_z_127.rknn"
            rx = d / "backbone_x_255.rknn"
            rh = d / "head.rknn"
            if rz.is_file() and rx.is_file() and rh.is_file():
                try:
                    from rknnlite.api import RKNNLite

                    r_z = RKNNLite(verbose=False)
                    r_x = RKNNLite(verbose=False)
                    r_h = RKNNLite(verbose=False)
                    restore_std_logging()
                    assert r_z.load_rknn(str(rz)) == 0
                    assert r_x.load_rknn(str(rx)) == 0
                    assert r_h.load_rknn(str(rh)) == 0
                    assert r_z.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO) == 0
                    assert r_x.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO) == 0
                    assert r_h.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO) == 0
                    restore_std_logging()
                    self._rknn_z, self._rknn_x, self._rknn_head = r_z, r_x, r_h
                    self._mode = "rknn"
                    self.active_backend = "RKNN NPU"
                    logger.info("NanoTrack loaded on RK3588 NPU (%s)", d)
                    return
                except Exception as exc:
                    restore_std_logging()
                    logger.warning("NanoTrack RKNN init failed, falling back to ONNX: %s", exc)
                    self._release_rknn()

        # 2. Try ONNX Runtime CPU (requires split backbone_z_127.onnx or dynamic-shape backbone)
        for d in dirs:
            oz = d / "backbone_z_127.onnx"
            ox = d / "backbone_x_255.onnx"
            ob = d / "nanotrack_backbone_sim.onnx"
            oh = d / "head.onnx"
            if not oh.is_file():
                oh = d / "nanotrack_head_sim.onnx"

            z_onnx = oz if oz.is_file() else (ob if ob.is_file() else None)
            x_onnx = ox if ox.is_file() else (ob if ob.is_file() else None)
            if z_onnx is not None and x_onnx is not None and oh.is_file():
                try:
                    import onnxruntime as ort

                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 2
                    providers = ["CPUExecutionProvider"]
                    sess_z = ort.InferenceSession(str(z_onnx), sess_options=opts, providers=providers)
                    z_shape = sess_z.get_inputs()[0].shape
                    z_h = z_shape[2] if len(z_shape) >= 4 else None
                    # Static-255 unified backbone_sim.onnx cannot accept 127x127 in onnxruntime;
                    # fall through to cv2.dnn ONNX which natively supports dynamic spatial sizes!
                    if isinstance(z_h, int) and z_h != self.EXEMPLAR_SIZE:
                        continue
                    self._ort_z = sess_z
                    self._ort_x = (
                        sess_z
                        if x_onnx == z_onnx
                        else ort.InferenceSession(str(x_onnx), sess_options=opts, providers=providers)
                    )
                    self._ort_head = ort.InferenceSession(str(oh), sess_options=opts, providers=providers)
                    self._mode = "onnx"
                    self.active_backend = "ONNX CPU"
                    logger.info("NanoTrack loaded on ONNX Runtime CPU (%s)", d)
                    return
                except Exception as exc:
                    logger.warning("NanoTrack ONNX init failed, trying OpenCV DNN: %s", exc)

        # 3. Try OpenCV DNN ONNX (runs unified 127/255 backbone_sim.onnx with FULL HSV anti-drift + Global Re-ID!)
        for d in dirs:
            ob = d / "nanotrack_backbone_sim.onnx"
            oh = d / "nanotrack_head_sim.onnx"
            if not oh.is_file():
                oh = d / "head.onnx"
            if ob.is_file() and oh.is_file() and hasattr(cv2, "dnn"):
                try:
                    net_b = cv2.dnn.readNetFromONNX(str(ob))
                    net_h = cv2.dnn.readNetFromONNX(str(oh))
                    out_names = list(net_h.getUnconnectedOutLayersNames())
                    self._dnn_backbone = net_b
                    self._dnn_head = net_h
                    self._dnn_head_out_names = out_names
                    self._mode = "cv2_dnn"
                    self.active_backend = "OpenCV DNN"
                    logger.info("NanoTrack loaded on OpenCV DNN ONNX (%s)", d)
                    return
                except Exception as exc:
                    logger.warning("NanoTrack OpenCV DNN init failed, trying cv2.TrackerNano: %s", exc)

        # 4. OpenCV built-in TrackerNano fallback
        for d in dirs:
            ob = d / "nanotrack_backbone_sim.onnx"
            oh = d / "nanotrack_head_sim.onnx"
            if ob.is_file() and oh.is_file() and cv2_fn is not None:
                self._cv_backbone_path = ob
                self._cv_head_path = oh
                self._mode = "cv2_nano"
                self.active_backend = "OpenCV Nano"
                logger.info("NanoTrack configured with cv2.TrackerNano (%s)", d)
                return

        raise FileNotFoundError(
            f"NanoTrack model files not found in {[str(d) for d in dirs]}. "
            "Run `uv run python scripts/sync_vision_models.py --from-camera-holder /data/rebot_ws/camera_holder/models`."
        )

    def _release_rknn(self) -> None:
        for obj in (self._rknn_z, self._rknn_x, self._rknn_head):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        self._rknn_z = self._rknn_x = self._rknn_head = None

    def close(self) -> None:
        self._release_rknn()
        self._ort_z = self._ort_x = self._ort_head = None
        self._dnn_backbone = self._dnn_head = None
        self._cv_tracker = None
        self._initialized = False

    def update_params(
        self,
        *,
        score_thresh: float | None = None,
        appearance_thresh: float | None = None,
        window_influence: float | None = None,
        size_lr: float | None = None,
    ) -> None:
        """Adjust tracker thresholds live without overwriting the anchored target template."""
        if score_thresh is not None:
            self.score_thresh = float(np.clip(score_thresh, 0.10, 0.95))
        if appearance_thresh is not None:
            self.appearance_thresh = float(np.clip(appearance_thresh, 0.0, 0.90))
        if window_influence is not None:
            self.window_influence = float(np.clip(window_influence, 0.10, 0.85))
        if size_lr is not None:
            self.size_lr = float(np.clip(size_lr, 0.05, 0.80))

    def _ensure_grid(self, score_size: int) -> None:
        if self._score_size == score_size and self._points is not None:
            return
        self._score_size = score_size
        hanning = np.hanning(score_size)
        self._window = np.outer(hanning, hanning).astype(np.float64)
        ori = -(score_size // 2) * self.STRIDE
        coords = np.array([ori + self.STRIDE * i for i in range(score_size)], dtype=np.float64)
        xx, yy = np.meshgrid(coords, coords)
        self._points = np.stack([xx, yy], axis=0)

    def _run_backbone_z(self, patch_bgr: np.ndarray) -> np.ndarray:
        if self._mode == "rknn":
            inp = np.expand_dims(np.ascontiguousarray(patch_bgr, dtype=np.uint8), axis=0)
            out = self._rknn_z.inference(inputs=[inp], data_format="nhwc")[0]
            return np.asarray(out, dtype=np.float32)
        inp = np.transpose(patch_bgr.astype(np.float32), (2, 0, 1))[None, ...]
        if self._mode == "cv2_dnn":
            self._dnn_backbone.setInput(inp)
            return np.asarray(self._dnn_backbone.forward(), dtype=np.float32)
        in_name = self._ort_z.get_inputs()[0].name
        return np.asarray(self._ort_z.run(None, {in_name: inp})[0], dtype=np.float32)

    def _run_backbone_x(self, patch_bgr: np.ndarray) -> np.ndarray:
        if self._mode == "rknn":
            inp = np.expand_dims(np.ascontiguousarray(patch_bgr, dtype=np.uint8), axis=0)
            out = self._rknn_x.inference(inputs=[inp], data_format="nhwc")[0]
            return np.asarray(out, dtype=np.float32)
        inp = np.transpose(patch_bgr.astype(np.float32), (2, 0, 1))[None, ...]
        if self._mode == "cv2_dnn":
            self._dnn_backbone.setInput(inp)
            return np.asarray(self._dnn_backbone.forward(), dtype=np.float32)
        in_name = self._ort_x.get_inputs()[0].name
        return np.asarray(self._ort_x.run(None, {in_name: inp})[0], dtype=np.float32)

    def _run_head(self, zf: np.ndarray, xf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._mode == "rknn":
            zf_nhwc = np.ascontiguousarray(np.transpose(zf, (0, 2, 3, 1)), dtype=np.float32)
            xf_nhwc = np.ascontiguousarray(np.transpose(xf, (0, 2, 3, 1)), dtype=np.float32)
            outs = self._rknn_head.inference(inputs=[zf_nhwc, xf_nhwc], data_format="nhwc")
            return np.asarray(outs[0], dtype=np.float32), np.asarray(outs[1], dtype=np.float32)
        if self._mode == "cv2_dnn":
            self._dnn_head.setInput(zf, "input1")
            self._dnn_head.setInput(xf, "input2")
            outs = self._dnn_head.forward(self._dnn_head_out_names or ["output1", "output2"])
            # Ensure cls (2 channels) comes first and loc (4 channels) second
            a0, a1 = np.asarray(outs[0], dtype=np.float32), np.asarray(outs[1], dtype=np.float32)
            if a0.ndim == 4 and a0.shape[1] == 4 and a1.ndim == 4 and a1.shape[1] == 2:
                return a1, a0
            return a0, a1
        inputs = self._ort_head.get_inputs()
        outs = self._ort_head.run(None, {inputs[0].name: zf, inputs[1].name: xf})
        return np.asarray(outs[0], dtype=np.float32), np.asarray(outs[1], dtype=np.float32)

    @staticmethod
    def _extract_appearance(
        frame_bgr: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
        core_margin: float = 0.14,
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Compute L1-normalized core HSV (HS 2D + V 1D) histograms and mean saturation."""
        im_h, im_w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        bw = max(x2 - x1, 2.0)
        bh = max(y2 - y1, 2.0)
        mx = bw * core_margin
        my = bh * core_margin
        cx1 = int(max(0, min(im_w - 2, round(x1 + mx))))
        cy1 = int(max(0, min(im_h - 2, round(y1 + my))))
        cx2 = int(max(cx1 + 2, min(im_w, round(x2 - mx))))
        cy2 = int(max(cy1 + 2, min(im_h, round(y2 - my))))
        roi = frame_bgr[cy1:cy2, cx1:cx2]
        if roi.size == 0:
            return None
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hs = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).astype(np.float32)
        cv2.normalize(hs, hs, alpha=1.0, norm_type=cv2.NORM_L1)
        v = cv2.calcHist([hsv], [2], None, [16], [0, 256]).astype(np.float32)
        cv2.normalize(v, v, alpha=1.0, norm_type=cv2.NORM_L1)
        mean_sat = float(np.mean(hsv[:, :, 1])) / 255.0
        return hs, v, mean_sat

    @staticmethod
    def _build_backproj_hist(
        frame_bgr: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
        ref_hs: np.ndarray,
    ) -> np.ndarray:
        """Build foreground-vs-background discriminative HS lookup table for global Re-ID."""
        im_h, im_w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        bw, bh = max(x2 - x1, 4.0), max(y2 - y1, 4.0)
        ox1 = int(max(0, round(x1 - 0.65 * bw)))
        oy1 = int(max(0, round(y1 - 0.65 * bh)))
        ox2 = int(min(im_w, round(x2 + 0.65 * bw)))
        oy2 = int(min(im_h, round(y2 + 0.65 * bh)))

        ring_roi = frame_bgr[oy1:oy2, ox1:ox2]
        ratio = ref_hs.copy()
        if ring_roi.size > 0:
            mask = np.full(ring_roi.shape[:2], 255, dtype=np.uint8)
            ix1 = max(0, int(round(x1)) - ox1)
            iy1 = max(0, int(round(y1)) - oy1)
            ix2 = min(ring_roi.shape[1], int(round(x2)) - ox1)
            iy2 = min(ring_roi.shape[0], int(round(y2)) - oy1)
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = 0
            if int(np.count_nonzero(mask)) >= 64:
                hsv_ring = cv2.cvtColor(ring_roi, cv2.COLOR_BGR2HSV)
                bg_hs = cv2.calcHist([hsv_ring], [0, 1], mask, [18, 8], [0, 180, 0, 256]).astype(np.float32)
                cv2.normalize(bg_hs, bg_hs, alpha=1.0, norm_type=cv2.NORM_L1)
                ratio = np.sqrt(np.maximum(ref_hs, 0.0)) * (ref_hs / (ref_hs + bg_hs + 1e-3))

        max_v = float(np.max(ratio))
        if max_v > 1e-6:
            ratio = (ratio / max_v) * 255.0
        return ratio.astype(np.float32)

    def _appearance_similarity(
        self, frame_bgr: np.ndarray, bbox_xyxy: tuple[float, float, float, float]
    ) -> float:
        if self._ref_hs is None or self._ref_v is None:
            return 1.0
        desc = self._extract_appearance(frame_bgr, bbox_xyxy)
        if desc is None:
            return 0.0
        cur_hs, cur_v, _ = desc
        sim_hs = 1.0 - float(cv2.compareHist(self._ref_hs, cur_hs, cv2.HISTCMP_BHATTACHARYYA))
        sim_v = 1.0 - float(cv2.compareHist(self._ref_v, cur_v, cv2.HISTCMP_BHATTACHARYYA))
        if self._ref_mean_sat >= 0.16:
            sim = 0.80 * sim_hs + 0.20 * sim_v
        else:
            sim = 0.35 * sim_hs + 0.65 * sim_v
        return float(np.clip(sim, 0.0, 1.0))

    def _eval_at_center(
        self,
        frame_bgr: np.ndarray,
        center_pos: np.ndarray,
        size: np.ndarray,
        window_influence: float | None = None,
    ) -> tuple[float, float, float, float, float]:
        assert self._zf is not None
        im_h, im_w = frame_bgr.shape[:2]
        w_z = size[0] + self.CONTEXT_AMOUNT * float(np.sum(size))
        h_z = size[1] + self.CONTEXT_AMOUNT * float(np.sum(size))
        s_z = math.sqrt(w_z * h_z)
        scale_z = self.EXEMPLAR_SIZE / max(s_z, 1e-3)
        s_x = s_z * (self.INSTANCE_SIZE / self.EXEMPLAR_SIZE)

        x_crop = _get_subwindow(frame_bgr, center_pos, self.INSTANCE_SIZE, round(s_x), self._avg_chans)
        xf = self._run_backbone_x(x_crop)
        cls_out, loc_out = self._run_head(self._zf, xf)

        score_map = _softmax_fg(cls_out)
        score_size = score_map.shape[0]
        self._ensure_grid(score_size)
        assert self._points is not None and self._window is not None

        loc = loc_out[0]
        x1_p = self._points[0] - loc[0]
        y1_p = self._points[1] - loc[1]
        x2_p = self._points[0] + loc[2]
        y2_p = self._points[1] + loc[3]
        pred_cx = 0.5 * (x1_p + x2_p)
        pred_cy = 0.5 * (y1_p + y2_p)
        pred_w = np.maximum(x2_p - x1_p, 1.0)
        pred_h = np.maximum(y2_p - y1_p, 1.0)

        def _sz(w_: np.ndarray | float, h_: np.ndarray | float) -> np.ndarray | float:
            pad = (w_ + h_) * 0.5
            return np.sqrt((w_ + pad) * (h_ + pad))

        def _change(r: np.ndarray) -> np.ndarray:
            return np.maximum(r, 1.0 / np.maximum(r, 1e-6))

        s_c = _change(_sz(pred_w, pred_h) / max(float(_sz(size[0] * scale_z, size[1] * scale_z)), 1e-3))
        r_c = _change((size[0] / max(size[1], 1e-3)) / (pred_w / pred_h))
        penalty = np.exp(-(r_c * s_c - 1.0) * self.penalty_k)
        win_inf = self.window_influence if window_influence is None else float(window_influence)
        pscore = penalty * score_map
        pscore = pscore * (1.0 - win_inf) + self._window * win_inf

        best_idx = int(np.argmax(pscore))
        best_r, best_c = divmod(best_idx, score_size)

        best_score = float(score_map[best_r, best_c])
        cx = float(pred_cx[best_r, best_c]) / scale_z + center_pos[0]
        cy = float(pred_cy[best_r, best_c]) / scale_z + center_pos[1]
        lr = float(penalty[best_r, best_c]) * best_score * self.size_lr
        new_w = size[0] * (1.0 - lr) + (float(pred_w[best_r, best_c]) / scale_z) * lr
        new_h = size[1] * (1.0 - lr) + (float(pred_h[best_r, best_c]) / scale_z) * lr

        cx = float(np.clip(cx, 0.0, im_w))
        cy = float(np.clip(cy, 0.0, im_h))
        new_w = float(np.clip(new_w, 10.0, im_w))
        new_h = float(np.clip(new_h, 10.0, im_h))
        return cx, cy, new_w, new_h, best_score

    def _try_redetect(
        self, frame_bgr: np.ndarray
    ) -> tuple[float, float, float, float, float, float] | None:
        """Global Re-ID search when LOST: discriminative color backprojection + coarse tile sweep."""
        im_h, im_w = frame_bgr.shape[:2]
        ref_w = max(float(self._last_good_size[0]), 20.0)
        ref_h = max(float(self._last_good_size[1]), 20.0)
        candidates: list[tuple[float, float]] = []

        if self._bp_hist is not None and self._ref_mean_sat >= 0.14:
            sw = 320
            sh = max(60, int(round(im_h * sw / max(im_w, 1))))
            small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            hsv_s = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            bp = cv2.calcBackProject([hsv_s], [0, 1], self._bp_hist, [0, 180, 0, 256], 1.0)

            kw = max(5, min(sw // 2, int(round(ref_w * sw / max(im_w, 1) * 0.7)))) | 1
            kh = max(5, min(sh // 2, int(round(ref_h * sh / max(im_h, 1) * 0.7)))) | 1
            bp_blur = cv2.blur(bp, (kw, kh))

            work = bp_blur.copy()
            for _ in range(2):
                _, max_val, _, max_loc = cv2.minMaxLoc(work)
                if max_val < 14.0:
                    break
                px, py = max_loc
                fx = (px + 0.5) * (im_w / sw)
                fy = (py + 0.5) * (im_h / sh)
                candidates.append((fx, fy))
                sx1 = max(0, px - kw)
                sy1 = max(0, py - kh)
                sx2 = min(sw, px + kw + 1)
                sy2 = min(sh, py + kh + 1)
                work[sy1:sy2, sx1:sx2] = 0

        if len(candidates) < 2:
            grid = (
                (0.20, 0.30),
                (0.50, 0.30),
                (0.80, 0.30),
                (0.20, 0.70),
                (0.50, 0.70),
                (0.80, 0.70),
            )
            gx, gy = grid[self._sweep_idx % len(grid)]
            self._sweep_idx += 1
            candidates.append((gx * im_w, gy * im_h))

        reid_score_thresh = max(self.score_thresh, 0.72)
        reid_app_thresh = max(self.appearance_thresh + 0.08, 0.62) if self.appearance_thresh > 0.0 else 0.0

        best_match: tuple[float, float, float, float, float, float] | None = None
        best_metric = -1.0
        for cand_x, cand_y in candidates:
            rcx, rcy, rw, rh, rscore = self._eval_at_center(
                frame_bgr,
                np.array([cand_x, cand_y], dtype=np.float64),
                self._last_good_size,
                window_influence=0.15,
            )
            if rscore < reid_score_thresh:
                continue
            if rw < 0.35 * ref_w or rw > 2.8 * ref_w or rh < 0.35 * ref_h or rh > 2.8 * ref_h:
                continue
            rx1 = max(0.0, rcx - rw * 0.5)
            ry1 = max(0.0, rcy - rh * 0.5)
            rx2 = min(float(im_w), rcx + rw * 0.5)
            ry2 = min(float(im_h), rcy + rh * 0.5)
            rapp = self._appearance_similarity(frame_bgr, (rx1, ry1, rx2, ry2))
            if rapp < reid_app_thresh:
                continue
            metric = rscore * rapp
            if metric > best_metric:
                best_metric = metric
                best_match = (rcx, rcy, rw, rh, rscore, rapp)
        return best_match

    def init(self, frame_bgr: np.ndarray, bbox_xyxy: tuple[float, float, float, float]) -> bool:
        """Initialize exemplar template and anti-drift HSV signature from pixel xyxy bbox."""
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        w, h = max(x2 - x1, 4.0), max(y2 - y1, 4.0)
        self._lost_frames = 0
        self._sweep_idx = 0

        desc = self._extract_appearance(frame_bgr, (x1, y1, x2, y2))
        if desc is not None:
            self._ref_hs, self._ref_v, self._ref_mean_sat = desc
            self._bp_hist = self._build_backproj_hist(frame_bgr, (x1, y1, x2, y2), self._ref_hs)
        else:
            self._ref_hs = None
            self._ref_v = None
            self._ref_mean_sat = 0.0
            self._bp_hist = None

        if self._mode == "cv2_nano":
            params = cv2.TrackerNano_Params()
            params.backbone = str(self._cv_backbone_path)
            params.neckhead = str(self._cv_head_path)
            self._cv_tracker = cv2.TrackerNano_create(params)
            self._cv_tracker.init(frame_bgr, (int(round(x1)), int(round(y1)), int(round(w)), int(round(h))))
            self._initialized = True
            return True

        self._center_pos = np.array([x1 + w * 0.5, y1 + h * 0.5], dtype=np.float64)
        self._size = np.array([w, h], dtype=np.float64)
        self._last_good_size = self._size.copy()
        self._avg_chans = np.mean(frame_bgr, axis=(0, 1))

        w_z = w + self.CONTEXT_AMOUNT * (w + h)
        h_z = h + self.CONTEXT_AMOUNT * (w + h)
        s_z = round(math.sqrt(w_z * h_z))
        z_crop = _get_subwindow(frame_bgr, self._center_pos, self.EXEMPLAR_SIZE, s_z, self._avg_chans)
        self._zf = self._run_backbone_z(z_crop)
        self._initialized = True
        return True

    def update(self, frame_bgr: np.ndarray) -> TrackStepResult:
        """Track target in the next BGR frame with dual-gate anti-drift and global Re-ID."""
        t0 = time.perf_counter()
        if not self._initialized:
            return TrackStepResult(False, None, 0.0, 0.0, label="NanoTrack", backend_active=self.active_backend)

        im_h, im_w = frame_bgr.shape[:2]

        if self._mode == "cv2_nano":
            ok, rect = self._cv_tracker.update(frame_bgr)
            ms = (time.perf_counter() - t0) * 1000.0
            if not ok:
                return TrackStepResult(False, None, 0.0, ms, label="NanoTrack (LOST)", backend_active=self.active_backend)
            x, y, w, h = [float(v) for v in rect]
            conf = float(self._cv_tracker.getTrackingScore()) if hasattr(self._cv_tracker, "getTrackingScore") else 0.85
            if not np.isfinite(conf) or min(w, h) <= 0 or x < 0 or y < 0 or x + w > im_w or y + h > im_h:
                return TrackStepResult(False, None, 0.0, ms, label="NanoTrack (LOST)", backend_active=self.active_backend)
            box = (x, y, x + w, y + h)
            app_sim = self._appearance_similarity(frame_bgr, box)
            passed = conf >= self.score_thresh and (
                self.appearance_thresh <= 0.0 or app_sim >= self.appearance_thresh
            )
            eff_conf = conf * app_sim if self.appearance_thresh > 0.0 else conf
            return TrackStepResult(
                ok=passed,
                bbox_xyxy=box,
                confidence=float(eff_conf),
                inference_ms=ms,
                label="NanoTrack" if passed else "NanoTrack (LOST)",
                backend_active=self.active_backend,
                extra={"raw_score": round(conf, 3), "app_sim": round(app_sim, 3)},
            )

        assert self._zf is not None
        cx, cy, new_w, new_h, best_score = self._eval_at_center(frame_bgr, self._center_pos, self._size)
        cand_x1 = max(0.0, cx - new_w * 0.5)
        cand_y1 = max(0.0, cy - new_h * 0.5)
        cand_x2 = min(float(im_w), cx + new_w * 0.5)
        cand_y2 = min(float(im_h), cy + new_h * 0.5)
        cand_box = (cand_x1, cand_y1, cand_x2, cand_y2)

        app_sim = self._appearance_similarity(frame_bgr, cand_box)
        raw_ok = np.isfinite(best_score) and best_score >= self.score_thresh
        app_ok = self.appearance_thresh <= 0.0 or app_sim >= self.appearance_thresh
        ok = raw_ok and app_ok

        if ok and self._lost_frames > 0 and self.appearance_thresh > 0.0:
            if app_sim < max(self.appearance_thresh + 0.05, 0.60):
                ok = False

        if ok:
            self._center_pos = np.array([cx, cy], dtype=np.float64)
            self._size = np.array([new_w, new_h], dtype=np.float64)
            if best_score >= 0.75 and (self.appearance_thresh <= 0.0 or app_sim >= self.appearance_thresh + 0.05):
                self._last_good_size = 0.85 * self._last_good_size + 0.15 * self._size
            self._lost_frames = 0
            eff_conf = best_score * app_sim if self.appearance_thresh > 0.0 else best_score
            ms = (time.perf_counter() - t0) * 1000.0
            return TrackStepResult(
                ok=True,
                bbox_xyxy=cand_box,
                confidence=float(eff_conf),
                inference_ms=ms,
                label="NanoTrack",
                backend_active=self.active_backend,
                extra={"raw_score": round(best_score, 3), "app_sim": round(app_sim, 3)},
            )

        # Target lost or rejected by appearance gate -> FREEZE search center
        self._lost_frames += 1

        if self._lost_frames % 2 == 1:
            reid = self._try_redetect(frame_bgr)
            if reid is not None:
                rcx, rcy, rw, rh, rscore, rapp = reid
                self._center_pos = np.array([rcx, rcy], dtype=np.float64)
                self._size = np.array([rw, rh], dtype=np.float64)
                self._last_good_size = np.array([rw, rh], dtype=np.float64)
                self._lost_frames = 0
                rx1 = max(0.0, rcx - rw * 0.5)
                ry1 = max(0.0, rcy - rh * 0.5)
                rx2 = min(float(im_w), rcx + rw * 0.5)
                ry2 = min(float(im_h), rcy + rh * 0.5)
                ms = (time.perf_counter() - t0) * 1000.0
                return TrackStepResult(
                    ok=True,
                    bbox_xyxy=(rx1, ry1, rx2, ry2),
                    confidence=float(rscore * rapp),
                    inference_ms=ms,
                    label="NanoTrack ReID",
                    backend_active=self.active_backend,
                    extra={"raw_score": round(rscore, 3), "app_sim": round(rapp, 3), "reid": True},
                )

        x1 = max(0.0, self._center_pos[0] - self._size[0] * 0.5)
        y1 = max(0.0, self._center_pos[1] - self._size[1] * 0.5)
        x2 = min(float(im_w), self._center_pos[0] + self._size[0] * 0.5)
        y2 = min(float(im_h), self._center_pos[1] + self._size[1] * 0.5)
        eff_conf = min(best_score, app_sim) if self.appearance_thresh > 0.0 else best_score
        ms = (time.perf_counter() - t0) * 1000.0
        return TrackStepResult(
            ok=False,
            bbox_xyxy=(x1, y1, x2, y2),
            confidence=float(eff_conf),
            inference_ms=ms,
            label="NanoTrack (LOST)",
            backend_active=self.active_backend,
            extra={"raw_score": round(best_score, 3), "app_sim": round(app_sim, 3)},
        )

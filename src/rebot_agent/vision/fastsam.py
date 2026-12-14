"""Offline/edge FastSAM instance segmentation engine (ONNX Runtime CPU/GPU & optional RKNN NPU).

Zero PyTorch / zero Ultralytics runtime dependency — executes standard YOLOv8-seg class-agnostic
FastSAM ONNX models (`fastsam_s.onnx`, ~46 MB, ~180 ms on CPU) directly with `onnxruntime` + `cv2` + `numpy`.

Supported prompt modes:
- `everything`: segment all salient objects/regions with mask-IoU deduplication (ideal for Set-of-Mark VLM picking)
- `point`:      foreground (`1`) / background (`0`) normalized point prompts
- `box`:        normalized bounding-box prompt `[x1, y1, x2, y2]` (chains seamlessly from `vision_detect`)
- `boxes`:      multi-box refinement in a single neural forward pass (used by `text` semantic prompt fusion)
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from rebot_agent.vision.detectors import _iou_matrix, _nms
from rebot_agent.vision.models import RotatedBoxInfo, SegmentationItem, SegmentationResponse
from rebot_agent.vision.nanotrack import restore_std_logging

logger = logging.getLogger("rebot_agent.vision.fastsam")

FASTSAM_MODEL_FILENAME = "fastsam_s.onnx"
FASTSAM_MODEL_URLS: tuple[str, ...] = (
    "https://huggingface.co/anakhiu/fastsam-onnx/resolve/main/fastsam_s.onnx",
    "https://hf-mirror.com/anakhiu/fastsam-onnx/resolve/main/fastsam_s.onnx",
)
FASTSAM_MODEL_SHA256 = "8663b25472f06d36fc90f9b6262318292b760403c69c240360da5d1a3509f1ea"
_MIN_MODEL_BYTES = 1_000_000

# High-contrast perceptually distinct BGR palette for Set-of-Mark overlays
_SEGMENT_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (90, 220, 110),   # emerald green
    (70, 145, 255),   # coral orange
    (255, 190, 65),   # sky blue
    (80, 225, 250),   # amber yellow
    (235, 110, 215),  # orchid violet
    (220, 235, 65),   # bright cyan
    (110, 95, 250),   # crimson red
    (185, 250, 110),  # mint lime
    (255, 130, 145),  # periwinkle
    (60, 185, 215),   # golden ochre
    (195, 140, 255),  # rose pink
    (160, 215, 75),   # teal green
    (120, 160, 235),  # salmon
    (235, 210, 140),  # ice blue
    (95, 240, 190),   # chartreuse
    (215, 120, 175),  # plum
)


@dataclass
class DecodedMaskCandidate:
    """Intermediate decoded FastSAM instance mask in original image pixel coordinates."""

    confidence: float
    box_xyxy: tuple[float, float, float, float]
    mask: np.ndarray  # bool (orig_h, orig_w)
    area_px: int
    area_ratio: float
    tight_bbox_px: tuple[int, int, int, int]
    centroid_px: tuple[int, int]
    extra: dict[str, Any] = field(default_factory=dict)


def resolve_fastsam_model_path(
    models_dir: Path,
    *,
    model_path: str | Path = "",
    root_dir: Path | None = None,
) -> Path:
    """Resolve target local path for the FastSAM ONNX model file."""
    raw = str(model_path or "").strip()
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else ((root_dir / p) if root_dir is not None else p)
    return Path(models_dir) / "fastsam" / FASTSAM_MODEL_FILENAME


def _download_file(url: str, target_path: Path, *, timeout_sec: float = 120.0) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".part")
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout_sec) as client:
            with client.stream("GET", url, headers={"User-Agent": "rebot-agent-fastsam/1.0"}) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=131072):
                        if chunk:
                            fh.write(chunk)
        if not tmp_path.exists() or tmp_path.stat().st_size < _MIN_MODEL_BYTES:
            size = tmp_path.stat().st_size if tmp_path.exists() else 0
            raise RuntimeError(f"Downloaded FastSAM model too small ({size} bytes) from {url}")
        os.replace(tmp_path, target_path)
        return target_path
    except Exception:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()
        raise


def ensure_fastsam_model(
    target_path: Path,
    *,
    auto_download: bool = True,
    urls: tuple[str, ...] = FASTSAM_MODEL_URLS,
    timeout_sec: float = 120.0,
) -> Path:
    """Return local path to FastSAM ONNX model, downloading once from HuggingFace/mirror if allowed."""
    if target_path.is_file() and target_path.stat().st_size >= _MIN_MODEL_BYTES:
        return target_path
    if not auto_download:
        raise FileNotFoundError(
            f"缺少 FastSAM 模型文件 {target_path}，请运行 "
            "`uv run python scripts/sync_vision_models.py --download-fastsam` 或开启 vision.fastsam_auto_download。"
        )
    last_err: Exception | None = None
    for url in urls:
        try:
            logger.info("Downloading FastSAM ONNX model from %s -> %s", url, target_path)
            return _download_file(url, target_path, timeout_sec=timeout_sec)
        except Exception as exc:
            last_err = exc
            logger.warning("FastSAM download failed from %s: %s", url, exc)
    raise RuntimeError(f"下载 FastSAM 模型失败（已尝试 {len(urls)} 个镜像源）：{last_err}")


def download_fastsam_model(
    models_dir: Path,
    *,
    model_path: str | Path = "",
    force: bool = False,
    urls: tuple[str, ...] = FASTSAM_MODEL_URLS,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Explicitly download (or verify) the FastSAM-s ONNX model file."""
    target = resolve_fastsam_model_path(models_dir, model_path=model_path)
    already_exists = target.is_file() and target.stat().st_size >= _MIN_MODEL_BYTES
    if already_exists and not force:
        return {
            "ok": True,
            "model_path": str(target),
            "downloaded": False,
            "size_bytes": target.stat().st_size,
        }
    if force and target.exists():
        with contextlib.suppress(OSError):
            target.unlink()
    path = ensure_fastsam_model(target, auto_download=True, urls=urls, timeout_sec=timeout_sec)
    return {
        "ok": True,
        "model_path": str(path),
        "downloaded": True,
        "size_bytes": path.stat().st_size,
    }


def letterbox_image(img_bgr: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Aspect-preserving letterbox resize to `(size, size)` with pad value 114."""
    h, w = img_bgr.shape[:2]
    scale = min(size / max(w, 1), size / max(h, 1))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    dw = (size - nw) // 2
    dh = (size - nh) // 2
    canvas[dh : dh + nh, dw : dw + nw] = resized
    return canvas, scale, dw, dh


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _extract_mask_geometry(
    mask: np.ndarray,
    img_w: int,
    img_h: int,
    *,
    max_polygon_points: int = 24,
) -> tuple[RotatedBoxInfo | None, list[tuple[float, float]]]:
    """Extract minimum-area rotated bounding box and compact normalized outer contour polygon."""
    mask_u8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, []
    largest = max(contours, key=cv2.contourArea)
    if len(largest) < 3 or cv2.contourArea(largest) < 4.0:
        return None, []

    # Compact outer polygon via Douglas-Peucker simplification
    peri = cv2.arcLength(largest, True)
    eps = max(1.0, 0.012 * peri)
    approx = cv2.approxPolyDP(largest, eps, True)
    while len(approx) > max_polygon_points and eps < peri * 0.15:
        eps *= 1.35
        approx = cv2.approxPolyDP(largest, eps, True)
    pts = approx.reshape(-1, 2)
    poly_norm = [
        (
            round(float(np.clip(p[0] / max(img_w, 1), 0.0, 1.0)), 4),
            round(float(np.clip(p[1] / max(img_h, 1), 0.0, 1.0)), 4),
        )
        for p in pts
    ]

    # OpenCV-version-invariant oriented bounding box & principal axis angle in [-90, 90] deg
    rect = cv2.minAreaRect(largest)
    (rcx, rcy), _, _ = rect
    box_pts = cv2.boxPoints(rect)  # (4, 2) ordered corners
    v01 = box_pts[1] - box_pts[0]
    v12 = box_pts[2] - box_pts[1]
    len01 = float(math.hypot(float(v01[0]), float(v01[1])))
    len12 = float(math.hypot(float(v12[0]), float(v12[1])))
    if len01 >= len12:
        major_vec = v01
        major_len, minor_len = len01, len12
    else:
        major_vec = v12
        major_len, minor_len = len12, len01

    angle_deg = math.degrees(math.atan2(float(major_vec[1]), float(major_vec[0])))
    while angle_deg > 90.0:
        angle_deg -= 180.0
    while angle_deg <= -90.0:
        angle_deg += 180.0
    # Clamp tiny floating-point edge values strictly inside [-90, 90]
    angle_deg = float(np.clip(angle_deg, -90.0, 90.0))

    diag = math.hypot(max(img_w, 1), max(img_h, 1))
    major_norm = round(major_len / max(diag, 1.0), 4)
    minor_norm = round(minor_len / max(diag, 1.0), 4)
    rotated = RotatedBoxInfo(
        center_norm=(
            round(float(np.clip(rcx / max(img_w, 1), 0.0, 1.0)), 4),
            round(float(np.clip(rcy / max(img_h, 1), 0.0, 1.0)), 4),
        ),
        size_px=(round(major_len, 1), round(minor_len, 1)),
        size_norm=(major_norm, minor_norm),
        angle_deg=round(angle_deg, 2),
        major_axis_norm=major_norm,
        minor_axis_norm=minor_norm,
    )
    return rotated, poly_norm


def decode_fastsam_outputs(
    preds: np.ndarray,
    protos: np.ndarray,
    *,
    scale: float,
    dw: int,
    dh: int,
    in_w: int,
    in_h: int,
    orig_w: int,
    orig_h: int,
    conf_thresh: float = 0.40,
    iou_thresh: float = 0.70,
    max_candidates: int = 80,
    mask_thresh: float = 0.50,
) -> list[DecodedMaskCandidate]:
    """Decode FastSAM / YOLOv8-seg output tensors `(1, 4+C+nm, N)` & `(1, nm, mh, mw)` into binary masks.

    Uses exact ROI-scoped inverse affine warping from prototype space into original image pixel space
    for sub-pixel alignment and minimal CPU overhead.
    """
    proto_arr = np.asarray(protos, dtype=np.float32)
    if proto_arr.ndim == 4:
        proto_arr = proto_arr[0]
    if proto_arr.ndim != 3:
        return []
    nm, mh, mw = proto_arr.shape
    if nm <= 0 or mh <= 0 or mw <= 0:
        return []

    pred_arr = np.asarray(preds, dtype=np.float32)
    if pred_arr.ndim == 3:
        pred_arr = pred_arr[0]
    if pred_arr.ndim != 2:
        return []

    # Standard Ultralytics export is (4 + C + nm, N); transpose to (N, 4 + C + nm) when needed
    min_cols = 4 + 1 + nm
    if (
        (pred_arr.shape[0] >= min_cols and pred_arr.shape[1] < min_cols)
        or (pred_arr.shape[0] == min_cols and pred_arr.shape[1] != min_cols)
        or (pred_arr.shape[0] < pred_arr.shape[1] and pred_arr.shape[0] >= min_cols)
    ):
        pred_arr = pred_arr.T
    if pred_arr.shape[1] < min_cols:
        return []

    num_classes = pred_arr.shape[1] - 4 - nm
    if num_classes <= 0:
        return []

    if num_classes == 1:
        scores = pred_arr[:, 4]
    else:
        scores = np.max(pred_arr[:, 4 : 4 + num_classes], axis=1)

    keep_conf = scores >= float(conf_thresh)
    if not np.any(keep_conf):
        return []

    filtered = pred_arr[keep_conf]
    scores = scores[keep_conf]
    boxes_xywh = filtered[:, :4]
    coeffs = filtered[:, 4 + num_classes : 4 + num_classes + nm]

    cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    bx1 = np.clip(cx - bw * 0.5, 0.0, float(in_w))
    by1 = np.clip(cy - bh * 0.5, 0.0, float(in_h))
    bx2 = np.clip(cx + bw * 0.5, 0.0, float(in_w))
    by2 = np.clip(cy + bh * 0.5, 0.0, float(in_h))
    boxes_in = np.stack([bx1, by1, bx2, by2], axis=1)

    keep_idx = _nms(boxes_in, scores, float(iou_thresh))
    if not keep_idx:
        return []
    keep_idx = keep_idx[: max(1, int(max_candidates))]

    boxes_in = boxes_in[keep_idx]
    scores = scores[keep_idx]
    coeffs = coeffs[keep_idx]

    # Vectorized prototype linear combination: (K, nm) @ (nm, mh*mw) -> (K, mh, mw)
    proto_flat = proto_arr.reshape(nm, mh * mw)
    mask_logits = coeffs @ proto_flat
    mask_probs = _sigmoid(mask_logits).reshape(-1, mh, mw).astype(np.float32)

    sx = float(scale) * (mw / max(in_w, 1))
    sy = float(scale) * (mh / max(in_h, 1))
    total_px = max(orig_w * orig_h, 1)

    candidates: list[DecodedMaskCandidate] = []
    for k in range(len(keep_idx)):
        ix1, iy1, ix2, iy2 = [float(v) for v in boxes_in[k]]
        ox1 = int(math.floor(float(np.clip((ix1 - dw) / max(scale, 1e-6), 0.0, orig_w))))
        oy1 = int(math.floor(float(np.clip((iy1 - dh) / max(scale, 1e-6), 0.0, orig_h))))
        ox2 = int(math.ceil(float(np.clip((ix2 - dw) / max(scale, 1e-6), 0.0, orig_w))))
        oy2 = int(math.ceil(float(np.clip((iy2 - dh) / max(scale, 1e-6), 0.0, orig_h))))
        roi_w = ox2 - ox1
        roi_h = oy2 - oy1
        if roi_w < 2 or roi_h < 2:
            continue

        tx = (ox1 * scale + dw + 0.5) * (mw / max(in_w, 1)) - 0.5
        ty = (oy1 * scale + dh + 0.5) * (mh / max(in_h, 1)) - 0.5
        M = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float32)
        roi_prob = cv2.warpAffine(
            mask_probs[k],
            M,
            (roi_w, roi_h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        roi_bin = roi_prob >= float(mask_thresh)
        area_px = int(np.count_nonzero(roi_bin))
        if area_px < 4:
            continue

        ys_local, xs_local = np.nonzero(roi_bin)
        tx1 = int(ox1 + int(xs_local.min()))
        ty1 = int(oy1 + int(ys_local.min()))
        tx2 = int(ox1 + int(xs_local.max()) + 1)
        ty2 = int(oy1 + int(ys_local.max()) + 1)
        cx_px = int(round(ox1 + float(xs_local.mean())))
        cy_px = int(round(oy1 + float(ys_local.mean())))

        full_mask = np.zeros((orig_h, orig_w), dtype=bool)
        full_mask[oy1:oy2, ox1:ox2] = roi_bin

        candidates.append(
            DecodedMaskCandidate(
                confidence=float(np.clip(scores[k], 0.0, 1.0)),
                box_xyxy=(float(ox1), float(oy1), float(ox2), float(oy2)),
                mask=full_mask,
                area_px=area_px,
                area_ratio=area_px / total_px,
                tight_bbox_px=(tx1, ty1, tx2, ty2),
                centroid_px=(
                    int(np.clip(cx_px, 0, max(orig_w - 1, 0))),
                    int(np.clip(cy_px, 0, max(orig_h - 1, 0))),
                ),
            )
        )
    return candidates


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray, area_a: int, area_b: int) -> float:
    inter = int(np.count_nonzero(mask_a & mask_b))
    if inter <= 0:
        return 0.0
    union = area_a + area_b - inter
    return inter / max(union, 1)


def _deduplicate_candidates_by_mask_iou(
    candidates: list[DecodedMaskCandidate],
    *,
    mask_iou_thresh: float = 0.85,
) -> list[DecodedMaskCandidate]:
    """Suppress near-duplicate overlapping masks (retaining higher-confidence ones first)."""
    if len(candidates) <= 1:
        return list(candidates)
    ordered = sorted(candidates, key=lambda c: c.confidence, reverse=True)
    kept: list[DecodedMaskCandidate] = []
    for cand in ordered:
        duplicate = False
        cx1, cy1, cx2, cy2 = cand.tight_bbox_px
        for prev in kept:
            px1, py1, px2, py2 = prev.tight_bbox_px
            # Fast bbox overlap pre-check
            if cx2 <= px1 or px2 <= cx1 or cy2 <= py1 or py2 <= cy1:
                continue
            if _mask_iou(cand.mask, prev.mask, cand.area_px, prev.area_px) >= mask_iou_thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def _build_segmentation_item(
    cand: DecodedMaskCandidate,
    *,
    index: int,
    img_w: int,
    img_h: int,
    label: str = "object",
    label_zh: str = "",
    prompt_iou: float | None = None,
    include_polygon: bool = True,
) -> SegmentationItem:
    x1, y1, x2, y2 = cand.tight_bbox_px
    w_norm = max(0.0, (x2 - x1) / max(img_w, 1))
    h_norm = max(0.0, (y2 - y1) / max(img_h, 1))
    cx_box = float(np.clip(0.5 * (x1 + x2) / max(img_w, 1), 0.0, 1.0))
    cy_box = float(np.clip(0.5 * (y1 + y2) / max(img_h, 1), 0.0, 1.0))
    cent_x, cent_y = cand.centroid_px
    cent_x_norm = float(np.clip(cent_x / max(img_w, 1), 0.0, 1.0))
    cent_y_norm = float(np.clip(cent_y / max(img_h, 1), 0.0, 1.0))

    rotated, poly = _extract_mask_geometry(cand.mask, img_w, img_h)
    return SegmentationItem(
        index=index,
        label=label,
        label_zh=label_zh or label,
        confidence=round(float(cand.confidence), 4),
        bbox_norm=(
            round(x1 / max(img_w, 1), 4),
            round(y1 / max(img_h, 1), 4),
            round(x2 / max(img_w, 1), 4),
            round(y2 / max(img_h, 1), 4),
        ),
        bbox_px=(x1, y1, x2, y2),
        center_norm=(round(cx_box, 4), round(cy_box, 4)),
        centroid_norm=(round(cent_x_norm, 4), round(cent_y_norm, 4)),
        centroid_px=(cent_x, cent_y),
        size_norm=(round(w_norm, 4), round(h_norm, 4)),
        area_px=cand.area_px,
        area_ratio=round(cand.area_ratio, 5),
        prompt_iou=round(prompt_iou, 4) if prompt_iou is not None else None,
        rotated_box=rotated,
        polygon_norm=poly if include_polygon else [],
        extra=dict(cand.extra),
    )


def select_everything_candidates(
    candidates: list[DecodedMaskCandidate],
    *,
    min_area_ratio: float = 0.002,
    max_area_ratio: float = 0.95,
    mask_nms_iou: float = 0.85,
    max_masks: int = 20,
) -> list[DecodedMaskCandidate]:
    """Filter, deduplicate, and rank all salient scene segments."""
    filtered = [
        c for c in candidates if float(min_area_ratio) <= c.area_ratio <= float(max_area_ratio)
    ]
    deduped = _deduplicate_candidates_by_mask_iou(filtered, mask_iou_thresh=mask_nms_iou)

    def _salience(c: DecodedMaskCandidate) -> float:
        size_factor = min(1.0, math.sqrt(max(c.area_ratio, 1e-5)) * 2.4)
        return c.confidence * (0.60 + 0.40 * size_factor)

    ranked = sorted(deduped, key=_salience, reverse=True)
    return ranked[: max(1, int(max_masks))]


def select_candidates_by_points(
    candidates: list[DecodedMaskCandidate],
    points_norm: list[tuple[float, float]],
    point_labels: list[int] | None,
    *,
    img_w: int,
    img_h: int,
    min_area_ratio: float = 0.0005,
    max_masks: int = 5,
) -> tuple[list[DecodedMaskCandidate], list[str]]:
    """Select masks matching foreground (`1`) and avoiding background (`0`) point prompts."""
    warnings: list[str] = []
    if not points_norm:
        return [], ["未提供点提示坐标。"]

    labels = list(point_labels) if point_labels is not None else [1] * len(points_norm)
    if len(labels) < len(points_norm):
        labels.extend([1] * (len(points_norm) - len(labels)))
    labels = labels[: len(points_norm)]

    fg_pts: list[tuple[int, int]] = []
    bg_pts: list[tuple[int, int]] = []
    for (nx, ny), lbl in zip(points_norm, labels, strict=True):
        px = int(np.clip(round(float(nx) * max(img_w - 1, 0)), 0, max(img_w - 1, 0)))
        py = int(np.clip(round(float(ny) * max(img_h - 1, 0)), 0, max(img_h - 1, 0)))
        if int(lbl) == 0:
            bg_pts.append((px, py))
        else:
            fg_pts.append((px, py))

    if not fg_pts:
        return [], ["点提示中至少需要一个前景点（label=1）。"]

    deduped = _deduplicate_candidates_by_mask_iou(
        [c for c in candidates if c.area_ratio >= float(min_area_ratio)],
        mask_iou_thresh=0.88,
    )

    def _eval_hits(radius_px: int) -> list[tuple[tuple[int, int, int, float], DecodedMaskCandidate]]:
        scored: list[tuple[tuple[int, int, int, float], DecodedMaskCandidate]] = []
        for cand in deduped:
            fg_hits = 0
            for px, py in fg_pts:
                if radius_px <= 0:
                    hit = bool(cand.mask[py, px])
                else:
                    y0, y1 = max(0, py - radius_px), min(img_h, py + radius_px + 1)
                    x0, x1 = max(0, px - radius_px), min(img_w, px + radius_px + 1)
                    hit = bool(np.any(cand.mask[y0:y1, x0:x1]))
                if hit:
                    fg_hits += 1
            if fg_hits == 0:
                continue
            bg_hits = sum(1 for px, py in bg_pts if bool(cand.mask[py, px]))
            exact = 1 if (fg_hits == len(fg_pts) and bg_hits == 0) else 0
            not_giant_bg = 1 if cand.area_ratio <= 0.85 else 0
            # Prefer tight, high-confidence object mask over enclosing background
            specificity = cand.confidence / (math.sqrt(max(cand.area_ratio, 1e-4)) + 0.08)
            key = (exact, not_giant_bg, fg_hits - bg_hits, specificity)
            scored.append((key, cand))
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    matched = _eval_hits(radius_px=0)
    if not matched:
        matched = _eval_hits(radius_px=6)
        if matched:
            warnings.append("点提示落在掩码边缘外，已在 6px 邻域内匹配最近目标掩码。")
    return [c for _, c in matched[: max(1, int(max_masks))]], warnings


def select_candidates_by_box(
    candidates: list[DecodedMaskCandidate],
    bbox_norm: tuple[float, float, float, float],
    *,
    img_w: int,
    img_h: int,
    min_iou: float = 0.12,
    max_masks: int = 5,
) -> list[tuple[DecodedMaskCandidate, float]]:
    """Select FastSAM masks matching a normalized bounding box `[x1, y1, x2, y2]`."""
    nx1, ny1, nx2, ny2 = [float(np.clip(v, 0.0, 1.0)) for v in bbox_norm]
    if nx2 < nx1:
        nx1, nx2 = nx2, nx1
    if ny2 < ny1:
        ny1, ny2 = ny2, ny1
    bx1 = int(round(nx1 * img_w))
    by1 = int(round(ny1 * img_h))
    bx2 = int(round(nx2 * img_w))
    by2 = int(round(ny2 * img_h))
    box_area = max((bx2 - bx1) * (by2 - by1), 1)

    deduped = _deduplicate_candidates_by_mask_iou(candidates, mask_iou_thresh=0.88)
    prompt_arr = np.array([[float(bx1), float(by1), float(bx2), float(by2)]], dtype=np.float64)

    scored: list[tuple[float, float, DecodedMaskCandidate]] = []
    for cand in deduped:
        mx1, my1, mx2, my2 = cand.tight_bbox_px
        cand_arr = np.array([[float(mx1), float(my1), float(mx2), float(my2)]], dtype=np.float64)
        bbox_iou = float(_iou_matrix(prompt_arr, cand_arr)[0, 0])
        inter_px = int(np.count_nonzero(cand.mask[by1:by2, bx1:bx2])) if (bx2 > bx1 and by2 > by1) else 0
        mask_box_iou = inter_px / max(cand.area_px + box_area - inter_px, 1)
        combined_iou = 0.60 * bbox_iou + 0.40 * mask_box_iou
        if combined_iou < float(min_iou):
            continue
        rank_score = 0.80 * combined_iou + 0.20 * cand.confidence
        scored.append((rank_score, combined_iou, cand))

    scored.sort(key=lambda t: t[0], reverse=True)
    return [(cand, iou_val) for _, iou_val, cand in scored[: max(1, int(max_masks))]]


def draw_segments_overlay(
    frame_bgr: np.ndarray,
    segments: list[SegmentationItem],
    masks: list[np.ndarray],
    *,
    best_index: int | None = 0,
    prompt_points: list[tuple[float, float]] | None = None,
    prompt_point_labels: list[int] | None = None,
    prompt_boxes: list[tuple[float, float, float, float]] | None = None,
    alpha: float = 0.40,
) -> np.ndarray:
    """Render Set-of-Mark translucent colored masks, crisp contours, centroids, and numbered tags."""
    vis = frame_bgr.copy()
    img_h, img_w = vis.shape[:2]
    blend_alpha = float(np.clip(alpha, 0.10, 0.75))

    # Draw largest masks first so smaller foreground masks remain crisp and visible on top
    draw_order = sorted(
        range(min(len(segments), len(masks))),
        key=lambda i: segments[i].area_px,
        reverse=True,
    )

    overlay = vis.copy()
    for i in draw_order:
        seg = segments[i]
        mask = masks[i]
        if mask.shape[:2] != (img_h, img_w):
            continue
        color = _SEGMENT_PALETTE_BGR[seg.index % len(_SEGMENT_PALETTE_BGR)]
        overlay[mask] = color
    cv2.addWeighted(overlay, blend_alpha, vis, 1.0 - blend_alpha, 0.0, dst=vis)

    # Contours & centroids first, then collision-free Set-of-Mark badges on top
    for i in draw_order:
        seg = segments[i]
        mask = masks[i]
        if mask.shape[:2] != (img_h, img_w):
            continue
        color = _SEGMENT_PALETTE_BGR[seg.index % len(_SEGMENT_PALETTE_BGR)]
        is_best = best_index is not None and seg.index == best_index
        mask_u8 = (mask.astype(np.uint8)) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, color, 3 if is_best else 2, cv2.LINE_AA)

        cx, cy = seg.centroid_px
        cv2.circle(vis, (cx, cy), 4, (15, 18, 22), -1, cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), 2, (255, 255, 255), -1, cv2.LINE_AA)

    # Place numbered badges without overlapping concentric masks
    placed_rects: list[tuple[int, int, int, int]] = []

    def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
        return not (a[2] + 2 < b[0] or b[2] + 2 < a[0] or a[3] + 2 < b[1] or b[3] + 2 < a[1])

    for i in range(min(len(segments), len(masks))):
        seg = segments[i]
        mask = masks[i]
        if mask.shape[:2] != (img_h, img_w):
            continue
        color = _SEGMENT_PALETTE_BGR[seg.index % len(_SEGMENT_PALETTE_BGR)]
        cx, cy = seg.centroid_px
        x1, y1, x2, y2 = seg.bbox_px
        tag = f"[{seg.index}]"
        if seg.label and seg.label != "object":
            tag = f"[{seg.index}] {seg.label} {seg.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        bw_box = tw + 8
        bh_box = th + 8

        # Candidate anchor centers: centroid -> top-edge -> bottom-edge -> left/right -> vertical nudges
        cand_anchors = [
            (cx, cy),
            (cx, max(y1 + bh_box // 2, 4)),
            (cx, min(y2 - bh_box // 2, img_h - 4)),
            (max(x1 + bw_box // 2, 4), cy),
            (min(x2 - bw_box // 2, img_w - 4), cy),
            (cx, y1 - bh_box // 2 - 4),
            (cx, y2 + bh_box // 2 + 4),
            (cx, cy - bh_box - 4),
            (cx, cy + bh_box + 4),
        ]
        chosen_rect: tuple[int, int, int, int] | None = None
        for ax, ay in cand_anchors:
            rx1 = int(np.clip(ax - bw_box // 2, 2, max(img_w - bw_box - 2, 2)))
            ry1 = int(np.clip(ay - bh_box // 2, 2, max(img_h - bh_box - 2, 2)))
            rect = (rx1, ry1, rx1 + bw_box, ry1 + bh_box)
            if not any(_rects_overlap(rect, prev) for prev in placed_rects):
                chosen_rect = rect
                break
        if chosen_rect is None:
            rx1 = int(np.clip(cx - bw_box // 2, 2, max(img_w - bw_box - 2, 2)))
            ry1 = int(np.clip(cy - bh_box // 2 + (len(placed_rects) % 4) * (bh_box + 2), 2, max(img_h - bh_box - 2, 2)))
            chosen_rect = (rx1, ry1, rx1 + bw_box, ry1 + bh_box)

        placed_rects.append(chosen_rect)
        rx1, ry1, rx2, ry2 = chosen_rect
        cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (20, 24, 28), -1)
        cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), color, 1, cv2.LINE_AA)
        cv2.putText(
            vis,
            tag,
            (rx1 + 4, ry2 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )

    # Prompt visualization markers (optional)
    if prompt_boxes:
        for box in prompt_boxes:
            x1 = int(round(float(np.clip(box[0], 0.0, 1.0)) * img_w))
            y1 = int(round(float(np.clip(box[1], 0.0, 1.0)) * img_h))
            x2 = int(round(float(np.clip(box[2], 0.0, 1.0)) * img_w))
            y2 = int(round(float(np.clip(box[3], 0.0, 1.0)) * img_h))
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 240, 80), 2, cv2.LINE_AA)

    if prompt_points:
        lbls = list(prompt_point_labels or [1] * len(prompt_points))
        for idx, (nx, ny) in enumerate(prompt_points):
            px = int(round(float(np.clip(nx, 0.0, 1.0)) * max(img_w - 1, 0)))
            py = int(round(float(np.clip(ny, 0.0, 1.0)) * max(img_h - 1, 0)))
            is_fg = (lbls[idx] if idx < len(lbls) else 1) != 0
            p_color = (70, 240, 90) if is_fg else (60, 70, 245)
            cv2.circle(vis, (px, py), 8, (15, 18, 22), -1, cv2.LINE_AA)
            cv2.circle(vis, (px, py), 6, p_color, -1, cv2.LINE_AA)
            if not is_fg:
                cv2.line(vis, (px - 4, py - 4), (px + 4, py + 4), (255, 255, 255), 2, cv2.LINE_AA)
                cv2.line(vis, (px - 4, py + 4), (px + 4, py - 4), (255, 255, 255), 2, cv2.LINE_AA)

    return vis


def encode_label_map_png(masks: list[np.ndarray], img_h: int, img_w: int) -> bytes | None:
    """Encode an 8-bit indexed label PNG where pixel value `0`=background, `i+1`=segment index `i`."""
    label_map = np.zeros((img_h, img_w), dtype=np.uint8)
    for idx, mask in enumerate(masks[:254]):
        if mask.shape[:2] == (img_h, img_w):
            label_map[mask] = idx + 1
    ok, buf = cv2.imencode(".png", label_map)
    return buf.tobytes() if ok else None


class FastSamSegmenter:
    """Reusable FastSAM-s instance segmentation engine on RKNN NPU or ONNX Runtime CPU/GPU."""

    def __init__(
        self,
        models_dir: Path,
        *,
        model_path: str = "",
        root_dir: Path | None = None,
        auto_download: bool = True,
        imgsz: int = 1024,
        conf_thresh: float = 0.40,
        iou_thresh: float = 0.70,
        max_masks: int = 20,
        min_area_ratio: float = 0.002,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.model_path_override = str(model_path or "").strip()
        self.root_dir = root_dir
        self.auto_download = bool(auto_download)
        self.default_imgsz = int(imgsz)
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.max_masks = int(max_masks)
        self.min_area_ratio = float(min_area_ratio)

        self._lock = threading.Lock()
        self._loaded = False
        self._mode: str = "unavailable"  # rknn | onnx | unavailable
        self.active_backend: str = "unavailable"
        self._last_error: str = ""
        self._rknn: Any = None
        self._ort: Any = None
        self._input_size: int = self.default_imgsz

    def _find_local_candidates(self) -> tuple[list[Path], list[Path]]:
        if self.model_path_override:
            explicit = resolve_fastsam_model_path(
                self.models_dir, model_path=self.model_path_override, root_dir=self.root_dir
            )
            if explicit.is_file():
                if explicit.suffix.lower() == ".rknn":
                    return [explicit], []
                return [], [explicit]
            return [], []

        fs_dir = self.models_dir / "fastsam"
        if not fs_dir.is_dir():
            return [], []
        rknn_cands = sorted(fs_dir.glob("*.rknn"))
        # Prefer fastsam_s.onnx / *fastsam*.onnx over arbitrary onnx files
        onnx_preferred = sorted(fs_dir.glob("*fastsam*.onnx"))
        onnx_other = [p for p in sorted(fs_dir.glob("*.onnx")) if p not in onnx_preferred]
        return rknn_cands, onnx_preferred + onnx_other

    @property
    def model_file_present(self) -> bool:
        """Non-network check: True if a local RKNN or ONNX FastSAM weight file exists on disk."""
        rknn_cands, onnx_cands = self._find_local_candidates()
        return bool(rknn_cands or onnx_cands)

    @property
    def available(self) -> bool:
        """Non-network readiness check: True if loaded or local model weight is present."""
        if self._mode in ("rknn", "onnx"):
            return True
        return self.model_file_present

    def status_summary(self) -> dict[str, Any]:
        target_path = resolve_fastsam_model_path(
            self.models_dir, model_path=self.model_path_override, root_dir=self.root_dir
        )
        return {
            "models_dir": str(self.models_dir / "fastsam"),
            "default_model_path": str(target_path),
            "model_file_present": self.model_file_present,
            "loaded": self._mode in ("rknn", "onnx"),
            "backend": self.active_backend,
            "input_size": self._input_size,
            "auto_download": self.auto_download,
            "last_error": self._last_error,
        }

    def _ensure_loaded(self, *, allow_download: bool | None = None) -> bool:
        with self._lock:
            if self._loaded and self._mode in ("rknn", "onnx"):
                return True

            rknn_cands, onnx_cands = self._find_local_candidates()
            should_download = self.auto_download if allow_download is None else bool(allow_download)

            # 1. Try RKNN NPU if available
            if rknn_cands:
                rknn_path = rknn_cands[0]
                try:
                    from rknnlite.api import RKNNLite

                    rknn = RKNNLite(verbose=False)
                    restore_std_logging()
                    assert rknn.load_rknn(str(rknn_path)) == 0
                    assert rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO) == 0
                    restore_std_logging()
                    self._rknn = rknn
                    self._input_size = 640 if "640" in rknn_path.name else self.default_imgsz
                    self._mode = "rknn"
                    self._loaded = True
                    self._last_error = ""
                    self.active_backend = f"RKNN NPU ({rknn_path.name})"
                    logger.info("FastSamSegmenter loaded RKNN %s (input=%d)", rknn_path, self._input_size)
                    return True
                except Exception as exc:
                    restore_std_logging()
                    logger.warning("FastSAM RKNN load failed, trying ONNX: %s", exc)

            # 2. Download default ONNX weight once if missing & auto_download allowed
            if not onnx_cands and should_download:
                target = resolve_fastsam_model_path(
                    self.models_dir, model_path=self.model_path_override, root_dir=self.root_dir
                )
                try:
                    downloaded = ensure_fastsam_model(target, auto_download=True)
                    onnx_cands = [downloaded]
                except Exception as exc:
                    self._last_error = str(exc)
                    logger.warning("FastSAM auto-download failed: %s", exc)

            # 3. Load ONNX Runtime session (CUDA if available, otherwise CPU)
            if onnx_cands:
                onnx_path = onnx_cands[0]
                try:
                    import onnxruntime as ort

                    avail = set(ort.get_available_providers())
                    providers: list[str] = []
                    if "CUDAExecutionProvider" in avail:
                        providers.append("CUDAExecutionProvider")
                    providers.append("CPUExecutionProvider")

                    opts = ort.SessionOptions()
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
                    shape = sess.get_inputs()[0].shape
                    if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
                        self._input_size = int(shape[2])
                    else:
                        self._input_size = self.default_imgsz
                    active_prov = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
                    prov_tag = "ONNX CUDA" if "CUDA" in active_prov else "ONNX CPU"
                    self._ort = sess
                    self._mode = "onnx"
                    self._loaded = True
                    self._last_error = ""
                    self.active_backend = f"{prov_tag} ({onnx_path.name})"
                    logger.info(
                        "FastSamSegmenter loaded ONNX %s (input=%d, backend=%s)",
                        onnx_path,
                        self._input_size,
                        self.active_backend,
                    )
                    return True
                except Exception as exc:
                    self._last_error = f"ONNX 加载失败：{exc}"
                    logger.warning("FastSAM ONNX load failed (%s): %s", onnx_path, exc)

            self._mode = "unavailable"
            self.active_backend = "unavailable"
            if not self._last_error:
                target = resolve_fastsam_model_path(
                    self.models_dir, model_path=self.model_path_override, root_dir=self.root_dir
                )
                self._last_error = (
                    f"未检测到 FastSAM 模型文件（{target}），"
                    "可运行 `uv run python scripts/sync_vision_models.py --download-fastsam` 下载。"
                )
            return False

    def close(self) -> None:
        with self._lock:
            if self._rknn is not None:
                try:
                    self._rknn.release()
                except Exception:
                    pass
                self._rknn = None
            self._ort = None
            self._loaded = False
            self._mode = "unavailable"
            self.active_backend = "unavailable"

    def _run_raw_inference(
        self,
        frame_bgr: np.ndarray,
        *,
        conf_thresh: float,
        iou_thresh: float,
        max_candidates: int = 80,
    ) -> tuple[list[DecodedMaskCandidate], float, float, int]:
        orig_h, orig_w = frame_bgr.shape[:2]
        in_size = self._input_size
        padded_bgr, scale, dw, dh = letterbox_image(frame_bgr, in_size)
        padded_rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)

        t_inf0 = time.perf_counter()
        with self._lock:
            if self._mode == "rknn" and self._rknn is not None:
                inp = np.expand_dims(padded_rgb, axis=0)
                outs = self._rknn.inference(inputs=[inp], data_format="nhwc")
            elif self._mode == "onnx" and self._ort is not None:
                inp = (np.transpose(padded_rgb.astype(np.float32), (2, 0, 1)) / 255.0)[None, ...]
                in_name = self._ort.get_inputs()[0].name
                outs = self._ort.run(None, {in_name: inp})
            else:
                return [], 0.0, 0.0, in_size
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0

        if not outs or len(outs) < 2:
            raise RuntimeError(f"FastSAM 模型输出张量不足（期望 2 个，实际 {len(outs) if outs else 0} 个）。")

        # Identify 4D prototype tensor vs 3D predictions tensor regardless of output ordering
        arr0 = np.asarray(outs[0], dtype=np.float32)
        arr1 = np.asarray(outs[1], dtype=np.float32)
        if arr0.ndim == 4 and arr1.ndim == 3:
            protos, preds = arr0, arr1
        else:
            preds, protos = arr0, arr1

        t_post0 = time.perf_counter()
        candidates = decode_fastsam_outputs(
            preds,
            protos,
            scale=scale,
            dw=dw,
            dh=dh,
            in_w=in_size,
            in_h=in_size,
            orig_w=orig_w,
            orig_h=orig_h,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            max_candidates=max_candidates,
        )
        post_ms = (time.perf_counter() - t_post0) * 1000.0
        return candidates, inf_ms, post_ms, in_size

    def segment(
        self,
        frame_bgr: np.ndarray,
        *,
        prompt_mode: str = "everything",
        points: list[tuple[float, float]] | None = None,
        point_labels: list[int] | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        boxes: list[tuple[float, float, float, float]] | None = None,
        box_labels: list[tuple[str, str]] | None = None,
        query: str = "",
        detector_used: str = "",
        conf_thresh: float | None = None,
        iou_thresh: float | None = None,
        max_masks: int | None = None,
        min_area_ratio: float | None = None,
        max_area_ratio: float = 0.95,
        include_polygon: bool = True,
    ) -> tuple[SegmentationResponse, list[np.ndarray]]:
        """Run FastSAM segmentation synchronously (safe to invoke via `asyncio.to_thread`)."""
        orig_h, orig_w = frame_bgr.shape[:2]
        mode = (prompt_mode or "everything").strip().lower()
        use_conf = self.conf_thresh if conf_thresh is None else float(conf_thresh)
        use_iou = self.iou_thresh if iou_thresh is None else float(iou_thresh)
        use_max = self.max_masks if max_masks is None else max(1, int(max_masks))
        use_min_area = self.min_area_ratio if min_area_ratio is None else float(min_area_ratio)

        if not self._ensure_loaded():
            return (
                SegmentationResponse(
                    ok=False,
                    prompt_mode=mode,
                    query=query,
                    backend_active="unavailable",
                    detector_used=detector_used,
                    image_width=orig_w,
                    image_height=orig_h,
                    input_size=self._input_size,
                    message=self._last_error or "FastSAM 模型未就绪。",
                    warnings=[self._last_error] if self._last_error else [],
                ),
                [],
            )

        candidates, inf_ms, post_ms, in_size = self._run_raw_inference(
            frame_bgr,
            conf_thresh=use_conf,
            iou_thresh=use_iou,
            max_candidates=max(80, use_max * 4),
        )
        total_candidates = len(candidates)
        warnings: list[str] = []
        selected: list[tuple[DecodedMaskCandidate, str, str, float | None]] = []

        if mode == "point":
            pts = list(points or [])
            matched, pt_warns = select_candidates_by_points(
                candidates,
                pts,
                point_labels,
                img_w=orig_w,
                img_h=orig_h,
                min_area_ratio=min(use_min_area, 0.0005),
                max_masks=use_max,
            )
            warnings.extend(pt_warns)
            selected = [(c, "object", "目标区域", None) for c in matched]

        elif mode == "box" and bbox is not None:
            matched_box = select_candidates_by_box(
                candidates,
                bbox,
                img_w=orig_w,
                img_h=orig_h,
                max_masks=use_max,
            )
            selected = [(c, "object", "框选目标", iou_v) for c, iou_v in matched_box]

        elif mode in ("text", "boxes") and boxes:
            used_ids: set[int] = set()
            for idx_b, box in enumerate(boxes):
                lbl_en, lbl_zh = (
                    box_labels[idx_b]
                    if (box_labels and idx_b < len(box_labels))
                    else (query or "object", query or "目标")
                )
                matched_b = select_candidates_by_box(
                    candidates,
                    box,
                    img_w=orig_w,
                    img_h=orig_h,
                    min_iou=0.10,
                    max_masks=3,
                )
                picked: tuple[DecodedMaskCandidate, float] | None = None
                for cand, iou_v in matched_b:
                    if id(cand) not in used_ids:
                        picked = (cand, iou_v)
                        used_ids.add(id(cand))
                        break
                if picked is None and matched_b:
                    picked = matched_b[0]
                if picked is not None:
                    selected.append((picked[0], lbl_en, lbl_zh, picked[1]))
                if len(selected) >= use_max:
                    break

        else:
            mode = "everything" if mode not in ("text_fallback_everything",) else mode
            ev_cands = select_everything_candidates(
                candidates,
                min_area_ratio=use_min_area,
                max_area_ratio=max_area_ratio,
                max_masks=use_max,
            )
            selected = [(c, "object", "分割区域", None) for c in ev_cands]

        items: list[SegmentationItem] = []
        masks_out: list[np.ndarray] = []
        for idx, (cand, lbl_en, lbl_zh, p_iou) in enumerate(selected):
            items.append(
                _build_segmentation_item(
                    cand,
                    index=idx,
                    img_w=orig_w,
                    img_h=orig_h,
                    label=lbl_en,
                    label_zh=lbl_zh,
                    prompt_iou=p_iou,
                    include_polygon=include_polygon,
                )
            )
            masks_out.append(cand.mask)

        best = items[0] if items else None
        if items:
            if mode == "text" and best is not None:
                msg = (
                    f"FastSAM 分割完成（文本引导「{query}」）：获得 {len(items)} 个实例掩码"
                    f"（最佳：{best.label_zh}/{best.label}，面积占比 {best.area_ratio * 100:.1f}%，"
                    f"质心 {best.centroid_norm}）。"
                )
            elif mode == "point" and best is not None:
                msg = (
                    f"FastSAM 点提示分割完成：匹配 {len(items)} 个掩码"
                    f"（最佳掩码面积占比 {best.area_ratio * 100:.1f}%，质心 {best.centroid_norm}）。"
                )
            elif mode == "box" and best is not None:
                msg = (
                    f"FastSAM 框提示分割完成：匹配 {len(items)} 个掩码"
                    f"（最佳 IoU={best.prompt_iou:.2f}，面积占比 {best.area_ratio * 100:.1f}%，"
                    f"质心 {best.centroid_norm}）。"
                )
            else:
                msg = (
                    f"FastSAM 全图分割完成：提取 {len(items)} 个目标掩码"
                    f"（原始候选 {total_candidates} 个，耗时 {inf_ms + post_ms:.0f} ms）。"
                )
        else:
            msg = f"FastSAM（{mode}）当前画面未匹配到符合条件的目标掩码（原始候选 {total_candidates} 个）。"

        return (
            SegmentationResponse(
                ok=True,
                prompt_mode=mode,
                query=query,
                backend_active=self.active_backend,
                detector_used=detector_used,
                fallback_used=mode == "text_fallback_everything",
                image_width=orig_w,
                image_height=orig_h,
                input_size=in_size,
                inference_ms=round(inf_ms, 2),
                postprocess_ms=round(post_ms, 2),
                total_candidates=total_candidates,
                segments=items,
                best_match=best,
                message=msg,
                warnings=warnings,
            ),
            masks_out,
        )

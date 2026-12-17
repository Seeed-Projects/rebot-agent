"""Reusable 3-tier visual object & face detection engine:
  Tier 1 (face): YuNet (`cv2.FaceDetectorYN`, ~230KB ONNX) -> fallback YOLOv8n `person` upper-head crop
  Tier 2 (yolo): YOLOv8n-320 (RKNN NPU -> ONNX Runtime CPU, zero ultralytics dependency) with ZH/EN aliases
  Tier 3 (vlm):  Optional multimodal VLM open-vocabulary bounding-box grounding for arbitrary non-COCO objects

Extracted and generalized from `/data/rebot_ws/camera_holder/backend/src/rebot_trackcam/trackers/yolo_bytetrack.py`.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rebot_agent.vision.models import DetectionItem, DetectionResponse
from rebot_agent.vision.nanotrack import restore_std_logging

logger = logging.getLogger("rebot_agent.vision.detectors")

VlmGrounder = Callable[[np.ndarray, str], Awaitable[dict[str, Any] | None]]

COCO_NAMES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

COCO_ZH_LABELS: dict[str, str] = {
    "person": "人",
    "cat": "猫",
    "dog": "狗",
    "bird": "鸟",
    "backpack": "背包",
    "umbrella": "雨伞",
    "handbag": "手提包",
    "suitcase": "行李箱",
    "sports ball": "球",
    "bottle": "瓶子",
    "wine glass": "高脚杯",
    "cup": "水杯",
    "fork": "叉子",
    "knife": "刀",
    "spoon": "勺子",
    "bowl": "碗",
    "banana": "香蕉",
    "apple": "苹果",
    "orange": "橙子",
    "chair": "椅子",
    "couch": "沙发",
    "potted plant": "盆栽",
    "dining table": "桌子",
    "tv": "显示器/电视",
    "laptop": "笔记本电脑",
    "mouse": "鼠标",
    "remote": "遥控器",
    "keyboard": "键盘",
    "cell phone": "手机",
    "book": "书",
    "clock": "时钟",
    "vase": "花瓶",
    "scissors": "剪刀",
    "teddy bear": "泰迪熊/玩偶",
    "toothbrush": "牙刷",
}

# Chinese / English query keywords -> matching COCO class names
COCO_QUERY_ALIASES: dict[str, tuple[str, ...]] = {
    "人": ("person",),
    "人物": ("person",),
    "行人": ("person",),
    "人体": ("person",),
    "全身": ("person",),
    "person": ("person",),
    "human": ("person",),
    "people": ("person",),
    "水杯": ("cup", "wine glass"),
    "杯子": ("cup", "wine glass"),
    "马克杯": ("cup",),
    "茶杯": ("cup",),
    "咖啡杯": ("cup",),
    "cup": ("cup",),
    "mug": ("cup",),
    "瓶子": ("bottle",),
    "水瓶": ("bottle",),
    "矿泉水": ("bottle",),
    "饮料瓶": ("bottle",),
    "保温杯": ("bottle", "cup"),
    "bottle": ("bottle",),
    "手机": ("cell phone",),
    "phone": ("cell phone",),
    "smartphone": ("cell phone",),
    "cell phone": ("cell phone",),
    "笔记本电脑": ("laptop",),
    "电脑": ("laptop", "tv"),
    "laptop": ("laptop",),
    "鼠标": ("mouse",),
    "mouse": ("mouse",),
    "键盘": ("keyboard",),
    "keyboard": ("keyboard",),
    "遥控器": ("remote",),
    "remote": ("remote",),
    "书": ("book",),
    "书本": ("book",),
    "笔记本": ("book", "laptop"),
    "book": ("book",),
    "猫": ("cat",),
    "猫咪": ("cat",),
    "小猫": ("cat",),
    "cat": ("cat",),
    "狗": ("dog",),
    "小狗": ("dog",),
    "dog": ("dog",),
    "苹果": ("apple",),
    "apple": ("apple",),
    "香蕉": ("banana",),
    "banana": ("banana",),
    "橙子": ("orange",),
    "橘子": ("orange",),
    "orange": ("orange",),
    "碗": ("bowl",),
    "bowl": ("bowl",),
    "剪刀": ("scissors",),
    "scissors": ("scissors",),
    "玩偶": ("teddy bear",),
    "公仔": ("teddy bear",),
    "泰迪熊": ("teddy bear",),
    "小熊": ("teddy bear",),
    "teddy bear": ("teddy bear",),
    "背包": ("backpack",),
    "书包": ("backpack",),
    "backpack": ("backpack",),
    "椅子": ("chair",),
    "chair": ("chair",),
    "盆栽": ("potted plant",),
    "植物": ("potted plant",),
    "花盆": ("potted plant",),
    "plant": ("potted plant",),
    "球": ("sports ball",),
    "ball": ("sports ball",),
    "花瓶": ("vase",),
    "vase": ("vase",),
    "时钟": ("clock",),
    "钟": ("clock",),
    "clock": ("clock",),
    "牙刷": ("toothbrush",),
    "雨伞": ("umbrella",),
    "伞": ("umbrella",),
}

_FACE_KEYWORDS: tuple[str, ...] = (
    "face",
    "人脸",
    "我的脸",
    "脸部",
    "面部",
    "正脸",
    "侧脸",
    "人头",
    "头像",
    "脸",
)

_ATTRIBUTE_MODIFIERS: tuple[str, ...] = (
    "红", "蓝", "绿", "黄", "黑", "白", "粉", "紫", "橙", "灰", "银", "金",
    "左边", "右边", "左侧", "右侧", "中间", "前面", "后面", "上面", "下面", "那个", "这个",
    "red", "blue", "green", "yellow", "black", "white", "pink", "left", "right", "center",
)


def is_face_query(query: str) -> bool:
    q = query.strip().lower()
    if not q:
        return False
    return any(kw in q for kw in _FACE_KEYWORDS)


def match_coco_classes(query: str) -> set[str]:
    """Return matching COCO class names for a Chinese or English query string."""
    q = query.strip().lower()
    if not q:
        return set()
    matched: set[str] = set()
    # Direct COCO English name check
    for cname in COCO_NAMES:
        if cname == q or cname in q:
            matched.add(cname)
    # Alias table check (longest aliases first for specificity)
    for alias, targets in sorted(COCO_QUERY_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if alias in q:
            matched.update(targets)
    return matched


def has_fine_grained_attributes(query: str) -> bool:
    q = query.strip().lower()
    return any(tok in q for tok in _ATTRIBUTE_MODIFIERS)


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    return inter / np.maximum(area_a + area_b - inter, 1e-6)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        ious = _iou_matrix(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thresh]
    return keep


def _build_detection_item(
    *,
    index: int,
    label: str,
    label_zh: str,
    class_id: int | None,
    confidence: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
    detector: str,
    landmarks_norm: list[tuple[float, float]] | None = None,
    extra: dict[str, Any] | None = None,
) -> DetectionItem:
    fx1 = float(np.clip(x1, 0.0, img_w))
    fy1 = float(np.clip(y1, 0.0, img_h))
    fx2 = float(np.clip(x2, 0.0, img_w))
    fy2 = float(np.clip(y2, 0.0, img_h))
    if fx2 < fx1:
        fx1, fx2 = fx2, fx1
    if fy2 < fy1:
        fy1, fy2 = fy2, fy1
    w_norm = max(0.0, (fx2 - fx1) / max(img_w, 1))
    h_norm = max(0.0, (fy2 - fy1) / max(img_h, 1))
    cx_norm = float(np.clip(0.5 * (fx1 + fx2) / max(img_w, 1), 0.0, 1.0))
    cy_norm = float(np.clip(0.5 * (fy1 + fy2) / max(img_h, 1), 0.0, 1.0))
    return DetectionItem(
        index=index,
        label=label,
        label_zh=label_zh or COCO_ZH_LABELS.get(label, label),
        class_id=class_id,
        confidence=round(float(np.clip(confidence, 0.0, 1.0)), 4),
        bbox_norm=(
            round(fx1 / max(img_w, 1), 4),
            round(fy1 / max(img_h, 1), 4),
            round(fx2 / max(img_w, 1), 4),
            round(fy2 / max(img_h, 1), 4),
        ),
        bbox_px=(int(round(fx1)), int(round(fy1)), int(round(fx2)), int(round(fy2))),
        center_norm=(round(cx_norm, 4), round(cy_norm, 4)),
        size_norm=(round(w_norm, 4), round(h_norm, 4)),
        area_ratio=round(w_norm * h_norm, 5),
        detector=detector,
        landmarks_norm=list(landmarks_norm or []),
        extra=dict(extra or {}),
    )


class YoloV8Detector:
    """YOLOv8n single-frame detector on RKNN NPU or ONNX Runtime CPU (zero ultralytics dep)."""

    def __init__(
        self,
        models_dir: Path,
        *,
        conf_thresh: float = 0.30,
        iou_thresh: float = 0.45,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self._lock = threading.Lock()
        self._loaded = False
        self._mode: str = "unavailable"  # rknn | onnx | unavailable
        self.active_backend: str = "unavailable"
        self._rknn: Any = None
        self._ort: Any = None
        self._input_size: int = 320

    def _ensure_loaded(self) -> bool:
        with self._lock:
            if self._loaded:
                return self._mode in ("rknn", "onnx")
            self._loaded = True
            yolo_dir = self.models_dir / "yolo"
            rknn_candidates = sorted(yolo_dir.glob("*.rknn")) if yolo_dir.is_dir() else []
            onnx_candidates = sorted(yolo_dir.glob("*.onnx")) if yolo_dir.is_dir() else []

            if rknn_candidates:
                rknn_path = rknn_candidates[0]
                try:
                    from rknnlite.api import RKNNLite

                    rknn = RKNNLite(verbose=False)
                    restore_std_logging()
                    assert rknn.load_rknn(str(rknn_path)) == 0
                    assert rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO) == 0
                    restore_std_logging()
                    self._rknn = rknn
                    self._input_size = (
                        320 if "320" in rknn_path.name else (480 if "480" in rknn_path.name else 640)
                    )
                    self._mode = "rknn"
                    self.active_backend = f"RKNN NPU ({rknn_path.name})"
                    logger.info("YoloV8Detector loaded RKNN %s (input=%d)", rknn_path, self._input_size)
                    return True
                except Exception as exc:
                    restore_std_logging()
                    logger.warning("YOLO RKNN load failed, trying ONNX: %s", exc)

            if onnx_candidates:
                onnx_path = onnx_candidates[0]
                try:
                    import onnxruntime as ort

                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 2
                    sess = ort.InferenceSession(
                        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
                    )
                    shape = sess.get_inputs()[0].shape
                    if len(shape) == 4 and isinstance(shape[2], int):
                        self._input_size = int(shape[2])
                    self._ort = sess
                    self._mode = "onnx"
                    self.active_backend = f"ONNX CPU ({onnx_path.name})"
                    logger.info("YoloV8Detector loaded ONNX %s (input=%d)", onnx_path, self._input_size)
                    return True
                except Exception as exc:
                    logger.warning("YOLO ONNX load failed: %s", exc)

            self._mode = "unavailable"
            self.active_backend = "unavailable"
            return False

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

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

    @staticmethod
    def letterbox(img_bgr: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
        h, w = img_bgr.shape[:2]
        scale = min(size / max(w, 1), size / max(h, 1))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        dw = (size - nw) // 2
        dh = (size - nh) // 2
        canvas[dh : dh + nh, dw : dw + nw] = resized
        return canvas, scale, dw, dh

    @staticmethod
    def decode_yolov8_single_tensor(
        out: np.ndarray,
        scale: float,
        dw: int,
        dh: int,
        orig_w: int,
        orig_h: int,
        *,
        conf_thresh: float = 0.30,
        iou_thresh: float = 0.45,
    ) -> np.ndarray:
        """Decode standard Ultralytics YOLOv8 output `(1, 4+C, N)` or `(1, N, 4+C)` -> `(M, 6)`."""
        arr = out[0]
        expected_cols = 4 + len(COCO_NAMES)
        if arr.ndim == 2 and (
            (arr.shape[0] == expected_cols and arr.shape[1] != expected_cols)
            or (arr.shape[0] < arr.shape[1] and arr.shape[1] != expected_cols)
        ):
            arr = arr.T
        if arr.ndim != 2 or arr.shape[1] < 6:
            return np.zeros((0, 6), dtype=np.float64)

        cls_scores = arr[:, 4:]
        class_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(arr)), class_ids]
        mask = scores >= conf_thresh
        if not np.any(mask):
            return np.zeros((0, 6), dtype=np.float64)

        boxes_xywh = arr[mask, :4]
        scores = scores[mask]
        class_ids = class_ids[mask]

        cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = np.clip((cx - bw * 0.5 - dw) / scale, 0.0, orig_w)
        y1 = np.clip((cy - bh * 0.5 - dh) / scale, 0.0, orig_h)
        x2 = np.clip((cx + bw * 0.5 - dw) / scale, 0.0, orig_w)
        y2 = np.clip((cy + bh * 0.5 - dh) / scale, 0.0, orig_h)
        boxes = np.stack([x1, y1, x2, y2], axis=1)

        keep = _nms(boxes, scores, iou_thresh)
        if not keep:
            return np.zeros((0, 6), dtype=np.float64)
        return np.column_stack([boxes[keep], scores[keep], class_ids[keep]]).astype(np.float64)

    def detect(
        self,
        frame_bgr: np.ndarray,
        *,
        conf_thresh: float | None = None,
        allowed_classes: set[str] | None = None,
    ) -> tuple[list[DetectionItem], float]:
        t0 = time.perf_counter()
        if not self._ensure_loaded():
            return [], 0.0

        use_conf = self.conf_thresh if conf_thresh is None else float(conf_thresh)
        orig_h, orig_w = frame_bgr.shape[:2]
        padded_bgr, scale, dw, dh = self.letterbox(frame_bgr, self._input_size)
        padded_rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)

        with self._lock:
            if self._mode == "rknn":
                inp = np.expand_dims(padded_rgb, axis=0)
                outs = self._rknn.inference(inputs=[inp], data_format="nhwc")
                raw = np.asarray(outs[0], dtype=np.float32)
            elif self._mode == "onnx":
                inp = (np.transpose(padded_rgb.astype(np.float32), (2, 0, 1)) / 255.0)[None, ...]
                in_name = self._ort.get_inputs()[0].name
                outs = self._ort.run(None, {in_name: inp})
                raw = np.asarray(outs[0], dtype=np.float32)
            else:
                return [], 0.0

        dets = self.decode_yolov8_single_tensor(
            raw,
            scale,
            dw,
            dh,
            orig_w,
            orig_h,
            conf_thresh=use_conf,
            iou_thresh=self.iou_thresh,
        )
        items: list[DetectionItem] = []
        for row in dets:
            x1, y1, x2, y2, score, cid_f = [float(v) for v in row]
            cid = int(cid_f)
            cname = COCO_NAMES[cid] if 0 <= cid < len(COCO_NAMES) else f"cls{cid}"
            if allowed_classes and cname not in allowed_classes:
                continue
            if (x2 - x1) < 4.0 or (y2 - y1) < 4.0:
                continue
            items.append(
                _build_detection_item(
                    index=len(items),
                    label=cname,
                    label_zh=COCO_ZH_LABELS.get(cname, cname),
                    class_id=cid,
                    confidence=score,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    img_w=orig_w,
                    img_h=orig_h,
                    detector="yolo",
                )
            )
        ms = (time.perf_counter() - t0) * 1000.0
        return items, ms


class YuNetFaceDetector:
    """Lightweight offline face detector using OpenCV `cv2.FaceDetectorYN` (~230KB ONNX)."""

    def __init__(self, models_dir: Path, *, conf_thresh: float = 0.65) -> None:
        self.models_dir = Path(models_dir)
        self.conf_thresh = float(conf_thresh)
        self._lock = threading.Lock()
        self._loaded = False
        self._detector: Any = None
        self._model_path: Path | None = None
        self._last_size: tuple[int, int] = (0, 0)
        self.active_backend: str = "unavailable"

    def _find_model_path(self) -> Path | None:
        face_dir = self.models_dir / "face"
        if not face_dir.is_dir():
            return None
        for pattern in ("*yunet*.onnx", "*.onnx"):
            cands = sorted(face_dir.glob(pattern))
            if cands:
                return cands[0]
        return None

    def _ensure_loaded(self) -> bool:
        with self._lock:
            if self._loaded:
                return self._detector is not None
            self._loaded = True
            model_path = self._find_model_path()
            create_fn = getattr(cv2, "FaceDetectorYN_create", None)
            if model_path is None or create_fn is None:
                self.active_backend = "unavailable"
                return False
            try:
                self._detector = create_fn(
                    str(model_path),
                    "",
                    (320, 320),
                    float(self.conf_thresh),
                    0.3,
                    5000,
                )
                self._model_path = model_path
                self._last_size = (320, 320)
                self.active_backend = f"OpenCV YuNet ({model_path.name})"
                logger.info("YuNetFaceDetector loaded %s", model_path)
                return True
            except Exception as exc:
                logger.warning("YuNetFaceDetector init failed (%s): %s", model_path, exc)
                self._detector = None
                self.active_backend = "unavailable"
                return False

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    def detect(
        self, frame_bgr: np.ndarray, *, conf_thresh: float | None = None
    ) -> tuple[list[DetectionItem], float]:
        t0 = time.perf_counter()
        if not self._ensure_loaded():
            return [], 0.0
        img_h, img_w = frame_bgr.shape[:2]
        use_conf = self.conf_thresh if conf_thresh is None else float(conf_thresh)

        with self._lock:
            if self._detector is None:
                return [], 0.0
            if self._last_size != (img_w, img_h):
                self._detector.setInputSize((img_w, img_h))
                self._last_size = (img_w, img_h)
            if hasattr(self._detector, "setScoreThreshold"):
                self._detector.setScoreThreshold(use_conf)
            _, faces = self._detector.detect(frame_bgr)

        items: list[DetectionItem] = []
        if faces is not None and len(faces) > 0:
            for row in faces:
                x, y, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                score = float(row[-1])
                if score < use_conf or w < 6.0 or h < 6.0:
                    continue
                landmarks: list[tuple[float, float]] = []
                if len(row) >= 15:
                    for k in range(5):
                        lx = float(np.clip(row[4 + 2 * k] / max(img_w, 1), 0.0, 1.0))
                        ly = float(np.clip(row[5 + 2 * k] / max(img_h, 1), 0.0, 1.0))
                        landmarks.append((round(lx, 4), round(ly, 4)))
                items.append(
                    _build_detection_item(
                        index=len(items),
                        label="face",
                        label_zh="人脸",
                        class_id=0,
                        confidence=score,
                        x1=x,
                        y1=y,
                        x2=x + w,
                        y2=y + h,
                        img_w=img_w,
                        img_h=img_h,
                        detector="yunet_face",
                        landmarks_norm=landmarks,
                    )
                )
        ms = (time.perf_counter() - t0) * 1000.0
        return items, ms


def _derive_head_boxes_from_persons(
    persons: list[DetectionItem], img_w: int, img_h: int
) -> list[DetectionItem]:
    """Conservative upper-head crop fallback when YuNet face model is not installed."""
    heads: list[DetectionItem] = []
    for p in persons:
        x1, y1, x2, y2 = p.bbox_px
        bw = max(x2 - x1, 1)
        bh = max(y2 - y1, 1)
        # Aspect-aware heuristic: close upper-body person has taller head ratio than full standing body
        head_ratio = 0.42 if (bh / max(bw, 1)) < 1.35 else 0.28
        hx1 = x1 + 0.18 * bw
        hx2 = x2 - 0.18 * bw
        hy1 = float(y1)
        hy2 = min(float(y2), y1 + head_ratio * bh)
        if (hx2 - hx1) < 8.0 or (hy2 - hy1) < 8.0:
            continue
        heads.append(
            _build_detection_item(
                index=len(heads),
                label="face",
                label_zh="人脸(头肩估计)",
                class_id=0,
                confidence=max(0.35, p.confidence * 0.85),
                x1=hx1,
                y1=hy1,
                x2=hx2,
                y2=hy2,
                img_w=img_w,
                img_h=img_h,
                detector="yolo_person_head",
                extra={"fallback_from": "person", "parent_bbox_norm": list(p.bbox_norm)},
            )
        )
    return heads


def rank_and_select_best(items: list[DetectionItem]) -> tuple[list[DetectionItem], DetectionItem | None]:
    """Sort detections by combined confidence, apparent size, and proximity to frame center."""
    if not items:
        return [], None

    def _priority(d: DetectionItem) -> float:
        dist_center = math.hypot(d.center_norm[0] - 0.5, d.center_norm[1] - 0.5)
        center_bonus = max(0.25, 1.0 - 0.65 * dist_center)
        size_bonus = math.sqrt(max(d.area_ratio, 1e-4))
        return d.confidence * (0.55 * center_bonus + 0.45 * min(1.0, size_bonus * 2.5))

    ordered = sorted(items, key=_priority, reverse=True)
    reindexed = [item.model_copy(update={"index": idx}) for idx, item in enumerate(ordered)]
    return reindexed, reindexed[0]


def draw_detections_overlay(
    frame_bgr: np.ndarray,
    detections: list[DetectionItem],
    *,
    best_index: int | None = 0,
) -> np.ndarray:
    """Render clean numbered bounding boxes on a copy of the frame for preview/debugging."""
    vis = frame_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = det.bbox_px
        is_best = best_index is not None and det.index == best_index
        color = (60, 230, 110) if is_best else (240, 195, 55)
        thickness = 3 if is_best else 2
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        tag = f"[{det.index}] {det.label} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(th + 8, y1 - 6)
        cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 10, ty + 2), color, -1)
        cv2.putText(
            vis,
            tag,
            (x1 + 5, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 20, 22),
            1,
            cv2.LINE_AA,
        )
    return vis


class UnifiedObjectDetector:
    """3-tier reusable visual detector: YuNet (face) + YOLOv8n (COCO 80) + VLM (open-vocab)."""

    def __init__(
        self,
        models_dir: Path,
        *,
        yolo_conf_thresh: float = 0.30,
        yolo_iou_thresh: float = 0.45,
        face_conf_thresh: float = 0.65,
        vlm_grounder: VlmGrounder | None = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.yolo = YoloV8Detector(
            self.models_dir,
            conf_thresh=yolo_conf_thresh,
            iou_thresh=yolo_iou_thresh,
        )
        self.face = YuNetFaceDetector(
            self.models_dir,
            conf_thresh=face_conf_thresh,
        )
        self._vlm_grounder = vlm_grounder
        self._cache_lock = threading.Lock()
        self._cached_frame_bgr: np.ndarray | None = None
        self._cached_meta: dict[str, Any] = {}
        self._cached_boxes: list[tuple[float, float, float, float]] = []
        self._cached_at: float = 0.0

    def cache_detection_frame(
        self,
        frame_bgr: np.ndarray,
        meta: dict[str, Any],
        response: DetectionResponse,
    ) -> None:
        """Cache the latest detection frame so `track_visual_target(bbox=...)` can initialize
        NanoTrack's exemplar template & HSV signature from the EXACT frame that produced `bbox`,
        eliminating background contamination caused by 1-4s LLM roundtrip latency.
        """
        boxes = [d.bbox_norm for d in response.detections]
        if response.best_match is not None and response.best_match.bbox_norm not in boxes:
            boxes.insert(0, response.best_match.bbox_norm)
        with self._cache_lock:
            self._cached_frame_bgr = frame_bgr.copy()
            self._cached_meta = dict(meta)
            self._cached_boxes = boxes
            self._cached_at = time.monotonic()

    def get_cached_detection_for_bbox(
        self,
        bbox_norm: tuple[float, float, float, float],
        *,
        max_age_sec: float = 10.0,
        tol: float = 0.03,
    ) -> tuple[np.ndarray, dict[str, Any], float] | None:
        """Return `(frame_bgr, meta, age_sec)` if a recent `vision_detect` call produced `bbox_norm`."""
        with self._cache_lock:
            if self._cached_frame_bgr is None or self._cached_at <= 0.0:
                return None
            age = time.monotonic() - self._cached_at
            if age > max_age_sec:
                return None
            matched = any(
                max(abs(a - b) for a, b in zip(bbox_norm, cbox, strict=True)) <= tol
                for cbox in self._cached_boxes
            )
            if not matched:
                return None
            return self._cached_frame_bgr.copy(), dict(self._cached_meta), age

    def supports_fast_local_query(self, query: str, detector: str = "auto") -> bool:
        """Return True if `(query, detector)` can be refreshed locally without slow remote VLM calls."""
        mode = (detector or "auto").strip().lower()
        q = (query or "").strip()
        if mode == "vlm":
            return False
        if mode == "face":
            return self.face.available or self.yolo.available
        if mode == "yolo":
            return self.yolo.available
        if is_face_query(q):
            return self.face.available or self.yolo.available
        if q and match_coco_classes(q):
            return self.yolo.available
        return False

    def set_vlm_grounder(self, grounder: VlmGrounder | None) -> None:
        self._vlm_grounder = grounder

    def close(self) -> None:
        self.yolo.close()

    def status_summary(self) -> dict[str, Any]:
        return {
            "models_dir": str(self.models_dir),
            "yolo_available": self.yolo.available,
            "yolo_backend": self.yolo.active_backend,
            "face_available": self.face.available,
            "face_backend": self.face.active_backend,
            "vlm_grounder_configured": self._vlm_grounder is not None,
        }

    def detect_sync(
        self,
        frame_bgr: np.ndarray,
        *,
        query: str = "",
        detector: str = "auto",
        conf_thresh: float | None = None,
        max_results: int = 10,
    ) -> DetectionResponse:
        """Synchronous offline detection (Tier 1 YuNet + Tier 2 YOLOv8n), safe in worker threads."""
        img_h, img_w = frame_bgr.shape[:2]
        q_clean = query.strip()
        mode = detector.strip().lower() or "auto"
        warnings: list[str] = []

        # Face detection branch
        if mode == "face" or (mode == "auto" and is_face_query(q_clean)):
            if self.face.available:
                items, ms = self.face.detect(frame_bgr, conf_thresh=conf_thresh)
                ranked, best = rank_and_select_best(items)
                ranked = ranked[:max_results]
                if ranked:
                    return DetectionResponse(
                        ok=True,
                        query=q_clean,
                        detector_requested=mode,
                        detector_used="yunet_face",
                        backend_active=self.face.active_backend,
                        fallback_used=False,
                        image_width=img_w,
                        image_height=img_h,
                        inference_ms=round(ms, 2),
                        detections=ranked,
                        best_match=best,
                        message=f"检测到 {len(ranked)} 张人脸（YuNet）。",
                    )
            else:
                warnings.append(
                    "未检测到 YuNet 人脸模型（data/models/face/face_detection_yunet_2023mar.onnx），已尝试降级方案。"
                )

            # Fallback: YOLOv8 person upper-head estimation
            if self.yolo.available:
                persons, y_ms = self.yolo.detect(
                    frame_bgr, conf_thresh=conf_thresh, allowed_classes={"person"}
                )
                heads = _derive_head_boxes_from_persons(persons, img_w, img_h)
                ranked, best = rank_and_select_best(heads)
                ranked = ranked[:max_results]
                if ranked:
                    warnings.append("使用 YOLOv8n person 头肩裁剪作为人脸框回退估计。")
                    return DetectionResponse(
                        ok=True,
                        query=q_clean,
                        detector_requested=mode,
                        detector_used="yolo_person_head",
                        backend_active=self.yolo.active_backend,
                        fallback_used=True,
                        image_width=img_w,
                        image_height=img_h,
                        inference_ms=round(y_ms, 2),
                        detections=ranked,
                        best_match=best,
                        message=f"通过人像头肩估计定位到 {len(ranked)} 个目标区域。",
                        warnings=warnings,
                    )

            return DetectionResponse(
                ok=True,
                query=q_clean,
                detector_requested=mode,
                detector_used="yunet_face" if self.face.available else "unavailable",
                backend_active=self.face.active_backend if self.face.available else self.yolo.active_backend,
                fallback_used=not self.face.available,
                image_width=img_w,
                image_height=img_h,
                inference_ms=0.0,
                detections=[],
                best_match=None,
                message="当前画面未检测到人脸。",
                warnings=warnings,
            )

        # YOLO COCO detection branch
        matched_classes = match_coco_classes(q_clean) if q_clean else set()
        if not self.yolo.available:
            warnings.append(
                "未检测到 YOLOv8n 模型文件（data/models/yolo/yolov8n_320.onnx 或 .rknn），"
                "可运行 scripts/sync_vision_models.py 导入。"
            )
            return DetectionResponse(
                ok=True,
                query=q_clean,
                detector_requested=mode,
                detector_used="unavailable",
                backend_active="unavailable",
                fallback_used=True,
                image_width=img_w,
                image_height=img_h,
                inference_ms=0.0,
                detections=[],
                best_match=None,
                message="本地 YOLO 检测模型未就绪。",
                warnings=warnings,
            )

        items, ms = self.yolo.detect(
            frame_bgr,
            conf_thresh=conf_thresh,
            allowed_classes=matched_classes if matched_classes else None,
        )
        ranked, best = rank_and_select_best(items)
        ranked = ranked[:max_results]
        if q_clean and not matched_classes and mode == "yolo":
            warnings.append(
                f"查询 '{q_clean}' 未命中标准 COCO 80 类，已返回画面中全部 YOLO 候选目标。"
            )
        return DetectionResponse(
            ok=True,
            query=q_clean,
            detector_requested=mode,
            detector_used="yolo",
            backend_active=self.yolo.active_backend,
            fallback_used=False,
            image_width=img_w,
            image_height=img_h,
            inference_ms=round(ms, 2),
            detections=ranked,
            best_match=best,
            message=(
                f"检测到 {len(ranked)} 个目标（最佳：{best.label_zh}/{best.label}，置信度 {best.confidence:.2f}）。"
                if best is not None
                else f"当前画面未检测到目标{('「' + q_clean + '」') if q_clean else ''}。"
            ),
            warnings=warnings,
        )

    async def detect_async(
        self,
        frame_bgr: np.ndarray,
        *,
        query: str = "",
        detector: str = "auto",
        conf_thresh: float | None = None,
        max_results: int = 10,
    ) -> DetectionResponse:
        """Full 3-tier async detection (YuNet + YOLOv8n + VLM open-vocabulary grounding fallback)."""
        img_h, img_w = frame_bgr.shape[:2]
        q_clean = query.strip()
        mode = detector.strip().lower() or "auto"

        # Explicit VLM grounding request
        if mode == "vlm":
            vlm_res = await self._run_vlm_grounding(frame_bgr, q_clean or "画面中最主要的目标物体")
            if vlm_res is not None:
                return vlm_res
            return DetectionResponse(
                ok=True,
                query=q_clean,
                detector_requested=mode,
                detector_used="vlm_unavailable",
                backend_active="unavailable",
                fallback_used=True,
                image_width=img_w,
                image_height=img_h,
                message="未配置可用的多模态 VLM 视觉模型，无法执行开放词表框选。",
                warnings=["可在「模型配置」中启用支持视觉的 VLM，或使用 camera_capture 由多模态 Agent 自行看图定框。"],
            )

        # Decide whether query is non-COCO open-vocabulary or fine-grained descriptive
        face_q = is_face_query(q_clean)
        coco_classes = match_coco_classes(q_clean) if (q_clean and not face_q) else set()
        needs_vlm_first = (
            mode == "auto"
            and bool(q_clean)
            and not face_q
            and not coco_classes
            and self._vlm_grounder is not None
        )

        if needs_vlm_first:
            vlm_res = await self._run_vlm_grounding(frame_bgr, q_clean)
            if vlm_res is not None and vlm_res.best_match is not None:
                return vlm_res

        # Run fast local Tier 1 / Tier 2 in thread pool
        local_res = await asyncio.to_thread(
            self.detect_sync,
            frame_bgr,
            query=q_clean,
            detector=mode,
            conf_thresh=conf_thresh,
            max_results=max_results,
        )

        # If auto mode found multiple COCO matches for a descriptive query (e.g. "左边红色的水杯"),
        # or found zero matches when a real VLM is available, let VLM ground/disambiguate.
        should_vlm_assist = (
            mode == "auto"
            and bool(q_clean)
            and self._vlm_grounder is not None
            and (
                local_res.best_match is None
                or (len(local_res.detections) > 1 and has_fine_grained_attributes(q_clean))
            )
        )
        if should_vlm_assist:
            vlm_res = await self._run_vlm_grounding(frame_bgr, q_clean)
            if vlm_res is not None and vlm_res.best_match is not None:
                return vlm_res

        return local_res

    async def _run_vlm_grounding(self, frame_bgr: np.ndarray, query: str) -> DetectionResponse | None:
        if self._vlm_grounder is None:
            return None
        img_h, img_w = frame_bgr.shape[:2]
        t0 = time.perf_counter()
        try:
            payload = await self._vlm_grounder(frame_bgr, query)
        except Exception as exc:
            logger.warning("VLM grounding callback failed for %r: %s", query, exc)
            return None
        ms = (time.perf_counter() - t0) * 1000.0
        if not isinstance(payload, dict):
            return None
        model_name = str(payload.get("model_name") or "vlm")
        if not payload.get("found"):
            return DetectionResponse(
                ok=True,
                query=query,
                detector_requested="vlm",
                detector_used="vlm_grounding",
                backend_active=model_name,
                image_width=img_w,
                image_height=img_h,
                inference_ms=round(ms, 2),
                detections=[],
                best_match=None,
                message=f"VLM 未在画面中找到「{query}」。",
            )
        raw_box = payload.get("bbox_norm")
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            return None
        try:
            nx1, ny1, nx2, ny2 = [float(v) for v in raw_box]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (nx1, ny1, nx2, ny2)):
            return None
        # Normalize 0..1000 scale automatically if VLM returned thousandths
        if max(nx1, ny1, nx2, ny2) > 1.5 and max(nx1, ny1, nx2, ny2) <= 1000.0:
            nx1, ny1, nx2, ny2 = nx1 / 1000.0, ny1 / 1000.0, nx2 / 1000.0, ny2 / 1000.0
        nx1 = float(np.clip(nx1, 0.0, 1.0))
        ny1 = float(np.clip(ny1, 0.0, 1.0))
        nx2 = float(np.clip(nx2, 0.0, 1.0))
        ny2 = float(np.clip(ny2, 0.0, 1.0))
        if (nx2 - nx1) < 0.015 or (ny2 - ny1) < 0.015:
            return None
        label = str(payload.get("label") or query).strip() or query
        conf = float(payload.get("confidence", 0.80))
        item = _build_detection_item(
            index=0,
            label=label,
            label_zh=label,
            class_id=None,
            confidence=conf,
            x1=nx1 * img_w,
            y1=ny1 * img_h,
            x2=nx2 * img_w,
            y2=ny2 * img_h,
            img_w=img_w,
            img_h=img_h,
            detector="vlm_grounding",
            extra={"vlm_model": model_name},
        )
        return DetectionResponse(
            ok=True,
            query=query,
            detector_requested="vlm",
            detector_used="vlm_grounding",
            backend_active=model_name,
            image_width=img_w,
            image_height=img_h,
            inference_ms=round(ms, 2),
            detections=[item],
            best_match=item,
            message=f"通过多模态 VLM 定位到「{label}」。",
        )

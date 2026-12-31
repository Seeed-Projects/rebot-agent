from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime

MAX_SAVED_CAPTURES = 20
_MAX_CAPTURE_META_ENTRIES = 128
_CAPTURE_PRUNE_LOCK = threading.Lock()
_CAPTURE_META_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()


def record_capture_metadata(path: Path, meta: dict[str, Any]) -> None:
    """Record thread-safe capture metadata (e.g. camera_id, mount_mode, arm ee_pose) for a saved snapshot."""
    key = str(path.resolve())
    with _CAPTURE_PRUNE_LOCK:
        _CAPTURE_META_CACHE[key] = dict(meta)
        _CAPTURE_META_CACHE.move_to_end(key)
        while len(_CAPTURE_META_CACHE) > _MAX_CAPTURE_META_ENTRIES:
            _CAPTURE_META_CACHE.popitem(last=False)


def get_capture_metadata(rt: RobotRuntime, image_path: str) -> dict[str, Any] | None:
    """Look up recorded capture metadata for a snapshot strictly confined inside captures_dir."""
    captures_dir = resolve_captures_dir(rt).resolve()
    raw = image_path.strip()
    if not raw:
        return None
    candidate = Path(raw)
    if not candidate.is_absolute():
        by_name = (captures_dir / candidate.name).resolve() if candidate.parent == Path(".") else None
        if by_name is not None and by_name.is_file():
            target = by_name
        else:
            target = (rt.root_dir / candidate).resolve()
    else:
        target = candidate.resolve()
    if not target.is_relative_to(captures_dir):
        return None
    with _CAPTURE_PRUNE_LOCK:
        entry = _CAPTURE_META_CACHE.get(str(target))
        return dict(entry) if entry is not None else None


def _prune_oldest_captures(
    captures_dir: Path,
    pattern: str,
    *,
    keep: int = MAX_SAVED_CAPTURES,
    exclude: Path | None = None,
) -> None:
    """Prune oldest capture files safely under concurrent tool calls (TOCTOU-safe)."""
    with _CAPTURE_PRUNE_LOCK:
        entries: list[tuple[float, Path]] = []
        for path in captures_dir.glob(pattern):
            if exclude is not None and path == exclude:
                continue
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            entries.append((mtime, path))
        entries.sort(key=lambda item: item[0], reverse=True)
        max_others = max(0, keep - (1 if exclude is not None else 0))
        for _, stale in entries[max_others:]:
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass


def resolve_captures_dir(rt: RobotRuntime) -> Path:
    """Resolve isolated captures directory under the active runtime data_dir."""
    data_dir = Path(rt.config.system.data_dir)
    if not data_dir.is_absolute():
        data_dir = rt.root_dir / data_dir
    captures_dir = data_dir / "captures"
    captures_dir.mkdir(parents=True, exist_ok=True)
    return captures_dir


def _save_snapshot_jpeg(captures_dir: Path, jpeg_bytes: bytes) -> tuple[Path, str]:
    ts = time.strftime("%Y%m%d_%H%M%S")
    fname = f"cam_{ts}_{uuid.uuid4().hex[:6]}.jpg"
    out_path = captures_dir / fname
    out_path.write_bytes(jpeg_bytes)
    _prune_oldest_captures(captures_dir, "cam_*.jpg", exclude=out_path)
    return out_path, fname


def _encode_mcp_preview_jpeg(vis_bgr: np.ndarray, *, max_width: int = 960, quality: int = 80) -> bytes | None:
    """Encode a compact aspect-preserving JPEG suitable for MCP ImageContent attachments."""
    h, w = vis_bgr.shape[:2]
    img = vis_bgr
    if w > max_width > 0:
        scale = max_width / float(w)
        img = cv2.resize(vis_bgr, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok_enc, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok_enc else None


def _save_label_map_png(captures_dir: Path, png_bytes: bytes) -> tuple[Path, str]:
    ts = time.strftime("%Y%m%d_%H%M%S")
    fname = f"seg_mask_{ts}_{uuid.uuid4().hex[:6]}.png"
    out_path = captures_dir / fname
    out_path.write_bytes(png_bytes)
    _prune_oldest_captures(captures_dir, "seg_mask_*.png", exclude=out_path)
    return out_path, fname


def _load_capture_frame(rt: RobotRuntime, image_path: str) -> tuple[np.ndarray | None, str, str]:
    """Load an image file strictly confined to the runtime's isolated captures directory."""
    captures_dir = resolve_captures_dir(rt).resolve()
    raw = image_path.strip()
    candidate = Path(raw)
    if not candidate.is_absolute():
        by_name = (captures_dir / candidate.name).resolve() if candidate.parent == Path(".") else None
        if by_name is not None and by_name.is_file():
            target = by_name
        else:
            target = (rt.root_dir / candidate).resolve()
    else:
        target = candidate.resolve()

    if not target.is_relative_to(captures_dir):
        return None, "", f"安全限制：image_path 仅允许读取 captures 目录内文件（收到 {image_path}）。"
    if not target.is_file():
        return None, "", f"未找到指定快照文件：{image_path}。"
    frame = cv2.imread(str(target), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        return None, "", f"无法解码快照图像：{image_path}。"
    return frame, f"capture:{target.name}", ""

#!/usr/bin/env python3
"""Sync vision & tracking model weights (NanoTrack, YOLOv8n-320, YuNet, FastSAM-s) into data/models/.

Usage examples:
    uv run python scripts/sync_vision_models.py --from-camera-holder /data/rebot_ws/camera_holder/models --download-yunet --download-fastsam --check
    uv run python scripts/sync_vision_models.py --download-fastsam
    uv run python scripts/sync_vision_models.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import shutil
import sys
import urllib.request
from pathlib import Path

from rebot_agent.manipulation.student6d.downloader import (
    DEFAULT_MODEL_REPO,
    DEFAULT_RELEASE_TAG,
    ensure_student6d_assets,
)
from rebot_agent.manipulation.student6d.policy import resolve_inference_backend

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URLS = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
)

FASTSAM_FILENAME = "fastsam_s.onnx"
FASTSAM_URLS = (
    "https://huggingface.co/anakhiu/fastsam-onnx/resolve/main/fastsam_s.onnx",
    "https://hf-mirror.com/anakhiu/fastsam-onnx/resolve/main/fastsam_s.onnx",
)

EXPECTED_GROUPS: dict[str, list[str]] = {
    "nanotrack": [
        "nanotrack_backbone_sim.onnx",
        "nanotrack_head_sim.onnx",
        "backbone_z_127.onnx",
        "backbone_x_255.onnx",
        "head.onnx",
        "backbone_z_127.rknn",
        "backbone_x_255.rknn",
        "head.rknn",
    ],
    "yolo": [
        "yolov8n_320.onnx",
        "yolov8n_320.rknn",
    ],
    "face": [
        YUNET_FILENAME,
    ],
    "fastsam": [
        FASTSAM_FILENAME,
        "fastsam_s.rknn",
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_from_camera_holder(src_root: Path, dst_root: Path, *, overwrite: bool = False) -> list[str]:
    copied: list[str] = []
    if not src_root.is_dir():
        raise FileNotFoundError(f"Source models directory not found: {src_root}")
    for subdir in ("nanotrack", "yolo", "face", "fastsam"):
        src_sub = src_root / subdir
        if not src_sub.is_dir():
            continue
        dst_sub = dst_root / subdir
        dst_sub.mkdir(parents=True, exist_ok=True)
        for item in sorted(src_sub.iterdir()):
            if not item.is_file() or item.suffix.lower() not in (".onnx", ".rknn"):
                continue
            target = dst_sub / item.name
            if target.exists() and not overwrite and target.stat().st_size == item.stat().st_size:
                continue
            shutil.copy2(item, target)
            copied.append(str(target.relative_to(dst_root)))
    return copied


def download_yunet(dst_root: Path, *, overwrite: bool = False, timeout_sec: float = 20.0) -> Path:
    face_dir = dst_root / "face"
    face_dir.mkdir(parents=True, exist_ok=True)
    out_path = face_dir / YUNET_FILENAME
    if out_path.exists() and not overwrite and out_path.stat().st_size > 100_000:
        return out_path

    last_err: Exception | None = None
    tmp_path = out_path.with_suffix(".onnx.tmp")
    for url in YUNET_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "rebot-agent-model-sync/1.0"})
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = resp.read()
            if len(data) < 100_000:
                raise RuntimeError(f"Downloaded YuNet payload too small ({len(data)} bytes) from {url}")
            tmp_path.write_bytes(data)
            tmp_path.replace(out_path)
            return out_path
        except Exception as exc:
            last_err = exc
            tmp_path.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {YUNET_FILENAME}: {last_err}")


def download_fastsam(dst_root: Path, *, overwrite: bool = False, timeout_sec: float = 120.0) -> Path:
    fs_dir = dst_root / "fastsam"
    fs_dir.mkdir(parents=True, exist_ok=True)
    out_path = fs_dir / FASTSAM_FILENAME
    if out_path.exists() and not overwrite and out_path.stat().st_size > 1_000_000:
        return out_path

    last_err: Exception | None = None
    tmp_path = out_path.with_suffix(".onnx.tmp")
    for url in FASTSAM_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "rebot-agent-model-sync/1.0"})
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp, tmp_path.open("wb") as fh:
                shutil.copyfileobj(resp, fh, length=1024 * 256)
            if tmp_path.stat().st_size < 1_000_000:
                raise RuntimeError(
                    f"Downloaded FastSAM payload too small ({tmp_path.stat().st_size} bytes) from {url}"
                )
            tmp_path.replace(out_path)
            return out_path
        except Exception as exc:
            last_err = exc
            tmp_path.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {FASTSAM_FILENAME}: {last_err}")


def print_status(dst_root: Path) -> int:
    arch = platform.machine()
    print(f"Vision models directory: {dst_root} (platform={arch})")
    missing_core = 0
    for group, files in EXPECTED_GROUPS.items():
        gdir = dst_root / group
        print(f"\n[{group}] ({gdir})")
        found_any = False
        for fname in files:
            fp = gdir / fname
            if fp.is_file():
                found_any = True
                size_kb = fp.stat().st_size / 1024.0
                print(f"  [OK]   {fname:<34s} {size_kb:8.1f} KB  sha256={sha256_file(fp)[:12]}")
            else:
                print(f"  [MISS] {fname}")
        if not found_any:
            missing_core += 1
    print()
    return missing_core


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync NanoTrack, YOLOv8n, and YuNet weights into data/models/")
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/models"),
        help="Destination models directory (default: data/models)",
    )
    parser.add_argument(
        "--from-camera-holder",
        type=Path,
        default=None,
        help="Copy .onnx/.rknn weights from camera_holder/models directory",
    )
    parser.add_argument(
        "--download-yunet",
        action="store_true",
        help="Download OpenCV Zoo face_detection_yunet_2023mar.onnx (~230KB)",
    )
    parser.add_argument(
        "--download-fastsam",
        action="store_true",
        help="Download FastSAM-s ONNX model fastsam_s.onnx (~46MB)",
    )
    parser.add_argument("--download-student6d", action="store_true",
                        help="Download Student6D grasp policy and tracker from GitHub Release")
    parser.add_argument("--student6d-backend", choices=("auto", "rknn", "onnx"), default="auto")
    parser.add_argument("--student6d-tracker", choices=("fastsam", "mobilesam", "none"), default="fastsam")
    parser.add_argument("--student6d-repo", default=DEFAULT_MODEL_REPO)
    parser.add_argument("--student6d-tag", default=DEFAULT_RELEASE_TAG)
    parser.add_argument("--mirror", default="", help="Optional mirror base URL or template containing {url}")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing model files")
    parser.add_argument("--check", action="store_true", help="Read-only check and print model readiness summary")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    dst = args.dest.resolve()
    dst.mkdir(parents=True, exist_ok=True)

    # Zero-arg default: auto-sync from sibling ../camera_holder/models (if present) + bundled NanoTrack + download YuNet.
    auto_default = (
        (args.from_camera_holder is None)
        and (not args.download_yunet)
        and (not args.download_fastsam)
        and (not args.download_student6d)
        and (not args.check)
    )
    src_camera_holder = args.from_camera_holder
    if auto_default and src_camera_holder is None:
        sibling = (repo_root.parent / "camera_holder" / "models").resolve()
        if sibling.is_dir():
            src_camera_holder = sibling

    if src_camera_holder is not None:
        copied = copy_from_camera_holder(src_camera_holder.resolve(), dst, overwrite=args.overwrite)
        if copied:
            print(f"Copied {len(copied)} model file(s) from {src_camera_holder}: {copied}")
        else:
            print(f"All models from {src_camera_holder} are already up to date in {dst}.")

    if auto_default:
        bundled = repo_root / "src" / "rebot_agent" / "skills" / "builtin" / "tracking" / "assets"
        if bundled.is_dir():
            nt_dir = dst / "nanotrack"
            nt_dir.mkdir(parents=True, exist_ok=True)
            for fn in ("nanotrack_backbone_sim.onnx", "nanotrack_head_sim.onnx"):
                src_f = bundled / fn
                dst_f = nt_dir / fn
                if src_f.is_file() and (args.overwrite or not dst_f.exists()):
                    shutil.copy2(src_f, dst_f)

    if args.download_yunet or auto_default:
        try:
            ypath = download_yunet(dst, overwrite=args.overwrite)
            print(f"YuNet ready: {ypath} ({ypath.stat().st_size / 1024.0:.1f} KB)")
        except Exception as exc:
            print(f"WARNING: {exc}", file=sys.stderr)

    if args.download_fastsam:
        try:
            fpath = download_fastsam(dst, overwrite=args.overwrite)
            print(f"FastSAM ready: {fpath} ({fpath.stat().st_size / (1024.0 * 1024.0):.1f} MB)")
        except Exception as exc:
            print(f"WARNING: {exc}", file=sys.stderr)

    if args.download_student6d:
        try:
            runtime = resolve_inference_backend(args.student6d_backend)
            policy, tracker, downloaded = ensure_student6d_assets(
                models_root=dst, runtime=runtime, tracker_variant=args.student6d_tracker,
                repo=args.student6d_repo, tag=args.student6d_tag, mirror_base_url=args.mirror,
                overwrite=args.overwrite,
            )
            print(f"Student6D ({runtime}):", "downloaded " + ", ".join(downloaded) if downloaded else "cached")
            print(f"Policy ready: {policy}")
            if tracker:
                print(f"Tracker ready: {tracker}")
        except Exception as exc:
            print(f"Student6D sync failed: {exc}", file=sys.stderr)
            return 1

    missing_groups = print_status(dst)
    if missing_groups > 0 and args.check and not (
        args.from_camera_holder or args.download_yunet or args.download_fastsam or args.download_student6d
    ):
        print(
            "Hint: run `uv run python scripts/sync_vision_models.py --download-fastsam` (or pass "
            "`--from-camera-holder /path/to/camera_holder/models --download-yunet --download-fastsam`) to sync weights."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Verified Student6D release downloads and offline cache discovery."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tarfile
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import httpx

DEFAULT_MODEL_REPO = "mjq2020/reBot-arm"
DEFAULT_RELEASE_TAG = "models-v0.1.0"
DEFAULT_MODEL_VARIANT = "student6d_clutter"
DEFAULT_TRACKER_VARIANT = "fastsam"
CHECKSUMS_FILENAME = "SHA256SUMS.txt"
ASSET_RUNTIME_MAP: dict[str, str] = {"rknn": "rk3576", "onnx": "onnx"}
VALID_MODEL_VARIANTS = ("student6d_clutter",)
VALID_TRACKER_VARIANTS = ("fastsam", "mobilesam")
_CHUNK = 256 * 1024


class DownloadCancelledError(RuntimeError):
    pass


def _validate_repo_and_tag(repo: str, tag: str) -> None:
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or ".." in repo or "." in repo.split("/"):
        raise ValueError("Expected GitHub owner/name")
    if not re.fullmatch(r"[\w.+-]+", tag) or ".." in tag or tag == ".":
        raise ValueError("Invalid release tag")


def policy_archive_name(variant: str, runtime: str) -> str:
    if variant not in VALID_MODEL_VARIANTS or runtime not in ASSET_RUNTIME_MAP:
        raise ValueError(f"Unsupported policy: {variant}/{runtime}")
    return f"{variant}-{ASSET_RUNTIME_MAP[runtime]}.tar.gz"


def tracker_archive_name(variant: str, runtime: str) -> str:
    if variant not in VALID_TRACKER_VARIANTS or runtime not in ASSET_RUNTIME_MAP:
        raise ValueError(f"Unsupported tracker: {variant}/{runtime}")
    return f"tracker-{variant}-{ASSET_RUNTIME_MAP[runtime]}.tar.gz"


def default_policy_dir(
    models_root: Path, *, tag: str = DEFAULT_RELEASE_TAG, variant: str = DEFAULT_MODEL_VARIANT, runtime: str
) -> Path:
    _validate_repo_and_tag(DEFAULT_MODEL_REPO, tag)
    return models_root / "student6d" / tag / policy_archive_name(variant, runtime).removesuffix(".tar.gz")


def default_tracker_dir(
    models_root: Path, *, tag: str = DEFAULT_RELEASE_TAG, variant: str = DEFAULT_TRACKER_VARIANT, runtime: str
) -> Path:
    _validate_repo_and_tag(DEFAULT_MODEL_REPO, tag)
    return models_root / "student6d" / tag / tracker_archive_name(variant, runtime).removesuffix(".tar.gz")


def build_download_urls(
    filename: str,
    *,
    repo: str = DEFAULT_MODEL_REPO,
    tag: str = DEFAULT_RELEASE_TAG,
    mirror_base_url: str = "",
) -> list[str]:
    _validate_repo_and_tag(repo, tag)
    canonical = f"https://github.com/{repo}/releases/download/{tag}/{filename}"
    mirror = mirror_base_url.strip()
    if not mirror:
        return [canonical]
    if "{url}" in mirror:
        url = mirror.format(url=canonical)
    elif "{filename}" in mirror:
        url = mirror.format(filename=filename, repo=repo, tag=tag)
    else:
        url = f"{mirror.rstrip('/')}/{filename}"
    return [canonical] if url == canonical else [url, canonical]


def parse_sha256sums(text: str) -> dict[str, str]:
    sums = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([a-fA-F0-9]{64})\s+\*?([^*/\\\s]+)", line)
        if not match or ".." in match[2]:
            raise ValueError(f"Malformed checksum line {number}")
        sums[match[2]] = match[1].lower()
    return sums


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract_tar_gz(archive_path: Path, dest_dir: Path) -> list[str]:
    root = dest_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    files = []
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar:
            rel = PurePosixPath(member.name)
            if (
                not member.name
                or rel.is_absolute()
                or ".." in rel.parts
                or "\\" in member.name
                or not (member.isfile() or member.isdir())
            ):
                raise ValueError(f"Unsafe archive member: {member.name!r}")
            target = (root / rel).resolve()
            if not target.is_relative_to(root) or (target == root and not member.isdir()):
                raise ValueError(f"Unsafe extraction path: {member.name!r}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                raise ValueError(f"Unreadable archive member: {rel}")
            with source, target.open("xb") as out:
                shutil.copyfileobj(source, out)
            files.append(str(rel))
    return files


def _present(root: Path, name: object) -> bool:
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        return False
    path = root / name
    return path.resolve().is_relative_to(root.resolve()) and path.is_file() and path.stat().st_size > 0


def is_policy_dir_ready(model_dir: Path, runtime: str, *, skip_self_test: bool = False) -> bool:
    try:
        config = json.loads((model_dir / "policy.json").read_text(encoding="utf-8"))
        if runtime not in ASSET_RUNTIME_MAP or not isinstance(config, dict):
            return False
        return _present(model_dir, config.get(f"{runtime}_file")) and (
            skip_self_test or all(_present(model_dir, n) for n in ("test_inputs.npz", "test_reference.npz"))
        )
    except (OSError, ValueError, RuntimeError):
        return False


def is_tracker_dir_ready(tracker_dir: Path, runtime: str) -> bool:
    try:
        config = json.loads((tracker_dir / "tracker_config.json").read_text(encoding="utf-8"))
        if runtime not in ASSET_RUNTIME_MAP or not isinstance(config, dict):
            return False
        suffix = f".{runtime}"
        # Match the section precedence used by tracker._config.
        for key in (("rknn", "rk1820") if runtime == "rknn" else ("onnx",)):
            section = config.get(key, {})
            if not isinstance(section, dict):
                return False
            config.update(section)
        key = f"{runtime}_file"
        if key in config and not _present(tracker_dir, config[key]):
            return False
        for key in ("image_encoder", "mask_decoder"):
            name = config.get(key, "")
            if not isinstance(name, str) or (name.endswith(suffix) and not _present(tracker_dir, name)):
                return False
        return any(p.suffix == suffix and _present(tracker_dir, p.name) for p in tracker_dir.iterdir())
    except (OSError, ValueError, RuntimeError):
        return False


def _check_cancel(event: threading.Event | None) -> None:
    if event is not None and event.is_set():
        raise DownloadCancelledError("Model download cancelled")


def download_file(
    urls: list[str],
    dest_path: Path,
    *,
    timeout_sec: float = 300.0,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[int, int | None], None] | None = None,
) -> Path:
    tmp = dest_path.with_name(dest_path.name + ".tmp")
    last_error = None
    with httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(30.0, read=timeout_sec),
        headers={"User-Agent": "rebot-agent-model-sync/1.0"},
    ) as client:
        for url in urls:
            try:
                _check_cancel(cancel_event)
                with client.stream("GET", url) as response:
                    response.raise_for_status()
                    length = response.headers.get("content-length")
                    total = int(length) if length else None
                    with tmp.open("wb") as out:
                        for chunk in response.iter_bytes(chunk_size=_CHUNK):
                            _check_cancel(cancel_event)
                            out.write(chunk)
                            if progress_cb:
                                progress_cb(out.tell(), total)
                _check_cancel(cancel_event)
                tmp.replace(dest_path)
                return dest_path
            except DownloadCancelledError:
                raise
            except Exception as exc:
                last_error = exc
            finally:
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {dest_path.name}: {last_error}") from last_error


def fetch_checksums(
    *,
    repo: str = DEFAULT_MODEL_REPO,
    tag: str = DEFAULT_RELEASE_TAG,
    mirror_base_url: str = "",
    timeout_sec: float = 30.0,
    cancel_event: threading.Event | None = None,
) -> dict[str, str]:
    urls = build_download_urls(CHECKSUMS_FILENAME, repo=repo, tag=tag, mirror_base_url=mirror_base_url)
    with tempfile.TemporaryDirectory() as tmp:
        path = download_file(
            urls, Path(tmp) / CHECKSUMS_FILENAME, timeout_sec=timeout_sec, cancel_event=cancel_event
        )
        return parse_sha256sums(path.read_text(encoding="utf-8"))


def ensure_archive_extracted(
    archive_name: str,
    target_dir: Path,
    checksums: dict[str, str],
    *,
    repo: str = DEFAULT_MODEL_REPO,
    tag: str = DEFAULT_RELEASE_TAG,
    mirror_base_url: str = "",
    overwrite: bool = False,
    readiness_check: Callable[[Path], bool] | None = None,
    timeout_sec: float = 300.0,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[int, int | None], None] | None = None,
) -> tuple[Path, bool]:
    if not overwrite and readiness_check and readiness_check(target_dir):
        return target_dir, False
    if archive_name not in checksums:
        raise RuntimeError(f"Missing SHA-256 checksum for {archive_name}")
    if Path(archive_name).name != archive_name or ".." in archive_name:
        raise ValueError("Invalid archive name")
    urls = build_download_urls(archive_name, repo=repo, tag=tag, mirror_base_url=mirror_base_url)
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target_dir.parent, prefix=".student6d-dl-") as tmp:
        archive = download_file(
            urls,
            Path(tmp) / archive_name,
            timeout_sec=timeout_sec,
            cancel_event=cancel_event,
            progress_cb=progress_cb,
        )
        if sha256_file(archive) != checksums[archive_name]:
            raise RuntimeError(f"SHA-256 mismatch for {archive_name}")
        staging = Path(tmp) / "extracted"
        safe_extract_tar_gz(archive, staging)
        _check_cancel(cancel_event)
        backup = Path(tmp + ".backup")
        if target_dir.is_symlink() or (target_dir.exists() and not target_dir.is_dir()):
            raise ValueError(f"Expected a model directory: {target_dir}")
        if target_dir.exists():
            target_dir.rename(backup)
        try:
            staging.replace(target_dir)
            if readiness_check and not readiness_check(target_dir):
                raise RuntimeError(f"Incomplete model archive: {archive_name}")
        except BaseException:
            if not staging.exists():
                target_dir.rename(staging)
            if backup.exists():
                backup.rename(target_dir)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    return target_dir, True


def ensure_student6d_assets(
    *,
    models_root: Path,
    runtime: str,
    include_policy: bool = True,
    model_dir: Path | None = None,
    tracker_dir: Path | None = None,
    model_variant: str = DEFAULT_MODEL_VARIANT,
    tracker_variant: str | None = DEFAULT_TRACKER_VARIANT,
    repo: str = DEFAULT_MODEL_REPO,
    tag: str = DEFAULT_RELEASE_TAG,
    mirror_base_url: str = "",
    overwrite: bool = False,
    skip_self_test: bool = False,
    timeout_sec: float = 300.0,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[str, int, int | None], None] | None = None,
) -> tuple[Path | None, Path | None, list[str]]:
    _validate_repo_and_tag(repo, tag)
    if runtime not in ASSET_RUNTIME_MAP:
        raise ValueError(f"Unsupported runtime: {runtime}")
    policy = tracker = None
    assets: list[tuple[str, Path, Callable[[Path], bool]]] = []
    if include_policy:
        policy = model_dir or default_policy_dir(models_root, tag=tag, variant=model_variant, runtime=runtime)
        assets.append(
            (
                policy_archive_name(model_variant, runtime),
                policy,
                lambda path: is_policy_dir_ready(path, runtime, skip_self_test=skip_self_test),
            )
        )
    if tracker_variant and tracker_variant != "none":
        tracker = tracker_dir or default_tracker_dir(
            models_root, tag=tag, variant=tracker_variant, runtime=runtime
        )
        assets.append(
            (
                tracker_archive_name(tracker_variant, runtime),
                tracker,
                lambda path: is_tracker_dir_ready(path, runtime),
            )
        )
    if (
        policy
        and tracker
        and (
            policy.resolve().is_relative_to(tracker.resolve())
            or tracker.resolve().is_relative_to(policy.resolve())
        )
    ):
        raise ValueError("Policy and tracker require separate directories")
    checksums = None
    downloaded = []
    for name, target, ready in assets:
        if not overwrite and ready(target):
            continue
        if checksums is None:
            checksums = fetch_checksums(
                repo=repo,
                tag=tag,
                mirror_base_url=mirror_base_url,
                timeout_sec=timeout_sec,
                cancel_event=cancel_event,
            )
        _, changed = ensure_archive_extracted(
            name,
            target,
            checksums,
            repo=repo,
            tag=tag,
            mirror_base_url=mirror_base_url,
            overwrite=overwrite,
            readiness_check=ready,
            timeout_sec=timeout_sec,
            cancel_event=cancel_event,
            progress_cb=(lambda done, total, asset=name: progress_cb(asset, done, total))
            if progress_cb
            else None,
        )
        if changed:
            downloaded.append(name)
    return policy, tracker, downloaded

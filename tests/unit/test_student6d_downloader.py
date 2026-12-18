"""Offline release, cache and runner checks."""

import hashlib
import io
import tarfile
import tempfile
import threading
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from rebot_agent.core.config import AppConfig, GraspConfig, load_config
from rebot_agent.manipulation.models import GraspRequest, GraspTarget
from rebot_agent.manipulation.student6d import downloader as dl
from rebot_agent.manipulation.student6d import runner

POLICY = "student6d_clutter-onnx.tar.gz"
TRACKER = "tracker-fastsam-onnx.tar.gz"
SUMS = "SHA256SUMS.txt"


def archive(files, kind=tarfile.REGTYPE):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.type = kind
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return buf.getvalue()


def sums(files):
    return "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items() if name != SUMS
    ).encode()


@pytest.fixture(autouse=True)
def release(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    files = {
        POLICY: archive(
            {
                "policy.json": b'{"onnx_file":"policy.onnx"}',
                "policy.onnx": b"x",
                "test_inputs.npz": b"x",
                "test_reference.npz": b"x",
            }
        ),
        TRACKER: archive({"tracker_config.json": b'{"onnx_file":"fastsam.onnx"}', "fastsam.onnx": b"x"}),
    }
    files[SUMS] = sums(files)
    requests = []

    def respond(request):
        name = request.url.path.split("/")[-1]
        requests.append((request.url.host, name))
        if request.url.host == "broken":
            return httpx.Response(503)
        return httpx.Response(200, content=files[name])

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    return files, requests


def test_checksums():
    digest = "AB" * 32
    assert dl.parse_sha256sums(f"# comment\n\n{digest}  a\n{digest} *b") == {
        "a": digest.lower(),
        "b": digest.lower(),
    }
    for line in ["abc a", "Z" * 64 + " a", *(digest + " " + s for s in ("a/b", "a\\b", "a..b", "*"))]:
        with pytest.raises(ValueError):
            dl.parse_sha256sums(line)


def test_urls():
    canonical = "https://github.com/mjq2020/reBot-arm/releases/download/models-v0.1.0/file"
    assert dl.build_download_urls("file") == [canonical]
    assert dl.build_download_urls("file", mirror_base_url="{url}") == [canonical]
    for template, expected in [
        ("https://m/{url}", "https://m/" + canonical),
        ("https://m/{repo}/{tag}/{filename}", "https://m/mjq2020/reBot-arm/models-v0.1.0/file"),
        ("https://m/", "https://m/file"),
    ]:
        assert dl.build_download_urls("file", mirror_base_url=template) == [expected, canonical]


def test_extract(tmp_path):
    path = tmp_path / "bundle"
    dst = tmp_path / "dst"
    path.write_bytes(archive({"./sub/file": b"ok"}))
    assert dl.safe_extract_tar_gz(path, dst) == ["sub/file"]
    assert (dst / "sub/file").read_bytes() == b"ok"
    for name, kind in [
        ("../escape", tarfile.REGTYPE),
        (str(tmp_path / "escape"), tarfile.REGTYPE),
        ("link", tarfile.SYMTYPE),
        ("hard", tarfile.LNKTYPE),
        ("pipe", tarfile.FIFOTYPE),
    ]:
        path.write_bytes(archive({name: b""}, kind))
        with pytest.raises(ValueError):
            dl.safe_extract_tar_gz(path, dst)
    assert not (tmp_path / "escape").exists()


def sync(root, **kw):
    return dl.ensure_student6d_assets(models_root=root, runtime="onnx", **kw)


def test_download_and_cache(tmp_path, release):
    _, requests = release
    root = tmp_path / "data/models"
    base = root / "student6d/models-v0.1.0"
    policy, tracker, downloaded = sync(root)
    assert policy == base / "student6d_clutter-onnx"
    assert tracker == base / "tracker-fastsam-onnx"
    assert downloaded == [POLICY, TRACKER]
    assert [name for _, name in requests] == [SUMS, POLICY, TRACKER]
    requests.clear()
    assert sync(root) == (policy, tracker, [])
    assert not requests
    (policy / "obsolete").touch()
    assert sync(root, overwrite=True)[2] == downloaded
    assert not (policy / "obsolete").exists()
    assert len(requests) == 3
    requests.clear()
    assert sync(root, overwrite=True, tracker_variant="none") == (policy, None, [POLICY])
    assert [name for _, name in requests] == [SUMS, POLICY]
    (tracker / "fastsam.onnx").unlink()
    assert sync(root, include_policy=False) == (None, tracker, [TRACKER])


@pytest.mark.parametrize("failure", ["mismatch", "missing", "incomplete"])
def test_fail_closed(tmp_path, release, failure):
    files, requests = release
    policy, tracker, _ = sync(tmp_path)
    requests.clear()
    if failure == "missing":
        files[SUMS] = sums({TRACKER: files[TRACKER]})
    else:
        files[POLICY] = archive({"policy.json": b"{}"})
        if failure == "incomplete":
            files[SUMS] = sums(files)
    with pytest.raises(RuntimeError, match="SHA-256|Incomplete"):
        sync(tmp_path, overwrite=True)
    assert dl.is_policy_dir_ready(policy, "onnx")
    assert set(policy.parent.iterdir()) == {policy, tracker}
    assert not list(tmp_path.rglob("*.tmp"))
    if failure == "missing":
        assert len(requests) == 1


def test_mirror(tmp_path, release):
    _, requests = release
    assert sync(tmp_path, mirror_base_url="https://broken")[2] == [POLICY, TRACKER]
    assert requests == [(host, name) for name in (SUMS, POLICY, TRACKER) for host in ("broken", "github.com")]


def test_cancel(tmp_path, release):
    _, requests = release
    event = threading.Event()
    with pytest.raises(dl.DownloadCancelledError):
        sync(
            tmp_path,
            mirror_base_url="https://mirror",
            cancel_event=event,
            progress_cb=lambda *args: event.set(),
        )
    assert requests == [("mirror", SUMS), ("mirror", POLICY)]
    assert not list(tmp_path.rglob("*.tmp"))
    assert not list(tmp_path.rglob(".student6d-dl-*"))


def test_readiness(tmp_path):
    (tmp_path / "tracker_config.json").write_text(
        '{"rknn":{"image_encoder":"a.rknn","mask_decoder":"b.rknn"}}'
    )
    (tmp_path / "a.rknn").write_bytes(b"x")
    assert not dl.is_tracker_dir_ready(tmp_path, "rknn")
    (tmp_path / "b.rknn").write_bytes(b"x")
    assert dl.is_tracker_dir_ready(tmp_path, "rknn")
    (tmp_path / "tracker_config.json").write_text('{"rk1820":{"mask_decoder":"missing.rknn"}}')
    assert not dl.is_tracker_dir_ready(tmp_path, "rknn")
    (tmp_path / "policy.json").write_text('{"rknn_file":"a.rknn"}')
    assert not dl.is_policy_dir_ready(tmp_path, "rknn")
    assert dl.is_policy_dir_ready(tmp_path, "rknn", skip_self_test=True)


@pytest.mark.parametrize("mode", ["auto", "offline", "injected"])
def test_runner_paths(tmp_path, monkeypatch, release, mode):
    app = AppConfig(grasp=GraspConfig(inference_backend="onnx", auto_download=mode != "offline"))
    app.vision.models_dir = "cache"
    root = tmp_path / "cache"
    ensure = Mock(wraps=dl.ensure_student6d_assets)
    monkeypatch.setattr(runner, "ensure_student6d_assets", ensure)
    if mode == "offline":
        sync(root)
        release[1].clear()
    policy = Mock(in_channels=4, manifest={"policy_hz": 10, "format": "student6d_rgbm_gru"})
    tracker = Mock(backend="onnx")
    make_policy, make_tracker = Mock(return_value=policy), Mock(return_value=tracker)
    monkeypatch.setattr(runner, "RKNNStudent6DPolicy", make_policy)
    monkeypatch.setattr(runner, "create_tracker", make_tracker)
    monkeypatch.setattr(runner, "B601KinematicsNP", Mock(side_effect=RuntimeError("reached kinematics")))
    injected = dict(policy=policy, tracker=tracker) if mode == "injected" else {}
    r = runner.Student6DGraspRunner(app, root_dir=tmp_path, profile={}, urdf_path="fixture", **injected)
    if injected:
        monkeypatch.setattr(r, "_models_root", lambda: pytest.fail("unexpected cache lookup"))
    event = threading.Event()
    with pytest.raises(RuntimeError, match="reached kinematics"):
        r._initialize(cancel_event=event)
    if mode == "auto":
        assert ensure.call_args.kwargs["cancel_event"] is event
    else:
        ensure.assert_not_called()
        assert not release[1]
    if not injected:
        assert make_policy.call_args.args[0] == dl.default_policy_dir(root, runtime="onnx")
        assert make_tracker.call_args.args[1] == dl.default_tracker_dir(root, runtime="onnx")


def test_runner_errors(tmp_path, monkeypatch, release):
    req = GraspRequest(target=GraspTarget(point_norm=[0.5, 0.5]))
    r = runner.Student6DGraspRunner(root_dir=tmp_path)
    assert "--download-student6d" in r.execute(req, Mock(), threading.Event()).message
    assert not release[1]
    r.config.auto_download = True
    monkeypatch.setattr(runner, "ensure_student6d_assets", Mock(side_effect=dl.DownloadCancelledError))
    result = r.execute(req, Mock(), threading.Event())
    assert not result.ok and result.error_code == "CANCELLED"


def test_cli(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import sync_vision_models as cli

    ensure = Mock(return_value=(tmp_path / "policy", tmp_path / "tracker", []))
    monkeypatch.setattr(cli, "ensure_student6d_assets", ensure)
    monkeypatch.setattr(cli, "download_yunet", lambda *a, **kw: pytest.fail("unexpected YuNet"))
    args = ["--download-student6d", "--dest", str(tmp_path)]
    assert cli.main(args) == 0
    assert ensure.call_args.kwargs["models_root"] == tmp_path
    assert not (tmp_path / "nanotrack").exists()
    ensure.side_effect = RuntimeError("offline")
    assert cli.main(args) == 1


def test_config():
    assert not GraspConfig().auto_download
    c = load_config("configs/rk3576_grasp.yaml", root_dir=Path(__file__).resolve().parents[2]).grasp
    assert c.auto_download and c.model_repo == "mjq2020/reBot-arm" and c.model_release_tag == "models-v0.1.0"
    for field in ("model_repo", "model_release_tag"):
        for bad in ("", "a b", "..", "a\\b", "a/b/c"):
            with pytest.raises(ValueError):
                GraspConfig(**{field: bad})

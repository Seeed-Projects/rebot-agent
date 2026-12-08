"""Integration tests for ReSpeaker DoA & openWakeWord REST APIs, persistence, and voice gating."""

from __future__ import annotations

import base64
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rebot_agent.api.app import create_app
from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.voice.audio_io import pcm_to_wav_bytes
from rebot_agent.voice.base import WakeWordMatch
from rebot_agent.voice.respeaker_doa import ReSpeakerDoaReading

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_app(tmp_path: Path):
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "doa_wake_test.db")
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.005)
    return create_app(runtime=rt, root_dir=REPO_ROOT)


def test_respeaker_doa_api_and_voice_config_persistence(tmp_path: Path) -> None:
    app1 = _make_app(tmp_path)
    fake_doa = Mock()
    fake_doa.read.return_value = ReSpeakerDoaReading(
        available=True,
        doa_deg=210,
        adjusted_doa_deg=255,
        speech_detected=True,
        azimuth_rad=[0.1, 1.2, 2.3, 3.4],
        azimuth_deg=[5.7, 68.8, 131.8, 194.8],
        firmware_version="1.0.5",
        vendor_id="0x2886",
        product_id="0x0024",
    )
    app1.state.audio_hw._doa_reader = fake_doa

    with TestClient(app1) as client:
        # 1. Read DoA via REST API
        r_doa = client.get("/api/v1/voice/hardware/doa?include_azimuth=true")
        assert r_doa.status_code == 200
        d = r_doa.json()
        assert d["available"] is True
        assert d["doa_deg"] == 210
        assert d["adjusted_doa_deg"] == 255
        assert d["speech_detected"] is True
        assert d["firmware_version"] == "1.0.5"
        assert len(d["azimuth_deg"]) == 4

        # 2. Hardware status includes cached DoA
        hw_status = client.get("/api/v1/voice/hardware/status").json()
        assert hw_status["doa"]["adjusted_doa_deg"] == 255

        # 3. Configure openWakeWord + DoA offset & verify persistence across restart
        upd = client.put(
            "/api/v1/voice/config",
            json={
                "wake_word_enabled": True,
                "wake_word_provider": "openwakeword",
                "wake_word_models": ["hey_jarvis", "alexa"],
                "wake_word_threshold": 0.65,
                "wake_word_cooldown_sec": 3.0,
                "wake_word_session_timeout_sec": 12.0,
                "wake_word_auto_download": False,
                "wake_word_reply_enabled": True,
                "wake_word_reply_text": "我在呢，请讲。",
                "doa_enabled": True,
                "doa_angle_offset_deg": 45.0,
                "doa_poll_interval_sec": 0.2,
            },
        )
        assert upd.status_code == 200
        cfg = upd.json()["config"]
        assert cfg["wake_word_provider"] == "openwakeword"
        assert cfg["wake_word_models"] == ["hey_jarvis", "alexa"]
        assert cfg["wake_word_threshold"] == 0.65
        assert cfg["doa_angle_offset_deg"] == 45.0

        # 4. Wake-word models catalog endpoint reflects isolated data_dir & config
        cat = client.get("/api/v1/voice/wakeword/models").json()
        assert cat["wake_word_provider"] == "openwakeword"
        assert cat["selected_models"] == ["hey_jarvis", "alexa"]
        assert str(tmp_path / "data" / "wakeword_models") == cat["models_dir"]
        assert {m["id"] for m in cat["builtin"]} >= {"hey_jarvis", "alexa", "hey_mycroft"}

        # 5. Service health check includes wake_word & doa sections
        health = client.get("/api/v1/voice/test").json()
        assert health["wake_word"]["provider"] == "openwakeword"
        assert health["doa"]["available"] is True
        assert health["doa"]["doa_deg"] == 210

    # 6. Restart app -> config restored from tmp_path/data/voice_custom.yaml
    app2 = _make_app(tmp_path)
    with TestClient(app2) as client2:
        reloaded = client2.get("/api/v1/voice/config").json()["config"]
        assert reloaded["wake_word_enabled"] is True
        assert reloaded["wake_word_provider"] == "openwakeword"
        assert reloaded["wake_word_models"] == ["hey_jarvis", "alexa"]
        assert reloaded["wake_word_threshold"] == 0.65
        assert reloaded["wake_word_reply_enabled"] is True
        assert reloaded["wake_word_reply_text"] == "我在呢，请讲。"
        assert reloaded["doa_angle_offset_deg"] == 45.0


def test_openwakeword_api_test_upload_download_and_voice_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _make_app(tmp_path)

    # Stub model downloader so no network call is made during test
    from rebot_agent.voice import wakeword as ww_mod

    def fake_download_file(url: str, target_path: Path, *, timeout_sec: float = 90.0) -> Path:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(b"mock-onnx-payload")
        return target_path

    monkeypatch.setattr(ww_mod, "_download_file", fake_download_file)

    wav_quiet = pcm_to_wav_bytes(np.zeros(4800, dtype=np.int16).tobytes())
    wav_loud = pcm_to_wav_bytes(np.full(4800, 4000, dtype=np.int16).tobytes())

    def fake_detect_clip(self, audio_bytes: bytes) -> WakeWordMatch:
        is_loud = audio_bytes == wav_loud
        return WakeWordMatch(
            detected=is_loud,
            model_name="hey_jarvis",
            score=0.91 if is_loud else 0.04,
            threshold=self._threshold,
            scores={"hey_jarvis": 0.91 if is_loud else 0.04},
        )

    monkeypatch.setattr(ww_mod.OpenWakeWordProvider, "detect_audio_clip", fake_detect_clip)

    with TestClient(app) as client:
        # 1. Download openWakeWord model -> stored strictly inside tmp_path/data/wakeword_models
        dl = client.post("/api/v1/voice/wakeword/models/download", json={"models": ["hey_jarvis"]})
        assert dl.status_code == 200
        dl_body = dl.json()
        assert dl_body["ok"] is True
        assert "hey_jarvis" in dl_body["downloaded"]
        assert (tmp_path / "data" / "wakeword_models" / "melspectrogram.onnx").is_file()
        assert (tmp_path / "data" / "wakeword_models" / "embedding_model.onnx").is_file()
        assert (tmp_path / "data" / "wakeword_models" / "hey_jarvis_v0.1.onnx").is_file()

        # 2. Invalid upload is rejected cleanly
        bad_upload = client.post(
            "/api/v1/voice/wakeword/models/upload",
            files={"file": ("not_onnx.txt", b"hello", "text/plain")},
        )
        assert bad_upload.status_code == 400

        # 3. Enable openWakeWord gating
        client.put(
            "/api/v1/voice/config",
            json={
                "wake_word_enabled": True,
                "wake_word_provider": "openwakeword",
                "wake_word_models": ["hey_jarvis"],
                "wake_word_threshold": 0.5,
            },
        )

        # 4. /api/v1/voice/wakeword/test detects loud clip and rejects quiet clip
        t_no = client.post(
            "/api/v1/voice/wakeword/test",
            json={"audio_b64": base64.b64encode(wav_quiet).decode("ascii")},
        ).json()
        assert t_no["ok"] is True
        assert t_no["detected"] is False

        t_yes = client.post(
            "/api/v1/voice/wakeword/test",
            json={"audio_b64": base64.b64encode(wav_loud).decode("ascii")},
        ).json()
        assert t_yes["ok"] is True
        assert t_yes["detected"] is True
        assert t_yes["model_name"] == "hey_jarvis"
        assert t_yes["score"] == pytest.approx(0.91)

        # 5. /api/v1/interact/voice gates audio clips with openWakeWord before STT/agent
        r_blocked = client.post(
            "/api/v1/interact/voice",
            json={
                "audio_b64": base64.b64encode(wav_quiet).decode("ascii"),
                "session_id": "oww_sess",
            },
        ).json()
        assert r_blocked["woken"] is False
        assert r_blocked["transcript"] == ""

        r_woken = client.post(
            "/api/v1/interact/voice",
            json={
                "audio_b64": base64.b64encode(wav_loud).decode("ascii"),
                "session_id": "oww_sess",
                "auto_confirm": True,
                "wait_for_completion": True,
            },
        ).json()
        assert r_woken["woken"] is True
        assert r_woken["wake_word"] == "hey_jarvis"
        assert r_woken["wake_match"]["score"] == pytest.approx(0.91)

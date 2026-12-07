"""Integration & unit tests for LLM/Voice vendor presets, Anthropic provider, persistence, and ReSpeaker device discovery."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from rebot_agent.api.app import create_app
from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.models.anthropic_provider import extract_json_object
from rebot_agent.voice.audio_io import _parse_pactl_blocks
from rebot_agent.voice.providers import _check_voice_response

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_app(tmp_path: Path):
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "presets_test.db")
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.005)
    return create_app(runtime=rt, root_dir=REPO_ROOT)


async def test_model_http_client_with_socks_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    # HTTPX loads its SOCKS transport while constructing the client, before any network I/O.
    monkeypatch.setenv("HTTPS_PROXY", "socks5h://127.0.0.1:1080")
    monkeypatch.setenv("NO_PROXY", "")
    async with httpx.AsyncClient() as client:
        assert not client.is_closed


@pytest.mark.parametrize("service", ["STT", "TTS"])
async def test_voice_quota_error_is_actionable(service: str) -> None:
    resp = httpx.Response(429, json={"error": {"code": "credit_balance_exhausted"}})
    with pytest.raises(RuntimeError, match=f"{service} 服务额度不足"):
        await _check_voice_response(resp, service)


def test_extract_json_object_and_pactl_respeaker_parser() -> None:
    assert extract_json_object('{"goal": "pick", "steps": []}') == {"goal": "pick", "steps": []}
    fenced = '好的，计划如下：\n```json\n{"goal": "tidy", "steps": [{"step_id": "s1"}]}\n```'
    assert extract_json_object(fenced) == {"goal": "tidy", "steps": [{"step_id": "s1"}]}

    sample_pactl = """
Source #1
\tState: SUSPENDED
\tName: alsa_output.pci-0000_06_00.6.analog-stereo.monitor
\tDescription: Monitor of Built-in Audio Analog Stereo
Source #2
\tState: RUNNING
\tName: alsa_input.usb-Seeed_Studio_reSpeaker_XVF3800_4-Mic_44mm-00.iec958-stereo
\tDescription: reSpeaker XVF3800 4-Mic 44mm Digital Stereo
"""
    parsed = _parse_pactl_blocks(sample_pactl, exclude_monitors=True)
    assert len(parsed) == 1
    assert parsed[0]["is_respeaker"] is True
    assert "XVF3800" in parsed[0]["label"]


def test_llm_vendor_presets_default_urls_claude_promotion_and_persistence(tmp_path: Path) -> None:
    app1 = _make_app(tmp_path)
    claude_secret = "sk-ant-api03-test-secret-99887766"
    gemini_secret = "AIzaSyTestSecretKey123456789"

    with TestClient(app1) as client:
        # 1. GET /api/v1/models returns curated vendor presets
        res = client.get("/api/v1/models")
        assert res.status_code == 200
        body = res.json()
        preset_ids = {p["vendor_id"] for p in body["presets"]}
        assert {"openai", "anthropic", "gemini", "deepseek", "dashscope", "siliconflow", "ollama"} <= preset_ids

        # 2. Add Claude with empty base_url -> auto-resolves official Anthropic URL & native protocol + promotes to routing
        r_claude = client.post(
            "/api/v1/models",
            json={
                "provider_id": "claude-main",
                "name": "Anthropic Claude",
                "vendor": "anthropic",
                "kind": "anthropic",
                "base_url": "",
                "api_key": claude_secret,
                "model_name": "claude-sonnet-4-20250514",
                "capabilities": ["chat", "planning", "replanning"],
                "is_local": False,
                "promote_to_routing": True,
            },
        )
        assert r_claude.status_code == 200
        assert claude_secret not in r_claude.text
        data_c = r_claude.json()
        prov_c = next(p for p in data_c["providers"] if p["provider_id"] == "claude-main")
        assert prov_c["kind"] == "anthropic"
        assert prov_c["base_url"] == "https://api.anthropic.com/v1"
        assert prov_c["has_api_key"] is True
        assert "****" in prov_c["api_key_masked"]
        assert data_c["routing"]["planning"][0] == "claude-main"
        assert data_c["routing"]["chat"][0] == "claude-main"

        # 3. Add Gemini with empty base_url -> auto-resolves Google OpenAI-compat official URL
        r_gem = client.post(
            "/api/v1/models",
            json={
                "provider_id": "gemini-main",
                "name": "Google Gemini",
                "vendor": "gemini",
                "base_url": "",
                "api_key": gemini_secret,
                "model_name": "gemini-2.5-flash",
                "capabilities": ["intent_fast", "chat"],
                "is_local": False,
                "promote_to_routing": False,
            },
        )
        assert r_gem.status_code == 200
        prov_g = next(p for p in r_gem.json()["providers"] if p["provider_id"] == "gemini-main")
        assert prov_g["base_url"] == "https://generativelanguage.googleapis.com/v1beta/openai"

        # 4. Updating Claude model without re-sending api_key preserves saved secret
        r_edit = client.post(
            "/api/v1/models",
            json={
                "provider_id": "claude-main",
                "name": "Anthropic Claude Updated",
                "vendor": "anthropic",
                "kind": "anthropic",
                "base_url": "",
                "model_name": "claude-3-7-sonnet-latest",
                "capabilities": ["chat", "planning", "replanning"],
                "is_local": False,
            },
        )
        assert r_edit.status_code == 200
        prov_c2 = next(p for p in r_edit.json()["providers"] if p["provider_id"] == "claude-main")
        assert prov_c2["model_name"] == "claude-3-7-sonnet-latest"
        assert prov_c2["has_api_key"] is True

        # Ensure raw secrets never appear in persisted YAML or logs
        models_yaml = (tmp_path / "data" / "models_custom.yaml").read_text(encoding="utf-8")
        assert claude_secret not in models_yaml
        assert gemini_secret not in models_yaml

    # 5. Restart runtime -> persisted providers, routing, and encrypted secrets restore cleanly
    app2 = _make_app(tmp_path)
    with TestClient(app2) as client2:
        reloaded = client2.get("/api/v1/models").json()
        p_ids = {p["provider_id"] for p in reloaded["providers"]}
        assert "claude-main" in p_ids
        assert "gemini-main" in p_ids
        assert reloaded["routing"]["planning"][0] == "claude-main"
        prov_reloaded = next(p for p in reloaded["providers"] if p["provider_id"] == "claude-main")
        assert prov_reloaded["has_api_key"] is True


def test_voice_vendor_presets_api_keys_persistence_and_devices(tmp_path: Path) -> None:
    app1 = _make_app(tmp_path)
    stt_secret = "sk-voice-stt-secret-554433"
    tts_secret = "sk-voice-tts-secret-112233"

    with TestClient(app1) as client:
        # 1. GET /api/v1/voice/config includes STT/TTS presets
        vc0 = client.get("/api/v1/voice/config").json()
        assert {p["vendor_id"] for p in vc0["stt_presets"]} >= {"openai", "siliconflow", "groq", "mock"}
        assert {p["vendor_id"] for p in vc0["tts_presets"]} >= {"edge_tts", "openai", "siliconflow", "mock"}

        # 2. Configure OpenAI STT (without explicit base_url -> auto official URL) + Edge TTS + encrypted keys
        upd = client.put(
            "/api/v1/voice/config",
            json={
                "stt_vendor": "openai",
                "stt_model": "gpt-4o-mini-transcribe",
                "stt_api_key": stt_secret,
                "tts_vendor": "edge_tts",
                "tts_voice": "zh-CN-XiaoxiaoNeural",
                "tts_api_key": tts_secret,
                "vad_provider": "energy_vad",
                "vad_rms_threshold": 520.0,
                "vad_silence_sec": 0.8,
            },
        )
        assert upd.status_code == 200
        assert stt_secret not in upd.text
        assert tts_secret not in upd.text
        u = upd.json()
        assert u["has_stt_key"] is True
        assert u["has_tts_key"] is True
        assert "****" in u["stt_key_masked"]
        assert u["config"]["stt_provider"] == "openai_compat_stt"
        assert u["config"]["tts_provider"] == "edge_tts"
        assert u["config"]["vad_rms_threshold"] == 520.0

        # Ensure persisted YAML contains NO plaintext keys
        voice_yaml = (tmp_path / "data" / "voice_custom.yaml").read_text(encoding="utf-8")
        assert stt_secret not in voice_yaml
        assert tts_secret not in voice_yaml

        # 3. GET /api/v1/voice/devices succeeds cleanly
        dev = client.get("/api/v1/voice/devices")
        assert dev.status_code == 200
        djson = dev.json()
        assert "inputs" in djson and "outputs" in djson and "respeaker_detected" in djson

    # 4. Restart -> voice config restores from voice_custom.yaml
    app2 = _make_app(tmp_path)
    with TestClient(app2) as client2:
        vc_reloaded = client2.get("/api/v1/voice/config").json()
        assert vc_reloaded["config"]["stt_vendor"] == "openai"
        assert vc_reloaded["config"]["stt_provider"] == "openai_compat_stt"
        assert vc_reloaded["config"]["stt_model"] == "gpt-4o-mini-transcribe"
        assert vc_reloaded["config"]["tts_vendor"] == "edge_tts"
        assert vc_reloaded["config"]["tts_provider"] == "edge_tts"
        assert vc_reloaded["config"]["tts_voice"] == "zh-CN-XiaoxiaoNeural"
        assert vc_reloaded["has_stt_key"] is True


def test_volcengine_speech_via_voice_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import base64
    import json

    def speech_endpoint(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.host == "openspeech.bytedance.com"
        assert request.headers["X-Api-Key"] == "speech-console-test-key"
        if request.url.path == "/api/v3/auc/bigmodel/recognize/flash":
            assert request.headers["X-Api-Resource-Id"] == "volc.bigasr.auc_turbo"
            assert request.headers["X-Api-Sequence"] == "-1"
            assert body["request"]["model_name"] == "bigmodel"
            assert body["audio"]["data"]
            return httpx.Response(
                200, headers={"X-Api-Status-Code": "20000000"}, json={"result": {"text": "你好"}}
            )
        assert request.url.path == "/api/v3/tts/unidirectional/sse"
        assert request.headers["X-Api-Resource-Id"] == "seed-tts-2.0"
        assert body["req_params"]["speaker"] == "zh_female_vv_uranus_bigtts"
        stream = 'event: 352\ndata: {"code":0,"data":"YQ=="}\n\ndata: {"code":0,"data":"Yg=="}\n\n'
        if body["req_params"]["text"] != "截断":
            stream += 'event: 152\ndata: {"code":20000000,"data":null}\n\n'
        return httpx.Response(200, text=stream)

    async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: async_client(transport=httpx.MockTransport(speech_endpoint), **kw)
    )
    with TestClient(_make_app(tmp_path)) as client:
        config_url = "/api/v1/voice/config"
        client.put(config_url, json={"stt_vendor": "openai", "stt_api_key": "old-test-key"})
        selected = client.put(
            config_url, json={"stt_vendor": "volcengine", "stt_model": "volc.bigasr.auc_turbo", "tts_vendor": "volcengine"}
        ).json()
        assert selected["config"]["tts_model"] == "seed-tts-2.0"
        assert not selected["has_stt_key"]
        res = client.put(
            config_url,
            json={"stt_api_key": "speech-console-test-key", "tts_api_key": "speech-console-test-key"},
        )
        assert res.json()["has_stt_key"] and "speech-console-test-key" not in res.text

    with TestClient(_make_app(tmp_path)) as client:
        root = "/api/v1/voice"
        assert client.post(root + "/test-stt", json={"audio_b64": "UklGRg=="}).json()["text"] == "你好"
        chunks = client.post(root + "/test-tts", json={"text": "你好"}).json()["chunks"]
        assert base64.b64decode(chunks[0]["audio_b64"]) == b"ab"
        assert not client.post(root + "/test-tts", json={"text": "截断"}).json()["ok"]
        health = client.get(root + "/test").json()
        assert health["stt"]["ok"] and health["tts"]["ok"]
        assert client.put(config_url, json={"stt_vendor": "openai"}).json()["has_stt_key"]

"""Integration tests for FastAPI REST APIs, WebSocket streams, VoicePipeline, and API key redaction."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from rebot_agent.api.app import create_app
from rebot_agent.core.config import load_config
from rebot_agent.core.runtime import AgentRuntime

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_app(tmp_path: Path):
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "test.db")
    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.005)
    return create_app(runtime=rt, root_dir=REPO_ROOT)


def test_api_overview_models_secret_masking_and_logs(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        ov = client.get("/api/v1/system/overview")
        assert ov.status_code == 200
        body = ov.json()
        assert body["system"]["arm_online"] is True
        assert body["safety"]["state"] == "SAFE_IDLE"

        # Upsert model with real-looking API key -> API response & logs MUST NOT expose plaintext key
        raw_secret = "sk-live-secret-abcdef123456"
        res = client.post(
            "/api/v1/models",
            json={
                "provider_id": "custom-cloud",
                "name": "测试远端模型",
                "kind": "openai_compat",
                "base_url": "https://api.example.com/v1",
                "api_key": raw_secret,
                "model_name": "gpt-4o-mini",
                "capabilities": ["planning", "chat"],
                "is_local": False,
                "enabled": True,
            },
        )
        assert res.status_code == 200
        assert raw_secret not in res.text
        listed = client.get("/api/v1/models").json()
        prov = next(p for p in listed["providers"] if p["provider_id"] == "custom-cloud")
        assert prov["has_api_key"] is True
        assert raw_secret not in prov["api_key_masked"]
        assert "****" in prov["api_key_masked"]

        logs = client.get("/api/v1/logs").text
        assert raw_secret not in logs


def test_api_interact_skills_safety_estop_and_websocket(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        # 1. Text interaction executes unified multi-step desk patrol DAG cleanly
        r = client.post(
            "/api/v1/interact/text",
            json={
                "text": "巡检桌面",
                "session_id": "it_sess",
                "auto_confirm": True,
                "wait_for_completion": True,
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert data["task"]["state"] == "SUCCEEDED"

        # 2. Voice interaction returns STT + streaming TTS chunks + first_voice_response_ms
        vr = client.post(
            "/api/v1/interact/voice",
            json={
                "transcript_hint": "帮我找到桌上的笔",
                "session_id": "it_voice",
                "auto_confirm": True,
                "wait_for_completion": True,
            },
        )
        assert vr.status_code == 200
        vdata = vr.json()
        assert vdata["woken"] is True
        assert len(vdata["tts_chunks"]) >= 1
        assert vdata["first_voice_response_ms"] is not None

        # 3. Trigger E-stop -> skill test blocked -> reset -> skill test allowed
        es = client.post("/api/v1/safety/estop", json={"operator": "qa", "reason": "test_estop"})
        assert es.status_code == 200
        assert es.json()["safety"]["state"] == "ESTOP_LATCHED"

        blocked = client.post("/api/v1/skills/arm.control/test", json={"params": {"action": "home"}})
        assert blocked.status_code == 200
        assert blocked.json()["ok"] is False
        assert blocked.json()["error_code"] == "SAFETY_BLOCKED"

        rst = client.post("/api/v1/safety/reset", json={"operator": "qa", "reason": "all_clear"})
        assert rst.status_code == 200
        assert rst.json()["ok"] is True
        assert rst.json()["safety"]["state"] == "SAFE_IDLE"

        ok_test = client.post("/api/v1/skills/arm.control/test", json={"params": {"action": "home"}})
        assert ok_test.status_code == 200
        assert ok_test.json()["ok"] is True

        # 4. WebSocket /ws/events & /ws/audio connectivity
        with client.websocket_connect("/ws/events") as ws:
            init_msg = ws.receive_json()
            assert init_msg["type"] == "init"
            ws.send_text("ping")
            assert ws.receive_json()["type"] == "pong"

        with client.websocket_connect("/ws/audio") as aws:
            aws.send_json({"type": "voice_turn", "transcript_hint": "点个头", "wait_for_completion": True})
            res_msg = aws.receive_json()
            assert res_msg["type"] == "voice_result"
            assert res_msg["interaction"]["task"]["state"] == "SUCCEEDED"

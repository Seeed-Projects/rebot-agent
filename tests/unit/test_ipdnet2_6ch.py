"""Unit tests for 67mm IPDnet2 ONNX DoA, Delay-and-Sum beamformer, 6ch routing, and DOA barge-in."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rebot_agent.core.config import VoiceConfig
from rebot_agent.voice.audio_io import FRAME_BYTES, HardwareAudioController, extract_6ch_channel_pcm16
from rebot_agent.voice.ipdnet2_doa import (
    BUNDLED_DOA_MODEL_PATH,
    DEFAULT_67MM_MIC_POS,
    SAMPLE_RATE,
    SPEED_OF_SOUND,
    IPDnet2DoaStep,
    IPDnet2ONNXDoaEngine,
    ReSpeaker6ChProcessor,
    StreamingDelayAndSum,
    resolve_doa_model_path,
)
from rebot_agent.voice.livekit_kws import LIVEKIT_KWS_FRAME_SAMPLES, LiveKitKwsWakeWordProvider
from rebot_agent.voice.respeaker_doa import ReSpeakerDevice


class _FakeDoaEngine:
    """Deterministic fake IPDnet2 engine for fast unit tests."""

    def __init__(self, *, active_rms_thresh: float = 0.05, raw_azi_deg: float = 45.0) -> None:
        self.mic_pos = DEFAULT_67MM_MIC_POS.copy()
        self.chunk_samples = 1600
        self.mse_thresh = 0.23
        self._active_rms_thresh = active_rms_thresh
        self._raw_azi_deg = raw_azi_deg
        self.calls = 0

    def reset_state(self) -> None:
        self.calls = 0

    def push_and_infer(
        self,
        chunk_4ch: np.ndarray,
        *,
        angle_offset_deg: float = 0.0,
        flip_sign: bool = False,
        mse_thresh: float | None = None,
    ) -> IPDnet2DoaStep:
        self.calls += 1
        rms = float(np.sqrt(np.mean(chunk_4ch * chunk_4ch)))
        active = rms >= self._active_rms_thresh
        mse = 0.05 if active else 0.39
        th = self.mse_thresh if mse_thresh is None else float(mse_thresh)
        raw = self._raw_azi_deg
        adj = ((-raw if flip_sign else raw) + float(angle_offset_deg)) % 360.0
        return IPDnet2DoaStep(
            raw_azi_deg=raw,
            adjusted_azi_deg=adj,
            mse=mse,
            speech_detected=(mse < th),
            infer_ms=1.2,
            tracks=[(raw, mse), ((raw + 180.0) % 360.0, 0.40)],
        )


class _FakeLiveKitSession:
    def __init__(self, *, trigger_rms: float = 0.06, high_score: float = 0.90) -> None:
        self._trigger_rms = trigger_rms
        self._high_score = high_score

    def get_inputs(self):
        return [
            SimpleNamespace(name="chunk", shape=[1, LIVEKIT_KWS_FRAME_SAMPLES], type="tensor(float)"),
            SimpleNamespace(name="s0", shape=[1, 4], type="tensor(float)"),
        ]

    def get_outputs(self):
        return [
            SimpleNamespace(name="score", shape=[1, 1], type="tensor(float)"),
            SimpleNamespace(name="s0_out", shape=[1, 4], type="tensor(float)"),
        ]

    def run(self, _outputs, feeds):
        chunk = feeds["chunk"]
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        score = self._high_score if rms >= self._trigger_rms else 0.02
        return [np.array([[score]], dtype=np.float32), feeds["s0"]]


def test_streaming_delay_and_sum_constructive_and_exact_length() -> None:
    bf = StreamingDelayAndSum(mic_pos=DEFAULT_67MM_MIC_POS)
    rng = np.random.default_rng(123)
    n_total = SAMPLE_RATE
    dry = rng.standard_normal(n_total).astype(np.float32)
    dry /= np.sqrt(np.mean(dry * dry)) + 1e-12

    theta_deg = 37.0
    u = np.array([math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg)), 0.0])
    freqs = np.fft.rfftfreq(n_total, d=1.0 / SAMPLE_RATE)
    spec = np.fft.rfft(dry)
    raw4 = np.zeros((n_total, 4), dtype=np.float32)
    for m in range(4):
        proj_s = float(np.dot(u, DEFAULT_67MM_MIC_POS[m]) / SPEED_OF_SOUND)
        raw4[:, m] = np.fft.irfft(spec * np.exp(1j * 2.0 * np.pi * freqs * proj_s), n=n_total).astype(np.float32)

    # Stream in 30ms (480-sample) chunks matching parecord FRAME_MS
    out_on_chunks = []
    for start in range(0, n_total, 480):
        chunk = raw4[start : start + 480]
        y = bf.process(chunk, steer_deg=theta_deg)
        assert len(y) == len(chunk)
        out_on_chunks.append(y)
    y_on = np.concatenate(out_on_chunks)

    # Constant 512-sample group delay (nfft): y_on[512:] aligns with dry[:-512]
    sl_out = y_on[1024:-512]
    sl_ref = dry[512:-1024]
    on_err = float(np.sqrt(np.mean((sl_out - sl_ref) ** 2)))
    assert on_err < 0.05

    # Off-axis (180 deg away) should be significantly attenuated
    bf.reset()
    y_off = bf.process(raw4, steer_deg=(theta_deg + 180.0) % 360.0)
    off_ratio_db = 20.0 * math.log10(
        (float(np.sqrt(np.mean(y_off[1024:-512] ** 2))) + 1e-9)
        / (float(np.sqrt(np.mean(sl_ref ** 2))) + 1e-9)
    )
    assert off_ratio_db < -3.0

    # Silence fallback (steer_deg=None) passes CH3 cleanly
    bf.reset()
    y_fb = bf.process(raw4, steer_deg=None)
    fb_err = float(np.sqrt(np.mean((y_fb[1024:-512] - raw4[512:-1024, 0]) ** 2)))
    assert fb_err < 0.02


def test_extract_6ch_channel_pcm16() -> None:
    arr = np.zeros((10, 6), dtype=np.int16)
    for c in range(6):
        arr[:, c] = (c + 1) * 100
    raw = arr.tobytes()
    for c in range(6):
        ch = np.frombuffer(extract_6ch_channel_pcm16(raw, c), dtype=np.int16)
        assert len(ch) == 10
        assert np.all(ch == (c + 1) * 100)


def test_respeaker_usb_configure_6ch_writes_expected_registers() -> None:
    writes: list[tuple[int, int, bytes]] = []

    class _FakeUsbDev:
        idVendor = 0x2886
        idProduct = 0x001E

        def ctrl_transfer(self, bmRequestType, bRequest, wValue, wIndex, data_or_wLength, timeout):
            if bmRequestType & 0x80:
                cmdid = wValue & 0x7F
                if (wIndex, cmdid) == (33, 35):  # AEC_ASROUTONOFF int32 = 0
                    return bytes([0, 0, 0, 0, 0])
                if (wIndex, cmdid) == (35, 15):
                    return bytes([0, 8, 0])
                if (wIndex, cmdid) == (35, 19):
                    return bytes([0, 5, 0])
                if wIndex == 35 and cmdid in (28, 29, 30, 31):
                    return bytes([0, 7, cmdid - 28])
                return bytes([0] * int(data_or_wLength))
            writes.append((wIndex, wValue, bytes(data_or_wLength)))
            return len(data_or_wLength)

    dev = ReSpeakerDevice(_FakeUsbDev())
    state = dev.configure_6ch_aec_residuals()
    assert state["aec_asroutonoff"] == 0
    assert state["audio_mgr_op_l"] == (8, 0)
    assert state["audio_mgr_op_r"] == (5, 0)
    assert state["ch3_to_ch6_mux"] == [(7, 0), (7, 1), (7, 2), (7, 3)]
    assert (33, 35, b"\x00\x00\x00\x00") in writes
    assert (35, 19, bytes([5, 0])) in writes


@pytest.mark.asyncio
async def test_6ch_listen_loop_routes_ds_to_kws_ch1_to_stt_and_ipdnet2_doa_barge_in(
    monkeypatch, tmp_path: Path
) -> None:
    """Verify full 6ch pipeline: parecord aux0..aux5, D&S->KWS, CH1->STT, and IPDnet2 DOA double-talk barge-in."""
    reader = asyncio.StreamReader()
    spawned_cmds: list[tuple] = []

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = reader
            self.stderr = asyncio.StreamReader()
            self.returncode = None

        def terminate(self) -> None:
            self.returncode = 0

        async def wait(self) -> int:
            self.returncode = 0
            return 0

    async def fake_exec(*cmd, **_kwargs):
        spawned_cmds.append(cmd)
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    kws_provider = LiveKitKwsWakeWordProvider(
        models=["hello_moss"],
        threshold=0.50,
        cooldown_sec=0.5,
        models_dir=tmp_path,
        session_factory=lambda _spec, **_kw: _FakeLiveKitSession(trigger_rms=0.13, high_score=0.91),
    )

    turns_received: list[dict] = []
    barge_interrupted = False
    turn_done = asyncio.Event()
    reply_started = asyncio.Event()
    tts_cancel_gate = asyncio.Event()

    async def fake_turn(_runtime, *, audio_bytes, **kwargs):
        turns_received.append({"audio_bytes": audio_bytes, **kwargs})
        if len(turns_received) == 1:
            # First turn triggers a long TTS playback so we can test IPDnet2 DOA double-talk barge-in!
            kwargs["on_reply"]("讲个故事", "从前有座山...")
            return {
                "woken": True,
                "transcript": "讲个故事",
                "reply": "从前有座山...",
                "tts_chunks": [{"audio_b64": "", "mime_type": "audio/wav"}],
            }
        kwargs["on_reply"]("停一下", "好的")
        turn_done.set()
        return {"woken": True, "transcript": "停一下", "reply": "好的", "tts_chunks": []}

    def fake_interrupt_tts() -> None:
        nonlocal barge_interrupted
        barge_interrupted = True
        tts_cancel_gate.set()

    cfg = VoiceConfig(
        vad_provider="energy_vad",
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        wake_word_enabled=True,
        wake_word_provider="livekit_kws",
        livekit_kws_threshold=0.50,
        wake_word_reply_enabled=False,
        audio_input_channel="6ch",
        doa_enabled=True,
        doa_provider="ipdnet2_onnx",
        doa_angle_offset_deg=10.0,
        doa_barge_in_enabled=True,
        doa_barge_in_frames=3,
        doa_barge_in_grace_sec=0.0,
        barge_in_enabled=True,
        hardware_playback_enabled=True,
        playback_volume_percent=80,
    )
    pipeline = SimpleNamespace(
        config=cfg,
        wake_provider=kws_provider,
        process_voice_turn=fake_turn,
        interrupt_tts=fake_interrupt_tts,
    )

    events: list[tuple[str, dict]] = []
    bus = Mock()
    bus.publish_threadsafe.side_effect = lambda topic, payload, **_kw: events.append((topic, payload))

    fake_engine = _FakeDoaEngine(active_rms_thresh=0.05, raw_azi_deg=45.0)
    hw = HardwareAudioController(
        bus,
        processor_6ch_factory=lambda _c: ReSpeaker6ChProcessor(fake_engine, angle_offset_deg=10.0),
    )

    # Mock play_tts_chunks so it holds `playing=True` until interrupted by DOA barge-in
    async def fake_play_tts_chunks(*_args, **_kwargs):
        reply_started.set()
        await asyncio.wait_for(tts_cancel_gate.wait(), timeout=3.0)

    hw.play_tts_chunks = fake_play_tts_chunks  # type: ignore[method-assign]
    hw._listening = True
    loop_task = asyncio.create_task(
        hw._listen_loop(Mock(), pipeline, "", "", "sess_6ch", input_channel="6ch")
    )

    def _frame6(ch1_amp: int, mic4_amp: int, n_samples: int) -> bytes:
        arr = np.zeros((n_samples, 6), dtype=np.int16)
        t = np.arange(n_samples, dtype=np.float32) / SAMPLE_RATE
        carrier = np.sin(2.0 * np.pi * 500.0 * t) * math.sqrt(2.0)
        if ch1_amp:
            arr[:, 0] = np.clip(np.round(carrier * ch1_amp), -32768, 32767).astype(np.int16)
        if mic4_amp:
            sig = np.clip(np.round(carrier * mic4_amp), -32768, 32767).astype(np.int16)
            arr[:, 2:6] = sig[:, None]
        return arr.tobytes()

    try:
        # 1. Lead-in speech onset ("Hello..." 100ms on CH3..6 -> populates IPDnet2 DOA at 55 deg)
        #    followed by wake word peak ("...MOSS" on CH3..6 -> D&S triggers KWS, while CH1 stays 0!)
        lead_6ch = _frame6(0, 1800, 1600)
        wake_6ch = _frame6(0, 5000, LIVEKIT_KWS_FRAME_SAMPLES * 2)
        # 2. First command speech on CH1 + CH3..6 -> triggers Turn 1 & starts long TTS playback
        cmd1_6ch = _frame6(2200, 3500, FRAME_BYTES // 2) * 16
        sil_6ch = _frame6(0, 0, FRAME_BYTES // 2) * 14
        reader.feed_data(lead_6ch + wake_6ch + _frame6(0, 0, FRAME_BYTES // 2) * 3 + cmd1_6ch + sil_6ch)

        await asyncio.wait_for(reply_started.wait(), timeout=3.0)
        assert hw._doa_source == "ipdnet2_onnx"
        assert hw._last_wake_doa_deg == 55  # 45 + 10 deg offset
        assert turns_received[0]["doa_deg"] == 55

        # 3a. During TTS playback: loud CH1 residual echo (amp=3000) WITHOUT IPDnet2 human speech
        #     on CH3..6 (amp=200 < DOA thresh) MUST NOT self-interrupt playback via VAD or KWS!
        echo_only_6ch = _frame6(3000, 200, FRAME_BYTES // 2) * 10
        reader.feed_data(echo_only_6ch)
        await asyncio.sleep(0.15)
        assert barge_interrupted is False
        assert hw._doa_barge_in_count == 0
        assert hw._wake_count == 1

        # 3b. During TTS playback: non-wake-word speech ("停一下") has CH1 heavily AES-ducked (amp=50 < VAD 450)
        #     and does NOT trigger KWS (amp=3000 < KWS 0.13*32768=4260),
        #     but CH3..6 triggers 3x100ms IPDnet2 DOA streak -> MUST fire double-talk barge-in!
        barge_6ch = _frame6(50, 3000, 1600) * 4  # 400ms -> 4 consecutive IPDnet2 active frames
        # Follow immediately with clear CH1 speech (after playback stops!) + trailing silence for Turn 2
        cmd2_6ch = _frame6(2500, 3000, FRAME_BYTES // 2) * 16
        reader.feed_data(barge_6ch + cmd2_6ch + sil_6ch)

        await asyncio.wait_for(turn_done.wait(), timeout=3.0)
        assert barge_interrupted is True
        assert hw._doa_barge_in_count >= 1
        assert any(t == "voice.barge_in_triggered" and p.get("source") == "ipdnet2_doa" for t, p in events)
        assert any("--channels=6" in str(a) for a in spawned_cmds[0])
        assert any("--channel-map=aux0,aux1,aux2,aux3,aux4,aux5" in str(a) for a in spawned_cmds[0])
        assert len(turns_received) == 2
        assert turns_received[1]["doa_deg"] == 55
    finally:
        tts_cancel_gate.set()
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task


def test_barge_cluster_rejects_jumping_angles_and_high_mse_accepts_wraparound() -> None:
    eng = _FakeDoaEngine()
    proc = ReSpeaker6ChProcessor(eng)

    # 1. Jumping angles (diffuse echo / noise) -> MUST NOT trigger
    proc._recent_steps.extend([(10.0, 0.05, True), (140.0, 0.06, True), (260.0, 0.04, True)])
    ok, _deg, _mse, spread = proc.eval_barge_cluster(required_frames=3, max_mse=0.15, max_spread_deg=30.0)
    assert ok is False
    assert spread > 100.0

    # 2. High MSE (0.17 >= 0.15) -> MUST NOT trigger
    proc.clear_barge_history()
    proc._recent_steps.extend([(330.0, 0.08, True), (332.0, 0.09, True), (331.0, 0.17, True)])
    ok, _deg, max_m, _sp = proc.eval_barge_cluster(required_frames=3, max_mse=0.15, max_spread_deg=30.0)
    assert ok is False
    assert max_m == pytest.approx(0.17)

    # 3. Tight cluster across 0°/360° wraparound -> MUST trigger with accurate mean
    proc.clear_barge_history()
    proc._recent_steps.extend([(355.0, 0.03, True), (359.0, 0.04, True), (3.0, 0.05, True)])
    ok, mean_deg, max_m, spread = proc.eval_barge_cluster(required_frames=3, max_mse=0.15, max_spread_deg=30.0)
    assert ok is True
    assert spread == pytest.approx(8.0, abs=0.1)
    assert mean_deg is not None and (mean_deg >= 357.0 or mean_deg <= 1.0)

    # 4. Sliding 3-of-5 window: survives 2 transient motor-noise outlier frames while clustering 3 good frames
    proc.clear_barge_history()
    proc._recent_steps.extend(
        [
            (270.0, 0.09, True),
            (110.0, 0.21, True),  # motor spike (high mse + wrong angle)
            (273.0, 0.14, True),
            (272.0, 0.28, False),  # momentary dropout
            (268.0, 0.16, True),
        ]
    )
    ok_strict, _, _, _ = proc.eval_barge_cluster(required_frames=3, window_frames=3, max_mse=0.18, max_spread_deg=35.0)
    assert ok_strict is False
    ok_slide, mean_deg, max_m, spread = proc.eval_barge_cluster(
        required_frames=3, window_frames=5, max_mse=0.18, max_spread_deg=35.0
    )
    assert ok_slide is True
    assert mean_deg is not None and 268.0 <= mean_deg <= 273.0
    assert max_m == pytest.approx(0.16)
    assert spread == pytest.approx(5.0, abs=0.1)

    # 5. Sliding 3-of-5 window STILL rejects diffuse angles even when 4 frames pass MSE
    proc.clear_barge_history()
    proc._recent_steps.extend(
        [
            (10.0, 0.08, True),
            (95.0, 0.09, True),
            (180.0, 0.10, True),
            (265.0, 0.11, True),
            (310.0, 0.12, True),
        ]
    )
    ok_diff, _, _, _ = proc.eval_barge_cluster(required_frames=3, window_frames=5, max_mse=0.18, max_spread_deg=35.0)
    assert ok_diff is False


def test_build_capture_cmd_uses_direct_alsa_arecord_for_6ch_hw(monkeypatch) -> None:
    import shutil

    from rebot_agent.voice.audio_io import _build_capture_cmd

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    cmd = _build_capture_cmd(capture_channels=6, in_dev="hw:1,0", latency_msec=30)
    assert cmd[0] == "arecord"
    assert "-D" in cmd and "hw:1,0" in cmd
    assert "-c" in cmd and "6" in cmd
    assert "-r" in cmd and "16000" in cmd

    cmd_pa = _build_capture_cmd(capture_channels=6, in_dev="", latency_msec=30)
    assert cmd_pa[0] == "parecord"
    assert "--channels=6" in cmd_pa


def test_real_67mm_ipdnet2_onnx_model_loads_and_infers_if_present(tmp_path: Path) -> None:
    """Verify package-bundled 67mm INT8 streaming IPDnet2 ONNX model loads & infers from any CWD."""
    assert BUNDLED_DOA_MODEL_PATH.is_file(), f"Bundled model missing: {BUNDLED_DOA_MODEL_PATH}"
    # Even from an empty isolated root_dir / data_dir, resolve_doa_model_path falls back to bundled asset
    model_path = resolve_doa_model_path("", root_dir=tmp_path, data_dir=tmp_path / "data")
    assert model_path == BUNDLED_DOA_MODEL_PATH

    engine = IPDnet2ONNXDoaEngine(model_path, num_threads=2)
    step = engine.push_and_infer(np.zeros((1600, 4), dtype=np.float32))
    assert 0.0 <= step.raw_azi_deg < 360.0
    assert step.speech_detected is False
    assert step.mse > engine.mse_thresh


def test_resolve_doa_model_path_portable_fallbacks_and_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify portable resolution order: explicit/env > data_dir override > bundled voice asset."""
    monkeypatch.delenv("REBOT_DOA_MODEL_PATH", raising=False)
    empty_root = tmp_path / "work"
    empty_data = tmp_path / "isolated_data"
    empty_root.mkdir()

    # 1. Clean environment without data/models/doa -> falls back to bundled asset
    assert resolve_doa_model_path("", root_dir=empty_root, data_dir=empty_data) == BUNDLED_DOA_MODEL_PATH

    # 2. Bare bundled filename resolves cleanly to bundled asset
    assert (
        resolve_doa_model_path("ipdnet2_67mm_stream_int8.onnx", root_dir=empty_root, data_dir=empty_data)
        == BUNDLED_DOA_MODEL_PATH
    )

    # 3. Runtime override placed under data_dir/models/doa/ takes priority over bundled asset
    custom_override = empty_data / "models" / "doa" / "ipdnet2_67mm_stream_int8.onnx"
    custom_override.parent.mkdir(parents=True, exist_ok=True)
    custom_override.write_bytes(b"fake-override")
    assert resolve_doa_model_path("", root_dir=empty_root, data_dir=empty_data) == custom_override

    # 4. REBOT_DOA_MODEL_PATH env var with $VAR expansion overrides default search
    env_model = tmp_path / "custom_env_dir" / "my_doa.onnx"
    env_model.parent.mkdir(parents=True, exist_ok=True)
    env_model.write_bytes(b"fake-env")
    monkeypatch.setenv("CUSTOM_DOA_DIR", str(env_model.parent))
    monkeypatch.setenv("REBOT_DOA_MODEL_PATH", "$CUSTOM_DOA_DIR/my_doa.onnx")
    assert resolve_doa_model_path("", root_dir=empty_root, data_dir=empty_data) == env_model

    # 5. Explicit missing filename does NOT silently load bundled asset
    monkeypatch.delenv("REBOT_DOA_MODEL_PATH", raising=False)
    missing = resolve_doa_model_path("nonexistent_custom.onnx", root_dir=empty_root, data_dir=empty_data)
    assert not missing.is_file()
    assert missing == empty_root / "nonexistent_custom.onnx"


def test_6ch_processor_ds_speech_source_survives_crushed_ch1_and_soft_clips() -> None:
    """Verify default `ds` speech routing delivers boosted D&S audio even if CH1 (8,0) is muted by AES/NS."""
    eng = _FakeDoaEngine(active_rms_thresh=0.05, raw_azi_deg=0.0)
    proc_ds = ReSpeaker6ChProcessor(eng, speech_source="ds", speech_gain=3.5)
    proc_ch1 = ReSpeaker6ChProcessor(_FakeDoaEngine(active_rms_thresh=0.05, raw_azi_deg=0.0), speech_source="ch1")

    # CH1 completely crushed to 0 (simulating XVF3800 NS/AES during mechanical arm motion), CH3..6 active
    arr = np.zeros((1600, 6), dtype=np.int16)
    t = np.arange(1600, dtype=np.float32) / SAMPLE_RATE
    tone = (np.sin(2.0 * np.pi * 600.0 * t) * 2000.0).astype(np.int16)
    arr[:, 2:6] = tone[:, None]
    raw = arr.tobytes()

    # Feed 2 chunks so streaming STFT overlap-add reaches steady state
    proc_ds.process_frame(raw)
    res_ds = proc_ds.process_frame(raw)
    proc_ch1.process_frame(raw)
    res_ch1 = proc_ch1.process_frame(raw)

    ds_speech = np.frombuffer(res_ds.speech_pcm, dtype=np.int16).astype(np.float32)
    ds_kws = np.frombuffer(res_ds.kws_pcm, dtype=np.int16).astype(np.float32)
    ch1_speech = np.frombuffer(res_ch1.speech_pcm, dtype=np.int16).astype(np.float32)

    assert res_ds.ch1_rms == pytest.approx(0.0)
    assert float(np.sqrt(np.mean(ch1_speech ** 2))) == pytest.approx(0.0)
    # D&S speech is ~3.5x stronger than raw D&S KWS and completely unaffected by CH1=0
    assert float(np.sqrt(np.mean(ds_speech ** 2))) > float(np.sqrt(np.mean(ds_kws ** 2))) * 2.5

    # Verify 120Hz HPF strongly attenuates low-frequency 40Hz motor rumble while passing 600Hz speech
    rumble = (np.sin(2.0 * np.pi * 40.0 * t) * 2000.0).astype(np.int16)
    arr_low = np.zeros((1600, 6), dtype=np.int16)
    arr_low[:, 2:6] = rumble[:, None]
    proc_hpf = ReSpeaker6ChProcessor(_FakeDoaEngine(active_rms_thresh=0.05, raw_azi_deg=0.0), speech_hpf_hz=120.0)
    proc_hpf.process_frame(arr_low.tobytes())
    res_low = proc_hpf.process_frame(arr_low.tobytes())
    low_rms = float(np.sqrt(np.mean(np.frombuffer(res_low.speech_pcm, dtype=np.int16).astype(np.float32) ** 2)))
    speech_rms = float(np.sqrt(np.mean(ds_speech ** 2)))
    assert low_rms < speech_rms * 0.25


@pytest.mark.asyncio
async def test_empty_stt_and_short_glitch_do_not_set_error_banner(monkeypatch) -> None:
    """Short noise glitches are dropped before STT, and empty STT transcripts never set `_last_error`."""
    reader = asyncio.StreamReader()

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = reader
            self.stderr = asyncio.StreamReader()
            self.returncode = None

        def terminate(self) -> None:
            self.returncode = 0

        async def wait(self) -> int:
            self.returncode = 0
            return 0

    async def fake_exec(*_cmd, **_kwargs):
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    transcribe_calls = 0
    stt_done = asyncio.Event()

    async def fake_transcribe(_wav_bytes: bytes):
        nonlocal transcribe_calls
        transcribe_calls += 1
        stt_done.set()
        return SimpleNamespace(text="")

    cfg = VoiceConfig(
        vad_provider="energy_vad",
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        wake_word_enabled=False,
        audio_input_channel="mono",
        doa_enabled=False,
        hardware_playback_enabled=False,
    )
    pipeline = SimpleNamespace(
        config=cfg,
        transcribe=fake_transcribe,
    )

    hw = HardwareAudioController(Mock())
    hw._listening = True
    loop_task = asyncio.create_task(
        hw._listen_loop(Mock(), pipeline, "", "", "sess_empty_stt", input_channel="mono")
    )

    def _mono(amp: int, n_frames: int) -> bytes:
        return np.full((FRAME_BYTES // 2) * n_frames, amp, dtype=np.int16).tobytes()

    try:
        # 1. Brief 2-frame noise blip (< min_active_speech_frames=5) -> silently dropped, 0 STT calls
        reader.feed_data(_mono(2000, 2) + _mono(0, 14))
        await asyncio.sleep(0.15)
        assert transcribe_calls == 0
        assert hw._last_error == ""

        # 2. Longer speech-like noise whose STT returns "" -> returns cleanly to listening with NO error!
        reader.feed_data(_mono(2000, 12) + _mono(0, 14))
        await asyncio.wait_for(stt_done.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        assert transcribe_calls == 1
        assert hw._last_error == ""
        assert hw._state == "listening"
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task


@pytest.mark.asyncio
async def test_awake_window_never_expires_during_llm_thinking_before_tts_barge_in(
    monkeypatch, tmp_path: Path
) -> None:
    """Regression test: if STT+LLM thinking runs past awake_until_mono, `_awake_until_mono` MUST stay
    alive so DOA barge-in works during the subsequent TTS reply and KWS does not re-arm and play chime.
    """
    reader = asyncio.StreamReader()

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = reader
            self.stderr = asyncio.StreamReader()
            self.returncode = None

        def terminate(self) -> None:
            self.returncode = 0

        async def wait(self) -> int:
            self.returncode = 0
            return 0

    async def fake_exec(*_cmd, **_kwargs):
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    kws_provider = LiveKitKwsWakeWordProvider(
        models=["hello_moss"],
        threshold=0.30,
        cooldown_sec=0.2,
        models_dir=tmp_path,
        session_factory=lambda _spec, **_kw: _FakeLiveKitSession(trigger_rms=0.13, high_score=0.90),
    )

    llm_started = asyncio.Event()
    allow_llm_finish = asyncio.Event()
    reply_started = asyncio.Event()
    tts_cancel_gate = asyncio.Event()
    barge_interrupted = False

    async def fake_turn(_runtime, *, audio_bytes, **kwargs):
        llm_started.set()
        await asyncio.wait_for(allow_llm_finish.wait(), timeout=3.0)
        kwargs["on_reply"]("讲个长故事", "从前...")
        return {
            "woken": True,
            "transcript": "讲个长故事",
            "reply": "从前...",
            "tts_chunks": [{"audio_b64": "", "mime_type": "audio/wav"}],
        }

    def fake_interrupt() -> None:
        nonlocal barge_interrupted
        barge_interrupted = True
        tts_cancel_gate.set()

    cfg = VoiceConfig(
        vad_provider="energy_vad",
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        wake_word_enabled=True,
        wake_word_provider="livekit_kws",
        livekit_kws_threshold=0.30,
        wake_word_session_timeout_sec=2.0,
        wake_word_reply_enabled=False,
        audio_input_channel="6ch",
        doa_enabled=True,
        doa_provider="ipdnet2_onnx",
        doa_barge_in_enabled=True,
        doa_barge_in_frames=3,
        doa_barge_in_window_frames=5,
        doa_barge_in_grace_sec=0.0,
        barge_in_enabled=True,
        hardware_playback_enabled=True,
        playback_volume_percent=80,
    )
    pipeline = SimpleNamespace(
        config=cfg,
        wake_provider=kws_provider,
        process_voice_turn=fake_turn,
        interrupt_tts=fake_interrupt,
    )

    hw = HardwareAudioController(
        Mock(),
        processor_6ch_factory=lambda _c: ReSpeaker6ChProcessor(
            _FakeDoaEngine(active_rms_thresh=0.05, raw_azi_deg=45.0)
        ),
    )

    async def fake_play_tts_chunks(*_args, **_kwargs):
        reply_started.set()
        await asyncio.wait_for(tts_cancel_gate.wait(), timeout=3.0)

    hw.play_tts_chunks = fake_play_tts_chunks  # type: ignore[method-assign]
    hw._listening = True
    loop_task = asyncio.create_task(
        hw._listen_loop(Mock(), pipeline, "", "", "sess_awake_llm", input_channel="6ch")
    )

    def _tone6(amp: int, n_samples: int) -> bytes:
        arr = np.zeros((n_samples, 6), dtype=np.int16)
        if amp:
            t = np.arange(n_samples, dtype=np.float32) / SAMPLE_RATE
            sig = np.clip(np.round(np.sin(2.0 * np.pi * 500.0 * t) * math.sqrt(2.0) * amp), -32768, 32767).astype(
                np.int16
            )
            arr[:, 2:6] = sig[:, None]
        return arr.tobytes()

    try:
        # Wake + speak command
        reader.feed_data(
            _tone6(5000, LIVEKIT_KWS_FRAME_SAMPLES * 2)
            + _tone6(0, FRAME_BYTES // 2) * 2
            + _tone6(3500, FRAME_BYTES // 2) * 16
            + _tone6(0, FRAME_BYTES // 2) * 14
        )
        await asyncio.wait_for(llm_started.wait(), timeout=3.0)
        # Simulate LLM taking longer than the awake window: force expiry clock while turn is active
        hw._awake_until_mono = hw._awake_until_mono - 100.0
        # Feed idle frames while LLM is still thinking -> must NOT wipe _awake_until_mono to 0.0!
        reader.feed_data(_tone6(0, FRAME_BYTES // 2) * 6)
        await asyncio.sleep(0.1)
        assert hw._awake_until_mono > 0.0

        # Let LLM finish and start TTS playback
        allow_llm_finish.set()
        await asyncio.wait_for(reply_started.wait(), timeout=3.0)

        # Speak loud barge-in during playback (amp=5000 would ALSO trip KWS if KWS were wrongly armed!)
        reader.feed_data(_tone6(5000, 1600) * 4)
        await asyncio.wait_for(tts_cancel_gate.wait(), timeout=3.0)
        assert barge_interrupted is True
        assert hw._doa_barge_in_count == 1
        assert hw._wake_count == 1  # KWS MUST NOT have re-armed and played wake chime!
    finally:
        allow_llm_finish.set()
        tts_cancel_gate.set()
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task


@pytest.mark.asyncio
async def test_wake_word_only_barge_in_mode_ignores_speech_and_allows_kws_interrupt(
    monkeypatch, tmp_path: Path
) -> None:
    """In `barge_in_mode='wake_word'`, non-wake speech (even strong DOA + VAD) MUST NOT interrupt
    playback, while a real wake word (KWS + DOA) MUST interrupt playback cleanly.
    """
    reader = asyncio.StreamReader()

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = reader
            self.stderr = asyncio.StreamReader()
            self.returncode = None

        def terminate(self) -> None:
            self.returncode = 0

        async def wait(self) -> int:
            self.returncode = 0
            return 0

    async def fake_exec(*_cmd, **_kwargs):
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    kws_provider = LiveKitKwsWakeWordProvider(
        models=["hello_moss"],
        threshold=0.30,
        cooldown_sec=0.2,
        models_dir=tmp_path,
        session_factory=lambda _spec, **_kw: _FakeLiveKitSession(trigger_rms=0.13, high_score=0.90),
    )

    reply_started = asyncio.Event()
    tts_cancel_gate = asyncio.Event()
    barge_interrupted = False

    async def fake_turn(_runtime, *, audio_bytes, **kwargs):
        kwargs["on_reply"]("讲个故事", "从前...")
        return {
            "woken": True,
            "transcript": "讲个故事",
            "reply": "从前...",
            "tts_chunks": [{"audio_b64": "", "mime_type": "audio/wav"}],
        }

    def fake_interrupt() -> None:
        nonlocal barge_interrupted
        barge_interrupted = True
        tts_cancel_gate.set()

    cfg = VoiceConfig(
        vad_provider="energy_vad",
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        wake_word_enabled=True,
        wake_word_provider="livekit_kws",
        livekit_kws_threshold=0.30,
        wake_word_reply_enabled=False,
        audio_input_channel="6ch",
        doa_enabled=True,
        doa_provider="ipdnet2_onnx",
        doa_barge_in_enabled=True,
        doa_barge_in_grace_sec=0.0,
        barge_in_enabled=True,
        barge_in_mode="wake_word",
        hardware_playback_enabled=True,
        playback_volume_percent=80,
    )
    pipeline = SimpleNamespace(
        config=cfg,
        wake_provider=kws_provider,
        process_voice_turn=fake_turn,
        interrupt_tts=fake_interrupt,
    )

    hw = HardwareAudioController(
        Mock(),
        processor_6ch_factory=lambda _c: ReSpeaker6ChProcessor(
            _FakeDoaEngine(active_rms_thresh=0.05, raw_azi_deg=45.0)
        ),
    )

    async def fake_play_tts_chunks(*_args, **_kwargs):
        reply_started.set()
        await asyncio.wait_for(tts_cancel_gate.wait(), timeout=3.0)

    hw.play_tts_chunks = fake_play_tts_chunks  # type: ignore[method-assign]
    hw._listening = True
    loop_task = asyncio.create_task(
        hw._listen_loop(Mock(), pipeline, "", "", "sess_wake_barge", input_channel="6ch")
    )

    def _tone6(amp: int, n_samples: int) -> bytes:
        arr = np.zeros((n_samples, 6), dtype=np.int16)
        if amp:
            t = np.arange(n_samples, dtype=np.float32) / SAMPLE_RATE
            sig = np.clip(np.round(np.sin(2.0 * np.pi * 500.0 * t) * math.sqrt(2.0) * amp), -32768, 32767).astype(
                np.int16
            )
            arr[:, 0] = sig
            arr[:, 2:6] = sig[:, None]
        return arr.tobytes()

    try:
        # 1. Wake + speak command -> starts long TTS playback
        reader.feed_data(
            _tone6(5000, LIVEKIT_KWS_FRAME_SAMPLES * 2)
            + _tone6(0, FRAME_BYTES // 2) * 2
            + _tone6(3000, FRAME_BYTES // 2) * 16
            + _tone6(0, FRAME_BYTES // 2) * 14
        )
        await asyncio.wait_for(reply_started.wait(), timeout=3.0)
        assert hw._wake_count == 1

        # 2. During playback: strong non-wake speech (amp=3000 -> active DOA + VAD, below KWS 4260)
        #    MUST NOT interrupt playback in `wake_word` mode! (Sleep > cooldown_sec=0.2 before step 3)
        reader.feed_data(_tone6(3000, 1600) * 5)
        await asyncio.sleep(0.25)
        assert barge_interrupted is False
        assert hw._doa_barge_in_count == 0
        assert hw._wake_count == 1

        # 3. During playback: real wake word (amp=5000 >= KWS trigger) -> MUST interrupt playback!
        reader.feed_data(_tone6(5000, LIVEKIT_KWS_FRAME_SAMPLES * 2))
        await asyncio.wait_for(tts_cancel_gate.wait(), timeout=3.0)
        assert barge_interrupted is True
        assert hw._doa_barge_in_count == 0
        assert hw._wake_count == 2
    finally:
        tts_cancel_gate.set()
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task


def test_6ch_doa_holds_last_speech_angle_in_silence_and_smooths_wraparound() -> None:
    """DOA reading must not flash random noise angles during silence, and must smoothly track speech."""

    class _SeqDoaEngine:
        def __init__(self, seq: list[tuple[float, float, bool]]) -> None:
            self.mic_pos = DEFAULT_67MM_MIC_POS.copy()
            self.chunk_samples = 1600
            self.mse_thresh = 0.23
            self._seq = list(seq)
            self._idx = 0

        def reset_state(self) -> None:
            self._idx = 0

        def push_and_infer(
            self,
            _chunk_4ch: np.ndarray,
            *,
            angle_offset_deg: float = 0.0,
            flip_sign: bool = False,
            mse_thresh: float | None = None,
        ) -> IPDnet2DoaStep:
            raw, mse, det = self._seq[min(self._idx, len(self._seq) - 1)]
            self._idx += 1
            adj = ((-raw if flip_sign else raw) + float(angle_offset_deg)) % 360.0
            return IPDnet2DoaStep(
                raw_azi_deg=raw,
                adjusted_azi_deg=adj,
                mse=mse,
                speech_detected=det,
                infer_ms=1.0,
                tracks=[(raw, mse)],
            )

    seq = [
        (135.0, 0.40, False),  # initial silence noise -> should display None (no bogus jump)
        (358.0, 0.05, True),   # speech onset -> snaps immediately to 358°
        (2.0, 0.04, True),     # wraparound +4° -> circular EMA moves gently across 0° (359° or 0°)
        (180.0, 0.39, False),  # silence noise -> MUST HOLD smoothed speech angle, NOT jump to 180°!
        (45.0, 0.41, False),   # more silence noise -> MUST STILL HOLD!
    ]
    proc = ReSpeaker6ChProcessor(_SeqDoaEngine(seq))
    dummy = np.zeros((1600, 6), dtype=np.int16).tobytes()

    r0 = proc.process_frame(dummy).doa_reading
    assert r0 is not None and r0.speech_detected is False
    assert r0.doa_deg is None and r0.adjusted_doa_deg is None

    r1 = proc.process_frame(dummy).doa_reading
    assert r1 is not None and r1.speech_detected is True
    assert r1.adjusted_doa_deg == 358

    r2 = proc.process_frame(dummy).doa_reading
    assert r2 is not None and r2.speech_detected is True
    assert r2.adjusted_doa_deg in (359, 0)  # 358 + 0.35 * (+4) = 359.4 -> 359

    r3 = proc.process_frame(dummy).doa_reading
    assert r3 is not None and r3.speech_detected is False
    assert r3.adjusted_doa_deg == r2.adjusted_doa_deg  # held cleanly, did NOT jump to 180!

    r4 = proc.process_frame(dummy).doa_reading
    assert r4 is not None and r4.speech_detected is False
    assert r4.adjusted_doa_deg == r2.adjusted_doa_deg  # still held, did NOT jump to 45!


@pytest.mark.asyncio
async def test_save_stt_audio_persists_wav_and_manifest_per_session(monkeypatch, tmp_path: Path) -> None:
    """When `save_stt_audio_enabled=True`, every utterance dispatched to STT (including empty STT)
    is saved as an exact 16kHz WAV file alongside a `manifest.jsonl` metadata log under a session dir.
    """
    import json
    import wave

    reader = asyncio.StreamReader()

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = reader
            self.stderr = asyncio.StreamReader()
            self.returncode = None

        def terminate(self) -> None:
            self.returncode = 0

        async def wait(self) -> int:
            self.returncode = 0
            return 0

    async def fake_exec(*_cmd, **_kwargs):
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    transcripts = iter(["你好测试", ""])
    done_second = asyncio.Event()
    received_wavs: list[bytes] = []

    async def fake_transcribe(wav_bytes: bytes):
        received_wavs.append(wav_bytes)
        txt = next(transcripts)
        if len(received_wavs) == 2:
            done_second.set()
        return SimpleNamespace(text=txt)

    async def fake_turn(_runtime, *, stt_result, **kwargs):
        kwargs["on_reply"](stt_result.text, "收到")
        return {"woken": True, "transcript": stt_result.text, "reply": "收到", "tts_chunks": []}

    out_root = tmp_path / "stt_recs"
    cfg = VoiceConfig(
        vad_provider="energy_vad",
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        wake_word_enabled=False,
        audio_input_channel="mono",
        doa_enabled=False,
        hardware_playback_enabled=False,
        save_stt_audio_enabled=True,
        save_stt_audio_dir=str(out_root),
    )
    pipeline = SimpleNamespace(
        config=cfg,
        transcribe=fake_transcribe,
        process_voice_turn=fake_turn,
    )

    hw = HardwareAudioController(Mock())
    hw._listening = True
    loop_task = asyncio.create_task(
        hw._listen_loop(Mock(), pipeline, "", "", "demo_sess", input_channel="mono")
    )

    def _mono(amp: int, n_frames: int) -> bytes:
        return np.full((FRAME_BYTES // 2) * n_frames, amp, dtype=np.int16).tobytes()

    try:
        reader.feed_data(_mono(2200, 12) + _mono(0, 14) + _mono(1800, 10) + _mono(0, 14))
        await asyncio.wait_for(done_second.wait(), timeout=3.0)
        await asyncio.sleep(0.1)

        assert hw._stt_saved_count == 2
        session_dir = Path(hw._stt_recording_dir)
        assert session_dir.is_dir()
        assert session_dir.parent == out_root
        assert session_dir.name.endswith("_demo_sess")

        wav_files = sorted(session_dir.glob("*.wav"))
        assert len(wav_files) == 2
        assert wav_files[0].read_bytes() == received_wavs[0]
        assert wav_files[1].read_bytes() == received_wavs[1]
        with wave.open(str(wav_files[0]), "rb") as wf:
            assert wf.getframerate() == SAMPLE_RATE
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2

        manifest_lines = [
            json.loads(line)
            for line in (session_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(manifest_lines) == 2
        assert manifest_lines[0]["file"] == wav_files[0].name
        assert manifest_lines[0]["transcript"] == "你好测试"
        assert manifest_lines[1]["file"] == wav_files[1].name
        assert manifest_lines[1]["transcript"] == ""
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task


def test_mvdr_pem_beamformer_preserves_target_and_nulls_directional_interferer() -> None:
    """Verify StreamingMVDRBeamformer (S9c core) keeps ~0dB unity gain on target direction,
    deeply suppresses directional interference after R_nn warmup, and supports stateless rebeamform_block.
    """
    from rebot_agent.voice.ipdnet2_doa import (
        DEFAULT_67MM_MIC_POS,
        SpeechGatedLinearAGC,
        StreamingMVDRBeamformer,
    )

    def _plane_wave(mono: np.ndarray, azi_deg: float) -> np.ndarray:
        spec = np.fft.rfft(mono)
        freqs = np.fft.rfftfreq(len(mono), 1.0 / SAMPLE_RATE)
        rad = np.deg2rad(azi_deg)
        u = np.array([np.cos(rad), np.sin(rad), 0.0], dtype=np.float64)
        tau = DEFAULT_67MM_MIC_POS.astype(np.float64) @ u / 343.0
        ch4 = np.stack(
            [np.fft.irfft(spec * np.exp(1j * 2.0 * np.pi * freqs * tau[m]), n=len(mono)) for m in range(4)],
            axis=1,
        )
        return ch4.astype(np.float32)

    bf = StreamingMVDRBeamformer(mic_pos=DEFAULT_67MM_MIC_POS, enable_pem=True, pem_floor=0.28)
    rng = np.random.default_rng(7)
    noise_src = rng.normal(0.0, 0.05, 32000).astype(np.float32)
    t = np.arange(16000, dtype=np.float32) / SAMPLE_RATE
    target_src = (0.06 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)

    n4 = _plane_wave(noise_src, 135.0)
    t4 = _plane_wave(target_src, 0.0)

    # Warm up R_nn on pure 135-deg directional interferer
    for off in range(0, 16000, 480):
        bf.process(n4[off : off + 480], steer_deg=0.0, update_noise=True)

    # Evaluate target unity pass-through and interferer attenuation
    y_t = np.concatenate([bf.process(t4[off : off + 480], steer_deg=0.0, update_noise=False) for off in range(0, 14400, 480)])
    y_n = np.concatenate([bf.process(n4[16000 + off : 16000 + off + 480], steer_deg=0.0, update_noise=False) for off in range(0, 14400, 480)])

    t_gain_db = 20.0 * np.log10(np.sqrt(np.mean(y_t[2000:] ** 2)) / np.sqrt(np.mean(target_src[2000:14400] ** 2)))
    n_atten_db = 20.0 * np.log10(np.sqrt(np.mean(y_n[2000:] ** 2)) / np.sqrt(np.mean(noise_src[18000:30400] ** 2)))
    assert abs(t_gain_db) < 1.0
    assert n_atten_db < -12.0

    # Stateless rebeamform_block must match target length and suppress the interferer too
    y_re = bf.rebeamform_block(t4[:7200] + n4[16000:23200], steer_deg=0.0)
    assert y_re.shape == (7200,)
    # Compare SNR of rebeamformed signal vs raw CH3 (mic 0)
    in_corr = float(np.corrcoef(target_src[1000:6500], (t4 + n4[16000:32000])[1000:6500, 0])[0, 1])
    out_corr = float(np.corrcoef(target_src[1000:6500], y_re[1000:6500])[0, 1])
    assert out_corr > in_corr + 0.15

    # SpeechGatedLinearAGC freezes gain during silence and stays strictly linear below knee
    agc = SpeechGatedLinearAGC(target_rms=0.13, init_gain=4.5, max_gain=9.0, knee=0.72)
    quiet_motor = rng.normal(0.0, 0.008, 480).astype(np.float32)
    for _ in range(20):
        agc.process(quiet_motor, speech_active=False)
    assert agc.gain == pytest.approx(4.5)
    small_sig = np.full(480, 0.05, dtype=np.float32)
    out_lin = agc.apply_fixed(small_sig, gain=4.0)
    assert np.allclose(out_lin, 0.20, atol=1e-5)  # strictly linear below knee=0.72


def test_6ch_processor_default_mvdr_pem_and_rebeamform_preroll() -> None:
    """Default `mvdr_pem` mode (S9c) preserves KWS D&S output untouched while enhancing speech_pcm
    and supporting retroactive 4ch pre-roll re-beamforming.
    """
    eng = _FakeDoaEngine(active_rms_thresh=0.05, raw_azi_deg=0.0)
    proc = ReSpeaker6ChProcessor(eng)
    assert proc.speech_source == "mvdr_pem"
    assert proc.speech_mvdr is not None

    t = np.arange(1600, dtype=np.float32) / SAMPLE_RATE
    tone = (np.sin(2.0 * np.pi * 700.0 * t) * 2600.0).astype(np.int16)
    arr = np.zeros((1600, 6), dtype=np.int16)
    arr[:, 2:6] = tone[:, None]
    raw = arr.tobytes()

    proc.process_frame(raw)
    res = proc.process_frame(raw)
    assert res.steer_deg == pytest.approx(0.0)
    assert proc.last_active_raw_deg == pytest.approx(0.0)
    speech_rms = float(np.sqrt(np.mean(np.frombuffer(res.speech_pcm, dtype=np.int16).astype(np.float32) ** 2)))
    kws_rms = float(np.sqrt(np.mean(np.frombuffer(res.kws_pcm, dtype=np.int16).astype(np.float32) ** 2)))
    assert speech_rms > kws_rms * 2.5

    re = proc.rebeamform_preroll(raw, steer_deg=0.0)
    assert len(re) == 1600 * 2
    re_rms = float(np.sqrt(np.mean(np.frombuffer(re, dtype=np.int16).astype(np.float32) ** 2)))
    assert re_rms > kws_rms * 2.5

    # `ch1` mode returns empty bytes for rebeamform_preroll
    proc_ch1 = ReSpeaker6ChProcessor(_FakeDoaEngine(active_rms_thresh=0.05), speech_source="ch1")
    assert proc_ch1.rebeamform_preroll(raw, steer_deg=0.0) == b""


@pytest.mark.asyncio
async def test_6ch_retro_preroll_and_companion_6ch_wav_persistence(monkeypatch, tmp_path: Path) -> None:
    """In 6ch mode, verify retroactive pre-roll re-beamforming is invoked once DOA locks and that
    `save_stt_audio_enabled=True` persists both the mono STT WAV and companion raw `*_6ch.wav`.
    """
    import json
    import wave

    reader = asyncio.StreamReader()

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = reader
            self.stderr = asyncio.StreamReader()
            self.returncode = None

        def terminate(self) -> None:
            self.returncode = 0

        async def wait(self) -> int:
            self.returncode = 0
            return 0

    async def fake_exec(*_cmd, **_kwargs):
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    eng = _FakeDoaEngine(active_rms_thresh=0.04, raw_azi_deg=90.0)
    proc = ReSpeaker6ChProcessor(eng, speech_source="mvdr_pem", speech_gain=4.5, speech_hpf_hz=90.0)
    rebeam_calls: list[tuple[int, float | None]] = []
    orig_rebeam = proc.rebeamform_preroll

    def spy_rebeam(raw_6ch: bytes, steer_deg: float | None = None) -> bytes:
        rebeam_calls.append((len(raw_6ch), steer_deg))
        return orig_rebeam(raw_6ch, steer_deg)

    proc.rebeamform_preroll = spy_rebeam  # type: ignore[method-assign]

    done = asyncio.Event()

    async def fake_transcribe(_wav_bytes: bytes):
        done.set()
        return SimpleNamespace(text="把方块放到笔筒里")

    async def fake_turn(_runtime, *, stt_result, **kwargs):
        kwargs["on_reply"](stt_result.text, "好的")
        return {"woken": True, "transcript": stt_result.text, "reply": "好的", "tts_chunks": []}

    out_root = tmp_path / "stt_6ch_recs"
    cfg = VoiceConfig(
        vad_provider="energy_vad",
        vad_rms_threshold=450.0,
        vad_silence_sec=0.3,
        wake_word_enabled=False,
        audio_input_channel="6ch",
        audio_6ch_speech_source="mvdr_pem",
        audio_6ch_retro_preroll_ms=450,
        doa_enabled=True,
        hardware_playback_enabled=False,
        save_stt_audio_enabled=True,
        save_stt_audio_dir=str(out_root),
    )
    pipeline = SimpleNamespace(config=cfg, transcribe=fake_transcribe, process_voice_turn=fake_turn)
    hw = HardwareAudioController(Mock(), processor_6ch_factory=lambda _c: proc)
    hw._listening = True
    loop_task = asyncio.create_task(
        hw._listen_loop(Mock(), pipeline, "", "", "sess_6ch_s9c", input_channel="6ch")
    )

    def _chunk_6ch(amp: int, n_frames: int) -> bytes:
        n_samp = (FRAME_BYTES // 2) * n_frames
        arr = np.zeros((n_samp, 6), dtype=np.int16)
        if amp > 0:
            t = np.arange(n_samp, dtype=np.float32) / SAMPLE_RATE
            sig = (np.sin(2.0 * np.pi * 650.0 * t) * amp).astype(np.int16)
            arr[:, 2:6] = sig[:, None]
        return arr.tobytes()

    try:
        # 10 frames silence warmup + 16 frames speech (~480ms, triggers DOA + VAD) + 14 frames silence
        reader.feed_data(_chunk_6ch(0, 10) + _chunk_6ch(2500, 16) + _chunk_6ch(0, 14))
        await asyncio.wait_for(done.wait(), timeout=3.0)
        await asyncio.sleep(0.15)

        assert len(rebeam_calls) >= 1
        assert rebeam_calls[0][1] == pytest.approx(90.0)

        session_dir = Path(hw._stt_recording_dir)
        manifest = [
            json.loads(line)
            for line in (session_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(manifest) == 1
        assert manifest[0]["speech_source"] == "mvdr_pem"
        assert "file_6ch" in manifest[0]
        raw6_wav = session_dir / manifest[0]["file_6ch"]
        assert raw6_wav.is_file()
        with wave.open(str(raw6_wav), "rb") as wf:
            assert wf.getnchannels() == 6
            assert wf.getframerate() == SAMPLE_RATE
            assert wf.getsampwidth() == 2
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task


@pytest.mark.asyncio
async def test_save_stt_audio_default_relative_dir_respects_isolated_data_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Default `save_stt_audio_dir='data/stt_recordings'` must resolve inside `data_dir`, not CWD."""
    reader = asyncio.StreamReader()
    fake_proc = SimpleNamespace(stdout=reader, returncode=None, terminate=lambda: None, kill=lambda: None)

    async def fake_spawn(*_args, **_kwargs):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)

    done = asyncio.Event()

    async def fake_transcribe(_wav: bytes, **_kwargs):
        return SimpleNamespace(text="hello", confidence=0.95, latency_ms=10.0)

    async def fake_turn(_text: str, **_kwargs):
        done.set()
        return {"reply_text": "ok", "tts_chunks": []}

    isolated_data = tmp_path / "isolated_data"
    cfg = VoiceConfig(
        vad_provider="energy_vad",
        vad_rms_threshold=200.0,
        vad_silence_sec=0.18,
        vad_min_speech_sec=0.12,
        wake_word_enabled=False,
        audio_input_channel="mono",
        doa_enabled=False,
        hardware_playback_enabled=False,
        save_stt_audio_enabled=True,
        save_stt_audio_dir="data/stt_recordings",
    )
    pipeline = SimpleNamespace(
        config=cfg,
        transcribe=fake_transcribe,
        process_voice_turn=fake_turn,
        _data_dir=isolated_data,
        _root_dir=tmp_path,
    )
    hw = HardwareAudioController(Mock(), data_dir=isolated_data, root_dir=tmp_path)
    hw._listening = True
    loop_task = asyncio.create_task(
        hw._listen_loop(Mock(), pipeline, "", "", "sess_isolated", input_channel="mono")
    )

    def _chunk_mono(amp: int, n_frames: int) -> bytes:
        n_samp = (FRAME_BYTES // 2) * n_frames
        if amp <= 0:
            return bytes(n_samp * 2)
        t = np.arange(n_samp, dtype=np.float32) / SAMPLE_RATE
        return (np.sin(2.0 * np.pi * 650.0 * t) * amp).astype(np.int16).tobytes()

    try:
        reader.feed_data(_chunk_mono(0, 4) + _chunk_mono(2500, 10) + _chunk_mono(0, 12))
        await asyncio.wait_for(done.wait(), timeout=3.0)
        await asyncio.sleep(0.15)
        rec_dir = Path(hw._stt_recording_dir)
        assert rec_dir.is_dir()
        assert rec_dir.parent == isolated_data / "stt_recordings"
        assert (rec_dir / "manifest.jsonl").is_file()
    finally:
        loop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop_task

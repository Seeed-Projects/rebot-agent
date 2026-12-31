"""Unit tests for AudioFocusManager, MprisAudioFocusBackend, and PipeWireFallbackFocusBackend."""

from __future__ import annotations

import os
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest

from rebot_agent.core.event_bus import EventBus
from rebot_agent.voice.audio_focus import (
    PAPLAY_CLIENT_NAME,
    PAPLAY_STREAM_NAME,
    AudioFocusManager,
    FocusLease,
    MprisAudioFocusBackend,
    PipeWireFallbackFocusBackend,
    _parse_busctl_mpris_names,
    _parse_gdbus_mpris_names,
    parse_pactl_sink_inputs,
)
from rebot_agent.voice.audio_io import HardwareAudioController

SAMPLE_BUSCTL_LIST = """\
org.freedesktop.DBus                                     900 dbus-daemon     stringwind -             -                 - -
org.mpris.MediaPlayer2.edge.instance7825                7825 msedge          stringwind :1.125        user@1000.service - -
org.mpris.MediaPlayer2.netease-cloud-music              9102 netease-cloud   stringwind :1.210        user@1000.service - -
org.mpris.MediaPlayer2.vlc                              9300 vlc             stringwind :1.250        user@1000.service - -
"""

SAMPLE_PACTL_SINK_INPUTS = f"""\
Sink Input #101
\tDriver: PipeWire
\tSink: 8310
\tCorked: no
\tMute: no
\tProperties:
\t\tapplication.name = "Audacity"
\t\tmedia.name = "Playback"
\t\tapplication.process.id = "42001"

Sink Input #102
\tDriver: PipeWire
\tSink: 8310
\tCorked: no
\tMute: no
\tProperties:
\t\tapplication.name = "{PAPLAY_CLIENT_NAME}"
\t\tmedia.name = "{PAPLAY_STREAM_NAME}"
\t\tapplication.process.id = "42002"

Sink Input #103
\tDriver: PipeWire
\tSink: 8310
\tCorked: no
\tMute: yes
\tProperties:
\t\tapplication.name = "Google Chrome"
\t\tmedia.name = "Muted Tab"
\t\tapplication.process.id = "42003"

Sink Input #104
\tDriver: PipeWire
\tSink: 8310
\tCorked: yes
\tMute: no
\tProperties:
\t\tapplication.name = "VLC media player"
\t\tmedia.name = "Paused Track"
\t\tapplication.process.id = "42004"

Sink Input #105
\tDriver: PipeWire
\tSink: 8310
\tCorked: no
\tMute: no
\tProperties:
\t\tapplication.name = "Chromium"
\t\tmedia.name = "AudioStream"
\t\tapplication.process.id = "7999"

Sink Input #106
\tDriver: PipeWire
\tSink: 8310
\tCorked: no
\tMute: no
\tProperties:
\t\tapplication.name = "ffplay"
\t\tmedia.name = "own.wav"
\t\tapplication.process.id = "{os.getpid()}"
"""


def test_mpris_and_pactl_parsers() -> None:
    busctl_players = _parse_busctl_mpris_names(SAMPLE_BUSCTL_LIST)
    assert busctl_players == [
        ("org.mpris.MediaPlayer2.edge.instance7825", 7825),
        ("org.mpris.MediaPlayer2.netease-cloud-music", 9102),
        ("org.mpris.MediaPlayer2.vlc", 9300),
    ]

    gdbus_raw = "(['org.freedesktop.DBus', 'org.mpris.MediaPlayer2.chrome.instance12', 'org.mpris.MediaPlayer2.mpv'],)"
    assert _parse_gdbus_mpris_names(gdbus_raw) == [
        ("org.mpris.MediaPlayer2.chrome.instance12", None),
        ("org.mpris.MediaPlayer2.mpv", None),
    ]

    entries = parse_pactl_sink_inputs(SAMPLE_PACTL_SINK_INPUTS)
    assert [e["id"] for e in entries] == [101, 102, 103, 104, 105, 106]
    assert entries[0]["application_name"] == "Audacity"
    assert entries[2]["muted"] is True
    assert entries[3]["corked"] is True


def test_mpris_backend_pauses_only_playing_and_resumes_only_if_still_paused() -> None:
    backend = MprisAudioFocusBackend()
    status_by_bus = {
        "org.mpris.MediaPlayer2.edge.instance7825": "Playing",
        "org.mpris.MediaPlayer2.netease-cloud-music": "Playing",
        "org.mpris.MediaPlayer2.vlc": "Paused",
    }
    identity_by_bus = {
        "org.mpris.MediaPlayer2.edge.instance7825": "Microsoft Edge",
        "org.mpris.MediaPlayer2.netease-cloud-music": "NetEase Cloud Music",
        "org.mpris.MediaPlayer2.vlc": "VLC media player",
    }
    method_calls: list[tuple[str, str]] = []

    def fake_check_output(cmd: list[str], **_kwargs: object) -> str:
        if cmd[:4] == ["busctl", "--user", "--no-legend", "list"]:
            return SAMPLE_BUSCTL_LIST
        if cmd[:3] == ["busctl", "--user", "get-property"]:
            bus, _obj, _iface, prop = cmd[3], cmd[4], cmd[5], cmd[6]
            if prop == "PlaybackStatus":
                return f's "{status_by_bus[bus]}"\n'
            if prop == "CanPause":
                return "b true\n"
            if prop == "Identity":
                return f's "{identity_by_bus[bus]}"\n'
        raise AssertionError(f"Unexpected check_output cmd: {cmd}")

    def fake_run(cmd: list[str], **_kwargs: object) -> CompletedProcess[str]:
        if cmd[:3] == ["busctl", "--user", "call"]:
            bus, method = cmd[3], cmd[6]
            method_calls.append((bus, method))
            if method == "Pause":
                status_by_bus[bus] = "Paused"
            elif method == "Play":
                status_by_bus[bus] = "Playing"
            return CompletedProcess(cmd, 0)
        raise AssertionError(f"Unexpected run cmd: {cmd}")

    with (
        patch("rebot_agent.voice.audio_focus.shutil.which", side_effect=lambda x: "/usr/bin/busctl" if x == "busctl" else None),
        patch("rebot_agent.voice.audio_focus.subprocess.check_output", side_effect=fake_check_output),
        patch("rebot_agent.voice.audio_focus.subprocess.run", side_effect=fake_run),
    ):
        leases = backend.suspend_media(own_pids=set(), handled_pids=set(), handled_labels=set())
        assert [(lease.target_id, lease.label, lease.action) for lease in leases] == [
            ("org.mpris.MediaPlayer2.edge.instance7825", "Microsoft Edge", "paused"),
            ("org.mpris.MediaPlayer2.netease-cloud-music", "NetEase Cloud Music", "paused"),
        ]
        assert method_calls == [
            ("org.mpris.MediaPlayer2.edge.instance7825", "Pause"),
            ("org.mpris.MediaPlayer2.netease-cloud-music", "Pause"),
        ]

        # Simulate user manually stopping NetEase Cloud Music before focus release:
        status_by_bus["org.mpris.MediaPlayer2.netease-cloud-music"] = "Stopped"
        method_calls.clear()

        resumed = backend.resume_media(leases)
        assert resumed == ["org.mpris.MediaPlayer2.edge.instance7825"]
        assert method_calls == [("org.mpris.MediaPlayer2.edge.instance7825", "Play")]


def test_audio_focus_manager_deduplicates_mpris_vs_pipewire_and_honors_suppress_resume() -> None:
    bus = EventBus()

    mpris_status = {"org.mpris.MediaPlayer2.edge.instance7825": "Playing"}
    run_calls: list[list[str]] = []

    def fake_which(name: str) -> str | None:
        return f"/usr/bin/{name}" if name in ("busctl", "pactl") else None

    def fake_check_output(cmd: list[str], **_kwargs: object) -> str:
        if cmd[:4] == ["busctl", "--user", "--no-legend", "list"]:
            return (
                "org.mpris.MediaPlayer2.edge.instance7825 7825 msedge stringwind :1.125 user@1000.service - -\n"
            )
        if cmd[:3] == ["busctl", "--user", "get-property"]:
            prop = cmd[6]
            if prop == "PlaybackStatus":
                return f's "{mpris_status[cmd[3]]}"\n'
            if prop == "CanPause":
                return "b true\n"
            if prop == "Identity":
                return 's "Microsoft Edge"\n'
        if cmd == ["pactl", "list", "sink-inputs"]:
            return SAMPLE_PACTL_SINK_INPUTS
        raise AssertionError(f"Unexpected check_output cmd: {cmd}")

    def fake_run(cmd: list[str], **_kwargs: object) -> CompletedProcess[str]:
        run_calls.append(cmd)
        if cmd[:3] == ["busctl", "--user", "call"]:
            if cmd[6] == "Pause":
                mpris_status[cmd[3]] = "Paused"
            elif cmd[6] == "Play":
                mpris_status[cmd[3]] = "Playing"
        return CompletedProcess(cmd, 0)

    mgr = AudioFocusManager(event_bus=bus)
    with (
        patch("rebot_agent.voice.audio_focus.shutil.which", side_effect=fake_which),
        patch("rebot_agent.voice.audio_focus.subprocess.check_output", side_effect=fake_check_output),
        patch("rebot_agent.voice.audio_focus.subprocess.run", side_effect=fake_run),
    ):
        leases = mgr.acquire_voice_focus(reason="wake:hey_moss", own_pids={os.getpid()})
        # Edge is paused via MPRIS2; its Chromium PipeWire stream (#105) is deduplicated & NOT muted;
        # Audacity (#101) has no MPRIS2 so it uses PipeWire fallback.
        assert [(lease.backend, lease.target_id, lease.action) for lease in leases] == [
            ("mpris2", "org.mpris.MediaPlayer2.edge.instance7825", "paused"),
            ("pipewire_fallback", "101", "muted"),
        ]
        snap = mgr.status_snapshot()
        assert snap["focused"] is True
        assert snap["suspended_count"] == 2
        assert snap["resume_suppressed"] is False

        # User says "停止" -> suppress_resume keeps MPRIS2 paused, but still unmutes fallback stream #101.
        mgr.suppress_resume(reason="stop_intent:soft_stop")
        assert mgr.status_snapshot()["resume_suppressed"] is True

        run_calls.clear()
        resumed = mgr.release_voice_focus(reason="awake_timeout")
        assert resumed == ["101"]
        assert run_calls == [["pactl", "set-sink-input-mute", "101", "0"]]
        assert mpris_status["org.mpris.MediaPlayer2.edge.instance7825"] == "Paused"
        assert mgr.is_focused is False
        focus_events = [ev for ev in bus.recent_events(limit=10) if ev.topic == "voice.audio_focus_changed"]
        assert [ev.payload["event"] for ev in reversed(focus_events)] == [
            "acquired",
            "resume_suppressed",
            "released",
        ]


@pytest.mark.asyncio
async def test_hardware_controller_stop_listening_releases_audio_focus() -> None:
    bus = EventBus()
    released_calls: list[str] = []

    class DummyBackend(PipeWireFallbackFocusBackend):
        @property
        def name(self) -> str:
            return "dummy"

        def is_available(self) -> bool:
            return True

        def suspend_media(
            self,
            *,
            own_pids: set[int],
            handled_pids: set[int],
            handled_labels: set[str],
        ) -> list[FocusLease]:
            return [FocusLease(backend="dummy", target_id="player-1", label="NetEase", action="paused")]

        def resume_media(self, leases: list[FocusLease]) -> list[str]:
            released_calls.extend(lease.target_id for lease in leases)
            return [lease.target_id for lease in leases]

    mgr = AudioFocusManager(event_bus=bus, backends=[DummyBackend()])
    ctrl = HardwareAudioController(bus, audio_focus=mgr)
    mgr.acquire_voice_focus(reason="wake:ni_hao_moss")
    assert ctrl.status_snapshot()["audio_focus"]["focused"] is True

    await ctrl.stop_listening()
    assert released_calls == ["player-1"]
    assert ctrl.status_snapshot()["audio_focus"]["focused"] is False

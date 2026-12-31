"""Audio Focus & MPRIS2 media arbitration for voice barge-in.

Design follows the standard multi-layer Audio Focus model (Android AudioManager /
Alexa FocusManager / Linux D-Bus MPRIS2):

1. ``AudioFocusManager`` owns the voice-assistant transient focus lifecycle
   (``acquire_voice_focus`` -> optional ``suppress_resume`` -> ``release_voice_focus``)
   and broadcasts ``voice.audio_focus_changed`` on ``EventBus`` so decoupled media
   skills or external MCP servers can react without modifying ``voice/``.
2. ``MprisAudioFocusBackend`` (primary) uses standard Linux D-Bus ``MPRIS2``
   (``org.mpris.MediaPlayer2.*``) to truly **Pause** active media players (Chrome,
   Edge, Firefox, NetEase Cloud Music, Spotify, VLC, mpv, ...) at their exact
   playback timestamp and **Play** them back on release — only if they are still
   paused and resume was not suppressed by a user stop intent.
3. ``PipeWireFallbackFocusBackend`` (fallback) gracefully suspends non-MPRIS2
   PipeWire/PulseAudio playback streams (e.g. Audacity, raw ``ffplay``) whose
   owning app/PID was not already handled by MPRIS2, skipping ``rebot-agent``'s
   own playback streams as well as already-muted or corked streams.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rebot_agent.core.event_bus import EventBus

logger = logging.getLogger("rebot_agent.voice.audio_focus")

PAPLAY_CLIENT_NAME = "rebot-agent"
PAPLAY_STREAM_NAME = "rebot-agent-playback"
MPRIS_BUS_PREFIX = "org.mpris.MediaPlayer2."
MPRIS_OBJECT_PATH = "/org/mpris/MediaPlayer2"
MPRIS_ROOT_IFACE = "org.mpris.MediaPlayer2"
MPRIS_PLAYER_IFACE = "org.mpris.MediaPlayer2.Player"


def _c_env() -> dict[str, str]:
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    return env


def _unquote_value(raw: str) -> str:
    val = raw.strip()
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        return val[1:-1]
    return val


@dataclass(frozen=True)
class FocusLease:
    """Record of one external media target suspended during a voice focus session."""

    backend: str
    target_id: str
    label: str
    action: str  # "paused" | "muted"
    pid: int | None = None
    previous_state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "target_id": self.target_id,
            "label": self.label,
            "action": self.action,
            "pid": self.pid,
        }


class AudioFocusBackend(ABC):
    """Pluggable media-arbitration backend controlled by ``AudioFocusManager``."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable backend identifier (e.g. 'mpris2', 'pipewire_fallback')."""

    @abstractmethod
    def is_available(self) -> bool:
        """Whether required OS tools/services for this backend are present."""

    @abstractmethod
    def suspend_media(
        self,
        *,
        own_pids: set[int],
        handled_pids: set[int],
        handled_labels: set[str],
    ) -> list[FocusLease]:
        """Suspend active external media players and return acquired leases."""

    @abstractmethod
    def resume_media(self, leases: list[FocusLease]) -> list[str]:
        """Resume previously suspended leases and return restored target IDs."""


def _parse_busctl_mpris_names(raw: str) -> list[tuple[str, int | None]]:
    """Extract (bus_name, pid) pairs for ``org.mpris.MediaPlayer2.*`` from ``busctl list``."""
    players: list[tuple[str, int | None]] = []
    seen: set[str] = set()
    for line in raw.splitlines():
        parts = line.split()
        if not parts:
            continue
        name = parts[0].strip()
        if not name.startswith(MPRIS_BUS_PREFIX) or name in seen:
            continue
        seen.add(name)
        pid = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
        players.append((name, pid))
    return players


def _parse_gdbus_mpris_names(raw: str) -> list[tuple[str, int | None]]:
    """Extract ``org.mpris.MediaPlayer2.*`` bus names from ``gdbus ListNames`` output."""
    players: list[tuple[str, int | None]] = []
    seen: set[str] = set()
    for match in re.finditer(r"'(org\.mpris\.MediaPlayer2\.[^']+)'", raw):
        name = match.group(1)
        if name not in seen:
            seen.add(name)
            players.append((name, None))
    return players


def _parse_busctl_string_prop(raw: str) -> str:
    """Parse ``s "Playing"`` output from ``busctl get-property``."""
    text = raw.strip()
    m = re.match(r'^s\s+"(.*)"$', text)
    if m:
        return m.group(1)
    return _unquote_value(text)


def _parse_busctl_bool_prop(raw: str) -> bool | None:
    """Parse ``b true`` / ``b false`` output from ``busctl get-property``."""
    text = raw.strip().lower()
    if text in ("b true", "true", "(true,)"):
        return True
    if text in ("b false", "false", "(false,)"):
        return False
    return None


def _parse_gdbus_string_prop(raw: str) -> str:
    """Parse ``(<'Playing'>,)`` output from ``gdbus call ... Properties.Get``."""
    m = re.search(r"['\"]([^'\"]+)['\"]", raw)
    return m.group(1) if m else raw.strip()


def _parse_gdbus_bool_prop(raw: str) -> bool | None:
    low = raw.strip().lower()
    if "true" in low:
        return True
    if "false" in low:
        return False
    return None


class MprisAudioFocusBackend(AudioFocusBackend):
    """True Pause/Resume media arbitration via Linux D-Bus MPRIS2 (``busctl`` / ``gdbus``)."""

    @property
    def name(self) -> str:
        return "mpris2"

    def _tool(self) -> str | None:
        if shutil.which("busctl") is not None:
            return "busctl"
        if shutil.which("gdbus") is not None:
            return "gdbus"
        return None

    def is_available(self) -> bool:
        return self._tool() is not None

    def _list_players(self, tool: str) -> list[tuple[str, int | None]]:
        try:
            if tool == "busctl":
                raw = subprocess.check_output(
                    ["busctl", "--user", "--no-legend", "list"],
                    env=_c_env(),
                    text=True,
                    timeout=2.0,
                )
                return _parse_busctl_mpris_names(raw)
            raw = subprocess.check_output(
                [
                    "gdbus",
                    "call",
                    "--session",
                    "--dest",
                    "org.freedesktop.DBus",
                    "--object-path",
                    "/org/freedesktop/DBus",
                    "--method",
                    "org.freedesktop.DBus.ListNames",
                ],
                env=_c_env(),
                text=True,
                timeout=2.0,
            )
            return _parse_gdbus_mpris_names(raw)
        except Exception as exc:
            logger.debug("MPRIS2 player discovery failed (%s): %s", tool, exc)
            return []

    def _get_property(self, tool: str, bus_name: str, iface: str, prop: str) -> str | None:
        try:
            if tool == "busctl":
                return subprocess.check_output(
                    ["busctl", "--user", "get-property", bus_name, MPRIS_OBJECT_PATH, iface, prop],
                    env=_c_env(),
                    text=True,
                    timeout=1.5,
                )
            return subprocess.check_output(
                [
                    "gdbus",
                    "call",
                    "--session",
                    "--dest",
                    bus_name,
                    "--object-path",
                    MPRIS_OBJECT_PATH,
                    "--method",
                    "org.freedesktop.DBus.Properties.Get",
                    iface,
                    prop,
                ],
                env=_c_env(),
                text=True,
                timeout=1.5,
            )
        except Exception as exc:
            logger.debug("MPRIS2 get-property %s.%s on %s failed: %s", iface, prop, bus_name, exc)
            return None

    def _get_playback_status(self, tool: str, bus_name: str) -> str:
        raw = self._get_property(tool, bus_name, MPRIS_PLAYER_IFACE, "PlaybackStatus")
        if raw is None:
            return ""
        return _parse_busctl_string_prop(raw) if tool == "busctl" else _parse_gdbus_string_prop(raw)

    def _get_can_pause(self, tool: str, bus_name: str) -> bool:
        raw = self._get_property(tool, bus_name, MPRIS_PLAYER_IFACE, "CanPause")
        if raw is None:
            return True
        parsed = _parse_busctl_bool_prop(raw) if tool == "busctl" else _parse_gdbus_bool_prop(raw)
        return True if parsed is None else parsed

    def _get_identity(self, tool: str, bus_name: str) -> str:
        raw = self._get_property(tool, bus_name, MPRIS_ROOT_IFACE, "Identity")
        if raw is None:
            return bus_name.removeprefix(MPRIS_BUS_PREFIX)
        val = _parse_busctl_string_prop(raw) if tool == "busctl" else _parse_gdbus_string_prop(raw)
        return val or bus_name.removeprefix(MPRIS_BUS_PREFIX)

    def _call_player_method(self, tool: str, bus_name: str, method: str) -> bool:
        try:
            if tool == "busctl":
                cmd = ["busctl", "--user", "call", bus_name, MPRIS_OBJECT_PATH, MPRIS_PLAYER_IFACE, method]
            else:
                cmd = [
                    "gdbus",
                    "call",
                    "--session",
                    "--dest",
                    bus_name,
                    "--object-path",
                    MPRIS_OBJECT_PATH,
                    "--method",
                    f"{MPRIS_PLAYER_IFACE}.{method}",
                ]
            res = subprocess.run(
                cmd,
                env=_c_env(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
                check=False,
            )
            return res.returncode == 0
        except Exception as exc:
            logger.debug("MPRIS2 %s on %s failed: %s", method, bus_name, exc)
            return False

    def suspend_media(
        self,
        *,
        own_pids: set[int],
        handled_pids: set[int],
        handled_labels: set[str],
    ) -> list[FocusLease]:
        tool = self._tool()
        if tool is None:
            return []
        leases: list[FocusLease] = []
        for bus_name, pid in self._list_players(tool):
            if pid is not None and (pid in own_pids or pid in handled_pids):
                continue
            status = self._get_playback_status(tool, bus_name)
            if status.lower() != "playing":
                continue
            if not self._get_can_pause(tool, bus_name):
                continue
            identity = self._get_identity(tool, bus_name)
            if self._call_player_method(tool, bus_name, "Pause"):
                leases.append(
                    FocusLease(
                        backend=self.name,
                        target_id=bus_name,
                        label=identity,
                        action="paused",
                        pid=pid,
                        previous_state={"playback_status": status},
                    )
                )
        return leases

    def resume_media(self, leases: list[FocusLease]) -> list[str]:
        tool = self._tool()
        if tool is None:
            return []
        resumed: list[str] = []
        for lease in leases:
            if lease.backend != self.name:
                continue
            # Only resume if the player is still paused (never fight manual user changes).
            current_status = self._get_playback_status(tool, lease.target_id)
            if current_status.lower() != "paused":
                continue
            if self._call_player_method(tool, lease.target_id, "Play"):
                resumed.append(lease.target_id)
        return resumed


def parse_pactl_sink_inputs(raw: str) -> list[dict[str, Any]]:
    """Parse ``pactl list sink-inputs`` output into structured playback stream descriptors."""
    entries: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in raw.splitlines():
        s = line.strip()
        m_header = re.match(r"^Sink Input #(\d+)$", s)
        if m_header:
            if cur is not None:
                entries.append(cur)
            cur = {
                "id": int(m_header.group(1)),
                "sink": "",
                "corked": False,
                "muted": False,
                "application_name": "",
                "media_name": "",
                "pid": None,
            }
            continue
        if cur is None:
            continue
        if s.startswith("Sink:"):
            cur["sink"] = s.split("Sink:", 1)[1].strip()
        elif s.startswith("Corked:"):
            cur["corked"] = s.split("Corked:", 1)[1].strip().lower() == "yes"
        elif s.startswith("Mute:"):
            cur["muted"] = s.split("Mute:", 1)[1].strip().lower() == "yes"
        elif s.startswith("application.name ="):
            cur["application_name"] = _unquote_value(s.split("=", 1)[1])
        elif s.startswith("media.name ="):
            cur["media_name"] = _unquote_value(s.split("=", 1)[1])
        elif s.startswith("application.process.id ="):
            pid_str = _unquote_value(s.split("=", 1)[1])
            if pid_str.isdigit():
                cur["pid"] = int(pid_str)
    if cur is not None:
        entries.append(cur)
    return entries


def _is_own_sink_input(entry: dict[str, Any], *, own_pids: set[int]) -> bool:
    app_name = str(entry.get("application_name") or "").strip().lower()
    media_name = str(entry.get("media_name") or "").strip().lower()
    pid = entry.get("pid")
    return (
        app_name == PAPLAY_CLIENT_NAME
        or media_name == PAPLAY_STREAM_NAME
        or (isinstance(pid, int) and pid in own_pids)
    )


def _matches_handled_label(app_name: str, handled_labels: set[str]) -> bool:
    low = app_name.strip().lower()
    if not low or not handled_labels:
        return False
    for label in handled_labels:
        lbl = label.strip().lower()
        if not lbl:
            continue
        if low == lbl or low in lbl or lbl in low:
            return True
        # Chromium-family browsers often expose MPRIS Identity="Microsoft Edge"/"Google Chrome"
        # while their audio helper process reports PipeWire application.name="Chromium".
        if low == "chromium" and any(k in lbl for k in ("edge", "chrome", "chromium", "brave", "opera")):
            return True
    return False


class PipeWireFallbackFocusBackend(AudioFocusBackend):
    """Fallback backend for non-MPRIS2 PipeWire/PulseAudio streams (e.g. Audacity, ffplay)."""

    @property
    def name(self) -> str:
        return "pipewire_fallback"

    def is_available(self) -> bool:
        return shutil.which("pactl") is not None

    def suspend_media(
        self,
        *,
        own_pids: set[int],
        handled_pids: set[int],
        handled_labels: set[str],
    ) -> list[FocusLease]:
        if not self.is_available():
            return []
        try:
            raw = subprocess.check_output(
                ["pactl", "list", "sink-inputs"],
                env=_c_env(),
                text=True,
                timeout=2.0,
            )
        except Exception as exc:
            logger.debug("pactl list sink-inputs failed: %s", exc)
            return []

        leases: list[FocusLease] = []
        for entry in parse_pactl_sink_inputs(raw):
            if _is_own_sink_input(entry, own_pids=own_pids):
                continue
            if entry.get("muted") or entry.get("corked"):
                continue
            pid = entry.get("pid")
            app_name = str(entry.get("application_name") or "")
            if isinstance(pid, int) and pid in handled_pids:
                continue
            if _matches_handled_label(app_name, handled_labels):
                continue
            sink_input_id = int(entry["id"])
            try:
                res = subprocess.run(
                    ["pactl", "set-sink-input-mute", str(sink_input_id), "1"],
                    env=_c_env(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=1.5,
                    check=False,
                )
                if res.returncode == 0:
                    leases.append(
                        FocusLease(
                            backend=self.name,
                            target_id=str(sink_input_id),
                            label=app_name or f"sink-input#{sink_input_id}",
                            action="muted",
                            pid=pid if isinstance(pid, int) else None,
                            previous_state={"muted": False},
                        )
                    )
            except Exception as exc:
                logger.debug("Failed to suspend fallback sink-input %d: %s", sink_input_id, exc)
        return leases

    def resume_media(self, leases: list[FocusLease]) -> list[str]:
        if not self.is_available():
            return []
        restored: list[str] = []
        for lease in leases:
            if lease.backend != self.name:
                continue
            try:
                res = subprocess.run(
                    ["pactl", "set-sink-input-mute", lease.target_id, "0"],
                    env=_c_env(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=1.5,
                    check=False,
                )
                if res.returncode == 0:
                    restored.append(lease.target_id)
            except Exception as exc:
                logger.debug("Failed to restore fallback sink-input %s: %s", lease.target_id, exc)
        return restored


class AudioFocusManager:
    """Coordinates voice-assistant transient audio focus across pluggable media backends."""

    def __init__(
        self,
        *,
        event_bus: EventBus | None = None,
        backends: list[AudioFocusBackend] | None = None,
        enable_pipewire_fallback: bool = True,
    ) -> None:
        self._event_bus = event_bus
        if backends is not None:
            self._backends = list(backends)
        else:
            default_backends: list[AudioFocusBackend] = [MprisAudioFocusBackend()]
            if enable_pipewire_fallback:
                default_backends.append(PipeWireFallbackFocusBackend())
            self._backends = default_backends
        self._lock = threading.Lock()
        self._focused: bool = False
        self._resume_suppressed: bool = False
        self._suppress_reason: str = ""
        self._focus_reason: str = ""
        self._leases: list[FocusLease] = []
        self._updated_at: float = time.time()

    @property
    def is_focused(self) -> bool:
        with self._lock:
            return self._focused

    @property
    def active_leases(self) -> list[FocusLease]:
        with self._lock:
            return list(self._leases)

    def _publish_state(self, event_kind: str, *, reason: str = "", resumed: list[str] | None = None) -> None:
        if self._event_bus is None:
            return
        payload = self.status_snapshot()
        payload["event"] = event_kind
        payload["reason"] = reason
        if resumed is not None:
            payload["resumed_targets"] = resumed
        self._event_bus.publish_threadsafe(
            "voice.audio_focus_changed",
            payload,
            source="audio_focus",
            priority=75,
        )

    def acquire_voice_focus(
        self,
        *,
        reason: str = "wake_word",
        own_pids: set[int] | None = None,
    ) -> list[FocusLease]:
        """Acquire transient voice focus, pausing MPRIS2 players first and falling back if needed."""
        effective_own_pids = set(own_pids or set())
        effective_own_pids.add(os.getpid())

        with self._lock:
            existing_keys = {(lease.backend, lease.target_id) for lease in self._leases}
            handled_pids = {lease.pid for lease in self._leases if lease.pid is not None}
            handled_labels = {lease.label for lease in self._leases if lease.label}

        newly_acquired: list[FocusLease] = []
        for backend in self._backends:
            if not backend.is_available():
                continue
            try:
                leases = backend.suspend_media(
                    own_pids=effective_own_pids,
                    handled_pids=handled_pids,
                    handled_labels=handled_labels,
                )
            except Exception as exc:
                logger.warning("AudioFocus backend '%s' suspend failed: %s", backend.name, exc)
                continue
            for lease in leases:
                key = (lease.backend, lease.target_id)
                if key in existing_keys:
                    continue
                existing_keys.add(key)
                newly_acquired.append(lease)
                if lease.pid is not None:
                    handled_pids.add(lease.pid)
                if lease.label:
                    handled_labels.add(lease.label)

        with self._lock:
            self._focused = True
            self._focus_reason = reason
            self._resume_suppressed = False
            self._suppress_reason = ""
            self._leases.extend(newly_acquired)
            self._updated_at = time.time()

        if newly_acquired:
            summary = ", ".join(f"{lease.label} ({lease.backend}:{lease.action})" for lease in newly_acquired)
            logger.info("AudioFocus acquired (%s); suspended external media: %s", reason, summary)
        self._publish_state("acquired", reason=reason)
        return newly_acquired

    def suppress_resume(self, *, reason: str = "stop_intent") -> None:
        """Prevent previously paused media from auto-resuming when voice focus is released."""
        with self._lock:
            if not self._focused and not self._leases:
                return
            self._resume_suppressed = True
            self._suppress_reason = reason
            self._updated_at = time.time()
        logger.info("AudioFocus auto-resume suppressed (%s)", reason)
        self._publish_state("resume_suppressed", reason=reason)

    def release_voice_focus(
        self,
        *,
        resume_media: bool = True,
        reason: str = "session_ended",
    ) -> list[str]:
        """Release voice focus and resume suspended external media unless suppressed."""
        with self._lock:
            if not self._focused and not self._leases:
                return []
            leases = list(self._leases)
            should_resume = bool(resume_media and not self._resume_suppressed)
            self._focused = False
            self._focus_reason = ""
            self._resume_suppressed = False
            self._suppress_reason = ""
            self._leases.clear()
            self._updated_at = time.time()

        resumed_targets: list[str] = []
        if leases:
            # Always restore fallback-muted streams so non-MPRIS apps are never stranded muted
            # in the system mixer; honor `should_resume` for true-paused MPRIS2 players.
            leases_to_resume = [
                lease for lease in leases if should_resume or lease.action == "muted"
            ]
            for backend in self._backends:
                backend_leases = [lease for lease in leases_to_resume if lease.backend == backend.name]
                if not backend_leases:
                    continue
                try:
                    resumed_targets.extend(backend.resume_media(backend_leases))
                except Exception as exc:
                    logger.warning("AudioFocus backend '%s' resume failed: %s", backend.name, exc)
            if resumed_targets:
                logger.info("AudioFocus released (%s); resumed external media: %s", reason, resumed_targets)
            elif not should_resume:
                logger.info("AudioFocus released (%s); MPRIS2 auto-resume skipped (suppressed).", reason)

        self._publish_state("released", reason=reason, resumed=resumed_targets)
        return resumed_targets

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            leases = [lease.to_dict() for lease in self._leases]
            focused = self._focused
            suppressed = self._resume_suppressed
            suppress_reason = self._suppress_reason
            focus_reason = self._focus_reason
            updated_at = self._updated_at
        return {
            "focused": focused,
            "reason": focus_reason,
            "resume_suppressed": suppressed,
            "suppress_reason": suppress_reason,
            "suspended_count": len(leases),
            "active_leases": leases,
            "backends": [b.name for b in self._backends if b.is_available()],
            "updated_at": updated_at,
        }

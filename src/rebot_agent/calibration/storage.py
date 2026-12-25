"""Persistent storage for calibration datasets, active calibration bundle, camera config,
and capture sessions.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from rebot_agent.calibration.models import CalibrationBundle, CalibrationSession, CameraStreamConfig


class CalibrationStorage:
    """Stores active calibration, camera config, versioned history, and raw capture sessions on disk."""

    def __init__(self, base_dir: str | Path) -> None:
        self._root = Path(base_dir)
        self._sessions_dir = self._root / "sessions"
        self._history_dir = self._root / "history"
        self._active_dir = self._root / "active"
        self._active_file = self._root / "active_calibration.json"
        self._camera_config_file = self._root / "camera_config.json"
        self._tcp_offset_file = self._root / "tcp_offset.json"
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        self._history_dir.mkdir(parents=True, exist_ok=True)
        self._active_dir.mkdir(parents=True, exist_ok=True)

    @property
    def root_dir(self) -> Path:
        return self._root

    def save_camera_config(self, config: CameraStreamConfig) -> Path:
        self._root.mkdir(parents=True, exist_ok=True)
        self._camera_config_file.write_text(config.model_dump_json(indent=2), encoding="utf-8")
        return self._camera_config_file

    def load_camera_config(self) -> CameraStreamConfig | None:
        if not self._camera_config_file.exists():
            return None
        try:
            return CameraStreamConfig.model_validate_json(
                self._camera_config_file.read_text(encoding="utf-8")
            )
        except Exception:
            return None

    def save_tcp_offset(self, xyz_rpy: list[float]) -> Path:
        self._root.mkdir(parents=True, exist_ok=True)
        payload = {"tcp_offset_xyz_rpy": [round(float(v), 6) for v in xyz_rpy[:6]]}
        self._tcp_offset_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return self._tcp_offset_file

    def load_tcp_offset(self) -> list[float] | None:
        if not self._tcp_offset_file.exists():
            return None
        try:
            raw = json.loads(self._tcp_offset_file.read_text(encoding="utf-8"))
            vals = raw.get("tcp_offset_xyz_rpy")
            if isinstance(vals, list) and len(vals) >= 6:
                return [float(v) for v in vals[:6]]
        except Exception:
            return None
        return None

    def session_dir(self, session_id: str) -> Path:
        d = self._sessions_dir / session_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_session(self, session: CalibrationSession) -> Path:
        sdir = self.session_dir(session.session_id)
        path = sdir / "session.json"
        path.write_text(session.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load_session(self, session_id: str) -> CalibrationSession | None:
        path = self._sessions_dir / session_id / "session.json"
        if not path.exists():
            return None
        return CalibrationSession.model_validate_json(path.read_text(encoding="utf-8"))

    def list_sessions(self, limit: int = 20) -> list[CalibrationSession]:
        sessions: list[CalibrationSession] = []
        if not self._sessions_dir.exists():
            return sessions
        for p in self._sessions_dir.iterdir():
            sfile = p / "session.json"
            if sfile.is_file():
                try:
                    sessions.append(CalibrationSession.model_validate_json(sfile.read_text(encoding="utf-8")))
                except Exception:
                    continue
        sessions.sort(key=lambda s: s.created_at, reverse=True)
        return sessions[:limit]

    def delete_session(self, session_id: str) -> bool:
        sdir = self._sessions_dir / session_id
        if sdir.exists() and sdir.is_dir():
            shutil.rmtree(sdir)
            return True
        return False

    @staticmethod
    def _safe_camera_filename(camera_id: str) -> str:
        clean = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in (camera_id or "camera").strip())
        return clean or "camera"

    def save_active_bundle(self, bundle: CalibrationBundle) -> Path:
        """Persist active calibration bundle per-camera in active/<camera_id>.json, legacy file, and history/."""
        self._active_dir.mkdir(parents=True, exist_ok=True)
        payload = bundle.model_dump_json(indent=2)
        self._active_file.write_text(payload, encoding="utf-8")
        cam_key = self._safe_camera_filename(bundle.camera_id or bundle.hand_eye_mode.value or "camera")
        cam_file = self._active_dir / f"{cam_key}.json"
        cam_file.write_text(payload, encoding="utf-8")
        hist_file = self._history_dir / f"{bundle.calibration_version}.json"
        hist_file.write_text(payload, encoding="utf-8")
        return cam_file

    def load_active_bundle(self) -> CalibrationBundle | None:
        if not self._active_file.exists():
            return None
        try:
            return CalibrationBundle.model_validate_json(self._active_file.read_text(encoding="utf-8"))
        except Exception:
            return None

    def load_active_bundles(self) -> dict[str, CalibrationBundle]:
        """Load all per-camera active calibration bundles, falling back gracefully to legacy single file."""
        bundles: dict[str, CalibrationBundle] = {}
        if self._active_dir.exists():
            for f in sorted(self._active_dir.glob("*.json")):
                try:
                    b = CalibrationBundle.model_validate_json(f.read_text(encoding="utf-8"))
                    key = (b.camera_id or f.stem).strip() or "camera"
                    if not b.camera_id:
                        b = b.model_copy(update={"camera_id": key})
                    bundles[key] = b
                except Exception:
                    continue
        if not bundles:
            legacy = self.load_active_bundle()
            if legacy is not None:
                key = (legacy.camera_id or "camera").strip() or "camera"
                bundles[key] = legacy.model_copy(update={"camera_id": key})
        return bundles

    def load_active_bundle_for_camera(self, camera_id: str) -> CalibrationBundle | None:
        cam_key = self._safe_camera_filename(camera_id)
        p = self._active_dir / f"{cam_key}.json"
        if p.exists():
            try:
                return CalibrationBundle.model_validate_json(p.read_text(encoding="utf-8"))
            except Exception:
                return None
        legacy = self.load_active_bundle()
        if legacy is not None and (legacy.camera_id == camera_id or (not legacy.camera_id and camera_id == "camera")):
            return legacy
        return None

    def delete_active_bundle(self, camera_id: str) -> bool:
        cam_key = self._safe_camera_filename(camera_id)
        p = self._active_dir / f"{cam_key}.json"
        removed = False
        if p.exists():
            p.unlink()
            removed = True
        legacy = self.load_active_bundle()
        if legacy is not None and (legacy.camera_id == camera_id or (not legacy.camera_id and camera_id == "camera")):
            self._active_file.unlink(missing_ok=True)
            removed = True
        return removed

    def clear_active_bundle(self) -> None:
        if self._active_file.exists():
            self._active_file.unlink()
        if self._active_dir.exists():
            for f in self._active_dir.glob("*.json"):
                f.unlink(missing_ok=True)

    def list_history(self, limit: int = 30) -> list[dict[str, Any]]:
        rows: list[CalibrationBundle] = []
        if not self._history_dir.exists():
            return []
        for f in self._history_dir.glob("*.json"):
            try:
                rows.append(CalibrationBundle.model_validate_json(f.read_text(encoding="utf-8")))
            except Exception:
                continue
        rows.sort(key=lambda b: b.updated_at, reverse=True)
        return [
            {
                "calibration_version": b.calibration_version,
                "camera_id": b.camera_id or "",
                "created_at": b.created_at,
                "updated_at": b.updated_at,
                "camera_mode": b.camera_mode.value,
                "source_type": b.source_type.value,
                "board_type": b.board_type,
                "squares_x": b.squares_x,
                "squares_y": b.squares_y,
                "aruco_dict": b.aruco_dict.value,
                "is_simulation": b.is_simulation,
                "hand_eye_mode": b.hand_eye_mode.value,
                "is_calibrated": b.is_calibrated,
                "mono_left_err_px": b.mono_left.reprojection_error_px if b.mono_left else None,
                "mono_right_err_px": b.mono_right.reprojection_error_px if b.mono_right else None,
                "stereo_baseline_mm": b.stereo.baseline_mm if b.stereo else None,
                "hand_eye_err_mm": b.hand_eye.translation_consistency_mm if b.hand_eye else None,
                "verified": b.verification.passed if b.verification else False,
            }
            for b in rows[:limit]
        ]

    def load_history_bundle(self, version: str) -> CalibrationBundle | None:
        path = self._history_dir / f"{version}.json"
        if not path.exists():
            return None
        return CalibrationBundle.model_validate_json(path.read_text(encoding="utf-8"))

    def export_active_json(self) -> str:
        bundle = self.load_active_bundle()
        if bundle is None:
            raise FileNotFoundError("No active calibration bundle stored yet.")
        return json.dumps(bundle.model_dump(), ensure_ascii=False, indent=2)

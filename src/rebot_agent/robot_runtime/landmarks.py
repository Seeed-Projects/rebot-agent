"""Skill-scoped 6-DoF semantic spatial landmarks (`<skill_dir>/landmarks.json`) + optional draft staging.

Design principles:
- Skill self-containment: landmarks recorded for a skill live inside `<skill_dir>/landmarks.json`
  so deleting/exporting a skill keeps everything cohesive and avoids global name collisions.
- Zero-motion live capture: capturing a landmark reads live telemetry (`read_arm_state()` +
  `read_gripper_feedback()`) without interrupting `drag_mode`, `teach_skill`, or active motion.
- Two-point collision-free approach: supports staging an outer safe `approach_joints_rad` before
  entering a recessed pocket (e.g. under a coffee machine spout) or button panel.
- Hard Invariant #8: every landmark records `recorded_mode` (`hardware` | `simulation`) and
  `arm_build` (`dm` | `rs` | `sim`) so simulation landmarks are never blindly executed on real arms.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from rebot_agent.core.event_bus import EventBus
    from rebot_agent.hardware.base import RobotAdapter
    from rebot_agent.robot_runtime.skills.manager import SkillManager
    from rebot_agent.world.state_store import WorldStateStore

logger = logging.getLogger("rebot_agent.robot_runtime.landmarks")

LandmarkKind = Literal["pose", "place_zone", "recess_target", "press_target", "grasp_point", "waypoint"]

_ZH_LANDMARK_SLUGS: list[tuple[str, str]] = [
    ("咖啡机出水口", "coffee-spout"),
    ("出水口", "coffee-spout"),
    ("咖啡机按钮", "coffee-button"),
    ("美式按钮", "americano-button"),
    ("开机键", "power-button"),
    ("开关", "switch"),
    ("按钮", "button"),
    ("按键", "button"),
    ("上菜区", "serve-zone"),
    ("放置点", "place-point"),
    ("放杯点", "place-cup"),
    ("取杯点", "pick-cup"),
    ("取物点", "pick-point"),
    ("杯垫", "coaster"),
    ("垃圾桶", "trash-bin"),
    ("笔筒", "pen-holder"),
    ("待机位", "standby-pose"),
    ("预备点", "approach-point"),
]


def slugify_landmark_id(raw: str) -> str:
    """Generate a clean ASCII slug for a Chinese or English landmark name."""
    text = (raw or "").strip()
    if not text:
        return f"lm-{uuid.uuid4().hex[:6]}"
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}", text):
        return text.lower()
    for zh_kw, en_slug in _ZH_LANDMARK_SLUGS:
        if zh_kw in text:
            # Preserve trailing digits/letters if user named e.g. "按钮1" / "放置点2"
            suffix_m = re.search(r"([0-9]+|[a-zA-Z]+)$", text)
            suffix = f"-{suffix_m.group(1).lower()}" if suffix_m else ""
            return f"{en_slug}{suffix}"
    ascii_tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    if ascii_tokens:
        joined = "-".join(ascii_tokens)[:40].strip("-")
        if len(joined) >= 2:
            return joined
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:6]
    return f"lm-{digest}"


def default_approach_offset_for_kind(kind: LandmarkKind) -> list[float]:
    """Return conservative default approach offset in base_link (meters) by landmark kind.

    Open-tabletop zones (`place_zone`, `grasp_point`) default to +8 cm vertical approach.
    Recessed pockets (`recess_target`) and button panels (`press_target`) NEVER blindly descend
    vertically (which could collide with overhangs like a coffee machine head); users should pair
    them with an explicit two-point `approach_joints_rad` or custom horizontal offset.
    """
    if kind in ("place_zone", "grasp_point"):
        return [0.0, 0.0, 0.08]
    return [0.0, 0.0, 0.0]


def resolve_robot_arm_build(robot: RobotAdapter, world: WorldStateStore | None = None) -> Literal["dm", "rs", "sim"]:
    """Resolve current robot build ('dm' | 'rs' | 'sim') for honest hardware/sim isolation."""
    if robot.is_simulation:
        return "sim"
    cfg_ref = getattr(world, "_config", None) if world is not None else None
    combined = " ".join(
        [
            str(getattr(robot, "adapter_name", "") or ""),
            str(getattr(getattr(cfg_ref, "hardware", None), "adapter", "") or ""),
            str(getattr(getattr(cfg_ref, "hardware", None), "model_name", "") or ""),
        ]
    ).lower()
    if "b601_rs" in combined or "b601-rs" in combined or combined.strip().endswith(("_rs", "-rs")):
        return "rs"
    return "dm"


class SpatialLandmark(BaseModel):
    """Named 6-DoF spatial pose stored inside a skill directory (`<skill_dir>/landmarks.json`)."""

    landmark_id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    kind: LandmarkKind = "pose"
    joints_rad: list[float] = Field(default_factory=list)
    ee_pose_base_link: dict[str, float] = Field(default_factory=dict)
    gripper_open_ratio: float = 1.0
    # Optional two-point collision-free approach posture (takes priority over approach_offset_m)
    approach_joints_rad: list[float] | None = None
    approach_ee_pose_base_link: dict[str, float] | None = None
    approach_offset_m: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    retract_offset_m: list[float] | None = None
    # Provenance & Hard Invariant #8 (simulation vs real hardware + DM vs RS isolation)
    recorded_mode: Literal["hardware", "simulation"] = "simulation"
    arm_build: Literal["dm", "rs", "sim"] = "sim"
    recorded_adapter: str = ""
    calibration_version: str | None = None
    captured_while_moving: bool = False
    notes: str = ""
    created_at_wall: float = Field(default_factory=time.time)
    updated_at_wall: float = Field(default_factory=time.time)

    def matches(self, query: str) -> bool:
        """Case-insensitive match against `landmark_id`, `name`, or any alias."""
        q = (query or "").strip().lower()
        if not q:
            return False
        if self.landmark_id.lower() == q or self.name.strip().lower() == q:
            return True
        return any(a.strip().lower() == q for a in self.aliases)

    def compact_summary(self) -> dict[str, Any]:
        xyz = [
            round(float(self.ee_pose_base_link.get("x", 0.0)), 4),
            round(float(self.ee_pose_base_link.get("y", 0.0)), 4),
            round(float(self.ee_pose_base_link.get("z", 0.0)), 4),
        ]
        return {
            "landmark_id": self.landmark_id,
            "name": self.name,
            "aliases": list(self.aliases),
            "kind": self.kind,
            "xyz_m": xyz,
            "joints_rad": [round(float(v), 4) for v in self.joints_rad],
            "gripper_open_ratio": round(float(self.gripper_open_ratio), 3),
            "has_two_point_approach": bool(self.approach_joints_rad),
            "approach_offset_m": [round(float(v), 4) for v in self.approach_offset_m],
            "recorded_mode": self.recorded_mode,
            "arm_build": self.arm_build,
            "captured_while_moving": self.captured_while_moving,
            "notes": self.notes,
        }


def _normalize_query(text: str) -> str:
    return re.sub(r"[\s_\-。，、！？!?,.;:：；'\"“”‘’]+", "", (text or "").strip().lower())


def match_landmark_in_list(landmarks: list[SpatialLandmark], query: str) -> SpatialLandmark | None:
    """Resolve a landmark by exact ID, exact name, alias, or normalized substring."""
    raw = (query or "").strip()
    if not raw:
        return None
    low = raw.lower()
    norm = _normalize_query(raw)

    # 1. Exact ID or exact display name
    for lm in landmarks:
        if lm.landmark_id.lower() == low or lm.name.strip().lower() == low:
            return lm
    # 2. Normalized ID / name / alias
    for lm in landmarks:
        if _normalize_query(lm.landmark_id) == norm or _normalize_query(lm.name) == norm:
            return lm
        for alias in lm.aliases:
            if _normalize_query(alias) == norm:
                return lm
    # 3. Substring fallback (prefer longest match)
    best: tuple[int, SpatialLandmark] | None = None
    for lm in landmarks:
        for cand in [lm.name, lm.landmark_id, *lm.aliases]:
            cn = _normalize_query(cand)
            if not cn or len(cn) < 2:
                continue
            if cn in norm or norm in cn:
                score = min(len(cn), len(norm))
                if best is None or score > best[0]:
                    best = (score, lm)
    return best[1] if best is not None else None


class SkillLandmarkManager:
    """Manages skill-scoped `<skill_dir>/landmarks.json` files and optional draft staging."""

    def __init__(
        self,
        *,
        data_dir: Path,
        event_bus: EventBus | None = None,
        skill_manager: SkillManager | None = None,
    ) -> None:
        self._data_dir = Path(data_dir)
        self._draft_file = self._data_dir / "landmarks_draft.yaml"
        self._event_bus = event_bus
        self._skill_manager = skill_manager
        self._lock = threading.RLock()
        self._staged_approach: dict[str, Any] | None = None

    def set_skill_manager(self, skill_manager: SkillManager) -> None:
        with self._lock:
            self._skill_manager = skill_manager

    @property
    def draft_file(self) -> Path:
        return self._draft_file

    def _emit_changed(self, action: str, *, skill_name: str | None, landmark_id: str = "") -> None:
        if self._event_bus is None:
            return
        self._event_bus.publish_threadsafe(
            "landmark.changed",
            {
                "action": action,
                "skill_name": skill_name,
                "scope": "skill" if skill_name else "draft",
                "landmark_id": landmark_id,
            },
            source="landmark_manager",
            priority=55,
        )

    @staticmethod
    def _atomic_write_text(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)

    def _resolve_skill_dir(self, skill_name: str, *, allow_create_custom: bool = False) -> Path:
        clean = (skill_name or "").strip()
        if not clean:
            raise ValueError("skill_name 不能为空。")
        if self._skill_manager is not None:
            entry = self._skill_manager.load_skill(clean)
            if entry is not None and entry.path:
                return Path(entry.path)
            learned_cand = self._skill_manager.learned_skills_dir / clean
            if learned_cand.is_dir():
                return learned_cand
            custom_cand = self._skill_manager.custom_skills_dir / clean
            if custom_cand.is_dir() or allow_create_custom:
                return custom_cand
        else:
            learned_cand = self._data_dir / "skills" / "learned" / clean
            if learned_cand.is_dir():
                return learned_cand
            custom_cand = self._data_dir / "skills" / "custom" / clean
            if custom_cand.is_dir() or allow_create_custom:
                return custom_cand
        raise KeyError(f"未找到技能 '{clean}'，无法读写其空间地标。")

    # --- Live Zero-Motion Telemetry Capture ---

    def stage_approach_from_robot(self, robot: RobotAdapter) -> dict[str, Any]:
        """Stage current robot posture as the two-point collision-free approach for the next marked landmark."""
        arm = robot.read_arm_state()
        staged = {
            "joints_rad": [round(float(v), 5) for v in arm.joint_positions_rad],
            "ee_pose_base_link": {
                "x": round(float(arm.ee_pose.x), 5),
                "y": round(float(arm.ee_pose.y), 5),
                "z": round(float(arm.ee_pose.z), 5),
                "roll": round(float(arm.ee_pose.roll), 5),
                "pitch": round(float(arm.ee_pose.pitch), 5),
                "yaw": round(float(arm.ee_pose.yaw), 5),
            },
            "captured_while_moving": bool(arm.is_moving),
            "staged_at_wall": time.time(),
        }
        with self._lock:
            self._staged_approach = staged
        return dict(staged)

    def peek_staged_approach(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._staged_approach) if self._staged_approach is not None else None

    def clear_staged_approach(self) -> None:
        with self._lock:
            self._staged_approach = None

    def capture_from_robot(
        self,
        robot: RobotAdapter,
        world: WorldStateStore | None,
        *,
        name: str,
        landmark_id: str | None = None,
        kind: LandmarkKind = "pose",
        aliases: list[str] | None = None,
        approach_offset_m: list[float] | None = None,
        retract_offset_m: list[float] | None = None,
        notes: str = "",
        consume_staged_approach: bool = True,
    ) -> SpatialLandmark:
        """Capture a live 6-DoF landmark snapshot directly from robot telemetry (zero motion)."""
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("地标名称不能为空。")
        arm = robot.read_arm_state()
        grip = robot.read_gripper_feedback()
        calib_ver = world.snapshot().calibration_version if world is not None else None

        lm_id = slugify_landmark_id(landmark_id or clean_name)
        ee_pose = {
            "x": round(float(arm.ee_pose.x), 5),
            "y": round(float(arm.ee_pose.y), 5),
            "z": round(float(arm.ee_pose.z), 5),
            "roll": round(float(arm.ee_pose.roll), 5),
            "pitch": round(float(arm.ee_pose.pitch), 5),
            "yaw": round(float(arm.ee_pose.yaw), 5),
        }

        staged: dict[str, Any] | None = None
        if consume_staged_approach:
            with self._lock:
                staged = self._staged_approach
                self._staged_approach = None

        app_joints: list[float] | None = None
        app_pose: dict[str, float] | None = None
        if staged is not None:
            app_joints = [float(v) for v in staged.get("joints_rad") or []] or None
            raw_pose = staged.get("ee_pose_base_link")
            app_pose = dict(raw_pose) if isinstance(raw_pose, dict) else None

        if approach_offset_m is not None and len(approach_offset_m) == 3:
            eff_offset = [round(float(v), 4) for v in approach_offset_m]
        elif app_joints is not None:
            eff_offset = [0.0, 0.0, 0.0]
        else:
            eff_offset = default_approach_offset_for_kind(kind)

        eff_retract = (
            [round(float(v), 4) for v in retract_offset_m]
            if retract_offset_m is not None and len(retract_offset_m) == 3
            else None
        )

        clean_aliases = [str(a).strip() for a in (aliases or []) if str(a).strip() and str(a).strip() != clean_name]
        now = time.time()
        return SpatialLandmark(
            landmark_id=lm_id,
            name=clean_name,
            aliases=list(dict.fromkeys(clean_aliases)),
            kind=kind,
            joints_rad=[round(float(v), 5) for v in arm.joint_positions_rad],
            ee_pose_base_link=ee_pose,
            gripper_open_ratio=round(float(grip.open_ratio), 4),
            approach_joints_rad=app_joints,
            approach_ee_pose_base_link=app_pose,
            approach_offset_m=eff_offset,
            retract_offset_m=eff_retract,
            recorded_mode="simulation" if robot.is_simulation else "hardware",
            arm_build=resolve_robot_arm_build(robot, world),
            recorded_adapter=str(getattr(robot, "adapter_name", "") or ""),
            calibration_version=calib_ver,
            captured_while_moving=bool(arm.is_moving),
            notes=(notes or "").strip(),
            created_at_wall=now,
            updated_at_wall=now,
        )

    # --- Skill-Scoped `<skill_dir>/landmarks.json` I/O ---

    def load_skill_landmarks(self, skill_name: str) -> list[SpatialLandmark]:
        with self._lock:
            try:
                skill_dir = self._resolve_skill_dir(skill_name, allow_create_custom=False)
            except (KeyError, ValueError):
                return []
            lm_file = skill_dir / "landmarks.json"
            if not lm_file.is_file():
                return []
            try:
                raw = json.loads(lm_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to read landmarks from %s: %s", lm_file, exc)
                return []
            items = raw.get("landmarks") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
            out: list[SpatialLandmark] = []
            for item in items:
                if isinstance(item, dict):
                    try:
                        out.append(SpatialLandmark.model_validate(item))
                    except Exception:
                        continue
            return out

    def save_skill_landmarks(
        self,
        skill_name: str,
        landmarks: list[SpatialLandmark],
        *,
        allow_create_custom: bool = False,
        notify: bool = True,
    ) -> Path:
        with self._lock:
            skill_dir = self._resolve_skill_dir(skill_name, allow_create_custom=allow_create_custom)
            lm_file = skill_dir / "landmarks.json"
            payload = {
                "schema_version": "1.0",
                "skill_name": skill_name.strip(),
                "updated_at_wall": time.time(),
                "landmarks": [lm.model_dump() for lm in landmarks],
            }
            self._atomic_write_text(lm_file, json.dumps(payload, ensure_ascii=False, indent=2))
        if notify:
            self._emit_changed("skill_saved", skill_name=skill_name.strip())
        return lm_file

    def upsert_skill_landmark(
        self,
        skill_name: str,
        landmark: SpatialLandmark,
        *,
        overwrite: bool = True,
        allow_create_custom: bool = False,
    ) -> SpatialLandmark:
        with self._lock:
            existing = self.load_skill_landmarks(skill_name)
            updated: list[SpatialLandmark] = []
            replaced = False
            for cur in existing:
                if cur.landmark_id == landmark.landmark_id or cur.name == landmark.name:
                    if not overwrite:
                        raise ValueError(f"技能 '{skill_name}' 中已存在地标 '{cur.name}' ({cur.landmark_id})。")
                    merged = landmark.model_copy(
                        update={
                            "created_at_wall": cur.created_at_wall,
                            "updated_at_wall": time.time(),
                        }
                    )
                    updated.append(merged)
                    landmark = merged
                    replaced = True
                else:
                    updated.append(cur)
            if not replaced:
                updated.append(landmark)
            self.save_skill_landmarks(
                skill_name,
                updated,
                allow_create_custom=allow_create_custom,
                notify=False,
            )
        self._emit_changed("upserted", skill_name=skill_name, landmark_id=landmark.landmark_id)
        return landmark

    def delete_skill_landmark(self, skill_name: str, query: str) -> SpatialLandmark | None:
        with self._lock:
            existing = self.load_skill_landmarks(skill_name)
            hit = match_landmark_in_list(existing, query)
            if hit is None:
                return None
            remaining = [lm for lm in existing if lm.landmark_id != hit.landmark_id]
            self.save_skill_landmarks(skill_name, remaining, notify=False)
        self._emit_changed("deleted", skill_name=skill_name, landmark_id=hit.landmark_id)
        return hit

    # --- Optional Out-of-Teach Draft Staging (`<data_dir>/landmarks_draft.yaml`) ---

    def load_draft_landmarks(self) -> list[SpatialLandmark]:
        with self._lock:
            if not self._draft_file.is_file():
                return []
            try:
                raw = yaml.safe_load(self._draft_file.read_text(encoding="utf-8")) or {}
            except Exception as exc:
                logger.warning("Failed to read draft landmarks from %s: %s", self._draft_file, exc)
                return []
            items = raw.get("landmarks") if isinstance(raw, dict) else []
            out: list[SpatialLandmark] = []
            for item in items or []:
                if isinstance(item, dict):
                    try:
                        out.append(SpatialLandmark.model_validate(item))
                    except Exception:
                        continue
            return out

    def save_draft_landmarks(self, landmarks: list[SpatialLandmark], *, notify: bool = True) -> Path:
        with self._lock:
            payload = {
                "schema_version": "1.0",
                "updated_at_wall": time.time(),
                "landmarks": [lm.model_dump() for lm in landmarks],
            }
            self._atomic_write_text(
                self._draft_file,
                yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            )
        if notify:
            self._emit_changed("draft_saved", skill_name=None)
        return self._draft_file

    def upsert_draft_landmark(self, landmark: SpatialLandmark, *, overwrite: bool = True) -> SpatialLandmark:
        with self._lock:
            existing = self.load_draft_landmarks()
            updated: list[SpatialLandmark] = []
            replaced = False
            for cur in existing:
                if cur.landmark_id == landmark.landmark_id or cur.name == landmark.name:
                    if not overwrite:
                        raise ValueError(f"草稿区已存在地标 '{cur.name}' ({cur.landmark_id})。")
                    merged = landmark.model_copy(
                        update={"created_at_wall": cur.created_at_wall, "updated_at_wall": time.time()}
                    )
                    updated.append(merged)
                    landmark = merged
                    replaced = True
                else:
                    updated.append(cur)
            if not replaced:
                updated.append(landmark)
            self.save_draft_landmarks(updated, notify=False)
        self._emit_changed("upserted", skill_name=None, landmark_id=landmark.landmark_id)
        return landmark

    def delete_draft_landmark(self, query: str) -> SpatialLandmark | None:
        with self._lock:
            existing = self.load_draft_landmarks()
            hit = match_landmark_in_list(existing, query)
            if hit is None:
                return None
            remaining = [lm for lm in existing if lm.landmark_id != hit.landmark_id]
            self.save_draft_landmarks(remaining, notify=False)
        self._emit_changed("deleted", skill_name=None, landmark_id=hit.landmark_id)
        return hit

    def absorb_draft_into_skill(
        self,
        skill_name: str,
        landmark_queries: list[str] | None = None,
        *,
        remove_from_draft: bool = False,
    ) -> list[SpatialLandmark]:
        """Copy matching draft landmarks (or all draft landmarks if queries is None) into `<skill_dir>/landmarks.json`."""
        with self._lock:
            drafts = self.load_draft_landmarks()
            if not drafts:
                return []
            picked: list[SpatialLandmark] = []
            if landmark_queries is None:
                picked = list(drafts)
            else:
                seen_ids: set[str] = set()
                for q in landmark_queries:
                    hit = match_landmark_in_list(drafts, q)
                    if hit is not None and hit.landmark_id not in seen_ids:
                        picked.append(hit)
                        seen_ids.add(hit.landmark_id)
            if not picked:
                return []
            saved: list[SpatialLandmark] = []
            for lm in picked:
                saved.append(self.upsert_skill_landmark(skill_name, lm, overwrite=True, allow_create_custom=True))
            if remove_from_draft:
                absorbed_ids = {lm.landmark_id for lm in picked}
                remaining = [lm for lm in drafts if lm.landmark_id not in absorbed_ids]
                self.save_draft_landmarks(remaining, notify=False)
            return saved

    # --- Unified Resolution & Set Approach ---

    def resolve(self, query: str, *, skill_name: str | None = None) -> tuple[SpatialLandmark | None, str]:
        """Resolve a landmark strictly inside `skill_name` when given, or in draft staging when None.

        Returns `(landmark, scope)` where `scope` is `skill:<slug>` or `draft`.
        """
        if skill_name:
            lms = self.load_skill_landmarks(skill_name)
            hit = match_landmark_in_list(lms, query)
            return hit, f"skill:{skill_name.strip()}"
        drafts = self.load_draft_landmarks()
        return match_landmark_in_list(drafts, query), "draft"

    def set_approach_from_robot(
        self,
        robot: RobotAdapter,
        query: str,
        *,
        skill_name: str | None = None,
    ) -> SpatialLandmark:
        """Bind current live robot posture as `approach_joints_rad` on an existing skill or draft landmark."""
        arm = robot.read_arm_state()
        app_joints = [round(float(v), 5) for v in arm.joint_positions_rad]
        app_pose = {
            "x": round(float(arm.ee_pose.x), 5),
            "y": round(float(arm.ee_pose.y), 5),
            "z": round(float(arm.ee_pose.z), 5),
            "roll": round(float(arm.ee_pose.roll), 5),
            "pitch": round(float(arm.ee_pose.pitch), 5),
            "yaw": round(float(arm.ee_pose.yaw), 5),
        }
        hit, _scope = self.resolve(query, skill_name=skill_name)
        if hit is None:
            scope_txt = f"技能 '{skill_name}'" if skill_name else "草稿区"
            raise KeyError(f"在{scope_txt}中未找到地标 '{query}'。")
        updated = hit.model_copy(
            update={
                "approach_joints_rad": app_joints,
                "approach_ee_pose_base_link": app_pose,
                "approach_offset_m": [0.0, 0.0, 0.0],
                "updated_at_wall": time.time(),
            }
        )
        if skill_name:
            return self.upsert_skill_landmark(skill_name, updated, overwrite=True)
        return self.upsert_draft_landmark(updated, overwrite=True)

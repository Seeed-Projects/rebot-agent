"""Skill Registry: registration, dynamic hot-install/override/uninstall, utterance matching,
LLM schema export, and safety-gated independent testing.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from pydantic import ValidationError

from rebot_agent.core.event_bus import EventBus
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.hardware.base import RobotAdapter
from rebot_agent.safety.states import SafetyState
from rebot_agent.safety.supervisor import SafetySupervisor
from rebot_agent.skills.observation import ObservationAdapter
from rebot_agent.skills.sdk import (
    BaseSkill,
    SafetyLevel,
    SkillContext,
    SkillErrorCode,
    SkillManifest,
    SkillResult,
)
from rebot_agent.world.state_store import WorldStateStore

logger = logging.getLogger("rebot_agent.skills.registry")


class SkillRegistry:
    """Central registry managing built-in, dynamically installed, and external bridged skills."""

    def __init__(self) -> None:
        self._skills: dict[str, BaseSkill[Any, Any]] = {}
        self._enabled: dict[str, bool] = {}
        self._meta_overrides: dict[str, dict[str, Any]] = {}
        self._builtin_backups: dict[str, tuple[BaseSkill[Any, Any], dict[str, Any]]] = {}

    def register(
        self,
        skill: BaseSkill[Any, Any],
        *,
        overwrite: bool = False,
        origin: str = "builtin",
        implementation_mode: str | None = None,
        author: str | None = None,
        tags: list[str] | None = None,
        trigger_keywords: list[str] | None = None,
        removable: bool | None = None,
    ) -> SkillManifest:
        manifest = skill.manifest()
        sid = manifest.skill_id
        overrides_builtin = False

        if sid in self._skills:
            if not overwrite:
                raise ValueError(f"Skill '{sid}' is already registered.")
            prev_meta = self._meta_overrides.get(sid, {})
            if prev_meta.get("origin", "builtin") == "builtin" and origin != "builtin":
                if sid not in self._builtin_backups:
                    self._builtin_backups[sid] = (self._skills[sid], dict(prev_meta))
                overrides_builtin = True
            elif sid in self._builtin_backups and origin != "builtin":
                overrides_builtin = True

        meta: dict[str, Any] = {
            "origin": origin,
            "removable": (origin != "builtin") if removable is None else removable,
            "overrides_builtin": overrides_builtin,
        }
        if overrides_builtin:
            meta["tool_name"] = self._builtin_backups[sid][0].manifest().tool_name
        if implementation_mode is not None:
            meta["implementation_mode"] = implementation_mode
        if author is not None:
            meta["author"] = author
        if tags is not None:
            meta["tags"] = list(tags)
        if trigger_keywords is not None:
            meta["trigger_keywords"] = list(trigger_keywords)

        self._skills[sid] = skill
        self._enabled[sid] = manifest.enabled
        self._meta_overrides[sid] = meta
        final_manifest = self.get_manifest(sid)
        logger.info(
            "Registered skill %s (v%s, origin=%s, mode=%s)",
            sid,
            final_manifest.version,
            final_manifest.origin,
            final_manifest.implementation_mode,
        )
        return final_manifest

    def unregister(self, skill_id: str, *, restore_builtin: bool = True) -> dict[str, Any]:
        """Unregister a skill; if it overrode a built-in skill, automatically restore the built-in."""
        if skill_id not in self._skills:
            return {"removed": False, "restored_builtin": False}

        self._skills.pop(skill_id, None)
        self._enabled.pop(skill_id, None)
        self._meta_overrides.pop(skill_id, None)

        if restore_builtin and skill_id in self._builtin_backups:
            backup_skill, backup_meta = self._builtin_backups.pop(skill_id)
            self._skills[skill_id] = backup_skill
            self._enabled[skill_id] = True
            self._meta_overrides[skill_id] = backup_meta
            logger.info("Uninstalled override for %s and restored built-in skill.", skill_id)
            return {"removed": True, "restored_builtin": True}

        logger.info("Unregistered skill %s.", skill_id)
        return {"removed": True, "restored_builtin": False}

    def set_enabled(self, skill_id: str, enabled: bool) -> SkillManifest:
        if skill_id not in self._skills:
            raise KeyError(f"Skill '{skill_id}' not found.")
        self._enabled[skill_id] = enabled
        return self.get_manifest(skill_id)

    def is_enabled(self, skill_id: str) -> bool:
        return self._enabled.get(skill_id, False)

    def get(self, skill_id: str) -> BaseSkill[Any, Any] | None:
        return self._skills.get(skill_id)

    def get_manifest(self, skill_id: str) -> SkillManifest:
        skill = self._skills.get(skill_id)
        if skill is None:
            raise KeyError(f"Skill '{skill_id}' not found.")
        m = skill.manifest()
        overrides = dict(self._meta_overrides.get(skill_id, {}))
        overrides["enabled"] = self._enabled.get(skill_id, True)
        return m.model_copy(update=overrides)

    def list_manifests(self, *, enabled_only: bool = False) -> list[SkillManifest]:
        result: list[SkillManifest] = []
        for skill_id in sorted(self._skills.keys()):
            if enabled_only and not self._enabled.get(skill_id, True):
                continue
            result.append(self.get_manifest(skill_id))
        return result

    def list_with_status(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for skill_id in sorted(self._skills.keys()):
            skill = self._skills[skill_id]
            manifest = self.get_manifest(skill_id)
            rows.append(
                {
                    **manifest.model_dump(),
                    "runtime": skill.runtime_status,
                }
            )
        return rows

    def match_installed_skill_by_text(self, utterance: str) -> SkillManifest | None:
        """Match dynamically installed (or custom/example) enabled skills by trigger_keywords or name."""
        low = utterance.strip().lower()
        if not low:
            return None

        best_match: tuple[int, SkillManifest] | None = None
        for m in self.list_manifests(enabled_only=True):
            if m.category == "safety_sim":
                continue
            # Prioritize dynamically installed skills (uploaded / remote / local_dir) and example skills
            is_dynamic = m.origin != "builtin" or m.skill_id.startswith("example.")
            if not is_dynamic:
                continue

            score = 0
            for kw in m.trigger_keywords:
                kw_l = kw.strip().lower()
                if kw_l and kw_l in low:
                    score = max(score, 100 + len(kw_l))
            if m.name and m.name.lower() in low:
                score = max(score, 90 + len(m.name))
            if m.skill_id.lower() in low:
                score = max(score, 95)

            if score > 0 and (best_match is None or score > best_match[0]):
                best_match = (score, m)

        return best_match[1] if best_match else None

    def validate_params(self, skill_id: str, params: dict[str, Any]) -> tuple[bool, Any]:
        skill = self._skills.get(skill_id)
        if skill is None:
            return False, f"Unknown skill '{skill_id}'"
        try:
            validated = skill.validate_params(params)
            return True, validated
        except ValidationError as exc:
            return False, f"Parameter validation failed for '{skill_id}': {exc.errors()}"

    def export_llm_tool_schemas(self, *, include_safety_sim: bool = False) -> list[dict[str, Any]]:
        """Export enabled skill manifests as JSON Schemas for LLM Planning / Function Calling."""
        tools: list[dict[str, Any]] = []
        for m in self.list_manifests(enabled_only=True):
            if not include_safety_sim and m.category == "safety_sim":
                continue
            kw_hint = f", keywords={m.trigger_keywords}" if m.trigger_keywords else ""
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": m.skill_id,
                        "description": (
                            f"{m.description} [mode={m.implementation_mode}, "
                            f"safety={m.safety_level.value}, "
                            f"side_effect={m.side_effect_level.value}, "
                            f"resources={[r.value for r in m.required_resources]}{kw_hint}]"
                        ),
                        "parameters": m.input_schema,
                    },
                }
            )
        return tools

    async def test_skill(
        self,
        skill_id: str,
        params: dict[str, Any],
        *,
        world: WorldStateStore,
        robot: RobotAdapter,
        safety: SafetySupervisor,
        observation: ObservationAdapter,
        event_bus: EventBus,
        metrics: MetricsCollector | None = None,
    ) -> SkillResult:
        """Independently test a skill under strict safety gate checks."""
        if skill_id not in self._skills:
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.INVALID_PARAMS,
                message=f"Skill '{skill_id}' is not registered.",
            )
        if not self.is_enabled(skill_id):
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.PRECONDITION_FAILED,
                message=f"Skill '{skill_id}' is disabled.",
            )

        skill = self._skills[skill_id]
        manifest = self.get_manifest(skill_id)

        if manifest.category != "safety_sim" and manifest.safety_level != SafetyLevel.READ_ONLY:
            if safety.state not in (SafetyState.SAFE_IDLE, SafetyState.SAFE_ACTIVE, SafetyState.WARNING):
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.SAFETY_BLOCKED,
                    message=f"Cannot test skill '{skill_id}' while safety state is {safety.state.value}.",
                )
            if safety.is_motion_blocked:
                return SkillResult(
                    ok=False,
                    error_code=SkillErrorCode.SAFETY_BLOCKED,
                    message=f"Cannot test skill '{skill_id}': motion is currently blocked.",
                )

        valid, parsed_or_err = self.validate_params(skill_id, params)
        if not valid:
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.INVALID_PARAMS,
                message=str(parsed_or_err),
            )

        ctx = SkillContext(
            world=world,
            robot=robot,
            safety=safety,
            observation=observation,
            event_bus=event_bus,
            cancel_event=threading.Event(),
            metrics=metrics,
            task_id="skill_test",
            step_id=f"test_{int(time.time())}",
        )
        ok_pre, pre_msg = await skill.check_preconditions(ctx, parsed_or_err)
        if not ok_pre:
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.PRECONDITION_FAILED,
                message=pre_msg,
            )

        return await skill.execute(ctx, parsed_or_err)

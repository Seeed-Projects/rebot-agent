"""ToolRegistry: manages native atomic runtime tools and live-synced executable Skill plugins."""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

from rebot_agent.core.event_bus import EventBus
from rebot_agent.robot_runtime.lease import LeaseScope
from rebot_agent.robot_runtime.tools.models import (
    NativeToolHandler,
    ToolExecutionMode,
    ToolSpec,
)
from rebot_agent.skills.registry import SkillRegistry
from rebot_agent.skills.sdk import SafetyLevel, SkillManifest

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.hardware_profile import HardwareProfileManager

logger = logging.getLogger("rebot_agent.robot_runtime.tools")

# Well-known clean MCP short names for built-in robot skills (MCP-safe ^[a-zA-Z0-9_-]+$)
BUILTIN_SKILL_MCP_NAMES: dict[str, str] = {
    # Production / Hybrid built-in skills (`skills/builtin/`)
    "arm.control": "arm_control",
    "gripper.control": "gripper_control",
    "emotion.play": "play_emotion",
    "interaction.control": "interaction_control",
    "vision.inspect": "vision_inspect",
    "tracking.nanotrack": "track_visual_target",
    "learned.replay": "replay_learned_skill",
    "timing.wait": "wait_for",
    "manipulation.pick_object": "pick_object",
    # Simulation-only 3D pick-and-place skills (`skills/simulation/`, never registered on real hardware)
    "sim.locate_object": "locate_object",
    "sim.pick_object": "pick_object",
    "sim.place_object": "place_object",
}


def canonical_to_mcp_name(skill_id: str) -> str:
    """Convert any dotted skill_id into an MCP-compliant tool name (^[a-zA-Z0-9_-]{1,64}$)."""
    if skill_id in BUILTIN_SKILL_MCP_NAMES:
        return BUILTIN_SKILL_MCP_NAMES[skill_id]
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", skill_id.strip()).strip("_")
    if not safe:
        safe = "custom_tool"
    return safe[:64]


@dataclass
class RegisteredTool:
    spec: ToolSpec
    input_model: type[BaseModel] | None = None
    handler: NativeToolHandler | None = None
    backed_by_skill_id: str | None = None
    dispatch_count: int = 0
    last_status: str = "idle"
    last_error: str = ""
    last_latency_ms: float | None = None


class ToolRegistry:
    """Unified registry for all Robot Runtime atomic Tools exposed to MCP & Context Builder."""

    def __init__(
        self,
        skill_registry: SkillRegistry,
        event_bus: EventBus | None = None,
        hardware_profile: HardwareProfileManager | None = None,
    ) -> None:
        self._skill_registry = skill_registry
        self._event_bus = event_bus
        self._hardware_profile = hardware_profile
        self._lock = threading.RLock()
        self._native_tools: dict[str, RegisteredTool] = {}
        self._skill_tools: dict[str, RegisteredTool] = {}
        self._canonical_to_name: dict[str, str] = {}
        self._name_to_canonical: dict[str, str] = {}
        self._mcp_exposed_overrides: dict[str, bool] = {}
        self.sync_from_skill_registry(notify=False)

    def set_hardware_profile(self, hardware_profile: HardwareProfileManager) -> None:
        self._hardware_profile = hardware_profile

    def register_native(
        self,
        spec: ToolSpec,
        handler: NativeToolHandler,
        *,
        input_model: type[BaseModel] | None = None,
        overwrite: bool = True,
    ) -> ToolSpec:
        """Register a native atomic runtime tool (e.g., robot_state, plan_execute, skill_manage)."""
        with self._lock:
            if spec.name in self._native_tools and not overwrite:
                raise ValueError(f"Tool '{spec.name}' is already registered.")
            if input_model is not None and not spec.input_schema:
                spec = spec.model_copy(update={"input_schema": input_model.model_json_schema()})
            entry = RegisteredTool(spec=spec, input_model=input_model, handler=handler)
            self._native_tools[spec.name] = entry
            self._canonical_to_name[spec.canonical_id] = spec.name
            self._name_to_canonical[spec.name] = spec.canonical_id
        self._emit_changed("native_registered", spec.name)
        return spec

    def sync_from_skill_registry(self, *, notify: bool = True) -> list[str]:
        """Synchronize all built-in and dynamically installed BaseSkills into ToolRegistry."""
        manifests = self._skill_registry.list_manifests(enabled_only=False)
        changed = False
        new_skill_tools: dict[str, RegisteredTool] = {}
        new_canon_map: dict[str, str] = {}
        new_name_map: dict[str, str] = {}

        with self._lock:
            old_names = set(self._skill_tools.keys())
            for m in manifests:
                mcp_name = canonical_to_mcp_name(m.skill_id)
                if mcp_name in self._native_tools:
                    mcp_name = f"skill_{mcp_name}"[:64]
                prev = self._skill_tools.get(mcp_name)
                spec = self._manifest_to_tool_spec(m, mcp_name)
                if mcp_name in self._mcp_exposed_overrides:
                    spec = spec.model_copy(update={"mcp_exposed": self._mcp_exposed_overrides[mcp_name]})
                entry = RegisteredTool(
                    spec=spec,
                    backed_by_skill_id=m.skill_id,
                    dispatch_count=prev.dispatch_count if prev else 0,
                    last_status=prev.last_status if prev else "idle",
                    last_error=prev.last_error if prev else "",
                    last_latency_ms=prev.last_latency_ms if prev else None,
                )
                new_skill_tools[mcp_name] = entry
                new_canon_map[m.skill_id] = mcp_name
                new_name_map[mcp_name] = m.skill_id

            if set(new_skill_tools.keys()) != old_names:
                changed = True
            else:
                for name, entry in new_skill_tools.items():
                    old = self._skill_tools.get(name)
                    if old is None or old.spec != entry.spec:
                        changed = True
                        break

            self._skill_tools = new_skill_tools
            # Rebuild maps preserving native mappings
            self._canonical_to_name = {
                t.spec.canonical_id: n for n, t in self._native_tools.items()
            }
            self._canonical_to_name.update(new_canon_map)
            self._name_to_canonical = {
                n: t.spec.canonical_id for n, t in self._native_tools.items()
            }
            self._name_to_canonical.update(new_name_map)

        if notify and changed:
            self._emit_changed("skills_synced", None)
        return sorted(new_skill_tools.keys())

    @staticmethod
    def _manifest_to_tool_spec(m: SkillManifest, mcp_name: str) -> ToolSpec:
        if m.category == "tracking":
            exec_mode = ToolExecutionMode.PERSISTENT_SERVICE
        elif m.safety_level == SafetyLevel.READ_ONLY:
            exec_mode = ToolExecutionMode.REQUEST_RESPONSE
        else:
            exec_mode = ToolExecutionMode.ASYNC_JOB

        # Hide safety simulation fault-injection skills from default MCP exposure
        mcp_exposed = m.category != "safety_sim"

        # Add optional `wait` parameter hint in schema for async_job / persistent tools
        input_schema = dict(m.input_schema or {"type": "object", "properties": {}})
        if exec_mode == ToolExecutionMode.ASYNC_JOB:
            props = dict(input_schema.get("properties", {}))
            if "wait" not in props:
                props["wait"] = {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "是否等待动作完成并返回后置传感核验结果；单步动作（如复位/折叠/俯视/平视/微调/开合夹爪/表情）建议传 true 一次等到位；"
                        "仅需要非阻塞返回 task_id 时传 false（切勿传 false 后循环轮询 task_control status）。"
                    ),
                }
            input_schema = {**input_schema, "properties": props}

        return ToolSpec(
            name=mcp_name,
            canonical_id=m.skill_id,
            title=m.name,
            description=m.description,
            category=m.category,
            input_schema=input_schema,
            output_schema=dict(m.output_schema or {}),
            execution_mode=exec_mode,
            safety_level=m.safety_level,
            side_effect_level=m.side_effect_level,
            required_resources=list(m.required_resources),
            required_hardware=m.effective_required_hardware(),
            optional_hardware=list(m.optional_hardware),
            preconditions=list(m.preconditions),
            expected_postconditions=list(m.expected_postconditions),
            timeout_sec=m.timeout_sec,
            cancellable=m.cancellable,
            requires_confirmation=m.requires_confirmation,
            can_use_in_plan=True,
            read_only_actions=m.read_only_actions if m.origin == "builtin" else (),
            mcp_exposed=mcp_exposed,
            enabled=m.enabled,
            origin="builtin" if m.origin == "builtin" else "skill_plugin",
            tags=list(m.tags),
            trigger_keywords=list(m.trigger_keywords),
        )

    def resolve_canonical_skill_id(self, name_or_id: str) -> str:
        """Resolve an MCP tool name (e.g. 'pick_object') or canonical skill_id to canonical skill_id."""
        self.sync_from_skill_registry(notify=False)
        clean = name_or_id.strip()
        with self._lock:
            if clean in self._name_to_canonical:
                return self._name_to_canonical[clean]
            # Try underscore -> dot fallback (e.g. 'arm_control' -> 'arm.control')
            for canon in self._canonical_to_name:
                if canon.replace(".", "_") == clean:
                    return canon
        return clean

    def get(self, name_or_canonical: str) -> RegisteredTool | None:
        self.sync_from_skill_registry(notify=False)
        clean = name_or_canonical.strip()
        with self._lock:
            if clean in self._native_tools:
                return self._native_tools[clean]
            if clean in self._skill_tools:
                return self._skill_tools[clean]
            mapped = self._canonical_to_name.get(clean)
            if mapped:
                return self._native_tools.get(mapped) or self._skill_tools.get(mapped)
        return None

    def set_enabled(self, tool_name: str, enabled: bool) -> ToolSpec:
        entry = self.get(tool_name)
        if entry is None:
            raise KeyError(f"Tool '{tool_name}' not found.")
        if entry.backed_by_skill_id is not None:
            self._skill_registry.set_enabled(entry.backed_by_skill_id, enabled)
            self.sync_from_skill_registry(notify=True)
            refreshed = self.get(entry.spec.name)
            assert refreshed is not None
            return refreshed.spec.model_copy(deep=True)
        with self._lock:
            entry.spec = entry.spec.model_copy(update={"enabled": enabled})
        self._emit_changed("enabled_toggled", entry.spec.name)
        return entry.spec.model_copy(deep=True)

    def set_mcp_exposed(self, tool_name: str, mcp_exposed: bool) -> ToolSpec:
        entry = self.get(tool_name)
        if entry is None:
            raise KeyError(f"Tool '{tool_name}' not found.")
        with self._lock:
            self._mcp_exposed_overrides[entry.spec.name] = mcp_exposed
            entry.spec = entry.spec.model_copy(update={"mcp_exposed": mcp_exposed})
        self._emit_changed("mcp_exposed_toggled", entry.spec.name)
        return entry.spec.model_copy(deep=True)

    def record_execution(
        self,
        tool_name: str,
        *,
        ok: bool,
        latency_ms: float,
        error: str = "",
    ) -> None:
        with self._lock:
            entry = self._native_tools.get(tool_name) or self._skill_tools.get(tool_name)
            if entry is not None:
                entry.dispatch_count += 1
                entry.last_status = "ok" if ok else "error"
                entry.last_error = error
                entry.last_latency_ms = round(latency_ms, 2)

    def validate_native_args(self, entry: RegisteredTool, raw_args: dict[str, Any]) -> tuple[bool, Any]:
        if entry.input_model is None:
            return True, raw_args
        try:
            parsed = entry.input_model.model_validate(raw_args)
            return True, parsed.model_dump()
        except ValidationError as exc:
            return False, f"Parameter validation failed for '{entry.spec.name}': {exc.errors()}"

    def list_specs(
        self,
        *,
        enabled_only: bool = False,
        mcp_only: bool = False,
        include_safety_sim: bool = False,
        scope: LeaseScope | None = None,
        visibility_policy: str | None = None,
    ) -> list[ToolSpec]:
        """List registered ToolSpecs, optionally filtering/annotating by live hardware profile."""
        self.sync_from_skill_registry(notify=False)
        hw_snap = self._hardware_profile.snapshot() if self._hardware_profile is not None else None
        policy = visibility_policy or "show_all"
        with self._lock:
            all_entries = [*self._native_tools.values(), *self._skill_tools.values()]
        specs: list[ToolSpec] = []
        for entry in all_entries:
            s = entry.spec
            if enabled_only and not s.enabled:
                continue
            if mcp_only and not s.mcp_exposed:
                continue
            if not include_safety_sim and s.category == "safety_sim":
                continue
            if scope == LeaseScope.READ_ONLY and s.safety_level != SafetyLevel.READ_ONLY:
                continue

            spec_copy = s.model_copy(deep=True)
            if self._hardware_profile is not None and hw_snap is not None and s.required_hardware:
                chk = self._hardware_profile.evaluate_requirements(s.required_hardware, snap=hw_snap)
                if not chk.satisfied:
                    if policy == "hide_all_unavailable":
                        continue
                    if policy == "hide_not_installed" and chk.has_not_installed:
                        continue
                    # Keep installed-but-offline/uncalibrated tool visible with explicit warning suffix
                    reason_hint = "；".join(chk.reasons)
                    spec_copy = spec_copy.model_copy(
                        update={"description": f"{spec_copy.description} [当前不可用: {reason_hint}]"}
                    )
            specs.append(spec_copy)
        specs.sort(key=lambda x: (x.category, x.name))
        return specs

    def list_unavailable_for_hardware(
        self,
        *,
        enabled_only: bool = True,
        mcp_only: bool = True,
        include_safety_sim: bool = False,
    ) -> list[dict[str, Any]]:
        """Return structured summaries of tools currently blocked by missing/offline hardware."""
        if self._hardware_profile is None:
            return []
        self.sync_from_skill_registry(notify=False)
        hw_snap = self._hardware_profile.snapshot()
        with self._lock:
            all_entries = [*self._native_tools.values(), *self._skill_tools.values()]
        blocked: list[dict[str, Any]] = []
        for entry in all_entries:
            s = entry.spec
            if enabled_only and not s.enabled:
                continue
            if mcp_only and not s.mcp_exposed:
                continue
            if not include_safety_sim and s.category == "safety_sim":
                continue
            if not s.required_hardware:
                continue
            chk = self._hardware_profile.evaluate_requirements(s.required_hardware, snap=hw_snap)
            if not chk.satisfied:
                blocked.append(
                    {
                        "name": s.name,
                        "canonical_id": s.canonical_id,
                        "title": s.title,
                        "required_hardware": list(s.required_hardware),
                        "missing_hardware": list(chk.missing_capabilities),
                        "hidden_from_mcp": chk.has_not_installed,
                        "reason": "；".join(chk.reasons),
                    }
                )
        blocked.sort(key=lambda r: str(r["name"]))
        return blocked

    def list_with_status(self, *, visibility_policy: str = "hide_not_installed") -> list[dict[str, Any]]:
        self.sync_from_skill_registry(notify=False)
        hw_snap = self._hardware_profile.snapshot() if self._hardware_profile is not None else None
        with self._lock:
            all_entries = [*self._native_tools.values(), *self._skill_tools.values()]
        rows: list[dict[str, Any]] = []
        for entry in all_entries:
            skill_runtime = None
            if entry.backed_by_skill_id:
                sk = self._skill_registry.get(entry.backed_by_skill_id)
                if sk is not None:
                    skill_runtime = sk.runtime_status

            hw_available = True
            missing_hw: list[str] = []
            hw_reason = ""
            mcp_currently_exposed = entry.spec.enabled and entry.spec.mcp_exposed
            if self._hardware_profile is not None and hw_snap is not None and entry.spec.required_hardware:
                chk = self._hardware_profile.evaluate_requirements(entry.spec.required_hardware, snap=hw_snap)
                hw_available = chk.satisfied
                missing_hw = list(chk.missing_capabilities)
                hw_reason = "；".join(chk.reasons)
                if not chk.satisfied:
                    if visibility_policy == "hide_all_unavailable":
                        mcp_currently_exposed = False
                    elif visibility_policy == "hide_not_installed" and chk.has_not_installed:
                        mcp_currently_exposed = False

            rows.append(
                {
                    **entry.spec.model_dump(),
                    "hardware_available": hw_available,
                    "missing_hardware": missing_hw,
                    "hardware_status_reason": hw_reason,
                    "mcp_currently_exposed": mcp_currently_exposed,
                    "runtime": {
                        "dispatch_count": (
                            skill_runtime["dispatch_count"]
                            if skill_runtime is not None
                            else entry.dispatch_count
                        ),
                        "last_status": entry.last_status,
                        "last_error": entry.last_error,
                        "last_latency_ms": entry.last_latency_ms,
                    },
                }
            )
        rows.sort(key=lambda r: (str(r["category"]), str(r["name"])))
        return rows

    def _emit_changed(self, action: str, tool_name: str | None) -> None:
        if self._event_bus is not None:
            self._event_bus.publish_threadsafe(
                "runtime.tools_changed",
                {"action": action, "tool_name": tool_name},
                source="tool_registry",
                priority=55,
            )

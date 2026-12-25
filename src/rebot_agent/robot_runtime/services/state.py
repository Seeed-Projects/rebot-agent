from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from rebot_agent.robot_runtime.tools.models import ToolCallResult

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


async def robot_state(rt: RobotRuntime, args: dict[str, Any]) -> ToolCallResult:
    registry = rt.tool_registry

    def _build_robot() -> dict[str, Any]:
        hw_snap = rt.hardware_profile.refresh_world_snapshot()
        world = rt.world.snapshot()
        safety = rt.safety.status_snapshot()
        now_m = time.monotonic()
        return {
            "captured_at_wall": world.wall_time,
            "hardware_profile": hw_snap.model_dump(),
            "arm": {
                **world.arm.model_dump(),
                "age_sec": round(max(0.0, now_m - world.arm.sampled_at), 3),
            },
            "gripper": {
                **world.gripper_feedback.model_dump(),
                "age_sec": round(max(0.0, now_m - world.gripper_feedback.sampled_at), 3),
            },
            "safety": {
                "state": safety["state"],
                "reason": safety["reason"],
                "motion_blocked": safety["motion_blocked"],
                "teach_mode": safety.get("teach_mode", False),
                "estop_latched": safety["estop_latched"],
                "hardware_estop_active": safety["hardware_estop_active"],
                "simulation_mode": safety["simulation_mode"],
            },
            "sensors": {k: v.model_dump() for k, v in world.sensors.items()},
            "calibration": {
                "version": world.calibration_version,
                "valid": world.calibration_valid,
                "cameras": dict(world.calibrations),
            },
            "camera_topology": (
                hw_snap.camera_topology.model_dump()
                if hw_snap is not None and hw_snap.camera_topology is not None
                else None
            ),
            "locks": rt.executor.resource_locks_snapshot(),
            "control_lease": rt.leases.snapshot(),
            "active_task": world.active_task.model_dump() if world.active_task else None,
            "tracking": rt.tracking_session.snapshot(),
            "teaching": rt.teaching.status_snapshot(),
            "grasp_policy": {
                "preferred_strategy": rt.config.grasp.preferred_strategy,
                "strategy_priority": list(rt.config.grasp.strategy_priority),
            },
        }

    def _build_world() -> dict[str, Any]:
        world = rt.world.snapshot()
        now_m = time.monotonic()
        objects_fresh = world.is_fresh("objects", rt.config.world.object_ttl_sec, now_m)
        return {
            "captured_at_wall": world.wall_time,
            "calibration_version": world.calibration_version,
            "calibration_valid": world.calibration_valid,
            "objects_is_fresh": objects_fresh,
            "objects_age_sec": (
                round(max(0.0, now_m - world.objects_updated_at), 3) if world.objects_updated_at > 0 else None
            ),
            "desk_surface": rt.config.workspace.desk_surface.model_dump(),
            "desk_zones": world.desk_zones,
            "objects": {
                oid: {
                    "object_id": o.object_id,
                    "label": o.label,
                    "category": o.category,
                    "zone": o.zone,
                    "pose": {
                        "x": o.pose.x,
                        "y": o.pose.y,
                        "z": o.pose.z,
                        "frame_id": o.pose.frame_id,
                        "unit": o.pose.unit,
                    },
                    "fragile": o.fragile,
                    "mass_kg": o.mass_kg,
                    "confidence": o.confidence,
                    "is_fresh": o.is_fresh(now_m),
                }
                for oid, o in world.objects.items()
            },
            "obstacles": [o.model_dump() for o in world.obstacles],
            "human": world.human.model_dump(),
            "latest_doa": (
                {
                    **world.latest_doa.model_dump(),
                    "age_sec": round(max(0.0, now_m - world.latest_doa.sampled_at), 3),
                    "fresh": world.latest_doa.is_fresh(now_m),
                }
                if world.latest_doa
                else None
            ),
        }

    def _build_safety() -> dict[str, Any]:
        return rt.safety.status_snapshot()

    def _build_hardware() -> dict[str, Any]:
        hw_snap = rt.hardware_profile.refresh_world_snapshot()
        return {
            **hw_snap.model_dump(),
            "unavailable_tools": registry.list_unavailable_for_hardware(),
        }

    def _build_capabilities() -> dict[str, Any]:
        policy = rt.config.mcp.tool_visibility_policy
        tool_specs = registry.list_specs(enabled_only=True, mcp_only=True, visibility_policy=policy)
        skill_catalog = rt.skill_manager.get_catalog(enabled_only=True)
        hw_snap = rt.hardware_profile.refresh_world_snapshot()
        return {
            "api_version": "v2",
            "robot_model": rt.config.hardware.model_name,
            "adapter": rt.robot.adapter_name,
            "mode": rt.config.system.mode,
            "is_simulation": rt.robot.is_simulation,
            "arm_limits": rt.config.hardware.arm_limits.model_dump(),
            "control_modes": ["direct_tool_calling", "plan_and_execute_dag"],
            "hardware_profile": hw_snap.model_dump(),
            "tools_count": len(tool_specs),
            "skills_count": len(skill_catalog),
            "unavailable_tools": registry.list_unavailable_for_hardware(),
            "plan_executable_tools": [
                {
                    "name": s.name,
                    "canonical_id": s.canonical_id,
                    "required_hardware": list(s.required_hardware),
                    "safety_level": s.safety_level.value,
                    "side_effect_level": s.side_effect_level.value,
                }
                for s in tool_specs
                if s.can_use_in_plan
            ],
        }

    scope = str(args.get("scope") or "robot")
    if scope == "robot":
        data = _build_robot()
        return ToolCallResult(
            ok=True,
            status="success",
            message=f"Robot safety={data['safety']['state']}, arm_moving={data['arm']['is_moving']}.",
            data=data,
        )
    if scope == "world":
        data = _build_world()
        return ToolCallResult(
            ok=True,
            status="success",
            message=f"World has {len(data['objects'])} perceived object(s) (fresh={data['objects_is_fresh']}).",
            data=data,
        )
    if scope == "safety":
        data = _build_safety()
        return ToolCallResult(
            ok=True,
            status="success",
            message=f"Safety state is {data['state']}.",
            data=data,
        )
    if scope == "hardware":
        data = _build_hardware()
        return ToolCallResult(
            ok=True,
            status="success",
            message=str(data.get("summary_text") or "Loaded hardware profile."),
            data=data,
        )
    if scope == "capabilities":
        data = _build_capabilities()
        return ToolCallResult(
            ok=True,
            status="success",
            message="Loaded robot capabilities.",
            data=data,
        )
    if scope == "all":
        return ToolCallResult(
            ok=True,
            status="success",
            message="Loaded complete robot, world, safety, hardware, and capability state.",
            data={
                "robot": _build_robot(),
                "world": _build_world(),
                "safety": _build_safety(),
                "hardware": _build_hardware(),
                "capabilities": _build_capabilities(),
            },
        )
    return ToolCallResult(
        ok=False,
        status="rejected",
        error_code="INVALID_SCOPE",
        message=f"Unsupported robot_state scope: {scope}",
    )

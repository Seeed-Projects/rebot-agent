"""RobotStateSource abstraction: supports BOTH in-process RobotRuntime and cross-process MCP."""

from __future__ import annotations

import time
from typing import Any, Protocol, runtime_checkable

from rebot_agent.mcp_server.client import RobotMcpClient
from rebot_agent.robot_runtime.lease import LeaseScope
from rebot_agent.robot_runtime.runtime import RobotRuntime


@runtime_checkable
class RobotStateSource(Protocol):
    async def fetch_context_inputs(
        self,
        *,
        include_disabled_tools: bool = False,
        include_safety_sim_tools: bool = False,
        max_recent_tasks: int = 5,
        max_recent_receipts: int = 8,
        memory_query: str = "",
    ) -> dict[str, Any]: ...


class LocalRobotStateSource:
    """Zero-copy in-process state source reading directly from RobotRuntime."""

    def __init__(self, robot_runtime: RobotRuntime) -> None:
        self._rt = robot_runtime

    async def fetch_context_inputs(
        self,
        *,
        include_disabled_tools: bool = False,
        include_safety_sim_tools: bool = False,
        max_recent_tasks: int = 5,
        max_recent_receipts: int = 8,
        memory_query: str = "",
    ) -> dict[str, Any]:
        hw_snap = self._rt.hardware_profile.refresh_world_snapshot()
        world = self._rt.world.snapshot()
        safety = self._rt.safety.status_snapshot()
        now_m = time.monotonic()
        policy = self._rt.config.mcp.tool_visibility_policy

        tool_specs = self._rt.tool_registry.list_specs(
            enabled_only=not include_disabled_tools,
            mcp_only=True,
            include_safety_sim=include_safety_sim_tools,
            scope=LeaseScope.FULL_MOTION,
            visibility_policy=policy,
        )
        unavailable_tools = self._rt.tool_registry.list_unavailable_for_hardware(
            enabled_only=not include_disabled_tools,
            mcp_only=True,
            include_safety_sim=include_safety_sim_tools,
        )
        skill_catalog = [c.model_dump() for c in self._rt.skill_manager.get_catalog(enabled_only=True)]

        active_tasks = self._rt.executor.active_tasks()
        recent_tasks = self._rt.executor.list_tasks(limit=max_recent_tasks)

        robot_state = {
            "mode": self._rt.config.system.mode,
            "adapter": self._rt.robot.adapter_name,
            "is_simulation": self._rt.robot.is_simulation,
            "arm_online": self._rt.robot.is_online(),
            "hardware_profile": {
                "installed_capabilities": list(hw_snap.installed_capabilities),
                "available_capabilities": list(hw_snap.available_capabilities),
                "unavailable_capabilities": dict(hw_snap.unavailable_capabilities),
                "summary": hw_snap.summary_text,
                "peripherals": {
                    pid: {
                        "label": p.label,
                        "kind": p.kind,
                        "installed": p.installed,
                        "status": p.status,
                        "capabilities": list(p.capabilities),
                        "reason": p.reason,
                    }
                    for pid, p in hw_snap.peripherals.items()
                },
            },
            "arm": {
                "ee_pose": {
                    "x": round(world.arm.ee_pose.x, 4),
                    "y": round(world.arm.ee_pose.y, 4),
                    "z": round(world.arm.ee_pose.z, 4),
                    "frame_id": world.arm.ee_pose.frame_id,
                    "unit": world.arm.ee_pose.unit,
                },
                "joint_positions_rad": [round(q, 4) for q in world.arm.joint_positions_rad],
                "is_moving": world.arm.is_moving,
                "controller_stopped": world.arm.controller_stopped,
                "age_sec": round(max(0.0, now_m - world.arm.sampled_at), 3),
            },
            "gripper": {
                "open_ratio": round(world.gripper_feedback.open_ratio, 3),
                "is_holding_detected": world.gripper_feedback.is_holding_detected,
                "held_object_hint": world.gripper_feedback.held_object_hint,
                "contact_force_n": round(world.gripper_feedback.contact_force_n, 3),
                "age_sec": round(max(0.0, now_m - world.gripper_feedback.sampled_at), 3),
            },
            "safety": {
                "state": safety["state"],
                "reason": safety["reason"],
                "motion_blocked": safety["motion_blocked"],
                "teach_mode": safety.get("teach_mode", False),
                "estop_latched": safety["estop_latched"],
                "hardware_estop_active": safety["hardware_estop_active"],
            },
            "calibration": {
                "version": world.calibration_version,
                "valid": world.calibration_valid,
                "cameras": dict(world.calibrations),
            },
            "camera_topology": (
                hw_snap.camera_topology.model_dump()
                if hw_snap.camera_topology is not None
                else None
            ),
            "sensors": {
                sid: {"status": h.status, "fps": h.fps, "error": h.error_message}
                for sid, h in world.sensors.items()
            },
            "locks": self._rt.executor.resource_locks_snapshot(),
            "control_lease": self._rt.leases.snapshot().get("active_lease"),
            "tracking": self._rt.tracking_session.snapshot(),
            "teaching": self._rt.teaching.status_snapshot(),
            "grasp_policy": {
                "preferred_strategy": self._rt.config.grasp.preferred_strategy,
                "strategy_priority": list(self._rt.config.grasp.strategy_priority),
            },
        }
        draft_lms = self._rt.landmarks.load_draft_landmarks()
        if draft_lms:
            robot_state["draft_landmarks"] = [lm.compact_summary() for lm in draft_lms]

        objects_fresh = world.is_fresh("objects", self._rt.config.world.object_ttl_sec, now_m)
        world_state = {
            "desk_surface": self._rt.config.workspace.desk_surface.model_dump(),
            "desk_zones": {
                zid: {"label": z.get("label", zid), "center": z.get("center")}
                for zid, z in world.desk_zones.items()
            },
            "objects_is_fresh": objects_fresh,
            "objects_age_sec": (
                round(max(0.0, now_m - world.objects_updated_at), 3)
                if world.objects_updated_at > 0
                else None
            ),
            "objects": {
                oid: {
                    "object_id": o.object_id,
                    "label": o.label,
                    "category": o.category,
                    "zone": o.zone,
                    "pose": {
                        "x": round(o.pose.x, 4),
                        "y": round(o.pose.y, 4),
                        "z": round(o.pose.z, 4),
                    },
                    "fragile": o.fragile,
                    "mass_kg": o.mass_kg,
                    "is_fresh": o.is_fresh(now_m),
                }
                for oid, o in world.objects.items()
            },
            "obstacles": [
                {"obstacle_id": o.obstacle_id, "distance_m": o.distance_m, "severity": o.severity}
                for o in world.obstacles
            ],
            "human": {
                "detected": world.human.detected,
                "min_distance_m": world.human.min_distance_m,
            },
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

        def _fmt_task(rec: Any) -> dict[str, Any]:
            return {
                "task_id": rec.task_id,
                "plan_id": rec.plan.plan_id,
                "revision": rec.revision,
                "goal": rec.goal,
                "source": rec.source,
                "state": rec.state.value,
                "progress": rec.progress,
                "replan_count": rec.replan_count,
                "failure_reason": rec.failure_reason,
                "confirmation_prompt": rec.confirmation_prompt,
                "steps": [
                    {
                        "step_id": sr.step_id,
                        "title": sr.title,
                        "skill_id": sr.skill_id,
                        "state": sr.state.value,
                        "verification_outcome": sr.verification_outcome,
                        "error_code": sr.error_code,
                        "message": sr.message,
                    }
                    for sr in rec.steps.values()
                ],
            }

        task_context = {
            "active_tasks": [_fmt_task(t) for t in active_tasks],
            "recent_tasks": [_fmt_task(t) for t in recent_tasks],
            "recent_receipts": [
                {
                    "task_id": r.task_id,
                    "step_id": r.step_id,
                    "skill_id": r.skill_id,
                    "reported_success": r.reported_success,
                }
                for r in world.recent_receipts[-max_recent_receipts:]
            ],
        }

        return {
            "tool_definitions": [s.model_dump() for s in tool_specs],
            "unavailable_tools": unavailable_tools,
            "skill_catalog": skill_catalog,
            "robot_state": robot_state,
            "world_state": world_state,
            "task_context": task_context,
            "persistent_memory": self._rt.memory.build_prompt_slice(query=memory_query),
        }


class McpRobotStateSource:
    """Cross-process state source fetching Robot/World/Tasks/Tools/Skills from standalone RobotMcpServer."""

    def __init__(self, mcp_client: RobotMcpClient) -> None:
        self._client = mcp_client

    async def fetch_context_inputs(
        self,
        *,
        include_disabled_tools: bool = False,
        include_safety_sim_tools: bool = False,
        max_recent_tasks: int = 5,
        max_recent_receipts: int = 8,
        memory_query: str = "",
    ) -> dict[str, Any]:
        snapshot = await self._client.fetch_runtime_state(query=memory_query)
        tasks = list(snapshot.get("tasks") or [])[:max_recent_tasks]
        active = [
            t
            for t in tasks
            if t.get("state") not in ("SUCCEEDED", "FAILED", "CANCELLED", "PREEMPTED_BY_SAFETY")
        ]
        return {
            "tool_definitions": list(snapshot.get("tools") or []),
            "unavailable_tools": list(snapshot.get("unavailable_tools") or []),
            "skill_catalog": list(snapshot.get("skills") or []),
            "robot_state": dict(snapshot.get("robot_state") or {}),
            "world_state": dict(snapshot.get("world_state") or {}),
            "task_context": {
                "active_tasks": active,
                "recent_tasks": tasks,
                "recent_receipts": list(snapshot.get("recent_receipts") or [])[-max_recent_receipts:],
            },
            "persistent_memory": dict(snapshot.get("persistent_memory") or {}),
        }

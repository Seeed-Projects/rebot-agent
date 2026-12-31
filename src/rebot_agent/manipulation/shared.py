"""Shared grasp precondition, cancellation, telemetry refresh, and result-mapping helpers.

Reused across manipulation tools (`grasp_object`, `place_object`, and future
manipulation paradigms) without any cross-tool imports.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

from rebot_agent.hardware.base import resolve_gripper_torque_limit_nm
from rebot_agent.manipulation.models import GraspOutcome
from rebot_agent.skills.sdk import SkillContext, SkillErrorCode, SkillResult

T = TypeVar("T")


def check_grasp_gripper_empty(ctx: SkillContext, *, dry_run: bool) -> tuple[bool, str]:
    """Verify the gripper is empty before starting a physical grasp (skipped for dry_run)."""
    if not dry_run and ctx.world.snapshot().gripper_feedback.is_holding_detected:
        return False, "夹爪当前已夹持物体，禁止重复抓取。"
    return True, "OK"


def resolve_grasp_torque_nm(
    ctx: SkillContext,
    *,
    grip_force: str | None,
    max_torque_nm: float | None,
    default_grip_force: str = "normal",
) -> float:
    """Resolve safe gripper torque limit from force preset or explicit Nm override."""
    torque, _ = resolve_gripper_torque_limit_nm(
        ctx.robot.transport_config(),
        grip_force=grip_force or default_grip_force,
        max_torque_nm=max_torque_nm,
        clamp_to_safe=False,
    )
    return float(torque)


async def run_cancellable_worker(
    fn: Callable[..., T],
    *args: Any,
    cancel_event: threading.Event,
) -> T:
    """Run a blocking grasp backend in a worker thread with clean cooperative cancellation."""
    worker = asyncio.create_task(asyncio.to_thread(fn, *args))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # A cancelled to_thread await does not stop the underlying thread.
        cancel_event.set()
        await worker
        raise


async def wait_fresh_gripper_telemetry(
    ctx: SkillContext,
    *,
    action_end: float,
    max_age_ms: float,
) -> None:
    """Wait briefly for a post-action gripper telemetry sample before PostConditionVerifier runs."""
    timeout_s = max(0.0, float(max_age_ms) / 1000.0)
    while time.monotonic() - action_end < timeout_s:
        feedback = await asyncio.to_thread(ctx.robot.read_gripper_feedback)
        if ctx.cancel_event.is_set() or feedback.sampled_at >= action_end:
            break
        await asyncio.sleep(0.005)


_MANIPULATION_ERROR_CODE_ALIASES: dict[str, SkillErrorCode] = {
    "IK_UNREACHABLE": SkillErrorCode.IK_UNREACHABLE,
    "COLLISION_BLOCKED": SkillErrorCode.SAFETY_BLOCKED,
    "LOCALIZATION_FAILED": SkillErrorCode.OBJECT_NOT_FOUND,
    "CALIBRATION_MISSING": SkillErrorCode.CALIBRATION_INVALID,
}


def map_manipulation_error_code(error_code: str | None, *, ok: bool) -> SkillErrorCode:
    """Map manipulation backend error codes cleanly to SkillErrorCode without mislabeling as INTERNAL_ERROR."""
    if ok:
        return SkillErrorCode.OK
    raw = str(error_code or "").strip().upper()
    code = SkillErrorCode.__members__.get(raw) or _MANIPULATION_ERROR_CODE_ALIASES.get(raw)
    if code is None or code == SkillErrorCode.OK:
        return SkillErrorCode.INTERNAL_ERROR
    return code


def build_grasp_skill_result(
    outcome: GraspOutcome,
    *,
    output: dict[str, Any],
    started_at: float,
    action_end: float,
    dry_run: bool,
) -> SkillResult:
    """Convert a GraspOutcome into a standardized SkillResult preserving honest dry_run metadata."""
    code = map_manipulation_error_code(outcome.error_code, ok=outcome.ok)
    metadata = dict(outcome.metadata)
    if not outcome.ok and outcome.error_code:
        metadata.setdefault("backend_error_code", str(outcome.error_code))
    # Only a caller-requested dry run may bypass post-action sensor verification.
    metadata["dry_run"] = bool(dry_run)
    return SkillResult(
        ok=outcome.ok,
        error_code=code,
        message=outcome.message or outcome.termination_reason,
        started_at=started_at,
        finished_at=action_end,
        first_motion_at=outcome.first_motion_at,
        output=output,
        metadata=metadata,
    )

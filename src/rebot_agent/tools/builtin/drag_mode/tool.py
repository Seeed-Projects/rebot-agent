"""Unlimited free-drag / zero-gravity mode MCP tool (`drag_mode`) with heavy-payload support.

Unlike `teach_skill` (which records 25Hz trajectories + 2Hz keyframes with `max_duration_sec`
protection), `drag_mode` enters pure MIT + Pinocchio gravity compensation with NO timeout limit
and NO recording overhead.

Heavy-object support:
- `payload_kg`: manually specify held object mass (0..1.20 kg, conservative 90% anti-float feedforward)
- `auto_weigh` / `weigh_payload`: sensorless 0.5s stationary joint-torque weighing (85% anti-float)
- `keep_gripper_locked`: automatically stays True when holding an object / carrying payload so
  entering drag mode never drops the object; opening/releasing gripper or exiting auto-clears
  payload compensation to 0.0 kg to prevent upward spring-back!
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.hardware.base import MotionCommand, MotionCommandType
from rebot_agent.robot_runtime.lease import CallerContext
from rebot_agent.robot_runtime.tools.models import ToolCallResult, ToolExecutionMode, ToolSpec
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import HardwareResource, SafetyLevel, SideEffectLevel

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


class DragModeInput(BaseModel):
    action: Literal[
        "enter",
        "exit",
        "pause",
        "resume",
        "set_payload",
        "weigh_payload",
        "clear_payload",
        "release_gripper",
        "status",
    ] = Field(
        default="status",
        description=(
            "自由拖拽/零重力模式控制（无超时时间限制，不录制技能，支持带重物负载补偿）："
            "enter（安全进入零重力自由拖拽；可传 payload_kg 或 auto_weigh=true 带重物进入并保持夹爪夹紧）| "
            "exit（安全退出并自动清零负载补偿，posvel 自动在 MIT 锁稳回 park 后切回位置模式）| "
            "pause（原地 0ms 刚性 MIT 锁稳暂停拖拽）| "
            "resume（从暂停态恢复零重力拖拽）| "
            "weigh_payload（原地短暂锁稳松手 0.5s 自动称重并补偿负载，防重物下坠）| "
            "set_payload（手动设置末端负载重量 payload_kg，平滑加载防上飘补偿）| "
            "clear_payload（清零末端负载重力补偿）| "
            "release_gripper（释放夹爪为无阻力手掰态并自动清零负载补偿）| "
            "status（查询当前拖拽/零重力及负载补偿状态）。"
        ),
    )
    park_first: bool = Field(
        default=True,
        description=(
            "[enter] 进入零重力前是否先安全折叠回停靠位 park（默认 true；"
            "在默认 posvel 位置模式下系统会强制先回 park 再切换 MIT，杜绝半空掉臂）。"
        ),
    )
    payload_kg: float | None = Field(
        default=None,
        ge=0.0,
        le=1.20,
        description="[enter/set_payload] 夹爪所携重物重量（kg，范围 0.0~1.20；自动按保守系数补偿防上飘，松爪自动清零）。",
    )
    auto_weigh: bool = Field(
        default=False,
        description="[enter] 进入前/后是否启用 0.5s 静止自动称重以补偿夹爪中重物重量（无需人工报重量）。",
    )
    keep_gripper_locked: bool | None = Field(
        default=None,
        description=(
            "[enter] 进入拖拽时是否保持夹爪夹紧不松手（留空时：若检测到夹爪正在夹持物体、"
            "或传入 payload_kg>0 / auto_weigh=true 则自动保持夹紧防掉落，否则释放为手掰柔顺态）。"
        ),
    )
    keep_paused: bool = Field(
        default=False,
        description="[weigh_payload] 称重完成后是否保持原地锁稳（默认 false，自动恢复零重力拖拽）。",
    )
    kp: float | None = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description="[enter] 可选柔顺位置刚度增益 kp（留空使用硬件 YAML 默认值）。",
    )
    kd: float | None = Field(
        default=None,
        ge=0.0,
        le=5.0,
        description="[enter] 可选柔顺速度阻尼增益 kd（留空使用硬件 YAML 默认值）。",
    )


def register(rt: RobotRuntime, registry: ToolRegistry) -> None:
    """Register the unlimited free-drag / zero-gravity MCP tool `drag_mode`."""
    state_lock = threading.RLock()
    entered_at_mono: list[float | None] = [None]

    def _build_status() -> dict[str, Any]:
        teaching_active = bool(rt.teaching.is_active)
        safety_teach = bool(rt.safety.is_teach_mode)
        free_drag_active = bool(safety_teach and not teaching_active)
        gc_active = bool(rt.robot.is_gravity_comp_active)
        paused = bool(free_drag_active and not gc_active)
        with state_lock:
            if not free_drag_active:
                entered_at_mono[0] = None
            t0 = entered_at_mono[0]
        elapsed_sec = round(max(0.0, time.monotonic() - t0), 1) if (free_drag_active and t0 is not None) else 0.0
        try:
            arm_state = rt.robot.read_arm_state()
            joints_rad = [round(float(x), 4) for x in arm_state.joint_positions_rad]
        except Exception:
            joints_rad = []
        try:
            g_fb = rt.robot.read_gripper_feedback()
            is_holding = bool(g_fb.is_holding_detected)
        except Exception:
            is_holding = False
        arm_mode = str(
            getattr(
                rt.robot,
                "arm_control_mode",
                "simulation" if rt.robot.is_simulation else "posvel",
            )
        )
        return {
            "active": free_drag_active,
            "paused": paused,
            "gravity_comp_active": gc_active,
            "gripper_compliant": bool(getattr(rt.robot, "is_gripper_compliant", False)),
            "is_holding_object": is_holding,
            "payload_kg": float(getattr(rt.robot, "gravity_comp_payload_kg", 0.0)),
            "arm_control_mode": arm_mode,
            "elapsed_sec": elapsed_sec,
            "timeout_sec": None,
            "teaching_active": teaching_active,
            "safety_state": rt.safety.state.value,
            "joints_rad": joints_rad,
        }

    async def _publish_changed(snap: dict[str, Any], *, action: str) -> None:
        await rt.event_bus.publish(
            "drag_mode.changed",
            {**snap, "action": action},
            source="drag_mode_tool",
            priority=80,
        )

    async def _drag_mode(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        action = str(args.get("action") or "status").strip().lower()

        if action == "status":
            snap = _build_status()
            if snap["active"]:
                state_desc = "已暂停锁稳" if snap["paused"] else "零重力自由拖拽中"
                payload_note = f"，负载补偿 {snap['payload_kg']:.2f} kg" if snap["payload_kg"] > 0 else ""
                msg = f"自由拖拽模式：{state_desc}（已持续 {snap['elapsed_sec']:.0f}s，无超时限制{payload_note}）。"
            elif snap["teaching_active"]:
                msg = "当前处于技能示教录制模式中（非独立自由拖拽模式）。"
            else:
                msg = "当前未处于自由拖拽/零重力模式。"
            return ToolCallResult(ok=True, status="success", message=msg, data=snap)

        if action == "enter":
            if rt.teaching.is_active:
                snap = _build_status()
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="TEACHING_ACTIVE",
                    message="当前正在示教录制技能中，请先完成或取消示教，再进入自由拖拽/零重力模式。",
                    data=snap,
                )

            req_payload_kg = float(args["payload_kg"]) if args.get("payload_kg") is not None else 0.0
            auto_weigh = bool(args.get("auto_weigh", False))

            snap_now = _build_status()
            if snap_now["active"]:
                if req_payload_kg > 0.0:
                    p_set = await asyncio.to_thread(rt.robot.set_gravity_comp_payload, req_payload_kg)
                    if not p_set.get("ok"):
                        return ToolCallResult(
                            ok=False,
                            status="rejected",
                            error_code="INVALID_PAYLOAD",
                            message=str(p_set.get("message") or "负载设置失败。"),
                            data=_build_status(),
                        )
                elif auto_weigh:
                    w_res = await asyncio.to_thread(
                        rt.robot.estimate_payload_kg,
                        apply_compensation=True,
                        resume_after=True,
                    )
                    snap_after = _build_status()
                    await _publish_changed(snap_after, action="weigh_payload")
                    return ToolCallResult(
                        ok=bool(w_res.get("ok")),
                        status="success" if w_res.get("ok") else "failed",
                        error_code="" if w_res.get("ok") else "WEIGH_FAILED",
                        message=str(w_res.get("message") or ""),
                        data={**snap_after, **{k: v for k, v in w_res.items() if k not in ("ok", "message")}},
                    )
                if snap_now["paused"]:
                    res = await asyncio.to_thread(rt.robot.resume_gravity_compensation)
                    snap_after = _build_status()
                    await _publish_changed(snap_after, action="resume")
                    return ToolCallResult(
                        ok=bool(res.get("ok")),
                        status="success" if res.get("ok") else "failed",
                        message=str(res.get("message") or "已恢复自由拖拽/零重力模式（无超时限制）。"),
                        data=snap_after,
                    )
                snap_after = _build_status()
                return ToolCallResult(
                    ok=True,
                    status="success",
                    message=(
                        f"当前已处于自由拖拽/零重力模式（无超时限制，当前负载补偿 {snap_after['payload_kg']:.2f} kg）。"
                    ),
                    data=snap_after,
                )

            # Hard Invariant #5: settle any running autonomous task before entering compliant drag
            await rt.executor.soft_stop_all(reason="Entering unlimited free drag zero-gravity mode")

            # Auto-preserve gripper hold lock if carrying a heavy object or explicit keep_gripper_locked
            try:
                g_fb = await asyncio.to_thread(rt.robot.read_gripper_feedback)
                holding_now = bool(g_fb.is_holding_detected)
            except Exception:
                holding_now = False
            raw_keep_grip = args.get("keep_gripper_locked")
            keep_gripper_locked = (
                bool(raw_keep_grip)
                if raw_keep_grip is not None
                else bool(holding_now or req_payload_kg > 0.0 or auto_weigh)
            )

            # Determine park distance BEFORE entry (and optionally auto-weigh in stiff extended pose first!)
            req_park = bool(args.get("park_first", True))
            arm_mode = str(getattr(rt.robot, "arm_control_mode", "simulation" if rt.robot.is_simulation else "posvel"))
            must_park = req_park or (not rt.robot.is_simulation and arm_mode != "mit")

            park_q = rt.robot.get_preset_joints("park")
            away_from_park = False
            if park_q:
                arm_cur = await asyncio.to_thread(rt.robot.read_arm_state)
                q_cur = arm_cur.joint_positions_rad[: len(park_q)]
                max_diff = max(
                    (abs(float(a) - float(b)) for a, b in zip(q_cur, park_q, strict=True)),
                    default=0.0,
                )
                away_from_park = max_diff > 0.12

            # Pre-park stationary weighing when arm is currently extended holding a heavy object!
            pre_weighed_applied_kg: float | None = None
            pre_weigh_note = ""
            if auto_weigh and req_payload_kg <= 0.0 and away_from_park:
                w_pre = await asyncio.to_thread(
                    rt.robot.estimate_payload_kg,
                    apply_compensation=False,
                    resume_after=False,
                )
                if w_pre.get("ok"):
                    pre_weighed_applied_kg = float(w_pre.get("applied_payload_kg") or 0.0)
                    est_kg = float(w_pre.get("estimated_payload_kg") or 0.0)
                    pre_weigh_note = (
                        f"已自动称重（估测 {est_kg:.2f} kg，保守补偿 {pre_weighed_applied_kg:.2f} kg）；"
                        if pre_weighed_applied_kg > 0.0
                        else f"已自动称重（估测 {est_kg:.2f} kg，维持空载补偿）；"
                    )
                else:
                    pre_weigh_note = f"进入前自动称重未就绪（{w_pre.get('message', '')}），进入抬起后可再说「称重」；"

            if must_park and away_from_park:
                park_cmd = MotionCommand(
                    command_type=MotionCommandType.PARK,
                    speed_scale=0.6,
                    metadata={"phase": "pre_drag_park", "source": "drag_mode"},
                )
                verdict_p, park_res = await asyncio.to_thread(
                    rt.safety.execute_guarded_motion,
                    park_cmd,
                    lambda spd: rt.robot.park(speed_scale=spd),
                )
                if not verdict_p.allowed:
                    return ToolCallResult(
                        ok=False,
                        status="rejected",
                        error_code="SAFETY_BLOCKED",
                        message=f"进入拖拽模式前回停靠位（park）被安全门禁拦截：{verdict_p.reason}",
                        data=_build_status(),
                    )
                if park_res is None or not park_res.ok:
                    return ToolCallResult(
                        ok=False,
                        status="failed",
                        error_code="PARK_FAILED",
                        message=(
                            f"进入拖拽模式前回停靠位（park）失败，未切入零重力："
                            f"{park_res.message if park_res else 'park_failed'}"
                        ),
                        data=_build_status(),
                    )

            kp_val = float(args["kp"]) if args.get("kp") is not None else None
            kd_val = float(args["kd"]) if args.get("kd") is not None else None
            ok, msg = await asyncio.to_thread(
                rt.safety.enter_teach_mode,
                reason="free_drag",
                kp=kp_val,
                kd=kd_val,
                park_first=must_park,
                payload_kg=req_payload_kg,
                keep_gripper_locked=keep_gripper_locked,
            )
            if not ok:
                return ToolCallResult(
                    ok=False,
                    status="failed",
                    error_code="DRAG_ENTER_FAILED",
                    message=msg,
                    data=_build_status(),
                )

            # Apply exact pre-weighed 85% mass without double-scaling
            if pre_weighed_applied_kg is not None and pre_weighed_applied_kg > 0.0:
                await asyncio.to_thread(
                    rt.robot.set_gravity_comp_payload,
                    pre_weighed_applied_kg,
                    ramp_duration=0.40,
                    apply_safety_scale=False,
                )

            with state_lock:
                entered_at_mono[0] = time.monotonic()
            snap_after = _build_status()
            await _publish_changed(snap_after, action="enter")

            grip_note = (
                "夹爪已保持夹紧防掉落"
                if keep_gripper_locked
                else "夹爪已释放为无阻力手掰态"
            )
            payload_hint = ""
            if snap_after["payload_kg"] > 0.0:
                payload_hint = f"，当前负载重力补偿 {snap_after['payload_kg']:.2f} kg（松爪自动归零防上飘）"
            elif auto_weigh and not away_from_park:
                payload_hint = "；请先把重物轻抬展开手臂，然后松手说「称重」即可自动补偿重量"

            return ToolCallResult(
                ok=True,
                status="success",
                message=(
                    f"{pre_weigh_note}已进入自由拖拽/零重力模式（无超时时间限制，不录制技能；{grip_note}{payload_hint}）。"
                    "需要时可说「称重」「暂停拖拽」「退出拖拽模式」。"
                ),
                data=snap_after,
            )

        if action == "set_payload":
            if rt.teaching.is_active:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="TEACHING_ACTIVE",
                    message="当前处于示教录制中，请先结束或取消示教。",
                    data=_build_status(),
                )
            if args.get("payload_kg") is None:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="INVALID_PARAMS",
                    message="set_payload 需要提供 payload_kg（范围 0.0~1.20 kg）。",
                    data=_build_status(),
                )
            p_res = await asyncio.to_thread(rt.robot.set_gravity_comp_payload, float(args["payload_kg"]))
            snap_after = _build_status()
            await _publish_changed(snap_after, action="set_payload")
            return ToolCallResult(
                ok=bool(p_res.get("ok")),
                status="success" if p_res.get("ok") else "rejected",
                error_code="" if p_res.get("ok") else "INVALID_PAYLOAD",
                message=str(p_res.get("message") or ""),
                data={**snap_after, **{k: v for k, v in p_res.items() if k not in ("ok", "message")}},
            )

        if action == "clear_payload":
            p_res = await asyncio.to_thread(rt.robot.set_gravity_comp_payload, 0.0, ramp_duration=0.25)
            snap_after = _build_status()
            await _publish_changed(snap_after, action="clear_payload")
            return ToolCallResult(
                ok=bool(p_res.get("ok")),
                status="success" if p_res.get("ok") else "failed",
                message=str(p_res.get("message") or "已清零末端负载重力补偿。"),
                data=snap_after,
            )

        if action == "weigh_payload":
            if rt.teaching.is_active:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="TEACHING_ACTIVE",
                    message="当前处于示教录制中，请先结束或取消示教后再称重。",
                    data=_build_status(),
                )
            keep_paused = bool(args.get("keep_paused", False))
            w_res = await asyncio.to_thread(
                rt.robot.estimate_payload_kg,
                apply_compensation=True,
                resume_after=not keep_paused,
            )
            snap_after = _build_status()
            await _publish_changed(snap_after, action="weigh_payload")
            return ToolCallResult(
                ok=bool(w_res.get("ok")),
                status="success" if w_res.get("ok") else "failed",
                error_code="" if w_res.get("ok") else "WEIGH_FAILED",
                message=str(w_res.get("message") or ""),
                data={**snap_after, **{k: v for k, v in w_res.items() if k not in ("ok", "message")}},
            )

        if action == "pause":
            if rt.teaching.is_active:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="TEACHING_ACTIVE",
                    message="当前处于示教录制模式，请使用示教暂停命令。",
                    data=_build_status(),
                )
            snap_now = _build_status()
            if not snap_now["active"]:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="NOT_IN_DRAG_MODE",
                    message="当前未处于自由拖拽/零重力模式。",
                    data=snap_now,
                )
            res = await asyncio.to_thread(rt.robot.pause_gravity_compensation)
            snap_after = _build_status()
            await _publish_changed(snap_after, action="pause")
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "DRAG_PAUSE_FAILED",
                message=str(res.get("message") or "已原地锁稳当前姿态，说「继续拖拽」恢复零重力，或「退出拖拽模式」恢复正常控制。"),
                data=snap_after,
            )

        if action == "resume":
            if rt.teaching.is_active:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="TEACHING_ACTIVE",
                    message="当前处于示教录制模式，请使用示教继续命令。",
                    data=_build_status(),
                )
            snap_now = _build_status()
            if not snap_now["active"]:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="NOT_IN_DRAG_MODE",
                    message="当前未处于自由拖拽/零重力模式，请先进入拖拽模式。",
                    data=snap_now,
                )
            res = await asyncio.to_thread(rt.robot.resume_gravity_compensation)
            snap_after = _build_status()
            await _publish_changed(snap_after, action="resume")
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "DRAG_RESUME_FAILED",
                message=str(res.get("message") or "已恢复零重力自由拖拽（无超时限制）。"),
                data=snap_after,
            )

        if action == "release_gripper":
            res = await asyncio.to_thread(rt.robot.release_gripper_compliant)
            snap_after = _build_status()
            await _publish_changed(snap_after, action="release_gripper")
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "GRIPPER_RELEASE_FAILED",
                message=str(res.get("message") or "夹爪已释放为无阻力手掰态并已清零负载补偿。"),
                data=snap_after,
            )

        if action == "exit":
            if rt.teaching.is_active:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="TEACHING_ACTIVE",
                    message="当前正在示教录制技能中，请先说「教完了」保存或「取消示教」。",
                    data=_build_status(),
                )
            snap_now = _build_status()
            if not snap_now["active"] and not snap_now["gravity_comp_active"]:
                return ToolCallResult(
                    ok=True,
                    status="success",
                    message="当前未处于自由拖拽/零重力模式。",
                    data=snap_now,
                )
            ok, msg = await asyncio.to_thread(rt.safety.exit_teach_mode, reason="free_drag_exited")
            with state_lock:
                entered_at_mono[0] = None
            snap_after = _build_status()
            await _publish_changed(snap_after, action="exit")
            return ToolCallResult(
                ok=ok,
                status="success" if ok else "failed",
                error_code="" if ok else "DRAG_EXIT_FAILED",
                message=f"已安全退出自由拖拽/零重力模式（负载补偿已归零）。{msg}" if ok else msg,
                data=snap_after,
            )

        return ToolCallResult(
            ok=False,
            status="rejected",
            error_code="INVALID_ACTION",
            message=f"Unsupported drag_mode action: {action}",
        )

    registry.register_native(
        ToolSpec(
            foreground_alias="drag_mode",
            control_mode="drag_mode",
            stationary_actions=("status",),
            guidance='- `drag_mode(action="enter|exit|pause|resume|weigh_payload|set_payload|clear_payload|release_gripper|status", payload_kg=..., auto_weigh=false)`：独立自由拖拽/零重力模式（MIT 重力补偿，不录制技能且**无任何超时时间限制**；支持带重物进入自动锁爪 + 0.5s 静止称重或手动 `payload_kg` 补偿，松爪自动归零防上飘）',
            name="drag_mode",
            canonical_id="runtime.drag_mode",
            title="自由拖拽/零重力模式（无超时限制，支持带重物补偿）",
            description=(
                "控制机械臂进入/暂停/恢复/退出自由拖拽（MIT 重力补偿）模式，不录制技能且无任何超时时间限制。"
                "支持带重物进入拖拽（自动保持夹爪夹紧，支持 0.5s 静止自动称重 `auto_weigh`/`weigh_payload` "
                "或手动 `payload_kg` 补偿防下坠，并在张开/释放夹爪或退出时自动清零防上飘）。"
            ),
            category="arm",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            required_resources=[HardwareResource.ARM_MOTION],
            required_hardware=["arm"],
            source="native_runtime",
            mcp_exposed=True,
            tags=["drag", "gravity_comp", "zero_gravity", "payload", "arm", "mcp"],
        ),
        _drag_mode,
        input_model=DragModeInput,
    )

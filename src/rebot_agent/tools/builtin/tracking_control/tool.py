"""Lock-free live visual tracking control & voice adjustment MCP Tool (`tracking_control`).

Runs as a native runtime tool so voice/text framing and distance adjustments ("离太远了，过来5cm",
"把我往画面左边挪一点", "放大一点", "换追水杯", "停止跟拍") take effect immediately WITHOUT
deadlocking against the active `track_visual_target` task's exclusive `ARM_MOTION` lock.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.robot_runtime.lease import CallerContext
from rebot_agent.robot_runtime.tools.models import ToolCallResult, ToolExecutionMode, ToolSpec
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import SafetyLevel, SideEffectLevel

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


class TrackingControlInput(BaseModel):
    action: Literal["status", "adjust", "retarget", "pause", "resume", "stop"] = Field(
        default="status",
        description=(
            "实时追踪会话控制："
            "status（查询当前追踪状态、构图锚点与光轴微调进度）| "
            "adjust（追踪中实时调节：沿光轴前进/后退 forward_m、画面位置 delta_u/delta_v 或 target_u/target_v、"
            "画面大小 scale_factor/target_height_ratio、居中 reset_framing、速度 speed_scale、跟距开关 distance_keeping）| "
            "retarget（不中断跟拍热切换目标框 bbox 或按 target_query 重新检测锁框）| "
            "pause（平滑刹停保持）| resume（零速软恢复）| stop（停稳确认并停止跟拍）。"
        ),
    )
    # adjust parameters
    forward_m: float = Field(
        default=0.0,
        ge=-0.20,
        le=0.20,
        description="[adjust] 沿相机光轴前进(+)/后退(-) 精确距离（米），如 +0.05 表示靠近 5cm，到位后自动重锚定大小防回弹。",
    )
    delta_u: float = Field(
        default=0.0,
        ge=-0.40,
        le=0.40,
        description="[adjust] 期望目标在画面中水平位置相对偏移（负=放画面左边，正=放画面右边，如 ±0.10）。",
    )
    delta_v: float = Field(
        default=0.0,
        ge=-0.40,
        le=0.40,
        description="[adjust] 期望目标在画面中垂直位置相对偏移（负=放画面上方，正=放画面下方，如 ±0.10）。",
    )
    target_u: float | None = Field(
        default=None,
        ge=0.15,
        le=0.85,
        description="[adjust] 期望目标在画面中的绝对水平锚点 u ∈ [0.15, 0.85]（0.5 为居中）。",
    )
    target_v: float | None = Field(
        default=None,
        ge=0.15,
        le=0.85,
        description="[adjust] 期望目标在画面中的绝对垂直锚点 v ∈ [0.15, 0.85]（0.5 为居中）。",
    )
    scale_factor: float | None = Field(
        default=None,
        ge=0.50,
        le=2.00,
        description="[adjust] 期望目标画面大小相对倍率（>1.0 放大拉近，如 1.20；<1.0 缩小拉远，如 0.80）。",
    )
    target_height_ratio: float | None = Field(
        default=None,
        ge=0.08,
        le=0.80,
        description="[adjust] 期望目标框高度占画面比例（0.08~0.80）。",
    )
    reset_framing: bool = Field(
        default=False,
        description="[adjust] 是否将构图锚点恢复到画面正中央 (0.5, 0.5)。",
    )
    distance_keeping: bool | None = Field(
        default=None,
        description="[adjust] 是否启用沿光轴距离保持（false 则仅左右上下转动跟随，不前后推拉）。",
    )
    speed_scale: float | None = Field(
        default=None,
        ge=0.05,
        le=1.0,
        description="[adjust] 实时调整伺服速度倍率（0.05~1.0）。",
    )
    appearance_thresh: float | None = Field(
        default=None,
        ge=0.0,
        le=0.90,
        description="[adjust] 实时调整 NanoTrack 核心区 HSV 防漂移阈值（0.0 关闭）。",
    )
    # retarget parameters
    bbox: tuple[float, float, float, float] | None = Field(
        default=None,
        description="[retarget] 新的归一化目标框 [x1, y1, x2, y2]。",
    )
    target_query: str | None = Field(
        default=None,
        description="[retarget] 新目标名称/语义（如 '水杯' / 'face'），省略 bbox 时自动检测锁框。",
    )
    detector: Literal["auto", "face", "yolo", "vlm"] = Field(
        default="auto",
        description="[retarget] 自动检测使用的后端。",
    )
    reason: str = Field(default="", description="[stop] 停止原因说明。")


def register(rt: RobotRuntime, registry: ToolRegistry) -> None:
    """Register `tracking_control` native tool into `ToolRegistry`."""

    async def _tracking_control(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        params = TrackingControlInput.model_validate(args)
        session = rt.tracking_session

        if params.action == "status":
            snap = session.snapshot()
            msg = (
                f"当前正在跟拍「{snap['target_label']}」（状态={snap['state']}，"
                f"构图锚点=({snap['framing']['u_ref_norm']:.2f}, {snap['framing']['v_ref_norm']:.2f})，"
                f"参考框高={snap['framing']['h_ref_norm']:.2f}）。"
                if snap.get("active")
                else "当前没有活跃的视觉跟拍会话。"
            )
            return ToolCallResult(ok=True, status="success", error_code="OK", message=msg, data=snap)

        if params.action == "stop":
            task_id = session.active_task_id()
            if not task_id:
                return ToolCallResult(
                    ok=True,
                    status="success",
                    error_code="OK",
                    message="当前没有正在运行的视觉跟拍任务。",
                    data=session.snapshot(),
                )
            try:
                rec = await rt.executor.cancel_task(
                    task_id,
                    reason=params.reason or "Stopped via tracking_control",
                )
            except KeyError:
                return ToolCallResult(
                    ok=True,
                    status="success",
                    error_code="OK",
                    message="视觉跟拍任务已结束。",
                    data=session.snapshot(),
                )
            return ToolCallResult(
                ok=True,
                status="cancelled",
                error_code="OK",
                message=f"已停止视觉跟拍并完成停稳确认（任务 {rec.task_id}，状态={rec.state.value}）。",
                task_id=rec.task_id,
                data={"task_id": rec.task_id, "task_state": rec.state.value, "tracking": session.snapshot()},
            )

        if not session.is_active():
            hint = (
                "若需直接沿相机光轴移动，请调用 arm_control(action='move_camera_relative', forward_m=...)；"
                "若需开启持续跟拍，请先调用 track_visual_target。"
            )
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="NO_ACTIVE_TRACKING",
                message=f"当前没有运行中的视觉跟拍会话，无法执行 {params.action}。{hint}",
                data=session.snapshot(),
            )

        if params.action in ("pause", "resume"):
            ok, err = session.enqueue_command(params.action, {})
            if not ok:
                return ToolCallResult(ok=False, status="rejected", error_code="NO_ACTIVE_TRACKING", message=err)
            msg = "已暂停视觉跟拍，机械臂平滑减速保持当前姿态。" if params.action == "pause" else "已恢复视觉跟拍。"
            return ToolCallResult(
                ok=True,
                status="success",
                error_code="OK",
                message=msg,
                task_id=session.active_task_id(),
                data=session.snapshot(),
            )

        if params.action == "retarget":
            new_box = params.bbox
            new_label = params.target_query or ""
            if new_box is None:
                if not params.target_query:
                    return ToolCallResult(
                        ok=False,
                        status="rejected",
                        error_code="INVALID_PARAMS",
                        message="retarget 需要提供 bbox 或 target_query。",
                    )
                frame, _, meta = await asyncio.to_thread(rt.calibration.camera.capture_frames)
                if not meta.get("live"):
                    return ToolCallResult(
                        ok=False,
                        status="failed",
                        error_code="CAMERA_CAPTURE_FAILED",
                        message="无法抓取当前相机画面以重新锁定目标。",
                    )
                det = await rt.object_detector.detect_async(
                    frame, query=params.target_query, detector=params.detector
                )
                if det.best_match is None:
                    return ToolCallResult(
                        ok=False,
                        status="failed",
                        error_code="OBJECT_NOT_FOUND",
                        message=det.message or f"未在当前画面中检测到「{params.target_query}」。",
                        data=det.model_dump(),
                    )
                new_box = det.best_match.bbox_norm
                new_label = det.best_match.label_zh or det.best_match.label
            else:
                x1, y1, x2, y2 = new_box
                if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                    return ToolCallResult(
                        ok=False,
                        status="rejected",
                        error_code="INVALID_PARAMS",
                        message="retarget 的 bbox 必须是合法归一化框 [x1, y1, x2, y2]。",
                    )

            ok, err = session.enqueue_command(
                "retarget",
                {
                    "bbox_norm": list(new_box),
                    "label": new_label or "target",
                    "target_query": params.target_query,
                },
            )
            if not ok:
                return ToolCallResult(ok=False, status="rejected", error_code="NO_ACTIVE_TRACKING", message=err)
            return ToolCallResult(
                ok=True,
                status="success",
                error_code="OK",
                message=f"已在线切换跟拍目标为「{new_label or '新目标'}」。",
                task_id=session.active_task_id(),
                data={"bbox_norm": list(new_box), "label": new_label, "tracking": session.snapshot()},
            )

        # action == "adjust"
        adjust_payload: dict[str, Any] = {}
        summary_parts: list[str] = []
        if abs(params.forward_m) >= 0.004:
            adjust_payload["forward_m"] = float(params.forward_m)
            adjust_payload["reanchor_on_complete"] = True
            direction = "前进靠近" if params.forward_m > 0 else "后退远离"
            summary_parts.append(f"沿镜头方向{direction} {abs(params.forward_m) * 100:.1f}cm 并自动锁定新距离")
        if params.reset_framing:
            adjust_payload["reset_framing"] = True
            summary_parts.append("构图恢复居中")
        if params.target_u is not None:
            adjust_payload["target_u"] = float(params.target_u)
            summary_parts.append(f"水平构图锚点设为 {params.target_u:.2f}")
        elif abs(params.delta_u) >= 1e-4:
            adjust_payload["delta_u"] = float(params.delta_u)
            summary_parts.append(f"水平构图{'右' if params.delta_u > 0 else '左'}移 {abs(params.delta_u)*100:.0f}%")
        if params.target_v is not None:
            adjust_payload["target_v"] = float(params.target_v)
            summary_parts.append(f"垂直构图锚点设为 {params.target_v:.2f}")
        elif abs(params.delta_v) >= 1e-4:
            adjust_payload["delta_v"] = float(params.delta_v)
            summary_parts.append(f"垂直构图{'下' if params.delta_v > 0 else '上'}移 {abs(params.delta_v)*100:.0f}%")
        if params.target_height_ratio is not None:
            adjust_payload["target_height_ratio"] = float(params.target_height_ratio)
            summary_parts.append(f"目标画面高度占比设为 {params.target_height_ratio*100:.0f}%")
        elif params.scale_factor is not None and abs(params.scale_factor - 1.0) >= 1e-4:
            adjust_payload["scale_factor"] = float(params.scale_factor)
            summary_parts.append(f"目标画面大小缩放 {params.scale_factor:.2f}x")
        if params.distance_keeping is not None:
            adjust_payload["distance_keeping"] = bool(params.distance_keeping)
            summary_parts.append("开启距离保持" if params.distance_keeping else "关闭前后距离保持")
        if params.speed_scale is not None:
            adjust_payload["speed_scale"] = float(params.speed_scale)
            summary_parts.append(f"追踪速度倍率调为 {int(round(params.speed_scale*100))}%")
        if params.appearance_thresh is not None:
            adjust_payload["appearance_thresh"] = float(params.appearance_thresh)
            summary_parts.append(f"防漂移阈值调为 {params.appearance_thresh:.2f}")

        if not adjust_payload:
            return ToolCallResult(
                ok=False,
                status="rejected",
                error_code="INVALID_PARAMS",
                message="tracking_control(action='adjust') 需要至少指定一项调节参数（如 forward_m / delta_u / delta_v / scale_factor / reset_framing / speed_scale / distance_keeping）。",
            )

        ok, err = session.enqueue_command("adjust", adjust_payload)
        if not ok:
            return ToolCallResult(ok=False, status="rejected", error_code="NO_ACTIVE_TRACKING", message=err)

        # Wait briefly (up to ~120ms) so the tracking loop consumes the adjustment and updates live snapshot
        await asyncio.sleep(0.06)
        snap = session.snapshot()
        return ToolCallResult(
            ok=True,
            status="success",
            error_code="OK",
            message=f"已在线应用跟拍调节：{'，'.join(summary_parts)}。",
            task_id=session.active_task_id(),
            data={"applied": adjust_payload, "tracking": snap},
        )

    registry.register_native(
        ToolSpec(
            stationary_actions=("adjust", "pause", "resume", "retarget"),
            guidance='- `tracking_control(action="status|adjust|retarget|pause|resume|stop", ...)`：视觉跟拍运行中无锁冲突实时调节（沿光轴前进/后退 `forward_m` 并自动重锚距、调整画面位置 `delta_u/delta_v/reset_framing` 与大小 `scale_factor`、在线换目标、暂停/恢复与停稳停止）',
            read_only_actions=('status',),
            name="tracking_control",
            canonical_id="runtime.tracking_control",
            title="实时视觉跟拍在线调节与控制",
            description=(
                "在 NanoTrack 视觉跟拍运行期间无锁冲突地实时调节构图与远近：支持查询状态 (status)、"
                "沿光轴前进/后退并自动锁距 (adjust: forward_m)、调整目标在画面中的位置 (delta_u/delta_v/target_u/target_v/reset_framing) "
                "与大小 (scale_factor/target_height_ratio)、调节速度与跟距开关、热切换追踪目标 (retarget)、暂停/恢复及停稳停止 (stop)。"
            ),
            category="tracking",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            required_hardware=["arm", "camera"],
            timeout_sec=12.0,
            tags=["tracking", "framing", "ibvs", "adjust", "zoom", "distance"],
        ),
        _tracking_control,
        input_model=TrackingControlInput,
    )

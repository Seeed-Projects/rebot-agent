"""Unified kinesthetic teaching MCP tool (`teach_skill`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.robot_runtime.landmarks import LandmarkKind
from rebot_agent.robot_runtime.lease import CallerContext
from rebot_agent.robot_runtime.tools.models import ToolCallResult, ToolExecutionMode, ToolSpec
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import HardwareResource, SafetyLevel, SideEffectLevel

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


class TeachSkillInput(BaseModel):
    action: Literal[
        "start",
        "status",
        "gripper",
        "mark_step",
        "mark_anchor",
        "mark_landmark",
        "stage_approach",
        "begin_tool_step",
        "end_tool_step",
        "insert_tool_step",
        "add_wait",
        "pause",
        "resume",
        "finish",
        "cancel",
        "optimize",
        "refine",
        "re_teach_segment",
        "rollback_refine",
    ] = Field(
        default="status",
        description=(
            "拖动示教与技能优化操作："
            "start（开启重力补偿拖动示教，支持 teach_mode='auto'|'waypoint'）| status（查询示教状态）| "
            "gripper（示教中控制夹爪开合防掉落）| mark_step（记录步骤标注）| "
            "mark_anchor（记录 L2 预对准视觉锚点）| "
            "mark_landmark（示教中记录归属本技能的 6-DoF 空间地标）| stage_approach（暂存双点无碰撞进出预备位）| "
            "begin_tool_step / end_tool_step（方式2手拖占位自动裁剪：占位区间原始手拖帧编译时自动替换为声明式 Tool 调用）| "
            "insert_tool_step（零跨度直接插入一条声明式 Tool 步骤，适合 waypoint 模式）| "
            "add_wait（插入参数化等待段）| pause/resume（暂停锁稳/继续拖动）| "
            "finish（结束示教并编译保存，可按需指定 compile_mode）| cancel（放弃示教）| "
            "optimize / refine / re_teach_segment / rollback_refine（已学技能优化与微调）。"
        ),
    )
    goal: str | None = Field(default=None, description="[start] 要学习的任务中文/英文目标描述，如「泡咖啡」。")
    teach_mode: Literal["auto", "trajectory", "waypoint"] = Field(
        default="auto",
        description="[start] 示教模式：auto（默认统一入口：无 Tool 则纯 L1，插 Tool 则自动编译为混合 DAG）| waypoint（打点编排模式：只采地标/Tool/夹爪/等待，不回放手拖轨迹）。",
    )
    compile_mode: Literal["auto", "trajectory", "waypoint"] | None = Field(
        default=None,
        description="[finish] 可选在结束编译时覆盖编译模式（auto/trajectory/waypoint）。",
    )
    skill_name: str | None = Field(
        default=None,
        description="[start/finish/optimize/refine/re_teach_segment/rollback_refine] 技能英文 slug，如 'make-coffee'。",
    )
    landmark_name: str | None = Field(
        default=None,
        description="[mark_landmark] 空间地标名称（如「咖啡机出水口」「美式按钮」）。",
    )
    landmark_kind: LandmarkKind = Field(
        default="pose",
        description="[mark_landmark] 地标类型：pose | place_zone | recess_target | press_target | grasp_point | waypoint。",
    )
    landmark_phase: Literal["approach_then_target", "target", "approach", "retract"] = Field(
        default="approach_then_target",
        description="[mark_landmark] waypoint 编排前往该地标时的阶段模式。",
    )
    tool_name: str | None = Field(
        default=None,
        description="[begin_tool_step/insert_tool_step] 要替换为的 Tool/Skill 名称（如 'grasp_wrist_rgb'、'vision_detect'、'arm_control'）。",
    )
    tool_params: dict[str, Any] = Field(
        default_factory=dict,
        description="[begin_tool_step/insert_tool_step] 该 Tool 步骤的静态/默认参数字典。",
    )
    param_bindings: dict[str, str] = Field(
        default_factory=dict,
        description="[begin_tool_step/insert_tool_step] 参数模板映射，如 {'target': 'cup'} 会编译为 target='{{cup}}'。",
    )
    description: str | None = Field(default=None, description="[finish] 可选技能描述。")
    trigger_phrases: list[str] | None = Field(default=None, description="[finish/refine] 自然语言触发短语列表。")
    gripper_action: Literal["open", "close", "half", "set", "release"] = Field(
        default="close",
        description="[gripper] 夹爪动作：open（松开张开）| close（夹紧闭合）| half（半开）| set（按 open_ratio）| release（释放为手掰柔顺态）。",
    )
    open_ratio: float | None = Field(default=None, ge=0.0, le=1.0, description="[gripper] 仅 action='set' 时的开合比例。")
    step_label: str | None = Field(default=None, description="[mark_step/mark_anchor/add_wait/gripper] 步骤语义标注。")
    target_query: str | None = Field(default=None, description="[mark_anchor/refine] L2 视觉锚点目标物体名（如 '水杯'/'按钮'）。")
    wait_sec: float | None = Field(default=None, ge=0.3, le=300.0, description="[add_wait] 等待时长（秒）。")
    overwrite: bool = Field(default=True, description="[finish] 若同名习得技能已存在是否覆盖更新。")
    # Post-teaching optimization & refinement parameters
    segment_id: str | None = Field(
        default=None,
        description="[optimize/refine/re_teach_segment] 目标步骤段 ID、序号或中文名（如 'motion_1' / '第1段' / '拿杯子' / 'all'）。",
    )
    optimize_mode: Literal["simplify_transit", "direct_transit", "smooth_all"] = Field(
        default="simplify_transit",
        description="[optimize] 轨迹优化模式：simplify_transit（保形化简自由转移段，推荐）| direct_transit（平滑直达）| smooth_all（全段轻度平滑）。",
    )
    simplify_tol_rad: float = Field(default=0.06, ge=0.015, le=0.25, description="[optimize] RDP 关键航点化简容差（弧度）。")
    drop_short_waits_sec: float | None = Field(
        default=None,
        ge=0.3,
        le=10.0,
        description="[optimize] 可选清理短于该秒数的无标注犹豫停顿段。",
    )
    offset_xyz_m: list[float] | None = Field(
        default=None,
        description="[refine] 段级笛卡尔增量偏置 [dx, dy, dz]（米制，单次限幅 ±0.05m，如往左1cm传 [0, 0.01, 0]）。",
    )
    offset_yaw_deg: float | None = Field(default=None, ge=-15.0, le=15.0, description="[refine] 段级偏航角增量（度）。")
    reset_offsets: bool = Field(default=False, description="[refine] 是否清零匹配段的空间偏置。")
    speed_scale: float | None = Field(default=None, ge=0.1, le=1.0, description="[refine] 单段或默认回放速度倍率。")
    apply_speed_globally: bool = Field(default=False, description="[refine] true 改全局默认速度，false 改指定段速度。")
    wait_overrides: dict[str, float] | None = Field(default=None, description="[refine] 持久化更新等待段时长（秒）。")
    visual_alignment_mode: Literal["auto", "required", "off"] | None = Field(
        default=None,
        description="[refine] 切换该技能的 L2 视觉对准策略（off 即按纯 L1 走）。",
    )
    verify_mode: Literal["auto", "proprioceptive", "vlm", "off"] | None = Field(
        default=None,
        description="[refine] 切换该技能的动作后闭环验收模式。",
    )
    delete_segment_id: str | None = Field(default=None, description="[refine] 删除冗余步骤段（如误录等待段）。")
    grip_force: Literal["soft", "normal", "firm"] | None = Field(
        default=None,
        description="[refine] 持久化调整习得技能抓取力度档位：soft（轻柔~0.40Nm）| normal（标准~0.90Nm）| firm（牢固~1.80Nm抓重物）。",
    )
    max_torque_nm: float | None = Field(
        default=None,
        ge=0.15,
        le=2.20,
        description="[refine] 可选自定义夹爪最大力矩上限（Nm，安全上限 2.20 Nm）。",
    )
    revision_id: str | None = Field(default=None, description="[rollback_refine] 可选指定回滚的版本号，留空则撤销最近一次。")


def register(rt: RobotRuntime, registry: ToolRegistry) -> None:
    async def _teach_skill(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        action = str(args.get("action") or "status")

        if action == "status":
            snap = rt.teaching.status_snapshot()
            msg = (
                f"正在示教「{snap['goal']}」（状态={snap['state']}，已采 {snap['sample_count']} 帧，耗时 {snap['elapsed_sec']}s）。"
                if snap.get("active")
                else "当前未处于示教模式。"
            )
            return ToolCallResult(ok=True, status="success", message=msg, data=snap)

        if action == "start":
            t_mode = str(args.get("teach_mode") or "auto")
            if t_mode not in ("auto", "trajectory", "waypoint"):
                t_mode = "auto"
            res = await rt.teaching.start_session(
                goal=str(args.get("goal") or "").strip() or "自定义示教动作",
                skill_name=args.get("skill_name"),
                teach_mode=t_mode,  # type: ignore[arg-type]
            )
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "TEACH_START_FAILED",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "gripper":
            g_act = str(args.get("gripper_action") or "close")
            if g_act not in ("open", "close", "half", "set", "release"):
                g_act = "close"
            res = await rt.teaching.control_gripper(
                g_act,  # type: ignore[arg-type]
                open_ratio=args.get("open_ratio"),
                label=str(args.get("step_label") or ""),
            )
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "TEACH_GRIPPER_FAILED",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "mark_step":
            res = await rt.teaching.mark_step(str(args.get("step_label") or ""))
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "rejected",
                error_code="" if res.get("ok") else "INVALID_PARAMS",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "mark_anchor":
            res = await rt.teaching.mark_anchor(
                label=str(args.get("step_label") or ""),
                target_query=str(args.get("target_query") or ""),
            )
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "TEACH_ANCHOR_FAILED",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "stage_approach":
            res = await rt.teaching.stage_landmark_approach()
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "TEACH_APPROACH_FAILED",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "mark_landmark":
            lm_name = str(args.get("landmark_name") or args.get("step_label") or "").strip()
            lm_kind = str(args.get("landmark_kind") or "pose").strip()
            if lm_kind not in ("pose", "place_zone", "recess_target", "press_target", "grasp_point", "waypoint"):
                lm_kind = "pose"
            lm_phase = str(args.get("landmark_phase") or "approach_then_target").strip()
            if lm_phase not in ("approach_then_target", "target", "approach", "retract"):
                lm_phase = "approach_then_target"
            res = await rt.teaching.mark_landmark(
                name=lm_name,
                kind=lm_kind,  # type: ignore[arg-type]
                landmark_phase=lm_phase,  # type: ignore[arg-type]
                overwrite=bool(args.get("overwrite", True)),
            )
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "TEACH_LANDMARK_FAILED",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "begin_tool_step":
            res = await rt.teaching.begin_tool_step(
                tool_name=str(args.get("tool_name") or "").strip(),
                tool_params=dict(args.get("tool_params") or {}),
                param_bindings=dict(args.get("param_bindings") or {}),
                label=str(args.get("step_label") or ""),
            )
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "TEACH_TOOL_STEP_FAILED",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "end_tool_step":
            res = await rt.teaching.end_tool_step(label=str(args.get("step_label") or ""))
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "TEACH_TOOL_STEP_FAILED",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "insert_tool_step":
            res = await rt.teaching.insert_tool_step(
                tool_name=str(args.get("tool_name") or "").strip(),
                tool_params=dict(args.get("tool_params") or {}),
                param_bindings=dict(args.get("param_bindings") or {}),
                label=str(args.get("step_label") or ""),
            )
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "TEACH_TOOL_STEP_FAILED",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "add_wait":
            dur = float(args.get("wait_sec") or 3.0)
            res = await rt.teaching.add_wait(dur, label=str(args.get("step_label") or ""))
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "TEACH_WAIT_FAILED",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "pause":
            res = await rt.teaching.pause_session()
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "resume":
            res = await rt.teaching.resume_session()
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "finish":
            c_mode = args.get("compile_mode")
            if c_mode not in ("auto", "trajectory", "waypoint"):
                c_mode = None
            res = await rt.teaching.finish_session(
                skill_name=args.get("skill_name"),
                description=args.get("description"),
                trigger_phrases=args.get("trigger_phrases"),
                overwrite=bool(args.get("overwrite", True)),
                compile_mode=c_mode,  # type: ignore[arg-type]
            )
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "TEACH_COMPILE_FAILED",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "cancel":
            res = await rt.teaching.cancel_session(reason="tool_cancelled")
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "optimize":
            sname = str(args.get("skill_name") or "").strip()
            if not sname:
                return ToolCallResult(ok=False, status="rejected", error_code="INVALID_PARAMS", message="optimize 需要提供 skill_name。")
            try:
                res = await rt.teaching.optimize_skill(
                    sname,
                    mode=str(args.get("optimize_mode") or "simplify_transit"),  # type: ignore[arg-type]
                    segment_target=args.get("segment_id"),
                    simplify_tol_rad=float(args.get("simplify_tol_rad") or 0.06),
                    drop_short_waits_sec=args.get("drop_short_waits_sec"),
                )
                return ToolCallResult(ok=True, status="success", message=str(res.get("message") or ""), data=res)
            except Exception as exc:
                return ToolCallResult(ok=False, status="failed", error_code="OPTIMIZE_FAILED", message=str(exc))

        if action == "refine":
            sname = str(args.get("skill_name") or "").strip()
            if not sname:
                return ToolCallResult(ok=False, status="rejected", error_code="INVALID_PARAMS", message="refine 需要提供 skill_name。")
            try:
                spd = args.get("speed_scale")
                glob_spd = bool(args.get("apply_speed_globally", False))
                res = await rt.teaching.refine_skill(
                    sname,
                    segment_target=args.get("segment_id"),
                    offset_xyz_m=args.get("offset_xyz_m"),
                    offset_yaw_deg=args.get("offset_yaw_deg"),
                    reset_offsets=bool(args.get("reset_offsets", False)),
                    segment_speed_scale=(None if glob_spd else spd),
                    default_speed_scale=(spd if (glob_spd or not args.get("segment_id")) else None),
                    wait_overrides=args.get("wait_overrides"),
                    visual_alignment_mode=args.get("visual_alignment_mode"),
                    verify_mode=args.get("verify_mode"),
                    target_query=args.get("target_query"),
                    add_trigger_phrases=args.get("trigger_phrases"),
                    delete_segment_id=args.get("delete_segment_id"),
                    grip_force=args.get("grip_force"),
                    max_torque_nm=args.get("max_torque_nm"),
                )
                return ToolCallResult(
                    ok=bool(res.get("ok")),
                    status="success" if res.get("ok") else "failed",
                    error_code="" if res.get("ok") else "REFINE_FAILED",
                    message=str(res.get("message") or ""),
                    data=res,
                )
            except Exception as exc:
                return ToolCallResult(ok=False, status="failed", error_code="REFINE_FAILED", message=str(exc))

        if action == "re_teach_segment":
            sname = str(args.get("skill_name") or "").strip()
            seg_id = str(args.get("segment_id") or "").strip()
            if not sname or not seg_id:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="INVALID_PARAMS",
                    message="re_teach_segment 需要提供 skill_name 和 segment_id。",
                )
            res = await rt.teaching.start_segment_reteach(skill_name=sname, segment_id=seg_id)
            return ToolCallResult(
                ok=bool(res.get("ok")),
                status="success" if res.get("ok") else "failed",
                error_code="" if res.get("ok") else "RETEACH_FAILED",
                message=str(res.get("message") or ""),
                data=res,
            )

        if action == "rollback_refine":
            sname = str(args.get("skill_name") or "").strip()
            if not sname:
                return ToolCallResult(ok=False, status="rejected", error_code="INVALID_PARAMS", message="rollback_refine 需要提供 skill_name。")
            try:
                res = await rt.teaching.rollback_skill(sname, revision_id=args.get("revision_id"))
                return ToolCallResult(
                    ok=bool(res.get("ok")),
                    status="success" if res.get("ok") else "failed",
                    error_code="" if res.get("ok") else "ROLLBACK_FAILED",
                    message=str(res.get("message") or ""),
                    data=res,
                )
            except Exception as exc:
                return ToolCallResult(ok=False, status="failed", error_code="ROLLBACK_FAILED", message=str(exc))

        return ToolCallResult(
            ok=False,
            status="rejected",
            error_code="INVALID_ACTION",
            message=f"Unsupported teach_skill action: {action}",
        )

    registry.register_native(
        ToolSpec(
            foreground_alias="teach_control",
            control_mode="teaching",
            guidance='- `teach_skill(action="start|status|gripper|mark_step|mark_landmark|stage_approach|begin_tool_step|end_tool_step|insert_tool_step|add_wait|pause|resume|finish|cancel", teach_mode="auto|waypoint", ...)`：拖动示教与混合工作流录制（默认 `auto` 统一入口：简单任务编译纯 L1，插 Tool 占位自动裁剪编译为分片轨迹+Tool DAG；`waypoint` 纯打点模式直接编译为地标+Tool DAG）',
            read_only_actions=('status',),
            name="teach_skill",
            canonical_id="runtime.teach_skill",
            title="拖动示教、L2 视觉锚点与技能持续优化",
            description=(
                "控制机械臂重力补偿拖动示教与已习得技能优化全流程：开启示教 (start)、查询状态 (status)、"
                "控夹爪 (gripper)、步骤打标 (mark_step)、记录 L2 视觉锚点 (mark_anchor)、插入等待 (add_wait)、"
                "暂停/恢复 (pause/resume)、编译保存 (finish)、取消 (cancel)、轨迹净化平滑 (optimize)、"
                "免重录口头微调 (refine)、安全局部单段重教 (re_teach_segment) 与撤销回滚 (rollback_refine)。"
            ),
            category="teaching",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            required_resources=[HardwareResource.ARM_MOTION],
            required_hardware=["arm"],
            tags=["teaching", "kinesthetic", "skill_learning", "l2_visual_anchor", "optimization"],
        ),
        _teach_skill,
        input_model=TeachSkillInput,
    )

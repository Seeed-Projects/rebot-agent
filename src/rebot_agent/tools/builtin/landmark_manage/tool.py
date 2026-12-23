"""Skill-scoped spatial landmark MCP tool (`landmark_manage`).

Allows zero-motion 6-DoF landmark marking during kinesthetic teaching, unlimited free-drag mode,
or normal arm motion/jogging without interrupting arm compliance or dispatching motion tasks.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from rebot_agent.robot_runtime.landmarks import LandmarkKind
from rebot_agent.robot_runtime.lease import CallerContext
from rebot_agent.robot_runtime.tools.models import ToolCallResult, ToolExecutionMode, ToolSpec
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import SafetyLevel, SideEffectLevel

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


class LandmarkManageInput(BaseModel):
    action: Literal["mark", "stage_approach", "set_approach", "list", "get", "delete"] = Field(
        default="list",
        description=(
            "技能内空间地标打点与管理（零运动副作用，拖拽/示教/常规运动全程随时可用）："
            "mark（将当前机械臂精确 6-DoF 位姿打点保存为命名地标；示教中自动归属本技能，非示教态可指定 skill_name 或存入草稿区）| "
            "stage_approach（暂存当前安全外侧位姿作为下一个打点的双点无碰撞进出预备位）| "
            "set_approach（将当前位姿绑定为已有地标的双点进出预备位）| "
            "list（列出指定技能、当前示教会话或草稿区的空间地标）| "
            "get（查询单个地标详情）| "
            "delete（删除指定地标）。"
        ),
    )
    name: str | None = Field(
        default=None,
        description="[mark/set_approach/get/delete] 地标中文或英文名称/ID，如「咖啡机出水口」「美式按钮」「上菜区」。",
    )
    skill_name: str | None = Field(
        default=None,
        description="所属技能英文 slug（如 'make-coffee'）；示教期间留空自动归属当前示教技能，非示教期留空归属草稿区。",
    )
    kind: LandmarkKind = Field(
        default="pose",
        description=(
            "[mark] 地标用途分类："
            "pose（通用姿态）| place_zone（开放桌面放置区，默认上方+8cm进入）| "
            "grasp_point（开放桌面抓取点，默认上方+8cm进入）| "
            "recess_target（半封闭凹槽如咖啡机出水口，不从正上方下压，推荐双点预备位）| "
            "press_target（按钮/开关按压点，推荐双点预备位）| waypoint（路径中间航点）。"
        ),
    )
    aliases: list[str] = Field(default_factory=list, description="[mark] 可选自然语言别名列表。")
    approach_offset_m: list[float] | None = Field(
        default=None,
        description="[mark] 可选自定义预备点 base_link 偏移 [dx, dy, dz]（米）。",
    )
    retract_offset_m: list[float] | None = Field(
        default=None,
        description="[mark] 可选自定义撤离点 base_link 偏移 [dx, dy, dz]（米）。",
    )
    notes: str = Field(default="", description="[mark] 可选备注说明。")
    overwrite: bool = Field(default=True, description="[mark] 同名地标存在时是否覆盖更新。")


def register(rt: RobotRuntime, registry: ToolRegistry) -> None:
    """Register the zero-motion `landmark_manage` tool into `registry`."""

    async def _landmark_manage(args: dict[str, Any], _caller: CallerContext) -> ToolCallResult:
        action = str(args.get("action") or "list").strip().lower()
        skill_name = str(args.get("skill_name") or "").strip() or None
        name = str(args.get("name") or "").strip()

        if action == "stage_approach":
            if rt.teaching.is_active and skill_name is None:
                res = await rt.teaching.stage_landmark_approach()
                return ToolCallResult(
                    ok=bool(res.get("ok")),
                    status="success" if res.get("ok") else "failed",
                    message=str(res.get("message") or ""),
                    data=res,
                )
            staged = await asyncio.to_thread(rt.landmarks.stage_approach_from_robot, rt.robot)
            xyz = staged["ee_pose_base_link"]
            return ToolCallResult(
                ok=True,
                status="success",
                message=(
                    f"已暂存当前位置为双点进出预备位（末端 {xyz['x']:.3f}, {xyz['y']:.3f}, {xyz['z']:.3f} m）。"
                    "现在请移至目标点并打点，系统将自动配对无碰撞进出路径。"
                ),
                data={"staged_approach": staged},
            )

        if action == "mark":
            if not name:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="INVALID_PARAMS",
                    message="打点需要提供地标名称 `name`（例如「咖啡机出水口」）。",
                )
            kind_raw = str(args.get("kind") or "pose").strip()
            kind: LandmarkKind = (
                kind_raw  # type: ignore[assignment]
                if kind_raw in ("pose", "place_zone", "recess_target", "press_target", "grasp_point", "waypoint")
                else "pose"
            )
            aliases = [str(a) for a in (args.get("aliases") or []) if str(a).strip()]
            app_off = args.get("approach_offset_m")
            ret_off = args.get("retract_offset_m")
            notes = str(args.get("notes") or "")
            overwrite = bool(args.get("overwrite", True))

            # Active teaching session: bind landmark directly to the skill being taught!
            if rt.teaching.is_active and skill_name is None:
                res = await rt.teaching.mark_landmark(
                    name=name,
                    kind=kind,
                    aliases=aliases,
                    approach_offset_m=app_off,
                    retract_offset_m=ret_off,
                    notes=notes,
                    overwrite=overwrite,
                )
                return ToolCallResult(
                    ok=bool(res.get("ok")),
                    status="success" if res.get("ok") else "failed",
                    error_code="" if res.get("ok") else "LANDMARK_MARK_FAILED",
                    message=str(res.get("message") or ""),
                    data=res,
                )

            try:
                lm = await asyncio.to_thread(
                    rt.landmarks.capture_from_robot,
                    rt.robot,
                    rt.world,
                    name=name,
                    kind=kind,
                    aliases=aliases,
                    approach_offset_m=app_off,
                    retract_offset_m=ret_off,
                    notes=notes,
                    consume_staged_approach=True,
                )
                if skill_name:
                    saved = await asyncio.to_thread(
                        rt.landmarks.upsert_skill_landmark,
                        skill_name,
                        lm,
                        overwrite=overwrite,
                    )
                    scope_desc = f"技能「{skill_name}」"
                else:
                    saved = await asyncio.to_thread(
                        rt.landmarks.upsert_draft_landmark,
                        lm,
                        overwrite=overwrite,
                    )
                    scope_desc = "草稿地标区（编排新技能时会自动打包归属到该技能下）"
            except (KeyError, ValueError) as exc:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="LANDMARK_ERROR",
                    message=str(exc),
                )

            approach_note = "（已配对双点无碰撞进出预备位）" if saved.approach_joints_rad else ""
            moving_note = "；提示：采样时机械臂仍在运动中，如需更高精度可停稳后同名覆盖打点" if saved.captured_while_moving else ""
            xyz = saved.ee_pose_base_link
            return ToolCallResult(
                ok=True,
                status="success",
                message=(
                    f"已打点「{saved.name}」(`{saved.landmark_id}`) 至{scope_desc}{approach_note}"
                    f"，末端位姿 ({xyz.get('x', 0.0):.3f}, {xyz.get('y', 0.0):.3f}, {xyz.get('z', 0.0):.3f}) m{moving_note}。"
                ),
                data={
                    "scope": f"skill:{skill_name}" if skill_name else "draft",
                    "skill_name": skill_name,
                    "landmark": saved.model_dump(),
                },
            )

        if action == "set_approach":
            if not name:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="INVALID_PARAMS",
                    message="set_approach 需要提供目标地标名称 `name`。",
                )
            if rt.teaching.is_active and skill_name is None:
                res = await rt.teaching.set_landmark_approach(name)
                return ToolCallResult(
                    ok=bool(res.get("ok")),
                    status="success" if res.get("ok") else "failed",
                    message=str(res.get("message") or ""),
                    data=res,
                )
            try:
                updated = await asyncio.to_thread(
                    rt.landmarks.set_approach_from_robot,
                    rt.robot,
                    name,
                    skill_name=skill_name,
                )
            except (KeyError, ValueError) as exc:
                return ToolCallResult(
                    ok=False,
                    status="failed",
                    error_code="LANDMARK_NOT_FOUND",
                    message=str(exc),
                )
            return ToolCallResult(
                ok=True,
                status="success",
                message=f"已将当前位姿设为地标「{updated.name}」的双点无碰撞进出预备位。",
                data={"landmark": updated.model_dump(), "skill_name": skill_name},
            )

        if action == "list":
            if skill_name:
                lms = await asyncio.to_thread(rt.landmarks.load_skill_landmarks, skill_name)
                return ToolCallResult(
                    ok=True,
                    status="success",
                    message=f"技能 '{skill_name}' 包含 {len(lms)} 个空间地标。",
                    data={
                        "scope": f"skill:{skill_name}",
                        "skill_name": skill_name,
                        "landmarks": [lm.compact_summary() for lm in lms],
                    },
                )
            if rt.teaching.is_active:
                lms = rt.teaching.list_session_landmarks()
                return ToolCallResult(
                    ok=True,
                    status="success",
                    message=f"当前示教会话已记录 {len(lms)} 个空间地标。",
                    data={
                        "scope": "teaching_session",
                        "landmarks": [lm.compact_summary() for lm in lms],
                    },
                )
            drafts = await asyncio.to_thread(rt.landmarks.load_draft_landmarks)
            return ToolCallResult(
                ok=True,
                status="success",
                message=f"草稿区当前有 {len(drafts)} 个待归属地标（查询某技能地标请传 skill_name）。",
                data={
                    "scope": "draft",
                    "landmarks": [lm.compact_summary() for lm in drafts],
                    "has_staged_approach": rt.landmarks.peek_staged_approach() is not None,
                },
            )

        if action == "get":
            if not name:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="INVALID_PARAMS",
                    message="get 需要提供地标名称 `name`。",
                )
            if rt.teaching.is_active and skill_name is None:
                hit = rt.teaching.resolve_session_landmark(name)
                scope = "teaching_session"
            else:
                hit, scope = await asyncio.to_thread(rt.landmarks.resolve, name, skill_name=skill_name)
            if hit is None:
                return ToolCallResult(
                    ok=False,
                    status="failed",
                    error_code="LANDMARK_NOT_FOUND",
                    message=f"未找到地标 '{name}'（scope={scope}）。",
                )
            return ToolCallResult(
                ok=True,
                status="success",
                message=f"已获取地标「{hit.name}」(`{hit.landmark_id}`)。",
                data={"scope": scope, "landmark": hit.model_dump()},
            )

        if action == "delete":
            if not name:
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="INVALID_PARAMS",
                    message="delete 需要提供地标名称 `name`。",
                )
            if skill_name:
                deleted = await asyncio.to_thread(rt.landmarks.delete_skill_landmark, skill_name, name)
            else:
                deleted = await asyncio.to_thread(rt.landmarks.delete_draft_landmark, name)
            if deleted is None:
                return ToolCallResult(
                    ok=False,
                    status="failed",
                    error_code="LANDMARK_NOT_FOUND",
                    message=f"未找到待删除的地标 '{name}'。",
                )
            return ToolCallResult(
                ok=True,
                status="success",
                message=f"已删除地标「{deleted.name}」(`{deleted.landmark_id}`)。",
                data={"deleted": deleted.model_dump(), "skill_name": skill_name},
            )

        return ToolCallResult(
            ok=False,
            status="rejected",
            error_code="INVALID_ACTION",
            message=f"Unsupported landmark_manage action: {action}",
        )

    registry.register_native(
        ToolSpec(
            foreground_allowed=True,
            stationary_actions=("*",),
            guidance='- `landmark_manage(action="mark|stage_approach|set_approach|list|get|delete", name=..., skill_name=..., kind=...)`：零运动瞬时记录 6-DoF 空间地标（示教中自动归属当前技能 `<skill_dir>/landmarks.json`，非示教态可指定 `skill_name` 或暂存草稿区；凹槽/按钮推荐先 `stage_approach` 记外侧双点预备位）',
            workflow_allowed=True,
            name="landmark_manage",
            canonical_id="runtime.landmark_manage",
            title="技能空间地标打点与管理",
            description=(
                "零运动副作用的 6-DoF 语义空间地标打点工具（拖拽、示教与常规运动过程中均可随时调用）："
                "mark（记录当前位姿为地标，示教中自动归属本技能）、stage_approach/set_approach（双点无碰撞进出预备位）、"
                "list/get/delete。地标默认随所属 Skill 保存于 <skill_dir>/landmarks.json。"
            ),
            category="teaching",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            required_hardware=["arm"],
            safety_level=SafetyLevel.LOW_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
        ),
        _landmark_manage,
        input_model=LandmarkManageInput,
    )

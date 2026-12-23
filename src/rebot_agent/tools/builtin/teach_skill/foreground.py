from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from pydantic_ai import RunContext
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool
from pydantic_core import SchemaValidator

if TYPE_CHECKING:
    from rebot_agent.agent.gateway import AgentGateway

logger = logging.getLogger("rebot_agent.agent.subagent")

_PASSTHROUGH_VALIDATOR = SchemaValidator({"type": "any"})

public_name = "teach_control"


class Toolset(AbstractToolset[Any]):
    """Scoped teaching toolset injected ONLY into Layer-1 Foreground Agent (`PydanticAIAdapter`).

    Permits synchronous start/control/finish of kinesthetic gravity-compensation teaching
    (which locks out autonomous motion via `SafetySupervisor.enter_teach_mode`), without
    ever exposing arbitrary arm motion write tools to Layer 1.
    """

    def __init__(
        self, gateway: AgentGateway, *, session_id: str, tracker: dict[str, Any] | None = None
    ) -> None:
        self._gateway = gateway
        self._session_id = session_id
        self._tracker = tracker if tracker is not None else {}

    @property
    def id(self) -> str:
        return "rebot-foreground-teach_skill"

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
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
                    ],
                    "description": (
                        "start: 进入重力补偿示教模式（可选 teach_mode='auto'|'waypoint'）；status: 查询示教进度；"
                        "gripper: 示教期间开合夹爪（保压防掉落）；mark_step: 标记当前步骤；"
                        "mark_anchor: 记录 L2 视觉锚点；mark_landmark: 记录归属本技能的 6-DoF 空间地标；"
                        "stage_approach: 暂存双点无碰撞进出预备位；"
                        "begin_tool_step / end_tool_step: 方式2手拖占位自动裁剪（占位区间帧替换为声明式 Tool）；"
                        "insert_tool_step: 零跨度插入 Tool 步骤；add_wait: 插入参数化等待段；"
                        "pause/resume: 暂停锁稳或继续拖动；finish: 结束示教并编译保存；cancel: 放弃；"
                        "optimize / refine / re_teach_segment / rollback_refine: 优化与微调已学技能。"
                    ),
                },
                "goal": {"type": "string", "description": "[start] 要学习的动作目标名，如「泡咖啡」。"},
                "teach_mode": {
                    "type": "string",
                    "enum": ["auto", "trajectory", "waypoint"],
                    "description": "[start] 示教模式：auto（默认统一入口）| waypoint（纯打点+Tool 编排，不录废轨迹）。",
                },
                "compile_mode": {
                    "type": "string",
                    "enum": ["auto", "trajectory", "waypoint"],
                    "description": "[finish] 可选在保存时覆盖编译模式。",
                },
                "skill_name": {
                    "type": "string",
                    "description": "[start/finish/optimize/refine/re_teach_segment/rollback_refine] 技能英文 slug。",
                },
                "landmark_name": {
                    "type": "string",
                    "description": "[mark_landmark] 地标名称，如「咖啡机出水口」。",
                },
                "landmark_kind": {
                    "type": "string",
                    "enum": [
                        "pose",
                        "place_zone",
                        "recess_target",
                        "press_target",
                        "grasp_point",
                        "waypoint",
                    ],
                },
                "landmark_phase": {
                    "type": "string",
                    "enum": ["approach_then_target", "target", "approach", "retract"],
                },
                "tool_name": {
                    "type": "string",
                    "description": "[begin_tool_step/insert_tool_step] Tool/Skill 名（如 'grasp_wrist_rgb'）。",
                },
                "tool_params": {
                    "type": "object",
                    "description": "[begin_tool_step/insert_tool_step] Tool 默认参数。",
                },
                "param_bindings": {
                    "type": "object",
                    "description": "[begin_tool_step/insert_tool_step] 参数模板映射。",
                },
                "gripper_action": {
                    "type": "string",
                    "enum": ["open", "close", "half", "set", "release"],
                    "description": "[gripper] 夹爪动作：open/close/half/set/release（释放手掰柔顺态）。",
                },
                "open_ratio": {"type": "number", "description": "[gripper] action='set' 时的开合比例 0..1。"},
                "step_label": {
                    "type": "string",
                    "description": "[mark_step/mark_anchor/add_wait/gripper] 步骤语义标注。",
                },
                "target_query": {
                    "type": "string",
                    "description": "[mark_anchor/refine] L2 视觉锚点目标物体名。",
                },
                "wait_sec": {"type": "number", "description": "[add_wait] 等待秒数。"},
                "overwrite": {
                    "type": "boolean",
                    "default": True,
                    "description": "[finish] 同名技能是否覆盖更新。",
                },
                "segment_id": {
                    "type": "string",
                    "description": "[optimize/refine/re_teach_segment] 步骤段 ID、序号或中文名。",
                },
                "optimize_mode": {
                    "type": "string",
                    "enum": ["simplify_transit", "direct_transit", "smooth_all"],
                },
                "drop_short_waits_sec": {
                    "type": "number",
                    "description": "[optimize] 可选删减短于该秒数的误录停顿。",
                },
                "offset_xyz_m": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "[refine] [dx,dy,dz] 米制增量偏置。",
                },
                "offset_yaw_deg": {"type": "number", "description": "[refine] 偏航角增量（度）。"},
                "speed_scale": {
                    "type": "number",
                    "description": "[refine] 单段或全局回放速度倍率 0.1..1.0。",
                },
                "apply_speed_globally": {
                    "type": "boolean",
                    "description": "[refine] 是否应用为默认全局速度。",
                },
                "wait_overrides": {"type": "object", "description": "[refine] 更新等待段时长字典。"},
                "visual_alignment_mode": {"type": "string", "enum": ["auto", "required", "off"]},
                "verify_mode": {"type": "string", "enum": ["auto", "proprioceptive", "vlm", "off"]},
                "trigger_phrases": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "[finish/refine] 触发语列表。",
                },
                "delete_segment_id": {"type": "string", "description": "[refine] 删除指定多余步骤段。"},
                "revision_id": {
                    "type": "string",
                    "description": "[rollback_refine] 指定回滚版本号（可选）。",
                },
            },
            "required": ["action"],
        }
        tool_def = ToolDefinition(
            name="teach_control",
            description=(
                "控制机械臂重力补偿拖动示教流程（进入示教、控夹爪、步骤标注、加等待、保存为本地 skill 或取消）。"
                "当用户要求打开示教功能或正在示教过程中时调用。"
            ),
            parameters_json_schema=schema,
        )
        return {
            public_name: ToolsetTool(
                toolset=self, tool_def=tool_def, max_retries=0, args_validator=_PASSTHROUGH_VALIDATOR
            )
        }

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
    ) -> Any:
        payload = dict(tool_args or {})
        res = await self._gateway.invoke_teaching_action(payload, session_id=self._session_id)
        self._tracker["teaching_action"] = str(payload.get("action") or "status")
        self._tracker["teaching_result"] = res
        return res

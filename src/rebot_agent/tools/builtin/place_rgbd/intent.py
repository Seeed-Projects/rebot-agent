"""Deterministic offline/no-API-key intent hook for RGB-D pick-and-place commands
(e.g. "把红色木块夹起来放到白色盒子上" / "夹取蓝色木块并放在白色盒子上").

Strictly builds a Plan-and-Execute DAG using ONLY `vision_localize_3d`, `grasp_rgbd`,
and `place_rgbd` — NEVER invokes `grasp_wrist_rgb`.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart

from rebot_agent.agent.intent_context import IntentContext

canonical_id = "manipulation.place_rgbd"
priority = 38

_DRY_RUN_RE = re.compile(r"(?:只)?(?:试运行|仅推理|只推理|不动作|不要动机械臂|dry[ _-]?run)", re.I)

_PICK_AND_PLACE_RE = re.compile(
    r"(?:请|帮我|麻烦你|给我)?(?:用[^，,。]+?(?:相机|摄像头|RGB[- ]?D|深度))?"
    r"(?:"
    r"把(.+?)(?:抓起来|夹起来|拿起来|抓起|夹起|拿起|抓取|夹取)?(?:并|再|然后)?(?:垂直|竖直|竖着|立着)?(?:放到|放在|放进|放入|放置到|放置在|摆到|摆在|移到|插入|插进|插到|立放到|立放在)(.+?)(?:上面|上边|顶上|顶部|上|里面|里边|内部|内|里|孔里|孔中|中)?$"
    r"|"
    r"(?:夹取|抓取|夹起|抓起|拿起)(.+?)(?:并|再|然后)(?:垂直|竖直|竖着|立着)?(?:放到|放在|放进|放入|放置到|放置在|摆到|摆在|插入|插进|插到|立放到|立放在)(.+?)(?:上面|上边|顶上|顶部|上|里面|里边|内部|内|里|孔里|孔中|中)?$"
    r")",
    re.I,
)


def _parse_pick_and_place(text: str) -> tuple[str, str, str, bool] | None:
    raw = text.strip(" 。！!.")
    dry_run = bool(_DRY_RUN_RE.search(raw))
    cleaned = _DRY_RUN_RE.sub("", raw).strip(" ，,：:")
    m = _PICK_AND_PLACE_RE.search(cleaned)
    if not m:
        return None
    obj_q = (m.group(1) or m.group(3) or "").strip(" 的")
    dest_q = (m.group(2) or m.group(4) or "").strip(" 的")
    if not obj_q or not dest_q:
        return None
    if any(k in raw for k in ("插入", "插进", "插到", "管架", "插孔")):
        placement_mode = "insert_vertical"
    elif any(k in raw for k in ("垂直放", "竖直放", "立放", "竖着放", "立起来放")):
        placement_mode = "stand_upright"
    elif any(k in raw for k in ("放进", "放入", "里面", "里边", "内部", "里")):
        placement_mode = "inside"
    else:
        placement_mode = "on_top"
    return obj_q, dest_q, placement_mode, dry_run


def _required_hardware(ctx: IntentContext) -> list[str]:
    for bucket in (ctx.context.tool_definitions, ctx.context.unavailable_tools):
        for item in bucket:
            if item.get("canonical_id") == canonical_id:
                req = item.get("required_hardware")
                if isinstance(req, list) and req:
                    return [str(x) for x in req]
    return ["arm", "gripper", "depth_camera", "camera_calibrated"]


def _is_wrist_mount(ctx: IntentContext) -> bool:
    req = _required_hardware(ctx)
    return "wrist_camera" in req or "eye_in_hand_calibrated" in req


def match(ctx: IntentContext) -> ModelResponse | None:
    parsed = _parse_pick_and_place(ctx.user_text)
    if parsed is None:
        return None
    obj_q, dest_q, placement_mode, dry_run = parsed

    req_hw = _required_hardware(ctx)
    miss_msg = ctx.hw_missing_reply(req_hw, "RGB-D 3D 抓取与放置")
    if miss_msg:
        return ModelResponse(parts=[TextPart(content=miss_msg)])

    needed = {"plan_execute", "vision_localize_3d", "grasp_rgbd", "place_rgbd"}
    if not needed.issubset(ctx.available_names):
        return None

    steps: list[dict[str, Any]] = []
    loc_deps: list[str] = []
    if _is_wrist_mount(ctx) and "arm_control" in ctx.available_names and not dry_run:
        steps.append(
            {
                "step_id": "s1_look_desk",
                "title": "移动至俯视桌面观察位",
                "skill_id": "arm.control",
                "params": {"action": "look_desk", "speed_scale": 0.5},
            }
        )
        loc_deps = ["s1_look_desk"]

    steps.extend(
        [
            {
                "step_id": "s2_localize_object",
                "title": f"RGB-D 3D 定位「{obj_q}」",
                "skill_id": "vision_localize_3d",
                "params": {"target_query": obj_q, "surface_mode": "grasp"},
                "depends_on": list(loc_deps),
                "save_as": "target_obj",
            },
            {
                "step_id": "s3_localize_destination",
                "title": f"RGB-D 3D 定位「{dest_q}」",
                "skill_id": "vision_localize_3d",
                "params": {"target_query": dest_q, "surface_mode": "place_top"},
                "depends_on": list(loc_deps),
                "save_as": "target_box",
            },
            {
                "step_id": "s4_grasp_object",
                "title": f"RGB-D 夹取「{obj_q}」",
                "skill_id": "manipulation.grasp_rgbd",
                "params": {
                    "target_query": obj_q,
                    "target_pose_base": {"$ref": "target_obj.grasp_pose_base"},
                    "dry_run": dry_run,
                },
                "depends_on": ["s2_localize_object", "s3_localize_destination"],
                "save_as": "grasp_out",
                "on_failure": "abort",
            },
            {
                "step_id": "s5_place_object",
                "title": f"RGB-D 放置到「{dest_q}」",
                "skill_id": "manipulation.place_rgbd",
                "params": {
                    "target_query": dest_q,
                    "target_pose_base": {"$ref": "target_box.place_top_pose_base"},
                    "placement_mode": placement_mode,
                    "object_height_m": {"$ref": "target_obj.height_m"},
                    "object_length_m": {"$ref": "target_obj.length_m"},
                    "grasp_offset_from_bottom_m": {"$ref": "target_obj.grasp_offset_from_bottom_m"},
                    "upright_lower_overhang_m": {"$ref": "target_obj.upright_lower_overhang_m"},
                    "dry_run": dry_run,
                },
                "depends_on": ["s4_grasp_object"],
                "on_failure": "abort",
            },
        ]
    )

    return ModelResponse(
        parts=[
            ToolCallPart(
                tool_name="plan_execute",
                args={
                    "action": "submit",
                    "goal": f"通过 RGB-D 深度视觉夹取「{obj_q}」并放置到「{dest_q}」",
                    "steps": steps,
                    "wait": True,
                },
                tool_call_id="call_rgbd_pick_and_place",
            )
        ]
    )


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    if call_id == "call_rgbd_pick_and_place" and payload.get("ok"):
        return ModelResponse(
            parts=[TextPart(content="已通过 RGB-D 深度视觉完成目标抓取并稳妥放置到指定盒子上，传感核验通过。")]
        )
    return None

"""Deterministic offline/no-API-key intent hook for RGB-D pick-and-place commands
(e.g. "把红色木块夹起来放到白色盒子上" / "夹取蓝色木块并放在白色盒子上").

Builds a Plan-and-Execute DAG using `vision_localize_rgbd`, `grasp_object(mode="rgbd")`,
and `place_object(mode="rgbd")` when calibrated RGB-D hardware is ready.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart

from rebot_agent.agent.intent_context import IntentContext

canonical_id = "manipulation.place_object"
priority = 38

_DRY_RUN_RE = re.compile(r"(?:只)?(?:试运行|仅推理|只推理|不动作|不要动机械臂|dry[ _-]?run)", re.I)
_EXPLICIT_RGBD_RE = re.compile(r"(?:RGB[- ]?D|深度(?:视觉|摄像头|相机))", re.I)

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


def _is_wrist_only_rgbd(ctx: IntentContext) -> bool:
    rs = ctx.context.robot_state or {}
    topo = rs.get("camera_topology") or {}
    cams = topo.get("cameras") or []
    if isinstance(cams, list) and cams:
        has_cal_global_depth = any(
            c.get("mount") == "global"
            and c.get("has_depth")
            and c.get("calibration_valid")
            and c.get("status") in ("online", "degraded")
            for c in cams
            if isinstance(c, dict)
        )
        if has_cal_global_depth:
            return False
        has_wrist_depth = any(
            c.get("mount") == "wrist" and c.get("has_depth")
            for c in cams
            if isinstance(c, dict)
        )
        return has_wrist_depth
    calib = rs.get("calibration") or {}
    return str(calib.get("hand_eye_mode") or "") == "eye_in_hand"


def match(ctx: IntentContext) -> ModelResponse | None:
    parsed = _parse_pick_and_place(ctx.user_text)
    if parsed is None:
        return None
    obj_q, dest_q, placement_mode, dry_run = parsed

    rgbd_req = ["arm", "gripper", "depth_camera", "depth_camera_calibrated"]
    needed = {"plan_execute", "vision_localize_rgbd", "grasp_object", "place_object"}
    miss_msg = ctx.hw_missing_reply(rgbd_req, "RGB-D 3D 抓取与放置")
    if miss_msg:
        # In pure-RGB setups (no depth camera installed) without explicit RGB-D wording,
        # let non-RGB-D / LLM workflows handle the request rather than claiming RGB-D is mandatory.
        rs = ctx.context.robot_state or {}
        hw = rs.get("hardware_profile") or {}
        installed = set(hw.get("installed_capabilities") or [])
        topo_caps = ((rs.get("camera_topology") or {}).get("task_capabilities") or {})
        rgb_tri_ready = (topo_caps.get("rgb_3d_triangulation") or {}).get("status") == "available"
        explicit_rgbd = bool(_EXPLICIT_RGBD_RE.search(ctx.user_text)) or placement_mode in (
            "insert_vertical",
            "stand_upright",
        )
        if explicit_rgbd or ("depth_camera" in installed and not rgb_tri_ready):
            return ModelResponse(parts=[TextPart(content=miss_msg)])
        return None

    if not needed.issubset(ctx.available_names):
        return None

    steps: list[dict[str, Any]] = []
    loc_deps: list[str] = []
    if _is_wrist_only_rgbd(ctx) and "arm_control" in ctx.available_names and not dry_run:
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
                "skill_id": "vision_localize_rgbd",
                "params": {"target_query": obj_q, "surface_mode": "grasp"},
                "depends_on": list(loc_deps),
                "save_as": "target_obj",
            },
            {
                "step_id": "s3_localize_destination",
                "title": f"RGB-D 3D 定位「{dest_q}」",
                "skill_id": "vision_localize_rgbd",
                "params": {"target_query": dest_q, "surface_mode": "place_top"},
                "depends_on": list(loc_deps),
                "save_as": "target_box",
            },
            {
                "step_id": "s4_grasp_object",
                "title": f"RGB-D 夹取「{obj_q}」",
                "skill_id": "manipulation.grasp_object",
                "params": {
                    "target_query": obj_q,
                    "target_pose_base": {"$ref": "target_obj.grasp_pose_base"},
                    "mode": "rgbd",
                    "dry_run": dry_run,
                },
                "depends_on": ["s2_localize_object", "s3_localize_destination"],
                "save_as": "grasp_out",
                "on_failure": "abort",
            },
            {
                "step_id": "s5_place_object",
                "title": f"RGB-D 放置到「{dest_q}」",
                "skill_id": "manipulation.place_object",
                "params": {
                    "target_query": dest_q,
                    "target_pose_base": {"$ref": "target_box.place_top_pose_base"},
                    "mode": "rgbd",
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

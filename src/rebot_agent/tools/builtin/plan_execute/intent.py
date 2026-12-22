from __future__ import annotations

from typing import Any

from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ToolCallPart,
)

from rebot_agent.agent.intent_context import (
    _OBJECT_ALIASES,
    _ZONE_ALIASES,
    IntentContext,
    _detect_alias,
)

canonical_id = "runtime.plan_execute"
priority = 80


def match(ctx: IntentContext) -> ModelResponse | None:
    user_text = ctx.user_text
    low = ctx.low
    pending = ctx.pending
    available_names = ctx.available_names
    tool_defs = ctx.context.tool_definitions
    has_any_grasp = "pick_object" in available_names or any(
        t.get("name") in available_names and "grasp" in (t.get("tags") or [])
        for t in tool_defs
    )
    wait_for_completion = ctx.wait_for_completion
    world_objects = ctx.context.world_state.get("objects") or {}
    _zone_label = ctx.zone_label
    _hw_missing_reply = ctx.hw_missing_reply
    # Multi-step tidy desk -> Plan-and-Execute DAG via plan_execute (requires sim pick/place tools)
    if any(k in low for k in ("整理", "收拾", "tidy")) and "plan_execute" in available_names:
        miss_msg = _hw_missing_reply(["camera", "gripper", "arm"], "整理桌面")
        if miss_msg:
            return ModelResponse(parts=[TextPart(content=miss_msg)])
        if has_any_grasp and "place_object" not in available_names:
            return ModelResponse(parts=[TextPart(content="当前没有放置工具，无法自动整理桌面。")])
        if "pick_object" not in available_names or "place_object" not in available_names:
            return ModelResponse(
                parts=[
                    TextPart(
                        content="当前实机模式尚未启用 3D 自动抓取与整理技能（待阶段 3 接入真机视觉定位）。"
                    )
                ]
            )
        steps: list[dict[str, Any]] = [
            {
                "step_id": "s1_scan",
                "title": "扫描桌面物体",
                "skill_id": "vision.inspect",
                "params": {},
                "depends_on": [],
                "expected_postconditions": ["world.objects_fresh"],
            }
        ]
        prev = "s1_scan"
        for oid, zid, label in (
            ("pen_1", "stationery_zone", "笔"),
            ("block_1", "left_storage", "积木"),
            ("cup_1", "drink_zone", "水杯"),
        ):
            existing = world_objects.get(oid)
            if isinstance(existing, dict) and existing.get("zone") == zid:
                continue
            if world_objects and oid not in world_objects:
                continue
            pid, plid = f"pick_{oid}", f"place_{oid}"
            steps.append(
                {
                    "step_id": pid,
                    "title": f"夹取{label}",
                    "skill_id": "sim.pick_object",
                    "params": {"object_id": oid, "speed_scale": 0.55},
                    "depends_on": [prev],
                    "expected_postconditions": ["holding_object"],
                }
            )
            steps.append(
                {
                    "step_id": plid,
                    "title": f"放置{label}",
                    "skill_id": "sim.place_object",
                    "params": {"object_id": oid, "target_zone": zid, "speed_scale": 0.55},
                    "depends_on": [pid],
                    "expected_postconditions": ["object_in_target_zone", "gripper_empty"],
                }
            )
            prev = plid
        steps.append(
            {
                "step_id": "s_home",
                "title": "机械臂复位",
                "skill_id": "arm.control",
                "params": {"action": "home"},
                "depends_on": [prev],
                "expected_postconditions": ["arm_homed"],
            }
        )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="plan_execute",
                    args={"action": "submit", "goal": user_text, "steps": steps, "wait": wait_for_completion},
                    tool_call_id="call_plan_tidy",
                )
            ]
        )

    # Pick-and-place (simulation 3D DAG) -> plan_execute
    target_obj = _detect_alias(user_text, _OBJECT_ALIASES)
    target_zone = _detect_alias(user_text, _ZONE_ALIASES)
    if not target_zone and isinstance(pending, dict) and pending.get("missing_slot") == "target_object":
        partial = pending.get("partial_intent") or {}
        target_zone = partial.get("target_zone")

    is_manip = any(k in low for k in ("拿", "递", "放", "抓", "夹", "移", "pick", "place", "bring"))
    is_clarification_answer = (
        isinstance(pending, dict)
        and pending.get("missing_slot") == "target_object"
        and target_obj is not None
    )
    if is_manip or is_clarification_answer:
        miss_msg = _hw_missing_reply(["camera", "gripper", "arm"], "视觉抓取/搬运")
        if miss_msg:
            return ModelResponse(parts=[TextPart(content=miss_msg)])
        if has_any_grasp and "place_object" not in available_names:
            return ModelResponse(
                parts=[
                    TextPart(
                        content="当前支持单独抓起并保持夹持，未启用自动放置。请明确单个目标，例如“试运行抓取白色水杯”。"
                    )
                ]
            )
        if "pick_object" not in available_names or "place_object" not in available_names:
            return ModelResponse(
                parts=[
                    TextPart(
                        content="当前实机模式暂未启用 3D 自动抓取搬运技能；您可以先让我前后上下移动或开合夹爪。"
                    )
                ]
            )
        if target_obj is None:
            known = (
                "、".join(
                    str(o.get("label") or oid) for oid, o in world_objects.items() if isinstance(o, dict)
                )
                or "蓝色积木、黑色签字笔、陶瓷水杯、笔记本"
            )
            return ModelResponse(
                parts=[TextPart(content=f"请问您具体想让我操作哪件物品？当前桌面可见：{known}。")]
            )

        if target_obj == "cup_1":
            zid = target_zone or "user_handover"
            speed = 0.45
            steps = [
                {
                    "step_id": "s1_locate_cup",
                    "title": "定位水杯",
                    "skill_id": "sim.locate_object",
                    "params": {"target": "cup_1", "refresh_vision": True},
                    "depends_on": [],
                },
                {
                    "step_id": "s2_pick_cup",
                    "title": "平稳夹取水杯",
                    "skill_id": "sim.pick_object",
                    "params": {"object_id": "cup_1", "speed_scale": speed},
                    "depends_on": ["s1_locate_cup"],
                    "expected_postconditions": ["holding_object"],
                },
                {
                    "step_id": "s3_place_cup",
                    "title": "递送水杯",
                    "skill_id": "sim.place_object",
                    "params": {"object_id": "cup_1", "target_zone": zid, "speed_scale": speed},
                    "depends_on": ["s2_pick_cup"],
                    "expected_postconditions": ["object_in_target_zone", "gripper_empty"],
                },
            ]
        else:
            zid = target_zone or "left_storage"
            steps = [
                {
                    "step_id": "s1_locate_block",
                    "title": f"定位 {target_obj}",
                    "skill_id": "sim.locate_object",
                    "params": {"target": target_obj, "refresh_vision": True},
                    "depends_on": [],
                },
                {
                    "step_id": "s2_pick_block",
                    "title": f"夹取 {target_obj}",
                    "skill_id": "sim.pick_object",
                    "params": {"object_id": target_obj},
                    "depends_on": ["s1_locate_block"],
                    "expected_postconditions": ["holding_object"],
                    "on_failure": "reperceive_and_replan",
                },
                {
                    "step_id": "s3_place_block",
                    "title": f"放到 {_zone_label(zid)}",
                    "skill_id": "sim.place_object",
                    "params": {"object_id": target_obj, "target_zone": zid},
                    "depends_on": ["s2_pick_block"],
                    "expected_postconditions": ["object_in_target_zone", "gripper_empty"],
                    "on_failure": "abort",
                },
            ]
        if "plan_execute" in available_names:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="plan_execute",
                        args={
                            "action": "submit",
                            "goal": user_text,
                            "steps": steps,
                            "wait": wait_for_completion,
                        },
                        tool_call_id="call_plan_pnp",
                    )
                ]
            )


def respond(ctx: IntentContext, tname: str, payload: dict[str, Any], call_id: str) -> ModelResponse | None:
    user_text = ctx.user_text
    status = str(payload.get("status") or "")
    msg_text = str(payload.get("message") or "")
    if tname in ("plan_execute", "skill_manage"):
        task_id = payload.get("task_id", "")
        if status == "accepted":
            return ModelResponse(parts=[TextPart(content=f"已规划并启动任务（{task_id}）：{user_text}。")])
        if task_id:
            return ModelResponse(
                parts=[TextPart(content=msg_text or f"任务“{user_text}”已执行完成并通过传感后置核验。")]
            )
        return ModelResponse(parts=[TextPart(content=msg_text or f"已完成 {tname}。")])

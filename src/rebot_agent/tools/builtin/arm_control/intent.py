from __future__ import annotations

import re

from pydantic_ai.messages import (
    ModelResponse,
    ToolCallPart,
)

from rebot_agent.agent.intent_context import (
    IntentContext,
)

canonical_id = "arm.control"
priority = 50


def match(ctx: IntentContext) -> ModelResponse | None:
    low = ctx.low
    available_names = ctx.available_names
    wait_for_completion = ctx.wait_for_completion
    # Park / fold arm safely -> arm_control(action='park')
    if any(k in low for k in ("收起来", "收臂", "休息吧", "停靠", "准备关机", "park arm", "fold arm")):
        if "arm_control" in available_names:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="arm_control",
                        args={"action": "park", "speed_scale": 0.5, "wait": wait_for_completion},
                        tool_call_id="call_park_1",
                    )
                ]
            )

    # Look down at desk (gripper facing straight down) -> arm_control(action='look_desk')
    if any(
        k in low
        for k in (
            "起来看桌面",
            "起身看桌面",
            "抬起来看桌面",
            "俯视桌面",
            "低头看桌面",
            "夹爪朝下",
            "朝下看桌面",
            "看桌面姿态",
            "看桌面位置",
            "look_desk",
            "look down at desk",
            "look at desk",
        )
    ):
        if "arm_control" in available_names:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="arm_control",
                        args={"action": "look_desk", "speed_scale": 0.5, "wait": wait_for_completion},
                        tool_call_id="call_look_desk_1",
                    )
                ]
            )

    # Look forward horizontally (elevated level posture) -> arm_control(action='look_forward')
    if any(
        k in low
        for k in (
            "起来看水平",
            "看水平方向",
            "起来平视",
            "平视前方",
            "平视水平",
            "水平看前面",
            "水平看前方",
            "抬头平视",
            "平视姿态",
            "看水平姿态",
            "look_forward",
            "look forward",
            "look horizontally",
        )
    ):
        if "arm_control" in available_names:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="arm_control",
                        args={"action": "look_forward", "speed_scale": 0.5, "wait": wait_for_completion},
                        tool_call_id="call_look_forward_1",
                    )
                ]
            )

    # Incremental Cartesian relative jog -> arm_control(action='move_relative')
    if (
        "arm_control" in available_names
        and any(
            k in low
            for k in (
                "往前",
                "向前",
                "往后",
                "向后",
                "往左",
                "向左",
                "往右",
                "向右",
                "抬高",
                "往上",
                "向上",
                "降低",
                "往下",
                "向下",
                "move forward",
                "move back",
                "move left",
                "move right",
                "move up",
                "move down",
            )
        )
        and not any(k in low for k in ("底座", "关节", "转"))
    ):
        m_cm = re.search(r"(\d+(?:\.\d+)?)\s*(?:厘米|公分|cm)", low)
        m_mm = re.search(r"(\d+(?:\.\d+)?)\s*(?:毫米|mm)", low)
        step_m = 0.05
        if m_cm:
            step_m = min(0.20, max(0.01, float(m_cm.group(1)) / 100.0))
        elif m_mm:
            step_m = min(0.20, max(0.005, float(m_mm.group(1)) / 1000.0))
        dx, dy, dz = 0.0, 0.0, 0.0
        if any(k in low for k in ("往前", "向前", "forward")):
            dx += step_m
        if any(k in low for k in ("往后", "向后", "back")):
            dx -= step_m
        if any(k in low for k in ("往左", "向左", "left")):
            dy += step_m
        if any(k in low for k in ("往右", "向右", "right")):
            dy -= step_m
        if any(k in low for k in ("抬高", "往上", "向上", "up")):
            dz += step_m
        if any(k in low for k in ("降低", "往下", "向下", "down")):
            dz -= step_m
        if dx != 0.0 or dy != 0.0 or dz != 0.0:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="arm_control",
                        args={
                            "action": "move_relative",
                            "dx_m": round(dx, 4),
                            "dy_m": round(dy, 4),
                            "dz_m": round(dz, 4),
                            "speed_scale": 0.5,
                            "wait": wait_for_completion,
                        },
                        tool_call_id="call_rel_1",
                    )
                ]
            )

    # Single-joint voice turn ("底座向左转20度") -> arm_control(action='move_joints')
    if "arm_control" in available_names and any(k in low for k in ("底座", "一号关节", "j1", "关节")):
        m_deg = re.search(r"(\d+(?:\.\d+)?)\s*(?:度|deg|°)", low)
        deg = min(45.0, max(5.0, float(m_deg.group(1)))) if m_deg else 20.0
        sign = -1.0 if any(k in low for k in ("右", "顺时针", "right")) else 1.0
        j_idx = 1
        m_j = re.search(r"(?:第|j)\s*([1-6])", low)
        if m_j:
            j_idx = int(m_j.group(1))
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="arm_control",
                    args={
                        "action": "move_joints",
                        "joint_index": j_idx,
                        "delta_deg": round(sign * deg, 1),
                        "speed_scale": 0.5,
                        "wait": wait_for_completion,
                    },
                    tool_call_id="call_joint_1",
                )
            ]
        )

    # Home arm -> arm_control(action='home')
    if any(k in low for k in ("复位", "回零", "归位", "回到初始", "待机位", "home")):
        if "arm_control" in available_names:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="arm_control",
                        args={"action": "home", "wait": wait_for_completion},
                        tool_call_id="call_home_1",
                    )
                ]
            )

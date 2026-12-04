"""End-to-end runnable simulation Demo covering all typical desktop embodied scenarios."""

from __future__ import annotations

import asyncio
from pathlib import Path

from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.hardware.mock_robot import MockRobotAdapter

REPO_ROOT = Path(__file__).resolve().parents[1]


async def run_demo() -> None:
    rt = AgentRuntime(
        config_path="configs/default.yaml",
        root_dir=REPO_ROOT,
        motion_step_delay_sec=0.008,
    )
    await rt.start()
    print("=== Seeed reBot Arm B601 具身智能 Agent 模拟演示 (SIMULATION MODE) ===")
    print(f"Adapter: {rt.robot.adapter_name} | Safety: {rt.safety.state.value}")
    print(f"Calibration: {rt.world.calibration.version} (valid={rt.world.calibration.valid})\n")

    scenarios = [
        ("2A 单物体取放", "把桌上的积木放到左侧收纳区", True),
        ("简单定位（Fast Path）", "帮我找到桌上的笔", True),
        ("情绪安抚交互", "我今天心情不太好", True),
        ("手部目标追踪", "跟着我的手移动", True),
        ("复杂任务：整理桌面（含易碎品确认）", "帮我整理一下桌面", False),
    ]

    try:
        for title, utterance, auto_confirm in scenarios:
            print(f"\n--- 场景: {title} ---")
            print(f"用户: {utterance}")
            res = await rt.handle_user_input(
                utterance,
                session_id="demo",
                auto_confirm=auto_confirm,
                wait_for_completion=True,
            )
            print(f"Agent: {res['reply']}")
            if res.get("needs_confirmation"):
                print("用户: 确认")
                res = await rt.handle_user_input("确认", session_id="demo", wait_for_completion=True)
                print(f"Agent: {res['reply']}")
            if res.get("task"):
                print(f"  [Task={res['task']['task_id']} State={res['task']['state']}]")

        # Demonstrate safety E-Stop & explicit reset
        print("\n--- 场景: 模拟急停抢占与受控复位 ---")
        rt.safety.trigger_estop("demo", "演示触发软件急停")
        print(f"触发急停后安全状态: {rt.safety.state.value}, 运动封锁={rt.safety.is_motion_blocked}")
        blocked = await rt.handle_user_input("回到初始位置", session_id="demo", wait_for_completion=True)
        print(f"急停态尝试运动反馈: {blocked['reply']}")
        ok, msg = rt.safety.reset_safety(operator="demo_user", reason="现场确认安全")
        print(f"人工授权复位: ok={ok}, msg={msg}, 状态={rt.safety.state.value}")

        snap = rt.world.snapshot()
        print("\n最终桌面世界状态快照:")
        for oid, obj in snap.objects.items():
            print(
                f"  - {obj.label} ({oid}): zone={obj.zone}, "
                f"pose=({obj.pose.x:.2f}, {obj.pose.y:.2f}, {obj.pose.z:.2f})m"
            )
        if isinstance(rt.robot, MockRobotAdapter):
            print(f"模拟总运动原语下发次数: {rt.robot.motion_dispatch_count}")
    finally:
        await rt.stop()


if __name__ == "__main__":
    asyncio.run(run_demo())

---
name: pick-and-place
description: 当用户要求把桌面某个物体抓起并放到指定区域或递送给用户时使用。
version: "0.1.0"
execution_type: knowledge
tags: [manipulation, dag, pick_and_place]
required_tools: [locate_object, pick_object, place_object, plan_execute]
required_hardware: [arm, gripper, camera, camera_calibrated]
status: active
---

# 桌面物体取放（Pick-and-Place，当前仅仿真模式可用）

## 编排策略
- 优先使用 **Plan-and-Execute (`plan_execute(action="submit", ...)`)** 提交三步 DAG 计划：`sim.locate_object` -> `sim.pick_object` -> `sim.place_object`。
- 若物体名称或目标区域不明确，先向用户澄清，不要猜测物体 ID。

## 安全与核验约束
- **易碎/液体物品**（如 `cup_1` 水杯）：系统会返回 `awaiting_confirmation` 与 `task_id`，必须先向用户确认，再调用 `task_control(action="confirm", task_id=..., approved=true)`。
- **严禁盲目重试物理抓取**：若后置核验返回 `GRASP_EMPTY` / `empty_grasp_conflict`，必须立刻向用户说明情况，绝不重复下发 `pick_object`。
- 若物体位移导致重规划事件，基于最新 `World State` 调用 `plan_execute(action="replace_remaining", ...)` 或提交新计划。

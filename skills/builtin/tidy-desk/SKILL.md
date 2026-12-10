---
name: tidy-desk
description: 当用户要求整理或收拾桌面时使用，自动扫描并将桌面物体归位至各自功能分区后复位。
version: "0.1.0"
execution_type: workflow
tags: [manipulation, workflow, tidy]
required_tools: [vision_inspect, pick_object, place_object, arm_control, skill_manage]
required_hardware: [arm, gripper, camera, camera_calibrated]
status: active
---

# 整理桌面（Tidy Desk，当前仅仿真模式可用）

## 执行流程
1. 可直接调用 `skill_manage(action="run_workflow", skill_name="tidy-desk")` 提交标准整理工作流，或根据当前 `World State` 动态构造 `plan_execute(action="submit", ...)` DAG。
2. 工作流先执行 `vision.inspect` 刷新桌面物体坐标，再依次将签字笔归位至 `stationery_zone`、积木归位至 `left_storage`、水杯归位至 `drink_zone`，最后执行 `arm.control(action="home")`。
3. 如包含易碎水杯，系统会暂停等待用户确认；确认后再继续执行。

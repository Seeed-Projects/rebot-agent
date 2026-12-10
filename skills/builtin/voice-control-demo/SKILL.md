---
name: voice-control-demo
version: 0.1.0
description: B601-DM 阶段 1 纯语音控制自我介绍演示（无需摄像头：回待机位 -> 挥手打招呼 -> 夹爪开合自检 -> 回待机位）。
tags: [voice, demo, b601-dm, stage1]
required_tools: [arm_control, interaction_control, gripper_control]
required_hardware: [arm, gripper]
---

# B601-DM 阶段 1 语音控制演示技能

## 适用场景
- 当用户说“做一遍演示 / 自我介绍一下 / 测试一下机械臂和夹爪”时，可直接调用 `skill_manage(action="run_workflow", skill_name="voice-control-demo")`。
- 本工作流**不依赖摄像头或手眼标定**，仅使用实测安全的 B601-DM 关节轨迹与夹爪开合，适合首次真机语音联调验收。

## 安全约束
1. 默认限速 `speed_scale <= 0.5`（对应 `<= 0.50 rad/s`）。
2. 演示过程中随时支持语音喊“停 / 别动”触发本地零 LLM 软停与停稳确认。
3. 结束或下电前请调用 `arm_control(action="park")` 平滑折叠至停靠位。

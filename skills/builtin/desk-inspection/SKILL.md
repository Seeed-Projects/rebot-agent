---
name: desk-inspection
description: 当用户询问桌面上有什么、某个物品在哪里或机械臂当前状态时使用。
version: "0.1.0"
execution_type: knowledge
tags: [perception, inspection, direct_tool]
required_tools: [camera_capture, vision_inspect, robot_state]
required_hardware: [camera]
status: active
---

# 桌面视觉巡检与定位

## 按摄像头拓扑自适应视角策略
先查看 `robot_state.camera_topology`：
- **具备全局摄像头（`global` 在线）**：
  - 宏观查看整个桌面、找物或放置后全景验收时，**直接调用** `camera_capture(camera="global")` 或 `vision_inspect(camera="global", analyze_with_vlm=true, query=用户问题)`，**无需**先调用 `arm_control(action="look_desk")` 移动机械臂。
  - 若需近距离看清物体小字、标签或局部遮挡细节，再移动机械臂并显式调用 `camera_capture(camera="wrist")`。
- **仅装配腕部摄像头（无全局摄像头）**：
  - 若机械臂当前处于折叠位或未对准目标视角，先调用 `arm_control(action="look_desk")`（俯视桌面）或 `arm_control(action="look_forward")`（平视前方），再调用 `camera_capture(camera="wrist")` 或 `vision_inspect(camera="wrist", ...)`。
- 查询机械臂状态、世界状态与安全态：调用 `robot_state(scope="robot"|"world"|"all")`。
- 严禁编造未经视觉检测返回的目标物体或坐标。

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
  - 若需用腕部相机近距离看清特定物体的细节、小字或局部遮挡，**也不要先盲目调用 `look_desk`**：当全局相机已标定（`rgb_plane_calibrated` 可用）时，先调用 `vision_localize_plane(camera="global", bbox_norm=...|point_norm=...)` 获取 `recommended_wrist_inspect_pose`，再用 `arm_control(action="move_to_pose", target_pose=recommended_wrist_inspect_pose, wait=true)` **一步直接对准目标物体上方**，随后显式调用 `camera_capture(camera="wrist")`。
- **仅装配腕部摄像头（无全局摄像头）**：
  - 若机械臂当前处于折叠位或未对准目标视角，先调用 `arm_control(action="look_desk")`（俯视桌面）或 `arm_control(action="look_forward")`（平视前方），再调用 `camera_capture(camera="wrist")` 或 `vision_inspect(camera="wrist", ...)`。
- 查询机械臂状态、世界状态与安全态：调用 `robot_state(scope="robot"|"world"|"all")`。
- 严禁编造未经视觉检测返回的目标物体或坐标。

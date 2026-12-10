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

## 编排策略
- 单步信息查询优先使用 **Direct Tool Calling**，无需构造复杂 DAG：
  - 直接获取摄像头实时画面图像（给多模态 Agent 自己看图或保存快照）：调用 `camera_capture(view="primary")`。
  - 查看桌面全部物体或用服务端 VLM 描述摄像头画面：调用 `vision_inspect(analyze_with_vlm=true, query=用户问题)`。
  - 查询机械臂状态、世界状态与安全态：调用 `robot_state(scope="robot"|"world"|"all")`。
- 严禁编造未经视觉检测返回的目标物体或坐标。

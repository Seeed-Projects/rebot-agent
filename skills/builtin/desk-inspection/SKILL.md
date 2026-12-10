---
name: desk-inspection
description: 当用户询问桌面上有什么、某个物品在哪里或机械臂当前状态时使用。
version: "0.1.0"
execution_type: knowledge
tags: [perception, inspection, direct_tool]
required_tools: [detect_objects, locate_object, get_world_state, get_robot_state]
required_hardware: [camera]
status: active
---

# 桌面视觉巡检与定位

## 编排策略
- 单步信息查询优先使用 **Direct Tool Calling**，无需构造复杂 DAG：
  - 查看桌面全部物体：调用 `detect_objects(analyze_with_vlm=true, query=用户问题)`。
  - 查找具体物品坐标：调用 `locate_object(target=物品ID或名称, refresh_vision=true)`。
  - 查询机械臂状态与安全态：调用 `get_robot_state()`。
- 严禁编造未经视觉检测返回的目标物体或坐标。

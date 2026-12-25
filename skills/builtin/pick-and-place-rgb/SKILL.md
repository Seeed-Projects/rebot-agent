---
name: pick-and-place-rgb
description: 面向纯 RGB 摄像头组合（腕部 RGB + 全局 RGB 或仅腕部 RGB，无深度传感器）的抓放编排技能：免标定抓起目标并安全放到预定义桌面分区、示教空间地标或单目平面投影坐标。
version: "0.1.0"
execution_type: knowledge
tags: [manipulation, pick_and_place, rgb, wrist_rgb]
required_tools: [manipulation.grasp_wrist_rgb, manipulation.place_at_target]
required_hardware: [arm, gripper, wrist_rgb_camera]
status: active
---

# 纯 RGB 视觉抓取并放置（无深度传感器拓扑）

本技能适用于 **无深度相机** 的纯 RGB 搭建（拓扑 3「腕部 RGB + 全局 RGB」与拓扑 4「仅腕部 RGB」），亦可在双相机场景中深度相机尚未标定或离线时作为降级方案。

## 支持的两类放置模式

### 模式 A：放到桌面命名分区或示教空间地标（完全免标定）
1. **先确认视野并直指目标（有全局相机时不要盲目先 `look_desk`）**：
   - **有全局 RGB 摄像头（`robot_state.camera_topology` 中存在 `global` 相机）**：先直接调用 `camera_capture(camera="global")` 确定目标物体在桌面上的位置；
     - 若全局 RGB 已标定（`rgb_plane_calibrated` 可用）：调用 `vision_localize_plane(camera="global", bbox_norm=..., target_query=...)` 获取 `recommended_wrist_inspect_pose`，再用 `arm_control(action="move_to_pose", target_pose=recommended_wrist_inspect_pose, wait=true)` **直接把腕部相机移到目标物体正上方对准它**，跳过盲目盯着桌面中心的 `look_desk`；
     - 若全局 RGB 未标定：按全局画面看到的大致方位直接转向目标区域（仅目标居中时才用 `look_desk`）。
   - **仅装配腕部 RGB 摄像头（无全局相机）**：调用 `arm_control(action="look_desk", wait=true)` 俯视桌面确认目标。
2. **串联抓起与放置**：
   - 调用 `grasp_wrist_rgb(target_query=物体描述, post_action="hold", wait=true)` 抓起目标并等待传感器核验 `holding_object`；
   - 调用 `place_at_target(target_zone=目标分区)` 或 `place_at_target(landmark=地标名, skill_name=技能名)` 安全放置（默认 `post_action="home"`：安全撤退后自动回到 `home` 待机位并将空夹爪柔和微闭至约 20%，或通过 `plan_execute` 串联两步，抓取失败即中止）。

### 模式 B：放到桌面任意视觉指定空位（需全局/腕部 RGB 已标定）
当 `rgb_plane_calibrated` 可用时（如全局 RGB 已完成 `eye_to_hand` 手眼标定）：
1. 用 `camera_capture(camera="global")` 一次看清待抓物体与目标空位，并确定各自的 `bbox_norm` / `point_norm`；
2. 同一轮并行调用 `vision_localize_plane(camera="global", ...)`，分别拿到待抓物体的 `recommended_wrist_inspect_pose` 与目标空位的桌面平面坐标 `target_pose_base`（注意：`z_assumed=true` 仅对桌面平面有效）；
3. 直接调用 `arm_control(action="move_to_pose", target_pose=待抓物体的 recommended_wrist_inspect_pose, wait=true)` 对准目标物体 → `grasp_wrist_rgb(target_query=物体描述, post_action="hold")` → `place_at_target(target_pose_base=目标空位坐标)` 放下并自动回 `home` 轻闭夹爪。

## 能力边界与诚实红线（严禁逾越！）
- **不可测量未知物体高度**：若用户要求「把木块精准叠放到某个未知高度的盒子顶上」或「将离心管垂直插入多孔管架」，而当前系统没有已标定的 RGB-D 深度相机（`pick_and_place_3d` 为 `unsupported`），**必须直接向用户诚实说明当前纯 RGB 组合缺少深度测量能力，建议改为放到指定桌面分区、先示教记录一个空间地标，或接入深度相机**；**严禁**贸然先抓起物体导致卡在半空。
- 遇到 `GRASP_EMPTY` 或后置核验失败时，立即中止后续放置并如实告知用户，严禁盲目重试。

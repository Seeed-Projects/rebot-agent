---
name: grasp-rgbd
description: 基于 RGB-D 深度相机与已核验手眼标定定位并抓起目标（支持腕部 RealSense D405 眼在手上与桌面固定眼在手外），适用于精准 3D 抓取与后续放置衔接。
version: "0.2.0"
execution_type: knowledge
tags: [manipulation, grasp, rgbd]
capability_group: grasp
required_tools: [manipulation.grasp_rgbd]
required_hardware: [arm, gripper, depth_camera, depth_camera_calibrated]
status: active
---

# RGB-D 深度视觉抓取（3D 标定抓取）

- 对应工具 `manipulation.grasp_rgbd`（实体 B601 与 MuJoCo 仿真统一适用），支持 **腕部深度相机（`eye_in_hand`，如 RealSense D405，含悬停近距精修）** 与 **桌面固定深度相机（`eye_to_hand`，如 D435i/D455/Orbbec）**，依赖对应模式的有效 6-DoF 手眼标定。
- 适用边界：当系统具备有效手眼标定的 RGB-D 深度相机且 `grasp-rgbd` 可用时，作为精准 3D 抓取首选；若桌面 RGB-D 尚未完成标定或临时离线，不要强行调用本技能，改为向用户说明标定/离线状态（仅在双相机配置启用了 `grasp-wrist-rgb` 时才允许回退至免标定单目）。
- 确认夹爪为空、工作区安全且目标在安全工作空间内。易碎、盛液或重物须先获得用户确认。
- **按摄像头拓扑直指目标（有全局相机时不要先盲目 `look_desk`）**：
  - **全局固定 RGB-D 已标定**：保持避让位（如 `home`），直接 `vision_localize_3d(camera_id="global")` → `grasp_rgbd(camera_id="auto")`，**无需** `look_desk`；
  - **全局 RGB + 腕部 RGB-D（拓扑 1）**：先 `camera_capture(camera="global")` 确认目标在哪；若全局 RGB 已标定（`rgb_plane_calibrated` 可用），直接调用 `vision_localize_plane(camera="global", bbox_norm=...)` 获取 `recommended_wrist_inspect_pose`，再用 `arm_control(action="move_to_pose", target_pose=recommended_wrist_inspect_pose, wait=true)` **一步将腕部 D405 直接移至目标物体正上方俯视**，再精测 `vision_localize_3d(camera_id="wrist")` 并执行 `grasp_rgbd`，跳过盲目盯着桌面中心的 `look_desk`；
  - **仅腕部 RGB-D（无全局相机）**：才需要先调用 `arm_control(action="look_desk", wait=true)` 俯视桌面找物。
- 调用 `grasp_rgbd` 时，可用 `target_query` 描述目标（如“红色木块”、“白色水杯”），也可由多模态 Agent 看图后提供对齐画面中的 `bbox_norm` / `point_norm`，或由上游 `vision_localize_3d` 直接传入 `target_pose_base`（`base_link` 坐标系，单位 m），并可通过 `grasp_mode` 选择 `auto | top_down | side`。
- 首次联调或用户只要求试运行时，必须传 `grasp_rgbd(target_query="红色木块", dry_run=true, wait=true)`，仅执行感知与抓取规划，不得自动转为实抓。
- 若用户要求**抓起指定木块并放到指定盒子上**，请结合 `pick-and-place-rgbd` 技能协同调用 `vision_localize_3d` → `grasp_rgbd` → `place_rgbd`；若 `place_rgbd` 未启用，先说明限制，不要拆成单独抓取。
- 等待任务结束和独立传感器核验。遇到 `GRASP_EMPTY`、空爪冲突或核验失败，立即告知用户并重新观察现场，严禁盲目重试。

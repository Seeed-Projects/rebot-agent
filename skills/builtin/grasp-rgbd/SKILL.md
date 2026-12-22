---
name: grasp-rgbd
description: 基于 RGB-D 深度相机与已核验手眼标定定位并抓起目标（支持桌面固定或腕部安装），适用于精准 3D 抓取与后续取放衔接。
version: "0.1.0"
execution_type: knowledge
tags: [manipulation, grasp, rgbd]
capability_group: grasp
required_tools: [manipulation.grasp_rgbd]
required_hardware: [arm, gripper, depth_camera, camera_calibrated]
status: active
---

# RGB-D 深度视觉抓取（3D 标定抓取）

- 对应工具 `manipulation.grasp_rgbd`（实体 B601 与 MuJoCo 仿真统一适用）。依赖已装配并在线的 RGB-D 深度摄像头（默认桌面固定 `fixed_camera` + `eye_to_hand_calibrated`，亦可在配置中切换为腕部 `eye_in_hand`）及有效手眼标定。
- 适用边界：当系统具备有效手眼标定的 RGB-D 深度相机且 `grasp-rgbd` 可用时，作为精准 3D 抓取首选；若桌面 RGB-D 尚未完成标定或临时离线，不要强行调用本技能，改为向用户说明标定/离线状态或自动回退至免标定的 `grasp-wrist-rgb`。
- 确认夹爪为空、工作区安全且目标在安全工作空间内。易碎、盛液或重物须先获得用户确认。
- 调用 `grasp_rgbd` 时，可用 `target_query` 描述目标（如“白色水杯”），也可提供对齐画面中的 `bbox_norm` / `point_norm`，或由上游感知步骤直接传入 `target_pose_base`（`base_link` 坐标系，单位 m），并可通过 `grasp_mode` 选择 `auto | top_down | side`。
- 首次联调或用户只要求试运行时，必须传 `grasp_rgbd(target_query="白色水杯", dry_run=true, wait=true)`，仅执行感知与抓取规划，不得自动转为实抓。
- 若用户要求抓起后放置而系统尚未提供实机放置工具，先说明限制，不要拆成单独抓取。
- 等待任务结束和独立传感器核验。遇到 `GRASP_EMPTY`、空爪冲突或核验失败，立即告知用户并重新观察现场，严禁盲目重试。

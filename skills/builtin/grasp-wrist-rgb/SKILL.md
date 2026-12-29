---
name: grasp-wrist-rgb
description: 用已完成 eye_in_hand 手眼标定的腕部 RGB 相机（单腕部多角度主动双目，或与已标定全局 RGB 协同）测量目标 3D 坐标与高度并抓起保持，支持无运动试运行。
version: "0.4.0"
execution_type: knowledge
tags: [manipulation, grasp, wrist_rgb]
capability_group: grasp
required_tools: [manipulation.grasp_wrist_rgb]
required_hardware: [arm, gripper, wrist_rgb_camera]
status: active
---

# 腕部 RGB 多视角几何抓取（Eye-in-Hand 已标定）

- 对应工具 `manipulation.grasp_wrist_rgb`（实体 B601 与 MuJoCo 仿真统一适用，后端为 `calibrated_rgb`）。需先完成腕部相机 `eye_in_hand` ChArUco 手眼标定，抓取时通过多视角主动双目几何定位测量目标 3D 坐标与高度（同时支持仅腕部 RGB 与全局+腕部双 RGB，支持抓取叠放在高处的物体，测距不确定时安全中止）。未提供放置工具时，不要把取放请求拆成单独抓取；若用户要求抓起后叠放到未知高度物体顶面且 `rgb_3d_triangulation` 为 `available`（且无已标定深度相机 `pick_and_place_3d`），请按 `pick-and-place-rgb` 技能先用 `vision_triangulate_rgb`（双视角或单腕部多视角）测高再配合 `place_at_target` 完成叠放。
- 适用边界：无深度相机（纯腕部 RGB 或双 RGB 拓扑），或双相机场景中桌面 RGB-D 尚未完成手眼标定/临时离线/目标被俯视遮挡时使用。若已标定的 `grasp-rgbd` 可用且标记为 `[默认首选]`，除非用户明确指定用腕部 RGB 或遇到上述限制，优先使用 `grasp-rgbd`。
- **有全局摄像头时优先直指目标（不要盲目先 `look_desk`）**：若 `robot_state.camera_topology` 中存在在线的全局相机，先调用 `camera_capture(camera="global")` 确认目标在哪；若全局相机已标定（`rgb_plane_calibrated` 可用），调用 `vision_localize_plane(camera="global", bbox_norm=..., target_query=...)` 获取 `recommended_wrist_inspect_pose`，再用 `arm_control(action="move_to_pose", target_pose=recommended_wrist_inspect_pose, wait=true)` 一步将腕部对准目标物体上方，再执行 `grasp_wrist_rgb`；仅无全局相机时才先用 `arm_control(action="look_desk", wait=true)` 俯视桌面找物。
- 确认夹爪为空、工作区安全且腕部相机已完成 `eye_in_hand` 标定。易碎、盛液或重物须先确认。
- 调用 `grasp_wrist_rgb` 时，可用 `target_query` 描述物体（如“白色水杯”），也可在腕部画面中指定 `bbox_norm`（左上角和右下角）或 `point_norm`（物体内部一点），坐标均归一化到 0～1。
- 首次联调或用户只要求试运行时，用 `grasp_wrist_rgb(target_query="白色水杯", dry_run=true, wait=true)`，仅执行几何定位与规划，不下发物理运动。试运行结束后告知用户未执行夹取，不得自动转为实抓。
- `post_action` 默认 `hold`，抬升后保持。指定 `obs` 或 `home` 会保持夹持并移动至观察位或待机位。
- 等待任务结束和传感器核验。遇到 `CALIBRATION_INVALID`、`GRASP_EMPTY`、目标丢失或核验失败，立即告知用户，重新观察并确认现场状态，严禁盲目重试。

---
name: pick-and-place-rgb
description: 面向纯 RGB 摄像头组合（全局+腕部双 RGB 或仅腕部 RGB，无深度传感器）的抓放与叠放编排技能：支持放到预定义桌面分区、示教空间地标或单目平面投影坐标；当完成对应手眼标定（rgb_3d_triangulation 为 available）时，支持用 vision_triangulate_rgb（全局+腕部双视角，或单腕部多角度/多位置拍照）三角测量未知物体高度并完成 3D 顶面叠放。若系统已装配并标定 RGB-D 深度相机（pick_and_place_3d 为 available），优先使用 pick-and-place-rgbd。
version: "0.3.0"
execution_type: knowledge
tags: [manipulation, pick_and_place, rgb, wrist_rgb, stacking]
required_tools: [manipulation.grasp_wrist_rgb, manipulation.place_at_target]
required_hardware: [arm, gripper, wrist_rgb_camera]
status: active
---

# 纯 RGB 视觉抓取、放置与多视角 3D 叠放（兼容双 RGB 与单腕部 RGB）

本技能适用于 **无已标定深度相机** 的纯 RGB 搭建（拓扑 3「腕部 RGB + 全局 RGB」与拓扑 4「仅腕部 RGB」），亦可在多相机场景中深度相机尚未标定或离线时作为降级方案。

> **多拓扑优先级**：若 `robot_state.camera_topology.task_capabilities.pick_and_place_3d` 为 `available`（已装配并标定 RGB-D 深度相机），优先使用 `pick-and-place-rgbd` 技能（`vision_localize_3d` → `grasp_rgbd` → `place_rgbd`），不要降级到纯 RGB。

先查看 `robot_state.camera_topology` 选择对应模式：
- **叠放到未知高度物体/积木/盒子顶面，且 `rgb_3d_triangulation` 为 `available`（参与测高的相机均已标定）**：
  - 全局（`eye_to_hand`）与腕部（`eye_in_hand`）**均已标定** → 走 **模式 C1（双 RGB 一步双视角测高）**；
  - 仅**腕部 RGB 已完成 `eye_in_hand` 标定**（无全局相机，或全局未标定） → 走 **模式 C2（单腕部多视角主动三角测高）**。
- **放到桌面命名分区或示教地标（抓取需腕部 `eye_in_hand` 标定，放置免标定）** → 走 **模式 A**。
- **放到桌面任意视觉空位（仅需全局或腕部之一已标定 `rgb_plane_calibrated`）** → 走 **模式 B**。

## 支持的放置与叠放模式

### 模式 C1：全局 + 腕部双 RGB 标定三角测高与 3D 顶面叠放（双相机均已标定时首选）
全局 RGB（`eye_to_hand`）与腕部 RGB（`eye_in_hand`）均已完成手眼标定时，无需多拍即可形成大基线双视角三角测量（`z_assumed=false`），**严禁先抓起物体再去测被叠放目标的高度**：
1. **空爪先全局看清全桌（保留无遮挡快照）**：
   - 调用 `camera_capture(camera="global")` 查看整个桌面，记住返回文件名 `filename`（后续传给 `global_image_path`，防止移臂后机械臂遮挡全局视野）；
   - 在全局图中锁定被叠放目标（如多层积木最上面的绿色木块）的**顶面中心** `global_point_norm` 与整体框 `global_bbox_norm`，以及待抓物体（如红色木块）的位置。
2. **全局粗定位导引腕部到目标上方（跳过盲目 `look_desk`）**：
   - 调用 `vision_localize_plane(camera="global", bbox_norm=被叠放目标框, target_query=...)`（若待抓物体与被叠放目标间距较远，可同轮并行算待抓物体的 `recommended_wrist_inspect_pose`）；
   - 调用 `arm_control(action="move_to_pose", target_pose=recommended_wrist_inspect_pose, wait=true)` 将腕部移至目标上方俯视。
3. **空爪腕部拍照 + 双视角三角测高（`vision_triangulate_rgb`）**：
   - 调用 `camera_capture(camera="wrist")` 找到**被叠放目标顶面中心** `wrist_point_norm`（以及若可见，待抓物体顶面中心）；
   - 调用 `vision_triangulate_rgb(target_query=被叠放目标顶面, global_point_norm=..., wrist_point_norm=..., wrist_bbox_norm=..., global_image_path=全局filename, surface_mode="place_top")`，拿到真实 3D 顶面坐标 `place_top_pose_base`（`z_assumed=false`）；
   - 若待抓物体也在当前腕部画面内，可同轮并行再调一次 `vision_triangulate_rgb(..., surface_mode="grasp")` 获取待抓物体的实测高度 `height_above_desk_m`。
4. **抓起并稳放到测得的 3D 顶面**（详见下方「统一抓取与稳放步骤」）。

### 模式 C2：仅单腕部 RGB 已标定 — 多角度/多位置拍照主动三角测高与 3D 顶面叠放（拓扑 4）
当系统**只有已标定（`eye_in_hand`）的腕部 RGB 相机**（或全局未标定）时，利用机械臂在 **2 个（或 3 个）不同空间位置**拍照，用 `camera_capture` 自动记录的精确 `ee_pose` 做主动三角测高，**同样必须空爪先测完高度再抓取**：
1. **位姿 1 俯视找物并拍第 1 帧**：
   - 调用 `arm_control(action="look_desk", wait=true)`（或直接移到目标区域上方 `z ≈ 0.25~0.28 m`），调用 `camera_capture(camera="wrist", save_snapshot=true)`；
   - 记住快照文件名 `img1 = filename`（系统已自动绑定该帧拍摄时的机械臂末端位姿 `arm_ee_pose`），记下被叠放目标顶面中心 `pt1 = [u1, v1]`（以及待抓物体的位置）。
2. **平移/环绕 8–15 cm 拍第 2 帧（严禁原地纯旋转！）**：
   - 保持目标仍在腕部画面内，用 `arm_control(action="move_to_pose", ...)` 将末端相对位姿 1 **横向或斜向平移约 10–14 cm**（例如 `y` 偏移 `±0.10 m` 或 `x` 偏移 `-0.08 m`，必要时略调 `yaw`/`pitch` 朝向目标，避免超出安全边界）；
   - 到位后调用 `camera_capture(camera="wrist", save_snapshot=true)`，记住快照文件名 `img2 = filename` 及同一目标顶面中心 `pt2 = [u2, v2]`（如需更高精度可再换第 3 个视角拍 `img3`）。
3. **调用 `vision_triangulate_rgb(views=[...])` 求解真实 3D 顶面坐标**：
   - 传入 `views=[{"image_path": img1, "point_norm": pt1}, {"image_path": img2, "point_norm": pt2}]`、`surface_mode="place_top"`，获取真实 3D 顶面坐标 `place_top_pose_base`（`z_assumed=false`、`depth_source="wrist_multiview_triangulation"`）；
   - 若待抓物体同时出现在 `img1` 和 `img2` 中，可同轮并行再调一次 `vision_triangulate_rgb` 测出待抓物体高度 `height_above_desk_m`。
4. **抓起并稳放到测得的 3D 顶面**（详见下方「统一抓取与稳放步骤」）。

### 统一抓取与稳放步骤（模式 C1 / C2 共用）
- **严禁绕过失败保护**：若 `vision_triangulate_rgb` 返回 `LOCALIZATION_FAILED`（基线过短、交角过小或射线间隙过大）或 `CALIBRATION_INVALID`（未标定），应调整观测位重测或提醒用户先标定，**绝不可退回用 `z=0` 平面坐标盲目叠放**。
- **抓取**：若待抓物体已在当前腕部画面清晰居中，直接调 `grasp_wrist_rgb(target_query=待抓物体, point_norm=..., post_action="hold", wait=true)`；若偏边或不在画面内，先移至待抓物体上方再拍照抓取。
- **稳放**：确认抓取后置核验 `holding_object` 通过后，调用 `place_at_target(target_pose_base=被叠放目标的 place_top_pose_base, object_height_m=..., release_clearance_m=0.012, post_action="home", wait=true)`：
  - **高度余量换算**：对常规 2.5–3.5 cm 方块/木块传 `object_height_m=0.04`（默认）与 `release_clearance_m=0.012` 即可让底面高于叠放顶面约 1 cm 柔和落稳；若待抓物体明显更高（实测高度 $H > 0.035\text{ m}$ 且由 `calibrated_rgb` 在距顶面约 8 mm 处抓取），传 `object_height_m = min(0.25, max(0.04, 1.6 * H))` 防止底面压碰下层物体。
- 当待抓物体已在当前腕部视野内时，可用 **1 次 `plan_execute(action="submit", wait=true)`** 串联 `manipulation.grasp_wrist_rgb`（`post_action="hold"`）与 `manipulation.place_at_target`（`depends_on` 依赖抓取、`on_failure="abort"`、`post_action="home"`），避免中途悬空等待。

### 模式 A：放到桌面命名分区或示教空间地标（放置端免标定）
1. **先确认视野并直指目标（有全局相机时不要盲目先 `look_desk`）**：
   - **有全局 RGB 摄像头（`robot_state.camera_topology` 中存在 `global` 相机）**：先直接调用 `camera_capture(camera="global")` 确定目标物体在桌面上的位置；
     - 若全局 RGB 已标定（`rgb_plane_calibrated` 可用）：调用 `vision_localize_plane(camera="global", bbox_norm=..., target_query=...)` 获取 `recommended_wrist_inspect_pose`，再用 `arm_control(action="move_to_pose", target_pose=recommended_wrist_inspect_pose, wait=true)` **直接把腕部相机移到目标物体正上方对准它**，跳过盲目盯着桌面中心的 `look_desk`；
     - 若全局 RGB 未标定：按全局画面看到的大致方位直接转向目标区域（仅目标居中时才用 `look_desk`）。
   - **仅装配腕部 RGB 摄像头（无全局相机）**：调用 `arm_control(action="look_desk", wait=true)` 俯视桌面确认目标。
2. **串联抓起与放置**：
   - 调用 `grasp_wrist_rgb(target_query=物体描述, post_action="hold", wait=true)` 抓起目标并等待传感器核验 `holding_object`；
   - 调用 `place_at_target(target_zone=目标分区)` 或 `place_at_target(landmark=地标名, skill_name=技能名)` 安全放置（默认 `post_action="home"`：安全撤退后自动回到 `home` 待机位并将空夹爪柔和微闭至约 20%，或通过 `plan_execute` 串联两步，抓取失败即中止）。

### 模式 B：放到桌面任意视觉指定空位（需全局/腕部 RGB 之一已标定）
当 `rgb_plane_calibrated` 可用时（如全局 RGB 已完成 `eye_to_hand` 手眼标定）：
1. 用 `camera_capture(camera="global")` 一次看清待抓物体与目标空位，并确定各自的 `bbox_norm` / `point_norm`；
2. 同一轮并行调用 `vision_localize_plane(camera="global", ...)`，分别拿到待抓物体的 `recommended_wrist_inspect_pose` 与目标空位的桌面平面坐标 `target_pose_base`（注意：`z_assumed=true` 仅对桌面平面有效）；
3. 直接调用 `arm_control(action="move_to_pose", target_pose=待抓物体的 recommended_wrist_inspect_pose, wait=true)` 对准目标物体 → `grasp_wrist_rgb(target_query=物体描述, post_action="hold")` → `place_at_target(target_pose_base=目标空位坐标)` 放下并自动回 `home` 轻闭夹爪。

## 能力边界与诚实红线（严禁逾越！）
- **所有 3D 测高路径均严格要求标定**：若 `pick_and_place_3d` 与 `rgb_3d_triangulation` **均不为 `available`**（例如相机未完成手眼标定，或仅装配了无法移动的固定单目全局 RGB），当用户要求叠放到未知高度物体顶面时，必须先诚实说明缺少标定或测高能力，建议先完成手眼标定、改用示教地标或放到桌面分区；**严禁**贸然先抓起物体导致卡在半空。
- **精密垂直插孔仍需深度相机**：对于需要亚毫米 6-DoF 轴向对齐的精密深孔插入（如离心管垂直插入多孔管架 `insert_vertical`），RGB 三角测量无法替代 RGB-D 点云与 90° 翻腕 `place_rgbd`，应如实告知限制或改用示教地标。
- **禁止用平面假设冒充 3D 顶面**：`vision_localize_plane` 输出的 `z_assumed=true` 坐标只能用于桌面空位放置或导引腕部，绝不可直接用于物体顶面叠放；顶面叠放必须先经 `vision_triangulate_rgb` 实测（`z_assumed=false`）。
- 遇到 `GRASP_EMPTY` 或后置核验失败时，立即中止后续放置并如实告知用户，严禁盲目重试。

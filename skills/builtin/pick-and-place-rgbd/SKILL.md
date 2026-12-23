---
name: pick-and-place-rgbd
description: 基于 RGB-D 深度相机（腕部 RealSense D405 或全局固定深度相机）实现夹取指定木块/物体并稳放到指定盒子上的完整 3D 取放技能，全程不使用 grasp-wrist-rgb。
version: "0.1.0"
execution_type: knowledge
tags: [manipulation, pick_and_place, rgbd, depth]
required_tools: [arm.control, runtime.vision_localize_3d, manipulation.grasp_rgbd, manipulation.place_rgbd]
required_hardware: [arm, gripper, depth_camera, camera_calibrated]
status: active
---

# RGB-D 深度视觉 3D 夹取并放置（木块 → 指定盒子）

本技能面向配备 **RGB-D 深度相机**（支持腕部 `eye_in_hand` 如 RealSense D405，亦支持后期切换为全局固定 `eye_to_hand` 如 D435i/D455/Orbbec）的精准 3D 取放任务，**严禁调用 `grasp_wrist_rgb`**。

## 标准执行策略（严格按安装位防遮挡）

### 场景 A：腕部深度相机（`eye_in_hand`，例如腕部 RealSense D405）
由于抓起木块后物体会遮挡腕部近距镜头，**必须先在空爪俯视位一次性定位木块和目标位置**，并尽量减少不必要的串行 LLM 往返：
1. **直接进入俯视位（避免在 `home`/`park` 位空拍）**：若当前不在俯视桌面姿态（可结合已有上下文判断），直接调用 `arm_control(action="look_desk", wait=true)`；**不要**在 `home`/`park` 平视状态下先调用 `camera_capture`。
2. **单次看图 + 并行双定位（兼顾高精度与低延迟）**：
   - 在 `look_desk` 调用 **1 次** `camera_capture(view="primary")` 查看桌面全局画面（在多色/相似物体场景下可大幅提升定位准确率）；
   - 看图后**同一轮并行调用两次** `vision_localize_3d`（分别为待抓物体 `surface_mode="grasp"` 与放置目标 `surface_mode="place_top"`，传入你视觉确认的 `bbox_norm` 与 `target_query`）。
3. **一次 `plan_execute` 连续执行抓取与放置（消除中途悬空等待）**：
   - 拿到两个 3D 坐标后，优先用 **1 次 `plan_execute(action="submit", wait=true)`** 将 `manipulation.grasp_rgbd`（`post_action="hold"`）与 `manipulation.place_rgbd`（`depends_on` 依赖抓取、`on_failure="abort"`、`post_action="retract"`）串联提交，避免抓取后悬空等待大模型再发放置指令（同时降低持物滑落风险）。
   - 若仅执行单步抓取或需要分步调试，可直接分别调用 `grasp_rgbd` 与 `place_rgbd`。
4. **完成后直接汇报（免冗余视觉复拍）**：`grasp_rgbd` 与 `place_rgbd` 已内置独立的 `holding_object` 与 `gripper_empty` 传感器后置核验；`place_rgbd` 默认 `post_action="retract"` 垂直撤退即已完成，**除非用户明确要求复查画面或某步骤失败**，否则无需再回 `look_desk` 额外拍照与二次定位。

### 场景 B：全局固定深度相机（`eye_to_hand`，例如桌面固定 D435i / D455 / Orbbec）
1. 保持机械臂在避让位（如 `home`），避免遮挡全局相机对桌面的俯视视野，**无需**调用 `look_desk`。
2. 直接通过 `vision_localize_3d` 定位木块与盒子 → `grasp_rgbd` → `place_rgbd(placement_mode="on_top")`。
3. 放置完成后可直接调 `camera_capture` / `vision_inspect` 从全局视角复核木块已稳落在盒子上。

## 推荐 DAG 编排示例 (`plan_execute`)
使用 `plan_execute(action="submit", wait=true)` 时，可通过 `save_as` 与 `$ref` 串联：
- `s2_loc_block` (`save_as: "block"`): `vision_localize_3d(target_query="红色木块")`
- `s3_loc_box` (`save_as: "box"`): `vision_localize_3d(target_query="白色盒子")`
- `s4_grasp`: `manipulation.grasp_rgbd(target_query="红色木块", target_pose_base={"$ref": "block.grasp_pose_base"})`
- `s5_place`: `manipulation.place_rgbd(target_query="白色盒子", target_pose_base={"$ref": "box.place_top_pose_base"}, placement_mode="on_top", object_height_m={"$ref": "block.height_m"}, grasp_offset_from_bottom_m={"$ref": "block.grasp_offset_from_bottom_m"})`

## 安全与异常处理红线
- 首次实机联调或用户仅要求试运行时，向 `grasp_rgbd` 与 `place_rgbd` 均传 `dry_run=true`。
- 遇到 `CALIBRATION_INVALID`（未完成对应模式手眼标定）、`GRASP_EMPTY`（空抓）或 `empty_grasp_conflict` 时，**立即停止后续放置**并如实告知用户，严禁盲目重试。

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
由于抓起木块后物体会遮挡腕部近距镜头，**必须先在空爪俯视位一次性定位木块和盒子**：
1. **俯视观察**：若机械臂当前不在俯视桌面姿态，先调用 `arm_control(action="look_desk", wait=true)`（使 D405 处于距桌面约 20–45 cm 的亚毫米黄金测距区间）。
2. **定位目标木块与目标盒子（任选其一协作方式）**：
   - **自然语言定位**：直接调用 `vision_localize_3d(target_query="红色木块")` 与 `vision_localize_3d(target_query="白色盒子")`。
   - **多模态看图定框**：若场景复杂或存在多个同类物体，可先调用 `camera_capture(view="primary")` 查看实时画面，再将你确认的归一化框/点传入 `vision_localize_3d(bbox_norm=[x1,y1,x2,y2], target_query="...")`。
3. **执行 RGB-D 3D 抓取**：调用 `grasp_rgbd(target_query="红色木块", target_pose_base=<木块 grasp_pose_base>, wait=true)`，等待夹爪力控闭合、抬升并通过独立传感后置核验（`holding_object`）。
4. **执行 RGB-D 3D 放置**：调用 `place_rgbd(target_query="白色盒子", target_pose_base=<盒子 place_top_pose_base>, placement_mode="on_top", object_height_m=<木块 height_m>, grasp_offset_from_bottom_m=<木块 grasp_offset_from_bottom_m>, wait=true)`，安全抬升平移至盒子正上方、低速下放、松爪并垂直撤退，等待后置传感核验（`gripper_empty`）。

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

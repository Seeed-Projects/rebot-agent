---
name: pick-and-place-rgbd
description: 基于 RGB-D 深度相机（腕部 RealSense D405 或全局固定深度相机）实现夹取指定木块/物体并稳放到指定盒子上的完整 3D 取放技能，全程不使用 grasp-wrist-rgb。
version: "0.1.0"
execution_type: knowledge
tags: [manipulation, pick_and_place, rgbd, depth]
required_tools: [arm.control, runtime.vision_localize_3d, manipulation.grasp_rgbd, manipulation.place_rgbd]
required_hardware: [arm, gripper, depth_camera, depth_camera_calibrated]
status: active
---

# RGB-D 深度视觉 3D 夹取并放置（木块 → 指定盒子）

本技能面向配备 **RGB-D 深度相机**（支持腕部 `eye_in_hand` 如 RealSense D405，亦支持后期切换为全局固定 `eye_to_hand` 如 D435i/D455/Orbbec）的精准 3D 取放任务，**严禁调用 `grasp_wrist_rgb`**。

## 前置摄像头拓扑决策（先选路径，杜绝盲目 `look_desk`！）

先查看上下文 `robot_state.camera_topology`，**严禁在有全局摄像头时盲目先执行 `arm_control(action="look_desk")` 盯着桌面中心看**：
- **双 RGB-D（全局深度 + 腕部深度，拓扑 5）** → 走 **场景 E**（保持避让位，全局直接 3D 定位，零 `look_desk`）。
- **仅全局固定 RGB-D（拓扑 2）** → 走 **场景 B**（保持避让位，全局直接 3D 定位，零 `look_desk`）。
- **全局 RGB + 腕部 RGB-D（拓扑 1，如全局固定 USB RGB + 腕部 D405）** → **首选场景 D**：先用全局画面确认目标在哪里，再直接把腕部 D405 对准目标物体上方精测，**不要先做一次 `look_desk` 盯着桌面中心看**！
- **仅装配单腕部深度相机（无全局相机）** → 走 **场景 A**：因缺少全局视野，才需要先 `arm_control(action="look_desk", wait=true)` 抬起俯视找物。

## 标准执行策略（严格按安装位防遮挡）

### 场景 D：腕部 RGB-D + 全局 RGB 宏微协同（拓扑 1，有全局相机时首选）
系统已有全局视角时，**无需**先调用 `arm_control(action="look_desk")` 盯着桌面中心看，应由全局相机直接导引腕部 D405 朝目标物体看：
1. **不动臂全局看全桌**：直接调用 `camera_capture(camera="global")` 查看整个桌面，锁定待抓物体与放置目标的位置（确定各自的 `bbox_norm` 或 `point_norm`）。
2. **全局平面粗定位（已标定时同一轮并行算出双目标位置）**：
   - 若全局 RGB 已标定（`rgb_plane_calibrated` 可用），**同一轮并行调用** `vision_localize_plane(camera="global", bbox_norm=..., target_query=...)` 算出待抓物体与放置目标在 `base_link` 中的粗略 `(x, y)` 及各自的 `recommended_wrist_inspect_pose`（已自带垂直俯视姿态 `pitch=1.5708`）。
   - 若全局 RGB 尚未标定，则根据全局画面判断目标相对桌面的大致方位（左/中/右、近/远），再直接朝目标所在方位摆姿观测（仅当两目标都明确在桌面正中时才用 `look_desk`）。
3. **直接朝目标物体上方飞过去看（跳过盲目 `look_desk`）**：
   - **单目标，或待抓物体与放置目标间距 ≤ 20 cm**：直接调用 `arm_control(action="move_to_pose", target_pose=..., wait=true)` 一步将腕部 D405 移至目标正上方俯视（双目标间距较近时，可直接取两者粗坐标的中点 `x=(x1+x2)/2, y=(y1+y2)/2, z=0.25~0.28, roll=0.0, pitch=1.5708, yaw=atan2(y, x)`，**一次到位同时看清双目标**）；
   - **双目标间距 > 20 cm（如远端管架与近端物体）**：保持空爪，依次用 `arm_control(action="move_to_pose", target_pose=recommended_wrist_inspect_pose, wait=true)` 直接飞到两个目标各自正上方分别执行腕部 `vision_localize_3d(camera_id="wrist")`。
4. **腕部 D405 3D 精测 + 一次 `plan_execute` 串联抓放**：
   - 在目标正上方调用 `camera_capture(camera="wrist")` 后，并行调用 `vision_localize_3d(camera_id="wrist", ...)` 获取毫米级 3D 抓取位姿与顶面高度（注意：若双目标分两次观测，则每次到位后立即测完当前目标）；
   - 拿到精确 3D 坐标后，用 **1 次 `plan_execute(action="submit", wait=true)`** 串联 `manipulation.grasp_rgbd`（`post_action="hold"`）与 `manipulation.place_rgbd`（`depends_on` 依赖抓取、`on_failure="abort"`、`post_action="home"` 默认自动回待机位并轻闭空爪）；
   - 传感器后置核验通过后直接汇报（**免冗余腕部复拍**；如用户明确要求视觉验收，直接调用 `camera_capture(camera="global")` 全景确认，无需再动臂）。

### 场景 A：仅装配腕部深度相机（无全局相机，`eye_in_hand`，例如单 RealSense D405）
由于没有全局视角且抓起木块后物体会遮挡腕部近距镜头，**必须先在空爪俯视位一次性定位木块和目标位置**，并尽量减少不必要的串行 LLM 往返：
1. **直接进入俯视位（避免在 `home`/`park` 位空拍）**：仅在**无全局相机**且当前不在俯视桌面姿态时，直接调用 `arm_control(action="look_desk", wait=true)`；**不要**在 `home`/`park` 平视状态下先调用腕部 `camera_capture`。
2. **单次看图 + 并行双定位（兼顾高精度与低延迟）**：
   - 在 `look_desk` 调用 **1 次** `camera_capture(camera="wrist", view="primary")` 查看桌面画面（在多色/相似物体场景下可大幅提升定位准确率）；
   - 看图后**同一轮并行调用两次** `vision_localize_3d`（分别为待抓物体 `surface_mode="grasp"` 与放置目标 `surface_mode="place_top"`，传入你视觉确认的 `bbox_norm` 与 `target_query`）。
3. **一次 `plan_execute` 连续执行抓取与放置（消除中途悬空等待）**：
   - 拿到两个 3D 坐标后，优先用 **1 次 `plan_execute(action="submit", wait=true)`** 将 `manipulation.grasp_rgbd`（`post_action="hold"`）与 `manipulation.place_rgbd`（`depends_on` 依赖抓取、`on_failure="abort"`、`post_action="home"` 默认收尾）串联提交，避免抓取后悬空等待大模型再发放置指令（同时降低持物滑落风险）。
   - 若仅执行单步抓取或需要分步调试，可直接分别调用 `grasp_rgbd` 与 `place_rgbd`。
4. **完成后自动回 `home` 微闭夹爪并汇报（免冗余视觉复拍）**：`grasp_rgbd` 与 `place_rgbd` 已内置独立的 `holding_object` 与 `gripper_empty` 传感器后置核验；`place_rgbd` 默认 `post_action="home"` 会在安全撤退后自动回到 `home` 待机位并将空夹爪柔和微闭至约 20%，**除非用户明确要求复查画面或某步骤失败**，否则无需再回 `look_desk` 额外拍照与二次定位。

### 场景 B：全局固定深度相机（`eye_to_hand`，例如桌面固定 D435i / D455 / Orbbec）
1. 保持机械臂在避让位（如 `home`），避免遮挡全局相机对桌面的俯视视野，**无需**调用 `look_desk`。
2. 直接通过 `vision_localize_3d(camera_id="global")` 定位木块与盒子 → `grasp_rgbd` → `place_rgbd(placement_mode="on_top")`。
3. 放置完成后如需复核，可直接调 `camera_capture(camera="global")` / `vision_inspect(camera="global")` 从全局视角确认。

### 场景 C：细长物体横抓 → 垂直插入孔位 / 竖直立放（如离心管插管架、立放笔/瓶）
当目标物体横躺在桌面上、但需要**竖直立起**插入孔位或立放在平面上时，**严禁**用 `placement_mode="inside"` 平拍到孔口，必须按以下流程触发高空 90° 翻腕重定向：
1. **空爪找齐双目标铁律（腕部相机严禁先抓管子再找管架！）**：
   - **有已标定全局相机时**：直接先用 `camera_capture(camera="global")` + `vision_localize_plane(camera="global")` 定位管架与离心管，再用 `arm_control(action="move_to_pose", target_pose=recommended_wrist_inspect_pose, wait=true)` **直接飞到管架与离心管各自正上方**空爪精测 `vision_localize_3d(camera_id="wrist")`，无需先盲目调用 `look_desk` 再摸索寻找管架；
   - **仅腕部相机且 `look_desk` 看不到管架时**（例如管架放在 `x ≈ 0.38–0.46m` 较远位置）：**必须保持空爪状态**先通过 `arm_control` 略微抬头/前移找到并定位目标空孔的 3D 坐标，再回到能看清离心管的姿态定位离心管；
   - 切忌先抓起 12 cm 细长管子（抓起后蓝盖会紧贴腕部 D405 镜头严重遮挡下方视野）再满桌找管架。
2. **看图定位（同时标注朝上端）**：
   - 在 `camera_capture` 中确定待抓物体整体框 `bbox_norm` 以及**希望朝上那一端（如离心管蓝盖）**的归一化点 `top_end_point_norm=[u_cap, v_cap]`；
   - 调用 `vision_localize_3d(target_query=..., bbox_norm=..., top_end_point_norm=[u_cap, v_cap], grasp_along_axis_ratio=0.25)`：锁定 `+Z_end` 指向盖子端并靠上 1/4 处抓握（让锥底悬垂更长，插入更深且夹爪不碰孔口）；
   - 定位目标孔位时，**完整框选目标空孔的圆形孔口外缘**（确保框中心严格落在空孔圆心，不要框到两孔之间的隔梁）。
3. **串联抓取 + 垂直插入 DAG (`plan_execute`)**：
   - 抓取步骤：`manipulation.grasp_rgbd(target_pose_base=tube.grasp_pose_base, top_end_point_norm=[u_cap, v_cap], grasp_along_axis_ratio=0.25, post_action="hold")`（优先用 `$ref` 直接透传完整 `grasp_pose_base` 字典，务必保留有向长轴）；
   - 放置步骤：`manipulation.place_rgbd(target_pose_base=hole.place_top_pose_base, placement_mode="insert_vertical", object_length_m=tube.length_m, upright_lower_overhang_m=tube.upright_lower_overhang_m, insert_depth_m=0.025, post_action="home")`（若是在桌面/盒面竖直立放，用 `placement_mode="stand_upright"`；默认 `post_action="home"` 会在水平后撤并安全上抬后自动回到 `home` 待机位并轻闭夹爪）。
   - **禁止中途拆步空转**：用户要求真实执行时，拿到双坐标后直接一次 `plan_execute` 连续执行 `grasp_rgbd → place_rgbd`，**不要**无故调用 `dry_run=true`，也**不要**抓起管子后反复 `camera_capture` / `vision_localize_3d` 定位手里的管子拖到超时。
   - `place_rgbd` 会自动：高空安全抬升 → 翻腕至水平侧握 `pitch=0°` 严格 6-DoF 对准孔心 → 笛卡尔每 2 cm 笔直分段慢速垂直插入 → 松爪 → 沿 `-X_end` **水平后撤**（防止垂直上抬勾倒管盖）。

### 场景 E：双 RGB-D 全局粗定位 + 腕部悬停精修（拓扑 5）
当系统同时装配已标定的全局 RGB-D 与腕部 RGB-D 时：
1. 保持机械臂在 `home` 避让位，直接通过 `vision_localize_3d(camera_id="global")` 无遮挡一次性定位待抓物体与放置盒子，**无需**调用 `look_desk`；
2. 提交 `grasp_rgbd(camera_id="auto", ...)` → `place_rgbd(camera_id="global", ...)`：`grasp_rgbd` 到达预抓取悬停位后会自动将全局 3D 粗坐标重投影至腕部 D405 图像并执行亚毫米级近距精修（`dual_rgbd_refined=true`），兼顾全局无遮挡视野与近距亚毫米精度。

## 推荐 DAG 编排示例 (`plan_execute`)
使用 `plan_execute(action="submit", wait=true)` 时，可通过 `save_as` 与 `$ref` 串联：
- `s2_loc_block` (`save_as: "block"`): `vision_localize_3d(target_query="红色木块")`
- `s3_loc_box` (`save_as: "box"`): `vision_localize_3d(target_query="白色盒子")`
- `s4_grasp`: `manipulation.grasp_rgbd(target_query="红色木块", target_pose_base={"$ref": "block.grasp_pose_base"})`
- `s5_place`: `manipulation.place_rgbd(target_query="白色盒子", target_pose_base={"$ref": "box.place_top_pose_base"}, placement_mode="on_top", object_height_m={"$ref": "block.height_m"}, grasp_offset_from_bottom_m={"$ref": "block.grasp_offset_from_bottom_m"})`

## 安全与异常处理红线
- 首次实机联调或用户仅要求试运行时，向 `grasp_rgbd` 与 `place_rgbd` 均传 `dry_run=true`。
- 遇到 `CALIBRATION_INVALID`（未完成对应模式手眼标定）、`GRASP_EMPTY`（空抓）或 `empty_grasp_conflict` 时，**立即停止后续放置**并如实告知用户，严禁盲目重试。

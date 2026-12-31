---
name: pick-and-place
description: 统一桌面视觉抓取、放置与 3D 叠放/插孔技能：按当前摄像头拓扑自动适配 RGB-D（单腕部/全局/全局RGB+腕部深度/双深度）、纯 RGB（全局+腕部双 RGB 或单腕部多视角主动三角测高），以及桌面命名分区与示教空间地标安全放置。
version: "1.0.0"
execution_type: knowledge
tags: [manipulation, grasp, place, pick_and_place, rgbd, rgb, stacking]
capability_group: grasp
required_tools: [manipulation.grasp_object, manipulation.place_object]
required_hardware: [arm, gripper, camera]
status: active
---

# 统一视觉抓取、放置与 3D 叠放（全摄像头拓扑自适应）

本技能统一覆盖桌面单物体抓取、取放整理、未知高度物体 3D 顶面叠放与细长物体垂直插孔/立放，在实体 B601 与 MuJoCo 仿真中透明一致，**按实测摄像头拓扑与标定状态自动选择最优路径**。

## 能力分工（感知按几何原理分离，动作按任务统一）

- **3 个只读感知定位原语**：
  - `vision_localize_rgbd`：RGB-D 深度点云 3D 定位（输出 `grasp_pose_base`、`place_top_pose_base`、高度、尺寸与细长物定向长轴）。
  - `vision_triangulate_rgb`：已标定纯 RGB 多视角射线三角测高（兼容全局+腕部双 RGB 与单腕部多位置拍照，输出真实 3D `place_top_pose_base`，`z_assumed=false`）。
  - `vision_localize_plane`：已标定单目射线-桌面平面交点粗定位（输出 `z_assumed=true` 桌面平面坐标与全局→腕部导引位姿 `recommended_wrist_inspect_pose`）。
- **2 个统一执行动作工具**：
  - `grasp_object`：`mode="auto"` 自动优先已标定 RGB-D 深度抓取，无深度相机时自动走已标定纯 RGB 多视角主动双目抓取（显式指定时可传 `mode="rgbd"` 或 `"rgb"`）。
  - `place_object`：`mode="auto"` 自动适配 RGB-D 3D 放置（含 `on_top` / `inside` / `insert_vertical` / `stand_upright`）与免深度通用放置（`target_zone` / `landmark` / 平面坐标 / 三角测高 3D 顶面坐标），默认 `post_action="home"` 自动撤退回待机位并轻闭空爪至约 20%。

## 前置摄像头拓扑决策表（先查 `robot_state.camera_topology`，杜绝盲目 `look_desk`！）

先查看上下文 `robot_state.camera_topology` 与 `task_capabilities`，**严禁在有全局摄像头时盲目先调用 `arm_control(action="look_desk")` 盯着桌面中心看**：

| 实时摄像头拓扑与能力状态 | 推荐主路径 | 是否需要 `look_desk` |
|---|---|---|
| **双 RGB-D（拓扑 5）** / **全局 RGB-D（拓扑 2、7）**（`pick_and_place_3d == available`） | 保持避让位（`home`）→ `vision_localize_rgbd(camera_id="global")` → `grasp_object`（双深度自动悬停精修）→ `place_object` | **不需要** |
| **全局 RGB + 腕部 RGB-D（拓扑 1）**（`pick_and_place_3d == available`） | `camera_capture(camera="global")` → `vision_localize_plane(camera="global")` 直飞目标正上方 → 空爪 `vision_localize_rgbd(camera_id="wrist")` → `grasp_object` → `place_object` | **不需要**（直接飞到目标上方） |
| **仅腕部 RGB-D（拓扑 6）**（`pick_and_place_3d == available`） | 空爪 `look_desk` → `camera_capture(camera="wrist")` → 同轮并行 `vision_localize_rgbd` 测齐双目标 → `plan_execute` 串联 `grasp_object` → `place_object` | **需要**（无全局视野） |
| **全局 RGB + 腕部 RGB（拓扑 3）**（`rgb_3d_triangulation == available`，无已标定深度） | 叠放：空爪 `camera_capture(camera="global")` 留底图 → `vision_localize_plane` 导引腕部 → `camera_capture(camera="wrist")` → `vision_triangulate_rgb` → `grasp_object` → `place_object` | **不需要**（全局直指目标） |
| **仅腕部 RGB（拓扑 4）**（`rgb_3d_triangulation == available`） | 叠放：空爪在 2–3 个不同腕部位姿（平移/环绕 8–15 cm）拍 `camera_capture(camera="wrist")` → `vision_triangulate_rgb(views=[...])` → `grasp_object` → `place_object` | **需要**（首帧俯视找物） |
| **放到桌面分区 / 示教地标 / 桌面空位** | 直接 `grasp_object` → `place_object(target_zone=... | landmark=... | target_pose_base=...)` | 按是否有全局相机决定 |
| **`pick_and_place_3d` 与 `rgb_3d_triangulation` 均非 `available`** | 诚实告知缺少手眼标定或测高能力，建议先标定或改放桌面分区/示教地标，**严禁先抓起卡在半空** | — |

---

## 一、单物体视觉抓取（`grasp_object`）

1. 确认夹爪为空、工作区安全；易碎、盛液或重物须先获用户确认。
2. **有全局相机时直指目标**：先 `camera_capture(camera="global")` 确认目标位置；若全局已标定（`rgb_plane_calibrated` 可用），用 `vision_localize_plane(camera="global", ...)` 获取 `recommended_wrist_inspect_pose` 并 `arm_control(action="move_to_pose", target_pose=..., wait=true)` 一步对准目标上方（若全局是已标定 RGB-D 则保持 `home` 直接 `vision_localize_rgbd` + `grasp_object`，零 `look_desk`）；仅无全局相机时才先 `look_desk`。
3. 调用 `grasp_object(target_query=..., bbox_norm=..., point_norm=..., target_pose_base=..., wait=true)`：
   - 默认 `mode="auto"` 自动选最优后端（已标定 RGB-D 优先，否则已标定纯 RGB）；用户明确指定深度或腕部 RGB 时可传 `mode="rgbd"` 或 `mode="rgb"`。
   - 默认 `post_action="hold"` 抬升后保持夹持；如需试运行或用户只要求推理，**必须传 `dry_run=true`**，试运行结束后告知用户未动作，严禁自动转为实抓。

---

## 二、已标定 RGB-D 3D 取放与细长物体垂直插孔（`pick_and_place_3d == available`）

### 1. 标准抓放流程（木块/日用品 → 盒子/容器/顶面叠放）
- **空爪定齐双目标防遮挡**：使用腕部 D405 时，务必在空爪状态下先一次性测出待抓物体（`surface_mode="grasp"`）与放置目标（`surface_mode="place_top"`）的 3D 坐标（双目标间距 ≤ 20 cm 时可移至中点正上方一次拍齐并同轮并行两次 `vision_localize_rgbd`；间距 > 20 cm 时空爪依次飞至各自正上方精测）。
- **一次 `plan_execute` 连续提交抓放 DAG**（消除抓起后悬空等待与滑落风险）：
  - `s2_loc_obj` (`save_as: "obj"`): `vision_localize_rgbd(target_query="红色木块", surface_mode="grasp")`
  - `s3_loc_box` (`save_as: "box"`): `vision_localize_rgbd(target_query="白色盒子", surface_mode="place_top")`
  - `s4_grasp`: `manipulation.grasp_object(target_query="红色木块", target_pose_base={"$ref": "obj.grasp_pose_base"}, post_action="hold", on_failure="abort")`
  - `s5_place`: `manipulation.place_object(target_query="白色盒子", target_pose_base={"$ref": "box.place_top_pose_base"}, placement_mode="on_top", object_height_m={"$ref": "obj.height_m"}, grasp_offset_from_bottom_m={"$ref": "obj.grasp_offset_from_bottom_m"}, post_action="home", on_failure="abort")`
- **双 RGB-D（拓扑 5）**：保持 `home` 避让位用 `vision_localize_rgbd(camera_id="global")` 定位，提交 `grasp_object(camera_id="auto")` → `place_object(camera_id="global")`，抓取悬停位会自动重投影至腕部 D405 执行亚毫米精修（`dual_rgbd_refined=true`）。
- **放后复核与零冗余折返**：`grasp_object` 与 `place_object` 均内置独立 `holding_object` / `gripper_empty` 传感器后置核验。
  - **有全局相机**：传 `place_object(..., post_action="home")` 先把机械臂退回待机位避让视野，再直接 `camera_capture(camera="global")` 零动臂确认结果，确认无误即收尾，**不要再起臂 `look_desk`**。
  - **仅腕部相机**：若需要视觉确认叠放效果，直接传 `place_object(..., post_action="look_desk")`（或 `"retract"`）停在上方先用腕部拍图确认，确认无误后再一次性 `arm_control(action="home", rest_gripper=true)` 折叠收尾；**严禁先 `post_action="home"` 折叠回去、又弹起 `look_desk` 拍照、再二次回 `home`**。

### 2. 细长物体横抓 → 垂直插孔 / 竖直立放（如离心管插管架、立放笔/瓶）
需要把横躺物体竖直插孔或立放时，**严禁**用 `placement_mode="inside"` 平拍到孔口，必须执行高空 90° 翻腕重定向：
1. **空爪找齐双目标**：有全局相机时先全局拍照 + `vision_localize_plane` 直飞管架与物体各自正上方空爪精测；仅腕部相机且 `look_desk` 看不到远端管架时，保持空爪抬头/前移先测空孔再测物体，切忌抓起细长管后遮挡镜头再找管架。
2. **标注朝上端 + 偏上抓握**：调用 `vision_localize_rgbd(bbox_norm=..., top_end_point_norm=[u_cap, v_cap], grasp_along_axis_ratio=0.25)` 锁定 `+Z_end` 指向盖子端并靠上 1/4 抓握；框选目标空孔时完整框选圆形孔口外缘使中心严格落在圆心。
3. **一次 `plan_execute` 串联执行**：
   - `manipulation.grasp_object(target_pose_base=tube.grasp_pose_base, top_end_point_norm=[u_cap, v_cap], grasp_along_axis_ratio=0.25, post_action="hold")`
   - `manipulation.place_object(target_pose_base=hole.place_top_pose_base, placement_mode="insert_vertical", object_length_m=tube.length_m, upright_lower_overhang_m=tube.upright_lower_overhang_m, insert_depth_m=0.025, post_action="home")`（桌面/盒面竖直立放改用 `placement_mode="stand_upright"`）。
   - 后端会自动高空抬升 → 翻腕至水平侧握 `pitch=0°` 6-DoF 对齐孔心 → 分段慢速垂直插入 → 松爪 → 沿 `-X_end` **水平后撤**（防止垂直上抬勾倒管盖）并回 `home`。

### 3. 复杂场景 6-DoF 斜抓 / 侧抓与斜面 / 斜插 / 避障侧放（仅 `grasp_place_6dof == available` 的已标定 RGB-D 拓扑）

推荐拓扑：**双 RGB-D（拓扑 5，顶配无遮挡）** 与 **腕部 RGB-D + 全局 RGB（拓扑 1，性价比首选）**（底层统一 `base_link` 点云同步兼容拓扑 2/6/7；纯 RGB 拓扑不支持复杂 6-DoF 抓放）：

- **三级快路径（简单木块零降速）**：默认 `grasp_mode="auto"` 先做 `<5ms` 垂直俯抓无碰撞快检，空旷木块直接命中短路，与常规俯抓完全同速；仅在上方有遮挡、紧贴障碍、目标面倾斜或显式指定 `grasp_mode="oblique"|"side"` 时自动升至 6-DoF 斜抓/侧抓并校验夹爪 + 腕部相机支架（`+Z_end`）全包络避障。
- **6-DoF 抓取参数**：
  - 障碍旁/隔层下/水杯侧壁抓握：`grasp_object(target_query=..., grasp_mode="side"|"oblique", approach_hint="front"|"left"|"right"|"oblique"|"side", place_target_hint=可选放点提示)`；
  - 单腕部深度遇到严重侧面盲区时，可按需开启 `enable_multiview_scan=true` 补拍 1–2 个斜视角融合局部点云；
  - 可先调用 `vision_localize_rgbd(..., estimate_6dof_grasps=true, estimate_surface_normal=true)` 预检 6-DoF 候选（`grasp_candidates_6d`）与目标表面法向/斜孔轴（`surface_frame_3d`）。
- **6-DoF 抓-放 $T_{\text{ee\_obj}}$ 自动耦合与复杂放置**：
  - `grasp_object` 成功后会自动输出 `held_object_frame`（并缓存至 `WorldStateStore`，空爪后自动清空）；在 DAG 中也可通过 `held_object_frame={"$ref": "s_grasp.held_object_frame"}` 显式透传给 `place_object`；
  - **斜抓正放 / 侧抓正放**：直接 `place_object(target_query=..., placement_mode="on_top")`，后端检测到非垂直抓握后自动通过 $T_{\text{base\_ee}}^{\text{place}} = T_{\text{base\_obj}}^{\text{place}} \cdot T_{\text{ee\_obj}}^{-1}$ 校正姿态并水平后撤；
  - **斜面贴合放置**：`place_object(..., placement_mode="align_surface", surface_normal_base=可选法向)`；
  - **倾斜笔筒/斜槽同轴插放**：`place_object(..., placement_mode="insert_along_axis", insertion_axis_base=可选斜轴, insert_depth_m=0.025)`；
  - **隔层/避障侧向放置**：`place_object(..., placement_mode="side_place")`（松爪后沿 `-X_end` 水平/斜向后撤再抬升）；
  - **显式 6-DoF 位姿放置**：`place_object(target_pose_base={x,y,z,roll,pitch,yaw}, placement_mode="pose_6dof")`。

---

## 三、已标定纯 RGB 多视角 3D 测高与顶面叠放（`rgb_3d_triangulation == available`，无已标定深度）

### 模式 C1：全局 + 腕部双 RGB 均已标定（一步大基线测高，双 RGB 首选）
**严禁先抓起物体再去测被叠放目标的高度**：
1. 空爪调用 `camera_capture(camera="global")` 记下无遮挡快照文件名 `filename`（传给 `global_image_path` 防移臂遮挡），锁定被叠放目标**顶面中心** `global_point_norm` 与整体框 `global_bbox_norm`。
2. 调用 `vision_localize_plane(camera="global", bbox_norm=..., target_query=...)` 获取 `recommended_wrist_inspect_pose`，再用 `arm_control(action="move_to_pose", target_pose=..., wait=true)` 移至目标上方。
3. 调用 `camera_capture(camera="wrist")` 找到被叠放目标**顶面中心** `wrist_point_norm`，再调用 `vision_triangulate_rgb(target_query=..., global_point_norm=..., wrist_point_norm=..., wrist_bbox_norm=..., global_image_path=全局filename, surface_mode="place_top")`，获得真实 3D 顶面坐标 `place_top_pose_base`（`z_assumed=false`）。（若待抓物体同框，可同轮并行再调一次 `surface_mode="grasp"` 测其高度 `height_above_desk_m`。）

### 模式 C2：仅单腕部 RGB 已标定 — 多位置拍照主动三角测高（拓扑 4）
利用机械臂在 **2–3 个不同空间位置**拍照，由 `camera_capture` 自动记录精确 `arm_ee_pose` 主动测高（同样**必须空爪先测高再抓**）：
1. 位姿 1：`look_desk`（或目标上方 `z ≈ 0.25~0.28 m`）调用 `camera_capture(camera="wrist", save_snapshot=true)`，记下 `img1 = filename` 与目标顶面中心 `pt1 = [u1, v1]`。
2. 位姿 2（**严禁原地纯旋转！**）：保持目标仍在画面内，用 `arm_control(action="move_to_pose", ...)` 将末端相对位姿 1 **横向或斜向平移 8–15 cm**（如 `y` 偏移 `±0.10 m` 或 `x` 偏移 `-0.08 m`），调用 `camera_capture(camera="wrist", save_snapshot=true)`，记下 `img2 = filename` 与 `pt2 = [u2, v2]`（必要时可补第 3 视角 `img3`）。
3. 调用 `vision_triangulate_rgb(views=[{"image_path": img1, "point_norm": pt1}, {"image_path": img2, "point_norm": pt2}], surface_mode="place_top")` 求解真实 3D 顶面坐标 `place_top_pose_base`（`z_assumed=false`）。

### 统一抓取与稳放（模式 C1 / C2 共用）
- 测高成功后再抓取：若待抓物体已在当前腕部画面清晰居中，直接 `grasp_object(target_query=..., point_norm=..., post_action="hold", wait=true)`（否则先移至其上方）；然后调用 `place_object(target_pose_base=place_top_pose_base, object_height_m=..., release_clearance_m=0.012, post_action="home", wait=true)`（同框时可用 1 次 `plan_execute` 串联两步）。
- **高度余量换算**：常规 2.5–3.5 cm 方块传 `object_height_m=0.04`（默认）与 `release_clearance_m=0.012` 即可柔和落稳；若待抓物体明显更高（实测高度 $H > 0.035\text{ m}$ 且 `calibrated_rgb` 在距顶面约 8 mm 处抓握），传 `object_height_m = min(0.25, max(0.04, 1.6 * H))` 防止底面压碰下层物体。

---

## 四、放到桌面命名分区、示教地标或桌面视觉空位（免深度通用放置）

- **桌面分区 / 示教地标**：完成 `grasp_object(..., post_action="hold")` 后，直接调用 `place_object(target_zone=目标分区)` 或 `place_object(landmark=地标名, skill_name=技能名)`（不依赖深度相机）。
- **桌面视觉空位**（`rgb_plane_calibrated` 可用）：用 `vision_localize_plane(camera="global"|"wrist", ...)` 获取桌面平面坐标 `target_pose_base`（`z_assumed=true`），抓起后调用 `place_object(target_pose_base=...)` 放置。

---

## 安全与能力边界红线

- **严禁绕过标定与失败保护**：所有 3D 定位与三角测高均强制要求对应手眼标定；若 `vision_triangulate_rgb` 返回 `LOCALIZATION_FAILED`（基线不足/交角过小/射线间隙过大）或 `CALIBRATION_INVALID`，调整观测位重测或提醒用户先标定，**绝不可退回用 `z_assumed=true` 平面坐标盲目叠放物体顶面**。
- **精密垂直插孔仍需深度相机**：`insert_vertical` / `stand_upright` 需要已标定 RGB-D 深度点云支持，纯 RGB 拓扑下请如实告知限制或改用示教地标。
- **禁止盲目重试**：遇到 `CALIBRATION_INVALID`、`GRASP_EMPTY`、`empty_grasp_conflict` 或传感器后置核验失败，立即中止后续放置并如实告知用户，重新观察现场后再决定下一步。

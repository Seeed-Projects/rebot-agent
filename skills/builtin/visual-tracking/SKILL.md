---
name: visual-tracking
description: 当用户要求“对着我拍、实时跟随我的脸”或“持续追踪/跟拍任意物体（如水杯、手机、玩偶等）”，以及在跟拍过程中通过语音实时调节远近、画面构图位置、目标大小或切换目标时使用。
version: "1.0.0"
execution_type: knowledge
tags: [tracking, vision, face, nanotrack, ibvs, doa, voice_adjust]
required_tools: [interaction_control, arm_control, vision_detect, track_visual_target, tracking_control]
required_hardware: [arm, wrist_rgb_camera]
status: active
---

# 人脸与任意物体实时视觉跟拍（NanoTrack + URDF IBVS）

本技能通过组合公共可复用工具（声源定位 `interaction_control`、三级融合视觉检测 `vision_detect`、光学运动学 `arm_control`、NanoTrack 视觉伺服 `track_visual_target` 及无锁在线调节 `tracking_control`），实现“面向声源 → 检测锁框 → 逆运动学实时跟拍 → 语音在线调远近与构图”的完整闭环。

---

## 一、标准启动编排步骤

在执行前先检查 `Robot State -> hardware_profile`：必须具备 `arm` 与 `camera`；`mic_array_doa` 为可选增强能力。

### 场景 A：对着我拍 / 实时跟随我的脸
1. **声源定位并抬头平视转向**：
   - 若 `World State -> latest_doa` 存在或具备 `mic_array_doa`：
     调用 `interaction_control(action="turn_to_speaker", posture="look_forward", speed_scale=0.5, wait=true)`，机械臂会一步抬起至水平平视姿态并将底座 J1 转向说话人方位角。
   - 若无声源方位角（如纯文本触发且未接麦阵）：
     调用 `arm_control(action="look_forward", speed_scale=0.5, wait=true)` 抬起平视前方。
2. **启动 NanoTrack + 100 Hz 5 轴 IBVS 实时跟拍（零延迟当帧锁框）**：
   - **优先一步到位（推荐）**：直接调用 `track_visual_target(target_query="face", anchor_uv=[0.5, 0.5], keep_scale=true, speed_scale=0.45, duration_sec=120)`（省略 `bbox`）。技能会在同一实时画面中调用离线 YuNet 完成人脸检测并当帧初始化 NanoTrack 模板与 HSV 外观特征，彻底避免两步工具调用之间的 1–3 秒画面错位。
   - 若当前视角返回 `OBJECT_NOT_FOUND`（未检测到人脸）：可左右小幅旋转底座巡视一次（`arm_control(action="move_joints", joint_index=1, delta_deg=20, wait=true)` 或 `-20`）再重试；若仍未找到，礼貌提示用户站入镜头视野。
   - 若需先看画面确认多个目标再选框，也可先调 `vision_detect(query="face", detector="auto")`，再将 `best_match.bbox_norm` 连同 `target_query="face"` 一并传入 `track_visual_target`（后端会自动对齐/刷新同帧模板）。
   - 该工具为后台持久服务，调用后立即返回 `status="running"` 与 `task_id`，内部以「独立视觉推理线程 + 100 Hz IBVS 伺服线程」持续跟随。
   - 简明回复用户已锁定并开始跟拍，告知可随时语音微调远近/画面位置或说“停止”。

### 场景 B：跟随/追踪任意物体（水杯、手机、猫、魔方等）
1. **视角准备**：若当前处于折叠位（`park`），按目标位置调用 `arm_control(action="look_forward", wait=true)`（平视手持物/前方物体）或 `arm_control(action="look_desk", wait=true)`（俯视桌面物体）。
2. **启动跟拍或先检测消歧**：
   - 单一常见 COCO 物体（如水杯、瓶子、手机、书、猫、玩偶等）：可直接调用 `track_visual_target(target_query="水杯", keep_scale=true, speed_scale=0.45)` 当帧检测锁框并启动；若画面中可能有多个同名物体需确认，先调 `vision_detect(query="水杯", detector="auto")` 选出目标后再将 `bbox` 与 `target_query` 一并传入。
   - 开放词表或带属性区分物体（如“左边红色的水杯”、“绿色魔方”、“桌面黑色遥控器”）：先调 `vision_detect(query=用户描述, detector="auto", return_image=true)` 通过 VLM 定框，再把 `bbox` 与 `target_query` 传入 `track_visual_target`（系统会自动复用 `vision_detect` 的原始同帧图像提取纯净模板与 HSV 特征）。
   - 若检测到多个同名候选目标且无法区分，简要描述位置（左/中/右）向用户确认，或默认取画面最居中/显著的目标并告知用户。

---

## 二、追踪过程中的语音实时调节（关键！）

当上下文 `Robot State -> tracking.active == true` 时，**严禁调用 `arm_control` 抢占 `ARM_MOTION` 锁**，必须统一调用无锁冲突控制工具 **`tracking_control`** 实时生效：

| 用户语音/自然语言意图 | 推荐调用 | 底层效果说明 |
|---|---|---|
| 「离我也太远了，过来一些」 / 「往前 5 厘米」 | `tracking_control(action="adjust", forward_m=0.05)` | 沿当前镜头光轴平滑前进 5 cm（期间持续锁住人脸），到位后自动重锚定参考框高 `h_ref_norm`，绝不倒退回弹 |
| 「再靠近 10 厘米」 | `tracking_control(action="adjust", forward_m=0.10)` | 按用户指定厘米数换算为米（上限 ±0.20 m） |
| 「太近了，退后一点」 | `tracking_control(action="adjust", forward_m=-0.05)` | 沿镜头光轴平滑后退 5 cm 并重新锁距 |
| 「拍大一点 / 放大一点」 | `tracking_control(action="adjust", scale_factor=1.20)` | 增大期望目标框高度 20%，IBVS 自动前探拉近 |
| 「拍小一点 / 拍全一点」 | `tracking_control(action="adjust", scale_factor=0.80)` | 缩小期望目标框高度 20%，IBVS 自动退后拉远 |
| 「把我放画面左边一点」 | `tracking_control(action="adjust", delta_u=-0.10)` | 目标水平锚点左移 10%（`u_ref` 限幅 `[0.15, 0.85]`） |
| 「把我放画面右边一点」 | `tracking_control(action="adjust", delta_u=0.10)` | 目标水平锚点右移 10% |
| 「镜头抬高一点 / 把脸放画面下方」 | `tracking_control(action="adjust", delta_v=0.10)` | 垂直锚点微调（`delta_v < 0` 放画面上方，`delta_v > 0` 放画面下方） |
| 「放回正中间 / 居中」 | `tracking_control(action="adjust", reset_framing=true)` | 构图锚点恢复 `(0.5, 0.5)` |
| 「不要前后动了，只左右上下跟着」 | `tracking_control(action="adjust", distance_keeping=false)` | 关闭前后轴跟距，仅保留偏航/俯仰云台跟随 |
| 「跟得慢一点 / 快一点」 | `tracking_control(action="adjust", speed_scale=0.20 或 0.55)` | 实时调节伺服速度安全倍率 |
| 「别跟脸了，改追那个水杯」 | `tracking_control(action="retarget", target_query="水杯")` | 不停机在线检测并热切换追踪目标 |
| 「先暂停一下」 / 「继续跟着」 | `tracking_control(action="pause")` / `tracking_control(action="resume")` | 平滑指数减速锁位 / 零速软起步恢复 |
| 「停止跟拍 / 别跟了 / 不用拍了」 | `tracking_control(action="stop")` | 触发停稳确认取消并释放运动资源锁 |

> **若当前未在追踪（`tracking.active == false`）**：用户说“前进 5 厘米 / 靠近一点 / 镜头对准某物体”时，直接调用公共光学运动学工具 `arm_control(action="move_camera_relative", forward_m=0.05)` 或 `arm_control(action="aim_camera", target_bbox=...)`。

---

## 三、安全与诚实边界

1. **安全状态优先**：若 `safety.state` 为 `FAULT_STOP` / `ESTOP_LATCHED` / `RECOVERY_REQUIRED`，禁止启动追踪，告知用户需先现场人工排查复位。
2. **标称外参诚实说明**：若未做 ChArUco 手眼标定，IBVS 会自动采用 B601-DM/RS 标称腕部外参（`geometry_source="nominal_urdf"`）正常完成跟拍，但不可借此宣称已完成精确桌面 3D 抓取标定。
3. **护栏与丢失播报**：若调节远近时触及机械臂圆柱工作空间或桌面防撞高度护栏，如实告知用户已到安全极限位置；目标被遮挡离开画面时系统会自动减速原地等待并在画面内全局 Re-ID 重捕获，超时后如实回报丢失。

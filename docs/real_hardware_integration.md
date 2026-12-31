# 真实机械臂接入与独立安全验证指南（Seeed Studio reBot Arm B601）

> [!CAUTION]
> **强制安全边界**：模拟环境（`MockRobotAdapter`）测试全部通过**仅验证软件框架逻辑与状态机正确性，绝不代表真实机械臂已满足物理实时性与人身安全要求**。在未完成下述 Layer-1 硬件核验前，框架默认禁止向真实硬件下发任何运动指令（`simulation_only_unless_layer1_verified: true`）。

## 1. B601 双型号参数核对

| 参数 | B601-DM（达妙电机） | B601-RS（灵足电机） | 配置模板 |
|---|---|---|---|
| 供电与通信 | DC 24V / USB-to-CAN (`/dev/ttyACM0`) | DC 48V / SocketCAN (`can0`) + MotorBridge | `hardware_b601_dm.yaml` / `hardware_b601_rs.yaml` |
| 自由度 | 6-DOF 臂 + 1-DOF 夹爪 | 6-DOF 臂 + 1-DOF 夹爪 | 均一致 |
| 标称负载 | 1.5 kg（不含夹爪，建议 70% 臂展） | 2.5 kg（按实装夹爪与姿态降额） | `arm_limits.rated_payload_kg` |
| 重复定位精度 | ±0.2 mm | ±0.1 mm | `arm_limits.repeatability_mm` |

## 2. 两种真机接入路径

### 路径 A：直接对接官方 Python SDK 子仓库（推荐，PC 与 RK3588 均适用，已完成阶段 1 集成）
1. 初始化子仓库并安装硬件依赖（Pinocchio 运动学 + MotorBridge 达妙电机桥）：
   ```bash
   git submodule update --init --recursive
   uv sync --extra dev --extra hardware
   ```
   子仓库位于 `third_party/reBotArm_control_py`，`ReBotB601Adapter` 会自动加载 `rebotarm_dm.yaml` 与真实 DM URDF（`ReBot_Arm_DM.urdf`，含 `joint2/joint3 ∈ [-3.14, 0.0]` 限位）。
2. 先执行 **纯只读遥测检查**（**不使能电机、零力矩**，验证 `/dev/ttyACM0` 串口权限、6 轴+夹爪反馈、Pinocchio FK、USB 摄像头与 ReSpeaker 麦阵 DoA）：
   ```bash
   uv run python scripts/b601_dm_bringup_check.py --read-only
   ```
3. 在空旷桌面、物理 24V 急停触手可及的前提下，运行 **低速安全冒烟测试**（默认 `<= 0.35 rad/s`，退出或 Ctrl+C 自动平滑折叠回停靠位后才下电）：
   ```bash
   uv run python scripts/b601_dm_bringup_check.py --motion-smoke
   ```
4. 完成下方第 4 节 Layer-1 安全核验清单后，将 `configs/hardware_b601_dm.yaml` 中 `layer1_safety_record.verified` 改为 `true`，即可启动阶段 1 语音控制：
   ```bash
   uv run rebot-agent serve --config configs/hardware_b601_dm.yaml
   # 或纯命令行 + 语音通道
   uv run rebot-agent run --config configs/hardware_b601_dm.yaml --with-voice
   ```

### PC + B601-DM 统一配置与 Web 动态摄像头拓扑切换

B601-DM 实机统一使用单个配置文件 **`configs/hardware_b601_dm.yaml`**（MuJoCo 仿真统一使用 **`configs/sim_mujoco_b601_dm.yaml`**），**无需为不同摄像头组合维护多套 YAML 文件**：

```bash
# 可选：若使用 RealSense 深度相机，先安装可选依赖
# uv sync --extra hardware --extra realsense
# 可选：下载本地 FastSAM 分割模型提升不规则物体中心与朝向估计精度
uv run python scripts/sync_vision_models.py --download-fastsam

# 启动统一的 B601-DM 实机服务
uv run rebot-agent serve --config configs/hardware_b601_dm.yaml
```

启动后打开 Web 控制台 **「设备硬件」** 页面，直接一键切换摄像头拓扑预设（自动热刷新 MCP 工具列表、抓取后端并持久化至 `data/hardware_profile_custom.yaml`；全部 9 种摄像头组合的优缺点、能力矩阵与 3D 测高原理详见 [docs/camera_topologies.md](./camera_topologies.md)）：
- **纯 RGB 拓扑（单腕部 RGB / 全局 + 腕部双 RGB）**：完成对应 ChArUco 手眼标定后，`grasp_object` 自动启用 `calibrated_rgb` 多视角几何抓取，配合 `vision_triangulate_rgb` + `place_object` 完成 3D 顶面叠放；
- **RGB-D 深度拓扑（腕部 RealSense D405 / 全局固定 D435i·D455·Orbbec / 腕部 D405 + 全局 RGB / 双 RGB-D）**：切换后自动热启用 `grasp.rgbd`（`vision_localize_rgbd` → `grasp_object` → `place_object`），自动适配 D405 0.06–0.60 m 深度范围与单管线无争用读取；
- **手眼标定与安全红线**：所有 3D 定位与抓取拓扑均严格要求先在 Web **「相机标定」** 页完成对应 `eye_in_hand` / `eye_to_hand` ChArUco 标定（实机默认 `allow_nominal_extrinsics: false`，仅 MuJoCo 仿真 `configs/sim_mujoco_b601_dm.yaml` 默认开启 `allow_nominal_extrinsics: true`）；实机运动前必须按本文件第 4 节逐项完成安全核验，`layer1_safety_record.verified=false` 时禁止实机运动；首次联调优先传 `dry_run=true`。

### 路径 B：可选 ROS 2 桥接（需要 MoveIt 2 / RViz 时）
1. 部署官方 `Seeed-Projects/reBotArmController_ROS2`（Ubuntu 22.04 Humble 或 Ubuntu 24.04 Jazzy）。
2. 在 `src/rebot_agent/hardware/ros2_bridge.py` 中接入 `/joint_states`、`/rebotarm/arm_status`、`FollowJointTrajectory`、`GripperCommand`、`MoveToPose`。

## 2.5 B601-DM 混合控模式、拖动示教、自由拖拽与夹爪实时力控

`ReBotB601Adapter` 针对 B601-DM（达妙 4340P + 4310 电机）内置以下真机物理控制特性（详见 `configs/hardware_b601_dm.yaml`）：

1. **默认 `POS_VEL` 正常运动 + 停靠位门禁原子切 `MIT + Pinocchio g(q)`**：
   - 常规自主运动（`home` / `park` / `move_joints` / `move_pose` / 技能回放）默认运行在达妙电机内部 `POS_VEL` 闭环，定位精准且无静态下垂；
   - 进入拖动示教（`teach_skill`）或自由拖拽（`drag_mode`）前，系统强制先将机械臂平滑折叠回停靠位 `park([0,0,0,0,0,0])` 并二次核验到位，再在独立总线锁保护下逐个失能 `joint1..joint6`（不动夹爪 `0x07`）→ 写入 `MIT` 模式 → 强制重使能并校验 `status_code != 0` → 启动 200Hz Pinocchio 重力补偿；退出时先在 MIT 下原地锁稳并折叠回 `park`，再原子切回使能态 `POS_VEL`，全程杜绝半空掉臂。
2. **不限时自由拖拽与重物负载补偿（`drag_mode`）**：
   - 独立于示教录制，无超时时间限制且不记录 25Hz/2Hz 轨迹帧；
   - 支持手动指定 `payload_kg`（`0..1.20 kg`，保守 90% 防上飘系数）或原地 0.5s 静止无传感自动称重（`weigh_payload` / `auto_weigh=true`，85% 防上飘）；带重物进入时默认保持夹爪锁定防掉落，开爪/松爪/退出/急停自动将负载补偿平滑归零防上飘。
3. **200Hz MIT 夹爪实时力控与温升保护（`0x07` DM-J4310）**：
   - 支持三档力控预设：`soft`（`0.40 Nm`，纸杯/易碎物）、`normal`（`0.90 Nm`，默认日常物体）、`firm`（`1.80 Nm`，满水杯/较重物体），并由 `MotionGuard` 硬上限拦截（`<= 2.20 Nm`）；
   - 控制环从第 0ms 起实时执行速度斜坡与 MIT 位置前导限幅，结合实测绕组/MOS 温度在 `58°C → 68°C` 线性降额至 `0.50 Nm` 并在无人看守夹持 45s 后自动兜底降额，兼顾大行程（如 `-4.5 rad`）可靠开合与防过热掉总线。

## 3. 传感器与手眼标定接入

1. **双目 / RGB-D 相机内参、双目外参与手眼标定**：打开 Web 控制台 **「相机标定」** 页面，选择实际连接的 USB 双目摄像头（单口并排 `usb_sbs` 或双设备 `usb_dual`），设置标定板规格与自动拍摄张数，按五步向导依次完成 **机械臂自动多角度稳定采集 → 单目内参 → 双目标定 → 手眼标定（Eye-in-Hand / Eye-to-Hand） → 测试验证与保存**。保存后自动写入 `data/calibrations/active_calibration.json` 并立即同步至 `WorldStateStore`；每次相机移动或重新安装后必须重新标定。
2. **低成本避障传感器**（ToF / 超声 / 红外）：在硬件适配层 `read_obstacles()` 中输出带单调时间戳的 `ObstacleInfo`，确保刷新频率不低于 20Hz。
3. **深度抓取插件契约验收**：接入团队自研深度抓取插件前，使用真实输入输出样例运行 `validate_grasp_plugin_contract(..., from_real_plugin_samples=True)` 核验单位（`m`）、坐标系（`base_link`）、标定版本、错误码与取消语义。

## 4. 真机启用前强制安全核验清单（Layer-1 + Layer-2）

在空旷桌面、低速（`speed_scale <= 0.25`）且人员处于安全距离外逐项实测并记录结果，全部通过后方可将配置中的 `layer1_safety_record.verified` 改为 `true`：

- [ ] **物理急停测试**：在机械臂低速运动时按下独立硬件急停开关，验证驱动器断电/STO 行为、记录实际停止时间（ms）、停止距离（mm）及夹爪持物跌落风险。
- [ ] **主机失联 / CAN 断线测试**：拔掉 USB-CAN 或终止主进程，确认底层驱动在看门狗超时后安全停机而不失控飞车。
- [ ] **桌面工作空间与禁区核验**：单步测试桌面下限 `z_min`、显示器禁区 `monitor_screen` 与用户胸前缓冲区 `user_torso_buffer`，确认 `MotionGuard` 100% 拦截越界目标。
- [ ] **停稳确认实测**：在 `arm.move_pose` 运动中途发送取消指令，验证 `wait_until_settled` 准确等待实机关节速度归零并保持，且停稳前绝不下发第二条运动指令。
- [ ] **障碍物停机实测**：手持泡沫挡板先后进入预警区（`0.30m`）和停机区（`0.15m`），确认限速与 `FAULT_STOP` 抢占生效，且移除障碍物后不会自动恢复运动，必须人工复位。
- [ ] **分平台性能建档**：分别在 PC 真机与 RK3588 真机采集 `scripts/run_benchmarks.py` 对应 10 项指标并记录实测值。

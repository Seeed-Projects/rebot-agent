# 已知限制与后续演进计划

## 1. 当前版本已知限制（v0.3.0）

| 领域 | 当前状态与限制 | 备注 |
|---|---|---|
| **真实硬件驱动与 Layer-1 认证** | `ReBotB601Adapter` 已完成 Seeed `reBotArm_control_py`（USB-to-CAN MotorBridge + Pinocchio URDF + 默认 `POS_VEL` / 停靠位切 `MIT+g(q)` + 200Hz 夹爪力控与温升降额 + 重物拖拽称重）联调集成；`Ros2RobotAdapter` 保持接口就绪 | 仿真/单元测试通过绝不替代单台实机 Layer-1 物理安全核验（串联 24V 急停/STO、实测制动距离与分平台压测），未核验前需严格遵守 `real_hardware_integration.md` 清单 |
| **示教泛化边界（L1/L2 vs L3）** | 已实现 L1 轨迹录制回放 + L2 免标定前景视觉锚点眼在手上对准 + RDP/Minimum-Jerk 优化、局部单段重教与版本回滚；尚未集成 L3 端到端模仿学习策略（如 ACT / Diffusion Policy） | 对高形变/柔性物体或大视角 6-DoF 杂乱堆叠操作，需演进至阶段 D 的多轨迹模仿学习策略 |
| **外部深度抓取插件契约** | 已提供 `grasp_plugin.py` 契约校验框架与 Mock 验证，真实抓取插件 I/O 样例待接入 | 接入后将契约状态从 `PENDING_VERIFICATION` 升级为 `VERIFIED_WITH_SAMPLES` |
| **运动学与碰撞几何** | `MotionGuard` 当前使用工作空间 AABB 包围盒、禁区、球形最大臂展、关节角限位及碰撞/夹爪力矩阈值；尚未接入 Pinocchio + FCL 全连杆三维自碰撞/环境网格碰撞检测 | 复杂障碍环境建议对接 `reBotArm_control_py` 内置 Pinocchio + FCL |
| **本地语音引擎** | 默认内置本地 ONNX `SileroVadProvider`（Silero VAD v6）、`openWakeWord` ONNX 唤醒词、`EnergyVadProvider`、`MockSttProvider`、`MockTtsProvider` 及 OpenAI Compatible / 火山豆包远程语音接口；原生本地 Whisper/Sherpa-ONNX 推理进程作为独立可选服务接入 | 推荐使用本地 HTTP 兼容封装（如 faster-whisper-server / sherpa-onnx-http），保持主进程轻量 |
| **认证与权限** | Web 管理控制台面向局域网/本地单机调试，暂未内置多用户 RBAC 登录鉴权 | 暴露至公网或多人共享网络前应增加反向代理鉴权或 JWT 中间件 |

## 2. 后续优化路线图

1. **阶段 A（全平台 Layer-1 核验与性能建档）**：完成 PC 与 RK3588 真机串联急停/STO 实测、`scripts/run_benchmarks.py` 10 项真机指标建档及 B601-RS 实机联调。
2. **阶段 B（本地多模态与语音深化）**：在 RK3588 + 算力棒上部署 RKLLM + Sherpa-ONNX 本地全链路语音与 YOLO-World/VLM 本地视觉感知，实现零网络延迟桌面交互。
3. **阶段 C（三维碰撞安全增强）**：引入 Pinocchio + FCL 连续轨迹自碰撞检查与实时速度场势能避障，对接深度相机 / ToF 避障传感器。
4. **阶段 D（L3 端到端模仿学习与技能生态）**：在现有 L1/L2 示教数据管线上扩展多演示采集、ACT / Diffusion Policy 轻量策略微调与推理接入，以及技能商店可视化编排。

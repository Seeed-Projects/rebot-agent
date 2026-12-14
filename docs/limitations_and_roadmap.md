# 已知限制与后续演进计划

## 1. 当前版本已知限制（v0.1.0）

| 领域 | 当前状态与限制 | 备注 |
|---|---|---|
| **真实硬件驱动** | `ReBotB601Adapter` 与 `Ros2RobotAdapter` 已定义完整接口与 Layer-1 安全阻断门禁，但尚未绑定实机 CAN/MotorBridge 驱动实例 | 当前主机未连接真实 B601 机械臂，所有硬件相关指标在验收报告中严格标为 `PENDING_VERIFICATION` |
| **外部深度抓取插件契约** | 已提供 `grasp_plugin.py` 契约校验框架与 Mock 验证，真实抓取插件 I/O 样例待接入 | 接入后将契约状态从 `PENDING_VERIFICATION` 升级为 `VERIFIED_WITH_SAMPLES` |
| **运动学与碰撞几何** | `MotionGuard` 当前使用工作空间 AABB 包围盒、禁区、球形最大臂展及关节角限位；尚未接入 Pinocchio + FCL 全连杆三维自碰撞/环境网格碰撞检测 | 实机部署时建议对接 `reBotArm_control_py` 内置 Pinocchio + FCL |
| **本地语音引擎** | 默认内置本地 ONNX `SileroVadProvider`（Silero VAD v6）、轻量 `EnergyVadProvider`、`MockSttProvider`、`MockTtsProvider` 及 OpenAI Compatible / 火山豆包远程语音接口；原生本地 Whisper/Sherpa-ONNX 推理进程作为独立可选服务接入 | 推荐使用本地 HTTP 兼容封装（如 faster-whisper-server / sherpa-onnx-http），保持主进程轻量 |
| **认证与权限** | Web 管理控制台面向局域网/本地单机调试，暂未内置多用户 RBAC 登录鉴权 | 暴露至公网或多人共享网络前应增加反向代理鉴权或 JWT 中间件 |

## 2. 后续优化路线图

1. **阶段 A（真机首台联调）**：对接 Seeed `reBotArm_control_py`（DM/RS）、Intel RealSense / Orbbec RGB-D 相机及 ToF 避障传感器，完成 Layer-1 硬件核验与真机性能基线建档。
2. **阶段 B（本地多模态与语音深化）**：在 RK3588 + 算力棒上部署 RKLLM + Sherpa-ONNX 本地全链路语音与 YOLO-World/VLM 本地视觉感知，实现零网络延迟桌面交互。
3. **阶段 C（三维轨迹与力控安全增强）**：引入 Pinocchio + FCL 连续轨迹自碰撞检查、实时速度场势能避障与夹爪力反馈柔顺抓取。
4. **阶段 D（技能生态与记忆持久化）**：支持用户个人桌面整理偏好长期记忆、可视化拖拽编排技能插件市场以及定时/自动化桌面助手任务。

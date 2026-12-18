---
name: visual-grasp
description: 使用腕部相机定位目标并闭环抓取，抬升后核验夹持状态。
version: "0.1.0"
execution_type: knowledge
tags: [manipulation, grasp]
required_tools: [pick_object]
required_hardware: [arm, gripper, camera]
status: active
---

# 腕部视觉抓取

- 仅在已启用实机视觉抓取的设备上使用。确认夹爪为空、工作区安全。易碎、盛液或重物须先确认。
- 调用 `pick_object` 时，可用 `target_query` 描述物体，如“白色水杯”。也可在裁剪、旋转后的腕部画面中指定 `bbox_norm`（左上角和右下角）或 `point_norm`（物体内部一点），坐标均归一化到 0～1。
- 首次联调设 `dry_run: true`，只运行跟踪和推理。试运行成功不代表已经夹住物体。
- `post_action` 默认 `hold`，抬升后保持。指定 `obs` 或 `home` 会保持夹持并移动至观察位或待机位。
- 等待任务结束和传感器核验。遇到 `GRASP_EMPTY`、目标丢失或核验失败，立即告知用户，重新观察并确认现场状态，严禁盲目重试。

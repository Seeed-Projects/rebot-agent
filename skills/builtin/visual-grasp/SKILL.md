---
name: visual-grasp
description: 用腕部 RGB 图像抓起或夹取单个目标并保持夹持，无需手眼标定。支持无运动试运行。
version: "0.2.0"
execution_type: knowledge
tags: [manipulation, grasp]
required_tools: [manipulation.pick_object]
required_hardware: [arm, gripper, camera]
status: active
---

# 腕部视觉抓取

- 仅用于实机 `manipulation.pick_object`。单独夹取可直接调用 `pick_object`，无需 `locate_object` 或 `place_object`。未提供放置工具时，不要把取放请求拆成单独抓取。
- PC + B601-DM 可用 `configs/hardware_b601_dm.yaml`。无需相机到基座的外参或额外的编码器、桌面高度文件，使用已有的 URDF、夹爪行程、关节限位及工作区。目标须在腕部画面内。
- 确认夹爪为空、工作区安全。易碎、盛液或重物须先确认。
- 调用 `pick_object` 时，可用 `target_query` 描述物体，如“白色水杯”。也可在裁剪、旋转后的腕部画面中指定 `bbox_norm`（左上角和右下角）或 `point_norm`（物体内部一点），坐标均归一化到 0～1。
- 首次联调或用户只要求试运行时，用 `pick_object(target_query="白色水杯", dry_run=true, wait=true)`，只运行跟踪和推理。试运行结束后告知用户未执行夹取，不得自动转为实抓。
- `post_action` 默认 `hold`，抬升后保持。指定 `obs` 或 `home` 会保持夹持并移动至观察位或待机位。
- 等待任务结束和传感器核验。遇到 `GRASP_EMPTY`、目标丢失或核验失败，立即告知用户，重新观察并确认现场状态，严禁盲目重试。

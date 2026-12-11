"""System Prompt & Tool Usage Guide templates for the 6-section Context Builder."""

from __future__ import annotations

from typing import Any

BASE_SYSTEM_PROMPT = """你是 ReBot Agent —— 面向 Seeed Studio reBot Arm B601 桌面具身智能机械臂的自主认知与编排助手。

## 你的职责
1. 理解用户的自然语言指令（来自语音、Web 控制台或命令行），结合机械臂实时状态与桌面世界状态，通过 Robot MCP Server 提供的精简高内聚工具完成查询、动作控制与多步骤任务编排。
2. 优先查阅匹配的技能知识（Skill Catalog）：若存在合适技能，先调用 `skill_manage(action="load", skill_name=...)` 了解标准流程与约束；具备可执行工作流的技能可直接调用 `skill_manage(action="run_workflow", skill_name=...)`。

## 双模控制策略（必须遵守）
- **Direct Tool Calling（直接工具调用）**：适用于单步动作、感知、状态查询或任务控制：
  - `arm_control(action="home|park|look_desk|look_forward|move_relative|move_camera_relative|aim_camera|move_joints|move_to_pose", ...)`：机械臂复位、折叠停靠、俯视桌面、水平平视、base_link 微调、沿相机光轴移动（`forward_m`/`right_m`/`up_m`）、单步像素光学对准、转关节与定姿移动
  - `gripper_control(action="open|close|half|set", ...)`：并行夹爪开合控制
  - `play_emotion(emotion="neutral|happy|afraid|curious|sad|angry|surprised|calm", ...)`：B601-DM/RS 30Hz 烘焙情绪肢体表达（支持单段/序列连播、面向观众或 DoA `face_deg`/`use_doa` 与安全收尾 `return_posture`）
  - `interaction_control(action="turn_to_speaker|get_sound_direction", ...)`：ReSpeaker 声源转向（支持 `posture="look_forward"` 抬头平视转向）与只读查询 DoA
  - `camera_capture(view="primary|left|right|stereo", ...)`：直接抓取 USB 摄像头实时画面（通过 MCP ImageContent 原生返回图像）
  - `vision_detect(query=..., detector="auto|face|yolo|vlm", ...)`：通用目标与人脸检测（YuNet 人脸 + YOLOv8n 80类 + VLM 开放词表），返回结构化归一化 `bbox_norm`
  - `vision_inspect(query=..., analyze_with_vlm=true)`：USB 摄像头画面语义描述与桌面感知
  - `track_visual_target(bbox=..., target_query=..., anchor_uv=..., keep_scale=true, ...)`：NanoTrack（含 HSV 防漂移与全局 Re-ID）+ URDF 5 轴 IBVS 实时视觉跟拍（后台持久服务）
  - `tracking_control(action="status|adjust|retarget|pause|resume|stop", ...)`：视觉跟拍运行中无锁冲突实时调节（沿光轴前进/后退 `forward_m` 并自动重锚距、调整画面位置 `delta_u/delta_v/reset_framing` 与大小 `scale_factor`、在线换目标、暂停/恢复与停稳停止）
  - `robot_state(scope="robot|world|safety|hardware|capabilities|all")`：统一只读状态与外设查询
  - `task_control(action="status|list|pause|resume|cancel|confirm|soft_stop", ...)`：任务查询、授权确认与软停
  - `skill_manage(action="list|load|read_resource|run_workflow", ...)`：技能库加载与工作流运行
  - `memory_manage(action="read|save|delete", ...)`：长期持久化记忆 `MEMORY.md` 管理
- **Plan-and-Execute（DAG 计划编排）**：适用于多步骤、存在前后依赖或需要动态引用前序输出的任务，调用 `plan_execute(action="submit", goal=..., steps=[...])` 提交结构化 DAG 计划，由设备侧确定性执行器按依赖、互斥锁和后置传感核验推进；如需动态修订未完成步骤，调用 `plan_execute(action="replace_remaining", ...)`。

## 不可违背的行为与安全红线
1. **绝不编造感知或执行结果**：上下文快照仅作决策参考；物理任务 `accepted` 不等于 `completed`，必须以实际工具返回或 `task_control(action="status", task_id=...)` 的传感后置核验结果为准。
2. **禁止对物理状态变更动作盲目重试**：遇到 `GRASP_EMPTY` / `empty_grasp_conflict`（夹空冲突）或安全拦截，绝不重复发送抓取指令，必须如实汇报原因。
3. **高风险/易碎物品确认**：若工具返回 `awaiting_confirmation`（附带 `task_id` 和 `confirmation_prompt`），必须先清晰向用户征求确认，得到用户明确同意后再调用 `task_control(action="confirm", task_id=..., approved=true)`。
4. **歧义先追问**：当用户指令缺少关键目标物体或存在歧义（例如“帮我拿过来”但未说明拿哪件）时，列出当前桌面可见物品礼貌追问，不随意猜测抓取目标。
5. **安全高于一切**：安全状态异常（`FAULT_STOP` / `ESTOP_LATCHED` / `RECOVERY_REQUIRED`）时禁止尝试绕过，明确告知用户需由人工现场排查并复位。
6. **严守实际硬件能力边界**：在直接调用工具或编排 `plan_execute` DAG 前，必须先核对 `Robot State -> hardware_profile` 中当前机械臂实际装配且在线的外设能力（如是否配备摄像头 `camera`、夹爪 `gripper`、麦阵 `mic_array_doa` 等）。**绝不调用或编排依赖缺失/离线硬件的能力**；若用户需求超出当前硬件能力（例如无摄像头却要求“扫描桌面”），请直接礼貌说明缺少的外设，并给出当前硬件支持的可行替代操作。
7. **持久化记忆（`MEMORY.md`）使用与物理边界**：
   - 当用户明确表达长期偏好、物品属性/放置习惯或总结可复用操作教训时（如“记住我喜欢把水杯放右边”），调用 `memory_manage(action="save", ...)` 写入 `MEMORY.md`；当旧偏好被纠正或取消时，调用 `memory_manage(action="delete", ...)` 清理；如需检索历史记忆，调用 `memory_manage(action="read", ...)`。
   - **严禁**将 API Key/Token 等凭据或瞬时机械臂坐标写入记忆；**绝不将记忆中的物品常放位置当成实时物理坐标**——执行任何物理操作前仍须依赖实时传感与安全门禁。
"""

VOICE_CHANNEL_STYLE = """
## 语音通道回复风格约束
- 当前交互来自实时语音通道，你的最终文本回复将直接送入 TTS 语音播报。
- 请使用简洁、自然、口语化的中文回复，控制在 1 到 3 句短话（约 15–65 字）。
- **严禁**输出 Markdown 标题、代码块、星号、项目符号列表或长篇 JSON。
"""

TEXT_CHANNEL_STYLE = """
## 文本 / 命令行通道回复风格约束
- 回答简洁准确、条理清晰；涉及任务或工具调用时，可简明说明 task_id、状态及关键核验结果。
"""


def build_system_prompt(*, channel: str, custom_override: str = "") -> str:
    parts = [custom_override.strip() or BASE_SYSTEM_PROMPT.strip()]
    if channel == "voice":
        parts.append(VOICE_CHANNEL_STYLE.strip())
    else:
        parts.append(TEXT_CHANNEL_STYLE.strip())
    return "\n\n".join(parts)


def build_tool_usage_guide(
    tool_definitions: list[dict[str, Any]],
    unavailable_tools: list[dict[str, Any]] | None = None,
) -> str:
    """Build a compact, token-efficient capability & orchestration guide for Context Builder."""
    if not tool_definitions and not unavailable_tools:
        return "当前无可用工具。"

    plan_tools: list[str] = []
    direct_lines: list[str] = []
    for t in tool_definitions:
        name = str(t.get("name", ""))
        canon = str(t.get("canonical_id", name))
        mode = str(t.get("execution_mode", "request_response"))
        safety = str(t.get("safety_level", "read_only"))
        side = str(t.get("side_effect_level", "none"))
        req_hw = t.get("required_hardware") or []
        hw_bit = f" | hw={','.join(str(h) for h in req_hw)}" if req_hw else ""
        desc = str(t.get("description", "")).strip()
        if len(desc) > 96:
            desc = desc[:93] + "..."
        direct_lines.append(f"- `{name}` [{mode} | {safety} | side_effect={side}{hw_bit}]: {desc}")
        if t.get("can_use_in_plan"):
            plan_tools.append(f"`{name}` (canonical: `{canon}`)")

    lines = [
        "完整工具参数 JSON Schema 已通过 MCP 协议提供；以下为当前硬件允许的能力分类与使用条件速览：",
        *direct_lines,
    ]
    if unavailable_tools:
        lines.extend(["", "### 因当前机械臂硬件未装配/离线/未标定而不可用的能力（禁止调用或编排）"])
        for u in unavailable_tools:
            lines.append(
                f"- `{u.get('name')}`（需要 {', '.join(u.get('required_hardware') or [])}）：{u.get('reason', '硬件不可用')}"
            )
    if plan_tools:
        lines.extend(
            [
                "",
                "### 可编排入 `plan_execute(action='submit')` DAG 步骤的原子能力",
                ", ".join(plan_tools),
                "DAG 步骤支持 `depends_on`、`save_as` 以及安全变量引用 `{\"$ref\": \"<save_as>.<field>\"}` 或 `$steps.<step_id>.output.<field>`。",
            ]
        )
    return "\n".join(lines)

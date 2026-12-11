---
name: b601-emotion
description: 当用户希望机械臂用拟人肢体语言表达情绪（开心、好奇、惊讶、害怕、难过、生气、平静安抚、中性待机）或面向说话人做出情绪反馈时使用。基于 B601-DM/RS 仿真校验的 30Hz 烘焙动作库，全程受 SafetySupervisor 安全门禁保护。
version: "2.0.0"
execution_type: knowledge
tags: [emotion, b601, expressive, body_language, social]
required_tools: [play_emotion]
required_hardware: [arm]
status: active
---

# B601 拟人情绪肢体表达（烘焙 30Hz 动作库）

本技能基于 Seeed reBot B601 专属烘焙动作库（自动适配 **B601-DM** 达妙版与 **B601-RS** 灵足版各自的连杆动力学与关节方向），通过 `play_emotion` 工具直接经 `SafetySupervisor.execute_guarded_motion()` 安全播放 8 种经仿真校验的拟人情绪动作。

---

## 一、支持的 8 种烘焙情绪

| `emotion` 参数 | 情绪含义 | 适用对话/交互场景 |
|---|---|---|
| `happy` | 开心愉悦 | 欢迎打招呼、任务成功庆祝、用户表扬或心情愉快 |
| `curious` | 好奇张望 | 倾听新问题、探索新物体、表达兴趣 |
| `surprised` | 惊讶一惊 | 听到意外消息、突然发现变化 |
| `calm` | 平静安抚 | 用户说累了/心情不好/焦虑，做柔和呼吸律动陪伴安抚 |
| `sad` | 难过低落 | 表达歉意、遗憾或共情低落情绪 |
| `afraid` | 害怕退缩 | 轻微受惊退缩、俏皮胆小反应 |
| `angry` | 生气不满 | 模拟轻微生气/抗议的拟人表演 |
| `neutral` | 中性直立 | 展开并保持端正面向观众的直立中性待机姿态 |

---

## 二、标准调用方式

1. **单一情绪表达**：
   - `play_emotion(emotion="happy", speed_scale=0.8, wait=true)`
2. **面向说话人表达情绪（结合 ReSpeaker 声源定位 DoA）**：
   - `play_emotion(emotion="curious", use_doa=true, wait=true)`
   - 或显式指定观众方位角（正值朝机械臂左侧，负值朝右侧，范围 `[-90, +90]` 度）：
     `play_emotion(emotion="surprised", face_deg=30, wait=true)`
3. **多段连续情绪表演**：
   - `play_emotion(emotions=["surprised", "happy"], wait=true)`（最多 6 段按顺序流畅衔接）
4. **控制结束后的收尾姿态 (`return_posture`)**：
   - `neutral`（默认）：停在直立中性位，方便立即响应下一句对话或下一个情绪。
   - `home`：回到桌面温和待机位。
   - `park`：先将底座回正至 `0°`，再安全折叠回停靠位 `[0,0,0,0,0,0]`。

---

## 三、安全边界与自动保护

1. **展开与折叠顺序保护**：若当前机械臂处于折叠停靠位，系统会先正面向前展开（DM 自动执行 J3 优先抬升净空），待直立后再转向 `face_deg`；选择 `return_posture="park"` 时会先转回正前方再折叠。
2. **持物防掉落**：若夹爪当前检测到正在夹持物体，或系统未装配夹爪外设，会自动跳过夹爪微表情开合，仅执行 6 轴臂身动作。
3. **硬件限速与温控保护**：实时遵守 `hardware` 配置中的关节安全速度上限（自动对峰值帧做速度限幅调速），并在真机运行中周期性监测电机温度（DM 57°C 告警 / 61°C 自动中止；RS 135°C 告警 / 140°C 自动中止）。
4. **随时语音打断**：播放期间随时支持说“停 / 别动”触发本地零 LLM 软停与停稳确认。
5. **物理净空提醒**：情绪动作会将腕部展开至桌面上方约 `0.35–0.80 m` 处，并可能朝向观众左右旋转至 `±90°`，执行前请确保机械臂周边净空无遮挡。

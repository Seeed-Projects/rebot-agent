"""Guarded playback skill for kinesthetically learned skills (`learned.replay` -> MCP `replay_learned_skill`).

Replays segmented `LearnedTrajectoryV1` bundles (`motion` + `gripper` + parameterized `wait`)
with full SafetySupervisor enforcement:
- Honest sim-vs-real isolation (blocks simulation recordings on real hardware by default)
- Hardware build compatibility check (DM vs RS joint-frame guard)
- Folded-posture safe transition before start pose
- Per-frame `SafetySupervisor.execute_guarded_motion()` + `stream_joint_target()`
- Real-hardware motor temperature watch & velocity-bounded pacing
- Millisecond cancellation during both trajectory streaming and dwell waits
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from rebot_agent.hardware.base import (
    MotionCommand,
    MotionCommandType,
    resolve_gripper_torque_limit_nm,
)
from rebot_agent.robot_runtime.teaching.codec import compute_replay_frame_dt, decode_trajectory_frames
from rebot_agent.robot_runtime.teaching.models import (
    AnchorAlignmentReport,
    LearnedTrajectoryV1,
    VerificationReport,
    VisualAnchorSpec,
)
from rebot_agent.skills.sdk import (
    BaseSkill,
    HardwareResource,
    SafetyLevel,
    SideEffectLevel,
    SkillContext,
    SkillErrorCode,
    SkillManifest,
    SkillResult,
)
from rebot_agent.vision.kinematics import (
    URDFKinematicChain,
    build_urdf_chain,
    effective_joint_limits_from_config,
)
from rebot_agent.vision.visual_anchor import (
    VisualAnchorAligner,
    verify_post_action_visual,
    warp_local_trajectory,
)

if TYPE_CHECKING:
    from rebot_agent.calibration.service import CalibrationService
    from rebot_agent.robot_runtime.skills.manager import SkillManager
    from rebot_agent.vision.detectors import UnifiedObjectDetector

VisionVerifier = Callable[[np.ndarray, str, np.ndarray | None], Awaitable[dict[str, Any] | None]]

logger = logging.getLogger("rebot_agent.skills.learned_replay")

_THERMAL_LIMITS_C: dict[str, tuple[float, float]] = {
    "dm": (57.0, 61.0),
    "rs": (135.0, 140.0),
}


class LearnedReplayInput(BaseModel):
    skill_name: str = Field(
        ...,
        min_length=1,
        description="已学习并保存在本地 data/skills/learned/ 中的技能名称（slug，如 'make-coffee'）。",
    )
    speed_scale: float = Field(
        default=0.65,
        ge=0.1,
        le=1.0,
        description="回放速度安全倍率（0.1~1.0，默认 0.65；实机仍严格受配置中的硬件安全速度上限约束）。",
    )
    wait_scale: float = Field(
        default=1.0,
        ge=0.1,
        le=3.0,
        description="等待段全局时长缩放倍率（默认 1.0）。",
    )
    wait_overrides: dict[str, float] = Field(
        default_factory=dict,
        description="按参数名覆盖指定等待段的时长（秒），例如 {'wait_1_sec': 12.0}。",
    )
    return_posture: Literal["keep", "home", "park"] = Field(
        default="keep",
        description="回放完成后的收尾姿态：keep（原地保持）| home（回温和待机位）| park（折叠停靠）。",
    )
    allow_cross_mode: bool = Field(
        default=False,
        description="仅当用户明确确认后，才允许将仿真录制的轨迹以低速在真机回放（默认严禁 False）。",
    )
    visual_alignment: Literal["auto", "required", "off"] = Field(
        default="auto",
        description="L2 视觉锚点对准模式：auto（仅对带锚点的抓取/交互段启用，非抓取技能走 L1）| required（强制对准）| off（纯 L1 盲放）。",
    )
    on_align_failure: Literal["abort", "fallback_l1"] | None = Field(
        default=None,
        description="视觉对准失败时的策略：abort（默认安全中止，绝不盲目下压）| fallback_l1（告警后退回 L1 原轨迹）。",
    )
    verify_after_action: Literal["auto", "proprioceptive", "vlm", "off"] = Field(
        default="auto",
        description="动作后真实传感闭环验收模式（Hard Invariant #3，失败不盲重）。",
    )
    segment_offsets: dict[str, list[float]] = Field(
        default_factory=dict,
        description="可选单次运行段级微调偏置 {segment_id: [dx_m, dy_m, dz_m]}（米制，限幅 ±0.08m）。",
    )
    grip_force: Literal["soft", "normal", "firm"] | None = Field(
        default=None,
        description="可选覆盖本轮回放夹取力度档位（soft 轻柔 / normal 标准 / firm 牢固抓重物）。",
    )
    segment_ids: list[str] | None = Field(
        default=None,
        description="可选仅回放指定的 segment_id 列表（混合工作流分片执行用，自动跳过 tool_call/landmark_move 段）。",
    )
    preserve_gripper_state: bool = Field(
        default=False,
        description="为 true 时交接期间保持前序 Tool 抓紧的夹爪状态不重置。",
    )
    handover_clearance_z_m: float | None = Field(
        default=None,
        ge=0.0,
        le=0.25,
        description="可选跨 Tool 交接时的安全净空抬升高度（米）；水平跨度较大时先垂直抬升再过渡至分片起点。",
    )


class LearnedReplayOutput(BaseModel):
    skill_name: str
    display_title: str
    recorded_mode: str
    segments_executed: int
    frames_executed: int
    gripper_actions_executed: int
    wait_sec_executed: float
    duration_sec: float
    visual_alignment_used: bool = False
    alignment_reports: list[dict[str, Any]] = Field(default_factory=list)
    verification_reports: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class LearnedTrajectoryReplaySkill(BaseSkill[LearnedReplayInput, LearnedReplayOutput]):
    """Plays kinesthetically learned skills safely through SafetySupervisor, L2 visual anchoring,
    SE(3) local trajectory warping, and closed-loop post-action verification.
    """

    input_model = LearnedReplayInput
    output_model = LearnedReplayOutput

    def __init__(
        self,
        skill_manager: SkillManager,
        *,
        calibration: CalibrationService | None = None,
        model_name: str = "B601-DM",
        detector: UnifiedObjectDetector | None = None,
        vision_verifier: VisionVerifier | None = None,
        default_hfov_deg: float = 78.0,
        allow_nominal_urdf_fallback: bool = True,
    ) -> None:
        super().__init__()
        self._skill_manager = skill_manager
        self._calibration = calibration
        self._model_name = model_name
        self._detector = detector
        self._vision_verifier = vision_verifier
        self._default_hfov_deg = float(default_hfov_deg)
        self._allow_nominal_urdf_fallback = bool(allow_nominal_urdf_fallback)

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            guidance='- `replay_learned_skill(skill_name=..., speed_scale=0.65, wait_overrides={...}, wait=true)`：安全回放通过拖动示教保存在本地 `data/skills/learned/` 的技能（可在 `plan_execute` DAG 中以 `skill_id: "learned.replay"` 与视觉/情绪/声源转向自由组合！）',
            skill_id="learned.replay",
            tool_name="replay_learned_skill",
            name="习得技能安全回放",
            description=(
                "安全回放通过人工拖动示教保存在本地 data/skills/learned/ 中的分段技能（含轨迹运动段、夹爪开合动作与可调等待段），"
                "支持调速 (speed_scale)、覆盖等待时长 (wait_overrides) 与多技能 DAG 组合编排，全程受 SafetySupervisor 门禁与温控保护。"
            ),
            version="1.0.0",
            implementation_mode="hybrid",
            category="learned",
            preconditions=["safety_ready"],
            expected_postconditions=[],
            required_resources=[HardwareResource.ARM_MOTION, HardwareResource.GRIPPER],
            required_hardware=["arm"],
            optional_hardware=["gripper"],
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.PHYSICAL_STATE_CHANGE,
            timeout_sec=240.0,
            cancellable=True,
            concurrent_allowed=False,
            tags=["learned", "teaching", "replay", "trajectory"],
        )

    async def execute(self, ctx: SkillContext, params: LearnedReplayInput) -> SkillResult:
        self._dispatch_count += 1
        self._last_status = "running"
        loop = asyncio.get_running_loop()

        worker = asyncio.create_task(asyncio.to_thread(self._replay_sync, ctx, params, loop))
        try:
            res = await asyncio.shield(worker)
            self._last_status = (
                "idle"
                if res.ok
                else ("cancelled" if res.error_code == SkillErrorCode.CANCELLED else "error")
            )
            self._last_error = "" if res.ok else res.message
            return res
        except asyncio.CancelledError:
            ctx.cancel_event.set()
            await worker
            self._last_status = "cancelled"
            raise

    @staticmethod
    def _resolve_runtime_build(ctx: SkillContext) -> Literal["dm", "rs", "sim"]:
        if ctx.robot.is_simulation:
            return "sim"
        cfg_ref = getattr(ctx.world, "_config", None)
        combined = " ".join(
            [
                str(getattr(ctx.robot, "adapter_name", "") or ""),
                str(getattr(getattr(cfg_ref, "hardware", None), "adapter", "") or ""),
                str(getattr(getattr(cfg_ref, "hardware", None), "model_name", "") or ""),
            ]
        ).lower()
        if "b601_rs" in combined or "b601-rs" in combined or combined.strip().endswith(("_rs", "-rs")):
            return "rs"
        return "dm"

    @staticmethod
    def _effective_velocity_cap(ctx: SkillContext, effective_speed_scale: float) -> float | None:
        if not ctx.robot.uses_realtime_dynamics:
            return None
        eff_fn = getattr(ctx.robot, "_effective_joint_vel", None)
        if callable(eff_fn):
            try:
                return max(0.05, float(eff_fn(effective_speed_scale)))
            except Exception:
                pass
        cfg_ref = getattr(ctx.world, "_config", None)
        arm_limits = getattr(getattr(cfg_ref, "hardware", None), "arm_limits", None)
        if arm_limits is not None:
            return max(0.05, float(arm_limits.max_joint_velocity_rad_s) * max(0.1, float(effective_speed_scale)))
        return 0.45

    @staticmethod
    def _read_max_motor_temp_c(ctx: SkillContext) -> float | None:
        if ctx.robot.is_simulation:
            return None
        try:
            diag = ctx.robot.read_motor_diagnostics()
        except Exception:
            return None
        hottest: float | None = None
        for motor in diag.get("motors") or []:
            if not isinstance(motor, dict) or not motor.get("online", True):
                continue
            for key in ("t_mos_c", "t_rotor_c"):
                val = motor.get(key)
                if isinstance(val, (int, float)) and math.isfinite(val):
                    hottest = float(val) if hottest is None else max(hottest, float(val))
        return hottest

    @staticmethod
    def _guarded_move_joints(
        ctx: SkillContext,
        joints_rad: list[float],
        *,
        speed_scale: float,
        metadata: dict[str, Any],
    ) -> tuple[bool, SkillErrorCode, str, float | None]:
        cmd = MotionCommand(
            command_type=MotionCommandType.MOVE_JOINTS,
            target_joints_rad=joints_rad,
            speed_scale=speed_scale,
            metadata=metadata,
        )
        verdict, res = ctx.safety.execute_guarded_motion(
            cmd,
            lambda spd, j=joints_rad: ctx.robot.move_joints(j, speed_scale=spd, cancel_event=ctx.cancel_event),
        )
        if not verdict.allowed:
            return False, SkillErrorCode.SAFETY_BLOCKED, verdict.reason, None
        if res is None or not res.ok:
            cancelled = bool(res and res.details.get("cancelled")) or ctx.cancel_event.is_set()
            return (
                False,
                SkillErrorCode.CANCELLED if cancelled else SkillErrorCode.HARDWARE_ERROR,
                res.message if res else "Transition motion to learned start pose failed.",
                res.first_motion_at if res else None,
            )
        return True, SkillErrorCode.OK, res.message, res.first_motion_at

    def _replay_sync(
        self,
        ctx: SkillContext,
        params: LearnedReplayInput,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> SkillResult:
        started = time.monotonic()
        warnings: list[str] = []
        alignment_reports: list[dict[str, Any]] = []
        verification_reports: list[dict[str, Any]] = []
        visual_alignment_used = False
        first_motion_at: float | None = None
        dispatched_stream = False
        segments_executed = 0
        frames_executed = 0
        gripper_actions_executed = 0
        wait_sec_executed = 0.0

        def fail(code: SkillErrorCode, message: str) -> SkillResult:
            return SkillResult(
                ok=False,
                error_code=code,
                message=message,
                started_at=started,
                finished_at=time.monotonic(),
                first_motion_at=first_motion_at,
                output={
                    "skill_name": params.skill_name,
                    "segments_executed": segments_executed,
                    "frames_executed": frames_executed,
                    "gripper_actions_executed": gripper_actions_executed,
                    "wait_sec_executed": round(wait_sec_executed, 2),
                    "visual_alignment_used": visual_alignment_used,
                    "alignment_reports": alignment_reports,
                    "verification_reports": verification_reports,
                    "warnings": warnings,
                },
            )

        try:
            # 1. Load & parse trajectory bundle
            try:
                entry, raw_traj = self._skill_manager.load_learned_trajectory(params.skill_name)
                traj = LearnedTrajectoryV1.model_validate(raw_traj)
                skill_dir = Path(entry.path)
            except (KeyError, FileNotFoundError, ValueError) as exc:
                return fail(SkillErrorCode.INVALID_PARAMS, f"无法加载习得技能 '{params.skill_name}'：{exc}")

            runtime_build = self._resolve_runtime_build(ctx)
            cfg_ref = getattr(ctx.world, "_config", None)
            teach_cfg = getattr(cfg_ref, "teaching", None)
            ws_cfg = getattr(cfg_ref, "workspace", None)

            # 2. Hard Invariant #8: Honest Simulation-vs-Hardware Isolation & DM/RS Build Match
            eff_speed = float(params.speed_scale)
            if not ctx.robot.is_simulation:
                if traj.recorded_mode == "simulation" and not params.allow_cross_mode:
                    return fail(
                        SkillErrorCode.SAFETY_BLOCKED,
                        f"技能 '{traj.skill_name}' 是在仿真模式下录制的，默认禁止直接在真实机械臂回放。"
                        "请在真实机械臂上重新拖动示教一次（或确认安全后显式授权低速试跑）。",
                    )
                if traj.recorded_mode == "simulation" and params.allow_cross_mode:
                    eff_speed = min(eff_speed, 0.35)
                    warnings.append("仿真录制轨迹在真机低速试跑，已自动限幅 speed_scale <= 0.35。")
                if traj.arm_build in ("dm", "rs") and traj.arm_build != runtime_build:
                    return fail(
                        SkillErrorCode.PRECONDITION_FAILED,
                        f"硬件构型不匹配：技能 '{traj.skill_name}' 录制于 B601-{traj.arm_build.upper()}，"
                        f"当前运行于 B601-{runtime_build.upper()}，禁止直接跨构型回放。",
                    )

            # 3. Pre-flight motor thermal guard on real hardware
            temp_warn, temp_abort = _THERMAL_LIMITS_C.get(runtime_build, (57.0, 61.0))
            if not ctx.robot.is_simulation:
                hottest0 = self._read_max_motor_temp_c(ctx)
                if hottest0 is not None and hottest0 >= temp_abort:
                    return fail(
                        SkillErrorCode.HARDWARE_ERROR,
                        f"电机温度已达 {hottest0:.1f}°C（上限 {temp_abort:.0f}°C），已拒绝启动技能回放。",
                    )

            # 4. Decode master trajectory matrix (N x (dof + 1))
            frames = decode_trajectory_frames(traj.frames_encoded)
            dof = int(traj.dof)
            if frames.shape[1] < dof:
                return fail(SkillErrorCode.INVALID_PARAMS, f"轨迹自由度不匹配：{frames.shape[1]} < {dof}。")

            is_periph_installed = getattr(ctx.robot, "is_peripheral_installed", None)
            gripper_installed = True if not callable(is_periph_installed) else bool(is_periph_installed("gripper"))
            if traj.has_gripper_actions and not gripper_installed:
                warnings.append("当前未装配夹爪外设，将跳过示教中的夹爪开合步骤。")

            # L2 Selective Alignment & Verification policies (non-grasping/off skills bypass vision cleanly!)
            anchor_map: dict[str, VisualAnchorSpec] = traj.visual_anchor_map()
            align_enabled = (
                params.visual_alignment != "off"
                and (params.visual_alignment == "required" or traj.visual_alignment_mode != "off")
                and bool(anchor_map)
                and bool(getattr(teach_cfg, "visual_alignment_enabled", True))
            )
            eff_verify_mode = (
                params.verify_after_action
                if params.verify_after_action != "auto"
                else traj.verify_mode
            )
            # Cache aligned SE(3) transforms per anchor_id for all segments owned by that anchor
            aligned_anchors: dict[str, tuple[list[float], np.ndarray, np.ndarray, URDFKinematicChain]] = {}
            cached_chain_profile: tuple[URDFKinematicChain, Any] | None = None
            pre_action_frames: dict[str, np.ndarray] = {}

            def _get_chain_and_limits() -> tuple[URDFKinematicChain, np.ndarray, np.ndarray]:
                nonlocal cached_chain_profile
                if cached_chain_profile is None:
                    cached_chain_profile = build_urdf_chain(self._model_name)
                ch, prof = cached_chain_profile
                q_lo, q_hi = effective_joint_limits_from_config(
                    ch, prof, cfg_ref, is_simulation=ctx.robot.is_simulation
                )
                return ch, q_lo, q_hi

            def _try_capture_live_bgr() -> np.ndarray | None:
                if self._calibration is None:
                    return None
                try:
                    left, _r, meta = self._calibration.camera.capture_frames()
                    src = str(meta.get("source", ""))
                    if (
                        left is not None
                        and left.size > 0
                        and meta.get("live", False)
                        and (ctx.robot.is_simulation or not src.startswith("mock_"))
                    ):
                        return left
                except Exception:
                    pass
                return None

            def _ensure_anchor_aligned(anchor: VisualAnchorSpec, seg_id: str) -> tuple[bool, SkillErrorCode, str]:
                nonlocal first_motion_at, q_prev, visual_alignment_used
                if anchor.anchor_id in aligned_anchors:
                    return True, SkillErrorCode.OK, ""
                if anchor.alignment_strategy == "disabled":
                    return True, SkillErrorCode.OK, ""

                fail_policy = params.on_align_failure or anchor.on_align_failure
                if params.visual_alignment == "required":
                    fail_policy = "abort"

                # 1. Move to recorded anchor posture first so wrist camera views the target region
                if len(anchor.ref_joints_rad) >= dof:
                    q_anc = [float(v) for v in anchor.ref_joints_rad[:dof]]
                    arm_now = ctx.observation.observe_arm()
                    q_now = [float(v) for v in arm_now.joint_positions_rad[:dof]]
                    if max(abs(a - b) for a, b in zip(q_now, q_anc, strict=True)) > 0.04:
                        ok_m, ec_m, msg_m, t_mot = self._guarded_move_joints(
                            ctx,
                            q_anc,
                            speed_scale=min(0.55, max(0.25, eff_speed)),
                            metadata={"phase": "l2_move_to_anchor", "anchor_id": anchor.anchor_id, "segment_id": seg_id},
                        )
                        first_motion_at = first_motion_at or t_mot
                        if not ok_m:
                            return False, ec_m, msg_m
                        q_prev = q_anc
                    if not ctx.robot.is_simulation and ctx.cancel_event.wait(0.20):
                        return False, SkillErrorCode.CANCELLED, "视觉对准前已取消。"

                # 2. Load reference anchor JPEG from skill directory
                ref_path = (skill_dir / anchor.ref_image_rel_path).resolve() if anchor.ref_image_rel_path else None
                ref_bgr = (
                    cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
                    if (ref_path is not None and skill_dir.resolve() in ref_path.parents and ref_path.is_file())
                    else None
                )
                if ref_bgr is None or ref_bgr.size == 0:
                    msg = f"锚点「{anchor.anchor_id}」缺少参考图像文件，无法执行 L2 视觉对准。"
                    rep = AnchorAlignmentReport(
                        anchor_id=anchor.anchor_id,
                        segment_id=seg_id,
                        ok=False,
                        fallback_used=(fail_policy == "fallback_l1"),
                        message=msg,
                    )
                    alignment_reports.append(rep.model_dump())
                    if fail_policy == "fallback_l1":
                        warnings.append(f"{msg} 已按策略退回 L1 轨迹。")
                        return True, SkillErrorCode.OK, ""
                    return False, SkillErrorCode.PRECONDITION_FAILED, msg

                # 3. Run foreground-isolated closed-loop IBVS alignment via SafetySupervisor
                aligner = VisualAnchorAligner(
                    calibration=self._calibration,
                    model_name=self._model_name,
                    detector=self._detector,
                    default_hfov_deg=self._default_hfov_deg,
                    allow_nominal_urdf_fallback=self._allow_nominal_urdf_fallback,
                )
                rep, q_al, T_teach, T_al, ch = aligner.align(
                    ctx,
                    anchor=anchor,
                    ref_bgr=ref_bgr,
                    segment_id=seg_id,
                    speed_scale=min(0.45, eff_speed),
                    max_iters=int(getattr(teach_cfg, "visual_align_max_iters", 18)),
                    timeout_sec=float(getattr(teach_cfg, "visual_align_timeout_sec", 8.0)),
                )
                if ctx.cancel_event.is_set():
                    alignment_reports.append(rep.model_dump())
                    return False, SkillErrorCode.CANCELLED, rep.message or "视觉对准已取消。"

                if rep.ok and T_teach is not None and T_al is not None and ch is not None:
                    alignment_reports.append(rep.model_dump())
                    aligned_anchors[anchor.anchor_id] = (q_al, T_teach, T_al, ch)
                    q_prev = list(q_al)
                    visual_alignment_used = True
                    return True, SkillErrorCode.OK, ""

                if fail_policy == "fallback_l1":
                    rep.fallback_used = True
                    alignment_reports.append(rep.model_dump())
                    warnings.append(f"视觉对准未通过（{rep.message}），已按显式降级策略退回 L1 轨迹。")
                    return True, SkillErrorCode.OK, ""

                alignment_reports.append(rep.model_dump())
                err_code = (
                    SkillErrorCode.OBJECT_NOT_FOUND
                    if ("未" in rep.message or "移走" in rep.message or "目标" in rep.message)
                    else SkillErrorCode.POSTCONDITION_FAILED
                )
                return False, err_code, rep.message

            # 5. Select target segments (supports hybrid workflow slicing) & safe transition to slice start posture
            if params.segment_ids is not None:
                wanted_ids = {str(sid).strip() for sid in params.segment_ids if str(sid).strip()}
                selected_segments = [s for s in traj.segments if s.segment_id in wanted_ids]
            else:
                selected_segments = list(traj.segments)
            # Declarative DAG segments (`tool_call`, `landmark_move`) are orchestrated by workflow.json steps
            selected_segments = [s for s in selected_segments if s.kind in ("motion", "gripper", "wait")]

            start_q_target: list[float] | None = None
            if params.segment_ids is not None:
                first_motion = next((s for s in selected_segments if s.kind == "motion"), None)
                if first_motion is not None:
                    f0 = max(0, min(int(frames.shape[0]) - 1, int(first_motion.frame_start or 0)))
                    start_q_target = [float(v) for v in frames[f0, :dof]]
            elif traj.start_joints_rad and len(traj.start_joints_rad) == dof:
                start_q_target = list(traj.start_joints_rad)

            if start_q_target is not None and len(start_q_target) == dof:
                arm_cur = ctx.observation.observe_arm()
                q_cur = [float(v) for v in arm_cur.joint_positions_rad[:dof]]
                max_err = max((abs(a - b) for a, b in zip(q_cur, start_q_target, strict=True)), default=0.0)
                if max_err > 0.03:
                    if ctx.cancel_event.is_set():
                        return fail(SkillErrorCode.CANCELLED, f"习得技能 '{traj.display_title}' 在起始过渡前已取消。")
                    # Optional guarded vertical handover clearance lift when bridging across a prior Tool step
                    if params.handover_clearance_z_m and params.handover_clearance_z_m > 0.005 and max_err > 0.20:
                        lift_z = float(arm_cur.ee_pose.z) + float(params.handover_clearance_z_m)
                        if ws_cfg is not None and getattr(ws_cfg, "safe_workspace_bounds", None) is not None:
                            z_max = float(getattr(ws_cfg.safe_workspace_bounds, "z_max", lift_z))
                            lift_z = min(lift_z, z_max - 0.01)
                        if lift_z > float(arm_cur.ee_pose.z) + 0.005:
                            lift_pose = arm_cur.ee_pose.model_copy(update={"z": round(lift_z, 4)})
                            lift_cmd = MotionCommand(
                                command_type=MotionCommandType.MOVE_POSE,
                                target_pose=lift_pose,
                                speed_scale=min(0.45, max(0.25, eff_speed)),
                                metadata={
                                    "phase": "learned_handover_clearance",
                                    "skill_name": traj.skill_name,
                                    "preserve_gripper_state": bool(params.preserve_gripper_state),
                                },
                            )
                            verdict_l, res_l = ctx.safety.execute_guarded_motion(
                                lift_cmd,
                                lambda spd, p=lift_pose: ctx.robot.move_pose(
                                    p, speed_scale=spd, cancel_event=ctx.cancel_event
                                ),
                            )
                            if verdict_l.allowed and res_l is not None and res_l.ok:
                                first_motion_at = first_motion_at or res_l.first_motion_at
                            elif ctx.cancel_event.is_set():
                                return fail(SkillErrorCode.CANCELLED, f"习得技能 '{traj.display_title}' 在交接抬升时已取消。")
                            else:
                                warnings.append("跨 Tool 交接抬升净空未适用当前姿态，已直接平滑过渡至分片起点。")

                    ok, err_code, msg, t_mot = self._guarded_move_joints(
                        ctx,
                        start_q_target,
                        speed_scale=min(0.65, max(0.30, eff_speed)),
                        metadata={
                            "phase": "learned_start_transition",
                            "skill_name": traj.skill_name,
                            "preserve_gripper_state": bool(params.preserve_gripper_state),
                        },
                    )
                    first_motion_at = first_motion_at or t_mot
                    if not ok:
                        return fail(err_code, msg)

            # 6. Execute each selected semantic segment sequentially
            fps = max(10.0, float(traj.fps))
            last_temp_check = -math.inf
            warned_temp = False
            q_prev = (
                list(start_q_target)
                if (start_q_target is not None and len(start_q_target) == dof)
                else [float(v) for v in ctx.observation.observe_arm().joint_positions_rad[:dof]]
            )

            for seg in selected_segments:
                if ctx.cancel_event.is_set():
                    return fail(SkillErrorCode.CANCELLED, f"习得技能 '{traj.display_title}' 已取消。")

                # Trigger L2 visual alignment when entering the first segment of an anchored interaction block
                if align_enabled and seg.anchor_id and seg.anchor_id in anchor_map:
                    ok_a, ec_a, msg_a = _ensure_anchor_aligned(anchor_map[seg.anchor_id], seg.segment_id)
                    if not ok_a:
                        return fail(ec_a, msg_a)

                if seg.kind == "motion":
                    f_start = max(0, int(seg.frame_start or 0))
                    f_end = min(int(frames.shape[0]), int(seg.frame_end or 0))
                    if f_end <= f_start:
                        segments_executed += 1
                        continue
                    seg_arr = frames[f_start:f_end].copy()

                    # Apply L2 SE(3) anchor warp and/or persistent/one-shot Cartesian bias with offline pre-check!
                    one_shot = params.segment_offsets.get(seg.segment_id) or [0.0, 0.0, 0.0]
                    persisted_bias = list(seg.cartesian_bias_m[:3]) + [0.0] * max(0, 3 - len(seg.cartesian_bias_m))
                    total_bias = [
                        float(np.clip(persisted_bias[i] + (float(one_shot[i]) if i < len(one_shot) else 0.0), -0.10, 0.10))
                        for i in range(3)
                    ]
                    has_bias = any(abs(v) > 1e-4 for v in total_bias) or abs(float(seg.yaw_bias_deg)) > 1e-2
                    al_state = aligned_anchors.get(seg.anchor_id) if seg.anchor_id else None

                    if al_state is not None or has_bias:
                        if al_state is not None:
                            q_al, T_teach, T_al, ch = al_state
                            _, q_lo, q_hi = _get_chain_and_limits()
                            q_seed0 = q_al if seg.segment_id == anchor_map[seg.anchor_id].target_segment_ids[0] else q_prev  # type: ignore[index]
                        else:
                            ch, q_lo, q_hi = _get_chain_and_limits()
                            T_teach = ch.ee_pose(seg_arr[0, :dof])
                            T_al = T_teach.copy()
                            q_seed0 = seg_arr[0, :dof]

                        warp_res = warp_local_trajectory(
                            seg_arr,
                            chain=ch,
                            T_anchor_teach=T_teach,
                            T_anchor_aligned=T_al,
                            q_seed_start=q_seed0,
                            cartesian_bias_m=total_bias,
                            yaw_bias_deg=float(seg.yaw_bias_deg),
                            q_min=q_lo,
                            q_max=q_hi,
                            workspace_bounds=getattr(ws_cfg, "safe_workspace_bounds", None),
                            keep_out_zones=getattr(ws_cfg, "keep_out_zones", ()),
                            enforce_workspace=ctx.robot.uses_realtime_dynamics,
                        )
                        if not warp_res.ok:
                            return fail(SkillErrorCode.SAFETY_BLOCKED, warp_res.reason)
                        seg_arr = warp_res.warped_frames
                        warnings.extend(warp_res.warnings)

                    seg_eff_speed = (
                        min(0.35 if (not ctx.robot.is_simulation and traj.recorded_mode == "simulation") else 1.0, float(seg.speed_scale_override))
                        if seg.speed_scale_override is not None
                        else eff_speed
                    )
                    nominal_dt = (1.0 / fps) / max(0.20, seg_eff_speed)

                    # Smoothly bridge small discontinuity if previous pose drifted slightly from segment start
                    q_seg0 = [float(v) for v in seg_arr[0, :dof]]
                    bridge_err = max(abs(a - b) for a, b in zip(q_prev, q_seg0, strict=True))
                    if bridge_err > 0.12:
                        ok, err_code, msg, t_mot = self._guarded_move_joints(
                            ctx,
                            q_seg0,
                            speed_scale=min(0.55, seg_eff_speed),
                            metadata={"phase": "segment_bridge", "skill_name": traj.skill_name, "segment_id": seg.segment_id},
                        )
                        first_motion_at = first_motion_at or t_mot
                        if not ok:
                            return fail(err_code, msg)
                        q_prev = q_seg0

                    for row in seg_arr:
                        if ctx.cancel_event.is_set():
                            return fail(SkillErrorCode.CANCELLED, f"习得技能 '{traj.display_title}' 在「{seg.title}」段取消。")

                        now_mono = time.monotonic()
                        if not ctx.robot.is_simulation and (now_mono - last_temp_check) >= 1.0:
                            last_temp_check = now_mono
                            hottest = self._read_max_motor_temp_c(ctx)
                            if hottest is not None:
                                if hottest >= temp_abort:
                                    return fail(
                                        SkillErrorCode.HARDWARE_ERROR,
                                        f"电机温度达到 {hottest:.1f}°C（上限 {temp_abort:.0f}°C），已中止技能回放。",
                                    )
                                if hottest >= temp_warn and not warned_temp:
                                    warned_temp = True
                                    warnings.append(f"电机温度偏高 ({hottest:.1f}°C)，请注意散热。")

                        q_rad = [float(v) for v in row[:dof]]
                        cmd = MotionCommand(
                            command_type=MotionCommandType.REPLAY_TRAJECTORY,
                            target_joints_rad=q_rad,
                            speed_scale=seg_eff_speed,
                            metadata={
                                "phase": "learned_motion",
                                "skill_name": traj.skill_name,
                                "segment_id": seg.segment_id,
                            },
                        )
                        t_frame_start = time.monotonic()
                        verdict, res = ctx.safety.execute_guarded_motion(
                            cmd,
                            lambda spd, j=q_rad: ctx.robot.stream_joint_target(
                                j,
                                speed_scale=spd,
                                cancel_event=ctx.cancel_event,
                            ),
                        )
                        if not verdict.allowed:
                            return fail(SkillErrorCode.SAFETY_BLOCKED, verdict.reason)
                        if res is None or not res.ok:
                            cancelled = bool(res and res.details.get("cancelled")) or ctx.cancel_event.is_set()
                            return fail(
                                SkillErrorCode.CANCELLED if cancelled else SkillErrorCode.HARDWARE_ERROR,
                                res.message if res else f"技能段「{seg.title}」回放失败。",
                            )

                        dispatched_stream = True
                        if first_motion_at is None:
                            first_motion_at = res.first_motion_at
                        frames_executed += 1

                        if ctx.robot.uses_realtime_dynamics:
                            eff_vlim = self._effective_velocity_cap(ctx, verdict.effective_speed_scale)
                            target_dt = compute_replay_frame_dt(
                                q_prev,
                                q_rad,
                                nominal_dt=nominal_dt,
                                max_joint_vel_rad_s=eff_vlim,
                            )
                            remaining = target_dt - (time.monotonic() - t_frame_start)
                            if remaining > 0.001 and ctx.cancel_event.wait(remaining):
                                return fail(SkillErrorCode.CANCELLED, f"习得技能 '{traj.display_title}' 已取消。")
                        q_prev = q_rad

                    # Settle briefly at the end of a motion segment before gripper/wait transition
                    if dispatched_stream:
                        ctx.robot.soft_stop()
                        dispatched_stream = False
                    segments_executed += 1

                elif seg.kind == "gripper":
                    if not gripper_installed:
                        segments_executed += 1
                        continue
                    if eff_verify_mode != "off" and seg.verify_spec and seg.verify_spec.enabled:
                        pre_img = _try_capture_live_bgr()
                        if pre_img is not None:
                            pre_action_frames[seg.segment_id] = pre_img

                    ratio = 0.5 if seg.target_open_ratio is None else max(0.0, min(1.0, float(seg.target_open_ratio)))
                    seg_force = params.grip_force or seg.grip_force or "normal"
                    seg_torque_override = None if params.grip_force is not None else seg.max_torque_nm
                    transport_cfg = ctx.robot.transport_config()
                    eff_grip_torque, _ = resolve_gripper_torque_limit_nm(
                        transport_cfg,
                        grip_force=seg_force,
                        max_torque_nm=seg_torque_override,
                        clamp_to_safe=True,
                    )
                    cmd_g = MotionCommand(
                        command_type=MotionCommandType.SET_GRIPPER,
                        gripper_open_ratio=ratio,
                        gripper_max_torque_nm=eff_grip_torque,
                        speed_scale=0.6,
                        metadata={
                            "phase": "learned_gripper",
                            "skill_name": traj.skill_name,
                            "segment_id": seg.segment_id,
                            "grip_force": seg_force,
                        },
                    )
                    verdict, g_res = ctx.safety.execute_guarded_motion(
                        cmd_g,
                        lambda _spd, r=ratio, t=eff_grip_torque: ctx.robot.set_gripper(r, max_torque_nm=t),
                    )
                    if not verdict.allowed:
                        return fail(SkillErrorCode.SAFETY_BLOCKED, verdict.reason)
                    if g_res is None or not g_res.ok:
                        return fail(
                            SkillErrorCode.HARDWARE_ERROR,
                            g_res.message if g_res else f"夹爪步骤「{seg.title}」执行失败。",
                        )
                    if first_motion_at is None:
                        first_motion_at = g_res.first_motion_at
                    gripper_actions_executed += 1
                    segments_executed += 1

                    # Hard Invariant #3: Closed-Loop Post-Action Verification (NEVER substitute SkillReceipt; NEVER blindly retry!)
                    if eff_verify_mode != "off" and seg.verify_spec is not None and seg.verify_spec.enabled:
                        if not ctx.robot.is_simulation and ctx.cancel_event.wait(0.15):
                            return fail(SkillErrorCode.CANCELLED, "动作后核验前已取消。")
                        grip_obs = ctx.observation.observe_gripper()
                        spec_v = seg.verify_spec
                        grip_checked = bool(spec_v.check_gripper_holding)
                        grip_passed = True
                        obs_notes: list[str] = []

                        if grip_checked:
                            exp_r = spec_v.expected_open_ratio
                            if grip_obs.is_holding_detected:
                                grip_passed = True
                                obs_notes.append(f"夹爪反馈已稳稳夹持（开合度 {grip_obs.open_ratio:.0%}）")
                            elif exp_r is not None and exp_r > 0.10 and grip_obs.open_ratio >= max(0.05, exp_r * 0.45):
                                grip_passed = True
                                obs_notes.append(f"夹爪开合度 {grip_obs.open_ratio:.0%} 与示教握持宽度 {exp_r:.0%} 一致")
                            else:
                                grip_passed = False
                                obs_notes.append(
                                    f"检测到疑似空抓：示教握持开合度为 {exp_r:.0%}" if exp_r is not None else "检测到疑似空抓"
                                )
                                obs_notes[-1] += f"，当前实测开合度 {grip_obs.open_ratio:.0%} 且未触发夹持阻力。"

                        # Optional lightweight visual + bounded VLM judge (strictly stationary, no blind retry)
                        vis_checked = False
                        vis_passed = True
                        vlm_checked = False
                        vlm_passed = True
                        conf_v = 1.0 if grip_passed else 0.15

                        if grip_passed and eff_verify_mode in ("auto", "vlm"):
                            live_post = _try_capture_live_bgr()
                            ref_post = None
                            if spec_v.ref_post_image_rel_path:
                                rp = (skill_dir / spec_v.ref_post_image_rel_path).resolve()
                                if skill_dir.resolve() in rp.parents and rp.is_file():
                                    ref_post = cv2.imread(str(rp), cv2.IMREAD_COLOR)
                            if live_post is not None:
                                vis_checked = True
                                _v_ok, v_conf, v_note = verify_post_action_visual(
                                    live_post,
                                    ref_post_bgr=ref_post,
                                    pre_action_bgr=pre_action_frames.get(seg.segment_id),
                                )
                                obs_notes.append(v_note)
                                conf_v = v_conf
                                if self._vision_verifier is not None and loop is not None and spec_v.verify_prompt:
                                    try:
                                        vlm_res = asyncio.run_coroutine_threadsafe(
                                            self._vision_verifier(live_post, spec_v.verify_prompt, ref_post),
                                            loop,
                                        ).result(timeout=6.0)
                                        if isinstance(vlm_res, dict) and "passed" in vlm_res:
                                            vlm_checked = True
                                            vlm_passed = bool(vlm_res.get("passed", True))
                                            conf_v = float(vlm_res.get("confidence", conf_v))
                                            if vlm_res.get("observation"):
                                                obs_notes.append(f"VLM核验：{vlm_res['observation']}")
                                    except Exception as exc:
                                        logger.debug("Post-action VLM verification skipped: %s", exc)

                        overall_ok = grip_passed and vis_passed and vlm_passed
                        v_rep = VerificationReport(
                            segment_id=seg.segment_id,
                            ok=overall_ok,
                            mode=eff_verify_mode,
                            gripper_checked=grip_checked,
                            gripper_passed=grip_passed,
                            visual_checked=vis_checked,
                            visual_passed=vis_passed,
                            vlm_checked=vlm_checked,
                            vlm_passed=vlm_passed,
                            measured_open_ratio=round(float(grip_obs.open_ratio), 3),
                            is_holding_detected=bool(grip_obs.is_holding_detected),
                            confidence=round(float(conf_v), 3),
                            observation="；".join(obs_notes),
                        )
                        verification_reports.append(v_rep.model_dump())
                        if not overall_ok:
                            ec_v = SkillErrorCode.GRASP_EMPTY if not grip_passed else SkillErrorCode.POSTCONDITION_FAILED
                            return fail(
                                ec_v,
                                f"步骤「{seg.title}」动作后传感核验未通过（已安全中止，严禁盲目重试）：{v_rep.observation}",
                            )

                elif seg.kind == "wait":
                    base_dur = float(seg.duration_sec)
                    if seg.param_name and seg.param_name in params.wait_overrides:
                        target_wait = max(0.0, float(params.wait_overrides[seg.param_name]))
                    elif seg.segment_id in params.wait_overrides:
                        target_wait = max(0.0, float(params.wait_overrides[seg.segment_id]))
                    else:
                        target_wait = max(0.0, base_dur * float(params.wait_scale))

                    # In simulation mode, cap wall-clock sleep so tests stay fast while reporting logical wait
                    sleep_dur = min(target_wait, 0.05) if ctx.robot.is_simulation else target_wait
                    if sleep_dur > 0.0:
                        deadline = time.monotonic() + sleep_dur
                        while time.monotonic() < deadline:
                            rem = min(0.05, deadline - time.monotonic())
                            if rem > 0 and ctx.cancel_event.wait(rem):
                                return fail(
                                    SkillErrorCode.CANCELLED,
                                    f"习得技能 '{traj.display_title}' 在等待段「{seg.title}」已取消。",
                                )
                    wait_sec_executed += target_wait
                    segments_executed += 1

            # 7. Optional return posture
            if ctx.cancel_event.is_set():
                return fail(SkillErrorCode.CANCELLED, f"习得技能 '{traj.display_title}' 在收尾阶段已取消。")

            if params.return_posture == "home":
                cmd_home = MotionCommand(
                    command_type=MotionCommandType.HOME,
                    speed_scale=min(0.6, eff_speed),
                    metadata={"phase": "learned_return_home", "skill_name": traj.skill_name},
                )
                verdict, res = ctx.safety.execute_guarded_motion(
                    cmd_home,
                    lambda spd: ctx.robot.home(speed_scale=spd, cancel_event=ctx.cancel_event),
                )
                if not verdict.allowed:
                    return fail(SkillErrorCode.SAFETY_BLOCKED, verdict.reason)
                if res is None or not res.ok:
                    return fail(SkillErrorCode.HARDWARE_ERROR, res.message if res else "回放后复位失败。")
                if not ctx.cancel_event.is_set():
                    has_g_fn = getattr(ctx.robot, "is_peripheral_installed", None)
                    if not callable(has_g_fn) or bool(has_g_fn("gripper")):
                        grip_after = ctx.robot.read_gripper_feedback()
                        if not grip_after.is_holding_detected and grip_after.open_ratio > 0.35:
                            cmd_rest = MotionCommand(
                                command_type=MotionCommandType.SET_GRIPPER,
                                gripper_open_ratio=0.20,
                                gripper_max_torque_nm=0.40,
                                metadata={"phase": "learned_home_rest_gripper", "skill_name": traj.skill_name},
                            )
                            ctx.safety.execute_guarded_motion(
                                cmd_rest,
                                lambda _spd: ctx.robot.set_gripper(0.20, max_torque_nm=0.40),
                            )
            elif params.return_posture == "park":
                cmd_park = MotionCommand(
                    command_type=MotionCommandType.PARK,
                    speed_scale=min(0.5, eff_speed),
                    metadata={"phase": "learned_return_park", "skill_name": traj.skill_name},
                )
                verdict, res = ctx.safety.execute_guarded_motion(
                    cmd_park,
                    lambda spd: ctx.robot.park(speed_scale=spd, cancel_event=ctx.cancel_event),
                )
                if not verdict.allowed:
                    return fail(SkillErrorCode.SAFETY_BLOCKED, verdict.reason)
                if res is None or not res.ok:
                    return fail(SkillErrorCode.HARDWARE_ERROR, res.message if res else "回放后折叠停靠失败。")

            finished = time.monotonic()
            out = LearnedReplayOutput(
                skill_name=traj.skill_name,
                display_title=traj.display_title,
                recorded_mode=traj.recorded_mode,
                segments_executed=segments_executed,
                frames_executed=frames_executed,
                gripper_actions_executed=gripper_actions_executed,
                wait_sec_executed=round(wait_sec_executed, 2),
                duration_sec=round(finished - started, 3),
                visual_alignment_used=visual_alignment_used,
                alignment_reports=alignment_reports,
                verification_reports=verification_reports,
                warnings=warnings,
            )
            l2_tag = "（已通过 L2 视觉锚点对准）" if visual_alignment_used else ""
            return SkillResult(
                ok=True,
                error_code=SkillErrorCode.OK,
                message=(
                    f"已完成已学习技能「{traj.display_title}」{l2_tag}（{segments_executed} 段 / {frames_executed} 帧，"
                    f"夹爪动作 {gripper_actions_executed} 次，等待 {wait_sec_executed:g}s）。"
                ),
                output=out.model_dump(),
                started_at=started,
                finished_at=finished,
                first_motion_at=first_motion_at,
            )
        except Exception as exc:
            logger.exception("Learned skill replay '%s' raised unexpected error", params.skill_name)
            return fail(SkillErrorCode.HARDWARE_ERROR, f"习得技能回放异常：{exc}")
        finally:
            if dispatched_stream:
                try:
                    ctx.robot.soft_stop()
                except Exception:
                    pass

"""Headless single-target NanoTrack tool for a wrist-mounted B601 camera."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel, Field, model_validator

from rebot_agent.calibration.service import CalibrationService
from rebot_agent.hardware.base import MotionCommand, MotionCommandType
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
from rebot_agent.world.models import Pose3D

from .servo import joint_step
from .urdf_chain import URDFKinematicChain

ASSETS = Path(__file__).with_name("assets")


class TrackInput(BaseModel):
    bbox: tuple[float, float, float, float] = Field(
        default=(0.375, 0.375, 0.625, 0.625),
        description="首帧归一化 [左,上,右,下]。省略时请用户先把目标置于画面中央四分之一区域。",
    )
    duration_sec: float = Field(default=30, gt=0, le=300, allow_inf_nan=False)
    keep_scale: bool = Field(default=True, description="调整轴向位置以保持目标初始框高。")

    @model_validator(mode="after")
    def validate_box(self):
        left, top, right, bottom = self.bbox
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("bbox must be an ordered normalized xyxy rectangle")
        return self


class TrackOutput(BaseModel):
    frames: int
    bbox_px: tuple[int, int, int, int] = Field(description="Last observed pixel rectangle (x,y,w,h)")
    confidence: float


class NanoTrackSkill(BaseSkill[TrackInput, TrackOutput]):
    input_model = TrackInput
    output_model = TrackOutput

    def __init__(self, calibration: CalibrationService, model_name: str):
        super().__init__()
        self.calibration = calibration
        self.model_name = model_name.upper()

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="tracking.nanotrack",
            name="通用目标视觉跟拍",
            description="NanoTrack 持续跟踪首帧目标，可跟拍手持物或人脸。传 bbox 或请用户先将目标置于画面中央。支持通过 task_control(action='cancel') 随时取消。",
            category="tracking",
            implementation_mode="hybrid",
            safety_level=SafetyLevel.MEDIUM_RISK,
            side_effect_level=SideEffectLevel.REVERSIBLE,
            required_resources=[HardwareResource.ARM_MOTION, HardwareResource.RGBD_CAMERA],
            required_hardware=["arm", "camera"],
            timeout_sec=315,
        )

    def _geometry(self, ctx, source, width, height):
        camera = self.calibration.camera
        if ctx.robot.is_simulation and source.startswith("mock_"):
            k = camera.MOCK_K_LEFT
            intrinsics = (
                k[0, 0] * width / 640,
                k[1, 1] * height / 480,
                k[0, 2] * width / 640,
                k[1, 2] * height / 480,
            )
            transform = camera.MOCK_T_EE_CAM
        else:
            bundle = self.calibration.active_bundle
            if (
                not bundle
                or not bundle.is_calibrated
                or bundle.is_simulation
                or bundle.calibration_version != ctx.world.calibration.version
                or bundle.source_type.value != source
                or bundle.hand_eye_mode.value != "eye_in_hand"
                or not bundle.verification
                or not bundle.verification.passed
                or not bundle.hand_eye
                or not bundle.hand_eye.passed
                or not bundle.mono_left
                or not bundle.mono_left.passed
            ):
                raise ValueError("需要当前相机已核验的眼在手上标定")
            mono = bundle.mono_left
            if (width, height) != (mono.image_width, mono.image_height):
                raise ValueError("相机分辨率与标定不符")
            intrinsics = (mono.fx, mono.fy, mono.cx, mono.cy)
            transform = np.asarray(bundle.hand_eye.transform_4x4)
        if (
            not np.isfinite(intrinsics).all()
            or min(intrinsics[:2]) <= 0
            or transform.shape != (4, 4)
            or not np.isfinite(transform).all()
        ):
            raise ValueError("无效的内参或手眼变换")
        variant = self.model_name.rsplit("-", 1)[-1]
        if variant not in ("DM", "RS"):
            raise ValueError("需要 B601-DM 或 B601-RS 运动学模型")
        chain = URDFKinematicChain(ASSETS / f"ReBot_Arm_{variant}.urdf")
        chain.T_cam_mount = transform
        return chain, intrinsics

    async def execute(self, ctx: SkillContext, params: TrackInput) -> SkillResult:
        self._dispatch_count += 1
        worker = asyncio.create_task(asyncio.to_thread(self._track, ctx, params))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            ctx.cancel_event.set()
            await worker
            raise

    def _track(self, ctx: SkillContext, params: TrackInput) -> SkillResult:
        start = time.monotonic()

        def fail(code, message):
            return SkillResult(ok=False, error_code=code, message=message, started_at=start)

        try:
            if (
                not ctx.robot.is_simulation
                and not ctx.safety.status_snapshot()["layer1_safety_record"]["verified"]
            ):
                return fail(SkillErrorCode.SAFETY_BLOCKED, "实机 Layer-1 核验未完成")
            camera = self.calibration.camera
            version = ctx.world.calibration.version
            frame, _, meta = camera.capture_frames()
            source = str(meta.get("source", ""))
            if not meta.get("live") or (source.startswith("mock_") and not ctx.robot.is_simulation):
                return fail(SkillErrorCode.HARDWARE_ERROR, "缺少可用的目标相机画面")
            if meta.get("hand_eye_mode", "eye_in_hand") != "eye_in_hand":
                return fail(SkillErrorCode.CALIBRATION_INVALID, "跟拍需要腕部相机")
            height, width = frame.shape[:2]
            try:
                chain, intrinsics = self._geometry(ctx, source, width, height)
            except ValueError as exc:
                return fail(SkillErrorCode.CALIBRATION_INVALID, str(exc))

            x1, y1, x2, y2 = np.rint(np.asarray(params.bbox) * [width, height, width, height]).astype(int)
            rect = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
            reference_height = rect[3]
            if min(rect[2:]) < 8:
                return fail(SkillErrorCode.INVALID_PARAMS, "首帧目标框太小")
            options = cv2.TrackerNano_Params()
            options.backbone = str(ASSETS / "nanotrack_backbone_sim.onnx")
            options.neckhead = str(ASSETS / "nanotrack_head_sim.onnx")
            tracker = cv2.TrackerNano_create(options)
            tracker.init(frame, rect)
            previous = time.monotonic()
            deadline = previous + params.duration_sec
            frames = 0
            while not ctx.cancel_event.is_set():
                captured = time.monotonic()
                frame, _, current = camera.capture_frames()
                if (
                    not current.get("live")
                    or any(
                        current.get(k) != meta.get(k)
                        for k in ("source", "device", "devices", "hand_eye_mode")
                    )
                    or frame.shape[:2] != (height, width)
                ):
                    return fail(SkillErrorCode.HARDWARE_ERROR, "相机读取失败或相机配置已改变")
                ok, rect = tracker.update(frame)
                confidence = float(tracker.getTrackingScore())
                x, y, w, h = rect
                if (
                    not ok
                    or not np.isfinite(confidence)
                    or confidence < 0.60
                    or min(w, h) <= 0
                    or min(x, y) < 0
                    or x + w > width
                    or y + h > height
                ):
                    return fail(SkillErrorCode.OBJECT_NOT_FOUND, "跟踪目标丢失")
                frames += 1
                now = time.monotonic()
                if now - captured > 0.6:
                    return fail(SkillErrorCode.HARDWARE_ERROR, "跟踪画面已过期")
                if now >= deadline:
                    return SkillResult(
                        ok=True,
                        output=TrackOutput(frames=frames, bbox_px=rect, confidence=confidence).model_dump(),
                        started_at=start,
                    )
                arm = ctx.observation.observe_arm()
                if now - arm.sampled_at > 0.6 or time.monotonic() - captured > 0.6:
                    return fail(SkillErrorCode.HARDWARE_ERROR, "相机或关节反馈过期")
                q = np.asarray(arm.joint_positions_rad, dtype=float)
                if q.shape != (6,) or not np.isfinite(q).all():
                    return fail(SkillErrorCode.HARDWARE_ERROR, "无效的关节反馈")
                target = joint_step(
                    chain, q, rect, reference_height, intrinsics, now - previous, params.keep_scale
                )
                previous = now
                if ctx.cancel_event.is_set():
                    break
                if not np.isfinite(target).all():
                    return fail(SkillErrorCode.HARDWARE_ERROR, "无效的关节反馈或伺服解")
                if np.max(np.abs(target - q)) > 1e-5:
                    xyz = chain.mount_link_pose(target)[:3, 3]
                    if ctx.robot.is_simulation:
                        # MockRobotAdapter maintains independent Cartesian and joint state.
                        measured = np.array([arm.ee_pose.x, arm.ee_pose.y, arm.ee_pose.z])
                        xyz = measured + (xyz - chain.mount_link_pose(q)[:3, 3])
                    pose = Pose3D(x=xyz[0], y=xyz[1], z=xyz[2], calibration_version=version)
                    cmd = MotionCommand(
                        command_type=MotionCommandType.MOVE_JOINTS,
                        target_pose=pose,
                        target_joints_rad=target.tolist(),
                        speed_scale=0.2,
                        requires_calibration_check=True,
                    )
                    verdict, result = ctx.safety.execute_guarded_motion(
                        cmd,
                        lambda speed, joints=target: ctx.robot.move_joints(
                            joints.tolist(), speed_scale=speed, cancel_event=ctx.cancel_event
                        ),
                    )
                    if not verdict.allowed:
                        return fail(SkillErrorCode.SAFETY_BLOCKED, verdict.reason)
                    if not result or not result.ok:
                        if ctx.cancel_event.is_set():
                            break
                        return fail(SkillErrorCode.HARDWARE_ERROR, result.message if result else "运动失败")
                ctx.cancel_event.wait(0.02)
            return fail(SkillErrorCode.CANCELLED, "已取消跟拍")
        except (cv2.error, RuntimeError, OSError, ValueError, AttributeError) as exc:
            return fail(SkillErrorCode.HARDWARE_ERROR, f"NanoTrack: {exc}")

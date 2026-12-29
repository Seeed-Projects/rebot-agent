"""Read-only calibrated RGB multi-view 3D triangulation MCP Tool (`vision_triangulate_rgb`).

Computes metric 3D `base_link` coordinates `(x, y, z)` and real surface height (`z_assumed=False`)
without a depth sensor, supporting ALL calibrated RGB camera setups transparently:
1. Dual calibrated RGB (`wrist_rgb_plus_global_rgb`):
   - Global fixed RGB (`eye_to_hand`) + Wrist RGB (`eye_in_hand`, at live arm pose).
   - Fast single-move workflow with large (~40–50 cm) baseline.
2. Single calibrated wrist RGB (`wrist_rgb_only`, or dual-RGB with only wrist calibrated):
   - Multi-pose active triangulation (`views=[{image_path, point_norm}, ...]`) using 2 or more
     calibrated wrist snapshots taken from different arm positions (shifted/orbited ~8–15 cm),
     reading each snapshot's recorded `arm_ee_pose` automatically from `camera_capture`.
3. Hybrid N-view (`views=[global + wrist_pose1 + wrist_pose2, ...]`):
   - Least-squares multi-view triangulation across any mix of calibrated cameras.

Honesty & Calibration Invariant:
- EVERY view MUST come from a validly calibrated camera (`calib.valid == True` and matching `hand_eye_mode`).
- Fails closed on uncalibrated cameras, missing recorded `ee_pose` for historical `eye_in_hand` images,
  zero/short baseline (< 3 cm), shallow convergence, or mismatched rays.
"""

from __future__ import annotations

import asyncio
import base64
import time
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from rebot_agent.robot_runtime.services.captures import (
    _load_capture_frame,
    _save_snapshot_jpeg,
    get_capture_metadata,
    resolve_captures_dir,
)
from rebot_agent.robot_runtime.tools.models import (
    ToolCallResult,
    ToolExecutionMode,
    ToolMediaAttachment,
    ToolSpec,
)
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.skills.sdk import HardwareResource, SafetyLevel, SideEffectLevel
from rebot_agent.vision.detectors import match_coco_classes
from rebot_agent.world.models import ArmState, Pose3D

from .geometry import (
    CalibratedViewObservation,
    draw_multiview_triangulation_preview,
    resolve_view_uv_norm,
    triangulate_multiview_rgb_point,
)

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


class TriangulateViewPrompt(BaseModel):
    """One calibrated camera observation for multi-view / single-wrist multi-pose triangulation."""

    image_path: str | None = Field(
        default=None,
        description=(
            "camera_capture 保存的快照文件名（如 'cam_20261229_112001_a1b2c3.jpg'）；"
            "系统会自动关联该帧拍摄时的摄像头 ID 与机械臂末端位姿 ee_pose。若留空则实时读取当前 camera 画面与实时机械臂位姿。"
        ),
    )
    camera: str | None = Field(
        default=None,
        description="可选相机别名或 ID（'wrist' | 'global' | camera_id）；传入 image_path 时默认自动继承拍摄记录的相机。",
    )
    point_norm: list[float] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="该视角画面中目标点（测叠放顶面时请点顶面中心）的归一化坐标 [u, v]（0~1）。",
    )
    bbox_norm: list[float] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description="可选该视角画面中目标边界框 [x1, y1, x2, y2]（0~1）。",
    )
    ee_pose: dict[str, float] | None = Field(
        default=None,
        description="可选显式指定拍摄该腕部快照时的机械臂末端位姿 {x, y, z, roll, pitch, yaw}（米/弧度）；通过 camera_capture 拍摄的快照通常已自动记录，无需手动填。",
    )


class VisionTriangulateRgbInput(BaseModel):
    target_query: str | None = Field(
        default=None,
        description="目标语义描述（如 '绿色木块顶面'、'红色木块'、'白色盒子顶面'），用于日志标注或单目标兜底检测。",
    )
    views: list[TriangulateViewPrompt] | None = Field(
        default=None,
        min_length=2,
        max_length=8,
        description=(
            "多视角观测列表（>= 2 个不同位姿/相机视角）："
            "单腕部 RGB 拓扑（无全局相机）时，在 2 个不同腕部位姿（平移/环绕 8–15cm）各调用 camera_capture(camera='wrist')，"
            "然后传 views=[{image_path: 图1, point_norm: [u1,v1]}, {image_path: 图2, point_norm: [u2,v2]}] 即可主动三角测高；"
            "也支持混合传入全局快照与多个腕部快照做多视角最小二乘精测。"
        ),
    )
    global_point_norm: list[float] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="[双相机快捷模式] 全局相机画面中目标点（测叠放顶面请点顶面中心）的归一化坐标 [u, v]（0~1）。",
    )
    global_bbox_norm: list[float] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description="[双相机快捷模式] 可选全局相机画面中目标边界框 [x1, y1, x2, y2]（0~1）。",
    )
    wrist_point_norm: list[float] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="[双相机快捷模式] 当前机械臂姿态下腕部相机画面中同一目标点（顶面中心）的归一化坐标 [u, v]（0~1）。",
    )
    wrist_bbox_norm: list[float] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description="[双相机快捷模式] 可选腕部相机画面中目标边界框 [x1, y1, x2, y2]（0~1），同时估算目标平面尺寸。",
    )
    global_image_path: str | None = Field(
        default=None,
        description="[双相机快捷模式] 可选移臂前无遮挡时保存的全局快照文件名（来自 camera_capture(camera='global') 的 filename）。",
    )
    surface_mode: Literal["auto", "place_top", "grasp"] = Field(
        default="auto",
        description="语义用途标注：place_top（测被叠放目标的顶面 3D 高度）| grasp（测待抓目标高度）| auto。",
    )
    global_camera: str = Field(
        default="global",
        description="[双相机快捷模式] 已标定全局相机别名或 ID（默认 'global'）。",
    )
    wrist_camera: str = Field(
        default="wrist",
        description="[双相机快捷模式] 已标定腕部相机别名或 ID（默认 'wrist'）。",
    )
    desk_z_m: float = Field(
        default=0.0,
        ge=-0.05,
        le=0.25,
        description="桌面基准平面高度（米，默认 0.0），仅用于计算 height_above_desk_m 与合理性检验。",
    )
    max_ray_gap_m: float = Field(
        default=0.035,
        ge=0.005,
        le=0.08,
        description="多视角射线允许的最大空间偏差（米，默认 0.035m）；超出则判定各视角未对准同一目标并拒绝输出。",
    )
    min_convergence_deg: float = Field(
        default=6.0,
        ge=2.0,
        le=30.0,
        description="多视角射线最小交角（度，默认 6.0°）；交角过小则拒绝输出。",
    )
    save_annotated: bool = Field(
        default=True,
        description="是否保存双视角极线与 3D 重投影诊断图到 captures 目录。",
    )
    return_image: bool = Field(
        default=False,
        description="是否通过 MCP ImageContent 返回双视角诊断图。",
    )


def _resolve_camera_intrinsics(
    calib: Any,
    pkt: Any | None,
    src: Any,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    k_mat: np.ndarray | None = None
    dist = getattr(pkt, "dist_coeffs", None) if pkt is not None else None
    if getattr(calib, "intrinsics_k", None) is not None:
        k_mat = np.asarray(calib.intrinsics_k, dtype=np.float64).reshape(3, 3)
    elif pkt is not None and getattr(pkt, "intrinsics_k", None) is not None:
        k_mat = np.asarray(pkt.intrinsics_k, dtype=np.float64).reshape(3, 3)
    else:
        intr = src.get_intrinsics()
        if intr is not None:
            k_mat = intr.to_matrix_3x3()
            dist = np.asarray(intr.dist_coeffs or [0.0] * 5, dtype=np.float64)
    if dist is None:
        intr = src.get_intrinsics()
        if intr is not None and intr.dist_coeffs:
            dist = np.asarray(intr.dist_coeffs, dtype=np.float64)
    return k_mat, dist


def _arm_state_from_pose_dict(pose_dict: dict[str, Any]) -> ArmState:
    return ArmState(
        ee_pose=Pose3D(
            x=float(pose_dict["x"]),
            y=float(pose_dict["y"]),
            z=float(pose_dict["z"]),
            roll=float(pose_dict.get("roll", 0.0)),
            pitch=float(pose_dict.get("pitch", 0.0)),
            yaw=float(pose_dict.get("yaw", 0.0)),
            frame_id=str(pose_dict.get("frame_id") or "base_link"),
            unit=str(pose_dict.get("unit") or "m"),
        )
    )


async def _fallback_detect_bbox(
    rt: RobotRuntime,
    frame_bgr: np.ndarray | None,
    label: str,
) -> list[float] | None:
    if frame_bgr is None or not label:
        return None
    det_res = await rt.object_detector.detect_async(frame_bgr, query=label)
    match = det_res.best_match if det_res is not None else None
    if match is not None and getattr(det_res, "detector_used", "") == "yolo":
        classes = match_coco_classes(label)
        matches = [d for d in det_res.detections if d.label in classes]
        match = matches[0] if len(matches) == 1 else None
    if match is not None:
        return [float(v) for v in match.bbox_norm]
    return None


def register(rt: RobotRuntime, registry: ToolRegistry) -> None:
    """Register `vision_triangulate_rgb` read-only multi-view calibrated RGB 3D triangulation tool."""

    async def _build_view_observation(
        vw: TriangulateViewPrompt,
        *,
        idx: int,
        label: str,
        cameras_hub: Any,
        live_arm_state: ArmState,
    ) -> tuple[CalibratedViewObservation | None, ToolCallResult | None]:
        img_path = (vw.image_path or "").strip()
        recorded_meta: dict[str, Any] | None = None
        frame_bgr: np.ndarray | None = None
        if img_path:
            loaded, _, err_msg = await asyncio.to_thread(_load_capture_frame, rt, img_path)
            if loaded is None:
                return None, ToolCallResult(
                    ok=False, status="rejected", error_code="INVALID_PARAMS", message=err_msg
                )
            frame_bgr = loaded
            recorded_meta = get_capture_metadata(rt, img_path)

        cam_selector = (
            (vw.camera or "").strip()
            or (str(recorded_meta.get("camera_id") or "").strip() if recorded_meta else "")
            or "wrist"
        )
        prefer_mount: str | None = None
        if cam_selector.lower() == "global":
            prefer_mount = "eye_to_hand"
        elif cam_selector.lower() == "wrist":
            prefer_mount = "eye_in_hand"
        elif recorded_meta and recorded_meta.get("mount_mode") in ("eye_in_hand", "eye_to_hand"):
            prefer_mount = str(recorded_meta["mount_mode"])

        src = cameras_hub.resolve_camera(
            cam_selector,
            purpose="localize_plane",
            require_depth=False,
            require_calibrated=True,
            world=rt.world,
            prefer_mount=prefer_mount,
        )
        if src is None:
            return None, ToolCallResult(
                ok=False,
                status="rejected",
                error_code="CALIBRATION_INVALID",
                message=(
                    f"视角 #{idx + 1} 相机 '{cam_selector}' 未在线或尚未完成有效手眼标定，"
                    "无法执行多视角三角测高（所有参与测高的相机均须完成手眼标定）。"
                ),
            )

        calib = rt.world.get_calibration(camera_id=src.camera_id, mount_mode=src.mount_mode)
        if not calib.valid or (calib.hand_eye_mode and calib.hand_eye_mode != src.mount_mode):
            return None, ToolCallResult(
                ok=False,
                status="rejected",
                error_code="CALIBRATION_INVALID",
                message=f"视角 #{idx + 1} 相机 '{src.camera_id}' ({src.mount_mode}) 手眼标定无效或模式不匹配。",
            )

        live_pkt = None
        if frame_bgr is None:
            live_pkt = await asyncio.to_thread(src.read_rgb, timeout_s=0.4)
            if live_pkt is None or live_pkt.rgb_bgr is None or live_pkt.rgb_bgr.size == 0:
                return None, ToolCallResult(
                    ok=False,
                    status="failed",
                    error_code="CAMERA_CAPTURE_FAILED",
                    message=src.read_sensor_health().error_message or f"无法获取相机 '{src.camera_id}' 实时画面。",
                )
            frame_bgr = live_pkt.rgb_bgr

        # Resolve exact arm pose for eye_in_hand views (fail closed if historical wrist snapshot lacks pose!)
        if vw.ee_pose is not None:
            try:
                view_arm = _arm_state_from_pose_dict(vw.ee_pose)
            except (KeyError, TypeError, ValueError):
                return None, ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="INVALID_PARAMS",
                    message=f"视角 #{idx + 1} 的 ee_pose 格式无效，需包含 x/y/z/roll/pitch/yaw。",
                )
        elif src.mount_mode == "eye_to_hand":
            view_arm = live_arm_state
        elif img_path:
            rec_pose = recorded_meta.get("arm_ee_pose") if recorded_meta else None
            if not isinstance(rec_pose, dict):
                return None, ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="INVALID_PARAMS",
                    message=(
                        f"视角 #{idx + 1} 腕部快照 '{img_path}' 缺少拍摄时的机械臂位姿记录；"
                        "请先通过 camera_capture(camera='wrist', save_snapshot=true) 拍摄快照，或显式传入 ee_pose。"
                    ),
                )
            view_arm = _arm_state_from_pose_dict(rec_pose)
        else:
            view_arm = live_arm_state

        k_mat, dist = _resolve_camera_intrinsics(calib, live_pkt, src)
        if k_mat is None:
            return None, ToolCallResult(
                ok=False,
                status="rejected",
                error_code="CALIBRATION_INVALID",
                message=f"视角 #{idx + 1} 相机 '{src.camera_id}' 缺少内参矩阵 K，请先完成单目内参标定。",
            )

        pt = [float(v) for v in vw.point_norm] if vw.point_norm is not None else None
        bbox = [float(v) for v in vw.bbox_norm] if vw.bbox_norm is not None else None
        if pt is None and bbox is None and label:
            bbox = await _fallback_detect_bbox(rt, frame_bgr, label)
        if pt is None and bbox is None:
            return None, ToolCallResult(
                ok=False,
                status="failed",
                error_code="OBJECT_NOT_FOUND",
                message=f"视角 #{idx + 1}（{src.camera_id}）未提供 point_norm/bbox_norm，且未能自动检测到「{label or '目标'}」。",
            )

        u_norm, v_norm, src_tag = resolve_view_uv_norm(point_norm=pt, bbox_norm=bbox)
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        return (
            CalibratedViewObservation(
                camera_id=src.camera_id,
                mount_mode=src.mount_mode,
                u_norm=u_norm,
                v_norm=v_norm,
                width=w,
                height=h,
                intrinsics_k=k_mat,
                dist_coeffs=dist,
                calibration=calib,
                arm_state=view_arm,
                bbox_norm=bbox,
                frame_bgr=frame_bgr,
                source_tag=src_tag,
            ),
            None,
        )

    async def _vision_triangulate_rgb(args: dict[str, Any], _caller: Any) -> ToolCallResult:
        params = VisionTriangulateRgbInput.model_validate(args)
        label = (params.target_query or "").strip()

        cameras_hub = getattr(rt, "cameras", None)
        if cameras_hub is None:
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="HARDWARE_UNAVAILABLE",
                message="多相机管理器未初始化。",
            )

        live_arm_state = await asyncio.to_thread(rt.robot.read_arm_state)
        observations: list[CalibratedViewObservation] = []

        if params.views is not None:
            for idx, vw in enumerate(params.views):
                obs, err = await _build_view_observation(
                    vw,
                    idx=idx,
                    label=label,
                    cameras_hub=cameras_hub,
                    live_arm_state=live_arm_state,
                )
                if err is not None:
                    return err
                assert obs is not None
                observations.append(obs)
        else:
            # Dual-camera shortcut mode (Global eye_to_hand + Wrist eye_in_hand)
            has_global_prompt = params.global_point_norm is not None or params.global_bbox_norm is not None
            has_wrist_prompt = params.wrist_point_norm is not None or params.wrist_bbox_norm is not None
            if not (has_global_prompt or label) or not (has_wrist_prompt or label):
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="INVALID_PARAMS",
                    message=(
                        "vision_triangulate_rgb 支持两种调用方式："
                        "1) 全局+腕部双相机模式：同时传 global_point_norm 与 wrist_point_norm；"
                        "2) 单腕部多视角模式（无全局相机）：在不同腕部位姿拍摄 2 张以上快照后传 views=[{image_path, point_norm}, ...]。"
                    ),
                )

            dual_prompts = [
                TriangulateViewPrompt(
                    image_path=params.global_image_path,
                    camera=params.global_camera,
                    point_norm=params.global_point_norm,
                    bbox_norm=params.global_bbox_norm,
                ),
                TriangulateViewPrompt(
                    image_path=None,
                    camera=params.wrist_camera,
                    point_norm=params.wrist_point_norm,
                    bbox_norm=params.wrist_bbox_norm,
                ),
            ]
            for idx, vw in enumerate(dual_prompts):
                obs, err = await _build_view_observation(
                    vw,
                    idx=idx,
                    label=label,
                    cameras_hub=cameras_hub,
                    live_arm_state=live_arm_state,
                )
                if err is not None:
                    if idx == 0 and err.error_code == "CALIBRATION_INVALID":
                        err.message += "（若当前仅装配已标定腕部 RGB，请改用 views 参数传入 2 个不同腕部位姿拍摄的快照进行单腕部多视角三角测高。）"
                    return err
                assert obs is not None
                observations.append(obs)

            if observations[0].mount_mode != "eye_to_hand" or observations[1].mount_mode != "eye_in_hand":
                return ToolCallResult(
                    ok=False,
                    status="rejected",
                    error_code="CALIBRATION_INVALID",
                    message=(
                        "双相机快捷模式需要全局相机（eye_to_hand）与腕部相机（eye_in_hand）各一台均已标定；"
                        "若仅装配腕部相机，请改用 views 参数传入 2 个不同腕部位姿的快照。"
                    ),
                )

        try:
            tri, t_list = triangulate_multiview_rgb_point(
                observations,
                label=label,
                desk_z_m=float(params.desk_z_m),
                max_ray_gap_m=float(params.max_ray_gap_m),
                min_convergence_deg=float(params.min_convergence_deg),
                workspace_bounds=rt.config.workspace.safe_workspace_bounds,
            )
        except ValueError as exc:
            return ToolCallResult(
                ok=False,
                status="failed",
                error_code="LOCALIZATION_FAILED",
                message=str(exc),
            )

        saved_path: str | None = None
        filename: str | None = None
        preview_url: str | None = None
        media: list[ToolMediaAttachment] = []
        if params.save_annotated or params.return_image:
            vis = await asyncio.to_thread(draw_multiview_triangulation_preview, observations, t_list, tri)
            ok_enc, buf = await asyncio.to_thread(
                cv2.imencode, ".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 84]
            )
            if ok_enc:
                jpeg_bytes = buf.tobytes()
                if params.save_annotated:
                    captures_dir = resolve_captures_dir(rt)
                    p_obj, filename = await asyncio.to_thread(_save_snapshot_jpeg, captures_dir, jpeg_bytes)
                    saved_path = str(p_obj)
                    preview_url = f"/api/v1/hardware/camera/captures/{filename}"
                if params.return_image:
                    media.append(
                        ToolMediaAttachment(
                            mime_type="image/jpeg",
                            data_base64=base64.b64encode(jpeg_bytes).decode("ascii"),
                            label="vision_triangulate_rgb_preview",
                        )
                    )

        payload = tri.model_dump()
        payload.update(
            {
                "surface_mode": params.surface_mode,
                "captured_at": round(time.time(), 3),
                "saved_path": saved_path,
                "filename": filename,
                "preview_url": preview_url,
            }
        )
        px, py, pz = tri.point_base_m
        mode_cn = {
            "dual_camera": "双 RGB（全局+腕部）",
            "wrist_multiview": f"单腕部 RGB {tri.num_views} 视角主动",
            "hybrid_multiview": f"混合 {tri.num_views} 视角",
        }[tri.triangulation_mode]
        tip = ""
        if params.surface_mode == "place_top" and any(obs.source_tag != "explicit_point" for obs in observations):
            tip = "（提示：测叠放顶面时建议在各视角中直接点选目标顶面中心 point_norm 以获得最高 Z 精度）"
        return ToolCallResult(
            ok=True,
            status="success",
            error_code="OK",
            message=(
                f"已通过{mode_cn}三角测量（{', '.join(tri.camera_ids)}）"
                f"定位「{tri.label or '目标'}」真实 3D base_link 坐标 ({px:.3f}, {py:.3f}, {pz:.3f})m"
                f"（距桌面高 {tri.height_above_desk_m * 100:.1f}cm，基线 {tri.baseline_m * 100:.0f}cm，"
                f"射线间隙 {tri.ray_gap_m * 1000:.1f}mm，交角 {tri.convergence_deg:.1f}°，质量 {tri.quality}，"
                f"保守误差 ±{tri.estimated_xyz_uncertainty_m * 100:.1f}cm）。{tip}"
            ),
            data=payload,
            media=media,
        )

    registry.register_native(
        ToolSpec(
            guidance=(
                '- `vision_triangulate_rgb(...)`：已标定 RGB 多视角 3D 三角测高（无需深度相机，参与测高的相机均须完成手眼标定），'
                '支持两种模式：① 双 RGB（全局+腕部均标定）传 `global_point_norm` + `wrist_point_norm` (+ `global_image_path`)；'
                '② 单腕部 RGB（腕部标定）在不同机械臂位姿（平移/环绕 8–15cm）拍 2 张以上 `camera_capture(camera="wrist")` 后传 `views=[{image_path, point_norm}, ...]`。'
                '输出真实 3D 顶面坐标 `place_top_pose_base`（`z_assumed=false`），可直接传给 `place_at_target` 完成未知高度顶面叠放'
            ),
            workflow_allowed=True,
            name="vision_triangulate_rgb",
            canonical_id="runtime.vision_triangulate_rgb",
            title="已标定 RGB 多视角 3D 三角测高定位",
            description=(
                "使用已完成手眼标定的 RGB 相机进行双视角/多视角射线三角测量，无需深度相机即可求解目标在 base_link 下的真实 3D 坐标与高度（z_assumed=false），"
                "输出可直接传给 place_at_target 的 place_top_pose_base，并执行基线、交角与射线间隙自检。"
                "同时兼容：1) 全局 RGB + 腕部 RGB 双标定（传 global_point_norm + wrist_point_norm）；"
                "2) 仅腕部 RGB 已标定（在 2 个以上不同机械臂位姿拍照后传 views 列表主动三角测高）。"
            ),
            category="vision",
            execution_mode=ToolExecutionMode.REQUEST_RESPONSE,
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
            required_resources=[HardwareResource.RGBD_CAMERA],
            required_hardware=["rgb_camera", "eye_in_hand_calibrated"],
            timeout_sec=15.0,
            tags=["vision", "rgb", "triangulation", "3d", "localize"],
        ),
        _vision_triangulate_rgb,
        input_model=VisionTriangulateRgbInput,
    )

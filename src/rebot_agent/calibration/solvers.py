"""Real OpenCV ChArUco solvers for monocular intrinsics, stereo extrinsics/rectification,
hand-eye calibration (eye-in-hand & eye-to-hand), and quantitative verification.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rebot_agent.calibration.camera import (
    euler_rpy_to_matrix,
    invert_transform_4x4,
    make_transform_4x4,
    matrix_to_euler_rpy,
)
from rebot_agent.calibration.charuco import (
    create_charuco_board,
    create_charuco_detector,
    detect_charuco_board,
    match_charuco_object_image_points,
    match_stereo_charuco_points,
)
from rebot_agent.calibration.models import (
    ArucoDictionaryName,
    CalibrationBundle,
    CalibrationSession,
    CalibrationVerificationReport,
    CameraMode,
    HandEyeCalibrationResult,
    HandEyeMode,
    MonoIntrinsicsResult,
    StereoCalibrationResult,
)

_HAND_EYE_METHODS: dict[str, int] = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def _rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    rel = rot_a.T @ rot_b
    cos_val = max(-1.0, min(1.0, (float(np.trace(rel)) - 1.0) / 2.0))
    return math.degrees(math.acos(cos_val))


def _mean_rotation_so3(rotations: list[np.ndarray]) -> np.ndarray:
    """Compute chordal L2 mean rotation on SO(3) via SVD projection (order-invariant)."""
    if not rotations:
        return np.eye(3, dtype=np.float64)
    rot_sum = np.sum(np.stack(rotations, axis=0), axis=0)
    u, _, vt = np.linalg.svd(rot_sum)
    r_mean = u @ vt
    if float(np.linalg.det(r_mean)) < 0.0:
        u[:, -1] *= -1.0
        r_mean = u @ vt
    return r_mean


def _diagnose_aruco_mismatch(session: CalibrationSession, session_dir: Path) -> str:
    """When ChArUco detection yields too few frames, probe common ArUco dicts to pinpoint config mismatch."""
    probe_dicts = [
        ArucoDictionaryName.DICT_4X4_50,
        ArucoDictionaryName.DICT_4X4_100,
        ArucoDictionaryName.DICT_5X5_100,
        ArucoDictionaryName.DICT_6X6_100,
        ArucoDictionaryName.DICT_7X7_100,
    ]
    sample_imgs: list[np.ndarray] = []
    for smp in session.samples[:4]:
        if not smp.left_image_file:
            continue
        p = session_dir / smp.left_image_file
        if p.exists():
            im = cv2.imread(str(p))
            if im is not None:
                sample_imgs.append(im)
    if not sample_imgs:
        return ""

    best_dict: ArucoDictionaryName | None = None
    best_corners = 0
    for cand in probe_dicts:
        if cand == session.aruco_dict:
            continue
        try:
            board = create_charuco_board(
                session.squares_x,
                session.squares_y,
                session.square_size_m,
                session.marker_size_m,
                cand,
            )
            detector = create_charuco_detector(board)
        except Exception:
            continue
        total_c = 0
        for im in sample_imgs:
            det = detect_charuco_board(
                im,
                squares_x=session.squares_x,
                squares_y=session.squares_y,
                square_size_m=session.square_size_m,
                marker_size_m=session.marker_size_m,
                aruco_dict=cand,
                min_corners=session.min_charuco_corners,
                board=board,
                detector=detector,
            )
            if det.valid:
                total_c += det.corners_count
        if total_c > best_corners:
            best_corners = total_c
            best_dict = cand

    if best_dict is not None and best_corners >= 8:
        return (
            f" 诊断提示：图像中的标定板实际匹配字典 {best_dict.value}（而非当前配置的 "
            f"{session.aruco_dict.value}），请在上方将 ArUco 字典改为 {best_dict.value} "
            f"并核对方格/标记物理尺寸后点击「应用 ChArUco 标定板参数」再重新标定。"
        )
    return " 请核对标定板方格数、方格/标记尺寸与 ArUco 字典是否与打印件一致，并确保画面完整清晰拍到标定板。"


def evaluate_factory_intrinsics(
    session: CalibrationSession,
    session_dir: Path,
    *,
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    dist_coeffs: list[float],
    max_reproj_error_px: float = 2.0,
) -> MonoIntrinsicsResult:
    """Wrap RealSense/depth camera factory intrinsics as MonoIntrinsicsResult and measure real PnP RMS."""
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    d_vec = np.array(dist_coeffs or [0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    board = create_charuco_board(
        session.squares_x,
        session.squares_y,
        session.square_size_m,
        session.marker_size_m,
        session.aruco_dict,
    )
    detector = create_charuco_detector(board)

    per_view: list[float] = []
    for smp in session.samples:
        if not smp.left_image_file:
            continue
        p = session_dir / smp.left_image_file
        if not p.exists():
            continue
        im = cv2.imread(str(p))
        if im is None:
            continue
        det = detect_charuco_board(
            im,
            squares_x=session.squares_x,
            squares_y=session.squares_y,
            square_size_m=session.square_size_m,
            marker_size_m=session.marker_size_m,
            aruco_dict=session.aruco_dict,
            min_corners=session.min_charuco_corners,
            board=board,
            detector=detector,
        )
        matched = match_charuco_object_image_points(board, det)
        if matched is None:
            continue
        obj_pts, img_pts = matched
        ok_pnp, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, k_mat, d_vec, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok_pnp:
            continue
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, k_mat, d_vec)
        diff = img_pts.reshape(-1, 2).astype(np.float64) - proj.reshape(-1, 2).astype(np.float64)
        per_view.append(round(float(np.sqrt(np.mean(np.sum(diff * diff, axis=1)))), 4))

    if len(per_view) < 4:
        hint = _diagnose_aruco_mismatch(session, session_dir)
        raise ValueError(
            f"出厂内参验算有效 ChArUco 样本不足（当前 {len(per_view)} 张，至少需要 4 张）。{hint}"
        )
    rms_val = round(float(np.sqrt(np.mean(np.square(per_view)))), 4)
    return MonoIntrinsicsResult(
        camera_role="factory_rgbd",
        image_width=int(width),
        image_height=int(height),
        camera_matrix=[[round(float(v), 6) for v in row] for row in k_mat],
        dist_coeffs=[round(float(v), 6) for v in d_vec.reshape(-1)],
        fx=round(float(fx), 4),
        fy=round(float(fy), 4),
        cx=round(float(cx), 4),
        cy=round(float(cy), 4),
        reprojection_error_px=rms_val,
        per_view_errors_px=per_view,
        used_samples=len(per_view),
        passed=rms_val <= max_reproj_error_px,
    )


def solve_monocular_intrinsics(
    session: CalibrationSession,
    session_dir: Path,
    *,
    camera_role: str = "left",
    max_reproj_error_px: float = 1.0,
) -> MonoIntrinsicsResult:
    """Calibrate monocular (single, left, or right) camera intrinsics from ChArUco images."""
    if camera_role == "right" and session.camera_mode == CameraMode.MONOCULAR:
        raise ValueError("当前采集会话为单目模式，不存在右目图像。")

    board = create_charuco_board(
        session.squares_x,
        session.squares_y,
        session.square_size_m,
        session.marker_size_m,
        session.aruco_dict,
    )
    detector = create_charuco_detector(board)

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    img_size: tuple[int, int] | None = None

    for smp in session.samples:
        fname = smp.right_image_file if camera_role == "right" else smp.left_image_file
        if not fname:
            continue
        img_path = session_dir / fname
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        img_size = (w, h)
        det = detect_charuco_board(
            img,
            squares_x=session.squares_x,
            squares_y=session.squares_y,
            square_size_m=session.square_size_m,
            marker_size_m=session.marker_size_m,
            aruco_dict=session.aruco_dict,
            min_corners=session.min_charuco_corners,
            board=board,
            detector=detector,
        )
        matched = match_charuco_object_image_points(board, det)
        if matched is not None:
            obj_pts, img_pts = matched
            obj_points.append(obj_pts)
            img_points.append(img_pts)

    if len(obj_points) < 4 or img_size is None:
        hint = _diagnose_aruco_mismatch(session, session_dir)
        raise ValueError(
            f"{camera_role} 相机有效 ChArUco 标定图像不足（当前 {len(obj_points)} 张，至少需要 4 张非共线视角，推荐 10~20 张）。{hint}"
        )

    rms, k_mat, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None
    )

    per_view: list[float] = []
    for i in range(len(obj_points)):
        proj, _ = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i], k_mat, dist)
        diff = img_points[i].reshape(-1, 2).astype(np.float64) - proj.reshape(-1, 2).astype(np.float64)
        err = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
        per_view.append(round(err, 4))

    rms_val = round(float(rms), 4)
    return MonoIntrinsicsResult(
        camera_role=camera_role,
        image_width=img_size[0],
        image_height=img_size[1],
        camera_matrix=[[round(float(v), 6) for v in row] for row in k_mat],
        dist_coeffs=[round(float(v), 6) for v in dist.reshape(-1)],
        fx=round(float(k_mat[0, 0]), 4),
        fy=round(float(k_mat[1, 1]), 4),
        cx=round(float(k_mat[0, 2]), 4),
        cy=round(float(k_mat[1, 2]), 4),
        reprojection_error_px=rms_val,
        per_view_errors_px=per_view,
        used_samples=len(obj_points),
        passed=rms_val <= max_reproj_error_px,
    )


def solve_stereo_calibration(
    session: CalibrationSession,
    session_dir: Path,
    mono_left: MonoIntrinsicsResult,
    mono_right: MonoIntrinsicsResult,
    *,
    max_reproj_error_px: float = 1.2,
) -> StereoCalibrationResult:
    """Calibrate binocular extrinsics (R, T, baseline) and rectification using matched ChArUco IDs."""
    if session.camera_mode == CameraMode.MONOCULAR:
        raise ValueError("当前采集会话为单目模式，无需执行双目外参标定。")

    board = create_charuco_board(
        session.squares_x,
        session.squares_y,
        session.square_size_m,
        session.marker_size_m,
        session.aruco_dict,
    )
    detector = create_charuco_detector(board)

    obj_points: list[np.ndarray] = []
    left_pts: list[np.ndarray] = []
    right_pts: list[np.ndarray] = []
    img_size = (mono_left.image_width, mono_left.image_height)

    for smp in session.samples:
        if not smp.left_image_file or not smp.right_image_file:
            continue
        lp = session_dir / smp.left_image_file
        rp = session_dir / smp.right_image_file
        if not lp.exists() or not rp.exists():
            continue
        im_l = cv2.imread(str(lp))
        im_r = cv2.imread(str(rp))
        if im_l is None or im_r is None:
            continue
        det_l = detect_charuco_board(
            im_l,
            squares_x=session.squares_x,
            squares_y=session.squares_y,
            square_size_m=session.square_size_m,
            marker_size_m=session.marker_size_m,
            aruco_dict=session.aruco_dict,
            min_corners=session.min_charuco_corners,
            board=board,
            detector=detector,
        )
        det_r = detect_charuco_board(
            im_r,
            squares_x=session.squares_x,
            squares_y=session.squares_y,
            square_size_m=session.square_size_m,
            marker_size_m=session.marker_size_m,
            aruco_dict=session.aruco_dict,
            min_corners=session.min_charuco_corners,
            board=board,
            detector=detector,
        )
        matched = match_stereo_charuco_points(
            board, det_l, det_r, min_common_corners=session.min_charuco_corners
        )
        if matched is not None:
            obj_p, pts_l, pts_r = matched
            obj_points.append(obj_p)
            left_pts.append(pts_l)
            right_pts.append(pts_r)

    if len(obj_points) < 4:
        raise ValueError(
            f"双目同步有效 ChArUco 图像对不足（当前 {len(obj_points)} 对，至少需要 4 对共同可见角点）。"
        )

    k_l = np.array(mono_left.camera_matrix, dtype=np.float64)
    d_l = np.array(mono_left.dist_coeffs, dtype=np.float64)
    k_r = np.array(mono_right.camera_matrix, dtype=np.float64)
    d_r = np.array(mono_right.dist_coeffs, dtype=np.float64)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    rms, _, _, _, _, r_mat, t_vec, e_mat, f_mat = cv2.stereoCalibrate(
        obj_points,
        left_pts,
        right_pts,
        k_l,
        d_l,
        k_r,
        d_r,
        img_size,
        criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )

    r1, r2, p1, p2, q_mat, _, _ = cv2.stereoRectify(
        k_l, d_l, k_r, d_r, img_size, r_mat, t_vec, alpha=0
    )

    t_flat = [round(float(v), 6) for v in t_vec.reshape(-1)]
    baseline_mm = round(float(np.linalg.norm(t_vec) * 1000.0), 3)
    rms_val = round(float(rms), 4)

    return StereoCalibrationResult(
        rotation_matrix=[[round(float(v), 6) for v in row] for row in r_mat],
        translation_m=t_flat,
        baseline_mm=baseline_mm,
        essential_matrix=[[round(float(v), 6) for v in row] for row in e_mat],
        fundamental_matrix=[[round(float(v), 6) for v in row] for row in f_mat],
        rectification_r1=[[round(float(v), 6) for v in row] for row in r1],
        rectification_r2=[[round(float(v), 6) for v in row] for row in r2],
        projection_p1=[[round(float(v), 6) for v in row] for row in p1],
        projection_p2=[[round(float(v), 6) for v in row] for row in p2],
        disparity_to_depth_q=[[round(float(v), 6) for v in row] for row in q_mat],
        reprojection_error_px=rms_val,
        used_samples=len(obj_points),
        passed=(rms_val <= max_reproj_error_px and baseline_mm > 5.0),
    )


def _solve_hand_eye_from_transforms(
    t_base_ee_list: list[np.ndarray],
    t_cam_target_list: list[np.ndarray],
    *,
    mode: HandEyeMode,
    method_flag: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, list[np.ndarray]]:
    """Core AX=XB solve + SO(3)-mean 3D invariant evaluation from synchronized SE(3) pairs."""
    r_g2b: list[np.ndarray] = []
    t_g2b: list[np.ndarray] = []
    r_t2c: list[np.ndarray] = []
    t_t2c: list[np.ndarray] = []
    for t_be, t_ct in zip(t_base_ee_list, t_cam_target_list, strict=True):
        if mode == HandEyeMode.EYE_IN_HAND:
            r_g2b.append(t_be[:3, :3])
            t_g2b.append(t_be[:3, 3].reshape(3, 1))
        else:
            t_eb = invert_transform_4x4(t_be)
            r_g2b.append(t_eb[:3, :3])
            t_g2b.append(t_eb[:3, 3].reshape(3, 1))
        r_t2c.append(t_ct[:3, :3])
        t_t2c.append(t_ct[:3, 3].reshape(3, 1))

    r_he, t_he = cv2.calibrateHandEye(r_g2b, t_g2b, r_t2c, t_t2c, method=method_flag)
    t_he_4x4 = make_transform_4x4(r_he, t_he)

    invariants: list[np.ndarray] = []
    for t_be, t_ct in zip(t_base_ee_list, t_cam_target_list, strict=True):
        if mode == HandEyeMode.EYE_IN_HAND:
            invariants.append(t_be @ t_he_4x4 @ t_ct)
        else:
            invariants.append(invert_transform_4x4(t_be) @ t_he_4x4 @ t_ct)

    positions = np.array([m[:3, 3] for m in invariants], dtype=np.float64)
    mean_pos = np.mean(positions, axis=0)
    pos_dists_mm = [float(np.linalg.norm(pos - mean_pos) * 1000.0) for pos in positions]
    trans_mm = float(np.sqrt(np.mean(np.square(pos_dists_mm))))

    mean_rot = _mean_rotation_so3([m[:3, :3] for m in invariants])
    rot_errs = [_rotation_angle_deg(mean_rot, m[:3, :3]) for m in invariants]
    rot_deg = float(np.mean(rot_errs)) if rot_errs else 0.0
    return r_he, t_he, t_he_4x4, trans_mm, rot_deg, invariants


def _pose_to_se3(pose: Any) -> np.ndarray:
    r_be = euler_rpy_to_matrix(float(pose.roll), float(pose.pitch), float(pose.yaw))
    t_be = np.array([float(pose.x), float(pose.y), float(pose.z)], dtype=np.float64).reshape(3, 1)
    return make_transform_4x4(r_be, t_be)


def solve_hand_eye_calibration(
    session: CalibrationSession,
    session_dir: Path,
    mono_left: MonoIntrinsicsResult,
    *,
    method: str = "PARK",
    max_trans_std_mm: float = 15.0,
    max_rot_std_deg: float = 3.0,
    fk_fn: Callable[[list[float]], Any] | None = None,
    optimize_joint_zero_offsets: bool = False,
    calibratable_joint_indices: list[int] | None = None,
    max_joint_zero_offset_rad: float = math.radians(7.0),
) -> HandEyeCalibrationResult:
    """Solve AX = XB hand-eye calibration using ChArUco PnP for eye-in-hand or eye-to-hand.

    When `optimize_joint_zero_offsets=True` and a robot-agnostic `fk_fn(joints_rad) -> Pose3D` is
    provided, jointly identifies bounded static joint zero-point offsets on numerically observable
    joints alongside `T_ee_cam` / `T_base_cam`, strictly accepting offsets only when 3D multi-view
    consistency improves.
    """
    method_key = method.upper()
    if method_key not in _HAND_EYE_METHODS:
        raise ValueError(f"Unsupported hand-eye method '{method}'. Choose from {list(_HAND_EYE_METHODS)}.")
    method_flag = _HAND_EYE_METHODS[method_key]

    board = create_charuco_board(
        session.squares_x,
        session.squares_y,
        session.square_size_m,
        session.marker_size_m,
        session.aruco_dict,
    )
    detector = create_charuco_detector(board)

    k_l = np.array(mono_left.camera_matrix, dtype=np.float64)
    d_l = np.array(mono_left.dist_coeffs, dtype=np.float64)

    t_base_ee_list: list[np.ndarray] = []
    t_cam_target_list: list[np.ndarray] = []
    sample_joints: list[list[float]] = []

    for smp in session.samples:
        if not smp.left_image_file or not smp.arm_ee_pose:
            continue
        lp = session_dir / smp.left_image_file
        if not lp.exists():
            continue
        im_l = cv2.imread(str(lp))
        if im_l is None:
            continue
        det = detect_charuco_board(
            im_l,
            squares_x=session.squares_x,
            squares_y=session.squares_y,
            square_size_m=session.square_size_m,
            marker_size_m=session.marker_size_m,
            aruco_dict=session.aruco_dict,
            min_corners=session.min_charuco_corners,
            board=board,
            detector=detector,
        )
        matched = match_charuco_object_image_points(board, det)
        if matched is None:
            continue
        obj_pts, img_pts = matched
        ok_pnp, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, k_l, d_l, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok_pnp:
            continue

        r_ct, _ = cv2.Rodrigues(rvec)
        t_ct = tvec.reshape(3, 1)

        p = smp.arm_ee_pose
        r_be = euler_rpy_to_matrix(
            float(p.get("roll", 0.0)), float(p.get("pitch", 0.0)), float(p.get("yaw", 0.0))
        )
        t_be = np.array(
            [float(p.get("x", 0.0)), float(p.get("y", 0.0)), float(p.get("z", 0.0))],
            dtype=np.float64,
        ).reshape(3, 1)

        t_base_ee_list.append(make_transform_4x4(r_be, t_be))
        t_cam_target_list.append(make_transform_4x4(r_ct, t_ct))
        sample_joints.append([float(v) for v in (smp.arm_joints_rad or [])])

    if len(t_base_ee_list) < 5:
        hint = _diagnose_aruco_mismatch(session, session_dir)
        raise ValueError(
            f"手眼标定有效多视角 ChArUco 样本不足（当前 {len(t_base_ee_list)} 组，至少需要 5 组不同姿态）。{hint}"
        )

    applied_offsets: list[float] = []
    applied_indices: list[int] = []
    uncomp_trans_mm: float | None = None
    uncomp_rot_deg: float | None = None

    can_opt_zero = (
        optimize_joint_zero_offsets
        and fk_fn is not None
        and all(len(q) >= 2 for q in sample_joints)
        and len({len(q) for q in sample_joints}) == 1
    )

    if can_opt_zero:
        assert fk_fn is not None
        dof = len(sample_joints[0])
        # Build nominal (dq=0) SE(3) poses from raw joint angles via robot-agnostic FK
        fk_poses_0 = [fk_fn(q) for q in sample_joints]
        if all(p is not None for p in fk_poses_0):
            t_be_0 = [_pose_to_se3(p) for p in fk_poses_0]
            r_he, t_he, t_he_4x4, base_trans_mm, base_rot_deg, _ = _solve_hand_eye_from_transforms(
                t_be_0, t_cam_target_list, mode=session.hand_eye_mode, method_flag=method_flag
            )
            uncomp_trans_mm = round(base_trans_mm, 3)
            uncomp_rot_deg = round(base_rot_deg, 3)

            raw_candidates = (
                [int(i) for i in calibratable_joint_indices if 0 <= int(i) < dof]
                if calibratable_joint_indices
                else [i for i in range(1, max(1, dof - 1))]
            )

            def _eval_residuals(dq_vec: np.ndarray, active_idx: list[int], *, reg_deg: float = 3.0) -> np.ndarray:
                dq_full = [0.0] * dof
                for k, j_idx in enumerate(active_idx):
                    dq_full[j_idx] = float(dq_vec[k])
                t_bes: list[np.ndarray] = []
                for q in sample_joints:
                    p_fk = fk_fn([q[i] + dq_full[i] for i in range(dof)])
                    if p_fk is None:
                        return np.full(len(sample_joints) * 6 + len(active_idx), 1e4, dtype=np.float64)
                    t_bes.append(_pose_to_se3(p_fk))
                _, _, _, _, _, invs = _solve_hand_eye_from_transforms(
                    t_bes, t_cam_target_list, mode=session.hand_eye_mode, method_flag=method_flag
                )
                pos_arr = np.array([m[:3, 3] for m in invs], dtype=np.float64)
                mean_p = np.mean(pos_arr, axis=0)
                mean_r = _mean_rotation_so3([m[:3, :3] for m in invs])
                res_list: list[float] = []
                for m in invs:
                    res_list.extend(((m[:3, 3] - mean_p) * 1000.0).tolist())
                    rv, _ = cv2.Rodrigues(mean_r.T @ m[:3, :3])
                    res_list.extend((np.degrees(rv.ravel()) * 2.5).tolist())
                if reg_deg > 0:
                    res_list.extend((np.degrees(dq_vec) / reg_deg * 2.0).tolist())
                return np.asarray(res_list, dtype=np.float64)

            # Automatic numerical observability filter: keep only joints that measurably affect 3D invariants
            obs_indices: list[int] = []
            if raw_candidates:
                r_zero = _eval_residuals(np.zeros(len(raw_candidates)), raw_candidates, reg_deg=0.0)
                eps = 0.01  # ~0.57 deg probe
                for k, j_idx in enumerate(raw_candidates):
                    # Also require non-trivial joint excursion across samples or coupling to other moving axes
                    probe = np.zeros(len(raw_candidates), dtype=np.float64)
                    probe[k] = eps
                    r_pert = _eval_residuals(probe, raw_candidates, reg_deg=0.0)
                    sens = float(np.linalg.norm(r_pert - r_zero)) / math.degrees(eps)
                    if sens > 0.25:
                        obs_indices.append(j_idx)

            trans_consistency_mm = round(base_trans_mm, 3)
            rot_consistency_deg = round(base_rot_deg, 3)
            applied_offsets = [0.0] * dof
            applied_indices = list(obs_indices)

            if obs_indices:
                try:
                    from scipy.optimize import least_squares

                    bound = max(0.01, float(max_joint_zero_offset_rad))
                    opt = least_squares(
                        lambda x: _eval_residuals(x, obs_indices, reg_deg=3.0),
                        np.zeros(len(obs_indices), dtype=np.float64),
                        bounds=(-bound, bound),
                        max_nfev=60,
                    )
                    cand_dq = [0.0] * dof
                    for k, j_idx in enumerate(obs_indices):
                        cand_dq[j_idx] = round(float(opt.x[k]), 6)
                    t_be_opt = [
                        _pose_to_se3(fk_fn([q[i] + cand_dq[i] for i in range(dof)]))
                        for q in sample_joints
                    ]
                    r_opt, t_opt, t4_opt, opt_trans_mm, opt_rot_deg, _ = _solve_hand_eye_from_transforms(
                        t_be_opt, t_cam_target_list, mode=session.hand_eye_mode, method_flag=method_flag
                    )
                    base_score = base_trans_mm + 3.0 * base_rot_deg
                    opt_score = opt_trans_mm + 3.0 * opt_rot_deg
                    if opt_score < base_score - 0.3:
                        r_he, t_he, t_he_4x4 = r_opt, t_opt, t4_opt
                        trans_consistency_mm = round(opt_trans_mm, 3)
                        rot_consistency_deg = round(opt_rot_deg, 3)
                        applied_offsets = cand_dq
                except Exception:
                    pass
        else:
            r_he, t_he, t_he_4x4, t_mm, r_deg, _ = _solve_hand_eye_from_transforms(
                t_base_ee_list, t_cam_target_list, mode=session.hand_eye_mode, method_flag=method_flag
            )
            trans_consistency_mm = round(t_mm, 3)
            rot_consistency_deg = round(r_deg, 3)
    else:
        r_he, t_he, t_he_4x4, t_mm, r_deg, _ = _solve_hand_eye_from_transforms(
            t_base_ee_list, t_cam_target_list, mode=session.hand_eye_mode, method_flag=method_flag
        )
        trans_consistency_mm = round(t_mm, 3)
        rot_consistency_deg = round(r_deg, 3)

    roll, pitch, yaw = matrix_to_euler_rpy(r_he)
    parent_frame = "ee_link" if session.hand_eye_mode == HandEyeMode.EYE_IN_HAND else "base_link"
    child_frame = (
        "camera_color_optical_frame"
        if session.camera_mode == CameraMode.MONOCULAR
        else "camera_left_optical_frame"
    )

    return HandEyeCalibrationResult(
        mode=session.hand_eye_mode,
        method=method_key,
        parent_frame=parent_frame,
        child_frame=child_frame,
        rotation_matrix=[[round(float(v), 6) for v in row] for row in r_he],
        translation_m=[round(float(v), 6) for v in t_he.reshape(-1)],
        rotation_rpy_rad=[round(roll, 6), round(pitch, 6), round(yaw, 6)],
        transform_4x4=[[round(float(v), 6) for v in row] for row in t_he_4x4],
        translation_consistency_mm=trans_consistency_mm,
        rotation_consistency_deg=rot_consistency_deg,
        used_samples=len(t_base_ee_list),
        passed=(trans_consistency_mm <= max_trans_std_mm and rot_consistency_deg <= max_rot_std_deg),
        joint_zero_offsets_rad=applied_offsets,
        joint_zero_offset_indices=applied_indices,
        uncompensated_translation_consistency_mm=uncomp_trans_mm,
        uncompensated_rotation_consistency_deg=uncomp_rot_deg,
    )


def verify_calibration_bundle(
    bundle: CalibrationBundle,
    *,
    session: CalibrationSession | None = None,
    session_dir: Path | None = None,
    live_left_bgr: np.ndarray | None = None,
    live_arm_ee_pose: dict[str, float] | None = None,
) -> CalibrationVerificationReport:
    """Run quantitative multi-stage verification for monocular or stereo ChArUco calibration."""
    checks: list[dict[str, Any]] = []
    is_mono = bundle.camera_mode == CameraMode.MONOCULAR

    board = create_charuco_board(
        bundle.squares_x,
        bundle.squares_y,
        bundle.square_size_m,
        bundle.marker_size_m,
        bundle.aruco_dict,
    )
    detector = create_charuco_detector(board)

    # 1. Monocular intrinsics check(s)
    ml_err = bundle.mono_left.reprojection_error_px if bundle.mono_left else None
    mr_err = bundle.mono_right.reprojection_error_px if bundle.mono_right else None
    checks.append(
        {
            "name": "单目内参重投影误差 (ChArUco)" if is_mono else "左目单目内参重投影误差 (ChArUco)",
            "passed": bool(bundle.mono_left and bundle.mono_left.passed),
            "value": f"{ml_err} px" if ml_err is not None else "未标定",
            "threshold": "<= 1.0 px",
        }
    )

    epipolar_err: float | None = None
    baseline_mm: float | None = None

    if not is_mono:
        checks.append(
            {
                "name": "右目单目内参重投影误差 (ChArUco)",
                "passed": bool(bundle.mono_right and bundle.mono_right.passed),
                "value": f"{mr_err} px" if mr_err is not None else "未标定",
                "threshold": "<= 1.0 px",
            }
        )

        # 2. Stereo epipolar rectification vertical error check (stereo mode only)
        baseline_mm = bundle.stereo.baseline_mm if bundle.stereo else None
        if (
            bundle.mono_left
            and bundle.mono_right
            and bundle.stereo
            and session is not None
            and session_dir is not None
        ):
            k_l = np.array(bundle.mono_left.camera_matrix, dtype=np.float64)
            d_l = np.array(bundle.mono_left.dist_coeffs, dtype=np.float64)
            k_r = np.array(bundle.mono_right.camera_matrix, dtype=np.float64)
            d_r = np.array(bundle.mono_right.dist_coeffs, dtype=np.float64)
            r1 = np.array(bundle.stereo.rectification_r1, dtype=np.float64)
            r2 = np.array(bundle.stereo.rectification_r2, dtype=np.float64)
            p1 = np.array(bundle.stereo.projection_p1, dtype=np.float64)
            p2 = np.array(bundle.stereo.projection_p2, dtype=np.float64)

            y_diffs: list[float] = []
            for smp in session.samples[:10]:
                if not smp.left_image_file or not smp.right_image_file:
                    continue
                lp = session_dir / smp.left_image_file
                rp = session_dir / smp.right_image_file
                if not lp.exists() or not rp.exists():
                    continue
                im_l = cv2.imread(str(lp))
                im_r = cv2.imread(str(rp))
                if im_l is None or im_r is None:
                    continue
                det_l = detect_charuco_board(
                    im_l,
                    squares_x=bundle.squares_x,
                    squares_y=bundle.squares_y,
                    square_size_m=bundle.square_size_m,
                    marker_size_m=bundle.marker_size_m,
                    aruco_dict=bundle.aruco_dict,
                    min_corners=bundle.min_charuco_corners,
                    board=board,
                    detector=detector,
                )
                det_r = detect_charuco_board(
                    im_r,
                    squares_x=bundle.squares_x,
                    squares_y=bundle.squares_y,
                    square_size_m=bundle.square_size_m,
                    marker_size_m=bundle.marker_size_m,
                    aruco_dict=bundle.aruco_dict,
                    min_corners=bundle.min_charuco_corners,
                    board=board,
                    detector=detector,
                )
                matched = match_stereo_charuco_points(
                    board, det_l, det_r, min_common_corners=bundle.min_charuco_corners
                )
                if matched is not None:
                    _, c_l, c_r = matched
                    u_l = cv2.undistortPoints(c_l, k_l, d_l, R=r1, P=p1).reshape(-1, 2)
                    u_r = cv2.undistortPoints(c_r, k_r, d_r, R=r2, P=p2).reshape(-1, 2)
                    y_diffs.extend(np.abs(u_l[:, 1] - u_r[:, 1]).tolist())
            if y_diffs:
                epipolar_err = round(float(np.mean(y_diffs)), 4)

        stereo_ok = bool(
            bundle.stereo
            and bundle.stereo.passed
            and (epipolar_err is None or epipolar_err <= 1.2)
        )
        checks.append(
            {
                "name": "双目外参及极线对齐残差",
                "passed": stereo_ok,
                "value": (
                    f"基线 {baseline_mm} mm · 极线误差 {epipolar_err} px"
                    if baseline_mm is not None and epipolar_err is not None
                    else (f"基线 {baseline_mm} mm" if baseline_mm is not None else "未标定")
                ),
                "threshold": "极线误差 <= 1.2 px, 基线 > 5 mm",
            }
        )

    # 3. Hand-eye consistency check
    he_pos_mm = bundle.hand_eye.translation_consistency_mm if bundle.hand_eye else None
    he_rot_deg = bundle.hand_eye.rotation_consistency_deg if bundle.hand_eye else None
    checks.append(
        {
            "name": "手眼标定多视角 3D 一致性",
            "passed": bool(bundle.hand_eye and bundle.hand_eye.passed),
            "value": (
                f"位置 RMS {he_pos_mm} mm · 姿态 {he_rot_deg}°"
                if he_pos_mm is not None
                else "未标定"
            ),
            "threshold": "<= 15.0 mm, <= 3.0°",
        }
    )

    # 4. Live 3D ChArUco board center projection check (optional when camera sees board live)
    live_detected = False
    live_base_xyz: list[float] | None = None
    if live_left_bgr is not None and bundle.mono_left and bundle.hand_eye:
        det_live = detect_charuco_board(
            live_left_bgr,
            squares_x=bundle.squares_x,
            squares_y=bundle.squares_y,
            square_size_m=bundle.square_size_m,
            marker_size_m=bundle.marker_size_m,
            aruco_dict=bundle.aruco_dict,
            min_corners=bundle.min_charuco_corners,
            board=board,
            detector=detector,
        )
        matched_live = match_charuco_object_image_points(board, det_live)
        if matched_live is not None:
            obj_pts, img_pts = matched_live
            k_l = np.array(bundle.mono_left.camera_matrix, dtype=np.float64)
            d_l = np.array(bundle.mono_left.dist_coeffs, dtype=np.float64)
            ok_pnp, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, k_l, d_l, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok_pnp:
                live_detected = True
                r_ct, _ = cv2.Rodrigues(rvec)
                t_ct = make_transform_4x4(r_ct, tvec)
                t_he = np.array(bundle.hand_eye.transform_4x4, dtype=np.float64)
                if bundle.hand_eye.mode == HandEyeMode.EYE_TO_HAND:
                    t_base_board_origin = t_he @ t_ct
                elif live_arm_ee_pose:
                    r_be = euler_rpy_to_matrix(
                        float(live_arm_ee_pose.get("roll", 0.0)),
                        float(live_arm_ee_pose.get("pitch", 0.0)),
                        float(live_arm_ee_pose.get("yaw", 0.0)),
                    )
                    t_be = make_transform_4x4(
                        r_be,
                        np.array(
                            [
                                float(live_arm_ee_pose.get("x", 0.0)),
                                float(live_arm_ee_pose.get("y", 0.0)),
                                float(live_arm_ee_pose.get("z", 0.0)),
                            ],
                            dtype=np.float64,
                        ),
                    )
                    t_base_board_origin = t_be @ t_he @ t_ct
                else:
                    t_base_board_origin = t_he @ t_ct

                # Report physical center of the ChArUco board in base_link
                board_center_local = np.array(
                    [
                        bundle.squares_x * bundle.square_size_m / 2.0,
                        bundle.squares_y * bundle.square_size_m / 2.0,
                        0.0,
                        1.0,
                    ],
                    dtype=np.float64,
                )
                center_base = (t_base_board_origin @ board_center_local)[:3]
                live_base_xyz = [round(float(v), 4) for v in center_base]

    checks.append(
        {
            "name": "实时画面 ChArUco 3D 坐标反投测试（可选参考）",
            "passed": True,  # Informational live check; does not fail offline dataset validation
            "value": (
                f"实时检出 ChArUco 标定板中心 -> base_link {live_base_xyz} m"
                if live_detected and live_base_xyz
                else "当前画面未放置 ChArUco 标定板（跳过实景投射）"
            ),
            "threshold": "坐标位于桌面工作空间内",
        }
    )

    # All required checks (everything except the trailing informational live check) must pass
    core_passed = all(c["passed"] for c in checks[:-1])
    mode_label = "单目" if is_mono else "双目"
    summary = (
        f"{mode_label} ChArUco 全项标定测试验证通过，可安全保存并应用到世界状态！"
        if core_passed
        else f"部分{mode_label} ChArUco 标定项目尚未完成或误差超标，请检查采集数据并重新标定。"
    )
    return CalibrationVerificationReport(
        passed=core_passed,
        checks=checks,
        mono_left_error_px=ml_err,
        mono_right_error_px=mr_err,
        stereo_epipolar_error_px=epipolar_err,
        stereo_baseline_mm=baseline_mm,
        hand_eye_position_std_mm=he_pos_mm,
        hand_eye_rotation_std_deg=he_rot_deg,
        live_board_detected=live_detected,
        live_board_pose_base_m=live_base_xyz,
        summary=summary,
    )

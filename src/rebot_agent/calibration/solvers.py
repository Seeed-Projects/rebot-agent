"""Real OpenCV solvers for monocular intrinsics, stereo extrinsics/rectification,
hand-eye calibration (eye-in-hand & eye-to-hand), and quantitative verification.
"""

from __future__ import annotations

import math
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
from rebot_agent.calibration.models import (
    CalibrationBundle,
    CalibrationSession,
    CalibrationVerificationReport,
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


def build_chessboard_object_points(cols: int, rows: int, square_size_m: float) -> np.ndarray:
    """Centered 3D chessboard inner corner coordinates in meters (shape: N x 3, float32)."""
    cx_off = (cols - 1) * square_size_m / 2.0
    cy_off = (rows - 1) * square_size_m / 2.0
    objp = np.zeros((cols * rows, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float32)
    objp[:, 0] = grid[:, 0] * square_size_m - cx_off
    objp[:, 1] = grid[:, 1] * square_size_m - cy_off
    return objp


def detect_chessboard_subpix(
    image_bgr: np.ndarray,
    board_cols: int,
    board_rows: int,
) -> tuple[bool, np.ndarray | None]:
    """Detect chessboard inner corners and refine to sub-pixel accuracy."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, (board_cols, board_rows), flags)
    if not found or corners is None:
        return False, None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, refined


def _rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    rel = rot_a.T @ rot_b
    cos_val = max(-1.0, min(1.0, (float(np.trace(rel)) - 1.0) / 2.0))
    return math.degrees(math.acos(cos_val))


def solve_monocular_intrinsics(
    session: CalibrationSession,
    session_dir: Path,
    *,
    camera_role: str = "left",
    max_reproj_error_px: float = 1.0,
) -> MonoIntrinsicsResult:
    """Calibrate left or right monocular intrinsics from captured chessboard images."""
    objp = build_chessboard_object_points(session.board_cols, session.board_rows, session.square_size_m)
    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    img_size: tuple[int, int] | None = None

    for smp in session.samples:
        fname = smp.left_image_file if camera_role == "left" else smp.right_image_file
        img_path = session_dir / fname
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        img_size = (w, h)
        found, corners = detect_chessboard_subpix(img, session.board_cols, session.board_rows)
        if found and corners is not None:
            obj_points.append(objp)
            img_points.append(corners)

    if len(obj_points) < 4 or img_size is None:
        raise ValueError(
            f"{camera_role} 相机有效棋盘格图像不足（当前 {len(obj_points)} 张，至少需要 4 张，推荐 10~20 张）。"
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
    """Calibrate binocular extrinsics (R, T, baseline) and stereo rectification matrices."""
    objp = build_chessboard_object_points(session.board_cols, session.board_rows, session.square_size_m)
    obj_points: list[np.ndarray] = []
    left_pts: list[np.ndarray] = []
    right_pts: list[np.ndarray] = []
    img_size = (mono_left.image_width, mono_left.image_height)

    for smp in session.samples:
        lp = session_dir / smp.left_image_file
        rp = session_dir / smp.right_image_file
        if not lp.exists() or not rp.exists():
            continue
        im_l = cv2.imread(str(lp))
        im_r = cv2.imread(str(rp))
        if im_l is None or im_r is None:
            continue
        ok_l, c_l = detect_chessboard_subpix(im_l, session.board_cols, session.board_rows)
        ok_r, c_r = detect_chessboard_subpix(im_r, session.board_cols, session.board_rows)
        if ok_l and ok_r and c_l is not None and c_r is not None:
            obj_points.append(objp)
            left_pts.append(c_l)
            right_pts.append(c_r)

    if len(obj_points) < 4:
        raise ValueError(f"双目同步有效图像对不足（当前 {len(obj_points)} 对，至少需要 4 对）。")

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


def solve_hand_eye_calibration(
    session: CalibrationSession,
    session_dir: Path,
    mono_left: MonoIntrinsicsResult,
    *,
    method: str = "PARK",
    max_trans_std_mm: float = 15.0,
    max_rot_std_deg: float = 3.0,
) -> HandEyeCalibrationResult:
    """Solve AX = XB hand-eye calibration for eye-in-hand (T_ee_cam) or eye-to-hand (T_base_cam)."""
    method_key = method.upper()
    if method_key not in _HAND_EYE_METHODS:
        raise ValueError(f"Unsupported hand-eye method '{method}'. Choose from {list(_HAND_EYE_METHODS)}.")

    objp = build_chessboard_object_points(session.board_cols, session.board_rows, session.square_size_m)
    k_l = np.array(mono_left.camera_matrix, dtype=np.float64)
    d_l = np.array(mono_left.dist_coeffs, dtype=np.float64)

    r_gripper2base: list[np.ndarray] = []
    t_gripper2base: list[np.ndarray] = []
    r_target2cam: list[np.ndarray] = []
    t_target2cam: list[np.ndarray] = []
    t_base_ee_list: list[np.ndarray] = []
    t_cam_target_list: list[np.ndarray] = []

    for smp in session.samples:
        lp = session_dir / smp.left_image_file
        if not lp.exists() or not smp.arm_ee_pose:
            continue
        im_l = cv2.imread(str(lp))
        if im_l is None:
            continue
        ok_l, c_l = detect_chessboard_subpix(im_l, session.board_cols, session.board_rows)
        if not ok_l or c_l is None:
            continue
        ok_pnp, rvec, tvec = cv2.solvePnP(objp, c_l, k_l, d_l, flags=cv2.SOLVEPNP_ITERATIVE)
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

        t_base_ee = make_transform_4x4(r_be, t_be)
        t_cam_target = make_transform_4x4(r_ct, t_ct)
        t_base_ee_list.append(t_base_ee)
        t_cam_target_list.append(t_cam_target)

        if session.hand_eye_mode == HandEyeMode.EYE_IN_HAND:
            r_gripper2base.append(r_be)
            t_gripper2base.append(t_be)
        else:
            # Eye-to-hand: pass inv(T_base_ee) = T_ee_base so OpenCV solves T_base_cam directly!
            t_eb = invert_transform_4x4(t_base_ee)
            r_gripper2base.append(t_eb[:3, :3])
            t_gripper2base.append(t_eb[:3, 3].reshape(3, 1))

        r_target2cam.append(r_ct)
        t_target2cam.append(t_ct)

    if len(r_gripper2base) < 5:
        raise ValueError(
            f"手眼标定有效多视角样本不足（当前 {len(r_gripper2base)} 组，至少需要 5 组不同姿态）。"
        )

    r_he, t_he = cv2.calibrateHandEye(
        r_gripper2base,
        t_gripper2base,
        r_target2cam,
        t_target2cam,
        method=_HAND_EYE_METHODS[method_key],
    )
    t_he_4x4 = make_transform_4x4(r_he, t_he)

    # Evaluate multi-view physical consistency across all captured samples
    invariants: list[np.ndarray] = []
    for t_be, t_ct in zip(t_base_ee_list, t_cam_target_list, strict=True):
        if session.hand_eye_mode == HandEyeMode.EYE_IN_HAND:
            # Static board in base frame: T_base_ee @ T_ee_cam @ T_cam_target
            invariants.append(t_be @ t_he_4x4 @ t_ct)
        else:
            # Static board in EE frame: inv(T_base_ee) @ T_base_cam @ T_cam_target
            invariants.append(invert_transform_4x4(t_be) @ t_he_4x4 @ t_ct)

    positions = np.array([m[:3, 3] for m in invariants], dtype=np.float64)
    mean_pos = np.mean(positions, axis=0)
    pos_dists_mm = [float(np.linalg.norm(pos - mean_pos) * 1000.0) for pos in positions]
    trans_consistency_mm = round(float(np.sqrt(np.mean(np.square(pos_dists_mm)))), 3)

    ref_rot = invariants[0][:3, :3]
    rot_errs = [_rotation_angle_deg(ref_rot, m[:3, :3]) for m in invariants[1:]]
    rot_consistency_deg = round(float(np.mean(rot_errs)) if rot_errs else 0.0, 3)

    roll, pitch, yaw = matrix_to_euler_rpy(r_he)
    parent_frame = "ee_link" if session.hand_eye_mode == HandEyeMode.EYE_IN_HAND else "base_link"

    return HandEyeCalibrationResult(
        mode=session.hand_eye_mode,
        method=method_key,
        parent_frame=parent_frame,
        child_frame="camera_left_optical_frame",
        rotation_matrix=[[round(float(v), 6) for v in row] for row in r_he],
        translation_m=[round(float(v), 6) for v in t_he.reshape(-1)],
        rotation_rpy_rad=[round(roll, 6), round(pitch, 6), round(yaw, 6)],
        transform_4x4=[[round(float(v), 6) for v in row] for row in t_he_4x4],
        translation_consistency_mm=trans_consistency_mm,
        rotation_consistency_deg=rot_consistency_deg,
        used_samples=len(r_gripper2base),
        passed=(trans_consistency_mm <= max_trans_std_mm and rot_consistency_deg <= max_rot_std_deg),
    )


def verify_calibration_bundle(
    bundle: CalibrationBundle,
    *,
    session: CalibrationSession | None = None,
    session_dir: Path | None = None,
    live_left_bgr: np.ndarray | None = None,
    live_arm_ee_pose: dict[str, float] | None = None,
) -> CalibrationVerificationReport:
    """Run quantitative multi-stage verification: mono, stereo epipolar, hand-eye consistency, & live 3D projection."""
    checks: list[dict[str, Any]] = []

    # 1. Monocular intrinsics checks
    ml_err = bundle.mono_left.reprojection_error_px if bundle.mono_left else None
    mr_err = bundle.mono_right.reprojection_error_px if bundle.mono_right else None
    checks.append(
        {
            "name": "左目单目内参重投影误差",
            "passed": bool(bundle.mono_left and bundle.mono_left.passed),
            "value": f"{ml_err} px" if ml_err is not None else "未标定",
            "threshold": "<= 1.0 px",
        }
    )
    checks.append(
        {
            "name": "右目单目内参重投影误差",
            "passed": bool(bundle.mono_right and bundle.mono_right.passed),
            "value": f"{mr_err} px" if mr_err is not None else "未标定",
            "threshold": "<= 1.0 px",
        }
    )

    # 2. Stereo epipolar rectification vertical error check
    epipolar_err: float | None = None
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
            lp = session_dir / smp.left_image_file
            rp = session_dir / smp.right_image_file
            if not lp.exists() or not rp.exists():
                continue
            im_l = cv2.imread(str(lp))
            im_r = cv2.imread(str(rp))
            if im_l is None or im_r is None:
                continue
            ok_l, c_l = detect_chessboard_subpix(im_l, bundle.board_cols, bundle.board_rows)
            ok_r, c_r = detect_chessboard_subpix(im_r, bundle.board_cols, bundle.board_rows)
            if ok_l and ok_r and c_l is not None and c_r is not None:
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

    # 4. Live 3D board projection check (optional when camera sees board live)
    live_detected = False
    live_base_xyz: list[float] | None = None
    if live_left_bgr is not None and bundle.mono_left and bundle.hand_eye:
        ok_live, corners_live = detect_chessboard_subpix(
            live_left_bgr, bundle.board_cols, bundle.board_rows
        )
        if ok_live and corners_live is not None:
            objp = build_chessboard_object_points(
                bundle.board_cols, bundle.board_rows, bundle.square_size_m
            )
            k_l = np.array(bundle.mono_left.camera_matrix, dtype=np.float64)
            d_l = np.array(bundle.mono_left.dist_coeffs, dtype=np.float64)
            ok_pnp, rvec, tvec = cv2.solvePnP(objp, corners_live, k_l, d_l)
            if ok_pnp:
                live_detected = True
                r_ct, _ = cv2.Rodrigues(rvec)
                t_ct = make_transform_4x4(r_ct, tvec)
                t_he = np.array(bundle.hand_eye.transform_4x4, dtype=np.float64)
                if bundle.hand_eye.mode == HandEyeMode.EYE_TO_HAND:
                    t_base_board = t_he @ t_ct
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
                    t_base_board = t_be @ t_he @ t_ct
                else:
                    t_base_board = t_he @ t_ct
                live_base_xyz = [round(float(v), 4) for v in t_base_board[:3, 3]]

    checks.append(
        {
            "name": "实时画面 3D 坐标反投测试（可选参考）",
            "passed": True,  # Informational live check; does not fail offline dataset validation
            "value": (
                f"实时检出标定板 -> base_link {live_base_xyz} m"
                if live_detected and live_base_xyz
                else "当前画面未放置标定板（跳过实景投射）"
            ),
            "threshold": "坐标位于桌面工作空间内",
        }
    )

    core_passed = all(c["passed"] for c in checks[:4])
    summary = (
        "全项标定测试验证通过，可安全保存并应用到世界状态！"
        if core_passed
        else "部分标定项目尚未完成或误差超标，请检查采集数据并重新标定。"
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

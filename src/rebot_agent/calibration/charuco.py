"""ChArUco board construction, sub-pixel detection, stereo corner matching, overlay drawing,
and printable board generation helpers (compatible with OpenCV 4.10+ and OpenCV 5.x).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from rebot_agent.calibration.models import ArucoDictionaryName

_ARUCO_DICT_MAP: dict[ArucoDictionaryName, int] = {
    ArucoDictionaryName.DICT_4X4_50: cv2.aruco.DICT_4X4_50,
    ArucoDictionaryName.DICT_4X4_100: cv2.aruco.DICT_4X4_100,
    ArucoDictionaryName.DICT_4X4_250: cv2.aruco.DICT_4X4_250,
    ArucoDictionaryName.DICT_4X4_1000: cv2.aruco.DICT_4X4_1000,
    ArucoDictionaryName.DICT_5X5_50: cv2.aruco.DICT_5X5_50,
    ArucoDictionaryName.DICT_5X5_100: cv2.aruco.DICT_5X5_100,
    ArucoDictionaryName.DICT_5X5_250: cv2.aruco.DICT_5X5_250,
    ArucoDictionaryName.DICT_5X5_1000: cv2.aruco.DICT_5X5_1000,
    ArucoDictionaryName.DICT_6X6_50: cv2.aruco.DICT_6X6_50,
    ArucoDictionaryName.DICT_6X6_100: cv2.aruco.DICT_6X6_100,
    ArucoDictionaryName.DICT_6X6_250: cv2.aruco.DICT_6X6_250,
    ArucoDictionaryName.DICT_6X6_1000: cv2.aruco.DICT_6X6_1000,
    ArucoDictionaryName.DICT_7X7_50: cv2.aruco.DICT_7X7_50,
    ArucoDictionaryName.DICT_7X7_100: cv2.aruco.DICT_7X7_100,
    ArucoDictionaryName.DICT_7X7_250: cv2.aruco.DICT_7X7_250,
    ArucoDictionaryName.DICT_7X7_1000: cv2.aruco.DICT_7X7_1000,
    ArucoDictionaryName.DICT_ARUCO_ORIGINAL: cv2.aruco.DICT_ARUCO_ORIGINAL,
}


@dataclass
class CharucoDetectionResult:
    """Normalized ChArUco detection output across OpenCV 4.10+ / 5.x."""

    valid: bool
    charuco_corners: np.ndarray | None  # shape (N, 1, 2), float32
    charuco_ids: np.ndarray | None      # shape (N, 1), int32
    marker_corners: list[np.ndarray]
    marker_ids: np.ndarray | None       # shape (M, 1), int32
    corners_count: int
    markers_count: int
    collinear: bool = False


def get_aruco_dictionary(aruco_dict: str | ArucoDictionaryName) -> cv2.aruco.Dictionary:
    key = ArucoDictionaryName(aruco_dict)
    return cv2.aruco.getPredefinedDictionary(_ARUCO_DICT_MAP[key])


def create_charuco_board(
    squares_x: int,
    squares_y: int,
    square_size_m: float,
    marker_size_m: float,
    aruco_dict: str | ArucoDictionaryName = ArucoDictionaryName.DICT_5X5_100,
) -> cv2.aruco.CharucoBoard:
    dictionary = get_aruco_dictionary(aruco_dict)
    return cv2.aruco.CharucoBoard(
        (int(squares_x), int(squares_y)),
        float(square_size_m),
        float(marker_size_m),
        dictionary,
    )


def create_charuco_detector(board: cv2.aruco.CharucoBoard) -> cv2.aruco.CharucoDetector:
    charuco_params = cv2.aruco.CharucoParameters()
    charuco_params.tryRefineMarkers = True
    detector_params = cv2.aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.CharucoDetector(board, charuco_params, detector_params)


def effective_min_corners(squares_x: int, squares_y: int, requested_min: int = 6) -> int:
    max_possible = max(4, (squares_x - 1) * (squares_y - 1))
    return max(4, min(int(requested_min), max_possible))


def detect_charuco_board(
    image_bgr: np.ndarray,
    *,
    squares_x: int,
    squares_y: int,
    square_size_m: float,
    marker_size_m: float,
    aruco_dict: str | ArucoDictionaryName = ArucoDictionaryName.DICT_5X5_100,
    min_corners: int = 6,
    board: cv2.aruco.CharucoBoard | None = None,
    detector: cv2.aruco.CharucoDetector | None = None,
) -> CharucoDetectionResult:
    """Detect ArUco markers and interpolated sub-pixel ChArUco corners."""
    if board is None:
        board = create_charuco_board(squares_x, squares_y, square_size_m, marker_size_m, aruco_dict)
    if detector is None:
        detector = create_charuco_detector(board)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    raw_corners, raw_ids, raw_marker_corners, raw_marker_ids = detector.detectBoard(gray)

    marker_corners = [np.asarray(mc, dtype=np.float32) for mc in (raw_marker_corners or ())]
    marker_ids: np.ndarray | None = None
    markers_count = 0
    if raw_marker_ids is not None and len(raw_marker_ids) > 0:
        marker_ids = np.asarray(raw_marker_ids, dtype=np.int32).reshape(-1, 1)
        markers_count = int(marker_ids.shape[0])

    charuco_corners: np.ndarray | None = None
    charuco_ids: np.ndarray | None = None
    corners_count = 0
    collinear = False
    valid = False

    if raw_corners is not None and raw_ids is not None and len(raw_ids) > 0:
        charuco_ids = np.asarray(raw_ids, dtype=np.int32).reshape(-1, 1)
        charuco_corners = np.asarray(raw_corners, dtype=np.float32).reshape(-1, 1, 2)
        corners_count = int(charuco_ids.shape[0])
        min_req = effective_min_corners(squares_x, squares_y, min_corners)
        if corners_count >= min_req:
            collinear = bool(board.checkCharucoCornersCollinear(charuco_ids))
            valid = not collinear

    return CharucoDetectionResult(
        valid=valid,
        charuco_corners=charuco_corners,
        charuco_ids=charuco_ids,
        marker_corners=marker_corners,
        marker_ids=marker_ids,
        corners_count=corners_count,
        markers_count=markers_count,
        collinear=collinear,
    )


def match_charuco_object_image_points(
    board: cv2.aruco.CharucoBoard,
    detection: CharucoDetectionResult,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return matched (obj_points (N, 3) float32, img_points (N, 1, 2) float32) for calibrateCamera/solvePnP."""
    if not detection.valid or detection.charuco_corners is None or detection.charuco_ids is None:
        return None
    obj_pts, img_pts = board.matchImagePoints(detection.charuco_corners, detection.charuco_ids)
    if obj_pts is None or img_pts is None or len(obj_pts) < 4:
        return None
    return (
        np.asarray(obj_pts, dtype=np.float32).reshape(-1, 3),
        np.asarray(img_pts, dtype=np.float32).reshape(-1, 1, 2),
    )


def match_stereo_charuco_points(
    board: cv2.aruco.CharucoBoard,
    det_left: CharucoDetectionResult,
    det_right: CharucoDetectionResult,
    *,
    min_common_corners: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Intersect left and right ChArUco corner IDs to produce strictly 1-to-1 stereo correspondences.

    Unlike classic chessboards, ChArUco allows partial visibility in either view; intersecting by
    unique corner ID lets stereo calibration use all mutually visible non-collinear corners.
    """
    if (
        det_left.charuco_corners is None
        or det_left.charuco_ids is None
        or det_right.charuco_corners is None
        or det_right.charuco_ids is None
    ):
        return None

    ids_l = det_left.charuco_ids.reshape(-1)
    ids_r = det_right.charuco_ids.reshape(-1)
    common_ids = np.intersect1d(ids_l, ids_r)
    sx, sy = board.getChessboardSize()
    min_req = effective_min_corners(int(sx), int(sy), min_common_corners)
    if len(common_ids) < min_req:
        return None
    if board.checkCharucoCornersCollinear(common_ids.astype(np.int32).reshape(-1, 1)):
        return None

    idx_l = {int(cid): i for i, cid in enumerate(ids_l)}
    idx_r = {int(cid): i for i, cid in enumerate(ids_r)}
    all_board_corners = np.asarray(board.getChessboardCorners(), dtype=np.float32).reshape(-1, 3)

    obj_pts = np.array([all_board_corners[int(cid)] for cid in common_ids], dtype=np.float32)
    pts_l = np.array(
        [det_left.charuco_corners[idx_l[int(cid)], 0] for cid in common_ids], dtype=np.float32
    ).reshape(-1, 1, 2)
    pts_r = np.array(
        [det_right.charuco_corners[idx_r[int(cid)], 0] for cid in common_ids], dtype=np.float32
    ).reshape(-1, 1, 2)
    return obj_pts, pts_l, pts_r


def draw_charuco_overlay(image_bgr: np.ndarray, detection: CharucoDetectionResult) -> np.ndarray:
    """Draw detected ArUco markers and ChArUco corners on a BGR image in place."""
    if detection.marker_corners and detection.marker_ids is not None:
        cv2.aruco.drawDetectedMarkers(image_bgr, detection.marker_corners, detection.marker_ids)
    if (
        detection.charuco_corners is not None
        and detection.charuco_ids is not None
        and detection.corners_count > 0
    ):
        color = (0, 230, 120) if detection.valid else (0, 180, 255)
        cv2.aruco.drawDetectedCornersCharuco(
            image_bgr,
            detection.charuco_corners.reshape(-1, 1, 2),
            detection.charuco_ids.reshape(-1, 1),
            color,
        )
    return image_bgr


def generate_charuco_texture(
    squares_x: int,
    squares_y: int,
    square_size_m: float,
    marker_size_m: float,
    aruco_dict: str | ArucoDictionaryName = ArucoDictionaryName.DICT_5X5_100,
    *,
    px_per_square: int = 120,
    margin_px: int = 48,
) -> np.ndarray:
    """Generate a high-resolution grayscale ChArUco board texture image."""
    board = create_charuco_board(squares_x, squares_y, square_size_m, marker_size_m, aruco_dict)
    tex_w = int(squares_x * px_per_square + 2 * margin_px)
    tex_h = int(squares_y * px_per_square + 2 * margin_px)
    return board.generateImage((tex_w, tex_h), marginSize=margin_px, borderBits=1)


def generate_printable_charuco_png(
    squares_x: int,
    squares_y: int,
    square_size_m: float,
    marker_size_m: float,
    aruco_dict: str | ArucoDictionaryName = ArucoDictionaryName.DICT_5X5_100,
    *,
    px_per_square: int = 160,
) -> bytes:
    """Render a clean printable PNG of the configured ChArUco board with parameter caption."""
    margin = max(60, px_per_square // 2)
    board_gray = generate_charuco_texture(
        squares_x,
        squares_y,
        square_size_m,
        marker_size_m,
        aruco_dict,
        px_per_square=px_per_square,
        margin_px=margin,
    )
    footer_h = 56
    canvas = np.full((board_gray.shape[0] + footer_h, board_gray.shape[1]), 255, dtype=np.uint8)
    canvas[: board_gray.shape[0], :] = board_gray
    caption = (
        f"ReBot ChArUco {squares_x}x{squares_y} | "
        f"Square: {square_size_m * 1000:.1f}mm | "
        f"Marker: {marker_size_m * 1000:.1f}mm | "
        f"Dict: {ArucoDictionaryName(aruco_dict).value}"
    )
    cv2.putText(
        canvas,
        caption,
        (margin, board_gray.shape[0] + 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (40,),
        2,
        cv2.LINE_AA,
    )
    ok, encoded = cv2.imencode(".png", canvas)
    return encoded.tobytes() if ok else b""

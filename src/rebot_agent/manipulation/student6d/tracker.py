"""Point and box prompts, wrist-camera reprojection and mask propagation.

A local tracker_config.json can contain separate "onnx" and "rk1820" sections,
or configure a single backend at the top level. Example for a two-stage SAM:

    {"input_size": 1024, "image_encoder": "image_encoder.onnx",
     "mask_decoder": "mask_decoder.onnx", "names": {"image": "input_image",
     "image_embeddings": "image_embeddings", "point_coords": "point_coords",
     "point_labels": "point_labels", "masks": "masks", "scores": "iou_predictions"}}

input_size is a square side or [width, height]. ImageNet preprocessing, top-left
padding and NCHW are defaults. Set mean/std (0..255 units), layout, mask_size,
mask_threshold, num_points and decoder_inputs (ordered canonical names for
RKNN) to match the bundle. Optional memory_encoder.rknn takes embedding and
low-resolution mask, and returns the next decoder "memory" of memory_shape.

For model_type "fastsam", onnx_file / rknn_file identify a single raw
YOLO-seg graph. Both runtimes take centered, letterboxed RGB scaled to [0,1].

An rk1820_endpoint instead accepts POST JSON {jpeg: base64, points: [[x,y],...],
labels: [1,0,...]} in original pixels (SAM labels 2/3 for box). Return a JSON
object with an HxW "mask" in [0,1] and optional "confidence". For unix:///path
the worker serves HTTP POST /segment over that Unix domain socket.
"""

import base64
import http.client
import json
import math
import socket
import time
import warnings
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np

from .kinematics import array, normalized_intrinsics_from_hfov_np, quat_matrix
from .policy import resolve_core_mask


@dataclass
class TrackResult:
    mask: np.ndarray
    valid: bool
    confidence: float
    latency_ms: float
    backend: str
    bbox_xyxy: tuple[int, int, int, int] | None
    centroid_uv: tuple[float, float] | None
    area_px: int
    reproj_error_px: float | None = None
    rejected_reason: str | None = None

    def reject(self, reason: str) -> "TrackResult":
        return replace(self, valid=False, mask=np.zeros_like(self.mask), confidence=0.,
                       bbox_xyxy=None, centroid_uv=None, area_px=0, rejected_reason=reason)


def _convex_hull_2d(points):
    """Andrew's monotone chain, omitting collinear interior points."""
    points = sorted(set(map(tuple, points)))
    if len(points) <= 1:
        return points

    def chain(ordered):
        hull = []
        for x, y in ordered:
            while len(hull) >= 2:
                (ax, ay), (bx, by) = hull[-2:]
                if (bx - ax) * (y - ay) > (by - ay) * (x - ax):
                    break
                hull.pop()
            hull.append((x, y))
        return hull[:-1]

    return chain(points) + chain(reversed(points))


class WristCameraProjector:
    def __init__(self, width=320, height=180, hfov_deg=60., camera_mount_tilt_deg=34.46,
                 optical_center_in_end_m=(-.136, .0018, .110)):
        self.width, self.height = width, height
        self.cx, self.cy = width / 2, height / 2
        tilt = math.radians(camera_mount_tilt_deg)
        forward = np.array([math.cos(tilt), 0., -math.sin(tilt)])
        right = np.array([0., -1., 0.])
        self.R_cam_in_end = np.column_stack((right, np.cross(forward, right), forward))
        self.t_cam_in_end = array(optical_center_in_end_m, (3,))
        self.set_hfov(hfov_deg)

    def set_hfov(self, hfov_deg):
        fx, fy = normalized_intrinsics_from_hfov_np(hfov_deg, self.width, self.height)
        self.fx, self.fy = float(fx) * self.width, float(fy) * self.height
        self.hfov_deg = hfov_deg

    def gripper_mask(self, opening_m):
        """Project each B601 finger segment separately to preserve the gap between the tips."""
        half = float(np.clip(opening_m, 0., .085)) / 2.
        R_ce = self.R_cam_in_end.T
        t_ce = -R_ce @ self.t_cam_in_end
        img = np.zeros((self.height, self.width), dtype=np.uint8)
        for sign in (+1., -1.):
            inner = sign * max(0., half - .002)
            segments = (
                ((-.075, -.012), (inner, sign * (half + .016)), (-.014, .014)),
                ((-.145, -.060), (inner, sign * (half + .045)), (-.022, .024)),
            )
            for segment in segments:
                pts_e = np.array(list(product(*segment)))
                pts_c = pts_e @ R_ce.T + t_ce
                pts_c[:, 2] = np.maximum(pts_c[:, 2], .03)
                u = self.cx + self.fx * pts_c[:, 0] / pts_c[:, 2]
                v = self.cy + self.fy * pts_c[:, 1] / pts_c[:, 2]
                hull = np.asarray(_convex_hull_2d(zip(u, v, strict=True)), dtype=np.int32)
                cv2.fillPoly(img, [hull], 1)
        return np.asarray(img, dtype=bool)

    def pose(self, end, wrist):
        rotation = quat_matrix(wrist)
        return end + rotation @ self.t_cam_in_end, rotation @ self.R_cam_in_end

    def _ray(self, uv):
        return np.array([(uv[0] - self.cx) / self.fx, (uv[1] - self.cy) / self.fy, 1.])

    def unproject(self, uv, depth_m, end, wrist):
        origin, rotation = self.pose(end, wrist)
        return origin + rotation @ (self._ray(uv) * depth_m)

    def depth_of(self, world, end, wrist):
        """Optical-axis depth of a world point, in meters from the camera."""
        origin, rotation = self.pose(end, wrist)
        depth = float((rotation.T @ (array(world, (3,)) - origin))[2])
        return depth if .05 <= depth < math.inf else None

    def plane_depth(self, uv, plane_z_world, end, wrist, *, min_depth=.10, max_depth=.90):
        """Intersect a downward viewing ray with a horizontal surface."""
        origin, rotation = self.pose(end, wrist)
        ray = rotation @ self._ray(uv)
        if ray[2] >= -1e-4:
            return None
        t = (plane_z_world - origin[2]) / ray[2]
        if t <= 0:
            return None
        depth = float((rotation.T @ (ray * t))[2])
        return depth if min_depth <= depth <= max_depth else None

    def project(self, world, end, wrist):
        origin, rotation = self.pose(end, wrist)
        x, y, depth = rotation.T @ (world - origin)
        if depth <= 1e-8:
            return None
        return float(self.cx + self.fx*x/depth), float(self.cy + self.fy*y/depth)


class FKReprojectionGate:
    """Keep a world point from the last *accepted* observation, including its intrinsics."""
    def __init__(self, projector=None, max_jump_px=48.):
        self.projector = projector or WristCameraProjector()
        if not 0 < max_jump_px < math.inf:
            raise ValueError("Invalid reprojection threshold")
        self.max_jump_px = max_jump_px
        self.reset()

    def reset(self):
        self.world = None

    def predict(self, end, wrist):
        if self.world is not None:
            return self.projector.project(self.world, end, wrist)

    def update(
        self, result: TrackResult, end: np.ndarray, wrist: np.ndarray,
        depth_m: float = .32, *, allow_motion: bool = False,
    ) -> TrackResult:
        if not result.valid:
            return result
        if self.world is not None:
            pred = self.predict(end, wrist)
            if pred is None:
                if not allow_motion:
                    return result.reject("fk_reproj_jump")
            else:
                error = math.dist(pred, result.centroid_uv)
                result = replace(result, reproj_error_px=error)
                if not allow_motion and not error <= self.max_jump_px:
                    return result.reject("fk_reproj_jump")
        if depth_m is None or not 0 < depth_m < math.inf:
            depth_m = .32
        self.world = self.projector.unproject(result.centroid_uv, depth_m, end, wrist)
        return result


def _point(frame, x, y):
    h, w = frame.shape[:2]
    return min(w-1, max(0, round(x))), min(h-1, max(0, round(y)))


def _box(frame, x1, y1, x2, y2):
    x1, y1 = _point(frame, x1, y1)
    x2, y2 = _point(frame, x2, y2)
    if x1 == x2 or y1 == y2:
        raise ValueError("Empty target box")
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def _config(root, runtime):
    cfg = json.loads((root / "tracker_config.json").read_text())
    if not isinstance(cfg, dict):
        raise ValueError("Invalid tracker_config.json")
    sections = ("rknn", "rk1820") if runtime in ("rknn", "rk1820") else ("onnx",)
    for key in sections:
        if not isinstance(cfg.get(key, {}), dict):
            raise ValueError(f"Invalid {key} tracker configuration")
        cfg.update(cfg.get(key, {}))
    kind = str(cfg.get("model_type", "mobilesam")).lower()
    if kind not in ("fastsam", "mobilesam", "edgetam", "sam"):
        raise ValueError(f"Unknown tracker model_type {kind}")
    cfg["model_type"] = kind
    return cfg


def _endpoint(cfg, runtime):
    if runtime == "onnx" or cfg["model_type"] == "fastsam" or not cfg.get("rk1820_endpoint"):
        return None
    endpoint = cfg["rk1820_endpoint"]
    if isinstance(endpoint, str):
        url = urlsplit(endpoint)
        if (url.scheme == "unix" and url.path) or (url.scheme in ("http", "https") and url.hostname):
            return endpoint
    raise ValueError("Invalid rk1820_endpoint")


def _input_size(cfg):
    size = cfg.get("input_size")
    if isinstance(size, int):
        size = [size, size]
    if not isinstance(size, list) or len(size) != 2 or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in size):
        raise ValueError("tracker_config.json requires input_size as side or [width, height]")
    return size


def _weights(root, cfg, runtime, key):
    ext = ".onnx" if runtime == "onnx" else ".rknn"
    name = cfg.get(key)
    if name is None:
        stem = "fastsam" if key.endswith("_file") else key
        matches = list(root.glob(stem + "_*" + ext))
        name = stem + ext
        if not (root / name).is_file() and len(matches) == 1:
            name = matches[0].name
    if not isinstance(name, str) or not name.endswith(ext):
        raise ValueError(f"{key} must specify a {ext} file")
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing {runtime} tracker weights: {path}")
    return str(path)


def _onnx_session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def _rknn_model(path, cfg, core_mask=None):
    from rknnlite.api import RKNNLite

    options = dict(cfg.get("runtime", {}))
    options["core_mask"] = resolve_core_mask(RKNNLite, core_mask)
    model = RKNNLite(verbose=False)
    try:
        if model.load_rknn(path) != 0 or model.init_runtime(**options) != 0:
            raise RuntimeError(f"RKNN failed to initialize {path}")
        return model
    except BaseException:
        model.release()
        raise


class BaseMaskTracker:
    def __init__(self, min_visible_pixels=24):
        self.set_min_visible_pixels(min_visible_pixels)
        self.reset()

    def set_min_visible_pixels(self, min_visible_pixels):
        if min_visible_pixels < 1:
            raise ValueError("Minimum visible area must be positive")
        self.min_visible_pixels = min_visible_pixels

    def reset(self):
        self.last = None

    def close(self):
        self.reset()

    def track(self, frame_rgb_u8, *, fk_pred_uv=None, exclude_mask=None):
        raise NotImplementedError

    def _result(self, start, mask, confidence=1., reason=None):
        ys, xs = np.nonzero(mask > .5)
        area = len(xs)
        if area < self.min_visible_pixels:
            reason = reason or "mask_too_small"
        if reason:
            return TrackResult(np.zeros(mask.shape, np.float32), False, 0., (time.perf_counter()-start)*1000,
                               self.backend, None, None, 0, rejected_reason=reason)
        bbox = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        center = float(xs.mean()), float(ys.mean())
        return TrackResult(mask.astype(np.float32, copy=False), True, float(confidence),
                           (time.perf_counter()-start)*1000, self.backend, bbox, center, area)


def _component(binary, x, y):
    """Four-connected flood fill over horizontal runs, avoiding a Python loop per pixel."""
    filled = np.zeros_like(binary)
    if not binary[y, x]:
        return filled
    edges = np.diff(binary, axis=1, prepend=False, append=False)
    rows, cols = np.nonzero(edges)
    runs = {}
    for row, (a, b) in zip(rows[::2].tolist(), cols.reshape(-1, 2).tolist(), strict=True):
        runs.setdefault(row, set()).add((a, b))
    pending = [(y, x, x+1)]
    while pending:
        row, a, b = pending.pop()
        for run in tuple(runs.get(row, ())):
            left, right = run
            if left < b and right > a:
                runs[row].remove(run)
                filled[row, left:right] = True
                pending.extend(((row-1, left, right), (row+1, left, right)))
    return filled


def _features(rgb):
    raw = rgb.astype(np.float32)
    chroma = raw * (255 / np.maximum(raw.sum(axis=-1, keepdims=True), 32))
    return np.concatenate((raw, chroma), axis=-1)


def _distance(features, prototype):
    delta = features - prototype
    return np.einsum("...i,...i->...", delta, delta)


def _template(frame, bbox):
    x1, y1, x2, y2 = bbox
    patch = cv2.resize(frame[y1:y2+1, x1:x2+1], (12, 12), interpolation=cv2.INTER_LINEAR)
    values = np.asarray(patch, dtype=np.float32)
    return (values - values.mean()) / max(8., float(values.std()))


class ColorContourFallbackTracker(BaseMaskTracker):
    backend = "fallback"
    model_type = "fallback"
    model_name = "fallback (color)"

    def reset(self):
        super().reset()
        self.initial = self.prototype = self.template = None
        self.init_area = 0

    def _initialize(self, frame, binary, start):
        self.reset()
        result = self._result(start, binary)
        if result.valid:
            colors = _features(frame[binary])
            self.prototype = colors.mean(axis=0)
            self.covariance = np.cov(colors.T) if len(colors) > 1 else np.zeros((6, 6))
            self.tolerance = min(110., 48. + 2.5 * math.sqrt(self.covariance.trace()))
            self.template = _template(frame, result.bbox_xyxy)
            self.initial = self.last = result
            self.init_area = result.area_px
            result.latency_ms = (time.perf_counter()-start)*1000
        return result

    def init_point(self, frame_rgb_u8, x_px, y_px, *, fg_points=None, bg_points=None):
        start = time.perf_counter()
        frame = frame_rgb_u8
        x, y = _point(frame, x_px, y_px)
        h, w = frame.shape[:2]
        radius = max(16, round(min(h, w) * .45))
        x0, y0 = max(0, x-radius), max(0, y-radius)
        roi = frame[y0:y+radius+1, x0:x+radius+1]
        features = _features(roi)
        yy, xx = np.ogrid[y0:y0+roi.shape[0], x0:x0+roi.shape[1]]
        limits = (xx-x)**2 + (yy-y)**2 <= radius**2
        mask = np.zeros((h, w), bool)
        seeds = {(x, y), *(_point(frame, *p) for p in (fg_points or ()))}
        for sx, sy in seeds:
            if not (x0 <= sx < x0+roi.shape[1] and y0 <= sy < y0+roi.shape[0]):
                continue
            proto = _features(frame[sy, sx])
            patch = frame[max(0, sy-2):sy+3, max(0, sx-2):sx+3]
            deviation = np.sqrt(np.median(_distance(_features(patch), proto)))
            dist = _distance(features, proto)
            match = limits & (dist <= min(95., 48.+2.5*deviation)**2)
            for point in bg_points or ():
                bx, by = _point(frame, *point)
                negative = _features(frame[by, bx])
                if np.linalg.norm(negative - proto) > 20.:
                    match &= dist < _distance(features, negative)
                else:
                    match &= (xx-sx)**2+(yy-sy)**2 < (xx-bx)**2+(yy-by)**2
                match &= (xx-bx)**2+(yy-by)**2 > 4
            mask[y0:y0+len(roi), x0:x0+roi.shape[1]] |= _component(match, sx-x0, sy-y0)
        # Refuse a textureless tabletop clipped mostly by the search disk.
        if mask.sum() > .85 * limits.sum():
            mask.fill(False)
        return self._initialize(frame, mask, start)

    def init_box(self, frame_rgb_u8, x1, y1, x2, y2):
        start = time.perf_counter()
        frame = frame_rgb_u8
        x1, y1, x2, y2 = _box(frame, x1, y1, x2, y2)
        region = np.zeros(frame.shape[:2], bool)
        region[y1:y2+1, x1:x2+1] = True
        ring = np.zeros_like(region)
        ring[max(0, y1-5):y2+6, max(0, x1-5):x2+6] = True
        colors = _features(frame[ring & ~region])
        crop = _features(frame[y1:y2+1, x1:x2+1])
        if not len(colors):
            colors = np.concatenate((crop[0], crop[-1], crop[:, 0], crop[:, -1]))
        background = np.median(colors, axis=0)
        tolerance = max(32., 3.*math.sqrt(np.median(_distance(colors, background))))
        candidate = _distance(crop, background) > tolerance**2
        ys, xs = np.nonzero(candidate)
        region.fill(False)
        if len(xs):
            best = ((2*xs+x1-x2)**2 + (2*ys+y1-y2)**2).argmin()
            region[y1:y2+1, x1:x2+1] = _component(candidate, xs[best], ys[best])
        return self._initialize(frame, region, start)

    def track(self, frame_rgb_u8, *, fk_pred_uv=None, exclude_mask=None):
        start = time.perf_counter()
        frame = frame_rgb_u8
        mask = np.zeros(frame.shape[:2], bool)
        if self.last is None:
            return self._result(start, mask, reason="no_target")
        x, y = _point(frame, *(fk_pred_uv if fk_pred_uv is not None else self.last.centroid_uv))
        a, b, c, d = self.last.bbox_xyxy
        radius = max(32, int(.7 * max(c-a, d-b)) + 20)
        x0, y0 = max(0, x-radius), max(0, y-radius)
        roi = frame[y0:y+radius+1, x0:x+radius+1]
        dist = _distance(_features(roi), self.prototype)
        match = dist < self.tolerance**2
        # 3x3 majority removes isolated responses and fills small holes.
        padded = np.pad(match, 1).astype(np.uint8)
        h, w = match.shape
        match = sum(padded[i:i+h, j:j+w] for i in range(3) for j in range(3)) >= 5
        ys, xs = np.nonzero(match)
        if not len(xs):
            return self._result(start, mask, reason="target_lost")
        best = ((xs+x0-x)**2 + (ys+y0-y)**2 + .01*dist[ys, xs]).argmin()
        mask[y0:y0+h, x0:x0+w] = _component(match, xs[best], ys[best])
        result = self._result(start, mask)
        if result.valid:
            left, top, right, bottom = result.bbox_xyxy
            aspect = ((right-left+1)*(d-b+1))/((bottom-top+1)*(c-a+1))
            scale = result.area_px / self.last.area_px
            current = _template(frame, result.bbox_xyxy)
            similarity = math.exp(-.5 * float(np.mean((current - self.template)**2)))
            if not (.25 <= scale <= 4. and result.area_px <= 16*self.init_area
                    and .3 <= aspect <= 3.3 and similarity >= .12):
                return result.reject("unstable_mask")
            if similarity >= .35:
                self.template = .85*self.template + .15*current
                self.prototype = .85*self.prototype + .15*_features(frame[mask]).mean(axis=0)
            result.confidence = similarity * min(scale, 1./scale)**.25
            result.latency_ms = (time.perf_counter()-start)*1000
            self.last = result
        return result


def _nms(boxes, scores, iou_thresh, max_det):
    """Greedy class-agnostic NMS on xyxy boxes in network pixels."""
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    order = np.argsort(-scores)
    keep = []
    while len(order) and len(keep) < max_det:
        i, rest = order[0], order[1:]
        keep.append(i)
        overlap = np.minimum(boxes[i, 2:], boxes[rest, 2:]) - np.maximum(boxes[i, :2], boxes[rest, :2])
        intersection = np.maximum(overlap, 0.).prod(axis=1)
        order = rest[intersection <= iou_thresh * (areas[i] + areas[rest] - intersection)]
    return keep


def _appearance(frame, mask):
    """RGB and HSV statistics plus chromaticity stable under exposure changes."""
    rgb = frame[mask > .5].astype(np.float32) / 255.
    r, g, b = rgb.T
    value = rgb.max(axis=1)
    delta = value - rgb.min(axis=1)
    span = np.maximum(delta, 1e-6)
    hue = np.where(value == r, (g-b)/span, np.where(value == g, 2+(b-r)/span, 4+(r-g)/span))
    hue *= np.pi/3
    saturation = delta / np.maximum(value, 1e-6)
    hsv = [(np.cos(hue)*saturation).mean(), (np.sin(hue)*saturation).mean(),
           saturation.mean(), value.mean()]
    chroma = rgb / np.maximum(r + g + b, 1e-4)[:, None]
    return np.concatenate((rgb.mean(axis=0), rgb.std(axis=0), hsv, 1.8 * chroma.mean(axis=0)))


def _mask_aspect(mask):
    """Ratio of principal-axis lengths, independent of wrist rotation."""
    ys, xs = np.nonzero(mask > .5)
    if len(xs) < 4:
        return 1.
    evals = np.linalg.eigvalsh(np.cov(xs, ys, ddof=0))
    lam_min = max(1., float(evals[0]))
    lam_max = max(lam_min, float(evals[1]))
    return float(math.sqrt(lam_max / lam_min))


def _shift_mask(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Translate a previous observation without wrapping at the frame edges."""
    h, w = mask.shape
    shifted = np.zeros_like(mask)
    if abs(dx) < w and abs(dy) < h:
        left, top = max(0, dx), max(0, dy)
        right, bottom = min(w, w+dx), min(h, h+dy)
        shifted[top:bottom, left:right] = mask[top-dy:bottom-dy, left-dx:right-dx]
    return shifted


class FastSAMTracker(BaseMaskTracker):
    """One segmentation pass per distinct frame, with prompt and temporal association on the CPU."""
    model_type = "fastsam"

    def __init__(self, model_dir, runtime="onnx", min_visible_pixels=24, *, core_mask=None):
        super().__init__(min_visible_pixels)
        if runtime not in ("onnx", "rknn"):
            raise ValueError("FastSAM requires onnx or rknn")
        self.backend = self.runtime = runtime
        self.model_name = f"fastsam ({runtime})"
        root = Path(model_dir)
        cfg = _config(root, runtime)
        self.width, self.height = _input_size(cfg)
        self.nm = int(cfg.get("num_mask_protos", 32))
        self.conf_thresh = float(cfg.get("conf_thresh", .25))
        self.iou_thresh = float(cfg.get("iou_thresh", .7))
        self.max_det = int(cfg.get("max_det", 64))
        self.match_thresh = float(cfg.get("match_thresh", .40))
        if self.nm < 1 or self.max_det < 1 or not all(
                0 <= x <= 1 for x in (self.conf_thresh, self.iou_thresh, self.match_thresh)):
            raise ValueError("Invalid FastSAM thresholds or dimensions")
        path = _weights(root, cfg, runtime, runtime + "_file")
        if runtime == "onnx":
            self.model = _onnx_session(path)
            self.input_name = self.model.get_inputs()[0].name
        else:
            self.model = _rknn_model(path, cfg, core_mask)

    def close(self):
        if self.runtime == "rknn" and self.model is not None:
            self.model.release()
        self.model = None
        super().close()

    def reset(self):
        self._clear_target()
        self.cached_frame = None
        self.instances = []

    def _clear_target(self):
        # Re-prompting the same frame can still reuse its full set of masks.
        super().reset()
        self.prototype = self.init_prototype = self.init_template = None
        self.init_aspect = None
        self.init_area = self.misses = 0

    def _forward(self, image):
        # The exported RKNN has identity preprocessing. Normalize exactly once here.
        pixels = np.asarray(image, np.float32)[None] / 255.
        if self.runtime == "rknn":
            outputs = self.model.inference(inputs=[pixels], data_format=["nhwc"])
        else:
            pixels = np.ascontiguousarray(pixels.transpose(0, 3, 1, 2))
            outputs = self.model.run(None, {self.input_name: pixels})
        if not outputs or len(outputs) != 2:
            raise RuntimeError("FastSAM requires raw predictions and prototypes")
        preds, protos = sorted((np.asarray(x, np.float32) for x in outputs), key=lambda x: x.ndim)
        if (preds.ndim != 3 or preds.shape[0] != 1 or preds.shape[1] <= self.nm+4
                or protos.ndim != 4 or protos.shape[:2] != (1, self.nm)
                or not np.isfinite(preds).all() or not np.isfinite(protos).all()):
            raise ValueError("Invalid FastSAM outputs")
        return preds[0].T, protos[0]

    def _detect(self, frame, start, *, focus_uv=None, focus_radius_px=None, max_decode=None):
        if focus_uv is None and np.array_equal(frame, self.cached_frame):
            return self.instances
        h, w = frame.shape[:2]
        ratio = min(self.width/w, self.height/h)
        rw, rh = round(w*ratio), round(h*ratio)
        left, top = (self.width-rw)//2, (self.height-rh)//2
        image = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        image[top:top+rh, left:left+rw] = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
        rows, proto = self._forward(image)
        scores = rows[:, 4:-self.nm].max(axis=1)
        ok = (scores >= self.conf_thresh) & (rows[:, 2:4] > 0).all(axis=1)
        rows, scores = rows[ok], scores[ok]
        half = rows[:, 2:4] * .5
        boxes = np.concatenate((rows[:, :2]-half, rows[:, :2]+half), axis=1)
        keep = _nms(boxes, scores, self.iou_thresh, self.max_det)
        if focus_uv is not None and keep:
            # Undo the rounded letterbox transform before measuring distances in camera pixels.
            corners = (boxes[keep].reshape(-1, 2, 2) - (left, top)) * (w/rw, h/rh)
            clipped = np.clip(corners, (0, 0), (w, h))
            foreground = np.prod(clipped[:, 1] - clipped[:, 0], axis=1) < .65 * w * h
            if foreground.any():
                keep = np.asarray(keep)[foreground]
                corners = corners[foreground]
            nearest = np.clip(focus_uv, corners[:, 0], corners[:, 1])
            distance = np.linalg.norm(nearest - focus_uv, axis=1)
            center = np.linalg.norm(corners.mean(axis=1) - focus_uv, axis=1)
            order = np.argsort(distance + center, kind="stable")
            if focus_radius_px is not None:
                nearby = order[distance[order] <= focus_radius_px]
                # A bounded reacquisition must stay local even if the search region is empty.
                if len(nearby) or self.misses:
                    order = nearby
            limit = 6 if max_decode is None else max_decode
            keep = [keep[i] for i in order[:limit]]
        nm, mh, mw = proto.shape
        logits = (rows[keep, -nm:] @ proto.reshape(nm, -1)).reshape(len(keep), mh, mw)
        masks = 1. / (1. + np.exp(-logits.clip(-80, 80)))
        sx, sy = mw/self.width, mh/self.height
        yy, xx = np.ogrid[:mh, :mw]
        # Keep partial proto cells, then clip precisely at the original pixel centers.
        u = left + (np.arange(w)+.5)*(rw/w)
        v = top + (np.arange(h)+.5)*(rh/h)
        grid_x, grid_y = np.meshgrid((u*sx - .5).astype(np.float32), (v*sy - .5).astype(np.float32))
        instances = []
        for i, mask in zip(keep, masks, strict=True):
            x1, y1, x2, y2 = boxes[i]
            mask *= (xx+1 > x1*sx) & (xx < x2*sx) & (yy+1 > y1*sy) & (yy < y2*sy)
            # Sample fractional prototype coordinates to undo letterbox padding.
            plane = cv2.remap(mask, grid_x, grid_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            binary = np.asarray(plane) > .5
            binary &= (u >= x1) & (u < x2)
            binary &= ((v >= y1) & (v < y2))[:, None]
            result = self._result(start, binary, scores[i])
            if result.valid:
                instances.append(result)
        if focus_uv is None:
            self.cached_frame, self.instances = frame.copy(), instances
        return instances

    def _accept(self, frame, start, result, feature=None, *, update_proto=True):
        if result is None:
            if self.last is not None:
                self.misses += 1
            return self._result(start, np.zeros(frame.shape[:2], bool), reason="target_lost")
        if feature is None:
            self.prototype = _appearance(frame, result.mask)
            self.init_prototype = self.prototype.copy()
            self.init_template = _template(frame, result.bbox_xyxy)
            self.init_area = result.area_px
            self.init_aspect = _mask_aspect(result.mask)
        elif update_proto:
            self.prototype = .70*self.prototype + .15*self.init_prototype + .15*feature
        self.misses = 0
        self.last = replace(result, latency_ms=(time.perf_counter()-start)*1000)
        return self.last

    def init_point(self, frame, x, y, fg_points=None, bg_points=None):
        start = time.perf_counter()
        self._clear_target()
        x, y = _point(frame, x, y)
        fg = {_point(frame, *p) for p in (fg_points or ())} - {(x, y)}
        bg = {_point(frame, *p) for p in (bg_points or ())}
        choices = []
        for obj in self._detect(frame, start):
            mask = obj.mask
            if obj.area_px >= .65*mask.size or any(not mask[v, u] for u, v in fg):
                continue
            outside = not mask[y, x]
            distance = 0.
            if outside:
                ys, xs = np.nonzero(mask)
                distance = min(math.dist((x, y), obj.centroid_uv), math.sqrt(((xs-x)**2 + (ys-y)**2).min()))
                if distance > 24:
                    continue
            negatives = sum(bool(mask[v, u]) for u, v in bg)
            choices.append(((outside, distance, negatives, obj.area_px, -obj.confidence), obj))
        if not choices:
            return self._accept(frame, start, None)
        (outside, _, negatives, _, _), best = min(choices, key=lambda item: item[0])
        if not outside and best.confidence < .50:
            # A weak sub-part can be nested inside a confident whole-object mask.
            whole = (obj for (out, _, neg, _, _), obj in choices
                     if not out and neg <= negatives and obj.confidence >= .65
                     and obj.area_px <= 2.2 * best.area_px and obj.area_px < .40 * obj.mask.size)
            best = min(whole, key=lambda obj: obj.area_px, default=best)
        return self._accept(frame, start, best)

    def init_box(self, frame, x1, y1, x2, y2):
        start = time.perf_counter()
        self._clear_target()
        x1, y1, x2, y2 = _box(frame, x1, y1, x2, y2)
        box_area = (x2-x1+1)*(y2-y1+1)
        best, best_iou = None, 0.
        for obj in self._detect(frame, start):
            if obj.area_px > .75*obj.mask.size:
                continue
            overlap = np.count_nonzero(obj.mask[y1:y2+1, x1:x2+1])
            iou = overlap / (obj.area_px + box_area - overlap)
            if iou > best_iou:
                best, best_iou = obj, iou
        return self._accept(frame, start, best)

    def track(self, frame, fk_pred_uv=None, *, exclude_mask=None):
        start = time.perf_counter()
        if exclude_mask is not None:
            exclude_mask = np.asarray(exclude_mask, dtype=bool)
            if exclude_mask.shape != frame.shape[:2]:
                raise ValueError("exclude_mask must match the frame height and width")
        last = self.last
        if last is None:
            return self._result(start, np.zeros(frame.shape[:2], bool), reason="no_target")
        pred = last.centroid_uv if fk_pred_uv is None else fk_pred_uv
        refs = [(last.centroid_uv, 1.)] if fk_pred_uv is None else [(pred, 1.), (last.centroid_uv, .92)]
        diagonal = math.hypot(*frame.shape[:2])
        reacquire = self.misses > 0
        if reacquire:
            max_reacq_px, radius, limit = (75., 95., 12) if self.misses < 3 else (115., 135., 16)
            min_scale, max_scale = .30, 3.5
            min_color, min_init_color = .64, .52
            threshold, update_threshold = .60, .68
        else:
            x1, y1, x2, y2 = last.bbox_xyxy
            span = max(x2-x1+1, y2-y1+1)
            radius, limit = max(90., 1.5 * span), 10
            max_step_px = max(55., .85 * span)
            min_scale, max_scale = .25, 3.5
            min_color, min_init_color = .35, .25
            threshold, update_threshold = self.match_thresh, .55
            # Translate once per reference, including clipping at the image edges.
            references = []
            for uv, weight in refs:
                dx, dy = (round(a-b) for a, b in zip(uv, last.centroid_uv, strict=True))
                mask = _shift_mask(last.mask, dx, dy) if dx or dy else last.mask
                references.append((uv, weight, mask, np.count_nonzero(mask)))

        best, feature, best_score, best_match_iou = None, None, threshold, 0.
        for obj in self._detect(frame, start, focus_uv=pred, focus_radius_px=radius, max_decode=limit):
            if obj.area_px / obj.mask.size >= .55:
                continue
            if exclude_mask is not None:
                overlap = np.count_nonzero((obj.mask > .5) & exclude_mask)
                if overlap / max(1, obj.area_px) >= .45:
                    continue
            scale_last = obj.area_px / last.area_px
            if not (min_scale <= scale_last <= max_scale):
                continue
            # A box inside the decode radius can still have a distant mask centroid.
            min_dist_px = min(math.dist(uv, obj.centroid_uv) for uv, _ in refs)
            if reacquire and min_dist_px > max_reacq_px:
                continue

            color = _appearance(frame, obj.mask)
            sim_cur = math.exp(-1.5 * float(np.sum((color - self.prototype)**2)))
            sim_init = math.exp(-1.5 * float(np.sum((color - self.init_prototype)**2)))
            color_sim = .5 * (sim_cur + sim_init)
            if color_sim < min_color or sim_init < min_init_color:
                continue
            tpl = _template(frame, obj.bbox_xyxy)
            tpl_sim = math.exp(-.35 * float(np.mean((tpl - self.init_template)**2)))
            cand_aspect = _mask_aspect(obj.mask)
            shape_sim = math.exp(-1.2 * math.log(max(cand_aspect, 1.) / max(self.init_aspect or 1., 1.))**2)
            app_sim = .65 * color_sim + .20 * tpl_sim + .15 * shape_sim
            scale_init = obj.area_px / self.init_area
            size = math.exp(-.5 * min(math.log(scale_last)**2, math.log(scale_init)**2))
            best_iou = 0.
            if reacquire:
                if app_sim < .62:
                    continue
                distance = min_dist_px / diagonal
                proximity = math.exp(-.5 * (distance / .28)**2)
                score = .55*app_sim + .25*proximity + .12*size + .08*obj.confidence
            else:
                best_geom = 0.
                for uv, weight, mask, area in references:
                    overlap = np.count_nonzero(mask * obj.mask)
                    iou = overlap / (area + obj.area_px - overlap)
                    best_iou = max(best_iou, iou)
                    distance = math.dist(uv, obj.centroid_uv) / diagonal
                    proximity = math.exp(-.5 * (distance / .14)**2)
                    geom = weight * (.34*proximity + .30*iou + .07*size + .03*obj.confidence)
                    best_geom = max(best_geom, geom)
                if best_iou < .02 and min_dist_px > max_step_px:
                    continue
                if best_iou < .05 and (not (.35 <= scale_last <= 2.8) or color_sim < .48
                                       or sim_init < .40 or app_sim < .54):
                    continue
                score = best_geom * (.55 + .45*app_sim) + .26*app_sim
            if score >= best_score:
                best, feature, best_score, best_match_iou = obj, color, score, best_iou
        update_proto = not reacquire and best_score >= update_threshold and best_match_iou >= .15
        return self._accept(frame, start, best, feature, update_proto=update_proto)


class _PromptTracker(BaseMaskTracker):
    """Shared SAM preprocessing and prompt propagation for ONNX and RKNN."""
    def __init__(self, model_dir, min_visible_pixels=24, *, core_mask=None):
        super().__init__(min_visible_pixels)
        self.core_mask = core_mask
        if model_dir is None:
            raise ValueError(f"{self.backend} needs a tracker model directory")
        self.root = Path(model_dir)
        self.cfg = cfg = _config(self.root, self.backend)
        self.model_type = cfg["model_type"]
        self.endpoint = _endpoint(cfg, self.backend)
        runtime = "rknn" if self.backend == "rk1820" and not self.endpoint else self.backend
        self.model_name = f"{self.model_type} ({runtime})"
        if self.endpoint:
            return
        self.width, self.height = _input_size(cfg)
        self.layout = cfg.get("layout", "nchw").lower()
        self.names = cfg.get("names", {})
        self.mean = array(cfg.get("mean", [123.675, 116.28, 103.53]), (3,), np.float32)
        self.std = array(cfg.get("std", [58.395, 57.12, 57.375]), (3,), np.float32)
        if self.layout not in ("nchw", "nhwc") or min(self.std) <= 0 or not isinstance(self.names, dict):
            raise ValueError("Invalid tracker layout, normalization or I/O names")
        self.num_points = cfg.get("num_points")
        if self.num_points is not None and (not isinstance(self.num_points, int) or isinstance(self.num_points, bool) or self.num_points < 1):
            raise ValueError("Invalid num_points")
        self._load()

    def reset(self):
        super().reset()
        self.cached_frame = self.embedding = self.memory = None

    def _path(self, key):
        return _weights(self.root, self.cfg, self.backend, key)

    def init_point(self, frame_rgb_u8, x_px, y_px, *, fg_points=None, bg_points=None):
        fg = list(dict.fromkeys([_point(frame_rgb_u8, x_px, y_px), *map(tuple, fg_points or ())]))
        bg = list(bg_points or ())
        return self._segment(frame_rgb_u8, fg + bg, [1]*len(fg) + [0]*len(bg), True)

    def init_box(self, frame_rgb_u8, x1, y1, x2, y2):
        x1, y1, x2, y2 = _box(frame_rgb_u8, x1, y1, x2, y2)
        return self._segment(frame_rgb_u8, [(x1, y1), (x2, y2)], [2, 3], True)

    def track(self, frame_rgb_u8, *, fk_pred_uv=None, exclude_mask=None):
        if self.last is None:
            return self._result(time.perf_counter(), np.zeros(frame_rgb_u8.shape[:2]), reason="no_target")
        points = [self.last.centroid_uv]
        if fk_pred_uv is not None:
            points.insert(0, _point(frame_rgb_u8, *fk_pred_uv))
        return self._segment(frame_rgb_u8, points, [1]*len(points), False)

    def _segment(self, frame, points, labels, init):
        start = time.perf_counter()
        if init:
            self.last = self.memory = None
        if self.endpoint:
            mask, score = self._remote(frame, points, labels)
        else:
            mask, score, plane = self._local(frame, points, labels, init)
        if not math.isfinite(score):
            raise ValueError("Invalid tracker confidence")
        result = self._result(start, mask, np.clip(score, 0., 1.))
        if result.valid:
            if not self.endpoint:
                self._remember(plane)
            self.last = result
        elif not init:
            result.rejected_reason = "target_lost"
        return result

    def _local(self, frame, points, labels, init):
        h, w = frame.shape[:2]
        scale = min(self.width/w, self.height/h)
        rw, rh = round(w*scale), round(h*scale)
        if not np.array_equal(frame, self.cached_frame):
            resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
            image = np.zeros((1, self.height, self.width, 3), np.float32)
            image[0, :rh, :rw] = (np.asarray(resized) - self.mean) / self.std
            if self.layout == "nchw":
                image = np.ascontiguousarray(image.transpose(0, 3, 1, 2))
            self.embedding = self._encode(image)
            self.cached_frame = frame.copy()

        count = self.num_points or len(points)
        if len(points) > count and init:
            raise ValueError(f"Decoder accepts at most {count} prompt points")
        coords = np.zeros((1, count, 2), np.float32)
        classes = np.full((1, count), -1., np.float32)
        used = min(len(points), count)
        coords[0, :used] = np.asarray(points[:used]) * [rw/w, rh/h]
        classes[0, :used] = labels[:used]
        feed = dict(image_embeddings=self.embedding, point_coords=coords, point_labels=classes)
        if "mask_input" in self.order:
            side = self.cfg.get("mask_size", 256)
            feed["mask_input"] = np.zeros((1, 1, side, side), np.float32)
            if self.last is not None:
                prior = cv2.resize(self.last.mask, (round(side*rw/self.width), round(side*rh/self.height)),
                                   interpolation=cv2.INTER_LINEAR)
                feed["mask_input"][0, 0, :prior.shape[0], :prior.shape[1]] = 12.*prior - 6.
        if "has_mask_input" in self.order:
            feed["has_mask_input"] = np.array([self.last is not None], np.float32)
        if "orig_im_size" in self.order:
            feed["orig_im_size"] = np.array([h, w], np.float32)
        masks, scores = self._decode(feed)
        masks = np.asarray(masks, dtype=np.float32)
        if masks.ndim < 2 or not np.isfinite(masks).all():
            raise ValueError("Invalid decoder masks")
        masks = masks.reshape(-1, *masks.shape[-2:])
        scores = np.ones(len(masks)) if scores is None else array(np.ravel(scores), (len(masks),))
        index = int(scores.argmax())
        plane = masks[index]
        if plane.shape != (h, w):
            mh, mw = plane.shape
            crop = plane[:round(mh*rh/self.height), :round(mw*rw/self.width)]
            plane = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
        return plane > self.cfg.get("mask_threshold", 0.), float(scores[index]), masks[index]

    def _remember(self, plane):
        pass


class ONNXMaskTracker(_PromptTracker):
    backend = "onnx"

    def _load(self):
        encoder, decoder = self._path("image_encoder"), self._path("mask_decoder")
        self.encoder, self.decoder = _onnx_session(encoder), _onnx_session(decoder)
        self.input_name = self.names.get("image", self.encoder.get_inputs()[0].name)
        inputs = {i.name: i for i in self.decoder.get_inputs()}
        required = ["image_embeddings", "point_coords", "point_labels"]
        self.order = [k for k in required + ["mask_input", "has_mask_input", "orig_im_size"]
                      if self.names.get(k, k) in inputs]
        self.outputs = [o.name for o in self.decoder.get_outputs()]
        self.mask_name = self.names.get("masks", self.outputs[0])
        self.score_name = self.names.get("scores", self.names.get("iou_predictions", "iou_predictions"))
        if self.score_name not in self.outputs and "scores" in self.outputs:
            self.score_name = "scores"
        for key in required:
            if key not in self.order:
                raise ValueError(f"Missing decoder input {key}, check tracker_config.json names")
        shape = getattr(inputs[self.names.get("point_coords", "point_coords")], "shape", None)
        if shape and isinstance(shape[1], int):
            if self.num_points and self.num_points != shape[1]:
                raise ValueError("num_points does not match ONNX decoder")
            self.num_points = shape[1]
        if self.mask_name not in self.outputs:
            raise ValueError("Missing ONNX mask output")

    def _encode(self, image):
        return self.encoder.run(None, {self.input_name: image})[0]

    def _decode(self, feed):
        named = {self.names.get(k, k): feed[k] for k in self.order}
        outputs = dict(zip(self.outputs, self.decoder.run(None, named), strict=True))
        return outputs[self.mask_name], outputs.get(self.score_name)

    def close(self):
        self.encoder = self.decoder = None
        super().close()


class RK1820RKNNTracker(_PromptTracker):
    backend = "rk1820"

    def _load(self):
        self.models = {}
        paths = {key: self._path(key) for key in ("image_encoder", "mask_decoder")}
        inputs = ["image_embeddings", "point_coords", "point_labels"]
        if self.cfg.get("memory_encoder"):
            paths["memory_encoder"] = self._path("memory_encoder")
            if not self.cfg.get("memory_shape"):
                raise ValueError("memory_encoder requires memory_shape")
            inputs.append("memory")
        optional = ["mask_input", "has_mask_input", "orig_im_size"]
        self.order = self.cfg.get("decoder_inputs", inputs + [k for k in optional if k in self.names])
        if not set(inputs).issubset(self.order) or not set(self.order) <= set(inputs + optional):
            raise ValueError("Invalid RKNN decoder_inputs")
        try:
            for key, path in paths.items():
                self.models[key] = _rknn_model(path, self.cfg, self.core_mask)
        except BaseException:
            self.close()
            raise

    def _run(self, stage, tensors):
        layouts = [self.layout if stage == "image_encoder" else "nchw"] * len(tensors)
        outputs = self.models[stage].inference(inputs=[np.ascontiguousarray(x) for x in tensors],
                                               data_format=layouts)
        if not outputs:
            raise RuntimeError(f"RK1820 {stage} inference failed")
        return outputs

    def _encode(self, image):
        return self._run("image_encoder", [image])[0]

    def _decode(self, feed):
        if "memory_encoder" in self.models:
            feed["memory"] = (np.zeros(self.cfg["memory_shape"], np.float32)
                              if self.memory is None else self.memory)
        outputs = self._run("mask_decoder", [feed[key] for key in self.order])
        return outputs[0], outputs[1] if len(outputs) > 1 else None

    def _remember(self, plane):
        if "memory_encoder" in self.models:
            mem = self._run("memory_encoder", [self.embedding, plane[None, None]])[0]
            self.memory = array(mem, tuple(self.cfg["memory_shape"]), np.float32)

    def _remote(self, frame, points, labels):
        ok, image = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                                 [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError("Could not encode tracker frame")
        body = json.dumps(dict(jpeg=base64.b64encode(image).decode("ascii"),
                               points=points, labels=labels), allow_nan=False)
        url = urlsplit(self.endpoint)
        timeout = float(self.cfg.get("timeout_s", .25))
        if url.scheme == "unix":
            conn = http.client.HTTPConnection("localhost", timeout=timeout)
            conn.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            conn.sock.settimeout(timeout)
            path = "/segment"
        else:
            cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
            conn = cls(url.hostname, url.port, timeout=timeout)
            path = url.path or "/segment"
        try:
            if url.scheme == "unix":
                conn.sock.connect(url.path)
            conn.request("POST", path, body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"RK1820 worker HTTP {response.status}")
            obj = json.loads(response.read(4*1024*1024))
            mask = array(obj["mask"], frame.shape[:2], np.float32)
            return mask.clip(0., 1.), float(obj.get("confidence", 1.))
        finally:
            conn.close()

    def close(self):
        for model in getattr(self, "models", {}).values():
            model.release()
        self.models = {}
        super().close()


def create_tracker(
    backend: str = "auto", model_dir: str | Path | None = None, min_visible_pixels: int = 24,
    *, core_mask=None, **kwargs,
) -> BaseMaskTracker:
    if backend not in ("auto", "rk1820", "rknn", "onnx", "fallback"):
        raise ValueError(f"Unknown tracker backend {backend}")
    if backend not in ("auto", "fallback") and not model_dir:
        raise ValueError(f"{backend} needs a tracker model directory")
    if backend != "fallback" and model_dir:
        root = Path(model_dir)
        runtimes = ("rknn", "onnx") if backend == "auto" else (backend,)
        if backend == "auto" and not (root / "tracker_config.json").is_file():
            runtimes = ()
        for runtime in runtimes:
            try:
                cfg = _config(root, runtime)
                if cfg["model_type"] == "fastsam":
                    return FastSAMTracker(root, "onnx" if runtime == "onnx" else "rknn",
                                          min_visible_pixels, core_mask=core_mask, **kwargs)
                tracker = ONNXMaskTracker if runtime == "onnx" else RK1820RKNNTracker
                return tracker(root, min_visible_pixels, core_mask=core_mask, **kwargs)
            except Exception as exc:
                if backend != "auto":
                    raise
                warnings.warn(f"{runtime} tracker unavailable: {exc}", RuntimeWarning, stacklevel=2)
    return ColorContourFallbackTracker(min_visible_pixels, **kwargs)


def _bundle_info(root, runtime):
    """Check bundle files without initializing a runtime or allocating NPU resources."""
    cfg = _config(root, runtime)
    kind = cfg["model_type"]
    if _endpoint(cfg, runtime):
        return kind, "rk1820"
    _input_size(cfg)
    if kind == "fastsam":
        _weights(root, cfg, runtime, runtime + "_file")
    else:
        for key in ("image_encoder", "mask_decoder"):
            _weights(root, cfg, runtime, key)
        if runtime == "rknn" and cfg.get("memory_encoder"):
            _weights(root, cfg, runtime, "memory_encoder")
    return kind, runtime


def discover_trackers(trackers_root: str | Path | None = None, extra_dir: str | Path | None = None) -> list[dict]:
    root = Path(trackers_root) if trackers_root else Path(__file__).resolve().parent / "trackers"
    folders = sorted(root.iterdir()) if root.is_dir() else []
    if extra_dir:
        folders.append(Path(extra_dir))
    entries = [dict(id="fallback", label="Color Fallback (内置)", model_type="fallback",
                    backend="fallback", dir=None)]
    seen = set()
    for folder in folders:
        if not (folder / "tracker_config.json").is_file() or folder.resolve() in seen:
            continue
        seen.add(folder.resolve())
        available = []
        for runtime in ("rknn", "onnx"):
            try:
                kind, backend = _bundle_info(folder, runtime)
                available.append(backend)
            except (ValueError, TypeError, OSError):
                continue
        if not available:
            continue
        backend = "auto" if len(available) > 1 else available[0]
        ident = folder.name
        while any(item["id"] == ident for item in entries):
            ident += "-extra"
        label = f"{kind} ({'/'.join(available)})"
        if ident.lower() != kind:
            label = f"{ident} · {label}"
        entries.append(dict(id=ident, label=label, model_type=kind, backend=backend, dir=str(folder.resolve())))
    return entries


list_tracker_models = discover_trackers

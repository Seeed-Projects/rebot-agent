"""Recurrent RGBM policy runtimes. Load vendor dependencies only on first use."""

import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .kinematics import array

OUTPUT_NAMES = ("actions", "h_out", "aux")
OUTPUT_SHAPES = ((1, 8), (1, 512), (1, 11))
# Calibrated on RK3576 with ResNet-18 at 320x180. Aux ends in an unbounded visibility logit.
FP16_ATOL = FP16_RTOL = 0.04
FP16_AUX_ATOL = 0.10
FP16_AUX_RTOL = 0.05


class PolicyProtocol(Protocol):
    manifest: dict[str, Any]
    in_channels: int

    def infer(
        self, rgb_hwc_u8: np.ndarray, state_f32: np.ndarray, h_in_f32: np.ndarray,
        mask_hw_f32: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...

    def close(self) -> None: ...


def resolve_inference_backend(configured: str) -> str:
    if configured == "auto":
        try:
            from rknnlite.api import RKNNLite
        except (ImportError, OSError):
            return "onnx"
        return "rknn" if RKNNLite is not None else "onnx"
    if configured not in ("onnx", "rknn"):
        raise ValueError(f"Unknown inference backend {configured}")
    return configured


def output_shapes(aux_dim, hidden_dim=512):
    if (hidden_dim, aux_dim) not in ((512, 11), (512, 12), (768, 12)):
        raise ValueError("Unsupported recurrent or auxiliary output size")
    return OUTPUT_SHAPES[0], (1, hidden_dim), (1, aux_dim)


def checked_outputs(outputs, aux_dim=11, hidden_dim=512):
    if outputs is None or len(outputs) != 3:
        raise RuntimeError("Expected actions, h_out and aux from recurrent step")
    result = []
    for value, shape in zip(outputs, output_shapes(aux_dim, hidden_dim), strict=True):
        # RKNN can pad a flat output with singleton dimensions.
        value = np.asarray(value, dtype=np.float32)
        if value.squeeze().shape != (shape[1],):
            raise ValueError(f"Unexpected output layout {value.shape}, expected {shape}")
        result.append(array(value.reshape(shape), shape, np.float32))
    return tuple(result)


def manifest_state_mode(manifest: dict[str, Any]) -> str:
    state_dim = manifest["state_dim"]
    modes = {0: "vision_only", 24: "compact24", 28: "j1_canonical28", 35: "full35"}
    if not isinstance(state_dim, int) or isinstance(state_dim, bool) or state_dim not in modes:
        raise ValueError(f"Unsupported Stage-2 state dimension {state_dim}")
    mode = modes[state_dim]
    if manifest.get("state_mode", mode) != mode:
        raise ValueError(f"Expected state_mode {mode!r} for state_dim {state_dim}")
    return mode


def policy_layout(manifest: dict[str, Any]) -> tuple[str, int, int]:
    mode = manifest_state_mode(manifest)
    channels, aux = manifest.get("in_channels", 3), manifest.get("aux_dim", 11)
    hidden_dim = manifest["hidden_dim"]
    if not isinstance(hidden_dim, int) or isinstance(hidden_dim, bool):
        raise ValueError("Expected an integer hidden_dim")
    layout = (manifest["format"], channels, manifest["action_dim"], aux)
    if mode == "j1_canonical28":
        if layout == ("student6d_rgbm_gru", 4, 8, 12) and hidden_dim in (512, 768):
            return "rgbm", 4, 12
    elif layout == ("student6d_rgb_gru", 3, 8, 11) and hidden_dim == 512:
        return "rgb", 3, 11
    raise ValueError("Incompatible Stage-2 manifest")


def validate_rollout(model_dir, manifest, infer_nchw, *, atol, rtol):
    """Compare five recurrent steps. Each tolerance is scalar or ordered as (actions, h_out, aux)."""
    def output_tolerances(value):
        if np.isscalar(value):
            value = (value,) * len(OUTPUT_NAMES)
        return array(value, (len(OUTPUT_NAMES),))

    atols, rtols = output_tolerances(atol), output_tolerances(rtol)
    h, w = manifest["height"], manifest["width"]
    image_name, channels, aux_dim = policy_layout(manifest)
    hidden_dim = int(manifest["hidden_dim"])
    with np.load(model_dir / "test_inputs.npz") as inputs, np.load(model_dir / "test_reference.npz") as refs:
        rgb = array(inputs[image_name + "_seq"], (5, 1, channels, h, w), np.float32)
        state_dim = manifest["state_dim"]
        states = array(inputs["state_seq"], (5, 1, state_dim), np.float32) if state_dim else None
        hidden = array(inputs["h0"], (1, hidden_dim), np.float32)
        expected = [array(refs[name + "_seq"], (5, *shape), np.float32)
                    for name, shape in zip(OUTPUT_NAMES, output_shapes(aux_dim, hidden_dim), strict=True)]
    maxima = np.zeros(3)
    for step in range(5):
        raw = infer_nchw(rgb[step], states[step] if states is not None else None, hidden)
        outputs = checked_outputs(raw, aux_dim, hidden_dim)
        hidden = outputs[1]
        errors = [float(np.max(np.abs(got - ref[step]))) for got, ref in zip(outputs, expected, strict=True)]
        maxima = np.maximum(maxima, errors)
        for name, got, ref, abs_tol, rel_tol in zip(OUTPUT_NAMES, outputs, expected, atols, rtols, strict=True):
            np.testing.assert_allclose(got, ref[step], atol=abs_tol, rtol=rel_tol, equal_nan=False,
                                       err_msg=f"step {step+1} {name}")
    return maxima


def resolve_core_mask(lite, core_mask):
    if core_mask is None or core_mask == "auto":
        return lite.NPU_CORE_AUTO
    if core_mask == "core0":
        return lite.NPU_CORE_0
    if core_mask == "core1":
        return lite.NPU_CORE_1
    if isinstance(core_mask, int) and not isinstance(core_mask, bool):
        return core_mask
    raise ValueError(f"Unknown RKNN core mask: {core_mask!r}")


class RKNNStudent6DPolicy:
    def __init__(self, model_dir: str | Path, backend="rknn", *, core_mask=None, skip_self_test: bool = False):
        self.model_dir = Path(model_dir)
        self.manifest = json.loads((self.model_dir / "policy.json").read_text())
        m = self.manifest
        self.state_mode = manifest_state_mode(m)
        self.state_dim = int(m["state_dim"])
        self.image_name, self.in_channels, self.aux_dim = policy_layout(m)
        self.hidden_dim = int(m["hidden_dim"])
        self.backend = backend
        self.rknn = None
        try:
            if backend == "onnx":
                import onnxruntime as ort

                options = {}
                if self.in_channels == 4:
                    opt = ort.SessionOptions()
                    opt.intra_op_num_threads = 2
                    options["sess_options"] = opt
                self.session = ort.InferenceSession(str(self.model_dir / m["onnx_file"]),
                                                    providers=["CPUExecutionProvider"], **options)
                atol, rtol = 2e-5, 2e-5
            elif backend == "rknn":
                from rknnlite.api import RKNNLite

                if (m["rknn_precision"], m["rknn_platform"]) != ("fp16", "rk3576"):
                    raise ValueError("Expected RK3576 FP16 model")
                self.rknn = RKNNLite(verbose=False)
                if self.rknn.load_rknn(str(self.model_dir / m["rknn_file"])) != 0:
                    raise RuntimeError("Failed to load RKNN model")
                if self.rknn.init_runtime(core_mask=resolve_core_mask(RKNNLite, core_mask)) != 0:
                    raise RuntimeError("Failed to initialize RK3576 NPU")
                atol = (FP16_ATOL, FP16_ATOL, FP16_AUX_ATOL)
                rtol = (FP16_RTOL, FP16_RTOL, FP16_AUX_RTOL)
            else:
                raise ValueError(f"Unknown backend {backend}")
            if not skip_self_test:
                validate_rollout(self.model_dir, m, self._self_test_step, atol=atol, rtol=rtol)
        except BaseException:
            self.close()
            raise

    def _self_test_step(self, image_nchw, state, hidden):
        rgb = image_nchw[0, :3].transpose(1, 2, 0)
        if self.in_channels == 4:
            return self.infer(rgb, state, hidden, image_nchw[0, 3])
        return self.infer(rgb, state, hidden)

    def infer(
        self, rgb_hwc_u8: np.ndarray, state_f32: np.ndarray | None, h_in_f32: np.ndarray,
        mask_hw_f32: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rgb = array(rgb_hwc_u8, (self.manifest["height"], self.manifest["width"], 3), np.float32)
        if self.in_channels == 4:
            shape = (*rgb.shape[:2], 1)
            if mask_hw_f32 is None:
                mask = np.zeros(shape, np.float32)
            else:
                mask = np.asarray(mask_hw_f32, dtype=np.float32)
                if mask.ndim == 2:
                    mask = mask[..., None]
                mask = array(mask, shape, np.float32).clip(0., 1.)
            rgb = np.concatenate((rgb, mask), axis=2)
        if self.state_dim == 0:
            if state_f32 is not None:
                array(state_f32, (1, 0), np.float32)
            state = None
        else:
            state = np.ascontiguousarray(array(state_f32, (1, self.state_dim), np.float32))
        hidden = np.ascontiguousarray(array(h_in_f32, (1, self.hidden_dim), np.float32))
        if self.backend == "onnx":
            inputs = {self.image_name: np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])}
            if state is not None:
                inputs["state"] = state
            inputs["h_in"] = hidden
            outputs = self.session.run(list(OUTPUT_NAMES), inputs)
        elif state is None:
            outputs = self.rknn.inference(inputs=[np.ascontiguousarray(rgb[None]), hidden],
                                          data_format=["nhwc", "nchw"])
        else:
            outputs = self.rknn.inference(inputs=[np.ascontiguousarray(rgb[None]), state, hidden],
                                          data_format=["nhwc", "nchw", "nchw"])
        actions, h_out, aux = checked_outputs(outputs, self.aux_dim, self.hidden_dim)
        return actions[0], h_out, aux[0]

    def close(self) -> None:
        self.session = None
        if self.rknn is not None:
            self.rknn.release()
            self.rknn = None

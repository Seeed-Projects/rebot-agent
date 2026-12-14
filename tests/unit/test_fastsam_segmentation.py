"""Unit and integration tests for FastSAM instance segmentation engine and `vision_segment` MCP tool."""

from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from rebot_agent.agent.adapters.pydantic_ai_adapter import PydanticAIAdapter
from rebot_agent.api.app import create_app
from rebot_agent.context.builder import ContextBuilder
from rebot_agent.context.state_source import LocalRobotStateSource
from rebot_agent.core.config import HarnessProfileConfig, load_config
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.intent.conversation import ConversationManager
from rebot_agent.mcp_server.server import RobotMcpServer
from rebot_agent.robot_runtime.lease import CallerContext, LeaseScope
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.vision.detectors import _build_detection_item
from rebot_agent.vision.fastsam import (
    DecodedMaskCandidate,
    FastSamSegmenter,
    decode_fastsam_outputs,
    draw_segments_overlay,
    encode_label_map_png,
    letterbox_image,
    select_candidates_by_box,
    select_candidates_by_points,
    select_everything_candidates,
)
from rebot_agent.vision.models import DetectionResponse

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_synthetic_fastsam_tensors(
    *,
    orig_w: int = 800,
    orig_h: int = 450,
    in_size: int = 1024,
    proto_size: int = 256,
    transposed_preds: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, int, int]:
    """Build synthetic FastSAM `(1, 37, 4)` + `(1, 32, 256, 256)` tensors with known masks."""
    dummy = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
    _, scale, dw, dh = letterbox_image(dummy, in_size)

    protos = np.full((1, 32, proto_size, proto_size), -6.0, dtype=np.float32)

    # Helper: paint an original-image pixel rect into prototype channel ch
    def _paint_proto_rect(ch: int, x1: int, y1: int, x2: int, y2: int) -> tuple[float, float, float, float]:
        ix1, iy1 = x1 * scale + dw, y1 * scale + dh
        ix2, iy2 = x2 * scale + dw, y2 * scale + dh
        px1 = max(0, int(round(ix1 * proto_size / in_size)))
        py1 = max(0, int(round(iy1 * proto_size / in_size)))
        px2 = min(proto_size, int(round(ix2 * proto_size / in_size)))
        py2 = min(proto_size, int(round(iy2 * proto_size / in_size)))
        protos[0, ch, py1:py2, px1:px2] = 6.0
        return (0.5 * (ix1 + ix2), 0.5 * (iy1 + iy2), ix2 - ix1, iy2 - iy1)

    # Mask 0: Left upright rectangle (80..240, 100..360) -> high conf 0.92
    box0 = _paint_proto_rect(0, 80, 100, 240, 360)
    # Mask 1: Duplicate overlapping Mask 0 -> lower conf 0.65 (suppressed by box NMS)
    box1 = (box0[0] + 4.0, box0[1] + 4.0, box0[2], box0[3])
    # Mask 2: Right horizontal bar (440..720, 160..250) -> conf 0.86
    box2 = _paint_proto_rect(1, 440, 160, 720, 250)
    # Mask 3: Low confidence noise (below conf_thresh)
    box3 = _paint_proto_rect(2, 300, 30, 380, 90)

    preds = np.zeros((1, 37, 4), dtype=np.float32)
    preds[0, :4, 0] = box0
    preds[0, 4, 0] = 0.92
    preds[0, 5 + 0, 0] = 1.0

    preds[0, :4, 1] = box1
    preds[0, 4, 1] = 0.65
    preds[0, 5 + 0, 1] = 1.0

    preds[0, :4, 2] = box2
    preds[0, 4, 2] = 0.86
    preds[0, 5 + 1, 2] = 1.0

    preds[0, :4, 3] = box3
    preds[0, 4, 3] = 0.12
    preds[0, 5 + 2, 3] = 1.0

    if transposed_preds:
        preds = np.transpose(preds, (0, 2, 1))
    return preds, protos, scale, dw, dh


def _make_candidate(
    h: int,
    w: int,
    rect: tuple[int, int, int, int],
    *,
    confidence: float = 0.85,
) -> DecodedMaskCandidate:
    x1, y1, x2, y2 = rect
    mask = np.zeros((h, w), dtype=bool)
    mask[y1:y2, x1:x2] = True
    area = int(np.count_nonzero(mask))
    return DecodedMaskCandidate(
        confidence=confidence,
        box_xyxy=(float(x1), float(y1), float(x2), float(y2)),
        mask=mask,
        area_px=area,
        area_ratio=area / max(h * w, 1),
        tight_bbox_px=(x1, y1, x2, y2),
        centroid_px=((x1 + x2) // 2, (y1 + y2) // 2),
    )


@pytest.mark.parametrize("transposed_preds", [False, True])
def test_decode_fastsam_outputs_non_square_letterbox_and_nms(transposed_preds: bool) -> None:
    preds, protos, scale, dw, dh = _make_synthetic_fastsam_tensors(transposed_preds=transposed_preds)
    cands = decode_fastsam_outputs(
        preds,
        protos,
        scale=scale,
        dw=dw,
        dh=dh,
        in_w=1024,
        in_h=1024,
        orig_w=800,
        orig_h=450,
        conf_thresh=0.40,
        iou_thresh=0.70,
    )
    # Duplicate mask 1 suppressed by NMS; low-conf mask 3 filtered -> exactly 2 candidates
    assert len(cands) == 2
    assert cands[0].confidence == pytest.approx(0.92, abs=1e-3)
    assert cands[1].confidence == pytest.approx(0.86, abs=1e-3)

    # Verify exact pixel alignment back into 800x450 original image coordinates (<= 5px proto grid tolerance)
    lx1, ly1, lx2, ly2 = cands[0].tight_bbox_px
    assert abs(lx1 - 80) <= 6 and abs(lx2 - 240) <= 6
    assert abs(ly1 - 100) <= 6 and abs(ly2 - 360) <= 6

    rx1, ry1, rx2, ry2 = cands[1].tight_bbox_px
    assert abs(rx1 - 440) <= 6 and abs(rx2 - 720) <= 6
    assert abs(ry1 - 160) <= 6 and abs(ry2 - 250) <= 6


def test_fastsam_prompt_selectors_everything_point_box_and_overlay() -> None:
    h, w = 240, 320
    # Concentric desk background + cup + inner rim + separate phone
    bg_desk = _make_candidate(h, w, (10, 10, 310, 230), confidence=0.80)
    cup_outer = _make_candidate(h, w, (60, 50, 150, 180), confidence=0.90)
    cup_dup = _make_candidate(h, w, (61, 51, 149, 179), confidence=0.72)  # near-duplicate of cup_outer
    phone = _make_candidate(h, w, (200, 80, 290, 140), confidence=0.88)
    tiny_speck = _make_candidate(h, w, (5, 5, 8, 8), confidence=0.95)  # below min_area_ratio
    all_cands = [bg_desk, cup_outer, cup_dup, phone, tiny_speck]

    # 1. Everything mode: removes tiny_speck & cup_dup
    ev = select_everything_candidates(all_cands, min_area_ratio=0.005, max_area_ratio=0.95, max_masks=10)
    assert len(ev) == 3
    assert cup_dup not in ev
    assert tiny_speck not in ev

    # 2. Point prompt inside cup (x=105/320, y=115/240) with bg point on desk (x=20/320, y=20/240):
    # MUST select cup_outer and exclude bg_desk!
    pts = [(105 / 320, 115 / 240), (20 / 320, 20 / 240)]
    pt_matches, pt_warns = select_candidates_by_points(
        all_cands, pts, [1, 0], img_w=w, img_h=h, max_masks=3
    )
    assert not pt_warns
    assert pt_matches
    assert pt_matches[0] is cup_outer

    # 2b. Edge-neighborhood point fallback (2px outside phone left edge)
    near_matches, near_warns = select_candidates_by_points(
        [phone], [(198 / 320, 110 / 240)], [1], img_w=w, img_h=h, max_masks=3
    )
    assert near_matches and near_matches[0] is phone
    assert any("邻域" in w_msg for w_msg in near_warns)

    # 3. Box prompt around phone -> selects phone with high IoU
    box_matches = select_candidates_by_box(
        all_cands, (195 / 320, 75 / 240, 295 / 320, 145 / 240), img_w=w, img_h=h, max_masks=3
    )
    assert box_matches
    assert box_matches[0][0] is phone
    assert box_matches[0][1] > 0.75

    # 4. Overlay & 8-bit label map PNG encoding smoke test
    seg = FastSamSegmenter(Path("/nonexistent"), auto_download=False)
    assert seg.available is False
    frame = np.full((h, w, 3), 128, dtype=np.uint8)
    from rebot_agent.vision.fastsam import _build_segmentation_item

    items = [
        _build_segmentation_item(cup_outer, index=0, img_w=w, img_h=h, label="cup", label_zh="水杯"),
        _build_segmentation_item(phone, index=1, img_w=w, img_h=h, label="cell phone", label_zh="手机"),
    ]
    assert items[1].rotated_box is not None
    assert abs(items[1].rotated_box.angle_deg) <= 1.0  # horizontal bar (90x60) -> 0 deg
    assert len(items[1].polygon_norm) >= 4

    vis = draw_segments_overlay(
        frame,
        items,
        [cup_outer.mask, phone.mask],
        best_index=0,
        prompt_points=pts,
        prompt_point_labels=[1, 0],
        prompt_boxes=[(195 / 320, 75 / 240, 295 / 320, 145 / 240)],
    )
    assert vis.shape == frame.shape
    png_bytes = encode_label_map_png([cup_outer.mask, phone.mask], h, w)
    assert png_bytes is not None
    decoded = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded is not None
    assert decoded.shape == (h, w)
    assert int(decoded[115, 105]) == 1
    assert int(decoded[110, 245]) == 2
    assert int(decoded[0, 0]) == 0


def test_fastsam_offline_missing_model_is_honest_without_network(tmp_path: Path) -> None:
    seg = FastSamSegmenter(tmp_path / "empty_models", auto_download=False)
    assert seg.model_file_present is False
    assert seg.available is False
    frame = np.full((240, 320, 3), 100, dtype=np.uint8)
    res, masks = seg.segment(frame, prompt_mode="everything")
    assert res.ok is False
    assert masks == []
    assert "sync_vision_models.py --download-fastsam" in res.message


def _patch_fake_fastsam(rt: RobotRuntime, monkeypatch: pytest.MonkeyPatch) -> None:
    """Attach deterministic offline synthetic FastSAM inference onto a RobotRuntime instance."""

    def _fake_ensure_loaded(*, allow_download: bool | None = None) -> bool:
        rt.segmenter._mode = "onnx"
        rt.segmenter._loaded = True
        rt.segmenter.active_backend = "ONNX CPU (synthetic-fastsam.onnx)"
        return True

    def _fake_raw(
        frame_bgr: np.ndarray,
        *,
        conf_thresh: float,
        iou_thresh: float,
        max_candidates: int = 80,
    ) -> tuple[list[DecodedMaskCandidate], float, float, int]:
        h, w = frame_bgr.shape[:2]
        c_left = _make_candidate(
            h, w, (int(w * 0.12), int(h * 0.20), int(w * 0.42), int(h * 0.78)), confidence=0.91
        )
        c_right = _make_candidate(
            h, w, (int(w * 0.56), int(h * 0.30), int(w * 0.88), int(h * 0.65)), confidence=0.84
        )
        return [c_left, c_right], 12.5, 2.3, 1024

    monkeypatch.setattr(rt.segmenter, "_ensure_loaded", _fake_ensure_loaded)
    monkeypatch.setattr(rt.segmenter, "_run_raw_inference", _fake_raw)


@pytest.mark.asyncio
async def test_vision_segment_tool_modes_mcp_image_gating_and_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end verification of `vision_segment` across everything/point/box/text,
    image_path reuse & path-traversal defense, Streamable HTTP MCP ImageContent,
    camera hardware gating, Web captures .png serving, and PydanticAIAdapter routing.
    """
    cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "data" / "fastsam_test.db")
    cfg.skills.installed_dir = str(tmp_path / "data" / "installed_skills")
    cfg.vision.fastsam_auto_download = False

    rt = AgentRuntime(config=cfg, root_dir=REPO_ROOT, motion_step_delay_sec=0.003)
    rrt = rt.robot_runtime
    _patch_fake_fastsam(rrt, monkeypatch)
    await rt.start()
    mcp_srv = RobotMcpServer(rrt, host="127.0.0.1", port=0)
    await mcp_srv.start_background_http()

    try:
        ro_caller = CallerContext(
            caller_id="seg_reader",
            caller_type="external_mcp",
            scope=LeaseScope.READ_ONLY,
            trusted_internal=False,
        )

        # 1. Everything mode + save_annotated + save_label_map under READ_ONLY lease
        res_ev = await rrt.call_tool(
            "vision_segment",
            {"mode": "everything", "save_annotated": True, "save_label_map": True},
            caller=ro_caller,
        )
        assert res_ev.ok is True, res_ev
        assert res_ev.data["prompt_mode"] == "everything"
        assert res_ev.data["count"] == 2
        assert res_ev.data["best_match"] is not None
        assert res_ev.data["best_match"]["rotated_box"] is not None
        assert res_ev.data["saved_path"] and str(tmp_path) in res_ev.data["saved_path"]
        assert Path(res_ev.data["saved_path"]).is_file()
        assert res_ev.data["label_map_path"] and Path(res_ev.data["label_map_path"]).is_file()
        assert res_ev.media == []  # return_image defaults to False (safe for text-only LLMs)

        # 2. Reuse saved snapshot via image_path + Point prompt selecting right object
        res_pt = await rrt.call_tool(
            "vision_segment",
            {
                "mode": "auto",
                "points": [[0.72, 0.48]],
                "point_labels": [1],
                "image_path": res_ev.data["filename"],
            },
            caller=ro_caller,
        )
        assert res_pt.ok is True
        assert res_pt.data["prompt_mode"] == "point"
        assert res_pt.data["camera_source"] == f"capture:{res_ev.data['filename']}"
        assert res_pt.data["best_match"]["centroid_norm"][0] > 0.55

        # 2b. Path traversal outside captures directory MUST be rejected
        bad_path = await rrt.call_tool(
            "vision_segment",
            {"mode": "everything", "image_path": "../../etc/passwd"},
            caller=ro_caller,
        )
        assert bad_path.ok is False
        assert bad_path.error_code == "INVALID_IMAGE_PATH"

        # 3. Box prompt selecting left object
        res_box = await rrt.call_tool(
            "vision_segment",
            {"mode": "box", "bbox": [0.10, 0.18, 0.44, 0.80]},
            caller=ro_caller,
        )
        assert res_box.ok is True
        assert res_box.data["prompt_mode"] == "box"
        assert res_box.data["best_match"]["prompt_iou"] > 0.70

        # 4. Text prompt fusion: UnifiedObjectDetector -> FastSAM box mask
        async def _fake_detect(frame_bgr: np.ndarray, **kwargs: Any) -> DetectionResponse:
            h, w = frame_bgr.shape[:2]
            q = str(kwargs.get("query") or "")
            if q == "水杯":
                cup = _build_detection_item(
                    index=0,
                    label="cup",
                    label_zh="水杯",
                    class_id=41,
                    confidence=0.89,
                    x1=w * 0.56,
                    y1=h * 0.30,
                    x2=w * 0.88,
                    y2=h * 0.65,
                    img_w=w,
                    img_h=h,
                    detector="yolo",
                )
                return DetectionResponse(
                    ok=True,
                    query=q,
                    detector_used="yolo",
                    image_width=w,
                    image_height=h,
                    detections=[cup],
                    best_match=cup,
                )
            return DetectionResponse(ok=True, query=q, detector_used="yolo", detections=[], best_match=None)

        monkeypatch.setattr(rrt.object_detector, "detect_async", _fake_detect)
        res_txt = await rrt.call_tool("vision_segment", {"query": "水杯"}, caller=ro_caller)
        assert res_txt.ok is True
        assert res_txt.data["prompt_mode"] == "text"
        assert res_txt.data["detector_used"] == "yolo"
        assert res_txt.data["best_match"]["label"] == "cup"
        assert res_txt.data["best_match"]["label_zh"] == "水杯"

        # 4b. Text prompt honest fallback when detector finds nothing -> everything masks + warning
        res_fb = await rrt.call_tool("vision_segment", {"query": "神秘物体"}, caller=ro_caller)
        assert res_fb.ok is True
        assert res_fb.data["prompt_mode"] == "text_fallback_everything"
        assert res_fb.data["fallback_used"] is True
        assert res_fb.data["count"] == 2
        assert res_fb.data["warnings"]

        # 5. Live Streamable HTTP MCP: annotations + return_image=True emits ImageContent
        tok, _ = mcp_srv.tokens.issue_external_token(label="seg_mcp", scope=LeaseScope.READ_ONLY)
        async with httpx.AsyncClient(headers={"Authorization": f"Bearer {tok}"}, timeout=10.0) as hclient:
            async with streamable_http_client(mcp_srv.mcp_url, http_client=hclient) as streams:
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    listed = {t.name: t for t in (await session.list_tools()).tools}
                    assert "vision_segment" in listed
                    ann = listed["vision_segment"].annotations
                    assert ann is not None
                    assert ann.read_only_hint is True
                    assert ann.destructive_hint is False
                    assert ann.idempotent_hint is True

                    mcp_res = await session.call_tool(
                        "vision_segment",
                        {"mode": "everything", "return_image": True},
                    )
                    assert mcp_res.is_error is False
                    types = [getattr(b, "type", None) for b in mcp_res.content]
                    assert "text" in types and "image" in types
                    img_block = next(b for b in mcp_res.content if getattr(b, "type", None) == "image")
                    raw_jpeg = base64.b64decode(img_block.data)  # type: ignore[union-attr]
                    assert raw_jpeg.startswith(b"\xff\xd8")

        # 6. PydanticAIAdapter deterministic simulation routes "用 FastSAM 分割画面" -> vision_segment
        lease = rrt.leases.acquire("pydantic_ai", holder_type="harness", scope=LeaseScope.FULL_MOTION)
        pai_tok, _ = mcp_srv.tokens.issue_ephemeral_token(
            caller_id="pydantic_ai",
            caller_type="harness",
            scope=LeaseScope.FULL_MOTION,
            lease_epoch=lease.epoch,
        )
        builder = ContextBuilder(LocalRobotStateSource(rrt), ConversationManager())
        ctx = await builder.build(session_id="seg_ai", user_text="用 FastSAM 分割一下画面", channel="cli")
        adapter = PydanticAIAdapter(secrets=rrt.secrets)
        events = [
            ev
            async for ev in adapter.stream_turn(
                session_id="seg_ai",
                context=ctx,
                profile=HarnessProfileConfig(),
                mcp_url=mcp_srv.mcp_url,
                mcp_token=pai_tok,
                wait_for_completion=True,
            )
        ]
        for ev in events:
            json.dumps(ev.model_dump(), ensure_ascii=False)
        assert any(e.event_type == "tool_call" and e.tool_name == "vision_segment" for e in events)
        done = [e for e in events if e.event_type == "turn_complete"][-1]
        assert "FastSAM" in done.text

        # 7. Disabling camera peripheral hides & hard-blocks vision_segment
        rrt.hardware_profile.set_peripheral_installed("camera", False)
        visible = {s.name for s in rrt.tool_registry.list_specs(visibility_policy="hide_not_installed")}
        assert "vision_segment" not in visible
        blocked = await rrt.call_tool("vision_segment", {"mode": "everything"})
        assert blocked.ok is False
        assert blocked.error_code == "HARDWARE_UNAVAILABLE"

        # 8. Verify both saved .jpg overlay and .png label map are served cleanly via FastAPI captures route
        app = create_app(runtime=rt, root_dir=REPO_ROOT, start_mcp_http=False)
        with TestClient(app) as client:
            r_jpg = client.get(res_ev.data["preview_url"])
            assert r_jpg.status_code == 200
            assert r_jpg.headers["content-type"] == "image/jpeg"
            r_png = client.get(res_ev.data["label_map_url"])
            assert r_png.status_code == 200
            assert r_png.headers["content-type"] == "image/png"
    finally:
        await mcp_srv.stop_background_http()
        await rt.stop()


def test_sync_vision_models_supports_fastsam_subdir(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "sync_vision_models", REPO_ROOT / "scripts" / "sync_vision_models.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    src = tmp_path / "src_models"
    (src / "fastsam").mkdir(parents=True)
    (src / "fastsam" / "fastsam_s.onnx").write_bytes(b"fake-fastsam-onnx")

    dst = tmp_path / "dst_models"
    copied = mod.copy_from_camera_holder(src, dst)
    assert copied == ["fastsam/fastsam_s.onnx"]
    assert (dst / "fastsam" / "fastsam_s.onnx").read_bytes() == b"fake-fastsam-onnx"

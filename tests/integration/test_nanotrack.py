"""Headless real ONNX inference, simulated joints, isolated state."""

import asyncio

import cv2
import numpy as np
import pytest

from rebot_agent.core.config import AppConfig
from rebot_agent.robot_runtime.runtime import RobotRuntime
from rebot_agent.tools.builtin.track_visual_target.tool import TrackInput
from rebot_agent.vision.tracking.servo import joint_step


class IndependentAxes:
    def task_jacobian(self, q):
        return np.eye(3, 4)

    def dls_solve(self, jacobian, task, lam):
        return jacobian.T @ task


def test_horizontal_vertical_and_scale():
    args = IndependentAxes(), np.zeros(6), (160, 120, 40, 40), 80, (220, 220, 160, 120), 0.08
    axial, pitch, yaw, *_ = joint_step(*args, keep_scale=True)
    assert axial > 0 and pitch < 0 and yaw > 0
    assert joint_step(*args, keep_scale=False)[0] == 0
    with pytest.raises(ValueError):
        TrackInput(bbox=(0, 0, 1.2, 1))


@pytest.mark.asyncio
async def test_headless_tool(tmp_path, monkeypatch):
    cfg = AppConfig()
    cfg.system.data_dir = str(tmp_path / "data")
    cfg.system.sqlite_path = str(tmp_path / "rebot.db")
    cfg.skills.installed_dir = str(tmp_path / "plugins")
    rt = RobotRuntime(cfg, root_dir=tmp_path, motion_step_delay_sec=0.001)
    await rt.start()
    try:
        # Use a repeatable textured patch, off-center to require a servo correction.
        frame = np.random.default_rng(42).integers(0, 256, (240, 320, 3), dtype=np.uint8)
        meta = {"live": True, "source": "mock_mono", "hand_eye_mode": "eye_in_hand"}
        monkeypatch.setattr(rt.calibration.camera, "capture_frames", lambda: (frame.copy(), None, meta))
        params = {"bbox": [0.50, 0.3, 0.75, 0.7], "duration_sec": 0.5}
        result = await rt.call_tool("track_visual_target", params, wait=True, auto_confirm=True)
        assert result.ok, result
        assert rt.robot.motion_dispatch_count > 0

        motions = rt.robot.motion_dispatch_count
        running = await rt.call_tool("track_visual_target", {**params, "duration_sec": 10})
        assert running.status == "running"
        async with asyncio.timeout(3):
            while rt.robot.motion_dispatch_count == motions:
                await asyncio.sleep(0.01)
        cancelled = await rt.call_tool("task_control", {"action": "cancel", "task_id": running.task_id})
        assert cancelled.data["state"] == "CANCELLED"
        assert rt.robot.read_arm_state().controller_stopped
        motions = rt.robot.motion_dispatch_count
        meta["live"] = False
        failed = await rt.call_tool("track_visual_target", params, wait=True, auto_confirm=True)
        assert not failed.ok
        assert rt.robot.motion_dispatch_count == motions
        meta["live"] = True

        class LostTracker:
            def init(self, image, box):
                pass

            def update(self, image):
                return True, (150, 70, 80, 90)

            def getTrackingScore(self):
                return 0.2

        monkeypatch.setattr(cv2, "TrackerNano_create", lambda options: LostTracker())
        lost = await rt.call_tool("track_visual_target", params, wait=True)
        assert lost.error_code == "OBJECT_NOT_FOUND"
        assert rt.robot.motion_dispatch_count == motions
    finally:
        await rt.stop()

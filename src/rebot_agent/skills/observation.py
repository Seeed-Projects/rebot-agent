"""Observation & feedback adapter separating physical sensor readings from skill receipts."""

from __future__ import annotations

import time
from typing import Any

from rebot_agent.hardware.base import RobotAdapter
from rebot_agent.world.models import ArmState, GripperFeedback, PerceivedObject, WorldSnapshot
from rebot_agent.world.state_store import WorldStateStore


class ObservationAdapter:
    """Dedicated adapter for acquiring timestamped physical observations into WorldStateStore."""

    def __init__(self, robot: RobotAdapter, world: WorldStateStore) -> None:
        self._robot = robot
        self._world = world

    def observe_arm(self) -> ArmState:
        arm = self._robot.read_arm_state()
        self._world.update_arm_state(arm)
        return arm

    def observe_gripper(self) -> GripperFeedback:
        fb = self._robot.read_gripper_feedback()
        self._world.update_gripper_feedback(fb)
        return fb

    def observe_objects(self, *, replace_all: bool = True) -> tuple[list[PerceivedObject], float]:
        """Acquire fresh camera detections, validate calibration transform, and store in world."""
        raw_objects = self._robot.capture_camera_objects()
        transformed = self._world.update_objects_from_observation(raw_objects, replace_all=replace_all)
        return transformed, time.monotonic()

    def observe_human(self) -> Any:
        human = self._robot.read_human_state()
        self._world.update_human(human)
        return human

    def observe_after_action(
        self,
        action_finished_at: float,
        *,
        include_vision: bool = True,
    ) -> WorldSnapshot:
        """Sample physical sensors strictly AFTER `action_finished_at` for post-condition verification."""
        if time.monotonic() < action_finished_at:
            time.sleep(0.002)
        self.observe_arm()
        self.observe_gripper()
        if include_vision:
            self.observe_objects(replace_all=True)
        return self._world.snapshot()

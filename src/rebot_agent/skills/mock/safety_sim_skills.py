"""Safety simulation event injection skills (obstacle intrusion & E-stop) for mock verification."""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel, Field

from rebot_agent.hardware.mock_robot import MockRobotAdapter
from rebot_agent.skills.sdk import (
    BaseSkill,
    SafetyLevel,
    SideEffectLevel,
    SkillContext,
    SkillErrorCode,
    SkillManifest,
    SkillResult,
)


class SimulateObstacleInput(BaseModel):
    action: Literal["inject", "clear"] = Field(default="inject")
    distance_m: float = Field(default=0.10, ge=0.01, le=2.0)


class SimulateObstacleOutput(BaseModel):
    action: str
    distance_m: float | None
    safety_state: str


class SimulateObstacleSkill(BaseSkill[SimulateObstacleInput, SimulateObstacleOutput]):
    input_model = SimulateObstacleInput
    output_model = SimulateObstacleOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="safety_sim.obstacle_event",
            name="障碍物事件模拟",
            description="（仅模拟模式）向避障传感器注入障碍物距离事件或清除障碍物，用于验证安全预警与停机抢占。",
            version="0.1.0",
            category="safety_sim",
            required_resources=[],
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
            timeout_sec=5.0,
            cancellable=False,
            concurrent_allowed=True,
        )

    async def execute(self, ctx: SkillContext, params: SimulateObstacleInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        if not isinstance(ctx.robot, MockRobotAdapter):
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.PRECONDITION_FAILED,
                message="Obstacle injection skill is only available in simulation mode.",
                started_at=started,
                finished_at=time.monotonic(),
            )
        if params.action == "clear":
            ctx.robot.clear_obstacles()
            msg = "Simulated obstacle cleared."
            dist = None
        else:
            ctx.robot.inject_obstacle(params.distance_m)
            msg = f"Injected simulated obstacle at {params.distance_m:.2f}m."
            dist = params.distance_m
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=msg,
            output={
                "action": params.action,
                "distance_m": dist,
                "safety_state": ctx.safety.state.value,
            },
            started_at=started,
            finished_at=time.monotonic(),
        )


class SimulateEstopInput(BaseModel):
    action: Literal["engage", "release"] = Field(default="engage")
    reason: str = Field(default="Simulated E-Stop triggered")


class SimulateEstopOutput(BaseModel):
    action: str
    safety_state: str


class SimulateEstopSkill(BaseSkill[SimulateEstopInput, SimulateEstopOutput]):
    input_model = SimulateEstopInput
    output_model = SimulateEstopOutput

    def build_manifest(self) -> SkillManifest:
        return SkillManifest(
            skill_id="safety_sim.estop_event",
            name="急停事件模拟",
            description="（仅模拟模式）模拟触发或物理释放硬件急停开关；释放后仍需人工授权复位。",
            version="0.1.0",
            category="safety_sim",
            required_resources=[],
            safety_level=SafetyLevel.READ_ONLY,
            side_effect_level=SideEffectLevel.NONE,
            timeout_sec=5.0,
            cancellable=False,
            concurrent_allowed=True,
        )

    async def execute(self, ctx: SkillContext, params: SimulateEstopInput) -> SkillResult:
        started = time.monotonic()
        self._dispatch_count += 1
        if not isinstance(ctx.robot, MockRobotAdapter):
            return SkillResult(
                ok=False,
                error_code=SkillErrorCode.PRECONDITION_FAILED,
                message="E-Stop injection skill is only available in simulation mode.",
                started_at=started,
                finished_at=time.monotonic(),
            )
        if params.action == "engage":
            ctx.robot.inject_hardware_estop(True)
            ctx.safety.trigger_estop("safety_sim.estop_event", params.reason)
            msg = f"Simulated hardware E-Stop engaged ({params.reason})."
        else:
            ctx.robot.inject_hardware_estop(False)
            msg = "Simulated hardware E-Stop physically released; explicit safety reset still required."
        return SkillResult(
            ok=True,
            error_code=SkillErrorCode.OK,
            message=msg,
            output={"action": params.action, "safety_state": ctx.safety.state.value},
            started_at=started,
            finished_at=time.monotonic(),
        )

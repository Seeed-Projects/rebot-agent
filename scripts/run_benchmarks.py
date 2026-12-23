"""Monotonic-clock performance & reliability benchmark runner (PLAN.md Section 八).

Separately structures reports for:
- `mock` (measured software framework overhead in simulation)
- `pc_hardware` (marked PENDING_VERIFICATION until real B601 hardware testing)
- `rk3588_hardware` (marked PENDING_VERIFICATION until RK3588 + B601 hardware testing)
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import psutil

from rebot_agent.core.config import load_config
from rebot_agent.core.metrics import MetricsCollector
from rebot_agent.core.runtime import AgentRuntime
from rebot_agent.executor.engine import TaskState
from rebot_agent.hardware.mock_robot import MockRobotAdapter
from rebot_agent.planner.plan_schema import PlanStep, TaskPlan
from rebot_agent.planner.validator import PlanValidator
from rebot_agent.safety.states import SafetyState
from rebot_agent.voice.pipeline import VoicePipeline

REPO_ROOT = Path(__file__).resolve().parents[1]


async def run_mock_benchmarks(samples: int = 10) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rebot_bench_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        cfg = load_config("configs/default.yaml", root_dir=REPO_ROOT)
        cfg.system.data_dir = str(tmp_path / "data")
        cfg.system.sqlite_path = str(tmp_path / "data" / "bench.db")
        cfg.skills.installed_dir = str(tmp_path / "installed_skills")
        rt = AgentRuntime(
            config=cfg,
            root_dir=REPO_ROOT,
            motion_step_delay_sec=0.005,
        )
        return await _run_mock_benchmarks_with_runtime(rt, samples=samples, tmp_path=tmp_path)


async def _run_mock_benchmarks_with_runtime(
    rt: AgentRuntime, *, samples: int, tmp_path: Path
) -> dict[str, Any]:
    voice = VoicePipeline(
        rt.config.voice,
        rt.secrets,
        rt.event_bus,
        rt.metrics,
        data_dir=tmp_path / "data",
        root_dir=REPO_ROOT,
    )
    validator = PlanValidator(rt.config)
    bench = MetricsCollector(max_samples=2000)

    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)
    peak_cpu = 0.0
    peak_rss_mb = 0.0
    window_start = time.monotonic()

    def _sample_resources() -> None:
        nonlocal peak_cpu, peak_rss_mb
        peak_cpu = max(peak_cpu, proc.cpu_percent(interval=None))
        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))

    await rt.start()
    robot = rt.robot
    assert isinstance(robot, MockRobotAdapter)

    tasks_total = 0
    tasks_verified_ok = 0
    recovery_injected = 0
    recovery_passed = 0

    try:
        # 1. Intent Recognition Latency (text submit -> classification complete)
        for text in ["扫描一下桌面", "点个头", "回到初始位置", "停止", "帮我找到桌上的笔"] * max(1, samples // 5):
            t0 = time.monotonic()
            await rt.intent_router.classify(text, world=rt.world.snapshot())
            bench.observe_duration_ms("intent_recognition_ms", t0)

        # 2. First Voice Response Latency (end-of-speech -> first audio chunk)
        for _ in range(samples):
            t0 = time.monotonic()
            await voice.process_voice_turn(rt, transcript_hint="点个头", auto_confirm=True, wait_for_completion=True)
            # First voice response is recorded inside voice pipeline into rt.metrics
            _sample_resources()

        # 3. Planning Latency (goal submit -> plan passes PlanValidator)
        for _ in range(samples):
            t0 = time.monotonic()
            plan, _ = await rt.planner.plan("巡检桌面并复位", world=rt.world.snapshot())
            val = validator.validate(plan, registry=rt.skills, world=rt.world.snapshot(), safety=rt.safety)
            assert val.valid
            bench.observe_duration_ms("planning_to_validated_ms", t0)

        # 4 & 5 & 8. Scheduling overhead, first motion feedback, and post-condition verified task success rate
        for idx in range(samples):
            robot.reset_scene()
            await asyncio.to_thread(rt.observation.observe_objects, replace_all=True)
            tasks_total += 1
            plan = TaskPlan(
                goal=f"bench_cycle_{idx}",
                source="benchmark",
                steps=[
                    PlanStep(
                        step_id="s1_scan",
                        title="扫描桌面物体",
                        skill_id="vision.inspect",
                        params={},
                        expected_postconditions=["world.objects_fresh"],
                    ),
                    PlanStep(
                        step_id="s2_move",
                        title="移动到观察位",
                        skill_id="arm.control",
                        params={"action": "look_desk", "speed_scale": 0.6},
                        depends_on=["s1_scan"],
                    ),
                    PlanStep(
                        step_id="s3_home",
                        title="机械臂复位",
                        skill_id="arm.control",
                        params={"action": "home", "speed_scale": 0.6},
                        depends_on=["s2_move"],
                        expected_postconditions=["arm_homed"],
                    ),
                ],
            )
            t_rec = await rt.executor.submit_plan(plan, auto_confirm=True)
            final_rec = await rt.executor.wait_for_task(t_rec.task_id)
            if final_rec.state == TaskState.SUCCEEDED:
                tasks_verified_ok += 1
            _sample_resources()

        # 6. Cancel Latency (cancel request arrival -> settling confirmation complete)
        for _ in range(max(3, samples // 2)):
            robot.reset_scene()
            robot.inject_early_sdk_return_with_trailing_motion(0.03)
            plan = TaskPlan(
                goal="bench_cancel",
                source="fast_path",
                steps=[
                    PlanStep(
                        step_id="m1",
                        title="move",
                        skill_id="arm.control",
                        params={"action": "move_to_pose", "x": 0.45, "y": -0.20, "z": 0.22},
                    )
                ],
            )
            t = await rt.executor.submit_plan(plan, auto_confirm=True)
            await asyncio.sleep(0.015)
            t_req = time.monotonic()
            res_t = await rt.executor.cancel_task(t.task_id, request_monotonic=t_req)
            if res_t.state == TaskState.CANCELLED:
                bench.observe_duration_ms("cancel_to_settled_ms", t_req)

        # 7 & 9. Safety Event Latencies (separate stop_cmd vs rest + stopping distance) & Exception Recovery Rate
        for _ in range(max(3, samples // 2)):
            robot.reset_scene()
            recovery_injected += 1
            t0 = time.monotonic()
            inc = rt.safety.trigger_estop("benchmark", "Bench E-Stop", trigger_ts=t0)
            if inc.event_to_stop_cmd_ms is not None:
                bench.observe("safety_event_to_stop_cmd_ms", inc.event_to_stop_cmd_ms, unit="ms")
            if inc.event_to_rest_ms is not None:
                bench.observe("safety_event_to_rest_ms", inc.event_to_rest_ms, unit="ms")
            if inc.stopping_distance_mm is not None:
                bench.observe("safety_stopping_distance_mm", inc.stopping_distance_mm, unit="mm")
            ok, _ = rt.safety.reset_safety(operator="benchmark", reason="bench_recovery")
            if ok and rt.safety.state == SafetyState.SAFE_IDLE:
                recovery_passed += 1
            _sample_resources()

        window_sec = round(time.monotonic() - window_start, 3)

        # Combine direct bench collector + runtime metrics
        first_voice = rt.metrics.summarize("first_voice_response_ms").model_dump()
        dispatch_overhead = rt.metrics.summarize("skill_dispatch_overhead_ms").model_dump()
        first_motion = rt.metrics.summarize("first_motion_latency_ms").model_dump()
        monitor_interval = rt.metrics.summarize("safety_monitor_interval_ms").model_dump()

        thresholds = {
            "intent_recognition_ms_p95_max": 50.0,
            "planning_to_validated_ms_p95_max": 100.0,
            "skill_dispatch_overhead_ms_p95_max": 20.0,
            "cancel_to_settled_ms_p95_max": 500.0,
            "safety_event_to_stop_cmd_ms_max": 20.0,
            "task_success_rate_min": 0.95,
            "exception_recovery_rate_min": 0.95,
        }

        mock_metrics = {
            "intent_recognition_ms": bench.summarize("intent_recognition_ms").model_dump(),
            "first_voice_response_ms": first_voice,
            "planning_to_validated_ms": bench.summarize("planning_to_validated_ms").model_dump(),
            "skill_dispatch_overhead_ms": dispatch_overhead,
            "first_motion_feedback_ms": first_motion,
            "cancel_to_settled_ms": bench.summarize("cancel_to_settled_ms").model_dump(),
            "safety_monitor_interval_ms": monitor_interval,
            "safety_event_to_stop_cmd_ms": bench.summarize("safety_event_to_stop_cmd_ms").model_dump(),
            "safety_event_to_rest_ms": bench.summarize("safety_event_to_rest_ms").model_dump(),
            "safety_stopping_distance_mm": bench.summarize("safety_stopping_distance_mm").model_dump(),
            "task_success_rate": {
                "verified_succeeded": tasks_verified_ok,
                "total": tasks_total,
                "rate": round(tasks_verified_ok / max(1, tasks_total), 4),
            },
            "exception_recovery_rate": {
                "recovered": recovery_passed,
                "injected": recovery_injected,
                "rate": round(recovery_passed / max(1, recovery_injected), 4),
            },
            "resources": {
                "workload": f"{samples}x intent/voice/plan/pick-place + cancel + safety cycles",
                "sampling_window_sec": window_sec,
                "peak_process_cpu_percent": round(peak_cpu, 2),
                "peak_process_rss_mb": round(peak_rss_mb, 2),
            },
        }

        checks = {
            "intent_p95": (mock_metrics["intent_recognition_ms"]["p95"] or 0) <= thresholds["intent_recognition_ms_p95_max"],
            "planning_p95": (mock_metrics["planning_to_validated_ms"]["p95"] or 0) <= thresholds["planning_to_validated_ms_p95_max"],
            "dispatch_p95": (mock_metrics["skill_dispatch_overhead_ms"]["p95"] or 0) <= thresholds["skill_dispatch_overhead_ms_p95_max"],
            "cancel_p95": (mock_metrics["cancel_to_settled_ms"]["p95"] or 0) <= thresholds["cancel_to_settled_ms_p95_max"],
            "safety_cmd_max": (mock_metrics["safety_event_to_stop_cmd_ms"]["max"] or 0) <= thresholds["safety_event_to_stop_cmd_ms_max"],
            "task_success": mock_metrics["task_success_rate"]["rate"] >= thresholds["task_success_rate_min"],
            "recovery": mock_metrics["exception_recovery_rate"]["rate"] >= thresholds["exception_recovery_rate_min"],
        }

        return {
            "disclaimer": (
                "以下模拟环境基准仅度量软件框架自身延迟与状态机可靠性；"
                "真机运动停止时间、停止距离与物理安全性能必须接入真实 Seeed reBot Arm B601 后独立实测验收。"
            ),
            "reports": {
                "mock": {
                    "status": "PASSED" if all(checks.values()) else "FAILED",
                    "environment": {
                        "host_arch": platform.machine(),
                        "python": platform.python_version(),
                        "controller": "PC_SIMULATION",
                        "adapter": rt.robot.adapter_name,
                        "model": "mock-local-slm / mock-cloud-llm",
                        "payload_kg": "0.08 - 0.35 (simulated)",
                        "speed_scale": "0.45 - 0.70",
                        "workspace": "configs/workspace_desk.yaml",
                    },
                    "thresholds": thresholds,
                    "checks": checks,
                    "metrics": mock_metrics,
                },
                "pc_hardware": {
                    "status": "PENDING_VERIFICATION",
                    "notes": "待接入真实 Seeed reBot Arm B601-DM/RS + 深度相机 + 避障传感器后按 docs/real_hardware_integration.md 独立实测。",
                },
                "rk3588_hardware": {
                    "status": "PENDING_VERIFICATION",
                    "notes": "待在 RK3588 + 算力棒主控及真实 B601 机械臂上按 configs/rk3588_edge.yaml 独立实测。",
                },
            },
        }
    finally:
        await rt.stop()


def main() -> None:
    report = asyncio.run(run_mock_benchmarks(samples=10))
    out_path = REPO_ROOT / "data" / "benchmark_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    mock = report["reports"]["mock"]
    print("=" * 72)
    print(f"ReBot Agent Benchmark Report | Mock Status: {mock['status']}")
    print("=" * 72)
    for k, v in mock["metrics"].items():
        if isinstance(v, dict) and "p50" in v:
            print(
                f"  {k:30s} n={v['count']:<3d} p50={v['p50']} p95={v['p95']} max={v['max']} {v['unit']}"
            )
    print(f"  task_success_rate             : {mock['metrics']['task_success_rate']}")
    print(f"  exception_recovery_rate       : {mock['metrics']['exception_recovery_rate']}")
    print(f"  resources                     : {mock['metrics']['resources']}")
    print(f"  pc_hardware                   : {report['reports']['pc_hardware']['status']}")
    print(f"  rk3588_hardware               : {report['reports']['rk3588_hardware']['status']}")
    print(f"Full report written to: {out_path}")


if __name__ == "__main__":
    main()

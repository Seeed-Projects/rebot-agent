#!/usr/bin/env python3
"""Seeed reBot Arm B601-DM Stage-1 Bring-up & Layer-1 Safety Diagnostic Utility.

Usage:
  1) Safe read-only diagnostic (NO motor torque enabled, verifies REAL per-motor CAN feedback,
     USB serial port identity, Pinocchio FK, USB cameras, and ReSpeaker XVF3800 DoA):
       uv run python scripts/b601_dm_bringup_check.py --read-only
       uv run python scripts/b601_dm_bringup_check.py --read-only --port /dev/ttyACM1

  2) Read-only live monitor & manual gripper stroke measurement (ZERO torque, motors DISABLED):
       uv run python scripts/b601_dm_bringup_check.py --monitor

  3) Conservative low-speed motion & park smoke test (<= 0.35 rad/s, explicit YES prompt,
     automatic drop-proof park in try/finally + SIGINT/SIGTERM):
       uv run python scripts/b601_dm_bringup_check.py --motion-smoke
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _check_peripherals() -> None:
    from rebot_agent.hardware.rebot_b601 import discover_dm_serial_ports

    print("\n[1/3] Checking USB cameras, USB-to-CAN serial ports & ReSpeaker XVF3800...")
    video_devs = sorted(str(p) for p in Path("/dev").glob("video*"))
    print(f"  USB video devices : {video_devs or 'NONE detected'}")

    ports = discover_dm_serial_ports()
    if not ports:
        print("  USB serial ports  : NONE detected (/dev/ttyACM* or /dev/ttyUSB*)")
    else:
        print("  USB serial ports  :")
        for p in ports:
            if p.is_dm_candidate:
                tag = "[Damiao USB-CAN candidate]"
            elif p.is_likely_non_can:
                tag = "[NON-CAN device - DO NOT USE for arm]"
            else:
                tag = "[unknown serial]"
            vid_pid = f"{p.vid}:{p.pid}" if p.vid else "n/a"
            desc = f"{p.manufacturer} {p.product}".strip() or "unknown"
            by_id = f" -> {p.by_id}" if p.by_id else ""
            print(f"    - {p.device:<13} ({vid_pid}) {desc:<28} {tag}{by_id}")

    try:
        from rebot_agent.voice.respeaker_doa import ReSpeakerDoaReader

        reader = ReSpeakerDoaReader()
        try:
            reading = reader.read()
            if reading.available:
                print(
                    f"  ReSpeaker DoA     : ONLINE (VID={reading.vendor_id}, PID={reading.product_id}, "
                    f"DOA={reading.adjusted_doa_deg}°, speech={reading.speech_detected})"
                )
            else:
                print(f"  ReSpeaker DoA     : UNAVAILABLE ({reading.error})")
        finally:
            reader.close()
    except Exception as exc:
        print(f"  ReSpeaker DoA     : ERROR ({exc})")


def _print_motor_table(per_motor: list[dict[str, object]]) -> None:
    print("  Per-motor CAN feedback:")
    print(
        f"    {'Joint':<9} {'ID':<6} {'Model':<6} {'Status':<20} "
        f"{'Pos(rad)':>9} {'Pos(deg)':>9} {'Tau(Nm)':>8} {'T_mos':>6} {'T_rot':>6}"
    )
    print("    " + "-" * 85)
    for row in per_motor:
        name = str(row["name"])
        mid = f"0x{int(row['motor_id']):02X}"
        model = str(row.get("model") or "-")
        status = str(row["status_label"])
        if not row["online"]:
            print(f"    {name:<9} {mid:<6} {model:<6} {status:<20} {'---':>9} {'---':>9} {'---':>8} {'---':>6} {'---':>6}")
            continue
        pos = float(row["pos"])
        deg = math.degrees(pos)
        tau = float(row["torq"])
        t_mos = float(row["t_mos"])
        t_rot = float(row["t_rotor"])
        print(
            f"    {name:<9} {mid:<6} {model:<6} {status:<20} "
            f"{pos:>+9.4f} {deg:>+8.2f}° {tau:>+8.3f} {t_mos:>5.0f}C {t_rot:>5.0f}C"
        )


def _run_read_only(config_path: str, port_override: str | None = None) -> int:
    from rebot_agent.core.config import load_config
    from rebot_agent.hardware.rebot_b601 import (
        _ensure_sdk_on_path,
        _PinocchioKinematics,
        disconnect_sdk_cleanly,
        poll_verified_motor_states,
        resolve_dm_serial_port,
    )

    cfg = load_config(config_path, root_dir=REPO_ROOT)
    _check_peripherals()

    print("\n[2/3] Checking reBotArm_control_py submodule & Pinocchio DM URDF...")
    sdk_root = _ensure_sdk_on_path()
    if sdk_root is None:
        print("  ERROR: third_party/reBotArm_control_py not found. Run: git submodule update --init --recursive")
        return 1
    urdf = REPO_ROOT / str(cfg.hardware.transport.get("urdf_path", ""))
    kin = _PinocchioKinematics(urdf, ee_frame=str(cfg.hardware.transport.get("end_effector_frame", "end_link")))
    xyz0, _ = kin.fk([0.0] * 6)
    print(f"  Pinocchio DM URDF : OK ({urdf.name}) | zero FK = ({xyz0[0]:+.3f}, {xyz0[1]:+.3f}, {xyz0[2]:+.3f})m")

    raw_port = port_override or str(cfg.hardware.transport.get("serial_port", "auto"))
    try:
        serial_port, _ = resolve_dm_serial_port(raw_port)
    except Exception as exc:
        print(f"\n[3/3] ERROR resolving Damiao serial port ({raw_port!r}): {exc}")
        return 1

    print(f"\n[3/3] Connecting to B601-DM bus READ-ONLY on {serial_port} (motors stay DISABLED, zero torque)...")
    from reBotArm_control_py.actuator import RebotArm

    hw_yaml = str(cfg.hardware.transport.get("sdk_hardware_yaml", "rebotarm_dm.yaml"))
    arm = RebotArm(hw_yaml=hw_yaml)
    if hasattr(arm, "_channel"):
        arm._channel = serial_port

    arm.connect()
    try:
        gripper_installed = any(p.peripheral_id == "gripper" and p.installed for p in cfg.hardware.peripherals)
        telemetry = poll_verified_motor_states(
            arm,
            arm_dof=cfg.hardware.arm_limits.dof,
            max_polls=25,
            poll_interval_s=0.03,
            require_gripper=gripper_installed,
        )
        _print_motor_table(telemetry.per_motor)

        if telemetry.missing_arm_motors or (gripper_installed and telemetry.missing_gripper):
            missing = list(telemetry.missing_arm_motors)
            if gripper_installed and telemetry.missing_gripper:
                missing.append("gripper(0x07)")
            print(f"\nFAILED: No CAN feedback received from: {missing}")
            print("Troubleshooting:")
            print(f"  1. Verify serial port: currently using {serial_port} (try --port /dev/ttyACM1 or --port auto).")
            print("  2. Verify 24V power supply is ON and E-Stop switch is released (power LED lit on arm).")
            print("  3. Check CAN H/L harness connection between Damiao USB-CAN bridge and base/gripper.")
            print("  4. Check Linux dialout permission on serial port (`groups` should include `dialout`).")
            return 1

        if telemetry.faulted_motors:
            print(f"\nWARNING / FAULT: Motor hardware fault flags active: {telemetry.faulted_motors}")
            print("Inspect power supply voltage / motor temperature / CAN wiring before enabling motion!")
            return 1

        q_arm = [float(v) for v in telemetry.q_all[:6]]
        xyz, rpy = kin.fk(q_arm)
        print(
            f"\n  Live EE FK (base) : ({xyz[0]:+.3f}, {xyz[1]:+.3f}, {xyz[2]:+.3f})m "
            f"rpy=({rpy[0]:+.2f}, {rpy[1]:+.2f}, {rpy[2]:+.2f})"
        )

        # Check live joints against URDF limits (catches uncalibrated zero offsets early!)
        limits = cfg.hardware.arm_limits
        out_of_range: list[str] = []
        for idx, qv in enumerate(q_arm):
            lo, hi = limits.joint_min_rad[idx], limits.joint_max_rad[idx]
            if not (lo - 0.05 <= qv <= hi + 0.05):
                out_of_range.append(f"J{idx + 1}={qv:+.3f}rad outside [{lo:.2f}, {hi:.2f}]")
        if out_of_range:
            print(f"  LIMIT WARNING     : {'; '.join(out_of_range)}")
            print("                      If the arm is in folded resting pose, run upstream zero calibration first.")

        print("\nRead-only telemetry check PASSED (all motors responded with real CAN frames; motors stayed DISABLED).")
        return 0
    finally:
        disconnect_sdk_cleanly(arm, disable_motors=False)


def _run_monitor(config_path: str, port_override: str | None = None) -> int:
    from rebot_agent.core.config import load_config
    from rebot_agent.hardware.rebot_b601 import (
        _ensure_sdk_on_path,
        disconnect_sdk_cleanly,
        poll_verified_motor_states,
        resolve_dm_serial_port,
    )

    cfg = load_config(config_path, root_dir=REPO_ROOT)
    sdk_root = _ensure_sdk_on_path()
    if sdk_root is None:
        print("ERROR: third_party/reBotArm_control_py not found.")
        return 1

    raw_port = port_override or str(cfg.hardware.transport.get("serial_port", "auto"))
    serial_port, _ = resolve_dm_serial_port(raw_port)
    print(f"Live READ-ONLY monitor on {serial_port} (ZERO torque, motors DISABLED).")
    print("Gently move joints / open & close gripper by hand to verify live feedback and stroke. Ctrl+C to stop.\n")

    from reBotArm_control_py.actuator import RebotArm

    hw_yaml = str(cfg.hardware.transport.get("sdk_hardware_yaml", "rebotarm_dm.yaml"))
    arm = RebotArm(hw_yaml=hw_yaml)
    if hasattr(arm, "_channel"):
        arm._channel = serial_port

    arm.connect()
    mins: dict[str, float] = {}
    maxs: dict[str, float] = {}
    try:
        while True:
            telemetry = poll_verified_motor_states(
                arm,
                arm_dof=cfg.hardware.arm_limits.dof,
                max_polls=4,
                poll_interval_s=0.02,
                require_gripper=False,
            )
            parts: list[str] = []
            for row in telemetry.per_motor:
                name = str(row["name"])
                if not row["online"]:
                    parts.append(f"{name}=OFFLINE")
                    continue
                pos = float(row["pos"])
                mins[name] = min(mins.get(name, pos), pos)
                maxs[name] = max(maxs.get(name, pos), pos)
                if name == "gripper":
                    parts.append(f"G={pos:+.3f}rad")
                else:
                    parts.append(f"J{name[-1]}={math.degrees(pos):+6.1f}°")
            print("\r" + "  ".join(parts) + "   ", end="", flush=True)
            time.sleep(0.15)
    except KeyboardInterrupt:
        print("\n\nObserved range summary (rad):")
        for name in mins:
            print(f"  {name:<9}: min={mins[name]:+.4f} rad ({math.degrees(mins[name]):+.1f}°), "
                  f"max={maxs[name]:+.4f} rad ({math.degrees(maxs[name]):+.1f}°)")
        if "gripper" in mins:
            print(
                f"\nTip: Update configs/hardware_b601_dm.yaml with observed gripper range: "
                f"closed/open ≈ [{mins['gripper']:+.3f}, {maxs['gripper']:+.3f}] rad."
            )
    finally:
        disconnect_sdk_cleanly(arm, disable_motors=False)
    return 0


def _run_motion_smoke(config_path: str, port_override: str | None = None) -> int:
    from rebot_agent.core.config import load_config
    from rebot_agent.hardware.rebot_b601 import ReBotB601Adapter

    cfg = load_config(config_path, root_dir=REPO_ROOT)
    if port_override:
        cfg.hardware.transport["serial_port"] = port_override
    print("=== B601-DM Conservative Low-Speed Smoke Test (<= 0.35 rad/s) ===")
    print("Verify BEFORE proceeding:")
    print("  1. Physical 24V E-Stop switch is within arm's reach and tested.")
    print("  2. Desk workspace around the B601-DM arm is completely clear.")
    print("  3. --read-only passed with ALL motors responding (real non-zero/live CAN frames).")
    print("  4. Joint zero positions match DM URDF (folded resting zero pose).")
    ans = input("Type YES to run low-speed home -> gripper -> park smoke test: ").strip()
    if ans != "YES":
        print("Aborted safely without energizing motors.")
        return 0

    # Temporarily bypass config gate ONLY inside this explicit interactive bring-up script
    cfg.hardware.layer1_safety_record.verified = True
    cfg.hardware.transport["default_joint_velocity_rad_s"] = 0.35
    adapter = ReBotB601Adapter(cfg, root_dir=REPO_ROOT)

    def _on_signal(signum: int, _frame: object) -> None:
        print(f"\nSignal {signum} received — soft-stopping and parking before exit...")
        adapter.soft_stop()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    adapter.connect()
    try:
        print("Connected (all motors verified + zero-jump locked). Moving slowly to gentle ready pose (home)...")
        r1 = adapter.home(speed_scale=0.7)
        print("  home:", r1.ok, r1.message)
        time.sleep(0.5)

        print("Testing gripper open -> close -> open...")
        print("  open :", adapter.set_gripper(1.0).message)
        time.sleep(0.5)
        print("  close:", adapter.set_gripper(0.0).message)
        time.sleep(0.5)
        print("  open :", adapter.set_gripper(1.0).message)
        time.sleep(0.5)
    except KeyboardInterrupt:
        print("Interrupted by operator.")
    finally:
        print("Parking arm safely before disabling motor torque...")
        adapter.disconnect(park_first=True)
        print("Disconnected cleanly.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="B601-DM Stage-1 bring-up & safety check")
    parser.add_argument("--config", default="configs/hardware_b601_dm.yaml", help="Hardware YAML config")
    parser.add_argument(
        "--port",
        default=None,
        help="Override serial port (e.g. /dev/ttyACM1, /dev/serial/by-id/..., or 'auto')",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--read-only", action="store_true", help="Verify real per-motor telemetry (ZERO torque)")
    group.add_argument("--monitor", action="store_true", help="Live read-only encoder/gripper monitor (ZERO torque)")
    group.add_argument("--motion-smoke", action="store_true", help="Interactive low-speed motion + park test")
    args = parser.parse_args()

    if args.read_only:
        return _run_read_only(args.config, port_override=args.port)
    if args.monitor:
        return _run_monitor(args.config, port_override=args.port)
    return _run_motion_smoke(args.config, port_override=args.port)


if __name__ == "__main__":
    sys.exit(main())

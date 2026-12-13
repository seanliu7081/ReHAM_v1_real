"""M1 only. Device control and live model transports are deliberately absent."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


def _output(mode: str) -> Path:
    return Path("runs") / f"{mode}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S_%fZ}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="reham-real", description="Offline ReHAM session and camera-only acquisition"
    )
    actions = parser.add_subparsers(dest="command", required=True)
    smoke = actions.add_parser("smoke", help="Run one synthetic wait and finish offline")
    smoke.add_argument("--output", type=Path, help="New run directory")
    actions.add_parser("cameras", help="List connected RealSense devices and serials")
    capture = actions.add_parser("record", help="Record native frames from three D455 cameras")
    capture.add_argument("--config", required=True, type=Path, help="Camera serials and profiles")
    capture.add_argument("--output", type=Path, help="New recording directory")
    capture.add_argument("--frames", type=int, default=15, help="Framesets per camera (default 15)")
    args = parser.parse_args(argv)
    try:
        if args.command == "smoke":
            from .runtime.smoke import run

            result = run(args.output or _output("smoke"))
        elif args.command == "cameras":
            from .sensors.realsense import list_devices

            result = list_devices()
        else:
            from .sensors.realsense import record

            result = record(args.config, args.output or _output("record"), args.frames)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"{args.command} failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. An incomplete recording must not be used.", file=sys.stderr)
        return 130
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0

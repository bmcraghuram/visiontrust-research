import argparse
import json

from .config import load_config
from .data import acquire, acquire_sample, validate
from .device import audit
from .io import write_json
from .smoke import run_smoke


def main():
    parser = argparse.ArgumentParser(prog="visiontrust")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("audit")
    p.add_argument("--output", default="runs/environment.json")
    p = sub.add_parser("data")
    p.add_argument("--root", default="data/oxford-iiit-pet")
    p.add_argument("--download", action="store_true")
    p.add_argument("--sample-only", action="store_true", help="Only acquire/check boxer_16, explicitly partial")
    p.add_argument("--limit", type=int)
    p.add_argument("--output", default="runs/dataset-validation.json")
    p = sub.add_parser("smoke")
    p.add_argument("--config", default="configs/smoke.json")
    p.add_argument("--run-id", required=True)
    p.add_argument("--stop-after-checkpoint", action="store_true")
    args = parser.parse_args()
    if args.command == "audit":
        result = audit()
        write_json(args.output, result)
    elif args.command == "data":
        if args.limit is not None and args.limit <= 0:
            parser.error("--limit must be positive")
        if args.download:
            (acquire_sample if args.sample_only else acquire)(args.root)
        try:
            result = validate(args.root, args.limit, ["boxer_16"] if args.sample_only else None)
        except (OSError, ValueError) as exc:
            result = {"valid": False, "full_validation": False, "schema_error": str(exc),
                      "error_type": type(exc).__name__}
        write_json(args.output, result)
        print(json.dumps(result, indent=2))
        if not result["valid"]:
            raise SystemExit(1)
        return
    else:
        result = run_smoke(load_config(args.config), args.run_id, args.stop_after_checkpoint)
    print(json.dumps(result, indent=2))

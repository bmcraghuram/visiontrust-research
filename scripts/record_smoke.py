"""Measure real-data checkpoint/restart across separate CLI processes."""
import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

from visiontrust.config import load_config
from visiontrust.io import digest, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", default="configs/sample-smoke.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    command = [sys.executable, "-m", "visiontrust", "smoke", "--config", args.config, "--run-id", args.run_id]
    results, hashes = [], []
    for options in (["--stop-after-checkpoint"], [], []):
        completed = subprocess.run(command + options, capture_output=True, text=True, check=True)
        results.append(json.loads(completed.stdout))
        hashes.append(digest(Path(cfg["output_root"]) / args.run_id / "step-00000000.pt"))
    if [r["status"] for r in results] != ["checkpointed", "complete", "already_complete"]:
        raise RuntimeError("Unexpected fresh/checkpoint/restart lifecycle; choose a fresh run ID")
    if not results[1]["resumed"] or results[1]["training_steps"] != 0 or len(set(hashes)) != 1:
        raise RuntimeError("Recovery/preservation smoke failed")
    report = {"recorded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "config": cfg, "run_id": args.run_id, "separate_process_invocations": 3,
              "checkpoint_sha256_unchanged": hashes[0], "results": results,
              "note": "Actual official sample; untrained model. No performance metric or training claim."}
    write_json("research/evidence/smoke.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

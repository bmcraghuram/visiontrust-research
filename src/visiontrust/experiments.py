"""Immutable step checkpoints, integrity checks, RNG recovery and crash-safe status.

Use one active writer per run, including across Colab sessions. File locks protect
same-host writers; Drive mounts do not provide reliable distributed locking.
"""
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from .config import config_hash
from .device import audit
from .io import atomic_write, digest, write_json


def rng_state():
    n = np.random.get_state()
    return {"python": random.getstate(), "numpy": [n[0], n[1].tolist(), n[2], n[3], n[4]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        if len(state["cuda"]) != torch.cuda.device_count():
            raise RuntimeError("CUDA device topology changed; exact CUDA RNG resume is unavailable")
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


class Experiment:
    def __init__(self, cfg, run_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
            raise ValueError("Unsafe run ID")
        self.cfg = cfg
        self.path = Path(cfg["output_root"]) / run_id
        self.path.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(str(self.path / ".writer.lock"), timeout=0)

    def __enter__(self):
        self.lock.acquire()
        try:
            manifest = self.path / "manifest.json"
            if manifest.exists():
                if json.loads(manifest.read_text())["config_sha256"] != config_hash(self.cfg):
                    raise ValueError("Run configuration mismatch; choose a new run ID")
            else:
                write_json(manifest, {"config": self.cfg, "config_sha256": config_hash(self.cfg), "environment": audit()})
            return self
        except BaseException:
            self.lock.release()
            raise

    def __exit__(self, *args):
        self.lock.release()

    @property
    def completed(self):
        return (self.path / "completed.json").exists()

    def save(self, step, model, optimizer=None, extra=None, scheduler=None, scaler=None):
        if not self.lock.is_locked:
            raise RuntimeError("Use Experiment as a context manager")
        if type(step) is not int or not 0 <= step <= 99999999:
            raise ValueError("step must be an integer in 0..99999999")
        target = self.path / f"step-{step:08d}.pt"
        if self.completed or target.exists():
            raise FileExistsError("Completed runs and existing checkpoints are immutable")
        existing = sorted(self.path.glob("step-*.pt"))
        if existing and step <= int(existing[-1].stem.split("-")[1]):
            raise ValueError("Checkpoint steps must increase")
        payload = {"schema_version": 1, "step": step, "config_sha256": config_hash(self.cfg),
                   "model": model.state_dict(), "optimizer": optimizer.state_dict() if optimizer else None,
                   "scheduler": scheduler.state_dict() if scheduler else None,
                   "scaler": scaler.state_dict() if scaler else None,
                   "rng": rng_state(), "extra": extra or {}}
        atomic_write(target, lambda stream: torch.save(payload, stream))
        # A crash before sidecar publication leaves an orphan, never a false resumable checkpoint.
        write_json(target.with_suffix(".json"), {"sha256": digest(target), "step": step})
        return target

    def load_latest(self, model, optimizer=None, scheduler=None, scaler=None):
        if not self.lock.is_locked:
            raise RuntimeError("Use Experiment as a context manager")
        files = sorted(self.path.glob("step-*.pt"), reverse=True)
        for target in files:
            sidecar = target.with_suffix(".json")
            if not sidecar.exists():
                continue
            if digest(target) != json.loads(sidecar.read_text())["sha256"]:
                raise ValueError(f"Checkpoint integrity failure: {target.name}")
            # Only load this project's trusted checkpoints. No arbitrary pickle execution.
            state = torch.load(target, map_location="cpu", weights_only=True)
            if state["schema_version"] != 1 or state["config_sha256"] != config_hash(self.cfg):
                raise ValueError("Checkpoint schema/config mismatch")
            model.load_state_dict(state["model"])
            for obj, key in ((optimizer, "optimizer"), (scheduler, "scheduler"), (scaler, "scaler")):
                if obj is not None:
                    if state[key] is None:
                        raise ValueError(f"Checkpoint has no {key} state")
                    obj.load_state_dict(state[key])
            restore_rng(state["rng"])
            return state
        return None

    def complete(self, result):
        if not self.lock.is_locked:
            raise RuntimeError("Use Experiment as a context manager")
        if self.completed:
            raise FileExistsError("Run already completed")
        if not any(p.with_suffix(".json").exists() for p in self.path.glob("step-*.pt")):
            raise RuntimeError("Cannot complete without a published checkpoint")
        write_json(self.path / "completed.json", result)

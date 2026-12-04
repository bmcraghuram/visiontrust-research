import hashlib
import json
import re
from pathlib import Path


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {"name", "seed", "device", "image_size", "pretrained_weights",
                "data_root", "output_root", "sample_id"}
    if set(cfg) != expected:
        raise ValueError(f"Config keys must be exactly {sorted(expected)}")
    for key in ("name", "sample_id"):
        if not isinstance(cfg[key], str) or not re.fullmatch(r"[A-Za-z0-9_-]+", cfg[key]):
            raise ValueError(f"Unsafe {key}")
    if cfg["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("seed must be a uint32")
    if type(cfg["image_size"]) is not int or not 16 <= cfg["image_size"] <= 512:
        raise ValueError("image_size must be 16..512")
    if cfg["pretrained_weights"] is not None:
        raise ValueError("Pretrained weights blocked pending artifact-specific license review")
    for key in ("data_root", "output_root"):
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(f"Invalid {key}")
    return cfg


def config_hash(cfg):
    # Hardware and storage paths may change when moving a run between Windows and Colab.
    scientific = {k: v for k, v in cfg.items() if k not in ("device", "data_root", "output_root")}
    return hashlib.sha256(json.dumps(scientific, sort_keys=True).encode()).hexdigest()

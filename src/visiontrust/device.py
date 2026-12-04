import os
import platform
import random
import shutil
import subprocess
import sys
from importlib.metadata import version

import numpy as np
import torch


def select_device(requested="auto"):
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Unsupported device: {requested}")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; install a CUDA build and check the driver")
    return torch.device("cuda" if requested != "cpu" and torch.cuda.is_available() else "cpu")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def audit():
    smi = shutil.which("nvidia-smi")
    driver = None
    if smi:
        result = subprocess.run([smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=15)
        driver = {"returncode": result.returncode, "output": result.stdout.strip(), "stderr": result.stderr.strip()}
    return {
        "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "logical_cpus": os.cpu_count(), "processor": platform.processor(),
        "packages": {name: version(name) for name in ("torch", "torchvision", "numpy", "Pillow", "filelock")},
        "cuda_available": torch.cuda.is_available(), "torch_cuda_build": torch.version.cuda,
        "cuda_devices": [{"name": torch.cuda.get_device_name(i),
                          "total_memory": torch.cuda.get_device_properties(i).total_memory}
                         for i in range(torch.cuda.device_count())],
        "nvidia_smi": driver, "selected_device": str(select_device()),
        "disk_free_bytes": shutil.disk_usage(".").free,
    }

# Reproduction and evidence

Start from a clean clone at a recorded commit, Python 3.11–3.14. Install CPU requirements and editable package on Windows, or separate Colab requirements on Linux. The observed lock is Windows/CPython 3.14 CPU only. Audit and freeze Colab after installation. `pip check` must pass. Package and driver changes may change numerical behavior.

Run `python -m visiontrust audit`, then `python -m unittest discover -s tests -v`. Acquire and fully validate with `python -m visiontrust data --download`. Preserve `acquisition.json`, validation, environment, package freeze and source SHA. Run the checkpoint/resume smoke in the README. Synthetic unit-test fixtures verify software properties; research measurements use actual inputs.

Preserve the official test split for final evaluation. Future development must produce a seeded validation split from trainval, persist IDs, and never tune on test outcomes. Head annotations describe heads, not entire animals. Define treatment of boundary trimap pixels in future metrics. No validation partition, shift benchmark, IoU, localization or explanation metric is claimed in this release.

Seeds cover Python, NumPy and CPU/CUDA PyTorch. Deterministic algorithms are requested and cuDNN benchmarking disabled. Future GPU operations may additionally require `CUBLAS_WORKSPACE_CONFIG` before CUDA initialization; set it in the trainer if required and do not silently disable determinism. Exact recovery is tested on CPU; switching hardware/software may alter results despite successful state loading.

Save optimizer/scheduler/scaler and RNG plus sample/sampler progress for future training. Checkpoints are append-only through the API. Drive mounts may lag or fail during disconnects; server-side atomicity is not guaranteed. Reconnect, verify SHA-256 sidecars and back up completed runs. Never load untrusted checkpoints. `weights_only=True` and checksums do not authenticate a maliciously replaced checkpoint/sidecar pair.

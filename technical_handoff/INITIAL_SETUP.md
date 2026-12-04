# Initial infrastructure handoff

Project: VisionTrust — Robust Visual Localization, Segmentation and Explainability under Distribution Shift.

Independent AI-assisted research, initialized 2026-12-04. No earlier coursework assets were imported. Repository: https://github.com/bmcraghuram/visiontrust-research (private, verified by authenticated GitHub metadata).

## Implemented

All requested directories exist. The installable `visiontrust` package provides hardware audit, automatic CPU/CUDA selection, deterministic seeds, JSON configurations, official Oxford-IIIT Pet acquisition, validation and an untrained real-input smoke command. Checkpoints include integrity sidecars, model, optimizer, scheduler, scaler and RNG state; existing steps and completed runs are protected. Future trainers must supply sampler/task progress via checkpoint extra metadata. One writer per run is required across Drive mounts.

The local `.venv` is isolated and ignored. Windows CPU dependency versions are recorded. Colab dependencies use CUDA-capable Linux wheels and a separate output-free notebook. Persistent evidence and checkpoints in Colab are configured under `/content/drive/MyDrive/VisionTrust`; that Drive location has not yet been mounted or exercised in this session.

License review is in `docs/licenses.md`. Oxford-IIIT Pet is the initial candidate under CC BY-SA 4.0. No pretrained artifact has been selected or approved, and config rejects non-null pretrained weights. No weights were downloaded. No extensive training was run.

## Validation records

Actual hardware/environment, dataset acquisition scope, software results and smoke records are stored under `research/evidence/`. Refer to the recorded JSON values and test log rather than interpreting skipped hardware checks as passes. The tiny smoke network is randomly initialized and performs zero optimizer steps; it establishes no localization, segmentation or explainability performance.

Final local result: 23 tests run, 22 passed, 1 skipped (CUDA hardware unavailable), 0 failures/errors. `pip check` and Python compilation passed. The real-data test was executed, not skipped. Three separate CLI smoke processes created a checkpoint, recovered it, and recognized the completed run; the checkpoint SHA-256 stayed unchanged. The preserved checkpoint is under ignored `runs/initial-cpu-smoke-20261204/`.

The complete annotation archive matched published MD5 `95a8c909bbe2e81eed6a22bccdf3f68f`. Official manifests have 3,680 trainval and 3,669 test IDs with no overlap. Only `boxer_16` was image/mask/head-box validated; its report explicitly has `full_validation: false`. Its image came from a fresh bounded official tar-stream acquisition; the full image archive checksum was not verified. No full-dataset success is claimed.

## Remaining work before substantive experiments

1. Complete the full official image archive download and validate every sample. The current Oxford server transfer was around 60–100 KB/s, implying hours for the 755 MiB image archive. Bounded real-sample acquisition and full annotation-archive verification are available; that is not full dataset clearance. Large partial transfers remain ignored locally.
2. Execute the notebook in an actual Colab CPU/GPU runtime, verify persistent Drive checkpoint recovery after reconnecting, and retain its environment freeze and evidence. Local mocked CUDA detection does not validate kernels or a driver.
3. Select a specific pretrained model artifact and review its weight/training-data terms before enabling it. Resolve the older archive README's research-only wording against the current publisher webpage before commercial use or external dataset/weight distribution; see `docs/licenses.md`.
4. Define a train/validation split within trainval, localization/segmentation/explanation protocols, shift benchmarks and evaluation statistics. Keep test untouched for final evaluation.

## Reproduce

Use README setup commands or `scripts/setup_local.ps1`. Run `python scripts/validate_setup.py` to record actual local tests. For bounded acquisition use `python -m visiontrust data --download --sample-only`, then smoke with `--config configs/sample-smoke.json`. Use a new run ID; `--stop-after-checkpoint` creates an interruption boundary and the next invocation recovers it. The full route omits `--sample-only` and uses `configs/smoke.json`.

Before committing, stage only source and small reviewed evidence, run `python scripts/check_artifacts.py`, and review `git diff --cached`. Preserve completed checkpoints in ignored storage/Drive, never in Git. Source commit identity is available from `git rev-parse HEAD`; the final delivery report records the pushed commit SHA.

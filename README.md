# VisionTrust — Robust Visual Localization, Segmentation and Explainability under Distribution Shift

A new independent AI-assisted computer vision research project. This is not an extension of completed coursework. This initial implementation provides research infrastructure; no trained baseline or robustness result is claimed.

Private repository: https://github.com/bmcraghuram/visiontrust-research

## Environment

Windows laptop: local development, CPU tests and small experiments. Google Colab: optional free GPU runtime. Google Drive: persistent checkpoints, outputs and evidence under `/content/drive/MyDrive/VisionTrust`. No paid API or mandatory paid compute is used. Free Colab GPU allocation is not guaranteed.

Python 3.11–3.14; PyTorch 2.9.1 and torchvision 0.24.1. Local installation was exercised on CPython 3.14, Windows, CPU. Colab CUDA execution remains to be measured; notebook syntax checks are not GPU validation.

## Local setup (PowerShell)

```powershell
git clone https://github.com/bmcraghuram/visiontrust-research.git
cd visiontrust-research
.\scripts\setup_local.ps1
.\.venv\Scripts\python -m visiontrust audit
.\.venv\Scripts\python -m unittest discover -s tests -v
```

The setup script creates a project-only virtual environment. For the recorded Windows environment use `pip install -r requirements-local.lock.txt`, followed by `pip install -e . --no-build-isolation`. This lock records observed versions, not a cross-platform or hashed supply-chain lock. For local NVIDIA hardware install an appropriate CUDA build using the [PyTorch installation selector](https://pytorch.org/get-started/locally/) instead of CPU requirements, then rerun the audit and tests.

## Real dataset smoke

Read [dataset and weight license review](docs/licenses.md) first. Oxford-IIIT Pet is the initial candidate under CC BY-SA 4.0. About 800 MB of archives and additional extracted storage are needed.

```powershell
.\.venv\Scripts\python -m visiontrust data --download
.\.venv\Scripts\python -m visiontrust smoke --run-id local-smoke-001 --stop-after-checkpoint
.\.venv\Scripts\python -m visiontrust smoke --run-id local-smoke-001
.\.venv\Scripts\python -m unittest discover -s tests -v
```

Acquisition verifies published MD5 fingerprints, records SHA-256 provenance and safely extracts regular files/directories. Validation checks official split sizes, duplicate IDs, overlap, all images/masks and available head boxes. It exits nonzero on anomalies and preserves the report. `--limit 8` is an explicitly partial check. No examples are silently dropped.

The smoke performs a real-image forward pass through a tiny random network, saves a checkpoint, and recovers it in a second invocation. It performs zero optimizer steps. No loss value is presented as a performance result. Repeating a completed run returns `already_complete`; choose a new run ID for a new experiment.

If the full image archive is too slow, `python -m visiontrust data --download --sample-only` obtains the first real image (`boxer_16`) from the official tar stream and verifies the complete small annotation archive. Run smoke with `--config configs/sample-smoke.json`. This explicitly partial route cannot verify the full image archive fingerprint and does not establish that the remaining dataset is valid. Its manifest records that limitation. Complete full acquisition/validation before training.

## Configuration and recovery

`configs/smoke.json` controls device (`auto`, `cpu`, `cuda`), seed, image size, sample and paths. CUDA explicitly requested on an unavailable device fails clearly. Pretrained weights are blocked until artifact-specific terms have been reviewed. `auto` selects CUDA when available, otherwise CPU.

Each run stores its initial config, environment, immutable numbered checkpoints, checksum sidecars and completion marker. The checkpoint API supports optimizer, scheduler, AMP scaler, Python/NumPy/PyTorch/CUDA RNG state and extra progress metadata. Future trainers must explicitly store sampler position and task-specific state there. Scientific configuration changes require a new run ID. Paths and device may change for Windows/Colab portability; cross-device results need not be bit-identical.

Writes use same-directory temporary files, flush/fsync and replacement. Published checkpoints and completed runs cannot be overwritten through the API. Partial checkpoints lacking a sidecar are not loaded; checksum mismatch fails visibly. Preserve or move orphan files manually after inspection. Never delete a completed checkpoint to restart. Single-host file locks prevent competing writers on that host. Drive does not guarantee cross-session locking or remote durability; use one writer per run, verify checksums after reconnecting, and retain independent backups.

## Colab

Open [the research notebook](notebooks/01_colab_pipeline.ipynb) in Colab. Mount Drive, clone this private repository with an ephemeral read-only token, pin a trusted commit, install the CUDA-capable dependency pair and restart if needed. The notebook records source SHA, environment, package freeze, validation, tests and smoke results to Drive. Credentials are not saved. Dataset extraction uses temporary Colab storage; outputs/checkpoints use the persistent root. No training loop is included.

## Architecture

| Path | Purpose |
| --- | --- |
| `configs/` | Experiment configurations |
| `src/visiontrust/` | Devices, acquisition, validation, checkpoints and CLI |
| `notebooks/` | Output-free Colab pipeline |
| `scripts/` | Local setup and staged artifact checks |
| `tests/` | CPU tests, real-data integration and hardware-gated CUDA check |
| `app/` | Future review application boundary |
| `docs/` | License, privacy and reproducibility guidance |
| `research/` | Independent research scope and measured evidence |
| `technical_handoff/` | Actual status, commands, limitations and next work |

## Git and evidence

Keep the remote private. `.gitignore` excludes data, checkpoints, caches, environments and common credential files. After staging run `python scripts/check_artifacts.py`; it checks the index for large files, disallowed artifact paths, common secret formats and notebook outputs. This complements manual review and is not a complete secret scanner. Never embed tokens in notebook cells, Git remotes or tracked configuration. See [privacy](docs/privacy.md), [reproducibility](docs/reproducibility.md) and [handoff](technical_handoff/INITIAL_SETUP.md).

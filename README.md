# VisionTrust
### How much supervision is needed for robust visual segmentation?

VisionTrust investigates whether pretrained visual representations can reduce the number of annotated images needed for dense prediction, and whether corruption-aware training improves segmentation when image quality changes.

The study began with a ResNet18 U-Net baseline, expanded to matched foundation-model experiments, and then examined the effect of feature fusion, boundary supervision, augmentation and consistency training. The final comparison separates the composite SARA method from a matched augmentation control.

[Research notebook](RESEARCH_WALKTHROUGH.ipynb) · [Executed notebook](RESEARCH_WALKTHROUGH_EXECUTED.ipynb) · [Execution receipt](RESEARCH_EXECUTION_RECEIPT.json) · [Manuscript](research/manuscript.md) · [Results](research/RESULTS.md) · [Reproducibility](research/REPRODUCIBILITY.md) · [Repository map](REPOSITORY_MAP.md)

![Label efficiency across pretrained encoders](research/figures/label_efficiency.svg)

*Development IoU across fixed label budgets; plotted values and seed variability come from the archived benchmark.*

## What the experiments found

| Result | Evidence |
| --- | --- |
| DINOv2 with 100 labels: 90.59% development IoU; ConvNeXt V2 with 1,000 labels: 89.23% | Matched frozen-encoder comparisons |
| Composite SARA: +8.71 pp shifted IoU (95% CI 8.44–8.98) | 3,069 previously unused Oxford test images in the original advanced study |
| Composite SARA: +3.41 pp external IoU (95% CI 2.46–4.49) | 243 Pascal VOC cat/dog images, no external fine-tuning |
| Additional consistency vs matched augmentation: +0.307–0.422 pp Oxford IoU | Follow-up at 1,000, 2,000 and 2,480 labels |

The last comparison matters: the much larger SARA-versus-clean improvement changes feature fusion and boundary supervision as well as training, so it cannot be attributed to consistency alone. External follow-up at two budgets has intervals crossing zero. The explanation-aware failure-detection and prototype studies did not establish practical benefits.

![Incremental effects against matched augmentation](research/figures/consistency_effects.svg)

## Experimental workflow

| Stage | What happens | Where to read or run |
| --- | --- | --- |
| 1. Data and splits | Oxford-IIIT Pet trainval, nested training labels, 600 development and 600 calibration images, disjoint official test cohorts | [Data pipeline](src/visiontrust/colab_minimal.py), [baseline notebook](notebooks/VisionTrust_01_Baseline_Colab.ipynb) |
| 2. Baseline | ResNet18 U-Net, mask preparation and foreground metrics | [Baseline notebook](notebooks/VisionTrust_01_Baseline_Colab.ipynb) |
| 3. Representation study | Frozen ResNet18, SegFormer, ConvNeXt V2 and DINOv2; matched label counts and seeds | [Master pipeline](notebooks/VisionTrust_Master_Research_Pipeline.ipynb), [benchmark data](research/evidence/benchmark_summary.csv) |
| 4. Robustness and ablations | Feature fusion, boundary loss, augmentation, corruption stress tests and reliability diagnostics | [Advanced pipeline](notebooks/VisionTrust_Advanced_Research_Pipeline.ipynb), [core implementation](src/visiontrust/research_core.py) |
| 5. Controlled follow-up | Matched label budgets, augmentation/consistency, external transfer, paired intervals and reproduction checks | [Final consolidated notebook](notebooks/VisionTrust_Final_Consolidated.ipynb), [external notebook](notebooks/VisionTrust_External_Validation.ipynb) |
| 6. Evidence audit | Recompute archived intersection/union counts, inspect model/data cards and validation logs | [Count audit](scripts/audit_frozen_counts.py), [evidence](research/evidence/), [validation](research/VALIDATION.md) |

The source notebooks contain the actual training and evaluation implementations. Their committed copies are output-free; original owner-run results are recorded separately. Some notebooks are historical alternatives rather than additional required stages. The GPU-dependent experiments are distinct from the CPU evidence viewer.

## Explore the results locally

Clone this private repository with authorized access. Python 3.11+ is sufficient for the evidence studio:

```sh
python app/evidence_dashboard.py
```

Open http://127.0.0.1:8765. The viewer filters committed summaries and confidence intervals; it does not perform segmentation inference. For a cell-based numerical exploration, install JupyterLab, pandas, NumPy, Matplotlib and ipywidgets and open [RESEARCH_WALKTHROUGH.ipynb](RESEARCH_WALKTHROUGH.ipynb).

## Reproduce the training

1. Read [dataset/model terms](docs/licenses.md), [methodology](research/METHODOLOGY.md) and [reproduction guide](research/REPRODUCIBILITY.md).
2. Use a compatible authorized Colab GPU runtime and the original Drive artifacts. Start with the baseline and master stages if their verified outputs are absent.
3. Use the advanced notebook, then the final consolidated notebook with the corresponding preserved checkpoints. Do not mix the master and advanced feature-extraction paths.
4. Compare the saved count and reproduction audits. The corrected Colab reconstructions matched archived metrics; this is not independent third-party GPU replication.

For lightweight code tests, install compatible PyTorch and torchvision, then run `python -m pip install -e .` and `python -m unittest discover -s tests -p "test_research_core.py" -v`. The [validation report](research/VALIDATION.md) specifies which checks actually ran.

## Research scope

Unpublished empirical work; 90 reported training trials, up to 2,480 labeled training images and 3,669 Oxford test images across two cohorts. The principal IoU excludes ambiguous trimap pixels. VOC cat/dog union differs from Oxford single-pet segmentation. Follow-up cohorts are previously inspected; intervals condition on three fixed seeds, and pretraining overlap is unknown. Raw images, full checkpoints and large internal evidence require authorized local access. The [manuscript](research/manuscript.md) and original research records document contributions and limitations. No state-of-the-art, formal risk guarantee or independently replicated novelty claim.

## Evidence verification

[Full-table numerical reanalysis](EVIDENCE_REANALYSIS.json) · [Source screening inventory](review/source_inventory/README.md) · [Run the source and notebook validation](RESEARCH_EXECUTION.md). The audit distinguishes recalculation from fresh training and records failure states explicitly.

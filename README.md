# VisionTrust | Label-efficient and corruption-robust semantic segmentation

**[Interactive research walkthrough](RESEARCH_WALKTHROUGH.ipynb)** — Start here for the scientific question, experimental design, step-by-step executable cells, result comparisons and interpretation. Open locally in JupyterLab to run the interactive controls. The notebook reanalyzes archived evidence; the original training and validation records remain authoritative.


**Research focus:** Vision foundation models, dense prediction, data efficiency and robustness.

## 1. Research question
How do frozen pretrained visual representations and corruption-aware training affect segmentation quality when labeled data are scarce or image distributions change?

## 2. Experimental design
The research compares DINOv2 and ConvNeXt V2 representations, segmentation decoders, augmentation and consistency-based objectives on Oxford-IIIT Pet, with a separate Pascal VOC evaluation without fine-tuning. Follow-up cohorts have prior experimental exposure.

## 3. Methodology
1. Prepare authorized images, masks and predefined label budgets.
2. Extract frozen representations and train segmentation decoders under matched conditions.
3. Evaluate clean and corrupted images using IoU; exclude ambiguous trimap pixels in the principal metric.
4. Compare the composite SARA method against a clean baseline and isolate incremental consistency using matched augmentation arms.
5. Evaluate external transfer without fine-tuning, estimate uncertainty across archived predictions and retain negative findings.

## 4. Results

| Measurement | Observed result |
| --- | ---: |
| Training trials reported | 90 |
| Maximum unique labeled training images | 2,480 |
| Oxford-IIIT Pet test images across two cohorts | 3,669 |
| External Pascal VOC evaluation | 243 images |
| Composite SARA vs single-layer clean baseline, shifted IoU | +8.71 pp (95% CI 8.44–8.98) |
| Composite SARA external IoU | +3.41 pp (95% CI 2.46–4.49) |
| Incremental consistency vs matched augmentation, Oxford | +0.307–0.422 pp |

DINOv2 with 100 labels exceeded the matched ConvNeXt V2 decoder with 1,000 labels on development IoU. The larger composite comparison changes decoder architecture and boundary supervision as well as training; it does not isolate consistency or augmentation. Negative explanation-consistency and prototype results are retained.

![Label-efficiency comparison](research/figures/label_efficiency.svg)

![Matched consistency comparison](research/figures/consistency_effects.svg)

## 5. Reproduce and inspect
1. Clone with authorized access. Review [license notes](docs/licenses.md).
2. Read the [mathematical methodology](research/METHODOLOGY.md) and [reproducibility guide](research/REPRODUCIBILITY.md).
3. Inspect the [archived evidence](research/evidence/) and [notebooks](notebooks/). Use the final consolidated notebook and authorized owner Drive artifacts for full reproduction; the source notebooks are output-free.
4. Launch the local evidence viewer (Python 3.11+):
   ```sh
   python app/evidence_dashboard.py
   ```
   Open http://127.0.0.1:8765. It displays archived results, not live segmentation inference.
5. For lightweight checks, install compatible PyTorch/torchvision and run:
   ```sh
   python -m pip install -e .
   python -m unittest discover -s tests -p "test_research_core.py" -v
   python -m unittest discover -s tests -p "test_evidence_dashboard.py" -v
   ```
   See [validation](research/VALIDATION.md) for actual prior check scope.

## 6. Research documentation
[Manuscript draft](research/manuscript.md) · [Results](research/RESULTS.md) · [Model/data card](research/MODEL_DATA_CARD.md) · [Related work](research/RELATED_WORK.md) · [Interview guide](research/INTERVIEW_GUIDE.md).

Unpublished empirical work. External target semantics differ, confidence intervals condition on three seeds, and pretraining overlap is unknown. No formal risk guarantee or comprehensive novelty review. Raw images, weights, credentials and large per-image files remain outside Git. Development assistance and contribution boundaries are recorded in the original manuscript and research documentation; no claim of unaided implementation. Keep private.


# VisionTrust — label-efficient and corruption-robust visual segmentation

Independent empirical research on frozen foundation models, dense prediction, corruption-aware training and reliability. AI-assisted, unpublished, and not a claim of state-of-the-art performance.

## Research highlights

| Finding | Observed result |
|---|---:|
| Completed training trials | 90 reported |
| Maximum unique labeled training images | 2,480 |
| Official Oxford-IIIT Pet test images across two cohorts | 3,669 |
| External Pascal VOC evaluation (no fine-tuning) | 243 images |
| Original SARA vs single-layer clean baseline, shifted IoU | +8.71 pp (95% CI 8.44–8.98) |
| Original SARA external IoU | +3.41 pp (95% CI 2.46–4.49) |
| Incremental consistency vs matched augmentation, Oxford | +0.307–0.422 pp |
| Reproduction | Corrected Colab audits passed |

DINOv2 with 100 labels exceeded the matched ConvNeXt V2 decoder with 1,000 labels on development IoU. The additional consistency objective provided a small improvement over the matched augmentation arm; the larger comparison to clean training also changes the decoder architecture and boundary supervision, so it does not isolate augmentation. Negative explanation-consistency and prototype results are retained.

## Browse the research

- [Manuscript draft](research/manuscript.md)
- [Results and caveats](research/RESULTS.md)
- [Evidence archive](research/evidence/)
- [Reproducibility guide](research/REPRODUCIBILITY.md)
- [Model/data card](research/MODEL_DATA_CARD.md)
- [Validation report](research/VALIDATION.md)
- [Mathematical methodology](research/METHODOLOGY.md)
- [Related-work comparison](research/RELATED_WORK.md)
- [PhD interview guide](research/INTERVIEW_GUIDE.md)

![Label efficiency from archived benchmark](research/figures/label_efficiency.svg)

![Matched augmentation-controlled effect estimates](research/figures/consistency_effects.svg)

## Run the local evidence studio

Python 3.11+; the viewer itself requires only the standard library:

```sh
python app/evidence_dashboard.py
```

Open http://127.0.0.1:8765. Explore archived metrics, filter model comparisons and inspect the confidence intervals. This is a local results viewer, not a deployed site or a live segmentation service.

## Reproduce the experiments

The six output-free source notebooks under [notebooks](notebooks/) preserve the original research implementations. The main stages are baseline, master, advanced and final consolidated; the foundation benchmark and external validation notebooks are intermediate alternatives, not required additional runs. Use the final notebook with the owner’s existing authorized Drive artifacts. Do not rerun the frozen experiment merely to browse results.

The original setup infrastructure remains available under src/visiontrust, configs and scripts. The notebook-derived reusable core is src/visiontrust/research_core.py. The original notebook paths remain authoritative. Before using datasets or pretrained weights, review [license notes](docs/licenses.md) and the applicable upstream terms.

## Lightweight checks

```sh
python -m pip install -e .
python -m unittest discover -s tests -p "test_research_core.py" -v
python -m unittest discover -s tests -p "test_evidence_dashboard.py" -v
```

The research-core tests require compatible PyTorch and torchvision. Tests are CPU-only and do not download weights or data. The new dashboard/core tests passed in an isolated local harness with source blob hashes matching the committed files. See the validation report for scope. For saved prediction-count verification, use `python scripts/audit_frozen_counts.py /path/to/budget/oxford_followup` (NumPy and pandas required).

## Limitations and privacy

Principal IoU excludes ambiguous trimap pixels; external VOC target differs from the original single-pet task. Follow-up Oxford and VOC evaluations reuse previously inspected cohorts. Bootstrap intervals condition on three seeds. Pretraining overlap is unknown. No formal risk guarantee or comprehensive novelty review. Raw images, weights, credentials and large internal per-image CSVs are not included; the original Drive manifest preserves checksums for evidence not committed here. The repository is intended to remain private. The original experiments are frozen; the evidence studio is a local application, not a public deployment.

[Historical infrastructure setup](docs/INITIAL_README.md)

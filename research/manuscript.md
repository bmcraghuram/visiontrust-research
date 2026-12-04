# VisionTrust: Label-Efficient and Corruption-Robust Visual Segmentation with Foundation Models
Independent research manuscript draft — December 2026. AI-assisted; not peer-reviewed.

## Abstract
We investigate frozen visual representations, corruption-aware training and image-level reliability for binary segmentation. Across 90 reported training trials on Oxford-IIIT Pet, with up to 2,480 labeled training images, DINOv2 achieved 90.59% development IoU with 100 labels versus 89.23% for ConvNeXt V2 with 1,000 labels under a shared decoder protocol. The SARA configuration improved mean shifted IoU by 8.71 percentage points (95% image-bootstrap CI 8.44–8.98) on 3,069 confirmation images and by 3.41 points (2.46–4.49) on 243 Pascal VOC images without external fine-tuning. Matched augmentation-versus-consistency follow-up controls show small incremental consistency benefits. The clean comparator differs architecturally, so the remaining gain cannot be uniquely assigned to augmentation. Explanation consistency did not improve the primary failure-detection endpoint. Corrected checkpoint reconstruction passed the reported reproduction audits. These findings motivate parsimonious robustness interventions and careful controls rather than claims of architectural superiority.

## Introduction
Segmentation must remain useful when acquisition conditions differ from training. Frozen self-supervised representations offer a potential reduction in annotation cost, but robust clean accuracy does not guarantee reliable masks under corruption. We ask whether label budgets, corruption exposure, consistency learning and reliability features explain observed differences.

## Methods
Oxford trainval was partitioned into nested training budgets and separate 600-image development and calibration sets. The official test split was examined in two cohorts (600 and 3,069). Encoder comparisons use frozen features and a shared lightweight decoder, with seeds 21, 42 and 123. The original multiscale U-Net is a separate comparator. SARA combines intermediate-layer feature fusion, boundary-sensitive supervision, prototype features and transformation consistency. Follow-up controls distinguish clean training, supervised corruption augmentation and augmentation with consistency. The exact executable notebooks, not this narrative, define the loss weights and preprocessing. The principal metric is per-image foreground IoU with ambiguous trimap pixels excluded; strict trimap-based metrics are supplementary. Paired image bootstrap uses 1,000 resamples conditional on fixed seeds. VOC evaluation selects cat/dog union masks and excludes void; no external fitting.

## Results
See RESULTS.md and evidence/final_v3_report.json for numerical results. DINOv2 dominated the matched encoder label-efficiency comparison. Original SARA improved contrast, motion blur and pixelation mean IoU relative to the clean-trained comparator. Prototype ablation showed negligible practical value. The augmentation-controlled follow-up found incremental consistency effects of 0.307–0.422 pp internally and 0.006–0.125 pp externally; external intervals cross zero at 2,000 and 2,480 labels. The original explanation-feature AUROC increment was negative and its interval included zero. Representation stability was descriptively useful under motion blur and pixelation, while conditional refinement added little.

## Discussion
The full method comparison is not evidence that the consistency objective alone delivers the full improvement. The matched augmentation-versus-consistency contrast isolates the additional consistency objective, whose incremental effect is small. The clean arm uses a single-layer decoder without boundary loss; the augmented arms use multi-layer fusion and boundary loss, so the clean-to-augmented contrast does not isolate augmentation alone. The external cohort supports transfer to a related task, not universal robustness. The initial reproduction failure was retained and subsequently resolved by restoring the original feature extraction procedure.

## Limitations and conclusion
Follow-up Oxford comparisons reuse inspected images; VOC follow-ups reuse one external cohort. Bootstrap intervals condition on three seeds. Pretraining overlap is unknown, boundary targets approximate contours, and calibration is empirical rather than distribution-free. DINOv3 and SAM2 were not evaluated. No claim of verified novelty, state-of-the-art performance or publication acceptance is made. The contribution is an empirical controlled study and reproducibility record.

## References / methodological context
- Oquab et al., DINOv2: Learning Robust Visual Features without Supervision, https://arxiv.org/abs/2304.07193
- Parkhi et al., Cats and Dogs, CVPR 2012, https://www.robots.ox.ac.uk/~vgg/data/pets/
- Everingham et al., PASCAL Visual Object Classes, https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/
- Ronneberger et al., U-Net, https://arxiv.org/abs/1505.04597
These are background references, not a comprehensive novelty review.

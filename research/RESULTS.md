# VisionTrust — frozen empirical results
Independent AI-assisted research, December 4, 2026. Unpublished; novelty and peer review not established.

## Study design
90 reported training trials: one ResNet18 U-Net pilot, 36 encoder comparisons, two adaptation runs, 24 SARA ablations, 27 matched follow-up runs. Oxford-IIIT Pet trainval: 2,480 maximum unique training images, 600 development and 600 calibration. Official test: initial 600 and remaining 3,069 images. External Pascal VOC validation: 243 cat/dog images, no external training. Duplicate screening detected no overlap; pretraining overlap unknown.

## Results
Matched frozen encoders, mean development foreground IoU (100/500/1000 labels): DINOv2 90.59/95.94/96.88%; ConvNeXt V2 76.69/86.62/89.23%; SegFormer encoder 73.23/81.41/84.99%; ResNet18 64.82/74.51/77.45%. Three fixed seeds. Original U-Net is a separate multiscale comparator.

SARA versus matched single-layer baseline, mean shifted IoU: +8.7125 percentage points (image bootstrap 95% CI 8.4406–8.9781), 3,069 previously unused test images. Clean 97.90 vs 97.26%; contrast 97.72 vs 97.10%; motion blur 80.21 vs 72.19%; pixelation 45.44 vs 27.94%. Ambiguous trimap pixels excluded in principal IoU.

External original SARA vs matched baseline: +3.4112 pp (2.4592–4.4898), 243 images. VOC target is cat/dog union, not identical to Oxford single-pet target.

## Matched augmentation controls (follow-up)
Budget | Oxford consistency vs clean (pp) | Oxford consistency vs augmentation (pp) | VOC consistency vs clean (pp) | VOC consistency vs augmentation (pp)
---|---:|---:|---:|---:
1000 | 8.7084 | 0.4216 | 3.4083 | 0.1249
2000 | 13.7350 | 0.3069 | 3.8550 | 0.0058
2480 | 10.4994 | 0.4165 | 3.3002 | 0.0305

The incremental consistency effect is small relative to the full-versus-clean contrast. Because the clean arm also differs in feature fusion and boundary supervision, the remainder cannot be attributed uniquely to augmentation. External incremental CIs cross zero at 2000 and 2480. Oxford follow-up is exploratory because test outcomes had been inspected. VOC follow-up reuses the same cohort, not a new independent replication.

## Negative results
Original explanation-aware failure detection AUROC delta -0.0008388768 (95% CI -0.0019747342 to 0.0003110877). No practical benefit established. Prototype removal costs approximately 0.0041 pp shifted IoU; conditional refinement limited. Representation features show promising descriptive failure detection under selected shifts, not formal guarantees.

## Reproduction
Initial DINOv2 reconstruction failed (mean absolute IoU discrepancy 0.0966283). Corrected extraction path subsequently reproduced all three original seeds on 600 images, mean absolute discrepancies below 6e-17. Advanced reproduction on 3069 images reports mean absolute discrepancy 4.8935e-17. These are owner-run Colab audit results, not independent third-party GPU replication.

## Limitations
Three fixed training seeds; image bootstrap conditional on seeds. Synthetic shifts limited. Boundary targets are trimap approximations. No distribution-free guarantee. DINOv3 access blocked; SAM2 not evaluated. No raw dataset or weights redistributed. Source: owner-run master_v1, advanced_v2 and final_v3 reports. This summary is a transcription, not the raw evidence archive.

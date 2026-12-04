# Related work and claim boundary
This targeted literature comparison is not an exhaustive novelty review.

- Oquab et al., DINOv2 (TMLR 2024), https://arxiv.org/abs/2304.07193: established transferable frozen visual representations and dense prediction. VisionTrust tests limited-label binary segmentation with a common decoder; it does not introduce the pretrained representation.
- Kamann and Rother, Benchmarking the Robustness of Semantic Segmentation Models with Respect to Common Corruptions (IJCV), https://doi.org/10.1007/s11263-020-01383-2: prior work evaluates architecture-dependent robustness under corruptions. VisionTrust uses a smaller pet-domain setting and independent natural-shift evaluation.
- Hendrycks et al., AugMix (ICLR 2020), https://arxiv.org/abs/1912.02781: augmentation and prediction consistency are established robustness mechanisms. VisionTrust's one-way MSE on dense mask probabilities is not AugMix and not a claim of a new consistency principle.
- Ouali et al., Cross-Consistency Training (CVPR 2020), https://arxiv.org/abs/2003.09005: prior segmentation consistency regularization. The present study uses labeled clean/corrupted pairs, not the same semi-supervised method.
- Revisiting Consistency for Semi-Supervised Semantic Segmentation, https://pmc.ncbi.nlm.nih.gov/articles/PMC9865240/: one-way consistency adapted to dense prediction predates this study. The matched-control findings should be framed as empirical, not as a novel objective.
- Angelopoulos et al., Conformal Risk Control (ICLR 2024), https://arxiv.org/abs/2208.02814: formal risk control has distinct assumptions and guarantees. VisionTrust's empirical abstention calibration does not inherit those guarantees.
- Soft Dice Confidence (2026), https://doi.org/10.1007/s10994-026-07096-w: directly relevant image-level selective segmentation confidence research; not evaluated as a quantitative comparator here.

The strongest contribution is controlled empirical characterization, transparent negative findings, external transfer and reproducibility. Direct numerical superiority over these publications has not been tested.

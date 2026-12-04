# PhD interview guide

**60-second summary.** VisionTrust investigates label efficiency, corruption robustness and image-level reliability for segmentation using frozen foundation models. The study spans 90 training trials, up to 2,480 training images, and two benchmark datasets. An original combined SARA intervention gained 8.71 percentage points under synthetic shift and 3.41 points externally. Matched follow-up comparisons showed only a small incremental benefit from the consistency objective. This motivated a parsimonious interpretation rather than claiming architectural novelty.

**Why DINOv2?** Its spatial patch embeddings enable frozen-feature dense prediction. The common decoder helps control downstream complexity, but backbone pretraining and native feature resolution differ; do not attribute differences purely to architecture.

**Why use small training sets?** The nested 100/500/1000 comparison investigates annotation efficiency; larger 2000/2480 budgets test persistence. Development and calibration remain disjoint.

**Why are the gains not entirely a new algorithm?** Augmentation and consistency arms are matched; the clean arm is architecturally different. The incremental consistency effect is about 0.31–0.42 pp internally, and not consistently supported externally at larger budgets. The combined gain does not isolate augmentation.

**What failed?** The initial explanation-aware failure-detection hypothesis, practically negligible prototype effect, and limited conditional refinement. The initial reproduction audit also failed because the feature extraction path differed; subsequent owner-run Colab audits passed with correct reconstruction.

**What makes the external test credible?** 243 eligible VOC validation images; no external fine-tuning; duplicate screening found none. It is a related category-union task, not the exact original task. Pretraining overlap and heuristic duplicate screening remain limitations.

**What is reproducible?** Exact archived source notebooks and saved reports, fixed protocols and checksums, owner-run GPU checkpoint reproduction, and independently recomputed saved pixel counts and bootstrap effects. Local CPU tests do not constitute fresh independent GPU replication.

**What next in a PhD?** New disjoint confirmation cohorts and fully matched augmentation-only architecture controls, broader real shift, stronger published selective prediction baselines, and seed-level uncertainty. These are future research questions, not claimed completed results.

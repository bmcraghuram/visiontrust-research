# Technical methodology

## Representation
Resize images to 224x224 RGB, ImageNet normalization. Frozen DINOv2-small patch tokens have 384 channels on a 16x16 grid. Master benchmark uses normalized last_hidden_state; advanced SARA extracts hidden states 3, 6, 9, 12. They are different checkpoint families. The model revision and split hash are recorded in the protocols.

## SARA decoder
Each selected layer is projected to 64 channels by a 1x1 convolution. Learnable softmax layer weights combine features; group normalization, GELU and spatial convolutions produce logits, bilinearly upsampled to 224x224. Full SARA additionally includes a bounded trainable coefficient multiplying the difference between cosine similarities to foreground and background training-only prototypes. The prototypes are not fitted on test images. The simplified model omits this term.

## Follow-up objective (exact final notebook)
Let z be clean logits, za augmented logits, p=sigmoid(z), pa=sigmoid(za). With trimap foreground y=1, background y=0, ambiguous boundary y=0.5 and weight 0.25 when boundary supervision is active (otherwise excluded), define S(z,m) as weighted BCE + soft Dice loss + optional 0.2 times L1 morphological edge discrepancy. Dice smoothing is 1. The clean arm uses S(z,m). The augmentation arm uses S(z,m)+0.5 S(za,m). The consistency arm adds 0.2 mean squared difference between pa and stop-gradient(p). Noise augmentation uses deterministic image-key-derived Gaussian perturbation. AdamW lr 0.001, fixed eight epochs, best development IoU, batch 16, seeds 21/42/123. The clean arm is the last-layer decoder with boundary supervision off; augmentation and consistency arms use the same no-prototype multi-layer head with boundary supervision on. Thus only the latter two are a matched architecture comparison.

## Metrics and statistics
Per-image foreground IoU = intersection/max(union,1); Dice = 2*intersection/max(predicted+true foreground,1). Both exclude ambiguous trimap pixels in principal metrics. Strict IoU counts ambiguous target as non-foreground, a proxy not exact contour truth. Boundary F1 uses morphological edge maps and 5x5 tolerance dilation. For paired effects average conditions and fixed seeds within each image, then compare two model arms. Bootstrap images with replacement 1,000 times using NumPy seed 42; percentile 2.5 and 97.5. Image intervals do not quantify variation over random training seeds. Seed-specific comparisons are archived. Failure defined as IoU below 0.7; empirical thresholds selected on calibration data, no formal coverage under shift.

## Interpretation
The original advanced comparison is a combined intervention. Later matched-control results isolate the small extra consistency term; they do not establish the marginal effect of augmentation by itself because clean and augmented arms differ architecturally. New Oxford follow-ups and reused VOC analyses are exploratory. No extra training or post-hoc test tuning was performed during consolidation.

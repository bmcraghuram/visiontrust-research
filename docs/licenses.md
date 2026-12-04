# Dataset and model review

Reviewed 2026-12-04 against primary sources.

## Oxford-IIIT Pet: accepted initial research candidate

The [official Oxford VGG dataset page](https://www.robots.ox.ac.uk/~vgg/data/pets/) states CC BY-SA 4.0 for the dataset, with image copyright retained by the original owners. This permits research use subject to the license. Follow the [CC BY-SA 4.0 terms](https://creativecommons.org/licenses/by-sa/4.0/): attribution, license link, indication of changes, and ShareAlike for shared adaptations. Preserve attribution and review the applicable obligations before distributing derived datasets or trained weights. A private source repository does not replace those obligations.

Attribution: Omkar M. Parkhi, Andrea Vedaldi, Andrew Zisserman and C. V. Jawahar, *Cats and Dogs*, CVPR 2012. Dataset source and license must accompany published examples or adaptations. No images are committed here.

Archive cross-check: the downloaded `annotations/README` contains older wording limiting availability to research purposes and requiring respect for original website terms. This differs from the current publisher webpage's commercial/research CC BY-SA statement. The present research-only infrastructure smoke is consistent with both stated purposes; commercial use and redistribution are not cleared by this review. Preserve the discrepancy and resolve it with the publisher before external dataset/weight distribution. The archive README also appears to transpose the species-specific breed-count description; validate against actual labels rather than copying that sentence.

Schema: 37 breed categories; cat/dog species; official trainval and test manifests. Trimaps use 1=pet, 2=background, 3=boundary/uncertain. Loader maps these to 0/1/2; resizing uses nearest-neighbor for masks and converts images to RGB. Head ROI XML is counted where present; this is a head box, not a full-body box. Do not assume XML exists for every sample. Full validation reports decoding, dimensional, mask and box anomalies without silently filtering them. A limited check is explicitly labeled partial.

Official archive MD5 values and download locations were cross-checked against [torchvision's dataset implementation](https://github.com/pytorch/vision/blob/v0.24.1/torchvision/datasets/oxford_iiit_pet.py). SHA-256 values are computed locally and saved in the acquisition manifest. MD5 checks published archive identity; it is not a security signature.

## Pretrained weights: disabled

Initial-infrastructure status: the original smoke configuration still rejects pretrained weights. The subsequent minimal Colab milestone explicitly selects torchvision `ResNet18_Weights.IMAGENET1K_V1` for its ResNet18 U-Net only, uses checksum-checked weights-only loading, records the downloaded artifact SHA-256, and performs no local weight download or training. See [minimal Colab notes](COLAB_MINIMAL.md) for scope and the weight/training-data license limitations. The historical initial-smoke statements below remain a record of that first release.

No pretrained model or weight artifact is downloaded or used. The smoke model is a tiny randomly initialized convolutional network. [Torchvision source](https://github.com/pytorch/vision/blob/v0.24.1/LICENSE) uses BSD-3-Clause, but that source-code license alone does not clear pretrained weights or their training datasets. [Torchvision's model documentation](https://docs.pytorch.org/vision/stable/models.html) assigns users responsibility for checking permission for their use case.

No weight artifact is approved yet. Configuration rejects any non-null pretrained weight setting. Before selecting a baseline, record the exact weight URL, version, checksum, model card, explicit weight terms, training-data restrictions, attribution and redistribution conditions in this file. This pending artifact review blocks pretrained experiments, not the current random-initialization smoke test.

## Project code

No open-source license is granted in this initial private repository. Dependency licenses remain their respective owners' terms; runtime dependency metadata is captured with the environment. Do not assume dataset, package-source and model-weight licenses are interchangeable.

# weights

## Overview

The published checkpoints the `detr` presets name, which `DETECTION_WEIGHTS` lists, one file for each `DetrFamily`: each a Hugging Face repository pinned to a commit with the digest of every file, its license, the terms of the datasets it was trained on (backbone pre-training included where a source states it) and the authors to credit.

The commits are those read in December 2026. Each file cites where its training datasets come from; every weights license is the `license` of the repository's model card.

Whether dataset terms reach trained weights is legally unsettled, so every point they leave open is `Permission.UNSPECIFIED` rather than guessed:

| Terms | Source | Commercial use | Non-research use | Attribution |
| ----- | ------ | -------------- | ---------------- | ----------- |
| Apache-2.0 (weights of every checkpoint) | model card of each Hub repository | allowed | allowed | on redistribution (license and notices) |
| COCO | [COCO Terms of Use](https://cocodataset.org/#termsofuse): annotations CC BY 4.0, images under the Flickr Terms of Use | unspecified | allowed | on redistribution |
| Objects365 | [Objects365 license](https://www.objects365.org/download.html): "academic purpose only", annotations CC BY 4.0, images under the Flickr Terms of Use | unspecified | unspecified | on redistribution |
| ImageNet-1K, ImageNet-21K (backbone pre-training) | [ImageNet Terms of Access](https://image-net.org/download.php): non-commercial research and education only, access only for researchers who agree to the terms | unspecified | unspecified | - |

The ImageNet terms also leave redistribution of the weights, as is or modified, unspecified.

## Components

| Component | Description |
| --------- | ----------- |
| [d_fine.py](./d_fine.py) | D-FINE of `ustc-community`: COCO, Objects365, and Objects365 then COCO; HGNetV2 SSLD stage-1 backbone (ImageNet-1K and ImageNet-22K). |
| [rf_detr.py](./rf_detr.py) | RF-DETR of `Roboflow`: Objects365 then COCO; DINOv2 backbone (LVD-142M, which holds ImageNet-22K). |
| [rt_detr.py](./rt_detr.py) | RT-DETR of `PekingU`: COCO, and Objects365 then COCO; ResNet-vd backbone (ImageNet-1K, plus ImageNet-22K for the SSLD R50 and R101). |
| [rt_detr_v2.py](./rt_detr_v2.py) | RT-DETRv2 of `PekingU`: COCO; ResNet-vd backbone (ImageNet-1K, plus ImageNet-22K for the SSLD R50 and R101). |
| [lw_detr.py](./lw_detr.py) | LW-DETR of `AnnaZhang`: Objects365, and Objects365 then COCO; the data of its CAEv2 starting models is not stated. |
| [detr.py](./detr.py) | DETR of `facebook`: COCO; torchvision ResNet backbone (ImageNet-1K). |
| [deformable_detr.py](./deformable_detr.py) | Deformable DETR of `SenseTime`: COCO; torchvision ResNet backbone (ImageNet-1K). |
| [conditional_detr.py](./conditional_detr.py) | Conditional DETR of `microsoft`: COCO; torchvision ResNet backbone (ImageNet-1K). |
| [dab_detr.py](./dab_detr.py) | DAB-DETR of `IDEA-Research`: COCO; torchvision ResNet backbone (ImageNet-1K). |
| [yolos.py](./yolos.py) | YOLOS of `hustvl`: COCO; DeiT backbone (ImageNet-1K). |

## Examples

```python
from license_kit import UseAssessment

from object_detection import DETECTION_WEIGHTS

weights = DETECTION_WEIGHTS.get("detr-resnet-50")  # or "facebook/detr-resnet-50"
print(weights.origin.authors, weights.snapshot.revision, [dataset.name for dataset in weights.training_datasets])
assessment = UseAssessment.of(weights.license, intended_use)
```

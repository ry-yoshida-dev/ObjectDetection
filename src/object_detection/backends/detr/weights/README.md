# weights

## Overview

The published checkpoints the `detr` presets name, which `DETECTION_WEIGHTS` lists: each a Hugging Face repository pinned to a commit with the digest of every file, its license, the terms of the datasets it was trained on (backbone pre-training included where a source states it) and the authors to credit.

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
| [publisher.py](./publisher.py) | `DetrWeightsPublisher`, the Hub owner of one family's checkpoints, with which the tables declare each. |
| [checkpoint_file.py](./checkpoint_file.py) | `DetrCheckpointFile`, the files of a checkpoint. |
| [tables/](./tables/README.md) | The checkpoints of each family, with their sources. |

## Examples

```python
from license_kit import UseAssessment

from object_detection import DETECTION_WEIGHTS

weights = DETECTION_WEIGHTS.get("detr-resnet-50")  # or "facebook/detr-resnet-50"
print(weights.origin.authors, weights.snapshot.revision, [dataset.name for dataset in weights.training_datasets])
assessment = UseAssessment.of(weights.license, intended_use)
```

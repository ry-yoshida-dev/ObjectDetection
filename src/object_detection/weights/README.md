# weights

## Overview

Where the checkpoints come from. `DETECTION_WEIGHTS` is the [ModelDownloader](https://github.com/ry-yoshida-dev/ModelDownloader) `ModelCatalog` of every packaged checkpoint: its Hugging Face repository pinned to a commit, the SHA-256 digest and size of every file `from_pretrained` reads, the weights license, the training datasets whose terms join it, backbone pre-training included where a paper, model card or upstream code says what it was, and the origin to credit. Detector settings name these checkpoints, by name or repository id, or give a local directory or another Hub repository; `ModelDownloader.resolve` downloads and verifies catalog checkpoints after checking the intended use, and `ModelDownloader.assess` checks the use of any other.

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
| [detection_weights.py](detection_weights.py) | `DETECTION_WEIGHTS`: the catalog of the packaged checkpoints. |
| [checkpoint_family.py](checkpoint_family.py) | `CheckpointFamily`: the owner, origin and weights license of one family, declaring each of its pinned checkpoints. |
| [tables/](tables/README.md) | The checkpoints of each family, with their sources. |

## Examples

```python
from object_detection import DETECTION_WEIGHTS

weights = DETECTION_WEIGHTS.get("detr-resnet-50")  # or "facebook/detr-resnet-50"
print(weights.origin.authors, weights.snapshot.revision, [dataset.name for dataset in weights.training_datasets])
assessment = UseAssessment.of(weights.license, intended_use)
```

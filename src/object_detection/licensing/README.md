# licensing

## Overview

The licensing and origin of every checkpoint the presets name, as [License](https://github.com/ry-yoshida-dev/License) (`license_kit`) data, so that `DetectorSettings.build(use_policy=...)` refuses an intended use the licensing does not permit before anything is downloaded. A checkpoint's licensing combines the license of its weights with the terms of the datasets it was trained on; whether dataset terms reach trained weights is legally unsettled, so every point they leave open is `Permission.UNSPECIFIED` rather than guessed. Checkpoints the catalog does not know are assessed under `UNDECLARED_LICENSE` unless the caller describes them.

| Terms | Source | Commercial use | Non-research use | Attribution |
| ----- | ------ | -------------- | ---------------- | ----------- |
| Apache-2.0 (weights of every preset) | model card of each Hub repository | allowed | allowed | on redistribution (license and notices) |
| COCO | [COCO Terms of Use](https://cocodataset.org/#termsofuse): annotations CC BY 4.0, images under the Flickr Terms of Use | unspecified | allowed | on redistribution |
| Objects365 | [Objects365 license](https://www.objects365.org/download.html): "academic purpose only", annotations CC BY 4.0, images under the Flickr Terms of Use | unspecified | unspecified | on redistribution |

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint_licensing.py](./checkpoint_licensing.py) | `CheckpointLicensing`, a checkpoint's weights license, training datasets and origin. |
| [checkpoint_origin.py](./checkpoint_origin.py) | `CheckpointOrigin`, this package's name for `license_kit.WorkOrigin`: authors, project and paper to credit. |
| [training_dataset.py](./training_dataset.py) | `TrainingDataset`, this package's name for `license_kit.DatasetTerms`: COCO and Objects365 with their terms as they may bear on weights. |
| [undeclared_license.py](./undeclared_license.py) | `UNDECLARED_LICENSE`, every use unspecified, for checkpoints nobody declared. |
| [checkpoint_catalog.py](./checkpoint_catalog.py) | `CheckpointCatalog`, lookup of the declared checkpoints by Hub repository. |
| [tables/](./tables/README.md) | The declared checkpoints of each family, with their sources. |

## Examples

```python
from object_detection import CheckpointCatalog

licensing = CheckpointCatalog.licensing_of("facebook/detr-resnet-50")
print(licensing.origin.authors, licensing.hub_url, [dataset.name for dataset in licensing.training_datasets])
assessment = UseAssessment.of(licensing.license, intended_use)
```

# tables

## Overview

The checkpoints of each `DetrFamily`, one file each, pinned to the Hugging Face commits read in December 2026 with the digests of `model.safetensors`, `config.json` and `preprocessor_config.json`. Each module's docstring cites where the training datasets come from, backbone pre-training included; every weights license is the `license` of the repository's model card.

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

# detr

## Overview

Runs DETR and its successors (D-FINE, RF-DETR, RT-DETR, RT-DETRv2, LW-DETR, Deformable DETR, Conditional DETR, DAB-DETR, YOLOS) from Hugging Face `transformers` checkpoints or their exports. An image is resized (`DetrPixelBatch`), the model predicts one box and class logits per query (`DetrModule`), and the queries become detections (`DetrQueryDecoder`).

## Components

| Component | Description |
| --------- | ----------- |
| [family.py](./family.py) | `DetrFamily`, the model families. |
| [parameters.py](./parameters.py) | `DetrParameters`, the `parameters` section of the settings: family and Hub revision. |
| [detector.py](./detector.py) | `DetrDetector`, which loads a checkpoint or an export and detects with it. |
| [pixel_batch.py](./pixel_batch.py) | `DetrPixelBatch`, images resized to one size, which run together. |
| [module.py](./module.py) | `DetrModule`, the model reduced to the tensors detection needs, for PyTorch and for export. |
| [tensor_name.py](./tensor_name.py) | `DetrTensorName`, the names of those tensors. |
| [query_decoder.py](./query_decoder.py) | `DetrQueryDecoder`, which turns the logits and boxes of the queries into detections. |
| [class_scoring.py](./class_scoring.py) | `DetrClassScoring`, how a family turns logits into confidences: sigmoid or softmax. |
| [checkpoint/](./checkpoint/README.md) | Reading of checkpoints. |
| [export/](./export/README.md) | Export of checkpoints to ONNX and Triton. |
| [weights/](./weights/README.md) | The published checkpoints the presets name. |

## Examples

```python
settings = DetectorSettings(
    backend=DetectorBackend.DETR,
    parameters={"family": "rt_detr"},
    weights="checkpoints/helmets",  # a local directory, a Hub repository or catalog weights
    weights_license=License.MIT,
)
detector = settings.build()
```

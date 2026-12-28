# detr

## Overview

Runs DETR and its successors (D-FINE, RF-DETR, RT-DETR, RT-DETRv2, LW-DETR, Deformable DETR, Conditional DETR, DAB-DETR, YOLOS) from Hugging Face `transformers` checkpoints or their exports. An image is resized (`DetrPixelBatch`), the model predicts one box and class logits per query (`DetrModule`), and the queries become detections (`DetrQueryDecoder`).

## Components

| Component | Description |
| --------- | ----------- |
| [family.py](./family.py) | `DetrFamily`, the model families, each with its `transformers` class and how it scores classes. |
| [parameters.py](./parameters.py) | `DetrParameters`, the `parameters` section of the settings: the family, checked when the detector is loaded. |
| [detector.py](./detector.py) | `DetrDetector`, which loads a checkpoint or an export and detects with it. |
| [pixel_batch.py](./pixel_batch.py) | `DetrPixelBatch`, images resized to one size, which run together. |
| [module.py](./module.py) | `DetrModule`, the model reduced to the tensors detection needs, for PyTorch and for export. |
| [label_columns.py](./label_columns.py) | `DetrLabelColumns`, the class each output column of a checkpoint scores. |
| [query_decoder.py](./query_decoder.py) | `DetrQueryDecoder`, which turns the logits and boxes of the queries into detections. |
| [export/](./export/README.md) | Export of checkpoints to ONNX and Triton. |
| [weights/](./weights/README.md) | The published checkpoints the presets name. |

DAB-DETR only runs in `float32`; `transformers` cannot run it in half precision.

## Examples

```python
settings = DetectorSettings(
    backend=DetectorBackend.DETR,
    parameters={"family": "rt_detr"},
    # A local directory, a Hub repository or catalog weights.
    weights=WeightsSettings(name="checkpoints/helmets", license=License.MIT),
)
detector = DetectorLoader.load(settings)
```

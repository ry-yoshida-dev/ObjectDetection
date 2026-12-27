# export

## Overview

Export of checkpoints to an ONNX file, or to a model repository a Triton server serves, which `DetrDetector` then runs instead of the PyTorch model. RF-DETR, LW-DETR, DETR, Conditional DETR and YOLOS can be exported.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `DetrExporter`, which writes the graph and what loading it needs. |
| [manifest.py](./manifest.py) | `DetrExportManifest`, the record of what was exported, read when the export is loaded. |
| [image_axis.py](./image_axis.py) | `DetrImageAxis`, the input axes whose length a graph may leave open. |

## Examples

```python
settings = DETECTOR_PRESETS.load("detr/rf_detr/base")
DetrExporter().export(settings, Path("exports/rf_detr_base"))
detector = dataclasses.replace(settings, weights="exports/rf_detr_base", runtime=RuntimeKind.ONNX).build()

DetrExporter().export(settings, Path("exports/rf_detr_triton"), GraphExportSettings(runtime=RuntimeKind.TRITON))
```

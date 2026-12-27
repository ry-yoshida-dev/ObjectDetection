# onnx

## Overview

The export of a checkpoint of any backend to ONNX. `OnnxCheckpointExporter` of InferenceEngine does the export, and the parameters of the backend say what is exported.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `DetectorExporter`, exports the checkpoint of `DetectorSettings` into a directory. |

## Examples

```python
settings = DETECTOR_PRESETS.load("detr/rf_detr/base")
DetectorExporter().export(settings, Path("exports/rf_detr_base"))
detector = dataclasses.replace(settings, weights="exports/rf_detr_base", runtime=RuntimeKind.ONNX).build()

DetectorExporter().export(settings, Path("exports/rf_detr_triton"), OnnxExportSettings(runtime=RuntimeKind.TRITON))
```

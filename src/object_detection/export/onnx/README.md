# onnx

## Overview

The export of a checkpoint to ONNX. `OnnxCheckpointExporter` of InferenceEngine does the export, and [`DetrOnnxSource`](../../backends/detr/export/onnx/README.md) gives it what is exported.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `DetectorExporter`, exports the checkpoint of `DetectorSettings` into a directory. |

## Examples

```python
settings = DETECTOR_PRESETS.load("detr/rf_detr/base")
DetectorExporter().export(settings, Path("exports/rf_detr_base"))
exported = dataclasses.replace(
    settings,
    weights=WeightsSettings(name="exports/rf_detr_base"),
    execution=RuntimeSettings(runtime=RuntimeKind.ONNX),
)
detector = DetectorLoader.load(exported)

DetectorExporter().export(settings, Path("exports/rf_detr_triton"), OnnxExportSettings(runtime=RuntimeKind.TRITON))
```

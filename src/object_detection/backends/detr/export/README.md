# export

## Overview

What is specific to DETR in an export, which `DetrDetector` runs instead of the PyTorch model. RF-DETR, LW-DETR, DETR, Conditional DETR and YOLOS can be exported. `DetectorExporter` writes the export (see [export/](../../../export/README.md)).

## Components

| Component | Description |
| --------- | ----------- |
| [onnx/](./onnx/README.md) | What the export to ONNX needs of a checkpoint. |
| [manifest.py](./manifest.py) | `DetrExportManifest`, the record of what was exported, read when the export is loaded. |

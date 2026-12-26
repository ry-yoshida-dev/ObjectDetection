# exports

## Overview

Export of detector graphs to ONNX files or a Triton model repository, and detectors on the exported graphs. RF-DETR, LW-DETR, DETR, Conditional DETR and YOLOS can be exported; the others do not export with dynamic shapes in the current `torch.onnx`.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `DetectorOnnxExporter`, writing the graph, configuration, processor and manifest. |
| [manifest.py](./manifest.py) | `DetectorExportManifest`, what an export directory holds. |
| [loader.py](./loader.py) | `DetectorExportLoader`, building a detector on an ONNX or Triton runtime from an export directory. |

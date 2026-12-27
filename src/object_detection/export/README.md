# export

## Overview

Exports the checkpoint of `DetectorSettings` into a directory the settings can then name as `weights.name`, one folder per format. Of the backends, `detr` has checkpoints to export; `yolox` and `rtmdet` run ONNX files as they are published.

## Components

| Component | Description |
| --------- | ----------- |
| [onnx/](./onnx/README.md) | The export to ONNX, for ONNX Runtime or a Triton server. |

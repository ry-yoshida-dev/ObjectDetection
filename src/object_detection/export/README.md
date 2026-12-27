# export

## Overview

Exports the checkpoint of `DetectorSettings` into a directory the settings can then name as `weights.name`, one folder per format. Only `detr` checkpoints can be exported; `yolox` and `rtmdet` run the ONNX files their authors' tools write.

## Components

| Component | Description |
| --------- | ----------- |
| [onnx/](./onnx/README.md) | The export to ONNX, for ONNX Runtime or a Triton server. |

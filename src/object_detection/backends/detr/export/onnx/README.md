# onnx

## Overview

What the export to ONNX needs of a DETR checkpoint: the model, its input and what is saved with it.

## Components

| Component | Description |
| --------- | ----------- |
| [source.py](./source.py) | `DetrOnnxSource`, a loaded checkpoint and the families that can be exported. |

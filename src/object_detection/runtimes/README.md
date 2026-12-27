# runtimes

## Overview

What several backends need to run a model file of one format as it is published, one folder per runtime. A backend that runs its models in its own way, such as `detr` with `transformers`, needs nothing here.

## Components

| Component | Description |
| --------- | ----------- |
| [onnx/](./onnx/README.md) | The base of the backends that run a published ONNX file, `yolox` and `rtmdet`. |

# onnx

## Overview

What the `yolox` and `rtmdet` backends share: both run an ONNX file as its authors publish it, in ONNX Runtime or on a Triton server, on images letterboxed into the top left corner of a fixed input. The base detector opens the model, draws the inputs, maps the boxes back to each image and keeps the best detections. A backend adds what its model expects of the pixels and how its outputs are read.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `OnnxParameters`, what such a file does not say about itself: input size, classes and the model name on Triton. |
| [detector.py](./detector.py) | `OnnxDetector`, the base of both detectors. |
| [letterbox.py](./letterbox.py) | `Letterbox`, where an image lies in the input, and the drawing of all of them. |

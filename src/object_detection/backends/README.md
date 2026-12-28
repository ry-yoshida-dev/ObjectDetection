# backends

## Overview

The implementations `DetectorSettings` chooses from with `backend`: one folder each, holding everything only that backend uses. The files here are what every backend shares or what joins them. Models that run through the same code and differ only by checkpoint share one backend.

## Components

| Component | Description |
| --------- | ----------- |
| [backend.py](./backend.py) | `DetectorBackend`, the names of the backends, each with its detector class, imported when chosen. |
| [detector.py](./detector.py) | `ObjectDetector`, the base of the detector of every backend, which callers use. |
| [loader.py](./loader.py) | `DetectorLoader`, which loads the detector of `DetectorSettings`. |
| [fixed_input_parameters.py](./fixed_input_parameters.py) | `FixedInputParameters`, the input size, classes and Triton name that `yolox` and `rtmdet` need beside the weights. |
| [exported_model.py](./exported_model.py) | `ExportedModel`, which opens an ONNX file or a Triton model for them. |
| [fixed_batch_runtime.py](./fixed_batch_runtime.py) | `FixedBatchRuntime`, which fills the batch of an ONNX file that takes a fixed number of images. |
| [onnx_image_input.py](./onnx_image_input.py) | `OnnxImageInput`, the batch and image size an ONNX file is fixed to. |
| [unusable_image_error.py](./unusable_image_error.py) | `UnusableImageError`, raised for images a model cannot take, with their positions. |
| [weights.py](./weights.py) | `DETECTION_WEIGHTS`, the catalog of the downloadable weights of every backend. |
| [detr/](./detr/README.md) | DETR and its successors, run by Hugging Face `transformers`. |
| [rtmdet/](./rtmdet/README.md) | RTMDet, from ONNX files of OpenMMLab's mmdeploy. |
| [ultralytics/](./ultralytics/README.md) | YOLO26, YOLO11 and others, run by the optional Ultralytics library (AGPL-3.0). |
| [yolox/](./yolox/README.md) | YOLOX, from PyTorch checkpoints of its training code or ONNX files. |

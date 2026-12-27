# backends

## Overview

The implementations `DetectorSettings` chooses from with `backend`: one folder each, holding everything only that backend uses. Models that run through the same code and differ only by checkpoint share one backend.

## Components

| Component | Description |
| --------- | ----------- |
| [backend.py](./backend.py) | `DetectorBackend`, the names of the backends, each with its parameter dataclass. |
| [parameters.py](./parameters.py) | `DetectorParameters`, the base of every backend's parameters, which loads its detector and says how it is exported. |
| [detr/](./detr/README.md) | DETR and its successors, run by Hugging Face `transformers`. |
| [yolox/](./yolox/README.md) | YOLOX, from the ONNX files its authors publish. |
| [rtmdet/](./rtmdet/README.md) | RTMDet, from ONNX files exported by OpenMMLab's mmdeploy. |
| [ultralytics/](./ultralytics/README.md) | YOLO26, YOLO11 and others, run by the optional Ultralytics library (AGPL-3.0). |

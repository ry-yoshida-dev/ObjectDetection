# rtmdet

## Overview

Runs [RTMDet](https://github.com/open-mmlab/mmdetection/tree/main/configs/rtmdet) from ONNX files exported by OpenMMLab's mmdeploy. The graph decodes and suppresses its boxes itself, with thresholds fixed when it was exported.

The two published files detect people only and report `PersonClass`. OpenMMLab publishes the models with the 80 COCO classes only as PyTorch checkpoints, which this package does not convert; an own mmdeploy export of one runs with `dataset_label_set: coco80`.

It needs the extra `onnx`, and `runtime: onnx` or `triton`. The published files have a fixed batch of one image, so the presets set `batch_size: 1`.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `RtmdetParameters`: input size and classes. |
| [detector.py](./detector.py) | `RtmdetDetector`. |
| [output_name.py](./output_name.py) | `RtmdetOutputName`, the outputs of an mmdeploy graph. |
| [weights.py](./weights.py) | The published weights with their source, digests, license and training data. |

## Examples

```python
settings = DetectorSettings(
    backend=DetectorBackend.RTMDET,
    parameters={"input_width": 640, "input_height": 640},
    weights="rtmdet_s/end2end.onnx",
    dataset_label_set=DatasetLabelSet.COCO80,
    runtime=RuntimeKind.ONNX,
    batch_size=1,
)
detector = settings.build()
```

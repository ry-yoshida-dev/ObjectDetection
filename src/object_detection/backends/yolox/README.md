# yolox

## Overview

Runs [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) from checkpoints of its training code or from ONNX files. The network predicts one box per grid cell relative to that cell. Here they are decoded (`YoloxGrid`), cells below the confidence threshold are dropped, and overlapping boxes are suppressed, as `demo/ONNXRuntime` of the YOLOX repository does.

| `weights.name` | `runtime` | |
| -------------- | --------- | - |
| `yolox-s`, ... of the catalog | `onnx`, `triton` | The ONNX files the authors publish. They have a fixed batch of one image, so the presets set `batch_size: 1`; a larger one is lowered to it. |
| an `.onnx` file | `onnx`, `triton` | An export of `tools/export_onnx.py` of the YOLOX repository. |
| a `.pth` or `.pth.tar` file | `pytorch` | A checkpoint of YOLOX or of a project built on it, such as ByteTrack. It needs `architecture`: `nano`, `tiny`, `s`, `m`, `l` or `x`. Darknet-53 runs from its ONNX file only. |

`pixel_format` must be the one the weights were trained with, whatever the runtime: `raw_bgr` for YOLOX since version 0.1.1, `imagenet_rgb` for ByteTrack. The wrong one raises no error; it only makes detections worse.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `YoloxParameters`: input size, classes, pixel format, architecture and non-maximum suppression. |
| [pixel_format.py](./pixel_format.py) | `YoloxPixelFormat`, the pixel values weights were trained on. |
| [detector.py](./detector.py) | `YoloxDetector`. |
| [grid.py](./grid.py) | `YoloxGrid`, the cells and the decoding of what is predicted at them. |
| [network/](./network/README.md) | The network as a PyTorch module, for checkpoints. |
| [weights.py](./weights.py) | The published weights with their source, digests, license and training data. |

## Examples

People with the MOT17 detector of ByteTrack, with the values of its `exps/example/mot/yolox_x_mix_det.py`:

```python
settings = DetectorSettings(
    backend=DetectorBackend.YOLOX,
    parameters={
        "input_width": 1440,
        "input_height": 800,
        "architecture": "x",
        "pixel_format": "imagenet_rgb",
        "nms_iou_threshold": 0.7,
    },
    weights=WeightsSettings(name="bytetrack_x_mot17.pth.tar"),
    dataset_class_set=DatasetClassSet.PERSON,
)
detector = DetectorLoader.load(settings)
```

A model trained on its own classes, exported to ONNX:

```python
settings = DetectorSettings(
    backend=DetectorBackend.YOLOX,
    parameters={"input_width": 640, "input_height": 640, "class_names": ["helmet", "vest"]},
    weights=WeightsSettings(name="helmets.onnx", license=License.MIT),
    execution=RuntimeSettings(runtime=RuntimeKind.ONNX, batch_size=1),
)
detector = DetectorLoader.load(settings)
```

# yolox

## Overview

Runs [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) from the ONNX files its authors publish, or others exported by their `tools/export_onnx.py`. The model predicts one box per grid cell relative to that cell. Here they are decoded (`YoloxGrid`), cells below the confidence threshold are dropped, and overlapping boxes are suppressed, as `demo/ONNXRuntime` of the YOLOX repository does.

It needs the extra `onnx`, and `runtime: onnx` or `triton`. Every published file has a fixed batch of one image, so the presets set `batch_size: 1`.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `YoloxParameters`: input size, classes and non-maximum suppression. |
| [detector.py](./detector.py) | `YoloxDetector`. |
| [grid.py](./grid.py) | `YoloxGrid`, the cells and the decoding of what is predicted at them. |
| [weights.py](./weights.py) | The published weights with their source, digests, license and training data. |

## Examples

```python
settings = DetectorSettings(
    backend=DetectorBackend.YOLOX,
    parameters={"input_width": 640, "input_height": 640, "class_names": ["helmet", "vest"]},
    weights=WeightsSettings(name="helmets.onnx", license=License.MIT),
    execution=RuntimeSettings(runtime=RuntimeKind.ONNX, batch_size=1),
)
detector = DetectorLoader.load(settings)
```
